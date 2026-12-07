"""
Module C — TinyML Model Optimization (Quantization)
-------------------------------------------------------
Converts a trained Keras model into an INT8-quantized TensorFlow Lite
model — small and fast enough to attempt running on ESP32-CAM.

Uses POST-TRAINING full-integer quantization with a representative dataset
(sampled from the TRAIN set — never test/val, to avoid leaking test data
into the calibration process).

Also reports the size comparison the project brief asks for:
    Original Keras model size  vs.  Quantized INT8 TFLite size

Usage:
    python quantize.py --model_path ../models/baseline/mobilenetv2_128.keras --img_size 128

Output:
    ../models/quantized/<model_name>_int8.tflite
    ../results/benchmarks/<model_name>_quantization_report.json
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import DATA_DIR, MODELS_DIR, RESULTS_DIR


def representative_dataset_gen(data_dir: str, img_size: int, num_samples: int = 100):
    """
    Yields sample images for the TFLite converter to calibrate INT8 ranges.
    Pulled from the TRAIN split only (test set must stay unseen).
    """
    train_dir = Path(data_dir) / "train"
    image_paths = list(train_dir.rglob("*.jpg")) + list(train_dir.rglob("*.jpeg")) + list(train_dir.rglob("*.png"))

    if not image_paths:
        raise RuntimeError(
            f"No training images found under {train_dir} for calibration. "
            "Run prepare_dataset.py first."
        )

    rng = np.random.default_rng(42)
    sample_paths = rng.choice(image_paths, size=min(num_samples, len(image_paths)), replace=False)

    def gen():
        for path in sample_paths:
            img = tf.io.read_file(str(path))
            img = tf.io.decode_image(img, channels=3, expand_animations=False)
            img = tf.image.resize(img, (img_size, img_size))
            img = tf.cast(img, tf.float32) / 255.0
            img = tf.expand_dims(img, axis=0)
            yield [img]

    return gen


def quantize_model(model_path: str, img_size: int, data_dir: str, calibration_samples: int):
    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen(
        data_dir, img_size, num_samples=calibration_samples
    )

    # Full integer quantization: weights AND activations become INT8.
    # This is what makes the model small/fast enough for ESP32-CAM's limited
    # RAM — float32 models are typically 4x larger and slower on this hardware.
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    print("Running INT8 quantization (this calibrates against sampled training images)...")
    tflite_model = converter.convert()
    return tflite_model


def evaluate_tflite_accuracy(tflite_model: bytes, data_dir: str, img_size: int, class_names):
    """
    Quick sanity check: run the quantized model on the test set and report
    accuracy, so quantization-induced accuracy drop is visible immediately
    rather than assumed.
    """
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    in_scale, in_zero_point = input_details["quantization"]
    out_scale, out_zero_point = output_details["quantization"]

    test_dir = Path(data_dir) / "test"
    correct = 0
    total = 0

    for class_idx, class_name in enumerate(class_names):
        class_dir = test_dir / class_name
        if not class_dir.exists():
            continue
        for img_path in class_dir.glob("*"):
            if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue
            img = tf.io.read_file(str(img_path))
            img = tf.io.decode_image(img, channels=3, expand_animations=False)
            img = tf.image.resize(img, (img_size, img_size))
            img = tf.cast(img, tf.float32) / 255.0

            # Quantize input to int8 using the model's own input scale/zero-point
            img_int8 = (img.numpy() / in_scale + in_zero_point).astype(np.int8)
            img_int8 = np.expand_dims(img_int8, axis=0)

            interpreter.set_tensor(input_details["index"], img_int8)
            interpreter.invoke()
            output = interpreter.get_tensor(output_details["index"])[0]

            # Dequantize output to compare on the same footing as a softmax
            output_float = (output.astype(np.float32) - out_zero_point) * out_scale
            pred_idx = int(np.argmax(output_float))

            total += 1
            if pred_idx == class_idx:
                correct += 1

    return correct / total if total > 0 else 0.0, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--data_dir", type=str, default=DATA_DIR)
    parser.add_argument("--calibration_samples", type=int, default=100)
    args = parser.parse_args()

    from config import CLASS_NAMES

    model_path = Path(args.model_path)
    model_name = model_path.stem

    original_size = os.path.getsize(model_path) if model_path.is_file() else _dir_size(model_path)

    tflite_model = quantize_model(
        str(model_path), args.img_size, args.data_dir, args.calibration_samples
    )

    out_dir = Path(MODELS_DIR) / "quantized"
    out_dir.mkdir(parents=True, exist_ok=True)
    tflite_path = out_dir / f"{model_name}_int8.tflite"
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    quantized_size = len(tflite_model)

    print(f"\nOriginal model size:  {original_size / 1024:.1f} KB")
    print(f"Quantized model size: {quantized_size / 1024:.1f} KB")
    print(f"Compression ratio:    {original_size / quantized_size:.1f}x")

    print("\nEvaluating quantized model accuracy on TEST set (sanity check)...")
    quant_accuracy, n_test = evaluate_tflite_accuracy(tflite_model, args.data_dir, args.img_size, CLASS_NAMES)
    print(f"Quantized model test accuracy: {quant_accuracy:.4f} (on {n_test} test images)")

    # ESP32-CAM has ~520KB SRAM total (shared with camera framebuffers) and
    # 4MB flash typically. Flag clearly if the model is too big to be realistic.
    ESP32_FLASH_BUDGET_KB = 1024  # conservative budget leaving room for firmware + camera driver
    fits_flash = quantized_size / 1024 <= ESP32_FLASH_BUDGET_KB

    report = {
        "model_name": model_name,
        "img_size": args.img_size,
        "original_size_bytes": original_size,
        "original_size_kb": round(original_size / 1024, 1),
        "quantized_size_bytes": quantized_size,
        "quantized_size_kb": round(quantized_size / 1024, 1),
        "compression_ratio": round(original_size / quantized_size, 2),
        "quantized_test_accuracy": round(quant_accuracy, 4),
        "test_samples_evaluated": n_test,
        "fits_esp32_flash_budget": fits_flash,
        "esp32_flash_budget_kb": ESP32_FLASH_BUDGET_KB,
    }

    results_dir = Path(RESULTS_DIR) / "benchmarks"
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / f"{model_name}_quantization_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved quantized model to {tflite_path}")
    print(f"Saved quantization report to {report_path}")

    if not fits_flash:
        print(f"\nWARNING: quantized model ({report['quantized_size_kb']} KB) exceeds the "
              f"{ESP32_FLASH_BUDGET_KB} KB budget used here. Consider a smaller architecture, "
              f"smaller input resolution, or pruning before deployment. This is exactly the "
              f"kind of finding Module C is meant to surface — it's not a failure, it's a result.")
    else:
        print(f"\nModel fits within the {ESP32_FLASH_BUDGET_KB} KB flash budget used here. "
              f"Next: flash to ESP32-CAM via TFLite-Micro (esp32_firmware/).")


def _dir_size(path: Path) -> int:
    total = 0
    for p in Path(path).rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


if __name__ == "__main__":
    main()
