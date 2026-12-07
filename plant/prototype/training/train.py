"""
Module B — Model Development
-------------------------------
Trains a lightweight image classifier on the prepared dataset
(dataset/split/{train,val,test}/<class>/*.jpg from prepare_dataset.py).

Supports two architectures (per the project brief's Model A / Model B comparison):

    --arch small_cnn     A small custom CNN trained from scratch (baseline)
    --arch mobilenetv2    Transfer learning from ImageNet-pretrained MobileNetV2

Usage:
    python train.py --arch small_cnn --img_size 128 --epochs 15
    python train.py --arch mobilenetv2 --img_size 128 --epochs 15

Each run saves:
    ../models/baseline/small_cnn_128.keras        (if --arch small_cnn)
    ../models/baseline/mobilenetv2_128.keras       (if --arch mobilenetv2)
    ../results/benchmarks/<arch>_<img_size>_history.json   (training curves)

Then run evaluate.py to get accuracy/precision/recall/F1/confusion matrix
on the held-out TEST set (never used during training), and quantize.py to
produce the INT8 TFLite model for ESP32-CAM deployment.
"""

import argparse
import json
import os
import time
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models

from config import CLASS_NAMES, NUM_CLASSES, DEFAULT_IMG_SIZE, BATCH_SIZE, SEED, DATA_DIR, MODELS_DIR, RESULTS_DIR


def load_datasets(data_dir: str, img_size: int, batch_size: int):
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        seed=SEED,
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        seed=SEED,
        shuffle=False,
    )

    # Normalize to [0,1]. Kept as a visible pipeline step (not baked silently
    # into the model) so it's obvious what preprocessing the ESP32-CAM side
    # must also replicate before running inference.
    normalize = layers.Rescaling(1.0 / 255)
    train_ds = train_ds.map(lambda x, y: (normalize(x), y))
    val_ds = val_ds.map(lambda x, y: (normalize(x), y))

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds


def build_small_cnn(img_size: int, num_classes: int):
    """Small custom CNN — the 'baseline' model (Model A in the brief)."""
    model = models.Sequential([
        layers.Input(shape=(img_size, img_size, 3)),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),

        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ], name="small_cnn")
    return model


def build_mobilenetv2(img_size: int, num_classes: int):
    """Transfer learning from ImageNet-pretrained MobileNetV2 (Model B in the brief)."""
    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False  # freeze for initial training; fine-tuning is a later optimization

    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.08)(x)
    # MobileNetV2 expects [-1, 1] inputs; our pipeline already rescaled to [0,1] above,
    # so convert here to keep the two architectures' input contracts explicit and separate.
    x = layers.Rescaling(2.0, offset=-1.0)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="mobilenetv2")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["small_cnn", "mobilenetv2"], default="small_cnn")
    parser.add_argument("--img_size", type=int, default=DEFAULT_IMG_SIZE,
                         help="Try 96 or 128 to compare, per project brief Module C")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--data_dir", type=str, default=DATA_DIR)
    args = parser.parse_args()

    print(f"=== Training {args.arch} @ {args.img_size}x{args.img_size} ===")
    print(f"Classes: {CLASS_NAMES}")

    train_ds, val_ds = load_datasets(args.data_dir, args.img_size, args.batch_size)

    if args.arch == "small_cnn":
        model = build_small_cnn(args.img_size, NUM_CLASSES)
    else:
        model = build_mobilenetv2(args.img_size, NUM_CLASSES)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    start = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )
    elapsed = time.time() - start
    print(f"\nTraining finished in {elapsed:.1f}s")

    # ---- Save model ----
    out_dir = Path(MODELS_DIR) / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{args.arch}_{args.img_size}.keras"
    model.save(model_path)
    print(f"Saved model to {model_path}")

    # ---- Save training history + basic run metadata (for the results table) ----
    results_dir = Path(RESULTS_DIR) / "benchmarks"
    results_dir.mkdir(parents=True, exist_ok=True)
    history_path = results_dir / f"{args.arch}_{args.img_size}_history.json"

    model_size_bytes = os.path.getsize(model_path) if model_path.is_file() else _dir_size(model_path)

    record = {
        "arch": args.arch,
        "img_size": args.img_size,
        "epochs_run": len(history.history["loss"]),
        "train_time_sec": round(elapsed, 1),
        "final_val_accuracy": round(float(history.history["val_accuracy"][-1]), 4),
        "best_val_accuracy": round(float(max(history.history["val_accuracy"])), 4),
        "model_size_bytes": model_size_bytes,
        "model_size_mb": round(model_size_bytes / (1024 * 1024), 2),
        "history": {k: [round(float(v), 4) for v in vals] for k, vals in history.history.items()},
    }
    with open(history_path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"Saved training history to {history_path}")

    print(f"\nBest val_accuracy: {record['best_val_accuracy']:.4f}")
    print(f"Model size: {record['model_size_mb']} MB")
    print("\nNext: python evaluate.py --model_path " + str(model_path))


def _dir_size(path: Path) -> int:
    total = 0
    for p in Path(path).rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


if __name__ == "__main__":
    main()
