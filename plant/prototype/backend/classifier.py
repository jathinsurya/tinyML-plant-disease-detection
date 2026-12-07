"""TFLite classifier using the repository's existing four-class Tomato model."""

import os
from PIL import Image

CLASS_MAPPING = (
    ("Tomato", "Healthy"),
    ("Tomato", "Early Blight"),
    ("Tomato", "Late Blight"),
    ("Tomato", "Leaf Mold"),
)
CLASSES = [disease for _, disease in CLASS_MAPPING]

# Confidence threshold from the project design (Module E)
CONFIDENCE_THRESHOLD = 0.80

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "plant_disease_int8.tflite")
MODEL_INPUT_SIZE = 96  # fallback used only when no model metadata is available

_interpreter = None
_input_details = None
_output_details = None
_USING_REAL_MODEL = False
_MODEL_LOAD_ERROR = None


def _try_load_model():
    global _interpreter, _input_details, _output_details, _USING_REAL_MODEL
    global _MODEL_LOAD_ERROR, MODEL_INPUT_SIZE

    if not os.path.isfile(MODEL_PATH):
        _MODEL_LOAD_ERROR = f"Trained model not found at {MODEL_PATH}"
        print(f"[classifier] {_MODEL_LOAD_ERROR}; predictions are disabled.")
        return

    try:
        try:
            import tflite_runtime.interpreter as tflite
        except ImportError:
            import tensorflow.lite as tflite  # full TF also exposes this

        _interpreter = tflite.Interpreter(model_path=MODEL_PATH)
        _interpreter.allocate_tensors()
        _input_details = _interpreter.get_input_details()[0]
        _output_details = _interpreter.get_output_details()[0]
        input_shape = _input_details["shape"]
        if len(input_shape) == 4 and input_shape[1] == input_shape[2]:
            MODEL_INPUT_SIZE = int(input_shape[1])
        _USING_REAL_MODEL = True
        _MODEL_LOAD_ERROR = None
        print(f"[classifier] Loaded real TFLite model from {MODEL_PATH}")
    except Exception as e:
        _MODEL_LOAD_ERROR = f"Failed to load trained TFLite model: {e}"
        print(f"[classifier] {_MODEL_LOAD_ERROR}; predictions are disabled.")
        _interpreter = None
        _USING_REAL_MODEL = False


_try_load_model()


def is_using_real_model() -> bool:
    return _USING_REAL_MODEL


def predict(image_path: str):
    """
    Main entry point used by app.py. Returns (disease: str, confidence: float).
    """
    _, disease, confidence = predict_with_species(image_path)
    return disease, confidence


def predict_with_species(image_path: str):
    """Returns the model-mapped (species, disease, confidence) prediction."""
    if not _USING_REAL_MODEL:
        raise RuntimeError(_MODEL_LOAD_ERROR or "Trained model is unavailable.")
    return _predict_tflite_with_species(image_path)


def _predict_tflite_with_species(image_path: str):
    import numpy as np

    img = Image.open(image_path).convert("RGB").resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE))
    img_float = np.array(img, dtype=np.float32) / 255.0

    in_scale, in_zero_point = _input_details["quantization"]
    out_scale, out_zero_point = _output_details["quantization"]

    # Quantize input to INT8 using the model's own calibrated scale/zero-point
    # (these come from quantize.py's representative_dataset calibration)
    img_int8 = (img_float / in_scale + in_zero_point).astype(np.int8)
    img_int8 = np.expand_dims(img_int8, axis=0)

    _interpreter.set_tensor(_input_details["index"], img_int8)
    _interpreter.invoke()
    output = _interpreter.get_tensor(_output_details["index"])[0]

    # Dequantize output back to float probabilities
    output_float = (output.astype(np.float32) - out_zero_point) * out_scale

    class_idx = int(np.argmax(output_float))
    if class_idx >= len(CLASS_MAPPING):
        raise RuntimeError(
            f"Model returned class index {class_idx}, but only "
            f"{len(CLASS_MAPPING)} labels are configured."
        )
    confidence = float(output_float[class_idx])
    confidence = max(0.0, min(1.0, confidence))

    species, disease = CLASS_MAPPING[class_idx]
    return species, disease, confidence
