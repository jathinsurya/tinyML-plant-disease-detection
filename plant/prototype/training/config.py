"""
Shared configuration for the training pipeline.
Keep this as the single source of truth so train.py, evaluate.py, and
quantize.py all agree on class names, image size, etc.
"""

CLASS_NAMES = ["Healthy", "Early_Blight", "Late_Blight", "Leaf_Mold"]
NUM_CLASSES = len(CLASS_NAMES)

# Input resolution. Project brief calls for testing 96x96 vs 128x128 —
# 128x128 is the default; pass --img_size 96 to train.py to compare.
DEFAULT_IMG_SIZE = 128

BATCH_SIZE = 32
SEED = 42

DATA_DIR = "dataset/split"       # output of prepare_dataset.py
MODELS_DIR = "../models"         # matches repo structure: models/baseline, models/optimized, models/quantized
RESULTS_DIR = "../results"
