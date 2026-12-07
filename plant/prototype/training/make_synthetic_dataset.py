"""
NOT part of the deliverable pipeline — this is only a smoke test helper
to verify prepare_dataset.py / train.py / evaluate.py / quantize.py all
work end-to-end without needing a real internet-downloaded dataset.

It generates a small set of synthetic "leaf-like" images per class,
colored so the classes are actually visually distinguishable (green vs
brown vs spotted), directly into the dataset/split/ layout so it can
skip prepare_dataset.py and go straight to train.py.

Run once before testing the pipeline:
    python make_synthetic_dataset.py
"""

import random
from pathlib import Path
from PIL import Image, ImageDraw

CLASSES = {
    "Healthy":      (60, 150, 60),
    "Early_Blight": (150, 110, 40),
    "Late_Blight":  (90, 70, 50),
    "Leaf_Mold":    (140, 140, 60),
}

OUT_DIR = Path("dataset/split")
IMAGES_PER_CLASS = {"train": 40, "val": 10, "test": 10}
IMG_SIZE = 160


def make_image(base_color, seed):
    random.seed(seed)
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), base_color)
    draw = ImageDraw.Draw(img)
    # add some random spots/noise so images within a class aren't identical
    for _ in range(random.randint(3, 12)):
        x, y = random.randint(0, IMG_SIZE), random.randint(0, IMG_SIZE)
        r = random.randint(3, 12)
        jitter = tuple(max(0, min(255, c + random.randint(-30, 30))) for c in base_color)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=jitter)
    return img


def main():
    if OUT_DIR.exists():
        import shutil
        shutil.rmtree(OUT_DIR)

    for split, count in IMAGES_PER_CLASS.items():
        for class_name, color in CLASSES.items():
            class_dir = OUT_DIR / split / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                img = make_image(color, seed=hash((split, class_name, i)) % 10000)
                img.save(class_dir / f"{class_name}_{i}.jpg", quality=90)

    print(f"Synthetic dataset written to {OUT_DIR}")
    for split, count in IMAGES_PER_CLASS.items():
        print(f"  {split}: {count} images x {len(CLASSES)} classes = {count * len(CLASSES)} total")


if __name__ == "__main__":
    main()
