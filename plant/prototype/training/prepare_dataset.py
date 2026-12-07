"""
Module A — Dataset Preparation
--------------------------------
Takes a folder of class-labeled leaf images and produces a clean
train/val/test split, ready for train.py.

EXPECTED INPUT LAYOUT (what you'll have after downloading PlantVillage):

    dataset/raw/
        Tomato___healthy/
            img001.jpg
            img002.jpg
            ...
        Tomato___Early_blight/
            img001.jpg
            ...
        Tomato___Late_blight/
            ...
        Tomato___Leaf_Mold/
            ...

Get the dataset from:
    https://www.kaggle.com/datasets/emmarex/plantdisease
    (or the PlantVillage GitHub mirror: https://github.com/spMohanty/PlantVillage-Dataset)

Download it, unzip, and either rename the class folders to match CLASS_MAP
below or edit CLASS_MAP to match the folder names you actually got.

OUTPUT LAYOUT (what this script produces):

    dataset/split/
        train/Healthy/...        (70%)
        train/Early_Blight/...
        train/Late_Blight/...
        train/Leaf_Mold/...
        val/Healthy/...          (15%)
        ...
        test/Healthy/...         (15%)
        ...

train.py reads directly from dataset/split/.

Usage:
    python prepare_dataset.py --raw_dir dataset/raw --out_dir dataset/split
"""

import argparse
import os
import random
import shutil
from pathlib import Path

# Map from whatever the raw folder is named -> our clean class name.
# Edit the LEFT side if your downloaded folder names differ.
CLASS_MAP = {
    "Tomato___healthy": "Healthy",
    "Tomato___Early_blight": "Early_Blight",
    "Tomato___Late_blight": "Late_Blight",
    "Tomato___Leaf_Mold": "Leaf_Mold",
}

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def collect_images(raw_dir: Path):
    """Returns dict: clean_class_name -> list of image file paths."""
    class_to_files = {}
    for raw_name, clean_name in CLASS_MAP.items():
        folder = raw_dir / raw_name
        if not folder.exists():
            print(f"  WARNING: expected folder not found: {folder} (skipping {clean_name})")
            continue
        files = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        ]
        class_to_files[clean_name] = files
        print(f"  Found {len(files)} images for class '{clean_name}'")
    return class_to_files


def split_and_copy(class_to_files, out_dir: Path, seed: int = 42):
    random.seed(seed)
    summary = {}

    for clean_name, files in class_to_files.items():
        files = files[:]  # copy
        random.shuffle(files)

        n = len(files)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        # remainder goes to test, avoids rounding losses

        train_files = files[:n_train]
        val_files = files[n_train:n_train + n_val]
        test_files = files[n_train + n_val:]

        for split_name, split_files in [("train", train_files), ("val", val_files), ("test", test_files)]:
            dest_dir = out_dir / split_name / clean_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src in split_files:
                shutil.copy2(src, dest_dir / src.name)

        summary[clean_name] = {
            "total": n,
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files),
        }

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default="dataset/raw",
                         help="Folder containing one subfolder per class (raw PlantVillage layout)")
    parser.add_argument("--out_dir", type=str, default="dataset/split",
                         help="Where to write train/val/test split")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    if not raw_dir.exists():
        print(f"ERROR: raw_dir '{raw_dir}' does not exist.")
        print("Download PlantVillage (tomato subset) and point --raw_dir at it. See docstring at top of this file.")
        return

    if out_dir.exists():
        print(f"Output dir '{out_dir}' already exists — removing old split first.")
        shutil.rmtree(out_dir)

    print(f"Scanning {raw_dir} ...")
    class_to_files = collect_images(raw_dir)

    if not class_to_files:
        print("ERROR: no matching class folders found. Check CLASS_MAP in this script against your raw folder names.")
        return

    print(f"\nSplitting {TRAIN_RATIO:.0%}/{VAL_RATIO:.0%}/{TEST_RATIO:.0%} and copying to {out_dir} ...")
    summary = split_and_copy(class_to_files, out_dir, seed=args.seed)

    print("\n=== Dataset Split Summary ===")
    print(f"{'Class':<15}{'Total':>8}{'Train':>8}{'Val':>8}{'Test':>8}")
    for clean_name, counts in summary.items():
        print(f"{clean_name:<15}{counts['total']:>8}{counts['train']:>8}{counts['val']:>8}{counts['test']:>8}")

    print(f"\nDone. Split dataset written to: {out_dir}")
    print("Next: python train.py --data_dir " + str(out_dir))


if __name__ == "__main__":
    main()
