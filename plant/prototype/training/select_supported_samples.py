"""Select a small PlantVillage subset for the classes supported by the model."""

import argparse
import csv
import random
import shutil
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen


MANIFEST_BASE = (
    "https://huggingface.co/datasets/mohanty/PlantVillage/"
    "resolve/main/splits/color_{split}.txt"
)
SUPPORTED_CLASSES = (
    ("Tomato___healthy", "Tomato", "Healthy"),
    ("Tomato___Early_blight", "Tomato", "Early_Blight"),
    ("Tomato___Late_blight", "Tomato", "Late_Blight"),
    ("Tomato___Leaf_Mold", "Tomato", "Leaf_Mold"),
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_manifest(split):
    request = Request(
        MANIFEST_BASE.format(split=split),
        headers={"User-Agent": "plant-disease-dataset-sampler"},
    )
    with urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8").splitlines()


def local_matches(manifest, raw_dir, source_class):
    source_dir = raw_dir / source_class
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Expected PlantVillage class directory: {source_dir}")

    local_files = {
        path.name.casefold(): path
        for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    matches = []
    for line in manifest:
        parts = PurePosixPath(line.strip()).parts
        if len(parts) < 2 or parts[-2] != source_class:
            continue
        image = local_files.get(parts[-1].casefold())
        if image is not None:
            matches.append(image)
    return matches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=Path, default=Path("dataset/raw"))
    parser.add_argument("--out_dir", type=Path, default=Path("dataset/selected_samples"))
    parser.add_argument("--per_class", type=int, default=25)
    parser.add_argument("--test_per_class", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.per_class < 2 or not 1 <= args.test_per_class < args.per_class:
        parser.error("require --per_class >= 2 and 1 <= --test_per_class < --per_class")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.out_dir}. Choose another --out_dir."
        )

    train_manifest = read_manifest("train")
    test_manifest = read_manifest("test")
    rng = random.Random(args.seed)
    selections = []

    for source_class, species, disease in SUPPORTED_CLASSES:
        train_images = local_matches(train_manifest, args.raw_dir, source_class)
        test_images = local_matches(test_manifest, args.raw_dir, source_class)
        train_count = args.per_class - args.test_per_class
        if len(train_images) < train_count or len(test_images) < args.test_per_class:
            raise RuntimeError(
                f"Not enough official {source_class} samples matched locally: "
                f"train={len(train_images)}, test={len(test_images)}"
            )
        rng.shuffle(train_images)
        rng.shuffle(test_images)
        selections.extend(
            (species, disease, "train", source_class, image)
            for image in train_images[:train_count]
        )
        selections.extend(
            (species, disease, "test", source_class, image)
            for image in test_images[:args.test_per_class]
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "selection_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow(
            ["species", "disease", "split", "source_split", "source_class", "filename"]
        )
        for species, disease, split, source_class, image in selections:
            destination = (
                args.out_dir / "PlantVillage" / species / disease / split / image.name
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, destination)
            writer.writerow(
                [species, disease, split, split, source_class, image.name]
            )

    print(
        f"Selected {len(selections)} PlantVillage images "
        f"({args.per_class} per supported class; "
        f"{args.per_class - args.test_per_class} train + "
        f"{args.test_per_class} official test each)."
    )
    print(f"Output: {args.out_dir}")
    print(f"Selection manifest: {manifest_path}")
    print("PlantDoc is not included or mixed into this PlantVillage sample.")


if __name__ == "__main__":
    main()
