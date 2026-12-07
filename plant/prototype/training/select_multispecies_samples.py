"""Download 20 official PlantVillage samples per new crop for demo training."""

import argparse
import csv
import json
import random
from io import BytesIO
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen

from PIL import Image


MANIFEST_URL = (
    "https://huggingface.co/datasets/mohanty/PlantVillage/"
    "resolve/main/splits/color_{split}.txt"
)
RAW_BASE = (
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/"
    "master/"
)
CONFIG_PATH = Path(__file__).with_name("multispecies_demo_classes.json")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def fetch_text(url):
    request = Request(url, headers={"User-Agent": "plant-disease-demo-sampler"})
    with urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8").splitlines()


def fetch_image(path):
    url = RAW_BASE + quote(path, safe="/")
    request = Request(url, headers={"User-Agent": "plant-disease-demo-sampler"})
    with urlopen(request, timeout=60) as response:
        data = response.read()
    if not data:
        raise RuntimeError(f"Downloaded empty image: {url}")
    with Image.open(BytesIO(data)) as image:
        image.verify()
    return data, url


def matching_paths(manifest, source_folder):
    return [
        line.strip()
        for line in manifest
        if len(PurePosixPath(line.strip()).parts) >= 2
        and PurePosixPath(line.strip()).parts[-2] == source_folder
        and Path(line.strip()).suffix.lower() in IMAGE_EXTENSIONS
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, default=Path("dataset/multispecies_demo"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.out_dir}. Choose another --out_dir."
        )

    classes = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["classes"]
    manifests = {split: fetch_text(MANIFEST_URL.format(split=split)) for split in ("train", "test")}
    rng = random.Random(args.seed)
    selections = []
    species_totals = {}

    for item in classes:
        train_paths = matching_paths(manifests["train"], item["source_folder"])
        test_paths = matching_paths(manifests["test"], item["source_folder"])
        train_count = item["samples"] - item["test_samples"]
        if len(train_paths) < train_count or len(test_paths) < item["test_samples"]:
            raise RuntimeError(
                f"Insufficient official split images for {item['source_folder']}: "
                f"train={len(train_paths)}, test={len(test_paths)}"
            )
        rng.shuffle(train_paths)
        rng.shuffle(test_paths)
        for split, paths in (
            ("train", train_paths[:train_count]),
            ("test", test_paths[:item["test_samples"]]),
        ):
            for source_path in paths:
                image_data, url = fetch_image(source_path)
                selections.append((item, split, source_path, image_data, url))
        species_totals[item["species"]] = (
            species_totals.get(item["species"], 0) + item["samples"]
        )

    if set(species_totals.values()) != {20}:
        raise RuntimeError(f"Expected 20 images per crop, got {species_totals}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow(
            ["species", "disease", "class_folder", "split", "source_split", "source_path", "source_url"]
        )
        for item, split, source_path, image_data, url in selections:
            destination = args.out_dir / split / item["folder"] / Path(source_path).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(image_data)
            writer.writerow(
                [
                    item["species"], item["disease"], item["folder"],
                    split, split, source_path, url,
                ]
            )

    (args.out_dir / "ATTRIBUTION.txt").write_text(
        "PlantVillage dataset by Mohanty, Hughes, and Salathé (2016).\n"
        "Source: https://github.com/spMohanty/PlantVillage-Dataset\n"
        "Official leaf-grouped train/test manifests: "
        "https://huggingface.co/datasets/mohanty/PlantVillage\n"
        "This 60-image subset is for a small experimental demo and is not "
        "representative of field performance.\n",
        encoding="utf-8",
    )
    print(f"Downloaded {len(selections)} images: {species_totals}")
    print(f"Split: {manifest_path}")
    print("Selected train images only from the official train split and evaluation images only from official test.")


if __name__ == "__main__":
    main()
