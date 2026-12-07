"""Download only label-compatible PlantDoc test images for external validation."""

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


TREE_URL = (
    "https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/"
    "git/trees/master?recursive=1"
)
RAW_BASE = "https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/master/"
PLANTDOC_LABELS = {
    "Tomato Early blight leaf": "Early_Blight",
    "Tomato leaf late blight": "Late_Blight",
    "Tomato mold leaf": "Leaf_Mold",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def fetch_json(url):
    request = Request(url, headers={"User-Agent": "plant-disease-external-validation"})
    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("dataset/external_validation/PlantDoc"),
    )
    args = parser.parse_args()

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.out_dir}. Choose another --out_dir."
        )

    tree = fetch_json(TREE_URL)
    if tree.get("truncated"):
        raise RuntimeError("GitHub file listing was truncated; no files were downloaded.")
    files = tree.get("tree", [])
    selections = []
    for source_label, disease in PLANTDOC_LABELS.items():
        prefix = f"test/{source_label}/"
        matches = [
            item["path"]
            for item in files
            if item.get("type") == "blob"
            and item.get("path", "").startswith(prefix)
            and Path(item["path"]).suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not matches:
            raise RuntimeError(f"No PlantDoc test images found for {source_label}.")
        selections.extend((source_label, disease, path) for path in matches)

    manifest_path = args.out_dir / "manifest.csv"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow(["species", "disease", "source_label", "source_split", "path"])
        for source_label, disease, source_path in selections:
            filename = Path(source_path).name
            destination = (
                args.out_dir / "test" / "Tomato" / disease / filename
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            url = RAW_BASE + quote(source_path, safe="/")
            request = Request(url, headers={"User-Agent": "plant-disease-external-validation"})
            with urlopen(request, timeout=60) as response:
                destination.write_bytes(response.read())
            writer.writerow(
                ["Tomato", disease, source_label, "test", destination.relative_to(args.out_dir)]
            )

    attribution = args.out_dir / "ATTRIBUTION.txt"
    attribution.write_text(
        "PlantDoc dataset by Singh et al. (2020), CC BY 4.0.\n"
        "Source: https://github.com/pratikkayal/PlantDoc-Dataset\n"
        "Only PlantDoc test images with clearly corresponding Tomato Early Blight, "
        "Late Blight, or Leaf Mold labels are included here.\n"
        "This external validation data is not merged into PlantVillage and is not "
        "used for training or model selection. Ambiguous labels are excluded.\n",
        encoding="utf-8",
    )
    print(f"Downloaded {len(selections)} PlantDoc test images to {args.out_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
