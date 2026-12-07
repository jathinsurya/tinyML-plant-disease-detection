"""Evaluate the existing classifier on the separate PlantDoc test subset."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from classifier import is_using_real_model, predict_with_species


def normalize_label(label):
    return label.replace("_", " ").strip().casefold()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("dataset/external_validation/PlantDoc"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("../results/accuracy/plantdoc_external_validation.json"),
    )
    args = parser.parse_args()
    if not is_using_real_model():
        raise RuntimeError("External evaluation requires the real TFLite model.")

    manifest_path = args.dataset_dir / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"PlantDoc manifest not found: {manifest_path}")

    totals = defaultdict(int)
    correct = defaultdict(int)
    predictions = defaultdict(int)
    confidences = defaultdict(float)
    count = 0
    with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
        for row in csv.DictReader(manifest_file):
            image_path = args.dataset_dir / row["path"]
            if not image_path.is_file():
                raise FileNotFoundError(f"PlantDoc image missing: {image_path}")
            species, predicted_disease, confidence = predict_with_species(str(image_path))
            if species != row["species"]:
                raise RuntimeError(
                    f"Model species {species!r} does not match PlantDoc species "
                    f"{row['species']!r} for {image_path.name}"
                )
            expected_disease = row["disease"]
            normalized_expected = normalize_label(expected_disease)
            totals[expected_disease] += 1
            correct[expected_disease] += (
                normalize_label(predicted_disease) == normalized_expected
            )
            predictions[predicted_disease] += 1
            confidences[expected_disease] += confidence
            count += 1

    if not count:
        raise RuntimeError("PlantDoc manifest contains no evaluation images.")

    report = {
        "dataset": "PlantDoc test subset",
        "note": (
            "Small external evaluation only; incompatible and ambiguous labels "
            "were excluded. Not used for training or model selection."
        ),
        "samples": count,
        "accuracy": round(sum(correct.values()) / count, 4),
        "per_class": {
            disease: {
                "samples": total,
                "correct": correct[disease],
                "accuracy": round(correct[disease] / total, 4),
                "mean_confidence": round(confidences[disease] / total, 4),
            }
            for disease, total in sorted(totals.items())
        },
        "predicted_class_counts": dict(sorted(predictions.items())),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
