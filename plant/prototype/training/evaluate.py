"""
Module J — Performance Evaluation
------------------------------------
Evaluates a trained model on the held-out TEST set (never seen during
training or validation) — per the project brief's explicit requirement:
"Do not evaluate the model only on training images."

Produces:
    - Accuracy, Precision, Recall, F1-score (per-class + macro average)
    - Confusion matrix (printed + saved as PNG)
    - results/accuracy/<model_name>_metrics.json
    - results/confusion_matrix/<model_name>_confusion_matrix.png

Usage:
    python evaluate.py --model_path ../models/baseline/small_cnn_128.keras --img_size 128
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
)
import matplotlib
matplotlib.use("Agg")  # no display needed, just save PNG
import matplotlib.pyplot as plt

from config import CLASS_NAMES, DATA_DIR, RESULTS_DIR


def load_test_set(data_dir: str, img_size: int, batch_size: int = 32):
    test_dir = f"{data_dir}/test"
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        shuffle=False,  # keep order so predictions line up with labels
    )
    normalize = tf.keras.layers.Rescaling(1.0 / 255)
    test_ds_norm = test_ds.map(lambda x, y: (normalize(x), y))
    return test_ds_norm


def plot_confusion_matrix(cm, class_names, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Test Set")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--data_dir", type=str, default=DATA_DIR)
    args = parser.parse_args()

    model_path = Path(args.model_path)
    model_name = model_path.stem  # e.g. "small_cnn_128"

    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path)

    print(f"Loading TEST set from {args.data_dir}/test (held-out, not used in training)")
    test_ds = load_test_set(args.data_dir, args.img_size)

    y_true = []
    y_pred = []
    confidences = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))
        confidences.extend(np.max(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(CLASS_NAMES)), zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASS_NAMES)))

    print("\n=== Test Set Results ===")
    print(f"Overall Accuracy: {acc:.4f}")
    print(f"Macro Precision:  {macro_precision:.4f}")
    print(f"Macro Recall:     {macro_recall:.4f}")
    print(f"Macro F1-score:   {macro_f1:.4f}")
    print(f"Mean confidence on test set: {np.mean(confidences):.4f}")
    print()
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    print("Confusion matrix (rows=actual, cols=predicted):")
    print(f"{'':>15}" + "".join(f"{c:>14}" for c in CLASS_NAMES))
    for i, row in enumerate(cm):
        print(f"{CLASS_NAMES[i]:>15}" + "".join(f"{v:>14}" for v in row))

    # ---- Save results ----
    acc_dir = Path(RESULTS_DIR) / "accuracy"
    cm_dir = Path(RESULTS_DIR) / "confusion_matrix"
    acc_dir.mkdir(parents=True, exist_ok=True)
    cm_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "model_name": model_name,
        "model_path": str(model_path),
        "test_set_size": int(len(y_true)),
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(macro_precision), 4),
        "macro_recall": round(float(macro_recall), 4),
        "macro_f1": round(float(macro_f1), 4),
        "mean_confidence": round(float(np.mean(confidences)), 4),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
            for i in range(len(CLASS_NAMES))
        },
        "confusion_matrix": cm.tolist(),
    }

    metrics_path = acc_dir / f"{model_name}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics to {metrics_path}")

    cm_path = cm_dir / f"{model_name}_confusion_matrix.png"
    plot_confusion_matrix(cm, CLASS_NAMES, cm_path)
    print(f"Saved confusion matrix plot to {cm_path}")


if __name__ == "__main__":
    main()
