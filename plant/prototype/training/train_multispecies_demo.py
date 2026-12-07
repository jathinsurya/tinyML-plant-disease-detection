"""Train a separate, small-sample crop/disease demo using the existing backbone."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models


HERE = Path(__file__).resolve().parent
PROTOTYPE_DIR = HERE.parent
CONFIG_PATH = HERE / "multispecies_demo_classes.json"
SAMPLE_DIR = HERE / "dataset" / "multispecies_demo"
BACKBONE_PATH = PROTOTYPE_DIR / "models" / "baseline" / "mobilenetv2_96.keras"
MODEL_DIR = PROTOTYPE_DIR / "models" / "experimental"
RESULTS_DIR = PROTOTYPE_DIR / "results"
IMG_SIZE = 96
SEED = 42


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_counts(directory, class_names):
    return {
        name: sum(
            1 for path in (directory / name).iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        for name in class_names
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch_size must be positive")

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    classes = config["classes"]
    class_names = [item["folder"] for item in classes]
    train_dir = SAMPLE_DIR / "train"
    test_dir = SAMPLE_DIR / "test"
    expected_train = {
        item["folder"]: item["samples"] - item["test_samples"] for item in classes
    }
    expected_test = {item["folder"]: item["test_samples"] for item in classes}
    actual_train = image_counts(train_dir, class_names)
    actual_test = image_counts(test_dir, class_names)
    if actual_train != expected_train or actual_test != expected_test:
        raise RuntimeError(
            f"Sample split does not match configuration: train={actual_train}, "
            f"test={actual_test}"
        )
    if not BACKBONE_PATH.is_file():
        raise FileNotFoundError(f"Existing MobileNetV2 model not found: {BACKBONE_PATH}")

    original_hash = sha256_file(BACKBONE_PATH)
    source_model = tf.keras.models.load_model(BACKBONE_PATH, compile=False)
    backbone = source_model.get_layer("mobilenetv2_1.00_96")
    backbone.trainable = False

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=args.batch_size,
        seed=SEED,
        shuffle=True,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=args.batch_size,
        shuffle=False,
    )
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0)(inputs)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.08)(x)
    x = layers.Rescaling(2.0, offset=-1.0)(x)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(len(class_names), activation="softmax", name="disease")(x)
    model = models.Model(inputs, outputs, name="multispecies_demo")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    train_class_counts = Counter(
        index
        for index, name in enumerate(class_names)
        for _ in range(actual_train[name])
    )
    total_train = sum(train_class_counts.values())
    class_weights = {
        index: total_train / (len(class_names) * count)
        for index, count in train_class_counts.items()
    }
    history = model.fit(
        train_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="loss", patience=4, restore_best_weights=True
            )
        ],
        verbose=2,
    )

    correct = Counter()
    totals = Counter()
    confusion = {name: Counter() for name in class_names}
    for images, labels in test_ds:
        scores = model.predict(images, verbose=0)
        expected_indices = tf.argmax(labels, axis=1).numpy()
        predicted_indices = scores.argmax(axis=1)
        for expected, predicted in zip(expected_indices, predicted_indices):
            expected_name = class_names[int(expected)]
            predicted_name = class_names[int(predicted)]
            totals[expected_name] += 1
            correct[expected_name] += int(expected == predicted)
            confusion[expected_name][predicted_name] += 1

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "multispecies_demo.keras"
    labels_path = MODEL_DIR / "multispecies_demo_classes.json"
    model.save(model_path)
    labels_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    if sha256_file(BACKBONE_PATH) != original_hash:
        raise RuntimeError("The original Tomato backbone file changed during demo training.")

    sample_count = sum(int(value) for value in totals.values())
    metrics = {
        "model": model_path.name,
        "purpose": "experimental crop-and-disease demo; not validated for field use",
        "training_images": sum(int(value) for value in actual_train.values()),
        "official_test_images": sample_count,
        "species_training_images": {
            species: sum(
                int(actual_train[item["folder"]])
                for item in classes if item["species"] == species
            )
            for species in sorted({item["species"] for item in classes})
        },
        "accuracy": round(sum(int(value) for value in correct.values()) / sample_count, 4),
        "per_class": {
            name: {
                "samples": int(totals[name]),
                "correct": int(correct[name]),
                "accuracy": (
                    round(int(correct[name]) / int(totals[name]), 4)
                    if totals[name] else None
                ),
                "confusion": {
                    predicted: int(count)
                    for predicted, count in confusion[name].items()
                },
            }
            for name in class_names
        },
        "epochs_run": len(history.history["loss"]),
        "original_tomato_model_sha256": original_hash,
        "original_tomato_model_unchanged": True,
        "test_source": "PlantVillage official color_test split",
    }
    accuracy_dir = RESULTS_DIR / "accuracy"
    benchmark_dir = RESULTS_DIR / "benchmarks"
    accuracy_dir.mkdir(parents=True, exist_ok=True)
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    (accuracy_dir / "multispecies_demo_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (benchmark_dir / "multispecies_demo_training.json").write_text(
        json.dumps(
            {
                "epochs_run": len(history.history["loss"]),
                "training_history": {
                    key: [round(float(value), 4) for value in values]
                    for key, values in history.history.items()
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved separate experimental model to {model_path}")


if __name__ == "__main__":
    main()
