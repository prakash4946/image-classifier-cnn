"""Train the numpy CNN head vs. raw-pixel baseline; write results.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data import CLASSES, augment, generate_dataset, train_test_split
from src.model import RawPixelBaseline, ShapeCNN


def per_class_accuracy(model, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    preds = model.predict(X)
    return {
        name: round(float((preds[y == i] == i).mean()), 4)
        for i, name in enumerate(CLASSES)
    }


def main() -> dict:
    X, y = generate_dataset(n_per_class=400, seed=42)
    X_train, y_train, X_test, y_test = train_test_split(X, y)

    # Augment training data only (shifts/flips); test stays untouched.
    X_aug, y_aug = augment(X_train, y_train)
    X_train_full = np.concatenate([X_train, X_aug])
    y_train_full = np.concatenate([y_train, y_aug])

    cnn = ShapeCNN().fit_head(X_train_full, y_train_full)
    cnn_no_aug = ShapeCNN().fit_head(X_train, y_train)
    baseline = RawPixelBaseline().fit(X_train_full, y_train_full)

    results = {
        "data": "synthetic 16x16 shape images (circle/square/triangle/cross), seed=42",
        "n_train_before_augmentation": int(len(y_train)),
        "n_train_after_augmentation": int(len(y_train_full)),
        "n_test": int(len(y_test)),
        "model": (
            "numpy CNN forward pass: conv(8x3x3)->ReLU->maxpool x2, "
            "fixed filters, softmax head trained by gradient descent"
        ),
        "cnn_test_accuracy": round(cnn.accuracy(X_test, y_test), 4),
        "cnn_test_accuracy_without_augmentation": round(
            cnn_no_aug.accuracy(X_test, y_test), 4
        ),
        "raw_pixel_baseline_test_accuracy": round(
            baseline.accuracy(X_test, y_test), 4
        ),
        "cnn_per_class_accuracy": per_class_accuracy(cnn, X_test, y_test),
        "final_training_loss": round(cnn.loss_history[-1], 4),
        "note": "src/torch_model.py is optional and was NOT run (no torch here)",
    }
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
