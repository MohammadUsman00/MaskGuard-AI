"""
evaluate_model.py
==================
Offline evaluation for the trained mask classifier.

What this script produces (for reports / vivas):
- Confusion matrix heatmap (saved as ``confusion_matrix.png``)
- Overall accuracy plus precision/recall/F1 (macro + per-class via classification_report)

Data handling:
    We reload images using the same folder layout and the same random seed as ``train_model.py``
    so the 80/20 split is reproducible and comparable to training-time validation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from keras_model_load import load_mask_model
from tensorflow.keras.utils import to_categorical

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR / "dataset"
WITH_MASK_DIR = DATASET_DIR / "with_mask"
WITHOUT_MASK_DIR = DATASET_DIR / "without_mask"
MODEL_PATH = SCRIPT_DIR / "model" / "mask_detector.h5"
OUT_MATRIX = SCRIPT_DIR / "confusion_matrix.png"

IMG_SIZE = (224, 224)
RANDOM_STATE = 42
BS = 32


def load_image_dataset() -> tuple[np.ndarray, np.ndarray]:
    """
    Load dataset the same way as training (resize to 224x224, normalize, int labels {0,1}).

    Returns:
        x: float32 array (N,224,224,3) in [0,1]
        y_int: int32 labels (0 mask, 1 no mask)

    Raises:
        FileNotFoundError: If folders are missing/empty or no readable images.
    """
    import cv2

    if not WITH_MASK_DIR.is_dir() or not WITHOUT_MASK_DIR.is_dir():
        raise FileNotFoundError(f"Dataset folders not found under {DATASET_DIR}")

    images: list[np.ndarray] = []
    labels: list[int] = []

    for path in sorted(WITH_MASK_DIR.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
        images.append(rgb.astype("float32") / 255.0)
        labels.append(0)

    for path in sorted(WITHOUT_MASK_DIR.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
        images.append(rgb.astype("float32") / 255.0)
        labels.append(1)

    if not images:
        raise FileNotFoundError("No readable images found for evaluation.")

    return np.stack(images, axis=0), np.asarray(labels, dtype="int32")


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], save_path: Path) -> None:
    """
    Render a seaborn heatmap for the confusion matrix and save to disk.

    Args:
        cm: Square confusion matrix counts.
        class_names: Axis labels (same order as sklearn's positive label ordering).
        save_path: Output PNG path.
    """
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
    )
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.title("Confusion Matrix - Mask Detector")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def print_aggregate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """
    Print accuracy, precision, recall, and F1 (macro-averaged).

    Args:
        y_true: Ground truth integer labels.
        y_pred: Predicted integer labels.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print("\n=== Aggregate metrics (test split) ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f} (macro)")
    print(f"Recall:    {rec:.4f} (macro)")
    print(f"F1-score:  {f1:.4f} (macro)")
    print("\n=== Detailed classification report ===")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Mask (0)", "No Mask (1)"],
            digits=4,
            zero_division=0,
        )
    )


def main() -> int:
    """
    Load model + dataset, reproduce the train/test split, evaluate, save confusion matrix.

    Returns:
        Exit code (0 success).
    """
    try:
        x, y_int = load_image_dataset()
    except FileNotFoundError as exc:
        print(f"[ERROR] Dataset issue: {exc}", file=sys.stderr)
        return 1

    if not MODEL_PATH.is_file():
        print(f"[ERROR] Model not found: {MODEL_PATH}", file=sys.stderr)
        return 1

    try:
        model = load_mask_model(MODEL_PATH)
    except OSError as exc:
        print(f"[ERROR] Failed to load model: {exc}", file=sys.stderr)
        return 1

    y_oh = to_categorical(y_int, num_classes=2)
    try:
        _, x_test, _, y_test = train_test_split(
            x,
            y_oh,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y_int,
        )
    except ValueError as exc:
        print(f"[ERROR] Split failed (need enough samples per class): {exc}", file=sys.stderr)
        return 1

    y_true = np.argmax(y_test, axis=1)
    y_pred = np.argmax(model.predict(x_test, batch_size=BS, verbose=0), axis=1)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plot_confusion_matrix(cm, class_names=["Mask", "No Mask"], save_path=OUT_MATRIX)
    print_aggregate_metrics(y_true, y_pred)
    print(f"\nSaved confusion matrix plot to: {OUT_MATRIX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
