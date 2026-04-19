"""
train_model.py
================
End-to-end CNN training script for binary face mask classification (Mask vs. No Mask).

Pipeline overview:
1. Load labeled images from folder structure under ``dataset/``.
2. Resize, normalize, and one-hot encode targets.
3. Split into stratified train/test sets (80/20).
4. Apply on-the-fly augmentation during training via ``ImageDataGenerator``.
5. Train a small custom CNN (with an optional MobileNetV2 transfer-learning variant below).
6. Save weights, plot learning curves, and print a sklearn classification report.

This file is written for clarity during code review (e.g., college viva): every major block
states *what* happens and *why* it matters for stable training and fair evaluation.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling2D,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

# ---------------------------------------------------------------------------
# Project paths (resolve relative to this file so you can run from anywhere)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR / "dataset"
WITH_MASK_DIR = DATASET_DIR / "with_mask"
WITHOUT_MASK_DIR = DATASET_DIR / "without_mask"
MODEL_DIR = SCRIPT_DIR / "model"
MODEL_PATH = MODEL_DIR / "mask_detector.h5"
PLOT_PATH = SCRIPT_DIR / "training_plot.png"

# Training hyperparameters (tuned for small CNN on 224x224 RGB inputs)
IMG_SIZE = (224, 224)
IMG_CHANNELS = 3
EPOCHS = 25
BS = 32
RANDOM_STATE = 42


def _ensure_dataset_exists() -> None:
    """
    Verify that both class folders exist and contain at least one image.

    Raises:
        FileNotFoundError: If folders are missing or empty (fail fast with a clear message).
    """
    if not WITH_MASK_DIR.is_dir() or not WITHOUT_MASK_DIR.is_dir():
        raise FileNotFoundError(
            f"Expected dataset folders:\n  {WITH_MASK_DIR}\n  {WITHOUT_MASK_DIR}\n"
            "Create them and add images before training."
        )

    mask_imgs = list(WITH_MASK_DIR.glob("*"))
    no_mask_imgs = list(WITHOUT_MASK_DIR.glob("*"))
    # Ignore hidden files like .gitkeep
    mask_imgs = [p for p in mask_imgs if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    no_mask_imgs = [p for p in no_mask_imgs if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]

    if len(mask_imgs) == 0 or len(no_mask_imgs) == 0:
        raise FileNotFoundError(
            "Both 'with_mask' and 'without_mask' must contain at least one image "
            "(.jpg/.jpeg/.png/.bmp/.webp). Add data from RMFD or Kaggle (see README.md)."
        )


def load_image_dataset() -> tuple[np.ndarray, np.ndarray]:
    """
    Load all images from disk, resize to ``IMG_SIZE``, and scale pixel values to [0, 1].

    Why [0, 1]?
        Neural networks train more reliably when inputs are small and bounded; it also pairs
        naturally with ``ImageDataGenerator`` rescale/augmentation settings.

    Returns:
        images: float32 array of shape (N, H, W, 3) with values in [0, 1].
        labels: int32 array of shape (N,) with values {0, 1} (0 = mask, 1 = no mask).

    Note:
        Label ordering is arbitrary but must stay consistent across training *and* inference scripts.
        Here: 0 = With Mask, 1 = Without Mask (matches softmax index 0 / 1 ordering in prediction).
    """
    import cv2

    images: list[np.ndarray] = []
    labels: list[int] = []

    # Load positive class (with mask) as label 0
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

    # Load negative class (without mask) as label 1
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

    if len(images) == 0:
        raise FileNotFoundError("No readable images found after scanning dataset folders.")

    x = np.stack(images, axis=0)
    y = np.asarray(labels, dtype="int32")
    return x, y


def build_cnn_classifier(input_shape: tuple[int, int, int]) -> Sequential:
    """
    Build the assignment's baseline CNN (feature extraction + small classifier head).

    Architecture intent:
        - Stacked conv blocks learn local textures/edges (mask straps, fabric folds, skin cues).
        - BatchNorm stabilizes activations; pooling reduces spatial size and overfitting risk.
        - Dense + dropout maps learned features to two logits interpreted by softmax.

    Args:
        input_shape: (height, width, channels) for Keras input tensors.

    Returns:
        An uncompiled ``Sequential`` model.
    """
    model = Sequential(
        [
            # Block 1: low-level features
            Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=input_shape),
            BatchNormalization(),
            MaxPooling2D(pool_size=(2, 2)),
            # Block 2: mid-level features
            Conv2D(64, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D(pool_size=(2, 2)),
            # Block 3: higher-level features
            Conv2D(128, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D(pool_size=(2, 2)),
            # Classifier head
            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.5),
            # Two-way softmax: index 0 => Mask, index 1 => No Mask
            Dense(2, activation="softmax"),
        ],
        name="mask_cnn_baseline",
    )
    return model


def build_mobilenet_transfer_model(input_shape: tuple[int, int, int]):
    """
    OPTIONAL UPGRADE: MobileNetV2 backbone + lightweight classifier (transfer learning).

    Why this exists:
        - MobileNetV2 is designed for speed/efficiency on edge devices and often reaches higher
          accuracy with less manual tuning than a tiny scratch CNN.
        - We freeze the backbone initially so the new head learns quickly without destroying
          pretrained ImageNet features.

    This function is not used by default; keep it as a drop-in replacement in ``main()``.

    Args:
        input_shape: (H, W, 3). MobileNetV2 expects 3-channel input; 224x224 is typical.

    Returns:
        A compiled-ready Functional model (still compile in ``main()`` alongside the baseline).
    """
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras import Model
    from tensorflow.keras.layers import Input

    base = MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_tensor=Input(shape=input_shape),
        alpha=1.0,
    )
    # Freeze pretrained layers first (classic transfer-learning schedule)
    base.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(2, activation="softmax")(x)
    return Model(inputs=base.input, outputs=outputs, name="mask_mobilenet_transfer")


def plot_training_history(history, save_path: Path) -> None:
    """
    Plot training/validation accuracy and loss curves and save to disk.

    Why plots matter:
        - They reveal underfitting (both curves low), overfitting (train high / val low),
          and whether learning rate / augmentation is reasonable.
    """
    acc = history.history.get("accuracy") or history.history.get("acc")
    val_acc = history.history.get("val_accuracy") or history.history.get("val_acc")
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(acc, label="train_acc")
    plt.plot(val_acc, label="val_acc")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")

    plt.subplot(1, 2, 2)
    plt.plot(loss, label="train_loss")
    plt.plot(val_loss, label="val_loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def main() -> int:
    """
    Train the mask classifier, evaluate on the held-out test split, and persist artifacts.

    Returns:
        Process exit code (0 success, non-zero failure).
    """
    try:
        _ensure_dataset_exists()
        x, y_int = load_image_dataset()
    except FileNotFoundError as exc:
        print(f"[ERROR] Dataset issue: {exc}", file=sys.stderr)
        return 1

    # One-hot encode labels for softmax training: shape (N, 2)
    y = to_categorical(y_int, num_classes=2)

    # Stratified split keeps similar class balance in train vs test (important for imbalanced datasets)
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y_int,
        )
    except ValueError as exc:
        print(
            "[ERROR] train_test_split failed. You may need at least 2 samples per class "
            "for stratified splitting.",
            file=sys.stderr,
        )
        print(f"Details: {exc}", file=sys.stderr)
        return 1

    # Augmentation: improves robustness to pose/lighting/cropping without collecting infinite data
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    # Validation should reflect real evaluation; do not apply random augmentations at val time
    val_datagen = ImageDataGenerator()

    train_gen = train_datagen.flow(x_train, y_train, batch_size=BS, shuffle=True, seed=RANDOM_STATE)
    val_gen = val_datagen.flow(x_test, y_test, batch_size=BS, shuffle=False)

    input_shape = (IMG_SIZE[0], IMG_SIZE[1], IMG_CHANNELS)
    model = build_cnn_classifier(input_shape)

    # -----------------------------------------------------------------------
    # OPTIONAL: uncomment to train MobileNetV2 transfer-learning model instead
    # -----------------------------------------------------------------------
    # model = build_mobilenet_transfer_model(input_shape)
    # After a few epochs you may unfreeze part/all of MobileNet for fine-tuning (advanced).

    # Compile
    # Specification example: Adam(lr=1e-4), metrics=[accuracy]. In Keras 3 use ``learning_rate``.
    # Specification example: loss=binary_crossentropy — that pairing is standard for a *single* sigmoid
    # output. This project uses softmax with two outputs + one-hot labels, so we compile with
    # ``categorical_crossentropy`` (equivalent supervised objective for this head).
    # If you switch to Dense(1, activation="sigmoid") + integer labels {0,1}, you can use:
    #   model.compile(optimizer=Adam(learning_rate=1e-4), loss="binary_crossentropy", metrics=["accuracy"])
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    callbacks = [
        # Reduce LR when val loss stalls (helps late-epoch convergence)
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
        # Stop early if val loss stops improving (saves time + reduces overfitting)
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        # Keep best checkpoint on disk during training
        ModelCheckpoint(filepath=str(MODEL_PATH), monitor="val_loss", save_best_only=True, verbose=1),
    ]

    # Train with augmentation on the training split and clean evaluation on the test split
    # Use ceiling so the last partial batch is included (important for small datasets)
    train_steps = max(1, math.ceil(len(x_train) / BS))
    val_steps = max(1, math.ceil(len(x_test) / BS))

    history = model.fit(
        train_gen,
        steps_per_epoch=train_steps,
        validation_data=val_gen,
        validation_steps=val_steps,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # Persist final model (best weights may already exist via ModelCheckpoint)
    try:
        model.save(MODEL_PATH, save_format="h5")
    except OSError as exc:
        print(f"[ERROR] Failed to save model: {exc}", file=sys.stderr)
        return 1

    plot_training_history(history, PLOT_PATH)

    # sklearn report expects class ids, not one-hot
    y_true = np.argmax(y_test, axis=1)
    y_pred = np.argmax(model.predict(x_test, batch_size=BS, verbose=0), axis=1)
    target_names = ["Mask (class 0)", "No Mask (class 1)"]
    print("\nClassification report (test split):\n")
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4))

    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved training curves to: {PLOT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
