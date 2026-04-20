"""
detect_mask_image.py
======================
Run mask vs. no-mask classification on a single image file.

This mirrors the real-time pipeline:
1. Detect faces with Haar cascades.
2. Classify each face ROI with the trained CNN.
3. Save an annotated image next to the working directory with an ``output_`` prefix.

Usage:
    python detect_mask_image.py path/to/image.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from keras_model_load import load_mask_model

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "model" / "mask_detector.h5"
HAAR_PATH = SCRIPT_DIR / "haarcascades" / "haarcascade_frontalface_default.xml"
ROI_SIZE = (224, 224)


def resolve_haar_path() -> str:
    """
    Resolve the Haar cascade XML path (project copy first, then OpenCV package data).

    Returns:
        Path string for ``cv2.CascadeClassifier``.

    Raises:
        FileNotFoundError: If no cascade can be located.
    """
    if HAAR_PATH.is_file():
        return str(HAAR_PATH)
    alt = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if alt.is_file():
        return str(alt)
    raise FileNotFoundError(f"Haar cascade not found. Expected: {HAAR_PATH}")


def load_mask_model(model_path: Path):
    """
    Load the trained Keras model from disk.

    Args:
        model_path: Path to ``mask_detector.h5``.

    Returns:
        Loaded Keras model.

    Raises:
        FileNotFoundError: If missing.
    """
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}. Train with: python train_model.py")
    return load_mask_model(model_path)


def preprocess_face_roi(bgr_roi: np.ndarray) -> np.ndarray:
    """
    Prepare a single face ROI tensor for the classifier (RGB normalized + batch dim).

    Args:
        bgr_roi: Cropped face region in BGR uint8.

    Returns:
        float32 tensor shaped (1, 224, 224, 3).
    """
    rgb = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, ROI_SIZE, interpolation=cv2.INTER_AREA).astype("float32") / 255.0
    return np.expand_dims(rgb, axis=0)


def predict_for_batch(model, batch: np.ndarray) -> tuple[list[str], list[float], np.ndarray]:
    """
    Convert softmax outputs into labels and confidences for each face in the batch.

    Args:
        model: Loaded classifier.
        batch: (N,224,224,3) float32.

    Returns:
        labels: Human-readable strings ("Mask"/"No Mask").
        confidences: Percent values for the predicted class.
        probs: Raw softmax probabilities (N,2).
    """
    probs = model.predict(batch, verbose=0)
    labels: list[str] = []
    confidences: list[float] = []
    for i in range(probs.shape[0]):
        p_mask = float(probs[i, 0])
        p_no = float(probs[i, 1])
        # Same rule as video: Mask if mask probability exceeds no-mask probability
        if p_mask > p_no:
            labels.append("Mask")
            confidences.append(p_mask * 100.0)
        else:
            labels.append("No Mask")
            confidences.append(p_no * 100.0)
    return labels, confidences, probs


def annotate_image(
    bgr: np.ndarray,
    face_rects: list[tuple[int, int, int, int]],
    labels: list[str],
    confidences: list[float],
) -> np.ndarray:
    """
    Draw bounding boxes and overlay text for each detected face.

    Args:
        bgr: Original BGR image (modified copy returned).
        face_rects: List of (x1,y1,x2,y2) in pixel coordinates.
        labels: Predicted labels per face.
        confidences: Confidence percent per face.

    Returns:
        Annotated image (BGR uint8).
    """
    out = bgr.copy()
    color_mask = (0, 255, 0)
    color_no = (0, 0, 255)
    for rect, lab, conf in zip(face_rects, labels, confidences):
        x1, y1, x2, y2 = rect
        color = color_mask if lab == "Mask" else color_no
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = f"{lab} {conf:.1f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        ty = max(0, y1 - 8)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), color, -1)
        cv2.putText(out, text, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def build_output_path(input_path: Path) -> Path:
    """
    Create an output filename ``output_<original_stem>.jpg`` in the current working directory.

    Why cwd:
        Makes it obvious where outputs land when students run the script from a terminal anywhere.

    Args:
        input_path: Input image path.

    Returns:
        Destination path for the annotated JPEG.
    """
    return Path.cwd() / f"output_{input_path.stem}.jpg"


def run_single_image(image_path: Path) -> int:
    """
    End-to-end single-image inference.

    Args:
        image_path: Path to an image file.

    Returns:
        Exit code (0 success).
    """
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        model = load_mask_model(MODEL_PATH)
        haar = resolve_haar_path()
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    cascade = cv2.CascadeClassifier(haar)
    if cascade.empty():
        print("[ERROR] Failed to load Haar cascade.", file=sys.stderr)
        return 1

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        print(f"[ERROR] Could not read image: {image_path}", file=sys.stderr)
        return 1

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )

    if len(faces) == 0:
        print("No faces detected. Saving original copy with no boxes.")
        out_path = build_output_path(image_path)
        cv2.imwrite(str(out_path), bgr)
        print(f"Saved: {out_path}")
        return 0

    crops: list[np.ndarray] = []
    rects: list[tuple[int, int, int, int]] = []
    for (x, y, w, h) in faces:
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        roi = bgr[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        crops.append(preprocess_face_roi(roi))
        rects.append((x1, y1, x2, y2))

    if not crops:
        print("Faces detected but ROIs were empty after cropping.")
        return 1

    batch = np.concatenate(crops, axis=0)
    labels, confidences, probs = predict_for_batch(model, batch)

    for i, lab in enumerate(labels):
        print(f"Face {i}: {lab} (confidence {confidences[i]:.2f}%)")
        print(f"  p(mask)={probs[i,0]:.6f} p(no_mask)={probs[i,1]:.6f}")

    annotated = annotate_image(bgr, rects, labels, confidences)
    out_path = build_output_path(image_path)
    cv2.imwrite(str(out_path), annotated)
    print(f"\nSaved annotated image to: {out_path}")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    """
    Parse CLI arguments.

    Args:
        argv: Argument vector (excluding program name).

    Returns:
        Parsed namespace with ``image`` path.
    """
    p = argparse.ArgumentParser(description="Face mask detection on a single image.")
    p.add_argument("image", type=str, help="Path to input image (.jpg/.png/...)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    image_path = Path(args.image).expanduser().resolve()
    try:
        return run_single_image(image_path)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
