"""
Shared inference logic for CLI scripts and the Flask API.

Keeps Haar + CNN prediction in one place so the web UI and ``detect_mask_image.py``
use the same label rules and preprocessing.
"""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from keras_model_load import load_mask_model


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "model" / "mask_detector.h5"
HAAR_PATH = SCRIPT_DIR / "haarcascades" / "haarcascade_frontalface_default.xml"
ROI_SIZE = (224, 224)

_model = None
_cascade = None
_lock = threading.Lock()


def resolve_haar_path() -> str:
    """Return path to Haar XML (project copy or OpenCV package data)."""
    if HAAR_PATH.is_file():
        return str(HAAR_PATH)
    alt = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if alt.is_file():
        return str(alt)
    raise FileNotFoundError(f"Haar cascade not found. Expected: {HAAR_PATH}")


def get_model():
    """Lazy-load the Keras model once (thread-safe)."""
    global _model
    with _lock:
        if _model is None:
            if not MODEL_PATH.is_file():
                raise FileNotFoundError(
                    f"Model not found: {MODEL_PATH}. Train with: python train_model.py"
                )
            _model = load_mask_model(MODEL_PATH)
        return _model


def get_cascade():
    """Lazy-load Haar cascade once."""
    global _cascade
    with _lock:
        if _cascade is None:
            path = resolve_haar_path()
            _cascade = cv2.CascadeClassifier(path)
            if _cascade.empty():
                raise RuntimeError("Failed to load Haar cascade classifier.")
        return _cascade


def preprocess_face_roi(bgr_roi: np.ndarray) -> np.ndarray:
    """BGR face crop -> (1,224,224,3) float32 [0,1]."""
    rgb = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, ROI_SIZE, interpolation=cv2.INTER_AREA).astype("float32") / 255.0
    return np.expand_dims(rgb, axis=0)


def predict_bgr(bgr: np.ndarray) -> dict:
    """
    Run face detection + mask classifier on a BGR image (OpenCV default).

    Returns:
        dict with keys: ``ok`` (bool), ``width``, ``height``, ``faces`` (list of dicts),
        and optionally ``error`` (str) when model/cascade cannot load.
    """
    h, w = bgr.shape[:2]
    out: dict = {"ok": True, "width": int(w), "height": int(h), "faces": []}

    try:
        model = get_model()
        cascade = get_cascade()
    except (FileNotFoundError, RuntimeError) as exc:
        return {"ok": False, "error": str(exc), "width": int(w), "height": int(h), "faces": []}

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    crops: list[np.ndarray] = []
    rects: list[tuple[int, int, int, int]] = []
    for (x, y, fw, fh) in faces:
        x1, y1, x2, y2 = int(x), int(y), int(x + fw), int(y + fh)
        roi = bgr[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        crops.append(preprocess_face_roi(roi))
        rects.append((x1, y1, x2, y2))

    if not crops:
        return out

    batch = np.concatenate(crops, axis=0)
    with _lock:
        probs = model.predict(batch, verbose=0)

    face_list: list[dict] = []
    for i, (x1, y1, x2, y2) in enumerate(rects):
        p_mask = float(probs[i, 0])
        p_no = float(probs[i, 1])
        is_mask = p_mask > p_no
        label = "Mask" if is_mask else "No Mask"
        conf = (p_mask * 100.0) if is_mask else (p_no * 100.0)
        face_list.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "label": label,
                "confidence": round(conf, 2),
                "is_mask": is_mask,
                "p_mask": round(p_mask, 6),
                "p_no_mask": round(p_no, 6),
            }
        )

    out["faces"] = face_list
    return out
