"""
detect_mask_video.py
======================
Real-time face mask classification from a webcam stream.

Pipeline (per frame):
1. Detect faces quickly using a Haar cascade on a *downscaled* grayscale image (speed).
2. Map bounding boxes back to full-resolution coordinates (accuracy of ROI crop).
3. Classify each face ROI with the trained CNN (batched ``predict`` for throughput).
4. Draw overlays (color-coded boxes, label + confidence, FPS, running stats).
5. Append structured rows to ``detections_log.csv`` for later auditing.

The prediction logic is written explicitly so it is easy to explain in a viva:
softmax outputs two class probabilities; we compare them and take the argmax as the label.
"""

from __future__ import annotations

import csv
import sys
import typing
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from keras_model_load import load_mask_model

# ---------------------------------------------------------------------------
# Paths (script-relative, works no matter the current working directory)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "model" / "mask_detector.h5"
HAAR_PATH = SCRIPT_DIR / "haarcascades" / "haarcascade_frontalface_default.xml"
LOG_PATH = SCRIPT_DIR / "detections_log.csv"

# Model input matches training
ROI_SIZE = (224, 224)

# FPS target: Haar is expensive at full resolution; detect on a smaller grayscale pyramid.
DETECT_SCALE = 0.55
# Haar parameters (OpenCV): trade off false positives vs missed faces
SCALE_FACTOR = 1.1
MIN_NEIGHBORS = 5
MIN_FACE_SIZE = (60, 60)

# BGR colors (OpenCV uses BGR ordering)
COLOR_MASK = (0, 255, 0)  # green
COLOR_NO_MASK = (0, 0, 255)  # red


def resolve_haar_path() -> str:
    """
    Locate the Haar cascade XML, preferring the project copy but falling back to OpenCV's install.

    Why:
        Bundling the XML makes the project self-contained; the fallback prevents hard failures
        if the file is missing but OpenCV is installed correctly.

    Returns:
        A filesystem path string suitable for ``cv2.CascadeClassifier``.

    Raises:
        FileNotFoundError: If neither location provides a readable cascade file.
    """
    if HAAR_PATH.is_file():
        return str(HAAR_PATH)
    try:
        alt = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if alt.is_file():
            return str(alt)
    except Exception:
        pass
    raise FileNotFoundError(
        f"Haar cascade not found at {HAAR_PATH} and OpenCV data path is unavailable."
    )


def load_mask_model(model_path: Path):
    """
    Load the trained Keras model used for mask vs. no-mask classification.

    Args:
        model_path: Path to ``mask_detector.h5``.

    Returns:
        A Keras model in inference mode.

    Raises:
        FileNotFoundError: If the file does not exist.
        OSError: If loading fails (corrupt file, version mismatch, etc.).
    """
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}\nTrain first: python train_model.py"
        )
    return load_mask_model(model_path)


def preprocess_face_roi(bgr_roi: np.ndarray) -> np.ndarray:
    """
    Convert a BGR face crop into the model's expected RGB normalized tensor with batch dimension.

    Args:
        bgr_roi: Face region from OpenCV (BGR uint8).

    Returns:
        float32 array shaped (1, 224, 224, 3) with values in [0, 1].
    """
    # Resize with area interpolation: better for downscaling than default nearest-neighbor
    rgb = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, ROI_SIZE, interpolation=cv2.INTER_AREA).astype("float32") / 255.0
    # Batch dimension: CNN expects NCHW-like batch in channels-last format: (N, H, W, C)
    return np.expand_dims(rgb, axis=0)


def predict_mask_batch(model, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run batched inference and return probabilities + derived labels/confidences.

    Prediction logic (THIS is what you explain in the viva):
        - The final layer is softmax, producing ``p(mask)`` and ``p(no_mask)`` that sum to 1.
        - We label as "Mask" if ``p(mask) > p(no_mask)`` (equivalently: argmax over classes).
        - Confidence is ``max(p)`` expressed as a percentage (human-readable certainty).

    Args:
        model: Loaded Keras classifier.
        batch: float32 tensor shaped (N, 224, 224, 3).

    Returns:
        probs: (N, 2) softmax probabilities [p_mask, p_no_mask].
        labels: (N,) bool-like array True if Mask else False (for drawing / logging).
        confidences: (N,) floats in [0, 100] representing max class probability as percent.
    """
    # ``verbose=0`` avoids spamming the console each frame (critical for FPS).
    probs = model.predict(batch, verbose=0)
    # Class 0 == Mask, class 1 == No Mask (must match training label mapping)
    p_mask = probs[:, 0]
    p_no_mask = probs[:, 1]
    # Per spec: "Mask" if mask_prob > no_mask_prob else "No Mask"
    is_mask = p_mask > p_no_mask
    # Confidence: winning class probability
    win_prob = np.where(is_mask, p_mask, p_no_mask)
    confidences = (win_prob * 100.0).astype("float32")
    return probs, is_mask, confidences


def init_detection_log(log_path: Path) -> tuple[csv.writer, typing.TextIO]:
    """
    Prepare a CSV writer for detection events (creates header if file is new).

    Args:
        log_path: CSV output path.

    Returns:
        Tuple of ``(csv_writer, open_file_handle)``. The caller must close the handle on shutdown.
    """
    new_file = not log_path.is_file()
    log_f = open(log_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(log_f)
    if new_file:
        # Timestamped audit trail: useful for debugging false positives in real conditions
        writer.writerow(["timestamp_iso", "frame_index", "face_index", "label", "p_mask", "p_no_mask", "confidence_pct"])
    return writer, log_f


def draw_hud(
    frame: np.ndarray,
    fps: float,
    frame_index: int,
    faces_in_frame: int,
    total_mask: int,
    total_no_mask: int,
) -> None:
    """
    Draw FPS (top-left) and simple running statistics on the frame (in-place).

    Why:
        During demos, FPS confirms the pipeline is real-time; counters help sanity-check behavior.
    """
    h, w = frame.shape[:2]
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Frame: {frame_index} | Faces: {faces_in_frame} | Mask: {total_mask} | NoMask: {total_no_mask}",
        (10, min(h - 12, 58)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )


def run_webcam_loop() -> int:
    """
    Main capture/classify loop: opens camera 0, processes frames until 'q' is pressed.

    Returns:
        Exit code (0 on clean shutdown).
    """
    try:
        model = load_mask_model(MODEL_PATH)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"[ERROR] Failed to load model: {exc}", file=sys.stderr)
        return 1

    try:
        haar_xml = resolve_haar_path()
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    face_cascade = cv2.CascadeClassifier(haar_xml)
    if face_cascade.empty():
        print("[ERROR] CascadeClassifier failed to load (empty()).", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam (cv2.VideoCapture(0)).", file=sys.stderr)
        return 1

    # Prefer a typical HD setting if supported (may fail silently on some drivers)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    writer, log_file = init_detection_log(LOG_PATH)

    frame_index = 0
    total_mask = 0
    total_no_mask = 0

    # FPS smoothing: exponential moving average reduces jitter in the displayed number
    fps_smooth = 0.0
    prev_time = time.perf_counter()

    print("Press 'q' to quit. Logging detections to:", LOG_PATH)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[WARN] Frame grab failed; exiting.", file=sys.stderr)
                break

            frame_index += 1

            # --- FPS update (measured end-to-end for this loop iteration) ---
            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-6, (now - prev_time))
            prev_time = now
            fps_smooth = 0.9 * fps_smooth + 0.1 * inst_fps

            gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Downscale for faster face detection; map rectangles back to full-res afterwards
            small = cv2.resize(gray_full, (0, 0), fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA)
            inv = 1.0 / DETECT_SCALE
            min_size_small = (int(MIN_FACE_SIZE[0] * DETECT_SCALE), int(MIN_FACE_SIZE[1] * DETECT_SCALE))
            faces = face_cascade.detectMultiScale(
                small,
                scaleFactor=SCALE_FACTOR,
                minNeighbors=MIN_NEIGHBORS,
                minSize=min_size_small,
            )

            crops: list[np.ndarray] = []
            meta: list[tuple[int, int, int, int]] = []

            for (x, y, w, h) in faces:
                # Map from scaled detection coordinates to full-resolution ROI coordinates
                x1 = int(x * inv)
                y1 = int(y * inv)
                x2 = int((x + w) * inv)
                y2 = int((y + h) * inv)
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1] - 1, x2)
                y2 = min(frame.shape[0] - 1, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                roi = frame[y1:y2, x1:x2]
                if roi.size == 0:
                    continue
                crops.append(preprocess_face_roi(roi))
                meta.append((x1, y1, x2, y2))

            faces_in_frame = len(meta)

            if faces_in_frame == 0:
                draw_hud(frame, fps_smooth, frame_index, 0, total_mask, total_no_mask)
                cv2.imshow("MaskGuard - Real-Time (press q to quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                continue

            # Batch all ROIs into one tensor (N,224,224,3): much faster than N separate predicts
            batch = np.concatenate(crops, axis=0)
            probs, is_mask, confidences = predict_mask_batch(model, batch)

            ts = datetime.now().isoformat(timespec="milliseconds")

            for i in range(faces_in_frame):
                x1, y1, x2, y2 = meta[i]
                mask_here = bool(is_mask[i])
                label = "Mask" if mask_here else "No Mask"
                conf = float(confidences[i])

                if mask_here:
                    total_mask += 1
                    color = COLOR_MASK
                else:
                    total_no_mask += 1
                    color = COLOR_NO_MASK

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Label + confidence above the box (offset slightly so text stays visible)
                text = f"{label} {conf:.1f}%"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                ty = max(0, y1 - 8)
                cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 6, ty + 4), color, -1)
                cv2.putText(frame, text, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

                # Log event (one row per face per frame; throttle not applied to preserve audit fidelity)
                writer.writerow(
                    [
                        ts,
                        frame_index,
                        i,
                        label,
                        f"{float(probs[i, 0]):.6f}",
                        f"{float(probs[i, 1]):.6f}",
                        f"{conf:.2f}",
                    ]
                )

            # Periodic flush: balances durability vs disk overhead on Windows
            if frame_index % 15 == 0:
                log_file.flush()

            draw_hud(frame, fps_smooth, frame_index, faces_in_frame, total_mask, total_no_mask)
            cv2.imshow("MaskGuard - Real-Time (press q to quit)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        log_file.flush()
        log_file.close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


def main() -> int:
    """Entry point: runs the webcam loop."""
    return run_webcam_loop()


if __name__ == "__main__":
    raise SystemExit(main())
