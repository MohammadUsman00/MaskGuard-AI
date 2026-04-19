# Real-Time Face Mask Detection

Production-style mini-project for **binary classification** of face regions: **Mask** vs. **No Mask**. It includes training a small CNN in Keras, evaluating with a confusion matrix, inference from CLI, and a **browser UI** served by Flask that posts webcam frames to `/api/predict`.

## Project layout

```text
MaskGuard-AI/
├── dataset/
│   ├── with_mask/
│   └── without_mask/
├── model/
│   └── mask_detector.h5      # produced by training
├── haarcascades/
│   └── haarcascade_frontalface_default.xml
├── web/
│   └── index.html            # bundled web UI (served by api_server — not file://)
├── train_model.py
├── detect_mask_video.py      # OpenCV window only (no browser)
├── detect_mask_image.py
├── evaluate_model.py
├── api_server.py             # Flask + auto-opens browser
├── inference_backend.py
├── image_codec.py
├── tests/
│   └── test_smoke.py
├── requirements.txt
├── training_plot.png
├── confusion_matrix.png
└── detections_log.csv
```

## How it works (high level)

1. **Training** reads images from two folders, resizes to **224×224**, normalizes to **[0, 1]**, softmax head: **0 = Mask**, **1 = No Mask**.
2. **Inference** (CLI or API): Haar cascade → face crops → CNN; label = larger softmax probability; confidence = winning class × 100%.
3. **Web UI**: browser captures JPEG frames → `POST /api/predict` with field **`image`** → JSON with **`faces`** array → canvas draws boxes (same coordinates as image pixels).

## UI ↔ backend alignment

| Client (``web/index.html``) | Server (``api_server.py``) |
|--------------------------------------|-----------------------------|
| Same-origin `fetch` to ``/api/predict`` | Multipart form field name **`image`** (JPEG blob) |
| Expects JSON with ``faces[]`` and ``x1,y1,x2,y2, label, confidence, is_mask`` | Returns exactly that from ``inference_backend.predict_bgr`` |
| ``API_BASE = ''`` (relative URLs) | Page must be served from Flask at ``http://127.0.0.1:5000/`` |

**What breaks if misused**

- Opening `web/index.html` as **`file://`** → `fetch` to the API fails (browser security / wrong origin).
- **No trained model** → API returns **503** with `ok: false` and `error`; UI shows the error text in the status line.
- **Wrong field name** (not `image`) → **400** from `/api/predict`.
- **CLI scripts** (`detect_mask_video.py`, `detect_mask_image.py`) do **not** use Flask; they load the model directly and still work if the API is not running.

## Install dependencies

```bash
cd MaskGuard-AI
pip install -r requirements.txt
```

**Note:** TensorFlow wheels depend on Python version and OS. See the [TensorFlow install guide](https://www.tensorflow.org/install).

## Download the dataset

### Option A — Kaggle “Face Mask Detection”

1. Download from Kaggle (search **Face Mask Detection**).
2. Unzip and copy images into `dataset/with_mask/` and `dataset/without_mask/` (map folder names to masked vs. not masked).

### Option B — RMFD

1. Obtain RMFD per its license.
2. Place files into `dataset/with_mask/` and `dataset/without_mask/`.

**Tip:** use consistent face framing and roughly balanced classes.

## Train the model

```bash
python train_model.py
```

**Outputs:** `model/mask_detector.h5`, `training_plot.png`, and `classification_report` in the console.

### Optional: MobileNetV2

See the commented block in `train_model.py` for `build_mobilenet_transfer_model(...)`.

## Web UI (HTML + Flask API)

The UI lives at **`web/index.html`** inside this folder. Run the server and use the URL it prints (your browser opens automatically).

1. Train so `model/mask_detector.h5` exists.
2. From `MaskGuard-AI/`:

```bash
python api_server.py
```

Optional: `python api_server.py --no-browser` (no auto-open), `python api_server.py --port 8080`.

3. Click **Start camera & API**. Frames POST to `/api/predict`; overlays use the JSON `faces` list.

**Why not open `web/index.html` as `file://`?** Browsers block `fetch()` from `file://` to `http://localhost`, and the **Keras model runs in Python**, not inside a bare HTML file.

**Health check:** `http://127.0.0.1:5000/health` — reports whether `mask_detector.h5` and `web/index.html` are present.

**API contract (``POST /api/predict``)**

- **Request:** `multipart/form-data`, field **`image`** (JPEG/PNG bytes).
- **Response (200):** `{ "ok": true, "width": int, "height": int, "faces": [ { "x1","y1","x2","y2","label","confidence","is_mask","p_mask","p_no_mask" } ] }`
- **Response (200, no faces):** `{ "ok": true, "faces": [] }`
- **Response (503):** `{ "ok": false, "error": "...", "faces": [] }` — e.g. missing model or Haar cascade.
- **Response (400):** bad or empty upload.

## Run real-time detection (OpenCV window)

```bash
python detect_mask_video.py
```

Press **`q`** to quit. Logs to `detections_log.csv`.

## Run single-image detection

```bash
python detect_mask_image.py path\to\your\image.jpg
```

**Output:** `output_<original_name>.jpg` in the **current working directory**.

## Evaluate the saved model

```bash
python evaluate_model.py
```

Prints metrics and saves `confusion_matrix.png`.

## Tests

From `MaskGuard-AI/`:

```bash
pytest tests/ -v
```

- **Fast tests** (no TensorFlow): `/health`, `/` index, `/api/predict` validation errors.
- **Integration test** `test_predict_valid_blank_jpeg` runs **only if** `model/mask_detector.h5` exists (loads TensorFlow + model — slower). If the model is absent, that test is **skipped**.

## Model architecture (baseline CNN) — ASCII

```text
Input RGB image (224 x 224 x 3)
        |
        v
+---------------------------+
| Conv2D 32, 3x3, relu, same|
| BatchNorm                 |
| MaxPool 2x2               |
+---------------------------+
        |
        v
+---------------------------+
| Conv2D 64, 3x3, relu, same|
| BatchNorm                 |
| MaxPool 2x2               |
+---------------------------+
        |
        v
+---------------------------+
| Conv2D 128, 3x3, relu,same|
| BatchNorm                 |
| MaxPool 2x2               |
+---------------------------+
        |
        v
+---------------------------+
| Flatten                   |
| Dense 128 + relu          |
| Dropout 0.5               |
| Dense 2 + softmax         |  --> [p(mask), p(no_mask)]
+---------------------------+
```

## Performance metrics achieved

Fill in after your own runs:

| Metric (test split) | Your value |
|--------------------|------------|
| Accuracy           |            |
| F1 (macro)         |            |

## Deployment: can this go on Vercel?

**Short answer: not as a single all-in-one deploy.** Vercel is optimized for **serverless functions**, **static frontends**, and **short-lived** requests. This stack needs:

- **TensorFlow** (large dependencies, long cold starts),
- **OpenCV** (native binaries),
- **Long-running** Flask (or repeated heavy inference per request),

which exceed typical **serverless size limits**, **timeouts**, and **memory** on Vercel. A **Python serverless function** on Vercel that loads `mask_detector.h5` on each cold start is usually **too slow and fragile** for real-time webcam frames.

**Practical options**

| Approach | Notes |
|----------|--------|
| **Vercel (frontend only)** | Deploy contents of **`web/`** (e.g. `index.html` + assets) on Vercel; host the API elsewhere. Point `API_BASE` in the JS to your API URL and add **CORS** on Flask (not enabled by default for cross-origin). |
| **Single container** | **Dockerfile** running `api_server.py` + ship `model/`; deploy on Cloud Run, Render, etc. |
| **Hugging Face Spaces / Streamlit Cloud** | Good for demos; different wiring than Flask. |

If you want **Vercel + separate API**, the next step is: **enable CORS** on Flask for your API origin and set **`API_BASE`** in the HTML to the public API URL (instead of `''`).

## Troubleshooting

- **`FileNotFoundError` (dataset):** add images to both class folders (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`).
- **`FileNotFoundError` (model):** run `python train_model.py` first.
- **Web UI grey / “Cannot reach API”:** run `python api_server.py` first; use the URL it prints. Do not open `web/index.html` via `file://`.
- **Webcam not opening:** grant camera permission; try another browser.
- **`detect_mask_video` camera index:** edit `cv2.VideoCapture(0)` to `1` or `2` if needed.

## License and credits

- **Haar cascade:** OpenCV’s `haarcascade_frontalface_default.xml` (bundled under `haarcascades/`).
- **Datasets:** follow RMFD / Kaggle license terms.

## GitHub and large files

The trained weights file `model/mask_detector.h5` is often **over 100 MB**. GitHub rejects single blobs above **100 MB**, so you cannot push that file in a normal commit unless you use **[Git Large File Storage (LFS)](https://git-lfs.github.com/)** or host the weights elsewhere (e.g. a release attachment, Google Drive, Hugging Face Hub).

This repository’s `.gitignore` excludes **`.venv/`**, **`dataset/`**, **`model/*.h5`**, caches, and common IDE folders so clones stay small. After cloning, run `pip install -r requirements.txt`, add data under `dataset/`, then `python train_model.py` to recreate `model/mask_detector.h5`.
