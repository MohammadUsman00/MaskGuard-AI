"""
Smoke tests for Flask API (no browser, no webcam).

Run from the repository root:
    pip install pytest
    pytest tests/ -v
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest

# Import app with package directory on path
import sys

FD = Path(__file__).resolve().parent.parent
if str(FD) not in sys.path:
    sys.path.insert(0, str(FD))

from api_server import app  # noqa: E402


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health_returns_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    j = r.get_json()
    assert j["status"] == "ok"
    assert "model_file_present" in j
    assert "ui_html_present" in j


def test_index_serves_or_404_when_html_missing(client):
    r = client.get("/")
    assert r.status_code in (200, 404)


def test_predict_missing_field_400(client):
    r = client.post("/api/predict")
    assert r.status_code == 400
    j = r.get_json()
    assert j.get("ok") is False


def test_predict_invalid_bytes_400(client):
    r = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(b"not a jpeg"), "frame.jpg")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400


@pytest.mark.skipif(
    not (FD / "model" / "mask_detector.h5").is_file(),
    reason="Train first to create model/mask_detector.h5 (loads TensorFlow — slow)",
)
def test_predict_valid_blank_jpeg(client):
    """Decodable image with no face: API should return 200 and ok true, empty faces."""
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", blank)
    assert ok
    data = buf.tobytes()

    r = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(data), "frame.jpg")},
        content_type="multipart/form-data",
    )
    assert r.status_code in (200, 503)
    j = r.get_json()
    assert "ok" in j
    assert "faces" in j
    assert isinstance(j["faces"], list)
    if j["ok"]:
        assert j["faces"] == []
