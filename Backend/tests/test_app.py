import importlib
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image


app_module = importlib.import_module("Backend.app")


class _Input:
    name = "images"


class _DummySession:
    def __init__(self, mode: str):
        self.mode = mode
        self.calls = 0

    def get_inputs(self):
        return [_Input()]

    def run(self, _outputs, _inputs):
        self.calls += 1
        if self.mode == "presence_mango":
            return [np.asarray([[5.0, -5.0]], dtype=np.float32)]
        if self.mode == "presence_non_mango":
            return [np.asarray([[-5.0, 5.0]], dtype=np.float32)]
        return [np.asarray([[0.7, 0.1, 0.08, 0.05, 0.04, 0.03]], dtype=np.float32)]


@pytest.fixture
def client():
    app_module.app.state.presence_session = _DummySession("presence_mango")
    app_module.app.state.presence_threshold = 0.8
    app_module.app.state.inference_session = _DummySession("classifier")
    app_module.app.state.class_names = {
        0: "Alphanso",
        1: "bangenpally",
        2: "kesar",
        3: "malgoa",
        4: "malika",
        5: "totapuri",
    }
    return TestClient(app_module.app)


def _image_upload() -> tuple[str, bytes, str]:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color=(200, 80, 20)).save(buffer, format="JPEG")
    return "fruit.jpg", buffer.getvalue(), "image/jpeg"


def test_rejects_non_mango_without_running_variety_classifier(client):
    presence = client.app.state.presence_session
    presence.mode = "presence_non_mango"

    response = client.post("/predict", files={"file": _image_upload()})

    assert response.status_code == 200
    assert response.json() == {
        "detected": False,
        "predictions": [],
        "annotated_image": None,
        "message": "No mango detected. Please upload a valid mango fruit image.",
    }
    assert client.app.state.inference_session.calls == 0


def test_classifies_only_after_presence_gate_accepts(client):
    response = client.post("/predict", files={"file": _image_upload()})

    assert response.status_code == 200
    result = response.json()
    assert result["detected"] is True
    assert result["predictions"][0]["variety"] == "Alphanso"
    assert client.app.state.inference_session.calls == 1


def test_health_requires_both_inference_models(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["models"] == {
        "mango_presence": True,
        "variety_classifier": True,
    }

    client.app.state.presence_session = None
    response = client.get("/health")
    assert response.status_code == 503
    client.app.state.presence_session = _DummySession("presence_mango")
    client.app.state.inference_session = None
    assert client.get("/health").status_code == 503


def test_missing_presence_model_keeps_health_unready_and_predict_fails_closed(monkeypatch):
    def missing_presence_model():
        raise FileNotFoundError("missing presence model")

    monkeypatch.setattr(app_module, "_create_presence_session", missing_presence_model)
    monkeypatch.setattr(
        app_module,
        "_create_inference_session",
        lambda: (
            _DummySession("classifier"),
            {0: "Alphanso", 1: "bangenpally", 2: "kesar", 3: "malgoa", 4: "malika", 5: "totapuri"},
        ),
    )
    with TestClient(app_module.app) as unready_client:
        health = unready_client.get("/health")
        prediction = unready_client.post("/predict", files={"file": _image_upload()})

    assert health.status_code == 503
    assert health.json()["detail"]["models"]["mango_presence"] is False
    assert prediction.status_code == 503


def test_invalid_and_oversized_uploads_are_rejected(client):
    empty = client.post(
        "/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert empty.status_code == 400

    invalid = client.post(
        "/predict",
        files={"file": ("invalid.jpg", b"not an image", "image/jpeg")},
    )
    assert invalid.status_code == 400

    oversized = client.post(
        "/predict",
        files={
            "file": (
                "oversized.jpg",
                b"x" * (app_module.MAX_UPLOAD_BYTES + 1),
                "image/jpeg",
            )
        },
    )
    assert oversized.status_code == 413


def test_large_valid_upload_is_reduced_before_rgb_conversion():
    buffer = io.BytesIO()
    Image.new("RGB", (5000, 4000), color=(100, 180, 60)).save(
        buffer,
        format="JPEG",
        quality=85,
    )
    upload = app_module.UploadFile(
        filename="large.jpg",
        file=io.BytesIO(buffer.getvalue()),
    )

    image = app_module._load_upload(upload)

    assert max(image.size) <= app_module.MAX_IMAGE_WORKING_SIDE
    image.close()


def test_busy_prediction_capacity_returns_retryable_status(client, monkeypatch):
    monkeypatch.setattr(app_module, "PREDICTION_LOCK_WAIT_SECONDS", 0)
    app_module.PREDICTION_LOCK.acquire()
    try:
        response = client.post("/predict", files={"file": _image_upload()})
    finally:
        app_module.PREDICTION_LOCK.release()

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "2"
