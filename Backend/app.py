import asyncio
import io
import json
import logging
import os
from contextlib import asynccontextmanager
from threading import Lock
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from Backend.mango_presence_model import preprocess_presence_image


LOGGER = logging.getLogger(__name__)
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PRIMARY_MODEL_PATH = os.path.join(BACKEND_DIR, "best_v2.onnx")
FALLBACK_MODEL_PATH = os.path.join(BACKEND_DIR, "best7.onnx")
PRESENCE_MODEL_PATH = os.path.join(BACKEND_DIR, "mango_presence.onnx")
MODEL_PATH = (
    PRIMARY_MODEL_PATH
    if os.path.isfile(PRIMARY_MODEL_PATH)
    else FALLBACK_MODEL_PATH
)
IMAGE_SIZE = 224
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_IMAGE_ASPECT_RATIO = 32
MAX_IMAGE_WORKING_SIDE = 512
PREDICTION_LOCK_WAIT_SECONDS = 15
PREDICTION_LOCK = Lock()
PREDICTION_REQUEST_LOCK = asyncio.Lock()


def _session_options() -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    return options


def _create_inference_session() -> tuple[ort.InferenceSession, dict[int, str]]:
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Required ONNX model not found: {MODEL_PATH}")

    session = ort.InferenceSession(
        MODEL_PATH,
        sess_options=_session_options(),
        providers=["CPUExecutionProvider"],
    )
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected ONNX Runtime providers: {session.get_providers()}")

    metadata = session.get_modelmeta().custom_metadata_map
    if metadata.get("task") != "classify":
        raise RuntimeError("The ONNX model metadata does not identify a classifier.")
    if json.loads(metadata.get("imgsz", "null")) != [IMAGE_SIZE, IMAGE_SIZE]:
        raise RuntimeError("The ONNX model input size is not 224x224.")
    raw_names = json.loads(metadata.get("names", "null"))
    if not isinstance(raw_names, dict):
        raise RuntimeError("The ONNX model does not contain class-name metadata.")
    class_names = {int(index): str(name) for index, name in raw_names.items()}

    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or inputs[0].shape != [1, 3, IMAGE_SIZE, IMAGE_SIZE]:
        raise RuntimeError("The ONNX model must have one fixed [1, 3, 224, 224] input.")
    if len(outputs) != 1 or outputs[0].shape != [1, len(class_names)]:
        raise RuntimeError("The ONNX output shape does not match the model's class metadata.")
    if sorted(class_names) != list(range(len(class_names))):
        raise RuntimeError("The ONNX model class indices must be contiguous from zero.")

    return session, class_names


def _create_presence_session() -> tuple[ort.InferenceSession, float]:
    if not os.path.isfile(PRESENCE_MODEL_PATH):
        raise FileNotFoundError(
            f"Required mango-presence ONNX model not found: {PRESENCE_MODEL_PATH}"
        )

    session = ort.InferenceSession(
        PRESENCE_MODEL_PATH,
        sess_options=_session_options(),
        providers=["CPUExecutionProvider"],
    )
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected ONNX Runtime providers: {session.get_providers()}")

    metadata = session.get_modelmeta().custom_metadata_map
    if metadata.get("task") != "mango_presence":
        raise RuntimeError("The ONNX model metadata does not identify a mango-presence classifier.")
    if metadata.get("positive_class") != "mango":
        raise RuntimeError("The ONNX model does not identify its positive class as mango.")
    if metadata.get("threshold_method") != (
        "maximize validation recall subject to the validation "
        "false-acceptance-rate limit"
    ):
        raise RuntimeError("The mango-presence model is missing validation-calibration metadata.")
    if json.loads(metadata.get("imgsz", "null")) != [224, 224]:
        raise RuntimeError("The mango-presence model input size is not 224x224.")
    if json.loads(metadata.get("class_names", "null")) != ["mango", "not_mango"]:
        raise RuntimeError("The mango-presence model classes must be mango and not_mango.")
    try:
        threshold = float(metadata["presence_threshold"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError("The mango-presence model has no valid calibrated threshold.") from exc
    if not 0.0 <= threshold <= 1.0:
        raise RuntimeError("The mango-presence threshold must be between zero and one.")
    try:
        validation_max_false_acceptance_rate = float(
            metadata["validation_max_false_acceptance_rate"]
        )
    except (KeyError, ValueError) as exc:
        raise RuntimeError(
            "The mango-presence model has no validation false-acceptance limit."
        ) from exc
    if not 0.0 <= validation_max_false_acceptance_rate < 1.0:
        raise RuntimeError("The mango-presence validation false-acceptance limit is invalid.")
    try:
        validation_metrics = json.loads(metadata["validation_metrics"])
    except (KeyError, json.JSONDecodeError) as exc:
        raise RuntimeError("The mango-presence model is missing calibration metrics.") from exc
    if (
        not isinstance(validation_metrics, dict)
        or not all(
            key in validation_metrics
            for key in (
                "precision",
                "recall",
                "f1",
                "false_acceptance_rate",
                "max_false_acceptance_rate",
            )
        )
        or not all(
            np.isfinite(float(validation_metrics[key]))
            for key in (
                "precision",
                "recall",
                "f1",
                "false_acceptance_rate",
                "max_false_acceptance_rate",
            )
        )
    ):
        raise RuntimeError("The mango-presence validation metrics are invalid.")
    if (
        float(validation_metrics["max_false_acceptance_rate"])
        != validation_max_false_acceptance_rate
        or float(validation_metrics["false_acceptance_rate"])
        > validation_max_false_acceptance_rate
    ):
        raise RuntimeError(
            "The mango-presence threshold violates its validation false-acceptance limit."
        )

    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or inputs[0].shape != [1, 3, 224, 224]:
        raise RuntimeError("The mango-presence model must have one fixed [1, 3, 224, 224] input.")
    if len(outputs) != 1 or outputs[0].shape != [1, 2]:
        raise RuntimeError("The mango-presence model must return two class logits.")
    return session, threshold


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.presence_session = None
    app.state.presence_threshold = None
    app.state.inference_session = None
    app.state.class_names = None
    app.state.model_errors = {}
    try:
        app.state.presence_session, app.state.presence_threshold = _create_presence_session()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        app.state.model_errors["mango_presence"] = str(exc)
        LOGGER.error("Mango-presence model is not ready: %s", exc)
    try:
        app.state.inference_session, app.state.class_names = _create_inference_session()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        app.state.model_errors["variety_classifier"] = str(exc)
        LOGGER.error("Variety-classification model is not ready: %s", exc)
    yield
    app.state.inference_session = None
    app.state.class_names = None
    app.state.presence_session = None
    app.state.presence_threshold = None


app = FastAPI(title="AI Based Mango Classification System", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def serialize_prediction_uploads(
    request: Request,
    call_next: RequestResponseEndpoint,
) -> Response:
    if request.method == "POST" and request.url.path == "/predict":
        async with PREDICTION_REQUEST_LOCK:
            return await call_next(request)
    return await call_next(request)


def _preprocess_image(image: Image.Image) -> np.ndarray:
    width, height = image.size
    if width < height:
        resized_size = (IMAGE_SIZE, int(IMAGE_SIZE * height / width))
    else:
        resized_size = (int(IMAGE_SIZE * width / height), IMAGE_SIZE)

    resized = image.resize(resized_size, Image.Resampling.BILINEAR)
    try:
        left = int(round((resized.width - IMAGE_SIZE) / 2.0))
        top = int(round((resized.height - IMAGE_SIZE) / 2.0))
        cropped = resized.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
        try:
            pixels = np.asarray(cropped, dtype=np.float32) / 255.0
            return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None, ...])
        finally:
            cropped.close()
    finally:
        resized.close()


def _load_upload(file: UploadFile) -> Image.Image:
    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the 10 MB limit.")
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(contents)) as source:
            width, height = source.size
            if width <= 0 or height <= 0:
                raise HTTPException(status_code=400, detail="Uploaded image has invalid dimensions.")
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Uploaded image exceeds the 20-megapixel limit.",
                )
            if max(width, height) / min(width, height) > MAX_IMAGE_ASPECT_RATIO:
                raise HTTPException(
                    status_code=413,
                    detail="Uploaded image aspect ratio exceeds the supported limit.",
                )
            if max(width, height) > 8192:
                raise HTTPException(
                    status_code=413,
                    detail="Uploaded image dimensions exceed the supported limit.",
                )
            if min(width, height) > IMAGE_SIZE * 2:
                source.thumbnail(
                    (MAX_IMAGE_WORKING_SIDE, MAX_IMAGE_WORKING_SIDE),
                    Image.Resampling.BILINEAR,
                )
            return source.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    models = {
        "mango_presence": getattr(request.app.state, "presence_session", None) is not None,
        "variety_classifier": getattr(request.app.state, "inference_session", None) is not None,
    }
    if not all(models.values()):
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "models": models,
                "errors": getattr(request.app.state, "model_errors", {}),
            },
        )
    return {"status": "ok", "model_loaded": True, "models": models}


@app.post("/predict")
def predict(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
    if (
        getattr(request.app.state, "presence_session", None) is None
        or getattr(request.app.state, "inference_session", None) is None
    ):
        raise HTTPException(
            status_code=503,
            detail="Required inference models are not ready.",
            headers={"Retry-After": "30"},
        )

    if not PREDICTION_LOCK.acquire(timeout=PREDICTION_LOCK_WAIT_SECONDS):
        raise HTTPException(
            status_code=503,
            detail="Prediction capacity is busy. Please retry shortly.",
            headers={"Retry-After": "2"},
        )

    try:
        image = _load_upload(file)
        try:
            presence_input = preprocess_presence_image(image)
            input_tensor = _preprocess_image(image)
        finally:
            image.close()

        presence_session: ort.InferenceSession = request.app.state.presence_session
        presence_threshold: float = request.app.state.presence_threshold
        presence_logits = presence_session.run(
            None,
            {presence_session.get_inputs()[0].name: presence_input},
        )[0]
        presence_logits = np.asarray(presence_logits, dtype=np.float32).reshape(-1)
        if presence_logits.size != 2 or not np.isfinite(presence_logits).all():
            raise RuntimeError("Mango-presence model returned invalid class scores.")
        shifted_logits = presence_logits - float(np.max(presence_logits))
        presence_exp = np.exp(shifted_logits)
        presence_probabilities = presence_exp / float(presence_exp.sum())
        mango_probability = float(presence_probabilities[0])
        if mango_probability < presence_threshold:
            return {
                "detected": False,
                "predictions": [],
                "annotated_image": None,
                "message": "No mango detected. Please upload a valid mango fruit image.",
            }

        session: ort.InferenceSession = request.app.state.inference_session
        class_names: dict[int, str] = request.app.state.class_names
        output = session.run(None, {session.get_inputs()[0].name: input_tensor})[0]
        probabilities = np.asarray(output, dtype=np.float32).reshape(-1)
        if (
            probabilities.size != len(class_names)
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
            or not np.isclose(float(probabilities.sum()), 1.0, atol=1e-4)
        ):
            raise RuntimeError("ONNX classifier returned invalid probability scores.")

        ranked = sorted(
            range(len(probabilities)),
            key=lambda class_id: float(probabilities[class_id]),
            reverse=True,
        )[:3]
        predictions = [
            {
                "variety": class_names[class_id],
                "confidence": float(probabilities[class_id]),
            }
            for class_id in ranked
        ]
        return {
            "detected": bool(predictions),
            "predictions": predictions,
            "annotated_image": None,
        }
    finally:
        PREDICTION_LOCK.release()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
