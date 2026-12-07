import base64
import io
import os
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO


BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
BEST_V2_PATH = os.path.join(BACKEND_DIR, "best_v2.pt")
FALLBACK_MODEL_PATH = os.path.join(BACKEND_DIR, "best7.pt")
MODEL_PATH = BEST_V2_PATH if os.path.isfile(BEST_V2_PATH) else FALLBACK_MODEL_PATH

model = YOLO(MODEL_PATH)

app = FastAPI(title="Mango Classification")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), class_id)))
    return str(names[class_id])


def _annotated_image_data(result: Any) -> str:
    image = result.plot()
    output = io.BytesIO()
    Image.fromarray(image[:, :, ::-1]).save(output, format="JPEG")
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    try:
        image = Image.open(file.file).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc

    results = model.predict(source=image, verbose=False)
    if not results:
        return {"detected": False, "predictions": [], "annotated_image": None}

    result = results[0]
    if result.probs is not None:
        probabilities = result.probs.data.detach().cpu().tolist()
        ranked = sorted(enumerate(probabilities), key=lambda item: item[1], reverse=True)[:3]
        predictions = [
            {"variety": _class_name(result.names, class_id), "confidence": float(confidence)}
            for class_id, confidence in ranked
        ]
        return {
            "detected": bool(predictions),
            "predictions": predictions,
            "annotated_image": None,
        }

    predictions_by_class: dict[int, float] = {}
    if result.boxes is not None and len(result.boxes) > 0:
        class_ids = result.boxes.cls.detach().cpu().tolist()
        confidences = result.boxes.conf.detach().cpu().tolist()
        for class_id, confidence in zip(class_ids, confidences):
            class_index = int(class_id)
            predictions_by_class[class_index] = max(
                predictions_by_class.get(class_index, 0.0), float(confidence)
            )

    ranked_predictions = sorted(
        predictions_by_class.items(), key=lambda item: item[1], reverse=True
    )[:3]
    predictions = [
        {"variety": _class_name(result.names, class_id), "confidence": confidence}
        for class_id, confidence in ranked_predictions
    ]
    return {
        "detected": bool(predictions),
        "predictions": predictions,
        "annotated_image": _annotated_image_data(result),
    }
