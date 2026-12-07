import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.data.augment import classify_transforms


BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
MODEL_PATH = BACKEND_DIR / "best_v2.pt"
ONNX_PATH = BACKEND_DIR / "best_v2.onnx"
FALLBACK_MODEL_PATH = BACKEND_DIR / "best7.pt"
FALLBACK_ONNX_PATH = BACKEND_DIR / "best7.onnx"
TEST_DIR = ROOT_DIR / "Datasets" / "test"
IMAGE_SIZE = 224


def export_model(model_path: Path, onnx_path: Path) -> dict[int, str]:
    model = YOLO(str(model_path))
    if model.task != "classify":
        raise RuntimeError(f"Expected a classification model in {model_path}, found {model.task!r}.")

    image_size = int(model.overrides.get("imgsz", IMAGE_SIZE))
    if image_size != IMAGE_SIZE:
        raise RuntimeError(f"Expected image size {IMAGE_SIZE} in {model_path}, found {image_size}.")

    names = {int(index): str(name) for index, name in model.names.items()}
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=IMAGE_SIZE,
            batch=1,
            device="cpu",
            dynamic=False,
            simplify=True,
            opset=17,
        )
    )
    if exported_path.resolve() != onnx_path.resolve():
        exported_path.replace(onnx_path)

    onnx_model = onnx.load(str(onnx_path))
    metadata = {item.key: item.value for item in onnx_model.metadata_props}
    metadata.update(
        {
            "names": json.dumps({str(index): name for index, name in names.items()}),
            "task": "classify",
            "imgsz": json.dumps([IMAGE_SIZE, IMAGE_SIZE]),
            "preprocessing": "RGB; resize shortest edge to 224 with bilinear; center crop 224; scale to [0,1]",
        }
    )
    del onnx_model.metadata_props[:]
    for key, value in metadata.items():
        entry = onnx_model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.save(onnx_model, str(onnx_path))
    return names


def validate_and_compare(
    model_path: Path,
    onnx_path: Path,
    names: dict[int, str],
) -> None:
    onnx.checker.check_model(str(onnx_path))
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected ONNX Runtime providers: {session.get_providers()}")

    input_info = session.get_inputs()[0]
    expected_shape = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
    if input_info.shape != expected_shape:
        raise RuntimeError(f"Expected ONNX input shape {expected_shape}, found {input_info.shape}.")
    if not TEST_DIR.is_dir():
        raise FileNotFoundError(f"Test image directory not found: {TEST_DIR}")

    model = YOLO(str(model_path))
    model.model.eval()
    transform = classify_transforms(size=IMAGE_SIZE)
    test_images = sorted(
        path
        for path in TEST_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    )
    if not test_images:
        raise RuntimeError(f"No test images found in {TEST_DIR}.")

    top1_matches = 0
    max_probability_error = 0.0
    total_probability_error = 0.0
    torch.set_num_threads(1)

    for path in test_images:
        with Image.open(path) as source:
            image = source.convert("RGB")
            tensor = transform(image).unsqueeze(0)
        input_array = tensor.numpy().astype(np.float32, copy=False)

        with torch.inference_mode():
            torch_output = model.model(tensor)
            torch_probabilities = torch_output[0].cpu().numpy()[0]

        onnx_output = session.run(None, {input_info.name: input_array})[0]
        onnx_probabilities = np.asarray(onnx_output, dtype=np.float32).reshape(-1)
        if onnx_probabilities.min() < 0 or onnx_probabilities.max() > 1:
            shifted = onnx_probabilities - onnx_probabilities.max()
            exponentials = np.exp(shifted)
            onnx_probabilities = exponentials / exponentials.sum()

        error = np.abs(torch_probabilities - onnx_probabilities)
        max_probability_error = max(max_probability_error, float(error.max()))
        total_probability_error += float(error.mean())
        top1_matches += int(torch_probabilities.argmax() == onnx_probabilities.argmax())

    agreement = top1_matches / len(test_images)
    mean_probability_error = total_probability_error / len(test_images)
    print(f"Model task: classify")
    print(f"Class names: {names}")
    print(f"Input shape: {expected_shape}; batch size: 1; provider: CPUExecutionProvider")
    print(f"Compared test images: {len(test_images)}")
    print(f"Top-1 prediction agreement: {top1_matches}/{len(test_images)} ({agreement:.2%})")
    print(f"Mean absolute probability error: {mean_probability_error:.8f}")
    print(f"Maximum absolute probability error: {max_probability_error:.8f}")
    print(f"ONNX model: {onnx_path}")
    print(f"ONNX model size: {onnx_path.stat().st_size} bytes")

    if agreement != 1.0 or max_probability_error > 1e-4:
        raise RuntimeError("ONNX predictions did not meet the comparison tolerance.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and validate the mango classifier as ONNX.")
    parser.add_argument(
        "--skip-comparison",
        action="store_true",
        help="Export and validate the ONNX graph without comparing the test set.",
    )
    args = parser.parse_args()

    source_models = (
        (MODEL_PATH, ONNX_PATH),
        (FALLBACK_MODEL_PATH, FALLBACK_ONNX_PATH),
    )
    primary_names = None
    for model_path, onnx_path in source_models:
        if not model_path.is_file():
            raise FileNotFoundError(f"Source model not found: {model_path}")
        names = export_model(model_path, onnx_path)
        if primary_names is None:
            primary_names = names
        elif names != primary_names:
            raise RuntimeError("The fallback model class names differ from the primary model.")

        if args.skip_comparison:
            onnx.checker.check_model(str(onnx_path))
            print(f"Exported and validated {onnx_path}")
        else:
            validate_and_compare(model_path, onnx_path, names)


if __name__ == "__main__":
    main()
