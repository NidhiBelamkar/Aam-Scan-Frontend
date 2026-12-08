import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image
from torchvision import datasets
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Resize, ToTensor


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from Backend.mango_presence_model import (
    CLASS_NAMES,
    IMAGE_SIZE,
    MAX_VALIDATION_FALSE_ACCEPTANCE_RATE,
    RESIZE_SIZE,
    calibrate_threshold,
    create_model,
    preprocess_presence_image,
)


CHECKPOINT_PATH = ROOT_DIR / "Backend" / "runs" / "mango_presence" / "best.pt"
DATASET_DIR = ROOT_DIR / "Datasets" / "mango_presence_v2"
ONNX_PATH = ROOT_DIR / "Backend" / "mango_presence.onnx"
OPSET_VERSION = 17


def _probabilities(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32).reshape(-1, len(CLASS_NAMES))
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _calibration_data(session: ort.InferenceSession, dataset: datasets.ImageFolder):
    labels: list[int] = []
    scores: list[float] = []
    input_name = session.get_inputs()[0].name
    for path, label in dataset.samples:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            tensor = preprocess_presence_image(image)
            image.close()
        logits = session.run(None, {input_name: tensor})[0]
        probabilities = _probabilities(logits)[0]
        labels.append(label)
        scores.append(float(probabilities[0]))
    return np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float64)


def _write_metadata(
    onnx_path: Path,
    threshold: float,
    calibration_metrics: dict[str, float | int],
) -> None:
    model = onnx.load(str(onnx_path))
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    metadata.update(
        {
            "task": "mango_presence",
            "class_names": json.dumps(list(CLASS_NAMES)),
            "positive_class": "mango",
            "imgsz": json.dumps([IMAGE_SIZE, IMAGE_SIZE]),
            "preprocessing": (
                "RGB; resize shortest edge to 256 with bilinear; center crop 224; "
                "scale to [0,1]; normalize by ImageNet mean and standard deviation"
            ),
            "presence_threshold": repr(float(threshold)),
            "threshold_method": (
                "maximize validation recall subject to the validation "
                "false-acceptance-rate limit"
            ),
            "validation_max_false_acceptance_rate": repr(
                MAX_VALIDATION_FALSE_ACCEPTANCE_RATE
            ),
            "validation_metrics": json.dumps(calibration_metrics, sort_keys=True),
        }
    )
    del model.metadata_props[:]
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))


def export(args: argparse.Namespace) -> None:
    checkpoint_path = Path(args.checkpoint).resolve()
    dataset_dir = Path(args.dataset).resolve()
    output_path = Path(args.output).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {checkpoint_path}")
    validation_dir = dataset_dir / "validation"
    if not validation_dir.is_dir():
        raise FileNotFoundError(f"Validation dataset not found: {validation_dir}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("class_names") != list(CLASS_NAMES):
        raise RuntimeError(f"Unexpected checkpoint class names: {checkpoint.get('class_names')}")
    if checkpoint.get("input_size") != IMAGE_SIZE:
        raise RuntimeError(f"Checkpoint input size must be {IMAGE_SIZE}.")

    model = create_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes=None,
        dynamo=False,
    )

    onnx.checker.check_model(str(output_path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    session = ort.InferenceSession(
        str(output_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    expected_shape = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
    if session.get_inputs()[0].shape != expected_shape:
        raise RuntimeError(
            f"Expected ONNX input shape {expected_shape}; got {session.get_inputs()[0].shape}."
        )
    if session.get_outputs()[0].shape != [1, len(CLASS_NAMES)]:
        raise RuntimeError("ONNX output must contain two logits.")
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected ONNX Runtime providers: {session.get_providers()}")

    probe = np.linspace(
        -1.0,
        1.0,
        2 * 3 * IMAGE_SIZE * IMAGE_SIZE,
        dtype=np.float32,
    ).reshape(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.inference_mode():
        torch_logits = model(torch.from_numpy(probe)).cpu().numpy()
    onnx_logits = session.run(
        None,
        {session.get_inputs()[0].name: probe[:1]},
    )[0]
    onnx_logits_second = session.run(
        None,
        {session.get_inputs()[0].name: probe[1:2]},
    )[0]
    onnx_logits = np.concatenate((onnx_logits, onnx_logits_second), axis=0)
    if not np.allclose(torch_logits, onnx_logits, rtol=1e-4, atol=1e-5):
        raise RuntimeError("Exported ONNX outputs differ from the PyTorch model.")

    evaluation_transform = Compose(
        [
            Resize(RESIZE_SIZE, interpolation=InterpolationMode.BILINEAR),
            CenterCrop(IMAGE_SIZE),
            ToTensor(),
        ]
    )
    validation_data = datasets.ImageFolder(validation_dir, transform=evaluation_transform)
    if validation_data.classes != list(CLASS_NAMES):
        raise RuntimeError(
            f"Unexpected validation class folders: {validation_data.classes}"
        )
    labels, mango_scores = _calibration_data(session, validation_data)
    threshold, metrics = calibrate_threshold(labels, mango_scores)
    _write_metadata(output_path, threshold, metrics)

    model_with_metadata = onnx.load(str(output_path))
    metadata = {entry.key: entry.value for entry in model_with_metadata.metadata_props}
    metadata["calibration_samples"] = str(len(labels))
    metadata["calibration_dataset"] = str(validation_dir)
    del model_with_metadata.metadata_props[:]
    for key, value in metadata.items():
        entry = model_with_metadata.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.checker.check_model(model_with_metadata)
    onnx.save(model_with_metadata, str(output_path))

    metadata_check = ort.InferenceSession(
        str(output_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    ).get_modelmeta().custom_metadata_map
    if float(metadata_check.get("presence_threshold", "nan")) != threshold:
        raise RuntimeError("The calibrated threshold was not saved in ONNX metadata.")
    if json.loads(metadata_check.get("class_names", "null")) != list(CLASS_NAMES):
        raise RuntimeError("The exported model class metadata failed validation.")

    print(f"ONNX model: {output_path}")
    print(f"File size: {output_path.stat().st_size} bytes")
    print(f"Input: {expected_shape}; provider: CPUExecutionProvider")
    print(f"Validation samples used for threshold calibration: {len(labels)}")
    print(
        "Threshold (maximum validation recall within "
        f"{MAX_VALIDATION_FALSE_ACCEPTANCE_RATE:.1%} false-acceptance limit): "
        f"{threshold:.8f}"
    )
    print(f"Validation calibration metrics: {json.dumps(metrics, sort_keys=True)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and calibrate the mango gate as ONNX.")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH))
    parser.add_argument("--dataset", default=str(DATASET_DIR))
    parser.add_argument("--output", default=str(ONNX_PATH))
    args = parser.parse_args()
    export(args)


if __name__ == "__main__":
    main()
