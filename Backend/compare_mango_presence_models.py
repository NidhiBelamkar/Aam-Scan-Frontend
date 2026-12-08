import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageEnhance, ImageFilter

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from Backend.mango_presence_model import preprocess_presence_image


BASELINE_MODEL = ROOT_DIR / "Backend" / "mango_presence.onnx"
EXISTING_TEST_DIR = ROOT_DIR / "Datasets" / "mango_presence_v2" / "test"
CHALLENGE_DIR = ROOT_DIR / "Datasets" / "mango_presence_hard_v1" / "challenge_test"


def _session(model_path: Path) -> tuple[ort.InferenceSession, float]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Presence model does not exist: {model_path}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    metadata = session.get_modelmeta().custom_metadata_map
    if metadata.get("task") != "mango_presence":
        raise RuntimeError(f"Not a mango-presence ONNX model: {model_path}")
    threshold = float(metadata["presence_threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise RuntimeError(f"Invalid threshold in model: {model_path}")
    return session, threshold


def _score(session: ort.InferenceSession, image: Image.Image) -> tuple[float, float]:
    tensor = preprocess_presence_image(image)
    started = time.perf_counter()
    logits = np.asarray(
        session.run(None, {session.get_inputs()[0].name: tensor})[0],
        dtype=np.float32,
    ).reshape(-1)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if logits.size != 2 or not np.isfinite(logits).all():
        raise RuntimeError("Presence model returned invalid logits.")
    shifted = logits - float(logits.max())
    exponentials = np.exp(shifted)
    return float(exponentials[0] / exponentials.sum()), elapsed_ms


def _metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | int | list[list[int]]]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    far = fp / (fp + tn) if fp + tn else 0.0
    frr = fn / (fn + tp) if fn + tp else 0.0
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "confusion_matrix_rows_true_columns_predicted": [[tp, fn], [fp, tn]],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_acceptance_rate": far,
        "false_rejection_rate": frr,
    }


def _evaluate_model(
    model_path: Path,
    challenge_dir: Path,
) -> dict[str, object]:
    session, threshold = _session(model_path)
    test_positives = sorted((EXISTING_TEST_DIR / "mango").glob("*"))
    test_negatives = sorted((EXISTING_TEST_DIR / "not_mango").glob("*"))
    if not test_positives or not test_negatives:
        raise FileNotFoundError("The original held-out test split is missing or empty.")

    test_manifest_path = EXISTING_TEST_DIR.parent / "manifest.csv"
    if not test_manifest_path.is_file():
        raise FileNotFoundError(f"Original test manifest not found: {test_manifest_path}")
    test_negative_metadata: dict[str, dict[str, str]] = {}
    with test_manifest_path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row.get("split") != "test" or row.get("label") != "not_mango":
                continue
            relative_path = Path(
                *row["path"].replace("\\", "/").split("/")
            ).as_posix()
            test_negative_metadata[relative_path] = row

    tp = fp = fn = tn = 0
    test_negative_groups: dict[str, dict[str, list[int]]] = {
        "source": defaultdict(lambda: [0, 0]),
        "category": defaultdict(lambda: [0, 0]),
    }
    inference_latencies_ms: list[float] = []
    robustness = {
        "low_light_0_3": [0, 0],
        "moderate_blur_radius_1_5": [0, 0],
        "brightness_1_5": [0, 0],
    }
    for path in test_positives:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            score, inference_ms = _score(session, image)
            inference_latencies_ms.append(inference_ms)
            tp += int(score >= threshold)
            fn += int(score < threshold)
            for name, transformed in (
                ("low_light_0_3", ImageEnhance.Brightness(image).enhance(0.3)),
                ("moderate_blur_radius_1_5", image.filter(ImageFilter.GaussianBlur(radius=1.5))),
                ("brightness_1_5", ImageEnhance.Brightness(image).enhance(1.5)),
            ):
                transformed_score, _ = _score(session, transformed)
                robustness[name][0] += int(transformed_score >= threshold)
                robustness[name][1] += 1
                transformed.close()
            image.close()
    for path in test_negatives:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            score, inference_ms = _score(session, image)
            inference_latencies_ms.append(inference_ms)
            accepted = score >= threshold
            fp += int(accepted)
            tn += int(not accepted)
            image.close()
        relative_path = path.relative_to(EXISTING_TEST_DIR.parent).as_posix()
        metadata = test_negative_metadata.get(relative_path)
        if metadata is None:
            raise RuntimeError(f"Missing test manifest row for {relative_path}")
        for key in ("source", "category"):
            group = metadata.get(key) or "unknown"
            test_negative_groups[key][group][0] += 1
            test_negative_groups[key][group][1] += int(accepted)

    negative_breakdowns = {
        key: {
            group: {
                "images": counts[0],
                "false_accepts": counts[1],
                "false_acceptance_rate": counts[1] / counts[0] if counts[0] else 0.0,
            }
            for group, counts in sorted(groups.items())
        }
        for key, groups in test_negative_groups.items()
    }

    challenge_manifest = challenge_dir.parent / "manifest.csv"
    if not challenge_manifest.is_file():
        challenge_manifest = challenge_dir.parent.parent / "manifest.csv"
    if not challenge_manifest.is_file():
        raise FileNotFoundError(f"Challenge manifest not found near {challenge_dir}")
    challenge_by_source: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    challenge_by_category: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    verified_false_accepts = verified_total = 0
    challenge_rows: list[dict[str, str]] = []
    with challenge_manifest.open(encoding="utf-8", newline="") as source:
        challenge_rows = [
            row
            for row in csv.DictReader(source)
            if row.get("split") == "challenge_test"
        ]
    for row in challenge_rows:
        path = challenge_dir.parent / Path(*row["path"].replace("\\", "/").split("/"))
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            score, _ = _score(session, image)
            image.close()
        accepted = score >= threshold
        category = row.get("category") or "unknown"
        source_name = row.get("source") or "unknown"
        challenge_by_category[category][0] += 1
        challenge_by_source[source_name][0] += 1
        if accepted:
            challenge_by_category[category][1] += 1
            challenge_by_source[source_name][1] += 1
        if (
            row.get("source") == "Open Images V7 test"
            and row.get("mango_absence_verified", "").casefold() == "true"
        ):
            verified_total += 1
            verified_false_accepts += int(accepted)

    challenge_metrics = {
        "samples": len(challenge_rows),
        "false_accepts_by_source": {
            source: {
                "images": counts[0],
                "false_accepts": counts[1],
                "false_acceptance_rate": counts[1] / counts[0] if counts[0] else 0.0,
            }
            for source, counts in sorted(challenge_by_source.items())
        },
        "false_accepts_by_category": {
            category: {
                "images": counts[0],
                "false_accepts": counts[1],
                "false_acceptance_rate": counts[1] / counts[0] if counts[0] else 0.0,
            }
            for category, counts in sorted(challenge_by_category.items())
        },
        "explicit_mango_absence_verified": {
            "images": verified_total,
            "false_accepts": verified_false_accepts,
            "false_acceptance_rate": (
                verified_false_accepts / verified_total if verified_total else None
            ),
        },
        "open_images_labels_caveat": (
            "Category-positive Open Images samples without a positive Mango tag are "
            "hard-negative candidates, not individually certified mango-free images."
        ),
    }
    robustness_metrics = {
        name: {
            "images": counts[1],
            "accepted": counts[0],
            "false_rejection_rate": (
                (counts[1] - counts[0]) / counts[1] if counts[1] else 0.0
            ),
        }
        for name, counts in robustness.items()
    }
    return {
        "model": model_path.name,
        "model_bytes": model_path.stat().st_size,
        "threshold": threshold,
        "original_held_out_test": {
            "mango_images": len(test_positives),
            "non_mango_images": len(test_negatives),
            **_metrics(tp, fp, fn, tn),
            "non_mango_false_acceptance_by_source": negative_breakdowns["source"],
            "non_mango_false_acceptance_by_category": negative_breakdowns["category"],
        },
        "presence_inference_latency_ms": {
            "samples": len(inference_latencies_ms),
            "p50": float(np.percentile(inference_latencies_ms, 50)),
            "p95": float(np.percentile(inference_latencies_ms, 95)),
        },
        "challenge_test": challenge_metrics,
        "robustness_on_original_mango_test": robustness_metrics,
    }


def compare(
    baseline_path: Path,
    candidate_path: Path,
    challenge_dir: Path,
    output_path: Path,
) -> dict[str, object]:
    baseline = _evaluate_model(baseline_path.resolve(), challenge_dir.resolve())
    candidate = _evaluate_model(candidate_path.resolve(), challenge_dir.resolve())
    before_test = baseline["original_held_out_test"]
    after_test = candidate["original_held_out_test"]
    assert isinstance(before_test, dict) and isinstance(after_test, dict)
    comparison: dict[str, object] = {
        "baseline": baseline,
        "candidate": candidate,
        "change": {
            key: float(after_test[key]) - float(before_test[key])
            for key in ("precision", "recall", "f1", "false_acceptance_rate", "false_rejection_rate")
        },
        "test_split_used_for_training_or_threshold_calibration": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))
    print(f"Saved comparison: {output_path}")
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare baseline and candidate mango-presence ONNX models."
    )
    parser.add_argument("--baseline", default=str(BASELINE_MODEL))
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--challenge-dir", default=str(CHALLENGE_DIR))
    parser.add_argument(
        "--output",
        default=str(ROOT_DIR / "Paper_Results" / "mango_presence_hardnegative_comparison.json"),
    )
    args = parser.parse_args()
    compare(
        Path(args.baseline),
        Path(args.candidate),
        Path(args.challenge_dir),
        Path(args.output),
    )


if __name__ == "__main__":
    main()
