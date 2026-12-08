import argparse
import csv
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
from PIL import Image, ImageEnhance, ImageFilter


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from Backend.app import (  # noqa: E402
    MODEL_PATH,
    PRESENCE_MODEL_PATH,
    _create_inference_session,
    _create_presence_session,
    _preprocess_image,
)
from Backend.mango_presence_model import preprocess_presence_image  # noqa: E402


DATASET_DIR = ROOT_DIR / "Datasets" / "mango_presence_v2"
TEST_DIR = DATASET_DIR / "test"


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32).reshape(-1)
    shifted = logits - float(np.max(logits))
    exponentials = np.exp(shifted)
    return exponentials / float(exponentials.sum())


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values), percentile))


def evaluate(output_path: Path) -> dict[str, object]:
    if not TEST_DIR.is_dir():
        raise FileNotFoundError(f"Presence test data not found: {TEST_DIR}")

    process = psutil.Process()
    start_rss = process.memory_info().rss
    classifier, class_names = _create_inference_session()
    presence, threshold = _create_presence_session()
    input_classifier = classifier.get_inputs()[0].name
    input_presence = presence.get_inputs()[0].name
    after_load_rss = process.memory_info().rss
    sampling = threading.Event()
    sampled_rss: list[int] = [after_load_rss]

    def sample_memory() -> None:
        while not sampling.wait(0.01):
            sampled_rss.append(process.memory_info().rss)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()

    true_positive = false_positive = false_negative = true_negative = 0
    valid_latencies: list[float] = []
    negative_latencies: list[float] = []
    classifier_latencies: list[float] = []
    accepted_pipeline_latencies: list[float] = []
    rejected_pipeline_latencies: list[float] = []
    category_stats: dict[str, list[int]] = {}
    source_stats: dict[str, list[int]] = {}
    variety_stats: dict[str, dict[str, int]] = {}
    variety_total = 0
    variety_correct = 0
    accepted_mango_total = 0
    accepted_mango_correct = 0
    max_rss = after_load_rss

    manifest_path = DATASET_DIR / "manifest.csv"
    manifest: dict[str, dict[str, str]] = {}
    with manifest_path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            manifest[row["path"].replace("\\", "/")] = row

    positive_files = sorted(
        path
        for path in (TEST_DIR / "mango").iterdir()
        if path.is_file()
    )
    negative_files = sorted(
        path
        for path in (TEST_DIR / "not_mango").iterdir()
        if path.is_file()
    )
    if not positive_files or not negative_files:
        raise RuntimeError("The test split must contain mango and not_mango images.")
    if len(positive_files) != len(negative_files):
        raise RuntimeError(
            "The held-out presence test split must be balanced by mango label."
        )

    def score_presence_image(image: Image.Image) -> tuple[float, float]:
        tensor = preprocess_presence_image(image)
        started = time.perf_counter()
        logits = presence.run(None, {input_presence: tensor})[0]
        elapsed = (time.perf_counter() - started) * 1000
        return float(_softmax(logits)[0]), elapsed

    def run_presence(path: Path) -> tuple[float, float]:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            score, elapsed = score_presence_image(image)
            image.close()
        return score, elapsed

    for path in positive_files:
        score, presence_latency = run_presence(path)
        detected = score >= threshold
        valid_latencies.append(presence_latency)
        variety_name = path.name.split("__", maxsplit=1)[0]
        class_id = next(
            (index for index, name in class_names.items() if name == variety_name),
            None,
        )
        if class_id is None:
            raise RuntimeError(f"Cannot map test image to variety class: {path.name}")
        variety_name = class_names[class_id]
        class_stats = variety_stats.setdefault(
            variety_name,
            {
                "images": 0,
                "accepted": 0,
                "gate_and_variety_correct": 0,
                "original_variety_correct": 0,
            },
        )
        class_stats["images"] += 1
        variety_total += 1
        if detected:
            true_positive += 1
            accepted_mango_total += 1
            class_stats["accepted"] += 1
            with Image.open(path) as opened:
                image = opened.convert("RGB")
                classifier_input = _preprocess_image(image)
                image.close()
            started = time.perf_counter()
            logits = classifier.run(None, {input_classifier: classifier_input})[0]
            classifier_latency = (time.perf_counter() - started) * 1000
            classifier_latencies.append(classifier_latency)
            accepted_pipeline_latencies.append(presence_latency + classifier_latency)
            probabilities = np.asarray(logits, dtype=np.float32).reshape(-1)
            if probabilities.size != len(class_names) or not np.isfinite(probabilities).all():
                raise RuntimeError("The variety classifier returned invalid test scores.")
            if int(np.argmax(probabilities)) == class_id:
                variety_correct += 1
                accepted_mango_correct += 1
                class_stats["gate_and_variety_correct"] += 1
        else:
            false_negative += 1
            rejected_pipeline_latencies.append(presence_latency)
        max_rss = max(max_rss, process.memory_info().rss)

    for path in negative_files:
        score, presence_latency = run_presence(path)
        negative_latencies.append(presence_latency)
        detected = score >= threshold
        relative = path.relative_to(DATASET_DIR).as_posix()
        category = manifest.get(relative, {}).get("category", "unknown")
        source_type = (
            "synthetic"
            if manifest.get(relative, {}).get("source") == "synthetic"
            else "real"
        )
        counts = category_stats.setdefault(category, [0, 0])
        source_counts = source_stats.setdefault(source_type, [0, 0])
        counts[0] += 1
        source_counts[0] += 1
        if detected:
            false_positive += 1
            counts[1] += 1
            source_counts[1] += 1
            with Image.open(path) as opened:
                image = opened.convert("RGB")
                classifier_input = _preprocess_image(image)
                image.close()
            started = time.perf_counter()
            classifier.run(None, {input_classifier: classifier_input})
            classifier_latency = (time.perf_counter() - started) * 1000
            classifier_latencies.append(classifier_latency)
            accepted_pipeline_latencies.append(presence_latency + classifier_latency)
        else:
            true_negative += 1
            rejected_pipeline_latencies.append(presence_latency)
        max_rss = max(max_rss, process.memory_info().rss)

    robustness: dict[str, dict[str, float | int]] = {}
    for label, transform in (
        ("low_light", lambda image: ImageEnhance.Brightness(image).enhance(0.3)),
        ("blurred", lambda image: image.filter(ImageFilter.GaussianBlur(radius=1.5))),
    ):
        accepted = 0
        for path in positive_files:
            with Image.open(path) as opened:
                original = opened.convert("RGB")
                transformed = transform(original)
                score, _ = score_presence_image(transformed)
                transformed.close()
                original.close()
            accepted += int(score >= threshold)
        robustness[label] = {
            "images": len(positive_files),
            "accepted": accepted,
            "false_rejection_rate": (
                (len(positive_files) - accepted) / len(positive_files)
                if positive_files
                else 0.0
            ),
            "derived_from_held_out_test_images": True,
        }

    total = true_positive + false_positive + false_negative + true_negative
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_acceptance_rate = (
        false_positive / (false_positive + true_negative)
        if false_positive + true_negative
        else 0.0
    )
    false_rejection_rate = (
        false_negative / (false_negative + true_positive)
        if false_negative + true_positive
        else 0.0
    )
    accepted_mango_accuracy = (
        accepted_mango_correct / accepted_mango_total if accepted_mango_total else 0.0
    )
    end_to_end_variety_accuracy = variety_correct / variety_total if variety_total else 0.0

    report: dict[str, object] = {
        "threshold": threshold,
        "test_samples": total,
        "confusion_matrix": {
            "labels": ["mango", "not_mango"],
            "rows_true_columns_predicted": [
                [true_positive, false_negative],
                [false_positive, true_negative],
            ],
        },
        "presence_metrics": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_acceptance_rate_non_mango": false_acceptance_rate,
            "false_rejection_rate_mango": false_rejection_rate,
        },
        "negative_category_false_acceptance": {
            category: {"images": values[0], "false_accepts": values[1]}
            for category, values in sorted(category_stats.items())
        },
        "non_mango_false_acceptance_by_source": {
            source: {
                "images": counts[0],
                "false_accepts": counts[1],
                "false_acceptance_rate": counts[1] / counts[0] if counts[0] else 0.0,
            }
            for source, counts in sorted(source_stats.items())
        },
        "test_only_perturbation_checks": robustness,
        "variety_classifier": {
            "accepted_mango_accuracy": accepted_mango_accuracy,
            "accepted_mango_count": accepted_mango_total,
            "end_to_end_accuracy_including_rejections_as_misses": end_to_end_variety_accuracy,
            "valid_mango_count": variety_total,
        },
        "latency_ms": {
            "presence_median_mango": _percentile(valid_latencies, 50),
            "presence_p95_mango": _percentile(valid_latencies, 95),
            "presence_median_non_mango": _percentile(negative_latencies, 50),
            "presence_p95_non_mango": _percentile(negative_latencies, 95),
            "classifier_median_when_gate_accepts": _percentile(classifier_latencies, 50),
            "classifier_p95_when_gate_accepts": _percentile(classifier_latencies, 95),
            "two_stage_median_for_accepted_images": _percentile(accepted_pipeline_latencies, 50),
            "two_stage_p95_for_accepted_images": _percentile(accepted_pipeline_latencies, 95),
            "gate_median_for_rejected_images": _percentile(rejected_pipeline_latencies, 50),
            "gate_p95_for_rejected_images": _percentile(rejected_pipeline_latencies, 95),
        },
        "memory": {
            "process_rss_before_models_mb": start_rss / (1024 * 1024),
            "process_rss_after_models_mb": after_load_rss / (1024 * 1024),
            "process_rss_peak_during_test_mb": max_rss / (1024 * 1024),
        },
        "model_files": {
            "mango_presence_onnx_bytes": Path(PRESENCE_MODEL_PATH).stat().st_size,
            "variety_classifier_onnx_bytes": Path(MODEL_PATH).stat().st_size,
        },
    }

    # Re-run the unchanged classifier across every positive image for a true baseline.
    baseline_correct = 0
    for path in positive_files:
        variety_name = path.name.split("__", maxsplit=1)[0]
        class_id = next(index for index, name in class_names.items() if name == variety_name)
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            classifier_input = _preprocess_image(image)
            image.close()
        probabilities = np.asarray(
            classifier.run(None, {input_classifier: classifier_input})[0],
            dtype=np.float32,
        ).reshape(-1)
        baseline_correct += int(int(np.argmax(probabilities)) == class_id)
        if int(np.argmax(probabilities)) == class_id:
            variety_stats[variety_name]["original_variety_correct"] += 1
    baseline_negative_outputs = 0
    baseline_negative_varieties: dict[str, int] = {}
    for path in negative_files:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            classifier_input = _preprocess_image(image)
            image.close()
        probabilities = np.asarray(
            classifier.run(None, {input_classifier: classifier_input})[0],
            dtype=np.float32,
        ).reshape(-1)
        if probabilities.size != len(class_names) or not np.isfinite(probabilities).all():
            raise RuntimeError("The original classifier returned invalid non-mango scores.")
        variety_name = class_names[int(np.argmax(probabilities))]
        baseline_negative_outputs += 1
        baseline_negative_varieties[variety_name] = (
            baseline_negative_varieties.get(variety_name, 0) + 1
        )
    sampling.set()
    sampler.join()
    max_rss = max(max_rss, max(sampled_rss))
    variety_metrics = report["variety_classifier"]
    assert isinstance(variety_metrics, dict)
    variety_metrics["original_accuracy_on_all_mango_test_images"] = (
        baseline_correct / variety_total if variety_total else 0.0
    )
    variety_metrics["original_correct"] = baseline_correct
    variety_metrics["accepted_mango_correct"] = accepted_mango_correct
    variety_metrics["per_variety"] = {
        name: {
            **counts,
            "gate_acceptance_rate": (
                counts["accepted"] / counts["images"] if counts["images"] else 0.0
            ),
            "original_accuracy": (
                counts["original_variety_correct"] / counts["images"]
                if counts["images"]
                else 0.0
            ),
            "two_stage_accuracy": (
                counts["gate_and_variety_correct"] / counts["images"]
                if counts["images"]
                else 0.0
            ),
        }
        for name, counts in sorted(variety_stats.items())
    }
    report["original_classifier_on_non_mango_test_images"] = {
        "non_mango_images": len(negative_files),
        "images_given_a_mango_variety": baseline_negative_outputs,
        "top1_variety_distribution": dict(sorted(baseline_negative_varieties.items())),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved evaluation report: {output_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the two-stage ONNX pipeline.")
    parser.add_argument(
        "--output",
        default=str(ROOT_DIR / "Paper_Results" / "mango_presence_metrics.json"),
    )
    args = parser.parse_args()
    evaluate(Path(args.output).resolve())


if __name__ == "__main__":
    main()
