import csv
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from ultralytics import YOLO


BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
DATASETS_DIR = ROOT_DIR / "Datasets"
TEST_DIR = DATASETS_DIR / "test"
RUNS_DIR = BACKEND_DIR / "runs"
WEIGHTS_PATH = BACKEND_DIR / "best_v2.pt"
OUTPUT_DIR = ROOT_DIR / "Paper_Results"
CLASSES = ("Alphanso", "bangenpally", "kesar", "malgoa", "malika", "totapuri")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
IMAGE_SIZE = 224
INFERENCE_BATCH_SIZE = 16


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing test class directory: {directory}")
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def latest_training_results() -> Path:
    candidates = list(RUNS_DIR.rglob("results.csv")) if RUNS_DIR.is_dir() else []
    if not candidates:
        raise FileNotFoundError(f"No training results.csv found under {RUNS_DIR}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def evaluate_model() -> tuple[list[int], list[int], list[int]]:
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Missing model checkpoint: {WEIGHTS_PATH}")

    model = YOLO(str(WEIGHTS_PATH))
    if model.task != "classify":
        raise RuntimeError(f"Expected a classification model, found task={model.task!r}.")
    if list(model.names.values()) != list(CLASSES):
        raise RuntimeError(
            f"Model class order {list(model.names.values())} does not match {list(CLASSES)}."
        )

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Evaluation device: {torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    support: list[int] = []

    for class_index, class_name in enumerate(CLASSES):
        files = image_files(TEST_DIR / class_name)
        if not files:
            raise RuntimeError(f"No test images found for class {class_name}.")
        support.append(len(files))
        for offset in range(0, len(files), INFERENCE_BATCH_SIZE):
            batch = files[offset : offset + INFERENCE_BATCH_SIZE]
            results = model.predict(
                source=[str(path) for path in batch],
                imgsz=IMAGE_SIZE,
                batch=INFERENCE_BATCH_SIZE,
                device=device,
                verbose=False,
            )
            if len(results) != len(batch):
                raise RuntimeError(
                    f"Expected {len(batch)} predictions for {class_name}, received {len(results)}."
                )
            for result in results:
                if result.probs is None:
                    raise RuntimeError(f"Model returned no class probabilities for {class_name}.")
                true_labels.append(class_index)
                predicted_labels.append(int(result.probs.top1))

    return true_labels, predicted_labels, support


def print_metrics(
    true_labels: list[int],
    predicted_labels: list[int],
    support: list[int],
) -> tuple[list[dict[str, object]], np.ndarray, float, tuple[float, float, float]]:
    labels = list(range(len(CLASSES)))
    matrix = confusion_matrix(true_labels, predicted_labels, labels=labels)
    class_precision, class_recall, class_f1, _ = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=labels,
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    overall_accuracy = accuracy_score(true_labels, predicted_labels)
    rows: list[dict[str, object]] = []

    for index, class_name in enumerate(CLASSES):
        correct = int(matrix[index, index])
        rows.append(
            {
                "Variety Name": class_name,
                "Total Test Images": support[index],
                "Correct Predictions": correct,
                "Accuracy (%)": round(100 * correct / support[index], 2),
                "Precision": round(float(class_precision[index]), 4),
                "Recall": round(float(class_recall[index]), 4),
                "F1-Score": round(float(class_f1[index]), 4),
            }
        )

    rows.append(
        {
            "Variety Name": "Overall",
            "Total Test Images": len(true_labels),
            "Correct Predictions": int(np.trace(matrix)),
            "Accuracy (%)": round(100 * overall_accuracy, 2),
            "Precision": round(float(macro_precision), 4),
            "Recall": round(float(macro_recall), 4),
            "F1-Score": round(float(macro_f1), 4),
        }
    )
    return rows, matrix, float(overall_accuracy), (
        float(macro_precision),
        float(macro_recall),
        float(macro_f1),
    )


def table_text(rows: list[dict[str, object]]) -> str:
    headers = (
        "Variety Name",
        "Total Test Images",
        "Correct Predictions",
        "Accuracy (%)",
        "Precision",
        "Recall",
        "F1-Score",
    )
    formatted = [
        [
            str(row[headers[0]]),
            str(row[headers[1]]),
            str(row[headers[2]]),
            f"{float(row[headers[3]]):.2f}",
            f"{float(row[headers[4]]):.4f}",
            f"{float(row[headers[5]]):.4f}",
            f"{float(row[headers[6]]):.4f}",
        ]
        for row in rows
    ]
    widths = [
        max(len(headers[column]), *(len(row[column]) for row in formatted))
        for column in range(len(headers))
    ]
    line = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    header_line = "| " + " | ".join(
        headers[column].ljust(widths[column]) for column in range(len(headers))
    ) + " |"
    body = [
        "| " + " | ".join(
            row[column].ljust(widths[column]) for column in range(len(headers))
        ) + " |"
        for row in formatted
    ]
    return "\n".join([line, header_line, line, *body, line])


def save_metrics(
    rows: list[dict[str, object]],
    overall_accuracy: float,
    macro_metrics: tuple[float, float, float],
    results_path: Path,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "metrics_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    total = int(rows[-1]["Total Test Images"])
    correct = int(rows[-1]["Correct Predictions"])
    text = (
        "Mango Variety Classification — Test Set Evaluation\n"
        f"Checkpoint: {WEIGHTS_PATH}\n"
        f"Test set: {TEST_DIR}\n"
        f"Training curves source: {results_path}\n"
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}\n"
        f"Test images: {total}\n"
        f"Overall accuracy: {100 * overall_accuracy:.2f}% ({correct}/{total})\n"
        "Macro precision / recall / F1: "
        f"{macro_metrics[0]:.4f} / {macro_metrics[1]:.4f} / {macro_metrics[2]:.4f}\n"
        "The Overall row reports macro-averaged precision, recall, and F1.\n\n"
        f"{table_text(rows)}\n"
    )
    (OUTPUT_DIR / "metrics_summary.txt").write_text(text, encoding="utf-8")
    print(text)


def set_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.labelweight": "normal",
        }
    )


def draw_accuracy(axis: plt.Axes, results: pd.DataFrame) -> None:
    axis.plot(
        results["epoch"],
        results["metrics/accuracy_top1"] * 100,
        color="#1769aa",
        marker="o",
        linewidth=2,
        markersize=4,
        label="Validation top-1 accuracy",
    )
    axis.set_title("Top-1 Accuracy by Epoch")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Top-1 Accuracy (%)")
    axis.set_ylim(0, 100)
    axis.legend(frameon=True)
    axis.grid(True, linestyle="--", alpha=0.35)


def draw_loss(axis: plt.Axes, results: pd.DataFrame) -> None:
    axis.plot(
        results["epoch"],
        results["train/loss"],
        color="#1769aa",
        marker="o",
        linewidth=2,
        markersize=4,
        label="Training loss",
    )
    axis.plot(
        results["epoch"],
        results["val/loss"],
        color="#d1495b",
        marker="s",
        linewidth=2,
        markersize=4,
        label="Validation loss",
    )
    axis.set_title("Training and Validation Loss by Epoch")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.legend(frameon=True)
    axis.grid(True, linestyle="--", alpha=0.35)


def save_training_plots(results_path: Path) -> None:
    results = pd.read_csv(results_path)
    required_columns = {"epoch", "metrics/accuracy_top1", "train/loss", "val/loss"}
    missing = required_columns.difference(results.columns)
    if missing:
        raise ValueError(f"{results_path} is missing required columns: {sorted(missing)}")
    if results.empty:
        raise ValueError(f"Training metrics file is empty: {results_path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_plot_style()

    figure, axis = plt.subplots(figsize=(7.5, 5))
    draw_accuracy(axis, results)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "accuracy_line_graph.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.5, 5))
    draw_loss(axis, results)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "loss_line_graph.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    draw_accuracy(axes[0], results)
    draw_loss(axes[1], results)
    figure.savefig(
        OUTPUT_DIR / "training_line_graph.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)
    print(f"Training curves read from: {results_path}")


def save_confusion_matrix(matrix: np.ndarray) -> None:
    row_totals = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=float),
        where=row_totals != 0,
    ) * 100
    annotations = np.empty(matrix.shape, dtype=object)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            annotations[row, column] = f"{matrix[row, column]}\n({percentages[row, column]:.1f}%)"

    figure, axis = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        matrix,
        annot=annotations,
        fmt="",
        cmap="Blues",
        linewidths=0.6,
        linecolor="white",
        square=True,
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        cbar_kws={"label": "Number of test images"},
        ax=axis,
    )
    axis.set_title("Confusion Matrix — Mango Variety Classification", pad=16)
    axis.set_xlabel("Predicted Variety", labelpad=10)
    axis.set_ylabel("Actual Variety", labelpad=10)
    axis.tick_params(axis="x", rotation=35)
    axis.tick_params(axis="y", rotation=0)
    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    true_labels, predicted_labels, support = evaluate_model()
    rows, matrix, overall_accuracy, macro_metrics = print_metrics(
        true_labels,
        predicted_labels,
        support,
    )
    results_path = latest_training_results()
    save_metrics(rows, overall_accuracy, macro_metrics, results_path)
    save_confusion_matrix(matrix)
    save_training_plots(results_path)
    print(f"Paper-ready metrics and figures saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
