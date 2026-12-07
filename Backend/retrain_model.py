import random
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO


BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
DATASETS_DIR = ROOT_DIR / "Datasets"
TRAIN_DIR = DATASETS_DIR / "train"
TEST_DIR = DATASETS_DIR / "test"
WEB_V3_DIR = DATASETS_DIR / "web_mangoes_v3"
INITIAL_WEIGHTS = BACKEND_DIR / "best7.pt"
OUTPUT_WEIGHTS = BACKEND_DIR / "best_v2.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def class_folders(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir() if path.is_dir())


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def prepare_train_validation_split(classes: list[str], stage_dir: Path) -> dict[str, int]:
    rng = random.Random(2026)
    train_counts: dict[str, int] = {}
    for index, class_name in enumerate(classes):
        source_files = image_files(TRAIN_DIR / class_name)
        if len(source_files) < 2:
            raise RuntimeError(f"Not enough training images for {class_name}.")
        random.Random(rng.randint(0, 2**31 - 1) + index).shuffle(source_files)
        val_count = max(1, round(len(source_files) * 0.1))
        val_files = source_files[:val_count]
        train_files = source_files[val_count:]
        for split, files in (("train", train_files), ("val", val_files)):
            destination = stage_dir / split / class_name
            destination.mkdir(parents=True, exist_ok=True)
            for path in files:
                shutil.copy2(path, destination / path.name)
        train_counts[class_name] = len(train_files)
        print(f"{class_name}: train={len(train_files)}, val={len(val_files)}")
    return train_counts


def validate_split(classes: list[str]) -> None:
    if class_folders(TRAIN_DIR) != classes or class_folders(TEST_DIR) != classes:
        raise RuntimeError("Datasets/train and Datasets/test must contain the same six class folders.")
    for class_name in classes:
        if len(image_files(TRAIN_DIR / class_name)) < 2:
            raise RuntimeError(f"Not enough training images for {class_name}.")


def print_per_class_accuracy(model: YOLO, stage_dir: Path, classes: list[str]) -> None:
    class_to_index = {name: index for index, name in model.names.items()}
    total_correct = 0
    total_count = 0
    for class_name in classes:
        files = image_files(stage_dir / "val" / class_name)
        correct = 0
        for offset in range(0, len(files), 16):
            batch = files[offset : offset + 16]
            results = model.predict(
                source=[str(path) for path in batch],
                imgsz=224,
                batch=16,
                device=0,
                verbose=False,
            )
            if len(results) != len(batch):
                raise RuntimeError(f"Unexpected prediction count while evaluating {class_name}.")
            correct += sum(int(result.probs.top1) == class_to_index[class_name] for result in results)
        total_correct += correct
        total_count += len(files)
        accuracy = correct / len(files) if files else 0.0
        print(f"{class_name}: {accuracy:.4f} ({accuracy * 100:.2f}%, {correct}/{len(files)})")
    overall = total_correct / total_count if total_count else 0.0
    print(f"Per-class evaluation overall: {overall:.4f} ({overall * 100:.2f}%)")


def main() -> None:
    classes = class_folders(TRAIN_DIR)
    print("Training classes:", classes)
    if len(classes) != 6:
        raise RuntimeError(f"Expected six training classes; found {len(classes)}.")
    validate_split(classes)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to run GPU training.")
    print(
        f"Training device: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory // (1024 ** 2)} MiB)"
    )

    model = YOLO(str(INITIAL_WEIGHTS))
    if model.task != "classify":
        raise RuntimeError(f"Expected a YOLO classification checkpoint; found task={model.task!r}.")
    if list(model.names.values()) != classes:
        raise RuntimeError(
            f"Checkpoint class order {list(model.names.values())} does not match folders {classes}."
        )

    run_name = f"mango_retrain_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    with tempfile.TemporaryDirectory(prefix="mango_cls_") as temporary_dir:
        stage_dir = Path(temporary_dir)
        prepare_train_validation_split(classes, stage_dir)
        model.train(
            data=str(stage_dir),
            epochs=25,
            patience=7,
            imgsz=224,
            batch=16,
            workers=2,
            device=0,
            amp=True,
            project=str(BACKEND_DIR / "runs"),
            name=run_name,
            exist_ok=False,
            cache=False,
            hsv_h=0.02,
            hsv_s=0.5,
            hsv_v=0.35,
            degrees=15,
            scale=0.3,
            fliplr=0.5,
            flipud=0.0,
            erasing=0.1,
            seed=2026,
            plots=True,
        )
        best_path = Path(model.trainer.best)
        if not best_path.is_file():
            raise FileNotFoundError(f"Ultralytics did not produce best weights at {best_path}.")
        shutil.copy2(best_path, OUTPUT_WEIGHTS)

        best_model = YOLO(str(OUTPUT_WEIGHTS))
        metrics = best_model.val(
            data=str(stage_dir),
            split="val",
            imgsz=224,
            batch=16,
            workers=2,
            device=0,
            plots=False,
        )
        print(f"\nValidation top-1 accuracy: {metrics.top1:.4f} ({metrics.top1 * 100:.2f}%)")
        print("Per-class validation accuracy:")
        print_per_class_accuracy(best_model, stage_dir, classes)
        print(f"Best checkpoint saved to: {OUTPUT_WEIGHTS}")


if __name__ == "__main__":
    main()
