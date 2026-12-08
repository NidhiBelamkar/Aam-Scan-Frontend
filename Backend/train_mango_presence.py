import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from PIL import Image, ImageDraw


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from Backend.mango_presence_model import CLASS_NAMES, IMAGE_SIZE, create_model


DATASET_DIR = ROOT_DIR / "Datasets" / "mango_presence_v2"
CHECKPOINT_PATH = ROOT_DIR / "Backend" / "runs" / "mango_presence" / "best.pt"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _RandomShadow:
    def __init__(self, probability: float = 0.25) -> None:
        self.probability = probability

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.probability:
            return image

        width, height = image.size
        edge = random.choice(("left", "right", "top", "bottom"))
        shadow_width = random.randint(max(1, width // 5), max(2, width * 3 // 5))
        shadow_height = random.randint(max(1, height // 5), max(2, height * 3 // 5))
        if edge == "left":
            points = [(0, 0), (shadow_width, 0), (width // 2, height), (0, height)]
        elif edge == "right":
            points = [
                (width, 0),
                (width - shadow_width, 0),
                (width // 2, height),
                (width, height),
            ]
        elif edge == "top":
            points = [(0, 0), (width, 0), (width, shadow_height), (0, height // 2)]
        else:
            points = [
                (0, height),
                (width, height),
                (width, height - shadow_height),
                (0, height // 2),
            ]

        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        ImageDraw.Draw(overlay).polygon(
            points,
            fill=(0, 0, 0, random.randint(35, 115)),
        )
        shadowed = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
        overlay.close()
        return shadowed


def _hard_negative_paths(dataset_dir: Path) -> set[str]:
    manifest_path = dataset_dir / "manifest.csv"
    if not manifest_path.is_file():
        return set()
    hard_paths: set[str] = set()
    with manifest_path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if (
                row.get("split") == "train"
                and row.get("label") == "not_mango"
                and row.get("hard_negative_mined", "").casefold() == "true"
            ):
                hard_paths.add(str((dataset_dir / row["path"]).resolve()))
    return hard_paths


def _loaders(
    dataset_dir: Path,
    batch_size: int,
    workers: int,
    seed: int,
    hard_negative_boost: float,
):
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                IMAGE_SIZE,
                scale=(0.55, 1.0),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [
                    transforms.RandomAffine(
                        degrees=12,
                        translate=(0.04, 0.04),
                        scale=(0.9, 1.1),
                        interpolation=InterpolationMode.BILINEAR,
                    )
                ],
                p=0.3,
            ),
            transforms.ColorJitter(
                brightness=0.7,
                contrast=0.35,
                saturation=0.3,
                hue=0.035,
            ),
            _RandomShadow(),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))],
                p=0.2,
            ),
            transforms.RandomApply([transforms.RandomAdjustSharpness(2.0)], p=0.15),
            transforms.RandomAutocontrast(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            transforms.Resize(256, interpolation=InterpolationMode.BILINEAR),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    train_data = datasets.ImageFolder(dataset_dir / "train", transform=train_transform)
    validation_data = datasets.ImageFolder(
        dataset_dir / "validation",
        transform=evaluation_transform,
    )
    if train_data.classes != list(CLASS_NAMES) or validation_data.classes != list(CLASS_NAMES):
        raise RuntimeError(
            "Each split must contain exactly the `mango` and `not_mango` folders."
        )
    if not train_data.samples or not validation_data.samples:
        raise RuntimeError("Training and validation splits must both contain images.")
    train_counts = Counter(train_data.targets)
    validation_counts = Counter(validation_data.targets)
    if any(train_counts.get(index, 0) == 0 for index in range(len(CLASS_NAMES))):
        raise RuntimeError("Training must contain both mango and non-mango samples.")
    if any(validation_counts.get(index, 0) == 0 for index in range(len(CLASS_NAMES))):
        raise RuntimeError("Validation must contain both mango and non-mango samples.")
    if len(set(train_data.samples) & set(validation_data.samples)):
        raise RuntimeError("Training and validation datasets share image paths.")

    hard_negative_paths = _hard_negative_paths(dataset_dir)
    sample_weights = []
    for path, target in train_data.samples:
        weight = 1.0 / train_counts[target]
        if target == 1 and str(Path(path).resolve()) in hard_negative_paths:
            weight *= hard_negative_boost
        sample_weights.append(weight)
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(train_data),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_data, validation_data, train_loader, validation_loader, train_counts


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    loss_total = 0.0
    correct = 0
    seen = 0
    context = torch.enable_grad if training else torch.inference_mode
    with context():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if optimizer:
                loss.backward()
                optimizer.step()
            loss_total += float(loss.item()) * labels.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            seen += labels.size(0)
    if not seen:
        raise RuntimeError("Cannot evaluate an empty data loader.")
    return loss_total / seen, correct / seen


def train(args: argparse.Namespace) -> None:
    dataset_dir = Path(args.dataset).resolve()
    if not (dataset_dir / "train").is_dir() or not (dataset_dir / "validation").is_dir():
        raise FileNotFoundError(
            f"Prepared data not found at {dataset_dir}; run "
            "`python Backend/prepare_mango_presence_data.py` first."
        )

    _set_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    train_data, validation_data, train_loader, validation_loader, train_counts = _loaders(
        dataset_dir,
        args.batch_size,
        args.workers,
        args.seed,
        args.hard_negative_boost,
    )
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    initial_checkpoint_path = (
        Path(args.initial_checkpoint).resolve()
        if args.initial_checkpoint
        else None
    )
    model = create_model(
        pretrained=not args.no_pretrained and initial_checkpoint_path is None
    )
    if initial_checkpoint_path is not None:
        checkpoint = torch.load(
            initial_checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if checkpoint.get("class_names") != list(CLASS_NAMES):
            raise RuntimeError("Initial checkpoint class names do not match.")
        if checkpoint.get("input_size") != IMAGE_SIZE:
            raise RuntimeError("Initial checkpoint input size does not match.")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )
    checkpoint_path = Path(args.checkpoint_output).resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")

    print(
        f"Device: {device}; train={len(train_data)}; validation={len(validation_data)}; "
        f"train_class_counts={dict(train_counts)}; classes={train_data.classes}; "
        f"hard_negative_boost={args.hard_negative_boost}",
        flush=True,
    )
    for epoch in range(args.epochs):
        train_loss, train_accuracy = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
        )
        validation_loss, validation_accuracy = _run_epoch(
            model,
            validation_loader,
            criterion,
            device,
        )
        scheduler.step(validation_loss)
        learning_rate = optimizer.param_groups[0]["lr"]
        print(
            f"epoch={epoch + 1}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_accuracy={train_accuracy:.4f} "
            f"validation_loss={validation_loss:.4f} "
            f"validation_accuracy={validation_accuracy:.4f} "
            f"learning_rate={learning_rate:.6g}",
            flush=True,
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            state_dict = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            torch.save(
                {
                    "model_state_dict": state_dict,
                    "class_names": list(CLASS_NAMES),
                    "input_size": IMAGE_SIZE,
                    "validation_loss": validation_loss,
                    "validation_accuracy": validation_accuracy,
                    "epoch": epoch + 1,
                    "seed": args.seed,
                    "initial_checkpoint": (
                        str(initial_checkpoint_path)
                        if initial_checkpoint_path is not None
                        else None
                    ),
                    "hard_negative_boost": args.hard_negative_boost,
                    "train_class_counts": dict(train_counts),
                },
                checkpoint_path,
            )
            print(f"Saved best checkpoint: {checkpoint_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a MobileNetV3-Small presence gate.")
    parser.add_argument("--dataset", default=str(DATASET_DIR))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--initial-checkpoint")
    parser.add_argument("--checkpoint-output", default=str(CHECKPOINT_PATH))
    parser.add_argument("--hard-negative-boost", type=float, default=3.0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.workers < 0
        or args.torch_threads < 1
        or args.hard_negative_boost < 1.0
    ):
        parser.error(
            "Epochs and batch size must be positive, workers non-negative, threads positive, "
            "and hard-negative boost at least 1."
        )
    train(args)


if __name__ == "__main__":
    main()
