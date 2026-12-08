import csv

import torch
from PIL import Image
from torch.utils.data import WeightedRandomSampler

from Backend.train_mango_presence import _RandomShadow, _loaders


def _write_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (48, 48), color=(200, 160, 90)).save(path)


def test_random_shadow_produces_a_valid_augmentation():
    image = Image.new("RGB", (64, 64), color=(200, 160, 90))

    shadowed = _RandomShadow(probability=1.0)(image)

    assert shadowed.size == image.size
    assert shadowed.mode == "RGB"
    assert shadowed.tobytes() != image.tobytes()


def test_training_loader_oversamples_mined_hard_negatives(tmp_path):
    dataset_dir = tmp_path / "dataset"
    _write_image(dataset_dir / "train" / "mango" / "positive.jpg")
    _write_image(dataset_dir / "train" / "not_mango" / "hard.jpg")
    _write_image(dataset_dir / "train" / "not_mango" / "ordinary.jpg")
    _write_image(dataset_dir / "validation" / "mango" / "positive.jpg")
    _write_image(dataset_dir / "validation" / "not_mango" / "negative.jpg")

    with (dataset_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["split", "label", "path", "hard_negative_mined"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "split": "train",
                "label": "not_mango",
                "path": "train/not_mango/hard.jpg",
                "hard_negative_mined": "true",
            }
        )

    train_data, _, train_loader, _, _ = _loaders(
        dataset_dir,
        batch_size=2,
        workers=0,
        seed=7,
        hard_negative_boost=3.0,
    )

    assert len(train_data) == 3
    assert isinstance(train_loader.sampler, WeightedRandomSampler)
    sample_weights = train_loader.sampler.weights
    assert sample_weights[1] > sample_weights[2]
    assert torch.isfinite(sample_weights).all()
