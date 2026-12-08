import numpy as np
from PIL import Image


IMAGE_SIZE = 224
RESIZE_SIZE = 256
CLASS_NAMES = ("mango", "not_mango")
NORMALIZE_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
NORMALIZE_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
MAX_VALIDATION_FALSE_ACCEPTANCE_RATE = 0.01


def create_model(pretrained: bool = False):
    import torch
    from torchvision import models

    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    final_layer = model.classifier[-1]
    model.classifier[-1] = torch.nn.Linear(final_layer.in_features, len(CLASS_NAMES))
    return model


def preprocess_presence_image(image: Image.Image) -> np.ndarray:
    width, height = image.size
    if width < height:
        resized_size = (RESIZE_SIZE, int(RESIZE_SIZE * height / width))
    else:
        resized_size = (int(RESIZE_SIZE * width / height), RESIZE_SIZE)

    resized = image.resize(resized_size, Image.Resampling.BILINEAR)
    try:
        left = max(0, int(round((resized.width - IMAGE_SIZE) / 2.0)))
        top = max(0, int(round((resized.height - IMAGE_SIZE) / 2.0)))
        cropped = resized.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
        try:
            pixels = np.asarray(cropped, dtype=np.float32).transpose(2, 0, 1) / 255.0
            pixels = (pixels - NORMALIZE_MEAN) / NORMALIZE_STD
            return np.ascontiguousarray(pixels[None, ...], dtype=np.float32)
        finally:
            cropped.close()
    finally:
        resized.close()


def calibrate_threshold(
    labels: np.ndarray,
    mango_scores: np.ndarray,
    max_false_acceptance_rate: float = MAX_VALIDATION_FALSE_ACCEPTANCE_RATE,
) -> tuple[float, dict[str, float | int]]:
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    mango_scores = np.asarray(mango_scores, dtype=np.float64).reshape(-1)
    if labels.size == 0 or labels.size != mango_scores.size:
        raise ValueError("Threshold calibration requires matching non-empty labels and scores.")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("Threshold calibration requires both mango and non-mango samples.")
    if not 0.0 <= max_false_acceptance_rate < 1.0:
        raise ValueError("The maximum validation false-acceptance rate must be in [0, 1).")
    if not np.isfinite(mango_scores).all() or np.any(mango_scores < 0) or np.any(mango_scores > 1):
        raise ValueError("Threshold calibration scores must be finite probabilities.")

    thresholds = np.unique(np.concatenate(([0.0], mango_scores, [1.0])))
    best_threshold: float | None = None
    best_key = (-1.0, float("-inf"))
    best_counts = (0, 0, 0, 0)
    for threshold in thresholds:
        predictions = mango_scores >= threshold
        true_positive = int(np.count_nonzero(predictions & (labels == 0)))
        false_positive = int(np.count_nonzero(predictions & (labels == 1)))
        false_negative = int(np.count_nonzero(~predictions & (labels == 0)))
        true_negative = int(np.count_nonzero(~predictions & (labels == 1)))
        false_acceptance_rate = (
            false_positive / (false_positive + true_negative)
            if false_positive + true_negative
            else 0.0
        )
        if false_acceptance_rate > max_false_acceptance_rate:
            continue
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        key = (recall, -float(threshold))
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_counts = (true_positive, false_positive, false_negative, true_negative)

    if best_threshold is None:
        raise RuntimeError(
            "No score threshold satisfies the requested false-acceptance constraint."
        )

    true_positive, false_positive, false_negative, true_negative = best_counts
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_acceptance_rate = (
        false_positive / (false_positive + true_negative)
        if false_positive + true_negative
        else 0.0
    )
    return best_threshold, {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_acceptance_rate": false_acceptance_rate,
        "max_false_acceptance_rate": max_false_acceptance_rate,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }
