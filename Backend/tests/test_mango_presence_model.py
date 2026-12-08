import numpy as np
import pytest
from PIL import Image

from Backend.mango_presence_model import calibrate_threshold, preprocess_presence_image


def test_calibrated_threshold_uses_validation_scores():
    labels = np.asarray([0, 0, 1, 1], dtype=np.int64)
    scores = np.asarray([0.9, 0.7, 0.4, 0.2], dtype=np.float64)

    threshold, metrics = calibrate_threshold(labels, scores)

    assert threshold == 0.7
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_threshold_calibration_requires_both_labels():
    with pytest.raises(ValueError, match="both mango and non-mango"):
        calibrate_threshold(np.asarray([0, 0]), np.asarray([0.8, 0.9]))


def test_threshold_calibration_limits_validation_false_accepts():
    labels = np.asarray([0, 0, 1, 1], dtype=np.int64)
    scores = np.asarray([0.9, 0.6, 0.8, 0.2], dtype=np.float64)

    threshold, metrics = calibrate_threshold(labels, scores)

    assert threshold == 0.9
    assert metrics["false_acceptance_rate"] == 0.0
    assert metrics["max_false_acceptance_rate"] == 0.01
    assert metrics["recall"] == 0.5


def test_presence_preprocessing_matches_fixed_nchw_input():
    image = Image.new("RGB", (400, 250), color=(200, 120, 40))

    tensor = preprocess_presence_image(image)

    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()
