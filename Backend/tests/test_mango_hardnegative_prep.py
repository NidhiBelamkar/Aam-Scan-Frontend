import imagehash
import numpy as np

from Backend.prepare_mango_hard_negatives import _near_duplicate_split


def test_near_duplicate_check_reports_previous_split():
    original = imagehash.ImageHash(np.zeros(64, dtype=np.bool_))
    near_duplicate_bits = np.zeros(64, dtype=np.bool_)
    near_duplicate_bits[0] = True
    near_duplicate = imagehash.ImageHash(near_duplicate_bits)

    assert _near_duplicate_split(near_duplicate, [(original, "train")]) == "train"


def test_near_duplicate_check_keeps_distant_images():
    original = imagehash.ImageHash(np.zeros(64, dtype=np.bool_))
    distant = imagehash.ImageHash(np.ones(64, dtype=np.bool_))

    assert _near_duplicate_split(distant, [(original, "train")]) is None
