import hashlib
import io
import random
import shutil
from pathlib import Path

import imagehash
from PIL import Image, UnidentifiedImageError


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "Datasets"
TRAIN_DIR = DATASETS_DIR / "train"
TEST_DIR = DATASETS_DIR / "test"
WEB_V2_DIR = DATASETS_DIR / "web_mangoes_v2"
WEB_V3_DIR = DATASETS_DIR / "web_mangoes_v3"
PHASH_DISTANCE_LIMIT = 4
MAX_NEW_IMAGES_PER_CLASS = 150
CLASSES = ("Alphanso", "bangenpally", "kesar", "malgoa", "malika", "totapuri")
ALIASES = {
    "Alphanso": ("alphanso", "alphonso", "hapus", "haapus"),
    "bangenpally": ("bangenpally", "banganapalli", "banganapalle", "benishan"),
    "kesar": ("kesar",),
    "malgoa": ("malgoa", "malgova", "malgoba"),
    "malika": ("malika", "mallika"),
    "totapuri": ("totapuri",),
}


def class_from_folder(folder_name: str) -> str | None:
    normalized = "".join(character.lower() for character in folder_name if character.isalnum())
    for class_name, aliases in ALIASES.items():
        if any("".join(character for character in alias if character.isalnum()) in normalized for alias in aliases):
            return class_name
    return None


def class_for_path(path: Path) -> str | None:
    for parent in path.parents:
        if parent == WEB_V3_DIR:
            break
        class_name = class_from_folder(parent.name)
        if class_name is not None:
            return class_name
    return None


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.rglob("*") if path.is_file())


def normalized_image(path: Path) -> tuple[str, str, int, bytes]:
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as opened:
        opened.load()
        if opened.width < 100 or opened.height < 100:
            raise ValueError("image is smaller than 100x100 pixels")
        image = opened.convert("RGB")
        phash = int(str(imagehash.phash(image)), 16)
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=95, optimize=True)
    jpeg_bytes = output.getvalue()
    return hashlib.md5(raw).hexdigest(), hashlib.md5(jpeg_bytes).hexdigest(), phash, jpeg_bytes


def index_existing() -> tuple[set[str], list[int]]:
    md5_hashes: set[str] = set()
    phash_values: list[int] = []
    for directory in (TRAIN_DIR, TEST_DIR, WEB_V2_DIR):
        for path in image_files(directory):
            try:
                raw_md5, _, phash, _ = normalized_image(path)
            except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError):
                continue
            md5_hashes.add(raw_md5)
            phash_values.append(phash)
    return md5_hashes, phash_values


def is_near_duplicate(phash: int, known_phashes: list[int]) -> bool:
    return any((phash ^ previous).bit_count() <= PHASH_DISTANCE_LIMIT for previous in known_phashes)


def already_imported(path: Path, class_name: str, raw_md5: str) -> bool:
    if not path.name.lower().startswith("v3_"):
        return False
    for directory in (TRAIN_DIR, TEST_DIR):
        imported = directory / class_name / path.name
        if imported.is_file() and hashlib.md5(imported.read_bytes()).hexdigest() == raw_md5:
            return True
    return False


def copy_without_overwrite(source: Path, destination: Path) -> bool:
    if destination.exists():
        if hashlib.md5(source.read_bytes()).digest() == hashlib.md5(destination.read_bytes()).digest():
            return False
        raise RuntimeError(f"Refusing to overwrite an existing file: {destination}")
    shutil.copy2(source, destination)
    return True


def main() -> None:
    train_classes = sorted(path.name for path in TRAIN_DIR.iterdir() if path.is_dir())
    test_classes = sorted(path.name for path in TEST_DIR.iterdir() if path.is_dir())
    if train_classes != list(CLASSES) or test_classes != list(CLASSES):
        raise RuntimeError(
            f"Expected the exact six train/test classes {list(CLASSES)}; "
            f"found train={train_classes}, test={test_classes}."
        )
    if not WEB_V3_DIR.is_dir():
        raise FileNotFoundError(f"Missing local image directory: {WEB_V3_DIR}")

    print("Classes:", ", ".join(train_classes))
    known_md5, known_phashes = index_existing()
    kept_images = {class_name: [] for class_name in train_classes}
    removed_invalid = {class_name: 0 for class_name in train_classes}
    removed_duplicates = {class_name: 0 for class_name in train_classes}
    unclassified = 0

    for path in image_files(WEB_V3_DIR):
        class_name = class_for_path(path)
        if class_name is None:
            unclassified += 1
            continue

        try:
            raw_md5, jpeg_md5, phash, jpeg_bytes = normalized_image(path)
        except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError):
            path.unlink()
            removed_invalid[class_name] += 1
            continue

        if already_imported(path, class_name, raw_md5):
            continue
        if raw_md5 in known_md5 or jpeg_md5 in known_md5 or is_near_duplicate(phash, known_phashes):
            path.unlink()
            removed_duplicates[class_name] += 1
            continue

        filename = f"v3_{hashlib.sha256(jpeg_bytes).hexdigest()[:20]}.jpg"
        class_dir = WEB_V3_DIR / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        normalized_path = class_dir / filename
        if normalized_path != path:
            if normalized_path.exists():
                if normalized_path.read_bytes() != jpeg_bytes:
                    raise RuntimeError(f"Refusing to overwrite a conflicting image: {normalized_path}")
            else:
                normalized_path.write_bytes(jpeg_bytes)
        kept_images[class_name].append(normalized_path)
        known_md5.update((raw_md5, jpeg_md5))
        known_phashes.append(phash)

    added_train = {class_name: 0 for class_name in train_classes}
    added_test = {class_name: 0 for class_name in train_classes}
    for class_index, class_name in enumerate(train_classes):
        candidates = sorted(set(kept_images[class_name]))
        random.Random(2026 + class_index).shuffle(candidates)
        selected = candidates[:MAX_NEW_IMAGES_PER_CLASS]
        if len(selected) > 1:
            train_count = max(1, min(len(selected) - 1, round(len(selected) * 0.8)))
        else:
            train_count = len(selected)

        for index, source in enumerate(selected):
            split_dir = TRAIN_DIR if index < train_count else TEST_DIR
            destination = split_dir / class_name / source.name
            was_added = copy_without_overwrite(source, destination)
            if was_added:
                if split_dir == TRAIN_DIR:
                    added_train[class_name] += 1
                else:
                    added_test[class_name] += 1

    print(
        "\nVariety       Clean Unique  Invalid Removed  Duplicates Removed  "
        "Added Train  Added Test"
    )
    print("-" * 82)
    for class_name in train_classes:
        print(
            f"{class_name:<14} {len(kept_images[class_name]):>12} "
            f"{removed_invalid[class_name]:>16} {removed_duplicates[class_name]:>19} "
            f"{added_train[class_name]:>12} {added_test[class_name]:>11}"
        )
    print(f"\nUnclassified files left untouched: {unclassified}")
    print("Valid source images were retained; normalized RGB JPEG copies are stored in web_mangoes_v3.")


if __name__ == "__main__":
    main()
