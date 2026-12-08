import argparse
import csv
import hashlib
import json
import random
import shutil
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import URLError

import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageFile, ImageOps, UnidentifiedImageError


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "Datasets"
POSITIVE_TRAIN_DIR = DATASETS_DIR / "train"
POSITIVE_TEST_DIR = DATASETS_DIR / "test"
CACHE_DIR = DATASETS_DIR / "open_images_cache"
OUTPUT_DIR = DATASETS_DIR / "mango_presence_v2"
OPEN_IMAGES_BASE = "https://storage.googleapis.com/openimages/v7"
OPEN_IMAGES_METADATA_URL = (
    "https://storage.googleapis.com/openimages/2018_04/validation/"
    "validation-images-with-rotation.csv"
)
OPEN_IMAGES_IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{image_id}.jpg"
LICENSE_URL = "https://creativecommons.org/licenses/by/2.0/"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
PHASH_DISTANCE_LIMIT = 4
TRAIN_CLASSES = (
    "Alphanso",
    "bangenpally",
    "kesar",
    "malgoa",
    "malika",
    "totapuri",
)
Image.MAX_IMAGE_PIXELS = 20_000_000
NEGATIVE_CATEGORIES = (
    "Apple",
    "Banana",
    "Orange (fruit)",
    "Papaya",
    "Lemon (plant)",
    "Pear",
    "Peach",
    "Pineapple",
    "Strawberry",
    "Watermelon",
    "Grapefruit",
    "Avocado",
    "Broccoli",
    "Carrot",
    "Cucumber",
    "Tomato",
    "Pumpkin",
    "Potato",
    "Bell pepper",
    "Eggplant",
    "Cabbage",
    "Corn",
    "Lettuce",
    "Human face",
    "Person",
    "Cat",
    "Dog",
    "Bird",
    "Horse",
    "Sheep",
    "Car",
    "Bus",
    "Bicycle",
    "Truck",
    "Motorcycle",
    "Chair",
    "Table",
    "Bottle",
    "Cup",
    "Book",
    "Mobile phone",
    "Landscape",
    "Natural landscape",
    "Building",
    "House",
    "Tree",
    "Plant",
    "Leaf",
)


def _download_file(url: str, destination: Path) -> None:
    if destination.is_file() and destination.stat().st_size:
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "AamScan-MangoPresence/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        with temporary_path.open("wb") as output:
            shutil.copyfileobj(response, output)
    temporary_path.replace(destination)


def _load_open_images_candidates() -> tuple[list[dict[str, str]], dict[str, int]]:
    class_path = CACHE_DIR / "oidv7-class-descriptions.csv"
    label_path = CACHE_DIR / "oidv7-val-annotations-human-imagelabels.csv"
    metadata_path = CACHE_DIR / "validation-images-with-rotation.csv"

    _download_file(f"{OPEN_IMAGES_BASE}/oidv7-class-descriptions.csv", class_path)
    _download_file(
        f"{OPEN_IMAGES_BASE}/oidv7-val-annotations-human-imagelabels.csv",
        label_path,
    )
    _download_file(OPEN_IMAGES_METADATA_URL, metadata_path)

    with class_path.open(encoding="utf-8-sig", newline="") as source:
        class_rows = list(csv.DictReader(source))
    name_to_id = {
        row["DisplayName"].strip().casefold(): row["LabelName"]
        for row in class_rows
    }
    mango_id = name_to_id.get("mango")
    category_ids = {
        category: name_to_id.get(category.casefold())
        for category in NEGATIVE_CATEGORIES
    }
    available_categories = {
        category: class_id
        for category, class_id in category_ids.items()
        if class_id is not None
    }
    missing_categories = sorted(set(NEGATIVE_CATEGORIES) - set(available_categories))
    if missing_categories:
        print("Open Images categories not present; skipping:", ", ".join(missing_categories))
    if mango_id is None:
        raise RuntimeError("Open Images class descriptions do not contain a Mango class.")

    metadata: dict[str, dict[str, str]] = {}
    with metadata_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row.get("License") == LICENSE_URL:
                metadata[row["ImageID"]] = row

    category_by_id = {class_id: name for name, class_id in available_categories.items()}
    candidates_by_category: dict[str, set[str]] = defaultdict(set)
    mango_ids: set[str] = set()
    with label_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if float(row["Confidence"]) < 1:
                continue
            image_id = row["ImageID"]
            label_id = row["LabelName"]
            if label_id == mango_id:
                mango_ids.add(image_id)
            category = category_by_id.get(label_id)
            if category:
                candidates_by_category[category].add(image_id)

    filtered: dict[str, list[str]] = {}
    for category, image_ids in candidates_by_category.items():
        filtered[category] = sorted(
            image_id
            for image_id in image_ids
            if image_id not in mango_ids and image_id in metadata
        )

    counts = {category: len(image_ids) for category, image_ids in filtered.items()}
    images: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    categories = sorted(filtered)
    for category in categories:
        for image_id in filtered[category]:
            if image_id in seen_ids:
                continue
            seen_ids.add(image_id)
            images.append({**metadata[image_id], "category": category})
    return images, counts


def _balanced_candidates(
    candidates: list[dict[str, str]],
    target_count: int,
    seed: int,
) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in candidates:
        grouped[row["category"]].append(row)

    rng = random.Random(seed)
    categories = sorted(grouped)
    for rows in grouped.values():
        rng.shuffle(rows)
    rng.shuffle(categories)

    selected: list[dict[str, str]] = []
    selected_ids: set[str] = set()
    offsets = {category: 0 for category in categories}
    while len(selected) < target_count:
        advanced = False
        for category in categories:
            rows = grouped[category]
            offset = offsets[category]
            while offset < len(rows) and rows[offset]["ImageID"] in selected_ids:
                offset += 1
            offsets[category] = offset
            if offset >= len(rows):
                continue
            row = rows[offset]
            offsets[category] += 1
            selected.append(row)
            selected_ids.add(row["ImageID"])
            advanced = True
            if len(selected) == target_count:
                break
        if not advanced:
            break
    return selected


def _download_one(row: dict[str, str]) -> tuple[str, str | None]:
    image_id = row["ImageID"]
    path = CACHE_DIR / "images" / f"{image_id}.jpg"
    error: Exception | None = None
    for attempt in range(3):
        try:
            _download_file(OPEN_IMAGES_IMAGE_URL.format(image_id=image_id), path)
            with Image.open(path) as image:
                image.verify()
            return image_id, None
        except (OSError, UnidentifiedImageError, TimeoutError, URLError) as exc:
            error = exc
            path.unlink(missing_ok=True)
            path.with_suffix(path.suffix + ".part").unlink(missing_ok=True)
            time.sleep(0.25 * (attempt + 1))
    return image_id, str(error)


def _perceptual_hash(path: Path) -> imagehash.ImageHash:
    with Image.open(path) as source:
        return imagehash.phash(source.convert("RGB"))


def _is_near_duplicate(candidate_hash: imagehash.ImageHash, known_hashes: list[imagehash.ImageHash]) -> bool:
    return any(candidate_hash - previous <= PHASH_DISTANCE_LIMIT for previous in known_hashes)


def _copy_image(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        source.hardlink_to(destination)
    except OSError:
        shutil.copy2(source, destination)


def _positive_images() -> tuple[
    list[tuple[str, Path]],
    list[tuple[str, Path]],
    set[str],
    list[imagehash.ImageHash],
]:
    train_images = [
        (class_name, path)
        for class_name in TRAIN_CLASSES
        for path in sorted((POSITIVE_TRAIN_DIR / class_name).iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    test_images = [
        (class_name, path)
        for class_name in TRAIN_CLASSES
        for path in sorted((POSITIVE_TEST_DIR / class_name).iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not train_images or not test_images:
        raise FileNotFoundError("Expected the existing six-class train and test image folders.")

    test_hashes: set[str] = set()
    test_phashes: list[imagehash.ImageHash] = []
    for _, path in test_images:
        test_hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
        test_phashes.append(_perceptual_hash(path))

    kept_train: list[tuple[str, Path]] = []
    seen_train_hashes: set[str] = set()
    train_phashes: list[imagehash.ImageHash] = []
    removed = 0
    for class_name, path in train_images:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        perceptual_hash = _perceptual_hash(path)
        if digest in test_hashes or _is_near_duplicate(perceptual_hash, test_phashes):
            removed += 1
            continue
        if digest in seen_train_hashes or _is_near_duplicate(perceptual_hash, train_phashes):
            removed += 1
            continue
        kept_train.append((class_name, path))
        seen_train_hashes.add(digest)
        train_phashes.append(perceptual_hash)
    print(
        f"Positive audit: {len(train_images)} train images, {len(test_images)} "
        f"test images; excluded {removed} exact/near-duplicate training images "
        f"(perceptual distance <= {PHASH_DISTANCE_LIMIT})."
    )
    return kept_train, test_images, test_hashes | seen_train_hashes, test_phashes + train_phashes


def _write_synthetic_image(
    destination: Path,
    rng: random.Random,
    seed: int,
    used_solid_colors: set[tuple[int, int, int]],
) -> None:
    width = height = 224
    mode = seed % 4
    if mode == 0:
        palette = (
            (255, 242, 0),
            (0, 180, 0),
            (230, 20, 35),
            (255, 255, 255),
            (20, 20, 20),
            (0, 90, 220),
            (180, 30, 180),
            (250, 130, 20),
        )
        color = palette[(seed // 4) % len(palette)]
        if color in used_solid_colors:
            while color in used_solid_colors:
                base_color = palette[(seed // 4) % len(palette)]
                color = tuple(
                    max(0, min(255, base_color[channel] + rng.randint(-40, 40)))
                    for channel in range(3)
                )
        used_solid_colors.add(color)
        image = Image.new("RGB", (width, height), color)
    elif mode == 1:
        first = np.array([rng.randrange(256) for _ in range(3)], dtype=np.float32)
        second = np.array([rng.randrange(256) for _ in range(3)], dtype=np.float32)
        axis = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
        pixels = (first[None, None, :] * (1 - axis) + second[None, None, :] * axis)
        pixels = np.repeat(pixels, width, axis=1).clip(0, 255).astype(np.uint8)
        image = Image.fromarray(pixels, "RGB")
    elif mode == 2:
        small = np.random.default_rng(seed).integers(0, 256, (16, 16, 3), dtype=np.uint8)
        image = Image.fromarray(small, "RGB").resize((width, height), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(image)
        for _ in range(25):
            x1, y1 = rng.randrange(width), rng.randrange(height)
            x2, y2 = rng.randrange(width), rng.randrange(height)
            color = tuple(rng.randrange(256) for _ in range(3))
            draw.line((x1, y1, x2, y2), fill=color, width=rng.randrange(1, 6))
    else:
        pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
        image = Image.fromarray(pixels, "RGB")
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", optimize=True)
    image.close()


def _split_counts(total: int, synthetic_fraction: float) -> tuple[int, int]:
    synthetic = round(total * synthetic_fraction)
    return total - synthetic, synthetic


def _prepare_dataset(args: argparse.Namespace) -> None:
    if ImageFile.LOAD_TRUNCATED_IMAGES:
        raise RuntimeError("Pillow truncated-image loading must remain disabled during data preparation.")

    output_dir = Path(args.output).resolve()
    train_images, test_images, positive_sha256, positive_phashes = _positive_images()
    random.Random(args.seed).shuffle(train_images)
    validation_count = max(1, round(len(train_images) * args.validation_fraction))
    positive_by_split = {
        "train": train_images[validation_count:],
        "validation": train_images[:validation_count],
        "test": test_images,
    }
    positive_counts = {split: len(images) for split, images in positive_by_split.items()}
    negative_counts = dict(positive_counts)
    real_counts: dict[str, int] = {}
    synthetic_counts: dict[str, int] = {}
    for split, count in negative_counts.items():
        real_counts[split], synthetic_counts[split] = _split_counts(
            count,
            args.synthetic_fraction,
        )
    required_real = sum(real_counts.values())
    candidate_count = min(
        args.max_downloads,
        required_real + max(args.download_buffer, round(required_real * 0.35)),
    )

    candidates, category_counts = _load_open_images_candidates()
    print(
        f"Open Images V7 validation candidates: {len(candidates)} licensed images "
        f"across {len(category_counts)} negative categories."
    )
    chosen = _balanced_candidates(candidates, candidate_count, args.seed)
    if len(chosen) < required_real:
        raise RuntimeError(
            f"Only {len(chosen)} licensed candidates were found, but {required_real} "
            "real negatives are required. Lower the synthetic fraction or adjust "
            "the class list."
        )

    print(f"Downloading up to {len(chosen)} Open Images examples...")
    errors: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(_download_one, row) for row in chosen]
        downloaded_ids: set[str] = set()
        for future in as_completed(futures):
            image_id, error = future.result()
            if error:
                errors.append((image_id, error))
            else:
                downloaded_ids.add(image_id)
    if errors:
        print(f"Open Images downloads failed for {len(errors)} images; they will be skipped.")

    selected_real: list[dict[str, str]] = []
    seen_sha256: set[str] = set()
    selected_phashes: list[imagehash.ImageHash] = []
    for row in chosen:
        image_id = row["ImageID"]
        if image_id not in downloaded_ids:
            continue
        path = CACHE_DIR / "images" / f"{image_id}.jpg"
        try:
            with Image.open(path) as source:
                if (
                    min(source.size) < 64
                    or source.width * source.height > 20_000_000
                    or max(source.size) > 8192
                ):
                    continue
                with ImageOps.exif_transpose(source) as oriented:
                    oriented.load()
                    with oriented.convert("RGB") as rgb:
                        rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
                        normalized = CACHE_DIR / "normalized" / f"{image_id}.jpg"
                        normalized.parent.mkdir(parents=True, exist_ok=True)
                        rgb.save(normalized, format="JPEG", quality=90, optimize=True)
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
            continue

        normalized = CACHE_DIR / "normalized" / f"{image_id}.jpg"
        digest = hashlib.sha256(normalized.read_bytes()).hexdigest()
        perceptual_hash = _perceptual_hash(normalized)
        if (
            digest in seen_sha256
            or digest in positive_sha256
            or _is_near_duplicate(perceptual_hash, selected_phashes)
            or _is_near_duplicate(perceptual_hash, positive_phashes)
        ):
            continue
        seen_sha256.add(digest)
        selected_phashes.append(perceptual_hash)
        selected_real.append({**row, "normalized_path": str(normalized)})
        if len(selected_real) >= required_real:
            break

    if len(selected_real) < required_real:
        raise RuntimeError(
            f"Only {len(selected_real)} valid, deduplicated Open Images negatives "
            f"were downloaded; {required_real} are required. Re-run after checking "
            "network access, or use --synthetic-fraction to set a higher fraction."
        )

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite the existing prepared dataset: {output_dir}"
        )

    rng = random.Random(args.seed)
    selected_real.sort(key=lambda row: row["ImageID"])
    rng.shuffle(selected_real)
    real_offsets = 0
    real_by_split: dict[str, list[dict[str, str]]] = {}
    for split in ("train", "validation", "test"):
        count = real_counts[split]
        real_by_split[split] = selected_real[real_offsets : real_offsets + count]
        real_offsets += count

    manifest_path = output_dir / "manifest.csv"
    attribution_path = output_dir / "open_images_attribution.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, str]] = []
    attribution_rows: list[dict[str, str]] = []
    used_solid_colors: set[tuple[int, int, int]] = set()
    for split, positives in positive_by_split.items():
        for class_name, source in positives:
            destination_name = f"{class_name}__{source.name}"
            destination = output_dir / split / "mango" / destination_name
            _copy_image(source, destination)
            manifest_rows.append(
                {
                    "split": split,
                    "label": "mango",
                    "category": class_name,
                    "source": "existing_project_dataset",
                    "source_id": source.name,
                    "path": str(destination.relative_to(output_dir)),
                    "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "license": "",
                    "author": "",
                    "landing_url": "",
                }
            )

        for row in real_by_split[split]:
            source = Path(row["normalized_path"])
            destination_name = f"openimages_{row['ImageID']}.jpg"
            destination = output_dir / split / "not_mango" / destination_name
            _copy_image(source, destination)
            manifest_rows.append(
                {
                    "split": split,
                    "label": "not_mango",
                    "category": row["category"],
                    "source": "Open Images V7 validation",
                    "source_id": row["ImageID"],
                    "path": str(destination.relative_to(output_dir)),
                    "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                    "license": row["License"],
                    "author": row.get("Author", ""),
                    "landing_url": row.get("OriginalLandingURL", ""),
                }
            )
            attribution_rows.append(
                {
                    "image_id": row["ImageID"],
                    "category": row["category"],
                    "author": row.get("Author", ""),
                    "author_profile_url": row.get("AuthorProfileURL", ""),
                    "landing_url": row.get("OriginalLandingURL", ""),
                    "original_url": row.get("OriginalURL", ""),
                    "license": row["License"],
                }
            )

        synthetic_dir = output_dir / split / "not_mango"
        synthetic_dir.mkdir(parents=True, exist_ok=True)
        for index in range(synthetic_counts[split]):
            seed = args.seed + index + {"train": 10_000, "validation": 20_000, "test": 30_000}[split]
            destination = synthetic_dir / f"synthetic_{index:05d}.png"
            _write_synthetic_image(destination, rng, seed, used_solid_colors)
            manifest_rows.append(
                {
                    "split": split,
                    "label": "not_mango",
                    "category": ("solid", "gradient", "texture", "noise")[seed % 4],
                    "source": "synthetic",
                    "source_id": f"{split}-{seed}",
                    "path": str(destination.relative_to(output_dir)),
                    "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                    "license": "",
                    "author": "",
                    "landing_url": "",
                }
            )

    manifest_hashes = [row["sha256"] for row in manifest_rows]
    if len(set(manifest_hashes)) != len(manifest_hashes):
        raise RuntimeError("The prepared dataset contains exact duplicate image content.")

    with manifest_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    with attribution_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(attribution_rows[0]))
        writer.writeheader()
        writer.writerows(attribution_rows)

    report = {
        "source": "Open Images V7 human-verified validation labels; CC BY 2.0 images",
        "seed": args.seed,
        "positive_counts": positive_counts,
        "negative_counts": negative_counts,
        "real_open_images_counts": real_counts,
        "synthetic_counts": synthetic_counts,
        "open_images_categories_available": category_counts,
        "download_failures": len(errors),
        "positive_near_duplicate_distance": PHASH_DISTANCE_LIMIT,
        "open_images_license": LICENSE_URL,
        "label_coverage_caveat": (
            "Open Images human labels are not exhaustive. Images without a positive "
            "Mango label are hard negative candidates, not individually verified "
            "mango-free ground truth."
        ),
    }
    (output_dir / "preparation_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    for split in ("train", "validation", "test"):
        print(
            f"{split}: mango={positive_counts[split]}, "
            f"not_mango={negative_counts[split]} "
            f"(Open Images={real_counts[split]}, synthetic={synthetic_counts[split]})"
        )
    print(f"Prepared dataset: {output_dir}")
    print(f"Image attribution records: {attribution_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build deduplicated mango-presence train/validation/test data."
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--synthetic-fraction", type=float, default=0.4)
    parser.add_argument("--download-buffer", type=int, default=250)
    parser.add_argument("--max-downloads", type=int, default=4500)
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    args = parser.parse_args()
    if not 0 <= args.synthetic_fraction < 1:
        parser.error("--synthetic-fraction must be in [0, 1).")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be in (0, 1).")
    if args.workers < 1:
        parser.error("--workers must be at least one.")
    _prepare_dataset(args)


if __name__ == "__main__":
    main()
