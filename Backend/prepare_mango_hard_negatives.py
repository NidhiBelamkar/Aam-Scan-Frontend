import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import imagehash
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFile, ImageOps


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from Backend.mango_presence_model import preprocess_presence_image  # noqa: E402


DATASETS_DIR = ROOT_DIR / "Datasets"
BASE_DATASET_DIR = DATASETS_DIR / "mango_presence_v2"
OUTPUT_DIR = DATASETS_DIR / "mango_presence_hard_v1"
CACHE_DIR = DATASETS_DIR / "mango_presence_hard_cache"
OPEN_IMAGES_CACHE = DATASETS_DIR / "open_images_hard_cache"
BASE_PRESENCE_MODEL = ROOT_DIR / "Backend" / "mango_presence.onnx"
FRUITS360_REPOSITORY = "fruits-360/fruits-360-100x100"
FRUITS360_REVISION = "bed1c24ee70de1569272de3882fbde88211c08b5"
FRUITS360_LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
OPEN_IMAGES_LICENSE = "https://creativecommons.org/licenses/by/2.0/"
OPEN_IMAGES_TEST_LABELS_URL = (
    "https://storage.googleapis.com/openimages/v7/"
    "oidv7-test-annotations-human-imagelabels.csv"
)
OPEN_IMAGES_TEST_METADATA_URL = (
    "https://storage.googleapis.com/openimages/2018_04/test/"
    "test-images-with-rotation.csv"
)
OPEN_IMAGES_TEST_IMAGE_URL = (
    "https://open-images-dataset.s3.amazonaws.com/test/{image_id}.jpg"
)
CLASS_DESCRIPTIONS_PATH = DATASETS_DIR / "open_images_cache" / "oidv7-class-descriptions.csv"
MANGO_FRUITS360_FOLDERS = ("Mango 1", "Mango Red 1")
NEGATIVE_FRUITS360_PREFERENCES = {
    "apple": ("Apple Golden 1", "Apple Red 1"),
    "apricot": ("Apricot 1",),
    "avocado": ("Avocado Green 1",),
    "cantaloupe": ("Cantaloupe 1",),
    "guava": ("Guava 1",),
    "lemon": ("Lemon 1",),
    "nectarine": ("Nectarine 1", "Nectarine Flat 1"),
    "orange": ("Orange 1",),
    "papaya": ("Papaya 1",),
    "peach": ("Peach 1", "Peach Flat 1"),
    "pear": ("Pear 1",),
    "pepper": ("Pepper Yellow 1",),
    "plum": ("Plum 1",),
    "tomato": ("Tomato Yellow 1",),
}
OPEN_IMAGES_HARD_CLASSES = (
    "Apple",
    "Apricot",
    "Avocado",
    "Banana",
    "Ball",
    "Fruit",
    "Human face",
    "Lemon (plant)",
    "Orange (fruit)",
    "Papaya",
    "Peach",
    "Pear",
    "Person",
    "Toy",
    "Tomato",
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
PHASH_DISTANCE_LIMIT = 4
Image.MAX_IMAGE_PIXELS = 20_000_000


def _download(url: str, destination: Path) -> None:
    if destination.is_file() and destination.stat().st_size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "AamScan-MangoPresence/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        with temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
    temporary.replace(destination)


def _github_json(url: str, cache_path: Path) -> list[dict[str, object]]:
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "AamScan-MangoPresence/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        rows = json.load(response)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def _fruits360_directories(split: str) -> dict[str, list[str]]:
    cache_path = CACHE_DIR / "github-api" / f"{FRUITS360_REVISION}-{split}.json"
    url = (
        f"https://api.github.com/repos/{FRUITS360_REPOSITORY}/contents/"
        f"{split}?ref={FRUITS360_REVISION}"
    )
    rows = _github_json(url, cache_path)
    directories = {
        str(row["name"])
        for row in rows
        if row.get("type") == "dir"
    }

    mango_folders = [name for name in MANGO_FRUITS360_FOLDERS if name in directories]
    if len(mango_folders) != len(MANGO_FRUITS360_FOLDERS):
        raise RuntimeError(f"Fruits-360 {split} split is missing a Mango class folder.")

    negative_folders: dict[str, list[str]] = {}
    for category, preferred in NEGATIVE_FRUITS360_PREFERENCES.items():
        selected = [name for name in preferred if name in directories]
        if not selected:
            prefix = preferred[0].rsplit(" ", maxsplit=1)[0].casefold()
            selected = sorted(
                name
                for name in directories
                if name.casefold().startswith(prefix)
            )[:2]
        if selected:
            negative_folders[category] = selected

    required = {"apple", "apricot", "avocado", "lemon", "nectarine", "papaya", "peach"}
    missing = sorted(required - set(negative_folders))
    if missing:
        raise RuntimeError(f"Fruits-360 {split} split lacks required hard-negative classes: {missing}")
    return {"mango": mango_folders, **negative_folders}


def _sample_evenly(
    files: list[tuple[str, dict[str, object]]],
    limit: int,
) -> list[tuple[str, dict[str, object]]]:
    ordered = sorted(files, key=lambda row: (row[0], str(row[1]["name"])))
    if len(ordered) <= limit:
        return ordered
    indices = np.linspace(0, len(ordered) - 1, num=limit, dtype=np.int64)
    return [ordered[int(index)] for index in indices]


def _fruits360_files(
    source_split: str,
    category_folders: dict[str, list[str]],
    limits: dict[str, int],
) -> list[dict[str, str]]:
    split = "Training" if source_split == "train" else "Test"
    root_cache = CACHE_DIR / "github-api"
    selected: list[dict[str, str]] = []
    for category, folders in category_folders.items():
        candidates: list[tuple[str, dict[str, object]]] = []
        for folder in folders:
            folder_key = urllib.parse.quote(folder, safe="")
            cache_path = root_cache / f"{FRUITS360_REVISION}-{split}-{folder_key}.json"
            url = (
                f"https://api.github.com/repos/{FRUITS360_REPOSITORY}/contents/"
                f"{split}/{folder_key}?ref={FRUITS360_REVISION}"
            )
            rows = _github_json(url, cache_path)
            candidates.extend(
                (folder, row)
                for row in rows
                if row.get("type") == "file"
                and Path(str(row.get("name", ""))).suffix.lower() in IMAGE_EXTENSIONS
            )

        chosen = _sample_evenly(candidates, limits[category])
        for folder, row in chosen:
            name = str(row["name"])
            encoded_folder = urllib.parse.quote(folder, safe="")
            url = (
                f"https://raw.githubusercontent.com/{FRUITS360_REPOSITORY}/"
                f"{FRUITS360_REVISION}/{split}/{encoded_folder}/"
                f"{urllib.parse.quote(name, safe='')}"
            )
            selected.append(
                {
                    "category": category,
                    "folder": folder,
                    "name": name,
                    "source_split": split,
                    "url": url,
                }
            )
    return selected


def _download_fruits360_item(item: dict[str, str]) -> dict[str, str]:
    path = (
        CACHE_DIR
        / "fruits360"
        / item["source_split"]
        / item["folder"]
        / item["name"]
    )
    _download(item["url"], path)
    with Image.open(path) as image:
        image.verify()
    return {**item, "cache_path": str(path)}


def _copy_image(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite prepared sample: {destination}")
    try:
        source.hardlink_to(destination)
    except OSError:
        shutil.copy2(source, destination)


def _near_duplicate_split(
    perceptual_hash: imagehash.ImageHash,
    previous_hashes: list[tuple[imagehash.ImageHash, str]],
) -> str | None:
    return next(
        (
            previous_split
            for previous_hash, previous_split in previous_hashes
            if perceptual_hash - previous_hash <= PHASH_DISTANCE_LIMIT
        ),
        None,
    )


def _write_artificial_negative(destination: Path, seed: int) -> None:
    rng = random.Random(seed)
    width = height = 224
    base = tuple(rng.randint(35, 245) for _ in range(3))
    image = Image.new("RGB", (width, height), base)
    draw = ImageDraw.Draw(image, "RGBA")
    mode = seed % 3
    if mode == 0:
        tint = tuple(rng.randint(0, 255) for _ in range(3))
        image = Image.new("RGB", (width, height), tint)
        draw = ImageDraw.Draw(image, "RGBA")
        for _ in range(24):
            x = rng.randrange(width)
            y = rng.randrange(height)
            draw.line(
                (x, 0, min(width, x + rng.randint(-20, 20)), height),
                fill=(255, 255, 255, rng.randint(8, 24)),
                width=rng.randint(1, 4),
            )
    else:
        points = [
            (rng.randint(24, 42), rng.randint(92, 116)),
            (rng.randint(42, 63), rng.randint(60, 83)),
            (rng.randint(79, 102), rng.randint(35, 53)),
            (rng.randint(126, 150), rng.randint(33, 54)),
            (rng.randint(163, 183), rng.randint(55, 75)),
            (rng.randint(188, 203), rng.randint(84, 107)),
            (rng.randint(176, 195), rng.randint(117, 140)),
            (rng.randint(151, 170), rng.randint(150, 172)),
            (rng.randint(118, 142), rng.randint(177, 198)),
            (rng.randint(84, 107), rng.randint(175, 195)),
            (rng.randint(56, 76), rng.randint(150, 173)),
            (rng.randint(35, 54), rng.randint(121, 145)),
        ]
        fill = (
            rng.randint(60, 255),
            rng.randint(60, 255),
            rng.randint(35, 190),
            255,
        )
        draw.polygon(points, fill=fill)
        draw.ellipse((91, 70, 126, 106), fill=(255, 255, 255, 90))
        draw.line((108, 46, 118, 31), fill=(45, 70, 26, 255), width=7)
        if mode == 2:
            draw.polygon(
                [(115, 39), (145, 26), (160, 37), (134, 49)],
                fill=(45, 140, 55, 235),
            )
            draw.line((46, 143, 175, 74), fill=(255, 255, 255, 80), width=3)

    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", optimize=True)
    image.close()


def _score_training_negatives(
    rows: list[dict[str, str]],
    model_path: Path,
) -> dict[str, object]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Baseline model not found: {model_path}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    metadata = session.get_modelmeta().custom_metadata_map
    if metadata.get("task") != "mango_presence":
        raise RuntimeError(f"Baseline model is not a mango-presence model: {model_path}")
    threshold = float(metadata["presence_threshold"])
    input_name = session.get_inputs()[0].name
    scores: list[float] = []
    for row in rows:
        with Image.open(row["absolute_path"]) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            tensor = preprocess_presence_image(image)
            image.close()
        logits = np.asarray(session.run(None, {input_name: tensor})[0], dtype=np.float32)[0]
        shifted = logits - float(logits.max())
        probabilities = np.exp(shifted)
        score = float(probabilities[0] / probabilities.sum())
        scores.append(score)

    if not scores:
        return {
            "baseline_model": str(model_path),
            "baseline_threshold": threshold,
            "scored_training_negatives": 0,
            "baseline_false_accepts": 0,
            "mined_count": 0,
            "mined_score_cutoff": None,
        }
    cutoff = float(np.percentile(scores, 75))
    for row, score in zip(rows, scores):
        row["baseline_mango_score"] = repr(score)
        row["hard_negative_mined"] = str(score >= threshold or score >= cutoff).lower()
    return {
        "baseline_model": str(model_path),
        "baseline_threshold": threshold,
        "scored_training_negatives": len(scores),
        "baseline_false_accepts": sum(score >= threshold for score in scores),
        "mined_count": sum(
            row["hard_negative_mined"] == "true" for row in rows
        ),
        "mined_score_cutoff_top_quartile": cutoff,
    }


def _load_open_images_challenge(
    limit_per_category: int,
    seed: int,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    _download(
        OPEN_IMAGES_TEST_LABELS_URL,
        OPEN_IMAGES_CACHE / "test-human-image-labels.csv",
    )
    _download(
        OPEN_IMAGES_TEST_METADATA_URL,
        OPEN_IMAGES_CACHE / "test-images-with-rotation.csv",
    )
    if not CLASS_DESCRIPTIONS_PATH.is_file():
        raise FileNotFoundError(
            "Open Images class descriptions are missing; run the original data preparation first."
        )

    with CLASS_DESCRIPTIONS_PATH.open(encoding="utf-8-sig", newline="") as source:
        class_ids = {
            row["LabelName"]: row["DisplayName"]
            for row in csv.DictReader(source)
        }
    name_to_id = {
        name.casefold(): label_id for label_id, name in class_ids.items()
    }
    mango_id = name_to_id.get("mango")
    if mango_id is None:
        raise RuntimeError("Open Images class descriptions have no Mango label.")
    wanted_ids = {
        name_to_id[name.casefold()]: name
        for name in OPEN_IMAGES_HARD_CLASSES
        if name.casefold() in name_to_id
    }
    if not wanted_ids:
        raise RuntimeError("No requested Open Images challenge classes were found.")

    metadata: dict[str, dict[str, str]] = {}
    with (OPEN_IMAGES_CACHE / "test-images-with-rotation.csv").open(
        encoding="utf-8-sig",
        newline="",
    ) as source:
        for row in csv.DictReader(source):
            if row.get("License") == OPEN_IMAGES_LICENSE:
                metadata[row["ImageID"]] = row

    labels: dict[str, dict[str, str]] = defaultdict(dict)
    with (OPEN_IMAGES_CACHE / "test-human-image-labels.csv").open(
        encoding="utf-8-sig",
        newline="",
    ) as source:
        for row in csv.DictReader(source):
            labels[row["ImageID"]][row["LabelName"]] = row["Confidence"]

    mango_positive = {
        image_id
        for image_id, image_labels in labels.items()
        if image_labels.get(mango_id) in {"1", "1.0"}
    }
    mango_absent = {
        image_id
        for image_id, image_labels in labels.items()
        if image_labels.get(mango_id) in {"0", "0.0"}
    }
    grouped: dict[str, list[str]] = defaultdict(list)
    for image_id, image_labels in labels.items():
        if image_id not in metadata or image_id in mango_positive:
            continue
        for label_id, category in wanted_ids.items():
            if image_labels.get(label_id) in {"1", "1.0"}:
                grouped[category].append(image_id)

    rng = random.Random(seed)
    category_names = sorted(grouped)
    for image_ids in grouped.values():
        image_ids.sort()
        rng.shuffle(image_ids)
    selected: list[dict[str, str]] = []
    selected_ids: set[str] = set()
    offsets = {category: 0 for category in category_names}
    while True:
        advanced = False
        for category in category_names:
            rows = grouped[category]
            offset = offsets[category]
            while offset < len(rows) and rows[offset] in selected_ids:
                offset += 1
            offsets[category] = offset
            if offset >= min(len(rows), limit_per_category):
                continue
            image_id = rows[offset]
            offsets[category] += 1
            selected_ids.add(image_id)
            row = metadata[image_id]
            selected.append(
                {
                    "ImageID": image_id,
                    "category": category,
                    "mango_absence_verified": str(image_id in mango_absent).lower(),
                    "License": row["License"],
                    "Author": row.get("Author", ""),
                    "AuthorProfileURL": row.get("AuthorProfileURL", ""),
                    "OriginalLandingURL": row.get("OriginalLandingURL", ""),
                    "OriginalURL": row.get("OriginalURL", ""),
                }
            )
            advanced = True
        if not advanced:
            break

    for image_id in sorted(mango_absent - mango_positive - selected_ids):
        if image_id not in metadata:
            continue
        row = metadata[image_id]
        selected.append(
            {
                "ImageID": image_id,
                "category": "verified_mango_absent",
                "mango_absence_verified": "true",
                "License": row["License"],
                "Author": row.get("Author", ""),
                "AuthorProfileURL": row.get("AuthorProfileURL", ""),
                "OriginalLandingURL": row.get("OriginalLandingURL", ""),
                "OriginalURL": row.get("OriginalURL", ""),
            }
        )
    return selected, {category: len(rows) for category, rows in grouped.items()}


def _download_open_images_item(row: dict[str, str]) -> dict[str, str]:
    image_id = row["ImageID"]
    path = OPEN_IMAGES_CACHE / "test-images" / f"{image_id}.jpg"
    _download(OPEN_IMAGES_TEST_IMAGE_URL.format(image_id=image_id), path)
    with Image.open(path) as image:
        image.verify()
    return {**row, "cache_path": str(path)}


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(args: argparse.Namespace) -> None:
    if ImageFile.LOAD_TRUNCATED_IMAGES:
        raise RuntimeError("Pillow truncated-image loading must remain disabled.")
    base_manifest_path = BASE_DATASET_DIR / "manifest.csv"
    if not base_manifest_path.is_file():
        raise FileNotFoundError(f"Base dataset manifest not found: {base_manifest_path}")
    output_dir = Path(args.output).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing data: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    base_rows: list[dict[str, str]] = []
    with base_manifest_path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["split"] not in {"train", "validation"}:
                continue
            relative = Path(*row["path"].replace("\\", "/").split("/"))
            destination = output_dir / relative
            _copy_image(BASE_DATASET_DIR / relative, destination)
            base_rows.append(
                {
                    **row,
                    "baseline_mango_score": "",
                    "hard_negative_mined": "false",
                    "license_note": "",
                }
            )

    folder_maps = {
        split: _fruits360_directories(split)
        for split in ("Training", "Test")
    }
    training_limits = {
        "mango": args.mango_train_per_folder * len(folder_maps["Training"]["mango"]),
        **{
            category: args.hard_train_per_category
            for category in folder_maps["Training"]
            if category != "mango"
        },
    }
    validation_limits = {
        "mango": args.mango_validation_per_folder * len(folder_maps["Test"]["mango"]),
        **{
            category: args.hard_validation_per_category
            for category in folder_maps["Test"]
            if category != "mango"
        },
    }
    fruit_items = (
        _fruits360_files("train", folder_maps["Training"], training_limits)
        + _fruits360_files("validation", folder_maps["Test"], validation_limits)
    )
    downloaded: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(_download_fruits360_item, item)
            for item in fruit_items
        ]
        for future in as_completed(futures):
            downloaded.append(future.result())

    manifest_rows = base_rows
    seen_hashes = {row["sha256"] for row in base_rows}
    fruits360_phashes: dict[
        str, list[tuple[imagehash.ImageHash, str]]
    ] = defaultdict(list)
    phash_duplicates_removed = 0
    cross_split_phash_duplicates_removed = 0
    new_training_negatives: list[dict[str, str]] = []
    attribution_rows: list[dict[str, str]] = []
    downloaded.sort(
        key=lambda row: (
            row["source_split"] != "Training",
            row["category"],
            row["folder"],
            row["name"],
        )
    )
    for row in downloaded:
        split = "train" if row["source_split"] == "Training" else "validation"
        label = "mango" if row["category"] == "mango" else "not_mango"
        source_path = Path(row["cache_path"])
        digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        if digest in seen_hashes:
            continue
        with Image.open(source_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            perceptual_hash = imagehash.phash(image)
            image.close()
        category_key = row["category"].casefold()
        matching_split = _near_duplicate_split(
            perceptual_hash,
            fruits360_phashes[category_key],
        )
        if matching_split is not None:
            phash_duplicates_removed += 1
            if matching_split != split:
                cross_split_phash_duplicates_removed += 1
            continue
        fruits360_phashes[category_key].append((perceptual_hash, split))
        seen_hashes.add(digest)
        safe_folder = row["folder"].replace(" ", "_")
        destination_name = f"fruits360_{safe_folder}_{row['name']}"
        destination = output_dir / split / label / destination_name
        _copy_image(source_path, destination)
        manifest_row = {
            "split": split,
            "label": label,
            "category": row["category"],
            "source": "Fruits-360 100x100",
            "source_id": f"{row['source_split']}/{row['folder']}/{row['name']}",
            "path": str(destination.relative_to(output_dir)).replace("\\", "/"),
            "sha256": digest,
            "license": FRUITS360_LICENSE,
            "author": "Mihai Oltean",
            "landing_url": f"https://github.com/{FRUITS360_REPOSITORY}",
            "baseline_mango_score": "",
            "hard_negative_mined": "false",
            "license_note": "CC BY-SA 4.0; attribution and share-alike terms apply",
        }
        manifest_rows.append(manifest_row)
        attribution_rows.append(manifest_row.copy())
        if split == "train" and label == "not_mango":
            new_training_negatives.append(
                {**manifest_row, "absolute_path": str(destination)}
            )

    if args.synthetic_train:
        for index in range(args.synthetic_train):
            seed = args.seed + 100_000 + index
            destination = (
                output_dir
                / "train"
                / "not_mango"
                / f"synthetic_artificial_fruit_{index:05d}.png"
            )
            _write_artificial_negative(destination, seed)
            digest = hashlib.sha256(destination.read_bytes()).hexdigest()
            row = {
                "split": "train",
                "label": "not_mango",
                "category": "artificial_fruit_or_colored_sheet",
                "source": "synthetic",
                "source_id": f"training-seed-{seed}",
                "path": str(destination.relative_to(output_dir)).replace("\\", "/"),
                "sha256": digest,
                "license": "",
                "author": "",
                "landing_url": "",
                "baseline_mango_score": "",
                "hard_negative_mined": "false",
                "license_note": "",
            }
            manifest_rows.append(row)
            new_training_negatives.append({**row, "absolute_path": str(destination)})

    mining_metrics = _score_training_negatives(
        new_training_negatives,
        Path(args.baseline_model).resolve(),
    )
    for row in new_training_negatives:
        relative = Path(row["path"])
        matching = next(
            item for item in manifest_rows
            if item["split"] == "train" and item["path"] == str(relative).replace("\\", "/")
        )
        matching["baseline_mango_score"] = row["baseline_mango_score"]
        matching["hard_negative_mined"] = row["hard_negative_mined"]

    challenge_rows, challenge_category_counts = _load_open_images_challenge(
        args.challenge_per_category,
        args.seed,
    )
    challenge_downloads: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(_download_open_images_item, row)
            for row in challenge_rows
        ]
        for future in as_completed(futures):
            challenge_downloads.append(future.result())
    challenge_downloads.sort(key=lambda row: row["ImageID"])

    challenge_manifest: list[dict[str, str]] = []
    challenge_hashes: set[str] = set()
    for row in challenge_downloads:
        source_path = Path(row["cache_path"])
        with Image.open(source_path) as source:
            if (
                min(source.size) < 64
                or source.width * source.height > 20_000_000
                or max(source.size) > 8192
            ):
                raise RuntimeError(f"Open Images challenge image violates image limits: {source_path}")
            with ImageOps.exif_transpose(source) as oriented:
                oriented.load()
                oriented.convert("RGB")
        digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        if digest in seen_hashes or digest in challenge_hashes:
            continue
        challenge_hashes.add(digest)
        destination = (
            output_dir
            / "challenge_test"
            / "not_mango"
            / f"openimages_test_{row['ImageID']}.jpg"
        )
        _copy_image(source_path, destination)
        challenge_manifest.append(
            {
                "split": "challenge_test",
                "label": "not_mango",
                "category": row["category"],
                "source": "Open Images V7 test",
                "source_id": row["ImageID"],
                "path": str(destination.relative_to(output_dir)).replace("\\", "/"),
                "sha256": digest,
                "license": row["License"],
                "author": row["Author"],
                "landing_url": row["OriginalLandingURL"],
                "baseline_mango_score": "",
                "hard_negative_mined": "false",
                "license_note": (
                    "Human-verified category label; Mango absence is explicitly verified only "
                    "when mango_absence_verified is true."
                ),
                "mango_absence_verified": row["mango_absence_verified"],
            }
        )

    challenge_synthetic_count = 0
    for index in range(args.synthetic_challenge):
        seed = args.seed + 900_000 + index
        destination = (
            output_dir
            / "challenge_test"
            / "synthetic_not_mango"
            / f"synthetic_artificial_fruit_{index:05d}.png"
        )
        _write_artificial_negative(destination, seed)
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if digest in challenge_hashes or digest in seen_hashes:
            raise RuntimeError(f"Duplicate synthetic challenge image: {destination}")
        challenge_hashes.add(digest)
        challenge_manifest.append(
            {
                "split": "challenge_test",
                "label": "not_mango",
                "category": "synthetic_artificial_fruit_or_colored_sheet",
                "source": "synthetic",
                "source_id": f"challenge-seed-{seed}",
                "path": str(destination.relative_to(output_dir)).replace("\\", "/"),
                "sha256": digest,
                "license": "",
                "author": "",
                "landing_url": "",
                "baseline_mango_score": "",
                "hard_negative_mined": "false",
                "license_note": "",
                "mango_absence_verified": "true",
            }
        )
        challenge_synthetic_count += 1

    manifest_fields = [
        "split",
        "label",
        "category",
        "source",
        "source_id",
        "path",
        "sha256",
        "license",
        "author",
        "landing_url",
        "baseline_mango_score",
        "hard_negative_mined",
        "license_note",
        "mango_absence_verified",
    ]
    normalized_rows = [
        {field: row.get(field, "") for field in manifest_fields}
        for row in manifest_rows + challenge_manifest
    ]
    if len({row["sha256"] for row in normalized_rows}) != len(normalized_rows):
        raise RuntimeError("Prepared hard-negative dataset contains exact duplicates.")
    _write_csv(output_dir / "manifest.csv", normalized_rows)
    _write_csv(
        output_dir / "fruits360_attribution.csv",
        attribution_rows,
    )
    _write_csv(output_dir / "open_images_attribution.csv", challenge_manifest)

    def counts(split: str, label: str) -> int:
        return sum(row["split"] == split and row["label"] == label for row in normalized_rows)

    report = {
        "dataset": str(output_dir),
        "base_dataset": str(BASE_DATASET_DIR),
        "base_test_touched": False,
        "seed": args.seed,
        "fruits360": {
            "repository": f"https://github.com/{FRUITS360_REPOSITORY}",
            "revision": FRUITS360_REVISION,
            "license": FRUITS360_LICENSE,
            "train_new_samples": sum(row["split"] == "train" for row in attribution_rows),
            "validation_new_samples": sum(row["split"] == "validation" for row in attribution_rows),
            "hard_negative_categories": sorted(
                {row["category"] for row in attribution_rows if row["label"] == "not_mango"}
            ),
        },
        "hard_negative_mining": mining_metrics,
        "open_images_challenge": {
            "source": "Open Images V7 test split",
            "license": OPEN_IMAGES_LICENSE,
            "category_candidate_counts": challenge_category_counts,
            "challenge_real_images": sum(
                row["source"] == "Open Images V7 test" for row in challenge_manifest
            ),
            "explicit_mango_absence_verified": sum(
                row["source"] == "Open Images V7 test"
                and row["mango_absence_verified"] == "true"
                for row in challenge_manifest
            ),
            "synthetic_images": challenge_synthetic_count,
            "label_caveat": (
                "Open Images category labels are human-verified, but images without a "
                "positive Mango label are not proven mango-free unless Mango confidence=0."
            ),
        },
        "counts": {
            "train_mango": counts("train", "mango"),
            "train_not_mango": counts("train", "not_mango"),
            "validation_mango": counts("validation", "mango"),
            "validation_not_mango": counts("validation", "not_mango"),
            "challenge_test_not_mango": counts("challenge_test", "not_mango"),
        },
        "deduplication": {
            "sha256_duplicates": 0,
            "perceptual_hash_distance_limit": PHASH_DISTANCE_LIMIT,
            "fruits360_near_duplicates_removed": phash_duplicates_removed,
            "fruits360_cross_split_near_duplicates_removed": cross_split_phash_duplicates_removed,
            "existing_validation_and_train_preserved": True,
            "existing_test_reused_for_neither_training_nor_validation": True,
        },
        "training_augmentation_recommendation": (
            "Use random resized crops, flips, brightness/contrast/saturation/hue jitter, "
            "random shadows, sharpness/autocontrast and moderate Gaussian blur."
        ),
    }
    (output_dir / "preparation_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Collect licensed Fruits-360 hard negatives, mine high-scoring samples, "
            "and create an independent Open Images challenge set."
        )
    )
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    parser.add_argument("--baseline-model", default=str(BASE_PRESENCE_MODEL))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--hard-train-per-category", type=int, default=40)
    parser.add_argument("--hard-validation-per-category", type=int, default=12)
    parser.add_argument("--mango-train-per-folder", type=int, default=100)
    parser.add_argument("--mango-validation-per-folder", type=int, default=100)
    parser.add_argument("--challenge-per-category", type=int, default=20)
    parser.add_argument("--synthetic-train", type=int, default=100)
    parser.add_argument("--synthetic-challenge", type=int, default=100)
    args = parser.parse_args()
    if (
        args.workers < 1
        or args.hard_train_per_category < 1
        or args.hard_validation_per_category < 1
        or args.mango_train_per_folder < 1
        or args.mango_validation_per_folder < 1
        or args.challenge_per_category < 1
        or args.synthetic_train < 0
        or args.synthetic_challenge < 0
    ):
        parser.error("Worker and sample counts are out of range.")
    prepare(args)


if __name__ == "__main__":
    main()
