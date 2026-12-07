import argparse
import csv
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import html
import io
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

import imagehash
import requests
from PIL import Image, UnidentifiedImageError


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "Datasets"
TRAIN_DIR = DATASETS_DIR / "train"
TEST_DIR = DATASETS_DIR / "test"
WEB_V2_DIR = DATASETS_DIR / "web_mangoes_v2"
WEB_V3_DIR = DATASETS_DIR / "web_mangoes_v3"
MANIFEST_PATH = WEB_V3_DIR / "attribution.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ALLOWED_INAT_LICENSES = {"cc0", "cc-by", "cc-by-sa"}
PHASH_DISTANCE_LIMIT = 4
MAX_IMAGE_BYTES = 25 * 1024 * 1024
INAT_URL = "https://api.inaturalist.org/v1/observations"
COMMONS_URL = "https://commons.wikimedia.org/w/api.php"
LICENSES = "cc0,cc-by,cc-by-sa"
ALIASES = {
    "alphanso": ("Alphanso", "Alphonso", "Hapus", "Haapus"),
    "bangenpally": ("Bangenpally", "Banganapalli", "Banganapalle", "Benishan"),
    "kesar": ("Kesar",),
    "malgoa": ("Malgoa", "Malgova", "Malgoba"),
    "malika": ("Malika", "Mallika"),
    "totapuri": ("Totapuri",),
}
MANIFEST_FIELDS = (
    "variety",
    "filename",
    "source",
    "title",
    "source_url",
    "image_url",
    "license",
    "license_url",
    "attribution",
)
BLOCKED_HOSTS: dict[str, float] = {}


def retry_after_seconds(response: requests.Response) -> float:
    value = response.headers.get("Retry-After")
    if not value:
        return 60
    try:
        return max(1, float(value))
    except ValueError:
        retry_at = parsedate_to_datetime(value)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(1, (retry_at - datetime.now(timezone.utc)).total_seconds())


def image_files(directory: Path) -> Iterator[Path]:
    if directory.is_dir():
        yield from (
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )


def discover_classes() -> list[str]:
    train_classes = sorted(path.name for path in TRAIN_DIR.iterdir() if path.is_dir())
    test_classes = sorted(path.name for path in TEST_DIR.iterdir() if path.is_dir())
    print("Datasets/train classes:", train_classes)
    print("Datasets/test classes: ", test_classes)
    if len(train_classes) != 6 or train_classes != test_classes:
        raise RuntimeError("Expected the same six class folders in Datasets/train and Datasets/test.")
    return train_classes


def aliases_for(class_name: str) -> tuple[str, ...]:
    return ALIASES.get(class_name.lower(), (class_name,))


def normalized_text(value: Any) -> str:
    text = html.unescape(re.sub(r"<[^>]*>", " ", str(value or ""))).lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def contains_alias(text: str, aliases: tuple[str, ...]) -> bool:
    normalized = f" {normalized_text(text)} "
    return any(f" {normalized_text(alias)} " in normalized for alias in aliases)


def is_mango_text(text: str) -> bool:
    normalized = f" {normalized_text(text)} "
    return any(term in normalized for term in (" mango ", " mangos ", " mangoes ", " mangifera "))


def accepted_commons_license(metadata: dict[str, Any]) -> tuple[str, str] | None:
    license_name = html.unescape(metadata.get("LicenseShortName", {}).get("value", ""))
    compact = normalized_text(license_name).replace(" ", "")
    license_url = html.unescape(metadata.get("LicenseUrl", {}).get("value", ""))
    if "nc" in compact or "nd" in compact:
        return None
    if "cc0" in compact or "publicdomain" in compact:
        return license_name, license_url
    if compact.startswith("ccby"):
        return license_name, license_url
    return None


def request_json(session: requests.Session, url: str, params: dict[str, Any]) -> dict[str, Any]:
    for attempt in range(5):
        response = session.get(url, params=params, timeout=30)
        if response.status_code == 429:
            delay = retry_after_seconds(response)
            response.close()
            host = urlparse(url).hostname or url
            BLOCKED_HOSTS[host] = time.time() + delay
            raise requests.HTTPError(
                f"API rate-limited {host}; Retry-After is {delay:g}s. Stopping requests to this host."
            )
        if response.status_code >= 500:
            response.close()
            if attempt == 4:
                response.raise_for_status()
            delay = min(30, 2**attempt)
            print(f"API returned HTTP {response.status_code}; retrying in {delay}s.", flush=True)
            time.sleep(delay)
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"Could not retrieve API response from {url}")


def index_existing_images(
    classes: list[str],
) -> tuple[set[str], list[int], dict[str, int]]:
    md5_hashes: set[str] = set()
    phash_values: list[int] = []
    v3_counts = {name: 0 for name in classes}
    roots = (TRAIN_DIR, TEST_DIR, WEB_V2_DIR, WEB_V3_DIR)
    for root in roots:
        for path in image_files(root):
            try:
                raw = path.read_bytes()
                with Image.open(io.BytesIO(raw)) as opened:
                    opened.load()
                    image = opened.convert("RGB")
                    if image.width < 100 or image.height < 100:
                        continue
                    phash = int(str(imagehash.phash(image)), 16)
            except (OSError, UnidentifiedImageError, ValueError):
                continue
            md5_hashes.add(hashlib.md5(raw).hexdigest())
            phash_values.append(phash)
            if root == WEB_V3_DIR and path.parent.name in v3_counts:
                v3_counts[path.parent.name] += 1
    return md5_hashes, phash_values, v3_counts


def is_duplicate(phash: int, known_phashes: list[int]) -> bool:
    return any((phash ^ previous).bit_count() <= PHASH_DISTANCE_LIMIT for previous in known_phashes)


def commons_candidates(
    session: requests.Session, queries: list[str], aliases: tuple[str, ...]
) -> Iterator[dict[str, Any]]:
    for query in queries:
        params: dict[str, Any] = {
            "action": "query",
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": query,
            "gsrlimit": 50,
            "prop": "imageinfo",
            "iiprop": "url|extmetadata",
            "iiurlwidth": 1280,
            "format": "json",
        }
        page_count = 0
        while True:
            page_count += 1
            data = request_json(session, COMMONS_URL, params)
            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                info = (page.get("imageinfo") or [{}])[0]
                metadata = info.get("extmetadata", {})
                license_info = accepted_commons_license(metadata)
                description = " ".join(
                    metadata.get(key, {}).get("value", "")
                    for key in ("ImageDescription", "ObjectName", "Categories")
                )
                title = page.get("title", "")
                searchable = f"{title} {description}"
                if (
                    info.get("url")
                    and license_info
                    and is_mango_text(searchable)
                    and contains_alias(searchable, aliases)
                ):
                    yield {
                        "source": "Wikimedia Commons",
                        "title": title,
                        "source_url": info.get("descriptionurl", ""),
                        "image_url": info.get("thumburl") or info["url"],
                        "license": license_info[0],
                        "license_url": license_info[1],
                        "attribution": html.unescape(
                            metadata.get("Artist", {}).get("value", "")
                            or metadata.get("Credit", {}).get("value", "")
                        ),
                    }
            continuation = data.get("continue")
            if not continuation or page_count >= 5:
                break
            params.update(continuation)


def inat_observations(
    session: requests.Session, params: dict[str, Any]
) -> Iterator[dict[str, Any]]:
    page = 1
    per_page = 200
    while True:
        query = dict(params, per_page=per_page, page=page)
        data = request_json(session, INAT_URL, query)
        observations = data.get("results", [])
        yield from observations
        total = int(data.get("total_results", 0))
        if not observations or page * per_page >= total:
            break
        page += 1
        time.sleep(0.25)


def inat_candidates_for_observation(
    observation: dict[str, Any],
    aliases: tuple[str, ...],
) -> Iterator[dict[str, Any]]:
    description = observation.get("description") or ""
    tags = observation.get("tags") or []
    searchable = f"{description} {' '.join(map(str, tags))}"
    if not contains_alias(searchable, aliases):
        return
    observation_id = observation.get("id")
    observation_url = f"https://www.inaturalist.org/observations/{observation_id}"
    user = observation.get("user") or {}
    for photo in observation.get("photos", []):
        license_code = str(photo.get("license_code") or "").lower()
        if license_code not in ALLOWED_INAT_LICENSES:
            continue
        image_url = photo.get("original_url") or photo.get("url")
        if not image_url:
            continue
        image_url = re.sub(r"/(square|small|medium|large)\.", "/original.", image_url)
        license_urls = {
            "cc0": "https://creativecommons.org/publicdomain/zero/1.0/",
            "cc-by": "https://creativecommons.org/licenses/by/4.0/",
            "cc-by-sa": "https://creativecommons.org/licenses/by-sa/4.0/",
        }
        yield {
            "source": "iNaturalist",
            "title": observation.get("taxon", {}).get("name", "Mangifera indica"),
            "source_url": observation_url,
            "image_url": image_url,
            "license": license_code,
            "license_url": license_urls[license_code],
            "attribution": photo.get("attribution") or user.get("login", ""),
        }


def save_candidate(
    session: requests.Session,
    candidate: dict[str, Any],
    class_name: str,
    output_dir: Path,
    md5_hashes: set[str],
    phash_values: list[int],
    seen_urls: set[str],
    duplicates: dict[str, int],
) -> bool:
    image_url = candidate["image_url"]
    if image_url in seen_urls:
        duplicates[class_name] += 1
        return False
    seen_urls.add(image_url)
    host = urlparse(image_url).hostname or image_url
    if BLOCKED_HOSTS.get(host, 0) > time.time():
        return False

    time.sleep(0.5)
    response = None
    for attempt in range(5):
        response = session.get(image_url, timeout=45, stream=True)
        if response.status_code == 404:
            response.close()
            return False
        if response.status_code == 429:
            delay = retry_after_seconds(response)
            response.close()
            BLOCKED_HOSTS[host] = time.time() + delay
            print(
                f"Image host {host} rate-limited downloads; honoring Retry-After "
                f"({delay:g}s) and skipping further requests to it this run.",
                flush=True,
            )
            return False
        if response.status_code >= 500:
            response.close()
            if attempt == 4:
                response.raise_for_status()
            delay = min(30, 2**attempt)
            print(f"Image host returned HTTP {response.status_code}; retrying in {delay}s.", flush=True)
            time.sleep(delay)
            continue
        response.raise_for_status()
        break
    if response is None:
        raise RuntimeError(f"No response received for image URL: {image_url}")
    content = bytearray()
    for chunk in response.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue
        content.extend(chunk)
        if len(content) > MAX_IMAGE_BYTES:
            return False
    raw = bytes(content)
    raw_md5 = hashlib.md5(raw).hexdigest()

    try:
        with Image.open(io.BytesIO(raw)) as opened:
            opened.load()
            image = opened.convert("RGB")
            if image.width < 100 or image.height < 100:
                return False
            phash = int(str(imagehash.phash(image)), 16)
    except (OSError, UnidentifiedImageError, ValueError):
        return False

    if raw_md5 in md5_hashes or is_duplicate(phash, phash_values):
        duplicates[class_name] += 1
        return False

    output = io.BytesIO()
    image.save(output, format="JPEG", quality=95, optimize=True)
    jpeg_bytes = output.getvalue()
    jpeg_md5 = hashlib.md5(jpeg_bytes).hexdigest()
    filename = f"commons_v3_{hashlib.sha256(jpeg_bytes).hexdigest()[:16]}.jpg"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename
    if output_path.exists():
        duplicates[class_name] += 1
        return False
    output_path.write_bytes(jpeg_bytes)
    md5_hashes.update((raw_md5, jpeg_md5))
    phash_values.append(phash)

    manifest_exists = MANIFEST_PATH.exists()
    with MANIFEST_PATH.open("a", encoding="utf-8-sig", newline="") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=MANIFEST_FIELDS)
        if not manifest_exists:
            writer.writeheader()
        writer.writerow(
            {
                "variety": class_name,
                "filename": filename,
                "source": candidate["source"],
                "title": candidate["title"],
                "source_url": candidate["source_url"],
                "image_url": image_url,
                "license": candidate["license"],
                "license_url": candidate["license_url"],
                "attribution": candidate["attribution"],
            }
        )
    return True


def split_web_v3_images(classes: list[str]) -> None:
    rng = random.Random(2026)
    for class_name in classes:
        files = sorted(image_files(WEB_V3_DIR / class_name))
        train_class_dir = TRAIN_DIR / class_name
        test_class_dir = TEST_DIR / class_name
        train_class_dir.mkdir(parents=True, exist_ok=True)
        test_class_dir.mkdir(parents=True, exist_ok=True)
        train_assigned: list[Path] = []
        test_assigned: list[Path] = []
        unassigned: list[Path] = []
        for path in files:
            train_copy = train_class_dir / path.name
            test_copy = test_class_dir / path.name
            if train_copy.exists() and test_copy.exists():
                raise RuntimeError(f"Image exists in both train and test: {path.name}")
            if train_copy.exists():
                train_assigned.append(path)
            elif test_copy.exists():
                test_assigned.append(path)
            else:
                unassigned.append(path)
        target_train_count = int(len(files) * 0.8)
        needed_train = max(0, target_train_count - len(train_assigned))
        rng.shuffle(unassigned)
        for index, path in enumerate(unassigned):
            target_dir = train_class_dir if index < needed_train else test_class_dir
            shutil.copy2(path, target_dir / path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download licensed, deduplicated mango cultivar images.")
    parser.add_argument("--target-per-class", type=int, default=100)
    args = parser.parse_args()
    if not 100 <= args.target_per_class <= 150:
        parser.error("--target-per-class must be between 100 and 150.")

    classes = discover_classes()
    md5_hashes, phash_values, v3_counts = index_existing_images(classes)
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "MangoClassificationDataPrep/1.0 (local model training project)"}
    )
    duplicates = {name: 0 for name in classes}
    saved = {name: 0 for name in classes}
    seen_urls: set[str] = set()

    for class_name in classes:
        aliases = aliases_for(class_name)
        queries = [
            query
            for alias in aliases
            for query in (f"{alias} mango", f"Mangifera indica {alias}")
        ]
        existing = v3_counts[class_name]
        if existing >= args.target_per_class:
            continue
        if BLOCKED_HOSTS.get("upload.wikimedia.org", 0) <= time.time():
            for candidate in commons_candidates(session, queries, aliases):
                if v3_counts[class_name] >= args.target_per_class:
                    break
                if save_candidate(
                    session,
                    candidate,
                    class_name,
                    WEB_V3_DIR / class_name,
                    md5_hashes,
                    phash_values,
                    seen_urls,
                    duplicates,
                ):
                    saved[class_name] += 1
                    v3_counts[class_name] += 1
                if saved[class_name] and saved[class_name] % 10 == 0:
                    print(
                        f"{class_name}: saved {saved[class_name]} brand-new images "
                        f"({v3_counts[class_name]} total).",
                        flush=True,
                    )
                if BLOCKED_HOSTS.get("upload.wikimedia.org", 0) > time.time():
                    break
        else:
            print(f"Skipping Commons image downloads for {class_name}: media host is rate-limited.")

        for alias in aliases:
            if v3_counts[class_name] >= args.target_per_class:
                break
            for query in (f"{alias} mango", f"Mangifera indica {alias}"):
                params = {
                    "q": query,
                    "photos": "true",
                    "license": LICENSES,
                }
                for observation in inat_observations(session, params):
                    for candidate in inat_candidates_for_observation(observation, aliases):
                        if v3_counts[class_name] >= args.target_per_class:
                            break
                        if save_candidate(
                            session,
                            candidate,
                            class_name,
                            WEB_V3_DIR / class_name,
                            md5_hashes,
                            phash_values,
                            seen_urls,
                            duplicates,
                        ):
                            saved[class_name] += 1
                            v3_counts[class_name] += 1
                    if v3_counts[class_name] >= args.target_per_class:
                        break
                    time.sleep(0.15)

    remaining = [name for name in classes if v3_counts[name] < args.target_per_class]
    if remaining:
        broad_params = {
            "taxon_name": "Mangifera indica",
            "photos": "true",
            "license": LICENSES,
            "order_by": "created_at",
            "order": "desc",
        }
        for observation in inat_observations(session, broad_params):
            for class_name in remaining:
                if v3_counts[class_name] >= args.target_per_class:
                    continue
                for candidate in inat_candidates_for_observation(
                    observation, aliases_for(class_name)
                ):
                    if save_candidate(
                        session,
                        candidate,
                        class_name,
                        WEB_V3_DIR / class_name,
                        md5_hashes,
                        phash_values,
                        seen_urls,
                        duplicates,
                    ):
                        saved[class_name] += 1
                        v3_counts[class_name] += 1
            if all(v3_counts[name] >= args.target_per_class for name in remaining):
                break

    print("\nVariety                  Duplicates Skipped  New Unique Images Saved  Total in v3")
    print("-" * 82)
    for class_name in classes:
        print(
            f"{class_name:<24} {duplicates[class_name]:>18} "
            f"{saved[class_name]:>24} {v3_counts[class_name]:>13}"
        )

    insufficient = [name for name in classes if v3_counts[name] < 100]
    if insufficient:
        names = ", ".join(f"{name}={v3_counts[name]}" for name in insufficient)
        raise SystemExit(
            "Not splitting or training: fewer than 100 verified, unique licensed images "
            f"for: {names}. Review the API results or provide additional licensed images."
        )

    split_web_v3_images(classes)
    print("\nCopied v3 images into train/test with an 80/20 split; existing files were not overwritten.")


if __name__ == "__main__":
    main()
