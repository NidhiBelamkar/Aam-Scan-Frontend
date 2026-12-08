import argparse
import concurrent.futures
import gc
import io
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from Backend.app import MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES, app


def _large_permitted_upload() -> tuple[bytes, tuple[int, int]]:
    width = 5000
    height = MAX_IMAGE_PIXELS // width
    x_axis = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    y_axis = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    pixels[:, :, 0] = x_axis
    pixels[:, :, 1] = y_axis
    pixels[:, :, 2] = ((x_axis.astype(np.uint16) + y_axis.astype(np.uint16)) // 2).astype(np.uint8)
    image = Image.fromarray(pixels, "RGB")
    draw = ImageDraw.Draw(image)
    for index in range(80):
        x = (index * 61) % width
        y = (index * 37) % height
        draw.rectangle((x, y, min(width, x + 24), min(height, y + 24)), fill=(index * 3 % 256, 20, 220))
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG", quality=92, optimize=True)
    image.close()
    del pixels, x_axis, y_axis, draw
    gc.collect()

    content = encoded.getvalue()
    if len(content) > MAX_UPLOAD_BYTES:
        raise RuntimeError(
            f"Generated large test image exceeds upload limit: {len(content)} bytes."
        )
    payload = content + bytes(MAX_UPLOAD_BYTES - len(content))
    return payload, (width, height)


def benchmark(request_count: int, output_path: Path) -> dict[str, object]:
    if request_count < 1:
        raise ValueError("request_count must be at least one.")
    process = psutil.Process()
    payload, dimensions = _large_permitted_upload()
    peak_rss = process.memory_info().rss
    sampling = threading.Event()

    def sample_memory() -> None:
        nonlocal peak_rss
        while not sampling.wait(0.01):
            peak_rss = max(peak_rss, process.memory_info().rss)

    results: list[int] = []
    elapsed: list[float] = []
    with TestClient(app) as client:
        health = client.get("/health")
        if health.status_code != 200:
            raise RuntimeError(f"Backend health check failed: {health.status_code} {health.text}")
        baseline_rss = process.memory_info().rss
        peak_rss = baseline_rss
        sampler = threading.Thread(target=sample_memory, daemon=True)
        sampler.start()
        started = time.perf_counter()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=request_count) as executor:
                futures = [
                    executor.submit(
                        client.post,
                        "/predict",
                        files={"file": ("large.jpg", payload, "image/jpeg")},
                    )
                    for _ in range(request_count)
                ]
                for future in concurrent.futures.as_completed(futures):
                    response = future.result()
                    results.append(response.status_code)
                    if response.status_code != 200:
                        raise RuntimeError(
                            f"Large upload prediction failed: {response.status_code} {response.text}"
                        )
            elapsed.append(time.perf_counter() - started)
        finally:
            sampling.set()
            sampler.join()

    report: dict[str, object] = {
        "health": health.json(),
        "requests": request_count,
        "concurrency": request_count,
        "upload_bytes_each": len(payload),
        "upload_limit_bytes": MAX_UPLOAD_BYTES,
        "image_dimensions": list(dimensions),
        "decoded_pixels": dimensions[0] * dimensions[1],
        "image_pixel_limit": MAX_IMAGE_PIXELS,
        "http_statuses": results,
        "elapsed_seconds": elapsed[0],
        "requests_per_second": request_count / elapsed[0] if elapsed[0] else None,
        "process_rss_after_models_mb": baseline_rss / (1024 * 1024),
        "process_peak_rss_mb": peak_rss / (1024 * 1024),
        "measured_on": "local Windows host; not a Render container measurement",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved stress report: {output_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure local RAM under concurrent maximum-sized image uploads."
    )
    parser.add_argument("--requests", type=int, default=3)
    parser.add_argument(
        "--output",
        default="Paper_Results/mango_presence_stress.json",
    )
    args = parser.parse_args()
    benchmark(args.requests, Path(args.output).resolve())


if __name__ == "__main__":
    main()
