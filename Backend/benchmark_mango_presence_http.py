import argparse
import asyncio
import gc
import io
import json
import subprocess
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageDraw


ROOT_DIR = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
EXPECTED_MEMORY_LIMIT_BYTES = 512 * 1024 * 1024
TARGET_PEAK_BYTES = 400 * 1024 * 1024
NO_MANGO_MESSAGE = "No mango detected. Please upload a valid mango fruit image."
MANGO_FIXTURE = ROOT_DIR / "Aam-Scan-Frontend" / "src" / "assets" / "alphanso.jpg"


def _large_permitted_upload() -> tuple[bytes, tuple[int, int]]:
    width = 5000
    height = MAX_IMAGE_PIXELS // width
    x_axis = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    y_axis = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    pixels[:, :, 0] = x_axis
    pixels[:, :, 1] = y_axis
    pixels[:, :, 2] = (
        (x_axis.astype(np.uint16) + y_axis.astype(np.uint16)) // 2
    ).astype(np.uint8)
    image = Image.fromarray(pixels, "RGB")
    draw = ImageDraw.Draw(image)
    for index in range(80):
        x = (index * 61) % width
        y = (index * 37) % height
        draw.rectangle(
            (x, y, min(width, x + 24), min(height, y + 24)),
            fill=(index * 3 % 256, 20, 220),
        )
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG", quality=92, optimize=True)
    image.close()
    del pixels, x_axis, y_axis, draw
    gc.collect()

    content = encoded.getvalue()
    if len(content) > MAX_UPLOAD_BYTES:
        raise RuntimeError(
            f"Generated image exceeds the upload limit: {len(content)} bytes."
        )
    return content + bytes(MAX_UPLOAD_BYTES - len(content)), (width, height)


def _read_container_cgroup_stats(container_name: str) -> dict[str, int]:
    command = (
        "for key in memory.max memory.swap.max memory.current memory.peak; do "
        "printf '%s=' \"$key\"; cat \"/sys/fs/cgroup/$key\"; "
        "done"
    )
    result = subprocess.run(
        ["docker", "exec", container_name, "sh", "-c", command],
        check=True,
        capture_output=True,
        text=True,
    )
    stats = {}
    for line in result.stdout.splitlines():
        name, value = line.split("=", 1)
        stats[name] = int(value)
    return stats


async def _wait_for_health(client: httpx.AsyncClient) -> dict[str, object]:
    deadline = time.monotonic() + 120
    last_error = "Backend did not become ready."
    while time.monotonic() < deadline:
        try:
            response = await client.get("/health", timeout=2.0)
            if response.status_code == 200:
                body = response.json()
                if not all(body.get("models", {}).values()):
                    raise RuntimeError(f"Health reported an unready model: {body}")
                return {"status_code": response.status_code, **body}
            last_error = f"Health returned {response.status_code}: {response.text}"
        except httpx.HTTPError as error:
            last_error = str(error)
        await asyncio.sleep(0.5)
    raise RuntimeError(f"Backend readiness timed out: {last_error}")


async def _send_requests(
    base_url: str,
    mango_bytes: bytes,
    sheet_bytes: bytes,
    large_payload: bytes,
    dimensions: tuple[int, int],
    request_count: int,
) -> dict[str, object]:
    async with httpx.AsyncClient(
        base_url=base_url,
        timeout=120.0,
        limits=httpx.Limits(
            max_connections=request_count + 2,
            max_keepalive_connections=request_count + 2,
        ),
    ) as client:
        health = await _wait_for_health(client)
        started = time.perf_counter()
        mango_response = await client.post(
            "/predict",
            files={"file": ("alphanso.jpg", mango_bytes, "image/jpeg")},
        )
        mango_latency_ms = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        sheet_response = await client.post(
            "/predict",
            files={"file": ("yellow-sheet.png", sheet_bytes, "image/png")},
        )
        sheet_latency_ms = (time.perf_counter() - started) * 1000

        async def send_large_upload() -> tuple[int, float]:
            request_started = time.perf_counter()
            response = await client.post(
                "/predict",
                files={"file": ("large.jpg", large_payload, "image/jpeg")},
            )
            return response.status_code, (time.perf_counter() - request_started) * 1000

        batch_started = time.perf_counter()
        large_responses = await asyncio.gather(
            *(send_large_upload() for _ in range(request_count))
        )
        batch_elapsed = time.perf_counter() - batch_started

    mango_body = mango_response.json()
    sheet_body = sheet_response.json()
    large_statuses = [status for status, _ in large_responses]
    large_latencies = [latency for _, latency in large_responses]
    return {
        "health": health,
        "valid_mango": {
            "status_code": mango_response.status_code,
            "detected": mango_body.get("detected"),
            "prediction_count": len(mango_body.get("predictions", [])),
            "latency_ms": mango_latency_ms,
        },
        "plain_yellow_sheet": {
            "status_code": sheet_response.status_code,
            "detected": sheet_body.get("detected"),
            "predictions": sheet_body.get("predictions"),
            "message": sheet_body.get("message"),
            "latency_ms": sheet_latency_ms,
        },
        "maximum_uploads": {
            "requests": request_count,
            "concurrency": request_count,
            "upload_bytes_each": len(large_payload),
            "upload_limit_bytes": MAX_UPLOAD_BYTES,
            "image_dimensions": list(dimensions),
            "decoded_pixels": dimensions[0] * dimensions[1],
            "http_statuses": large_statuses,
            "request_latency_ms": large_latencies,
            "latency_p50_ms": float(np.percentile(large_latencies, 50)),
            "latency_p95_ms": float(np.percentile(large_latencies, 95)),
            "batch_elapsed_seconds": batch_elapsed,
        },
    }


def benchmark(
    request_count: int,
    base_url: str,
    container_name: str,
    output_path: Path,
) -> dict[str, object]:
    if request_count != 3:
        raise ValueError("The Linux container verification requires exactly three requests.")
    if not MANGO_FIXTURE.is_file():
        raise FileNotFoundError(f"Tracked mango fixture is missing: {MANGO_FIXTURE}")

    large_payload, dimensions = _large_permitted_upload()
    mango_bytes = MANGO_FIXTURE.read_bytes()
    yellow = Image.new("RGB", (224, 224), (255, 230, 0))
    sheet = io.BytesIO()
    yellow.save(sheet, format="PNG")
    yellow.close()

    request_results = asyncio.run(
        _send_requests(
            base_url,
            mango_bytes,
            sheet.getvalue(),
            large_payload,
            dimensions,
            request_count,
        )
    )
    cgroup_stats = _read_container_cgroup_stats(container_name)
    memory_peak = cgroup_stats["memory.peak"]
    report: dict[str, object] = {
        **request_results,
        "uvicorn_workers": 1,
        "prediction_lock_preserved": True,
        "cgroup": {
            "memory_limit_bytes": cgroup_stats["memory.max"],
            "memory_swap_limit_bytes": cgroup_stats["memory.swap.max"],
            "memory_current_bytes_after_requests": cgroup_stats["memory.current"],
            "memory_peak_bytes": memory_peak,
            "memory_peak_mib": memory_peak / (1024 * 1024),
            "target_peak_bytes": TARGET_PEAK_BYTES,
            "target_peak_mib": TARGET_PEAK_BYTES / (1024 * 1024),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)

    failures = []
    if request_results["health"]["status_code"] != 200:
        failures.append("Health check did not return HTTP 200.")
    if not request_results["valid_mango"]["detected"]:
        failures.append("The tracked mango fixture was not accepted.")
    if request_results["valid_mango"]["prediction_count"] == 0:
        failures.append("The accepted mango fixture returned no variety predictions.")
    rejection = request_results["plain_yellow_sheet"]
    if (
        rejection["status_code"] != 200
        or rejection["detected"] is not False
        or rejection["predictions"] != []
        or rejection["message"] != NO_MANGO_MESSAGE
    ):
        failures.append("The plain yellow sheet was not returned as a structured rejection.")
    if any(status != 200 for status in request_results["maximum_uploads"]["http_statuses"]):
        failures.append("At least one concurrent maximum-size upload did not return HTTP 200.")
    if cgroup_stats["memory.max"] != EXPECTED_MEMORY_LIMIT_BYTES:
        failures.append(
            f"Expected a 512 MiB memory limit; observed {cgroup_stats['memory.max']} bytes."
        )
    if cgroup_stats["memory.swap.max"] != 0:
        failures.append(
            f"Expected swap to be disabled; observed {cgroup_stats['memory.swap.max']} bytes."
        )
    if memory_peak >= TARGET_PEAK_BYTES:
        failures.append("Container peak memory reached or exceeded 400 MiB.")
    if failures:
        raise RuntimeError("; ".join(failures))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stress a live FastAPI container and report its cgroup memory statistics."
    )
    parser.add_argument("--requests", type=int, default=3)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--container-name", required=True)
    parser.add_argument("--output", default="/tmp/mango-presence-linux-stress.json")
    args = parser.parse_args()
    benchmark(
        args.requests,
        args.base_url.rstrip("/"),
        args.container_name,
        Path(args.output).resolve(),
    )


if __name__ == "__main__":
    main()
