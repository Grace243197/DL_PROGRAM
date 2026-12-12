"""Download and unpack a Kaggle NTHU-DDD mirror.

Kaggle's dataset download endpoint honours HTTP range requests, so the
archive is fetched as N parallel byte ranges.  The token is read from
``KAGGLE_API_TOKEN`` or ``.secrets/kaggle_token.txt`` and is never printed.

Usage:
    python scripts/fetch_nthu.py --ref suyashpokle2/nthu-ddd --workers 8 --extract
"""
from __future__ import annotations

import argparse
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
PRINT_LOCK = threading.Lock()


class RangeIgnored(RuntimeError):
    """Raised when the server answers 200 instead of a partial 206."""


def token() -> str:
    value = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not value:
        secret = ROOT / ".secrets" / "kaggle_token.txt"
        if secret.exists():
            value = secret.read_text(encoding="utf-8").strip()
    if not value:
        raise SystemExit("Kaggle token missing; set KAGGLE_API_TOKEN or .secrets/kaggle_token.txt")
    return value


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "Authorization": f"Bearer {token()}",
        "User-Agent": "uta-rldd-w16-external/1.0",
    })
    return s


def content_length(s: requests.Session, url: str) -> int:
    for attempt in range(1, 13):
        try:
            r = s.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=(20, 60))
            if r.status_code == 429 or 500 <= r.status_code < 600:
                time.sleep(min(120, 3 * 2 ** attempt))
                continue
            if r.status_code not in (200, 206):
                raise SystemExit(f"HTTP {r.status_code} for {url}")
            header = r.headers.get("Content-Range", "")
            r.close()
            if "/" in header:
                return int(header.rsplit("/", 1)[1])
            length = int(r.headers.get("Content-Length") or 0)
            if length:
                return length
        except requests.RequestException:
            time.sleep(min(120, 3 * 2 ** attempt))
    raise SystemExit("cannot determine archive size")


def fetch_range(s: requests.Session, url: str, start: int, end: int, target: Path,
                progress: dict, lock: threading.Lock) -> None:
    expected = end - start + 1
    for attempt in range(1, 21):
        existing = target.stat().st_size if target.exists() else 0
        if existing >= expected:
            return
        headers = {"Range": f"bytes={start + existing}-{end}"}
        try:
            with s.get(url, headers=headers, stream=True, timeout=(20, 120)) as r:
                if r.status_code == 429 or 500 <= r.status_code < 600:
                    time.sleep(min(120, 3 * 2 ** attempt))
                    continue
                if r.status_code == 206:
                    content_range = r.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {start + existing}-"):
                        raise RuntimeError(f"bad range {content_range}")
                elif r.status_code == 200:
                    raise RangeIgnored()
                else:
                    raise RuntimeError(f"HTTP {r.status_code}")
                mode = "ab" if existing else "wb"
                with target.open(mode) as output:
                    for chunk in r.iter_content(1024 * 1024):
                        if not chunk:
                            continue
                        output.write(chunk)
                        with lock:
                            progress["done"] += len(chunk)
                            if progress["done"] >= progress["next_print"]:
                                progress["next_print"] += 256 * 1024 * 1024
                                with PRINT_LOCK:
                                    print(f"  {progress['done'] / 1024 ** 3:.2f}/"
                                          f"{progress['total'] / 1024 ** 3:.2f} GiB", flush=True)
            if target.stat().st_size >= expected:
                return
        except RangeIgnored:
            raise
        except (requests.RequestException, OSError, RuntimeError) as error:
            if attempt == 20:
                raise SystemExit(f"chunk failed: {error}")
            time.sleep(min(120, 3 * 2 ** attempt))


def download_single(s: requests.Session, url: str, target: Path) -> Path:
    """Fallback for servers that ignore Range: one streamed download."""
    partial = target.with_suffix(target.suffix + ".part")
    with s.get(url, stream=True, timeout=(20, 300)) as response:
        response.raise_for_status()
        with partial.open("wb") as output:
            for chunk in response.iter_content(4 * 1024 * 1024):
                if chunk:
                    output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
    os.replace(partial, target)
    return target


def download(ref: str, target: Path, workers: int) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}"
    s = session()
    total = content_length(s, url)
    print(f"archive {total / 1024 ** 3:.2f} GiB, {workers} ranges", flush=True)
    chunk_dir = target.with_name(target.name + ".chunks")
    chunk_dir.mkdir(exist_ok=True)
    size = (total + workers - 1) // workers
    ranges = []
    for index in range(workers):
        start = index * size
        end = min(total - 1, start + size - 1)
        if start <= end:
            ranges.append((index, start, end))
    progress = {"done": 0, "total": total, "next_print": 256 * 1024 * 1024}
    lock = threading.Lock()
    parts = [chunk_dir / f"{index:02d}.part" for index, _, _ in ranges]
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fetch_range, s, url, start, end, part, progress, lock)
                       for (_, start, end), part in zip(ranges, parts)]
            for future in as_completed(futures):
                future.result()
    except RangeIgnored:
        print("server ignored Range; falling back to a single stream", flush=True)
        for part in parts:
            part.unlink(missing_ok=True)
        chunk_dir.rmdir()
        return download_single(s, url, target)
    temporary = target.with_suffix(target.suffix + ".part")
    with temporary.open("wb") as output:
        for part in parts:
            with part.open("rb") as source:
                while block := source.read(8 * 1024 * 1024):
                    output.write(block)
    os.replace(temporary, target)
    for part in parts:
        part.unlink(missing_ok=True)
    chunk_dir.rmdir()
    print(f"downloaded {target.stat().st_size / 1024 ** 3:.2f} GiB -> {target}", flush=True)
    return target


def unpack(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as package:
        bad = package.testzip()
        if bad is not None:
            raise SystemExit(f"Corrupt zip member: {bad}")
        package.extractall(destination)
    print(f"extracted to {destination}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default="suyashpokle2/nthu-ddd")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "external" / "nthu_ddd")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    slug = args.ref.replace("/", "__")
    archive = args.output_dir / f"{slug}.zip"
    if archive.exists() and not args.force:
        print(f"archive exists: {archive} ({archive.stat().st_size / 1024 ** 3:.2f} GiB)")
    else:
        print(f"downloading {args.ref}", flush=True)
        download(args.ref, archive, max(1, args.workers))
    if args.extract:
        unpack(archive, args.output_dir / slug)


if __name__ == "__main__":
    main()
