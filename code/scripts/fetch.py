"""Multi-connection resumable downloader.

Single-connection throughput to EBI/Zenodo from CN is ~0.4-0.9 MB/s, while
6 parallel connections reach ~5 MB/s aggregate. This script splits a file into
byte ranges, downloads them concurrently, then concatenates and verifies size
and sha256.

Usage:
    python fetch.py URL OUTFILE [--conns 8] [--sha256 HEX]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import os
import sys
import time
from pathlib import Path

import requests

UA = {"User-Agent": "np-admet-bench/0.1 (academic benchmark construction)"}
CHUNK = 1 << 20


def remote_size(url: str) -> int:
    r = requests.head(url, allow_redirects=True, timeout=60, headers=UA)
    if r.status_code >= 400 or "Content-Length" not in r.headers:
        r = requests.get(url, stream=True, timeout=60, headers={**UA, "Range": "bytes=0-0"})
        cr = r.headers.get("Content-Range", "")
        r.close()
        if "/" in cr:
            return int(cr.split("/")[-1])
        return int(r.headers.get("Content-Length", 0))
    return int(r.headers["Content-Length"])


def _part_path(out: Path, i: int) -> Path:
    return out.with_suffix(out.suffix + f".part{i}")


def download_part(url: str, out: Path, i: int, start: int, end: int, retries: int = 6) -> int:
    pp = _part_path(out, i)
    have = pp.stat().st_size if pp.exists() else 0
    want = end - start + 1
    if have >= want:
        return have
    for attempt in range(retries):
        try:
            s = start + have
            r = requests.get(url, stream=True, timeout=(30, 120), headers={**UA, "Range": f"bytes={s}-{end}"})
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")
            mode = "ab" if have else "wb"
            with open(pp, mode) as fh:
                for chunk in r.iter_content(CHUNK):
                    if chunk:
                        fh.write(chunk)
            if pp.stat().st_size >= want:
                return pp.stat().st_size
        except Exception as exc:  # noqa: BLE001
            print(f"  part{i} attempt{attempt} error: {exc}", flush=True)
            time.sleep(3 * (attempt + 1))
            have = pp.stat().st_size if pp.exists() else 0
    raise RuntimeError(f"part {i} failed after {retries} attempts")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--conns", type=int, default=8)
    ap.add_argument("--sha256", default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(args.url)
    if size <= 0:
        print("could not determine remote size", file=sys.stderr)
        return 2
    print(f"remote size: {size/2**20:.1f} MB -> {out}", flush=True)

    seg = size // args.conns
    ranges = []
    for i in range(args.conns):
        start = i * seg
        end = size - 1 if i == args.conns - 1 else (i + 1) * seg - 1
        ranges.append((i, start, end))

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.conns) as ex:
        futs = [ex.submit(download_part, args.url, out, i, s, e) for i, s, e in ranges]
        for fut in cf.as_completed(futs):
            fut.result()
    print(f"all parts done in {time.time()-t0:.0f}s", flush=True)

    tmp = out.with_suffix(out.suffix + ".assembling")
    with open(tmp, "wb") as w:
        for i, _, _ in ranges:
            with open(_part_path(out, i), "rb") as r:
                while True:
                    b = r.read(8 * CHUNK)
                    if not b:
                        break
                    w.write(b)
    tmp.replace(out)
    for i, _, _ in ranges:
        _part_path(out, i).unlink(missing_ok=True)

    got = out.stat().st_size
    print(f"final size: {got/2**20:.1f} MB", flush=True)
    if got != size:
        print(f"SIZE MISMATCH expected {size}", file=sys.stderr)
        return 3
    digest = sha256_of(out)
    print(f"sha256: {digest}", flush=True)
    if args.sha256 and digest.lower() != args.sha256.lower():
        print("SHA256 MISMATCH", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
