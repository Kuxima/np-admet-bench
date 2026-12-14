"""Segmented FTP downloader (EBI throttles HTTPS but not FTP).

Each worker opens its own FTP connection, issues REST <offset> and reads exactly
the bytes belonging to its segment. Parts are written to <out>.segN and merged.

Usage: python fetch_ftp.py HOST PATH OUT [--conns 5]
"""
from __future__ import annotations

import argparse
import ftplib
import os
import sys
import threading
import time
from pathlib import Path

BLOCK = 1 << 20


def ftp_size(host: str, path: str) -> int:
    with ftplib.FTP(host, timeout=60) as ftp:
        ftp.login()
        ftp.voidcmd("TYPE I")
        return ftp.size(path)


def download_segment(host: str, path: str, start: int, end: int, dest: Path, idx: int) -> None:
    want = end - start + 1
    have = dest.stat().st_size if dest.exists() else 0
    if have >= want:
        return
    for attempt in range(8):
        try:
            with ftplib.FTP(host, timeout=120) as ftp:
                ftp.login()
                ftp.voidcmd("TYPE I")
                conn = ftp.transfercmd(f"RETR {path}", rest=start + have)
                mode = "ab" if have else "wb"
                with open(dest, mode) as fh:
                    while have < want:
                        buf = conn.recv(min(BLOCK, want - have))
                        if not buf:
                            break
                        fh.write(buf)
                        have += len(buf)
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
                ftp.voidresp()
            if have >= want:
                return
        except Exception as exc:  # noqa: BLE001
            print(f"[seg{idx}] attempt {attempt}: {exc}", flush=True)
            time.sleep(3 * (attempt + 1))
            have = dest.stat().st_size if dest.exists() else 0
    raise RuntimeError(f"segment {idx} incomplete ({have}/{want})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("remote_path")
    ap.add_argument("out")
    ap.add_argument("--conns", type=int, default=5)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    size = ftp_size(args.host, args.remote_path)
    print(f"remote size {size/2**20:.1f} MB", flush=True)

    seg = size // args.conns
    plan = []
    for i in range(args.conns):
        s = i * seg
        e = size - 1 if i == args.conns - 1 else (i + 1) * seg - 1
        plan.append((i, s, e, out.with_suffix(out.suffix + f".seg{i}")))

    threads = []
    for i, s, e, d in plan:
        t = threading.Thread(target=download_segment, args=(args.host, args.remote_path, s, e, d, i), daemon=True)
        t.start()
        threads.append(t)
    t0 = time.time()
    for t in threads:
        t.join()
    print(f"parts done in {time.time()-t0:.0f}s", flush=True)

    tmp = out.with_suffix(out.suffix + ".assembling")
    with open(tmp, "wb") as w:
        for _, _, _, d in plan:
            with open(d, "rb") as r:
                while True:
                    b = r.read(8 * BLOCK)
                    if not b:
                        break
                    w.write(b)
    os.replace(tmp, out)
    for _, _, _, d in plan:
        d.unlink(missing_ok=True)
    print(f"final {out.stat().st_size/2**20:.1f} MB", flush=True)
    if out.stat().st_size != size:
        print("SIZE MISMATCH", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
