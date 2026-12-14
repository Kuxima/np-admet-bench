"""Download ChEMBL activity records for each registered endpoint to JSONL.

Writes to a .part file and renames on completion, so several processes can run
in parallel on disjoint endpoint sets without producing truncated files.

Usage:
    python scripts/04_extract.py                      # all endpoints, sequential
    python scripts/04_extract.py solubility logd      # selected endpoints
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import chembl_api as api  # noqa: E402


def main(argv: list[str]) -> int:
    keys = argv or [e.key for e in C.ENDPOINTS]
    C.API_DIR.mkdir(parents=True, exist_ok=True)
    for key in keys:
        ep = C.ENDPOINT_BY_KEY[key]
        out = C.API_DIR / f"{key}.jsonl"
        part = out.with_suffix(".jsonl.part")
        if out.exists() and out.stat().st_size > 0:
            print(f"[skip] {key}: {out.stat().st_size/2**20:.1f} MB exists", flush=True)
            continue
        print(f"[fetch] {key} params={ep.api_params}", flush=True)
        n = api.download("activity", ep.api_params, part)
        os.replace(part, out)
        print(f"[done] {key}: {n} activities", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
