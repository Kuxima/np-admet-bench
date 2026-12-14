"""Download hERG (CHEMBL240) Ki/Kd activities to extend the IC50-only table."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import chembl_api as api  # noqa: E402
from src import config as C  # noqa: E402

PARAMS = {"target_chembl_id": "CHEMBL240", "standard_type__in": "Ki,Kd"}


def main() -> int:
    out = C.API_DIR / "herg_ki.jsonl"
    part = out.with_suffix(".jsonl.part")
    if out.exists() and out.stat().st_size > 0:
        print(f"[skip] exists: {out}")
        return 0
    print(f"[fetch] {PARAMS}; expected {api.count('activity', PARAMS):,} records")
    n = api.download("activity", PARAMS, part)
    os.replace(part, out)
    print(f"[done] {n} records -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
