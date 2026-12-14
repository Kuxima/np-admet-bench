"""Thin client for the ChEMBL REST API with paging, retry and JSONL output.

EBI throttles the 5.5 GB SQLite dump from this network (~0.05-0.4 MB/s, stalls),
but the API is responsive and returns activity records that already carry
assay_description, assay_type, bao_endpoint, document_year and canonical_smiles,
which is enough for fully traceable extraction.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

import requests

BASE = "https://www.ebi.ac.uk/chembl/api/data"
UA = {"User-Agent": "np-admet-bench/0.1 (academic benchmark)"}
SESSION = requests.Session()
SESSION.headers.update(UA)


def api_get(resource: str, params: dict, retries: int = 6) -> dict:
    url = f"{BASE}/{resource}.json"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=(20, 180))
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(3 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{resource} failed after {retries}: {last}")


def count(resource: str, params: dict) -> int:
    p = dict(params)
    p["limit"] = 1
    return int(api_get(resource, p)["page_meta"]["total_count"])


def iter_pages(resource: str, params: dict, page_size: int = 1000) -> Iterable[list[dict]]:
    offset = 0
    while True:
        p = dict(params)
        p.update({"limit": page_size, "offset": offset})
        js = api_get(resource, p)
        key = {"activity": "activities", "assay": "assays"}[resource]
        rows = js.get(key, [])
        if not rows:
            return
        yield rows
        offset += page_size
        total = int(js["page_meta"]["total_count"])
        if offset >= total:
            return
        time.sleep(0.15)


def download(resource: str, params: dict, out_path: Path, page_size: int = 1000) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for rows in iter_pages(resource, params, page_size):
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            n += len(rows)
            print(f"  {resource}: {n} rows", flush=True)
    return n
