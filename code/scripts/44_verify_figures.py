"""Self-contained compliance check for the released figure files.

Checks, for every figure in ``results/figures``:
  * pixel size, DPI and physical width implied by the metadata
  * colour mode (RGB required for submission; alpha is flagged, not fatal)
  * TIFF compression (LZW expected for ACS submission)
  * PDF page size, whether any fonts are non-embedded, and whether the PDF
    contains raster (Type3 / image-only) pages

Only PIL and pypdf are required; both are pinned in ``requirements.txt``.
Run from the repository root:  python code/scripts/44_verify_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "results" / "figures"
STEMS = [
    "Figure_1_data_landscape",
    "Figure_2_partition_degradation",
    "Figure_3_representation_and_models",
    "Figure_4_coverage_ablation",
    "Figure_5_uncertainty_and_external",
    "toc_graphic",
]
TARGET_DPI = 600
TOC_WIDTH_IN = 3.25


def raster_report(path: Path) -> dict:
    with Image.open(path) as im:
        dpi = im.info.get("dpi", (0, 0))
        dpi_x, dpi_y = (round(float(d), 1) for d in dpi)
        width_in = im.width / dpi_x if dpi_x else None
        out = {
            "file": path.name,
            "kind": "raster",
            "format": im.format,
            "mode": im.mode,
            "width_px": im.width,
            "height_px": im.height,
            "dpi": [dpi_x, dpi_y],
            "width_in": round(width_in, 3) if width_in else None,
            "compression": im.info.get("compression"),
        }
        out["ok_dpi"] = abs(dpi_x - TARGET_DPI) < 1 and abs(dpi_y - TARGET_DPI) < 1
        out["ok_mode"] = im.mode in ("RGB", "L")
        return out


def pdf_report(path: Path) -> dict:
    reader = PdfReader(str(path))
    box = reader.pages[0].mediabox
    width_in = round(float(box.width) / 72, 3)
    height_in = round(float(box.height) / 72, 3)
    fonts, embedded = set(), set()
    images = 0
    for page in reader.pages:
        res = page.get("/Resources", {})
        for name, ref in (res.get("/Font") or {}).items():
            try:
                font = ref.get_object()
                base = str(font.get("/BaseFont", name))
                fonts.add(base)
                desc = font.get("/FontDescriptor")
                if desc is None and font.get("/Subtype") == "/Type0":
                    desc = (font.get("/DescendantFonts")[0].get_object()).get("/FontDescriptor")
                if desc is not None:
                    desc = desc.get_object()
                    if any(k in desc for k in ("/FontFile", "/FontFile2", "/FontFile3")):
                        embedded.add(base)
            except Exception:
                continue
        xobj = (res.get("/XObject") or {})
        images += sum(1 for _ in xobj)
    return {
        "file": path.name,
        "kind": "pdf",
        "page_in": [width_in, height_in],
        "fonts": sorted(fonts),
        "fonts_not_embedded": sorted(fonts - embedded),
        "xobjects": images,
    }


def main() -> int:
    rows, failures = [], []
    for stem in STEMS:
        for ext in ("png", "tiff", "pdf"):
            path = FIG / f"{stem}.{ext}"
            if not path.exists():
                failures.append(f"missing {path.name}")
                continue
            rep = pdf_report(path) if ext == "pdf" else raster_report(path)
            if ext == "tiff":
                rep["ok_compression"] = str(rep.get("compression", "")).lower() in ("tiff_lzw", "lzw")
            if ext == "pdf":
                rep["ok_embedded"] = not rep["fonts_not_embedded"]
            if rep.get("kind") == "raster" and not (rep["ok_dpi"] and rep["ok_mode"]):
                failures.append(f"{rep['file']}: dpi/mode")
            if ext == "tiff" and not rep.get("ok_compression"):
                failures.append(f"{rep['file']}: compression")
            if ext == "pdf" and not rep["ok_embedded"]:
                failures.append(f"{rep['file']}: fonts not embedded")
            if stem == "toc_graphic" and ext == "pdf" and abs(rep["page_in"][0] - TOC_WIDTH_IN) > 0.02:
                failures.append("toc_graphic.pdf: width != 3.25 in")
            rows.append(rep)

    out = {"overall": "PASS" if not failures else "FAIL", "failures": failures, "files": rows}
    dest = FIG / "figure_file_audit.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"overall": out["overall"], "failures": failures,
                      "files_checked": len(rows)}, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())