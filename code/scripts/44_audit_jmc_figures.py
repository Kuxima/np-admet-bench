"""Independent file-level audit for the five redesigned JMC main figures."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "submission" / "main_figures_v2"
SCRIPTS = Path(os.environ.get(
    "SCIENTIFIC_VISUALIZATION_SCRIPTS",
    str(Path.home() / ".agents" / "skills" / "scientific-visualization" / "scripts"),
))
sys.path.insert(0, str(SCRIPTS))
from image_metadata import inspect_file  # noqa: E402


def close(a, b, tol=0.02):
    return a is not None and abs(float(a) - float(b)) <= tol


def pdf_objects(path):
    reader = PdfReader(path, strict=False)
    images, forms = 0, 0
    seen = set()

    def walk(resources):
        nonlocal images, forms
        if not resources:
            return
        resources = resources.get_object() if hasattr(resources, "get_object") else resources
        xobjects = resources.get("/XObject") if resources else None
        if not xobjects:
            return
        xobjects = xobjects.get_object()
        for _, ref in xobjects.items():
            obj = ref.get_object()
            marker = getattr(ref, "idnum", id(obj))
            if marker in seen:
                continue
            seen.add(marker)
            subtype = str(obj.get("/Subtype", ""))
            if subtype == "/Image":
                images += 1
            elif subtype == "/Form":
                forms += 1
                walk(obj.get("/Resources"))

    for page in reader.pages:
        walk(page.get("/Resources"))
    return len(reader.pages), images, forms


def main():
    manifest = pd.read_csv(OUT / "figure_manifest.csv")
    records = []
    full = []
    for _, item in manifest.iterrows():
        width_in, height_in = float(item.width_in), float(item.height_in)
        for fmt in ("png", "tiff", "pdf"):
            name = str(item[fmt])
            path = OUT / name
            report = inspect_file(path)
            meta = report["metadata"]
            checks = {}
            if fmt in {"png", "tiff"}:
                checks = {
                    "width_px": meta["width_px"] == round(width_in * 600),
                    "height_px": meta["height_px"] == round(height_in * 600),
                    "dpi_600": close(meta.get("dpi_x"), 600, 0.02) and close(meta.get("dpi_y"), 600, 0.02),
                    "physical_width_in": close(meta.get("width_mm_from_metadata"), width_in * 25.4, 0.02),
                    "physical_height_in": close(meta.get("height_mm_from_metadata"), height_in * 25.4, 0.02),
                }
                if fmt == "tiff":
                    checks.update({
                        "rgb": meta.get("mode") == "RGB",
                        "no_alpha": meta.get("has_alpha") is False,
                        "lzw": str(meta.get("compression", "")).lower() in {"tiff_lzw", "lzw"},
                    })
                pages = images = forms = None
            else:
                pages, images, forms = pdf_objects(path)
                font = meta.get("font_resources") or {}
                checks = {
                    "one_page": pages == 1,
                    "physical_width_in": close(meta.get("width_mm"), width_in * 25.4, 0.02),
                    "physical_height_in": close(meta.get("height_mm"), height_in * 25.4, 0.02),
                    "fonts_embedded": font.get("all_embedded") is True,
                    "no_raster_images": images == 0,
                }
            status = "PASS" if all(checks.values()) else "FAIL"
            records.append({
                "figure": item.figure,
                "file": name,
                "format": fmt,
                "status": status,
                "checks": "; ".join(f"{k}={v}" for k, v in checks.items()),
                "pdf_pages": pages,
                "pdf_image_xobjects": images,
                "pdf_form_xobjects": forms,
                "size_bytes": path.stat().st_size,
            })
            full.append({"file": name, "status": status, "checks": checks, "inspection": report})
    tab = pd.DataFrame(records)
    tab.to_csv(OUT / "figure_file_audit.csv", index=False)
    (OUT / "figure_file_audit.json").write_text(
        json.dumps({"overall": "PASS" if (tab.status == "PASS").all() else "FAIL", "files": full}, indent=2),
        encoding="utf-8",
    )
    print(tab[["figure", "format", "status", "pdf_image_xobjects", "size_bytes"]].to_string(index=False))
    print(f"\nOverall: {'PASS' if (tab.status == 'PASS').all() else 'FAIL'}")
    if not (tab.status == "PASS").all():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
