"""Render docs/manuscript_v2.md into an ACS-style submission DOCX.

Pandoc handles markdown -> docx; this script then applies JMC-like page and
paragraph formatting (Letter, 1 in margins, Times New Roman 12 pt, double
spacing, continuous line numbers) and demotes heading colours to plain bold.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
MD = ROOT / "docs" / "manuscript_v2.md"
DOCX = ROOT / "docs" / "manuscript_v2.docx"


def convert() -> None:
    subprocess.run(
        ["pandoc", str(MD), "-f", "markdown", "-t", "docx", "-o", str(DOCX)],
        check=True,
    )


def set_run_font(run, size=12, bold=None) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), "Times New Roman")
    if bold is not None:
        run.bold = bold


def add_line_numbers(section) -> None:
    sect_pr = section._sectPr
    ln = sect_pr.find(qn("w:lnNumType"))
    if ln is None:
        ln = OxmlElement("w:lnNumType")
        sect_pr.append(ln)
    ln.set(qn("w:countBy"), "1")
    ln.set(qn("w:restart"), "continuous")


def strip_working_matter(doc) -> None:
    """Drop the draft header note and the internal checklist from the build."""
    paras = list(doc.paragraphs)
    cursor = doc._body._body
    drop_from = None
    for para in paras:
        text = para.text.strip()
        if text.startswith("NP-ADMET Bench — manuscript v2"):
            cursor.remove(para._element)
            continue
        if text.startswith("Rewritten against"):
            cursor.remove(para._element)
            continue
        if text == "Title":
            cursor.remove(para._element)
            continue
        if text.startswith("Items to confirm before submission"):
            drop_from = para._element
            break
    if drop_from is not None:
        node = drop_from
        while node is not None:
            nxt = node.getnext()
            cursor.remove(node)
            node = nxt
    for para in doc.paragraphs:
        if para.text.strip() == "Split-controlled ADMET benchmarking":
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if para.text.strip().startswith("Split-controlled ADMET benchmarking for natural products"):
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in para.runs:
                set_run_font(run, size=14, bold=True)


def main() -> None:
    convert()
    doc = Document(str(DOCX))

    for section in doc.sections:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11)
        for edge in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
            setattr(section, edge, Inches(1))
        add_line_numbers(section)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 2.0
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)

    for name in ("Heading 1", "Heading 2", "Heading 3"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.color.rgb = None
        style.font.italic = False
        style.font.size = Pt(14 if name == "Heading 1" else 12)
        style.font.bold = True
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(6)

    for para in doc.paragraphs:
        text = para.text.strip()
        if len(text) > 2 and set(text) <= {"-"}:
            para._element.getparent().remove(para._element)
            continue
        for run in para.runs:
            set_run_font(run, bold=run.bold)
        if para.style.name.startswith("Heading"):
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT

    strip_working_matter(doc)

    for table in doc.tables:
        table.autofit = True
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.line_spacing = 1.0
                    para.paragraph_format.space_after = Pt(0)
                    for run in para.runs:
                        set_run_font(run, size=9)

    doc.save(str(DOCX))
    print(f"wrote {DOCX} ({DOCX.stat().st_size/1024:.1f} kB)")


if __name__ == "__main__":
    main()
