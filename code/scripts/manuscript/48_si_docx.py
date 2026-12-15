"""Render docs/supporting_information.md into a submission-ready DOCX."""

from __future__ import annotations

import subprocess
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[3]
MD = ROOT / "docs" / "supporting_information.md"
DOCX = ROOT / "docs" / "supporting_information.docx"


def set_run_font(run, size=10, bold=None):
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


def main() -> None:
    subprocess.run(
        ["pandoc", str(MD), "-f", "markdown", "-t", "docx", "-o", str(DOCX)],
        check=True,
    )
    doc = Document(str(DOCX))

    for section in doc.sections:
        section.orientation = WD_ORIENT.PORTRAIT
        section.page_width = Inches(8.5)
        section.page_height = Inches(11)
        for edge in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
            setattr(section, edge, Inches(1))

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(4)

    for name in ("Heading 1", "Heading 2", "Heading 3"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.color.rgb = None
        style.font.italic = False
        style.font.bold = True
        style.font.size = Pt(13 if name == "Heading 1" else 11)
        style.paragraph_format.space_before = Pt(10)
        style.paragraph_format.space_after = Pt(4)

    for para in doc.paragraphs:
        text = para.text.strip()
        if len(text) > 2 and set(text) <= {"-"}:
            para._element.getparent().remove(para._element)
            continue
        for run in para.runs:
            set_run_font(run, bold=run.bold)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.line_spacing = 1.0
                    para.paragraph_format.space_after = Pt(0)
                    for run in para.runs:
                        set_run_font(run, size=8)

    doc.save(str(DOCX))
    print(f"wrote {DOCX} ({DOCX.stat().st_size/1024:.1f} kB)")


if __name__ == "__main__":
    main()
