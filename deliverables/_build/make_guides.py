"""Convert the study guides (Markdown) to Word documents.
  python deliverables/_build/make_guides.py      (run from the repository root)
Supports: # / ## / ### headings, paragraphs with **bold** and `code`, - bullets, - [ ] checkboxes,
numbered lists, ```code blocks```, and | tables | (first row is the header, second row the --- separator)."""
import glob
import os
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

SRC, OUT = "deliverables/_build/guides", "deliverables/study_guides"
BODY, CODE = "Calibri", "Consolas"
ACCENT = RGBColor(0x1F, 0x3A, 0x5F)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd"); s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), fill)
    tcPr.append(s)


def runs(p, text, size=11):
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`"):
            r = p.add_run(part[1:-1]); r.font.name = CODE
        else:
            r = p.add_run(part)
        if r.font.name is None:
            r.font.name = BODY
        r.font.size = Pt(size)


def convert(md_path, out_path):
    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.9); s.top_margin = s.bottom_margin = Inches(0.8)
    st = doc.styles["Normal"]; st.font.name = BODY; st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.15
    for name, size in (("Heading 1", 20), ("Heading 2", 15), ("Heading 3", 12.5)):
        h = doc.styles[name]; h.font.name = BODY; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = ACCENT
        rpr = h.element.get_or_add_rPr(); f = rpr.find(qn("w:rFonts"))
        if f is None:
            f = OxmlElement("w:rFonts"); rpr.append(f)
        for a in ("w:ascii", "w:hAnsi", "w:cs"):
            f.set(qn(a), BODY)
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme"):
            if f.get(qn(a)) is not None:
                del f.attrib[qn(a)]
    lines = open(md_path, encoding="utf-8").read().split("\n")
    i = 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(lines[i]); i += 1
            t = doc.add_table(rows=1, cols=1); t.style = "Table Grid"
            c = t.cell(0, 0); shade(c, "F2F2F2")
            p = c.paragraphs[0]; r = p.add_run("\n".join(code)); r.font.name = CODE; r.font.size = Pt(10)
            doc.add_paragraph()
        elif l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[\s\-|:]+\|$", lines[i]):
                    rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
            for ri, row in enumerate(rows):
                for ci, val in enumerate(row):
                    c = t.cell(ri, ci); p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(2)
                    runs(p, f"**{val}**" if ri == 0 and val else val, size=10)
                    if ri == 0:
                        shade(c, "DCE6F1")
            doc.add_paragraph()
            continue
        elif l.startswith("# "):
            doc.add_paragraph(l[2:], style="Heading 1")
        elif l.startswith("## "):
            doc.add_paragraph(l[3:], style="Heading 2")
        elif l.startswith("### "):
            doc.add_paragraph(l[4:], style="Heading 3")
        elif l.startswith("- [ ] "):
            p = doc.add_paragraph(style="List Bullet"); runs(p, "☐ " + l[6:])
        elif l.startswith("- "):
            p = doc.add_paragraph(style="List Bullet"); runs(p, l[2:])
        elif re.match(r"^\d+\. ", l):
            p = doc.add_paragraph(style="List Number"); runs(p, re.sub(r"^\d+\. ", "", l))
        elif l.strip():
            p = doc.add_paragraph(); runs(p, l.strip())
        i += 1
    doc.save(out_path)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for md in sorted(glob.glob(f"{SRC}/*.md")):
        out = os.path.join(OUT, os.path.basename(md).replace(".md", ".docx"))
        convert(md, out)
        print("wrote", out)
