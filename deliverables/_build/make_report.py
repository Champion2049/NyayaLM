"""Build the NyayaLM project report (.docx) in the format of the team's earlier report, plus humanizing batches.
  python deliverables/_build/make_report.py          (run from the repository root)
Source: deliverables/_build/report/*.md, with this small markup:
  # N | TITLE           chapter (N = number, or ABSTRACT without a number)
  ## 1.1 Title         section
  - text               bullet
  !fig path | caption [| width in inches]
  !table caption       then !widths a,b,... (optional) and | rows | (first row = header), ending at a blank line
  !eq text | number    displayed equation
  <!-- batch N -->     start of humanizing batch N
Citations are written [k] with the keys of refs.py and renumbered in order of first appearance."""
import glob
import os
import re
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

sys.path.insert(0, os.path.dirname(__file__))
from refs import REFS  # noqa: E402

SRC = "deliverables/_build/report"
OUT = "deliverables/NyayaLM_Project_Report.docx"
BATCH_DIR = "deliverables/humanize_batches/report"
COURSE_CODE = "23AID472"
FONT = "Times New Roman"
TEXT_W = 6.0                       # inches between the margins
DEPT = "Dept. of CSE, ASC, Bengaluru"


# ---------------------------------------------------------------- parse source
def load_blocks():
    lines = []
    for f in sorted(glob.glob(f"{SRC}/*.md")):
        lines += open(f, encoding="utf-8").read().split("\n") + [""]
    blocks, i = [], 0
    while i < len(lines):
        l = lines[i].rstrip()
        m = re.match(r"<!-- batch (\d+) -->", l)
        if m:
            blocks.append(("batch", int(m.group(1)))); i += 1; continue
        if not l:
            i += 1; continue
        if l.startswith("# "):
            num, title = [x.strip() for x in l[2:].split("|")] if "|" in l else ("", l[2:].strip())
            blocks.append(("chapter", num, title))
        elif l.startswith("## "):
            blocks.append(("section", l[3:].strip()))
        elif l.startswith("- "):
            blocks.append(("bullet", l[2:].strip()))
        elif l.startswith("!fig "):
            parts = [p.strip() for p in l[5:].split("|")]
            blocks.append(("fig", parts[0], parts[1], float(parts[2]) if len(parts) > 2 else None))
        elif l.startswith("!eq "):
            t, n = [p.strip() for p in l[4:].rsplit("|", 1)]
            blocks.append(("eq", t, n))
        elif l.startswith("!table "):
            cap, widths, rows = l[7:].strip(), None, []
            i += 1
            while i < len(lines) and lines[i].strip():
                r = lines[i].strip()
                if r.startswith("!widths "):
                    widths = [float(x) for x in r[8:].split(",")]
                else:
                    rows.append([c.strip() for c in r.strip("|").split("|")])
                i += 1
            blocks.append(("table", cap, widths, rows))
            continue
        else:
            blocks.append(("para", l.strip()))
        i += 1
    return blocks


def renumber(blocks):
    order = {}

    def visit(s):
        for k in re.findall(r"\[(\d+)\]", s):
            k = int(k)
            if k not in REFS:
                raise SystemExit(f"unknown reference key {k}")
            order.setdefault(k, len(order) + 1)
    for b in blocks:
        for x in b[1:]:
            if isinstance(x, str):
                visit(x)
            elif isinstance(x, list):
                for row in x:
                    if isinstance(row, list):
                        for c in row:
                            visit(c)
    return order


def cite(s, order):
    return re.sub(r"\[(\d+)\]", lambda m: f"[{order[int(m.group(1))]}]", s)


# ---------------------------------------------------------------- docx helpers
def set_cell_shading(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def add_field(run, instr):
    for kind, text in (("begin", None), ("instr", instr), ("separate", None), ("text", "1"), ("end", None)):
        if kind == "instr":
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text
        elif kind == "text":
            el = OxmlElement("w:t"); el.text = text
        else:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
        run._r.append(el)


def page_numbering(section, fmt, start):
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:fmt"), fmt); pg.set(qn("w:start"), str(start))
    section._sectPr.append(pg)


def para(doc_or_cell, text="", size=12, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=6,
         before=0, spacing=1.5, style=None, font=FONT, keep_next=False):
    p = doc_or_cell.add_paragraph(style=style) if style else doc_or_cell.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align; pf.space_after = Pt(after); pf.space_before = Pt(before)
    pf.line_spacing = spacing; pf.keep_with_next = keep_next
    if text:
        r = p.add_run(text); r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic; r.font.name = font
    return p


def style_fonts(doc):
    st = doc.styles["Normal"]
    st.font.name = FONT; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    for name, size, align in (("Heading 1", 16, WD_ALIGN_PARAGRAPH.CENTER), ("Heading 2", 14, WD_ALIGN_PARAGRAPH.LEFT)):
        h = doc.styles[name]
        h.font.name = FONT; h.font.size = Pt(size); h.font.bold = True; h.font.italic = False
        h.font.color.rgb = RGBColor(0, 0, 0)
        rpr = h.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts"); rpr.append(fonts)
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(a), FONT)
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            if fonts.get(qn(a)) is not None:
                del fonts.attrib[qn(a)]
        h.paragraph_format.alignment = align
        h.paragraph_format.space_before = Pt(12 if name == "Heading 2" else 0)
        h.paragraph_format.space_after = Pt(6 if name == "Heading 2" else 12)
        h.paragraph_format.keep_with_next = True
    lb = doc.styles["List Bullet"]
    lb.font.name = FONT; lb.font.size = Pt(12)


def continue_numbering(section):
    """New sections copy the previous sectPr; drop any 'start at' so page numbers run on."""
    for pg in section._sectPr.findall(qn("w:pgNumType")):
        if pg.get(qn("w:start")) is not None:
            del pg.attrib[qn("w:start")]


SMALL = {"and", "of", "the", "in", "on", "for", "a", "an", "to"}


def title_case(t):
    w = t.lower().split()
    return " ".join(x if (i and x in SMALL) else x[:1].upper() + x[1:] for i, x in enumerate(w))


def margins(section):
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.left_margin, section.right_margin = Inches(1.5), Inches(1.0)
    section.top_margin, section.bottom_margin = Inches(1.0), Inches(1.0)
    section.header_distance = section.footer_distance = Inches(0.45)


def set_header_footer(section, header_text, roman=False):
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False
    hp = section.header.paragraphs[0]
    hp.text = ""
    if header_text:
        r = hp.add_run(header_text); r.font.italic = True; r.font.size = Pt(10); r.font.name = FONT
    fp = section.footer.paragraphs[0]
    fp.text = ""
    if roman:
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run(); r.font.size = Pt(11); r.font.name = FONT
        add_field(r, "PAGE")
        return
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = fp.add_run("Page | "); r.font.size = Pt(11); r.font.name = "Calibri"
    r = fp.add_run(); r.font.size = Pt(11); r.font.name = "Calibri"
    add_field(r, "PAGE")
    fp2 = section.footer.add_paragraph()
    r = fp2.add_run(DEPT); r.font.size = Pt(11); r.font.name = "Calibri"


# ---------------------------------------------------------------- build
def build():
    blocks = load_blocks()
    order = renumber(blocks)
    doc = Document()
    style_fonts(doc)
    sec = doc.sections[0]
    margins(sec)

    # cover
    c = lambda t, size=12, bold=False, italic=False, after=4, before=0: para(
        doc, t, size=size, bold=bold, italic=italic, align=WD_ALIGN_PARAGRAPH.CENTER, after=after, before=before,
        spacing=1.15)
    c("NYAYALM: A SMALL LANGUAGE MODEL FOR INDIAN COURT JUDGMENTS, TRAINED FROM SCRATCH", 14, bold=True,
      after=14, before=24)
    c("A PROJECT REPORT", 12, after=10)
    c("Submitted by", 13, bold=True, italic=True, after=10)
    for roll, name in (("BL.AI.U4AID24017", "Chirayu Nilesh Chaudhari"), ("BL.AI.U4AID24042", "Manasvini Kandikonda"),
                       ("BL.AI.U4AID24029", "Janya Billa")):
        p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, after=6, spacing=1.15)
        r = p.add_run(f"{roll}      {name}"); r.font.size = Pt(13); r.font.name = FONT
    c("in partial fulfillment of the academic requirements for the V Semester course", 12, bold=True, italic=True,
      before=8, after=8)
    c(f"TEXT ANALYTICS ({COURSE_CODE})", 13, bold=True, after=10)
    c("BACHELOR OF TECHNOLOGY", 13, bold=True, italic=True, after=10)
    c("IN", 12, after=10)
    c("ARTIFICIAL INTELLIGENCE AND DATA SCIENCE", 12, after=10)
    p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
    p.add_run().add_picture("deliverables/_build/amrita_logo.png", width=Inches(1.7))
    c("AMRITA SCHOOL OF COMPUTING, BENGALURU", 12, after=8)
    c("AMRITA VISHWA VIDYAPEETHAM", 13, after=8)
    c("BENGALURU 560035", 12, after=8)
    c("DECEMBER 2026", 12)

    # front matter (roman numbers): abstract + table of contents
    front = doc.add_section(WD_SECTION.NEW_PAGE)
    margins(front); page_numbering(front, "lowerRoman", 1); set_header_footer(front, "", roman=True)

    batches, cur_batch, chapter_seen = {}, None, False
    fig_n, tab_n, chap = 0, 0, ""

    def batch_add(kind, text):
        if cur_batch is not None:
            batches.setdefault(cur_batch, []).append((kind, cite(text, order)))

    for b in blocks:
        kind = b[0]
        if kind == "batch":
            cur_batch = b[1]; continue
        if kind == "chapter":
            num, title = b[1], b[2]
            if not num:                      # ABSTRACT
                doc.add_paragraph(title, style="Heading 1")
                batch_add("h1", title)
                continue
            if not chapter_seen:
                # table of contents page, then the chapters with arabic numbers
                doc.add_page_break()
                p = para(doc, "TABLE OF CONTENTS", size=16, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=12)
                tp = doc.add_paragraph()
                add_field(tp.add_run(), 'TOC \\o "1-2" \\h \\z \\u')
                chapter_seen = True
                s = doc.add_section(WD_SECTION.NEW_PAGE); page_numbering(s, "decimal", 1)
            else:
                s = doc.add_section(WD_SECTION.NEW_PAGE)
                continue_numbering(s)
            margins(s)
            chap = num
            set_header_footer(s, f"Chapter {num}: {title_case(title)}")
            fig_n = tab_n = 0
            para(doc, f"CHAPTER - {num}", size=16, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=6, keep_next=True)
            doc.add_paragraph(title, style="Heading 1")
            batch_add("h1", f"CHAPTER {num}: {title}")
        elif kind == "section":
            doc.add_paragraph(b[1], style="Heading 2")
            batch_add("h2", b[1])
        elif kind == "para":
            para(doc, cite(b[1], order))
            batch_add("p", b[1])
        elif kind == "bullet":
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = 1.5; p.paragraph_format.space_after = Pt(4)
            r = p.add_run(cite(b[1], order)); r.font.name = FONT; r.font.size = Pt(12)
            batch_add("b", b[1])
        elif kind == "eq":
            p = para(doc, "", align=WD_ALIGN_PARAGRAPH.LEFT, after=6)
            ts = p.paragraph_format.tab_stops
            ts.add_tab_stop(Inches(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
            ts.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
            r = p.add_run("\t" + b[1]); r.font.italic = True; r.font.name = "Cambria Math"; r.font.size = Pt(12)
            r = p.add_run(f"\t({b[2]})"); r.font.name = FONT
        elif kind == "fig":
            fig_n += 1
            path, cap, w = b[1], b[2], b[3]
            p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, after=2, before=6, spacing=1.0, keep_next=True)
            p.add_run().add_picture(path, width=Inches(w or TEXT_W))
            p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, after=10, spacing=1.15)
            r = p.add_run(f"Figure {chap}.{fig_n}: "); r.bold = True; r.font.size = Pt(11); r.font.name = FONT
            r = p.add_run(cite(cap, order)); r.font.size = Pt(11); r.font.name = FONT
        elif kind == "table":
            tab_n += 1
            cap, widths, rows = b[1], b[2], b[3]
            p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, after=4, before=6, spacing=1.15, keep_next=True)
            r = p.add_run(f"Table {chap}.{tab_n}: "); r.bold = True; r.font.size = Pt(11); r.font.name = FONT
            r = p.add_run(cap); r.font.size = Pt(11); r.font.name = FONT
            t = doc.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            ws = widths or [TEXT_W / len(rows[0])] * len(rows[0])
            scale = min(1.0, TEXT_W / sum(ws))
            for ri, row in enumerate(rows):
                for ci, val in enumerate(row):
                    cell = t.cell(ri, ci)
                    cell.width = Inches(ws[ci] * scale)
                    cp = cell.paragraphs[0]
                    cp.paragraph_format.space_after = Pt(1); cp.paragraph_format.line_spacing = 1.0
                    rr = cp.add_run(cite(val, order)); rr.font.size = Pt(10.5); rr.font.name = FONT
                    if ri == 0:
                        rr.bold = True; set_cell_shading(cell, "D9E2F3")
            para(doc, "", after=4, spacing=1.0)

    # references
    s = doc.add_section(WD_SECTION.NEW_PAGE); continue_numbering(s); margins(s); set_header_footer(s, "References")
    doc.add_paragraph("REFERENCES", style="Heading 1")
    for k, n in sorted(order.items(), key=lambda kv: kv[1]):
        p = para(doc, "", align=WD_ALIGN_PARAGRAPH.LEFT, after=4, spacing=1.15)
        p.paragraph_format.left_indent = Inches(0.45); p.paragraph_format.first_line_indent = Inches(-0.45)
        r = p.add_run(f"[{n}]\t{REFS[k]}"); r.font.size = Pt(11); r.font.name = FONT
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))
    doc.save(OUT)
    print("wrote", OUT, "| references cited:", len(order))
    return batches


def write_batches(batches):
    os.makedirs(BATCH_DIR, exist_ok=True)
    total = 0
    for n, items in sorted(batches.items()):
        d = Document()
        st = d.styles["Normal"]; st.font.name = FONT; st.font.size = Pt(12)
        words = sum(len(t.split()) for k, t in items if k in ("p", "b"))
        total += words
        for k, t in items:
            if k == "h1":
                p = d.add_paragraph(); r = p.add_run(t); r.bold = True; r.font.size = Pt(14)
            elif k == "h2":
                p = d.add_paragraph(); r = p.add_run(t); r.bold = True
            elif k == "b":
                d.add_paragraph(t, style="List Bullet")
            else:
                d.add_paragraph(t)
        fn = f"{BATCH_DIR}/Report_Batch_{n}.docx"
        d.save(fn)
        txt = "\n\n".join(t for _, t in items)
        open(fn.replace(".docx", ".txt"), "w", encoding="utf-8").write(txt + "\n")
        print(f"batch {n}: {words} words -> {fn}")
    print("total prose words:", total)


if __name__ == "__main__":
    write_batches(build())
