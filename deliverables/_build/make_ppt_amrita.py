"""Build the NyayaLM presentation on the Amrita project template (maroon title slide, white content pages with
the maroon footer band, Georgia type). Writes deliverables/NyayaLM_Presentation_Amrita.pptx.
  python deliverables/_build/make_ppt_amrita.py      (run from the repository root)"""
import copy

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

TEMPLATE = "deliverables/_build/amrita_template.pptx"
FIG = "deliverables/figures"
OUT = "deliverables/NyayaLM_Presentation_Amrita.pptx"

FONT = "Georgia"
MAROON, ROSE, INK, MUTED = RGBColor(0xA4, 0x12, 0x3F), RGBColor(0xF7, 0xEC, 0xF0), RGBColor(0x26, 0x26, 0x26), RGBColor(0x59, 0x59, 0x59)
WHITE, BAND, ROW2 = RGBColor(255, 255, 255), RGBColor(0xB8, 0x11, 0x4F), RGBColor(0xFB, 0xF5, 0xF7)
GOLD = RGBColor(0xFF, 0xC0, 0x00)
L, R = 0.37, 12.82          # content edges (inches), matching the template's title placeholder
W = R - L

prs = Presentation(TEMPLATE)
TITLE_LAYOUT, CONTENT_LAYOUT = prs.slide_layouts[0], prs.slide_layouts[1]


# ---------------------------------------------------------------- primitives
def runs_of(s, size, bold, color, italic=False):
    return [(s, size, bold, color, italic)]


def tx(slide, s, x, y, w, h, size=14, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
       italic=False, spacing=1.1, after=0):
    """Text box. s is a string ('\n' = new paragraph) or a list of paragraphs, each a list of
    (text, size, bold, color, italic) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = [runs_of(line, size, bold, color, italic) for line in s.split("\n")] if isinstance(s, str) else s
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.line_spacing = align, spacing
        if after:
            p.space_after = Pt(after)
        for t, sz, b, c, it in para:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name, f.size, f.bold, f.italic = FONT, Pt(sz), b, it
            f.color.rgb = c
    return tb


def box(slide, x, y, w, h, fill=ROSE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None):
    r = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    r.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        r.adjustments[0] = 0.06
    r.fill.solid(); r.fill.fore_color.rgb = fill
    if line is None:
        r.line.fill.background()
    else:
        r.line.color.rgb = line; r.line.width = Pt(1)
    r.text_frame.text = ""
    return r


def card(slide, x, y, w, h, head, body, hsize=15, bsize=12.5, pad=0.2):
    box(slide, x, y, w, h)
    tx(slide, [[(head, hsize, True, MAROON, False)], [(body, bsize, False, INK, False)]],
       x + pad, y + pad, w - 2 * pad, h - 2 * pad, spacing=1.08, after=5)


def badge(slide, n, x, y, d=0.5):
    c = box(slide, x, y, d, d, fill=MAROON, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(n)
    r.font.name, r.font.size, r.font.bold = FONT, Pt(15), True
    r.font.color.rgb = WHITE


def item(slide, n, x, y, w, head, body, hsize=14, bsize=12):
    """Numbered maroon disc + heading + body."""
    badge(slide, n, x, y + 0.02, 0.42)
    tx(slide, [[(head, hsize, True, MAROON, False)], [(body, bsize, False, INK, False)]],
       x + 0.6, y, w - 0.6, 1.2, spacing=1.08, after=3)


def stat(slide, x, y, w, h, big, small, bsize=30):
    box(slide, x, y, w, h)
    tx(slide, [[(big, bsize, True, MAROON, False)], [(small, 12, False, INK, False)]],
       x + 0.2, y + 0.12, w - 0.4, h - 0.2, spacing=1.0, after=2, anchor=MSO_ANCHOR.MIDDLE)


def picture(slide, path, x, y, w, h, frame=False):
    """Fit an image inside a w x h box, centred, without cropping."""
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    pic = slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    if frame:
        pic.line.color.rgb = RGBColor(0xD9, 0xD9, 0xD9); pic.line.width = Pt(0.75)
    return pic


def table(slide, x, y, widths, rows, row_h, size=12, head_size=12.5, first_bold=True):
    """A native table: maroon header row, alternating white / pale rose body rows."""
    hs = [row_h[0]] + row_h[1:] if isinstance(row_h, list) else [row_h] * len(rows)
    shape = slide.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(sum(hs)))
    tbl = shape.table
    tbl.first_row = True
    # drop the built-in table style so our fills are the only ones
    tblPr = tbl._tbl.tblPr
    for child in list(tblPr):
        if child.tag == qn("a:tableStyleId"):
            tblPr.remove(child)
    for c, wd in enumerate(widths):
        tbl.columns[c].width = Inches(wd)
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(hs[r])
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = MAROON if r == 0 else (WHITE if r % 2 else ROW2)
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = ""
            run = p.add_run(); run.text = val
            f = run.font
            f.name = FONT
            f.size = Pt(head_size if r == 0 else size)
            f.bold = r == 0 or (c == 0 and first_bold)
            f.color.rgb = WHITE if r == 0 else (MAROON if c == 0 and first_bold else INK)
    return shape


def add_slide_number(slide):
    """python-pptx does not copy the layout's slide-number placeholder onto new slides; clone it."""
    for ph in slide.slide_layout.placeholders:
        if ph.placeholder_format.type is not None and "SLIDE_NUMBER" in str(ph.placeholder_format.type):
            el = copy.deepcopy(ph._element)
            slide.shapes._spTree.append(el)
            return


def new_slide(title, notes=""):
    s = prs.slides.add_slide(CONTENT_LAYOUT)
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx == 1:        # the empty content placeholder: we lay out our own
            ph._element.getparent().remove(ph._element)
    s.shapes.title.text = title
    add_slide_number(s)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


# ---------------------------------------------------------------- 1. Title (the template's own slide)
title_slide = prs.slides[0]
# drop the template's sample slides 2-9; keep only the title slide
sldIdLst = prs.slides._sldIdLst
for sldId in list(sldIdLst)[1:]:
    prs.part.drop_rel(sldId.rId)
    sldIdLst.remove(sldId)

for sh in title_slide.shapes:
    if sh.has_text_frame and sh.text_frame.text.strip() == "Project Title":
        tf = sh.text_frame
        p = tf.paragraphs[0]
        for extra in tf.paragraphs[1:]:
            extra._p.getparent().remove(extra._p)
        p.runs[0].text = "NyayaLM: A Legal Language Model from Scratch"
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
        sh.top = Inches(0.6)
        sh.height = Inches(1.9)
    elif sh.has_text_frame and sh.text_frame.text.strip() == "Team members":
        tf = sh.text_frame
        p0 = tf.paragraphs[0]
        base = p0.runs[0]
        base.text = "Team 2"
        lines = ["Chirayu Nilesh Chaudhari", "Manasvini Kandikonda", "Janya Billa", "Guide: Dr. Priyanka Vivek"]
        for line in lines:
            np_ = copy.deepcopy(p0._p)
            tf._txBody.append(np_)
            np_.findall(qn("a:r"))[0].find(qn("a:t")).text = line
        for i, p in enumerate(tf.paragraphs):
            for r in p.runs:
                r.font.size = Pt(24 if i == 0 else 17)
sub = tx(title_slide, "A 110M-parameter language model for Indian court judgments, built and trained by us on one "
                      "consumer GPU. Text Analytics · Amrita School of Computing, Bengaluru",
         1.6, 2.85, 10.1, 0.9, size=17, color=WHITE, align=PP_ALIGN.CENTER, italic=True)
title_slide.notes_slide.notes_text_frame.text = (
    "Presenter: Manasvini (opening). One line on what NyayaLM is, introduce the team and the guide, then go straight "
    "on to the motivation.")

# ---------------------------------------------------------------- 2. Introduction
s = new_slide("Introduction: Why Indian Judgments?",
              "Presenter: Manasvini. Judgments are the primary record of Indian law, but they are long, English-only "
              "and written in legal style. Litigants depend on lawyers to explain them, and readers face an enormous "
              "volume. Language models can help, but most are trained on general web text and are not built for "
              "this register. That is the gap NyayaLM starts from.")
tx(s, "Court judgments are the main record of Indian law. They are hard to read, there are millions of them, and "
      "almost all general-purpose language models were trained on very different text.", L, 1.35, 5.3, 2.2, size=17,
   spacing=1.2)
stat(s, L, 3.95, 5.3, 1.25, "~5,900 words", "average length of a Supreme Court judgment in our corpus")
stat(s, L, 5.4, 5.3, 1.25, "~18 million", "High Court judgments in one openly licensed collection")
for i, (h, b) in enumerate([("Long and dense", "Facts, arguments, precedents and the ruling are interleaved in one "
                                                "block of text, often with only paragraph numbers for structure."),
                            ("Written in legal English", "Section numbers, Latin phrases, case citations and party "
                                                         "roles (appellant, respondent) carry the meaning. Readers "
                                                         "without legal training struggle with them."),
                            ("Huge and growing volume", "Crores of cases are pending in Indian courts, far more "
                                                        "judgments than anyone can read.")]):
    card(s, 6.1, 1.35 + i * 1.8, R - 6.1, 1.6, h, b)

# ---------------------------------------------------------------- 3. Problem statement
s = new_slide("Problem Statement and Objectives",
              "Presenter: Manasvini. Four objectives. Stress that 'from scratch' is a constraint we kept everywhere, "
              "including evaluation (no BERTScore, no external models), and that every claim is measured on public "
              "human-labelled test sets.")
box(s, L, 1.3, W, 1.25, fill=MAROON)
tx(s, "Can a small team build a useful legal language model without borrowing anyone's weights, and how close can it "
      "get to models built on much larger pretrained encoders?", L + 0.35, 1.3, W - 0.7, 1.25, size=17, color=WHITE,
   italic=True, anchor=MSO_ANCHOR.MIDDLE)
objs = [("Build it from scratch", "Data pipeline, tokenizer, model, training loop and evaluation, written by us, with "
                                  "no pretrained weights or external AI APIs."),
        ("Learn Indian legal text", "Pretrain a ~110M decoder on Supreme Court and High Court judgments mixed with "
                                    "educational web text, on one 12 GB GPU."),
        ("Measure honestly", "Fine-tune on four IL-TUR tasks and compare with non-neural baselines we build first and "
                             "with the best published models."),
        ("Make it usable", "Ship a demo that reads a judgment and shows roles, entities, IPC sections and a draft "
                           "headnote, with each model's measured accuracy.")]
cw = (W - 3 * 0.25) / 4
for i, (h, b) in enumerate(objs):
    x = L + i * (cw + 0.25)
    box(s, x, 2.9, cw, 3.75)
    badge(s, i + 1, x + 0.22, 3.12)
    tx(s, [[(h, 15, True, MAROON, False)], [(b, 12.5, False, INK, False)]], x + 0.22, 3.8, cw - 0.44, 2.7,
       spacing=1.1, after=6)

# ---------------------------------------------------------------- 4. Literature
s = new_slide("Summary of Literature",
              "Presenter: Manasvini. Two strands of work. General language models gave us the design: the Transformer "
              "and GPT-style decoders, the LLaMA block (RMSNorm, SwiGLU, RoPE), compute-optimal scaling and evidence "
              "that small models on clean data do well. Legal NLP gave us the targets: Indian legal models are "
              "encoders adapted from pretrained BERT checkpoints, and IL-TUR gives human-labelled tasks with "
              "published best scores to compare against.")
rows = [["Work", "Key idea", "How it shapes NyayaLM"],
        ["Vaswani et al. 2017; Radford et al. 2019 [1], [2]",
         "Transformer; GPT-2 learns many tasks from next-token prediction", "Decoder-only causal language model"],
        ["Touvron et al. 2023; Su et al. 2024 [3], [4]", "LLaMA block: RMSNorm, SwiGLU, rotary positions (RoPE)",
         "Same block at 110M; RoPE lets us extend to 2,048 tokens"],
        ["Hoffmann et al. 2022 [5]", "Chinchilla: about 20 tokens per parameter is compute-optimal",
         "2.4B tokens for 110M parameters"],
        ["Eldan & Li 2023; Gunasekar et al. 2023 [6], [7]", "Small models trained on clean, focused data do well",
         "Filtered legal text + FineWeb-Edu"],
        ["Chalkidis et al. 2020; Paul et al. 2023 [8], [9]",
         "LEGAL-BERT and InLegalBERT: BERT re-trained on legal text", "Gap: start from pretrained encoders, no generation"],
        ["Joshi et al. 2024 [10]", "IL-TUR: benchmark of Indian legal tasks with a leaderboard",
         "Our four tasks and the published best scores"],
        ["Malik 2022; Paul 2022; Shukla 2022 [11]–[13]", "Task models for rhetorical roles, statutes and summaries",
         "Comparison targets; all use large pretrained models"]]
table(s, L, 1.25, [3.95, 4.5, 4.0], rows, [0.45] + [0.69] * 7, size=12)

# ---------------------------------------------------------------- 5. Research gap
s = new_slide("Research Gap",
              "Presenter: Manasvini. Four gaps that shape our design: no from-scratch generative model for Indian law, "
              "no evidence on what one consumer GPU can do, evaluations that skip simple baselines and leakage "
              "checks, and no open end-to-end tool that measures itself.")
tx(s, "What the survey leaves open, and what NyayaLM is designed to answer.", L, 1.2, W, 0.45, size=16, color=MUTED,
   italic=True)
gaps = [("No from-scratch Indian legal LM", "Indian legal models start from pretrained BERT. Nobody has shown what a "
                                            "model that learns only from our own data can do."),
        ("Compute assumptions", "Domain pretraining is usually done on clusters. It is unclear what one 12 GB consumer "
                                "GPU can reach in a day."),
        ("Weak evaluation hygiene", "Published scores rarely come with simple baselines, test-set decontamination or "
                                    "leakage checks."),
        ("No usable, honest tool", "Models stay in papers. There is no open analyser that shows its own measured "
                                   "accuracy next to each output.")]
gw = (W - 0.3) / 2
for i, (h, b) in enumerate(gaps):
    x, y = L + (i % 2) * (gw + 0.3), 1.9 + (i // 2) * 2.4
    box(s, x, y, gw, 2.15)
    badge(s, i + 1, x + 0.25, y + 0.25)
    tx(s, [[(h, 16, True, MAROON, False)], [(b, 13, False, INK, False)]], x + 0.95, y + 0.25, gw - 1.2, 1.75,
       spacing=1.1, after=6)

# ---------------------------------------------------------------- 6. Novelty
s = new_slide("Novelty and Contributions",
              "Presenter: Manasvini. What is new. Everything is our own code and our own weights; the tokenizer is "
              "tuned for legal numbering; the whole thing ran on one GPU in about 14 hours of training; and the "
              "evaluation is deliberately strict (baselines first, decontamination, dev-only model selection), which "
              "is how we found a label leak in one benchmark task.")
tx(s, "Five things this project contributes beyond the existing work.", L, 1.2, W, 0.45, size=16, color=MUTED,
   italic=True)
nov = [("Fully from scratch", "Data, tokenizer, model, training and evaluation code are ours; no borrowed weights."),
       ("Legal-aware tokenizer", "Grouped digits keep “ 302” as one token: 1.375 tokens per word on legal text."),
       ("One consumer GPU", "110M model, 2.4B tokens in about 13 hours, then 2,048-token context in 81 minutes."),
       ("Strict, honest evaluation", "Baselines first, decontamination, dev-only model choice; found a label leak "
                                     "in LSI."),
       ("Self-measuring demo", "Each output in the analyser shows its model's measured test score.")]
nw = (W - 4 * 0.2) / 5
for i, (h, b) in enumerate(nov):
    x = L + i * (nw + 0.2)
    box(s, x, 1.85, nw, 3.45)
    badge(s, i + 1, x + 0.2, 2.07)
    tx(s, [[(h, 15, True, MAROON, False)], [(b, 12.5, False, INK, False)]], x + 0.2, 2.75, nw - 0.4, 2.45,
       spacing=1.1, after=6)
box(s, L, 5.55, W, 1.1, fill=MAROON)
tx(s, "Together: a 109.5M legal language model built end to end by three students on one GPU, and evaluated against "
      "baselines with leak checks.", L + 0.35, 5.55, W - 0.7, 1.1, size=16, color=WHITE, italic=True,
   anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 7. Proposed methodology: architecture
s = new_slide("Proposed Methodology: System Architecture",
              "Presenter: Manasvini. Walk left to right: data, tokenizer, pretraining, context extension, then four "
              "fine-tuned task models that feed the demo. Every stage had a gate (a check that had to pass) before "
              "the next one started. Handover: Chirayu will now take you through how we built it.")
picture(s, f"{FIG}/fig_pipeline.png", L, 1.3, 8.7, 5.2)
mods = [("Data", "Court PDFs and web text, cleaned, deduplicated, decontaminated."),
        ("Tokenizer", "Our own 32k byte-level BPE with grouped digits."),
        ("Pretraining", "109.5M decoder, 2.4B tokens at 1,024 context."),
        ("Context extension", "381 legal-only steps take it to 2,048 tokens."),
        ("Fine-tuning", "Four task heads on IL-TUR; best dev run kept."),
        ("Demo", "Gradio analyser showing each model's test score.")]
for i, (h, b) in enumerate(mods):
    y = 1.25 + i * 0.9
    badge(s, i + 1, 9.3, y + 0.03, 0.38)
    tx(s, [[(h + ": ", 13, True, MAROON, False), (b, 12, False, INK, False)]], 9.82, y, R - 9.82, 0.85, spacing=1.05)

# ---------------------------------------------------------------- 8. Tasks and evaluation
s = new_slide("Methodology: Tasks and Evaluation",
              "Presenter: Chirayu. Before training anything we fixed how we would measure it. Four IL-TUR tasks: "
              "sentence roles, legal entities, IPC sections from case facts, and headnotes from IN-Abs. Each has a "
              "public, human-labelled test set and a published best score. Three rules: build a simple non-neural "
              "baseline for every task first; remove any training document that overlaps a test set; and choose "
              "models on dev data only, never on test.")
table(s, L, 1.25, [2.55, 3.9, 3.8, 2.2],
      [["Task", "Output", "Data (train / dev / test)", "Metric"],
       ["Roles (RR)", "One of 13 roles per sentence", "80 / 10 / 10 judgments", "macro-F1"],
       ["Entities (L-NER)", "Spans of 12 entity types", "105 judgments, 3-fold CV", "strict macro-F1"],
       ["Sections (LSI)", "IPC sections (of 100) from facts", "42,750 / 10,181 / 13,019 cases", "macro-F1"],
       ["Headnotes", "Judgment headnote (IN-Abs)", "7,030 train / 100 test", "ROUGE-1/2/L"]],
      [0.45] + [0.5] * 4, size=12.5)
rw = (W - 2 * 0.25) / 3
for i, (h, b) in enumerate([("Baselines first", "TF-IDF + logistic regression, a word-feature BIO tagger, lead-k and "
                                                 "TextRank, built before any neural model."),
                            ("Clean test sets", "Training documents sharing over 5% of their 13-word shingles with "
                                                "any test text are removed."),
                            ("Dev-only choices", "Epochs, thresholds and settings are picked on dev data; test scores "
                                                 "are never used to choose.")]):
    x = L + i * (rw + 0.25)
    box(s, x, 4.1, rw, 2.55)
    badge(s, i + 1, x + 0.22, 4.32)
    tx(s, [[(h, 15, True, MAROON, False)], [(b, 13, False, INK, False)]], x + 0.85, 4.32, rw - 1.07, 2.2,
       spacing=1.1, after=6)

# ---------------------------------------------------------------- 9. Data description
s = new_slide("Data Description",
              "Presenter: Chirayu. Three pretraining sources and two evaluation sources. Supreme Court judgments "
              "(all years since 1950) and a random sample of High Court judgments from 25 courts, both PDFs from the "
              "AWS Open Data Registry under CC-BY-4.0. FineWeb-Edu gives general educational English. After cleaning, "
              "deduplication and decontamination we keep about 35 thousand Supreme Court and 102 thousand High Court "
              "judgments: 1.68 billion training tokens in total, about a quarter of them legal. IL-TUR and IN-Abs are "
              "the labelled task data; their 23,675 dev and test documents were downloaded first so that we could "
              "remove any overlap from the pretraining data.")
for i, (big, small) in enumerate([("1.68B", "training tokens after cleaning"),
                                  ("136,765", "court judgments kept for training"),
                                  ("25", "High Courts sampled, plus the Supreme Court"),
                                  ("23,675", "evaluation documents kept out of training")]):
    stat(s, L + i * ((W - 0.6) / 4 + 0.2), 1.2, (W - 0.6) / 4, 1.2, big, small, bsize=26)
table(s, L, 2.65, [2.35, 3.65, 2.75, 1.15, 1.15, 1.4],
      [["Dataset", "Source and licence", "Documents", "Words", "Tokens", "Used for"],
       ["Supreme Court", "AWS Open Data Registry, CC-BY-4.0; PDFs, 1950 onwards", "43,502 → 35,026 (+1,000 val)",
        "207.0M", "273.2M", "Pretraining"],
       ["High Courts", "AWS Open Data Registry, CC-BY-4.0; random sample of 17.8M", "116,607 → 101,739 (+1,000 val)",
        "101.8M", "157.1M", "Pretraining"],
       ["FineWeb-Edu", "Hugging Face sample-10BT, ODC-By; educational web text", "1,185,550 (+2,000 val)",
        "914.7M", "1,254.4M", "Pretraining"],
       ["IL-TUR", "Benchmark, CC-BY-NC-SA-4.0; roles, entities, IPC sections", "Task splits on slide 8", "–", "–",
        "Fine-tuning, test"],
       ["IN-Abs", "Supreme Court judgments with official headnotes", "7,030 train / 100 test", "–", "–",
        "Fine-tuning, test"]],
      [0.45] + [0.63] * 5, size=12)
tx(s, "Documents: downloaded → kept for training. Words and tokens are training-set counts; validation documents were "
      "held out before tokenisation.", L, 6.42, W, 0.35, size=11, color=MUTED, italic=True)

# ---------------------------------------------------------------- 10. Data pipeline
s = new_slide("Methodology: Data Pipeline",
              "Presenter: Chirayu. PDFs are extracted with PyMuPDF, cleaned, filtered for OCR noise, deduplicated "
              "exactly and with MinHash, and decontaminated against every IL-TUR test document. 1,000 documents per "
              "legal source are held out for validation before tokenisation.")
tx(s, "1.68B training tokens: 273M Supreme Court, 157M High Court, 1.25B FineWeb-Edu web text.", L, 1.2, W, 0.45,
   size=16, color=MUTED, italic=True)
picture(s, f"{FIG}/fig_data_funnel.png", L, 1.75, W, 2.75)
for i, (h, b) in enumerate([("Extraction and cleaning", "PyMuPDF, header and footer removal, OCR-noise score, "
                                                        "at least 300 words."),
                            ("Deduplication", "SHA-1 exact match + MinHash LSH (128 permutations, 5-word shingles, "
                                              "threshold 0.8)."),
                            ("Decontamination", "Drop a document if over 5% of its 13-word shingles appear in "
                                                "IL-TUR or IN-Abs evaluation text.")]):
    card(s, L + i * (rw + 0.25), 4.7, rw, 1.95, h, b, bsize=12.5)

# ---------------------------------------------------------------- 11. Tokenizer
s = new_slide("Methodology: Tokenizer",
              "Presenter: Chirayu. We trained our own byte-level BPE on 2 GB of text, half legal and half web. Two "
              "variants were compared; keeping numbers as chunks of up to three digits with their leading space made "
              "legal text 6% shorter (1.375 vs 1.466 tokens per word), so section numbers like 302 are a single "
              "token. Eight special tokens mark documents and tasks.")
tx(s, "Byte-level BPE with a 32,000-token vocabulary, trained by us on 2 GB of our own corpus (half legal, half web). "
      "It never produces unknown tokens.", L, 1.3, 5.6, 1.6, size=16, spacing=1.2)
table(s, L, 3.2, [2.9, 1.35, 1.35], [["Variant", "Legal tok/word", "Web tok/word"],
                                     ["Single digits", "1.466", "1.460"],
                                     ["Grouped digits (chosen)", "1.375", "1.406"]], [0.6, 0.55, 0.55], size=13,
      head_size=12)
stat(s, L, 5.15, 5.6, 1.5, "6% shorter", "legal text with grouped digits, so the same window holds more of a judgment")
for i, (h, b) in enumerate([("Why grouped digits", "“ Section 302” becomes two tokens instead of five."),
                            ("Special tokens", "<|endoftext|>, <|pad|>, <|sep|>, four task tokens and <|summary|> "
                                               "(ids 0–7) for pretraining and fine-tuning."),
                            ("Checks (Gate 2)", "Zero round-trip failures on 1,000 documents; common legal words "
                                                "(Section, appellant, respondent, IPC) are single tokens.")]):
    item(s, i + 1, 6.6, 1.35 + i * 1.75, R - 6.6, h, b, hsize=15, bsize=13)

# ---------------------------------------------------------------- 12. Model
s = new_slide("Model Architecture",
              "Presenter: Chirayu. A LLaMA-style decoder at GPT-2-small scale: 12 layers, width 768, 12 heads. "
              "RMSNorm before each sub-layer, rotary positions, SwiGLU feed-forward, and the output layer shares "
              "weights with the embedding. 109.5M parameters.")
tx(s, "A decoder-only Transformer written in PyTorch.", L, 1.3, 7.2, 0.5, size=16, color=MUTED, italic=True)
stat(s, L, 1.95, 3.45, 1.3, "109.5M", "parameters, about GPT-2 small")
stat(s, L + 3.65, 1.95, 3.45, 1.3, "12 × 768", "layers × width, 12 heads of 64")
card(s, L, 3.5, 7.1, 1.45, "Shape", "12 layers · width 768 · 12 heads of 64 · SwiGLU 2,048 · vocabulary 32,000")
card(s, L, 5.15, 7.1, 1.5, "Design choices", "Pre-RMSNorm, rotary positions (RoPE), tied input and output "
                                             "embeddings, no biases, bf16 training")
picture(s, f"{FIG}/fig_model.png", 8.0, 1.15, R - 8.0, 5.55, frame=True)

# ---------------------------------------------------------------- 13. Pretraining
s = new_slide("Methodology: Pretraining",
              "Presenter: Chirayu. The mixture is 52% web and 48% legal, so legal text is seen about 2.7 times. AdamW "
              "with a cosine schedule, half a million tokens per step, bf16. Before the real run we did a 42M dry run, "
              "an overfit test and a crash-and-resume test. Then context extension: 381 more steps on legal text at "
              "2,048 tokens.")
tx(s, "Next-token prediction on 2.4B tokens, then context extension to 2,048 tokens.", L, 1.2, W, 0.45, size=16,
   color=MUTED, italic=True)
table(s, L, 1.85, [2.3, 3.6], [["Setting", "Value"], ["Mixture", "52% web · 30% SC · 17% HC"],
                               ["Steps × batch", "4,578 × 524,288 tokens"],
                               ["Optimiser", "AdamW, lr 6e-4 → 6e-5 cosine"],
                               ["Precision", "bf16, grad clip 1.0"],
                               ["Hardware", "One RTX 5070, 12 GB"]], [0.5] + [0.62] * 5, size=13, head_size=13)
for i, (h, b) in enumerate([("Safety checks first", "42M dry run (52 min), overfit test (loss 10.46 → 0.0007), "
                                                    "exact resume after a forced crash."),
                            ("The run", "13 hours at 46.8k tokens/s and 8.8 GB VRAM. Checkpoints every 250 steps; "
                                        "pause and resume at any time."),
                            ("Context extension", "381 steps (200M tokens) of legal text only at 2,048 tokens, "
                                                  "constant lr 6e-5, 81 minutes.")]):
    card(s, 6.75, 1.85 + i * 1.63, R - 6.75, 1.45, h, b, bsize=13)

# ---------------------------------------------------------------- 14. Results: pretraining
s = new_slide("Results and Analysis: Pretraining",
              "Presenter: Chirayu. Validation loss fell at every evaluation with no spikes: 2.32 on held-out legal "
              "text and 3.37 on web text at the end of pretraining (2.24 legal after context extension). The knowledge "
              "probe gets 27 of 30 legal fill-in-the-blank questions right. After extension, the model is better on "
              "the second half of a 2,048-token window than the first, so it really uses the longer context. Then "
              "hand over to Janya for fine-tuning and the task results.")
picture(s, f"{FIG}/fig_training_curves.png", L, 1.2, 6.6, 3.6, frame=True)
picture(s, f"{FIG}/fig_context.png", 7.2, 1.2, R - 7.2, 3.6, frame=True)
for i, (big, small) in enumerate([("2.32", "legal loss after pretraining: perplexity 10.2, 0.76 bits per byte"),
                                  ("27 / 30", "legal fill-in-the-blank questions answered (chance 25%)"),
                                  ("2.19", "loss on tokens 1,024–2,047 after extension, vs 3.63 before")]):
    stat(s, L + i * (rw + 0.25), 5.05, rw, 1.6, big, small, bsize=28)

# ---------------------------------------------------------------- 15. Fine-tuning
s = new_slide("Methodology: Fine-Tuning on IL-TUR",
              "Presenter: Janya. Each task adds a small head and a task token to the pretrained model. Baselines came "
              "first: TF-IDF with logistic regression, word-feature taggers and TextRank. Fine-tuning uses AdamW at "
              "5e-5 with early stopping, and each task keeps the run with the best dev score, never the best test "
              "score.")
tx(s, "Four IL-TUR tasks, each with a task token, a small head and early stopping on dev.", L, 1.2, W, 0.45, size=16,
   color=MUTED, italic=True)
picture(s, f"{FIG}/fig_task_inputs.png", L, 1.8, 9.1, 4.8)
for i, (h, b) in enumerate([("Baselines first", "TF-IDF + logistic regression, word-feature BIO tagger, TextRank."),
                            ("Training", "AdamW 5e-5 (head ×10), 5% warm-up, early stopping, seed 1337."),
                            ("Model choice", "Best dev score only; test sets are never used to choose.")]):
    card(s, 9.75, 1.8 + i * 1.65, R - 9.75, 1.5, h, b, hsize=14, bsize=12)

# ---------------------------------------------------------------- 16. Results: tasks
s = new_slide("Results and Analysis: Downstream Tasks",
              "Presenter: Janya. Entities are the strongest: 45.3 strict F1, 19 points above the baseline and 3.3 "
              "below InLegalBERT+CRF. Roles beat the baseline but trail the best model. On IPC sections we beat the "
              "published number but not our own baseline, because section numbers leak into the facts. Headnotes "
              "are fluent but slightly below TextRank on ROUGE, which rewards copying.")
picture(s, f"{FIG}/fig_task_results.png", L, 1.2, 7.6, 4.95, frame=True)
tx(s, "All IL-TUR test sets; the best published models start from much larger pretrained encoders.", L, 6.3, 7.6,
   0.4, size=11, color=MUTED, italic=True)
for i, (h, b) in enumerate([("Entities: 45.3", "+18.8 over the baseline, 3.3 below a model built on InLegalBERT."),
                            ("Roles: 43.2", "Beats the baseline (40.1); overfits after two epochs."),
                            ("IPC sections: 39.0", "7% of gold labels leak into the facts, which helps the keyword "
                                                   "baseline (40.5)."),
                            ("Headnotes: 0.260", "Fluent drafts; ROUGE favours extractive TextRank (0.281).")]):
    card(s, 8.3, 1.2 + i * 1.38, R - 8.3, 1.25, h, b, hsize=14, bsize=12, pad=0.16)

# ---------------------------------------------------------------- 17. Demo
s = new_slide("Demo: Analyse a Judgment",
              "Presenter: Janya. Live demo or these screenshots. Paste or upload a judgment, press Analyse: each "
              "sentence is coloured by role, entities are highlighted, IPC sections are ranked with the tuned "
              "threshold, and a headnote is drafted. Each tab shows its model's measured test score.")
pw = (W - 0.3) / 2
picture(s, f"{FIG}/crop_entities.png", L, 1.25, pw, 3.3, frame=True)
picture(s, f"{FIG}/crop_sections.png", L + pw + 0.3, 1.25, pw, 3.3, frame=True)
box(s, L, 4.85, W, 1.8)
tx(s, [[("A Gradio app: ", 15, True, MAROON, False),
        ("paste text or upload a PDF. NyayaLM labels each sentence's role, highlights 12 entity types, ranks likely "
         "IPC sections and drafts a headnote. Each output shows its model's measured test score.", 15, False, INK,
         False)]], L + 0.3, 4.85, W - 0.6, 1.8, spacing=1.2, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 18. Conclusion
s = new_slide("Conclusion",
              "Presenter: Janya. Summarise: it can be done from scratch on one GPU; the classification tasks are "
              "measurably useful, especially entities; the generated text is fluent but not trustworthy; and strict "
              "evaluation matters, as the LSI leak shows.")
box(s, L, 1.3, 4.6, 5.35, fill=MAROON)
tx(s, "A small team can build a working legal language model from nothing on one consumer GPU, and measure it "
      "honestly.", L + 0.35, 1.3, 3.9, 5.35, size=20, color=WHITE, italic=True, anchor=MSO_ANCHOR.MIDDLE,
   spacing=1.25)
for i, (h, b) in enumerate([("It works from scratch", "109.5M model, own tokenizer, 2.4B tokens, legal loss 2.32, "
                                                      "2,048-token context, all on one GPU."),
                            ("Useful for structure", "Entities 45.3 F1, close to InLegalBERT+CRF (48.6); roles and "
                                                     "sections beat or match simple baselines."),
                            ("Generation needs care", "Headnotes are fluent but can misstate facts; we label them as "
                                                      "drafts.")]):
    card(s, 5.3, 1.3 + i * 1.85, R - 5.3, 1.65, h, b, hsize=16, bsize=13.5)

# ---------------------------------------------------------------- 19. Future scope
s = new_slide("Future Scope",
              "Presenter: Janya. Next steps, in order of value: document-level context for roles, a CRF for entities, "
              "faithfulness checks for headnotes, more legal data and Indian languages, and instruction tuning so "
              "people can ask questions about a judgment.")
picture(s, f"{FIG}/crop_roles.png", L, 1.2, 5.1, 5.45, frame=True)
for i, (h, b) in enumerate([("Better task heads", "Whole-document context for roles; a CRF layer for entities."),
                            ("Faithful headnotes", "Human faithfulness ratings; copy-aware decoding; fact checks "
                                                   "against the judgment."),
                            ("More data and languages", "More High Court years; Hindi and regional-language "
                                                        "judgments."),
                            ("Ask about a judgment", "Instruction tuning for fixed, checkable questions answered by "
                                                     "the task models.")]):
    item(s, i + 1, 6.0, 1.3 + i * 1.35, R - 6.0, h, b, hsize=15, bsize=13)

# ---------------------------------------------------------------- 20. References
s = new_slide("References", "Reference list for the survey slides. Full references are in the report and paper.")
refs = ["[1] A. Vaswani et al., “Attention is all you need,” NeurIPS, 2017.",
        "[2] A. Radford et al., “Language models are unsupervised multitask learners,” OpenAI, 2019.",
        "[3] H. Touvron et al., “LLaMA: Open and efficient foundation language models,” arXiv:2302.13971, 2023.",
        "[4] J. Su et al., “RoFormer: Enhanced transformer with rotary position embedding,” Neurocomputing, 2024.",
        "[5] J. Hoffmann et al., “Training compute-optimal large language models,” NeurIPS, 2022.",
        "[6] R. Eldan and Y. Li, “TinyStories,” arXiv:2305.07759, 2023.",
        "[7] S. Gunasekar et al., “Textbooks are all you need,” arXiv:2306.11644, 2023.",
        "[8] I. Chalkidis et al., “LEGAL-BERT: The muppets straight out of law school,” Findings of EMNLP, 2020.",
        "[9] S. Paul et al., “Pre-trained language models for the legal domain: A case study on Indian law,” ICAIL, 2023.",
        "[10] A. Joshi et al., “IL-TUR: Benchmark for Indian legal text understanding and reasoning,” ACL, 2024.",
        "[11] V. Malik et al., “Semantic segmentation of legal documents via rhetorical roles,” NLLP Workshop, 2022.",
        "[12] S. Paul et al., “LeSICiN: A heterogeneous graph-based approach for automatic legal statute identification "
        "from Indian legal documents,” AAAI, 2022.",
        "[13] A. Shukla et al., “Legal case document summarization: Extractive and abstractive methods and their "
        "evaluation,” AACL-IJCNLP, 2022."]
tx(s, "\n".join(refs), L, 1.2, W, 5.5, size=12.5, spacing=1.1, after=4)

# ---------------------------------------------------------------- 21. Thank you (in the title slide's style)
s = prs.slides.add_slide(TITLE_LAYOUT)
for ph in list(s.placeholders):
    if ph.placeholder_format.idx in (0, 1, 10, 11):
        ph._element.getparent().remove(ph._element)
bg = box(s, 0, 0, 13.333, 7.5, fill=BAND, shape=MSO_SHAPE.RECTANGLE)
s.shapes._spTree.remove(bg._element); s.shapes._spTree.insert(2, bg._element)   # behind everything
tx(s, "Thank You", 1.0, 1.4, 11.33, 1.3, size=54, color=WHITE, align=PP_ALIGN.CENTER)
tx(s, "Questions are welcome. The code, results and trained weights are in our project repository.", 1.6, 2.85, 10.1,
   0.6, size=18, color=WHITE, align=PP_ALIGN.CENTER, italic=True)
for sh in title_slide.shapes:                          # reuse the title slide's logo and gold divider
    if sh.shape_type == 13 or (sh.shape_type == 9):
        s.shapes._spTree.append(copy.deepcopy(sh._element))
        if sh.shape_type == 13:
            rid = sh._element.blipFill.find(qn("a:blip")).get(qn("r:embed"))
            img_part = title_slide.part.related_part(rid)
            new_rid = s.part.relate_to(img_part, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
            s.shapes[-1]._element.blipFill.find(qn("a:blip")).set(qn("r:embed"), new_rid)
tx(s, "Team 2 · Text Analytics\nGuide: Dr. Priyanka Vivek\ngithub.com/Champion2049/NyayaLM", 7.1, 5.0, 5.6, 1.5,
   size=17, color=WHITE, spacing=1.2)
s.notes_slide.notes_text_frame.text = "All three: invite questions. The live demo can be shown here if not already done."

prs.save(OUT)
print("wrote", OUT, "slides:", len(prs.slides))
