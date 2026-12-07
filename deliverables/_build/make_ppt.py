"""Build the NyayaLM presentation in the style of the given theme (white pages, condensed caps titles,
cream cards with black borders, pixel-art icons). Writes deliverables/NyayaLM_Presentation.pptx.
  python deliverables/_build/make_ppt.py      (run from the repository root)"""
import os
import sys

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ICONS = sys.argv[1] if len(sys.argv) > 1 else "deliverables/_build/icons"
FIG, IMG = "deliverables/figures", "docs/img"
OUT = "deliverables/NyayaLM_Presentation.pptx"

TITLE_FONT, BODY_FONT, SEMI_FONT = "Impact", "Segoe UI", "Segoe UI Semibold"
BLACK, INK2, CREAM, WHITE = RGBColor(0, 0, 0), RGBColor(0x3a, 0x3a, 0x38), RGBColor(0xF7, 0xF7, 0xF0), RGBColor(255, 255, 255)
HEADER = "NyayaLM · Team 2"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
page_no = [0]


# ---------------------------------------------------------------- primitives
def text(slide, s, x, y, w, h, size=12, font=BODY_FONT, bold=False, color=INK2, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.15):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, line in enumerate(s.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run()
        r.text = line
        r.font.size, r.font.name, r.font.bold = Pt(size), font, bold
        r.font.color.rgb = color
    return tb


def title(slide, s, x, y, w, h=1.9, size=50, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    return text(slide, s.upper(), x, y, w, h, size=size, font=TITLE_FONT, color=BLACK, align=align,
                anchor=anchor, spacing=0.92)


def rect(slide, x, y, w, h, fill=CREAM, line=BLACK, lw=1.75):
    r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    r.shadow.inherit = False
    if fill is None:
        r.fill.background()
    else:
        r.fill.solid(); r.fill.fore_color.rgb = fill
    r.line.color.rgb = line; r.line.width = Pt(lw)
    return r


def card(slide, x, y, w, h, head, body, hsize=13, bsize=10.5, align=PP_ALIGN.CENTER):
    rect(slide, x, y, w, h)
    text(slide, head, x + 0.15, y + 0.2, w - 0.3, 0.4, size=hsize, font=SEMI_FONT, color=BLACK, align=align)
    text(slide, body, x + 0.2, y + 0.62, w - 0.4, h - 0.75, size=bsize, align=align)


def icon(slide, name, x, y, h=None, w=None):
    path = os.path.join(ICONS, name + ".png")
    kw = {}
    if h: kw["height"] = Inches(h)
    if w: kw["width"] = Inches(w)
    return slide.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def item(slide, x, y, w, head, body, hsize=13, bsize=10.5):
    """Disc bullet + heading + body, as in the theme's lists."""
    icon(slide, "disc", x, y + 0.02, h=0.3)
    text(slide, head, x + 0.5, y, w - 0.5, 0.35, size=hsize, font=SEMI_FONT, color=BLACK)
    text(slide, body, x + 0.5, y + 0.36, w - 0.5, 0.9, size=bsize)


def discs(slide, x=0.55, y=6.65):
    for i in range(3):
        icon(slide, "disc", x + i * 0.38, y, h=0.29)


def picture(slide, path, x, y, w, h, frame=True, fit="fill"):
    """Place an image in a w x h box. fill = crop to fill; fit = letterbox inside (no crop)."""
    iw, ih = Image.open(path).size
    if fit == "fit":
        s = min(w / iw, h / ih)
        pw, ph = iw * s, ih * s
        pic = slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
        if frame:
            rect(slide, x, y, w, h, fill=None)
        return pic
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    box_r, img_r = w / h, iw / ih
    if img_r > box_r:          # too wide: crop the sides
        c = (1 - box_r / img_r) / 2
        pic.crop_left = pic.crop_right = c
    else:                      # too tall: crop the bottom (keep the top of screenshots)
        pic.crop_bottom = 1 - img_r / box_r
    if frame:
        pic.line.color.rgb = BLACK; pic.line.width = Pt(1.75)
    return pic


def new_slide(notes=""):
    s = prs.slides.add_slide(BLANK)
    page_no[0] += 1
    text(s, HEADER, 0.55, 0.32, 4, 0.3, size=10.5, color=BLACK)
    text(s, f"Page {page_no[0]:02d}", 11.0, 0.32, 1.78, 0.3, size=10.5, color=BLACK, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def grid(slide, x, y, widths, rows, row_h, head_size=11, size=9.5):
    """A table drawn with rectangles: cream header row, white body, black lines."""
    for r, row in enumerate(rows):
        cx = x
        h = row_h[r] if isinstance(row_h, list) else row_h
        cy = y + (sum(row_h[:r]) if isinstance(row_h, list) else r * row_h)
        for c, (cell, w) in enumerate(zip(row, widths)):
            rect(slide, cx, cy, w, h, fill=CREAM if r == 0 else WHITE, lw=1.25)
            text(slide, cell, cx + 0.1, cy + 0.06, w - 0.2, h - 0.1,
                 size=head_size if r == 0 else size, font=SEMI_FONT if (r == 0 or c == 0) else BODY_FONT,
                 color=BLACK if (r == 0 or c == 0) else INK2, anchor=MSO_ANCHOR.MIDDLE)
            cx += w


# ---------------------------------------------------------------- slides
# 1. Title
s = new_slide("Presenter: Manasvini (opening). One line on what NyayaLM is, introduce the team and the guide, "
              "then go straight on to the motivation.")
icon(s, "computer", 0.75, 1.25, h=5.1)
icon(s, "magnifier", 5.05, 0.7, h=0.7)
icon(s, "hourglass", 0.55, 5.6, h=0.95)
title(s, "NyayaLM: a legal\nlanguage model\nfrom scratch", 5.75, 1.45, 7.1, 3.2, size=54)
text(s, "A 110M-parameter language model for Indian court judgments. We built the data pipeline, tokenizer, "
        "model and training loop ourselves and trained it on one consumer GPU. No pretrained weights, no "
        "pretrained tokenizer and no external AI APIs.", 5.8, 4.65, 6.6, 1.1, size=12)
text(s, "Chirayu Nilesh Chaudhari · Manasvini Kandikonda · Janya Billa\n"
        "Guide: Dr. Priyanka Vivek · Text Analytics · Amrita School of Computing, Bengaluru",
     5.8, 6.15, 7.0, 0.7, size=11, color=BLACK, align=PP_ALIGN.RIGHT)

# 2. Introduction
s = new_slide("Presenter: Manasvini. Judgments are the primary record of Indian law, but they are long, English-only and "
              "written in legal style. Litigants depend on lawyers to explain them, and readers face an enormous "
              "volume. Language models can help, but most are trained on general web text and are not built for this "
              "register. That is the gap NyayaLM starts from.")
title(s, "Why Indian\njudgments?", 0.55, 2.2, 5.2, 1.9)
text(s, "Court judgments are the main record of Indian law. They are hard to read, there are millions of them, "
        "and almost all general-purpose language models were trained on very different text.",
     0.55, 4.15, 4.9, 1.3, size=12.5)
discs(s)
item(s, 6.6, 1.35, 6.1, "Long and dense",
     "A Supreme Court judgment in our corpus averages about 5,900 words. Facts, arguments, precedents and the "
     "ruling are interleaved in one block of text.")
item(s, 6.6, 3.05, 6.1, "Written in legal English",
     "Section numbers, Latin phrases, case citations and party roles (appellant, respondent) carry the meaning. "
     "Readers without legal training struggle with them.")
item(s, 6.6, 4.75, 6.1, "Huge and growing volume",
     "Crores of cases are pending in Indian courts, and one openly licensed collection alone holds nearly 18 "
     "million High Court judgments.")

# 3. Objectives
s = new_slide("Presenter: Manasvini. Four objectives. Stress that 'from scratch' is a constraint we kept everywhere, "
              "including evaluation (no BERTScore, no external models), and that every claim is measured on public "
              "human-labelled test sets.")
title(s, "Problem statement\nand objectives", 1.5, 1.05, 10.3, 1.6, size=46, align=PP_ALIGN.CENTER)
objs = [("Build it from scratch", "Data pipeline, tokenizer, model, training loop and evaluation, written by us, "
                                  "with no pretrained weights or external AI APIs."),
        ("Learn Indian legal text", "Pretrain a ~110M decoder on Supreme Court and High Court judgments mixed with "
                                    "educational web text, on one 12 GB GPU."),
        ("Measure honestly", "Fine-tune on four IL-TUR tasks and compare with non-neural baselines we build first "
                             "and with the best published models."),
        ("Make it usable", "Ship a demo that reads a judgment and shows roles, entities, IPC sections and a "
                           "draft headnote, with each model's measured accuracy.")]
for i, (h, b) in enumerate(objs):
    card(s, 0.75 + i * 3.0, 3.15, 2.8, 2.15, h, b, hsize=12.5, bsize=10)
text(s, "Problem: can a small team build a useful legal language model without borrowing anyone's weights, and "
        "how close can it get to models built on much larger pretrained encoders?",
     1.8, 6.05, 9.7, 0.7, size=11.5, align=PP_ALIGN.CENTER)

# 4. Literature survey
s = new_slide("Presenter: Manasvini. Two strands of work. General language models gave us the design: the Transformer "
              "and GPT-style decoders, the LLaMA block (RMSNorm, SwiGLU, RoPE), compute-optimal scaling and evidence "
              "that small models on clean data do well. Legal NLP gave us the targets: Indian legal models are "
              "encoders adapted from pretrained BERT checkpoints, and IL-TUR gives human-labelled tasks with "
              "published best scores to compare against.")
title(s, "Literature survey", 0.55, 0.95, 8, 1.0, size=44)
text(s, "What we built on, and where existing work stops short of our goal.", 0.55, 1.85, 9, 0.5, size=12.5)
icon(s, "magnifier", 11.85, 0.95, h=0.8)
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
         "LEGAL-BERT and InLegalBERT: BERT re-trained on legal text",
         "Gap: start from pretrained encoders, no generation"],
        ["Joshi et al. 2024 [10]", "IL-TUR: benchmark of Indian legal tasks with a leaderboard",
         "Our four tasks and the published best scores"],
        ["Malik 2022; Paul 2022; Shukla 2022 [11]–[13]", "Task models for rhetorical roles, statutes and summaries",
         "Comparison targets; all use large pretrained models"]]
grid(s, 0.55, 2.55, [3.6, 4.6, 4.0], rows, [0.42] + [0.56] * 7, size=9.5)

# 5. Research gaps
s = new_slide("Presenter: Manasvini. Four gaps that shape our design: no from-scratch generative model for Indian law, "
              "no evidence on what one consumer GPU can do, evaluations that skip simple baselines and leakage "
              "checks, and no open end-to-end tool that measures itself.")
title(s, "Research gaps", 0.55, 1.15, 6, 1.0, size=50)
text(s, "What the survey leaves open, and what NyayaLM is designed to answer.", 0.55, 2.15, 6, 0.6, size=12.5)
gaps = [("1. No from-scratch Indian legal LM", "Indian legal models start from pretrained BERT. Nobody has shown what "
                                               "a model that learns only from our own data can do."),
        ("2. Compute assumptions", "Domain pretraining is usually done on clusters. It is unclear what one 12 GB "
                                   "consumer GPU can reach in a day."),
        ("3. Weak evaluation hygiene", "Published scores rarely come with simple baselines, test-set decontamination "
                                       "or leakage checks."),
        ("4. No usable, honest tool", "Models stay in papers. There is no open analyser that shows its own measured "
                                      "accuracy next to each output.")]
for i, (h, b) in enumerate(gaps):
    card(s, 0.55 + (i % 2) * 6.2, 3.0 + (i // 2) * 1.85, 5.95, 1.65, h, b, hsize=12.5, bsize=10.5, align=PP_ALIGN.LEFT)

# 6. Novelty
s = new_slide("Presenter: Manasvini. What is new. Everything is our own code and our own weights; the tokenizer is "
              "tuned for legal numbering; the whole thing ran on one GPU in about 14 hours of training; and the "
              "evaluation is deliberately strict (baselines first, decontamination, dev-only model selection), which "
              "is how we found a label leak in one benchmark task.")
title(s, "Novelty and\ncontributions", 0.55, 1.15, 5.2, 1.9, size=48)
text(s, "Five things this project contributes beyond the existing work.", 0.55, 3.15, 4.6, 0.8, size=12.5)
discs(s)
nov = [("Fully from scratch", "Data, tokenizer, model, training and evaluation code are ours; no borrowed weights."),
       ("Legal-aware tokenizer", "Grouped digits keep “ 302” as one token: 1.375 tokens/word on legal text."),
       ("One consumer GPU", "110M model, 2.4B tokens in about 13 hours, then 2,048-token context in 81 minutes."),
       ("Strict, honest evaluation", "Baselines first, decontamination, dev-only model choice; found a label leak in LSI."),
       ("Self-measuring demo", "Each output in the analyser shows its model's measured test score.")]
for i, (h, b) in enumerate(nov):
    col, row = i % 2, i // 2
    item(s, 6.0 + col * 3.6, 1.25 + row * 1.75, 3.45, h, b, hsize=12, bsize=10)

# 7. System architecture
s = new_slide("Presenter: Manasvini. Walk left to right: data, tokenizer, pretraining, context extension, then four "
              "fine-tuned task models that feed the demo. Every stage had a gate (a check that had to pass) before "
              "the next one started. Handover: Chirayu will now take you through how we built it.")
title(s, "System architecture", 0.55, 0.95, 9, 1.0, size=46)
text(s, "Six stages, each closed by a gate that must pass before the next starts.", 0.55, 1.85, 9, 0.5, size=12.5)
picture(s, f"{FIG}/fig_pipeline.png", 0.9, 2.55, 11.5, 4.5, frame=False, fit="fit")

# 8. Methodology: tasks and evaluation
s = new_slide("Presenter: Chirayu. Before training anything we fixed how we would measure it. Four IL-TUR tasks: "
              "sentence roles, legal entities, IPC sections from case facts, and headnotes from IN-Abs. Each has a "
              "public, human-labelled test set and a published best score. Three rules: build a simple non-neural "
              "baseline for every task first; remove any training document that overlaps a test set; and choose "
              "models on dev data only, never on test.")
title(s, "Methodology:\ntasks and evaluation", 0.55, 1.0, 5.4, 1.7, size=40)
text(s, "We fixed how NyayaLM would be measured before training it: four IL-TUR tasks, each with a public "
        "human-labelled test set and a published best score.", 0.55, 2.85, 5.0, 1.3, size=12)
grid(s, 6.0, 1.0, [1.35, 2.1, 2.2, 1.15],
     [["Task", "Output", "Data (train / dev / test)", "Metric"],
      ["Roles (RR)", "One of 13 roles per sentence", "80 / 10 / 10 judgments", "macro-F1"],
      ["Entities (L-NER)", "Spans of 12 entity types", "105 judgments, 3-fold CV", "strict macro-F1"],
      ["Sections (LSI)", "IPC sections (of 100) from facts", "42,750 / 10,181 / 13,019 cases", "macro-F1"],
      ["Headnotes", "Judgment headnote (IN-Abs)", "7,030 train / 100 test", "ROUGE-1/2/L"]],
     [0.45, 0.62, 0.62, 0.62, 0.62], head_size=10.5, size=9.5)
for i, (h, b) in enumerate([("Baselines first", "TF-IDF + logistic regression, a word-feature BIO tagger, lead-k "
                                                "and TextRank, built before any neural model."),
                            ("Clean test sets", "Training documents sharing over 5% of their 13-word shingles with "
                                                "any test text are removed."),
                            ("Dev-only choices", "Epochs, thresholds and settings are picked on dev data; test "
                                                 "scores are never used to choose.")]):
    item(s, 0.55 + i * 4.2, 4.85, 4.0, h, b, hsize=12, bsize=10)
discs(s)

# 9. Data description
s = new_slide("Presenter: Chirayu. Three pretraining sources and two evaluation sources. Supreme Court judgments "
              "(all years since 1950) and a random sample of High Court judgments from 25 courts, both PDFs from the "
              "AWS Open Data Registry under CC-BY-4.0. FineWeb-Edu gives general educational English. After cleaning, "
              "deduplication and decontamination we keep about 35 thousand Supreme Court and 102 thousand High Court "
              "judgments: 1.68 billion training tokens in total, about a quarter of them legal. IL-TUR and IN-Abs are "
              "the labelled task data; their 23,675 dev and test documents were downloaded first so that we could "
              "remove any overlap from the pretraining data.")
title(s, "Data description", 0.55, 0.95, 8, 1.0, size=44)
text(s, "Three sources for pretraining, two labelled sources for fine-tuning and testing.", 0.55, 1.85, 9, 0.5,
     size=12.5)
icon(s, "magnifier", 11.85, 0.95, h=0.8)
grid(s, 0.55, 2.4, [2.0, 3.55, 2.75, 1.15, 1.25, 1.5],
     [["Dataset", "Source and licence", "Documents", "Words", "Tokens", "Used for"],
      ["Supreme Court", "AWS Open Data Registry, CC-BY-4.0; PDFs, 1950 onwards", "43,502 → 35,026 (+1,000 val)",
       "207.0M", "273.2M", "Pretraining"],
      ["High Courts", "AWS Open Data Registry, CC-BY-4.0; random sample of 17.8M from 25 courts",
       "116,607 → 101,739 (+1,000 val)", "101.8M", "157.1M", "Pretraining"],
      ["FineWeb-Edu", "Hugging Face sample-10BT, ODC-By; educational web text", "1,185,550 (+2,000 val)",
       "914.7M", "1,254.4M", "Pretraining"],
      ["IL-TUR", "Benchmark, CC-BY-NC-SA-4.0; roles, entities, IPC sections", "Task splits on slide 8", "–", "–",
       "Fine-tuning, test"],
      ["IN-Abs", "Supreme Court judgments with official headnotes", "7,030 train / 100 test", "–", "–",
       "Fine-tuning, test"]],
     [0.45] + [0.55] * 5, head_size=10.5, size=9.5)
for i, (h, b) in enumerate([("1.68B training tokens", "About a quarter legal text (430M tokens), the rest web."),
                            ("136,765 judgments kept", "After cleaning, deduplication and decontamination."),
                            ("23,675 evaluation documents", "Every IL-TUR and IN-Abs dev/test text, kept out of "
                                                            "training.")]):
    item(s, 0.55 + i * 4.2, 6.0, 4.0, h, b, hsize=12, bsize=10)

# 10. Data pipeline
s = new_slide("Presenter: Chirayu. Sources: Supreme Court and High Court judgments from the AWS Open Data Registry "
              "(CC-BY-4.0) and FineWeb-Edu. PDFs are extracted with PyMuPDF, cleaned, filtered for OCR noise, "
              "deduplicated exactly and with MinHash, and decontaminated against every IL-TUR test document. "
              "1,000 documents per legal source are held out for validation before tokenisation.")
title(s, "Methodology:\ndata pipeline", 0.55, 0.95, 6, 1.7, size=44)
text(s, "1.68B training tokens: 273M Supreme Court, 157M High Court, 1.25B FineWeb-Edu web text.",
     6.9, 1.25, 5.9, 0.8, size=12.5)
picture(s, f"{FIG}/fig_data_funnel.png", 0.55, 2.2, 12.2, 3.35, frame=False, fit="fit")
for i, (h, b) in enumerate([("Extraction and cleaning", "PyMuPDF, header/footer removal, OCR-noise score, "
                                                        "≥300 words"),
                            ("Deduplication", "SHA-1 exact match + MinHash LSH (128 perms, 5-word shingles, 0.8)"),
                            ("Decontamination", "Drop a document if over 5% of its 13-word shingles appear in IL-TUR/IN-Abs evaluation text")]):
    item(s, 0.55 + i * 4.2, 5.75, 4.0, h, b, hsize=12, bsize=10)

# 11. Tokenizer
s = new_slide("Presenter: Chirayu. We trained our own byte-level BPE on 2 GB of text, half legal and half web. "
              "Two variants were compared; keeping numbers as chunks of up to three digits with their leading "
              "space made legal text 6% shorter (1.375 vs 1.466 tokens per word), so section numbers like 302 are "
              "a single token. Ten special tokens mark documents and tasks.")
title(s, "Methodology:\ntokenizer", 0.55, 1.15, 5.5, 1.9, size=46)
text(s, "Byte-level BPE with a 32,000-token vocabulary, trained by us on 2 GB of our own corpus (half legal, half "
        "web). It never produces unknown tokens.", 0.55, 3.15, 5.1, 1.2, size=12.5)
discs(s)
grid(s, 6.4, 1.25, [3.0, 1.7, 1.7], [["Variant", "Legal tok/word", "Web tok/word"],
                                       ["Single digits", "1.466", "1.460"],
                                       ["Grouped digits (chosen)", "1.375", "1.406"]], 0.5, size=10.5)
item(s, 6.4, 3.0, 6.3, "Why grouped digits", "“ Section 302” becomes two tokens instead of five. Legal text "
                                             "is 6% shorter, so the same context window holds more of a judgment.")
item(s, 6.4, 4.3, 6.3, "Special tokens", "<|endoftext|>, <|pad|>, <|sep|>, four task tokens and <|summary|> "
                                         "(ids 0–7) for pretraining and fine-tuning.")
item(s, 6.4, 5.6, 6.3, "Checks (Gate 2)", "Zero round-trip failures on 1,000 documents; common legal words "
                                          "(Section, appellant, respondent, IPC) are single tokens.")

# 12. Model architecture
s = new_slide("Presenter: Chirayu. A LLaMA-style decoder at GPT-2-small scale: 12 layers, width 768, 12 heads. "
              "RMSNorm before each sub-layer, rotary positions, SwiGLU feed-forward, and the output layer shares "
              "weights with the embedding. 109.5M parameters.")
title(s, "Model\narchitecture", 0.55, 1.15, 5, 1.9, size=48)
text(s, "A decoder-only Transformer written in PyTorch, 109.5M parameters.", 0.55, 3.1, 5, 0.6, size=12.5)
item(s, 0.55, 3.9, 5.6, "Shape", "12 layers · width 768 · 12 heads of 64 · SwiGLU 2,048 · vocab 32,000")
item(s, 0.55, 5.0, 5.6, "Design choices", "Pre-RMSNorm, rotary positions (RoPE), tied input/output embeddings, "
                                          "no biases, bf16 training")
picture(s, f"{FIG}/fig_model.png", 7.3, 0.85, 4.7, 6.3, frame=True, fit="fit")
icon(s, "hourglass", 6.95, 6.4, h=0.8)

# 13. Pretraining
s = new_slide("Presenter: Chirayu. The mixture is 52% web and 48% legal, so legal text is seen about 2.7 times. "
              "AdamW with a cosine schedule, half a million tokens per step, bf16. Before the real run we did a 42M "
              "dry run, an overfit test and a crash-and-resume test. Then context extension: 381 more steps on "
              "legal text at 2,048 tokens.")
title(s, "Methodology:\npretraining", 0.55, 1.15, 5.5, 1.9, size=46)
text(s, "Next-token prediction on 2.4B tokens, then context extension to 2,048 tokens.", 0.55, 3.15, 5.0, 0.8,
     size=12.5)
grid(s, 0.55, 4.15, [2.3, 3.0], [["Setting", "Value"], ["Mixture", "52% web · 30% SC · 17% HC"],
                                   ["Steps × batch", "4,578 × 524,288 tokens"],
                                   ["Optimiser", "AdamW, lr 6e-4 → 6e-5 cosine"],
                                   ["Precision", "bf16, grad clip 1.0"]], 0.48, size=10)
item(s, 6.6, 1.3, 6.1, "Safety checks first", "42M dry run (52 min), overfit test (loss 10.46 → 0.0007), "
                                              "exact resume after a forced crash.")
item(s, 6.6, 2.75, 6.1, "The run", "13 hours on an RTX 5070 at 46.8k tokens/s and 8.8 GB VRAM. Checkpoints every "
                                   "250 steps, pause and resume at any time.")
item(s, 6.6, 4.2, 6.1, "Context extension", "381 steps (200M tokens) of legal text only at 2,048 tokens, constant "
                                            "lr 6e-5, 81 minutes.")
icon(s, "hourglass", 12.0, 6.2, h=0.85)

# 14. Results: pretraining
s = new_slide("Presenter: Chirayu. Validation loss fell at every evaluation with no spikes: 2.32 on held-out legal "
              "text and 3.37 on web text. The knowledge probe gets 27 of 30 legal fill-in-the-blank questions right. "
              "After extension, the model is better on the second half of a 2,048-token window than the first, so "
              "it really uses the longer context. Then hand over to Janya for fine-tuning and the task results.")
title(s, "Results:\npretraining", 0.55, 0.95, 5, 1.7, size=44)
picture(s, f"{FIG}/fig_training_curves.png", 0.55, 2.75, 6.5, 3.45, frame=True, fit="fit")
picture(s, f"{FIG}/fig_context.png", 7.35, 2.75, 5.4, 3.45, frame=True, fit="fit")
icon(s, "cursor", 12.55, 2.45, h=0.5)
for i, (h, b) in enumerate([("Legal loss 2.32", "perplexity 10.2, 0.76 bits/byte"),
                            ("Knowledge probe 90%", "27 of 30 legal cloze questions"),
                            ("Gate 5 passed", "2.19 on tokens 1,024–2,047 vs 3.63 before")]):
    item(s, 0.55 + i * 4.2, 6.4, 4.0, h, b, hsize=11.5, bsize=9.5)

# 15. Fine-tuning
s = new_slide("Presenter: Janya. Each task adds a small head and a task token to the pretrained model. Baselines "
              "came first: TF-IDF with logistic regression, word-feature taggers and TextRank. Fine-tuning uses "
              "AdamW at 5e-5 with early stopping, and each task keeps the run with the best dev score, never the "
              "best test score.")
title(s, "Methodology:\nfine-tuning on IL-TUR", 0.55, 0.95, 8.5, 1.7, size=44)
text(s, "Four IL-TUR tasks, each with a task token, a small head and early stopping on dev.", 0.55, 2.6, 8, 0.5,
     size=12.5)
picture(s, f"{FIG}/fig_task_inputs.png", 0.6, 3.15, 8.1, 3.4, frame=False, fit="fit")
item(s, 9.0, 3.1, 3.9, "Baselines first", "TF-IDF + logistic regression, word-feature BIO tagger, TextRank.",
     hsize=12, bsize=10)
item(s, 9.0, 4.4, 3.9, "Training", "AdamW 5e-5 (head ×10), 5% warmup, early stopping, seed 1337.", hsize=12,
     bsize=10)
item(s, 9.0, 5.7, 3.9, "Model choice", "Best dev score only; test sets never used to choose.", hsize=12, bsize=10)

# 16. Results: tasks
s = new_slide("Presenter: Janya. Entities are the strongest: 45.3 strict F1, 19 points above the baseline and 3.3 "
              "below InLegalBERT+CRF. Roles beat the baseline but trail the best model. On IPC sections we beat the "
              "published number but not our own baseline, because section numbers leak into the facts. Headnotes "
              "are fluent but slightly below TextRank on ROUGE, which rewards copying.")
title(s, "Results: downstream tasks", 0.55, 0.95, 9, 1.0, size=44)
picture(s, f"{FIG}/fig_task_results.png", 0.55, 2.0, 7.9, 4.0, frame=True, fit="fit")
item(s, 8.8, 1.95, 4.1, "Entities: 45.3", "+18.8 over the baseline, 3.3 below a model built on InLegalBERT.",
     hsize=12, bsize=10)
item(s, 8.8, 3.1, 4.1, "Roles: 43.2", "Beats the baseline; overfits after two epochs.", hsize=12, bsize=10)
item(s, 8.8, 4.1, 4.1, "IPC sections: 39.0", "7% of gold labels leak into the facts text, which helps the "
                                              "keyword baseline (40.5).", hsize=12, bsize=10)
item(s, 8.8, 5.35, 4.1, "Headnotes: 0.260", "Fluent drafts; ROUGE favours extractive TextRank (0.281).", hsize=12,
     bsize=10)
text(s, "All IL-TUR test sets; best published models start from much larger pretrained encoders.", 0.55, 6.25, 8, 0.4,
     size=10)

# 17. Demo
s = new_slide("Presenter: Janya. Live demo or these screenshots. Paste or upload a judgment, press Analyse: each "
              "sentence is coloured by role, entities are highlighted, IPC sections are ranked with the tuned "
              "threshold, and a headnote is drafted. Each tab shows its model's measured test score.")
picture(s, f"{FIG}/crop_entities.png", 0.55, 1.0, 6.05, 3.15)
picture(s, f"{FIG}/crop_sections.png", 6.75, 1.0, 6.05, 3.15)
icon(s, "hourglass", 0.25, 3.45, h=0.85)
icon(s, "cursor", 12.62, 0.78, h=0.5)
title(s, "Demo: analyse\na judgment", 0.55, 4.55, 6, 1.8, size=44)
text(s, "A Gradio app: paste text or upload a PDF. NyayaLM labels each sentence's role, highlights 12 entity types, "
        "ranks likely IPC sections and drafts a headnote. Each output shows its measured test score.",
     6.9, 4.75, 5.9, 1.5, size=12)

# 18. Conclusion
s = new_slide("Presenter: Janya. Summarise: it can be done from scratch on one GPU; the classification tasks are "
              "measurably useful, especially entities; the generated text is fluent but not trustworthy; and strict "
              "evaluation matters, as the LSI leak shows.")
title(s, "Conclusion", 0.55, 1.6, 5, 1.0, size=50)
text(s, "A small team can build a working legal language model from nothing on one consumer GPU, and measure it "
        "honestly.", 0.55, 2.7, 4.8, 1.2, size=12.5)
discs(s)
rect(s, 5.9, 0.9, 6.9, 5.9, fill=WHITE)
for i, (h, b) in enumerate([("It works from scratch", "109.5M model, own tokenizer, 2.4B tokens, legal loss 2.32, "
                                                       "2,048-token context, all on one GPU."),
                            ("Useful for structure", "Entities 45.3 F1, close to InLegalBERT+CRF (48.6); roles and "
                                                     "sections beat or match simple baselines."),
                            ("Generation needs care", "Headnotes are fluent but can misstate facts; we label them as "
                                                      "drafts.")]):
    card(s, 6.3, 1.3 + i * 1.8, 6.1, 1.55, h, b, hsize=12.5, bsize=10.5)

# 19. Future scope
s = new_slide("Presenter: Janya. Next steps, in order of value: document-level context for roles, a CRF for entities, "
              "faithfulness checks for headnotes, more legal data and Indian languages, and instruction tuning so "
              "people can ask questions about a judgment.")
picture(s, f"{FIG}/crop_roles.png", 0.55, 1.0, 5.6, 5.8)
icon(s, "hourglass", 0.25, 6.1, h=0.85)
title(s, "Future scope", 6.6, 1.0, 6, 1.0, size=50)
for i, (h, b) in enumerate([("Better task heads", "Whole-document context for roles; a CRF layer for entities."),
                            ("Faithful headnotes", "Human faithfulness ratings; copy-aware decoding; fact checks "
                                                   "against the judgment."),
                            ("More data and languages", "More High Court years; Hindi and regional-language judgments."),
                            ("Ask about a judgment", "Instruction tuning for fixed, checkable questions answered by "
                                                     "the task models.")]):
    item(s, 6.6, 2.2 + i * 1.18, 6.2, h, b, hsize=12, bsize=10)

# 20. References
s = new_slide("Reference list for the survey slides. Full references are in the report and paper.")
title(s, "References", 0.55, 0.9, 6, 0.9, size=40)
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
        "[12] S. Paul et al., “LeSICiN: A heterogeneous graph-based approach for automatic legal statute identification from Indian legal documents,” AAAI, 2022.",
        "[13] A. Shukla et al., “Legal case document summarization: Extractive and abstractive methods and their evaluation,” AACL-IJCNLP, 2022."]
text(s, "\n".join(refs), 0.55, 1.95, 12.2, 5.2, size=11, spacing=1.25)

# 21. Thank you
s = new_slide("All three: invite questions. The live demo can be shown here if not already done.")
icon(s, "magnifier", 3.9, 1.35, h=0.75)
title(s, "Thank you for\nlistening", 0.55, 2.3, 6.5, 2.3, size=58)
text(s, "Questions are welcome. The code, results and trained weights are in our project repository.",
     7.6, 3.05, 5.0, 1.0, size=12.5)
icon(s, "hourglass", 11.85, 4.2, h=1.0)
for i, t in enumerate(["Guide: Dr. Priyanka Vivek", "github.com/Champion2049/NyayaLM", "Team 2 · Text Analytics"]):
    rect(s, 0.55 + i * 4.2, 6.2, 3.95, 0.5, fill=WHITE, lw=1.5)
    text(s, t, 0.65 + i * 4.2, 6.2, 3.75, 0.5, size=11, color=BLACK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

prs.save(OUT)
print("wrote", OUT, "slides:", len(prs.slides))
