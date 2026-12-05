"""Figures for the NyayaLM slides, report and paper. Writes deliverables/figures/*.png (300 dpi).
  python deliverables/_build/make_figures.py      (run from the repository root)"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = "deliverables/figures"
os.makedirs(OUT, exist_ok=True)
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CREAM, WHITE = "#f7f7f0", "#ffffff"
OURS, BASE, BEST = "#2a78d6", "#eb6834", "#1baf7a"   # validated categorical slots 1-3
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.08})


def res(name):
    return json.load(open(f"results/{name}", encoding="utf-8"))


def box(ax, x, y, w, h, title, body="", fill=CREAM, lw=1.4, tsize=9.5, bsize=7.6, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=fill, ec=INK, lw=lw))
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=tsize,
                fontweight="bold" if bold else "normal", color=INK)
        ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center", fontsize=bsize, color=INK2,
                linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize,
                fontweight="bold" if bold else "normal", color=INK)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, mutation_scale=11))


def canvas(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.axis("off")
    fig.patch.set_facecolor(WHITE)
    return fig, ax


# ---------------------------------------------------------------- 1. system pipeline
def pipeline():
    fig, ax = canvas(11, 4.3, 110, 43)
    top = [("1. Data", "Supreme Court + High Court\nPDF judgments, FineWeb-Edu\nextract, clean, dedup,\ndecontaminate"),
           ("2. Tokenizer", "32k byte-level BPE\ntrained on our corpus\n1.375 tokens/word (legal)"),
           ("3. Pretraining", "109.5M decoder\n2.4B tokens, 1,024 ctx\n13 h on one RTX 5070"),
           ("4. Context extension", "381 steps, legal only\n1,024 → 2,048 tokens\n81 min")]
    xs = [2, 29, 56, 83]
    for (t, b), x in zip(top, xs):
        box(ax, x, 24, 25, 16, t, b)
    for x in xs[:-1]:
        arrow(ax, x + 25, 32, x + 29, 32)
    tasks = [("Rhetorical roles", "13 classes"), ("Legal entities", "12 types"),
             ("IPC sections", "100 labels"), ("Headnotes", "abstractive")]
    ax.text(44, 19.2, "5. Fine-tuning on IL-TUR (each task keeps the run with the best dev score)",
            ha="center", fontsize=8.5, color=INK2)
    for i, (t, b) in enumerate(tasks):
        box(ax, 4 + i * 20.5, 5, 18, 9, t, b, fill=WHITE, tsize=8.5, bsize=7.2)
    # bus from the context-extended model down to the four tasks
    ax.plot([95.5, 95.5, 13], [24, 17, 17], color=INK, lw=1.2)
    for i in range(4):
        arrow(ax, 13 + i * 20.5, 17, 13 + i * 20.5, 14.1)
    box(ax, 88, 5, 20, 9, "6. Demo", "Gradio judgment\nanalyser", fill=CREAM, tsize=8.5, bsize=7.2)
    arrow(ax, 84, 9.5, 88, 9.5)
    fig.savefig(f"{OUT}/fig_pipeline.png")
    plt.close(fig)


# ---------------------------------------------------------------- 2. model architecture
def model_arch():
    fig, ax = canvas(5.2, 7.4, 52, 74)
    box(ax, 11, 1, 30, 5, "Token ids (BPE, 32,000 vocab)", fill=WHITE, tsize=8.5, bold=False)
    arrow(ax, 26, 6, 26, 8.5)
    box(ax, 11, 8.5, 30, 5, "Token embedding (768)", tsize=8.5)
    arrow(ax, 26, 13.5, 26, 17)
    ax.add_patch(FancyBboxPatch((4, 17), 44, 38, boxstyle="square,pad=0", fc=WHITE, ec=INK, lw=1.4, ls="--"))
    ax.text(46.5, 53.2, "× 12 layers", ha="right", fontsize=9, fontweight="bold")
    box(ax, 11, 19, 30, 4.5, "RMSNorm", tsize=8.5)
    arrow(ax, 26, 23.5, 26, 25.5)
    box(ax, 9, 25.5, 34, 7, "Causal self-attention", "12 heads × 64, RoPE on q and k", tsize=8.5, bsize=7.4)
    arrow(ax, 26, 32.5, 26, 34.5)
    ax.text(26, 35.6, "+ residual", ha="center", fontsize=7.6, color=INK2)
    arrow(ax, 26, 37, 26, 38.5)
    box(ax, 11, 38.5, 30, 4.5, "RMSNorm", tsize=8.5)
    arrow(ax, 26, 43, 26, 45)
    box(ax, 9, 45, 34, 6.5, "SwiGLU feed-forward", "768 → 2,048 → 768", tsize=8.5, bsize=7.4)
    ax.text(26, 52.3, "+ residual", ha="center", fontsize=7.6, color=INK2)
    arrow(ax, 26, 55, 26, 58)
    box(ax, 11, 58, 30, 4.5, "Final RMSNorm", tsize=8.5)
    arrow(ax, 26, 62.5, 26, 64.5)
    box(ax, 9, 64.5, 34, 6, "LM head (tied to embedding)", "next-token probabilities", tsize=8.5, bsize=7.4)
    fig.savefig(f"{OUT}/fig_model.png")
    plt.close(fig)


# ---------------------------------------------------------------- 3. task results
def task_results():
    rr, ln, lsi, sm = res("nyayalm_rr.json"), res("nyayalm_lner.json"), res("nyayalm_lsi.json"), res("nyayalm_summ.json")
    brr, bln, blsi, bsm = res("baseline_rr.json"), res("baseline_lner.json"), res("baseline_lsi.json"), res("baseline_summ.json")
    tasks = ["Rhetorical roles\n(macro-F1)", "Legal entities\n(strict macro-F1)", "IPC sections\n(macro-F1)",
             "Headnotes\n(ROUGE-L × 100)"]
    ours = [rr["test_macro_f1"], ln["test_strict_macro_f1"], lsi["test_macro_f1"], 100 * sm["test_rouge"]["rougeL"]]
    base = [brr["test_macro_f1"], bln["test_strict_macro_f1"], blsi["test_macro_f1"], 100 * bsm["textrank"]["rougeL"]]
    best = [rr["sota"][1], ln["sota"][1], lsi["sota"][1], 100 * sm["sota"][1]]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    w = 0.26
    for k, (vals, col, lab) in enumerate(((base, BASE, "Our non-neural baseline"), (ours, OURS, "NyayaLM 110M"),
                                          (best, BEST, "Best published model"))):
        xs = [i + (k - 1) * (w + 0.02) for i in range(4)]
        bars = ax.bar(xs, vals, w, color=col, label=lab, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + w / 2, v + 1, f"{v:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(tasks, fontsize=9, color=INK)
    ax.set_ylim(0, 78); ax.set_ylabel("Test score", color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, colors=INK2)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9)
    fig.savefig(f"{OUT}/fig_task_results.png")
    plt.close(fig)


# ---------------------------------------------------------------- 4. entity labels
def entity_labels():
    ln, bl = res("nyayalm_lner.json"), res("baseline_lner.json")
    names = {"APP": "Appellant", "RESP": "Respondent", "A.COUNSEL": "Appellant's counsel",
             "R.COUNSEL": "Respondent's counsel", "JUDGE": "Judge", "WIT": "Witness", "AUTH": "Authority",
             "COURT": "Court", "STAT": "Statute", "PREC": "Precedent", "DATE": "Date", "CASENO": "Case number"}
    labs = sorted(names, key=lambda k: ln["per_label"][k])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    y = range(len(labs))
    ax.barh([i + 0.2 for i in y], [bl["per_label"][k] for k in labs], 0.38, color=BASE, label="Baseline", zorder=3)
    ax.barh([i - 0.2 for i in y], [ln["per_label"][k] for k in labs], 0.38, color=OURS, label="NyayaLM", zorder=3)
    for i, k in enumerate(labs):
        ax.text(ln["per_label"][k] + 1, i - 0.2, f"{ln['per_label'][k]:.0f}", va="center", fontsize=7.5)
        ax.text(bl["per_label"][k] + 1, i + 0.2, f"{bl['per_label'][k]:.0f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(list(y)); ax.set_yticklabels([names[k] for k in labs], fontsize=8.5)
    ax.set_xlim(0, 100); ax.set_xlabel("Strict F1, mean of 3 folds", color=INK2)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, colors=INK2)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.savefig(f"{OUT}/fig_entity_labels.png")
    plt.close(fig)


# ---------------------------------------------------------------- 5. context extension
def context():
    c = res("context_extension.json")
    a, b = c["runs/export/nyayalm-110m.pt"], c["runs/export/nyayalm-110m-2k.pt"]
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    groups = ["Positions 0–1,023", "Positions 1,024–2,047"]
    for k, (d, col, lab) in enumerate(((a, BASE, "Before extension (trained at 1,024)"),
                                       (b, OURS, "After extension (2,048)"))):
        vals = [d["loss_0_1023"], d["loss_1024_2047"]]
        xs = [i + (k - 0.5) * 0.36 for i in range(2)]
        bars = ax.bar(xs, vals, 0.34, color=col, label=lab, zorder=3)
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + 0.17, v + 0.05, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylim(0, 4.3); ax.set_ylabel("Loss (nats per token)", color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, colors=INK2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.savefig(f"{OUT}/fig_context.png")
    plt.close(fig)


# ---------------------------------------------------------------- 6. data funnel
def data_funnel():
    dd = json.load(open("data/clean/_dedup_stats.json"))
    dc = json.load(open("data/decontam/_stats.json"))
    fig, ax = canvas(10.6, 3.4, 106, 34)
    cols = [("Supreme Court", "sc"), ("High Courts", "hc")]
    for r, (name, k) in enumerate(cols):
        y = 20 - r * 15
        s = dd[k]
        steps = [("Extracted", f"{s['in']:,}"), ("OCR-noise filter", f"−{s['ocr_noise']:,}"),
                 ("Duplicates", f"−{s['exact_dup'] + s['near_dup']:,}"),
                 ("Decontamination", f"−{dc[k]['removed']:,}"),
                 ("Kept", f"{s['out'] - dc[k]['removed']:,}")]
        ax.text(0, y + 5.5, name, fontsize=9.5, fontweight="bold", va="center")
        for i, (t, v) in enumerate(steps):
            x = 19 + i * 17.5
            box(ax, x, y + 1, 14.5, 9, t, v + " docs", fill=CREAM if i in (0, 4) else WHITE, tsize=8, bsize=8.5)
            if i < 4:
                arrow(ax, x + 14.5, y + 5.5, x + 17.5, y + 5.5)
    fig.savefig(f"{OUT}/fig_data_funnel.png")
    plt.close(fig)


# ---------------------------------------------------------------- 7. fine-tuning inputs
def task_inputs():
    fig, ax = canvas(10, 4.1, 100, 41)
    rows = [("Rhetorical roles", [("[RR]", 6), ("2 previous sentences", 22), ("[SEP]", 6), ("current sentence", 20),
                                  ("[SEP]", 6), ("next sentence", 15)], "last token → 13 classes"),
            ("Legal entities", [("[NER]", 6), ("250-token chunk", 26), ("[SEP]", 6), ("same chunk again", 26)],
             "tag each token of the 2nd copy (BIO)"),
            ("IPC sections", [("[LSI]", 6), ("last 2,047 tokens of the case facts", 50)], "mean pool → 100 sigmoids"),
            ("Headnotes", [("[SUMM]", 7), ("first 900 tokens", 18), ("[SEP]", 6), ("last 400", 12), ("[SUMMARY]", 10),
                           ("headnote (≤700)", 17)], "next-token loss on the headnote only")]
    for r, (name, segs, out) in enumerate(rows):
        y = 32 - r * 10
        ax.text(0, y + 3, name, fontsize=8.8, fontweight="bold", va="center")
        x = 17
        for t, w in segs:
            special = t.startswith("[")
            ax.add_patch(FancyBboxPatch((x, y), w, 6, boxstyle="square,pad=0", fc=CREAM if special else WHITE,
                                        ec=INK, lw=1.1))
            ax.text(x + w / 2, y + 3, t, ha="center", va="center", fontsize=7.4,
                    fontweight="bold" if special else "normal")
            x += w
        ax.text(x + 1.5, y + 3, "→ " + out, va="center", fontsize=7.6, color=INK2)
    fig.savefig(f"{OUT}/fig_task_inputs.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in (pipeline, model_arch, task_results, entity_labels, context, data_funnel, task_inputs):
        f()
        print("ok", f.__name__)
