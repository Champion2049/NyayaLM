"""Validation-loss curves for the README: pretraining (1,024-token windows) followed by context extension
(2,048-token windows, legal text only). Writes docs/img/training_curves.png.
  python src/plot_training.py"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TOKENS_PER_STEP = 524_288
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
LEGAL, WEB = "#2a78d6", "#eb6834"          # categorical slots 1 and 2 (validated: CVD dE 24.7, normal dE 33.6)


def read(path, offset_tokens=0):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    x = [(offset_tokens + int(r["step"]) * TOKENS_PER_STEP) / 1e9 for r in rows]
    return x, [float(r["val_legal"]) for r in rows], [float(r["val_web"]) for r in rows]


def main():
    x, legal, web = read("runs/pretrain/eval.csv")
    end = x[-1]
    xc, legal_c, web_c = read("runs/ctx2048/eval.csv", offset_tokens=int(end * 1e9))
    xc, legal_c, web_c = [end] + xc, [legal[-1]] + legal_c, [web[-1]] + web_c

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    ax.axvspan(end, xc[-1], color="#f1f0ec", lw=0)
    ax.text((end + xc[-1]) / 2, 0.97, "context\nextension\n(2,048 tokens)", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, color=INK2)
    for xs, ys, col in ((x, legal, LEGAL), (x, web, WEB), (xc, legal_c, LEGAL), (xc, web_c, WEB)):
        ax.plot(xs, ys, color=col, lw=2, solid_capstyle="round")
        ax.plot(xs[1:], ys[1:], "o", ms=3.5, color=col, mec=SURFACE, mew=1)
    ax.annotate(f"Legal judgments  {legal_c[-1]:.2f}", (xc[-1], legal_c[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK)
    ax.annotate(f"Web text  {web_c[-1]:.2f}", (xc[-1], web_c[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK)
    ax.set_xlim(0, xc[-1]); ax.set_ylim(2.0, max(web) + 0.1)
    ax.set_xlabel("Training tokens (billions)", color=INK2)
    ax.set_ylabel("Validation loss (nats per token)", color=INK2)
    ax.set_title("NyayaLM validation loss: lower is better", loc="left", color=INK, fontsize=11, pad=10)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    fig.tight_layout()
    fig.subplots_adjust(right=0.78)
    os.makedirs("docs/img", exist_ok=True)
    fig.savefig("docs/img/training_curves.png", facecolor=SURFACE)
    print("wrote docs/img/training_curves.png")


if __name__ == "__main__":
    main()
