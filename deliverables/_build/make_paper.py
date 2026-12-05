"""Build the IEEE paper: number citations by first appearance, write the bibliography, copy figures,
compile with tectonic (if given), zip an Overleaf project and write humanizing batches.
  python deliverables/_build/make_paper.py [path/to/tectonic.exe]      (run from the repository root)"""
import os
import re
import shutil
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.dirname(__file__))
from refs import REFS  # noqa: E402

SRC = "deliverables/_build/paper/main_src.tex"
OUT_DIR = "deliverables/IEEE_Paper"
BATCH_DIR = "deliverables/humanize_batches/paper"
FIGS = ["fig_pipeline.png", "fig_training_curves.png", "fig_task_results.png"]


def latex_escape(s):
    return (s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")
            .replace("“", "``").replace("”", "''").replace("’", "'").replace("–", "--"))


def bib_entry(text):
    t = latex_escape(text)
    t = re.sub(r"(https?://\S+?)(\s|$| and )", lambda m: "\\url{" + m.group(1).replace("\\_", "_") + "}" + m.group(2), t)
    return t


def main():
    src = open(SRC, encoding="utf-8").read()
    order = {}
    for k in re.findall(r"\\cite\{(\d+)\}", src):
        order.setdefault(int(k), len(order) + 1)
    missing = [k for k in order if k not in REFS]
    if missing:
        raise SystemExit(f"unknown refs {missing}")
    tex = re.sub(r"\\cite\{(\d+)\}", lambda m: f"\\cite{{r{m.group(1)}}}", src)
    bib = "\n".join(f"\\bibitem{{r{k}}} {bib_entry(REFS[k])}" for k, _ in sorted(order.items(), key=lambda kv: kv[1]))
    tex = tex.replace("%%BIB%%", bib)
    os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)
    open(f"{OUT_DIR}/main.tex", "w", encoding="utf-8").write(tex)
    for f in FIGS:
        shutil.copyfile(f"deliverables/figures/{f}", f"{OUT_DIR}/figures/{f}")
    with zipfile.ZipFile("deliverables/NyayaLM_IEEE_Paper_Overleaf.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(f"{OUT_DIR}/main.tex", "main.tex")
        for f in FIGS:
            z.write(f"{OUT_DIR}/figures/{f}", f"figures/{f}")
    print("references:", len(order))
    if len(sys.argv) > 1:
        r = subprocess.run([sys.argv[1], "main.tex"], cwd=OUT_DIR, capture_output=True, text=True)
        print(r.stdout[-1500:], r.stderr[-3000:])
        if os.path.exists(f"{OUT_DIR}/main.pdf"):
            shutil.copyfile(f"{OUT_DIR}/main.pdf", "deliverables/NyayaLM_IEEE_Paper.pdf")
            print("wrote deliverables/NyayaLM_IEEE_Paper.pdf")
    write_batches(src, order)


def plain(s, order):
    """Turn a LaTeX paragraph into readable plain text, with citations as [n]."""
    s = re.sub(r"~?\\cite\{(\d+)\}", lambda m: f" [{order[int(m.group(1))]}]", s)
    s = re.sub(r"\\num\{([^}]*)\}", lambda m: f"{int(m.group(1)):,}" if m.group(1).isdigit() else m.group(1), s)
    s = re.sub(r"\\(textit|textbf|emph|textsuperscript)\{([^}]*)\}", r"\2", s)
    labels = {"fig:pipeline": "Fig. 1", "fig:curves": "Fig. 2", "fig:tasks": "Fig. 3",
              "tab:corpus": "Table I", "tab:tasks": "Table II"}
    s = re.sub(r"(?:Fig\.|Table)~\\ref\{([^}]*)\}", lambda m: labels[m.group(1)], s)
    s = s.replace("``", "\u201c").replace("''", "\u201d").replace("\\%", "%").replace("--", "\u2013")
    s = s.replace("$\\beta=(0.9,0.95)$", "\u03b2 = (0.9, 0.95)").replace("$6\\times10^{-4}$", "6 \u00d7 10\u207b\u2074")
    s = s.replace("$6\\times10^{-5}$", "6 \u00d7 10\u207b\u2075").replace("$5\\times10^{-5}$", "5 \u00d7 10\u207b\u2075")
    s = s.replace("lead-$k$", "lead-k").replace("\\,", " ").replace("~", " ")
    s = re.sub(r"\s+", " ", s).replace(" ,", ",").replace(" .", ".").strip()
    if "$" in s or "\\" in s:
        print("  [check plain-text conversion]:", s[:120])
    return s


def write_batches(src, order):
    from docx import Document
    from docx.shared import Pt
    os.makedirs(BATCH_DIR, exist_ok=True)
    body = src.split("\\maketitle", 1)[1].split("\\begin{thebibliography}", 1)[0]
    body = re.sub(r"\\begin\{(figure\*?|table)\}.*?\\end\{\1\}", "", body, flags=re.S)
    parts = re.split(r"%% batch (\d+)", body)
    total = 0
    for i in range(1, len(parts), 2):
        n, chunk = int(parts[i]), parts[i + 1]
        items = []
        for block in re.split(r"\n\s*\n", chunk):
            block = block.strip()
            if not block:
                continue
            for line in block.split("\n"):
                m = re.match(r"\\(section|subsection)\{(.*)\}", line.strip())
                if m:
                    items.append(("h", m.group(2)))
            text = "\n".join(l for l in block.split("\n") if not re.match(r"\s*\\(section|subsection|begin|end)\b", l))
            if block.startswith("\\begin{abstract}"):
                items.append(("h", "Abstract"))
                text = block.replace("\\begin{abstract}", "").replace("\\end{abstract}", "")
            if block.startswith("\\begin{IEEEkeywords}"):
                items.append(("h", "Index Terms"))
                text = block.replace("\\begin{IEEEkeywords}", "").replace("\\end{IEEEkeywords}", "")
            if text.strip():
                items.append(("p", plain(text, order)))
        words = sum(len(t.split()) for k, t in items if k == "p")
        total += words
        d = Document()
        d.styles["Normal"].font.name = "Times New Roman"; d.styles["Normal"].font.size = Pt(12)
        for k, t in items:
            p = d.add_paragraph()
            r = p.add_run(t)
            if k == "h":
                r.bold = True
        fn = f"{BATCH_DIR}/Paper_Batch_{n}.docx"
        d.save(fn)
        open(fn.replace(".docx", ".txt"), "w", encoding="utf-8").write("\n\n".join(t for _, t in items) + "\n")
        print(f"batch {n}: {words} words -> {fn}")
    print("total prose words:", total)


if __name__ == "__main__":
    main()
