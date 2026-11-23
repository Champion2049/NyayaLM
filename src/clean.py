"""Text cleaning for PDF-extracted judgments. Pure functions, no I/O."""
import re
import unicodedata
from collections import Counter

# PDF ligature glyphs. Extraction leaves a spurious space after them ("qualiﬁ ed").
LIGS = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}
# Real words that end in "ff", where the space after the ligature is genuine.
FF_WORD_END = {
    "off", "staff", "plaintiff", "tariff", "stuff", "cliff", "sheriff", "bluff", "chaff", "scoff",
    "riff", "buff", "puff", "cuff", "tiff", "sniff", "whiff", "scuff", "handcuff", "layoff", "takeoff",
    "cutoff", "payoff", "kickoff", "playoff", "standoff", "writeoff", "diff", "gaff", "duff", "huff",
    "spinoff", "liftoff", "signoff", "selloff", "falloff", "dropoff", "eff", "mastiff", "pontiff",
    "bailiff", "caitiff", "midoff", "setoff", "faceoff", "tipoff",
}
_LIG_RE = re.compile(r"(\w*)([ﬀ-ﬄ])( +)(?=[a-z])")


def fix_ligatures(text: str) -> str:
    def repl(m):
        prefix, lig, _ = m.group(1), m.group(2), m.group(3)
        if lig == "ﬀ" and (prefix + "ff").lower() in FF_WORD_END:
            return prefix + LIGS[lig] + " "
        return prefix + LIGS[lig]
    text = _LIG_RE.sub(repl, text)
    for k, v in LIGS.items():
        text = text.replace(k, v)
    return text


def normalise(text: str) -> str:
    text = fix_ligatures(text)
    text = unicodedata.normalize("NFKC", text)
    text = (text.replace("‘", "'").replace("’", "'").replace("“", '"')
                .replace("”", '"').replace("–", "-").replace("—", " - ")
                .replace("­", "").replace("​", ""))
    text = re.sub(r"[ \t ]+", " ", text)
    return text


_PAGE_NUM = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?\s*$", re.I)
_NUMBERED = re.compile(r"^\s*(\(?\d{1,3}[.)]|\([a-z]{1,4}\)|\([ivxlc]+\)|[ivxlc]+\.|[a-z]\)|[-*•])\s", re.I)
_DIGITS = re.compile(r"\d+")


def strip_furniture(pages: list[str]) -> list[list[str]]:
    """Split pages into lines, removing page numbers and lines repeated on most pages (running headers/footers)."""
    page_lines = [[l.strip() for l in p.split("\n")] for p in pages]
    if len(pages) >= 3:
        keys = Counter()
        for lines in page_lines:
            keys.update({_DIGITS.sub("#", l) for l in lines if l})
        # Reports alternate running headers on odd and even pages, so a line on 30% of pages counts as furniture.
        repeated = {k for k, c in keys.items() if c >= max(2, 0.3 * len(pages)) and len(k) < 120}
    else:
        repeated = set()
    out = []
    for lines in page_lines:
        out.append([l for l in lines if l and not _PAGE_NUM.match(l) and _DIGITS.sub("#", l) not in repeated])
    return out


def join_lines(lines: list[str]) -> str:
    """Rebuild paragraphs from hard-wrapped PDF lines."""
    if not lines:
        return ""
    lens = sorted(len(l) for l in lines)
    typical = lens[int(len(lens) * 0.75)] if lens else 80
    paras, cur = [], ""
    for i, line in enumerate(lines):
        if not cur:
            cur = line
            continue
        prev = cur.rstrip()
        new_para = (
            _NUMBERED.match(line) is not None
            or (prev[-1:] in ".:;?!)\"'" and len(lines[i - 1]) < 0.85 * typical)
            or (line.isupper() and len(line) < 80)
            or (lines[i - 1].isupper() and len(lines[i - 1]) < 80)
        )
        if new_para:
            paras.append(cur)
            cur = line
        elif prev.endswith("-") and line[:1].islower() and not prev.endswith(" -"):
            cur = prev[:-1] + line
        else:
            cur = prev + " " + line
    paras.append(cur)
    return "\n\n".join(re.sub(r" {2,}", " ", p).strip() for p in paras if p.strip())


def ascii_letter_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isascii() for c in letters) / len(letters)
