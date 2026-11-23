"""Remove pretraining documents that overlap evaluation documents (PLAN.md 4.5).

Evaluation text = IN-Abs test judgments and summaries, IN-Ext judgments, and the validation/test splits of the
IL-TUR tasks once they're downloaded to data/raw/iltur. A legal pretraining document is dropped when more than
5% of its 13-word shingles also appear in evaluation text.

Reads data/clean/{sc,hc}.jsonl, writes data/decontam/{sc,hc}.jsonl (+ web copied through unchanged) and
data/decontam/_stats.json with removal counts per source.
Usage: python src/decontam.py [--threshold 0.05]
"""
import argparse, glob, hashlib, json, os, re, shutil
from collections import Counter
from multiprocessing import Pool

N = 13
STRIDE = 2  # sample every 2nd shingle of the pretraining doc; the overlap fraction is an estimate either way
_EVAL = None


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _h(s):
    # Python's hash() is salted per process, and Windows spawns fresh worker processes, so the parent's
    # evaluation hashes never matched the workers'. A fixed 64-bit hash is the same everywhere.
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def shingles(ws, stride=1):
    return {_h(" ".join(ws[i:i + N])) for i in range(0, max(1, len(ws) - N + 1), stride)}


def read_text_files(pattern, task):
    for fn in glob.glob(pattern):
        yield task, open(fn, encoding="utf-8", errors="ignore").read()


def iltur_eval_texts():
    """Yield (task, text) from IL-TUR validation/test files, whatever their tabular format."""
    root = "data/raw/iltur"
    if not os.path.isdir(root):
        return
    for fn in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        low = fn.lower()
        task = os.path.relpath(fn, root).split(os.sep)[0]
        if task not in ("rr", "lner", "lsi", "summ") or ".cache" in low:
            continue  # only the tasks NyayaLM is evaluated on
        # L-NER ships as 3 cross-validation folds, so all of it is evaluation data.
        if task != "lner" and not re.search(r"(dev|val|valid|validation|test)", os.path.basename(low)):
            continue
        rows = []
        try:
            if low.endswith(".parquet"):
                import pyarrow.parquet as pq
                rows = pq.read_table(fn).to_pylist()
            elif low.endswith(".jsonl"):
                rows = [json.loads(l) for l in open(fn, encoding="utf-8")]
            elif low.endswith(".json"):
                d = json.load(open(fn, encoding="utf-8"))
                rows = d if isinstance(d, list) else [d]
        except Exception as e:
            print("skip", fn, e)
        for r in rows:
            yield task, _flatten(r)


def _flatten(x):
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        return " ".join(_flatten(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return " ".join(_flatten(v) for v in x)
    return ""


def eval_texts():
    yield from read_text_files("data/raw/inabs/dataset/IN-Abs/test-data/judgement/*.txt", "inabs_test")
    yield from read_text_files("data/raw/inabs/dataset/IN-Abs/test-data/summary/*.txt", "inabs_test")
    yield from read_text_files("data/raw/inabs/dataset/IN-Ext/judgement/*.txt", "inext")
    yield from iltur_eval_texts()


def _init(eval_set):
    global _EVAL
    _EVAL = eval_set


def matches(line):
    """Return the document's sampled shingle count and the evaluation shingles it contains."""
    d = json.loads(line)
    s = shingles(words(d["text"]), STRIDE)
    return len(s), list(s & _EVAL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--max-doc-freq", type=int, default=3,
                    help="ignore evaluation shingles that appear in more than this many pretraining docs")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    eval_set, per_task = set(), Counter()
    for task, text in eval_texts():
        per_task[task] += 1
        eval_set |= shingles(words(text))
    print("evaluation documents:", dict(per_task), "shingles:", f"{len(eval_set):,}", flush=True)
    os.makedirs("data/decontam", exist_ok=True)
    stats = {"eval_docs": dict(per_task), "threshold": a.threshold}
    # Pass 1: which evaluation shingles each pretraining doc contains, and how many docs share each one.
    # A shingle found in many pretraining docs is quoted statute text or court boilerplate, not a leaked
    # evaluation document, so it is ignored in pass 2.
    found, doc_freq = {}, Counter()
    with Pool(a.workers, initializer=_init, initargs=(eval_set,)) as pool:
        for src in ("sc", "hc"):
            res = []
            for n, hits in pool.imap(matches, open(f"data/clean/{src}.jsonl", encoding="utf-8"), chunksize=32):
                res.append((n, hits))
                doc_freq.update(hits)
            found[src] = res
            print(src, "scanned", len(res), flush=True)
    common = {h for h, c in doc_freq.items() if c > a.max_doc_freq}
    stats["ignored_common_shingles"] = len(common)
    print(f"ignoring {len(common):,} shingles found in more than {a.max_doc_freq} pretraining docs", flush=True)
    # Pass 2: score and write.
    for src in ("sc", "hc"):
        c = Counter()
        with open(f"data/decontam/{src}.jsonl", "w", encoding="utf-8") as out, \
             open(f"data/decontam/{src}_removed.ids", "w", encoding="utf-8") as rem:
            for line, (n, hits) in zip(open(f"data/clean/{src}.jsonl", encoding="utf-8"), found[src]):
                c["in"] += 1
                hit = sum(1 for h in hits if h not in common) / max(1, n)
                if hit > a.threshold:
                    c["removed"] += 1
                    rem.write(json.loads(line)["id"] + f"\t{hit:.3f}\n")
                else:
                    out.write(line)
        stats[src] = dict(c)
        print(src, dict(c), flush=True)
    shutil.copyfile("data/clean/web.jsonl", "data/decontam/web.jsonl")
    json.dump(stats, open("data/decontam/_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
