"""Quality filter + exact and near-duplicate removal (PLAN.md 4.4).

Reads data/text/{sc,hc,web}/*.jsonl, writes data/clean/{sc,hc,web}.jsonl and data/clean/_dedup_stats.json.
- OCR noise filter (legal only): drop documents where too many words contain stray OCR characters.
- Exact duplicates: SHA-1 of lowercased, whitespace-collapsed text (all sources).
- Near duplicates: MinHash (128 perms, 5-word shingles over the first 3,000 words), LSH Jaccard >= 0.8,
  across SC and HC together. FineWeb-Edu is already deduplicated upstream, so it gets the exact pass only.
Usage: python src/dedup.py [--noise-max 0.025]
"""
import argparse, glob, hashlib, json, os, re
from collections import Counter
from multiprocessing import Pool
from datasketch import LeanMinHash, MinHash, MinHashLSH

NUM_PERM = 128
_ALLOWED = re.compile(r"^[A-Za-z0-9.,;:'\"()\[\]\-/&%?!*@#$+=§_]+$")


def noise_score(text):
    words = text.split()
    if not words:
        return 1.0
    bad = sum(1 for w in words if not _ALLOWED.match(w))
    return bad / len(words)


def sig(args):
    idx, text = args
    w = text.lower().split()[:3000]
    sh = {" ".join(w[i:i + 5]).encode() for i in range(max(1, len(w) - 4))}
    m = MinHash(num_perm=NUM_PERM, seed=1)
    m.update_batch(list(sh))
    return idx, LeanMinHash(m)  # compact, picklable; avoids rebuilding from raw hash values


def exact_key(text):
    return hashlib.sha1(" ".join(text.lower().split()).encode()).hexdigest()


def load(source):
    for fn in sorted(glob.glob(f"data/text/{source}/*.jsonl")):
        for line in open(fn, encoding="utf-8"):
            yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    # 0.04 still let visibly garbled 1950s OCR through; 0.025 drops ~5-15% of old years and almost nothing after 1990.
    ap.add_argument("--noise-max", type=float, default=0.025)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    os.makedirs("data/clean", exist_ok=True)
    stats = {}
    seen = set()

    # Legal: noise filter + exact
    legal = []
    for src in ("sc", "hc"):
        c = Counter()
        for d in load(src):
            c["in"] += 1
            if noise_score(d["text"]) > a.noise_max:
                c["ocr_noise"] += 1
                continue
            k = exact_key(d["text"])
            if k in seen:
                c["exact_dup"] += 1
                continue
            seen.add(k)
            legal.append(d)
        stats[src] = c
    print("after exact:", {k: dict(v) for k, v in stats.items()}, flush=True)

    # Legal: near-duplicates
    lsh = MinHashLSH(threshold=0.8, num_perm=NUM_PERM)
    keep = [True] * len(legal)
    with Pool(a.workers) as pool:
        for n, (i, m) in enumerate(pool.imap(sig, ((i, d["text"]) for i, d in enumerate(legal)), chunksize=16)):
            if lsh.query(m):
                keep[i] = False
                stats[legal[i]["source"]]["near_dup"] += 1
            else:
                lsh.insert(str(i), m)
            if n % 20000 == 0:
                print(f"minhash {n:,}/{len(legal):,}", flush=True)
    for src in ("sc", "hc"):
        with open(f"data/clean/{src}.jsonl", "w", encoding="utf-8") as f:
            for d, k in zip(legal, keep):
                if k and d["source"] == src:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
                    stats[src]["out"] += 1
                    stats[src]["words"] += d["words"]

    # Web: exact only
    c = Counter()
    with open("data/clean/web.jsonl", "w", encoding="utf-8") as f:
        for d in load("web"):
            c["in"] += 1
            k = exact_key(d["text"])
            if k in seen:
                c["exact_dup"] += 1
                continue
            seen.add(k)
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            c["out"] += 1
            c["words"] += d["words"]
    stats["web"] = c
    stats = {k: dict(v) for k, v in stats.items()}
    json.dump(stats, open("data/clean/_dedup_stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
