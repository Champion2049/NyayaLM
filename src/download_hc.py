"""Sample High Court judgment PDFs across courts and years, extract clean text, stop at a word budget.

The full dataset is 1.25 TiB, so instead of whole tars this reads each bench's tar index (file names only),
samples a fraction of files, and fetches those PDFs individually from data/pdf/. Sampling across every
court and year keeps the corpus diverse.

Resumable: already-written ids are skipped. Candidate list is cached in data/raw/hc_candidates.json.
Usage: python src/download_hc.py --words 330000000 [--frac 0.06] [--years 2015-2026] [--limit N]
"""
import argparse, json, os, random, re, time, glob
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from s3util import HC_BUCKET, client, list_keys
from extract import _worker

OUT = "data/text/hc"
CANDS = "data/raw/hc_candidates.json"
s3 = client()


def build_candidates(years, frac, seed):
    rng = random.Random(seed)
    cands = []
    for yr in years:
        for key, _ in list_keys(HC_BUCKET, f"data/tar/year={yr}/"):
            if not key.endswith(".index.json"):
                continue
            m = re.search(r"year=(\d+)/court=([^/]+)/bench=([^/]+)/", key)
            idx = json.loads(s3.get_object(Bucket=HC_BUCKET, Key=key)["Body"].read())
            files = [f for p in idx.get("parts", []) for f in p.get("files", []) if f.lower().endswith(".pdf")]
            k = max(1, round(len(files) * frac)) if files else 0
            for f in rng.sample(files, min(k, len(files))):
                cands.append([m.group(1), m.group(2), m.group(3), f])
        print(f"year {yr}: {len(cands):,} candidates so far", flush=True)
    rng.shuffle(cands)
    return cands


def fetch(c):
    yr, court, bench, f = c
    key = f"data/pdf/year={yr}/court={court}/bench={bench}/{f}"
    for attempt in range(4):
        try:
            return c, s3.get_object(Bucket=HC_BUCKET, Key=key)["Body"].read()
        except Exception:
            time.sleep(2 ** attempt)
    return c, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, required=True)
    ap.add_argument("--frac", type=float, default=0.06)
    ap.add_argument("--years", default="2015-2026")
    ap.add_argument("--limit", type=int, default=0, help="stop after N candidates (pilot runs)")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    y0, y1 = map(int, a.years.split("-"))
    if os.path.exists(CANDS):
        cands = json.load(open(CANDS))
    else:
        cands = build_candidates(range(y0, y1 + 1), a.frac, a.seed)
        json.dump(cands, open(CANDS, "w"))
    print(f"{len(cands):,} candidates", flush=True)

    done, words = set(), 0
    for fn in glob.glob(os.path.join(OUT, "*.jsonl")):
        for line in open(fn, encoding="utf-8"):
            d = json.loads(line)
            words += d["words"]
        done |= set(open(fn.replace(".jsonl", ".ids"), encoding="utf-8").read().split()) if os.path.exists(fn.replace(".jsonl", ".ids")) else set()
    stats_path = os.path.join(OUT, "_stats.json")
    stats = Counter(json.load(open(stats_path))) if os.path.exists(stats_path) else Counter()
    todo = [c for c in cands if "/".join(c) not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"resuming with {words:,} words, {len(todo):,} to go", flush=True)

    shard = len(glob.glob(os.path.join(OUT, "*.jsonl")))
    out = open(os.path.join(OUT, f"shard_{shard:04d}.jsonl"), "w", encoding="utf-8")
    ids = open(os.path.join(OUT, f"shard_{shard:04d}.ids"), "w", encoding="utf-8")
    chunk = 2000
    t0 = time.time()
    with Pool(a.workers) as pool, ThreadPoolExecutor(a.threads) as tp:
        for i in range(0, len(todo), chunk):
            batch = list(tp.map(fetch, todo[i:i + chunk]))
            items = [("/".join(c), b) for c, b in batch if b]
            stats["fetch_failed"] += len(batch) - len(items)
            for name, text, reason in pool.imap_unordered(_worker, items, chunksize=8):
                stats[reason or "ok"] += 1
                ids.write(name + "\n")
                if text:
                    yr, court, bench, f = name.split("/")
                    n = len(text.split())
                    words += n
                    out.write(json.dumps({"id": f"hc/{name}", "source": "hc", "court": court, "year": int(yr),
                                          "words": n, "text": text}, ensure_ascii=False) + "\n")
            out.flush(); ids.flush()
            stats["words"] = words
            json.dump(stats, open(stats_path, "w"), indent=1)
            rate = (i + len(batch)) / (time.time() - t0)
            print(f"{i+len(batch):,}/{len(todo):,} pdfs  {dict(stats)}  {rate:.0f} pdf/s", flush=True)
            if words >= a.words:
                print("word budget reached", flush=True)
                break
    out.close(); ids.close()


if __name__ == "__main__":
    main()
