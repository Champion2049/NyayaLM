"""Download Supreme Court English judgments year by year, extract clean text, delete the tars.

Resumable: finished tars are recorded in data/text/sc/_done.txt.
Usage: python src/download_sc.py [--years 1950-2025] [--workers 14] [--keep-tars]
"""
import argparse, json, os, re, tarfile, time
from collections import Counter
from multiprocessing import Pool
from s3util import SC_BUCKET, list_keys, download
from extract import _worker

OUT = "data/text/sc"
RAW = "data/raw/sc"


def pdf_stream(tar_path):
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if m.isfile() and m.name.lower().endswith(".pdf"):
                yield m.name, tf.extractfile(m).read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="1950-2026")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--keep-tars", action="store_true")
    a = ap.parse_args()
    y0, y1 = map(int, a.years.split("-"))
    os.makedirs(OUT, exist_ok=True)
    os.makedirs("data/raw/sc/metadata", exist_ok=True)
    for key, _ in list_keys(SC_BUCKET, "metadata/parquet/"):
        if key.endswith(".parquet"):
            yr = re.search(r"year=(\d+)", key).group(1)
            download(SC_BUCKET, key, f"data/raw/sc/metadata/{yr}.parquet")

    done_path = os.path.join(OUT, "_done.txt")
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    stats_path = os.path.join(OUT, "_stats.json")
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}

    years = sorted(int(re.search(r"year=(\d+)", p).group(1)) for p, _ in list_keys(SC_BUCKET, "data/tar/", "/"))
    with Pool(a.workers) as pool:
        for yr in years:
            if not (y0 <= yr <= y1):
                continue
            tars = [k for k, _ in list_keys(SC_BUCKET, f"data/tar/year={yr}/english/") if k.endswith(".tar")]
            for key in tars:
                if key in done:
                    continue
                t0 = time.time()
                local = os.path.join(RAW, str(yr), os.path.basename(key))
                download(SC_BUCKET, key, local)
                c, words = Counter(), 0
                with open(os.path.join(OUT, f"{yr}.jsonl"), "a", encoding="utf-8") as f:
                    for name, text, reason in pool.imap_unordered(_worker, pdf_stream(local), chunksize=4):
                        c[reason or "ok"] += 1
                        if text:
                            n = len(text.split())
                            words += n
                            f.write(json.dumps({"id": f"sc/{yr}/{os.path.basename(name)}", "source": "sc",
                                                "court": "SC", "year": yr, "words": n, "text": text},
                                               ensure_ascii=False) + "\n")
                s = stats.setdefault(str(yr), {"words": 0})
                s["words"] += words
                for k, v in c.items():
                    s[k] = s.get(k, 0) + v
                json.dump(stats, open(stats_path, "w"), indent=1)
                with open(done_path, "a") as f:
                    f.write(key + "\n")
                done.add(key)
                if not a.keep_tars:
                    os.remove(local)
                print(f"{yr} {os.path.basename(key)}: {dict(c)} words={words:,} {time.time()-t0:.0f}s", flush=True)
    tot = Counter()
    for s in stats.values():
        tot.update(s)
    print("TOTAL", dict(tot))


if __name__ == "__main__":
    main()
