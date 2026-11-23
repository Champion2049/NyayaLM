"""Download FineWeb-Edu (sample-10BT) parquet shards until a word budget is reached.

Writes data/text/web/shard_XXXX.jsonl. 1.2B tokens at ~1.3 tokens/word for web text is about 0.92B words.
Usage: python src/download_web.py [--words 920000000]
"""
import argparse, json, os
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO = "HuggingFaceFW/fineweb-edu"
OUT = "data/text/web"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=920_000_000)
    ap.add_argument("--min-score", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.startswith("sample/10BT/") and f.endswith(".parquet"))
    print(len(files), "parquet files in sample-10BT")
    total, shard, shard_bytes, n_docs = 0, 0, 0, 0
    out = open(os.path.join(OUT, f"shard_{shard:04d}.jsonl"), "w", encoding="utf-8")
    for fn in files:
        local = hf_hub_download(REPO, fn, repo_type="dataset", local_dir="data/raw/web")
        pf = pq.ParquetFile(local)
        for batch in pf.iter_batches(batch_size=4096, columns=["id", "text", "int_score"]):
            for doc_id, text, score in zip(*(batch.column(c).to_pylist() for c in ("id", "text", "int_score"))):
                if score < a.min_score:
                    continue
                n = len(text.split())
                line = json.dumps({"id": f"web/{doc_id}", "source": "web", "words": n, "text": text}, ensure_ascii=False) + "\n"
                out.write(line)
                total += n; n_docs += 1; shard_bytes += len(line)
                if shard_bytes > 100_000_000:
                    out.close(); shard += 1; shard_bytes = 0
                    out = open(os.path.join(OUT, f"shard_{shard:04d}.jsonl"), "w", encoding="utf-8")
                if total >= a.words:
                    break
            if total >= a.words:
                break
        pf.close()  # Windows won't delete a file that's still open
        del pf
        os.remove(local)  # keep only the extracted text
        print(f"{fn}: docs={n_docs:,} words={total:,}", flush=True)
        if total >= a.words:
            break
    out.close()
    json.dump({"docs": n_docs, "words": total}, open(os.path.join(OUT, "_stats.json"), "w"))
    print("DONE", n_docs, total)


if __name__ == "__main__":
    main()
