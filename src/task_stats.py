"""Token-length statistics for the downstream tasks, in our tokenizer. Writes data/tasks/task_stats.json."""
import json, os
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer/nyaya_bpe_32k.json")
R = "data/raw/iltur"


def lens(texts):
    return np.array([len(e.ids) for e in tok.encode_batch(texts)])


def pct(a):
    return {k: int(np.percentile(a, p)) for k, p in (("p50", 50), ("p90", 90), ("p99", 99))} | {"mean": int(a.mean()), "max": int(a.max())}


out = {}
rr = pq.read_table(f"{R}/rr/CL_train-00000-of-00001.parquet").to_pylist() + pq.read_table(f"{R}/rr/IT_train-00000-of-00001.parquet").to_pylist()
sents = [s for d in rr for s in d["text"]]
labels = [l for d in rr for l in d["labels"]]
out["rr"] = {"train_docs": len(rr), "train_sents": len(sents), "sent_tokens": pct(lens(sents)),
             "label_counts": np.bincount(labels, minlength=13).tolist()}
ner = [r for f in (1, 2, 3) for r in pq.read_table(f"{R}/lner/fold_{f}-00000-of-00001.parquet").to_pylist()]
out["lner"] = {"docs": len(ner), "doc_tokens": pct(lens([d["text"] for d in ner])),
               "spans": int(sum(len(d["spans"]) for d in ner)),
               "label_counts": np.bincount([s["label"] for d in ner for s in d["spans"]], minlength=12).tolist()}
lsi = pq.read_table(f"{R}/lsi/train-00000-of-00001.parquet").to_pylist()
L = lens([" ".join(d["text"]) for d in lsi])
nlab = np.bincount([l for d in lsi for l in d["labels"]], minlength=100)
out["lsi"] = {"train_docs": len(lsi), "fact_tokens": pct(L), "over_1024": float((L > 1024).mean()),
              "over_2048": float((L > 2048).mean()), "labels_per_doc": float(np.mean([len(d["labels"]) for d in lsi])),
              "label_freq_min": int(nlab.min()), "label_freq_max": int(nlab.max())}
sm = pq.read_table(f"{R}/summ/train-00000-of-00001.parquet").to_pylist()
out["summ"] = {"train_docs": len(sm), "doc_tokens": pct(lens([" ".join(d["document"]) for d in sm])),
               "summary_tokens": pct(lens([" ".join(d["summary"]) for d in sm])),
               "summary_words": pct(np.array([len(" ".join(d["summary"]).split()) for d in sm]))}
os.makedirs("data/tasks", exist_ok=True)
json.dump(out, open("data/tasks/task_stats.json", "w"), indent=1)
print(json.dumps(out, indent=1))
