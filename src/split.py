"""Hold out validation documents before tokenisation (PLAN.md 4.6) and write the final Phase 1 corpus.

data/decontam/{sc,hc,web}.jsonl -> data/final/{sc,hc,web}_train.jsonl, val_web.jsonl, val_legal.jsonl,
and data/stats.json, the Gate 1 summary.
"""
import json, os, random

random.seed(1337)
os.makedirs("data/final", exist_ok=True)
plan = {"web": 2000, "sc": 1000, "hc": 1000}
summary = {}
val_legal = open("data/final/val_legal.jsonl", "w", encoding="utf-8")
for src, k in plan.items():
    lines = open(f"data/decontam/{src}.jsonl", encoding="utf-8").readlines()
    idx = set(random.sample(range(len(lines)), min(k, len(lines))))
    val = val_legal if src != "web" else open("data/final/val_web.jsonl", "w", encoding="utf-8")
    tr_words = va_words = 0
    with open(f"data/final/{src}_train.jsonl", "w", encoding="utf-8") as tr:
        for i, l in enumerate(lines):
            w = json.loads(l)["words"]
            if i in idx:
                val.write(l); va_words += w
            else:
                tr.write(l); tr_words += w
    if src == "web":
        val.close()
    summary[src] = {"train_docs": len(lines) - len(idx), "val_docs": len(idx),
                    "train_words": tr_words, "val_words": va_words,
                    "est_train_tokens": int(tr_words * 1.35)}
    print(src, summary[src])
val_legal.close()

stats = {"split": summary}
for name, path in [("extraction_sc", "data/text/sc/_stats.json"), ("extraction_hc", "data/text/hc/_stats.json"),
                   ("extraction_web", "data/text/web/_stats.json"), ("dedup", "data/clean/_dedup_stats.json"),
                   ("decontamination", "data/decontam/_stats.json")]:
    if os.path.exists(path):
        stats[name] = json.load(open(path))
json.dump(stats, open("data/stats.json", "w"), indent=1)
print("wrote data/stats.json")
