"""Print OCR noise score percentiles per Supreme Court year, plus a sample text near the cut-off."""
import glob, json, sys
import numpy as np
from dedup import noise_score

cut = float(sys.argv[1]) if len(sys.argv) > 1 else 0.04
for fn in sorted(glob.glob("data/text/sc/*.jsonl")):
    docs = [json.loads(l) for l in open(fn, encoding="utf-8")]
    s = np.array([noise_score(d["text"]) for d in docs])
    print(fn[-10:-6], len(docs), "p50=%.3f p90=%.3f" % tuple(np.percentile(s, [50, 90])),
          "dropped@%.2f=%d%%" % (cut, 100 * (s > cut).mean()))
docs = [json.loads(l) for l in open(sorted(glob.glob("data/text/sc/*.jsonl"))[5], encoding="utf-8")]
near = sorted(docs, key=lambda d: abs(noise_score(d["text"]) - cut))[0]
print("--- sample with score", round(noise_score(near["text"]), 3))
print(near["text"][2000:3000])
