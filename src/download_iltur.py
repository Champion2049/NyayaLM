"""Download the IL-TUR tasks NyayaLM uses (rr, lner, lsi, summ) to data/raw/iltur, retrying transient errors.

BAIL (Hindi, ~500 MB) and CJPE (outcome prediction) are excluded on purpose; see PLAN.md 9.5.
"""
import os, time
from huggingface_hub import snapshot_download

TASKS = ["rr", "lner", "lsi", "summ"]
for attempt in range(6):
    try:
        p = snapshot_download("Exploration-Lab/IL-TUR", repo_type="dataset", local_dir="data/raw/iltur",
                              allow_patterns=["README.md"] + [f"{t}/*" for t in TASKS], max_workers=4)
        break
    except Exception as e:
        print(f"attempt {attempt + 1} failed: {type(e).__name__}: {str(e)[:150]}", flush=True)
        time.sleep(20 * (attempt + 1))
else:
    raise SystemExit("IL-TUR download failed after 6 attempts")
for t in TASKS:
    d = os.path.join(p, t)
    files = sorted(os.listdir(d)) if os.path.isdir(d) else []
    print(t, [(f, round(os.path.getsize(os.path.join(d, f)) / 1e6, 1)) for f in files])
