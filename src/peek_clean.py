"""Run extract_pdf on a few PDFs from a downloaded tar and print the cleaned output for a visual check."""
import sys, tarfile, random
from collections import Counter
from extract import extract_pdf

path = sys.argv[1]
k = int(sys.argv[2]) if len(sys.argv) > 2 else 40
with tarfile.open(path) as tf:
    ms = [m for m in tf.getmembers() if m.name.lower().endswith(".pdf")]
    random.seed(1)
    ms = random.sample(ms, min(k, len(ms)))
    reasons, shown = Counter(), 0
    for m in ms:
        text, reason = extract_pdf(tf.extractfile(m).read())
        reasons[reason or "ok"] += 1
        if text and shown < 1:
            shown += 1
            print("=" * 20, m.name, len(text.split()), "words")
            print(text[:2500])
            print(" ... ")
            print(text[-1200:])
    print(reasons)
