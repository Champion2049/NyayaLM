"""Print excerpts from random documents of a cleaned source, for the Gate 1 visual check.
Usage: python src/peek_sample.py data/clean/hc.jsonl 3"""
import json, random, sys

path, k = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
lines = open(path, encoding="utf-8").readlines()
random.seed(7)
for l in random.sample(lines, k):
    d = json.loads(l)
    t = d["text"]
    print("=" * 20, d["id"], d["words"], "words")
    print(t[:900])
    print("  [...]")
    print(t[len(t) // 2: len(t) // 2 + 500])
