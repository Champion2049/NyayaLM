"""Gate 2 checks: round-trip on 1,000 docs, fertility per source, and how legal terms tokenize."""
import json, random, sys, unicodedata
from tokenizers import Tokenizer

path_tok = sys.argv[1] if len(sys.argv) > 1 else "tokenizer/nyaya_bpe_32k.json"
tok = Tokenizer.from_file(path_tok)
random.seed(0)
report = {}
for name, path in [("legal", "data/final/val_legal.jsonl"), ("web", "data/final/val_web.jsonl")]:
    docs = [json.loads(l)["text"] for l in open(path, encoding="utf-8")]
    docs = random.sample(docs, 500)
    enc = tok.encode_batch(docs)
    bad = sum(tok.decode(e.ids) != unicodedata.normalize("NFKC", d) for e, d in zip(enc, docs))
    words = sum(len(d.split()) for d in docs)
    toks = sum(len(e.ids) for e in enc)
    report[name] = {"docs": len(docs), "roundtrip_failures": bad, "tokens_per_word": round(toks / words, 3)}
print(json.dumps(report, indent=1))
terms = ["Section", " Section", " appellant", " respondent", " Hon'ble", " IPC", " Cr.P.C.", " petitioner",
         " judgment", " learned counsel", " Article 226", " Section 302", " anticipatory bail", " quashed",
         " mandamus", " sub-section", " aforesaid", " hereinafter"]
for t in terms:
    e = tok.encode(t)
    print(f"{t!r:24} -> {e.tokens}")
json.dump(report, open(path_tok.replace(".json", "_check.json"), "w"), indent=1)
