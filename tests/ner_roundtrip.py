"""Upper bound of the NER token scheme: gold spans -> BPE token BIO tags -> spans, scored with strict macro-F1.
If this is far below 100, the tagging/decoding loses entities before any model is involved."""
import os, sys, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "tasks"))
import common as C  # noqa: E402
import finetune as FT  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

r = types.SimpleNamespace(tok=Tokenizer.from_file("tokenizer/nyaya_bpe_32k.json"))
docs = [d for k in (1, 2, 3) for d in C.ner_fold(k) if d["text"].strip()]
gold, pred = [], []
for d in docs:
    spans = set()
    for ids, core, tags in FT.ner_chunks(r, d):
        spans |= FT.ner_decode(d["text"], list(core), tags)
    gold.append(C.gold_spans(d)); pred.append(spans)
res = C.ner_strict_f1(gold, pred)
print(f"round-trip strict macro-F1 {res['macro_f1']:.2f}, micro {res['micro_f1']:.2f}")
print(res["per_label"])
