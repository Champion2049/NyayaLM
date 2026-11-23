"""Tokenise data/final/*.jsonl into flat uint16 memmaps in data/tokens/ (PLAN.md section 5).

Each document is followed by <|endoftext|> (id 0). Writes data/tokens/{name}.bin and data/tokens/meta.json
with exact token counts, document counts and the tokenizer used.
"""
import json, os, time
import numpy as np
from tokenizers import Tokenizer

TOK = "tokenizer/nyaya_bpe_32k.json"
EOT = 0
SPLITS = {"web_train": "web_train", "sc_train": "sc_train", "hc_train": "hc_train",
          "val_web": "val_web", "val_legal": "val_legal"}
BATCH = 2000


def batches(path):
    buf = []
    for line in open(path, encoding="utf-8"):
        buf.append(json.loads(line)["text"])
        if len(buf) == BATCH:
            yield buf
            buf = []
    if buf:
        yield buf


def main():
    tok = Tokenizer.from_file(TOK)
    assert tok.get_vocab_size() <= 65535
    os.makedirs("data/tokens", exist_ok=True)
    meta = {"tokenizer": TOK, "vocab_size": tok.get_vocab_size(), "eot_id": EOT, "dtype": "uint16", "splits": {}}
    for name, src in SPLITS.items():
        t0, n_tok, n_doc = time.time(), 0, 0
        out_path = f"data/tokens/{name}.bin"
        with open(out_path + ".part", "wb") as out:
            for docs in batches(f"data/final/{src}.jsonl"):
                for e in tok.encode_batch(docs):
                    ids = np.asarray(e.ids + [EOT], dtype=np.uint16)
                    out.write(ids.tobytes())
                    n_tok += len(ids)
                n_doc += len(docs)
        os.replace(out_path + ".part", out_path)
        meta["splits"][name] = {"tokens": n_tok, "docs": n_doc}
        print(f"{name}: {n_doc:,} docs, {n_tok:,} tokens, {time.time()-t0:.0f}s", flush=True)
        json.dump(meta, open("data/tokens/meta.json", "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
