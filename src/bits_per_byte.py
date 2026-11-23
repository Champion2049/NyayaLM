"""Bytes per token on the validation sets, and val loss converted to bits per byte (tokenizer-independent).
  python src/bits_per_byte.py runs/pretrain/eval.csv
bits/byte = (loss in nats/token) / ln 2 / (UTF-8 bytes per token). Uses the same evenly spaced windows as train.py.
"""
import csv, math, os, sys
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import val_windows  # noqa: E402

tok = Tokenizer.from_file("tokenizer/nyaya_bpe_32k.json")
last = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))[-1]
for name, path in (("web", "data/tokens/val_web.bin"), ("legal", "data/tokens/val_legal.bin")):
    w = val_windows(path, 1024, 2_000_000)[:, 1:]          # the predicted targets
    n_tok = w.numel()
    n_bytes = sum(len(tok.decode(row.tolist(), skip_special_tokens=False).encode("utf-8")) for row in w)
    bpt = n_bytes / n_tok
    loss = float(last[f"val_{name}"])
    print(f"{name}: {bpt:.3f} bytes/token | val loss {loss:.4f} nats/token (step {last['step']}) "
          f"-> {loss / math.log(2) / bpt:.3f} bits/byte")
