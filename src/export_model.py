"""Strip a training checkpoint down to the model weights (440 MB instead of 1.3 GB) for the demo and fine-tuning.
  python src/export_model.py runs/pretrain/best.pt runs/export/nyayalm-110m.pt
"""
import os, sys
import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)  # our own checkpoint
out = {"model": ck["model"], "config": {"model": ck["config"]["model"], "tokenizer": ck["config"]["tokenizer"]},
       "step": ck["step"], "best_val_legal": ck.get("best_val_legal"), "source": os.path.basename(src)}
os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
torch.save(out, dst + ".tmp")
os.replace(dst + ".tmp", dst)
print(f"wrote {dst} ({os.path.getsize(dst) / 1e6:.0f} MB) from step {ck['step']}")
