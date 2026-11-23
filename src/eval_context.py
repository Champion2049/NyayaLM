"""Gate 5 (PLAN.md 8): loss on 2,048-token legal windows, split into positions 0-1,023 and 1,024-2,047.
The extended model passes if the second half is no worse than the first (more context should help, not hurt).

  python src/eval_context.py runs/export/nyayalm-110m.pt runs/export/nyayalm-110m-2k.pt [--windows 300]
A 1,024-token model is evaluated with its RoPE tables stretched to 2,048 and no training, for comparison.
"""
import argparse, json, math, os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import val_windows  # noqa: E402
from model import Config, NyayaLM  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ckpts", nargs="+")
ap.add_argument("--windows", type=int, default=300)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
W = val_windows("data/tokens/val_legal.bin", 2048, a.windows * 2048)
out = {}
for path in a.ckpts:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = NyayaLM(Config.from_dict(ck["config"]["model"]))
    m.load_state_dict(ck["model"])
    trained_ctx = m.cfg.max_seq_len
    if trained_ctx < 2048:
        m.extend_context(2048)
    m = m.to(a.device).eval()
    tot = torch.zeros(2048, dtype=torch.float64)
    with torch.no_grad():
        for i in range(0, len(W), 4):
            b = W[i:i + 4].to(a.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device == "cuda"):
                logits, _ = m(b[:, :-1])
            nll = F.cross_entropy(logits.float().transpose(1, 2), b[:, 1:], reduction="none")   # (B, T)
            tot += nll.sum(0).double().cpu()
    per_pos = tot / len(W)
    first, second = per_pos[:1024].mean().item(), per_pos[1024:].mean().item()
    out[path] = {"trained_ctx": trained_ctx, "loss_0_1023": round(first, 4), "loss_1024_2047": round(second, 4),
                 "ppl_0_1023": round(math.exp(first), 2), "ppl_1024_2047": round(math.exp(second), 2),
                 "passes_gate5": second <= first}
    print(path, out[path], flush=True)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/context_extension.json", "w"), indent=1)
