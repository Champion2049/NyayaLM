"""Gate 3 overfit test (PLAN.md 6.2): the full ~110M model must memorise one batch of real legal text.

One batch of 8 x 256 tokens from sc_train.bin, 300 AdamW steps, bf16 autocast. Pass: final loss < 0.1.
Run: python tests/overfit_gpu.py   (uses the GPU for about a minute)
"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from model import Config, NyayaLM  # noqa: E402

torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"
data = np.memmap("data/tokens/sc_train.bin", dtype=np.uint16, mode="r")
rng = np.random.default_rng(1337)
starts = rng.integers(0, len(data) - 257, 8)
batch = torch.from_numpy(np.stack([data[s:s + 257].astype(np.int64) for s in starts])).to(dev)
x, y = batch[:, :-1], batch[:, 1:]

model = NyayaLM(Config()).to(dev)
opt = torch.optim.AdamW(model.optimizer_groups(0.0), lr=1e-3, betas=(0.9, 0.95), fused=True)
log, t0 = [], time.time()
for step in range(300):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = model(x, targets=y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    if step % 25 == 0 or step == 299:
        log.append((step, round(loss.item(), 4)))
        print(f"step {step:3d}  loss {loss.item():.4f}", flush=True)
final = log[-1][1]
result = {"params": model.num_params(), "first_loss": log[0][1], "final_loss": final, "passed": final < 0.1,
          "seconds": round(time.time() - t0, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
          "curve": log}
os.makedirs("runs", exist_ok=True)
json.dump(result, open("runs/overfit_test.json", "w"), indent=1)
print(json.dumps({k: v for k, v in result.items() if k != "curve"}))
sys.exit(0 if result["passed"] else 1)
