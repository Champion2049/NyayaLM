"""Peak VRAM and speed of the real training step for a config (about 1 minute on the GPU).

  python tests/mem_probe.py config/pretrain.yaml [micro_steps]
Runs `micro_steps` forward/backward passes on real data plus one optimiser step, exactly as train.py does.
"""
import os, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data_loader import MixtureLoader  # noqa: E402
from model import Config, NyayaLM  # noqa: E402
from train import load_config  # noqa: E402

cfg = load_config(sys.argv[1])
n_micro = int(sys.argv[2]) if len(sys.argv) > 2 else 24
t = cfg["train"]
torch.backends.cuda.matmul.allow_tf32 = True
model = NyayaLM(Config.from_dict(cfg["model"])).cuda()
opt = torch.optim.AdamW(model.optimizer_groups(0.1), lr=1e-4, betas=(0.9, 0.95), fused=True)
ld = MixtureLoader(cfg["data"]["sources"], t["seq_len"], t["micro_batch"], n_micro, t["seed"])
b, _ = ld.step_batches(0)
b = b.cuda()
times = []
for m in range(n_micro):
    torch.cuda.synchronize(); t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = model(b[m, :, :-1], targets=b[m, :, 1:])
    loss.backward()
    torch.cuda.synchronize(); times.append(time.time() - t0)
opt.step(); opt.zero_grad(set_to_none=True)
torch.cuda.synchronize()
steady = sorted(times[4:])[len(times[4:]) // 2]
tok = t["micro_batch"] * t["seq_len"]
print(f"params {model.num_params() / 1e6:.1f}M | micro {t['micro_batch']}x{t['seq_len']} | "
      f"peak allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB | reserved {torch.cuda.max_memory_reserved() / 1e9:.2f} GB | "
      f"{tok / steady / 1e3:.1f}k tok/s (median micro-step {steady * 1e3:.0f} ms)")
