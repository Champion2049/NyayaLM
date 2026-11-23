"""NyayaLM pretraining (PLAN.md section 7).

  python src/train.py --config config/pretrain.yaml --run runs/pretrain            # fresh run
  python src/train.py --config config/pretrain.yaml --run runs/pretrain --resume   # continue from last checkpoint

Pause safely at any time: create an empty file named STOP in the run folder (or press Ctrl+C). The current step
finishes, a checkpoint is written and the process exits. Resume later with --resume.

Every 10 steps: train loss, lr, grad norm, tokens/s, VRAM -> log.csv and TensorBoard (runs/<run>/tb).
Every eval_every steps: val_web and val_legal loss -> eval.csv, three samples -> samples.jsonl.
Every ckpt_every steps: checkpoint (model, optimiser, step, RNG states, config). Keeps the last keep_last plus
best.pt (lowest val_legal). Checkpoints are written to a temp file and renamed, so a crash can't corrupt one.
"""
import argparse
import copy
import csv
import json
import math
import os
import random
import re
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import MixtureLoader, val_windows  # noqa: E402
from model import Config, NyayaLM  # noqa: E402

LOG_EVERY = 10


# ---------------------------------------------------------------- config

def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path):
    """YAML config. A config may say `inherit: other.yaml` (relative to itself) and override only some keys."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "inherit" in cfg:
        base = load_config(os.path.join(os.path.dirname(path), cfg.pop("inherit")))
        cfg = _merge(base, cfg)
    return cfg


def lr_at(step, t):
    """Linear warmup to lr_peak, then cosine decay to lr_min at max_steps."""
    peak, low, warm, total = t["lr_peak"], t["lr_min"], t["warmup_steps"], t["max_steps"]
    if step < warm:
        return peak * (step + 1) / warm
    p = min(1.0, (step - warm) / max(1, total - warm))
    return low + 0.5 * (peak - low) * (1 + math.cos(math.pi * p))


# ---------------------------------------------------------------- checkpoints

def _ckpt_steps(run_dir):
    found = []
    for name in os.listdir(run_dir) if os.path.isdir(run_dir) else []:
        m = re.fullmatch(r"step_(\d+)\.pt", name)
        if m:
            found.append(int(m.group(1)))
    return sorted(found)


def save_checkpoint(run_dir, state, keep_last, is_best):
    path = os.path.join(run_dir, f"step_{state['step']:06d}.pt")
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)
    if is_best:
        best = os.path.join(run_dir, "best.pt")
        if os.path.exists(best):
            os.remove(best)
        try:
            os.link(path, best)          # same file on disk, no extra space or write time
        except OSError:
            import shutil
            shutil.copyfile(path, best)
    for s in _ckpt_steps(run_dir)[:-keep_last]:
        os.remove(os.path.join(run_dir, f"step_{s:06d}.pt"))
    return path


def _rng_state():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(s):
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def _truncate_csv(path, last_step):
    """On resume, drop log rows written after the checkpoint we are restarting from."""
    if not os.path.exists(path):
        return
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    keep = rows[:1] + [r for r in rows[1:] if r and int(r[0]) <= last_step]
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(keep)


# ---------------------------------------------------------------- eval and samples

@torch.no_grad()
def evaluate(model, windows, micro_batch, device, amp):
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(windows), micro_batch):
        b = windows[i:i + micro_batch].to(device)
        with amp():
            _, loss = model(b[:, :-1], targets=b[:, 1:])
        total += loss.item() * len(b)
        n += len(b)
    model.train()
    return total / n


def samples(model, tokenizer, prompts, device, max_new=80):
    """Sampled continuations of fixed prompts. RNG state is forked so sampling never changes the training run."""
    outs = []
    devs = [torch.cuda.current_device()] if str(device).startswith("cuda") else []
    with torch.random.fork_rng(devices=devs):
        torch.manual_seed(0)
        for p in prompts:
            ids = torch.tensor([tokenizer.encode(p).ids], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16) if devs else nullcontext():
                new = model.generate(ids, max_new_tokens=max_new)
            outs.append(p + tokenizer.decode(new[0].tolist()))
    model.train()
    return outs


# ---------------------------------------------------------------- training

class _Csv:
    def __init__(self, path, header):
        new = not os.path.exists(path)
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(header)

    def row(self, r):
        self.w.writerow(r)
        self.f.flush()

    def close(self):
        self.f.close()


def train(cfg, run_dir, resume=False, stop_after=None, device=None, data_offset=None, lr_peak=None,
          log=print, tensorboard=True):
    """Run (or continue) pretraining. stop_after: exit after this many steps without saving, which is how the
    tests simulate a crash. Returns the number of completed steps."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(run_dir, exist_ok=True)
    start, best, ckpt = 0, float("inf"), None
    if resume:
        steps = _ckpt_steps(run_dir)
        if not steps:
            raise SystemExit(f"--resume: no checkpoint in {run_dir}")
        # weights_only=False because the checkpoint holds NumPy/Python RNG state. Only load checkpoints you wrote.
        ckpt = torch.load(os.path.join(run_dir, f"step_{steps[-1]:06d}.pt"), map_location="cpu", weights_only=False)
        cfg, start, best = ckpt["config"], ckpt["step"], ckpt["best_val_legal"]
        log(f"resuming from step {start} (best val_legal {best:.4f})")
    cfg = copy.deepcopy(cfg)
    t = cfg["train"]
    if data_offset is not None:
        t["data_offset"] = data_offset
    if lr_peak is not None:
        t["lr_peak"] = lr_peak
    t.setdefault("data_offset", 0)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)

    torch.manual_seed(t["seed"])
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model = NyayaLM(Config.from_dict(cfg["model"])).to(device)
    fused = device.startswith("cuda")
    opt = torch.optim.AdamW(model.optimizer_groups(t["weight_decay"]), lr=t["lr_peak"],
                            betas=tuple(t["betas"]), eps=1e-8, fused=fused)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        _set_rng_state(ckpt["rng"])
        del ckpt
    elif t.get("init_from"):
        # Continued training (e.g. context extension, PLAN.md 8): start from another run's weights with a fresh
        # optimiser. RoPE tables are buffers built from max_seq_len, so a longer context needs no weight changes.
        init = torch.load(t["init_from"], map_location="cpu", weights_only=False)  # our own checkpoint
        model.load_state_dict(init["model"])
        log(f"initialised weights from {t['init_from']} (step {init.get('step')})")
        del init
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.startswith("cuda") else nullcontext

    srcs = cfg["data"]["sources"]
    loader = MixtureLoader(srcs, t["seq_len"], t["micro_batch"], t["grad_accum"], t["seed"])
    val = {k: val_windows(p, t["seq_len"], t["eval_tokens"]) for k, p in cfg["data"]["val"].items()}
    prompts = t.get("sample_prompts", [])
    tokenizer = None
    if prompts:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(cfg["tokenizer"])

    for name in ("log.csv", "eval.csv"):
        _truncate_csv(os.path.join(run_dir, name), start)
    train_csv = _Csv(os.path.join(run_dir, "log.csv"),
                     ["step", "loss", "lr", "grad_norm", "tok_per_s", "vram_gb"] + [f"frac_{n}" for n in srcs])
    eval_csv = _Csv(os.path.join(run_dir, "eval.csv"), ["step"] + [f"val_{k}" for k in val])
    tb = None
    if tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(os.path.join(run_dir, "tb"), purge_step=start + 1)

    tokens_per_step = t["micro_batch"] * t["seq_len"] * t["grad_accum"]
    stop_file = os.path.join(run_dir, "STOP")
    if os.path.exists(stop_file):  # left over from an earlier pause
        os.remove(stop_file)
    n_params = model.num_params()
    log(f"model {n_params / 1e6:.1f}M params | {tokens_per_step:,} tokens/step | steps {start}->{t['max_steps']} "
        f"| device {device}")

    def state(completed):
        return {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": completed,
                "best_val_legal": best, "config": cfg, "rng": _rng_state()}

    model.train()
    done_here, completed = 0, start
    loss_acc, frac_acc, n_acc = 0.0, {n: 0 for n in srcs}, 0
    t_last = time.time()
    batches = loader.iterate(start, device, data_offset=t["data_offset"])
    try:
        for step, xs, ys, counts in batches:
            if step >= t["max_steps"]:
                break
            lr = lr_at(step, t)
            for g in opt.param_groups:
                g["lr"] = lr
            step_loss = torch.zeros((), device=device)
            for m in range(t["grad_accum"]):
                with amp():
                    _, loss = model(xs[m], targets=ys[m])
                (loss / t["grad_accum"]).backward()
                step_loss += loss.detach()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            completed = step + 1
            done_here += 1

            loss_v = step_loss.item() / t["grad_accum"]
            if not math.isfinite(loss_v):
                raise SystemExit(f"loss is {loss_v} at step {step}; stopping without saving (see PLAN.md 7.6)")
            loss_acc += loss_v
            n_acc += 1
            for k, v in counts.items():
                frac_acc[k] += v

            if completed % LOG_EVERY == 0 or completed == t["max_steps"]:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                    vram = torch.cuda.max_memory_allocated() / 1e9
                    torch.cuda.reset_peak_memory_stats()
                else:
                    vram = 0.0
                dt = time.time() - t_last
                tok_s = n_acc * tokens_per_step / dt
                avg = loss_acc / n_acc
                seqs = sum(frac_acc.values())
                fr = [frac_acc[n] / seqs for n in srcs]
                train_csv.row([completed, f"{avg:.4f}", f"{lr:.3e}", f"{float(gnorm):.3f}", f"{tok_s:.0f}",
                               f"{vram:.2f}"] + [f"{x:.3f}" for x in fr])
                if tb:
                    tb.add_scalar("train/loss", avg, completed)
                    tb.add_scalar("train/lr", lr, completed)
                    tb.add_scalar("train/grad_norm", float(gnorm), completed)
                    tb.add_scalar("perf/tokens_per_s", tok_s, completed)
                    tb.add_scalar("perf/vram_gb", vram, completed)
                eta_h = (t["max_steps"] - completed) * tokens_per_step / max(tok_s, 1) / 3600
                log(f"step {completed:5d}/{t['max_steps']} | loss {avg:.4f} | lr {lr:.2e} | gnorm {float(gnorm):.2f}"
                    f" | {tok_s / 1e3:.1f}k tok/s | {vram:.1f} GB | eta {eta_h:.1f} h")
                loss_acc, frac_acc, n_acc, t_last = 0.0, {n: 0 for n in srcs}, 0, time.time()

            is_eval = completed % t["eval_every"] == 0 or completed == t["max_steps"]
            if is_eval:
                t0 = time.time()
                res = {k: evaluate(model, w, t["micro_batch"], device, amp) for k, w in val.items()}
                eval_csv.row([completed] + [f"{res[k]:.4f}" for k in val])
                if tb:
                    for k, v in res.items():
                        tb.add_scalar(f"val/{k}", v, completed)
                log("eval " + " | ".join(f"val_{k} {v:.4f}" for k, v in res.items()) + f" ({time.time() - t0:.0f}s)")
                if tokenizer is not None:
                    texts = samples(model, tokenizer, prompts, device)
                    with open(os.path.join(run_dir, "samples.jsonl"), "a", encoding="utf-8") as f:
                        f.write(json.dumps({"step": completed, "samples": texts}, ensure_ascii=False) + "\n")
                    log("sample: " + texts[0][:200].replace("\n", " "))
                t_last += time.time() - t0  # keep eval time out of tokens/s
            is_best = is_eval and "legal" in res and res["legal"] < best
            if is_best:
                best = res["legal"]
            stop_now = os.path.exists(stop_file)
            if completed % t["ckpt_every"] == 0 or completed == t["max_steps"] or stop_now:
                p = save_checkpoint(run_dir, state(completed), t["keep_last"], is_best)
                log(f"checkpoint {p}")
            if stop_now:
                os.remove(stop_file)
                log(f"STOP file found: paused after step {completed}. Resume with --resume.")
                break
            if stop_after is not None and done_here >= stop_after:
                break
    except KeyboardInterrupt:
        if completed > start:
            p = save_checkpoint(run_dir, state(completed), t["keep_last"], False)
            log(f"interrupted: saved {p}. Resume with --resume.")
    finally:
        batches.close()
        train_csv.close()
        eval_csv.close()
        if tb:
            tb.close()
    return completed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/pretrain.yaml")
    ap.add_argument("--run", required=True, help="run folder, e.g. runs/pretrain")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data-offset", type=int, help="skip ahead in the data order (loss-spike recovery)")
    ap.add_argument("--lr-peak", type=float, help="override the peak learning rate (loss-spike recovery)")
    a = ap.parse_args()
    cfg = None if a.resume else load_config(a.config)
    train(cfg, a.run, resume=a.resume, data_offset=a.data_offset, lr_peak=a.lr_peak)


if __name__ == "__main__":
    main()
