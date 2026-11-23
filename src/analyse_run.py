"""Summarise a training run: spikes, smoothness, eval trend, throughput (PLAN.md Gate 4).
  python src/analyse_run.py runs/pretrain
A spike is a logged train loss more than `--spike` nats above the minimum of the previous 10 log points;
it is 'recovered' if the loss returns below that minimum + 0.02 within 100 steps.
"""
import argparse, csv, json, math, os

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--spike", type=float, default=0.15)
a = ap.parse_args()

rows = [r for r in csv.DictReader(open(os.path.join(a.run, "log.csv"), encoding="utf-8"))]
steps = [int(r["step"]) for r in rows]
loss = [float(r["loss"]) for r in rows]
gn = [float(r["grad_norm"]) for r in rows]
tps = [float(r["tok_per_s"]) for r in rows]
vram = [float(r["vram_gb"]) for r in rows]

spikes = []
for i in range(10, len(loss)):
    base = min(loss[i - 10:i])
    if loss[i] - base > a.spike:
        rec = next((steps[j] for j in range(i + 1, len(loss)) if steps[j] - steps[i] <= 100 and loss[j] < base + 0.02), None)
        spikes.append({"step": steps[i], "loss": loss[i], "prev_min": round(base, 4), "jump": round(loss[i] - base, 3),
                       "recovered_by": rec})

ev = list(csv.DictReader(open(os.path.join(a.run, "eval.csv"), encoding="utf-8")))
ev_rows = [{k: (int(v) if k == "step" else float(v)) for k, v in r.items()} for r in ev]
mono = all(ev_rows[i + 1][k] < ev_rows[i][k] for i in range(len(ev_rows) - 1) for k in ("val_web", "val_legal"))
last = ev_rows[-1]
out = {
    "logged_steps": steps[-1], "train_loss_first": loss[0], "train_loss_last": loss[-1],
    "max_grad_norm_after_warmup": max(g for s, g in zip(steps, gn) if s > 200),
    "spikes": spikes, "unrecovered_spikes": [s for s in spikes if s["recovered_by"] is None],
    "tok_per_s_median": sorted(tps)[len(tps) // 2], "vram_gb_max": max(vram),
    "eval_last": last, "eval_monotonic_decrease": mono,
    "legal_minus_web": round(last["val_legal"] - last["val_web"], 4),
    "ppl_web": round(math.exp(last["val_web"]), 2), "ppl_legal": round(math.exp(last["val_legal"]), 2),
    "eval_drop_last_3_intervals": {k: round(ev_rows[-4][k] - last[k], 4) for k in ("val_web", "val_legal")}
    if len(ev_rows) >= 4 else None,
}
print(json.dumps(out, indent=1))
