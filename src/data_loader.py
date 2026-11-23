"""Training and validation batches from uint16 token shards (PLAN.md 7.1).

Training: nanoGPT-style random windows. Each sequence picks a source with probability equal to its sampling
weight, then a uniform random offset in that source's memmap, and reads seq_len + 1 tokens. All windows for one
optimiser step come from an RNG seeded by (seed, data_step), so a resumed run sees exactly the same data.

Validation: a fixed set of windows spread evenly across the whole file (val_legal is Supreme Court followed by
High Court text, so the first N tokens alone would be all Supreme Court).
"""
import queue
import threading

import numpy as np
import torch


class MixtureLoader:
    def __init__(self, sources, seq_len, micro_batch, grad_accum, seed):
        """sources: {name: {"path": ..., "weight": ...}}. Weights are renormalised to sum to 1."""
        self.names = list(sources)
        self.data = [np.memmap(sources[n]["path"], dtype=np.uint16, mode="r") for n in self.names]
        w = np.array([float(sources[n]["weight"]) for n in self.names])
        self.weights = w / w.sum()
        self.seq_len, self.micro_batch, self.grad_accum, self.seed = seq_len, micro_batch, grad_accum, seed
        for n, d in zip(self.names, self.data):
            assert len(d) > seq_len + 1, f"source {n} is shorter than one window"

    def step_batches(self, data_step):
        """All micro-batches for one optimiser step: int64 tensor (grad_accum, micro_batch, seq_len + 1),
        plus how many sequences came from each source."""
        rng = np.random.default_rng([self.seed, data_step])
        n = self.grad_accum * self.micro_batch
        src = rng.choice(len(self.names), size=n, p=self.weights)
        out = np.empty((n, self.seq_len + 1), dtype=np.int64)
        for i, s in enumerate(src):
            d = self.data[s]
            off = int(rng.integers(0, len(d) - self.seq_len - 1))
            out[i] = d[off:off + self.seq_len + 1]
        counts = {name: int((src == i).sum()) for i, name in enumerate(self.names)}
        return torch.from_numpy(out).view(self.grad_accum, self.micro_batch, self.seq_len + 1), counts

    def iterate(self, start_step, device, data_offset=0, prefetch=2):
        """Yield (step, x, y, counts) from start_step onward. A background thread prepares the next steps while
        the GPU works. x and y are (grad_accum, micro_batch, seq_len) on the device; y is x shifted by one."""
        q = queue.Queue(maxsize=prefetch)
        stop = threading.Event()
        pin = str(device).startswith("cuda")

        def work():
            step = start_step
            while not stop.is_set():
                b, counts = self.step_batches(step + data_offset)
                if pin:
                    b = b.pin_memory()
                while not stop.is_set():
                    try:
                        q.put((step, b, counts), timeout=0.5)
                        break
                    except queue.Full:
                        pass
                step += 1

        t = threading.Thread(target=work, daemon=True)
        t.start()
        try:
            while True:
                step, b, counts = q.get()
                b = b.to(device, non_blocking=True)
                yield step, b[..., :-1], b[..., 1:], counts
        finally:
            stop.set()


def val_windows(path, seq_len, max_tokens):
    """Fixed validation windows of seq_len + 1 tokens, spaced evenly across the file. int64 tensor (N, seq_len+1)."""
    d = np.memmap(path, dtype=np.uint16, mode="r")
    n = max(1, min(max_tokens // seq_len, (len(d) - 1) // (seq_len + 1)))
    starts = np.linspace(0, len(d) - seq_len - 1, n).astype(np.int64)
    return torch.from_numpy(np.stack([d[s:s + seq_len + 1].astype(np.int64) for s in starts]))
