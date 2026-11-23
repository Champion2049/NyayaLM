"""CPU tests for src/data_loader.py and src/train.py, using tiny synthetic shards. Run: python -m pytest tests -q"""
import csv
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data_loader import MixtureLoader, val_windows  # noqa: E402
from train import load_config, lr_at, train  # noqa: E402

SEQ = 32


def _shard(path, n, base):
    """Distinct token ranges per source, so we can tell which source a window came from."""
    np.arange(base, base + n, dtype=np.uint16).tofile(path)
    return str(path)


@pytest.fixture
def shards(tmp_path):
    return {"a": {"path": _shard(tmp_path / "a.bin", 5000, 0), "weight": 0.7},
            "b": {"path": _shard(tmp_path / "b.bin", 5000, 10000), "weight": 0.3}}


def test_batches_are_deterministic_and_shifted(shards):
    ld = MixtureLoader(shards, SEQ, micro_batch=4, grad_accum=2, seed=1)
    b1, _ = ld.step_batches(7)
    b2, _ = ld.step_batches(7)
    b3, _ = ld.step_batches(8)
    assert torch.equal(b1, b2) and not torch.equal(b1, b3)
    assert b1.shape == (2, 4, SEQ + 1)
    _, x, y, _ = next(ld.iterate(7, "cpu"))
    assert torch.equal(x, b1[..., :-1]) and torch.equal(y, b1[..., 1:])
    assert torch.all(y[..., :-1] == x[..., 1:])


def test_source_mix_follows_weights(shards):
    ld = MixtureLoader(shards, SEQ, micro_batch=50, grad_accum=4, seed=0)
    n_a = n = 0
    for s in range(20):
        b, counts = ld.step_batches(s)
        from_a = (b[..., 0] < 10000).sum().item()
        assert from_a == counts["a"]
        n_a, n = n_a + from_a, n + b.shape[0] * b.shape[1]
    assert abs(n_a / n - 0.7) < 0.03


def test_val_windows_span_the_file(tmp_path):
    p = _shard(tmp_path / "v.bin", 10000, 0)
    w = val_windows(p, SEQ, max_tokens=320)
    assert w.shape == (10, SEQ + 1)
    assert w[0, 0] == 0 and w[-1, -1] == 9999


def test_lr_schedule():
    t = {"lr_peak": 1e-3, "lr_min": 1e-4, "warmup_steps": 10, "max_steps": 110}
    assert math.isclose(lr_at(0, t), 1e-4)
    assert math.isclose(lr_at(9, t), 1e-3)
    assert math.isclose(lr_at(60, t), 5.5e-4)
    assert math.isclose(lr_at(110, t), 1e-4)


def test_dryrun_config_inherits():
    root = os.path.join(os.path.dirname(__file__), "..")
    c = load_config(os.path.join(root, "config", "dryrun.yaml"))
    assert c["model"]["d_model"] == 512 and c["model"]["vocab_size"] == 32000
    assert c["train"]["seq_len"] == 1024 and c["train"]["max_steps"] == 572
    assert c["data"]["sources"]["sc"]["weight"] == 0.304


def _cfg(shards, tmp_path):
    val = _shard(tmp_path / "val.bin", 3000, 0)
    return {"tokenizer": None,
            "model": {"vocab_size": 20000, "n_layer": 2, "d_model": 32, "n_head": 2, "ffn_hidden": 64,
                      "max_seq_len": SEQ},
            "data": {"sources": shards, "val": {"web": val, "legal": val}},
            "train": {"seq_len": SEQ, "micro_batch": 2, "grad_accum": 2, "max_steps": 6, "lr_peak": 1e-3,
                      "lr_min": 1e-4, "warmup_steps": 2, "betas": [0.9, 0.95], "weight_decay": 0.1,
                      "grad_clip": 1.0, "eval_every": 3, "eval_tokens": 256, "ckpt_every": 3, "keep_last": 2,
                      "seed": 3}}


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


def test_resume_after_crash_is_exact(shards, tmp_path):
    cfg = _cfg(shards, tmp_path)
    quiet = lambda *_: None  # noqa: E731
    # Uninterrupted reference run.
    train(cfg, str(tmp_path / "ref"), device="cpu", log=quiet, tensorboard=False)
    # Same run, "killed" after step 5 (checkpoint exists only at step 3), then resumed.
    crash = str(tmp_path / "crash")
    assert train(cfg, crash, device="cpu", stop_after=5, log=quiet, tensorboard=False) == 5
    assert train(None, crash, resume=True, device="cpu", log=quiet, tensorboard=False) == 6

    ref = torch.load(tmp_path / "ref" / "step_000006.pt", weights_only=False)["model"]
    got = torch.load(os.path.join(crash, "step_000006.pt"), weights_only=False)["model"]
    for k in ref:
        assert torch.equal(ref[k], got[k]), k
    assert _rows(tmp_path / "ref" / "eval.csv") == _rows(os.path.join(crash, "eval.csv"))
    # keep_last=2 -> step 3 and 6 remain; best.pt exists.
    assert sorted(os.listdir(crash)) == sorted(["best.pt", "config.json", "eval.csv", "log.csv",
                                                "step_000003.pt", "step_000006.pt"])


def test_init_from_extends_context(shards, tmp_path):
    """Phase 5: a longer-context run starts from another run's final weights with a fresh optimiser."""
    cfg = _cfg(shards, tmp_path)
    train(cfg, str(tmp_path / "base"), device="cpu", log=lambda *_: None, tensorboard=False)
    ext = _cfg(shards, tmp_path)
    ext["model"]["max_seq_len"] = 2 * SEQ
    ext["train"].update(seq_len=2 * SEQ, max_steps=2, init_from=str(tmp_path / "base" / "step_000006.pt"))
    msgs = []
    assert train(ext, str(tmp_path / "ext"), device="cpu", log=msgs.append, tensorboard=False) == 2
    assert any("initialised weights" in m for m in msgs)
    st = torch.load(tmp_path / "ext" / "step_000002.pt", weights_only=False)
    assert st["config"]["model"]["max_seq_len"] == 2 * SEQ


def test_stop_file_pauses_with_checkpoint(shards, tmp_path):
    cfg = _cfg(shards, tmp_path)
    run = tmp_path / "run"
    os.makedirs(run)
    seen = []

    def log(msg):
        seen.append(msg)
        if msg.startswith("step") is False and "params" in msg:
            open(run / "STOP", "w").close()   # created after startup, picked up at the end of step 1

    assert train(cfg, str(run), device="cpu", log=log, tensorboard=False) == 1
    assert (run / "step_000001.pt").exists() and not (run / "STOP").exists()
    assert train(None, str(run), resume=True, device="cpu", log=lambda *_: None, tensorboard=False) == 6
