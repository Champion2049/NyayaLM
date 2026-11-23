"""CPU unit tests for src/model.py (PLAN.md 6.2). Run: python -m pytest tests -q"""
import math, os, sys
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from model import Config, NyayaLM, apply_rope, rope_cache  # noqa: E402

SMALL = Config(vocab_size=32000, n_layer=2, d_model=64, n_head=4, ffn_hidden=128, max_seq_len=64)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return NyayaLM(SMALL).eval()


def test_full_size_parameter_count():
    m = NyayaLM(Config())
    total, non_emb = m.num_params(), m.num_params(non_embedding=True)
    assert 105e6 < total < 115e6, total
    assert 80e6 < non_emb < 90e6, non_emb
    assert m.head.weight is m.embed.weight


def test_shapes_and_initial_loss(model):
    x = torch.randint(0, SMALL.vocab_size, (3, 32))
    logits, _ = model(x)
    assert logits.shape == (3, 32, SMALL.vocab_size)
    _, loss = model(x, targets=torch.randint(0, SMALL.vocab_size, (3, 32)))
    assert abs(loss.item() - math.log(SMALL.vocab_size)) < 0.3, loss.item()


def test_ignore_index_masks_prompt(model):
    x = torch.randint(0, SMALL.vocab_size, (1, 16))
    y = x.clone()
    y[:, :8] = -100
    _, masked = model(x, targets=y)
    logits, _ = model(x)
    ref = torch.nn.functional.cross_entropy(logits[0, 8:].float(), x[0, 8:])
    assert torch.allclose(masked, ref, atol=1e-5)


def test_causality(model):
    x = torch.randint(0, SMALL.vocab_size, (1, 32))
    a, _ = model(x)
    x2 = x.clone()
    x2[0, 20] = (x2[0, 20] + 1) % SMALL.vocab_size
    b, _ = model(x2)
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-5), "earlier positions changed"
    assert not torch.allclose(a[:, 20:], b[:, 20:], atol=1e-5)


def test_kv_cache_matches_full_forward(model):
    x = torch.randint(0, SMALL.vocab_size, (1, 24))
    full, _ = model(x)
    caches = model.new_caches()
    step, _ = model(x[:, :10], caches=caches, start_pos=0)
    outs = [step]
    for t in range(10, 24):
        step, _ = model(x[:, t:t + 1], caches=caches, start_pos=t)
        outs.append(step)
    inc = torch.cat(outs, dim=1)
    assert torch.allclose(full, inc, atol=1e-4), (full - inc).abs().max()


def test_rope_is_relative():
    torch.manual_seed(0)
    cos, sin = rope_cache(64, 16, 10000.0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)

    def score(m, n):
        qm = apply_rope(q, cos[m:m + 1], sin[m:m + 1])
        kn = apply_rope(k, cos[n:n + 1], sin[n:n + 1])
        return (qm * kn).sum().item()

    assert abs(score(5, 2) - score(40, 37)) < 1e-4
    assert abs(score(5, 2) - score(5, 30)) > 1e-3


def test_optimizer_groups_cover_every_parameter_once(model):
    groups = model.optimizer_groups(0.1)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    no_decay = {id(p) for p in groups[1]["params"]}
    assert id(model.embed.weight) in no_decay
    assert all(id(m.weight) in no_decay for m in model.modules() if isinstance(m, torch.nn.RMSNorm))


def test_greedy_generation_matches_argmax(model):
    x = torch.randint(1, SMALL.vocab_size, (1, 8))
    out = model.generate(x, max_new_tokens=6, temperature=0, repetition_penalty=1.0, eos_id=-1)
    assert out.shape == (1, 6)
    seq = x
    for _ in range(6):
        logits, _ = model(seq)
        seq = torch.cat([seq, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(out, seq[:, 8:])


def test_sampling_respects_context_limit(model):
    x = torch.randint(1, SMALL.vocab_size, (1, 60))
    out = model.generate(x, max_new_tokens=20, eos_id=-1)
    assert 1 <= out.shape[1] <= 20


def test_extend_context(model):
    model.extend_context(128)
    logits, _ = model(torch.randint(0, SMALL.vocab_size, (1, 100)))
    assert logits.shape[1] == 100
    assert SMALL.max_seq_len == 64, "extending one model's context must not change the shared config"
