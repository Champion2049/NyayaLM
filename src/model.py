"""NyayaLM: a decoder-only transformer written from scratch in PyTorch (PLAN.md section 6).

Pre-norm RMSNorm, rotary position embeddings, SwiGLU feed-forward, causal SDPA attention, no biases,
tied input/output embeddings. Includes a KV cache and sampling-based generation.
"""
import math
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 32000
    n_layer: int = 12
    d_model: int = 768
    n_head: int = 12
    ffn_hidden: int = 2048
    rope_base: float = 10000.0
    max_seq_len: int = 1024
    dropout: float = 0.0
    tie_embeddings: bool = True

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def rope_cache(seq_len, head_dim, base, device=None):
    """cos/sin tables of shape (seq_len, head_dim) for the rotate-half RoPE formulation."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)                      # (T, D/2)
    emb = torch.cat([freqs, freqs], dim=-1)          # (T, D)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    """x: (B, H, T, D); cos/sin: (T, D)."""
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x.float() * cos + rotated.float() * sin).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head, self.head_dim = cfg.n_head, cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.proj.is_residual_out = True
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if cache["k"] is not None:
                assert T == 1, "after the prompt, the KV cache is fed one token at a time"
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        # With a cache and a single new token, that token may attend to every cached position.
        causal = T > 1
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class FeedForward(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        self.w_down.is_residual_out = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.attn = Attention(cfg)
        self.norm2 = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.ff = FeedForward(cfg)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.norm1(x), cos, sin, cache)
        return x + self.ff(self.norm2(x))


class NyayaLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg = replace(cfg)  # own copy, so extend_context can't change the caller's config
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.embed.weight
        cos, sin = rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_head, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02 / math.sqrt(2 * self.cfg.n_layer) if getattr(m, "is_residual_out", False) else 0.02
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        return n - self.embed.weight.numel() if non_embedding else n

    def extend_context(self, new_len):
        """Rebuild RoPE tables for a longer context (Phase 5)."""
        self.cfg.max_seq_len = new_len
        cos, sin = rope_cache(new_len, self.cfg.d_model // self.cfg.n_head, self.cfg.rope_base,
                              device=self.rope_cos.device)
        self.rope_cos, self.rope_sin = cos, sin

    def hidden_states(self, idx, caches=None, start_pos=0):
        """Final-norm hidden states (B, T, d_model). Used by the fine-tuning heads."""
        T = idx.shape[1]
        assert start_pos + T <= self.cfg.max_seq_len, f"sequence of {start_pos + T} exceeds context {self.cfg.max_seq_len}"
        cos = self.rope_cos[start_pos:start_pos + T]
        sin = self.rope_sin[start_pos:start_pos + T]
        x = self.drop(self.embed(idx))
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, None if caches is None else caches[i])
        return self.norm(x)

    def forward(self, idx, targets=None, caches=None, start_pos=0):
        """Returns (logits, loss). Targets equal to -100 are ignored, which is how fine-tuning masks prompts.
        During training only the loss is needed, so logits are returned as None to save memory."""
        h = self.hidden_states(idx, caches, start_pos)
        if targets is None:
            return self.head(h), None
        logits = self.head(h)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return None, loss

    def optimizer_groups(self, weight_decay):
        """Weight decay on matrices inside blocks; none on norms or the (tied) embedding."""
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 and not name.startswith("embed") else no_decay).append(p)
        return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]

    def new_caches(self):
        return [{"k": None, "v": None} for _ in self.blocks]

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, **kw):
        """Sample a continuation of idx (1, T) with a KV cache. Returns the new token ids (1, N)."""
        out = list(self.stream(idx, max_new_tokens, **kw))
        return torch.tensor([out], device=idx.device, dtype=torch.long)

    @torch.no_grad()
    def stream(self, idx, max_new_tokens, temperature=0.8, top_k=50, top_p=0.95,
               repetition_penalty=1.1, eos_id=0, generator=None):
        """Like generate, but yields each new token id as soon as it is sampled (for the demo)."""
        self.eval()
        assert idx.shape[0] == 1, "generation handles one sequence at a time"
        limit = self.cfg.max_seq_len
        idx = idx[:, -(limit - max_new_tokens):] if idx.shape[1] + max_new_tokens > limit else idx
        caches = self.new_caches()
        logits, _ = self(idx, caches=caches, start_pos=0)
        pos = idx.shape[1]
        seen = idx[0].tolist()
        for _ in range(max_new_tokens):
            l = logits[0, -1].float()
            if repetition_penalty != 1.0 and seen:
                ids = torch.tensor(sorted(set(seen)), device=l.device)
                vals = l[ids]
                l[ids] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            if temperature <= 0:
                nxt = int(l.argmax())
            else:
                l = l / temperature
                if top_k:
                    kth = torch.topk(l, min(top_k, l.numel())).values[-1]
                    l[l < kth] = -float("inf")
                probs = F.softmax(l, dim=-1)
                if top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cut = torch.cumsum(sp, 0) - sp > top_p
                    sp[cut] = 0
                    probs = torch.zeros_like(probs).scatter_(0, si, sp)
                    probs = probs / probs.sum()
                nxt = int(torch.multinomial(probs, 1, generator=generator))
            seen.append(nxt)
            yield nxt
            if nxt == eos_id or pos >= limit:
                return
            logits, _ = self(torch.tensor([[nxt]], device=idx.device), caches=caches, start_pos=pos)
            pos += 1
