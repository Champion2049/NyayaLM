"""Fine-tune NyayaLM on the four downstream tasks (PLAN.md section 9).

  python src/tasks/finetune.py rr   --ckpt runs/export/nyayalm-110m-2k.pt
  python src/tasks/finetune.py lner --ckpt ...          (3-fold cross-validation)
  python src/tasks/finetune.py lsi  --ckpt ...
  python src/tasks/finetune.py summ --ckpt ...
Options: --epochs N, --patience N, --lr, --dropout, --seed, --device, --limit N (tiny subsets for a CPU smoke test),
--out results/<file>.json, --ft-out <dir> (default runs/ft)

Each task: AdamW, lr 5e-5 for the transformer and 10x for the new head, 5% warmup then linear decay, dropout 0.1,
early stopping on the validation metric (best epoch's weights are kept), bf16 autocast on GPU.
Results go to results/nyayalm_<task>.json; the best model goes to runs/ft/<task>/model.pt (used by the demo).
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C  # noqa: E402
from model import Config, NyayaLM  # noqa: E402

EOT, PAD, SEP, T_RR, T_NER, T_LSI, T_SUMM, SUMMARY = range(8)
NER_TAGS = ["O"] + [f"{p}-{l}" for l in C.NER_LABELS for p in ("B", "I")]


# ---------------------------------------------------------------- model + heads

def load_base(path, device, dropout=0.1):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = dict(ck["config"]["model"], dropout=dropout)
    m = NyayaLM(Config.from_dict(cfg))
    m.load_state_dict(ck["model"])
    return m.to(device), ck


class Classifier(nn.Module):
    """pool = 'last' (hidden state of the final real token), 'mean' (average over real tokens) or 'tokens' (every token)."""

    def __init__(self, lm, n_out, pool):
        super().__init__()
        self.lm, self.pool = lm, pool
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(lm.cfg.d_model, n_out)
        nn.init.normal_(self.head.weight, std=0.02); nn.init.zeros_(self.head.bias)

    def forward(self, ids, lengths):
        h = self.lm.hidden_states(ids)                                       # (B, T, d)
        if self.pool == "tokens":
            return self.head(self.drop(h))
        if self.pool == "last":
            return self.head(self.drop(h[torch.arange(len(ids), device=ids.device), lengths - 1]))
        mask = (torch.arange(ids.shape[1], device=ids.device)[None] < lengths[:, None]).unsqueeze(-1).to(h.dtype)
        return self.head(self.drop((h * mask).sum(1) / lengths[:, None].to(h.dtype)))


def pad_batch(seqs, device, fill=PAD):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), fill, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    return ids.to(device), torch.tensor([len(s) for s in seqs], device=device)


def make_opt(model, lr, steps, head_names=("head.",)):
    body = [p for n, p in model.named_parameters() if not n.startswith(head_names)]
    head = [p for n, p in model.named_parameters() if n.startswith(head_names)]
    groups = [{"params": [p for p in body if p.dim() >= 2], "weight_decay": 0.01, "lr": lr},
              {"params": [p for p in body if p.dim() < 2], "weight_decay": 0.0, "lr": lr}]
    if head:
        groups.append({"params": head, "weight_decay": 0.01, "lr": lr * 10})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8, fused=next(model.parameters()).is_cuda)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    return opt, sched


class Runner:
    def __init__(self, a):
        self.a = a
        self.device = a.device
        self.amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if self.device == "cuda" else nullcontext
        self.tok = Tokenizer.from_file("tokenizer/nyaya_bpe_32k.json")
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True

    def enc(self, text):
        return self.tok.encode(text).ids

    def train_loop(self, model, batches_fn, n_batches, loss_fn, eval_fn, epochs, accum=1):
        """batches_fn(epoch) yields micro-batches; eval_fn() -> (score, details). Keeps the best epoch's weights."""
        steps = epochs * math.ceil(n_batches / accum)
        opt, sched = make_opt(model, self.a.lr, steps)
        best, best_state, history, bad = -1e9, None, [], 0
        for ep in range(epochs):
            model.train(); t0 = time.time(); tot, n = 0.0, 0
            for i, batch in enumerate(batches_fn(ep)):
                with self.amp():
                    loss = loss_fn(model, batch)
                (loss / accum).backward()
                tot += loss.item(); n += 1
                if (i + 1) % accum == 0 or i + 1 == n_batches:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                if (i + 1) % 200 == 0:
                    print(f"  ep {ep + 1} batch {i + 1}/{n_batches} loss {tot / n:.4f}", flush=True)
            model.eval()
            score, det = eval_fn()
            history.append({"epoch": ep + 1, "train_loss": round(tot / max(n, 1), 4), "val": round(score, 4),
                            "minutes": round((time.time() - t0) / 60, 1)})
            print(f"epoch {ep + 1}: train loss {tot / max(n, 1):.4f} | val {score:.4f} | {history[-1]['minutes']} min", flush=True)
            if score > best:
                best, bad = score, 0
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.a.patience:
                    print("  early stop"); break
        model.load_state_dict(best_state)
        model.eval()
        return best, history

    def save(self, task, result, model=None, extra=None):
        result.update({"task": task, "ckpt": self.a.ckpt, "seed": self.a.seed, "lr": self.a.lr, "dropout": self.a.dropout,
                       "max_epochs": self.a.epochs, "patience": self.a.patience, "sota": C.IL_TUR_SOTA[task]})
        out = self.a.out or f"results/nyayalm_{task}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        print(json.dumps({k: v for k, v in result.items() if k not in ("history", "per_label", "folds_detail")}, indent=1))
        if model is not None and not self.a.limit:
            d = f"{self.a.ft_out}/{task}"; os.makedirs(d, exist_ok=True)
            torch.save({"model": model.state_dict(), "base_config": model.lm.cfg.__dict__ if hasattr(model, "lm") else
                        model.cfg.__dict__, "task": task, **(extra or {})}, f"{d}/model.pt")


# ---------------------------------------------------------------- RR

def rr_examples(r, docs, maxlen=384):
    ex = []
    for d in docs:
        s = [r.enc(" " + t.strip()) for t in d["text"]]
        for i in range(len(s)):
            prev = (s[i - 2][-64:] if i >= 2 else []) + (s[i - 1][-64:] if i >= 1 else [])
            nxt = s[i + 1][:64] if i + 1 < len(s) else []
            ids = ([T_RR] + prev + [SEP] + s[i][:192] + [SEP] + nxt)[:maxlen]
            ex.append((ids, d["labels"][i]))
    return ex


def predict_cls(r, model, seqs, bs=64):
    out = []
    order = np.argsort([len(s) for s in seqs])
    with torch.no_grad():
        for i in range(0, len(seqs), bs):
            idx = order[i:i + bs]
            ids, ln = pad_batch([seqs[j] for j in idx], r.device)
            with r.amp():
                out.append((idx, model(ids, ln).float().cpu()))
    res = torch.zeros(len(seqs), out[0][1].shape[1])
    for idx, o in out:
        res[torch.as_tensor(idx)] = o
    return res


def task_rr(r):
    a = r.a
    tr, dv, te = (C.rr_split(s) for s in ("train", "dev", "test"))
    if a.limit:
        tr, dv, te = tr[:3], dv[:1], te[:1]
    Etr, Edv, Ete = (rr_examples(r, x) for x in (tr, dv, te))
    lm, _ = load_base(a.ckpt, r.device, a.dropout)
    model = Classifier(lm, 13, "last").to(r.device)
    counts = np.bincount([y for _, y in Etr], minlength=13) + 1
    w = torch.tensor(np.clip((counts.sum() / (13 * counts)) ** 0.5, 0.5, 10), dtype=torch.float, device=r.device)
    bs = 32

    def batches(ep):
        idx = list(range(len(Etr))); random.Random(a.seed + ep).shuffle(idx)
        for i in range(0, len(idx), bs):
            b = [Etr[j] for j in idx[i:i + bs]]
            yield pad_batch([e[0] for e in b], r.device) + (torch.tensor([e[1] for e in b], device=r.device),)

    def loss_fn(m, b):
        return F.cross_entropy(m(b[0], b[1]).float(), b[2], weight=w)

    def evaluate(E):
        p = predict_cls(r, model, [e[0] for e in E]).argmax(-1).tolist()
        return C.rr_macro_f1([e[1] for e in E], p), p

    best, hist = r.train_loop(model, batches, math.ceil(len(Etr) / bs), loss_fn, lambda: evaluate(Edv), a.epochs)
    f1, pred = evaluate(Ete)
    per_dom = {}
    k = 0
    for d in te:
        n = len(d["text"]); per_dom.setdefault(d["domain"], ([], [])); per_dom[d["domain"]][0].extend(d["labels"])
        per_dom[d["domain"]][1].extend(pred[k:k + n]); k += n
    r.save("rr", {"dev_macro_f1": round(best, 2), "test_macro_f1": round(f1, 2),
                  "test_macro_f1_by_domain": {k: round(C.rr_macro_f1(*v), 2) for k, v in per_dom.items()},
                  "history": hist}, model, {"labels": C.RR_LABELS})


# ---------------------------------------------------------------- L-NER

def ner_chunks(r, doc, L=250):
    """Token chunks of one document with char offsets and BIO tag ids (tags from gold spans when present)."""
    enc = r.tok.encode(doc["text"])
    ids, offs = enc.ids, enc.offsets
    core = []
    for s, e in offs:
        piece = doc["text"][s:e]
        ls = len(piece) - len(piece.lstrip()); rs = len(piece) - len(piece.rstrip())
        core.append((s + ls, e - rs) if s + ls < e - rs else (s, e))
    tags = [0] * len(ids)
    spans = sorted((C.norm_span(doc["text"], sp["start"], sp["end"]) + (sp["label"],)) for sp in doc.get("spans", []))
    j = 0
    for t, (s, e) in enumerate(core):
        while j < len(spans) and spans[j][1] <= s:
            j += 1
        if j < len(spans) and s < spans[j][1] and e > spans[j][0] and e > s:
            lab = spans[j][2]
            first = t == 0 or not (core[t - 1][1] > spans[j][0] and core[t - 1][0] < spans[j][1])
            tags[t] = NER_TAGS.index(("B-" if first else "I-") + C.NER_LABELS[lab])
    chunks, i = [], 0
    while i < len(ids):
        end = min(len(ids), i + L)
        if end < len(ids):
            for k in range(end - 1, max(i + L - 40, i), -1):
                if doc["text"][offs[k][0]:offs[k][1]].rstrip().endswith((".", "\n")) or "\n" in doc["text"][offs[k][0]:offs[k][1]]:
                    end = k + 1; break
        chunks.append((ids[i:end], core[i:end], tags[i:end]))
        i = end
    return chunks


def ner_input(chunk_ids):
    ids = [T_NER] + chunk_ids + [SEP] + chunk_ids
    return ids, 2 + len(chunk_ids)          # position where the second copy starts


def clean_span(text, s, e, widen=False):
    """Trim whitespace and punctuation and drop the span if nothing is left (e.g. a lone newline token).
    widen=True also extends it to whole words (a BPE piece can stop mid-word, e.g. 'osak' in 'Hosakote'); that
    reads better in the demo but is off for scoring, since some gold spans end mid-word (ceiling 96.8 -> 96.4)."""
    while widen and s > 0 and text[s - 1].isalnum() and text[s].isalnum():
        s -= 1
    while widen and e < len(text) and text[e - 1].isalnum() and text[e].isalnum():
        e += 1
    s, e = C.norm_span(text, s, e)
    return (s, e) if text[s:e].strip(" \t\n.,;:()[]'\"`-") else None


def ner_decode(text, core, tag_ids, widen=False):
    out, cur = set(), None
    for (s, e), t in zip(core + [(0, 0)], tag_ids + [0]):
        name = NER_TAGS[t]
        if name == "O" or name.startswith("B-") or cur is None or cur[2] != name[2:]:
            if cur and (span := clean_span(text, cur[0], cur[1], widen)):
                out.add(span + (C.NER_LABELS.index(cur[2]),))
            cur = [s, e, name[2:]] if name != "O" else None
        else:
            cur[1] = e
    return out


def ner_predict(r, model, docs, bs=16, widen=False):
    preds = []
    with torch.no_grad():
        for d in docs:
            spans = set()
            ch = ner_chunks(r, d)
            for i in range(0, len(ch), bs):
                part = ch[i:i + bs]
                ins = [ner_input(c[0]) for c in part]
                ids, ln = pad_batch([x[0] for x in ins], r.device)
                with r.amp():
                    lo = model(ids, ln).float()
                for k, (c, (_, st)) in enumerate(zip(part, ins)):
                    tags = lo[k, st:st + len(c[0])].argmax(-1).tolist()
                    spans |= ner_decode(d["text"], list(c[1]), tags, widen)
            preds.append(spans)
    return preds


def task_lner(r):
    a = r.a
    folds = {k: [d for d in C.ner_fold(k) if d["text"].strip()] for k in (1, 2, 3)}
    if a.limit:
        folds = {k: v[:2] for k, v in folds.items()}
    results, model = [], None
    for test_k in (1, 2, 3):
        train_docs = [d for k in (1, 2, 3) if k != test_k for d in folds[k]]
        random.Random(a.seed).shuffle(train_docs)
        n_val = 1 if a.limit else 5
        val_docs, train_docs = train_docs[:n_val], train_docs[n_val:]
        E = [ner_input(c[0]) + (c[2],) for d in train_docs for c in ner_chunks(r, d)]
        lm, _ = load_base(a.ckpt, r.device, a.dropout)
        model = Classifier(lm, len(NER_TAGS), "tokens").to(r.device)
        bs = 16

        def batches(ep):
            idx = list(range(len(E))); random.Random(a.seed + ep).shuffle(idx)
            for i in range(0, len(idx), bs):
                b = [E[j] for j in idx[i:i + bs]]
                ids, ln = pad_batch([e[0] for e in b], r.device)
                y = torch.full(ids.shape, -100, dtype=torch.long)
                for k, (_, st, tags) in enumerate(b):
                    y[k, st:st + len(tags)] = torch.tensor(tags)
                yield ids, ln, y.to(r.device)

        def loss_fn(m, b):
            lo = m(b[0], b[1]).float()
            return F.cross_entropy(lo.view(-1, lo.shape[-1]), b[2].view(-1), ignore_index=-100)

        def ev():
            g = [C.gold_spans(d) for d in val_docs]
            return C.ner_strict_f1(g, ner_predict(r, model, val_docs))["macro_f1"], None

        print(f"fold {test_k}: {len(train_docs)} train docs, {len(E)} chunks")
        _, hist = r.train_loop(model, batches, math.ceil(len(E) / bs), loss_fn, ev, a.epochs)
        res = C.ner_strict_f1([C.gold_spans(d) for d in folds[test_k]], ner_predict(r, model, folds[test_k]))
        print(f"fold {test_k}: test strict macro-F1 {res['macro_f1']:.2f}")
        results.append(res | {"history": hist})
    r.save("lner", {"test_strict_macro_f1": round(float(np.mean([x["macro_f1"] for x in results])), 2),
                    "test_strict_micro_f1": round(float(np.mean([x["micro_f1"] for x in results])), 2),
                    "folds": [round(x["macro_f1"], 2) for x in results],
                    "per_label": {l: round(float(np.mean([x["per_label"][l] for x in results])), 2) for l in C.NER_LABELS},
                    "folds_detail": results}, model, {"tags": NER_TAGS})   # the demo uses the fold-3 model


# ---------------------------------------------------------------- LSI

def task_lsi(r):
    a = r.a
    ctx = 512 if a.limit else None
    tr, dv, te = (C.lsi_split(s) for s in ("train", "dev", "test"))
    if a.limit:
        tr, dv, te = tr[:a.limit], dv[:a.limit // 2], te[:a.limit // 2]
    lm, _ = load_base(a.ckpt, r.device, a.dropout)
    ctx = ctx or lm.cfg.max_seq_len
    model = Classifier(lm, 100, "mean").to(r.device)

    def seqs(docs):
        return [[T_LSI] + r.enc(" ".join(d["text"]))[-(ctx - 1):] for d in docs]

    t0 = time.time()
    Str, Sdv, Ste = seqs(tr), seqs(dv), seqs(te)
    print(f"tokenised in {time.time() - t0:.0f}s; ctx {ctx}")
    Y = lambda docs: torch.tensor(np.array([[1.0 if i in set(d["labels"]) else 0.0 for i in range(100)] for d in docs]))
    Ytr, Ydv, Yte = Y(tr), Y(dv), Y(te)
    pos = Ytr.sum(0)
    pos_w = torch.clamp(((len(tr) - pos) / pos.clamp(min=1)) ** 0.5, 1, 30).to(r.device)
    budget = 4 * ctx                          # tokens per micro-batch (4 full-length documents)

    def make_batches(ep):
        order = sorted(range(len(Str)), key=lambda i: len(Str[i]))
        bl, cur = [], []
        for i in order:
            if cur and (len(cur) + 1) * len(Str[i]) > budget:
                bl.append(cur); cur = []
            cur.append(i)
        bl.append(cur)
        random.Random(a.seed + ep).shuffle(bl)
        return bl

    n_b = len(make_batches(0))

    def batches(ep):
        for b in make_batches(ep):
            ids, ln = pad_batch([Str[i] for i in b], r.device)
            yield ids, ln, Ytr[b].to(r.device)

    def loss_fn(m, b):
        return F.binary_cross_entropy_with_logits(m(b[0], b[1]).float(), b[2], pos_weight=pos_w)

    def probs(S):
        return torch.sigmoid(predict_cls(r, model, S, bs=16)).numpy()

    def tune(P, Yt):
        return max((C.lsi_scores(Yt.numpy(), (P >= t).astype(int))["macro_f1"], float(t)) for t in np.arange(0.05, 0.96, 0.05))

    _, hist = r.train_loop(model, batches, n_b, loss_fn, lambda: (tune(probs(Sdv), Ydv)[0], None), a.epochs, accum=8)
    f_dev, th = tune(probs(Sdv), Ydv)
    s = C.lsi_scores(Yte.numpy(), (probs(Ste) >= th).astype(int))
    r.save("lsi", {"ctx_tokens": ctx, "threshold": round(th, 2), "dev_macro_f1": round(f_dev, 2),
                   "test_macro_f1": round(s["macro_f1"], 2), "test_micro_f1": round(s["micro_f1"], 2), "history": hist},
           model, {"threshold": th, "sections": C.lsi_section_names()})


# ---------------------------------------------------------------- SUMM

def summ_budget(ctx):
    return (900, 400, 700) if ctx >= 2048 else (400, 200, 400)     # head tokens, tail tokens, summary tokens


def summ_prompt(r, doc_text, ctx):
    head, tail, _ = summ_budget(ctx)
    d = r.enc(" " + doc_text)
    body = d if len(d) <= head + tail else d[:head] + [SEP] + d[-tail:]
    return [T_SUMM] + body + [SUMMARY]


@torch.no_grad()
def beam_search(r, model, prompt, max_new, beam=4, no_repeat=3, min_new=100, len_pen=1.0):
    caches = model.new_caches()
    with r.amp():
        logits, _ = model(torch.tensor([prompt], device=r.device), caches=caches, start_pos=0)
    for c in caches:
        c["k"], c["v"] = c["k"].repeat(beam, 1, 1, 1), c["v"].repeat(beam, 1, 1, 1)
    last = logits[:, -1].float().repeat(beam, 1)
    seqs = [[] for _ in range(beam)]
    scores = torch.full((beam,), -1e9, device=r.device); scores[0] = 0.0
    done, pos, V = [], len(prompt), last.shape[-1]
    limit = model.cfg.max_seq_len
    for t in range(max_new):
        lp = F.log_softmax(last, -1)
        for b, s in enumerate(seqs):
            if len(s) >= no_repeat - 1:
                key = tuple(s[-(no_repeat - 1):])
                banned = [s[i + no_repeat - 1] for i in range(len(s) - no_repeat + 1) if tuple(s[i:i + no_repeat - 1]) == key]
                if banned:
                    lp[b, banned] = -1e9
        if t < min_new:
            lp[:, EOT] = -1e9
        cand = (scores[:, None] + lp).view(-1)
        top_v, top_i = cand.topk(2 * beam)
        keep = []
        for v, i in zip(top_v.tolist(), top_i.tolist()):
            b, tok = divmod(i, V)
            if tok == EOT:
                done.append((v / (len(seqs[b]) + 1) ** len_pen, seqs[b]))
            else:
                keep.append((v, b, tok))
            if len(keep) == beam:
                break
        if len(done) >= beam or pos >= limit:
            break
        idx = torch.tensor([b for _, b, _ in keep], device=r.device)
        for c in caches:
            c["k"], c["v"] = c["k"][idx], c["v"][idx]
        seqs = [seqs[b] + [tok] for _, b, tok in keep]
        scores = torch.tensor([v for v, _, _ in keep], device=r.device)
        with r.amp():
            logits, _ = model(torch.tensor([[tok] for _, _, tok in keep], device=r.device), caches=caches, start_pos=pos)
        last = logits[:, -1].float()
        pos += 1
    if not done:
        done = [(float(s) / max(1, len(q)) ** len_pen, q) for s, q in zip(scores.tolist(), seqs)]
    return max(done, key=lambda x: x[0])[1]


def task_summ(r):
    a = r.a
    tr, te = C.summ_split("train"), C.summ_split("test")
    lm, _ = load_base(a.ckpt, r.device, a.dropout)
    ctx = lm.cfg.max_seq_len
    _, _, s_max = summ_budget(ctx)
    if a.limit:
        tr, te, s_max = tr[:a.limit], te[:2], 40
    random.Random(a.seed).shuffle(tr)
    n_val = 4 if a.limit else 200
    val, tr = tr[:n_val], tr[n_val:]

    def example(d):
        p = summ_prompt(r, " ".join(d["document"]), ctx)
        s = r.enc(" " + " ".join(d["summary"]))[:s_max] + [EOT]
        return p + s, len(p)

    E = [example(d) for d in tr]
    V = [example(d) for d in val]
    mb, accum = (4, 4) if r.device == "cuda" else (2, 1)

    def to_batch(b):
        ids, ln = pad_batch([e[0][:-1] for e in b], r.device)
        y = torch.full(ids.shape, -100, dtype=torch.long)
        for k, (seq, plen) in enumerate(b):
            y[k, plen - 1:len(seq) - 1] = torch.tensor(seq[plen:])
        return ids, y.to(r.device)

    def batches(ep):
        idx = list(range(len(E))); random.Random(a.seed + ep).shuffle(idx)
        for i in range(0, len(idx), mb):
            yield to_batch([E[j] for j in idx[i:i + mb]])

    def loss_fn(m, b):
        return m(b[0], targets=b[1])[1]

    def val_loss():
        tot = 0.0
        with torch.no_grad():
            for i in range(0, len(V), mb):
                ids, y = to_batch(V[i:i + mb])
                with r.amp():
                    tot += lm(ids, targets=y)[1].item() * len(V[i:i + mb])
        return -tot / len(V), None          # higher is better

    _, hist = r.train_loop(lm, batches, math.ceil(len(E) / mb), loss_fn, val_loss, a.epochs, accum=accum)
    lm.eval()
    refs, hyps, outs, t0 = [], [], [], time.time()
    for i, d in enumerate(te):
        gen = beam_search(r, lm, summ_prompt(r, " ".join(d["document"]), ctx), s_max, min_new=10 if a.limit else 100)
        h = r.tok.decode(gen).strip()
        refs.append(" ".join(d["summary"])); hyps.append(h)
        outs.append({"id": d["id"], "summary": h, "reference": refs[-1]})
        if (i + 1) % 10 == 0:
            print(f"  generated {i + 1}/{len(te)} ({time.time() - t0:.0f}s)", flush=True)
    with open("results/nyayalm_summ_outputs.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in outs)
    r.save("summ", {"ctx_tokens": ctx, "summary_max_tokens": s_max, "decoding": "beam 4, no-repeat-3gram, min 100 tokens",
                    "test_rouge": C.rouge(refs, hyps), "val_loss": round(-max(h["val"] for h in hist), 4),
                    "mean_words": round(float(np.mean([len(h.split()) for h in hyps])), 1), "history": hist})
    if not a.limit:
        os.makedirs(f"{a.ft_out}/summ", exist_ok=True)
        torch.save({"model": lm.state_dict(), "config": {"model": lm.cfg.__dict__}, "task": "summ"}, f"{a.ft_out}/summ/model.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["rr", "lner", "lsi", "summ"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", help="results JSON (default results/nyayalm_<task>.json)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--ft-out", default="runs/ft", help="where task models are saved (the demo reads runs/ft)")
    a = ap.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    r = Runner(a)
    t0 = time.time()
    globals()[f"task_{a.task}"](r)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
