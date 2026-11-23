"""Non-neural baselines for all four tasks (PLAN.md 9: "build a non-neural baseline first").

  python src/tasks/baselines.py [rr] [lner] [lsi] [summ]     -> results/baseline_<task>.json

RR    TF-IDF (current, previous and next sentence) + relative position -> logistic regression; C picked on dev.
L-NER per-word features (word, shape, affixes, neighbours) -> logistic regression over BIO tags; 3-fold CV.
LSI   TF-IDF of the facts -> one-vs-rest logistic regression; one probability threshold tuned on dev.
SUMM  lead-k and TextRank, both cut to the same word budget the neural model gets.
"""
import json
import os
import re
import sys
import time

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

SUMM_WORD_BUDGET = 550   # what ~700 BPE tokens of headnote amount to (1.27 tokens/word); same budget for all systems


def save(task, obj):
    obj["sota"] = C.IL_TUR_SOTA[task]
    with open(f"results/baseline_{task}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    print(task, json.dumps({k: v for k, v in obj.items() if k not in ("per_label", "folds")}))


# ---------------------------------------------------------------- RR

def rr_rows(docs):
    cur, prev, nxt, pos, y = [], [], [], [], []
    for d in docs:
        n = len(d["text"])
        for i, s in enumerate(d["text"]):
            cur.append(s); prev.append(d["text"][i - 1] if i else ""); nxt.append(d["text"][i + 1] if i + 1 < n else "")
            r = i / max(1, n - 1)
            pos.append([float(r < b) for b in (0.1, 0.2, 0.4, 0.6, 0.8, 0.9)] + [r]); y.append(d["labels"][i])
    return cur, prev, nxt, np.array(pos), np.array(y)


def rr():
    tr, dv, te = (rr_rows(C.rr_split(s)) for s in ("train", "dev", "test"))
    vc = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100_000).fit(tr[0])
    vn = TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True, max_features=30_000).fit(tr[0])

    def X(rows):
        return sp.hstack([vc.transform(rows[0]), 0.5 * vn.transform(rows[1]), 0.5 * vn.transform(rows[2]),
                          sp.csr_matrix(rows[3])]).tocsr()

    Xtr, Xdv, Xte = X(tr), X(dv), X(te)
    best = None
    for c in (0.5, 2, 8):
        m = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(Xtr, tr[4])
        f = C.rr_macro_f1(dv[4].tolist(), m.predict(Xdv).tolist())
        if best is None or f > best[0]:
            best = (f, c, m)
    f_dev, c, m = best
    pred = m.predict(Xte)
    save("rr", {"model": "tfidf+context+position logreg", "C": c, "dev_macro_f1": round(f_dev, 2),
                "test_macro_f1": round(C.rr_macro_f1(te[4].tolist(), pred.tolist()), 2),
                "test_sentences": int(len(pred))})


# ---------------------------------------------------------------- L-NER

WORD = re.compile(r"\w+(?:[.'/-]\w+)*|[^\w\s]")


def shape(w):
    s = re.sub(r"[A-Z]", "X", w); s = re.sub(r"[a-z]", "x", s); s = re.sub(r"\d", "d", s)
    return re.sub(r"(.)\1{2,}", r"\1\1", s)


def word_feats(ws, i):
    w = ws[i]
    f = {"w=" + w.lower(): 1, "sh=" + shape(w): 1, "p3=" + w[:3].lower(): 1, "s3=" + w[-3:].lower(): 1,
         "title": float(w.istitle()), "upper": float(w.isupper()), "digit": float(any(ch.isdigit() for ch in w))}
    for o in (-3, -2, -1, 1, 2, 3):
        j = i + o
        v = ws[j] if 0 <= j < len(ws) else "<pad>"
        f[f"w{o}=" + v.lower()] = 1
        if abs(o) == 1:
            f[f"sh{o}=" + shape(v)] = 1
    return f


def ner_doc(doc, with_tags=True):
    toks = [(m.group(), m.start(), m.end()) for m in WORD.finditer(doc["text"])]
    tags = ["O"] * len(toks)
    if with_tags:
        starts = {t[1]: i for i, t in enumerate(toks)}
        for s in doc["spans"]:
            first = True
            for i, (w, a, b) in enumerate(toks):
                if a >= s["start"] and b <= s["end"]:
                    tags[i] = ("B-" if first else "I-") + C.NER_LABELS[s["label"]]; first = False
    ws = [t[0] for t in toks]
    return toks, [word_feats(ws, i) for i in range(len(ws))], tags


def bio_to_spans(text, toks, tags):
    out, cur = set(), None
    for (w, a, b), t in zip(toks, tags + ["O"]):
        if t.startswith("B-") or t == "O" or (t.startswith("I-") and (cur is None or cur[2] != t[2:])):
            if cur:
                out.add(C.norm_span(text, cur[0], cur[1]) + (C.NER_LABELS.index(cur[2]),))
            cur = [a, b, t[2:]] if t != "O" else None
        else:
            cur[1] = b
    if cur:
        out.add(C.norm_span(text, cur[0], cur[1]) + (C.NER_LABELS.index(cur[2]),))
    return out


def lner():
    folds = {k: C.ner_fold(k) for k in (1, 2, 3)}
    proc = {k: [ner_doc(d) for d in docs] for k, docs in folds.items()}
    res = []
    for test_k in (1, 2, 3):
        train = [p for k in (1, 2, 3) if k != test_k for p in proc[k]]
        dv = DictVectorizer()
        Xtr = dv.fit_transform([f for _, fs, _ in train for f in fs])
        ytr = [t for _, _, ts in train for t in ts]
        m = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=30, tol=1e-4, class_weight=None, random_state=0)
        m.fit(Xtr, ytr)
        gold, pred = [], []
        for doc, (toks, fs, _) in zip(folds[test_k], proc[test_k]):
            tags = m.predict(dv.transform(fs)).tolist() if fs else []
            pred.append(bio_to_spans(doc["text"], toks, tags)); gold.append(C.gold_spans(doc))
        r = C.ner_strict_f1(gold, pred)
        print(f"  fold {test_k}: strict macro-F1 {r['macro_f1']:.2f}")
        res.append(r)
    save("lner", {"model": "word-feature logreg (BIO)", "test_strict_macro_f1": round(float(np.mean([r["macro_f1"] for r in res])), 2),
                  "test_strict_micro_f1": round(float(np.mean([r["micro_f1"] for r in res])), 2),
                  "folds": [round(r["macro_f1"], 2) for r in res],
                  "per_label": {l: round(float(np.mean([r["per_label"][l] for r in res])), 2) for l in C.NER_LABELS}})


# ---------------------------------------------------------------- LSI

def lsi():
    tr, dv, te = (C.lsi_split(s) for s in ("train", "dev", "test"))
    mlb = MultiLabelBinarizer(classes=list(range(100)))
    Ytr, Ydv, Yte = (mlb.fit_transform([d["labels"] for d in x]) for x in (tr, dv, te))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, max_features=200_000)
    Xtr = vec.fit_transform(" ".join(d["text"]) for d in tr)
    Xdv, Xte = (vec.transform(" ".join(d["text"]) for d in x) for x in (dv, te))
    t0 = time.time()
    m = OneVsRestClassifier(LogisticRegression(C=4, max_iter=1000, solver="liblinear", class_weight="balanced"),
                            n_jobs=-1).fit(Xtr, Ytr)
    print(f"  trained in {time.time() - t0:.0f}s")
    Pdv, Pte = m.predict_proba(Xdv), m.predict_proba(Xte)
    best = max(((C.lsi_scores(Ydv, (Pdv >= t).astype(int))["macro_f1"], t) for t in np.arange(0.2, 0.96, 0.05)))
    t = float(best[1])
    s = C.lsi_scores(Yte, (Pte >= t).astype(int))
    save("lsi", {"model": "tfidf one-vs-rest logreg", "threshold": round(t, 2), "dev_macro_f1": round(best[0], 2),
                 "test_macro_f1": round(s["macro_f1"], 2), "test_micro_f1": round(s["micro_f1"], 2)})


# ---------------------------------------------------------------- SUMM

def textrank(sents, budget):
    if len(sents) < 3:
        return " ".join(sents)
    X = TfidfVectorizer(sublinear_tf=True).fit_transform(sents)
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, 0)
    rows = S.sum(1, keepdims=True); rows[rows == 0] = 1
    P = S / rows
    r = np.ones(len(sents)) / len(sents)
    for _ in range(50):
        r = 0.15 / len(sents) + 0.85 * P.T @ r
    picked, n = [], 0
    for i in np.argsort(-r):
        if n >= budget:
            break
        picked.append(i); n += len(sents[i].split())
    return C.words(" ".join(sents[i] for i in sorted(picked)), budget)


def summ():
    te = C.summ_split("test")
    refs = [" ".join(d["summary"]) for d in te]
    lead = [C.words(" ".join(d["document"]), SUMM_WORD_BUDGET) for d in te]
    tr = [textrank(d["document"], SUMM_WORD_BUDGET) for d in te]
    save("summ", {"word_budget": SUMM_WORD_BUDGET, "lead_k": C.rouge(refs, lead), "textrank": C.rouge(refs, tr),
                  "reference_words_median": int(np.median([len(r.split()) for r in refs]))})


if __name__ == "__main__":
    for t in sys.argv[1:] or ["rr", "lner", "lsi", "summ"]:
        t0 = time.time()
        globals()[t]()
        print(f"  ({time.time() - t0:.0f}s)")
