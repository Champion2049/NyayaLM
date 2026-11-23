"""Shared loading and metrics for the four downstream tasks (PLAN.md section 9).

Protocols (IL-TUR):
  RR    train CL_train+IT_train, select on CL_dev+IT_dev, report macro-F1 on CL_test+IT_test (13 labels incl. None;
        macro over labels present in the gold test set).
  L-NER 3-fold cross-validation over fold_1..3 (train on two, test on the third); strict macro-F1 over 12 types,
        averaged over folds. Strict = exact (start, end, type) after trimming whitespace/punctuation at span edges.
  LSI   train/dev/test; macro-F1 (and micro) over 100 IPC sections; one decision threshold tuned on dev.
  SUMM  train 7,030 / test 100; ROUGE-1/2/L F1 (rouge-score, stemming).
"""
import os
import re

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import f1_score

R = "data/raw/iltur"
RR_LABELS = ["Fact", "Issue", "ArgumentPetitioner", "ArgumentRespondent", "Statute", "Dissent", "PrecedentReliedUpon",
             "PrecedentNotReliedUpon", "PrecedentOverruled", "RulingByLowerCourt", "RatioOfTheDecision",
             "RulingByPresentCourt", "None"]
NER_LABELS = ["APP", "RESP", "A.COUNSEL", "R.COUNSEL", "JUDGE", "WIT", "AUTH", "COURT", "STAT", "PREC", "DATE", "CASENO"]
IL_TUR_SOTA = {"rr": ("macro-F1", 69.01, "MTL-BERT"), "lner": ("strict macro-F1", 48.58, "InLegalBERT + CRF"),
               "lsi": ("macro-F1", 28.08, "LeSICiN"), "summ": ("ROUGE-L", 0.33, "Legal LED")}


def _read(path):
    return pq.read_table(path).to_pylist()


def rr_split(split):
    """split in train/dev/test -> list of docs {id, text: [sent], labels: [int]} from both CL and IT."""
    return [d | {"domain": dom} for dom in ("CL", "IT") for d in _read(f"{R}/rr/{dom}_{split}-00000-of-00001.parquet")]


def ner_fold(k):
    return _read(f"{R}/lner/fold_{k}-00000-of-00001.parquet")


def lsi_split(split):
    return _read(f"{R}/lsi/{split}-00000-of-00001.parquet")


def lsi_section_names():
    return [d["id"] for d in _read(f"{R}/lsi/statutes-00000-of-00001.parquet")]


def summ_split(split):
    return _read(f"{R}/summ/{split}-00000-of-00001.parquet")


# ---------------------------------------------------------------- metrics

def rr_macro_f1(gold, pred):
    labels = sorted(set(gold))
    return 100 * f1_score(gold, pred, labels=labels, average="macro", zero_division=0)


def lsi_scores(Y_true, Y_pred):
    return {"macro_f1": 100 * f1_score(Y_true, Y_pred, average="macro", zero_division=0),
            "micro_f1": 100 * f1_score(Y_true, Y_pred, average="micro", zero_division=0)}


_EDGE = re.compile(r"^[\s.,;:()\[\]'\"`-]+|[\s.,;:()\[\]'\"`-]+$")


def norm_span(text, s, e):
    """Trim whitespace and punctuation at both edges so tokenisation differences don't decide a strict match."""
    piece = text[s:e]
    left = len(piece) - len(piece.lstrip(" \t\n.,;:()[]'\"`-"))
    right = len(piece) - len(piece.rstrip(" \t\n.,;:()[]'\"`-"))
    return (s + left, e - right) if s + left < e - right else (s, e)


def ner_strict_f1(docs_gold, docs_pred):
    """docs_*: list (per doc) of sets {(start, end, label)} over the same texts. Returns per-label F1 and macro."""
    tp = np.zeros(len(NER_LABELS)); fp = np.zeros(len(NER_LABELS)); fn = np.zeros(len(NER_LABELS))
    for g, p in zip(docs_gold, docs_pred):
        for lab in range(len(NER_LABELS)):
            gs = {(s, e) for s, e, l in g if l == lab}
            ps = {(s, e) for s, e, l in p if l == lab}
            tp[lab] += len(gs & ps); fp[lab] += len(ps - gs); fn[lab] += len(gs - ps)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return {"macro_f1": 100 * float(f1.mean()), "per_label": {n: round(100 * float(x), 2) for n, x in zip(NER_LABELS, f1)},
            "micro_f1": 100 * float(2 * tp.sum() / max(1, 2 * tp.sum() + fp.sum() + fn.sum()))}


def gold_spans(doc):
    return {norm_span(doc["text"], s["start"], s["end"]) + (s["label"],) for s in doc["spans"]}


def rouge(refs, hyps):
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    agg = {k: [] for k in ("rouge1", "rouge2", "rougeL")}
    for r, h in zip(refs, hyps):
        s = sc.score(r, h)
        for k in agg:
            agg[k].append(s[k].fmeasure)
    return {k: round(float(np.mean(v)), 4) for k, v in agg.items()}


def words(text, n):
    """First n words of text."""
    return " ".join(text.split()[:n])


os.makedirs("results", exist_ok=True)
