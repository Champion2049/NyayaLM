"""Judgment analysis with the fine-tuned task models (PLAN.md 10): rhetorical roles, entities, IPC sections, headnote.

Models are loaded from runs/ft/<task>/model.pt when they exist; a missing one just disables that panel.
"""
import os
import re
import sys
import types

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src", "tasks"))
import common as C  # noqa: E402
import finetune as FT  # noqa: E402
from model import Config, NyayaLM  # noqa: E402

RR_COLOURS = {"Fact": "#60a5fa", "Issue": "#f472b6", "ArgumentPetitioner": "#fb923c", "ArgumentRespondent": "#facc15",
              "Statute": "#a78bfa", "Dissent": "#f87171", "PrecedentReliedUpon": "#34d399",
              "PrecedentNotReliedUpon": "#94a3b8", "PrecedentOverruled": "#64748b", "RulingByLowerCourt": "#22d3ee",
              "RatioOfTheDecision": "#4ade80", "RulingByPresentCourt": "#16a34a", "None": "#e5e7eb"}
RR_NAMES = {"ArgumentPetitioner": "Argument (petitioner)", "ArgumentRespondent": "Argument (respondent)",
            "PrecedentReliedUpon": "Precedent relied on", "PrecedentNotReliedUpon": "Precedent not relied on",
            "PrecedentOverruled": "Precedent overruled", "RulingByLowerCourt": "Lower court ruling",
            "RatioOfTheDecision": "Ratio of the decision", "RulingByPresentCourt": "Ruling of this court"}
NER_NAMES = {"APP": "Appellant", "RESP": "Respondent", "A.COUNSEL": "Appellant's counsel",
             "R.COUNSEL": "Respondent's counsel", "JUDGE": "Judge", "WIT": "Witness", "AUTH": "Authority",
             "COURT": "Court", "STAT": "Statute", "PREC": "Precedent", "DATE": "Date", "CASENO": "Case number"}
NER_COLOURS = dict(zip(NER_NAMES.values(), ["#60a5fa", "#f472b6", "#93c5fd", "#f9a8d4", "#a78bfa", "#fb923c",
                                            "#94a3b8", "#22d3ee", "#4ade80", "#facc15", "#cbd5e1", "#fda4af"]))

# Sentence split that doesn't break on common legal abbreviations ("No. 12", "v. State", "S. 302", "J.", "Hon'ble").
_ABBRS = ["No", "Nos", "v", "vs", "Ss", "Mr", "Mrs", "Ms", "Dr", "JJ", "Art", "Arts", "Cr", "Crl", "Sec", "Secs",
          "p", "pp", "para", "paras", "i\\.e", "e\\.g", "viz", "Ltd", "Co", "Govt", "Hon'ble", "Ors", "Anr", "St"]
_ABBR = "".join(rf"(?<!\b{a}\.)" for a in _ABBRS) + r"(?<!\b[A-Z]\.)"     # single initials: "A.K. Sikri", "S. 302"
SENT = re.compile(r"(?<=[.?!])" + _ABBR + r"\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text):
    out = []
    for para in re.split(r"\n\s*\n|\n(?=\s*\(?\d+[.)]\s)", text):
        para = " ".join(para.split())
        if para:
            out.extend(s for s in SENT.split(para) if s.strip())
    merged = []
    for s in out:                    # a bare paragraph number ("2.", "(iii)") belongs to the sentence after it
        if merged and re.fullmatch(r"\(?[0-9ivxlc]{1,5}[.)]", merged[-1].strip()):
            merged[-1] = merged[-1] + " " + s
        else:
            merged.append(s)
    return merged


class Analyser:
    def __init__(self, tok, device, ft_dir=None):
        self.device = device
        self.ft_dir = ft_dir or os.path.join(ROOT, "runs", "ft")
        amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device == "cuda" else None
        self.r = types.SimpleNamespace(tok=tok, enc=lambda t: tok.encode(t).ids, device=device,
                                       amp=amp or (lambda: torch.no_grad()))
        self.models, self.meta = {}, {}
        for task, n_out, pool in (("rr", 13, "last"), ("lner", len(FT.NER_TAGS), "tokens"), ("lsi", 100, "mean")):
            p = os.path.join(self.ft_dir, task, "model.pt")
            if os.path.exists(p):
                ck = torch.load(p, map_location="cpu", weights_only=True)
                cfg = {k: v for k, v in ck["base_config"].items()}
                m = FT.Classifier(NyayaLM(Config.from_dict(cfg)), n_out, pool)
                m.load_state_dict(ck["model"])
                self.models[task], self.meta[task] = m.to(device).eval(), ck
        p = os.path.join(self.ft_dir, "summ", "model.pt")
        if os.path.exists(p):
            ck = torch.load(p, map_location="cpu", weights_only=True)
            m = NyayaLM(Config.from_dict(ck["config"]["model"]))
            m.load_state_dict(ck["model"])
            self.models["summ"] = m.to(device).eval()

    def available(self):
        return sorted(self.models)

    @torch.no_grad()
    def roles(self, sents):
        if "rr" not in self.models or not sents:
            return []
        ex = FT.rr_examples(self.r, [{"text": sents, "labels": [0] * len(sents)}])
        probs = torch.softmax(FT.predict_cls(self.r, self.models["rr"], [e[0] for e in ex]), -1)
        out = []
        for s, p in zip(sents, probs):
            lab = C.RR_LABELS[int(p.argmax())]
            out.append((s, lab, float(p.max())))
        return out

    @torch.no_grad()
    def entities(self, text):
        if "lner" not in self.models or not text.strip():
            return []
        spans = FT.ner_predict(self.r, self.models["lner"], [{"text": text}], widen=True)[0]
        return sorted(spans)

    @torch.no_grad()
    def sections(self, text, k=8):
        if "lsi" not in self.models or not text.strip():
            return [], None
        ctx = self.models["lsi"].lm.cfg.max_seq_len
        ids = [FT.T_LSI] + self.r.enc(" ".join(text.split()))[-(ctx - 1):]
        p = torch.sigmoid(FT.predict_cls(self.r, self.models["lsi"], [ids])[0]).tolist()
        names = self.meta["lsi"]["sections"]
        th = float(self.meta["lsi"]["threshold"])
        top = sorted(range(100), key=lambda i: -p[i])[:k]
        return [(names[i], p[i]) for i in top], th

    @torch.no_grad()
    def headnote(self, text, beam=4, max_new=None):
        if "summ" not in self.models or not text.strip():
            return ""
        m = self.models["summ"]
        _, _, s_max = FT.summ_budget(m.cfg.max_seq_len)
        prompt = FT.summ_prompt(self.r, " ".join(text.split()), m.cfg.max_seq_len)
        ids = FT.beam_search(self.r, m, prompt, max_new or s_max, beam=beam, min_new=60)
        return self.r.tok.decode(ids).strip()
