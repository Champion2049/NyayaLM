"""Exercise demo/analyse.py end to end with throwaway task models (dry-run LM + untrained heads), saved in the same
format finetune.py writes. Outputs are meaningless; this only checks the plumbing.
  python tests/smoke_analyse.py <scratch_dir>"""
import json, os, sys, time
import torch
from tokenizers import Tokenizer

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "demo"))
import analyse as A  # noqa: E402

out = sys.argv[1]
base = torch.load(os.path.join(ROOT, "runs/export_dev/dryrun-42m.pt"), weights_only=True)
cfg = dict(base["config"]["model"])
for task, n, pool, extra in (("rr", 13, "last", {"labels": A.C.RR_LABELS}), ("lner", len(A.FT.NER_TAGS), "tokens", {"tags": A.FT.NER_TAGS}),
                             ("lsi", 100, "mean", {"threshold": 0.5, "sections": A.C.lsi_section_names()})):
    m = A.FT.Classifier(A.NyayaLM(A.Config.from_dict(cfg)), n, pool)
    m.lm.load_state_dict(base["model"])
    os.makedirs(f"{out}/{task}", exist_ok=True)
    torch.save({"model": m.state_dict(), "base_config": m.lm.cfg.__dict__, "task": task, **extra}, f"{out}/{task}/model.pt")
os.makedirs(f"{out}/summ", exist_ok=True)
torch.save({"model": base["model"], "config": {"model": cfg}, "task": "summ"}, f"{out}/summ/model.pt")

an = A.Analyser(Tokenizer.from_file(os.path.join(ROOT, "tokenizer/nyaya_bpe_32k.json")), "cpu", out)
print("available:", an.available())
ex = json.load(open(os.path.join(ROOT, "demo/examples.json"), encoding="utf-8"))
text = ex[1]["text"]
sents = A.split_sentences(text)
t = time.time(); roles = an.roles(sents); print(f"roles: {len(roles)} sentences in {time.time() - t:.1f}s; first: {roles[0][1]}")
t = time.time(); ents = an.entities(text); print(f"entities: {len(ents)} spans in {time.time() - t:.1f}s")
t = time.time(); secs, th = an.sections(text); print(f"sections: {secs[:3]} (th {th}) in {time.time() - t:.1f}s")
t = time.time(); hn = an.headnote(text, beam=1, max_new=40); print(f"headnote ({time.time() - t:.1f}s): {hn[:150]!r}")
sys.path.insert(0, os.path.join(ROOT, "demo"))
import app  # noqa: E402
rr, en, sec, note = app.analyse(an, text)
print("app.analyse ok:", len(rr), len(en), len(sec), "|", note.splitlines()[0])
