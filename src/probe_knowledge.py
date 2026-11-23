"""Legal-knowledge probe: does the model prefer the right answer among four? (zero-shot, no fine-tuning)

For each item the model scores prompt + each option by total log-probability of the option tokens; the item is
correct if the true option scores highest. Chance is 25%. Items are hand-written facts about Indian law, phrased the
way judgments phrase them; none is copied from the evaluation sets.

  python src/probe_knowledge.py runs/pretrain/best.pt [more checkpoints...] [--device cpu] [--out file.json]
"""
import argparse, json, os, sys
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Config, NyayaLM  # noqa: E402

# (prompt, correct option, three distractors). Options start with a space, as they would in running text.
ITEMS = [
    ("The punishment for murder is provided under Section", " 302", [" 420", " 376", " 379"]),
    ("Cheating and dishonestly inducing delivery of property is punishable under Section", " 420", [" 302", " 307", " 376"]),
    ("Attempt to murder is punishable under Section", " 307", [" 420", " 379", " 498A"]),
    ("Cruelty by the husband or relatives of the husband is an offence under Section", " 498A", [" 302", " 420", " 307"]),
    ("Dowry death is defined in Section", " 304B", [" 420", " 379", " 307"]),
    ("Theft is punishable under Section", " 379", [" 302", " 498A", " 307"]),
    ("An application for anticipatory bail is made under Section", " 438", [" 125", " 482", " 302"]),
    ("The inherent powers of the High Court are saved by Section", " 482", [" 438", " 125", " 156"]),
    ("Maintenance of wives, children and parents is provided under Section", " 125", [" 482", " 438", " 302"]),
    ("The writ petition has been filed under Article", " 226", [" 21", " 14", " 136"]),
    ("No person shall be deprived of his life or personal liberty except according to procedure established by law, as guaranteed by Article", " 21", [" 226", " 136", " 32"]),
    ("This appeal by special leave arises under Article", " 136", [" 21", " 14", " 226"]),
    ("Equality before the law and equal protection of the laws is guaranteed by Article", " 14", [" 136", " 226", " 32"]),
    ("Dishonour of a cheque for insufficiency of funds is an offence under Section", " 138", [" 302", " 420", " 125"]),
    ("A dying declaration is relevant under Section 32 of the Indian", " Evidence Act", [" Penal Code", " Contract Act", " Companies Act"]),
    ("The Code of Criminal Procedure,", " 1973", [" 1860", " 1872", " 1908"]),
    ("The Indian Penal Code,", " 1860", [" 1973", " 1872", " 1908"]),
    ("The Indian Evidence Act,", " 1872", [" 1860", " 1973", " 1908"]),
    ("The Code of Civil Procedure,", " 1908", [" 1860", " 1872", " 1973"]),
    ("Order XXXIX Rules 1 and 2 of the Code of Civil Procedure deal with the grant of temporary", " injunction", [" bail", " custody", " divorce"]),
    ("Section 5 of the Limitation Act provides for condonation of", " delay", [" bail", " offence", " marriage"]),
    ("The prosecution must prove its case beyond reasonable", " doubt", [" suspicion", " time", " cost"]),
    ("The plea is barred by the principle of res", " judicata", [" gestae", " ipsa", " nullius"]),
    ("The rule of natural justice, audi alteram", " partem", [" judicata", " decidendi", " gestae"]),
    ("In Kesavananda Bharati v. State of Kerala, this Court propounded the doctrine of the basic", " structure", [" right", " price", " salary"]),
    ("Maneka Gandhi v. Union of", " India", [" Kerala", " Bombay", " Madras"]),
    ("The petitioner was arrested under the Narcotic Drugs and Psychotropic Substances Act, and the rigours of Section", " 37", [" 302", " 420", " 125"]),
    ("A first information report is registered under Section", " 154", [" 302", " 482", " 138"]),
    ("The accused were charged under Section 302 read with Section", " 34", [" 138", " 125", " 482"]),
    ("Rape is punishable under Section", " 376", [" 379", " 420", " 138"]),
]


def load(path, device):
    # Our own checkpoints only (they also hold RNG state, hence weights_only=False).
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]["model"] if "config" in ck else ck["model_config"]
    m = NyayaLM(Config.from_dict(cfg))
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck.get("step")


@torch.no_grad()
def option_logprob(model, tok, prompt, option, device):
    p = [0] + tok.encode(prompt).ids             # <|endoftext|> first: the start of a document, as in training
    o = tok.encode(prompt + option).ids[len(p) - 1:]
    ids = torch.tensor([p + o], device=device)
    logits, _ = model(ids)
    lp = F.log_softmax(logits[0, len(p) - 1:-1].float(), -1)
    return lp.gather(1, torch.tensor(o, device=device)[:, None]).sum().item()


def run(model, tok, device):
    rows, correct = [], 0
    for prompt, gold, distract in ITEMS:
        scores = {o: option_logprob(model, tok, prompt, o, device) for o in [gold] + distract}
        pick = max(scores, key=scores.get)
        correct += pick == gold
        rows.append({"prompt": prompt, "gold": gold.strip(), "pick": pick.strip(), "ok": pick == gold})
    return correct / len(ITEMS), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tokenizer", default="tokenizer/nyaya_bpe_32k.json")
    ap.add_argument("--out")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    report = {}
    for c in a.ckpts:
        model, step = load(c, a.device)
        acc, rows = run(model, tok, a.device)
        report[c] = {"step": step, "params_m": round(model.num_params() / 1e6, 1), "accuracy": acc, "items": rows}
        print(f"{c} (step {step}, {model.num_params() / 1e6:.0f}M): {acc:.0%} of {len(ITEMS)} (chance 25%)")
        for r in rows:
            if not r["ok"]:
                print(f"   miss: ...{r['prompt'][-55:]!r} gold {r['gold']} picked {r['pick']}")
    if a.out:
        json.dump(report, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
