"""Compare two fine-tuning runs per task and pick the better one by its dev score (never by test).
For L-NER (3-fold CV, no dev split) the dev score is the mean over folds of the best held-out-validation F1.
  python src/tasks/compare_runs.py results/nyayalm_{task}.json results/nyayalm_{task}_v2.json [--tasks rr lner lsi]
Prints a table; with --promote it copies the chosen run's model into runs/ft/<task>/ and its results JSON to
results/nyayalm_<task>.json (the previous files are kept as *_v1.*)."""
import argparse, json, os, shutil


def dev_score(task, r):
    if task == "lner":
        return sum(max(h["val"] for h in f["history"]) for f in r["folds_detail"]) / len(r["folds_detail"])
    return r["dev_macro_f1"]


def test_score(task, r):
    return r["test_strict_macro_f1"] if task == "lner" else r["test_macro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["rr", "lner", "lsi"])
    ap.add_argument("--v2", default="_v2", help="suffix of the new results / model dir")
    ap.add_argument("--promote", action="store_true")
    a = ap.parse_args()
    print(f"{'task':6} {'run':4} {'dev':>7} {'test':>7}  settings")
    for t in a.tasks:
        p1, p2 = f"results/nyayalm_{t}.json", f"results/nyayalm_{t}{a.v2}.json"
        if not (os.path.exists(p1) and os.path.exists(p2)):
            print(f"{t:6} missing {p1 if not os.path.exists(p1) else p2}"); continue
        r1, r2 = (json.load(open(p, encoding="utf-8")) for p in (p1, p2))
        for name, r in (("v1", r1), ("v2", r2)):
            s = f"lr {r['lr']}, dropout {r.get('dropout', 0.1)}, epochs {len(r.get('history', r.get('folds_detail', [{}])[0].get('history', [])))}"
            print(f"{t:6} {name:4} {dev_score(t, r):7.2f} {test_score(t, r):7.2f}  {s}")
        win = "v2" if dev_score(t, r2) > dev_score(t, r1) else "v1"
        print(f"{t:6} -> keep {win} (higher dev)")
        if a.promote and win == "v2":
            src = f"runs/ft{a.v2}/{t}/model.pt"; dst = f"runs/ft/{t}/model.pt"
            os.replace(dst, f"runs/ft/{t}/model_v1.pt")
            shutil.copyfile(src, dst)
            os.replace(p1, f"results/nyayalm_{t}_v1.json")
            shutil.copyfile(p2, p1)
            print(f"       promoted {src} -> {dst}; old model kept as runs/ft/{t}/model_v1.pt")


if __name__ == "__main__":
    main()
