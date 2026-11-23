"""Pick three demo judgments from the held-out validation set (never trained on, decontaminated against all task
test sets): a Supreme Court criminal appeal, a High Court bail order and a High Court writ petition.
Writes demo/examples.json."""
import json, re

docs = [json.loads(l) for l in open("data/final/val_legal.jsonl", encoding="utf-8")]
print("fields:", list(docs[0]))
key = "text" if "text" in docs[0] else next(k for k in docs[0] if isinstance(docs[0][k], str) and len(docs[0][k]) > 500)


def n_words(d):
    return len(d[key].split())


def pick(pattern, source_hint, lo=700, hi=2200):
    for d in docs:
        t = d[key]
        if lo <= n_words(d) <= hi and re.search(pattern, t[:3000], re.I) and source_hint(d):
            return d
    return None


# Supreme Court texts are S.C.R. reports that open with the reporter's headnote. Cut everything before the
# "... APPELLATE JURISDICTION" line, so the headnote demo can't copy the answer.
JUR = re.compile(r"(CRIMINAL|CIVIL|ORIGINAL)\s+(APPELLATE\s+)?JURISDICTION")
for d in docs:
    if d["source"] == "sc":
        m = JUR.search(d[key])
        d[key] = d[key][m.start():] if m and m.start() < 0.6 * len(d[key]) else ""
is_sc = lambda d: d["source"] == "sc" and d[key]
is_hc = lambda d: d["source"] == "hc" and "HIGH COURT" in d[key][:400].upper()
chosen = [
    ("Supreme Court: criminal appeal", pick(r"CRIMINAL APPEAL|Penal Code|\bIPC\b", is_sc, 900, 6000)),
    ("High Court: bail application", pick(r"\bbail\b.*Section 439|Section 439.*\bbail\b|anticipatory bail", is_hc)),
    ("High Court: writ petition (Article 226)", pick(r"Article 226", is_hc)),
]
out = []
for title, d in chosen:
    if d is None:
        print("no match for", title); continue
    out.append({"title": f"{title}, {n_words(d)} words", "text": d[key]})
    print(title, n_words(d), "|", " ".join(d[key][:200].split()))
json.dump(out, open("demo/examples.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
