"""Do LSI fact texts mention the gold section numbers explicitly (e.g. 'u/s 302', '498-A')? If so, a keyword
model can read the answer off the text, which would explain a TF-IDF baseline beating the published best."""
import os, re, sys
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "tasks"))
import common as C  # noqa: E402

names = C.lsi_section_names()                        # e.g. 'Section 302', 'Section 498A', 'Section 294(b)'
nums = [re.sub(r"^Section\s+", "", n) for n in names]
te = C.lsi_split("test")
hit_doc, hit_lab, tot_lab = 0, 0, 0
ctx = Counter()
for d in te:
    text = " ".join(d["text"])
    found = False
    for l in d["labels"]:
        n = re.escape(nums[l]).replace("A", "-?A").replace("B", "-?B")
        if re.search(rf"(?<![\d.]){n}(?![\d])", text):
            hit_lab += 1; found = True
            m = re.search(rf".{{0,25}}(?<![\d.]){n}(?![\d]).{{0,10}}", text)
            ctx[re.sub(r"\d+", "#", m.group(0)[:25].lower())] += 1
        tot_lab += 1
    hit_doc += found
print(f"test docs: {len(te)}; docs mentioning >=1 gold section number: {hit_doc / len(te):.1%}; "
      f"gold labels whose number appears in the text: {hit_lab / tot_lab:.1%}")
print("masking tokens present:", Counter(t for d in te[:2000] for t in re.findall(r"<[A-Z]+>", " ".join(d["text"]))).most_common(5))
print("common left contexts of a mention:", ctx.most_common(8))
