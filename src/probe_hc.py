"""Print High Court tar sizes per court for a few years, with court names, to choose what to download."""
import json, re, urllib.request
from collections import defaultdict
from s3util import HC_BUCKET, list_keys

codes = json.load(urllib.request.urlopen(
    "https://raw.githubusercontent.com/vanga/indian-high-court-judgments/main/court-codes.json"))
json.dump(codes, open("data/raw/hc_court_codes.json", "w"), indent=1)
print(type(codes), list(codes.items())[:3] if isinstance(codes, dict) else codes[:3])
for yr in (2024, 2020, 2016):
    size = defaultdict(float)
    for k, s in list_keys(HC_BUCKET, f"data/tar/year={yr}/"):
        if k.endswith(".tar"):
            size[re.search(r"court=([^/]+)", k).group(1)] += s / 1e9
    print(yr, "total GB", round(sum(size.values()), 1))
    for c, g in sorted(size.items(), key=lambda x: -x[1]):
        print(f"   {c:8s} {g:6.1f} GB")
