"""Download the IN-Abs summarisation dataset (Shukla et al. 2022) from Zenodo record 7152317."""
import json, os, urllib.request, zipfile

rec = json.load(urllib.request.urlopen("https://zenodo.org/api/records/7152317"))
print("license:", rec.get("metadata", {}).get("license"))
os.makedirs("data/raw/inabs", exist_ok=True)
for f in rec["files"]:
    name, url, size = f["key"], f["links"]["self"], f["size"]
    print(name, round(size / 1e6, 1), "MB")
    dest = os.path.join("data/raw/inabs", name)
    if not os.path.exists(dest) or os.path.getsize(dest) != size:
        urllib.request.urlretrieve(url, dest)
    if name.endswith(".zip"):
        with zipfile.ZipFile(dest) as z:
            z.extractall("data/raw/inabs")
for root, dirs, files in os.walk("data/raw/inabs"):
    depth = root.count(os.sep)
    if depth <= 5:
        print(root, len(files), "files", dirs[:6])
