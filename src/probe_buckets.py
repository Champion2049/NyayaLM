"""Gate 0 check: list the bucket layouts and sizes."""
from s3util import SC_BUCKET, HC_BUCKET, list_keys

print("SC top level:", [k for k, _ in list_keys(SC_BUCKET, "", "/")])
print("SC tar years:", len([k for k, _ in list_keys(SC_BUCKET, "data/tar/", "/")]))
for k, s in list_keys(SC_BUCKET, "data/tar/year=2023/"):
    print("  ", k, round(s / 1e6, 1), "MB")
tot_en = tot_reg = 0
for k, s in list_keys(SC_BUCKET, "data/tar/"):
    if "/english/" in k:
        tot_en += s
    elif "/regional/" in k:
        tot_reg += s
print(f"SC english tars: {tot_en/1e9:.1f} GB, regional: {tot_reg/1e9:.1f} GB")
print("HC top level:", [k for k, _ in list_keys(HC_BUCKET, "", "/")])
print("HC tar years:", [k for k, _ in list_keys(HC_BUCKET, "data/tar/", "/")][-12:])
for k, s in list(list_keys(HC_BUCKET, "data/tar/year=2024/"))[:15]:
    print("  ", k, round(s / 1e6, 1), "MB")
