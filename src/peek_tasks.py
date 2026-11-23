"""Print schema, sizes and one example for each downstream task file."""
import glob, os
import pyarrow.parquet as pq

def short(v, n=160):
    s = repr(v)
    return s if len(s) <= n else s[:n] + f"... (len {len(v) if hasattr(v, '__len__') else '?'})"

for task in ("rr", "lner", "lsi", "summ"):
    for f in sorted(glob.glob(f"data/raw/iltur/{task}/*.parquet")):
        t = pq.read_table(f)
        print(f"\n== {f}  rows={t.num_rows}")
        print("   schema:", ", ".join(f"{n}:{ty}" for n, ty in zip(t.schema.names, t.schema.types)))
        row = t.slice(0, 1).to_pylist()[0]
        for k, v in row.items():
            if isinstance(v, list) and v and isinstance(v[0], list):
                print(f"   {k}: list of {len(v)} lists; first: {short(v[0])}")
            elif isinstance(v, list):
                print(f"   {k}: list len {len(v)}; first 3: {short(v[:3])}")
            else:
                print(f"   {k}: {short(v)}")
        if task in ("lsi", "summ") or "IT_" in f:
            continue
print("\nIN-Abs:", {d: len(os.listdir(os.path.join("data/raw/inabs/dataset/IN-Abs", d)))
                    for d in os.listdir("data/raw/inabs/dataset/IN-Abs")})
for d in ("train-data", "test-data"):
    p = os.path.join("data/raw/inabs/dataset/IN-Abs", d)
    print(d, {s: len(os.listdir(os.path.join(p, s))) for s in os.listdir(p)})
