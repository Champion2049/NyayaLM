"""Exercise every demo tab's logic without the UI. Run: python tests/smoke_demo.py [ckpt]"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "demo"))
import app  # noqa: E402

ckpt = sys.argv[1] if len(sys.argv) > 1 else app.newest_export()
e = app.Engine(ckpt, "cpu")
*_, (segs, stats) = app.draft(e, "Bail application", "", 60, 0.8, 0.95, 1.1, 7)
print("DRAFT:", segs[1][0][:300].replace("\n", " "), "|", stats)
probs, note = app.ask(e, "The punishment for murder is provided under Section", "302\n420\n376\n379")
print("ASK:", {k: round(v, 3) for k, v in probs.items()})
print("NEXT:", list(app.next_tokens(e, "The accused was charged under Section 302 read with Section").items())[:5])
for ex in app.SURPRISE_EXAMPLES:
    print("SURPRISE:", app.surprise(e, ex[0])[1].split("\n")[0])
t = time.time()
rows, note = app.run_probe(e)
print("PROBE:", note, f"({time.time() - t:.1f}s)")
print("ABOUT ok:", len(app.about_md(e)) > 200)
