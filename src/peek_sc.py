"""Download one Supreme Court year and print raw text from a few PDFs, to tune cleaning rules."""
import sys, tarfile, random, fitz
from s3util import SC_BUCKET, download

year = sys.argv[1] if len(sys.argv) > 1 else "2023"
p = download(SC_BUCKET, f"data/tar/year={year}/english/english.tar", f"data/raw/sc/{year}/english.tar")
with tarfile.open(p) as tf:
    members = [m for m in tf.getmembers() if m.name.lower().endswith(".pdf")]
    print(len(members), "pdfs;", "sample names:", [m.name for m in members[:3]])
    random.seed(0)
    for m in random.sample(members, 2):
        doc = fitz.open(stream=tf.extractfile(m).read(), filetype="pdf")
        print("=" * 30, m.name, "pages", doc.page_count)
        for i in range(min(2, doc.page_count)):
            print(f"--- page {i} ---")
            print(doc[i].get_text()[:1800])
