import tarfile, pymupdf
with tarfile.open("data/raw/sc/2023/english.tar") as tf:
    m = [x for x in tf.getmembers() if x.name.endswith("2023_12_414_420_EN.pdf")][0]
    doc = pymupdf.open(stream=tf.extractfile(m).read(), filetype="pdf")
    flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES
    t = doc[0].get_text(flags=flags)
    i = t.find("quali")
    print(repr(t[i-20:i+60]))
    # word-based extraction: does it place the fragment in one word?
    words = doc[0].get_text("words", flags=flags)
    print([w[4] for w in words if "quali" in w[4] or w[4].startswith("ed")][:6])
