"""PDF bytes -> cleaned judgment text, with the drop rules from PLAN.md section 4.3."""
import pymupdf
from clean import normalise, strip_furniture, join_lines, ascii_letter_ratio

pymupdf.TOOLS.mupdf_display_errors(False)
FLAGS = pymupdf.TEXTFLAGS_TEXT  # keep ligature glyphs so clean.fix_ligatures can repair them
MIN_PAGE_CHARS = 200
MAX_SCANNED_FRAC = 0.30
MIN_WORDS = 300
MIN_ASCII_LETTERS = 0.80


def extract_pdf(data: bytes):
    """Return (text, None) or (None, reason)."""
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        return None, "unreadable"
    try:
        pages, scanned = [], 0
        n = doc.page_count
        if n == 0:
            return None, "empty"
        for i, page in enumerate(doc):
            t = page.get_text(flags=FLAGS)
            # A short page with an image is a scan. The last page is often a short signature page, so skip it.
            if len(t.strip()) < MIN_PAGE_CHARS and (i < n - 1 or n == 1) and page.get_images():
                scanned += 1
            pages.append(normalise(t))
        if n == 1 and scanned:
            return None, "scanned"
        if scanned / n > MAX_SCANNED_FRAC:
            return None, "scanned"
        lines = [l for p in strip_furniture(pages) for l in p]
        text = join_lines(lines)
    finally:
        doc.close()
    if len(text.split()) < MIN_WORDS:
        return None, "short"
    if ascii_letter_ratio(text) < MIN_ASCII_LETTERS:
        return None, "non_english"
    return text, None


def _worker(item):
    name, data = item
    text, reason = extract_pdf(data)
    return name, text, reason
