# Study Guide: Janya Billa (Data and Demo)

Your part: the problem and objectives, the data pipeline (download, extraction, cleaning, deduplication, decontamination and splits), the demo, and the conclusion and future scope. Your slides: **2, 3, 10, 16, 17 and 18**.

## Part A. Your slides, explained

### Slide 2: Why Indian judgments?
**On the slide:** three reasons: long and dense, legal English, huge volume.

**What to say (about 45 s):** "Court judgments are the main record of Indian law, but they are hard to read. A Supreme Court judgment in our corpus is about 5,900 words long, and facts, arguments, precedents and the ruling are mixed together in one block. Meaning is carried by section numbers, party roles and citations that non-lawyers struggle with. And there are crores of pending cases and openly published collections of nearly 18 million High Court judgments, far more than anyone can read. Most language models are trained on general web text, so they are not built for this."

### Slide 3: Problem statement and objectives
**On the slide:** four objective cards and the problem statement.

**What to say:** "Our problem: can a small team build a useful legal language model without borrowing anyone's weights, and how close can it get to models built on much larger pretrained encoders? Four objectives: build everything from scratch; teach it Indian legal text on one 12 GB GPU; measure it honestly against baselines and published results on the IL-TUR benchmark; and make it usable through a demo that shows its own accuracy. Manasvini will now cover what has been done before."

### Slide 10: Methodology: data pipeline
**On the slide:** the funnel for Supreme Court and High Court documents; three bullet items.

**What to say:** "Our data comes from the Supreme Court and High Court judgment collections on the AWS Open Data Registry, licensed CC-BY-4.0, plus FineWeb-Edu for general English. For judgments we extract text from the PDFs with PyMuPDF, remove page numbers and running headers, and rebuild paragraphs. We drop scanned, short and non-English documents and documents full of OCR errors. Then we remove exact duplicates with SHA-1 hashes and near-duplicates with MinHash. Finally, decontamination: we drop any document whose 13-word sequences overlap more than 5% with any test document of the benchmarks, so the model can't have seen test answers. Of 43,502 Supreme Court documents, 36,026 remain; of 116,607 High Court documents, 102,739. That gives 1.68 billion training tokens. Manasvini built the tokenizer on this data."

### Slide 16: Demo
**On the slide:** two screenshots (entities, IPC sections).

**What to say:** Either run the live demo (see the Demo Guide) or describe the screenshots: "You paste a judgment or upload a PDF and press Analyse. In under ten seconds NyayaLM colours each sentence by its role, highlights entities like judges, courts and statutes, ranks the likely IPC sections, and can draft a headnote. Every tab shows that model's measured test score, so the user knows how much to trust it."

### Slide 17: Conclusion
**What to say:** "Three conclusions. One: it works from scratch: 109.5 million parameters, our own tokenizer, 2.4 billion tokens, all on one GPU. Two: it is useful for finding structure: 45.3 F1 on entities, close to the InLegalBERT-based model at 48.6. Three: generation needs care: headnotes are fluent but can get facts wrong, so we label them as drafts."

### Slide 18: Future scope
**What to say:** "Next steps: give the role model the whole document as context and add a CRF layer for entities; check headnotes for faithfulness; use more High Court data and Indian-language judgments; and let users ask fixed, checkable questions about a judgment, answered by the task models. Thank you; we're happy to take questions."

## Part B. Deep dive: the data pipeline

### B1. Sources and licences
- **Supreme Court of India judgments**, 1950 to today, PDFs, AWS Open Data Registry, CC-BY-4.0. Downloaded without an AWS account (public "no-sign-request" access).
- **Indian High Court judgments**, about 17.8 million judgments from 25 High Courts, same registry and licence. We sampled across courts and years up to about 100 million words.
- **FineWeb-Edu**, web pages filtered for educational value (ODC-By licence); we took about 1 billion words.
- **IL-TUR benchmark** (CC-BY-NC-SA-4.0) and **IN-Abs** summaries: used for the tasks, and their test documents for decontamination.

### B2. PDF extraction and cleaning (src/extract.py, src/clean.py)
- PyMuPDF reads each page's text. Pages that are only images (scans) are detected and those PDFs skipped.
- Ligature glyphs (like "ﬁ") are repaired.
- **Running headers and footers** are lines repeated on many pages; they and page numbers are removed.
- **Paragraph rebuilding:** PDFs break lines at the page width. We join lines back into paragraphs, starting a new one at numbered paragraphs, headings in capitals, or a sentence end on a short line. Hyphenated line breaks are undone.
- Documents under 300 words, or mostly non-Latin script, are dropped.
- **OCR noise filter:** a legal document is dropped if more than 2.5% of its words contain stray characters typical of bad OCR. This removed 1,647 Supreme Court and 10,083 High Court documents, mostly older ones.

### B3. Deduplication (src/dedup.py)
- **Exact:** hash the normalised text with SHA-1; identical hashes mean identical documents.
- **Near-duplicates:** MinHash. Each document becomes a set of 5-word "shingles". MinHash computes 128 small signatures that estimate how similar two sets are (Jaccard similarity) without comparing every word. Locality-sensitive hashing (LSH) groups documents whose estimated similarity is over 0.8, so we never compare all pairs.
- Removed: SC 4,660 exact + 6 near; HC 1,463 exact + 1,801 near (High Courts often publish the same order under several case numbers); web 5,086 exact.

### B4. Decontamination (src/decontam.py)
- **Why:** judgments are public, so benchmark test judgments are almost certainly in our download. If the model saw them during pretraining, test scores would be inflated.
- **How:** collect all evaluation text (validation and test documents of the four IL-TUR tasks plus IN-Abs and IN-Ext, 23,675 documents). Split everything into 13-word shingles. Ignore very common shingles (standard header phrases, 78,208 of them). Drop a pretraining document if more than 5% of its shingles appear in the evaluation text.
- **Result:** 1,163 Supreme Court and 521 High Court documents removed.

### B5. Splits and final corpus
- 1,000 SC + 1,000 HC documents held out as legal validation; 2,000 web documents as web validation. Done **before** tokenisation, so the tokenizer and model never saw them.
- Training: 35,026 SC docs (273M tokens), 101,739 HC docs (157M), 1,185,550 web docs (1,254M).

## Part C. Deep dive: the demo

- **Built with Gradio** (Python web UI). Code: demo/app.py (interface) and demo/analyse.py (task models).
- **Analyse a judgment:** paste text, upload a PDF (same extractor as the pipeline) or pick one of three example judgments from the held-out validation set (never trained on). The text is split into sentences (with rules for legal abbreviations like "Hon'ble", "S." and "vs.").
- **Outputs:** roles (each sentence coloured), entities (12 types highlighted), IPC sections (top 8 with probabilities; a tick for those above the tuned threshold), headnote (beam search, on a button because it takes a few seconds).
- **Honesty features:** each tab states the model's test score, the baseline and the best published score; a disclaimer on every page; generated text is called a draft.
- **Other tabs:** Draft (the base model continues a judgment), Ask (fill-in-the-blank scoring and the 30-question probe), Look inside (next-token probabilities and a surprise heat map), About.
- **Speed on the GPU:** analysis under 10 seconds; headnote 2–5 seconds; text generation about 137 tokens per second.

## Part D. Questions you may get

**Why mix in web text?** So the model also learns general English and doesn't over-fit to legal phrasing; domain models like BloombergGPT use the same idea.

**Why not use all 17.8 million High Court judgments?** Time, storage and compute. Our training budget was about 2.4B tokens, and legal text was already repeated 2.7 times.

**How do you know the cleaning worked?** Gate 1: we read 20 random cleaned documents by eye, and the counts at every step are logged in data/stats.json.

**Why 13-word shingles for decontamination?** Long enough that a match means copied text, not common legal phrasing; common shingles are ignored anyway.

**Is the data legal to use?** Yes: CC-BY-4.0 for the judgments, ODC-By for FineWeb-Edu; IL-TUR is CC-BY-NC-SA-4.0 (non-commercial use), which fits an academic project. We credit all sources.

**What happens if someone uploads a scanned PDF?** It has no text layer, so the demo says it couldn't read it and asks for pasted text.
