# Study Guide: Janya Billa (Data and Demo)

Your part: the problem and objectives, the data pipeline (download, extraction, cleaning, deduplication, decontamination and splits), the demo, and the conclusion and future scope. Your slides: **15–19**, in one block. You take over from Chirayu after slide 14 and present the last block, ending with the thank-you slide and questions. Slides 15 and 16 cover work Manasvini built; her guide has the details.

## Part A. Your slides, explained

### Slide 15: Methodology: fine-tuning on IL-TUR
**On the slide:** the input formats for the four tasks; baselines; training; model choice.

**What to say:** "For each task we start from the pretrained model, put a task token at the start, and add a small output layer. For roles, the input is the sentence with its neighbours, and the last token is classified into 13 roles. For entities, a causal model can't see the right-hand context, so we feed each chunk twice and tag the second copy, which can see the whole first copy. For IPC sections, we read the last 2,047 tokens of the facts and predict 100 sections at once. For headnotes, the model reads the start and end of the judgment and writes the headnote. Before any of this we built simple baselines: TF-IDF with logistic regression, a word-feature tagger and TextRank. We chose every setting on the development set; the test set was used only once."

### Slide 16: Results: downstream tasks
**On the slide:** grouped bar chart and four takeaways.

**What to say:** "Entities are our strongest result: 45.3, almost 19 points above the baseline and only 3.3 below a model built on InLegalBERT. On roles we beat the baseline, 43.2 against 40.1, but the best published model is at 69; our model overfits after two epochs. On IPC sections we beat the published 28.1 but not our own keyword baseline at 40.5; we found that in 7% of labels the section number is written in the facts, which a keyword model can just read. On headnotes we get ROUGE-L 0.260 against 0.281 for TextRank; ROUGE rewards copying sentences, and our headnotes are fluent but can contain errors. Now let me show you the demo."

### Slide 17: Demo
**On the slide:** two screenshots (entities, IPC sections).

**What to say:** Either run the live demo (see the Demo Guide) or describe the screenshots: "You paste a judgment or upload a PDF and press Analyse. In under ten seconds NyayaLM colours each sentence by its role, highlights entities like judges, courts and statutes, ranks the likely IPC sections, and can draft a headnote. Every tab shows that model's measured test score, so the user knows how much to trust it."

### Slide 18: Conclusion
**What to say:** "Three conclusions. One: it works from scratch: 109.5 million parameters, our own tokenizer, 2.4 billion tokens, all on one GPU. Two: it is useful for finding structure: 45.3 F1 on entities, close to the InLegalBERT-based model at 48.6. Three: generation needs care: headnotes are fluent but can get facts wrong, so we label them as drafts."

### Slide 19: Future scope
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
