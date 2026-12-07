# NyayaLM: Overall Study Guide

For all three of us. Read this first. It explains the whole project in plain words, gives every number you might be asked about, and lists the questions examiners are most likely to ask. The individual guides then go deeper into each person's part and slides.

## 1. The project in one minute

NyayaLM is a small language model for Indian court judgments that we built and trained ourselves, from nothing. "From nothing" means: we wrote the code that downloads and cleans the judgments, trained our own tokenizer, wrote the neural network and the training loop, and trained the model on our own GPU. We did not start from anyone else's model (no GPT, no BERT, no LLaMA weights), and we did not use any AI API anywhere, including for evaluation.

The model has 109.5 million parameters. It was pretrained on 2.4 billion tokens (half Indian judgments, half educational web text) in about 13 hours on one RTX 5070 GPU with 12 GB of memory. We then taught it to read 2,048 tokens at once instead of 1,024 (81 more minutes), and fine-tuned copies of it on four tasks from the IL-TUR benchmark:

- **Rhetorical roles**: label every sentence of a judgment (fact, argument, precedent, ruling and so on).
- **Legal entities**: find names of judges, courts, statutes, dates, parties and so on.
- **IPC sections**: guess which Indian Penal Code sections apply, from the facts of a case.
- **Headnotes**: write a short summary of a judgment.

Finally, we built a demo website (Gradio) where you paste a judgment and see all four outputs, each labelled with how accurate that model measured on the test set.

**One-line answer to "what did you achieve?"** On legal entity recognition our from-scratch model gets 45.3 F1, within 3.3 points of the best published model, which was built on InLegalBERT (a model pretrained on millions of documents). It beats simple baselines on two tasks, and we found and documented why it doesn't beat them on the other two.

## 2. Who presents what

The talk is split into three blocks. Each person presents one block from start to finish, then hands over once. Nobody speaks twice.

| Block | Presenter | Slides | Topic | Time |
|---|---|---|---|---|
| 1 | Manasvini | 1–7 | Title, why judgments, problem and objectives, literature survey, research gaps, novelty, system architecture | about 5 min |
| 2 | Chirayu | 8–14 | Tasks and evaluation, data description, data pipeline, tokenizer, model, pretraining, pretraining results | about 5 min |
| 3 | Janya | 15–19 | Fine-tuning, task results, demo, conclusion, future scope | about 5 min |
| – | All | 20–21 | References (show briefly), thank you and questions | – |

| Slide | Title | Presenter |
|---|---|---|
| 1 | Title | Manasvini |
| 2 | Why Indian judgments? | Manasvini |
| 3 | Problem statement and objectives | Manasvini |
| 4 | Literature survey | Manasvini |
| 5 | Research gaps | Manasvini |
| 6 | Novelty and contributions | Manasvini |
| 7 | System architecture | Manasvini |
| 8 | Methodology: tasks and evaluation | Chirayu |
| 9 | Data description | Chirayu |
| 10 | Methodology: data pipeline | Chirayu |
| 11 | Methodology: tokenizer | Chirayu |
| 12 | Model architecture | Chirayu |
| 13 | Methodology: pretraining | Chirayu |
| 14 | Results: pretraining | Chirayu |
| 15 | Methodology: fine-tuning on IL-TUR | Janya |
| 16 | Results: downstream tasks | Janya |
| 17 | Demo | Janya |
| 18 | Conclusion | Janya |
| 19 | Future scope | Janya |
| 20 | References | (show briefly, no talk) |
| 21 | Thank you | All |

The two handovers are at the end of slide 7 (Manasvini to Chirayu) and slide 14 (Chirayu to Janya). The presentation split does not follow who built what: you may present a part someone else built, so read that person's guide for the details behind your slides. Target about 45 seconds per slide, about 15 minutes in total. The speaker notes in the PowerPoint file repeat the key points for each slide.

The handover lines are: "Chirayu will now take you through how we built it." (end of slide 7) and "Janya will now show how we fine-tuned it and what it achieved." (end of slide 14).

## 3. Key ideas, explained simply

**Language model.** A program that predicts the next piece of text. Given "The appellant was convicted under Section", it assigns a probability to every possible next token. Trained on billions of tokens, it learns grammar, facts and document structure.

**Token and tokenizer.** Models don't read words or letters; they read tokens, which are chunks of text. Our tokenizer has 32,000 tokens. Common words like " appellant" are one token; rare words are split into pieces. "Byte-level BPE" means it starts from the 256 possible bytes and repeatedly merges the most frequent pairs, so it can encode any text and never meets an unknown character.

**Fertility.** Average tokens per word. Lower is better: the same text fits in fewer tokens. Ours is 1.375 on legal text.

**Transformer / decoder.** The neural network design behind modern language models. A decoder-only Transformer reads tokens left to right; each token can look at (attend to) all tokens before it, never after it. That is what "causal" means.

**Attention.** The mechanism that lets each token gather information from earlier tokens, with learned weights for how much to look at each one. We use 12 attention heads per layer, so 12 different "ways of looking".

**RoPE (rotary position embedding).** How the model knows word order. Instead of adding a position number, it rotates the attention vectors by an angle that depends on the position, so attention depends on how far apart two tokens are.

**SwiGLU, RMSNorm.** SwiGLU is the feed-forward layer inside each block, with a "gate" that controls what passes through. RMSNorm rescales the numbers flowing through the network to keep training stable. Both come from LLaMA.

**Parameters.** The learned numbers in the network: 109.5 million. GPT-2 small had 124 million, for comparison.

**Pretraining.** Training the model on lots of raw text to predict the next token. This is where it learns language and legal knowledge.

**Loss, perplexity, bits per byte.** Loss measures how surprised the model is by the real next token (lower is better). Our final legal loss is 2.32 nats per token. Perplexity = e^loss = 10.2, roughly "the model is as unsure as if it were choosing between about 10 equally likely tokens". Bits per byte converts the loss to a scale that doesn't depend on the tokenizer: 0.76 for legal text.

**Fine-tuning.** Taking the pretrained model and training it a little more on a specific labelled task, with a small extra output layer.

**Baseline.** A simple, non-neural method (like counting words with TF-IDF and using logistic regression) built first, to show what the neural model actually adds.

**Macro-F1.** F1 combines precision (how many predictions were right) and recall (how many true answers were found). Macro-F1 averages F1 over classes equally, so rare classes count as much as common ones. "Strict" (for entities) means the predicted span must match the exact start, end and type.

**ROUGE.** Measures word overlap between a generated summary and the official one. ROUGE-L uses the longest common subsequence. It rewards copying sentences, which is why extractive methods (TextRank) do well on it.

**Decontamination.** Removing any training document that overlaps a test document, so the model can't have seen the test answers during pretraining.

**Dev set vs test set.** We choose settings (epochs, learning rate, thresholds) using the development set only. The test set is used once, at the end, to report results. Choosing on the test set would be cheating.

## 4. The pipeline, step by step

1. **Data** (Janya). Download Supreme Court and High Court judgment PDFs (AWS Open Data, CC-BY-4.0) and FineWeb-Edu web text. Extract text, clean it, drop noisy and short documents, remove duplicates, remove anything overlapping the test sets, hold out 2,000 legal and 2,000 web documents for validation.
2. **Tokenizer** (Manasvini). Train a 32k byte-level BPE on 2 GB of our text. Group digits so "302" is one token.
3. **Pretraining** (Chirayu). Train the 109.5M model on 2.4B tokens, 4,578 steps of 524,288 tokens each, in about 13 hours.
4. **Context extension** (Chirayu). Train 381 more steps on 2,048-token windows of legal text only (81 minutes).
5. **Fine-tuning** (Manasvini). Four tasks, each compared with a baseline built first; best run chosen on dev data.
6. **Demo** (Janya). Gradio app that runs all four task models on a judgment.

Every stage had a **gate**: a check that had to pass before moving on (for example, the tokenizer must reproduce text exactly; the model must be able to memorise one batch; validation loss must fall steadily).

## 5. Numbers cheat sheet

| What | Number |
|---|---|
| Parameters | 109.5 million (12 layers, width 768, 12 heads, SwiGLU 2,048, vocab 32,000) |
| Training data | 273M tokens Supreme Court, 157M High Court, 1,254M FineWeb-Edu |
| Documents | 35,026 SC + 101,739 HC + 1,185,550 web (training) |
| Removed | SC: 1,647 OCR noise, 4,666 duplicates, 1,163 contaminated. HC: 10,083 / 3,264 / 521 |
| Tokenizer fertility | 1.375 tokens/word legal (single-digit version: 1.466) |
| Pretraining | 2.4B tokens, 4,578 steps × 524,288 tokens, ~13 h, 46.8k tokens/s, 8.8 GB VRAM |
| Mixture | 52% web, 30% Supreme Court, 17% High Court; legal text seen ~2.7 times |
| Learning rate | 6e-4 peak, cosine to 6e-5, 200 warm-up steps, AdamW |
| Final validation loss | legal 2.32 (perplexity 10.2), web 3.37 (perplexity 29.1) |
| Knowledge probe | 27/30 = 90% (chance 25%); 42M dry-run model 80% |
| Context extension | 381 steps, 200M tokens, 81 min; second-half loss 2.19 vs 2.29 first half (3.63 before) |
| Rhetorical roles | 43.2 macro-F1 (baseline 40.1, best published 69.0) |
| Legal entities | 45.3 strict macro-F1 (baseline 26.5, best 48.6) |
| IPC sections | 39.0 macro-F1 (baseline 40.5, best 28.1); 7% of gold labels leak into facts |
| Headnotes | ROUGE-L 0.260 (TextRank 0.281, best 0.33) |
| Hardware | RTX 5070 12 GB, Ryzen 7 9700X, 31 GB RAM, Windows 11 |

## 6. Questions the panel is likely to ask

**Why train from scratch instead of fine-tuning an existing model?** Two reasons. First, the project's goal was to learn and show every step of building a language model, which you can't do by downloading one. Second, it answers a real question: how much can a model learn from Indian legal data alone, on student hardware? Nobody had measured that.

**Why is your model worse than the best published results?** Those models start from encoders like InLegalBERT, pretrained on millions of documents with much more compute, often after general pretraining on billions of words. Ours learned everything from 2.4B tokens in 13 hours on one GPU. On entities we are only 3.3 points behind despite that.

**Why does a simple baseline beat you on IPC sections?** We checked. In 16% of test cases, the correct section number is written in the facts in a form the dataset's masking missed (like "undersection 302"). A keyword method picks that up directly. That's why we compare with our own baseline, and we report it honestly.

**Isn't the published LSI score (28.1) lower than both of yours?** Yes, and that is suspicious in itself. It likely uses a different setup. That's another reason we don't claim to beat it.

**Can the model generate false information?** Yes. Headnotes are fluent but can get facts wrong, for example who argued what. That is why the demo labels them as drafts and shows the measured score. Classification outputs (roles, entities, sections) are more reliable.

**How do you know test data didn't leak into training?** We removed every pretraining document that shared more than 5% of its 13-word sequences with any test or validation document of the benchmarks (1,684 legal documents removed), and we chose all settings on the development set only.

**Why a decoder (GPT-style) and not an encoder (BERT-style)?** A decoder can both classify and generate text (we need generation for headnotes), and its training objective (next-token prediction) uses every token as a training signal.

**Why 110M parameters and 2.4B tokens?** Research on compute-optimal training (Chinchilla) suggests about 20 tokens per parameter; 110M × 20 ≈ 2.2B. It also fits our GPU memory and a one-night training budget.

**What would you do with more time?** Whole-document context for rhetorical roles, a CRF layer for entities, faithfulness checks for headnotes, more data, Indian languages, and question answering about a judgment.

**Is it usable by a real litigant?** Not yet as a source of truth. It is a research prototype that shows the structure of a judgment and a draft summary. It is not legal advice, and the demo says so on every page.

## 7. Honest limitations (say these yourself before you're asked)

- Reads at most 2,048 tokens; long judgments are cut.
- English only.
- Rhetorical role data covers only competition-law and income-tax cases; IPC data only criminal cases.
- Generated text can contain errors.
- One training run per setting (one seed), so differences under a point are not meaningful.

## 8. Files you should know

- Presentation: NyayaLM_Presentation.pptx
- Report: NyayaLM_Project_Report.docx / .pdf
- Paper: NyayaLM_IEEE_Paper.pdf (LaTeX source zipped for Overleaf)
- Code, results and README: github.com/Champion2049/NyayaLM (private; trained weights in the v1.0 release)
- PLAN.md in the repository has every gate result in detail.
