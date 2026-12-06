# Study Guide: Manasvini Kandikonda (Tokenizer, Tasks and Evaluation)

Your part: the literature survey and research gaps, the tokenizer, the four downstream tasks with their baselines and fine-tuning, and the results analysis. Your slides: **1–7**, in one block. You open the talk and present the first block, then hand over to Chirayu after slide 7.

## Part A. Your slides, explained

### Slide 1: Title
**On the slide:** the project name, a one-paragraph description and the team and guide.

**What to say (about 30 s):** "Good morning. We are Team 2. Our project is NyayaLM, a language model for Indian court judgments that we built entirely from scratch: our own data pipeline, our own tokenizer, our own model and training code, trained on a single 12 GB GPU, with no pretrained weights and no AI APIs. I'm Manasvini, with Chirayu and Janya, under the guidance of Dr. Priyanka Vivek. Let me start with why we chose this problem."

### Slide 2: Why Indian judgments?
**On the slide:** three reasons: long and dense, legal English, huge volume.

**What to say (about 45 s):** "Court judgments are the main record of Indian law, but they are hard to read. A Supreme Court judgment in our corpus is about 5,900 words long, and facts, arguments, precedents and the ruling are mixed together in one block. Meaning is carried by section numbers, party roles and citations that non-lawyers struggle with. And there are crores of pending cases and openly published collections of nearly 18 million High Court judgments, far more than anyone can read. Most language models are trained on general web text, so they are not built for this."

### Slide 3: Problem statement and objectives
**On the slide:** four objective cards and the problem statement.

**What to say:** "Our problem: can a small team build a useful legal language model without borrowing anyone's weights, and how close can it get to models built on much larger pretrained encoders? Four objectives: build everything from scratch; teach it Indian legal text on one 12 GB GPU; measure it honestly against baselines and published results on the IL-TUR benchmark; and make it usable through a demo that shows its own accuracy. Next, what has been done before."

### Slide 4: Literature survey
**On the slide:** one table of seven rows: the work, its key idea, and how it shapes NyayaLM. The top four rows are general language models; the bottom three are legal NLP.

**What to say (about 60 s):** "We built on two strands of work. From general language models: the Transformer replaced recurrence with attention, and GPT-2 showed that one decoder trained to predict the next word learns many tasks; that is our objective. LLaMA combined RMSNorm, SwiGLU and rotary positions, and we use that block at 110M; RoPE is also what let us extend the context to 2,048 tokens. Chinchilla showed that about 20 tokens per parameter is compute-optimal, which is why 2.4 billion tokens suits our model. TinyStories and phi-1 showed that small models on clean data do well, which is our bet too. On the legal side, LEGAL-BERT and InLegalBERT adapted BERT to legal text; InLegalBERT was re-trained on 5.4 million Indian legal documents. Both start from pretrained encoders and cannot generate text. IL-TUR collects Indian legal tasks with a leaderboard, and we use four of them. The best task models, for rhetorical roles, statutes and summaries, all start from large pretrained models; they are what we compare against."

**If asked about a specific paper:** the rhetorical-role dataset's best model is a multi-task BERT at 69.0 F1; LeSICiN does statute identification with a graph; IN-Abs is the summarisation dataset, where Legal-LED does best.

### Slide 5: Research gaps
**What to say:** "Four gaps. One: there is no Indian legal language model trained from scratch, so nobody knows what in-domain data alone can do. Two: legal pretraining is done on clusters; what can one consumer GPU do? Three: published scores rarely include simple baselines, decontamination or leakage checks. Four: research models stay in papers; there is no open tool that shows its own accuracy. Here is what is new in our work."

### Slide 6: Novelty and contributions
**On the slide:** five contributions.

**What to say:** Go through them in order, one sentence each.
- **Fully from scratch.** Every component is our code; no borrowed weights. Most legal models start from BERT.
- **Legal-aware tokenizer.** Section numbers like 302 are one token; legal text is 6% shorter (Chirayu will explain).
- **One consumer GPU.** 110M parameters, 2.4B tokens in about 13 hours, then 2,048-token context in 81 minutes.
- **Strict, honest evaluation.** Baselines first, decontamination, choosing models only on the development set. This is how we found a label leak in one benchmark task.
- **Self-measuring demo.** Each output shows its own test score.

**If asked "what is actually new?":** No one had trained an Indian legal language model from scratch and measured it against the benchmark; and our evaluation found a leak in the LSI task.

### Slide 7: Methodology: tasks and evaluation
**On the slide:** a table of the four IL-TUR tasks (output, data, metric) and three evaluation rules.

**What to say (about 60 s):** "Before training anything, we fixed how we would measure it. We use four IL-TUR tasks. Rhetorical roles: label every sentence with one of 13 roles, scored by macro-F1. Legal entities: find spans of 12 entity types, scored by strict macro-F1, where a span counts only if its type and both boundaries are exact. Statute identification: predict which of 100 IPC sections apply from the case facts. And headnotes: write the summary of a judgment, scored by ROUGE. Each task has a public, human-labelled test set and a published best score. We followed three rules. Baselines first: a simple non-neural model for every task, so we know what the neural model adds. Clean test sets: any training document that shares more than 5% of its 13-word shingles with test text is removed. And all choices, epochs, thresholds and settings, are made on dev data, never on test."

**If asked "why macro-F1?":** it averages the F1 of each class, so rare classes such as overruled precedent count as much as common ones.

**Handover:** "Chirayu will now take you through how we built it."

## Part B. Deep dive: the tokenizer

- **BPE in one line:** start with 256 byte symbols; repeatedly merge the most frequent adjacent pair into a new symbol until there are 32,000.
- **Pre-tokenisation:** before BPE, text is split by a regular expression (adapted from GPT-2) into words, numbers and punctuation; merges never cross these boundaries. Our change: numbers are chunks of at most 3 digits that keep their leading space, so " 302" is a candidate for one token. NFKC normalisation unifies look-alike characters.
- **Training sample:** 700 MB Supreme Court, 300 MB High Court and 1 GB FineWeb-Edu from the training split (validation never seen).
- **Fertility check:** 500 legal and 500 web held-out documents: grouped 1.375 legal / 1.406 web; single-digit 1.466 / 1.460. Round-trip failures: 0.
- **Examples (real output):** " Section 302 of the IPC" → [ Section][ 302][ of][ the][ IPC] = 5 tokens (single digits: 8). " the appellant and respondent" → 4 tokens. "Hon'ble" is NOT one token (Hon + ' + ble); don't claim it is.
- **Special tokens (ids 0–9):** <|endoftext|> (document boundary, also starts every input), <|pad|>, <|sep|>, <|task_rr|>, <|task_ner|>, <|task_lsi|>, <|task_summ|>, <|summary|>, two reserved.

## Part C. Deep dive: the tasks

| Task | Data | Our input | Output layer | Loss |
|---|---|---|---|---|
| Rhetorical roles | 80/10/10 judgments (competition law + income tax), 16,845 training sentences, 13 roles | 2 previous sentences (64 tokens each) + current (192) + next (64) | last token → 13 classes | cross-entropy, class weights = √(inverse frequency) |
| Legal NER | 105 judgments, 12,588 spans, 12 types, 3-fold cross-validation | 250-token chunk fed twice | every token of the 2nd copy → 25 BIO tags | cross-entropy |
| IPC sections | 42,750 / 10,181 / 13,019 cases, 100 sections, ~3.7 labels per case | last 2,047 tokens of the facts | mean of all tokens → 100 sigmoids | binary cross-entropy with positive weights |
| Headnotes | 7,030 training, 100 test judgments (IN-Abs) | first 900 + last 400 tokens + the summary token | the model's own next-token layer | next-token loss on the headnote only |

- **Why feed the NER chunk twice?** In a causal model each token sees only what came before. Tagging needs the right side too (is "Section" followed by "302"?). In the second copy, every token can attend to the whole first copy, so it effectively sees both sides.
- **BIO tags:** B- = beginning of an entity, I- = inside, O = outside. 12 types × 2 + O = 25 tags. Converting gold spans to tags and back scores 96.8, so the scheme isn't the bottleneck.
- **Training settings:** AdamW, learning rate 5e-5 (new layer ×10), 5% warm-up then linear decay, dropout 0.1, gradient clipping 1.0, early stopping on dev, seed 1337. RR batch 32; NER batch 16; LSI batches of similar length with 8-step accumulation; headnotes 4 × 4.
- **Headnote decoding:** beam search with 4 beams, no repeated 3-word sequences, at least 100 tokens.
- **Follow-up runs:** RR with lr 2e-5 and dropout 0.2 → dev 42.7 (worse), kept the original. NER up to 15 epochs → dev better, kept (45.3, was 43.9). LSI up to 6 epochs → dev better, kept (39.0, was 38.1). Choice was always by dev score.

## Part D. Deep dive: baselines and metrics

- **RR baseline:** TF-IDF of the sentence and its neighbours + relative position → logistic regression with balanced class weights (C = 0.5 chosen on dev). Test 40.1.
- **NER baseline:** per-word features (the word, lowercase form, capitalisation, shape like "Xxxx" or "dd", prefixes/suffixes, neighbouring words) → linear classifier (SGD, log loss) over BIO tags. Test 26.5 (folds 24.8 / 26.5 / 28.1).
- **LSI baseline:** TF-IDF → one logistic regression per section; threshold 0.55 tuned on dev. Test 40.5.
- **SUMM baselines:** lead-k (first sentences up to 550 words) ROUGE-L 0.226; TextRank (graph of sentence similarities, top-ranked sentences up to 550 words) 0.281.
- **Macro-F1:** compute F1 for each class, then average equally. **Strict** NER: type and both boundaries must match exactly (after trimming spaces and punctuation at the edges).
- **ROUGE-1/2/L:** overlap of single words / word pairs / longest common subsequence with the official headnote, with stemming.

## Part E. Results analysis you should be able to explain

- **Entities by type (F1):** date 87.0, court 76.2, statute 67.6, judge 56.7, case number 51.5, appellant's counsel 38.4, respondent's counsel 37.1, precedent 36.6, authority 35.8, witness 21.0, respondent 18.2, appellant 17.2. Fixed-format types are easy; parties and witnesses are names whose role is stated far away.
- **Roles:** 46.8 on income-tax, 40.5 on competition-law judgments. Training loss 1.32 → 0.10 while dev F1 peaked at epoch 2: overfitting. The rarest role (overruled precedent) has only 3 training sentences.
- **LSI leak:** a script searched each case's facts for its own gold section numbers. 16.1% of test cases mention at least one verbatim (e.g. "undersection 302", missed by the anonymisation), covering 7.0% of gold labels. Also 25% of facts are longer than 2,048 tokens, so we see only the end.
- **Headnotes:** average 436 words (references: median 598). Errors seen: an argument given to the wrong party; regular-bail order described with anticipatory-bail wording; copied OCR artefacts.

## Part F. Questions you may get

**Why compare with baselines at all?** A neural score means little alone. Baselines show what the model adds, and here they revealed the LSI leak.

**Why macro-F1 instead of accuracy?** Classes are very unbalanced; accuracy would reward predicting only the common classes.

**Why not use BERTScore or an LLM judge for summaries?** Both rely on pretrained models, which our from-scratch rule forbids. We use ROUGE and plan human ratings.

**Why did you not beat 69.0 on roles?** That model is a multi-task BERT built on large-scale pretraining. Ours overfits the small training set and sees only nearby sentences.

**Is 3-fold cross-validation the official NER protocol?** Yes; IL-TUR's L-NER uses 3 folds over 105 documents, and we report the mean, as the leaderboard does.
