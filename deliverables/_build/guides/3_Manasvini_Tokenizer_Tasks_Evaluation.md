# Study Guide: Manasvini Kandikonda (Tokenizer, Tasks and Evaluation)

Your part: the literature survey and research gaps, the tokenizer, the four downstream tasks with their baselines and fine-tuning, and the results analysis. Your slides: **4, 5, 6, 11, 14 and 15**.

## Part A. Your slides, explained

### Slide 4: Literature survey: language models
**On the slide:** a table of six works, what each did and what we used.

**What to say (about 50 s):** "Our model builds on six lines of work. The Transformer from 2017 replaced recurrence with attention. GPT-2 showed that one decoder trained to predict the next word learns many tasks; we use the same objective. LLaMA combined RMSNorm, SwiGLU and rotary positions; we use that block design at 110M. RoPE, the rotary embedding, is also what let us extend the context. The Chinchilla paper showed that about 20 tokens per parameter is compute-optimal, which is why 2.4 billion tokens suits our 110M model. And TinyStories and phi-1 showed that small models trained on clean, focused data can do surprisingly well, which is our bet too."

### Slide 5: Literature survey: legal NLP
**What to say:** "On the legal side: LEGAL-BERT pretrained BERT on European, UK and US law. InLegalBERT re-trained a legal BERT on 5.4 million Indian legal documents; it gives the best results on several Indian tasks. IL-TUR is the benchmark that collects Indian legal tasks with a leaderboard; we use four of them. For our individual tasks: the rhetorical-role dataset with 69.0 F1 from a multi-task BERT, LeSICiN for statute identification, and IN-Abs for summarisation, where Legal-LED does best. All of these start from large pretrained models."

### Slide 6: Research gaps
**What to say:** "Four gaps. One: there is no Indian legal language model trained from scratch, so nobody knows what in-domain data alone can do. Two: legal pretraining is done on clusters; what can one consumer GPU do? Three: published scores rarely include simple baselines, decontamination or leakage checks. Four: research models stay in papers; there is no open tool that shows its own accuracy. Chirayu will now explain what is new in our work."

### Slide 11: Methodology: tokenizer
**On the slide:** fertility table, why grouped digits, special tokens, checks.

**What to say:** "We trained our own byte-level BPE tokenizer with 32,000 tokens, on 2 GB of our corpus, half legal and half web. Byte-level means it can encode any text without unknown tokens. We compared two versions. One splits every digit separately; the other keeps numbers in groups of up to three digits with their leading space. On legal text the grouped version needs 1.375 tokens per word against 1.466, 6% fewer, and 'Section 302' becomes two tokens instead of five. So the same window holds more of a judgment. We added special tokens for document boundaries, separators and the four tasks. It reproduces 1,000 test documents exactly."

### Slide 14: Methodology: fine-tuning on IL-TUR
**On the slide:** the input formats for the four tasks; baselines; training; model choice.

**What to say:** "For each task we start from the pretrained model, put a task token at the start, and add a small output layer. For roles, the input is the sentence with its neighbours, and the last token is classified into 13 roles. For entities, a causal model can't see the right-hand context, so we feed each chunk twice and tag the second copy, which can see the whole first copy. For IPC sections, we read the last 2,047 tokens of the facts and predict 100 sections at once. For headnotes, the model reads the start and end of the judgment and writes the headnote. Before any of this we built simple baselines: TF-IDF with logistic regression, a word-feature tagger and TextRank. We chose every setting on the development set; the test set was used only once."

### Slide 15: Results: downstream tasks
**On the slide:** grouped bar chart and four takeaways.

**What to say:** "Entities are our strongest result: 45.3, almost 19 points above the baseline and only 3.3 below a model built on InLegalBERT. On roles we beat the baseline, 43.2 against 40.1, but the best published model is at 69; our model overfits after two epochs. On IPC sections we beat the published 28.1 but not our own keyword baseline at 40.5; we found that in 7% of labels the section number is written in the facts, which a keyword model can just read. On headnotes we get ROUGE-L 0.260 against 0.281 for TextRank; ROUGE rewards copying sentences, and our headnotes are fluent but can contain errors. Janya will now show the demo."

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
