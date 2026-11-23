# NyayaLM: a small legal language model for Indian court judgments, trained from scratch

Execution plan for a three-person team. Follow it top to bottom. Every phase ends with a **gate**: a check that must pass before you start the next phase. If a gate fails, use that phase's fallback section and don't skip ahead.

---

## 0. Decision summary

| Item | Decision |
|---|---|
| Domain | Indian court judgments (Supreme Court and High Courts), in English |
| What the model does | Reads a judgment and (1) labels each sentence's role (facts, arguments, reasoning, decision), (2) extracts legal entities, (3) predicts the IPC sections involved, (4) drafts a headnote-style summary |
| Model | Decoder-only transformer, about 110M parameters, 32k BPE vocabulary, context 1024 then extended to 2048 |
| Pretraining data | About 2.4B training tokens: about half general English (FineWeb-Edu), half Indian legal text, with legal text seen at most twice |
| Downstream data | IL-TUR benchmark tasks (human-labelled, public): RR, L-NER, LSI, SUMM |
| Hardware | Your PC: RTX 5070 12 GB, Ryzen 7 9700X, 31 GB RAM, 159 GB free on C:. **Measured** at about 59,000 tokens/s for this model size |
| Pretraining time | About 11–12 hours of GPU time, plus about 1 hour for context extension |
| Rules | No pretrained weights, no pretrained tokenizer, no external AI APIs, anywhere in the pipeline, including evaluation |

### Why this domain

- **Data is plentiful and openly licensed.** The Supreme Court dataset (~35K judgments, 1950 to present) and the High Court dataset (17.8M judgments from 25 courts) are both CC-BY-4.0 on the AWS Open Data Registry, downloadable without an AWS account.
- **Human-labelled evaluation already exists.** IL-TUR provides Indian legal tasks with published baselines. You never need an LLM to create labels, so the "no external AI" rule holds.
- **It maps to a real gap.** The market research (Gap "Litigants who can't follow their own court case") found that district courts hold about 4.67 crore pending cases, and that litigants depend on lawyers to explain orders written in English legal language. A model that breaks a judgment into its parts is a credible first step toward that problem.
- **Alternatives considered and rejected.** Health insurance policy wordings and tax notices are better product problems, but their public corpora are far too small (tens of millions of tokens at most, and notices are private) to pretrain a model from scratch. A general Hindi model has abundant data but no clear domain identity or task benchmark.

### What this model will not do (put this in the report)

A 110M model trained from scratch will write fluent, judgment-like text, but it will also invent facts. The summariser is a draft, not a source of truth. The demo must say "Not legal advice. Summaries may contain errors" on every output. The classification tasks (roles, entities, statutes) are where it can be measurably useful.

---

## 1. Will it train on your PC? Yes. Measured numbers

A benchmark ran on this machine on 22 Nov 2026 (PyTorch 2.11.0+cu128, bf16 autocast, fused AdamW, eager mode, SDPA attention):

| Model | Micro-batch × seq | Tokens/s | Peak VRAM | Hours per 1B tokens |
|---|---|---|---|---|
| 34M (d=512, 8 layers) | 16 × 1024 | 134,447 | 6.7 GB | 2.1 |
| 98M (d=768, 12 layers) | 8 × 1024 | 59,327 | 6.3 GB | 4.7 |
| 98M | 4 × 1024 | 55,866 | 3.9 GB | 5.0 |
| 98M | 16 × 1024 | 30,831 | 11.2 GB | 9.0 (too close to the 12 GB limit) |
| 320M (d=1024, 24 layers) | 8 × 1024 | 762 | 15.0 GB | 365 (does not fit) |

Three things this tells you:

1. **~110M parameters is the right size.** It trains 2.4B tokens in about 11–12 hours. 320M does not fit.
2. **Windows silently spills to system RAM when VRAM runs out**, which is why the 320M run (and the 16 × 1024 run) became much slower instead of crashing. Turn this off so you get a clear out-of-memory error instead: NVIDIA Control Panel → Manage 3D settings → **CUDA - Sysmem Fallback Policy → Prefer No Sysmem Fallback**. Keep peak VRAM under about 9 GB.
3. **`torch.compile` does not work on native Windows** (no Triton). Eager mode is fine and is what the numbers above used. Optional: you already have WSL2 Ubuntu installed; compile there might give 1.2–1.5× (not measured). Don't depend on it.

Already verified on this PC: `torch 2.11.0+cu128`, CUDA available, `sm_120` in the arch list. Python 3.12.9.

---

## 2. Constraints checklist (the "from scratch" rules)

Allowed:
- PyTorch, NumPy, PyArrow, `datasets` (only to download raw text), `tokenizers` (only its BPE **training** code; you train the tokenizer yourselves), PyMuPDF (PDF text extraction), `datasketch` (near-duplicate detection), scikit-learn (baselines and metrics), `rouge-score`, TensorBoard, Gradio, tqdm, `awscli` or `boto3`.

Not allowed:
- Any pretrained model weights or pretrained tokenizer (no GPT-2 tokenizer, no `from_pretrained`).
- Hugging Face `transformers` model classes. Write the model yourselves (section 6).
- External AI APIs for data generation, labelling or evaluation.
- **BERTScore.** IL-TUR reports it, but it uses a pretrained model. Report ROUGE only and say why.
- OCR models. Skip scanned PDFs instead (section 4.3).

Write this list into the README so examiners can check it.

---

## 3. Phase 0 — Environment (half a day, all three people)

```bash
pip install numpy pyarrow datasets tokenizers pymupdf datasketch scikit-learn rouge-score tensorboard gradio tqdm awscli
```

Windows settings on the training PC:
- Sysmem fallback off (section 1).
- Never sleep while plugged in: `powercfg /change standby-timeout-ac 0` and `powercfg /change hibernate-timeout-ac 0`.
- Exclude the project's `data/` folder from Windows Defender real-time scanning. Scanning millions of small files slows extraction badly.
- Put the project on C: (159 GB free). Budget: 30 GB raw downloads at any one time (delete after extraction), 15 GB cleaned text, 6 GB token shards, 10 GB checkpoints.

Repository layout to create:

```
nyayalm/
  config/            model and training YAML files
  data/              (gitignored) raw/, text/, tokens/
  src/
    download_sc.py   Supreme Court tars + parquet metadata
    download_hc.py   High Court tars for selected courts/years, streaming
    download_web.py  FineWeb-Edu sample-10BT, streaming, stops at a token budget
    extract.py       PDF -> clean text, scanned-page detection
    clean.py         normalisation, boilerplate removal, language filter
    dedup.py         exact + MinHash near-duplicate removal
    decontam.py      removes IL-TUR evaluation documents from pretraining text
    train_tokenizer.py
    tokenize_shards.py   text -> uint16 .bin memmaps + index
    model.py         the transformer
    data_loader.py   weighted random-window sampler over shards
    train.py         pretraining loop with exact resume
    extend_ctx.py    1024 -> 2048 continuation
    finetune/        rr.py, ner.py, lsi.py, summ.py
    baselines/       tfidf_lr.py, lead_k.py, textrank.py
    eval/            perplexity.py, tasks.py, samples.py
    demo/app.py      Gradio app
  tests/             unit tests for model shapes, loader, tokenizer round-trip
  runs/              (gitignored) checkpoints, TensorBoard logs
  README.md, PLAN.md, REPORT.md
```

Use git from day one. Commit configs with every run so results are reproducible. Fix `seed=1337` everywhere.

**Gate 0:** `python -c "import torch;print(torch.cuda.get_arch_list())"` shows `sm_120`, and `aws s3 ls s3://indian-supreme-court-judgments/data/tar/ --no-sign-request` lists years.

---

## 4. Phase 1 — Data (days 1–5, owner: Person A)

### 4.1 Token budget

| Source | Target unique tokens | Epochs | Training tokens |
|---|---|---|---|
| FineWeb-Edu (general English, ODC-By) | 1.2B | 1 | 1.2B |
| Supreme Court judgments | ~185M words (~250M tokens), measured during download | ~2.8 | ~0.7B |
| High Court judgments | 130M words (~175M tokens), sampled across courts 2015–2026 | ~2.8 | ~0.5B |
| **Total** | | | **about 2.4B** |

**Measured after Phase 2 (exact, our tokenizer):** web 1,254M, Supreme Court 273M, High Courts 157M unique training tokens. Legal (430M) is repeated about 2.67 times so legal and web each give roughly half of 2.4B training tokens. Sampling weights: web 0.522, SC 0.304, HC 0.174 (`config/pretrain.yaml`).

**Revised 22 Nov 2026:** High Court collection cut from 330M to 130M words to save ~25 GB of download traffic on a ~34 Mbit/s connection. Legal text is repeated about 2.8 times instead of 1.5–2. Muennighoff et al. (2023), *Scaling Data-Constrained Language Models*, found repetition up to about 4 epochs costs very little versus fresh data.

Tokens are measured with your own tokenizer, so the final split is fixed after Phase 2. Until then, estimate tokens as words × 1.35.

### 4.2 Downloads

**Supreme Court** (~52 GB total including regional PDFs; you only need English):
```bash
aws s3 sync s3://indian-supreme-court-judgments/metadata/parquet/ data/raw/sc/metadata/ --no-sign-request
# per year, English only:
aws s3 cp s3://indian-supreme-court-judgments/data/tar/year=2023/english/english.tar data/raw/sc/2023/ --no-sign-request
```
Some years are split into `part-*.tar` files when over 1 GB, so `download_sc.py` must list each year's folder first and download every tar it finds. Skip `regional/` for now (see stretch goals).

**High Courts** (1.25 TiB total, so never sync everything). `download_hc.py` should:
1. Sync the parquet metadata only: `aws s3 sync s3://indian-high-court-judgments/metadata/parquet/ data/raw/hc/metadata/ --no-sign-request`
2. Pick courts with mostly English, text-based judgments. Start with Delhi, Bombay (`court=27_1`), Madras, Kerala, Karnataka, Gujarat, Punjab & Haryana, Allahabad (`court=9_13`). Use `court-codes.json` from the repo for codes.
3. Pick recent years first (2025 back to 2015). Recent PDFs are more likely to be digital text, not scans.
4. Download one tar, extract text, delete the tar, append to the token counter. Stop when legal unique tokens reach 700M.

**FineWeb-Edu** (`HuggingFaceFW/fineweb-edu`, config `sample-10BT`): stream with `datasets.load_dataset(..., streaming=True)` and write text in 100 MB JSONL shards until 1.2B estimated tokens. Keep documents with the dataset's `int_score >= 3`.

**IL-TUR** (`Exploration-Lab/IL-TUR` on Hugging Face; folders `rr`, `lner`, `lsi`, `summ`): download now, because Phase 1 needs the test documents for decontamination. Read the dataset card for its license and record it. If it says research-only, that is fine for an academic project; state it in the report.

### 4.3 PDF extraction rules (`extract.py`)

For each PDF with PyMuPDF:
- **Scanned-page test:** if a page yields fewer than 200 characters of text, count it as scanned. If more than 30% of pages are scanned, drop the document. Log the drop rate per court and year. If it exceeds 50% for a court, switch courts.
- Remove repeated headers and footers: lines that appear on more than 50% of pages of the same document.
- Remove line numbers and page numbers (lines that are only digits, or "Page 3 of 12" patterns).
- Rejoin hyphenated line breaks (`judg-\nment` → `judgment`) and join lines inside paragraphs. Keep blank lines between paragraphs.
- Normalise Unicode (NFKC), curly quotes to straight, collapse whitespace.
- Drop documents under 300 words (one-line adjournment orders are noise).
- Language filter: drop documents where fewer than 80% of letters are ASCII Latin (catches Hindi orders mixed into English folders).
- Use `multiprocessing.Pool(14)`. The CPU has 16 threads; leave two free.

Output: `data/text/{sc,hc,web}/shard_XXXX.jsonl` with fields `id, source, court, year, text`.

### 4.4 Deduplication (`dedup.py`)

1. Exact duplicates: SHA-1 of normalised text.
2. Near duplicates within legal text: MinHash (128 permutations, 5-word shingles), LSH threshold 0.8. High Courts publish the same order under several case numbers, so expect a noticeable drop.

### 4.5 Decontamination (`decontam.py`), do not skip

The IN-Abs summarisation test set contains Supreme Court judgments, and other IL-TUR test sets come from Indian judgments too. If they're in pretraining text, your scores are invalid.

- For every IL-TUR **validation and test** document, compute 13-word shingles.
- Drop any pretraining document sharing more than 5% of those shingles with an evaluation document.
- Log how many were removed per task. Put the number in the report.

### 4.6 Validation splits

Hold out by document, before tokenisation: 2,000 FineWeb documents → `val_web`, and 2,000 legal documents (half SC, half HC) → `val_legal`. Never train on them.

### 4.7 Fallbacks

- High Court extraction too slow or too scanned: lower the legal target to 450M unique tokens and raise the Supreme Court epochs to 3. Training tokens stay near 2.4B.
- AWS download slow: use the HTTPS URLs (`https://indian-supreme-court-judgments.s3.amazonaws.com/...`) with a download manager that resumes.

**Gate 1:** cleaned, deduplicated, decontaminated text exists for all three sources; you've read 20 random legal documents by eye and they look like clean paragraphs; the counts table (documents, words, drop rates, duplicates removed, contamination removed) is saved to `data/stats.json`.

---

## 5. Phase 2 — Tokenizer (day 5, owner: Person C)

- Byte-level BPE, vocabulary **32,000**, trained with the `tokenizers` library's trainer on a 2 GB sample: 1 GB legal, 1 GB web.
- Byte-level means there are no unknown tokens. Use NFKC normalisation and a pre-tokenizer that splits on whitespace and punctuation, with digits split into single digits (helps section numbers and dates).
- Special tokens (fixed IDs 0–9): `<|endoftext|>`, `<|pad|>`, `<|sep|>`, `<|task_rr|>`, `<|task_ner|>`, `<|task_lsi|>`, `<|task_summ|>`, `<|summary|>`, plus two spares.
- 32,000 fits in `uint16`, which halves storage for token shards.

Checks:
- Round-trip: `decode(encode(x)) == x` on 1,000 random documents.
- Fertility (tokens per word): report it separately for legal and web text. Aim for under 1.4 on legal text. Common legal phrases ("Section", "appellant", "respondent", "Hon'ble", "IPC") should be single tokens. Print them to check.

Then `tokenize_shards.py`: append `<|endoftext|>` after every document and write flat `.bin` memmaps per source: `tokens/web_train.bin`, `tokens/sc_train.bin`, `tokens/hc_train.bin`, `tokens/val_web.bin`, `tokens/val_legal.bin`. Record exact token counts in `tokens/meta.json`. Now finalise the epoch table in 4.1.

Optional for the report: also implement a 200-line BPE trainer in pure Python and show it matches the library's merges on a small corpus. This demonstrates you understand the tokenizer, without slowing the real pipeline.

**Gate 2:** round-trip passes; fertility numbers recorded; `meta.json` exists with token counts.

---

## 6. Phase 3 — Model (days 1–5 in parallel with data, owner: Person B)

### 6.1 Architecture (`model.py`)

| Setting | Value |
|---|---|
| Layers | 12 |
| Hidden size (d_model) | 768 |
| Attention heads | 12 (head dim 64) |
| Feed-forward | SwiGLU, hidden 2048 |
| Normalisation | RMSNorm, pre-norm |
| Positions | RoPE, base 10,000 |
| Attention | `F.scaled_dot_product_attention(is_causal=True)` |
| Biases | none |
| Embeddings | tied input/output, vocab 32,000 |
| Dropout | 0 for pretraining, 0.1 for fine-tuning |
| Init | normal(0, 0.02); output projections of attention and MLP scaled by 1/sqrt(2 × layers) |
| Parameters | about 85M in the blocks + 24.6M embeddings ≈ **110M** |

This is the same shape as the 98M model benchmarked in section 1, with a larger vocabulary, so expect throughput around 55–59k tokens/s.

### 6.2 Unit tests (`tests/`)

- Output shape is `(B, T, vocab)`; loss at initialisation is close to ln(32,000) ≈ 10.37.
- Causality: changing token t must not change logits at positions before t.
- RoPE: same output with and without a KV cache during generation.
- **Overfit test:** one batch of 8 × 256 tokens, 300 steps, loss must fall below 0.1.

### 6.3 Generation

Write `generate()` with a KV cache, temperature, top-k, top-p and a repetition penalty. You need it for the summariser and the demo.

**Gate 3:** all tests pass, including the overfit test.

*Result (2026-11-22): passed.* 10/10 CPU tests pass. The overfit test on the full 109.5M model took 22 s and peaked at 3.27 GB VRAM. Loss went from 10.46 to 0.0007 in 300 steps, falling below 0.1 by step 100 (`runs/overfit_test.json`).

---

## 7. Phase 4 — Pretraining (days 6–8, owner: Person B; GPU busy about 13 hours)

### 7.1 Data loader (`data_loader.py`)

nanoGPT-style random windows: for each sequence, pick a source with probability proportional to its planned training tokens (4.1), then a uniform random offset in that source's memmap, and read 1,025 tokens (1,024 inputs + shifted targets). The sampling RNG is seeded by `(seed, step)`, so resuming reproduces the exact data order. Pin memory and use a background thread to prepare the next batch.

### 7.2 Hyperparameters

| Setting | Value |
|---|---|
| Sequence length | 1,024 |
| Micro-batch | 8 sequences (about 6.3 GB VRAM measured) |
| Gradient accumulation | 64 → **524,288 tokens per step** |
| Total steps | about 4,600 (2.4B ÷ 524,288) |
| Optimiser | AdamW, β = (0.9, 0.95), eps 1e-8, weight decay 0.1 (not on norms or embeddings), `fused=True` |
| Learning rate | peak 6e-4, 200 warmup steps, cosine decay to 6e-5 |
| Gradient clipping | 1.0 |
| Precision | bf16 autocast; master weights fp32 |
| TF32 | on (`torch.backends.cuda.matmul.allow_tf32 = True`) |

### 7.3 Logging and checkpoints

- Every 10 steps: train loss, learning rate, gradient norm, tokens/s, VRAM to TensorBoard and a CSV.
- Every 250 steps (about 37 minutes): validation loss on 2M tokens each of `val_web` and `val_legal`; generate three samples from fixed legal prompts ("The appellant was convicted under Section", "IN THE HIGH COURT OF", "We have heard learned counsel for"); save a checkpoint.
- Checkpoint = model, optimiser, step, RNG states, config. Keep the last 3 plus the best by `val_legal`. Write to a temp file, then rename, so a crash mid-save can't corrupt the only copy.
- `train.py --resume` must restore everything. **Test it in the dry run** by killing the process and resuming.

### 7.4 Dry run first (about 1 hour)

Run the full pipeline with a 34M model (d=512, 8 layers) on 300M tokens (about 40 minutes at 134k tokens/s). Check that loss falls smoothly, both validation losses fall, samples become legal-sounding, and resume works. Fix problems now, while runs are cheap.

*Result (2026-11-22, `runs/dryrun`, `config/dryrun.yaml`): passed.*
- **Model and speed:** 42.1M params (d=512, 8 layers), 572 steps × 524,288 tokens. It ran at 97k tokens/s (the benchmark predicted 134k) with 10.4 GB peak VRAM at micro-batch 16, for about 52 minutes of training.
- **Train loss:** 9.66 → 3.83, smooth, with no spikes.
- **Validation:**

  | Step | 100 | 200 | 300 | 400 | 500 | 572 |
  |---|---|---|---|---|---|---|
  | `val_web` | 6.14 | 5.37 | 4.91 | 4.67 | 4.53 | 4.47 |
  | `val_legal` | 4.94 | 4.04 | 3.59 | 3.38 | 3.27 | 3.23 |
- **Resume:** the process was hard-killed at step 130 and resumed from the step-100 checkpoint. The replayed losses at steps 110, 120 and 130 matched the first run to 4 decimals.
- **Samples:** by the end they read as judgment prose ("convicted under Section 313 of the Code of Criminal Procedure, 1973…"). The High Court prompt produced a realistic Madras HC header (CORAM, W.P.(MD) No., date).
- **Lesson:** `Start-Process python` launches the pyenv shim, so killing its PID leaves the real `python.exe` running. Use `src/pretrain.ps1` (start / resume / pause / status), which finds the trainer by command line.

### 7.5 Full run

Start it in the evening, run it overnight and through the next day. Someone checks TensorBoard every few hours.

### 7.6 If something goes wrong

- **Loss spike** that doesn't recover within 100 steps: reload the checkpoint before the spike, skip ahead 50 steps of data, and lower the peak learning rate by 30% for the rest of the run.
- **Loss flat from the start:** check the learning rate schedule and that targets are shifted by one token.
- **NaNs:** confirm autocast is bf16 (not fp16) and that the loss is computed in fp32.
- **Slower than 45k tokens/s:** check VRAM (sysmem fallback), that another program isn't using the GPU, and that the data loader isn't the bottleneck (time a step with random tokens).

### 7.7 Ablation for the report (about 1.5 hours, run while the team writes)

Train two 34M models on 300M tokens each: one on web text only, one on the planned mix. Compare `val_legal` loss and fine-tuned RR macro-F1. This answers the examiner's obvious question: "Did the legal data help?"

**Gate 4:** final `val_legal` loss is well below `val_web` loss (legal text is more formulaic, so it should be), samples read as plausible judgment prose, and the curve has no unrecovered spikes. Rough expectation for this scale is a validation loss somewhere around 2–3 nats; treat that as a sanity range, not a target.

*Final result (2026-11-23, step 4,578 of 4,578, about 2.4B tokens): **passed**, all three criteria met.*
- **Validation loss:** `val_legal` 2.322 (perplexity 10.2, 0.759 bits/byte) against `val_web` 3.370 (perplexity 29.1, 1.092 bits/byte). Both fell at every evaluation, and were still falling slowly at the end (by about 0.015 over the last three evaluations), so more tokens would still help. At the provisional check (step 3,250) the losses were 2.375 and 3.430.
- **Stability:** no spikes; the largest gradient norm after warmup was 0.84; median throughput 46.8k tokens/s at 8.8 GB (`python src/analyse_run.py runs/pretrain`).
- **Samples:** fluent judgment prose with real structure (headers, CORAM, IPC/CrPC citations). Facts, dates and citations are often invented, e.g. "Section 11A of the Arbitration Act", which doesn't exist.
- **Knowledge probe** (`src/probe_knowledge.py`; 30 hand-written four-way cloze questions, chance 25%): 110M 27/30 (90%, unchanged from step 3,250); 42M dry run 24/30 (80%). The final model's misses are 304B→307, 379→302 and 482→438. The score is sensitive to formatting: without the leading `<|endoftext|>` the 110M scored 97%. 30 items is too few to separate the two models reliably.
- **Demo:** `python demo/app.py` (Draft / Ask / Look inside / About), using an export from `src/export_model.py`. The final base model is exported as `runs/export/nyayalm-110m.pt`.
- **Memory at 2,048 tokens** (for Phase 5): micro-batch 4 × 2,048 peaks at 7.9 GB and runs at 42.3k tokens/s, so the 381-step extension takes about 80 minutes.

---

## 8. Phase 5 — Context extension to 2,048 (day 9, about 1 hour of GPU)

Judgments are long, and the summariser needs more context.
- Continue from the final checkpoint with sequence length 2,048, micro-batch 4, gradient accumulation 64.
- Legal data only, 200M tokens (about 380 steps), constant learning rate 6e-5 after 20 warmup steps.
- Keep RoPE base 10,000. The model has seen positions up to 1,024; training at 2,048 teaches the rest.

**Gate 5:** perplexity on 2,048-token legal windows is no worse at positions 1,024–2,048 than at 0–1,024.

*Result (2026-11-23): **passed**.* Context extension ran 381 steps (about 200M tokens of legal text only) in 81 minutes from the final pretraining weights; `val_legal` fell 2.268 → 2.244 over the run while `val_web` rose 3.390 → 3.424, as expected with no web data. `python src/eval_context.py` on 300 held-out 2,048-token legal windows (`results/context_extension.json`):

| Model | Loss, positions 0–1,023 | Loss, positions 1,024–2,047 |
|---|---|---|
| Base (trained at 1,024, RoPE run past its training length) | 2.309 (ppl 10.1) | 3.632 (ppl 37.8) |
| After extension (`nyayalm-110m-2k.pt`) | 2.292 (ppl 9.9) | **2.188 (ppl 8.9)** |

The extended model does better on the second half of each window than the first, so it is using the extra context; the base model falls apart past its training length. Extension also slightly improved the first half (2.309 → 2.292).

---

## 9. Phase 6 — Downstream tasks (days 9–13, owner: Person C, with A and B joining)

All tasks start from the context-extended checkpoint. Fine-tune separately per task (four small models), learning rate 5e-5 with 5% warmup and linear decay, dropout 0.1, up to 5 epochs, early stopping on validation. Each fits in under an hour on the GPU.

For every task, build a **non-neural baseline first** (TF-IDF + logistic regression, or lead-k for summaries), so the report can show what the neural model adds.

### 9.1 Rhetorical roles (RR)

- Data: 21,184 sentences, 13 labels (12 roles + None), from banking and competition law judgments. Metric: macro-F1. Published reference: 0.70 (a BERT-based model, so not a like-for-like comparison).
- Input: previous two sentences `<|sep|>` current sentence `<|sep|>` next sentence, prefixed by `<|task_rr|>`.
- Head: linear layer on the hidden state of the final token.
- Note in the report that the training domain is narrow (banking and competition law), and test on a handful of criminal judgments by eye.

### 9.2 Legal named entities (L-NER)

- Data: IL-TUR `lner` (InLegalNER on Hugging Face is the same corpus, gated, MIT licensed). Metric: strict macro-F1. Reference: 91.78 (InLegalBERT).
- Problem: a causal model only sees left context, which hurts tagging. Fix: feed `sentence <|sep|> sentence` and tag the **second copy**, whose tokens can attend to the whole first copy.
- Head: linear layer over each token of the second copy, BIO tags. Map sub-word tokens to the first-token-of-word convention for evaluation.

### 9.3 Statute identification (LSI)

- Data: about 65K documents, 100 IPC section labels, multi-label. Metrics: macro-F1 (and micro-F1, since the task page reports both). Reference: 64.58 (InLegalBERT).
- Input: the facts text, truncated to the **last** 2,048 tokens.
- Head: mean-pool final hidden states → linear layer with 100 outputs, BCE loss with positive-class weighting for rare sections. Tune one shared decision threshold on validation.

### 9.4 Headnote summarisation (SUMM)

- Data: IN-Abs, 7,030 training and 100 test judgment–headnote pairs. Metrics: ROUGE-1, ROUGE-2, ROUGE-L F1. References: BART ROUGE-1 0.495 and Legal-Pegasus ROUGE-L 0.341. Both use pretrained models and much longer inputs, so treat them as a ceiling, not a target.
- Input: `<|task_summ|>` + first 1,200 tokens of the judgment + `<|sep|>` + last 500 tokens (where the decision usually sits) + `<|summary|>`. Target: the headnote, truncated to 300 tokens. Loss only on target tokens.
- Decoding: beam search 4, length penalty 1.0, no-repeat-3-gram, max 300 tokens.
- Baselines: lead-k (first k sentences until 300 tokens) and TextRank. Include both in the results table.
- **Faithfulness check by hand:** the three of you each rate the same 20 test summaries (faithful / minor error / invented fact). Report the counts and agreement. This matters more than ROUGE for honesty.

### 9.5 Skipped on purpose

- **CJPE (judgment outcome prediction)** and **BAIL**: predicting case outcomes invites misuse and needs a careful ethics discussion. Mention them as excluded and why.

**Gate 6:** every task has a results row for the baseline and for NyayaLM, on the official test split, with the seed recorded.

*Corrections after reading the IL-TUR data card (2026-11-23):*
- **Reference numbers:** use the IL-TUR leaderboard, not the figures above. RR macro-F1 69.01 (MTL-BERT); L-NER strict macro-F1 48.58 (InLegalBERT + CRF, document-level, 3-fold); LSI macro-F1 28.08 (LeSICiN); SUMM ROUGE-L 0.33 (Legal LED).
- **RR data:** competition law (CL) and income tax (IT), 40 training documents each, 16,845 training sentences.
- **L-NER:** 105 documents in 3 folds, evaluated by 3-fold cross-validation. One fold-3 document has empty text; it is skipped.
- **SUMM budget:** at 2,048 tokens, 900 head + 400 tail tokens of judgment and up to 700 tokens of headnote. The baselines use the same 550-word budget.

*Baselines (`src/tasks/baselines.py`, results in `results/baseline_*.json`):*

| Task | Baseline | Score | IL-TUR best |
|---|---|---|---|
| RR | TF-IDF (sentence + neighbours) + position → logistic regression | macro-F1 40.08 | 69.01 |
| L-NER | word features → logistic regression (BIO), 3-fold | strict macro-F1 26.46 | 48.58 |
| LSI | TF-IDF → one-vs-rest logistic regression, threshold on dev | macro-F1 40.45 (micro 50.00) | 28.08 |
| SUMM | TextRank / lead-k, 550 words | ROUGE-L 0.281 / 0.226 (R-1 0.532 / 0.465) | 0.33 |

**LSI caveat:** our simple baseline beats the published best. Two reasons we can see:
- About 7% of gold labels appear literally in the "facts", because masking missed spellings like "undersection 302" (`tests/lsi_leak_check.py`).
- The published number probably uses a different protocol.

So compare NyayaLM on LSI against our own baseline, not against 28.08.

*Ceiling of the NER token scheme* (gold spans → BPE BIO tags → spans): strict macro-F1 96.8 (`tests/ner_roundtrip.py`).

*Pipeline:* `src/phase56.ps1` runs, in order:
1. Export the base model and run the final Gate 4 checks.
2. Memory probe at 2,048 tokens.
3. Context extension.
4. Gate 5.
5. RR, L-NER, LSI and SUMM fine-tuning (`src/tasks/finetune.py`).

Every task was smoke-tested on the CPU with the 42M dry-run model.

*Gate 6 result (2026-11-23): **passed**.* All four tasks fine-tuned from `runs/export/nyayalm-110m-2k.pt`; seed 1337, lr 5e-5, official test splits. Results in `results/nyayalm_*.json`; models in `runs/ft/<task>/model.pt`. Total fine-tuning time 1 h 34 min.

| Task | Metric | Baseline | **NyayaLM 110M** | IL-TUR best (pretrained on far more data) |
|---|---|---|---|---|
| RR | macro-F1 | 40.08 | **43.18** (CL 40.5, IT 46.8) | 69.01 (MTL-BERT) |
| L-NER | strict macro-F1, 3-fold | 26.46 | **43.86** (folds 43.8 / 44.7 / 43.1; micro 54.0) | 48.58 (InLegalBERT + CRF) |
| LSI | macro-F1 | **40.45** | 38.13 (micro 47.5) | 28.08 (LeSICiN; see caveat) |
| SUMM | ROUGE-1 / 2 / L | **0.532 / 0.290 / 0.281** (TextRank) | 0.499 / 0.260 / 0.260 (abstractive, beam 4) | ROUGE-L 0.33 (Legal LED) |

What the numbers say:
- **L-NER is the strongest result:** +17.4 over the baseline and within 4.7 of the best published model. Easy types are near-solved (DATE 87, COURT 76, STAT 66); the weak ones need role context the tagger lacks (APP 15, RESP 19, WIT 16).
- **RR beats the baseline by 3.1 but overfits fast:** training loss 1.32 → 0.10 while dev F1 plateaued near 44 from epoch 2 (early stop at epoch 4).
- **LSI is 2.3 below our own baseline,** though dev F1 was still climbing at the last epoch (32.5 → 36.3 → 38.3). The TF-IDF baseline also benefits from the literal section-number leak described above.
- **SUMM writes fluent, mostly on-topic headnotes** (mean 436 words) **but is slightly behind extractive TextRank on ROUGE.** TextRank copies sentences verbatim, which ROUGE rewards. Spot checks show abstractive faithfulness errors (e.g. one argument attributed to the wrong party) and copied OCR word breaks ("charg ed"), so the faithfulness ratings below matter more than ROUGE here.

*L-NER decoder fix (after these scores were measured):* the decoder kept spans that were only a newline token, each counted as a false positive, so 43.86 slightly understates the model. `ner_decode` now drops empty spans (round-trip ceiling unchanged at 96.83). The demo also widens spans to whole words (`widen=True`); scoring does not, because that lowers the ceiling to 96.35. Re-score L-NER with the fixed decoder before quoting final numbers.

*Follow-up runs (2026-11-23, results in `results/nyayalm_<task>_v2.json`).* Each task keeps the run with the higher **dev** score (`python src/tasks/compare_runs.py --promote`); test scores were not used to choose. Earlier results are kept as `*_v1.json`.

| Task | v1 (dev / test) | v2 settings | v2 (dev / test) | Kept |
|---|---|---|---|---|
| RR | 44.38 / 43.18 | lr 2e-5, dropout 0.2, up to 6 epochs | 42.74 / 43.12 | v1 |
| L-NER | 49.18 / 43.86 | up to 15 epochs, patience 4, fixed decoder | 51.76 / **45.27** (folds 44.8 / 45.1 / 45.9) | v2 |
| LSI | 38.25 / 38.13 | up to 6 epochs | 39.07 / **38.98** (micro 48.0) | v2 |

L-NER dev is the mean over folds of the best held-out-validation F1; part of its gain is the decoder fix, not only the extra epochs. LSI dev peaked at epoch 4 (39.07) and stayed flat, so it remains 1.5 below the TF-IDF baseline; RR still overfits by epoch 2 even at a lower learning rate. **Final Phase 6 numbers: RR 43.18, L-NER 45.27, LSI 38.98, SUMM ROUGE-L 0.260.**

*Still worth trying:* an LSI ensemble with the TF-IDF baseline; RR with whole-document context (a sentence-level sequence model on top of the encoder) rather than a ±2-sentence window.

---

## 10. Phase 7 — Demo (days 12–14, owner: Person A)

Gradio app (`demo/app.py`) that runs locally:
1. Paste judgment text or upload a PDF (reuse `extract.py`).
2. Sentence-by-sentence colour coding by rhetorical role, with a legend.
3. Highlighted entities (parties, judges, courts, statutes, provisions, dates, precedents).
4. Top predicted IPC sections with probabilities.
5. A draft headnote, labelled "Draft generated by a small model. Not legal advice. May contain errors."

Load all four fine-tuned models once at start-up. At 110M parameters each, they run on the GPU in under a second per sentence batch, and also work on CPU for a laptop demo. Prepare three example judgments that aren't in any test set.

---

## 11. Phase 8 — Report and final checks (days 13–15, everyone)

`REPORT.md` sections:
1. Problem and motivation (link to the market research gap).
2. The from-scratch constraint and how every component meets it (section 2 checklist).
3. Data: sources, licenses, cleaning, dedup and decontamination statistics.
4. Tokenizer: design, fertility, examples.
5. Model: architecture, parameter count, the measured hardware benchmark.
6. Training: curves, final losses, the 34M ablation.
7. Tasks: one table, rows = RR, L-NER, LSI, SUMM; columns = baseline, NyayaLM, published reference (marked "pretrained, not comparable").
8. Faithfulness study for summaries.
9. Limitations and ethics: hallucination, English-only, domain shift in RR, no outcome prediction, not legal advice.
10. Reproduction: exact commands and config files.

### Definition of done

- [ ] `README.md` reproduces the whole pipeline with a list of commands.
- [ ] No `from_pretrained`, no pretrained tokenizer, no API keys anywhere in the repository (grep for them).
- [ ] Pretraining run completed with curves in the report.
- [ ] Four downstream results with baselines.
- [ ] Decontamination numbers reported.
- [ ] Demo runs from a clean clone on the training PC.
- [ ] CC-BY-4.0 attribution for the judgment datasets, ODC-By for FineWeb-Edu, and IL-TUR's license, all in the README.

---

## 12. Schedule and owners

| Days | Person A (data, demo) | Person B (model, training) | Person C (tokenizer, tasks, eval) |
|---|---|---|---|
| 0 | Environment, Gate 0 | Environment | Environment |
| 1–4 | Downloads, extraction, cleaning | `model.py`, tests, generation | IL-TUR download, baselines for all 4 tasks |
| 5 | Dedup, decontamination, Gate 1 | Data loader, `train.py`, resume | Tokenizer, shards, Gate 2 |
| 6 | Help with the dry run | **34M dry run**, Gate 3 | Fine-tuning scripts against the dry-run model |
| 6–8 | Start demo skeleton | **Full pretraining** (about 13 hours of GPU), Gate 4 | Eval scripts, ablation configs |
| 9 | Demo | Context extension, Gate 5 | Start fine-tuning |
| 9–13 | Demo, PDF upload | Ablation runs | Fine-tune RR, NER, LSI, SUMM; Gate 6 |
| 13–15 | Faithfulness ratings, report | Faithfulness ratings, report | Faithfulness ratings, report |

The GPU is the shared bottleneck. Only one job uses it at a time. Keep a written queue in the repository (`runs/QUEUE.md`), and do CPU work (extraction, baselines, writing) while it trains.

---

## 13. Risk register

| Risk | Sign | Response |
|---|---|---|
| High Court PDFs mostly scanned | Drop rate over 50% | Switch courts or years; fallback in 4.7 |
| Dirty extraction (headers, broken lines) | Samples show page furniture | Tighten 4.3 rules, re-run cleaning before tokenising |
| VRAM spill to system RAM | Tokens/s falls below 45k | Sysmem fallback off; reduce micro-batch, raise accumulation |
| PC sleeps or updates mid-run | Gaps in logs | `powercfg` settings; pause Windows Update for the week; resume from checkpoint |
| Contamination | Unusually high test scores | Decontamination step; report removal counts |
| IL-TUR license restrictive | Dataset card says research only | Fine for an academic project; state it; don't redistribute the data |
| Summaries invent facts | Faithfulness study shows errors | Report honestly; it is an expected result at this scale |
| Time overrun | Behind by Day 9 | Drop SUMM or L-NER, not decontamination or the baselines |

---

## 14. Stretch goals (only after the definition of done)

- **English to Hindi legal translation.** The Supreme Court dataset includes regional-language versions of some judgments, which gives you parallel documents. Aligning them to sentence level is a project in itself.
- **Plain-language explanation.** There is no labelled data for this. You'd have to write examples by hand, which is slow but legitimate.
- **Retrieval of similar past judgments** using the model's mean-pooled embeddings (IL-TUR's PCR task).

---

## Sources

- Benchmark: run on this PC, 22 Nov 2026 (section 1).
- [Indian Supreme Court Judgments, AWS Open Data Registry](https://registry.opendata.aws/indian-supreme-court-judgments/) and [README](https://raw.githubusercontent.com/vanga/indian-supreme-court-judgments/main/README.md)
- [Indian High Court Judgments, AWS Open Data Registry](https://registry.opendata.aws/indian-high-court-judgments/) and [README](https://raw.githubusercontent.com/vanga/indian-high-court-judgments/main/README.md)
- [IL-TUR benchmark](https://exploration-lab.github.io/IL-TUR/) and [summarisation task](https://exploration-lab.github.io/IL-TUR/docs/tasks/summarization-summ)
- [IN-Abs on Zenodo](https://zenodo.org/records/7152317)
- [InLegalNER on Hugging Face](https://huggingface.co/datasets/opennyaiorg/InLegalNER)
- [PyTorch forum: sm_120 support](https://discuss.pytorch.org/t/pytorch-support-for-sm120/216099) and [Triton sm_120 error on Windows](https://discuss.pytorch.org/t/rtx-5070-ti-blackwell-pytorch-nightly-triton-still-getting-sm-120-is-not-defined-for-option-gpu-name-error/220460)
