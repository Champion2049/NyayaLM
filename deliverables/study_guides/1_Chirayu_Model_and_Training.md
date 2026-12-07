# Study Guide: Chirayu Nilesh Chaudhari (Model and Training)

Your part: the tasks and evaluation plan, the model architecture, the training loop, pretraining, context extension, and Gates 3 to 5. Your slides: **8–14**, in one block. You take over from Manasvini after slide 7 (system architecture), open with tasks and evaluation on slide 8, present the middle block, then hand over to Janya after slide 14. Slides 8 to 11 cover work Janya and Manasvini built; their guides have the details.

## Part A. Your slides, explained

### Slide 8: Methodology: tasks and evaluation
**On the slide:** a table of the four IL-TUR tasks (output, data, metric) and three evaluation rules.

**What to say (about 60 s):** "Thanks, Manasvini. Before training anything, we fixed how we would measure it. We use four IL-TUR tasks. Rhetorical roles: label every sentence with one of 13 roles, scored by macro-F1. Legal entities: find spans of 12 entity types, scored by strict macro-F1, where a span counts only if its type and both boundaries are exact. Statute identification: predict which of 100 IPC sections apply from the case facts. And headnotes: write the summary of a judgment, scored by ROUGE. Each task has a public, human-labelled test set and a published best score. We followed three rules. Baselines first: a simple non-neural model for every task, so we know what the neural model adds. Clean test sets: any training document that shares more than 5% of its 13-word shingles with test text is removed. And all choices, epochs, thresholds and settings, are made on dev data, never on test."

**If asked "why macro-F1?":** it averages the F1 of each class, so rare classes such as overruled precedent count as much as common ones.

**Lead-in to slide 9:** "Now the data we built it on."

### Slide 9: Data description
**On the slide:** a table of the five datasets (source and licence, documents, words, tokens, what each is used for) and three key numbers.

**What to say:** "Here is the data we used. Three sources for pretraining: Supreme Court judgments from 1950 onwards and a random sample of High Court judgments from 25 courts, both PDFs from the AWS Open Data Registry under CC-BY-4.0, plus FineWeb-Edu, a filtered set of educational web pages, for general English. After the pipeline we keep 35,026 Supreme Court and 101,739 High Court judgments, with another 1,000 of each held out for validation. That is 1.68 billion training tokens, about a quarter of them legal. Two labelled sources are used for the tasks: IL-TUR for roles, entities and IPC sections, and IN-Abs for headnotes. Their 23,675 dev and test documents were downloaded first, so we could remove any overlap from the pretraining data. Next, how we cleaned it."

**If asked why web text at all:** legal data alone is too small for 2.4 billion tokens, and web text keeps the model's general English good. **Why only a sample of High Courts?** The full collection (17.8 million judgments) is far more than one GPU can train on in a night.

### Slide 10: Methodology: data pipeline
**On the slide:** the funnel for Supreme Court and High Court documents; three bullet items.

**What to say:** "Our data comes from the Supreme Court and High Court judgment collections on the AWS Open Data Registry, licensed CC-BY-4.0, plus FineWeb-Edu for general English. For judgments we extract text from the PDFs with PyMuPDF, remove page numbers and running headers, and rebuild paragraphs. We drop scanned, short and non-English documents and documents full of OCR errors. Then we remove exact duplicates with SHA-1 hashes and near-duplicates with MinHash. Finally, decontamination: we drop any document whose 13-word sequences overlap more than 5% with any test document of the benchmarks, so the model can't have seen test answers. Of 43,502 Supreme Court documents, 36,026 remain; of 116,607 High Court documents, 102,739. That gives 1.68 billion training tokens. Next, the tokenizer we trained on this data."

### Slide 11: Methodology: tokenizer
**On the slide:** fertility table, why grouped digits, special tokens, checks.

**What to say:** "We trained our own byte-level BPE tokenizer with 32,000 tokens, on 2 GB of our corpus, half legal and half web. Byte-level means it can encode any text without unknown tokens. We compared two versions. One splits every digit separately; the other keeps numbers in groups of up to three digits with their leading space. On legal text the grouped version needs 1.375 tokens per word against 1.466, 6% fewer, and 'Section 302' becomes two tokens instead of five. So the same window holds more of a judgment. We added special tokens for document boundaries, separators and the four tasks. It reproduces 1,000 test documents exactly."

### Slide 12: Model architecture
**On the slide:** the decoder diagram; shape and design choices.

**What to say:** "It's a decoder-only Transformer, the same family as GPT, with the block design from LLaMA. Tokens become 768-dimensional vectors and pass through 12 identical blocks. Each block has two parts: causal self-attention with 12 heads, where each token looks at the tokens before it, and a SwiGLU feed-forward layer. Before each part we normalise with RMSNorm, and each part's output is added back to its input (a residual connection). Positions are encoded with rotary embeddings. At the end, the output layer shares its weights with the input embedding. 109.5 million parameters, about the size of GPT-2 small."

### Slide 13: Methodology: pretraining
**On the slide:** settings table; safety checks; the run; context extension.

**What to say:** "We trained on 2.4 billion tokens: 52% web text and 48% legal, so the model sees each legal document about 2.7 times. Each optimisation step uses half a million tokens: 8 sequences of 1,024 tokens, accumulated 64 times. AdamW, learning rate warming up to 6e-4 and decaying on a cosine curve to 6e-5, bfloat16. Before the real run we did three safety checks: an overfit test, a 42-million-parameter dry run, and killing and resuming the dry run to prove resume is exact. The real run took 13 hours at 46,800 tokens per second. Then context extension: 381 more steps on 2,048-token windows of legal text only."

### Slide 14: Results: pretraining
**On the slide:** the loss curve, the context-extension bar chart, three key numbers.

**What to say:** "Validation loss fell at every evaluation, with no spikes. Final loss on held-out judgments is 2.32 nats per token, a perplexity of 10.2, while web text is 3.37: legal text is more predictable. On 30 legal fill-in-the-blank questions, like 'Theft is punishable under Section ___', the model picks the right answer 27 times; chance is 25%. On the right: before extension, the model fell apart past position 1,024 (loss 3.63). After extension, the second half of a window is actually easier than the first (2.19 against 2.29), which proves it uses the longer context. Janya will now show how we fine-tuned it and what it achieved."

## Part B. Deep dive: what you must understand

### B1. Architecture details
- **Embedding:** 32,000 tokens × 768 numbers each, about 24.6M parameters. Shared with the output layer ("tied embeddings"), which saves 24.6M parameters and tends to help small models.
- **Attention:** queries, keys and values come from one linear layer (768 → 3 × 768). 12 heads of 64 dimensions. A causal mask stops each token from seeing the future. We use PyTorch's fused scaled_dot_product_attention (fast and memory-efficient).
- **RoPE:** rotates each pair of dimensions of the query and key by an angle proportional to the position (base 10,000). The dot product of two rotated vectors then depends only on their distance. It has no learned parameters, which is why context extension needs no new weights.
- **SwiGLU:** three matrices, gate and up (768 → 2,048) and down (2,048 → 768): output = down(SiLU(gate(x)) × up(x)). The gate lets the network switch features on and off.
- **RMSNorm:** divides each vector by its root-mean-square and multiplies by a learned scale. Simpler than LayerNorm (no mean subtraction, no bias).
- **Pre-norm:** normalise before attention and before the feed-forward layer (not after). This makes deep networks train more stably.
- **No biases** in any linear layer (as in LLaMA).
- **Parameter count:** each block has about 2.36M (attention, 4 × 768²) + 4.72M (SwiGLU, 3 × 768 × 2,048) ≈ 7.1M; × 12 = 84.9M; + 24.6M embedding = 109.5M.

### B2. Training loop details
- **Gradient accumulation:** the GPU can hold 8 sequences of 1,024 tokens at once. We run 64 such micro-batches, adding up the gradients, then take one optimiser step: effectively a batch of 524,288 tokens.
- **Learning-rate schedule:** linear warm-up for 200 steps (avoids early instability), then cosine decay from 6e-4 to 6e-5 over the remaining steps.
- **AdamW:** Adam with decoupled weight decay (0.1), β = (0.9, 0.95). Gradient norm clipped at 1.0.
- **bfloat16:** 16-bit floating point with the same range as 32-bit, which halves memory and speeds up the GPU without the overflow problems of float16.
- **Deterministic data:** for every step, a random generator seeded with (seed, step) picks which source and which window. So after a crash, resuming at step N gives exactly the same batches as if nothing had happened. A unit test checks this.
- **Checkpoints:** every 250 steps: model + optimiser + step + random states. Written to a temporary file and renamed, so a crash mid-write can't corrupt it. A STOP file makes the trainer save and exit, which let us pause when the PC was needed.
- **Monitoring:** every 10 steps we log loss, learning rate, gradient norm, tokens/s and memory; every 250 steps we evaluate on 2M tokens of each validation set and print samples.

### B3. Gates you own
- **Gate 3 (model works):** 10 CPU unit tests (shapes, causal mask, loss, generation), plus the overfit test: one batch of 8 × 256 tokens, 300 steps, loss 10.46 → 0.0007 in 22 seconds.
- **Dry run:** 42.1M model (8 layers, width 512), 572 steps (300M tokens), 52 minutes, 97k tokens/s; killed and resumed exactly.
- **Gate 4 (pretraining):** legal loss well below web loss (2.32 vs 3.37), no unrecovered spikes (max gradient norm 0.84 after warm-up), fluent samples. Passed.
- **Gate 5 (context):** on 300 held-out 2,048-token windows, the loss on positions 1,024–2,047 must be no higher than on 0–1,023. Result 2.19 vs 2.29. Passed.

### B4. Numbers to remember
Median throughput 46,815 tokens/s; 8.8 GB memory; training loss 9.77 → 2.74; bits per byte 0.76 (legal) and 1.09 (web); legal loss still falling by about 0.015 over the last three evaluations (more data would help). Context extension: micro-batch 4 × 2,048, 7.9 GB, 42.3k tokens/s, constant learning rate 6e-5, legal only (63.5% SC, 36.5% HC).

## Part C. Questions you may get

**Why decoder and not BERT?** It can generate (needed for headnotes) and learns from every token; BERT-style masking learns from only 15% of tokens.

**Why these hyperparameters?** They follow GPT-2-small and LLaMA practice at this scale; the learning rate and batch size were tested in the dry run first.

**Why not train longer?** One-night budget on a shared PC. The loss was still falling slowly, so longer training would help; that's in future scope.

**What is perplexity 10.2 in plain words?** On average, the model is about as uncertain as choosing among 10 equally likely next tokens.

**Why did the web loss go up during context extension?** We trained only on legal text in that stage, so the model shifted slightly towards legal text (3.37 → 3.42). That is expected and doesn't matter for our legal tasks.

**How did you make sure training was correct?** Unit tests, the overfit test, the dry run, the resume test, and steadily falling validation loss with no spikes.

**What GPU tricks did you use?** bfloat16 autocast, fused AdamW, fused attention, gradient accumulation and a background thread that prepares the next batch while the GPU works.

**Did the model memorise judgments?** We deduplicated the data and saw no sign of it: samples are new text that follows judgment style (and sometimes invents facts, such as a non-existent "Section 11A of the Arbitration Act").
