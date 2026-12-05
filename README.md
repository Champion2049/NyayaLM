# NyayaLM

**A 110M-parameter language model for Indian court judgments, built and trained from scratch on one consumer GPU.**

NyayaLM reads an Indian judgment and labels each sentence's rhetorical role, highlights legal entities, suggests the IPC sections involved, and drafts a headnote. Every part of it was built for this project: the data pipeline, the tokenizer, the model code and the training loop. No pretrained weights, no pretrained tokenizer and no external AI APIs were used anywhere, including for evaluation.

![The Analyse tab: each sentence of a Supreme Court judgment coloured by its rhetorical role](docs/img/demo_roles.png)

> **Not legal advice.** NyayaLM is a small research model. Its classifications are measurably useful but far from perfect, and the text it writes (drafts and headnotes) can invent or misstate facts, names, dates and citations.

---

## Highlights

- **From scratch:** decoder-only transformer (12 layers, width 768, RoPE, SwiGLU, RMSNorm, tied embeddings), 32k byte-level BPE tokenizer trained on our own corpus.
- **2.4B tokens of pretraining** on a mix of Supreme Court and High Court judgments and FineWeb-Edu web text, in about 13 hours on an RTX 5070 (12 GB), then **context extension from 1,024 to 2,048 tokens** in 80 minutes.
- **Four downstream tasks** from the IL-TUR benchmark, each compared against a non-neural baseline we built first and against the best published model.
- **An interactive demo** (Gradio) that analyses a pasted or uploaded judgment and shows each task's measured test score next to its output.

## Results

### Pretraining

![Validation loss on legal and web text during pretraining and context extension](docs/img/training_curves.png)

| Check | Result |
|---|---|
| Validation loss, legal judgments (held out) | **2.322** nats/token (perplexity 10.2, 0.76 bits per byte) |
| Validation loss, web text (held out) | 3.370 nats/token (perplexity 29.1, 1.09 bits per byte) |
| Stability | no loss spikes; largest gradient norm after warmup 0.84 |
| Legal knowledge probe (30 four-way cloze questions, chance 25%) | **90%** (a 42M dry-run model: 80%) |
| Context extension to 2,048 tokens | loss on positions 1,024–2,047 is **2.19**, lower than on positions 0–1,023 (2.29); before extension it was 3.63 |

### Downstream tasks (IL-TUR test sets)

| Task | Metric | Our non-neural baseline | **NyayaLM 110M** | Best published model |
|---|---|---|---|---|
| Rhetorical roles (13 classes) | macro-F1 | 40.1 | **43.2** | 69.0 (MTL-BERT) |
| Legal named entities (12 types, 3-fold CV) | strict macro-F1 | 26.5 | **45.3** | 48.6 (InLegalBERT + CRF) |
| IPC sections from case facts (100 labels) | macro-F1 | **40.5** | 39.0 | 28.1 (LeSICiN) |
| Headnote generation | ROUGE-1 / 2 / L | **0.532 / 0.290 / 0.281** (TextRank) | 0.499 / 0.260 / 0.260 | ROUGE-L 0.33 (Legal LED) |

How to read this:
- **Entities are the strongest result:** 19 points above the baseline and 3.3 below a model built on InLegalBERT, which was pretrained on millions of legal documents. Dates (87), courts (76) and statutes (66) are close to solved; appellants, respondents and witnesses are hard because only the surrounding roles tell them apart.
- **Rhetorical roles beat the baseline but trail the best model by a wide margin.** The model overfits after about two epochs; a lower learning rate and more dropout did not help.
- **IPC sections:** NyayaLM beats the published number but not our own keyword baseline. About 7% of the correct section numbers leak into the "facts" text (for example "undersection 302", which the anonymisation missed), and TF-IDF picks them up directly, so our baseline is the fair comparison.
- **Headnotes are fluent and on topic but slightly below extractive TextRank on ROUGE.** TextRank copies sentences verbatim, which ROUGE rewards. Spot checks show NyayaLM sometimes attributes an argument to the wrong party; human faithfulness ratings are in progress.
- The best published models start from encoders pretrained on far more data. NyayaLM is 110M parameters trained from scratch on 2.4B tokens on one GPU.

Each task's model was chosen by its dev score, never its test score (`src/tasks/compare_runs.py`). All numbers, seeds and settings are in [`results/`](results/) and [PLAN.md](PLAN.md).

## Demo

```powershell
pip install -r requirements.txt
python src/install_weights.py
python demo/app.py
```

Install PyTorch first, to match your GPU. `install_weights.py` fetches the trained models from the [v1.0 release](https://github.com/Champion2049/NyayaLM/releases/tag/v1.0) (see [Model weights](#model-weights)). The demo opens at http://127.0.0.1:7860 and uses the GPU when one is free.

| Analyse: legal entities (Supreme Court appeal) | Analyse: likely IPC sections (High Court bail order) |
|---|---|
| ![Legal entities highlighted in a Supreme Court judgment](docs/img/demo_entities.png) | ![Likely IPC sections for a High Court bail order](docs/img/demo_sections.png) |

| Analyse: draft headnote (beam search) | About: architecture, training and task results |
|---|---|
| ![A draft headnote for a High Court bail order](docs/img/demo_headnote.png) | ![The About tab with the task results table](docs/img/demo_about.png) |

| Draft: the base model continues a judgment | Look inside: tokens the model didn't expect are shaded |
|---|---|
| ![The Draft tab continuing a Supreme Court template](docs/img/demo_draft.png) | ![The surprise heatmap on an altered legal sentence](docs/img/demo_surprise.png) |

In the bail-order example, five of the eight ticked sections (147, 148, 323, 324, 506) are actually charged; 336, 427 and 452 are plausible but wrong, a typical error for a model that predicts from the text alone.

Tabs:
- **Analyse a judgment:** paste text, upload a PDF or pick one of three held-out example judgments. Shows rhetorical roles, entities, likely IPC sections and a draft headnote, each with its measured test score.
- **Draft:** the base model continues a judgment from a template or your own opening, streaming token by token.
- **Ask:** the model scores candidate answers to a fill-in-the-blank legal question, and can run the 30-question knowledge probe.
- **Look inside:** next-token probabilities, and a per-token "surprise" heatmap of any text.
- **About:** architecture, training, results and limitations.

## How it was built

| Phase | What we did | Gate (must pass to continue) |
|---|---|---|
| 1. Data | Downloaded 35k Supreme Court and about 100k High Court judgments (PDF → text, OCR-noise filtering, cleaning) and 1.2B tokens of FineWeb-Edu; quality filter, exact and MinHash near-duplicate removal, decontamination against every IL-TUR test document, held-out validation splits | samples read cleanly; no test overlap |
| 2. Tokenizer | 32k byte-level BPE trained on our corpus; common legal terms ("Section", "appellant", "respondent", "IPC") and section numbers such as " 302" are single tokens | round-trip exact; fertility under 1.4 on legal text |
| 3. Model | Transformer written in PyTorch with unit tests | the full model memorises one batch (loss 10.46 → 0.0007) |
| 4. Pretraining | 4,578 steps × 524k tokens, cosine LR 6e-4 → 6e-5, bf16, exact resume from checkpoints | legal loss well below web loss, no unrecovered spikes, fluent samples |
| 5. Context extension | 381 steps at 2,048 tokens on legal text only | later positions no worse than earlier ones |
| 6. Downstream tasks | Non-neural baselines first, then fine-tuning with early stopping and dev-based model selection | every task has a baseline row and a NyayaLM row |
| 7. Demo | Gradio app with the base model and four task models | — |

| Corpus (after cleaning and deduplication) | Documents | Training tokens |
|---|---|---|
| Supreme Court judgments | 35,026 | 273M |
| High Court judgments | 101,739 | 157M |
| FineWeb-Edu web text | 1,185,550 | 1,254M |
| Held-out validation (legal / web) | 2,000 / 2,000 | 9.5M / 2.2M |

The full execution plan, every gate result and the design decisions are in [PLAN.md](PLAN.md).

## Repository layout

```
src/            data pipeline (download_*, extract, clean, dedup, decontam, split), tokenizer
                (train_tokenizer, tokenize_shards), model.py, data_loader.py, train.py, analysis scripts
src/tasks/      IL-TUR loaders and metrics (common.py), baselines.py, finetune.py, compare_runs.py
                (src/install_weights.py fetches the released weights)
config/         pretrain.yaml, dryrun.yaml (42M rehearsal), ctx2048.yaml (context extension)
demo/           app.py (Gradio UI), analyse.py (task-model inference), examples.json
tests/          CPU unit tests (pytest) and GPU checks (overfit test, memory probe, NER round-trip)
tokenizer/      the trained 32k BPE tokenizer
results/        every evaluation result as JSON
docs/img/       README figures and screenshots
```

Reproduce, in order: the `src/download_*.py` scripts, then `extract`/`clean`, `dedup`, `decontam`, `split`, `train_tokenizer`, `tokenize_shards`; then `src/pretrain.ps1 start` (or `python src/train.py --config config/pretrain.yaml --run runs/pretrain`); then `src/phase56.ps1` for context extension and fine-tuning. Run the CPU tests with `python -m pytest tests -q`.

## Model weights

The trained weights are attached to the [**v1.0 release**](https://github.com/Champion2049/NyayaLM/releases/tag/v1.0) (git itself limits files to 100 MB). Install them with the [GitHub CLI](https://cli.github.com/) signed in:

```powershell
python src/install_weights.py
```

Or download the files from the release page yourself and run `python src/install_weights.py <download folder>`. Either way the script checks the SHA-256 checksums and puts each file where the demo looks for it:

| Release file | Size | Goes to | Used for |
|---|---|---|---|
| `nyayalm-110m-2k.pt` | 438 MB | `runs/export/` | base model after context extension (Draft, Ask, Look inside) |
| `nyayalm-rr.pt` | 438 MB | `runs/ft/rr/model.pt` | rhetorical roles |
| `nyayalm-lner.pt` | 438 MB | `runs/ft/lner/model.pt` | legal entities |
| `nyayalm-lsi.pt` | 438 MB | `runs/ft/lsi/model.pt` | IPC sections |
| `nyayalm-summ.pt` | 438 MB | `runs/ft/summ/model.pt` | headnotes |

To rebuild them instead, run the pipeline above: `src/export_model.py` makes the base model and `src/tasks/finetune.py` the task models.

## Limitations

- **It invents facts.** Generated drafts and headnotes can contain wrong names, dates, sections and citations.
- **English only**, 2,048-token context: longer judgments are truncated (the headnote model reads the first 900 and last 400 tokens).
- The rhetorical-role model was trained on Supreme Court competition-law and income-tax judgments, and the IPC-section model on the facts of criminal cases; on other kinds of judgments their outputs are less reliable.
- Not legal advice, and not for any real legal decision.

## Data and licences

- Indian Supreme Court and High Court judgments: [AWS Open Data Registry](https://registry.opendata.aws/indian-supreme-court-judgments/) ([High Courts](https://registry.opendata.aws/indian-high-court-judgments/)), CC-BY-4.0.
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), ODC-By 1.0.
- [IL-TUR benchmark](https://exploration-lab.github.io/IL-TUR/) (rhetorical roles, L-NER, LSI, summarisation), CC-BY-NC-SA-4.0. `results/nyayalm_summ_outputs.jsonl` contains IL-TUR reference headnotes and is shared under the same licence.
- [IN-Abs](https://zenodo.org/records/7152317) (Shukla et al., 2022).

No data is redistributed in this repository apart from the three example judgments in `demo/examples.json` (CC-BY-4.0) and the evaluation outputs noted above.

## Team and contributions

NyayaLM was built by a team of three, with the work split equally. Each person owned one part of the pipeline end to end, and everyone joined the downstream-task phase.

| Member | Owned | Main files |
|---|---|---|
| **Chirayu Chaudhari** | Model and training: transformer architecture and unit tests, the training loop (mixed precision, gradient accumulation, exact resume, checkpointing), the overfit test, the 42M dry run, the 13-hour pretraining run, context extension to 2,048 tokens, and Gates 3–5 | `src/model.py`, `src/train.py`, `src/data_loader.py`, `config/`, `src/eval_context.py`, `src/analyse_run.py`, `tests/test_model.py`, `tests/test_train.py` |
| **Janya** | Data and demo: downloading and extracting Supreme Court and High Court judgments, PDF cleaning and OCR-noise filtering, quality filtering, deduplication, decontamination, validation splits, and the Gradio demo with its judgment analyser | `src/download_*.py`, `src/extract.py`, `src/clean.py`, `src/dedup.py`, `src/decontam.py`, `src/split.py`, `demo/` |
| **Manasvini** | Tokenizer, tasks and evaluation: training the BPE tokenizer and token shards, the IL-TUR task loaders and metrics, non-neural baselines, fine-tuning on all four tasks, the knowledge probe, and the results analysis | `src/train_tokenizer.py`, `src/tokenize_shards.py`, `src/tasks/`, `src/probe_knowledge.py`, `tests/ner_roundtrip.py`, `results/` |
