<!-- batch 2 -->
# 3 | PROPOSED METHODOLOGY

## 3.1 Overview

The system is built in six stages, shown in Figure 3.1. Each stage ends with a gate, a check that must pass before the next stage begins. The gates guard against the most common failures of language model projects, such as dirty data, a tokeniser that does not round-trip, a model that cannot learn, an unstable training run or test data leaking into training. Every stage was implemented in Python with PyTorch [41], and every result reported here comes from a script in the project repository.

!fig deliverables/figures/fig_pipeline.png | The six stages of NyayaLM, from raw judgments to the demo

## 3.2 Data Sources

Three sources of text were used. The Supreme Court of India judgments dataset on the AWS Open Data Registry contains the court's judgments from 1950 to the present as PDF files, released under the CC-BY-4.0 licence [40]. The Indian High Court judgments dataset in the same registry holds about 17.8 million judgments from 25 High Courts under the same licence. Both can be downloaded without an AWS account. Since the High Court collection is far larger than needed, judgments were sampled across courts and years until a budget of about 100 million words was reached. For general English, FineWeb-Edu was used, a filtered web corpus released under the ODC-By licence [14]; shards of its 10-billion-token sample were downloaded until about one billion words had been collected.

The downstream tasks come from the IL-TUR benchmark [23], released under CC-BY-NC-SA-4.0, together with the IN-Abs summarisation dataset [28]. Their test documents were downloaded at the start of the project, because the decontamination step described below needs them.

## 3.3 Extraction, Cleaning and Deduplication

Judgment PDFs were converted to text with PyMuPDF. Image-only (scanned) PDFs are skipped. The extractor repairs ligature glyphs, removes page numbers and running headers and footers (lines repeated on many pages), undoes line-break hyphenation and rebuilds paragraphs from the hard-wrapped lines of the PDF. A document is dropped if it has fewer than 300 words or is mostly not in the Latin script. A further OCR noise filter drops any legal document in which more than 2.5% of the words contain stray characters typical of poor OCR. Older judgments are the main source of this noise, and 1,647 Supreme Court and 10,083 High Court documents were removed for this reason.

Duplicates were then removed in two passes. Exact duplicates were found by hashing the normalised text with SHA-1. Near-duplicates were found with MinHash using 128 permutations over 5-word shingles and locality-sensitive hashing with a similarity threshold of 0.8 [31]. High Courts often publish the same order under several case numbers, so near-duplicates were common there: 1,463 exact and 1,801 near-duplicate High Court judgments were removed. Among Supreme Court documents, 4,660 exact duplicates and 6 near-duplicates were removed. FineWeb-Edu is already deduplicated by its authors, and only 5,086 exact duplicates were found in our sample.

## 3.4 Decontamination

Every legal pretraining document was compared with all evaluation text: the validation and test documents of the four IL-TUR tasks and the IN-Abs and IN-Ext test judgments and summaries, 23,675 documents in all. Both sides were split into 13-word shingles. Shingles that occur very often in legal text, such as standard phrases in judgment headers, were ignored; there were 78,208 of these. A pretraining document was dropped if more than 5% of its shingles appeared in the evaluation text. This removed 1,163 Supreme Court and 521 High Court documents. Web text was not checked, as the evaluation documents are court judgments.

Finally, 1,000 Supreme Court and 1,000 High Court documents were held out as a legal validation set, and 2,000 FineWeb-Edu documents as a web validation set. This split was made before tokenisation, so no validation document was ever seen by the tokeniser or the model. Figure 3.2 and Table 3.1 summarise the effect of each step.

!fig deliverables/figures/fig_data_funnel.png | Documents removed at each step of the legal data pipeline

!table The final pretraining corpus
!widths 2.2,1.5,1.6,1.8
| Source | Training documents | Training words | Training tokens |
| Supreme Court | 35,026 | 207.0 M | 273.2 M |
| High Courts | 101,739 | 101.8 M | 157.1 M |
| FineWeb-Edu | 1,185,550 | 914.7 M | 1,254.4 M |
| Validation (legal / web) | 2,000 / 2,000 | 7.0 M / 1.6 M | 9.5 M / 2.2 M |

## 3.5 Tokeniser

The tokeniser is a byte-level BPE tokeniser with a vocabulary of 32,000 tokens, trained by the team with the BPE trainer of the Hugging Face tokenizers library; no existing vocabulary was used. It was trained on a 2 GB sample of the training split: 700 MB of Supreme Court text, 300 MB of High Court text and 1 GB of FineWeb-Edu. Text is normalised with NFKC before splitting.

Two variants were trained that differ only in how digits are split before the BPE merges. The first splits every digit separately. The second, adapted from the GPT-2 splitting pattern, keeps numbers as chunks of up to three digits together with their leading space, so that " 302" can become one token. Table 3.2 compares their fertility on 500 held-out legal and 500 held-out web documents. The grouped variant encodes legal text in 1.375 tokens per word against 1.466, about 6% fewer tokens, and it was chosen. With it, " Section 302 of the IPC" becomes five tokens, against eight with single digits. Both variants reconstructed all 1,000 test documents exactly.

!table Tokeniser fertility (tokens per word) on held-out documents
!widths 2.6,1.6,1.6
| Variant | Legal text | Web text |
| Single digits | 1.466 | 1.460 |
| Grouped digits (chosen) | 1.375 | 1.406 |

Ten special tokens were reserved with ids 0 to 9: <|endoftext|>, which separates documents and starts every input, <|pad|>, <|sep|>, four task tokens (<|task_rr|>, <|task_ner|>, <|task_lsi|> and <|task_summ|>), <|summary|> and two reserved tokens. Each document in the training data is followed by <|endoftext|>, and the tokenised sources are stored as flat arrays of 16-bit integers.

## 3.6 Model Architecture

NyayaLM is a decoder-only Transformer, shown in Figure 3.3, written from scratch in PyTorch. Tokens are mapped to 768-dimensional embeddings and passed through 12 identical blocks. Each block applies RMSNorm [5] and causal multi-head self-attention with 12 heads of 64 dimensions, adds the result back to its input, then applies RMSNorm and a SwiGLU feed-forward layer [6] with a hidden size of 2,048 and adds that back too. Rotary position embeddings [7] are applied to the queries and keys of every attention layer, with a base of 10,000. After the last block a final RMSNorm is applied, and the output layer, which shares its weights with the input embedding [8], produces a probability for each of the 32,000 tokens. No layer has a bias term. The model has 109.5 million parameters. Attention uses PyTorch's fused scaled dot-product attention.

!fig deliverables/figures/fig_model.png | The NyayaLM decoder | 3.2

The training objective is the usual one for language models. For a sequence of T tokens, the loss is the average negative log-likelihood of each token given those before it:

!eq L = −(1/T) Σₜ log p(xₜ | x₁, …, xₜ₋₁),   t = 1, …, T | 3.1

Losses are reported in nats per token. Perplexity is exp(L). Because tokenisers differ, losses were also converted into bits per byte of text, which does not depend on the tokeniser.

## 3.7 Pretraining

The pretraining hyperparameters are listed in Table 3.3. Each optimisation step uses 524,288 tokens: micro-batches of 8 sequences of 1,024 tokens, with gradients accumulated over 64 micro-batches. The model was trained for 4,578 steps, or 2.4 billion tokens. Each source is sampled with a fixed weight: 52.2% FineWeb-Edu, 30.4% Supreme Court and 17.4% High Court text. The web text is therefore seen about once and the legal text about 2.67 times. The windows for each step are drawn with a random generator seeded by the step number, so a resumed run sees exactly the same data as an uninterrupted one.

!table Pretraining settings
!widths 2.4,3.6
| Setting | Value |
| Parameters | 109.5 M (12 layers, width 768, 12 heads) |
| Context length | 1,024 tokens |
| Tokens per step | 524,288 (8 × 1,024 × 64 accumulation) |
| Steps / total tokens | 4,578 / 2.4 B |
| Optimiser | AdamW [35], β = (0.9, 0.95), weight decay 0.1 |
| Learning rate | 6 × 10⁻⁴ peak, 200 warm-up steps, cosine decay to 6 × 10⁻⁵ |
| Gradient clipping | 1.0 |
| Precision | bfloat16 autocast [36], fused AdamW |
| Evaluation | every 250 steps, 2 M tokens of each validation set |
| Seed | 1337 |

Three checks were run before the full run. A unit test suite checked the model's shapes, the causal mask, the loss and generation on the CPU. An overfit test trained the full model on a single batch of 8 sequences of 256 tokens for 300 steps; the loss fell from 10.46 to 0.0007 in 22 seconds, showing that the model and optimiser can learn. A dry run trained a 42.1 million parameter version (8 layers, width 512) on 300 million tokens in 52 minutes. During the dry run the process was killed and resumed to confirm that training continues exactly where it stopped, with the same data, optimiser state and random state.

Checkpoints were written every 250 steps to a temporary file and then renamed, so a crash could not leave a corrupt checkpoint; the last three were kept. Training could be paused at any time by creating a STOP file, which made the trainer save a checkpoint and exit. This mattered because the GPU was in a personal computer that was also used for other work.

## 3.8 Context Extension

Many judgments are longer than 1,024 tokens, and the headnote and statute tasks benefit from seeing more of the document. After pretraining, the model was trained for a further 381 steps at a context length of 2,048 tokens, using only legal text (63.5% Supreme Court, 36.5% High Court). Each step still used 524,288 tokens (micro-batches of 4 sequences of 2,048 tokens and 64 accumulation steps), about 200 million tokens in total. The learning rate was kept constant at 6 × 10⁻⁵, the final learning rate of pretraining, after 20 warm-up steps. RoPE needs no new parameters for longer positions, so the model was simply trained on longer windows [37].

The test for this stage (Gate 5) is that, on held-out 2,048-token legal windows, the loss on positions 1,024 to 2,047 should be no higher than the loss on positions 0 to 1,023. A model that ignored the extra context would do worse in the second half.

## 3.9 Downstream Tasks and Baselines

Four IL-TUR tasks were used; Table 3.4 gives their sizes.

!table The IL-TUR tasks used in this project
!widths 1.6,2.6,2.3,1.5
| Task | Input and output | Data | Metric |
| RR | Label each sentence with one of 13 roles | 80 / 10 / 10 judgments; 16,845 training sentences | macro-F1 |
| L-NER | Find spans of 12 entity types | 105 judgments, 12,588 spans, 3-fold CV | strict macro-F1 |
| LSI | Predict the IPC sections (of 100) for case facts | 42,750 / 10,181 / 13,019 cases | macro-F1 |
| SUMM | Write the headnote of a judgment | 7,030 training, 100 test (IN-Abs) | ROUGE-L |

Before any neural model was trained, a non-neural baseline was built for every task, so that the value added by NyayaLM could be measured. For RR, each sentence is represented by TF-IDF features of the sentence and its neighbours together with its relative position in the document, and classified with a class-balanced logistic regression. For L-NER, each word is described by hand-written features (its form, capitalisation, shape, and the surrounding words) and labelled with BIO tags by a linear classifier trained with stochastic gradient descent. For LSI, TF-IDF features of the facts are classified with one logistic regression per section, and the decision threshold is tuned on the development set. For SUMM, two extractive baselines were used under a budget of 550 words: lead-k, which takes the first sentences, and TextRank [33], which ranks sentences with a graph built from their similarities.

## 3.10 Fine-Tuning

For each task, the context-extended model was loaded, a task token was placed at the start of the input, and a small output layer was added. Figure 3.4 shows the input formats.

!fig deliverables/figures/fig_task_inputs.png | Input formats for the four tasks

For RR, the input is the current sentence (up to 192 tokens) with the two previous sentences and the next sentence as context (64 tokens each), separated by <|sep|>; the hidden state of the last token is classified into 13 roles. The loss weights each class by the square root of its inverse frequency, because some roles are very rare (only three training sentences are labelled as an overruled precedent). For L-NER, each judgment is cut into chunks of about 250 tokens at sentence boundaries. Because a causal model cannot see the words to the right of a token, each chunk is fed twice, separated by <|sep|>, and the tokens of the second copy, which can attend to the whole first copy, are labelled with 25 BIO tags. For LSI, the last 2,047 tokens of the facts are used, the hidden states are averaged and passed to 100 sigmoid outputs; the loss gives positive examples a weight of the square root of the ratio of negatives to positives, capped at 30, and the decision threshold is tuned on the development set. For SUMM, no new layer is added: the input is the first 900 and last 400 tokens of the judgment followed by <|summary|>, and the model is trained to write the headnote of up to 700 tokens, with the loss computed only on the headnote. Headnotes are generated with beam search (4 beams), blocking repeated trigrams and requiring at least 100 tokens.

All tasks use AdamW with a learning rate of 5 × 10⁻⁵ for the pretrained layers and ten times that for the new layer, a 5% linear warm-up followed by linear decay, dropout of 0.1 and gradient clipping at 1.0. After each epoch the model is scored on the development set (for L-NER, on five held-out training documents per fold), and training stops when the score has not improved for a set number of epochs; the best epoch's weights are kept. Where more than one training configuration was tried, the configuration with the higher development score was kept. Test scores were never used to make a choice.

## 3.11 Evaluation Metrics

RR and LSI are scored with macro-F1, the unweighted mean of the per-class F1 scores, so rare classes count as much as common ones. L-NER uses strict macro-F1: a predicted entity counts only if its type and both boundaries match the gold span exactly, after trimming whitespace and punctuation at the edges. Summaries are scored with ROUGE-1, ROUGE-2 and ROUGE-L F-measures with stemming [34]. A separate 30-question knowledge probe tests the pretrained model without fine-tuning: each question is a sentence from Indian criminal law that stops before a section number, such as "Theft is punishable under Section", and the model must give the correct answer a higher probability than three wrong ones.

## 3.12 Demo Application

The demo is a Gradio web application with five tabs. "Analyse a judgment" accepts pasted text or a PDF, splits it into sentences and runs the four task models; it shows each sentence coloured by its role, highlights the entities, ranks the likely IPC sections and drafts a headnote. Each panel states the model's measured test score, its baseline and the best published score. "Draft" lets the base model continue a judgment from a template, "Ask" scores candidate answers to fill-in-the-blank questions, "Look inside" shows next-token probabilities and a heat map of how surprising each token is, and "About" describes the model and its limitations. Every page warns that the text may be wrong and is not legal advice.

## 3.13 Software Requirements

!table Software used in the project
!widths 2.2,3.8
| Software | Use |
| Python 3.12 | All code |
| PyTorch 2.11 (CUDA 12.8) | Model, training, fine-tuning |
| Hugging Face tokenizers | BPE trainer only (no pretrained vocabulary) |
| PyMuPDF | PDF text extraction |
| datasketch | MinHash and LSH for near-duplicate detection |
| NumPy, PyArrow | Token arrays and Parquet files |
| scikit-learn | Baselines and metrics |
| rouge-score | ROUGE evaluation |
| Gradio | Demo application |
| TensorBoard, Matplotlib | Training logs and figures |
| boto3, Git, GitHub | Data download, version control, model release |

## 3.14 Hardware Requirements

!table Hardware used in the project
!widths 2.2,3.8
| Component | Specification |
| GPU | NVIDIA GeForce RTX 5070, 12 GB |
| CPU | AMD Ryzen 7 9700X, 8 cores |
| Memory | 31 GB RAM |
| Storage | about 50 GB for data and checkpoints |
| Operating system | Windows 11 |
