<!-- batch 3 -->
# 4 | RESULTS AND DISCUSSION

## 4.1 System Architecture

The system runs on a single Windows workstation with one GPU. Raw data is downloaded from the public S3 buckets of the AWS Open Data Registry and from Hugging Face, processed on the CPU, and stored as JSON Lines files and then as token arrays. The GPU is used for pretraining, context extension, fine-tuning and serving the demo. Since one GPU was shared by every stage, a queue script ran the GPU jobs one after another, logged their output and stopped at the first failure, so long runs could proceed overnight without supervision. The code, results and trained weights are kept in a Git repository, with the weights attached to a release because they are too large for Git itself.

## 4.2 High-Level Design

The code is organised into five parts. The data pipeline (src/download_*.py, extract.py, clean.py, dedup.py, decontam.py and split.py) turns raw PDFs and Parquet files into clean training and validation text. The tokeniser part (train_tokenizer.py, check_tokenizer.py and tokenize_shards.py) trains the BPE tokeniser, checks it and writes the token arrays. The model part (model.py, data_loader.py and train.py) defines the network and trains it from a YAML configuration file; the same trainer handles the dry run, pretraining and context extension through three configuration files. The task part (src/tasks) contains the IL-TUR loaders and metrics, the baselines and the fine-tuning code for all four tasks. The demo part (demo/app.py and demo/analyse.py) serves the base model and the task models. Unit tests for the model and the trainer run on the CPU, and separate GPU checks cover the overfit test, memory use and the NER label round trip.

## 4.3 Low-Level Design

Three details of the implementation deserve mention. First, the data loader never builds batches in advance. For every optimisation step it creates a random generator from the pair (seed, step), picks the source of each window according to the mixture weights and picks a random offset in that source's token array. A background thread prepares the next step's batch while the GPU works on the current one. Because the windows depend only on the step number, resuming from a checkpoint reproduces the data stream exactly, which the unit tests confirm by comparing a resumed run with an uninterrupted one.

Second, checkpoints hold the model, the optimiser state, the step number and the states of all random generators. They are written to a temporary file that is renamed only after the write completes, and the best checkpoint by legal validation loss is kept as a hard link. For fine-tuning and the demo, a smaller export of the weights alone (438 MB instead of 1.3 GB) is used.

Third, the named entity tagger needs a mapping between characters and tokens. The tokeniser reports character offsets for every token, including any leading space. Gold spans are converted to BIO tags on tokens, and predicted tags are converted back to character spans. To make sure that this conversion does not itself lose accuracy, the gold annotations were passed through it and scored against themselves: the round trip reaches 96.8 strict macro-F1, which is therefore the upper bound for any model using this scheme.

## 4.4 Pretraining Results

Training ran for 4,578 steps at a median throughput of 46,815 tokens per second, using 8.8 GB of GPU memory, and took about 13 hours. Figure 4.1 shows the validation loss on legal and web text over the whole of training, including the context extension. Both losses fell at every evaluation. The training loss fell from 9.77 at the start to 2.74 at the end. There were no loss spikes, and the largest gradient norm after the warm-up was 0.84, well below the clipping threshold of 1.0.

!fig deliverables/figures/fig_training_curves.png | Validation loss during pretraining (1,024-token windows) and context extension (2,048-token windows)

Table 4.1 gives the final numbers. The loss on held-out legal text, 2.322 nats per token, is more than one nat lower than on web text, as expected for text that is more formulaic and makes up half of the training mixture. Converted to bits per byte, the model needs 0.76 bits for each byte of legal text and 1.09 for each byte of web text. The losses were still falling slowly at the end of training, by about 0.015 over the last three evaluations, which suggests that more data or longer training would still help.

!table Pretraining results at step 4,578
!widths 2.4,1.8,1.8
| Measure | Legal validation | Web validation |
| Loss (nats per token) | 2.322 | 3.370 |
| Perplexity | 10.2 | 29.1 |
| Bytes per token | 4.41 | 4.45 |
| Bits per byte | 0.759 | 1.092 |

Text sampled from the model reads like a judgment. Given the prompt "The appellant was convicted under", it continued: "...under Section 302 of the Indian Penal Code, 1860 (hereinafter referred to as "IPC") and sentenced to suffer life imprisonment. The prosecution case is that on 15th June, 19..." The model reproduces the structure of Indian judgments, including headers, coram lines, paragraph numbering and citation formats. It also invents facts freely: in one sample it cited "Section 11A of the Arbitration Act", which does not exist. This is expected for a model of this size and is the reason the demo labels all generated text as unverified.

## 4.5 Legal Knowledge Probe

The 30-question probe tests what the pretrained model knows about Indian criminal law before any fine-tuning. NyayaLM answered 27 of the 30 questions correctly (90%), where chance is 25%. Its three errors were to choose Section 307 instead of 304B for dowry death, Section 302 instead of 379 for theft, and Section 438 instead of 482 for the inherent powers of the High Court. In each case the wrong answer is a related and very frequent section. The 42 million parameter dry-run model scored 24 of 30 (80%). With only 30 questions, the difference between the two models is not statistically reliable, but both results are far above chance, which shows that the models have absorbed real legal knowledge from the corpus.

## 4.6 Context Extension

Figure 4.2 shows the result of the Gate 5 test on 300 held-out legal windows of 2,048 tokens. Before extension, the model's loss on the second half of each window was 3.63, far worse than the 2.31 on the first half: positions beyond its training length confused it. After extension, the loss on the second half fell to 2.19, lower than the 2.29 on the first half. Tokens later in a window can see more of the document, so they are easier to predict once the model has learned to use the longer context. The gate passed. The extension also slightly improved the first half (2.31 to 2.29), and the web loss rose from 3.37 to 3.42, which is expected since no web text was used in this stage.

!fig deliverables/figures/fig_context.png | Loss on the two halves of 2,048-token legal windows, before and after context extension | 4.6

## 4.7 Rhetorical Role Labelling

NyayaLM reached 43.2 macro-F1 on the RR test set, against 40.1 for the TF-IDF baseline and 69.0 for the best published model, a multi-task BERT model. It scored 46.8 on income-tax judgments and 40.5 on competition-law judgments. The training curve shows the main weakness: the training loss fell from 1.32 in the first epoch to 0.10 in the fourth, while the development score peaked at 44.4 in the second epoch and did not improve after that. The model memorises the 16,845 training sentences quickly. A second configuration with a lower learning rate (2 × 10⁻⁵) and higher dropout (0.2) slowed the fall of the training loss but reached a lower development score (42.7) and the same test score, so the first configuration was kept. We believe the main limit is the input: each sentence sees only one or two neighbours, while roles such as "ratio of the decision" and "ruling by the present court" depend on where a sentence sits in the whole judgment. The 13 classes are also very unbalanced; the rarest role has three training examples, which caps macro-F1.

## 4.8 Legal Named Entity Recognition

L-NER gave the strongest result. Averaged over the three folds, NyayaLM reached 45.3 strict macro-F1 (folds 44.8, 45.1 and 45.9) and 55.1 strict micro-F1, against 26.5 for the word-feature baseline and 48.6 for the best published model, InLegalBERT with a CRF layer. The gap to that model, which was pretrained on millions of legal documents, is 3.3 points. Figure 4.3 compares the two systems for each entity type.

!fig deliverables/figures/fig_entity_labels.png | Strict F1 for each entity type, NyayaLM against the baseline (mean of three folds)

Entity types with a consistent surface form are close to solved: dates reach 87.0 F1, courts 76.2 and statutes 67.6. The largest gains over the baseline are for case numbers (51.5 against 11.9), statutes and precedents, where knowing what legal citations look like helps. The weakest types are appellant (17.2), respondent (18.2) and witness (21.0). These are all person or organisation names, and telling them apart depends on the role a name plays in the case, often stated many paragraphs away. The first configuration trained for 8 epochs and scored 43.9; since the development score was still rising, a second configuration trained for up to 15 epochs with more patience, and it was kept on its higher development score. Part of the gain also came from a fix to the decoder, which had counted spans consisting only of a line break as predictions.

## 4.9 Statute Identification

On LSI, NyayaLM reached 39.0 macro-F1 and 48.0 micro-F1. This is above the best published result of 28.1, but below our TF-IDF baseline at 40.5. The development score rose from 31.9 after the first epoch to 39.1 after the fourth and then stayed flat, so longer training would not have closed the gap.

A simple keyword baseline that beats a published neural model needs an explanation, and we looked for one. Names in the LSI facts are anonymised, and the statutes are meant to be hidden. However, many facts still mention the sections, written in forms the masking missed, such as "undersection 302". A script that searches the facts for each gold section number found that 16.1% of the test cases mention at least one of their gold sections literally, covering 7.0% of all gold labels. A TF-IDF model picks up these strings directly. The published number is also likely to use a different setup from ours. For these reasons we compare NyayaLM on LSI with our own baseline rather than with the published figure. A practical limit is also visible: 25% of the fact descriptions are longer than 2,048 tokens, and the model sees only the last 2,047 tokens of each.

## 4.10 Headnote Generation

Table 4.2 compares the summaries. NyayaLM's headnotes reach ROUGE-1, ROUGE-2 and ROUGE-L of 0.499, 0.260 and 0.260. TextRank reaches 0.532, 0.290 and 0.281 under the same 550-word budget, and the best published model, Legal-LED, reaches 0.33 ROUGE-L. The generated headnotes average 436 words, shorter than the median reference of 598 words.

!table Headnote generation on the 100 IN-Abs test judgments
!widths 2.6,1.1,1.1,1.1
| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
| Lead-k (550 words) | 0.465 | 0.216 | 0.226 |
| TextRank (550 words) | 0.532 | 0.290 | 0.281 |
| NyayaLM (beam 4) | 0.499 | 0.260 | 0.260 |
| Legal-LED (published) | – | – | 0.33 |

ROUGE measures word overlap with the reference, and extractive methods copy sentences from the judgment, much of which the official headnote also paraphrases closely. Reading the generated headnotes is more informative than the scores. They are fluent, follow the structure of a real headnote (facts, the question, the holding) and usually describe the right case. They also make factual errors. In one wealth-tax case, the headnote gave the assessee's argument to the wrong party; in a bail case it wrote that the petitioners "prayed to dismiss the petition" and used the wording of anticipatory bail for a regular bail order. Generated text also copies OCR artefacts from the source, such as words split by a stray space. Errors of this kind, which are known as hallucinations [43], are the main reason why a headnote from a model of this size can only be a draft. A human faithfulness rating of 20 generated headnotes by the team is planned.

## 4.11 Overall Comparison

Figure 4.4 and Table 4.3 bring the four tasks together. NyayaLM beats the non-neural baseline on the two tasks that depend most on understanding language in context, roles and entities, and comes within 3.3 points of the best published model on entities. It trails the baseline slightly on statute identification, where label leakage favours keyword matching, and on headnotes, where ROUGE favours extraction.

!fig deliverables/figures/fig_task_results.png | Test scores of the baselines, NyayaLM and the best published models

!table Final test results (each NyayaLM model chosen by development score)
!widths 1.9,1.6,1.2,1.2,1.6
| Task | Metric | Baseline | NyayaLM | Best published |
| RR | macro-F1 | 40.1 | 43.2 | 69.0 |
| L-NER | strict macro-F1 | 26.5 | 45.3 | 48.6 |
| LSI | macro-F1 | 40.5 | 39.0 | 28.1 |
| SUMM | ROUGE-L | 0.281 | 0.260 | 0.33 |

The best published models all start from encoders pretrained on much more data than ours. InLegalBERT, for example, starts from an existing legal BERT model and is trained further on 5.4 million Indian legal documents. NyayaLM learned everything it knows from 2.4 billion tokens processed in about 13 hours on one GPU. Seen in that light, the entity result in particular shows that in-domain data goes a long way.

## 4.12 Demo

Figures 4.5 to 4.8 show the demo running with the fine-tuned models on held-out judgments. On a GPU, analysing a judgment takes under ten seconds and drafting a headnote another two to five seconds; the Draft tab generates about 137 tokens per second. On a bail order from the Karnataka High Court, the eight sections the model ranks highest include all five of 147, 148, 323, 324 and 506 that were actually charged, together with three plausible but incorrect ones. Each panel shows the measured test score of its model, so a user can judge how far to trust it.

!fig docs/img/demo_roles.png | The Analyse tab: rhetorical role of each sentence of a Supreme Court judgment | 5.8
!fig docs/img/demo_entities.png | Legal entities highlighted in the same judgment | 5.8
!fig docs/img/demo_sections.png | Likely IPC sections for a High Court bail order | 5.8
!fig docs/img/demo_surprise.png | The Look inside tab: tokens the base model did not expect are shaded | 5.8

## 4.13 Discussion and Limitations

Several points stand out. First, a small model trained from scratch is useful for structured extraction. On entities it nearly matches a model built on far more pretraining, and its knowledge probe and generated text show that it has learned the conventions of Indian judgments. Second, generation remains unreliable. The headnotes read well but contain errors, and a reader cannot tell the correct parts from the wrong ones without checking the judgment. Third, careful evaluation changed our conclusions. Without the baselines, the LSI result would have looked like a large improvement over the published best; without decontamination, all scores would have been in doubt; and without choosing on development data, the follow-up experiments could have inflated the test results.

The project also has clear limitations. The model reads at most 2,048 tokens, while many judgments are much longer. The RR training data covers only competition-law and income-tax judgments, and the LSI data covers only criminal cases, so these models are less reliable on other kinds of judgment. The model is English-only, although many Indian courts also publish in other languages. Finally, all results come from a single training run per configuration with one seed, so differences of a point or less between configurations should not be over-interpreted.
