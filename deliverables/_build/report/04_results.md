<!-- batch 3 -->
# 4 | RESULTS AND DISCUSSION

## 4.1 System

All system components fit on a single Windows computer, with one GPU. Data is downloaded from the AWS Open Data Registry’s public S3 buckets and from Hugging Face. It is then cleaned and stored as JSON Lines files and subsequently as arrays of tokens. Pretraining, context extension and fine-tuning and serving all utilise the GPU. As there was just one GPU, a script controlled the sequential execution, logging and termination on error of the GPU jobs. This enabled unsupervised overnight execution. Code and trained model weights are stored in a Git repository. We store the model weights separately as they are too large for Git.

## 4.2 High-Level Design

Code is separated into data, tokeniser, model, task and demo areas. The data code (download_*.py, extract.py, clean.py, dedup.py, decontam.py and split.py) processes raw Parquet and PDF data into clean training and validation text. Tokens are generated, validated and stored via the tokeniser code (train_tokenizer.py, check_tokenizer.py and tokenize_shards.py). The model code (model.py, data_loader.py and train.py) constructs and trains a model, using a YAML file to control the training. The same trainer is used for the dry-run, pretraining and context extension stages, controlled by three different YAML files. Task code (src/tasks) includes IL-TUR data loaders and evaluation metrics, baselines and fine-tuning code for the four tasks. The demo code (app.py and analyse.py) serves both base and task models. Model and trainer unit tests are executed on the CPU. Dedicated GPU evaluations are performed for the overfit test and for measuring memory usage and NER encoding-decoding.

## 4.3 Low-Level Design

Three key design choices were made. Firstly, batches are not preloaded. For each optimisation iteration, a pseudorandom number generator is seeded using (seed, step), and a source for a data window is selected according to the mixing weights. Within that source a pseudorandom offset is then chosen for the window. Whilst the GPU is working on a batch, a background thread prepares the next batch. As data windows only depend on the step number, a checkpoint enables an exact continuation of a data flow – a fact verified by unit tests by comparing continuation and continuous executions.

Secondly, checkpoints store model weights, optimiser state, the current step and pseudorandom number generator states. They are stored in a temporary file until successfully saved, at which point the file is renamed. The ‘best’ checkpoint (lowest validation loss on legal data) is then hard-linked. For fine-tuning and the demo, a lighter version of the checkpoint, comprising solely the model weights (438MB), is exported (rather than the 1.3GB version).

Thirdly, the character-to-token mapping is required for the entity tagger. The tokeniser provides information on which characters correspond to each token, including any preceding space. Gold entity spans are encoded as token BIO tags. Predicted tags are then decoded back into character-based spans. To ensure that this encoding-decoding process itself does not reduce accuracy, gold tags were encoded and decoded, and the resulting tags were evaluated against the original gold tags. An encoding-decoding strict macro-F1 score of 96.8 was achieved. This is thus the maximum score achievable by a model using this encoding-decoding method.

## 4.4 Pretraining

The model was trained for 4,578 steps at a median rate of 46,815 tokens per second. During training, 8.8GB of GPU memory was used. Training lasted approximately 13 hours. Figure 4.1 illustrates the validation loss on both legal and web data throughout training including context extension. Validation losses continually decreased. Training loss reduced from 9.77 to 2.74. No sharp increases in loss occurred. Following the warm-up period, the largest gradient norm was 0.84, below the 1.0 clipping threshold.

!fig deliverables/figures/fig_training_curves.png | Validation loss during pretraining (1,024-token windows) and context extension (2,048-token windows)

Final values are displayed in Table 4.1. As anticipated for more formulaic data, the validation loss for the legal data (2.322 nats/token) is over a nat lower than for the web data. Converted to bits/byte, the model requires 0.76 and 1.09 bits/byte for legal and web data respectively. Towards the end of training, losses continued to decrease, by around 0.015 over the last three evaluations. Thus further data and/or training would still be beneficial.

!table Pretraining results at step 4,578
!widths 2.4,1.8,1.8
| Measure | Legal validation | Web validation |
| Loss (nats per token) | 2.322 | 3.370 |
| Perplexity | 10.2 | 29.1 |
| Bytes per token | 4.41 | 4.45 |
| Bits per byte | 0.759 | 1.092 |

Model-synthesised text resembles that of a judgement. Prompted with “The appellant was convicted under”, the model continued: “...under Section 302 of the Indian Penal Code, 1860 (hereinafter referred to as "IPC") and sentenced to suffer life imprisonment. The prosecution case is that on 15th June, 19...” As well as mirroring the format of Indian judgements (for instance, including headings, coram and paragraph numbering and referencing), the model freely invents new facts. For example, it referenced “Section 11A of the Arbitration Act” which does not exist. As expected for a model of this scale, the model does this. Consequently, the demo annotates all model-generated text as unconfirmed.

## 4.5 Legal Knowledge Probe

The probe comprises 30 questions, and assesses the knowledge of the pre-trained model regarding Indian criminal law. NyayaLM answered 27 (90%) correctly (chance = 25%). It incorrectly identified: Section 307 (should be 304B) for dowry death, Section 302 (should be 379) for theft and Section 438 (should be 482) for the inherent powers of the High Court. In each case, the incorrect section is both related to and highly commonly used. The 42 million parameter dry-run model achieved 24/30 (80%). Although only 30 questions were used, the difference between the two models is not statistically significant. Nevertheless, both scores are well above chance and so the models have clearly absorbed genuine legal knowledge.

## 4.6 Context Extension

Figure 4.2 displays the outcome of the Gate 5 test on 300 validation legal data windows (2048 tokens). Previously, the model had a markedly higher loss (3.63) on the second half of data windows than on the first (2.31). This was due to the model being unable to process tokens beyond its training window. Post-extension, the second half loss reduced to 2.19, even below the first half’s 2.29. Later tokens in a data window can access more document information and so can be predicted more easily by a model which has learnt to exploit extended context. Extension was successful. Furthermore, extension also marginally improved the first half loss (to 2.29). For web data, loss increased slightly (to 3.42 from 3.37). As no web data was used in extension, this is expected.

!fig deliverables/figures/fig_context.png | Loss on the two halves of 2,048-token legal windows, before and after context extension | 4.6

## 4.7 Rhetorical Role Labelling

NyayaLM obtained a macro-F1 score of 43.2 on the RR test set, surpassing the TF-IDF baseline (40.1) and being 25.8 points below the best published multi-task BERT model (69.0). It attained 46.8 and 40.5 macro-F1 scores for income-tax and competition law judgments respectively. Analysis of the training curve highlights the main issue: training loss reduced significantly from 1.32 in the first epoch to 0.10 in the fourth. However, the development score peaked in the second epoch (44.4) and did not then improve. The model rapidly learns and memorises the 16,845 training sentences. A second configuration with a reduced learning rate (2×10⁻⁵) and increased dropout (0.2) slowed training loss reduction but led to a lower development score (42.7). The initial configuration was therefore retained as it achieved a higher development score and an equal test score. We believe that input to be the main limiting factor. As only one or two neighbouring sentences are seen by each sentence, roles such as “ratio of the decision” and “ruling by the present court” rely on a sentence’s position within the whole judgement. Moreover, the 13 roles are highly unevenly distributed. The least common role has just three training examples and so macro-F1 is capped.

## 4.8 Legal Named Entity Recognition

L-NER produced the best results. Across the 3 folds, NyayaLM attained an average strict macro-F1 score of 45.3 (44.8, 45.1 and 45.9) and strict micro-F1 of 55.1. This far exceeds the word-features baseline (26.5) and comes close to the best published model (48.6), InLegalBERT which adds a CRF layer. The difference between the latter, which was pre-trained on millions of legal documents, and NyayaLM is 3.3 points. Figure 4.3 shows a comparison between the two systems for each entity type.

!fig deliverables/figures/fig_entity_labels.png | Strict F1 for each entity type, NyayaLM against the baseline (mean of three folds)

Those with stable visual representations are largely successfully recognised. Dates (F1 = 87.0), courts (F1 = 76.2) and statutes (F1 = 67.6) are all well recognised. Greatest improvements over the baseline are for case numbers (51.5 v. 11.9), and statutes and precedents, where knowledge of legal referencing patterns is beneficial. Least well recognised are appellant (17.2), respondent (18.2) and witness (21.0). These all relate to people or organisations and discrimination between them is based on their role in the case. Often this is specified many paragraphs away. The initial configuration trained for 8 epochs and attained 43.9. As the development score continued to rise, a second configuration was trained for up to 15 epochs with greater patience. This was retained as it had a higher development score. Part of the improvement also resulted from correcting a decoder issue whereby it had been predicting token spans which comprised only a line break.

## 4.9 Statute Identification

NyayaLM attained a macro-F1 score of 39.0 and micro-F1 of 48.0 on LSI. This is better than the best published score (28.1) but is below our TF-IDF baseline (40.5). The development score rose from 31.9 after the first epoch to 39.1 after the fourth and then stabilised. Additional training would therefore not have closed the performance gap.

Whilst a simple keyword baseline outperforms a published neural model, it is important to understand why. Although names in LSI facts are anonymised and statutes are intended to be concealed, many facts still refer to sections. These are often expressed in ways which were not masked, for example, “undersection 302”. A script which searched for gold section numbers in facts revealed that 16.1% of test case facts at least mention one gold section number verbatim. This represents 7.0% of all gold labels. As a TF-IDF model directly recognises such strings, it therefore performs well. The published model is also likely to have been trained in a different manner to us. For these reasons, rather than comparing NyayaLM’s LSI performance to that of the published model, we compare it with our baseline. Practically, 25% of fact descriptions exceed 2048 tokens and so the model only sees the final 2047 tokens of each.

## 4.10 Headnote Generation

Table 4.2 compares the different summarisation approaches. NyayaLM achieves ROUGE-1, ROUGE-2 and ROUGE-L scores of 0.499, 0.260 and 0.260. TextRank attains 0.532, 0.290 and 0.281 using the same 550-word limit. The best published model, Legal-LED, achieves 0.33 ROUGE-L. On average, NyayaLM’s headnotes are 436 words, shorter than the median 598 words of reference data.

!table Headnote generation on the 100 IN-Abs test judgments
!widths 2.6,1.1,1.1,1.1
| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
| Lead-k (550 words) | 0.465 | 0.216 | 0.226 |
| TextRank (550 words) | 0.532 | 0.290 | 0.281 |
| NyayaLM (beam 4) | 0.499 | 0.260 | 0.260 |
| Legal-LED (published) | – | – | 0.33 |

ROUGE evaluates similarity in word usage between a summary and reference. Extractive methods select sentences from a judgement, many of which are also closely paraphrased in the official headnote. Despite this, headnotes generated by the model are more informative to read. They are fluent and replicate the structure of a genuine headnote (fact, issue and holding sections). Typically, they correctly identify the relevant case. However, they can also be factually inaccurate. For example, a wealth tax headnote incorrectly attributed the assessee’s argument to the wrong party. In a bail case, it stated that petitioners “prayed to dismiss the petition” and used language specific to an anticipatory bail order when describing a regular bail order. Furthermore, generated text can replicate OCR anomalies from the source text, such as words incorrectly separated by an extra space. Such hallucinations [43] are predominantly responsible for why only a draft headnote can be produced by a model of this scale. A human evaluation of 20 generated headnotes is to be conducted by the team.

## 4.11 Overall Comparison

Figure 4.4 and Table 4.3 collate information for the four tasks. NyayaLM outperforms the non-neural baseline on the two tasks most reliant on contextual language understanding (roles and entities). It also comes within 3.3 points of the best published entity model. Compared to the baseline, it slightly under-performs on statute identification where label leakage favours keyword matching and on headnotes where ROUGE favours extractive methods.

!fig deliverables/figures/fig_task_results.png | Test scores of the baselines, NyayaLM and the best published models

!table Final test results (each NyayaLM model chosen by development score)
!widths 1.9,1.6,1.2,1.2,1.6
| Task | Metric | Baseline | NyayaLM | Best published |
| RR | macro-F1 | 40.1 | 43.2 | 69.0 |
| L-NER | strict macro-F1 | 26.5 | 45.3 | 48.6 |
| LSI | macro-F1 | 40.5 | 39.0 | 28.1 |
| SUMM | ROUGE-L | 0.281 | 0.260 | 0.33 |

All top performing published models are based on encoders which have been pre-trained on vastly more data than we used. For example, InLegalBERT is based on an extant legal BERT encoder and is further trained on 5.4 million Indian legal documents. By contrast, NyayaLM self-trained on around 13 hours’ worth of processing (on one GPU) of 2.4 billion tokens. Thus, in particular, the entity results emphasise the value of in-domain data.

## 4.12 Demo

Figures 4.5-8 present the functionality of the demo, using fine-tuned models, on validation judgements. Judgements can be analysed on a GPU in under 10 seconds and headnotes drafted in a further 2-5 seconds. The Draft tab can then generate text at an average rate of 137 tokens per second. For a Karnataka High Court bail order, the top eight sections highlighted by the model contain all five of 147, 148, 323, 324 and 506 which were actually charged, plus three other, although potentially valid, incorrect sections. Each tab indicates the test score of the relevant model. This allows a user to gauge how reliable a model is.

!fig docs/img/demo_roles.png | The Analyse tab: rhetorical role of each sentence of a Supreme Court judgment | 5.8
!fig docs/img/demo_entities.png | Legal entities highlighted in the same judgment | 5.8
!fig docs/img/demo_sections.png | Likely IPC sections for a High Court bail order | 5.8
!fig docs/img/demo_surprise.png | The Look inside tab: tokens the base model did not expect are shaded | 5.8

## 4.13 Discussion and Limitations

Notably, a small, self-trained model is well suited for structured data extraction. It almost matches in performance a model which is based on far greater pre-training. Model knowledge probing and text generation both demonstrate that it has learnt about Indian judicial practice. Generation, however, remains imperfect. Although model-produced headnotes are fluent, they are not always factually correct. A user cannot discern which parts are accurate without reviewing the judgement. Moreover, careful assessment was crucial in drawing conclusions. Without baselines, the LSI outcome would have seemed to greatly outperform the best published result. Without decontamination, there would have been doubts over all scores. And, without basing model selection on development data, there is potential that our subsequent experiments may have artificially boosted test outcomes.

There are also clear project limitations. Firstly, the model can only analyse 2048 tokens at a time and many judgements are considerably longer than this. Secondly, RR training data is limited to competition law and income tax judgements and LSI data is restricted to criminal judgements. Thus, these models are less reliable for other types of judgement. Thirdly, the model is English only, despite many Indian courts also publishing material in other languages. Finally, all results are from one training execution per model configuration, with one seed. Therefore, differences of one point or less between configurations should not be over emphasised.
