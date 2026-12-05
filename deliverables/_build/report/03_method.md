<!-- batch 2 -->
# 3 | PROPOSED METHODOLOGY

## 3.1 Overview

This methodology is carried out in six stages (Figure 3.1). Each is subject to a gate, and must be passed for the next stage to begin. The gates prevent common issues in language model development, including poor quality data, a non-round-trippable tokeniser, an untrainable model, an illbehaving training process and test data contamination. All stages were coded in Python using PyTorch [41]. Results are produced by scripts that can be accessed in the project repository.

!fig deliverables/figures/fig_pipeline.png | The six stages of NyayaLM, from raw judgments to the demo

## 3.2 Data

Three data types were used. The AWS Open Data Registry has datasets of Supreme Court of India and Indian High Courts' judgements. These are PDFs dating from 1950 and are freely available for download without an AWS account. Both datasets are available under the CC-BY-4.0 licence [40]. Whereas the Supreme Court dataset is relatively small, the High Court data comprises around 17.8 million judgements from 25 High Courts. As the High Court dataset greatly exceeds our required data volume, judgements were randomly selected from different courts and years. Around 100 million words of data were thus obtained. General English data was sourced from the FineWeb-Edu filtered web corpus (also available under the ODC-By licence [14]). Shards of this 10-billion token dataset were downloaded to obtain approximately 1 billion words.

Downstream tasks are drawn from the IL-TUR benchmark [23], which is also available under the CC-BY-NC-SA-4.0 licence. Additionally, the IN-Abs summarisation dataset [28] was used. Test data was downloaded at the start of the project as this is required for the subsequent decontamination stage.

## 3.3 Extraction, Cleaning and Deduplication

PDFs were extracted to text using PyMuPDF. PDFs comprising only images (often as a result of being scanned) were ignored. The extraction process corrects joined characters, and then removes page numbers, headers and footers (which are often duplicated across many pages). Hyphenation was then un-done and paragraphs were formed from the PDF's hard-wrapping. Documents were excluded if they contained less than 300 words or were predominantly not in the Latin script. An additional filter was also applied, which excluded legal documents where more than 2.5% of words had incorrect characters commonly associated with poor OCR results. Again, older judgements are predominantly affected by this issue. Consequently, 1,647 Supreme Court and 10,083 High Court documents were discarded.

Documents were then deduped. Perfect duplicates were identified by SHA-1 hashing of normalised text. Approximate duplicates were identified via a combination of MinHash (with 128 permutations and 5-word shingles) and locality sensitive hashing (with a similarity threshold of 0.8) [31]. Often multiple case numbers are used in High Courts for the same order, meaning approximate duplicates were common. Consequently, 1,463 High Court and 4,660 Supreme Court perfect duplicates, together with 1,801 High Court approximate duplicates were discarded. As FineWeb-Edu is already deduped by its authors, only 5,086 perfect duplicates were found in our data.

## 3.4 Decontamination

All legal pre-training data was compared with all evaluation data (the validation and test data of the four IL-TUR tasks, and the IN-Abs and IN-Ext test judgements and summaries) totalling 23,675 documents. Both data types were broken down into 13-word shingles. Common legal shingles, for example those in header lines, were disregarded (there were 78,208 of these). If more than 5% of a pre-training document's shingles were present in the evaluation data then that document was discarded. In total, 1,163 Supreme Court and 521 High Court documents were thus removed. As evaluation data consists of judgements, web data did not require decontamination.

An additional 1,000 Supreme Court and 1,000 High Court documents were reserved as legal validation data. Furthermore, 2,000 FineWeb-Edu documents were reserved as web validation data. This division occurred prior to tokenisation and so none of the validation data was ever seen by the tokeniser or model. Figure 3.2 and Table 3.1 summarise the impact of each of these stages.

!fig deliverables/figures/fig_data_funnel.png | Documents removed at each step of the legal data pipeline

!table The final pretraining corpus
!widths 2.2,1.5,1.6,1.8
| Source | Training documents | Training words | Training tokens |
| Supreme Court | 35,026 | 207.0 M | 273.2 M |
| High Courts | 101,739 | 101.8 M | 157.1 M |
| FineWeb-Edu | 1,185,550 | 914.7 M | 1,254.4 M |
| Validation (legal / web) | 2,000 / 2,000 | 7.0 M / 1.6 M | 9.5 M / 2.2 M |

## 3.5 Tokeniser

We trained a 32,000 vocabulary, byte-level BPE tokeniser. We used the BPE trainer in the Hugging Face tokenizers library to do this. No pre-existing vocabulary was used. Training data was a 2GB subset of the training data, comprising 700MB of Supreme Court, 300MB of High Court and 1GB of FineWeb-Edu. Text was normalised using NFKC.

Two tokenisers were trained. The first tokenised individual digits. The second, based on how GPT-2 does, grouped digits (up to 3 in length) and the preceding space into one token, so that for example, "302" could become a single token. Table 3.2 compares the fertility of these two tokenisers on 500 legal and 500 web validation documents. Using the grouped tokeniser reduced the number of tokens in legal data by around 6% (from 1.466 to 1.375 per word). This was therefore selected. "Section 302 of the IPC" is tokenised into 5 tokens using the grouped method, compared to 8 using the individual digit one. Both tokenisers successfully re-created all 1,000 test documents.

!table Tokeniser fertility (tokens per word) on held-out documents
!widths 2.6,1.6,1.6
| Variant | Legal text | Web text |
| Single digits | 1.466 | 1.460 |
| Grouped digits (chosen) | 1.375 | 1.406 |

Ten special tokens were defined (id's 0 to 9). These included <|endoftext|>, which is used to both delimit and initiate inputs, <|pad|>, <|sep|> and four task specific tokens (<|task_rr|>, <|task_ner|>, <|task_lsi|> and <|task_summ|>). Plus, <|summary|> and two reserved tokens were also defined. Following each training document, a <|endoftext|> was added. Source data was stored in 16-bit integer arrays.

## 3.6 Model

NyayaLM is a Transformer decoder-only model (Figure 3.3) which was coded from scratch in PyTorch. Embedded tokens are 768 dimensional. These are then processed by 12 identical model blocks. Each block RMSNormalises [5] and performs causal multi-head self-attention (with 12, 64-dimensional heads), adding this to the original data. RMSNormalisation is again applied and a SwiGLU feed-forward layer [6] with a hidden dimension of 2,048 is then added to this. Again, this is summed with the original data. Rotary Positional Embeddings [7], with a base value of 10,000, are applied to the query and key vectors in each attention layer. Finally, a further RMSNormalisation is performed. The output layer, which shares weights with the input embedding [8], produces a probability distribution across the 32,000 tokens. No biases are included in model layers. The model comprises 109.5 million parameters. PyTorch's fused scaled dot product attention function was used for attention.

!fig deliverables/figures/fig_model.png | The NyayaLM decoder | 3.2

As with other language models, the training loss is the average negative conditional log-likelihood of each token given preceding tokens:

!eq L = −(1/T) Σₜ log p(xₜ | x₁, …, xₜ₋₁),   t = 1, …, T | 3.1

Loss values are expressed in nats per token. Perplexity is given by exp(L). As different tokenisers exist, losses were also converted to bits per byte of text. This is independent of the tokeniser.

## 3.7 Pre-training

Pre-training hyper-parameters are detailed in Table 3.3. Each training iteration processes 524,288 tokens. This comprises 64 micro-batches of 8 sequences of 1,024 tokens. The model was trained for 4,578 iterations (equating to 2.4 billion tokens). FineWeb-Edu, Supreme Court and High Court data were all sampled, weighted at 52.2%, 30.4% and 17.4% respectively. Consequently, web data was seen approximately once and legal data around 2.67 times. Within each training iteration, windows were randomly sampled. The random number generator was initialised with the iteration number so that if training was resumed, it would process identical data to an un-interrupted training session.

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

Prior to full training, a series of unit tests was performed to confirm the correctness of the model, causal masking and loss and generation functions on a CPU. An over-fit test was also undertaken. Here, the complete model was trained on one batch of 8, 256 token sequences for 300 iterations. The loss reduced rapidly from 10.46 to 0.0007 in 22 seconds, proving that the model and optimiser can successfully train. A dry run then trained a lower parameter (42.1 million; 8 layers, 512 width) version of the model on 300 million tokens. This took 52 minutes. Training was forcibly terminated mid-way through this dry run and then resumed to verify that training could be seamlessly continued from the point at which it had been interrupted. The data, optimiser and random number generator states were all identical in the resumed and original training sessions.

Checkpoints were saved periodically (every 250 iterations) in a temporary file which was then renamed. This ensured that even if there was a system failure, a checkpoint would not be corrupted. The final three checkpoints were retained. Furthermore, training could be halted at any point by generating a STOP file. The trainer would then save a checkpoint and terminate. This was important as the GPU was part of a personal computer which was also used for other purposes.

## 3.8 Context Extension

As many judgements are longer than 1,024 tokens, additional context can be beneficial for the headnote and statute tasks. Post-pre-training, the model was trained for a further 381 iterations. Context length was extended to 2,048 tokens and only legal data (63.5% Supreme Court and 36.5% High Court) was used. As with pre-training, each training iteration processed 524,288 tokens (consisting of 64 accumulation steps of 4 micro-batches of 2,048 token sequences). Approximately 200 million tokens were therefore processed. The learning rate was maintained at the pre-training final value of 6×10⁻⁵. This occurred after 20 warm-up iterations. As RoPE does not require additional parameters for increased positions, the model was simply trained on extended windows [37].

For Gate 5, on 2,048 token legal windows, the loss for the second half (tokens 1,024-2,047) should not exceed that for the first half (tokens 0-1,023). Should a model fail to utilise extra context, it would perform less well in the second half.

## 3.9 Downstream Tasks and Baselines

Four IL-TUR tasks were investigated. Their data volumes are detailed in Table 3.4.

!table The IL-TUR tasks used in this project
!widths 1.6,2.6,2.3,1.5
| Task | Input and output | Data | Metric |
| RR | Label each sentence with one of 13 roles | 80 / 10 / 10 judgments; 16,845 training sentences | macro-F1 |
| L-NER | Find spans of 12 entity types | 105 judgments, 12,588 spans, 3-fold CV | strict macro-F1 |
| LSI | Predict the IPC sections (of 100) for case facts | 42,750 / 10,181 / 13,019 cases | macro-F1 |
| SUMM | Write the headnote of a judgment | 7,030 training, 100 test (IN-Abs) | ROUGE-L |

Prior to neural model training, non-neural baselines were developed for each task so that the contribution of NyayaLM could be assessed. For RR, each sentence and its preceding and following sentences are combined and converted into TF-IDF features. Relative document position is also included. This is then input to a class balanced logistic regression classifier. L-NER manually defines word features (including form, capitalisation and shape) and neighbouring words. BIO tagging is applied by a linear classifier, which is trained using stochastic gradient descent. In LSI, section logistic regressions are fit to TF-IDF fact features. The classification decision threshold is then optimised using the development data. SUMM utilised two extractive baselines. Within a 550 word limit, these comprised lead-k (which selects initial sentences) and TextRank [33], which orders sentences according to a graph of inter-sentence similarity.

## 3.10 Fine-Tuning

For each task, the context-extended model was loaded. A task specific token was inserted at the beginning of an input. Finally, a small output layer was appended. Figure 3.4 shows the input formats.

!fig deliverables/figures/fig_task_inputs.png | Input formats for the four tasks

For RR, the current sentence (maximum 192 tokens) and the prior and following sentences (each 64 tokens) were input. These were separated by <|sep|>. The hidden state of the final token was then classified into one of 13 roles. Loss was weighted by the square root of the inverse class frequency as some classes are exceedingly rare (just three training sentences are tagged as overruled precedent). For L-NER, judgements were divided into approximately 250 token sections at sentence boundaries. As a causal model is unable to process tokens to the right of a given token, each section was input twice with <|sep|> between them. Tokens in the second section can then attend to the entirety of the first. These were BIO tagged. For LSI, the final 2,047 fact tokens were analysed. Hidden states were averaged and then sent to 100 sigmoid output units. Positive examples were weighted by the square root of the ratio of negative to positive examples, but this was restricted to a maximum value of 30. Again, the decision threshold was optimised using the development data. For SUMM, no additional output layer was added. The initial 900 and final 400 tokens of a judgement were input along with <|summary|>. The model was trained to generate a headnote (maximum 700 tokens). Only headnote loss was calculated. Headnotes were generated using beam search (with 4 beams). Trigram re-use was additionally prohibited. Finally, headnotes were required to be at least 100 tokens in length.

All tasks were fine-tuned using AdamW. The pre-trained layers were trained at a learning rate of 5×10⁻⁵ and the appended output layer at 10x this. Learning rate was warmed up linearly for 5% of training and then linearly decayed. Dropout (0.1) and gradient clipping (1.0) were also applied. Model performance on the development data (and for L-NER, on 5 held-out training documents per fold) was analysed after each epoch. Training was terminated when performance had not improved for a defined number of epochs. Weights from the best performing epoch were retained. If multiple training configurations were investigated, the one with the best development performance was selected. Test performance was never used for this purpose.

## 3.11 Evaluation

Macro-F1 scores were used to evaluate RR and LSI. This is the average F1 scores for each class and so less common classes are given equivalent weighting to more prevalent ones. For L-NER, strict macro-F1 was applied. Only entities with precisely the same type and start/end points as gold standard spans (after whitespace and punctuation trimming) are counted. ROUGE-1, 2 and L F-measures with stemming [34] were used to assess summaries. An additional 30 question knowledge probe evaluated the pre-trained model. These comprise sentences relating to Indian criminal law, which terminate mid-section number (for example, "Theft is punishable under Section"), and the model must assign a greater probability to the correct answer than to three incorrect ones.

## 3.12 Demonstration

This is a 5-tab Gradio web interface. The 'Analyse a judgment' tab enables users to paste or upload a PDF. Sentences are then extracted and the four task models are applied. Sentence role colour coding, entity highlighting and probable IPC section identification are provided. A headnote is also generated. Details of a model's test performance, baseline and best previously achieved score are given on each tab. The 'Draft' tab allows the base model to extend a judgement from a template. The 'Ask' tab analyses proposed responses to gap-filling questions. The 'Look inside' tab displays next token probabilities and a heat-map of each token's surprise value. Finally, the 'About' tab explains the model and its limitations. All pages include a disclaimer that the provided text may not be accurate and that it should not be taken as legal advice.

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
