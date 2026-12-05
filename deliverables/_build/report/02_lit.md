# 2 | LITERATURE REVIEW

## 2.1 Transformer Language Models

Vaswani et al. introduced the Transformer, which replaces recurrence with self-attention and allows all positions of a sequence to be processed in parallel [1]. The GPT line of work showed that a decoder-only Transformer trained only to predict the next token learns a wide range of tasks [2], and that the same approach keeps improving with scale [3]. LLaMA combined several later refinements into a strong open model: RMSNorm applied before each sub-layer [5], the SwiGLU gated feed-forward layer [6] and rotary position embeddings (RoPE) [7]. RoPE encodes position by rotating query and key vectors, so that attention depends on the relative distance between tokens. Sharing the weights of the input embedding and the output layer reduces the parameter count and acts as a regulariser [8]. NyayaLM uses this LLaMA-style block at roughly the size of GPT-2 small.

Positional schemes also determine how a model behaves beyond the length it was trained on. Chen et al. showed that a RoPE model can be adapted to longer contexts with a short period of further training [37]. Our context extension follows the simpler variant of this idea: continued training at the longer length on in-domain text.

## 2.2 Model Size, Data and Compute

Kaplan et al. described how the loss of a language model falls as a power law in the number of parameters, the amount of data and the compute used [9]. Hoffmann et al. revised this and found that, for a fixed compute budget, a model should be trained on about 20 tokens per parameter [10]. For a model of 110 million parameters this suggests about 2.2 billion tokens, which is close to the 2.4 billion used here. Several studies have shown that small models can be capable when their data is clean and focused. TinyStories trained models of a few million parameters on simple synthetic stories [11], phi-1 trained a 1.3 billion parameter coding model on carefully filtered "textbook quality" data [12], and TinyLlama trained a 1.1 billion parameter model on three trillion tokens [13]. FineWeb-Edu is a large web corpus filtered for educational value, which improves the results of models trained on it [14]. We use FineWeb-Edu as the general-English half of our pretraining mixture.

## 2.3 Tokenisation

Byte-pair encoding (BPE) builds a vocabulary by repeatedly merging the most frequent pair of symbols [15]. Byte-level BPE, as used in GPT-2, starts from the 256 byte values and therefore never produces an unknown token [2]. The efficiency of a tokeniser for a language or domain is often measured by its fertility, the average number of tokens per word [16]. A tokeniser trained mostly on general text breaks domain terms into many pieces, which wastes context and makes the model's job harder. How digits are split also matters: Singh and Strouse showed that the way numbers are tokenised changes how well models handle them [17]. Legal text is full of numbers that act as names, such as section and case numbers, which motivated our grouped-digit design.

## 2.4 Domain-Specific and Legal Language Models

Gururangan et al. showed that continuing to pretrain a model on text from the target domain improves results on tasks from that domain [18]. LEGAL-BERT applied this idea to law, pretraining BERT [39] on EU, UK and US legislation and court cases [19]. BloombergGPT trained a 50 billion parameter model on a mixture of financial and general data and showed that such a mixture keeps general ability while improving domain tasks [20]. For Indian law, Paul et al. built InLegalBERT and InCaseLawBERT by re-training two existing legal BERT models on about 5.4 million Indian legal documents [21]. These models give the best published results on several Indian legal tasks. All of them start from weights pretrained on general text with far more compute than was available to us, and all of them are encoders, which cannot generate text such as headnotes.

## 2.5 Indian Legal NLP Tasks and Benchmarks

Several Indian legal datasets have appeared in recent years. ILDC introduced court judgment prediction with explanations [22]. Rhetorical role labelling assigns each sentence of a judgment a role such as fact, argument, precedent or ruling; Malik et al. annotated competition-law and income-tax judgments with 13 roles and reported 69.0 macro-F1 with a multi-task BERT model [24], and Kalamkar et al. built a related corpus for automatic structuring of judgments [25]. Kalamkar et al. also released a named entity recognition corpus with legal entity types such as petitioner, respondent, judge, court, statute and precedent [26]. LeSICiN identifies the statutes relevant to the facts of a case with a heterogeneous graph model [27]. Shukla et al. compared extractive and abstractive summarisation of Indian Supreme Court judgments using the IN-Abs dataset of judgments and their official headnotes, and found that long-document models such as Legal-LED, based on the Longformer [29], perform well [28].

IL-TUR brings these and other tasks together into a single benchmark with standard splits and a public leaderboard [23]. We use four of its tasks, which are summarised in Table 3.4: rhetorical roles (RR), legal named entity recognition (L-NER), legal statute identification (LSI) and summarisation (SUMM). The best published scores on these tasks are 69.01 macro-F1 for RR, 48.58 strict macro-F1 for L-NER (InLegalBERT with a CRF layer [38]), 28.08 macro-F1 for LSI (LeSICiN) and 0.33 ROUGE-L for SUMM (Legal-LED).

## 2.6 Data Deduplication and Contamination

Duplicated training data harms language models. Lee et al. showed that removing near-duplicate documents reduces memorisation and improves models trained on the result [30]. MinHash, introduced by Broder, estimates the overlap between documents from small sketches, so near-duplicates can be found in large collections without comparing every pair [31]. A related problem is contamination: when test documents appear in the pretraining data, test scores overstate a model's ability. Dodge et al. found benchmark data inside the C4 web corpus [32]. Because Indian court judgments are public, the documents in legal benchmarks are very likely to appear in any crawl of judgments, so a decontamination step is necessary.

## 2.7 Research Gaps

Table 2.1 summarises the work closest to this project and what each leaves open.

!table Studies closest to this project
!widths 2.0,2.5,2.0
| Study | What it does | Gap for this project |
| Vaswani et al. [1]; Radford et al. [2] | Transformer; decoder-only language modelling | General text; not legal |
| Touvron et al. [4]; Hoffmann et al. [10] | Modern block design; compute-optimal data size | Very large compute budgets |
| Eldan and Li [11]; Gunasekar et al. [12] | Small models on clean, focused data | Not legal; not Indian |
| Chalkidis et al. [19] | LEGAL-BERT for EU, UK and US law | Not Indian law; encoder only |
| Paul et al. [21] | InLegalBERT for Indian law | Starts from pretrained BERT; no generation |
| Malik et al. [24]; Kalamkar et al. [26] | Rhetorical role and NER corpora | Task models only |
| Paul et al. [27] | LeSICiN statute identification | Task-specific graph model |
| Shukla et al. [28] | Summarisation of Indian judgments | Large pretrained models |
| Joshi et al. [23] | IL-TUR benchmark and leaderboard | Evaluation only |

From this review, four gaps stand out. First, there is no Indian legal language model trained from scratch; every published model starts from weights trained elsewhere, so the value of in-domain data alone has not been measured. Second, legal pretraining is usually carried out on clusters, and there is little evidence about what one consumer GPU can achieve. Third, published scores rarely come with simple baselines, decontamination or checks for label leakage, which makes them hard to interpret. Fourth, research models are rarely turned into tools that a reader can use and that state how accurate each output is. NyayaLM is designed to address these four gaps.
