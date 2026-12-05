# 2 | LITERATURE REVIEW

## 2.1 Transformers

The Transformer, which uses self-attention in place of recurrence, enables parallel analysis of all items in a string [1]. The GPT series has demonstrated that a decoder-only Transformer can be trained to solely predict subsequent tokens and so specialise effectively for diverse tasks [2]. Moreover, increasing model size continues to further enhance such models [3]. LLaMA incorporated several further model enhancements to produce a high quality open-source model. These included pre-normalisation with RMSNorm for each sub-layer [5], a SwiGLU gated feed forward layer [6] and rotary positional embeddings (RoPE) [7]. RoPE works by rotating query and key vectors according to a token’s position so that attention is determined by inter-token relative positioning. Parameter efficiency is also improved by sharing the input embedding and output layer weights, which also provides regularisation [8]. NyayaLM incorporates an LLaMA-like module of a similar scale to GPT-2 small.

As well as influencing a model’s modelling capability, its positional encoding method affects its behaviour beyond its training context-length. Chen et al. demonstrated that a RoPE model can be easily extended to a greater context-length by brief additional training [37]. We adopt the simpler version of this, by continuing to train our model at the extended context length on in-domain data.

## 2.2 Model, Data and Computational Resources

Kaplan et al. identified that language model loss decreases in a power law function of model parameter count, data volume and computational resource [9]. Hoffmann et al. updated this and concluded that for a given level of computational resource, models should be trained on around 20 tokens per parameter [10]. For an 110 million parameter model this equates to around 2.2 billion training tokens, close to the figure used here. Multiple studies have shown that even relatively small models can be highly effective if trained on high quality, focused data. TinyStories trained small models (of a few million parameters) on simple fictional narratives [11]. Phi-1 trained a 1.3 billion parameter coding model on highly curated data described as ‘textbook quality’ [12]. TinyLlama trained a 1.1 billion parameter model on three trillion tokens [13]. FineWeb-Edu is a large, educationally relevant section of the web. Models trained on it have been shown to yield enhanced results [14]. We utilise FineWeb-Edu as the general English part of our pre-training data.

## 2.3 Tokenisers

Byte-pair encoding incrementally combines the most commonly occurring symbol pairs to form a vocabulary [15]. The byte-level BPE method, as used in GPT-2, begins with the 256 byte values and so will never generate out-of-vocabulary tokens [2]. Typically, a tokenizer’s efficiency for a language or domain is assessed according to its fertility, or average tokens per word [16]. A tokenizer predominantly trained on general data tends to fragment domain specific terminology, thus inefficiently utilising contextual information and increasing modelling difficulty. Digit tokenisation also affects modelling. Singh and Strouse illustrated that different digit tokenisation methods impact modelling [17]. As legal data extensively includes numeric named entities such as section and case numbers, we opted to bundle digits.

## 2.4 Domain and Legal Language Models

Gururangan et al. proved that further pre-training a model on domain relevant data can boost its performance for tasks in that domain [18]. LEGAL-BERT adopted this and pre-trained BERT [39] on EU, UK and US legal data, comprising legislation and judgements [19]. BloombergGPT trained a 50 billion parameter model on financial and general data and illustrated that combining these data types maintains general modelling capability but can further enhance domain modelling [20]. For Indian law, Paul et al. created two Indian legal language models, InLegalBERT and InCaseLawBERT, by re-training two existing legal BERT models on around 5.4 million Indian legal documents [21]. These are currently the best performing models for several Indian legal tasks. However, they are all based on pre-trained general text model weights and so were pre-trained with greatly increased computational resources compared to those available to us. In addition, they are encoder models and so are incapable of generating text such as headnotes.

## 2.5 Indian Legal NLP Tasks and Benchmarks

In recent years, various Indian legal data sets have been developed. ILDC pioneered judgement prediction with explanatory information [22]. Rhetorical role recognition determines the function of each judgement sentence, for instance as fact, argument, precedent or judgement. Malik et al. labelled 13 roles for competition law and income tax judgements and obtained 69.0 macro-F1 using a multi-task BERT model [24]. Kalamkar et al. also constructed a related data set for automated judgement analysis [25]. They additionally published a named entity recognition data set containing legal named entities such as petitioner, respondent, judge, court, statute and precedent [26]. LeSICiN utilises a hybrid graph model to recognise relevant statutes for a judgement’s facts [27]. Shukla et al. analysed the efficacy of extractive and abstractive Indian Supreme Court judgement summarisation. They used the IN-Abs data set of judgements and official headnotes and found that long document models such as Legal-LED, which are based on Longformer [29], to be effective [28].

IL-TUR integrates multiple tasks within one benchmark. It specifies common train, validation and test data divisions and maintains a public ranking of model performance [23]. We investigate four of its tasks (summarised in Table 3.4): rhetorical roles (RR); legal named entity recognition (L-NER); legal statute recognition (LSI); and summarisation (SUMM). Best published results are: 69.01 macro-F1 for RR; 48.58 strict macro-F1 for L-NER (achieved by InLegalBERT with an added CRF layer [38]); 28.08 macro-F1 for LSI (LeSICiN); and 0.33 ROUGE-L for SUMM (Legal-LED).

## 2.6 Data Deduplication and Decontamination

Duplicate data negatively impacts language models. Lee et al. confirmed that eliminating near-duplicated documents decreases a model’s memorisation and enhances its performance [30]. MinHash, developed by Broder, allows for rapid estimation of document similarity through the use of compact data summaries. Hence, even in large data sets, near-duplicated documents can be efficiently identified without needing to compare all document pairs [31]. Similarly, if test data is present in pre-training data then evaluation scores will be inflated as the model has already seen this information. Dodge et al. identified benchmark data within the C4 web corpus [32]. As Indian judgements are publically available, the data in legal benchmarks is highly likely to be included in any judgement data crawl. Consequently, decontamination is required.

## 2.7 Areas for Further Research

Table 2.1 concisely summarises related work and areas still requiring investigation.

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

Four key areas for further research have been identified. Firstly, there is currently no from-scratch Indian legal language model. Published models all utilise remotely pre-trained model weights and so the standalone benefit of in-domain data has not been assessed. Secondly, although legal data is generally pre-trained on computer cluster systems, little is known regarding what can be achieved on a single consumer GPU. Thirdly, simple baselines, decontamination and investigations into label-leakage are infrequently provided alongside published results, and so these are difficult to effectively analyse. Fourthly, research models are seldom converted into user-friendly tools and do not typically indicate the accuracy of their outputs. NyayaLM was developed to tackle these issues.
