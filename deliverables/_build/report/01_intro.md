# 1 | INTRODUCTION

## 1.1 Language Models and Indian Legal Data

Language models generate probability distributions over strings. Modern models are neural networks based on the Transformer [1], and are trained to predict the next token in a string from previous tokens. Following sufficient training, such a model can acquire knowledge of grammatical rules, facts and document structure. It can then be specialised for a variety of purposes [2], [3]. Recently developed open-source models (such as LLaMA) have converged on similar model architecture characteristics, for example pre-normalisation via RMSNorm, gated feed forward layers and rotary positional embeddings [4], [5], [6], [7].

Indian judgements are complex text for language models to analyse. On average, those in our data set contain around 5900 words. Frequently, judgements contain no explicit structural division other than paragraph numbering. Information is conveyed via section numbers (for example, Section 302 of the IPC), roles (such as appellant, respondent and accused) and Latin and case references. Extensive, open source judgements data is now available, including all post-1950 Supreme Court judgements and almost 18 million High Court judgements on the AWS Open Data Registry [40].

## 1.2 Motivation

Judgements are central to the application of Indian law and are of interest to many more people than just lawyers. There are crores of backlogged Indian court cases and frequently individuals and their families rely on a lawyer to interpret a court order. Being able to automatically analyse judgements to recognise, for example, fact and judgement statements and to identify involved parties, judges and relevant statutes would be a good starting point for enhancing judgement accessibility.

However, most language models are trained on general web text and so legal data is under-represented. Specialising a model for a domain can enhance its performance for tasks in that domain [18], [19]. For Indian law, InLegalBERT was developed by further training an existing legal BERT model on around 5.4 million Indian legal documents [21]. Unfortunately, all such models are initially pre-trained on vastly greater quantities of data and with much greater computational resources than is accessible to students. At present, therefore, it is unknown what can be achieved by training a model solely on in-house data for Indian law, and to what extent this can be done on a single consumer GPU. Further, developing a model from first principles enables all stages of its creation to be clearly defined and analysed.

This project was subject to the following self-imposed constraints: no pre-trained tokenisers or model weights could be used. Nor could external AI services be accessed for any function including labelling and evaluation. All outcomes had to be evaluated using publicly available, manually labelled test data and then compared to a basic baseline.

## 1.3 Problem Definition

Can a 3-strong team successfully develop a language model for Indian judgements from-scratch, using just one 12GB GPU and without using other peoples’ model weights? And how near can such a model get to the performance of models which are based on much larger pre-trained encoders for standard Indian legal tasks?

## 1.4 Project Objectives

- Develop a data pipeline to download, extract and process Indian judgements. Remove duplicate and contaminating documents.
- Develop and optimise a byte-level BPE tokenizer for the project’s data, with particular attention to efficiently encoding legal data.
- Develop and implement a decoder-only Transformer model of around 110 million parameters. Its training process must also allow for precise resuming. Pre-train the model on around 2.4 billion tokens on one GPU.
- Expand the model’s context length to 2048 tokens so that it can analyse greater volumes of judgement text.
- Fine-tune the model for four IL-TUR sub-tasks (rhetorical roles, legal named entities, statute recognition and headnote generation). Compare its performance to both non-neural baselines and to published results.
- Embed the models in an interactive web application which analyses judgements and displays each model’s evaluation score.

## 1.5 Report Structure and Contributions

Key project contributions include: (i) the end-to-end pipeline was developed in-house and (ii) the tokenizer bundled digits to facilitate efficient encoding of legal data – thereby reducing legal text token count by around 6%. (iii) A 109.5 million parameter model was successfully trained for around 14 hours on one consumer GPU to achieve 45.3 strict macro-F1 for Indian legal named entity recognition, within 3.3 points of the best published result. (iv) Rigorous evaluation was performed. Baselines were first developed and then models were selected using only development data. This rigour highlighted a label-leakage issue for statute recognition. (v) Trained models are embedded in a web application which reports on its own evaluation scores.

Chapter 2 analyses relevant literature covering language models, tokenisers, legal language models and Indian legal NLP. Chapter 3 provides detail on data, tokenisation, modelling, training, downstream tasks and the hardware and software used. Chapter 4 details the system and presents results. Limitations are discussed. Chapter 5 concludes and describes further work.
