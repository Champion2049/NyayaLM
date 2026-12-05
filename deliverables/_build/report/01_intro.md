# 1 | INTRODUCTION

## 1.1 Language Models and Indian Legal Text

A language model assigns probabilities to sequences of words. Modern language models are neural networks based on the Transformer [1], trained to predict the next token of a text from the tokens before it. Trained on enough text, a single model of this kind learns grammar, facts and the structure of documents, and it can then be adapted to many tasks [2], [3]. Recent open models such as LLaMA have settled on a common set of design choices, including pre-normalisation with RMSNorm, gated feed-forward layers and rotary position embeddings [4], [5], [6], [7].

Indian court judgments are a demanding kind of text for such models. A Supreme Court judgment in our corpus averages about 5,900 words. Facts, the arguments of both sides, references to earlier cases and statutes, the reasoning of the court and its final order are often written as one continuous block, with paragraph numbers as the only structure. Meaning is carried by section numbers ("Section 302 of the IPC"), party roles (appellant, respondent, accused), Latin phrases and case citations. Large openly licensed collections of these judgments are now available, including the Supreme Court judgments from 1950 onwards and nearly 18 million High Court judgments on the AWS Open Data Registry [40].

## 1.2 Motivation

Judgments are the main record of how Indian law is applied, and they matter to far more people than lawyers. Crores of cases are pending in Indian courts, and litigants and their families often depend on a lawyer to explain what an order says. Tools that break a judgment into its parts, such as which sentences state the facts and which state the ruling, who the parties and judges are, which statutes apply and what the gist of the decision is, would be a useful first step towards making judgments easier to read.

Most language models are trained on general web text, where legal prose is rare. Domain-adapted models do better on domain tasks [18], [19], and for Indian law, InLegalBERT re-trained an existing legal BERT model on 5.4 million Indian legal documents [21]. These models, however, all start from weights that were trained elsewhere on far more data and compute than a student project can access. It is not known how well a model that learns only from its own collected data can do on Indian legal tasks, or how much can be achieved on one consumer GPU. Building such a model from first principles also makes every step of the pipeline visible and testable, which is valuable in its own right.

The project was carried out under three self-imposed rules. No pretrained weights or pretrained tokenisers could be used. No external AI service could be used anywhere, including for labelling or evaluation. Every result had to be measured on public, human-labelled test sets and compared with a simple baseline.

## 1.3 Problem Statement

The problem addressed is whether a three-person team can build a useful language model for Indian court judgments from scratch, with a single 12 GB GPU and without borrowing anyone's weights, and how close such a model can come on standard Indian legal tasks to models built on much larger pretrained encoders.

## 1.4 Objectives

- Build a data pipeline that downloads Supreme Court and High Court judgments, extracts and cleans their text, removes duplicates and removes any document that overlaps the evaluation sets.
- Train a byte-level BPE tokeniser on the project's own corpus and design it so that legal text, and section numbers in particular, is encoded efficiently.
- Implement a decoder-only Transformer of about 110 million parameters and a training loop that can be paused and resumed exactly, and pretrain the model on about 2.4 billion tokens on one GPU.
- Extend the model's context from 1,024 to 2,048 tokens so that it can read more of each judgment.
- Fine-tune the model on four tasks from the IL-TUR benchmark (rhetorical roles, legal named entities, statute identification and headnote generation) and compare it with non-neural baselines and with published results.
- Package the models in an interactive application that analyses a judgment and shows how accurate each component is.

## 1.5 Contributions and Organisation of the Report

The main contributions are as follows. First, the complete pipeline, from PDF download to fine-tuned task models, was written by the team, and the model was trained without any pretrained weights. Second, the tokeniser groups digits so that section numbers are single tokens, which shortens legal text by about 6%. Third, the project shows that a 109.5 million parameter model trained for about 14 hours on one consumer GPU reaches 45.3 strict macro-F1 on Indian legal named entity recognition, within 3.3 points of the best published model. Fourth, the evaluation was kept strict: baselines were built before the neural models, every pretraining document overlapping the evaluation data was removed, and models were chosen on development data only. This strictness exposed a label leak in the statute identification task. Fifth, the trained models are delivered as a demo that reports its own measured accuracy.

Chapter 2 reviews related work on language models, tokenisation, legal language models and Indian legal NLP. Chapter 3 describes the data, the tokeniser, the model, the training procedures, the downstream tasks and the hardware and software used. Chapter 4 presents the system design and the results, with a discussion of their limitations. Chapter 5 concludes and outlines future work.
