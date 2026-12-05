# 5 | CONCLUSION

## 5.1 Conclusion

This project built NyayaLM, a 109.5 million parameter language model for Indian court judgments, from scratch. The team wrote the full pipeline: downloading, cleaning, deduplicating and decontaminating about 139,000 judgments together with 1.2 million web documents; training a 32,000-token byte-level BPE tokeniser whose grouped digits make legal text about 6% shorter; implementing a LLaMA-style decoder and a resumable training loop; pretraining the model on 2.4 billion tokens in about 13 hours on one consumer GPU; and extending its context to 2,048 tokens in 81 minutes. The pretrained model reaches a validation loss of 2.32 nats per token on held-out judgments and answers 90% of a set of legal fill-in-the-blank questions correctly, and after extension it uses the longer context.

Fine-tuned on four IL-TUR tasks, NyayaLM reaches 45.3 strict macro-F1 on legal named entity recognition, 19 points above a non-neural baseline and within 3.3 points of a model built on InLegalBERT, and 43.2 macro-F1 on rhetorical roles. It does not beat the baselines on statute identification, where we found that section numbers leak into the facts, or on headnote generation as measured by ROUGE. Its headnotes are fluent but can contain factual errors. All models are available in an interactive demo that reports its own accuracy.

The project answers its problem statement. A small team can build a useful legal language model without any pretrained weights on a single 12 GB GPU, and the model is strongest where the task is to find and label structure in a judgment. Generated text from a model of this size must still be checked by a person.

## 5.2 Future Scope

Several directions would build directly on this work.

- Better task models. Rhetorical roles depend on where a sentence sits in the whole judgment, so a model that reads sentence representations across the document, rather than a window of two neighbours, should help. For entities, a CRF output layer [38] would enforce consistent tags.
- Faithful headnotes. The planned human rating of 20 headnotes should be completed and extended. Decoding that prefers copying facts from the judgment, and automatic checks of names, dates and sections against the source, would make the drafts safer to use.
- More data and longer context. Only a sample of the High Court collection was used, and the losses were still falling at the end of training. More legal data, a longer run and a longer context would all be expected to help.
- Indian languages. Many judgments and many litigants use Hindi and other Indian languages. A multilingual tokeniser and corpus would extend the model to the readers who need it most.
- Asking questions about a judgment. Instruction tuning could let users ask fixed, checkable questions, such as who the parties are or which sections apply, with each answer produced and verified by a task model rather than generated freely.
- Statute identification. Combining the neural model with the keyword baseline, and removing leaked section numbers from the facts, would give both a better system and a fairer test.
