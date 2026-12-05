---
title: Language Models
status: seed
updated: 2026-12-05
order: 1
tags: [generative-models, nlp]
aliases: [Language Model, Next-Token Prediction]
---
> **Why it matters.** A language model assigns a probability to every piece of text by predicting one token at a time. Trained with nothing but next-token cross-entropy on enough data, the same objective gives you autocomplete, translation, code generation and chat assistants.

**Builds on:** [[Cross-Entropy and KL Divergence]] · [[Softmax]] · [[Embeddings]] · [[Transformer]]<br>**Leads to:** [[Autoencoders and VAEs]] · [[Diffusion Models]] · [[Policy Gradients]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The chain rule of probability: $$p(x_1, \dots, x_T) = \prod_{t=1}^{T} p(x_t \mid x_{<t})$$, so modelling text reduces to predicting the next token given the prefix.
- Tokenization (characters, words, byte-pair encoding) and why the vocabulary size $$V$$ sets the size of the final [[Softmax]].
- Training objective: average next-token [[Cross-Entropy]] (= [[Maximum Likelihood Estimation|maximum likelihood]]); perplexity $$= \exp(\text{loss})$$ as "the effective number of choices per token".
- From n-gram counts to [[Recurrent Neural Networks|RNNs]] to decoder-only [[Transformer|Transformers]] with causal masking in [[Attention]].
- Sampling: greedy, temperature, top-k and nucleus (top-p); one worked example of temperature reshaping a 3-token distribution.
- Figure idea: the sentence "the cat sat" unrolled into three next-token prediction problems with shifted inputs/targets.

## Learn more
- [CS224n](https://web.stanford.edu/class/cs224n/): the lectures and notes on language models, RNNs and Transformers.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): building a tokenizer, a Transformer LM and its training loop yourself.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): "makemore" (bigram to MLP character models) and "Let's build GPT".
