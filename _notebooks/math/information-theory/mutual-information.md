---
title: Mutual Information
status: seed
updated: 2026-12-05
order: 3
tags: [information-theory]
---
> **Why it matters.** Mutual information measures how much knowing one variable tells you about another, in bits, and unlike correlation it catches any kind of dependence. It is the "information gain" that grows decision trees, and the quantity that contrastive objectives such as InfoNCE quietly maximise when they learn representations.

**Builds on:** [[Entropy]] · [[Cross-Entropy and KL Divergence]] · [[Bayes' Theorem]]<br>**Leads to:** [[Decision Trees and Ensembles]] · [[Contrastive Learning]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Definition: $$I(X; Y) = H(X) - H(X \mid Y)$$, the drop in uncertainty about $$X$$ after seeing $$Y$$; symmetric in $$X$$ and $$Y$$.
- As a [[KL Divergence]]: $$I(X; Y) = \mathrm{KL}\big(p(x, y) \,\Vert\, p(x)\, p(y)\big)$$, so it is $$\ge 0$$ and equals 0 exactly when $$X$$ and $$Y$$ are independent.
- Worked example idea: a 2×2 joint table (weather vs carrying an umbrella); compute $$H(X)$$, $$H(X \mid Y)$$ and their difference in bits.
- Information gain in [[Decision Trees]] is the mutual information between a feature split and the label.
- InfoNCE: with one positive and $$N - 1$$ negatives, $$I \ge \log N - \mathcal{L}_{\text{InfoNCE}}$$, which links [[Contrastive Learning]] to mutual information (and explains why more negatives help).
- Figure idea: the classic Venn diagram of $$H(X)$$, $$H(Y)$$, their overlap $$I(X; Y)$$ and the conditional entropies.

## Learn more
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, ch. 6 (Information theory), the section on mutual information.
- [Deep Learning: Foundations and Concepts (Bishop & Bishop)](https://www.bishopbook.com/): ch. 2 (Probabilities), the information theory section on conditional entropy and mutual information.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/): the post on contrastive representation learning, for InfoNCE and its mutual-information bound.
