---
title: Regularization
status: seed
updated: 2026-12-05
order: 4
tags: [foundations, regularization]
aliases: [Dropout]
---
> **Why it matters.** Regularization is any change that makes a model generalize better without simply getting more data, most often a penalty that keeps the weights small. It is the main lever against overfitting, from ridge regression to weight decay in LLM training, and dropout is its best-known form in neural networks.

**Builds on:** [[Overfitting and Generalization]] · [[Loss Functions]] · [[Dot Product and Norms]] · [[MAP Estimation]] · [[Expectation and Variance]]<br>**Leads to:** [[Linear Regression]] · [[Neural Networks]] · [[Momentum and Adam]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Penalised objective $$\hat{R}(\theta) + \lambda \Omega(\theta)$$; L2 (ridge, weight decay) $$\Omega = \lVert \theta \rVert_2^2$$ vs L1 (lasso) $$\Omega = \lVert \theta \rVert_1$$.
- Bayesian view: L2 = Gaussian prior, L1 = Laplace prior, via [[MAP Estimation]].
- Why L1 gives sparse weights: figure of the L1 diamond vs L2 circle touching the loss contours.
- Ridge closed form $$(X^\top X + \lambda I)^{-1} X^\top y$$ and a tiny numeric example of shrinkage as $$\lambda$$ grows.
- Implicit regularizers in deep learning: early stopping, data augmentation, weight decay in AdamW, and dropout (below).
- Choosing $$\lambda$$ with a validation set.

**Dropout** (a section of this note):
- The rule: during training multiply each activation by an independent mask $$m_i \sim \mathrm{Bernoulli}(1 - p)$$; at test time use every unit.
- Inverted dropout: scale the kept units by $$1/(1 - p)$$ during training so the [[Expectation]] of each activation is unchanged and inference needs no correction.
- Why it regularizes: an implicit average over $$2^n$$ thinned subnetworks, and noise that prevents co-adaptation; for linear models it acts like an L2 penalty.
- Worked example idea: activations $$(2, 4, 6, 8)$$, $$p = 0.5$$, mask $$(1, 0, 1, 0)$$ gives $$(4, 0, 12, 0)$$; averaged over all masks each entry keeps its original value.
- In practice: dropout on attention weights and MLP outputs in the [[Transformer]]; large pretraining runs often set $$p = 0$$ because one pass over huge data barely overfits.
- Figure idea: the same MLP drawn twice with different units crossed out.

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"degree":9,"test":true,"ridge":true,"lambda":0}'></div>
<figcaption>Try it: a degree-9 polynomial through ten noisy points of sin(2πx) passes through every one of them and misses the held-out points badly. Raise the ridge penalty λ: at λ ≈ 0.0001 the wiggles vanish and the held-out error drops about eightfold; keep raising it and the curve flattens toward a constant (underfitting). The best λ is the one with the lowest held-out error, which is exactly what a validation set is for.</figcaption>
</figure>

## Learn more
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 6 "Linear Model Selection and Regularization" (ridge and lasso).
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 7 "Regularization for Deep Learning" (section 7.12 on dropout and the ensemble view).
- [CS229 main lecture notes](https://cs229.stanford.edu/): the chapter on regularization and model selection.
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 2", the regularization section on (inverted) dropout.
- [Dive into Deep Learning](https://d2l.ai/): the Multilayer Perceptrons chapter, section on dropout, with code.
