---
title: Regularization
status: seed
updated: 2026-12-05
order: 4
tags: [foundations]
---
> **Why it matters.** Regularization is any change that makes a model generalize better without simply getting more data, most often a penalty that keeps the weights small. It is the main lever against overfitting, from ridge regression to weight decay in LLM training.

**Builds on:** [[Overfitting and Generalization]] · [[Loss Functions]] · [[Dot Product and Norms]] · [[MAP Estimation]]<br>**Leads to:** [[Linear Regression]] · [[Neural Networks]] · [[Momentum and Adam]] · [[Initialization and Normalization]] · [[Dropout]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Penalised objective $$\hat{R}(\theta) + \lambda \Omega(\theta)$$; L2 (ridge, weight decay) $$\Omega = \lVert \theta \rVert_2^2$$ vs L1 (lasso) $$\Omega = \lVert \theta \rVert_1$$.
- Bayesian view: L2 = Gaussian prior, L1 = Laplace prior, via [[MAP Estimation]].
- Why L1 gives sparse weights: figure of the L1 diamond vs L2 circle touching the loss contours.
- Ridge closed form $$(X^\top X + \lambda I)^{-1} X^\top y$$ and a tiny numeric example of shrinkage as $$\lambda$$ grows.
- Implicit regularizers in deep learning: early stopping, dropout, data augmentation, weight decay in AdamW.
- Choosing $$\lambda$$ with a validation set.

## Learn more
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 6 "Linear Model Selection and Regularization" (ridge and lasso).
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 7 "Regularization for Deep Learning".
- [CS229 main lecture notes](https://cs229.stanford.edu/): the chapter on regularization and model selection.
