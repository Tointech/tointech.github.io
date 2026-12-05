---
title: Train, Validation and Test Sets
status: seed
updated: 2026-12-05
order: 5
tags: [foundations, evaluation]
aliases: [Cross-Validation]
---
> **Why it matters.** Training error is optimistic, so we need held-out data to estimate how a model will do on new inputs, and a second held-out set to choose hyperparameters without fooling ourselves.

**Builds on:** [[Overfitting and Generalization]] · [[Regularization]]<br>**Leads to:** [[Evaluation Metrics]] · [[k-Nearest Neighbors]] · [[Decision Trees and Ensembles]] · [[Stochastic Gradient Descent]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Three roles: train (fit $$\theta$$), validation (choose hyperparameters such as $$\lambda$$, depth, $$k$$), test (one final, untouched estimate).
- k-fold cross-validation: the average of $$k$$ validation scores; figure of 5 folds as a grid of coloured blocks.
- Typical splits (80/10/10) and when to use cross-validation instead (small data).
- Leakage: preprocessing statistics, duplicate items, time order (split time series by time), groups (split by patient or user).
- Worked example: picking the polynomial degree from the U-curve in [[Overfitting and Generalization]].

## Learn more
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 5 "Resampling Methods" (validation set, LOOCV, k-fold).
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 5, section 5.3 "Hyperparameters and Validation Sets".
- [CS229 machine learning tips and tricks cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-machine-learning-tips-and-tricks): model selection and cross-validation.
