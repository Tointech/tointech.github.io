---
title: Evaluation Metrics
status: seed
updated: 2026-12-05
order: 9
tags: [foundations, evaluation]
aliases: [Precision and Recall, ROC, AUC]
---
> **Why it matters.** The loss you train on is rarely the number you care about. A cancer screen that is 99% accurate can still miss every patient when only 1% are sick; precision, recall and the ROC curve say what a model actually gets right, and picking the wrong metric is one of the most common ways to fool yourself.

**Builds on:** [[Train, Validation and Test Sets]] · [[Overfitting and Generalization]] · [[Loss Functions]] · [[Bayes' Theorem]]<br>**Leads to:** [[Logistic Regression]] · [[Decision Trees and Ensembles]] · [[Language Models]] · [[Multiple Instance Learning]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Accuracy and why it fails under class imbalance; the confusion matrix (TP, FP, FN, TN).
- Precision $$= \mathrm{TP}/(\mathrm{TP} + \mathrm{FP})$$, recall $$= \mathrm{TP}/(\mathrm{TP} + \mathrm{FN})$$, their harmonic mean F1, and the threshold that trades one for the other.
- ROC curve (true-positive rate vs false-positive rate as the threshold moves) and AUC = the probability that a random positive scores above a random negative; the precision–recall curve when positives are rare.
- Worked example idea: 1000 patients, 10 sick; a model flags 30, catching 8: precision 0.27, recall 0.8, accuracy 0.976 (and "always healthy" scores 0.99).
- Beyond classification: MSE/MAE for regression, calibration of predicted probabilities, and perplexity for [[Language Models]].
- Figure idea: an ROC curve for a few thresholds, with the diagonal (random guessing, AUC 0.5) for comparison.

## Learn more
- [CS229 cheatsheets (Amidi)](https://stanford.edu/~shervine/teaching/cs-229/): the "Machine learning tips and tricks" sheet (confusion matrix, ROC, AUC, metrics).
- [An Introduction to Statistical Learning](https://www.statlearning.com/): ch. 4 (Classification), the discussion of error types, thresholds and the ROC curve.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, the decision theory chapter (ROC and precision–recall curves).
