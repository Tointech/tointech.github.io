---
title: MAP Estimation
status: seed
updated: 2026-12-05
order: 6
tags: [probability, statistics]
aliases: [MAP]
---
> **Why it matters.** MAP estimation is maximum likelihood plus a prior belief about the parameters — and that prior is exactly what regularization is. It explains why weight decay works and why it fixes MLE's overconfidence on small data.

**Builds on:** [[Bayes' Theorem]] · [[Maximum Likelihood Estimation]] · [[Gaussian Distribution]]<br>**Leads to:** [[Regularization]] · [[Linear Regression]] · [[Logistic Regression]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Definition: $$\hat\theta_{\text{MAP}} = \arg\max_\theta \, p(\mathcal{D} \mid \theta)\, p(\theta)$$; the evidence $$p(\mathcal{D})$$ drops out.
- In log form: NLL $$-\log p(\theta)$$; a Gaussian prior gives an L2 penalty $$\lambda \lVert \theta \rVert^2$$, a Laplace prior gives L1.
- Coin example: 3 heads in 3 flips; MLE says $$\hat p = 1$$, a Beta(2, 2) prior gives $$\hat p = 4/5$$ (add-one smoothing).
- As data grows, the likelihood dominates and MAP → MLE.
- Limits: MAP is still a point estimate (no uncertainty); contrast with the full posterior.
- Figure idea: prior, likelihood and posterior curves for the coin, with MLE and MAP marked.

## Learn more
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the part on maximum a posteriori estimation.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 8, section 8.3 (parameter estimation: MLE and MAP).
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 5, section 5.6 (Bayesian Statistics), including MAP estimation.
