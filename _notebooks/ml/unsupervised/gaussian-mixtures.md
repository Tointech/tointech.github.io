---
title: Gaussian Mixture Models and EM
status: seed
updated: 2026-12-05
order: 3
tags: [unsupervised, clustering, probabilistic]
aliases: [GMM, EM]
---
> **Why it matters.** A Gaussian mixture is a soft, probabilistic k-means: each point belongs to each cluster with some probability, and clusters can be elongated. Fitting it introduces the EM algorithm, the template for learning any model with hidden variables, and the idea behind the evidence lower bound used in VAEs and diffusion models.

**Builds on:** [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Bayes' Theorem]] · [[k-Means Clustering]]<br>**Leads to:** [[Autoencoders and VAEs]] · [[Diffusion Models]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Model: $$p(x) = \sum_{k} \pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k)$$ with a hidden cluster label $$z$$.
- E-step: responsibilities $$r_{ik} = P(z_i = k \mid x_i)$$ by [[Bayes' Theorem]]. M-step: weighted means, covariances and mixing weights.
- Why EM works: it maximizes a lower bound on the log-likelihood (Jensen), so the likelihood never decreases; link to [[Cross-Entropy and KL Divergence|KL divergence]].
- Figure: 1D data histogram with two fitted Gaussian bumps and their weighted sum.
- k-means as the limit of EM with equal spherical covariances shrinking to zero.
- Worked example: one E-step for a single point and two 1D components.

## Learn more
- [CS229 main lecture notes](https://cs229.stanford.edu/): the chapters on EM algorithms (mixtures of Gaussians, the general EM and the ELBO).
- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 11 "Density Estimation with Gaussian Mixture Models".
- [CS228 notes](https://ermongroup.github.io/cs228-notes/): the learning-with-latent-variables notes on EM.
