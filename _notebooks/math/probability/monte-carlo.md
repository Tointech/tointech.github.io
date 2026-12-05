---
title: Sampling and Monte Carlo
status: seed
updated: 2026-12-05
order: 7
tags: [probability, sampling]
aliases: [Monte Carlo]
---
> **Why it matters.** Most expectations in ML (an expected loss, an expected reward, a marginal likelihood) cannot be computed exactly, but they can be *estimated* by drawing samples and averaging. Monte Carlo is the idea behind mini-batch gradients, the VAE's reparameterised loss, REINFORCE, and every time a language model samples its next token.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[Gaussian Distribution]] · [[Maximum Likelihood and MAP Estimation]]<br>**Leads to:** [[Stochastic Gradient Descent]] · [[Autoencoders and VAEs]] · [[Policy Gradients]] · [[Decoding and Sampling]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The estimator $$\mathbb{E}[f(X)] \approx \frac{1}{n} \sum_{i=1}^{n} f(x_i)$$ with $$x_i \sim p$$: unbiased, and its standard error is $$\sigma / \sqrt{n}$$, so 100× more samples buy only 10× more accuracy.
- How to draw samples: inverse-CDF sampling, sampling a categorical distribution (the next token), and $$x = \mu + \sigma \varepsilon$$ for a [[Gaussian]].
- Importance sampling: sample from an easier $$q$$ and reweight by $$p(x)/q(x)$$; why its variance explodes when $$q$$ misses regions where $$p f$$ is large.
- A glimpse of MCMC (Metropolis–Hastings) for distributions known only up to a constant.
- Worked example idea: estimate $$\pi$$ by throwing $$n = 1000$$ random points in a square and counting those inside the quarter circle; the standard error is about $$0.05$$.
- Figure idea: the running estimate of $$\pi$$ against $$n$$ on a log axis, with a shrinking $$\pm 2\sigma/\sqrt{n}$$ band.

## Learn more
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 17 (Monte Carlo Methods), sampling, importance sampling and Markov chain Monte Carlo.
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the parts on sampling and simulation, and the central limit theorem behind the $$1/\sqrt{n}$$ error.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): the Monte Carlo inference chapters of book 2.
