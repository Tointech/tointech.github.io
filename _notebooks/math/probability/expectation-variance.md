---
title: Expectation and Variance
status: leaf
updated: 2026-12-05
order: 2
tags: [probability]
aliases: [Expectation, Variance]
---
> **Why it matters.** A training loss is an expectation (the average loss over the data distribution), and a mini-batch gradient is a noisy estimate of one. Variance tells you how noisy: it explains why bigger batches give smoother training, why we normalize activations, and the bias–variance tradeoff in generalization.

**Builds on:** [[Random Variables and Distributions]] · [[Dot Product and Norms]]<br>**Leads to:** [[Gaussian Distribution]] · [[Sampling and Monte Carlo]] · [[Entropy]] · [[Stochastic Gradient Descent]] · [[Overfitting and Generalization]]
{: .nb-path}

## Intuition
- The **expectation** (mean) is the balance point of the distribution: if the PMF were weights on a ruler, it is where the ruler balances. It is also the long-run average of many independent draws.
- The **variance** measures spread: the average squared distance from the mean. Its square root, the **standard deviation** $$\sigma$$, is in the same units as the data — "a typical distance from the mean".

Two distributions can have the same mean and very different spreads (Figure 1).

## The idea
For a discrete random variable, the expectation is a probability-weighted average (a [[Dot Product]] of values and probabilities); for a continuous one it is an integral:

$$
\mathbb{E}[X] = \sum_x x\, p(x) \qquad \text{or} \qquad \mathbb{E}[X] = \int x\, p(x)\, dx .
$$

More generally, $$\mathbb{E}[g(X)] = \sum_x g(x)\, p(x)$$. The **variance** is

$$
\operatorname{Var}(X) = \mathbb{E}\big[(X - \mu)^2\big] = \mathbb{E}[X^2] - \mu^2, \qquad \mu = \mathbb{E}[X], \qquad \sigma = \sqrt{\operatorname{Var}(X)} .
$$

Rules worth memorizing:

- **Linearity (always):** $$\mathbb{E}[aX + bY + c] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y] + c$$, even if $$X, Y$$ are dependent.
- **Scaling:** $$\operatorname{Var}(aX + c) = a^2 \operatorname{Var}(X)$$ — shifting does not change spread.
- **Sums:** $$\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y)$$, where $$\operatorname{Cov}(X, Y) = \mathbb{E}[(X - \mu_X)(Y - \mu_Y)]$$; the covariance term vanishes for independent variables.
- **Averages:** the mean of $$n$$ independent copies, $$\bar X = \frac1n \sum_i X_i$$, has $$\mathbb{E}[\bar X] = \mu$$ and $$\operatorname{Var}(\bar X) = \sigma^2 / n$$. Averaging $$n$$ samples shrinks the noise by $$\sqrt{n}$$.

For a random vector, the **covariance matrix** $$\Sigma_{ij} = \operatorname{Cov}(X_i, X_j)$$ collects all pairwise covariances; it is symmetric, so its [[Eigenvalues and Eigenvectors|eigenvectors]] give the directions of greatest spread.

<figure class="nb-fig">
<svg viewBox="0 0 560 245" width="560" role="img" aria-label="Two distributions with the same mean 3.5 but different spread">
<line class="ax" x1="20" y1="190" x2="244" y2="190"/>
<rect class="f1" x="26" y="140" width="26" height="50"/>
<text class="ts tc" x="39" y="136">1/6</text>
<text class="ts tc" x="39" y="204">1</text>
<rect class="f1" x="62" y="140" width="26" height="50"/>
<text class="ts tc" x="75" y="136">1/6</text>
<text class="ts tc" x="75" y="204">2</text>
<rect class="f1" x="98" y="140" width="26" height="50"/>
<text class="ts tc" x="111" y="136">1/6</text>
<text class="ts tc" x="111" y="204">3</text>
<rect class="f1" x="134" y="140" width="26" height="50"/>
<text class="ts tc" x="147" y="136">1/6</text>
<text class="ts tc" x="147" y="204">4</text>
<rect class="f1" x="170" y="140" width="26" height="50"/>
<text class="ts tc" x="183" y="136">1/6</text>
<text class="ts tc" x="183" y="204">5</text>
<rect class="f1" x="206" y="140" width="26" height="50"/>
<text class="ts tc" x="219" y="136">1/6</text>
<text class="ts tc" x="219" y="204">6</text>
<line class="c2 thick dash" x1="129" y1="50" x2="129" y2="190"/>
<text class="f2" x="129" y="44" font-size="12" text-anchor="middle">E[X] = 3.5</text>
<line class="c3 thick" x1="67.5" y1="220" x2="190.5" y2="220"/>
<line class="c3 thick" x1="67.5" y1="215" x2="67.5" y2="225"/>
<line class="c3 thick" x1="190.5" y1="215" x2="190.5" y2="225"/>
<text class="f3" x="129" y="238" font-size="12" text-anchor="middle">±σ, σ = 1.71</text>
<text class="tb" x="20" y="20">Fair die: Var = 35/12 ≈ 2.92</text>
<line class="ax" x1="300" y1="190" x2="524" y2="190"/>
<text class="ts tc" x="319" y="204">1</text>
<rect class="f1" x="342" y="160" width="26" height="30"/>
<text class="ts tc" x="355" y="156">.1</text>
<text class="ts tc" x="355" y="204">2</text>
<rect class="f1" x="378" y="70" width="26" height="120"/>
<text class="ts tc" x="391" y="66">.4</text>
<text class="ts tc" x="391" y="204">3</text>
<rect class="f1" x="414" y="70" width="26" height="120"/>
<text class="ts tc" x="427" y="66">.4</text>
<text class="ts tc" x="427" y="204">4</text>
<rect class="f1" x="450" y="160" width="26" height="30"/>
<text class="ts tc" x="463" y="156">.1</text>
<text class="ts tc" x="463" y="204">5</text>
<text class="ts tc" x="499" y="204">6</text>
<line class="c2 thick dash" x1="409" y1="50" x2="409" y2="190"/>
<text class="f2" x="409" y="44" font-size="12" text-anchor="middle">E[X] = 3.5</text>
<line class="c3 thick" x1="380" y1="220" x2="438" y2="220"/>
<line class="c3 thick" x1="380" y1="215" x2="380" y2="225"/>
<line class="c3 thick" x1="438" y1="215" x2="438" y2="225"/>
<text class="f3" x="409" y="238" font-size="12" text-anchor="middle">±σ, σ = 0.81</text>
<text class="tb" x="300" y="20">Peaked die: Var = 0.65</text>
</svg>
<figcaption>Figure 1. Two dice with the same mean 3.5. The fair die spreads its mass evenly (σ ≈ 1.71); the "peaked" die puts 80% of its mass on 3 and 4 (σ ≈ 0.81). The green bars show one standard deviation on each side of the mean.</figcaption>
</figure>

## Worked example
**Fair die.** $$p(x) = 1/6$$ for $$x = 1, \dots, 6$$.

1. Mean: $$\mathbb{E}[X] = (1 + 2 + 3 + 4 + 5 + 6)/6 = 21/6 = 3.5$$ — a value the die can never show.
2. Second moment: $$\mathbb{E}[X^2] = (1 + 4 + 9 + 16 + 25 + 36)/6 = 91/6 \approx 15.17$$.
3. Variance: $$91/6 - 3.5^2 = 91/6 - 49/4 = 35/12 \approx 2.92$$, so $$\sigma \approx 1.71$$.

**Peaked die.** $$P(2) = P(5) = 0.1$$, $$P(3) = P(4) = 0.4$$.

1. Mean: $$0.1 \cdot 2 + 0.4 \cdot 3 + 0.4 \cdot 4 + 0.1 \cdot 5 = 0.2 + 1.2 + 1.6 + 0.5 = 3.5$$.
2. $$\mathbb{E}[X^2] = 0.4 + 3.6 + 6.4 + 2.5 = 12.9$$, so $$\operatorname{Var} = 12.9 - 12.25 = 0.65$$ and $$\sigma \approx 0.81$$.

**Averaging.** The average of 4 fair-die rolls still has mean 3.5 but variance $$(35/12)/4 = 35/48 \approx 0.73$$. The average of 100 rolls has $$\sigma \approx 1.71/10 = 0.17$$. This is exactly why a mini-batch of 100 examples gives a gradient about 10 times less noisy than a single example.

**Linearity.** The expected sum of two dice is $$3.5 + 3.5 = 7$$ — no need to list the 36 outcomes.

## Where it shows up
- [[Loss Functions]]: the quantity we really want to minimize is the expected loss $$\mathbb{E}_{(x, y)}[\ell(f(x), y)]$$; the training loss is its sample average.
- [[Stochastic Gradient Descent]]: a mini-batch gradient is an unbiased estimate of the full gradient with variance $$\propto 1/B$$ for batch size $$B$$.
- [[Overfitting and Generalization|Bias-Variance Tradeoff]]: expected test error splits into bias², variance and noise.
- [[Initialization and Normalization]]: weight initializations are chosen so activations keep roughly constant variance from layer to layer; batch/layer norm rescale activations to mean 0, variance 1.
- [[Entropy]] is an expectation too: the average surprise $$\mathbb{E}[-\log p(X)]$$.

## Pitfalls
- **$$\mathbb{E}[g(X)] \ne g(\mathbb{E}[X])$$** in general. For example $$\mathbb{E}[X^2] \ge (\mathbb{E}[X])^2$$ — the gap is exactly the variance.
- **Sample variance:** dividing by $$n - 1$$ instead of $$n$$ gives an unbiased estimate from data; NumPy's `np.var` divides by $$n$$ by default, PyTorch's `torch.var` by $$n - 1$$.
- **Variances add, standard deviations do not** (for independent variables).

## Learn more
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the parts on expectation and variance, and on the sum of random variables.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 6, section on summary statistics and independence (means, covariances, sums of random variables).
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.8 (Expectation, Variance and Covariance).
- [An Introduction to Statistical Learning](https://www.statlearning.com/): chapter 2, section 2.2 (Assessing Model Accuracy), for the bias–variance trade-off.
