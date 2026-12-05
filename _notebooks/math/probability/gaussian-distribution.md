---
title: Gaussian Distribution
status: leaf
updated: 2026-12-05
order: 4
tags: [probability]
aliases: [Gaussian, Normal Distribution]
---
> **Why it matters.** The bell curve is the default model of noise: measurement error, the spread of features, the initial weights of a network, the noise added in diffusion models. Assuming Gaussian noise is also the hidden reason the squared-error loss is everywhere.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]]<br>**Leads to:** [[Maximum Likelihood and MAP Estimation]] · [[Linear Regression]] · [[Gaussian Mixture Models and EM]] · [[Diffusion Models]]
{: .nb-path}

## Intuition
Add up many small, independent random effects and the total tends to look like a bell curve, whatever the individual effects look like (the **central limit theorem**). Heights, test scores and sensor noise are sums of many small causes, so they come out roughly Gaussian.

The bell is described by just two numbers: where its centre is (the mean $$\mu$$) and how wide it is (the standard deviation $$\sigma$$). Nearly all the mass sits within 3 standard deviations of the centre.

## The idea
The density of $$X \sim \mathcal{N}(\mu, \sigma^2)$$ is

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left( -\frac{(x - \mu)^2}{2\sigma^2} \right).
$$

- $$\mathbb{E}[X] = \mu$$ and $$\operatorname{Var}(X) = \sigma^2$$.
- The exponent is a **squared distance** from the mean, measured in units of $$\sigma$$. The front factor just makes the area equal 1; the peak height is $$1/(\sigma\sqrt{2\pi})$$.
- **Standardizing:** $$Z = (X - \mu)/\sigma$$ is standard normal $$\mathcal{N}(0, 1)$$. The **z-score** says "how many σ from the mean".
- **68–95–99.7 rule:** $$P(\lvert Z \rvert \le 1) \approx 68.3\%$$, $$P(\lvert Z \rvert \le 2) \approx 95.4\%$$, $$P(\lvert Z \rvert \le 3) \approx 99.7\%$$.
- **Closed under sums and scaling:** if $$X \sim \mathcal{N}(\mu_1, \sigma_1^2)$$ and $$Y \sim \mathcal{N}(\mu_2, \sigma_2^2)$$ are independent, then $$aX + bY \sim \mathcal{N}(a\mu_1 + b\mu_2,\ a^2\sigma_1^2 + b^2\sigma_2^2)$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gaussian" data-config='{"mu":0,"sigma":1}'></div>
<figcaption>Try it: move μ and the whole bell slides without changing shape. Double σ and the curve gets twice as wide and half as tall (peak 1/(σ√2π)), because the area must stay 1; the ±1σ and ±2σ bands still hold about 68% and 95% of it (and ±3σ, off the shaded part, 99.7%).</figcaption>
</figure>

**Multivariate.** For a vector $$\mathbf{x} \in \mathbb{R}^d$$ with mean $$\boldsymbol\mu$$ and covariance matrix $$\Sigma$$:

$$
p(\mathbf{x}) = \frac{1}{\sqrt{(2\pi)^d \det \Sigma}} \exp\!\left( -\tfrac12 (\mathbf{x} - \boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol\mu) \right).
$$

Its contours are ellipses whose axes are the [[Eigenvalues and Eigenvectors|eigenvectors]] of $$\Sigma$$, with half-widths proportional to $$\sqrt{\lambda_i}$$.

## Worked example
Adult heights in some population: $$\mu = 170$$ cm, $$\sigma = 10$$ cm.

1. $$P(160 \le X \le 180)$$: that is $$\mu \pm 1\sigma$$, so about **68.3%**.
2. Someone 190 cm tall has z-score $$(190 - 170)/10 = 2$$. $$P(X > 190) = (1 - 0.954)/2 \approx$$ **2.3%** (exactly 2.28%).
3. Peak density: $$p(170) = 1/(10\sqrt{2\pi}) \approx 0.0399$$ per cm — about 4% of people are within ±0.5 cm of 170.
4. The average height of 25 random people is $$\mathcal{N}(170, 10^2/25)$$, i.e. $$\sigma = 2$$ cm: a 25-person average is almost always (95%) between 166 and 174 cm.

**Why squared error comes from Gaussians.** Suppose $$y = f(\mathbf{x}) + \varepsilon$$ with $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$. The negative log-density of one observation is

$$
-\log p(y \mid \mathbf{x}) = \frac{(y - f(\mathbf{x}))^2}{2\sigma^2} + \tfrac12 \log(2\pi\sigma^2).
$$

The second term does not depend on $$f$$, so maximizing the likelihood is the same as minimizing the squared error. That is [[Linear Regression]]'s loss, derived.

## Where it shows up
- [[Gaussian Mixture Models and EM]] model data as a weighted sum of several Gaussians.
- [[Autoencoders and VAEs]] use a Gaussian prior on the latent code and the reparameterization $$\mathbf{z} = \boldsymbol\mu + \sigma \boldsymbol\varepsilon$$.
- [[Diffusion Models]] add Gaussian noise step by step and learn to remove it.
- [[Initialization and Normalization]]: weights are often initialized from $$\mathcal{N}(0, \sigma^2)$$ with $$\sigma^2 \propto 1/\text{fan-in}$$.
- [[Maximum Likelihood and MAP Estimation|MAP estimation]]: a Gaussian prior on weights gives L2 regularization (weight decay).

## Pitfalls
- **Not everything is Gaussian.** Heavy-tailed data (incomes, gradient norms, activation outliers in LLMs) produce far more extreme values than the 99.7% rule suggests; squared loss is then sensitive to outliers.
- **Variance vs. standard deviation.** $$\mathcal{N}(0, 4)$$ usually means variance 4 ($$\sigma = 2$$), but `torch.normal(mean, std)` and `np.random.normal(loc, scale)` take the standard deviation.

## Learn more
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the part on the normal distribution (and the central limit theorem).
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 6, section 6.5 (Gaussian Distribution) — marginals, conditionals, sums and linear transformations.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.9.3 (Gaussian Distribution).
- [CS229](https://cs229.stanford.edu/): the main lecture notes, the probabilistic interpretation of least squares (chapter 1) and Gaussian discriminant analysis.
