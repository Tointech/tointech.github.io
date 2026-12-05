---
title: Maximum Likelihood and MAP Estimation
status: leaf
updated: 2026-12-05
order: 5
tags: [probability, statistics]
aliases: [Maximum Likelihood Estimation, MLE, Maximum Likelihood, MAP, MAP Estimation]
---
> **Why it matters.** Where do loss functions come from? Most of them are not arbitrary: squared error, cross-entropy and the language-modeling loss are all "negative log-likelihood" — the answer to the question "which parameters make the data I saw most probable?". Add a prior belief about the parameters and you get MAP estimation, whose extra term is exactly a regularizer such as weight decay.

**Builds on:** [[Random Variables and Distributions]] · [[Derivatives]] · [[Gaussian Distribution]] · [[Bayes' Theorem]]<br>**Leads to:** [[Loss Functions]] · [[Regularization]] · [[Logistic Regression]] · [[Linear Regression]] · [[Cross-Entropy and KL Divergence]]
{: .nb-path}

## Intuition
You flip a coin 10 times and get 7 heads. What is the coin's probability of heads? Your gut says 0.7. Maximum likelihood makes that gut feeling a method: try every possible value of $$\theta$$, ask "how probable would my exact data be if this were the truth?", and pick the value that makes the data most probable.

A coin with $$\theta = 0.5$$ could produce 7 heads, but a coin with $$\theta = 0.7$$ produces it more than twice as often (see the widget below).

## The idea
A model $$p(x \mid \theta)$$ assigns probabilities to data, given parameters $$\theta$$. For i.i.d. data $$x_1, \dots, x_n$$, the **likelihood** is the probability of the whole dataset, viewed as a function of $$\theta$$:

$$
L(\theta) = \prod_{i=1}^{n} p(x_i \mid \theta), \qquad
\hat\theta_{\text{MLE}} = \arg\max_\theta L(\theta).
$$

Products of many small numbers underflow and are awkward to differentiate, so we take logs (log is increasing, so the argmax does not move) and flip the sign to get a quantity to *minimize*, the **negative log-likelihood (NLL)**:

$$
\hat\theta_{\text{MLE}} = \arg\min_\theta \; -\sum_{i=1}^{n} \log p(x_i \mid \theta).
$$

Set the [[Derivatives|derivative]] to zero when a closed form exists; otherwise run [[Gradient Descent]] on the NLL. That second option is exactly what training a neural network is.

The likelihood is **not** a probability distribution over $$\theta$$ (it need not integrate to 1): "the likelihood of $$\theta = 0.7$$" is not "the probability that $$\theta = 0.7$$". Turning it into one requires a prior — the MAP section below.

<figure class="nb-fig">
<div class="nb-widget" data-widget="likelihood" data-config='{"n":10,"k":7}'></div>
<figcaption>Try it: with 7 heads in 10 flips the likelihood θ⁷(1 − θ)³ peaks at θ̂ = 0.7, where the data are 2.3 times more probable than under a fair coin (0.00222 vs 0.00098). Raise n while keeping k/n = 0.7 and the curve narrows; switch on the log-likelihood to see the shape that the NLL loss has.</figcaption>
</figure>

## Worked example
**Coin.** Data: 7 heads, 3 tails. Model: Bernoulli with parameter $$\theta$$.

1. Likelihood: $$L(\theta) = \theta^7 (1 - \theta)^3$$ (the order of flips is fixed, so no binomial coefficient is needed — it would not move the maximum anyway).
2. Compare: $$L(0.5) = 0.5^{10} \approx 0.000977$$ and $$L(0.7) = 0.7^7 \cdot 0.3^3 \approx 0.0824 \cdot 0.027 \approx 0.00222$$.
3. Log-likelihood: $$\ell(\theta) = 7 \log \theta + 3 \log(1 - \theta)$$. So $$\ell(0.7) \approx -6.11$$ and $$\ell(0.5) \approx -6.93$$ (natural logs).
4. Derivative: $$\ell'(\theta) = \frac{7}{\theta} - \frac{3}{1 - \theta} = 0 \;\Rightarrow\; 7(1 - \theta) = 3\theta \;\Rightarrow\; \hat\theta = 0.7$$.

In general, $$\hat\theta = k / n$$ for $$k$$ heads in $$n$$ flips: the MLE is the empirical frequency.

**Gaussian.** Data $$\{2, 4, 6\}$$, model $$\mathcal{N}(\mu, \sigma^2)$$. The NLL is $$\sum_i \frac{(x_i - \mu)^2}{2\sigma^2} + \frac{n}{2}\log(2\pi\sigma^2)$$. Setting derivatives to zero gives

- $$\hat\mu = $$ the sample mean $$= (2 + 4 + 6)/3 = 4$$,
- $$\hat\sigma^2 = \frac1n \sum_i (x_i - \hat\mu)^2 = (4 + 0 + 4)/3 \approx 2.67$$ (divides by $$n$$, not $$n - 1$$: the MLE variance is slightly biased).

The $$\mu$$ part is minimizing squared error — the link between Gaussians and [[Linear Regression]].

## MAP: adding a prior
MLE trusts the data completely, which goes wrong on small data: three heads in three flips gives $$\hat\theta = 1$$, a model that calls tails impossible. **Maximum a posteriori (MAP)** estimation adds a prior $$p(\theta)$$ and maximizes the posterior from [[Bayes' Theorem]]:

$$
\hat\theta_{\text{MAP}} = \arg\max_\theta \; p(\theta \mid \mathcal{D}) = \arg\max_\theta \; p(\mathcal{D} \mid \theta)\, p(\theta).
$$

The evidence $$p(\mathcal{D})$$ does not depend on $$\theta$$, so it drops out. In log form, MAP is the NLL plus one extra term:

$$
\hat\theta_{\text{MAP}} = \arg\min_\theta \; \Big[ -\sum_{i=1}^{n} \log p(x_i \mid \theta) \; - \; \log p(\theta) \Big].
$$

The negative log-prior is a penalty on parameters the prior finds unlikely — a regularizer.

**Coin with a Beta prior.** The prior $$\text{Beta}(\alpha, \beta) \propto \theta^{\alpha - 1}(1 - \theta)^{\beta - 1}$$ has the same form as the likelihood, as if you had already seen $$\alpha - 1$$ heads and $$\beta - 1$$ tails. Multiplying by $$\theta^k (1 - \theta)^{n - k}$$ gives the posterior $$\text{Beta}(k + \alpha,\ n - k + \beta)$$, whose peak is

$$
\hat\theta_{\text{MAP}} = \frac{k + \alpha - 1}{n + \alpha + \beta - 2}.
$$

With $$\text{Beta}(2, 2)$$ and 3 heads in 3 flips: $$\hat\theta_{\text{MAP}} = (3 + 1)/(3 + 2) = 4/5$$ — one pseudo-head and one pseudo-tail, i.e. add-one (Laplace) smoothing. With 7 heads in 10 it gives $$8/12 \approx 0.667$$, and with 700 in 1000 it gives $$701/1002 \approx 0.6996$$: as data grow, the likelihood swamps the prior and MAP → MLE.

<figure class="nb-fig">
<div class="nb-widget" data-widget="likelihood" data-config='{"n":3,"k":3,"prior":true,"alpha":2,"beta":2}'></div>
<figcaption>Try it: 3 heads in 3 flips. The likelihood (blue) peaks at θ = 1; the Beta(2, 2) prior (green) pulls the posterior Beta(5, 2) (orange) back to a MAP estimate of 4/5. Raise n and k together and the MAP slides onto the MLE; raise α and β and the prior holds it near 0.5 longer.</figcaption>
</figure>

**Gaussian prior = L2 regularization.** Put a prior $$\mathcal{N}(\mathbf{0}, \tau^2 I)$$ on the weights $$\mathbf{w}$$: then $$-\log p(\mathbf{w}) = \lVert \mathbf{w} \rVert^2 / (2\tau^2) + \text{const}$$. With Gaussian noise of variance $$\sigma^2$$ the NLL is $$\sum_i (y_i - f_{\mathbf{w}}(\mathbf{x}_i))^2 / (2\sigma^2) + \text{const}$$. Multiply the MAP objective by $$2\sigma^2$$:

$$
\hat{\mathbf{w}}_{\text{MAP}} = \arg\min_{\mathbf{w}} \; \sum_i \big(y_i - f_{\mathbf{w}}(\mathbf{x}_i)\big)^2 + \lambda \lVert \mathbf{w} \rVert^2, \qquad \lambda = \sigma^2 / \tau^2 .
$$

A tighter prior (small $$\tau$$) means stronger weight decay. A Laplace prior $$p(w) \propto e^{-\lvert w \rvert / b}$$ gives an L1 penalty instead, which pushes weights to exactly zero.

MAP is still a **point estimate**: it keeps the peak of the posterior and throws away its width. A fully Bayesian answer keeps the whole posterior — for the coin above, $$\text{Beta}(5, 2)$$, whose mean $$5/7 \approx 0.71$$ and spread say how sure we are.

## Where it shows up
- [[Loss Functions]]: squared error = Gaussian NLL; binary cross-entropy = Bernoulli NLL; categorical cross-entropy = categorical NLL.
- [[Logistic Regression]] is trained by maximizing the Bernoulli likelihood of the labels; [[Softmax]] regression does the same with a categorical distribution.
- [[Language Models]] are trained with next-token NLL — MLE over a huge corpus.
- [[Cross-Entropy and KL Divergence]]: the average NLL is the cross-entropy between the data distribution and the model, so MLE = minimizing KL to the data.
- [[Regularization]]: weight decay and L1 penalties are MAP with Gaussian and Laplace priors; [[Gaussian Mixture Models and EM]] maximize a likelihood with hidden variables.

## Pitfalls
- **Always use log-likelihoods in code.** $$0.5^{10\,000}$$ underflows to 0 in floating point; $$10\,000 \log 0.5$$ is just $$-6931.5$$.
- **A prior is a modeling choice.** With little data the MAP estimate is mostly the prior; report it as such rather than as something the data showed.

## Learn more
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the parts on parameter estimation — maximum likelihood, then maximum a posteriori with Beta priors.
- [CS229](https://cs229.stanford.edu/): the main lecture notes, the probabilistic interpretation of linear regression and the derivation of logistic regression by maximum likelihood.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 8 (When Models Meet Data), section 8.3 on parameter estimation (MLE and MAP).
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 5, sections 5.5 (Maximum Likelihood Estimation) and 5.6 (Bayesian Statistics, including MAP estimation).
