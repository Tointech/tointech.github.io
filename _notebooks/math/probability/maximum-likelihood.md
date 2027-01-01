---
title: Maximum Likelihood and MAP Estimation
updated: 2027-01-01
order: 5
tags: [probability, statistics]
aliases: [Maximum Likelihood Estimation, MLE, Maximum Likelihood, MAP, MAP Estimation]
---

> **Why it matters.** Many common loss functions come from maximum likelihood, which picks the parameters that make the observed data most probable. Squared error, cross-entropy and the language-modelling loss are all negative log-likelihoods. Add a prior belief about the parameters and you get MAP estimation, whose extra term is exactly a regularizer such as weight decay.

**Builds on:** [[Random Variables and Distributions]] · [[Derivatives]] · [[Gaussian Distribution]] · [[Bayes' Theorem]]<br>**Leads to:** [[Loss Functions]] · [[Regularization]] · [[Logistic Regression]] · [[Linear Regression]] · [[Cross-Entropy and KL Divergence]]
{: .nb-path}

## Which parameter makes the data most probable?

You flip a coin 10 times and get 7 heads. What is the coin's probability of heads? Your gut says 0.7. Maximum likelihood makes that gut feeling a method: try every possible value of $$\theta$$, ask "how probable would my exact data be if this were the truth?", and pick the value that makes the data most probable.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/maximum-likelihood.svg" alt="" width="120" height="84">
<div markdown="1">

**7 heads in 10 flips.** Could a fair coin give 7 heads in 10 flips? And which coin would do it most often?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="likelihood" data-config='{"n":10,"k":7,"play":true}'></div>
<figcaption>Press Play. The orange dot tries one coin after another, from θ = 0 (never heads) to θ = 1 (always heads), and draws how probable the 7 heads and 3 tails would be with that coin. The highest point is θ̂ = 0.7.</figcaption>
</figure>

What to notice:

- **A fair coin can do it**, with probability 0.00098 for these exact flips.
- **The coin with θ = 0.7 does it 2.3 times more often**, with probability 0.00222. No other coin beats it.
- **The hill is wide.** Coins with θ = 0.6 or 0.8 are almost as good. Raise n and keep k/n at 0.7: the hill gets narrow.

## The likelihood and the negative log-likelihood

A model $$p(x \mid \theta)$$ assigns probabilities to data, given parameters $$\theta$$. Suppose the data $$x_1, \dots, x_n$$ are independent draws from the same distribution ("i.i.d."), like repeated flips of one coin. Their probabilities then multiply. The **likelihood** is the probability of the whole dataset, viewed as a function of $$\theta$$, and the maximum likelihood estimate (MLE) is the $$\theta$$ where it is largest (written $$\arg\max$$):

$$
L(\theta) = \prod_{i=1}^{n} p(x_i \mid \theta), \qquad
\hat\theta_{\text{MLE}} = \arg\max_\theta L(\theta).
$$

Products of many small numbers underflow and are awkward to differentiate, so we take logs (log is increasing, so the argmax does not move) and flip the sign to get a quantity to *minimize*, the **negative log-likelihood (NLL)**:

$$
\hat\theta_{\text{MLE}} = \arg\min_\theta \; -\sum_{i=1}^{n} \log p(x_i \mid \theta).
$$

Set the [[Derivatives|derivative]] to zero when a closed form exists; otherwise run [[Gradient Descent]] on the NLL. That second option is exactly what training a neural network is.

Always work with log-likelihoods in code: $$0.5^{10\,000}$$ underflows to 0 in floating point, while $$10\,000 \log 0.5$$ is just $$-6931.5$$.

The likelihood is **not** a probability distribution over $$\theta$$ (it need not integrate to 1): "the likelihood of $$\theta = 0.7$$" is not "the probability that $$\theta = 0.7$$". Turning it into one requires a prior (see the MAP section below).

Switch on “log-likelihood” in the figure above to see the shape of this loss.

## The MLE for a coin

Data: 7 heads, 3 tails. Model: Bernoulli with parameter $$\theta$$.

1. Likelihood: $$L(\theta) = \theta^7 (1 - \theta)^3$$ (the order of flips is fixed, so no binomial coefficient is needed; it would not move the maximum anyway).
2. Compare: $$L(0.5) = 0.5^{10} \approx 0.000977$$ and $$L(0.7) = 0.7^7 \cdot 0.3^3 \approx 0.0824 \cdot 0.027 \approx 0.00222$$.
3. Log-likelihood: $$\ell(\theta) = 7 \log \theta + 3 \log(1 - \theta)$$. So $$\ell(0.7) \approx -6.11$$ and $$\ell(0.5) \approx -6.93$$ (natural logs).
4. Derivative: $$\ell'(\theta) = \frac{7}{\theta} - \frac{3}{1 - \theta} = 0 \;\Rightarrow\; 7(1 - \theta) = 3\theta \;\Rightarrow\; \hat\theta = 0.7$$.

In general, $$\hat\theta = k / n$$ for $$k$$ heads in $$n$$ flips: the MLE is the empirical frequency.

## How sure is the estimate?

The widget shows the likelihood curve getting narrower as $$n$$ grows. The width of the peak is the uncertainty of the estimate. A narrow peak means that only a few values of $$\theta$$ explain the data well. A wide one means that many coins are still possible.

For the coin, the typical error of the estimate, called the **standard error**, is

$$
\text{standard error} \approx \sqrt{\frac{\hat\theta (1 - \hat\theta)}{n}} .
$$

| Data | $$\hat\theta$$ | Standard error |
|---|---|---|
| 7 heads in 10 flips | 0.7 | $$\sqrt{0.21/10} \approx 0.145$$ |
| 700 heads in 1000 flips | 0.7 | $$\sqrt{0.21/1000} \approx 0.0145$$ |

With 10 flips, the data are consistent with anything from about 0.4 to 0.9. Ten times more certainty costs a hundred times more data, the same $$1/\sqrt{n}$$ law as in [[Expectation and Variance]].

**Where the formula comes from.** A narrow peak bends sharply at the top and a wide one bends gently. The second derivative measures this bending, called the **curvature**.

1. For the coin, the second derivative of the log-likelihood is

   $$
   \ell''(\theta) = -\frac{k}{\theta^2} - \frac{n - k}{(1 - \theta)^2} .
   $$

2. At the top, $$\hat\theta = k/n$$, this simplifies to $$-n / \big(\hat\theta (1 - \hat\theta)\big)$$. So the curvature grows in proportion to $$n$$.
3. Near its peak the log-likelihood is roughly a parabola, so the likelihood is roughly a Gaussian bell. Its standard deviation is $$1/\sqrt{-\ell''(\hat\theta)}$$, which is the formula above.

With only 10 flips the parabola is a rough guide. Two standard errors above 0.7 would reach 0.99, but a coin that lands heads 99% of the time would almost never show 3 tails.

(The expected curvature per example is called the **Fisher information**.)

## The MLE for a Gaussian

Data $$\{2, 4, 6\}$$, model $$\mathcal{N}(\mu, \sigma^2)$$ with both parameters unknown. Write $$v = \sigma^2$$ to keep the algebra short. From the density in [[Gaussian Distribution]], one point has $$-\log p(x_i) = \frac{(x_i - \mu)^2}{2v} + \frac12 \log(2\pi v)$$, so the NLL of $$n$$ points is

$$
\mathrm{NLL}(\mu, v) = \frac{1}{2v} \sum_{i=1}^n (x_i - \mu)^2 + \frac{n}{2} \log(2\pi v) .
$$

Slide the bell until the data fit it best. The best centre is simply the average of the data.

**The mean.** Only the first term contains $$\mu$$. Its derivative is

$$
\frac{\partial\, \mathrm{NLL}}{\partial \mu} = -\frac{1}{v} \sum_i (x_i - \mu) = 0
\;\Rightarrow\; \sum_i x_i = n\mu
\;\Rightarrow\; \hat\mu = \frac1n \sum_i x_i .
$$

Here $$\hat\mu = (2 + 4 + 6)/3 = 4$$. Notice that $$v$$ dropped out: whatever the noise level, the best $$\mu$$ is the one that minimizes $$\sum_i (x_i - \mu)^2$$, the **squared error**. This is the probabilistic reason why squared error is the default regression loss: it is the Gaussian NLL with the constant parts removed.

Then widen or narrow the bell. The best variance is the average squared distance of the data from that centre.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: do the same for the variance</summary>

Differentiate with respect to $$v$$, set to zero, and multiply through by $$2v^2$$:

$$
\frac{\partial\, \mathrm{NLL}}{\partial v} = -\frac{1}{2v^2} \sum_i (x_i - \hat\mu)^2 + \frac{n}{2v} = 0
\;\Rightarrow\; -\sum_i (x_i - \hat\mu)^2 + n v = 0
\;\Rightarrow\; \hat v = \frac1n \sum_i (x_i - \hat\mu)^2 .
$$

</details>

Here $$\hat\sigma^2 = (4 + 0 + 4)/3 \approx 2.67$$. The two terms pull in opposite directions: a larger $$v$$ shrinks the squared-error term but grows $$\log v$$, and the optimum is the average squared error. The MLE divides by $$n$$, not $$n - 1$$, so it is biased low by the factor $$(n-1)/n$$ (derived in [[Expectation and Variance]]); the unbiased estimate here is $$8/2 = 4$$. MLE is not guaranteed to be unbiased. Under mild conditions it does approach the true parameters as $$n \to \infty$$ if the true distribution belongs to the model family. If not, it approaches the member of the family closest to the truth in KL divergence; for a Gaussian, that is the one with the true mean and variance.

## Where loss functions come from

In supervised learning, a model sees an input $$\mathbf{x}$$ and predicts its label $$y$$. Maximum likelihood then asks: how probable are the true labels according to the model?

Take a spam filter and three emails. For each one, the filter gives a probability that it is spam:

| Email | Predicted P(spam) | True label | Probability given to the true label | $$-\log$$ of it |
|---|---|---|---|---|
| 1 | 0.9 | spam | 0.9 | 0.105 |
| 2 | 0.2 | not spam | 0.8 | 0.223 |
| 3 | 0.6 | spam | 0.6 | 0.511 |

The likelihood of the three labels is $$0.9 \cdot 0.8 \cdot 0.6 = 0.432$$. The NLL is the sum of the last column, 0.839. Training changes the filter to make this sum smaller, so this sum is the loss.

In general, a model $$p(y \mid \mathbf{x}, \theta)$$ is trained by minimizing the **conditional NLL**

$$
-\sum_{i=1}^n \log p(y_i \mid \mathbf{x}_i, \theta) .
$$

The inputs themselves need no model. By the product rule, $$p(\mathbf{x}, y) = p(\mathbf{x})\, p(y \mid \mathbf{x}, \theta)$$, and $$p(\mathbf{x})$$ does not depend on $$\theta$$, so it does not change which $$\theta$$ is best.

Different assumptions about $$p(y \mid \mathbf{x})$$, the noise model, give different losses. Each loss below has its own note later; what matters here is that they all come from the same formula:

- **Gaussian noise → squared error.** $$y = f_\theta(\mathbf{x}) + \varepsilon$$ with $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$ means $$p(y \mid \mathbf{x}) = \mathcal{N}(f_\theta(\mathbf{x}), \sigma^2)$$. Replace $$\mu$$ by $$f_\theta(\mathbf{x}_i)$$ in the derivation above: the NLL is $$\frac{1}{2\sigma^2} \sum_i (y_i - f_\theta(\mathbf{x}_i))^2 + \text{const}$$, the mean squared error of [[Linear Regression]].
- **Laplace noise → absolute error.** With $$p(y \mid \mathbf{x}) \propto \exp(-\lvert y - f_\theta(\mathbf{x}) \rvert / b)$$, the NLL is $$\frac1b \sum_i \lvert y_i - f_\theta(\mathbf{x}_i) \rvert + \text{const}$$. Heavier tails mean outliers cost less, which is why L1 loss is more robust.
- **Bernoulli → binary cross-entropy.** For $$y \in \{0, 1\}$$ with predicted $$\hat y = P(y = 1 \mid \mathbf{x})$$, the probability of the observed label is $$\hat y^{\,y} (1 - \hat y)^{1 - y}$$ (it picks $$\hat y$$ when $$y = 1$$ and $$1 - \hat y$$ when $$y = 0$$). Its negative log is $$-\big[y \log \hat y + (1 - y) \log (1 - \hat y)\big]$$, the loss of [[Logistic Regression]].
- **Categorical → cross-entropy.** For $$K$$ classes with predicted probabilities $$\mathbf{q} = \operatorname{softmax}(\mathbf{z})$$, the NLL of label $$y$$ is $$-\log q_y$$, the loss of [[Softmax]] classifiers.
- **Sequences → next-token loss.** A [[Language Models|language model]] factorizes $$p(x_1, \dots, x_T) = \prod_t p(x_t \mid x_{<t})$$ with the chain rule, so its NLL is the sum of next-token cross-entropies.

Why is maximizing likelihood a sensible goal at all? Averaged over the data, the NLL is the cross-entropy between the data distribution and the model, so MLE drives the model's distribution toward the data's in the sense of the KL divergence. The derivation is in [[Cross-Entropy and KL Divergence]].

## Adding a prior with MAP

MLE trusts the data completely, which goes wrong on small data: three heads in three flips gives $$\hat\theta = 1$$, a model that calls tails impossible. **Maximum a posteriori (MAP)** estimation adds a prior $$p(\theta)$$ and maximizes the posterior from [[Bayes' Theorem]]:

$$
\hat\theta_{\text{MAP}} = \arg\max_\theta \; p(\theta \mid \mathcal{D}) = \arg\max_\theta \; p(\mathcal{D} \mid \theta)\, p(\theta).
$$

The evidence $$p(\mathcal{D})$$ does not depend on $$\theta$$, so it drops out. In log form, MAP is the NLL plus one extra term:

$$
\hat\theta_{\text{MAP}} = \arg\min_\theta \; \Big[ -\sum_{i=1}^{n} \log p(x_i \mid \theta) \; - \; \log p(\theta) \Big].
$$

The negative log-prior is a penalty on parameters the prior finds unlikely, so it acts as a regularizer.

### A Beta prior on the coin

The prior $$\text{Beta}(\alpha, \beta) \propto \theta^{\alpha - 1}(1 - \theta)^{\beta - 1}$$ has the same form as the likelihood, as if you had already seen $$\alpha - 1$$ heads and $$\beta - 1$$ tails. (In [[Bayes' Theorem]] the same prior counts for $$\alpha + \beta$$ observations: that is the count for the posterior's mean, this one for its peak.) Multiplying by $$\theta^k (1 - \theta)^{n - k}$$ gives the posterior $$\text{Beta}(k + \alpha,\ n - k + \beta)$$, whose peak is

$$
\hat\theta_{\text{MAP}} = \frac{k + \alpha - 1}{n + \alpha + \beta - 2}.
$$

With $$\text{Beta}(2, 2)$$ and 3 heads in 3 flips: $$\hat\theta_{\text{MAP}} = (3 + 1)/(3 + 2) = 4/5$$ — one pseudo-head and one pseudo-tail, i.e. add-one (Laplace) smoothing. With 7 heads in 10 it gives $$8/12 \approx 0.667$$, and with 700 in 1000 it gives $$701/1002 \approx 0.6996$$: as data grow, the likelihood swamps the prior and MAP → MLE.

<figure class="nb-fig">
<div class="nb-widget" data-widget="likelihood" data-config='{"n":3,"k":3,"prior":true,"alpha":2,"beta":2}'></div>
<figcaption>Try it: 3 heads in 3 flips. The likelihood (blue) peaks at θ = 1; the Beta(2, 2) prior (green) pulls the posterior Beta(5, 2) (orange) back to a MAP estimate of 4/5. Raise n and k together and the MAP slides onto the MLE; raise α and β and the prior holds it near 0.5 longer.</figcaption>
</figure>

MAP is still a **point estimate**: it keeps the peak of the posterior and throws away its width. A fully Bayesian answer keeps the whole posterior. For the coin above this is $$\text{Beta}(5, 2)$$, whose mean $$5/7 \approx 0.71$$ and spread say how sure we are.

A prior is a modelling choice. With little data the MAP estimate is mostly the prior; report it as such rather than as something the data showed.

Figure 1 runs the Gaussian derivation, the curvature argument and MAP on real measurements: the body masses of Gentoo penguins.

For MAP we need a prior on the mean $$\mu$$. The figure uses $$\mathcal{N}(\mu_0, \tau^2)$$ with $$\mu_0 = 3.71$$ kg and $$\tau = 0.44$$ kg, and holds $$\sigma$$ fixed at 0.502 kg. The same algebra as above gives a weighted average of the data mean $$\bar x$$ and the prior mean $$\mu_0$$:

$$
\hat\mu_{\text{MAP}} = \frac{n\bar x / \sigma^2 + \mu_0 / \tau^2}{n / \sigma^2 + 1 / \tau^2} .
$$

The prior counts like $$\sigma^2 / \tau^2$$ extra observations at $$\mu_0$$. Here that is $$0.502^2 / 0.44^2 \approx 1.3$$ extra birds of 3.71 kg. This is a lot next to 1 real bird and very little next to 123.

<figure class="nb-fig">
<img src="/assets/img/notebook/maximum-likelihood-penguins.png" alt="Three panels. a: contour lines of the Gaussian negative log-likelihood of 123 Gentoo body masses over the mean and the standard deviation, nested ovals around the minimum at mean 5.076 kg and standard deviation 0.502 kg. b: the likelihood of the mean, scaled to peak at 1, for the first 5, 20 and all 123 birds; the curves narrow as n grows, with standard errors 0.225, 0.112 and 0.045 kg. c: running estimates of the mean against the number of birds on a log axis; the sample mean (MLE) wanders inside a shrinking band, while the MAP estimate starts at 4.39 kg, pulled toward the prior mean of 3.71 kg, and is within 0.1 kg of the MLE by 20 birds." loading="lazy">
<figcaption>Figure 1. The body mass of 123 penguins. (a) The loss has one lowest point, at the sample mean and the sample spread. (b) The likelihood after 5, 20 and 123 birds: more data, a narrower hill. (c) The estimate as birds arrive. MAP starts near its prior, then the data take over. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

### A Gaussian prior is weight decay

Large weights often mean that a model has fitted the noise in its data ([[Regularization]]). A Gaussian prior centred at 0 says: "the weights are probably small". Written as a loss, this belief becomes a penalty $$\lambda \lVert \mathbf{w} \rVert^2$$ on the squared length of the weight vector $$\mathbf{w}$$, which is **weight decay**. The firmer the belief, the larger $$\lambda$$.

To derive it, write down the two parts of the MAP objective and add them:

1. The NLL, with Gaussian noise of variance $$\sigma^2$$, is $$\sum_i (y_i - f_{\mathbf{w}}(\mathbf{x}_i))^2 / (2\sigma^2) + \text{const}$$.
2. The negative log-prior, with prior $$\mathcal{N}(\mathbf{0}, \tau^2 I)$$ on the weights, is $$-\log p(\mathbf{w}) = \lVert \mathbf{w} \rVert^2 / (2\tau^2) + \text{const}$$.
3. Multiply the sum by $$2\sigma^2$$, which does not move the minimum:

$$
\hat{\mathbf{w}}_{\text{MAP}} = \arg\min_{\mathbf{w}} \; \sum_i \big(y_i - f_{\mathbf{w}}(\mathbf{x}_i)\big)^2 + \lambda \lVert \mathbf{w} \rVert^2, \qquad \lambda = \sigma^2 / \tau^2 .
$$

A tighter prior (small $$\tau$$) means stronger weight decay. A Laplace prior $$p(w) \propto e^{-\lvert w \rvert / b}$$ gives an L1 penalty instead, which pushes weights to exactly zero.

## Likelihood across ML

- [[Loss Functions]] collects the losses derived above and compares them in practice; [[Logistic Regression]], [[Softmax]] and [[Language Models]] are all trained by minimizing a conditional NLL.
- [[Regularization]]: weight decay and L1 penalties are MAP with Gaussian and Laplace priors.
- [[Gaussian Mixture Models and EM]] maximize a likelihood with hidden variables, where no closed form exists and EM climbs the likelihood step by step.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Fit $$\mathcal{N}(\mu, \sigma^2)$$ by maximum likelihood to the data $$\{1, 3, 8\}$$.</summary>

$$\hat\mu = (1 + 3 + 8)/3 = 4$$. The squared deviations are 9, 1 and 16, so $$\hat\sigma^2 = 26/3 \approx 8.67$$. The MLE divides by $$n$$; the unbiased estimate, dividing by $$n - 1$$, would be 13.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A coin lands tails in all of 4 flips. What are the MLE and the MAP estimate of $$P(\text{heads})$$ with a $$\text{Beta}(2, 2)$$ prior?</summary>

The MLE is $$0/4 = 0$$: a model that calls heads impossible, and its NLL would be infinite if heads ever came up. The MAP estimate is $$(0 + 1)/(4 + 2) = 1/6$$: one pseudo-head and one pseudo-tail keep it away from 0 (see [Adding a prior with MAP](#adding-a-prior-with-map)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A coin gives 40 heads in 100 flips. What is the standard error of $$\hat\theta$$, and how many flips would halve it?</summary>

$$\sqrt{\hat\theta(1 - \hat\theta)/n} = \sqrt{0.4 \cdot 0.6 / 100} = \sqrt{0.0024} \approx 0.049$$. It shrinks like $$1/\sqrt{n}$$, so halving it takes 4 times the data, 400 flips.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">For 7 heads in 10 flips, $$L(0.7) \approx 0.0022$$. Does that mean the probability that $$\theta = 0.7$$ is 0.2%?</summary>

No. The likelihood is the probability of the data for a given $$\theta$$, not a distribution over $$\theta$$; it need not integrate to 1, and only ratios such as $$L(0.7)/L(0.5) \approx 2.3$$ carry meaning. A probability for $$\theta$$ needs a prior and [[Bayes' Theorem]].

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your regression targets contain occasional large outliers. Which noise model, and therefore which loss, does maximum likelihood suggest, and why?</summary>

A Laplace noise model, whose NLL is the absolute error $$\sum_i \lvert y_i - f(\mathbf{x}_i) \rvert$$ up to constants. Its heavier tails make a large residual cost in proportion to its size, not its square, so a few outliers cannot dominate the fit as they do under squared error (Gaussian noise).

</details>

## Learn more

- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the parts on parameter estimation — maximum likelihood, then maximum a posteriori with Beta priors.
- [CS229](https://cs229.stanford.edu/main_notes.pdf): the main lecture notes, the probabilistic interpretation of linear regression and the derivation of logistic regression by maximum likelihood.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 8 (When Models Meet Data), section 8.3 on parameter estimation (MLE and MAP).
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 5, sections 5.5 (Maximum Likelihood Estimation) and 5.6 (Bayesian Statistics, including MAP estimation).

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** Maximum likelihood and MAP for a Gaussian, on the body masses of 123 Gentoo penguins. (a) The negative log-likelihood NLL(μ, σ) above its minimum. The minimum sits at the sample mean, 5.076 kg, and at σ̂ = 0.502 kg, the root of the average squared deviation (dividing by n − 1 would give 0.504).

(b) The likelihood of μ after the first 5, 20 and all 123 birds of a random order, with σ held at 0.502 kg. Its width is the standard error σ/√n, 0.225, 0.112 and 0.045 kg: about 25 times more data for about 5 times less uncertainty.

(c) The estimate of μ as birds arrive. The MLE, the running mean, starts 0.22 kg off after one bird and stays inside the band of ±2 standard errors around the final value, which shrinks like 1/√n. The MAP estimate uses a prior N(3.71, 0.44²) fitted to the other two species, which are much lighter. After one bird it is 4.39 kg, after 5 birds 4.81, after 20 birds 5.03, and with all 123 it is 5.061 against the MLE's 5.076: the data swamp the prior.

</div>
