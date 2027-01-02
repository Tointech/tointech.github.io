---
title: Sampling and Monte Carlo
updated: 2027-01-02
order: 6
tags: [probability, sampling]
aliases: [Monte Carlo]
---

> **Why it matters.** Many averages in ML cannot be computed exactly, for example the average error of a model over all possible inputs. But they can be *estimated*: draw random samples and average over those. This is the Monte Carlo method. Training with small random batches of examples uses it, and so does training by trial and error (reinforcement learning). The error shrinks like $$1/\sqrt{n}$$ with the number of samples $$n$$, so you can work out in advance how much more samples will help.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[Gaussian Distribution]] · [[Maximum Likelihood and MAP Estimation]]<br>**Leads to:** [[Stochastic Gradient Descent]] · [[Autoencoders and VAEs]] · [[Policy Gradients]] · [[Decoding and Sampling]]
{: .nb-path}

## Estimating π with random darts

Some quantities are hard to calculate but easy to sample. **Monte Carlo** methods use this: draw many random samples and take an average. The classic example measures the area of a quarter circle, and from it the number π.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/monte-carlo.svg" alt="" width="120" height="84">
<div markdown="1">

**Blind darts.** You throw darts at a square without aiming at all. Can such blind darts measure π? And how many would you need to get 3.14 right?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="darts" data-config='{}'></div>
<figcaption>Press Play. Left: darts land anywhere in the square; blue ones are inside the quarter circle. Right: 4 × (share of blue darts) as the darts pile up. Press “new random darts” for another run.</figcaption>
</figure>

What to notice:

- **Early on, the estimate jumps wildly.** After 10 darts it can be 2.4 or 4.
- **Then it gets closer to π**, and this happens in every new run.
- **Precision is expensive.** The grey band shows how far off the estimate typically is. 100 times more darts make it only 10 times narrower. For a typical error of 0.005, which is two correct decimals, you need about 100,000 darts.

Throw $$n$$ darts into a square with sides of length 1, so that every point is equally likely. Count how many land inside the quarter circle of radius 1 around one corner, that is, at points with $$x^2 + y^2 \le 1$$. A full circle of radius 1 has area $$\pi$$, so the quarter circle has area $$\pi/4$$. The square has area 1, so each dart lands inside with probability $$p = \pi/4 \approx 0.785$$. If $$k$$ of the $$n$$ darts land inside, then $$k/n \approx \pi/4$$. Multiply by 4 to get the estimate, written with a hat:

$$
\hat\pi = 4\,\frac{k}{n} .
$$

One run with $$n = 1000$$ gave $$k = 783$$, so $$\hat\pi = 3.132$$, off by $$0.010$$. How far off should we expect to be? Count each dart as 1 if it is inside and 0 if not, written $$[\text{inside}]$$. Such a yes/no variable has variance $$p(1 - p) = 0.785 \cdot 0.215 = 0.169$$. Since $$\hat\pi$$ is the average of $$4 \cdot [\text{inside}]$$ over all darts, one dart's contribution has standard deviation $$4\sqrt{0.169} = 1.64$$. Averaging $$n$$ independent darts divides that by $$\sqrt{n}$$ ([[Expectation and Variance]]). The result, the typical error of the estimate, is called the **standard error**:

$$
\text{standard error} = \frac{1.64}{\sqrt{1000}} \approx 0.052 .
$$

About 95% of runs with 1000 darts give an answer within two standard errors of π, so between about 3.04 and 3.24. The error of 0.010 in our run was lucky. To get π to three decimals, a standard error of 0.0005, set $$1.64/\sqrt{n} = 0.0005$$ and solve: $$n = (1.64/0.0005)^2 \approx 10^7$$ darts. Monte Carlo is not a good way to compute π, for which there are fast formulas. For many averages in ML there is no formula, and then sampling is often the only way.

<figure class="nb-fig">
<svg viewBox="0 0 560 300" width="560" role="img" aria-label="Running Monte Carlo estimate of pi against the number of points on a log axis, inside a shrinking two-standard-error band">
<polygon class="fm" points="50.0,20.0 55.1,20.0 59.7,20.0 67.9,20.0 71.6,20.0 78.2,20.0 84.1,20.0 89.5,20.0 94.3,20.0 98.7,20.0 104.8,20.0 110.2,20.0 116.6,20.7 121.0,25.6 127.6,32.6 132.3,37.3 137.7,42.5 143.5,47.7 148.8,52.3 154.3,56.8 160.0,61.2 165.7,65.4 170.9,69.1 176.6,72.9 182.2,76.4 187.7,79.7 193.0,82.7 198.5,85.7 204.1,88.6 209.6,91.3 215.2,93.8 220.6,96.2 226.1,98.5 231.7,100.7 237.1,102.8 242.7,104.8 248.2,106.7 253.7,108.4 259.2,110.1 264.7,111.7 270.3,113.2 275.7,114.7 281.2,116.0 286.7,117.3 292.3,118.6 297.7,119.8 303.3,120.9 308.8,121.9 314.3,122.9 319.8,123.9 325.3,124.8 330.8,125.6 336.3,126.5 341.8,127.2 347.3,128.0 352.8,128.7 358.3,129.3 363.8,130.0 369.3,130.6 374.8,131.1 380.3,131.7 385.8,132.2 391.4,132.7 396.9,133.1 402.4,133.6 407.9,134.0 413.4,134.4 418.9,134.8 424.4,135.1 429.9,135.5 435.4,135.8 440.9,136.1 446.4,136.4 451.9,136.6 457.4,136.9 462.9,137.2 468.4,137.4 473.9,137.6 479.4,137.8 484.9,138.0 490.4,138.2 496.0,138.4 501.5,138.6 507.0,138.7 512.5,138.9 518.0,139.0 523.5,139.2 529.0,139.3 534.5,139.4 540.0,139.6 540.0,144.1 534.5,144.2 529.0,144.3 523.5,144.5 518.0,144.6 512.5,144.8 507.0,144.9 501.5,145.1 496.0,145.3 490.4,145.4 484.9,145.6 479.4,145.8 473.9,146.1 468.4,146.3 462.9,146.5 457.4,146.8 451.9,147.0 446.4,147.3 440.9,147.6 435.4,147.9 429.9,148.2 424.4,148.6 418.9,148.9 413.4,149.3 407.9,149.7 402.4,150.1 396.9,150.5 391.4,151.0 385.8,151.5 380.3,152.0 374.8,152.5 369.3,153.1 363.8,153.7 358.3,154.3 352.8,155.0 347.3,155.7 341.8,156.4 336.3,157.2 330.8,158.0 325.3,158.9 319.8,159.8 314.3,160.7 308.8,161.7 303.3,162.8 297.7,163.9 292.3,165.1 286.7,166.3 281.2,167.6 275.7,169.0 270.3,170.4 264.7,172.0 259.2,173.6 253.7,175.2 248.2,177.0 242.7,178.9 237.1,180.9 231.7,182.9 226.1,185.1 220.6,187.4 215.2,189.8 209.6,192.4 204.1,195.1 198.5,198.0 193.0,200.9 187.7,204.0 182.2,207.2 176.6,210.8 170.9,214.6 165.7,218.2 160.0,222.5 154.3,226.9 148.8,231.4 143.5,235.9 137.7,241.2 132.3,246.4 127.6,251.1 121.0,258.1 116.6,260.0 110.2,260.0 104.8,260.0 98.7,260.0 94.3,260.0 89.5,260.0 84.1,260.0 78.2,260.0 71.6,260.0 67.9,260.0 59.7,260.0 55.1,260.0 50.0,260.0"/>
<line class="grid" x1="50.0" y1="20" x2="50.0" y2="260"/>
<text class="ts tc" x="50.0" y="275">10</text>
<line class="grid" x1="172.5" y1="20" x2="172.5" y2="260"/>
<text class="ts tc" x="172.5" y="275">100</text>
<line class="grid" x1="295.0" y1="20" x2="295.0" y2="260"/>
<text class="ts tc" x="295.0" y="275">1,000</text>
<line class="grid" x1="417.5" y1="20" x2="417.5" y2="260"/>
<text class="ts tc" x="417.5" y="275">10,000</text>
<line class="grid" x1="540.0" y1="20" x2="540.0" y2="260"/>
<text class="ts tc" x="540.0" y="275">100,000</text>
<line class="grid" x1="50" y1="216.4" x2="540" y2="216.4"/>
<text class="ts" x="22" y="220.4">2.8</text>
<line class="grid" x1="50" y1="172.7" x2="540" y2="172.7"/>
<text class="ts" x="22" y="176.7">3.0</text>
<line class="grid" x1="50" y1="129.1" x2="540" y2="129.1"/>
<text class="ts" x="22" y="133.1">3.2</text>
<line class="grid" x1="50" y1="85.5" x2="540" y2="85.5"/>
<text class="ts" x="22" y="89.5">3.4</text>
<line class="grid" x1="50" y1="41.8" x2="540" y2="41.8"/>
<text class="ts" x="22" y="45.8">3.6</text>
<line class="ax" x1="50" y1="260" x2="540" y2="260"/>
<line class="c2 dash" x1="50" y1="141.8" x2="540" y2="141.8"/>
<text class="t" x="526" y="135.8">π</text>
<path class="c1 thick" d="M50.0,41.8 L55.1,33.9 L59.7,27.3 L67.9,79.2 L71.6,70.9 L78.2,108.6 L84.1,92.3 L89.5,120.8 L94.3,144.3 L98.7,129.1 L104.8,110.4 L110.2,95.3 L116.6,104.2 L121.0,138.3 L127.6,137.2 L132.3,121.7 L137.7,105.6 L143.5,90.0 L148.8,118.2 L154.3,102.0 L160.0,120.3 L165.7,123.1 L170.9,134.5 L176.6,132.3 L182.2,121.8 L187.7,118.6 L193.0,132.7 L198.5,131.2 L204.1,128.1 L209.6,128.2 L215.2,122.8 L220.6,117.1 L226.1,126.5 L231.7,123.9 L237.1,117.7 L242.7,120.2 L248.2,120.7 L253.7,125.3 L259.2,132.5 L264.7,139.6 L270.3,140.8 L275.7,147.6 L281.2,150.1 L286.7,141.1 L292.3,143.8 L297.7,143.5 L303.3,142.8 L308.8,140.5 L314.3,138.1 L319.8,143.0 L325.3,141.7 L330.8,147.4 L336.3,145.7 L341.8,149.0 L347.3,148.5 L352.8,148.0 L358.3,144.9 L363.8,146.3 L369.3,145.4 L374.8,142.0 L380.3,143.2 L385.8,141.3 L391.4,141.4 L396.9,140.7 L402.4,142.4 L407.9,140.2 L413.4,142.3 L418.9,142.6 L424.4,145.9 L429.9,145.9 L435.4,145.0 L440.9,144.2 L446.4,144.1 L451.9,144.4 L457.4,143.9 L462.9,142.3 L468.4,143.1 L473.9,143.7 L479.4,143.5 L484.9,143.3 L490.4,142.9 L496.0,142.8 L501.5,143.5 L507.0,143.7 L512.5,143.3 L518.0,143.6 L523.5,144.1 L529.0,143.3 L534.5,143.2 L540.0,143.2"/>
<text class="ts tc" x="295" y="292">number of points n (log scale)</text>
<text class="ts" x="380" y="36">shaded: π ± 2·1.64/√n</text>
</svg>
<figcaption>Figure 1. One run of the dart estimate of π as darts accumulate (blue). On the horizontal log axis, equal distances mean equal factors (10, 100, 1,000). The shaded band is π ± 2 standard errors, 2 · 1.64/√n. The estimate wanders a lot early, then settles inside the shrinking band; each factor of 100 in n narrows the band only by a factor of 10. This run ends at 3.132 after 1,000 darts and 3.135 after 100,000.</figcaption>
</figure>

## The Monte Carlo estimator

The dart game is a special case of a general recipe. Suppose you want the average value $$\mu$$ of some function $$f(X)$$, where $$X$$ is random with distribution $$p$$. This is written $$\mu = \mathbb{E}_{X \sim p}[f(X)]$$. Draw independent samples $$x_1, \dots, x_n$$ from $$p$$ and average $$f$$ over them:

$$
\hat\mu_n = \frac{1}{n} \sum_{i=1}^{n} f(x_i) .
$$

(For π: $$X$$ is a uniform point in the square and $$f(X) = 4 \cdot [X \text{ inside}]$$.) It works because of two properties, both from [[Expectation and Variance]].

First, the estimate is right on average, for any number of samples (**unbiased**). Second, its variance is $$\sigma^2/n$$, where $$\sigma^2$$ is the variance of $$f(X)$$ for a single sample. So it gets closer to $$\mu$$ as $$n$$ grows.

<details class="nb-more" markdown="1">
<summary markdown="span">Both properties, proved</summary>

**Unbiased.** By linearity of expectation,

$$
\mathbb{E}[\hat\mu_n] = \frac{1}{n} \sum_{i=1}^{n} \mathbb{E}[f(x_i)] = \frac{1}{n} \cdot n\mu = \mu .
$$

On average the estimate is exactly right, for every $$n$$, even $$n = 1$$.

**Variance shrinks like 1/n.** Let $$\sigma^2 = \mathrm{Var}[f(X)]$$. The samples are independent, so variances add:

$$
\mathrm{Var}[\hat\mu_n] = \frac{1}{n^2} \sum_{i=1}^{n} \mathrm{Var}[f(x_i)] = \frac{n\sigma^2}{n^2} = \frac{\sigma^2}{n} .
$$

</details>

The standard error is the square root of this variance, $$\sigma/\sqrt{n}$$. By the central limit theorem ([[Gaussian Distribution]]), $$\hat\mu_n$$ is approximately Gaussian for large $$n$$. So in about 95% of cases, the true $$\mu$$ lies between $$\hat\mu_n - 2\sigma/\sqrt{n}$$ and $$\hat\mu_n + 2\sigma/\sqrt{n}$$. In practice you do not know $$\sigma$$, so you use the standard deviation of your values $$f(x_1), \dots, f(x_n)$$ instead.

This has two consequences:

- **The error falls slowly.** With 100× more samples the error is only 10× smaller, and halving the error takes 4× the compute. If a different way of sampling makes $$\sigma$$ ten times smaller, that is worth as much as 100 times more samples. Two such methods are explained below: baselines and importance sampling.
- **The number of dimensions does not appear in the error.** Without sampling, you could compute $$f$$ on a regular grid of points. With 10 points per axis, that takes 10 points in one dimension, 100 in two and $$10^{100}$$ in 100 dimensions, which is impossible. The Monte Carlo error is $$\sigma/\sqrt{n}$$ in any dimension. ($$\sigma$$ itself can be larger in high dimensions, so problems there can still be hard.) In ML, $$X$$ is often an image or a text with thousands of numbers, so sampling is used and not grids.

**A mini-batch gradient is a Monte Carlo estimate.** The training loss $$L$$ is the average of the losses $$\ell_i$$ of all training examples $$i$$, so its gradient is the average of their gradients: $$\nabla L = \mathbb{E}_{i \sim \text{uniform}}[\nabla \ell_i]$$, where "uniform" means that every example counts equally. The average over a mini-batch of $$B$$ randomly chosen examples is a Monte Carlo estimate of it: unbiased, with variance $$\sigma^2/B$$ for each entry of the gradient, if the examples are drawn independently. [[Stochastic Gradient Descent]] uses this to discuss noise and batch size.

## How to draw samples

The estimator needs samples from $$p$$. A computer gives you uniform numbers $$U \sim \mathrm{Uniform}(0, 1)$$, numbers between 0 and 1 with none preferred, and samples from other distributions are made from those.

### Inverse-CDF sampling

Suppose you want random waiting times from an exponential distribution ([[Random Variables and Distributions]]), but the computer only gives uniform numbers between 0 and 1. The idea is to read a uniform number $$u$$ as a rank, the share of the distribution that lies below the value we want. $$u = 0.5$$ means "the value with half of the distribution below it", which is the median. $$u = 0.9$$ means "the value with 90% below it".

The cumulative distribution function $$F(x) = P(X \le x)$$ turns a value into its rank, so its inverse $$F^{-1}$$ turns a rank into a value. For the exponential distribution with rate $$\lambda$$ (the average number of events per unit of time), $$F(x) = 1 - e^{-\lambda x}$$. Solving $$u = 1 - e^{-\lambda x}$$ gives

$$
x = -\ln(1 - u)/\lambda .
$$

With $$\lambda = 2$$ and $$u = 0.5$$ this is $$-\ln(0.5)/2 = 0.693/2 \approx 0.347$$. Two more draws:

| Uniform draw $$u$$ | 0.1 | 0.5 | 0.9 |
|---|---|---|---|
| Sample $$x$$ | 0.053 | 0.347 | 1.151 |

The same works for any continuous distribution: $$X = F^{-1}(U)$$ has exactly the distribution with CDF $$F$$. To check it, compute the probability that the sample is at most $$x$$:

$$
P(F^{-1}(U) \le x) = P(U \le F(x)) = F(x) .
$$

The first step applies the increasing function $$F$$ to both sides; the second uses that $$P(U \le a) = a$$ for a uniform $$U$$.

### Sampling the next token

A language model gives a probability to every token in its vocabulary, its list of word pieces. To draw one token, use the discrete version of inverse-CDF sampling: lay the probabilities end to end on $$[0, 1]$$ and see where $$u$$ falls. For tokens (cat, dog, bird) with probabilities $$(0.66, 0.24, 0.10)$$, the cumulative sums are $$(0.66, 0.90, 1.00)$$. A draw $$u = 0.8$$ lands in $$(0.66, 0.90]$$, so the sample is *dog*. Each token is chosen with probability equal to the length of its interval. In practice the probabilities are often changed first, for example by dropping very unlikely tokens ([[Decoding and Sampling]]), and then a token is drawn in exactly this way.

There is a second method that gives the same result. The model first computes a score $$z_k$$ for each token $$k$$, called a logit. Normally the function [[Softmax]] turns these scores into probabilities that add up to 1. The **Gumbel-max trick** skips this step: draw a uniform $$u_k$$ for each token, add the noise $$g_k = -\ln(-\ln u_k)$$ to its score, and choose the token with the largest sum, $$\arg\max_k (z_k + g_k)$$. Each token is then chosen with exactly the probability that softmax would give it.

### Gaussians and the reparameterization trick

For a [[Gaussian]], draw a number $$\varepsilon \sim \mathcal{N}(0, 1)$$ with mean 0 and variance 1. Every numerical library has a function for this. Then set

$$
x = \mu + \sigma \varepsilon .
$$

Scaling by $$\sigma$$ multiplies the variance by $$\sigma^2$$ and shifting by $$\mu$$ moves the mean, so $$x \sim \mathcal{N}(\mu, \sigma^2)$$.

**Why this form matters for learning.** Suppose $$\mu$$ is the output of a network, and training should change $$\mu$$ so that the average of some function $$f(x)$$ gets smaller. You need the derivative of that average with respect to $$\mu$$. If a random generator just hands you the sample $$x = 3.5$$, nothing tells you how $$x$$ would have changed with a different $$\mu$$.

Written as $$x = \mu + \sigma\varepsilon$$, it does. The noise $$\varepsilon$$ is drawn first, without knowing $$\mu$$ or $$\sigma$$, and the two parameters only shift and stretch it. If you raise $$\mu$$ by 0.1 and keep $$\varepsilon$$, the sample moves up by 0.1. This is the **reparameterization trick**.

**An example.** Take $$f(x) = x^2$$, $$\mu = 3$$ and $$\sigma = 1$$. The true average is $$\mathbb{E}[x^2] = \mu^2 + \sigma^2$$ (because the variance is the mean square minus the squared mean), so its derivative with respect to $$\mu$$ is $$2\mu = 6$$. Now estimate this 6 from samples. Raising $$\mu$$ by a little raises $$x$$ by the same amount, so $$x^2$$ changes at the rate $$2x$$. Each sample therefore gives the estimate $$f'(x) = 2x$$:

- $$\varepsilon = 0.5$$ gives $$x = 3.5$$ and the estimate 7;
- $$\varepsilon = -0.5$$ gives $$x = 2.5$$ and the estimate 5.

Their average is 6, the correct value.

**In general**, the distribution of $$\varepsilon$$ does not depend on $$\mu$$ or $$\sigma$$. So the derivative of the average is the average of the derivatives:

$$
\frac{\partial}{\partial \mu}\, \mathbb{E}_{\varepsilon}\big[f(\mu + \sigma\varepsilon)\big] = \mathbb{E}_{\varepsilon}\big[f'(\mu + \sigma\varepsilon)\big],
$$

The right side is an expectation, so we can estimate it by sampling. Even a single sample is right on average. [[Autoencoders and VAEs|VAEs]] are trained in this way: they describe each input by a short random vector, and the derivative of the loss has to pass through that random draw.

## The score-function estimator

Sometimes the samples are not numbers on a continuous scale but separate choices, like words or the moves in a game. You cannot move the word "cat" by 0.1, so the method above does not work. What a parameter does change is the *probability* of each choice, so we differentiate the probability instead.

**An example.** A model answers "yes" with probability $$\theta$$ and "no" with probability $$1 - \theta$$. "Yes" earns a reward of 3 and "no" a reward of 1. The average reward is $$3\theta + 1 \cdot (1 - \theta) = 1 + 2\theta$$, so its derivative with respect to $$\theta$$ is 2. We want to find this 2 from samples alone.

The estimate from one sample is the reward times the derivative of the log-probability of the sampled answer. (The general formula below shows why.) The derivative of $$\log \theta$$ is $$1/\theta$$, and that of $$\log(1 - \theta)$$ is $$-1/(1 - \theta)$$. At $$\theta = 0.5$$:

| Sample | Reward | Derivative of its log-probability | Product |
|---|---|---|---|
| yes | 3 | $$1/\theta = 2$$ | 6 |
| no | 1 | $$-1/(1 - \theta) = -2$$ | −2 |

Each answer comes up half of the time, so the average is $$(6 - 2)/2 = 2$$, the derivative we computed above.

**The general formula.** For a distribution $$p_\theta$$ with parameters $$\theta$$ and a reward $$f(x)$$, where $$\nabla_\theta$$ is the gradient with respect to $$\theta$$:

$$
\nabla_\theta\, \mathbb{E}_{x \sim p_\theta}[f(x)] = \sum_x f(x)\, \nabla_\theta p_\theta(x) = \sum_x f(x)\, p_\theta(x)\, \nabla_\theta \log p_\theta(x) = \mathbb{E}_{x \sim p_\theta}\big[f(x)\, \nabla_\theta \log p_\theta(x)\big] .
$$

The middle step uses $$\nabla p = p\, \nabla \log p$$, which is the rule $$(\log p)' = p'/p$$ solved for $$p'$$. After this step the sum has the form "probability times something", so it is again an expectation under $$p_\theta$$, and we can estimate it by sampling. This method is called **REINFORCE**. It is the core of [[Policy Gradients]], which train a program by rewarding good actions, and it is also used to train language models with rewards for good answers. The vector $$\nabla_\theta \log p_\theta(x)$$ is called the **score**.

**The variance is high.** REINFORCE works for any reward $$f$$, even one that has no derivative, such as "1 if the answer is correct, else 0". But single estimates can be far off: in the example they are 6 and −2, while the true value is 2. A common remedy is to subtract a **baseline** $$b$$ from the reward and use $$(f(x) - b)$$. With $$b = 2$$, the average reward in the example, the two products become $$(3 - 2) \cdot 2 = 2$$ and $$(1 - 2) \cdot (-2) = 2$$. Both are now exactly right, and the variance is 0. In real problems with more than two outcomes some noise remains, but a baseline close to the average reward usually reduces it.

Subtracting $$b$$ does not change the average of the estimate. It subtracts $$b$$ times the score, and the score is zero on average, because the probabilities always add up to 1: $$\mathbb{E}[\nabla_\theta \log p_\theta] = \nabla_\theta \sum_x p_\theta(x) = \nabla_\theta 1 = 0$$.

## Importance sampling

Sometimes you cannot sample from $$p$$. Or you can, but almost all samples are useless, because $$f$$ is 0 except for very rare values. Sample from an easier distribution $$q$$ instead, called the **proposal**, and correct for it with weights. If $$q$$ produces a value five times as often as $$p$$ would, count each of those samples with weight $$1/5$$. In general the weight of a value is $$w(x) = p(x)/q(x)$$:

$$
\mathbb{E}_{p}[f(X)] = \sum_x p(x) f(x) = \sum_x q(x)\, \frac{p(x)}{q(x)}\, f(x) = \mathbb{E}_{q}\big[w(X) f(X)\big], \qquad w(x) = \frac{p(x)}{q(x)} .
$$

(The same holds with integrals.) This needs $$q(x) > 0$$ wherever $$p(x) f(x) \neq 0$$, otherwise some values that matter are never drawn. The right side is an expectation under $$q$$, so draw $$x_i$$ from $$q$$ and use the average $$\frac1n \sum_i w(x_i) f(x_i)$$. It is unbiased.

### A rare event

Estimate $$P(X > 4)$$ for $$X \sim \mathcal{N}(0, 1)$$. Here $$f(x)$$ is 1 if $$x > 4$$ and 0 otherwise. The true value is $$3.17 \times 10^{-5}$$, about 1 in 32,000. Plain Monte Carlo with $$n = 10{,}000$$ samples gets $$10{,}000 \cdot 3.17 \times 10^{-5} \approx 0.3$$ samples above 4 on average, so most runs see none and report 0. The standard error divided by the true value is about $$1/\sqrt{0.317} \approx 1.8$$, or 180%.

Now sample from $$q = \mathcal{N}(4, 1)$$, which puts half its samples past 4. The weight is the ratio of the two Gaussian densities. The factors in front are equal and cancel, and in the exponent $$-x^2/2 + (x - 4)^2/2 = -4x + 8$$:

$$
w(x) = \frac{e^{-x^2/2}}{e^{-(x - 4)^2/2}} = e^{-4x + 8} .
$$

A sample at $$x = 4.5$$, for example, counts only $$e^{-10} \approx 0.00005$$. With the same 10,000 samples, the relative standard error drops from 180% to about 2%. The variance, its square, becomes several thousand times smaller, only because the samples fall where $$f$$ is not 0.

### When it goes wrong

Importance sampling fails when $$q$$ is small in a place where $$p\,\lvert f \rvert$$ is large. Samples rarely land there, but when one does, its weight $$p/q$$ is very large. The estimate then looks stable for a long time and jumps when such a heavy sample arrives. The variance depends on $$\mathbb{E}_q[w^2 f^2]$$, which can even be infinite.

Two rules help to choose $$q$$. Far from the centre, in the tails, $$q$$ should not fall faster than $$p$$, because there the weights $$p/q$$ would become very large. And $$q$$ should be large where $$p\,\lvert f \rvert$$ is large. The smallest variance is reached when $$q$$ is proportional to $$p\,\lvert f \rvert$$.

To check a set of samples, look at how unequal the weights are. The **effective sample size**

$$
\frac{(\sum_i w_i)^2}{\sum_i w_i^2}
$$

tells you roughly how many samples drawn directly from $$p$$ your weighted set is worth. With 100 weights of 1 it is $$100^2/100 = 100$$. If one weight is far larger than all the others, it is close to 1, because then this one sample decides the result.

This number does not look at $$f$$. It says how well samples from $$q$$ can replace samples from $$p$$ for any question. In the rare-event example, $$q$$ hardly ever samples near 0, where $$p$$ has most of its probability, so the effective sample size is only about 10 out of 10,000. For the question "how likely is $$X > 4$$?" this does no harm, and the estimate is good to 2%. To judge the estimate for one particular $$f$$, use $$w_i \lvert f(x_i) \rvert$$ in place of $$w_i$$, which gives about 1,800 there.

Sometimes you know $$p$$ only up to a constant: $$p = \tilde p / Z$$, where you can compute $$\tilde p$$ but not the number $$Z$$ that makes the total 1. Then compute the weights $$w_i$$ from $$\tilde p$$ and divide each by their sum, $$w_i / \sum_j w_j$$ (**self-normalized** weights). $$Z$$ cancels. The price is a small bias, which shrinks as $$n$$ grows. Here $$q$$ has to cover all of $$p$$, not only the part where $$f$$ is not 0, because the average weight is now an estimate of $$Z$$.

Importance weights are also used in reinforcement learning, where a program, for example one that plays a game, learns from rewards. Its **policy** $$\pi(a \mid s)$$ gives the probability of action $$a$$ in situation $$s$$. To improve a new policy with games that were played by an old one, each action is weighted with the ratio $$\pi_{\text{new}}(a \mid s) / \pi_{\text{old}}(a \mid s)$$. If the two policies differ too much, a few weights become very large and the estimate is unreliable. A common algorithm called PPO therefore clips this ratio: once it leaves a small range around 1, the objective stops rewarding any further change.

## Markov chain Monte Carlo

Take again a distribution known only up to a constant, $$p(x) = \tilde p(x)/Z$$. The typical case is the posterior in [[Bayes' Theorem]], $$p(\theta \mid \mathcal{D}) \propto p(\mathcal{D} \mid \theta)\, p(\theta)$$: likelihood times prior is easy to compute, but the evidence, which plays the role of $$Z$$, is not. You cannot sample from such a $$p$$ directly, but you can still compare two points, because $$Z$$ cancels in the ratio $$p(x')/p(x) = \tilde p(x')/\tilde p(x)$$.

**Markov chain Monte Carlo** (MCMC) uses these ratios to build a random walk. Where $$p$$ is twice as high, the walk spends twice as much time in the long run. The points it visits are the samples.

**The simplest version.** From the current point, propose a random step that is equally likely in both directions. If the new point has a higher $$\tilde p$$, go there. If it is lower, go there only with probability equal to the ratio, and otherwise stay.

Take two points with $$\tilde p(x) = 2$$ and $$\tilde p(x') = 1$$. Proposed moves from $$x$$ down to $$x'$$ are accepted half of the time, because the ratio is 1/2. Proposed moves back up are always accepted. So the walk leaves $$x'$$ twice as easily as it leaves $$x$$. In the long run it spends twice as much time at $$x$$, and $$p(x)$$ is indeed twice $$p(x')$$.

**The general version.** The **Metropolis–Hastings** algorithm also allows proposals that favour some directions, and corrects for that. $$q(x' \mid x)$$ is the probability of proposing $$x'$$ when the walk is at $$x$$. From the current point $$x$$:

1. Propose $$x' \sim q(x' \mid x)$$, e.g. $$x' = x + 0.5\,\varepsilon$$ with Gaussian $$\varepsilon$$.
2. Compute the acceptance probability

   $$
   a = \min\left(1,\ \frac{\tilde p(x')\, q(x \mid x')}{\tilde p(x)\, q(x' \mid x)}\right) .
   $$

3. With probability $$a$$ move to $$x'$$; otherwise stay at $$x$$ (and count $$x$$ again).

If a step from $$x$$ to $$x'$$ is proposed as often as one from $$x'$$ to $$x$$ (a symmetric proposal), the two $$q$$ terms cancel, and this is the simple version above.

**Why it works.** Let $$T(x \to x')$$ be the probability that the walk, standing at $$x$$, moves to $$x'$$. The acceptance rule makes the traffic between any two points equal in both directions, which is called **detailed balance**:

$$
p(x)\, T(x \to x') = p(x')\, T(x' \to x) .
$$

Imagine many walkers spread out according to $$p$$. In one step, as many move from $$x$$ to $$x'$$ as from $$x'$$ to $$x$$, so the distribution of the walkers stays $$p$$.

This method has two costs. Each point is close to the one before, so the samples are correlated, and $$n$$ of them are worth fewer than $$n$$ independent samples. In $$\sigma/\sqrt{n}$$ you have to use this smaller number, the effective $$n$$. And the first points still depend on where the walk started, so they are usually thrown away. This first part is called the **burn-in**.

In many dimensions a random step almost always leads to a less likely point, so the walk has to take very small steps and moves slowly. Better methods use the gradient $$\nabla \log \tilde p$$, which points towards more likely regions. Langevin dynamics, for example, takes a step along this gradient and adds some noise. Hamiltonian Monte Carlo also uses the gradient. [[Diffusion Models]] generate images with a loop of steps similar to Langevin dynamics.

Figure 2 tests three claims of this note by simulation: the $$1/\sqrt{n}$$ rule, the smaller variance of importance sampling for the rare event, and the cost of correlated MCMC samples.

<figure class="nb-fig">
<img src="/assets/img/notebook/monte-carlo-error-and-sampling.png" alt="Three panels. a: log-log plot of the root-mean-square error of the dart estimate of pi against the number of darts from 10 to 100,000; the measured points lie on the line 1.64 over root n, fitted slope minus 0.502. b: bar chart of 2,000 estimates of P(X greater than 4) from 10,000 samples each; plain Monte Carlo returns 0 in 74% of runs, 10 to the minus 4 in 22%, 2 times 10 to the minus 4 in 4% and 3 times 10 to the minus 4 in 0.4%, while every importance-sampling run lands within 0.24 times 10 to the minus 5 of the true 3.17 times 10 to the minus 5. c: traces of two Metropolis-Hastings chains on a two-bump density; with step 2.5 the chain jumps between the bumps near minus 2 and plus 2 constantly, while with step 0.2 it stays near minus 2 for all 1,500 steps shown." loading="lazy">
<figcaption>Figure 2. Monte Carlo error, measured. (a) The error measured over 2,000 repeated games follows the line 1.64/√n. (b) A rare event, estimated 2,000 times: plain sampling answers 0 in 74% of the runs, while every importance-sampling estimate is within 8% of the true value. (c) A random walk between two bumps: steps that are too small stay stuck at the first bump. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Figure drawn for this notebook (simulation).</span></figcaption>
</figure>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">The quantity $$f(X)$$ has standard deviation 2. How many independent samples do you need for a Monte Carlo standard error of 0.01, and how many for 0.001?</summary>

The standard error is $$\sigma/\sqrt{n}$$, so $$n = (\sigma / \text{error})^2$$: $$(2/0.01)^2 = 40{,}000$$ samples, and $$(2/0.001)^2 = 4{,}000{,}000$$ for one more decimal. Ten times less error costs a hundred times more samples.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Turn the uniform draw $$u = 0.75$$ into a sample from the exponential distribution with rate $$\lambda = 0.5$$.</summary>

Invert $$F(x) = 1 - e^{-\lambda x}$$: $$x = -\ln(1 - u)/\lambda = -\ln(0.25)/0.5 = 1.386/0.5 \approx 2.77$$. Since $$F(2.77) = 0.75$$, 75% of the distribution lies below this value, which is called the 75th percentile (see [Inverse-CDF sampling](#inverse-cdf-sampling)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A neural network outputs $$\mu$$ and $$\sigma$$, and a sample $$x \sim \mathcal{N}(\mu, \sigma^2)$$ is used in the loss. Why write the sample as $$\mu + \sigma\varepsilon$$ with $$\varepsilon \sim \mathcal{N}(0, 1)$$ instead of drawing it directly?</summary>

A sample drawn directly from $$\mathcal{N}(\mu, \sigma^2)$$ is just a number from a random number generator. Nothing says how it would change with $$\mu$$ and $$\sigma$$, so there is no derivative to train the network with. In $$\mu + \sigma\varepsilon$$ the randomness sits in $$\varepsilon$$, which does not depend on the parameters. The sample then has the derivative 1 with respect to $$\mu$$ and $$\varepsilon$$ with respect to $$\sigma$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Four importance-sampling samples have weights 1, 1, 1 and 7. What is their effective sample size, and what does it tell you?</summary>

$$(\sum_i w_i)^2 / \sum_i w_i^2 = 10^2 / (1 + 1 + 1 + 49) = 100/52 \approx 1.9$$. The four samples are worth about two independent ones, because one heavy sample holds 7/10 of the total weight. A small effective sample size warns that the proposal $$q$$ is far from $$p$$: in some places $$p$$ is large and $$q$$ is small.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A Metropolis–Hastings chain accepts 95% of its proposals. Is that a sign that it is sampling well?</summary>

No. A very high acceptance rate usually means the proposal steps are tiny: almost every move is accepted, but the chain barely moves, its samples are strongly correlated, and it may never reach other regions of high probability. In Figure 2c the chain with 90% acceptance has an effective sample size of about 4 in 5,000 steps; the one with 37% has about 311.

</details>

## Learn more

- [Deep Learning book](https://www.deeplearningbook.org/): ch. 17 (Monte Carlo Methods), sampling, importance sampling and Markov chain Monte Carlo.
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the parts on sampling and simulation, and the central limit theorem behind the $$1/\sqrt{n}$$ error.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): the Monte Carlo inference chapters of book 2.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Monte Carlo error, measured. (a) The root-mean-square error (the square root of the average squared error) of the dart estimate of π over 2,000 independent runs at each n. The points sit on the predicted 1.64/√n (at n = 1,000 the measured error is 0.052, as computed above); a fitted line has slope −0.502 on the log-log axes.

(b) The rare event P(X > 4) = 3.17 × 10⁻⁵, estimated 2,000 times with 10,000 samples each. Plain Monte Carlo can only return a multiple of 10⁻⁴: it says 0 in 74% of runs and overshoots threefold in most of the rest, a relative standard deviation of 176%. Importance sampling from N(4, 1) has a relative standard deviation of 2.2%, a variance about 6,600 times smaller, and no run is off by more than 0.24 × 10⁻⁵.

(c) Metropolis–Hastings on a density with 30% of its mass near −2 and 70% near +2, both chains started at −2. With Gaussian proposal steps of standard deviation 2.5, 37% of proposals are accepted and the chain hops between the bumps; over 5,000 steps its effective sample size is about 311. With steps of 0.2, 90% are accepted, yet the chain creeps around the first bump for the 1,500 steps shown, and its 5,000 steps are worth about 4 independent samples. A high acceptance rate is not a sign of a good sampler.

</div>
