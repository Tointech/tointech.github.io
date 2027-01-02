---
title: Maximum Likelihood and MAP Estimation
updated: 2027-01-02
order: 5
tags: [probability, statistics]
aliases: [Maximum Likelihood Estimation, MLE, Maximum Likelihood, MAP, MAP Estimation]
---

> **Why it matters.** To train a model, we need a loss, a number that says how badly the model fits the data. Most common losses come from one idea, maximum likelihood: pick the parameters that make the observed data most probable. The squared error is one example, and the loss used to train language models is another. If you also have a belief about the parameters before seeing the data, you can add it. This is called MAP estimation, and it leads to penalties on large weights.

**Builds on:** [[Random Variables and Distributions]] · [[Derivatives]] · [[Gaussian Distribution]] · [[Bayes' Theorem]]<br>**Leads to:** [[Loss Functions]] · [[Regularization]] · [[Logistic Regression]] · [[Linear Regression]] · [[Cross-Entropy and KL Divergence]]
{: .nb-path}

## Which parameter makes the data most probable?

You flip a coin 10 times and get 7 heads. What is the coin's probability of heads? Call it $$\theta$$ (theta). Most people would say 0.7. Maximum likelihood is a method that gives this answer and also works for models where you cannot guess it. Try every possible value of $$\theta$$, ask "if the coin had this $$\theta$$, how probable would my exact data be?", and pick the value for which the answer is largest.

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

- **A fair coin can do it.** For one fixed order of 7 heads and 3 tails, the probability is 0.5 multiplied by itself 10 times, about 0.00098.
- **The coin with θ = 0.7 does it 2.3 times more often**, with probability 0.00222. For every other coin the probability is lower.
- **The hill is wide.** With θ = 0.6 or 0.8 the probability is still 81% or 76% of the highest value. Raise the number of flips n and keep the share of heads k/n at 0.7: the hill gets narrower.

## The likelihood and the negative log-likelihood

A model $$p(x \mid \theta)$$ assigns probabilities to data, given parameters $$\theta$$. Suppose the data $$x_1, \dots, x_n$$ are independent draws from the same distribution ("i.i.d."), like repeated flips of one coin. Their probabilities then multiply. Two heads and one tail, for example, have probability $$\theta \cdot \theta \cdot (1 - \theta)$$. The **likelihood** $$L(\theta)$$ is the probability of the whole dataset, viewed as a function of $$\theta$$. ($$\prod$$ means "multiply all of these".) The **maximum likelihood estimate (MLE)**, written $$\hat\theta$$ with a hat to mark an estimate, is the $$\theta$$ for which $$L(\theta)$$ is largest. $$\arg\max_\theta$$ stands for "the $$\theta$$ that gives the largest value":

$$
L(\theta) = \prod_{i=1}^{n} p(x_i \mid \theta), \qquad
\hat\theta_{\text{MLE}} = \arg\max_\theta L(\theta).
$$

A product of many small numbers is awkward. It is hard to differentiate, and it soon gets so small that a computer rounds it to 0. So we take the logarithm, which turns the product into a sum. The log grows when its input grows, so the best $$\theta$$ stays the same. Training is usually written as making something *small*, so we also change the sign. The result is the **negative log-likelihood (NLL)**, and $$\arg\min_\theta$$ is the $$\theta$$ that makes it smallest:

$$
\hat\theta_{\text{MLE}} = \arg\min_\theta \; -\sum_{i=1}^{n} \log p(x_i \mid \theta).
$$

For simple models, set the [[Derivatives|derivative]] to zero and solve for $$\theta$$. For a neural network this equation cannot be solved directly. Then start from some $$\theta$$ and lower the NLL in many small steps, a method called [[Gradient Descent]]. Most neural networks are trained in this way.

In code, always work with logs. The probability of one fixed sequence of 10,000 fair flips is $$0.5^{10\,000}$$, which a computer stores as 0. Its log, $$10\,000 \log 0.5 \approx -6931.5$$, is no problem.

The likelihood is **not** a probability distribution over $$\theta$$. For 7 heads and 3 tails, the area under the curve $$L(\theta)$$ from 0 to 1 is only about 0.00076, not 1. So "the likelihood of $$\theta = 0.7$$" is not "the probability that $$\theta = 0.7$$". Turning it into one requires a prior (see the MAP section below).

Switch on “log-likelihood” in the figure above to see the shape of this loss.

## The MLE for a coin

Data: 7 heads, 3 tails. Model: each flip is heads with probability $$\theta$$ and tails with probability $$1 - \theta$$ (a Bernoulli distribution).

1. Likelihood: $$L(\theta) = \theta^7 (1 - \theta)^3$$. This is the probability of the flips in the order in which they came. Counting all orders would multiply it by $$\binom{10}{7} = 120$$ for every $$\theta$$, which does not move the maximum.
2. Compare: $$L(0.5) = 0.5^{10} \approx 0.000977$$ and $$L(0.7) = 0.7^7 \cdot 0.3^3 \approx 0.0824 \cdot 0.027 \approx 0.00222$$.
3. Log-likelihood, using $$\log(ab) = \log a + \log b$$: $$\ell(\theta) = 7 \log \theta + 3 \log(1 - \theta)$$. So $$\ell(0.7) \approx -6.11$$ and $$\ell(0.5) \approx -6.93$$ (natural logs).
4. Derivative, set to zero to find the top: $$\ell'(\theta) = \frac{7}{\theta} - \frac{3}{1 - \theta} = 0 \;\Rightarrow\; 7(1 - \theta) = 3\theta \;\Rightarrow\; \hat\theta = 0.7$$.

In general, $$\hat\theta = k / n$$ for $$k$$ heads in $$n$$ flips: the MLE is the share of heads in the data.

## How sure is the estimate?

In the animation the likelihood curve gets narrower as $$n$$ grows. The width of the peak shows how uncertain the estimate is. A narrow peak means that only a few values of $$\theta$$ explain the data well. A wide one means that many coins are still possible.

Flip the same coin 10 times again, and you will get a slightly different $$\hat\theta$$. The **standard error** is the standard deviation of the estimate over such repetitions, so it is the typical size of the error. For the coin it is

$$
\text{standard error} \approx \sqrt{\frac{\hat\theta (1 - \hat\theta)}{n}} .
$$

| Data | $$\hat\theta$$ | Standard error |
|---|---|---|
| 7 heads in 10 flips | 0.7 | $$\sqrt{0.7 \cdot 0.3/10} = \sqrt{0.21/10} \approx 0.145$$ |
| 700 heads in 1000 flips | 0.7 | $$\sqrt{0.21/1000} \approx 0.0145$$ |

With 10 flips, the data fit anything from about 0.4 to 0.9: at these two values the likelihood is still 16% and 22% of its highest value. A standard error 10 times smaller costs 100 times more data, because of the same $$1/\sqrt{n}$$ rule as in [[Expectation and Variance]].

**Where the formula comes from.** A narrow peak bends sharply at the top and a wide one bends gently. The second derivative measures this bending, called the **curvature**. At a peak it is negative, and the more sharply the curve bends, the larger it is in size.

1. For the coin, the second derivative of the log-likelihood is

   $$
   \ell''(\theta) = -\frac{k}{\theta^2} - \frac{n - k}{(1 - \theta)^2} .
   $$

2. At the top, $$k = n\hat\theta$$ and $$n - k = n(1 - \hat\theta)$$. Insert this: $$-\frac{n}{\hat\theta} - \frac{n}{1 - \hat\theta} = -\frac{n}{\hat\theta (1 - \hat\theta)}$$. So the size of the curvature grows in proportion to $$n$$.
3. Near its peak the log-likelihood is roughly a parabola, so the likelihood is roughly a Gaussian bell. The log of a Gaussian with standard deviation $$s$$ is $$-(\theta - \hat\theta)^2/(2s^2)$$ plus a constant, and its second derivative is $$-1/s^2$$. Setting this equal to $$\ell''(\hat\theta)$$ gives $$s = 1/\sqrt{-\ell''(\hat\theta)}$$, which is the formula above.

With only 10 flips, the parabola is a rough approximation. Two standard errors above 0.7 would reach $$0.7 + 2 \cdot 0.145 = 0.99$$. But a coin that lands heads 99% of the time would almost never show 3 tails in 10 flips.

(The size of the curvature that one example gives on average is called the **Fisher information**. For the coin it is $$1/\big(\theta(1 - \theta)\big)$$.)

## The MLE for a Gaussian

Data: the three numbers 2, 4 and 6. Model: a Gaussian $$\mathcal{N}(\mu, \sigma^2)$$ whose mean and variance are both unknown. Write $$v = \sigma^2$$ for the variance to keep the formulas short. From the density in [[Gaussian Distribution]], one point has $$-\log p(x_i) = \frac{(x_i - \mu)^2}{2v} + \frac12 \log(2\pi v)$$, so the NLL of $$n$$ points is

$$
\mathrm{NLL}(\mu, v) = \frac{1}{2v} \sum_{i=1}^n (x_i - \mu)^2 + \frac{n}{2} \log(2\pi v) .
$$

Think of sliding the bell curve sideways until it fits the data best. The calculation shows that the best centre is the average of the data.

**The mean.** Only the first term contains $$\mu$$. Set its derivative to zero ($$\partial$$ means the derivative with respect to $$\mu$$ while $$v$$ is held fixed):

$$
\frac{\partial\, \mathrm{NLL}}{\partial \mu} = -\frac{1}{v} \sum_i (x_i - \mu) = 0
\;\Rightarrow\; \sum_i x_i = n\mu
\;\Rightarrow\; \hat\mu = \frac1n \sum_i x_i .
$$

Here $$\hat\mu = (2 + 4 + 6)/3 = 4$$. The variance $$v$$ dropped out. Whatever the noise level, the best $$\mu$$ is the one that minimizes $$\sum_i (x_i - \mu)^2$$, the **squared error**. So if you assume Gaussian noise, maximum likelihood tells you to minimize the squared error. This is one reason why it is the usual loss for models that predict a number.

**The variance.** Now widen or narrow the bell. The best variance is the average squared distance of the data from that centre.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: do the same for the variance</summary>

Differentiate with respect to $$v$$, set to zero, and multiply through by $$2v^2$$:

$$
\frac{\partial\, \mathrm{NLL}}{\partial v} = -\frac{1}{2v^2} \sum_i (x_i - \hat\mu)^2 + \frac{n}{2v} = 0
\;\Rightarrow\; -\sum_i (x_i - \hat\mu)^2 + n v = 0
\;\Rightarrow\; \hat v = \frac1n \sum_i (x_i - \hat\mu)^2 .
$$

</details>

Here $$\hat\sigma^2 = \big((2-4)^2 + (4-4)^2 + (6-4)^2\big)/3 = (4 + 0 + 4)/3 \approx 2.67$$. In the NLL, a larger $$v$$ makes the squared-error term smaller but the term with $$\log v$$ larger. The best $$v$$ is where the two balance.

The MLE divides by $$n$$, not $$n - 1$$, so on average it gives only $$(n-1)/n$$ times the true variance (derived in [[Expectation and Variance]]). The estimate without this error divides by 2 here and gives $$8/2 = 4$$. So a maximum likelihood estimate need not be right on average for a small sample. With more and more data it does approach the true parameters, under fairly general conditions, if the data really come from a model of the assumed kind. If they do not, it approaches the model that is closest to the true distribution, measured by the KL divergence ([[Cross-Entropy and KL Divergence]]). For a Gaussian model, that is the Gaussian with the true mean and variance.

## Where loss functions come from

In supervised learning, every training example is an input $$\mathbf{x}$$, such as an email, with the correct answer $$y$$, called its label, such as "spam". The model sees $$\mathbf{x}$$ and gives a probability to each possible label. Maximum likelihood then asks: how probable are the true labels according to the model?

Take a spam filter and three emails. For each one, the filter gives a probability that it is spam:

| Email | Predicted P(spam) | True label | Probability given to the true label | $$-\log$$ of it |
|---|---|---|---|---|
| 1 | 0.9 | spam | 0.9 | 0.105 |
| 2 | 0.2 | not spam | 0.8 | 0.223 |
| 3 | 0.6 | spam | 0.6 | 0.511 |

Email 2 is not spam, so the filter gave its true label the probability $$1 - 0.2 = 0.8$$. The likelihood of the three labels is $$0.9 \cdot 0.8 \cdot 0.6 = 0.432$$. The NLL is the sum of the last column, 0.839. Training changes the filter to make this sum smaller, so this sum is the loss.

In general, a model $$p(y \mid \mathbf{x}, \theta)$$ is trained by minimizing the same sum over all $$n$$ training examples. It is called the **conditional NLL**, because each probability is conditional on the input:

$$
-\sum_{i=1}^n \log p(y_i \mid \mathbf{x}_i, \theta) .
$$

The model does not have to say how probable the emails themselves are. By the product rule, $$p(\mathbf{x}, y) = p(\mathbf{x})\, p(y \mid \mathbf{x}, \theta)$$, and $$p(\mathbf{x})$$ does not depend on $$\theta$$, so it does not change which $$\theta$$ is best.

Different assumptions about $$p(y \mid \mathbf{x})$$ give different losses. Each loss below is explained in a later note. Here it is enough to see that they all come from the same formula. $$f_\theta(\mathbf{x})$$ is the number the model predicts, and "const" stands for terms that do not depend on $$\theta$$ and so do not change the best $$\theta$$.

- **Gaussian noise → squared error.** $$y = f_\theta(\mathbf{x}) + \varepsilon$$ with $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$ means $$p(y \mid \mathbf{x}) = \mathcal{N}(f_\theta(\mathbf{x}), \sigma^2)$$. Replace $$\mu$$ by $$f_\theta(\mathbf{x}_i)$$ in the derivation above: the NLL is $$\frac{1}{2\sigma^2} \sum_i (y_i - f_\theta(\mathbf{x}_i))^2 + \text{const}$$. Up to a constant factor this is the mean squared error, the loss of [[Linear Regression]].
- **Laplace noise → absolute error.** The Laplace distribution has a sharp peak, and its density falls with the distance from the centre, not with the squared distance. Here $$b$$ sets its width. With $$p(y \mid \mathbf{x}) \propto \exp(-\lvert y - f_\theta(\mathbf{x}) \rvert / b)$$, the NLL is $$\frac1b \sum_i \lvert y_i - f_\theta(\mathbf{x}_i) \rvert + \text{const}$$. This is also called the L1 loss. Large errors are less surprising under this noise than under Gaussian noise, and they cost less: an error of 10 costs 10 times as much as an error of 1, not 100 times. So a few extreme data points (outliers) influence the fit less.
- **Bernoulli → binary cross-entropy.** For $$y \in \{0, 1\}$$ with predicted $$\hat y = P(y = 1 \mid \mathbf{x})$$, the probability of the observed label is $$\hat y^{\,y} (1 - \hat y)^{1 - y}$$ (it picks $$\hat y$$ when $$y = 1$$ and $$1 - \hat y$$ when $$y = 0$$). Its negative log is $$-\big[y \log \hat y + (1 - y) \log (1 - \hat y)\big]$$, the loss of [[Logistic Regression]].
- **Categorical → cross-entropy.** For $$K$$ classes, the model computes a list of scores $$\mathbf{z}$$, and the function [[Softmax]] turns them into probabilities $$\mathbf{q} = \operatorname{softmax}(\mathbf{z})$$ that add up to 1. The NLL of the true label $$y$$ is $$-\log q_y$$, where $$q_y$$ is the probability given to that label.
- **Sequences → next-token loss.** A [[Language Models|language model]] splits the probability of a text of $$T$$ tokens with the chain rule, $$p(x_1, \dots, x_T) = \prod_t p(x_t \mid x_{<t})$$, where $$x_{<t}$$ means all tokens before the $$t$$-th. The log turns the product into a sum, so the NLL of the text is the sum of $$-\log p$$ over its tokens.

Why is maximizing likelihood a sensible goal at all? The average NLL over the data is called the cross-entropy between the data and the model. It is smallest when the model gives every outcome the same probability as it has in the data. So maximum likelihood pulls the model's distribution towards the distribution of the data. [[Cross-Entropy and KL Divergence]] derives this.

## Adding a prior with MAP

MLE uses only the data, which goes wrong when there are few: three heads in three flips give $$\hat\theta = 1$$, a model that says tails can never happen. **Maximum a posteriori (MAP)** estimation also uses a prior $$p(\theta)$$, which says how plausible each $$\theta$$ is before seeing the data. It picks the $$\theta$$ with the largest posterior, the probability after seeing the data $$\mathcal{D}$$. By [[Bayes' Theorem]], the posterior is proportional to likelihood times prior:

$$
\hat\theta_{\text{MAP}} = \arg\max_\theta \; p(\theta \mid \mathcal{D}) = \arg\max_\theta \; p(\mathcal{D} \mid \theta)\, p(\theta).
$$

(The denominator in Bayes' theorem, $$p(\mathcal{D})$$, does not depend on $$\theta$$, so we can leave it out.) After taking the negative log, MAP is the NLL plus one extra term:

$$
\hat\theta_{\text{MAP}} = \arg\min_\theta \; \Big[ -\sum_{i=1}^{n} \log p(x_i \mid \theta) \; - \; \log p(\theta) \Big].
$$

The extra term $$-\log p(\theta)$$ is large when the prior gives $$\theta$$ a small probability. So it is a penalty on parameters that seemed unlikely beforehand. A penalty added to a loss in this way is called a **regularizer**.

### A Beta prior on the coin

The Beta prior from [[Bayes' Theorem]], $$\text{Beta}(\alpha, \beta) \propto \theta^{\alpha - 1}(1 - \theta)^{\beta - 1}$$, has the same form as the likelihood $$\theta^k (1 - \theta)^{n - k}$$. It acts as if you had already seen $$\alpha - 1$$ heads and $$\beta - 1$$ tails. (In that note the same prior counts as $$\alpha + \beta$$ observations. There we looked at the mean of the posterior, here at its peak, and the two are not at the same place.) Multiplying by $$\theta^k (1 - \theta)^{n - k}$$ gives the posterior $$\text{Beta}(k + \alpha,\ n - k + \beta)$$, whose peak is

$$
\hat\theta_{\text{MAP}} = \frac{k + \alpha - 1}{n + \alpha + \beta - 2}.
$$

With $$\text{Beta}(2, 2)$$ and 3 heads in 3 flips, $$\hat\theta_{\text{MAP}} = (3 + 1)/(3 + 2) = 4/5$$. The prior has added one imaginary head and one imaginary tail. This is known as add-one (or Laplace) smoothing. With 7 heads in 10 it gives $$8/12 \approx 0.667$$, and with 700 in 1000 it gives $$701/1002 \approx 0.6996$$, almost the MLE of 0.7. The more real data there are, the less the two imaginary flips matter.

<figure class="nb-fig">
<div class="nb-widget" data-widget="likelihood" data-config='{"n":3,"k":3,"prior":true,"alpha":2,"beta":2}'></div>
<figcaption>Try it: 3 heads in 3 flips. The likelihood (blue) peaks at θ = 1; the Beta(2, 2) prior (green) pulls the posterior Beta(5, 2) (orange) back to a MAP estimate of 4/5. Raise n and k together, and the MAP estimate moves towards the MLE. Raise α and β together, and it stays near 0.5 until there are more data.</figcaption>
</figure>

MAP is still a **point estimate**: it keeps the peak of the posterior and throws away its width. A fully Bayesian answer keeps the whole posterior. For the coin with 3 heads in 3 flips this is $$\text{Beta}(2 + 3,\ 2 + 0) = \text{Beta}(5, 2)$$. Its mean is $$5/7 \approx 0.71$$, and its width says how unsure we still are.

You choose the prior yourself. With little data, the MAP estimate depends mostly on that choice. When you report such an estimate, say so, and do not present it as something the data showed.

Figure 1 applies three parts of this note to real measurements, the body masses of Gentoo penguins: the MLE for a Gaussian, the width of the likelihood, and MAP.

For MAP we need a prior on the mean $$\mu$$. The figure uses a Gaussian $$\mathcal{N}(\mu_0, \tau^2)$$ with mean $$\mu_0 = 3.71$$ kg and standard deviation $$\tau$$ (tau) $$= 0.44$$ kg, the values of two other, lighter penguin species. The spread $$\sigma$$ of the Gentoo masses is held fixed at 0.502 kg. Setting the derivative of NLL plus penalty to zero, as above, gives a weighted average of the data mean $$\bar x$$ and the prior mean $$\mu_0$$:

$$
\hat\mu_{\text{MAP}} = \frac{n\bar x / \sigma^2 + \mu_0 / \tau^2}{n / \sigma^2 + 1 / \tau^2} .
$$

Multiply top and bottom by $$\sigma^2$$: the data mean then has weight $$n$$ and the prior mean has weight $$\sigma^2 / \tau^2$$. So the prior counts like $$\sigma^2 / \tau^2$$ extra observations at $$\mu_0$$. Here that is $$0.502^2 / 0.44^2 \approx 1.3$$ extra birds of 3.71 kg. This is a lot next to 1 real bird and very little next to 123.

<figure class="nb-fig">
<img src="/assets/img/notebook/maximum-likelihood-penguins.png" alt="Three panels. a: contour lines of the Gaussian negative log-likelihood of 123 Gentoo body masses over the mean and the standard deviation, nested ovals around the minimum at mean 5.076 kg and standard deviation 0.502 kg. b: the likelihood of the mean, scaled to peak at 1, for the first 5, 20 and all 123 birds; the curves narrow as n grows, with standard errors 0.225, 0.112 and 0.045 kg. c: running estimates of the mean against the number of birds on a log axis; the sample mean (MLE) wanders inside a shrinking band, while the MAP estimate starts at 4.39 kg, pulled toward the prior mean of 3.71 kg, and is within 0.1 kg of the MLE by 20 birds." loading="lazy">
<figcaption>Figure 1. The body mass of 123 penguins. (a) The loss has one lowest point, at the sample mean and the sample spread. (b) The likelihood after 5, 20 and 123 birds: more data, a narrower hill. (c) The estimate as birds arrive. After one bird, MAP is at 4.39 kg, between the prior mean of 3.71 kg and the mass of that bird. With more birds it approaches the MLE. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

### A Gaussian prior is weight decay

When a model follows the random noise in its training data too closely, its weights are often large ([[Regularization]]). To avoid this, we can use a Gaussian prior centred at 0, which says that the weights are probably small. After taking the negative log, this belief becomes a penalty $$\lambda \lVert \mathbf{w} \rVert^2$$ on the squared length of the weight vector $$\mathbf{w}$$, which is **weight decay**. The firmer the belief, the larger the number $$\lambda$$ (lambda).

To derive it, write down the two parts of the MAP loss and add them. The model $$f_{\mathbf{w}}$$ with weights $$\mathbf{w}$$ predicts $$y_i$$ from $$\mathbf{x}_i$$:

1. The NLL, with Gaussian noise of variance $$\sigma^2$$, is $$\sum_i (y_i - f_{\mathbf{w}}(\mathbf{x}_i))^2 / (2\sigma^2) + \text{const}$$.
2. The prior $$\mathcal{N}(\mathbf{0}, \tau^2 I)$$ says that every weight is drawn independently from a Gaussian with mean 0 and variance $$\tau^2$$. Its negative log is $$-\log p(\mathbf{w}) = \lVert \mathbf{w} \rVert^2 / (2\tau^2) + \text{const}$$.
3. Multiply the sum by $$2\sigma^2$$, which does not move the minimum:

$$
\hat{\mathbf{w}}_{\text{MAP}} = \arg\min_{\mathbf{w}} \; \sum_i \big(y_i - f_{\mathbf{w}}(\mathbf{x}_i)\big)^2 + \lambda \lVert \mathbf{w} \rVert^2, \qquad \lambda = \sigma^2 / \tau^2 .
$$

A narrower prior (small $$\tau$$) means a larger $$\lambda$$, so stronger weight decay. A Laplace prior $$p(w) \propto e^{-\lvert w \rvert / b}$$ on each weight gives the penalty $$\lvert w \rvert / b$$ instead, called an L1 penalty. It pulls towards 0 with the same strength however small $$w$$ already is, so many weights become exactly 0. The pull of $$w^2$$ fades as $$w$$ gets small.

## Likelihood across ML

- [[Loss Functions]] collects the losses derived above and compares them in practice; [[Logistic Regression]], [[Softmax]] and [[Language Models]] are all trained by minimizing a conditional NLL.
- [[Regularization]]: weight decay and L1 penalties are MAP with Gaussian and Laplace priors.
- [[Gaussian Mixture Models and EM]] maximize a likelihood with hidden variables, such as the unknown cluster each point belongs to. There is no direct formula for the maximum, so a method called EM increases the likelihood step by step.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Fit $$\mathcal{N}(\mu, \sigma^2)$$ by maximum likelihood to the data $$\{1, 3, 8\}$$.</summary>

$$\hat\mu = (1 + 3 + 8)/3 = 4$$. The squared distances from 4 are $$(-3)^2 = 9$$, $$(-1)^2 = 1$$ and $$4^2 = 16$$, so $$\hat\sigma^2 = 26/3 \approx 8.67$$. The MLE divides by $$n = 3$$. The unbiased estimate divides by $$n - 1 = 2$$ and would be 13.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A coin lands tails in all of 4 flips. What are the MLE and the MAP estimate of $$P(\text{heads})$$ with a $$\text{Beta}(2, 2)$$ prior?</summary>

The MLE is $$0/4 = 0$$: a model that calls heads impossible. Its NLL would be infinite if heads ever came up, because $$-\log 0$$ is infinite. The MAP estimate is $$(0 + 1)/(4 + 2) = 1/6$$: the one imaginary head and one imaginary tail of the prior keep it away from 0 (see [Adding a prior with MAP](#adding-a-prior-with-map)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A coin gives 40 heads in 100 flips. What is the standard error of $$\hat\theta$$, and how many flips would halve it?</summary>

$$\sqrt{\hat\theta(1 - \hat\theta)/n} = \sqrt{0.4 \cdot 0.6 / 100} = \sqrt{0.0024} \approx 0.049$$. It shrinks like $$1/\sqrt{n}$$, so halving it takes 4 times the data, 400 flips.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">For 7 heads in 10 flips, $$L(0.7) \approx 0.0022$$. Does that mean the probability that $$\theta = 0.7$$ is 0.2%?</summary>

No. 0.0022 is the probability of these ten flips if $$\theta = 0.7$$. It is not the probability of $$\theta$$ given the flips. What you can use is a ratio: $$L(0.7)/L(0.5) \approx 2.3$$ says that the data are 2.3 times more probable with $$\theta = 0.7$$ than with a fair coin. A probability for $$\theta$$ needs a prior and [[Bayes' Theorem]].

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train a model to predict a number, and a few of the true values in your data are far away from all the others (outliers). Which noise model, and therefore which loss, does maximum likelihood suggest, and why?</summary>

A Laplace noise model, whose NLL is the absolute error $$\sum_i \lvert y_i - f(\mathbf{x}_i) \rvert$$ up to constants. Under this noise, an error costs in proportion to its size, not its square. An outlier that is 100 times further off than a normal point costs 100 times as much, not 10,000 times as with the squared error (Gaussian noise). So a few outliers influence the fit much less.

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
