---
title: Maximum Likelihood Estimation
status: leaf
updated: 2026-12-05
order: 5
tags: [probability, statistics]
aliases: [MLE, Maximum Likelihood]
---
> **Why it matters.** Where do loss functions come from? Most of them are not arbitrary: squared error, cross-entropy and the language-modeling loss are all "negative log-likelihood" — the answer to the question "which parameters make the data I saw most probable?". MLE is the bridge between probability and training.

**Builds on:** [[Random Variables and Distributions]] · [[Derivatives]] · [[Gaussian Distribution]] · [[Bayes' Theorem]]<br>**Leads to:** [[MAP Estimation]] · [[Loss Functions]] · [[Logistic Regression]] · [[Linear Regression]] · [[Cross-Entropy and KL Divergence]]
{: .nb-path}

## Intuition
You flip a coin 10 times and get 7 heads. What is the coin's probability of heads? Your gut says 0.7. MLE makes that gut feeling a method: try every possible value of $$p$$, ask "how probable would my exact data be if this were the truth?", and pick the value that makes the data most probable.

A coin with $$p = 0.5$$ could produce 7 heads, but a coin with $$p = 0.7$$ produces it more than twice as often (Figure 1).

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

The likelihood is **not** a probability distribution over $$\theta$$ (it need not integrate to 1). Turning it into one requires a prior — that is [[Bayes' Theorem]] and [[MAP Estimation]].

<figure class="nb-fig">
<svg viewBox="0 0 470 255" width="470" role="img" aria-label="Likelihood of p for 7 heads in 10 flips, peaking at p=0.7">
<line class="ax" x1="60" y1="210" x2="451.4" y2="210"/>
<line class="ax" x1="60" y1="210" x2="60" y2="10"/>
<text class="ts tc" x="60" y="226">0</text>
<text class="ts tc" x="155" y="226">0.25</text>
<text class="ts tc" x="250" y="226">0.5</text>
<text class="ts tc" x="345" y="226">0.75</text>
<text class="ts tc" x="440" y="226">1</text>
<line class="ax" x1="56" y1="130" x2="60" y2="130"/>
<text class="ts" text-anchor="end" x="52" y="134">0.001</text>
<line class="ax" x1="56" y1="50" x2="60" y2="50"/>
<text class="ts" text-anchor="end" x="52" y="54">0.002</text>
<path class="c1 thick" d="M60,210 L63.8,210 L67.6,210 L71.4,210 L75.2,210 L79,210 L82.8,210 L86.6,210 L90.4,210 L94.2,210 L98,210 L101.8,210 L105.6,210 L109.4,210 L113.2,209.9 L117,209.9 L120.8,209.9 L124.6,209.8 L128.4,209.7 L132.2,209.6 L136,209.5 L139.8,209.3 L143.6,209.1 L147.4,208.8 L151.2,208.4 L155,207.9 L158.8,207.4 L162.6,206.7 L166.4,206 L170.2,205.1 L174,204 L177.8,202.8 L181.6,201.4 L185.4,199.7 L189.2,197.9 L193,195.9 L196.8,193.6 L200.6,191 L204.4,188.2 L208.2,185.1 L212,181.7 L215.8,178 L219.6,174 L223.4,169.7 L227.2,165.1 L231,160.3 L234.8,155.1 L238.6,149.7 L242.4,144 L246.2,138 L250,131.9 L253.8,125.5 L257.6,119 L261.4,112.4 L265.2,105.7 L269,99 L272.8,92.3 L276.6,85.7 L280.4,79.1 L284.2,72.8 L288,66.7 L291.8,60.9 L295.6,55.4 L299.4,50.4 L303.2,45.8 L307,41.9 L310.8,38.5 L314.6,35.8 L318.4,33.8 L322.2,32.5 L326,32.1 L329.8,32.5 L333.6,33.8 L337.4,36 L341.2,39.1 L345,43.1 L348.8,48 L352.6,53.8 L356.4,60.4 L360.2,67.7 L364,75.8 L367.8,84.5 L371.6,93.7 L375.4,103.3 L379.2,113.3 L383,123.4 L386.8,133.6 L390.6,143.7 L394.4,153.5 L398.2,162.9 L402,171.7 L405.8,179.9 L409.6,187.2 L413.4,193.5 L417.2,198.8 L421,203 L424.8,206.2 L428.6,208.3 L432.4,209.4 L436.2,209.9 L440,210"/>
<line class="c2 dash" x1="326" y1="210" x2="326" y2="32.1"/>
<circle class="f2" cx="326" cy="32.1" r="5"/>
<text class="f2" x="336" y="26.1" font-size="12" text-anchor="start">p̂ = 0.7, L = 0.00222</text>
<line class="cm dash" x1="250" y1="210" x2="250" y2="131.9"/>
<circle class="f1" cx="250" cy="131.9" r="4"/>
<text class="ts" text-anchor="end" x="242" y="123.9">L(0.5) = 0.00098</text>
<text class="ts tc" x="250" y="244">p (probability of heads)</text>
<text class="t" x="66" y="22">Likelihood L(p) = p⁷(1 − p)³ for 7 heads in 10 flips</text>
</svg>
<figcaption>Figure 1. Likelihood of the heads-probability p after seeing 7 heads and 3 tails. It peaks at p̂ = 0.7, where the data are 2.3 times more probable than under a fair coin (0.00222 vs. 0.00098).</figcaption>
</figure>

## Worked example
**Coin.** Data: 7 heads, 3 tails. Model: Bernoulli with parameter $$p$$.

1. Likelihood: $$L(p) = p^7 (1 - p)^3$$ (the order of flips is fixed, so no binomial coefficient is needed — it would not move the maximum anyway).
2. Compare: $$L(0.5) = 0.5^{10} \approx 0.000977$$ and $$L(0.7) = 0.7^7 \cdot 0.3^3 \approx 0.0824 \cdot 0.027 \approx 0.00222$$.
3. Log-likelihood: $$\ell(p) = 7 \log p + 3 \log(1 - p)$$. So $$\ell(0.7) \approx -6.11$$ and $$\ell(0.5) \approx -6.93$$ (natural logs).
4. Derivative: $$\ell'(p) = \frac{7}{p} - \frac{3}{1 - p} = 0 \;\Rightarrow\; 7(1 - p) = 3p \;\Rightarrow\; \hat p = 0.7$$.

In general, $$\hat p = (\text{number of heads}) / n$$: the MLE is the empirical frequency.

**Gaussian.** Data $$\{2, 4, 6\}$$, model $$\mathcal{N}(\mu, \sigma^2)$$. The NLL is $$\sum_i \frac{(x_i - \mu)^2}{2\sigma^2} + \frac{n}{2}\log(2\pi\sigma^2)$$. Setting derivatives to zero gives

- $$\hat\mu = $$ the sample mean $$= (2 + 4 + 6)/3 = 4$$,
- $$\hat\sigma^2 = \frac1n \sum_i (x_i - \hat\mu)^2 = (4 + 0 + 4)/3 \approx 2.67$$ (divides by $$n$$, not $$n - 1$$: the MLE variance is slightly biased).

The $$\mu$$ part is minimizing squared error — the link between Gaussians and [[Linear Regression]].

## Where it shows up
- [[Loss Functions]]: squared error = Gaussian NLL; binary cross-entropy = Bernoulli NLL; categorical cross-entropy = categorical NLL.
- [[Logistic Regression]] is trained by maximizing the Bernoulli likelihood of the labels; [[Softmax]] regression does the same with a categorical distribution.
- [[Language Models]] are trained with next-token NLL — MLE over a huge corpus.
- [[Cross-Entropy and KL Divergence]]: the average NLL is the cross-entropy between the data distribution and the model, so MLE = minimizing KL to the data.
- [[MAP Estimation]] adds a log-prior to the NLL, which shows up as [[Regularization]]; [[Gaussian Mixture Models and EM]] maximize a likelihood with hidden variables.

## Pitfalls
- **MLE overfits small data.** Three heads in three flips gives $$\hat p = 1$$: the model claims tails are impossible. Priors (MAP) or smoothing fix this.
- **Always use log-likelihoods in code.** $$0.5^{10\,000}$$ underflows to 0 in floating point; $$10\,000 \log 0.5$$ is just $$-6931.5$$.
- **Likelihood vs. probability.** $$L(\theta)$$ is a function of $$\theta$$ with the data fixed; "the likelihood that $$\theta = 0.7$$" is not "the probability that $$\theta = 0.7$$".

## Learn more
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the part on parameter estimation — maximum likelihood (and MAP right after it).
- [CS229](https://cs229.stanford.edu/): the main lecture notes, the probabilistic interpretation of linear regression and the derivation of logistic regression by maximum likelihood.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 8 (When Models Meet Data), section 8.3 on parameter estimation (MLE and MAP).
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 5, section 5.5 (Maximum Likelihood Estimation).
