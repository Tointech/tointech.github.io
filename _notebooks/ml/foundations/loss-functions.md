---
title: Loss Functions
status: leaf
updated: 2026-12-05
order: 2
tags: [foundations]
aliases: [Loss Function, Loss]
---
> **Why it matters.** A model only learns what its loss rewards. The loss turns "good prediction" into one number we can differentiate and minimise, and the choice (squared, absolute, cross-entropy) silently fixes how outliers count, how confident mistakes are punished, and which noise model we assume.

**Builds on:** [[What Is Machine Learning]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]]<br>**Leads to:** [[Linear Regression]] · [[Logistic Regression]] · [[Softmax]] · [[Gradient Descent]]
{: .nb-path}

## Intuition

A loss is a penalty schedule. Squared loss is a strict teacher: being off by 2 costs four times as much as being off by 1, so one big miss dominates. Absolute loss is calmer: every unit of error costs the same. Cross-entropy, for classifiers that output probabilities, is merciless about *confident* mistakes: saying "1% chance" for something that then happens costs a lot.

## The idea

A loss $$\ell(\hat{y}, y)$$ compares one prediction with its target; training minimises the average over the data (the empirical risk). For regression, write the **residual** $$r = \hat{y} - y$$.

| Loss | Formula | Gradient | Noise model it assumes (MLE) |
|---|---|---|---|
| Squared (L2), MSE | $$r^2$$ | $$2r$$ | Gaussian |
| Absolute (L1), MAE | $$\lvert r \rvert$$ | $$\operatorname{sign}(r)$$ | Laplace |
| Huber with threshold $$\delta$$ | $$\tfrac12 r^2$$ if $$\lvert r \rvert \le \delta$$, else $$\delta \lvert r \rvert - \tfrac12 \delta^2$$ | $$r$$ clipped to $$[-\delta, \delta]$$ | Gaussian core, Laplace tails |
| Binary cross-entropy | $$-y \log p - (1 - y)\log(1 - p)$$ | $$p - y$$ (w.r.t. the logit) | Bernoulli |
| Cross-entropy, $$K$$ classes | $$-\log p_{y}$$ | $$p - \text{onehot}(y)$$ (w.r.t. the logits) | Categorical |

**Why these and not others?** Each is a negative log-likelihood. If you assume $$y = \hat{y} + \varepsilon$$ with Gaussian noise $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$, then

$$
-\log p(y \mid x) = \frac{(y - \hat{y})^2}{2\sigma^2} + \text{const},
$$

so [[Maximum Likelihood Estimation|maximum likelihood]] *is* least squares. Laplace noise gives the absolute loss; a Bernoulli or categorical output gives cross-entropy ([[Cross-Entropy and KL Divergence]]). Choosing a loss is choosing a noise model.

**What each one estimates.** If the model may only predict one constant $$c$$ for all targets, minimising MSE gives the *mean* of the targets and minimising MAE gives the *median*. That is why MAE and Huber are robust to outliers.

<figure class="nb-fig">
<svg viewBox="0 0 600 262" width="600" role="img" aria-label="Squared, absolute and Huber loss against the residual; cross-entropy and squared error against the predicted probability of the true class">
<line class="ax" x1="40" y1="220" x2="280" y2="220"/>
<line class="ax" x1="160" y1="220" x2="160" y2="50"/>
<text class="ts tc" x="40" y="235">−3</text>
<text class="ts tc" x="80" y="235">−2</text>
<text class="ts tc" x="120" y="235">−1</text>
<text class="ts tc" x="200" y="235">1</text>
<text class="ts tc" x="240" y="235">2</text>
<text class="ts tc" x="280" y="235">3</text>
<line class="grid" x1="40" y1="177.5" x2="280" y2="177.5"/>
<text class="ts" x="28" y="181.5">1</text>
<line class="grid" x1="40" y1="135" x2="280" y2="135"/>
<text class="ts" x="28" y="139">2</text>
<line class="grid" x1="40" y1="92.5" x2="280" y2="92.5"/>
<text class="ts" x="28" y="96.5">3</text>
<line class="grid" x1="40" y1="50" x2="280" y2="50"/>
<text class="ts" x="28" y="54">4</text>
<path class="c1 thick" d="M80,50 L84,66.6 L88,82.3 L92,97.2 L96,111.2 L100,124.4 L104,136.7 L108,148.2 L112,158.8 L116,168.6 L120,177.5 L124,185.6 L128,192.8 L132,199.2 L136,204.7 L140,209.4 L144,213.2 L148,216.2 L152,218.3 L156,219.6 L160,220 L164,219.6 L168,218.3 L172,216.2 L176,213.2 L180,209.4 L184,204.7 L188,199.2 L192,192.8 L196,185.6 L200,177.5 L204,168.6 L208,158.8 L212,148.2 L216,136.7 L220,124.4 L224,111.2 L228,97.2 L232,82.3 L236,66.6 L240,50"/>
<path class="c2 thick" d="M40,92.5 L160,220 L280,92.5"/>
<path class="c3 thick dash" d="M40,113.8 L120,198.8 L124,202.8 L128,206.4 L132,209.6 L136,212.3 L140,214.7 L144,216.6 L148,218.1 L152,219.2 L156,219.8 L160,220 L164,219.8 L168,219.2 L172,218.1 L176,216.6 L180,214.7 L184,212.3 L188,209.6 L192,206.4 L196,202.8 L200,198.8 L280,113.8"/>
<text class="t tc" x="160" y="254">residual r = ŷ − y</text>
<line class="c1 thick" x1="48" y1="36" x2="64" y2="36"/>
<text class="ts" x="68" y="40">squared r²</text>
<line class="c2 thick" x1="142" y1="36" x2="158" y2="36"/>
<text class="ts" x="162" y="40">absolute ∣r∣</text>
<line class="c3 thick dash" x1="248" y1="36" x2="264" y2="36"/>
<text class="ts" x="268" y="40">Huber</text>
<line class="ax" x1="360" y1="220" x2="590" y2="220"/>
<line class="ax" x1="360" y1="220" x2="360" y2="50"/>
<text class="ts tc" x="360" y="235">0</text>
<text class="ts tc" x="475" y="235">0.5</text>
<text class="ts tc" x="590" y="235">1</text>
<line class="grid" x1="360" y1="177.5" x2="590" y2="177.5"/>
<text class="ts" x="348" y="181.5">1</text>
<line class="grid" x1="360" y1="135" x2="590" y2="135"/>
<text class="ts" x="348" y="139">2</text>
<line class="grid" x1="360" y1="92.5" x2="590" y2="92.5"/>
<text class="ts" x="348" y="96.5">3</text>
<line class="grid" x1="360" y1="50" x2="590" y2="50"/>
<text class="ts" x="348" y="54">4</text>
<path class="c1 thick" d="M364.2,50 L364.6,53.9 L365.1,57.7 L365.5,61.6 L366.1,65.5 L366.6,69.3 L367.3,73.2 L368,77 L368.7,80.9 L369.5,84.8 L370.5,88.6 L371.5,92.5 L372.5,96.4 L373.7,100.2 L375,104.1 L376.5,108 L378,111.8 L379.8,115.7 L381.6,119.5 L383.7,123.4 L386,127.3 L388.4,131.1 L391.1,135 L394.1,138.9 L397.3,142.7 L400.9,146.6 L404.8,150.5 L409,154.3 L413.7,158.2 L418.8,162 L424.4,165.9 L430.5,169.8 L437.3,173.6 L444.6,177.5 L452.7,181.4 L461.5,185.2 L471.1,189.1 L481.7,193 L493.3,196.8 L506,200.7 L519.9,204.5 L535.1,208.4 L551.8,212.3 L570,216.1 L590,220"/>
<path class="c2 thick dash" d="M360,177.5 L371.5,181.6 L383,185.6 L394.5,189.3 L406,192.8 L417.5,196.1 L429,199.2 L440.5,202 L452,204.7 L463.5,207.1 L475,209.4 L486.5,211.4 L498,213.2 L509.5,214.8 L521,216.2 L532.5,217.3 L544,218.3 L555.5,219 L567,219.6 L578.5,219.9 L590,220"/>
<text class="t tc" x="475" y="254">probability given to the true class p</text>
<line class="c1 thick" x1="456.6" y1="75.5" x2="472.6" y2="75.5"/>
<text class="ts" x="476.6" y="79.5">cross-entropy −log p</text>
<line class="c2 thick dash" x1="456.6" y1="96.8" x2="472.6" y2="96.8"/>
<text class="ts" x="476.6" y="100.8">squared error (1 − p)²</text>
<text class="tb tc" x="160" y="18">Regression losses</text>
<text class="tb tc" x="475" y="18">Classification (true label y = 1)</text>
</svg>
<figcaption>Figure 1. Left: squared loss grows quadratically, so large residuals dominate; absolute loss grows linearly; Huber is quadratic for ∣r∣ ≤ 1 and linear beyond. Right: cross-entropy −log p shoots up as the probability of the true class goes to 0, while squared error on a probability can never exceed 1.</figcaption>
</figure>

## Worked example

**Regression.** Targets $$y = (3, -1, 2)$$, predictions $$\hat{y} = (2.5, 0, 4)$$, so residuals $$r = (-0.5, 1, 2)$$.

$$
\text{MSE} = \tfrac13(0.25 + 1 + 4) = 1.75, \qquad \text{MAE} = \tfrac13(0.5 + 1 + 2) = 1.167.
$$

The single residual of 2 makes up $$4 / 5.25 = 76\%$$ of the MSE but only $$2 / 3.5 = 57\%$$ of the MAE: squared loss lets the worst point steer the fit.

**Classification.** A classifier gives the true class probability $$p = 0.9, 0.6, 0.1$$ on three examples. Cross-entropy per example: $$-\log 0.9 = 0.105$$, $$-\log 0.6 = 0.511$$, $$-\log 0.1 = 2.303$$; mean $$0.973$$. Squared error on the same probabilities, $$(1-p)^2$$, gives $$0.01, 0.16, 0.81$$. The confident mistake costs 2.3 under cross-entropy but less than 1 under squared error, and its cross-entropy gradient stays large instead of fading. That is why classifiers are trained with cross-entropy.

## Where it shows up

- [[Linear Regression]]: squared loss, solved in closed form.
- [[Logistic Regression]] and [[Softmax]]: cross-entropy on probabilities; the gradient is the clean "prediction minus target".
- [[Support Vector Machines]] use the hinge loss $$\max(0, 1 - y s)$$ on a score $$s$$ and a label $$y \in \{-1, +1\}$$.
- [[Regularization]] adds a penalty on the weights to the loss.
- [[Language Models]] minimise next-token cross-entropy; its exponential is the perplexity.

## Pitfalls

- MSE depends on units (metres vs millimetres changes it by a factor $$10^6$$); compare models on the same scale.
- Feeding probabilities into MSE for classification gives weak gradients on confident mistakes; use cross-entropy on logits.
- The loss you train on need not be the metric you report (accuracy, F1, BLEU); it is a smooth stand-in for it.

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/): linear regression's "probabilistic interpretation" (least squares = Gaussian MLE) and the logistic regression section.
- [CS229 supervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning): the compact table of common loss functions.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 6, section 6.2 "Gradient-Based Learning": cost functions derived from maximum likelihood, and output units.
- [Probabilistic Machine Learning](https://probml.github.io/pml-book/) (Murphy, book 1): the robust linear regression section (Laplace and Huber losses).
