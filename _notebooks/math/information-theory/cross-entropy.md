---
title: Cross-Entropy and KL Divergence
status: leaf
updated: 2026-12-05
order: 2
tags: [information-theory]
aliases: [Cross-Entropy, KL Divergence]
parents: [Loss Functions]
---
> **Why it matters.** Cross-entropy is *the* loss for classification and language modeling: it scores how well a predicted distribution matches the true one. KL divergence is the "distance" between distributions hiding inside it, and it reappears in VAEs, knowledge distillation, RLHF penalties and variational inference.

**Builds on:** [[Entropy]] · [[Maximum Likelihood Estimation]]<br>**Leads to:** [[Mutual Information]] · [[Logistic Regression]] · [[Softmax]] · [[Language Models]] · [[Autoencoders and VAEs]] · [[Loss Functions]]
{: .nb-path}

## Intuition
Suppose outcomes really come from a distribution $$p$$, but you *believe* they come from $$q$$ and design your expectations (or your code) for $$q$$. Your average surprise is then the **cross-entropy** $$H(p, q)$$. It can never be lower than the true entropy $$H(p)$$ — believing the wrong thing always costs extra surprise.

That extra cost is the **KL divergence**: $$\mathrm{KL}(p \,\Vert\, q) = H(p, q) - H(p)$$. It is zero only when $$q = p$$.

In training, $$p$$ is the data (often a one-hot label) and $$q$$ is the model's prediction. Minimizing cross-entropy pushes the model's distribution toward the data's.

## The idea
For distributions $$p$$ (true) and $$q$$ (model) over the same outcomes:

$$
H(p, q) = -\sum_x p(x) \log q(x), \qquad
\mathrm{KL}(p \,\Vert\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)} = H(p, q) - H(p).
$$

- $$\mathrm{KL}(p \,\Vert\, q) \ge 0$$, with equality iff $$p = q$$ (Gibbs' inequality).
- **Not symmetric:** $$\mathrm{KL}(p \,\Vert\, q) \ne \mathrm{KL}(q \,\Vert\, p)$$ in general, so it is not a true distance.
- If $$q(x) = 0$$ where $$p(x) > 0$$, the KL is infinite: a model must never call a possible outcome impossible.
- Since $$H(p)$$ does not depend on the model, **minimizing cross-entropy over $$q$$ = minimizing KL to $$p$$**.

**Classification.** With a one-hot label ($$p = 1$$ on the true class $$y$$, 0 elsewhere), the sum collapses to one term:

$$
H(p, q) = -\log q(y),
$$

the negative log-probability the model gave the right answer — exactly the NLL of [[Maximum Likelihood Estimation]]. For two classes with predicted $$\hat y = q(1)$$ this is the **binary cross-entropy** $$-\big[y \log \hat y + (1 - y)\log(1 - \hat y)\big]$$.

<figure class="nb-fig">
<svg viewBox="0 0 560 255" width="560" role="img" aria-label="Bars of a true distribution p and a model q over three outcomes with per-outcome KL contributions">
<line class="ax" x1="50" y1="190" x2="390" y2="190"/>
<rect class="f1" x="60" y="40" width="36" height="150"/>
<rect class="f2" x="100" y="115" width="36" height="75"/>
<text class="ts tc" x="78" y="35">0.5</text>
<text class="ts tc" x="118" y="110">0.25</text>
<text class="tb tc" x="98" y="206">A</text>
<text class="ts tc" x="98" y="224">+0.50</text>
<rect class="f1" x="170" y="115" width="36" height="75"/>
<rect class="f2" x="210" y="115" width="36" height="75"/>
<text class="ts tc" x="188" y="110">0.25</text>
<text class="ts tc" x="228" y="110">0.25</text>
<text class="tb tc" x="208" y="206">B</text>
<text class="ts tc" x="208" y="224">0</text>
<rect class="f1" x="280" y="115" width="36" height="75"/>
<rect class="f2" x="320" y="40" width="36" height="150"/>
<text class="ts tc" x="298" y="110">0.25</text>
<text class="ts tc" x="338" y="35">0.5</text>
<text class="tb tc" x="318" y="206">C</text>
<text class="ts tc" x="318" y="224">−0.25</text>
<text class="ts" x="50" y="224"></text>
<text class="ts tc" x="225" y="244">p log₂(p/q) per outcome; sum = KL(p ‖ q) = 0.25 bits</text>
<rect class="f1" x="420" y="40" width="14" height="14"/>
<text class="t" x="440" y="52">p (true)</text>
<rect class="f2" x="420" y="64" width="14" height="14"/>
<text class="t" x="440" y="76">q (model)</text>
<text class="ts" x="420" y="112">H(p) = 1.5 bits</text>
<text class="ts" x="420" y="132">H(p, q) = 1.75 bits</text>
<text class="ts" x="420" y="152">KL = 1.75 − 1.5</text>
<text class="ts" x="420" y="172">     = 0.25 bits</text>
</svg>
<figcaption>Figure 1. True distribution p = (0.5, 0.25, 0.25) and model q = (0.25, 0.25, 0.5). Below each outcome is its term p·log₂(p/q): the model under-predicts A (+0.50) and over-predicts C (−0.25). The terms sum to KL(p ‖ q) = 0.25 bits.</figcaption>
</figure>

## Worked example
**Three outcomes (Figure 1), in bits.** $$p = (0.5, 0.25, 0.25)$$, $$q = (0.25, 0.25, 0.5)$$.

1. Entropy: $$H(p) = 0.5 \cdot 1 + 0.25 \cdot 2 + 0.25 \cdot 2 = 1.5$$ bits.
2. Cross-entropy: $$H(p, q) = -[0.5 \log_2 0.25 + 0.25 \log_2 0.25 + 0.25 \log_2 0.5] = 0.5 \cdot 2 + 0.25 \cdot 2 + 0.25 \cdot 1 = 1.75$$ bits.
3. KL: $$1.75 - 1.5 = 0.25$$ bits. Directly: $$0.5 \log_2 2 + 0.25 \log_2 1 + 0.25 \log_2 0.5 = 0.5 + 0 - 0.25 = 0.25$$. ✓

**Asymmetry.** For coins $$p = (0.5, 0.5)$$ and $$q = (0.9, 0.1)$$:
$$\mathrm{KL}(p \,\Vert\, q) = 0.5\log_2\frac{0.5}{0.9} + 0.5\log_2\frac{0.5}{0.1} \approx -0.424 + 1.161 = 0.737$$ bits, but
$$\mathrm{KL}(q \,\Vert\, p) = 0.9\log_2 1.8 + 0.1\log_2 0.2 \approx 0.763 - 0.232 = 0.531$$ bits.

**Classification loss, in nats.** The true class is "cat".

- Model gives cat probability 0.7: loss $$= -\ln 0.7 \approx 0.357$$.
- Model gives cat probability 0.1: loss $$= -\ln 0.1 \approx 2.303$$.
- Model gives cat probability 0.001: loss $$\approx 6.91$$. Confident mistakes are punished hard.

A uniform guess over 10 classes scores $$\ln 10 \approx 2.30$$ — a useful sanity check for the loss at initialization.

## Where it shows up
- [[Logistic Regression]] minimizes binary cross-entropy; [[Softmax]] regression and every neural classifier minimize categorical cross-entropy.
- [[Language Models]] minimize the cross-entropy of the next token; perplexity is $$e^{H}$$ with $$H$$ in nats.
- [[Autoencoders and VAEs]]: the VAE loss has a KL term $$\mathrm{KL}(q(\mathbf{z} \mid \mathbf{x}) \,\Vert\, p(\mathbf{z}))$$ pulling the encoder toward the prior.
- [[Loss Functions]]: cross-entropy is the standard choice for anything that outputs probabilities.
- [[Numerical Stability]]: computing $$-\log \mathrm{softmax}$$ directly from logits with the log-sum-exp trick avoids $$\log 0$$ and overflow — use the fused `cross_entropy(logits, y)`, never `log(softmax(logits))`.

## Pitfalls
- **Argument order matters.** $$\mathrm{KL}(p \,\Vert\, q)$$ (forward, "mode-covering") makes $$q$$ spread over everything $$p$$ can do; $$\mathrm{KL}(q \,\Vert\, p)$$ (reverse, "mode-seeking") lets $$q$$ lock onto one mode. VAEs and variational inference use the reverse form.
- **Pass logits, not probabilities**, to PyTorch's `F.cross_entropy` — it applies log-softmax itself.
- **Cross-entropy ≠ accuracy.** The loss can keep falling (more confident correct answers) while accuracy is flat, and vice versa.

## Learn more
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.13 (Information Theory), on KL divergence and cross-entropy; chapter 5, section 5.5 for the link to maximum likelihood.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, chapter 6 (Information theory), sections on relative entropy (KL divergence).
- [CS229](https://cs229.stanford.edu/): the main lecture notes on logistic regression and softmax regression (generalized linear models), where the cross-entropy loss is derived from maximum likelihood.
- [Dive into Deep Learning](https://d2l.ai/): the chapter on linear neural networks for classification, the softmax regression section and its information-theory basics.
