---
title: Softmax
status: leaf
updated: 2026-12-05
order: 3
tags: [supervised, classification]
aliases: [Softmax Regression]
---
> **Why it matters.** Whenever a model must choose one of $$K$$ options (an image class, the next token out of 100k, which word to attend to), it produces $$K$$ raw scores and needs a probability distribution over them. Softmax is that conversion, and with cross-entropy it gives the simplest gradient in deep learning: predicted minus true.

**Builds on:** [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Entropy]] · [[Loss Functions]]<br>**Leads to:** [[Attention]] · [[Language Models]] · [[Neural Networks]] · [[Numerical Stability]] · [[Decoding and Sampling]]
{: .nb-path}

## Intuition

Think of each score (a **logit**) as a vote strength. Exponentiating makes every vote positive and exaggerates differences (a lead of 1 becomes a factor of $$e \approx 2.7$$); dividing by the total makes the votes sum to 1. The result is a "soft" version of picking the maximum: the top class gets the most mass, but the others keep some, in proportion to how close they were.

## The idea

**Definition.** For logits $$z \in \mathbb{R}^K$$,

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad k = 1, \dots, K.
$$

Every output is positive and they sum to 1. Properties worth remembering:

- **Shift invariance**: $$\operatorname{softmax}(z + c) = \operatorname{softmax}(z)$$ for any constant $$c$$; only differences of logits matter.
- **Two classes = sigmoid**: $$\operatorname{softmax}(z_1, z_2)_1 = \sigma(z_1 - z_2)$$, so [[Logistic Regression]] is the $$K = 2$$ case.
- **Temperature**: $$\operatorname{softmax}(z / T)$$. As $$T \to 0$$ it approaches a one-hot argmax; as $$T \to \infty$$ it approaches uniform (Figure 1).

**Softmax regression.** The multiclass version of logistic regression uses one weight vector per class, $$z_k = w_k^\top x$$ (or $$z = Wx$$), and the loss is the cross-entropy with the true class $$y$$:

$$
\ell = -\log \operatorname{softmax}(z)_y = -z_y + \log \sum_{j} e^{z_j}.
$$

**Gradient.** With $$p = \operatorname{softmax}(z)$$ and $$e_y$$ the one-hot vector of the true class,

$$
\frac{\partial \ell}{\partial z} = p - e_y.
$$

Push up the true logit by how much probability it is missing; push down every other logit by the probability it wrongly received.

<figure class="nb-fig">
<svg viewBox="0 0 600 250" width="600" role="img" aria-label="Logits 2.0, 1.0, 0.1 turned into probabilities by softmax at temperatures 0.5, 1 and 2">
<line class="ax" x1="30" y1="200" x2="220" y2="200"/>
<rect class="fm" x="40" y="80" width="40" height="120"/>
<rect class="cm" x="40" y="80" width="40" height="120"/>
<text class="t tc" x="60" y="74">2.0</text>
<text class="ts tc" x="60" y="216">cat</text>
<rect class="fm" x="98" y="140" width="40" height="60"/>
<rect class="cm" x="98" y="140" width="40" height="60"/>
<text class="t tc" x="118" y="134">1.0</text>
<text class="ts tc" x="118" y="216">dog</text>
<rect class="fm" x="156" y="194" width="40" height="6"/>
<rect class="cm" x="156" y="194" width="40" height="6"/>
<text class="t tc" x="176" y="188">0.1</text>
<text class="ts tc" x="176" y="216">bird</text>
<text class="tb tc" x="120" y="28">logits z</text>
<line class="ax" x1="225" y1="130" x2="285" y2="130"/>
<path class="ax" d="M277,134 L285,130 L277,126"/>
<text class="ts tc" x="255" y="118">softmax</text>
<line class="ax" x1="300" y1="200" x2="595" y2="200"/>
<rect class="f3" x="305" y="53.2" width="22" height="146.8"/>
<text class="ts tc" x="316" y="48.2">.86</text>
<rect class="f1" x="331" y="88" width="22" height="112"/>
<text class="ts tc" x="342" y="83">.66</text>
<rect class="f2" x="357" y="114.7" width="22" height="85.3"/>
<text class="ts tc" x="368" y="109.7">.50</text>
<text class="ts tc" x="342" y="216">cat</text>
<rect class="f3" x="401" y="180.1" width="22" height="19.9"/>
<text class="ts tc" x="412" y="175.1">.12</text>
<rect class="f1" x="427" y="158.8" width="22" height="41.2"/>
<text class="ts tc" x="438" y="153.8">.24</text>
<rect class="f2" x="453" y="148.3" width="22" height="51.7"/>
<text class="ts tc" x="464" y="143.3">.30</text>
<text class="ts tc" x="438" y="216">dog</text>
<rect class="f3" x="497" y="196.7" width="22" height="3.3"/>
<text class="ts tc" x="508" y="191.7">.02</text>
<rect class="f1" x="523" y="183.2" width="22" height="16.8"/>
<text class="ts tc" x="534" y="178.2">.10</text>
<rect class="f2" x="549" y="167" width="22" height="33"/>
<text class="ts tc" x="560" y="162">.19</text>
<text class="ts tc" x="534" y="216">bird</text>
<text class="tb tc" x="445" y="28">probabilities p = softmax(z / T)</text>
<rect class="f3" x="305" y="230" width="10" height="10"/>
<text class="ts" x="319" y="239">T = 0.5</text>
<rect class="f1" x="375" y="230" width="10" height="10"/>
<text class="ts" x="389" y="239">T = 1</text>
<rect class="f2" x="445" y="230" width="10" height="10"/>
<text class="ts" x="459" y="239">T = 2</text>
</svg>
<figcaption>Figure 1. Softmax exponentiates the logits and normalises them to sum to 1: z = (2.0, 1.0, 0.1) becomes (0.66, 0.24, 0.10) at T = 1. A low temperature (green, T = 0.5) sharpens the distribution toward the top class; a high one (orange, T = 2) flattens it.</figcaption>
</figure>

## Worked example

Logits for (cat, dog, bird): $$z = (2.0, 1.0, 0.1)$$, true class *cat*.

1. Exponentiate: $$e^{2.0} = 7.389$$, $$e^{1.0} = 2.718$$, $$e^{0.1} = 1.105$$; sum $$= 11.213$$.
2. Normalize: $$p = (0.659, 0.242, 0.099)$$.
3. Loss: $$-\log 0.659 = 0.417$$.
4. Gradient: $$p - e_{\text{cat}} = (-0.341, 0.242, 0.099)$$. It sums to 0, as it always does.

With temperature $$T = 0.5$$ the logits double to $$(4, 2, 0.2)$$ and $$p = (0.864, 0.117, 0.019)$$; with $$T = 2$$ they halve and $$p = (0.502, 0.304, 0.194)$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["cat","dog","bird"],"logits":[2.0,1.0,0.1],"temperature":1}'></div>
<figcaption>Try it: these are the logits of the worked example. Check p = (0.66, 0.24, 0.10) at T = 1, then set the temperature to 0.5 and to 2 to reproduce the other two results. Raise all three logits by the same amount and nothing changes (only differences matter); drag one logit far ahead of the others and watch the entropy fall toward 0.</figcaption>
</figure>

## Computing it safely: the log-sum-exp trick

$$e^{z}$$ overflows quickly in [[Floating-Point Numbers|floating point]]: in float64 for $$z > 709.8$$, in float32 for $$z > 88.7$$. Take logits $$z = (1000, 1001, 1002)$$. The naive formula computes $$e^{1000} = \infty$$ for every term and returns $$\infty / \infty$$ = NaN.

Use shift invariance and subtract the maximum $$m = \max_k z_k$$ first:

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k - m}}{\sum_j e^{z_j - m}}, \qquad \log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m}.
$$

Here $$z - m = (-2, -1, 0)$$, exponentials $$(0.135, 0.368, 1)$$, sum $$1.503$$, so $$p = (0.090, 0.245, 0.665)$$, the same answer as for logits $$(0, 1, 2)$$. The largest term is now exactly $$e^0 = 1$$, so nothing overflows, and the sum is at least 1, so its log is safe. The log-sum-exp is $$1002 + \log 1.503 = 1002.408$$.

For the loss, never compute $$\log(\operatorname{softmax}(z))$$ in two steps; use $$\ell = -z_y + \operatorname{LSE}(z)$$ directly (this is what "cross-entropy with logits" functions do). More on this in [[Numerical Stability]].

## Where it shows up

- [[Attention]] turns query-key scores into weights over positions with a softmax (scaled by $$1/\sqrt{d}$$ to keep the logits from growing with dimension).
- [[Language Models]] put a softmax over the whole vocabulary at every step; sampling temperature is the $$T$$ above, and [[Decoding and Sampling]] adds top-k and top-p cut-offs on top of it.
- [[Neural Networks]] for classification end in a linear layer plus softmax plus cross-entropy.
- [[Numerical Stability]]: the log-sum-exp trick and fused softmax kernels.
- Knowledge distillation trains a small model on a big model's softmax outputs at a raised temperature.

## Pitfalls

- Applying softmax and then a library's cross-entropy that already includes it (double softmax): training quietly gets worse.
- Softmax probabilities are often overconfident; they are not automatically calibrated.
- Softmax picks exactly one class; for multi-label problems (several tags per image) use an independent sigmoid per class.

## Learn more

- [CS231n notes: Linear Classification](https://cs231n.github.io/linear-classify/): the softmax classifier, its cross-entropy loss, and the "practical issues: numeric stability" note.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 6, section 6.2.2 on output units (softmax units), and ch. 4, section 4.1 "Overflow and Underflow".
- [Dive into Deep Learning](https://d2l.ai/): the "Linear Neural Networks for Classification" chapter (softmax regression from scratch).
- [CS229 main lecture notes](https://cs229.stanford.edu/): softmax regression as a generalized linear model.
