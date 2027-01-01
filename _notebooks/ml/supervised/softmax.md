---
title: Softmax
updated: 2027-01-01
order: 3
tags: [supervised, classification]
aliases: [Softmax Regression]
---
> **Why it matters.** Whenever a model must choose one of $$K$$ options (an image class, the next token out of 100k, which word to attend to), it produces $$K$$ raw scores and needs a probability distribution over them. Softmax is that conversion, and with cross-entropy it gives the simplest gradient in deep learning: predicted minus true.

**Builds on:** [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Entropy]] · [[Loss Functions]]<br>**Leads to:** [[Attention]] · [[Language Models]] · [[Neural Networks]] · [[Numerical Stability]] · [[Decoding and Sampling]] · [[Calibration and Uncertainty]]
{: .nb-path}

## Scores into probabilities

Think of each score (a **logit**) as a vote strength. Exponentiating makes every vote positive and exaggerates differences (a lead of 1 becomes a factor of $$e \approx 2.7$$); dividing by the total makes the votes sum to 1. The result is a "soft" version of picking the maximum: the top class gets the most mass, but the others keep some, in proportion to how close they were.

For logits $$z \in \mathbb{R}^K$$,

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad k = 1, \dots, K.
$$

Every output is positive and they sum to 1.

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
<figcaption>Figure 1. Softmax exponentiates the logits and normalizes them to sum to 1: z = (2.0, 1.0, 0.1) becomes (0.66, 0.24, 0.10) at T = 1. A low temperature (green, T = 0.5) sharpens the distribution toward the top class; a high one (orange, T = 2) flattens it.</figcaption>
</figure>

## Shift, temperature and the two-class case

Properties worth remembering:

- **Shift invariance**: $$\operatorname{softmax}(z + c) = \operatorname{softmax}(z)$$ for any constant $$c$$, because the factor $$e^{c}$$ appears in every term of the numerator and the denominator and cancels. Only differences of logits matter.
- **Two classes = sigmoid**: divide top and bottom by $$e^{z_1}$$ to get $$\operatorname{softmax}(z_1, z_2)_1 = \frac{1}{1 + e^{-(z_1 - z_2)}} = \sigma(z_1 - z_2)$$, so [[Logistic Regression]] is the $$K = 2$$ case.
- **A soft maximum**: the log of the denominator, $$\operatorname{LSE}(z) = \log \sum_j e^{z_j}$$, is called **log-sum-exp**. It is close to the largest logit. For $$z = (2.0, 1.0, 0.1)$$ it is 2.42, a little above the maximum 2. In general $$\max_k z_k \le \operatorname{LSE}(z) \le \max_k z_k + \log K$$, because the sum contains the largest term and has $$K$$ terms, none larger than that one. So log-sum-exp is a smooth version of the max. Its gradient is exactly $$\operatorname{softmax}(z)$$ (derived below), which is a smooth version of the one-hot "which one is the max" vector.
- **Temperature**: $$\operatorname{softmax}(z / T)$$. As $$T \to 0$$ it approaches a one-hot argmax; as $$T \to \infty$$ it approaches uniform (Figure 1).

## Softmax regression and its loss

The multiclass version of logistic regression uses one weight vector per class, $$z_k = w_k^\top x$$ (or $$z = Wx$$), and the loss is the cross-entropy with the true class $$y$$:

$$
\ell = -\log \operatorname{softmax}(z)_y = -z_y + \log \sum_{j} e^{z_j}.
$$

Each row $$w_k$$ has the same shape as the input, so for images it can be displayed as an image: the logit $$z_k = w_k^\top x$$ is large when $$x$$ looks like $$w_k$$. Figure 2 shows the ten rows learned on CIFAR-10.

<figure class="nb-fig">
<img src="/assets/img/notebook/softmax-cifar10-weight-templates.jpg" alt="Ten small blurry colour images in two rows, labelled plane, car, bird, cat, deer, dog, frog, horse, ship and truck. Plane and ship are mostly blue; car and truck show a dark purple band in the lower half; deer is green with a brown patch in the centre; frog is a bright yellow blob on brown; horse shows a reddish-brown shape with a hint of two heads, one on each side, above yellow-green." width="600" loading="lazy">
<figcaption>Figure 2. The weight vectors wₖ of a linear classifier (scores wₖᵀx, as above) trained on CIFAR-10 (32×32 colour images), each reshaped back into an image. Each row acts as one template per class: the plane and ship rows are mostly blue because sky and sea are blue, and the horse row is faintly two-headed because horses face both left and right in the data. A single template per class cannot represent such variety, which is one reason deeper models do better.
<span class="nb-credit">Source: Andrej Karpathy, <a href="https://cs231n.github.io/linear-classify/">CS231n: Linear Classification</a>, "Interpreting a linear classifier" (ten panels arranged in two rows). MIT.</span></figcaption>
</figure>

## Why the gradient is predicted minus true

Let $$p = \operatorname{softmax}(z)$$ and let $$e_y$$ be the one-hot vector of the true class. Start from the loss written with log-sum-exp, $$\ell = -z_y + \operatorname{LSE}(z)$$, and differentiate with respect to one logit $$z_k$$.

The first term gives $$-1$$ if $$k = y$$ and $$0$$ otherwise. The second gives

$$
\frac{\partial}{\partial z_k} \log \sum_j e^{z_j} = \frac{1}{\sum_j e^{z_j}} \cdot e^{z_k} = p_k.
$$

Together, $$\partial \ell / \partial z_k = p_k - [k = y]$$, or as one vector,

$$
\frac{\partial \ell}{\partial z} = p - e_y.
$$

In words: push up the true logit by how much probability it is missing ($$p_y - 1 < 0$$); push down every other logit by the probability it wrongly received. Each entry lies in $$[-1, 1]$$ and the entries sum to $$0$$ (shift invariance again: moving all logits together changes nothing, so the gradient has no component along that direction).

**The same result through the softmax Jacobian.** Other uses of softmax ([[Attention]], for one) need its full derivative. Differentiate $$p_i = e^{z_i} / \sum_j e^{z_j}$$ with the quotient rule:

$$
\frac{\partial p_i}{\partial z_k} = p_i\,\big([i = k] - p_k\big), \qquad \text{i.e.} \qquad \frac{\partial p}{\partial z} = \operatorname{diag}(p) - p\,p^\top.
$$

The cross-entropy only looks at $$p_y$$, with $$\partial \ell / \partial p_y = -1/p_y$$, so by the [[Chain Rule]]

$$
\frac{\partial \ell}{\partial z_k} = -\frac{1}{p_y} \cdot p_y\,\big([y = k] - p_k\big) = p_k - [k = y].
$$

As with the sigmoid in [[Logistic Regression]], the $$1/p_y$$ of the log cancels the $$p_y$$ of the softmax. This is why frameworks fuse softmax and cross-entropy into one operation: the fused backward pass is just a subtraction.

**Back to the weights.** With $$z = Wx$$ (one row $$w_k$$ per class), $$\partial z_k / \partial w_k = x$$, so

$$
\nabla_W \ell = (p - e_y)\, x^\top,
$$

an outer product: row $$k$$ is $$(p_k - [k = y])\,x$$, the logistic-regression update once per class.

## Cat, dog, bird by hand

Logits for (cat, dog, bird): $$z = (2.0, 1.0, 0.1)$$, true class *cat*.

1. Exponentiate: $$e^{2.0} = 7.389$$, $$e^{1.0} = 2.718$$, $$e^{0.1} = 1.105$$; sum $$= 11.213$$.
2. Normalize: $$p = (0.659, 0.242, 0.099)$$.
3. Loss: $$-\log 0.659 = 0.417$$.
4. Gradient: $$p - e_{\text{cat}} = (-0.341, 0.242, 0.099)$$. It sums to 0, as it always does.

With temperature $$T = 0.5$$ the logits double to $$(4, 2, 0.2)$$ and $$p = (0.864, 0.117, 0.019)$$; with $$T = 2$$ they halve and $$p = (0.502, 0.304, 0.194)$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["cat","dog","bird"],"logits":[2.0,1.0,0.1],"temperature":1}'></div>
<figcaption>Try it: these are the logits worked by hand above. Check p = (0.66, 0.24, 0.10) at T = 1, then set the temperature to 0.5 and to 2 to reproduce the other two results. Raise all three logits by the same amount and nothing changes (only differences matter); drag one logit far ahead of the others and watch the entropy fall toward 0.</figcaption>
</figure>

## Label smoothing

With a one-hot target, the loss only reaches 0 when $$p_y = 1$$, which needs $$z_y - z_k \to \infty$$. So training keeps pushing the logit gaps up long after the classes are separated, which makes models overconfident.

**Label smoothing** asks for a little less than certainty. Take 3 classes and a smoothing amount $$\varepsilon = 0.1$$. Remove 0.1 of the probability from the true class and share it equally among all 3 classes, 0.033 each. The target $$(1, 0, 0)$$ becomes $$(0.933, 0.033, 0.033)$$. In general, the target is a mix of the one-hot vector and the uniform distribution,

$$
q = (1 - \varepsilon)\, e_y + \frac{\varepsilon}{K}\mathbf{1}, \qquad \ell = -\sum_k q_k \log p_k,
$$

and the same derivation gives $$\partial \ell / \partial z = p - q$$. The gradient is now zero when $$p = q$$, and this needs only a finite gap between the logits. Softmax gives $$p_y / p_k = e^{z_y - z_k}$$, so $$p = q$$ when $$z_y - z_k = \log\big(q_y / q_k\big)$$. In the example the ratio is $$0.9333 / 0.0333 = 28$$, and the gap stops growing at $$\log 28 = 3.33$$.

For the cat, dog, bird logits above, the gradient becomes $$p - q = (-0.274, 0.209, 0.065)$$: a smaller push on *cat* than $$-0.341$$, because 0.933 is now enough.

The original [[Transformer]] was trained with $$\varepsilon = 0.1$$; it is a common default for image classifiers and translation models.

## The log-sum-exp trick

$$e^{z}$$ overflows quickly in [[Floating-Point Numbers|floating point]]: in float64 for $$z > 709.8$$, in float32 for $$z > 88.7$$. Take logits $$z = (1000, 1001, 1002)$$. The naive formula computes $$e^{1000} = \infty$$ for every term and returns $$\infty / \infty$$ = NaN.

Use shift invariance and subtract the maximum $$m = \max_k z_k$$ first:

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k - m}}{\sum_j e^{z_j - m}}, \qquad \log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m}.
$$

Here $$z - m = (-2, -1, 0)$$, exponentials $$(0.135, 0.368, 1)$$, sum $$1.503$$, so $$p = (0.090, 0.245, 0.665)$$, the same answer as for logits $$(0, 1, 2)$$. The largest term is now exactly $$e^0 = 1$$, so nothing overflows, and the sum is at least 1, so its log is safe. The log-sum-exp is $$1002 + \log 1.503 = 1002.408$$.

For the loss, never compute $$\log(\operatorname{softmax}(z))$$ in two steps; use $$\ell = -z_y + \operatorname{LSE}(z)$$ directly (this is what "cross-entropy with logits" functions do). More on this in [[Numerical Stability]]. A related bug: applying softmax and then a library's cross-entropy that already includes it (double softmax): training quietly gets worse.

## Softmax inside larger models

- [[Attention]] turns query-key scores into weights over positions with a softmax (scaled by $$1/\sqrt{d}$$ to keep the logits from growing with dimension).
- [[Language Models]] put a softmax over the whole vocabulary at every step; sampling temperature is the $$T$$ above, and [[Decoding and Sampling]] adds top-k and top-p cut-offs on top of it.
- [[Neural Networks]] for classification end in a linear layer plus softmax plus cross-entropy.
- Knowledge distillation trains a small model on a big model's softmax outputs at a raised temperature.
- Softmax probabilities are often overconfident; they are not automatically calibrated.
- Softmax picks exactly one class; for multi-label problems (several tags per image) use an independent sigmoid per class.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Logits are $$z = (\log 2, 0, 0)$$ and the true class is the second one. Compute $$p$$, the cross-entropy loss and the gradient with respect to $$z$$.</summary>

The exponentials are $$(2, 1, 1)$$ with sum 4, so $$p = (0.5, 0.25, 0.25)$$. The loss is $$-\log 0.25 = \log 4 = 1.386$$, and the gradient $$p - e_2 = (0.5, -0.75, 0.25)$$, which sums to 0.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In float32, how do you compute the softmax of the logits $$(1000, 998)$$ without getting NaN, and what is the answer?</summary>

Subtract the maximum first; softmax is unchanged by a shift. The logits become $$(0, -2)$$, the exponentials $$(1, 0.135)$$, so $$p = (0.881, 0.119)$$. Computed naively, $$e^{1000}$$ overflows to $$\infty$$ and the ratio is $$\infty/\infty$$ (see [the log-sum-exp trick](#the-log-sum-exp-trick)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With one-hot targets, why do the logit gaps keep growing even after every training example is classified correctly, and how does label smoothing stop this?</summary>

The loss $$-\log p_y$$ is zero only at $$p_y = 1$$, which needs $$z_y - z_k \to \infty$$, so the gradient $$p - e_y$$ never vanishes and keeps pushing. With a smoothed target $$q$$ the gradient becomes $$p - q$$, which is zero at the finite gap $$\log(q_y/q_k)$$, for example $$\log 28 = 3.33$$ with $$K = 3$$ and $$\varepsilon = 0.1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A photo can carry several tags at once ("beach", "dog", "sunset"). Should the tagger end in a softmax over all tags?</summary>

No. Softmax makes the tags compete for one unit of probability, so it models exactly one correct tag. For multi-label problems use an independent sigmoid with binary cross-entropy per tag.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Dividing a classifier's logits by a temperature $$T = 0.5$$ before the softmax: does it change which class is predicted?</summary>

No. Dividing every logit by the same positive $$T$$ keeps their order, so the argmax is the same; only the confidence changes (sharper for $$T < 1$$, flatter for $$T > 1$$). That is why temperature scaling can fix calibration without changing accuracy, and why in sampling it changes how adventurous the choices are, not which token is most likely.

</details>

## Learn more

- [CS231n notes: Linear Classification](https://cs231n.github.io/linear-classify/): the softmax classifier, its cross-entropy loss, and the "practical issues: numeric stability" note.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 6, section 6.2.2 on output units (softmax units), and ch. 4, section 4.1 "Overflow and Underflow".
- [Dive into Deep Learning](https://d2l.ai/): the "Linear Classification" chapter (softmax regression, then its implementation from scratch).
- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): section 2.3 "Multi-class classification" (softmax, the cross-entropy loss and its gradient).
