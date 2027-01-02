---
title: Softmax
updated: 2027-01-02
order: 3
tags: [supervised, classification]
aliases: [Softmax Regression]
---
> **Why it matters.** Many models must choose one of $$K$$ options: which of 10 kinds of object is in a photo, or which of 100,000 words or word pieces (tokens) comes next in a text. The model first gives each option a score, which can be any number. Softmax turns these $$K$$ scores into $$K$$ probabilities that sum to 1. Trained with the cross-entropy loss, it also has a very simple gradient: the predicted probabilities minus the true ones.

**Builds on:** [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Entropy]] · [[Loss Functions]]<br>**Leads to:** [[Attention]] · [[Language Models]] · [[Neural Networks]] · [[Numerical Stability]] · [[Decoding and Sampling]] · [[Calibration and Uncertainty]]
{: .nb-path}

## Scores into probabilities

Suppose an image model gives the scores cat 2.0, dog 1.0, bird 0.1. Such a raw score is called a **logit**. To turn the three logits into probabilities, softmax does two things:

- **Exponentiate.** Raise $$e \approx 2.718$$ to each score: $$e^{2.0} = 7.39$$, $$e^{1.0} = 2.72$$, $$e^{0.1} = 1.11$$. The results are always positive, even for a negative score. A score that is higher by 1 becomes a number that is 2.718 times larger.
- **Divide by the total.** The total is $$11.21$$, so cat gets $$7.39 / 11.21 = 0.66$$, dog 0.24 and bird 0.10. These sum to 1.

Picking the maximum would give cat everything. Softmax is a "soft" version of that: the highest score gets the largest probability, but the others keep some, and more the closer they are to the top.

In general, for $$K$$ logits $$z = (z_1, \dots, z_K)$$, the probability of option $$k$$ is

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad k = 1, \dots, K.
$$

The sum in the denominator runs over all $$K$$ options, with $$j$$ as the counter.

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
<figcaption>Figure 1. Softmax exponentiates the logits and normalizes them to sum to 1: z = (2.0, 1.0, 0.1) becomes (0.66, 0.24, 0.10), the blue bars. The other bars divide the logits by a number T, the temperature, before the softmax (explained below). T = 0.5 (green) gives more to the top class; T = 2 (orange) makes the three probabilities more equal.</figcaption>
</figure>

## Shift, temperature and the two-class case

Four properties are used again and again:

- **Shift invariance**: adding the same constant $$c$$ to every logit changes nothing, $$\operatorname{softmax}(z + c) = \operatorname{softmax}(z)$$. The logits $$(2.0, 1.0, 0.1)$$ and $$(12.0, 11.0, 10.1)$$ give the same probabilities. The reason is that $$e^{z_k + c} = e^{z_k} e^{c}$$, so the factor $$e^{c}$$ appears in the numerator and in every term of the denominator and cancels. Only differences between logits matter.
- **Two classes give the sigmoid**: with two logits $$z_1$$ and $$z_2$$, the first probability is $$\frac{e^{z_1}}{e^{z_1} + e^{z_2}}$$. Divide top and bottom by $$e^{z_1}$$ to get $$\frac{1}{1 + e^{-(z_1 - z_2)}} = \sigma(z_1 - z_2)$$, where $$\sigma$$ is the sigmoid of [[Logistic Regression]]. So logistic regression is the case $$K = 2$$.
- **A soft maximum**: take the log of the denominator, $$\operatorname{LSE}(z) = \log \sum_j e^{z_j}$$. This is called **log-sum-exp**, and its value is close to the largest logit. For $$z = (2.0, 1.0, 0.1)$$ it is $$\log 11.21 = 2.42$$, a little above the maximum 2. It can never be below the maximum, because the sum contains the largest term $$e^{\max_k z_k}$$. It can be above it by at most $$\log K$$, because the sum has $$K$$ terms, none larger than that one: $$\max_k z_k \le \operatorname{LSE}(z) \le \max_k z_k + \log K$$. The maximum itself has a kink where two logits are equal; log-sum-exp is a smooth version of it. Its gradient is exactly $$\operatorname{softmax}(z)$$, as derived below.
- **Temperature**: $$\operatorname{softmax}(z / T)$$ divides all logits by a number $$T > 0$$ first. With $$T = 0.5$$ the differences between logits double, so the top class gets more. With $$T = 2$$ they halve, and the probabilities move closer together (Figure 1). As $$T$$ goes to 0, the top class gets probability 1 and the others 0. Such a vector with a single 1 is called **one-hot**. As $$T$$ grows without limit, every class gets $$1/K$$.

## Softmax regression and its loss

Where do the logits come from? The simplest choice is a weighted sum of the input features, as in logistic regression, but with a separate weight vector $$w_k$$ for each class: $$z_k = w_k^\top x$$. Write the vectors $$w_k$$ as the rows of a matrix $$W$$, and all logits are $$z = Wx$$. This model is called **softmax regression**. Its loss is the [[Cross-Entropy and KL Divergence|cross-entropy]], minus the log of the probability given to the true class $$y$$. Since softmax is a fraction, its log is the log of the top, $$z_y$$, minus the log of the bottom:

$$
\ell = -\log \operatorname{softmax}(z)_y = -z_y + \log \sum_{j} e^{z_j}.
$$

Each row $$w_k$$ has one weight per input number. If the input is an image, that is one weight per pixel value, so $$w_k$$ can be displayed as an image too. The logit $$z_k = w_k^\top x$$ is a dot product, so it is high when $$x$$ is bright where $$w_k$$ has large positive weights and dark where they are negative. In that sense $$w_k$$ is the pattern the model looks for. Figure 2 shows the ten rows learned on CIFAR-10, a dataset of small photos sorted into ten classes.

<figure class="nb-fig">
<img src="/assets/img/notebook/softmax-cifar10-weight-templates.jpg" alt="Ten small blurry colour images in two rows, labelled plane, car, bird, cat, deer, dog, frog, horse, ship and truck. Plane and ship are mostly blue; car and truck show a dark purple band in the lower half; deer is green with a brown patch in the centre; frog is a bright yellow blob on brown; horse shows a reddish-brown shape with a hint of two heads, one on each side, above yellow-green." width="600" loading="lazy">
<figcaption>Figure 2. The weight vectors wₖ of a linear classifier (scores wₖᵀx, as above) trained on CIFAR-10 (32×32 colour images), each reshaped back into an image. Each row acts as the single pattern, or template, for its class: the plane and ship rows are mostly blue because sky and sea are blue, and the horse row is faintly two-headed because horses face both left and right in the data. One template cannot represent both directions separately. Models with several layers can look for more than one pattern per class, which is one reason they classify images more accurately.
<span class="nb-credit">Source: Andrej Karpathy, <a href="https://cs231n.github.io/linear-classify/">CS231n: Linear Classification</a>, "Interpreting a linear classifier" (ten panels arranged in two rows). MIT.</span></figcaption>
</figure>

## Why the gradient is predicted minus true

How should each logit change to lower the loss? Let $$p = \operatorname{softmax}(z)$$ be the predicted probabilities. Let $$e_y$$ be the one-hot vector of the true class: 1 at position $$y$$ and 0 elsewhere, which is the "true" probability vector. Start from the loss written with log-sum-exp, $$\ell = -z_y + \operatorname{LSE}(z)$$, and differentiate with respect to one logit $$z_k$$.

The first term gives $$-1$$ if $$k = y$$ and $$0$$ otherwise. For the second, the derivative of $$\log u$$ is $$1/u$$ times the derivative of $$u$$, and in the sum only the term $$e^{z_k}$$ depends on $$z_k$$:

$$
\frac{\partial}{\partial z_k} \log \sum_j e^{z_j} = \frac{1}{\sum_j e^{z_j}} \cdot e^{z_k} = p_k.
$$

Together, $$\partial \ell / \partial z_k = p_k - [k = y]$$, where the bracket $$[k = y]$$ is 1 if $$k = y$$ and 0 if not. As one vector,

$$
\frac{\partial \ell}{\partial z} = p - e_y.
$$

A gradient step moves against this vector. The true logit has the negative entry $$p_y - 1$$, so it is pushed up, by an amount proportional to the probability it is still missing. Every other logit has the positive entry $$p_k$$ and is pushed down, in proportion to the probability it wrongly received. No entry is below −1 or above 1. The entries sum to 0, because both $$p$$ and $$e_y$$ sum to 1. This is shift invariance again: raising all logits by the same amount does not change the loss.

**The same result through the full derivative of softmax.** Other uses of softmax, such as [[Attention]], need to know how every probability $$p_i$$ changes with every logit $$z_k$$. These $$K \times K$$ derivatives form a matrix called the **Jacobian**. Differentiate $$p_i = e^{z_i} / \sum_j e^{z_j}$$ with the quotient rule. The result is on the left, and the whole matrix on the right, where $$\operatorname{diag}(p)$$ is the matrix with $$p$$ on its diagonal and zeros elsewhere, and $$p\,p^\top$$ holds all products $$p_i p_k$$:

$$
\frac{\partial p_i}{\partial z_k} = p_i\,\big([i = k] - p_k\big), \qquad \text{i.e.} \qquad \frac{\partial p}{\partial z} = \operatorname{diag}(p) - p\,p^\top.
$$

The loss $$\ell = -\log p_y$$ depends only on the probability of the true class, and its derivative is $$\partial \ell / \partial p_y = -1/p_y$$. So by the [[Chain Rule]], with $$i = y$$ in the formula above,

$$
\frac{\partial \ell}{\partial z_k} = -\frac{1}{p_y} \cdot p_y\,\big([y = k] - p_k\big) = p_k - [k = y].
$$

As with the sigmoid in [[Logistic Regression]], the $$1/p_y$$ of the log cancels the $$p_y$$ of the softmax. This is why libraries such as PyTorch offer softmax and cross-entropy as one combined operation: computing its gradient takes a single subtraction, $$p - e_y$$, and no division by a $$p_y$$ that might be close to 0.

**Back to the weights.** What we train are the weights, not the logits. Since $$z_k = w_k^\top x$$, the derivative of $$z_k$$ with respect to $$w_k$$ is the input $$x$$, and

$$
\nabla_W \ell = (p - e_y)\, x^\top.
$$

This is a column times a row (an outer product), which gives a matrix of the same shape as $$W$$. Its row $$k$$ is $$(p_k - [k = y])\,x$$: error times input, the same form as in logistic regression, once per class.

## Cat, dog, bird by hand

Take the three logits from the start again, now with one more digit, and compute the loss and the gradient too. The logits for (cat, dog, bird) are $$z = (2.0, 1.0, 0.1)$$, and the photo really shows a *cat*.

1. Exponentiate: $$e^{2.0} = 7.389$$, $$e^{1.0} = 2.718$$, $$e^{0.1} = 1.105$$. They sum to $$11.213$$ (computed before rounding).
2. Divide each by the sum: $$p = (7.389, 2.718, 1.105) / 11.213 = (0.659, 0.242, 0.099)$$.
3. Loss: the true class has probability 0.659, so the loss is $$-\log 0.659 = 0.417$$.
4. Gradient: the one-hot vector of the true class is $$e_{\text{cat}} = (1, 0, 0)$$, so $$p - e_{\text{cat}} = (-0.341, 0.242, 0.099)$$. A gradient step raises the cat logit and lowers the other two.

With temperature $$T = 0.5$$, dividing by 0.5 doubles the logits to $$(4, 2, 0.2)$$, and the same steps give $$p = (0.864, 0.117, 0.019)$$. With $$T = 2$$ the logits halve to $$(1, 0.5, 0.05)$$ and $$p = (0.502, 0.304, 0.194)$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["cat","dog","bird"],"logits":[2.0,1.0,0.1],"temperature":1}'></div>
<figcaption>Try it: these are the logits worked by hand above. Check p = (0.66, 0.24, 0.10) at T = 1, then set the temperature to 0.5 and to 2 to reproduce the other two results. Raise all three logits by the same amount and nothing changes (only differences matter); drag one logit far ahead of the others and watch the entropy, a measure of how uncertain the distribution is, fall toward 0.</figcaption>
</figure>

## Label smoothing

With a one-hot target such as $$(1, 0, 0)$$, the loss is 0 only if the true class gets probability exactly 1. Softmax never gives exactly 1, because $$e^{z_k}$$ is never 0 for the other classes. The loss can only get closer to 0 as the gap $$z_y - z_k$$ between the true logit and the others grows without limit. So training keeps widening the gaps even when every example is already classified correctly, and the model ends up overconfident: it claims 99% in cases where it is right less often than that.

**Label smoothing** asks for a little less than certainty. Take 3 classes and a smoothing amount $$\varepsilon = 0.1$$ (epsilon). Remove 0.1 of the probability from the true class, which leaves 0.9. Share the 0.1 equally among all 3 classes, $$0.1/3 = 0.033$$ each, the true one included. The target $$(1, 0, 0)$$ becomes $$(0.933, 0.033, 0.033)$$. In general, call the new target $$q$$. It is a mix of the one-hot vector $$e_y$$ and equal probabilities $$1/K$$ for all classes ($$\mathbf{1}$$ is the vector of all ones). The loss is the cross-entropy with this target, which now counts every class, not only the true one:

$$
q = (1 - \varepsilon)\, e_y + \frac{\varepsilon}{K}\mathbf{1}, \qquad \ell = -\sum_k q_k \log p_k.
$$

The same derivation as before, with $$q$$ in place of $$e_y$$, gives $$\partial \ell / \partial z = p - q$$. The gradient is now zero when $$p = q$$, and this needs only a finite gap between the logits. In a ratio of two softmax outputs the denominators cancel, so $$p_y / p_k = e^{z_y - z_k}$$, and $$p = q$$ when $$z_y - z_k = \log\big(q_y / q_k\big)$$. In the example the ratio is $$0.9333 / 0.0333 = 28$$, and the gap stops growing at $$\log 28 = 3.33$$.

For the cat, dog, bird example above, $$p = (0.659, 0.242, 0.099)$$ and the gradient becomes $$p - q = (-0.274, 0.209, 0.065)$$. The push on *cat* is weaker than the $$-0.341$$ before, because the target for cat is now 0.933 instead of 1.

The original [[Transformer]], a neural network for translation that later language models are based on, was trained with $$\varepsilon = 0.1$$. The same value is a common default for image classifiers and translation models.

## The log-sum-exp trick

A computer stores a [[Floating-Point Numbers|floating-point number]] in a fixed number of bits, so there is a largest number it can hold. Anything bigger **overflows** and becomes infinity. Because $$e^{z}$$ grows so fast, this happens for $$z$$ above 709.8 in float64 (64 bits) and already above 88.7 in float32 (32 bits). Take the logits $$z = (1000, 1001, 1002)$$. Computed directly, all three exponentials overflow to $$\infty$$, and $$\infty / \infty$$ has no defined value. The computer returns NaN, "not a number".

Shift invariance gives the way out. Subtracting the same number from all logits does not change the softmax, so subtract the largest one, $$m = \max_k z_k$$, first. The second formula does the same for log-sum-exp, where the $$m$$ must be added back:

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k - m}}{\sum_j e^{z_j - m}}, \qquad \log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m}.
$$

In the example $$m = 1002$$, and the logits become $$(-2, -1, 0)$$. Their exponentials are $$(0.135, 0.368, 1)$$ with sum $$1.503$$, so $$p = (0.090, 0.245, 0.665)$$. The largest exponential is now always exactly $$e^0 = 1$$, so nothing overflows. The sum is at least 1, so we never take the log of 0. The log-sum-exp is $$1002 + \log 1.503 = 1002.408$$.

For the loss, do not compute the softmax first and its log afterwards: a small probability may have been rounded to 0, and its log is then $$-\infty$$. Use $$\ell = -z_y + \operatorname{LSE}(z)$$ directly. Library functions called "cross-entropy with logits" do this ([[Numerical Stability]] has more). They expect the raw logits. A common bug is to apply a softmax yourself and then pass the result to such a function, so that softmax is applied twice. No error appears, but the model learns less well: the second softmax receives numbers between 0 and 1, whose differences are so small that it can never output a probability near 1.

## Softmax inside larger models

- [[Attention]], the part of a language model that decides how much each word should look at each other word, computes a score for every pair of words and turns the scores into weights with a softmax. Each score is a dot product of two vectors with $$d$$ entries. Such scores tend to grow with $$d$$, so they are first divided by $$\sqrt{d}$$.
- [[Language Models]] compute one logit for every token in their vocabulary at every step, and softmax turns these into the probabilities of the next token. The temperature setting of a chatbot is the $$T$$ above. [[Decoding and Sampling]] explains how the next token is then drawn.
- [[Neural Networks]] that sort inputs into classes usually end like softmax regression: a weighted sum per class, then softmax, trained with cross-entropy.
- Knowledge distillation trains a small model to copy the softmax probabilities of a big model. They are computed with $$T > 1$$, so that the small probabilities of the wrong classes become visible too.
- A softmax output of 0.9 does not mean that the model is right 90% of the time; it is often right less often. [[Calibration and Uncertainty]] shows how to check and correct this.
- Softmax assumes that exactly one class is right. If an image can have several tags at once, use a separate sigmoid for each tag.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Logits are $$z = (\log 2, 0, 0)$$ and the true class is the second one. Compute $$p$$, the cross-entropy loss and the gradient with respect to $$z$$.</summary>

Since $$e^{\log 2} = 2$$ and $$e^0 = 1$$, the exponentials are $$(2, 1, 1)$$ with sum 4, so $$p = (0.5, 0.25, 0.25)$$. The true class is the second, with probability 0.25, so the loss is $$-\log 0.25 = \log 4 = 1.386$$. The true vector is $$e_2 = (0, 1, 0)$$, and the gradient is $$p - e_2 = (0.5, -0.75, 0.25)$$. It sums to 0, as it should.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In float32, how do you compute the softmax of the logits $$(1000, 998)$$ without getting NaN, and what is the answer?</summary>

Subtract the maximum first; softmax is unchanged by a shift. The logits become $$(0, -2)$$ and the exponentials $$(1, 0.135)$$ with sum $$1.135$$, so $$p = (1, 0.135)/1.135 = (0.881, 0.119)$$. Computed directly, $$e^{1000}$$ and $$e^{998}$$ are both too big for float32 and become $$\infty$$, and the ratio $$\infty/\infty$$ gives NaN (see [the log-sum-exp trick](#the-log-sum-exp-trick)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With one-hot targets, why do the logit gaps keep growing even after every training example is classified correctly, and how does label smoothing stop this?</summary>

The gradient with respect to the logits is $$p - e_y$$. It is zero only if the true class has probability exactly 1, and softmax reaches that for no finite logits. So every step still raises the true logit $$z_y$$ a little and lowers the others. With a smoothed target $$q$$ the gradient becomes $$p - q$$. This is zero when the gap $$z_y - z_k$$ equals $$\log(q_y/q_k)$$, a finite number. With $$K = 3$$ classes and $$\varepsilon = 0.1$$ the target is $$(0.933, 0.033, 0.033)$$ and the gap is $$\log 28 = 3.33$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A photo can carry several tags at once ("beach", "dog", "sunset"). Should the tagger end in a softmax over all tags?</summary>

No. The outputs of a softmax sum to 1, so raising the probability of "dog" must lower that of other tags, such as "beach". If both tags are right, at least one of them gets 0.5 or less. Use a separate sigmoid for each tag, trained with binary cross-entropy. Each tag then gets its own yes/no probability, and several can be near 1.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Dividing a classifier's logits by a temperature $$T = 0.5$$ before the softmax: does it change which class is predicted?</summary>

No. Dividing every logit by the same positive $$T$$ keeps their order, so the class with the highest probability stays the same. Only the probabilities change: with $$T = 0.5$$ the top one rises. This has two uses. If a classifier is overconfident, one can choose a $$T > 1$$ that makes its probabilities match how often it is right, without changing any of its predictions (temperature scaling). And when a language model draws the next token at random, a higher $$T$$ makes unlikely tokens come up more often, while the most likely token stays the most likely.

</details>

## Learn more

- [CS231n notes: Linear Classification](https://cs231n.github.io/linear-classify/): the softmax classifier, its cross-entropy loss, and the "practical issues: numeric stability" note.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 6, section 6.2.2 on output units (softmax units), and ch. 4, section 4.1 "Overflow and Underflow".
- [Dive into Deep Learning](https://d2l.ai/): the "Linear Classification" chapter (softmax regression, then its implementation from scratch).
- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): section 2.3 "Multi-class classification" (softmax, the cross-entropy loss and its gradient).
