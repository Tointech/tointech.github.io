---
title: Numerical Stability
updated: 2027-01-01
order: 2
tags: [numerics]
aliases: [Log-Sum-Exp]
---

> **Why it matters.** Two formulas that are equal on paper can behave completely differently in floating point: one returns the right probabilities, the other returns `NaN` three hours into a training run. Numerically stable rewrites, above all the log-sum-exp trick, are why every framework computes softmax, cross-entropy and log-likelihoods from logits, and why attention kernels track a running maximum.

**Builds on:** [[Floating-Point Numbers]] · [[Softmax]] · [[Cross-Entropy and KL Divergence]] · [[Logistic Regression]]<br>**Leads to:** [[Mixed-Precision Training]] · [[Quantization]] · [[FlashAttention]]
{: .nb-path}

## Three ways floats fail

A floating-point computation can go wrong in three ways:

- **Overflow:** a result is bigger than the largest float and becomes `inf` (then `inf − inf` or `inf / inf` gives `NaN`).
- **Underflow:** a result is closer to 0 than the smallest float and becomes exactly 0 (then `log 0 = −inf`, `0/0 = NaN`).
- **Cancellation:** subtracting two nearly equal numbers wipes out the significant digits they shared.

The cure is almost never "use more bits". It is to **rewrite the formula so intermediate values stay moderate**, using an identity that is exact in real arithmetic. The star example: softmax does not change if you subtract the same constant from every logit, so subtract the largest one.

## Softmax without overflow

Start with a concrete failure. Logits such as $$z = (1000, 1001, 1002)$$ turn up when a model is badly scaled or diverging, and the textbook formula for their softmax returns `NaN`:

<figure class="nb-fig">
<svg viewBox="0 0 620 200" width="620" role="img" aria-label="Naive softmax overflows to NaN; subtracting the max gives correct probabilities">
<text class="tb tc" x="80" y="18">logits z</text>
<text class="tb tc" x="235" y="18">z − max(z)</text>
<text class="tb tc" x="390" y="18">exp(·)</text>
<text class="tb tc" x="545" y="18">÷ sum → softmax</text>
<text class="ts" x="20" y="46">naive</text>
<rect class="cm" x="20" y="56" width="40" height="24"/>
<text class="t tc" x="40.0" y="72">1000</text>
<rect class="cm" x="60" y="56" width="40" height="24"/>
<text class="t tc" x="80.0" y="72">1001</text>
<rect class="cm" x="100" y="56" width="40" height="24"/>
<text class="t tc" x="120.0" y="72">1002</text>
<line class="ax" x1="142" y1="68" x2="322" y2="68"/>
<polygon class="fm" points="328,68 321,64 321,72"/>
<polygon class="ax" points="328,68 321,64 321,72"/>
<text class="ts tc" x="235.0" y="60">exp(1000) > 1.8×10³⁰⁸</text>
<rect class="c2 thick" x="330" y="56" width="40" height="24"/>
<text class="t tc" x="350.0" y="72">inf</text>
<rect class="c2 thick" x="370" y="56" width="40" height="24"/>
<text class="t tc" x="390.0" y="72">inf</text>
<rect class="c2 thick" x="410" y="56" width="40" height="24"/>
<text class="t tc" x="430.0" y="72">inf</text>
<line class="ax" x1="452" y1="68" x2="477" y2="68"/>
<polygon class="fm" points="483,68 476,64 476,72"/>
<polygon class="ax" points="483,68 476,64 476,72"/>
<text class="ts tc" x="467.5" y="60">inf / inf</text>
<rect class="c2 thick" x="485" y="56" width="40" height="24"/>
<text class="t tc" x="505.0" y="72">NaN</text>
<rect class="c2 thick" x="525" y="56" width="40" height="24"/>
<text class="t tc" x="545.0" y="72">NaN</text>
<rect class="c2 thick" x="565" y="56" width="40" height="24"/>
<text class="t tc" x="585.0" y="72">NaN</text>
<text class="ts" x="20" y="130">shifted (log-sum-exp trick)</text>
<rect class="cm" x="20" y="140" width="40" height="24"/>
<text class="t tc" x="40.0" y="156">1000</text>
<rect class="cm" x="60" y="140" width="40" height="24"/>
<text class="t tc" x="80.0" y="156">1001</text>
<rect class="cm" x="100" y="140" width="40" height="24"/>
<text class="t tc" x="120.0" y="156">1002</text>
<line class="ax" x1="142" y1="152" x2="167" y2="152"/>
<polygon class="fm" points="173,152 166,148 166,156"/>
<polygon class="ax" points="173,152 166,148 166,156"/>
<text class="ts tc" x="157.5" y="144">− 1002</text>
<rect class="c1" x="175" y="140" width="40" height="24"/>
<text class="t tc" x="195.0" y="156">−2</text>
<rect class="c1" x="215" y="140" width="40" height="24"/>
<text class="t tc" x="235.0" y="156">−1</text>
<rect class="c1" x="255" y="140" width="40" height="24"/>
<text class="t tc" x="275.0" y="156">0</text>
<line class="ax" x1="297" y1="152" x2="322" y2="152"/>
<polygon class="fm" points="328,152 321,148 321,156"/>
<polygon class="ax" points="328,152 321,148 321,156"/>
<rect class="c1" x="330" y="140" width="40" height="24"/>
<text class="t tc" x="350.0" y="156">0.135</text>
<rect class="c1" x="370" y="140" width="40" height="24"/>
<text class="t tc" x="390.0" y="156">0.368</text>
<rect class="c1" x="410" y="140" width="40" height="24"/>
<text class="t tc" x="430.0" y="156">1</text>
<line class="ax" x1="452" y1="152" x2="477" y2="152"/>
<polygon class="fm" points="483,152 476,148 476,156"/>
<polygon class="ax" points="483,152 476,148 476,156"/>
<text class="ts tc" x="467.5" y="144">÷ 1.503</text>
<rect class="c3 thick" x="485" y="140" width="40" height="24"/>
<text class="t tc" x="505.0" y="156">0.090</text>
<rect class="c3 thick" x="525" y="140" width="40" height="24"/>
<text class="t tc" x="545.0" y="156">0.245</text>
<rect class="c3 thick" x="565" y="140" width="40" height="24"/>
<text class="t tc" x="585.0" y="156">0.665</text>
<text class="ts" x="20" y="190">Largest exponent is now e⁰ = 1, so nothing overflows; at least one term is 1, so the sum is ≥ 1 and never 0.</text>
</svg>
<figcaption>Figure 1. Softmax of the logits (1000, 1001, 1002). The naive version overflows even in fp64 and returns NaN (orange). Subtracting the max first gives the exact answer (green), because softmax is unchanged by a constant shift.</figcaption>
</figure>

### Why the shift is exact

For logits $$z \in \mathbb{R}^K$$ pick any constant $$c$$. Multiply the numerator and the denominator of softmax by the same number $$e^{-c}$$:

$$
\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}} = \frac{e^{z_i} \, e^{-c}}{\sum_j e^{z_j} \, e^{-c}} = \frac{e^{z_i - c}}{\sum_j e^{z_j - c}} .
$$

The result is exact for every $$c$$, so we choose the $$c$$ that is best for floats: $$c = m = \max_j z_j$$. After the shift:

- every exponent $$z_j - m$$ is $$\le 0$$, so every $$e^{z_j - m}$$ lies in $$(0, 1]$$ and nothing overflows;
- the largest term is $$e^0 = 1$$, so the denominator is at least 1: no division by 0, even if all other terms underflow.

Terms that do underflow to 0 belong to logits more than about 104 below the max (in fp32, counting subnormals), whose true probability is below $$10^{-45}$$ anyway. Nothing of value is lost.

### Where overflow starts

The largest argument $$e^x$$ can take before overflowing is $$\log(1.8 \times 10^{308}) \approx 709.8$$ in fp64, 88.7 in fp32 and bf16, and only 11.1 in fp16, so in fp16 even modest logits overflow without the shift.

The mirror problem: for $$z = (-1000, -1001, -1002)$$ every $$e^{z_j}$$ underflows to 0 and the naive softmax is $$0/0$$ = `NaN`; the shifted version gives the same $$(0.6652, 0.2447, 0.0900)$$ in reverse.

## Log-sum-exp

The shift gives correct probabilities, but the loss needs their *logarithm*, and that can still fail. Take the logits $$z = (0, 120)$$ in fp32, where the first class is the true one. Its probability is about $$e^{-120} \approx 10^{-52}$$. This is below the smallest positive fp32 number, so it is stored as 0, and the loss $$-\log 0$$ becomes `inf`. The true loss is an ordinary number, 120.

The way out is to take the logarithm on paper, before computing any number. The log of a fraction is the log of the top minus the log of the bottom:

$$
\log \mathrm{softmax}(z)_i = \log \frac{e^{z_i}}{\sum_j e^{z_j}} = z_i - \log \sum_j e^{z_j} .
$$

The tiny probability never appears. What is left to compute is the log of a sum of exponentials, called the **log-sum-exp**. The sum can still overflow, so pull out $$e^{m}$$ in the same way as before:

$$
\mathrm{LSE}(z) = \log \sum_j e^{z_j} = \log \Big( e^{m} \sum_j e^{z_j - m} \Big) = m + \log \sum_j e^{z_j - m} .
$$

The large part, $$m$$, is added outside the exponential; only moderate numbers are exponentiated. For $$z = (0, 120)$$ this gives $$120 + \log(e^{-120} + 1) = 120$$, and the loss is $$120 - 0 = 120$$, as it should be.

The formulas used in classification all follow from it:

- log-softmax: $$\log \mathrm{softmax}(z)_i = z_i - \mathrm{LSE}(z)$$,
- [[Cross-Entropy and KL Divergence|Cross-Entropy]] loss for true class $$y$$: $$-\log p_y = \mathrm{LSE}(z) - z_y$$. Never form $$p$$ and then take its log,
- binary case ([[Logistic Regression|Sigmoid]]): $$\log \sigma(x) = -\log(1 + e^{-x}) = -\mathrm{LSE}(0, -x)$$, computed as $$-\big(\max(0,-x) + \log(1 + e^{-\lvert x \rvert})\big)$$.

**The loss comes for free.** For $$z = (1000, 1001, 1002)$$ with the first class true, $$\mathrm{LSE}(z) = 1002 + \log 1.5032 = 1002.4076$$ and $$-\log p_1 = 1002.4076 - 1000 = 2.4076$$ (check: $$-\log 0.0900 = 2.408$$), without ever forming $$p_1$$. This is why PyTorch's `cross_entropy` takes logits and applies log-softmax internally, and why clamping, as in `log(p + 1e-8)`, is the wrong fix: it hides the problem and biases the loss.

**Sigmoid in fp32.** For $$x = -100$$, the naive $$1/(1 + e^{100})$$ overflows the denominator ($$e^{100} \approx 2.7 \times 10^{43}$$), returns 0, and $$\log 0 = -\infty$$. The stable form gives $$\log \sigma(-100) = -(100 + \log(1 + e^{-100})) = -100.0$$. Use `BCEWithLogitsLoss` (stable $$\log \sigma$$) rather than a sigmoid followed by `BCELoss`.

<figure class="nb-fig">
<div class="nb-widget" data-widget="logsumexp" data-config='{"format":"fp16","max":12,"gap":1}'></div>
<figcaption>Try it: softmax, log-sum-exp and the cross-entropy loss of three logits spaced 1 apart, computed naively and with the max shift, with every intermediate result rounded to the chosen format. In fp16 the logits (10, 11, 12) already break the naive softmax, because e¹² ≈ 1.6 × 10⁵ is above the fp16 maximum of 65,504; the shifted version still gives (0.090, 0.245, 0.665). Switch to fp32 and slide m to 89 for overflow, or down to −104 for underflow and 0/0. With m = 0 and a spacing of 100, the naive loss −log p₁ is inf while LSE − z₁ = 200 is exact. In bf16 even the logits (1000, 1001, 1002) are rounded, all to 1000.</figcaption>
</figure>

### LSE is a smooth maximum

Write the sum after the shift as $$S = \sum_j e^{z_j - m}$$. One term (the max) equals 1 and each of the $$K$$ terms is at most 1, so

$$
1 \le S \le K .
$$

Take logs and add $$m$$:

$$
\max_j z_j \le \mathrm{LSE}(z) \le \max_j z_j + \log K .
$$

The upper bound is reached when all logits tie; when one logit dominates, LSE is almost exactly the max (Figure 2). Two more facts make LSE the natural "soft max":

- Its gradient is softmax: $$\partial\, \mathrm{LSE}(z) / \partial z_i = e^{z_i} / \sum_j e^{z_j} = \mathrm{softmax}(z)_i$$. That is why the cross-entropy gradient is $$\mathrm{softmax}(z) - \text{onehot}(y)$$.
- With a temperature $$\tau$$, the bounds become $$\max_j z_j \le \tau\, \mathrm{LSE}(z/\tau) \le \max_j z_j + \tau \log K$$, so $$\tau\, \mathrm{LSE}(z/\tau) \to \max_j z_j$$ as $$\tau \to 0$$.

<figure class="nb-fig">
<svg viewBox="0 0 420 250" width="420" role="img" aria-label="log(e^x + 1) is a smooth version of max(x, 0)">
<text class="ts tc" x="50.0" y="226">-4</text>
<text class="ts tc" x="135.0" y="226">-2</text>
<text class="ts tc" x="220.0" y="226">0</text>
<text class="ts tc" x="305.0" y="226">2</text>
<text class="ts tc" x="390.0" y="226">4</text>
<line class="grid" x1="50" y1="210.0" x2="390" y2="210.0"/>
<text class="ts" x="36" y="214.0">0</text>
<line class="grid" x1="50" y1="167.8" x2="390" y2="167.8"/>
<text class="ts" x="36" y="171.8">1</text>
<line class="grid" x1="50" y1="125.6" x2="390" y2="125.6"/>
<text class="ts" x="36" y="129.6">2</text>
<line class="grid" x1="50" y1="83.3" x2="390" y2="83.3"/>
<text class="ts" x="36" y="87.3">3</text>
<line class="grid" x1="50" y1="41.1" x2="390" y2="41.1"/>
<text class="ts" x="36" y="45.1">4</text>
<line class="ax" x1="50" y1="210" x2="390" y2="210"/>
<line class="ax" x1="220.0" y1="210" x2="220.0" y2="20"/>
<path class="c2 thick dash" d="M50.0,210.0 L220.0,210.0 L390.0,41.1"/>
<path class="c1 thick" d="M50.0,209.2 L58.5,209.1 L67.0,208.9 L75.5,208.6 L84.0,208.3 L92.5,207.9 L101.0,207.5 L109.5,207.0 L118.0,206.3 L126.5,205.6 L135.0,204.6 L143.5,203.5 L152.0,202.2 L160.5,200.7 L169.0,198.9 L177.5,196.8 L186.0,194.3 L194.5,191.5 L203.0,188.3 L211.5,184.7 L220.0,180.7 L228.5,176.3 L237.0,171.5 L245.5,166.2 L254.0,160.6 L262.5,154.6 L271.0,148.2 L279.5,141.6 L288.0,134.7 L296.5,127.5 L305.0,120.2 L313.5,112.7 L322.0,105.0 L330.5,97.2 L339.0,89.3 L347.5,81.3 L356.0,73.2 L364.5,65.1 L373.0,56.9 L381.5,48.6 L390.0,40.3"/>
<line class="c3 thick" x1="220.0" y1="210.0" x2="220.0" y2="180.7"/>
<text class="ts" x="226.0" y="192.7">gap = log 2</text>
<text class="t" x="271.0" y="58.0">log(eˣ + e⁰)</text>
<text class="t" x="330.5" y="129.8">max(x, 0)</text>
<text class="t tc" x="220.0" y="242">x</text>
</svg>
<figcaption>Figure 2. LSE as a smooth max for two inputs (x and 0): log(eˣ + e⁰) (blue) hugs max(x, 0) (orange, dashed) and is never more than log 2 above it — the gap is largest where the inputs tie, at x = 0. This two-input LSE is also the softplus function.</figcaption>
</figure>

## Stay in log space

A [[Language Models|Language Model]] gives each of 1000 tokens probability 0.1. The product $$0.1^{1000} = 10^{-1000}$$ underflows to 0 even in fp64 (smallest positive value $$\approx 5 \times 10^{-324}$$). The sum of logs, $$1000 \log 0.1 = -2302.59$$, is perfectly representable, so always work with log-probabilities.

The same habit appears all over ML: KL divergences are computed from log-probabilities, and [[VAE|VAEs]] predict $$\log \sigma^2$$ rather than $$\sigma^2$$, so the variance is always positive and exponentiated only when needed.

## Online softmax

The shift needs the largest logit, but sometimes the logits arrive in blocks and you cannot see them all in advance. [[FlashAttention]], for example, processes each row of [[Attention|attention]] scores block by block.

Take $$z = (1000, 1001 \mid 1002)$$, which arrives in two blocks.

1. **First block.** The largest logit so far is $$m = 1001$$. Shift by it and add up: $$\ell = e^{-1} + 1 = 1.3679$$.
2. **Second block.** It brings a larger logit, 1002. The old terms were shifted by 1001 and should now be shifted by 1002, one more. Subtracting 1 in every exponent is the same as multiplying the old sum by $$e^{-1}$$.
3. **Update.** The new sum is $$1.3679\, e^{-1} + 1 = 1.5032$$, the same as in Figure 1.

So two running numbers are enough: the max so far $$m$$, and the shifted sum so far $$\ell = \sum_{\text{seen}} e^{z_j - m}$$. When a new block $$B$$ arrives with its own max $$m_B$$:

$$
m' = \max(m, m_B), \qquad \ell' = \ell \, e^{m - m'} + \sum_{j \in B} e^{z_j - m'} .
$$

The correction factor is exact, because multiplying each old term by $$e^{m - m'}$$ simply re-shifts it to the new max:

$$
\ell \, e^{m - m'} = \sum_{\text{seen}} e^{z_j - m} \, e^{m - m'} = \sum_{\text{seen}} e^{z_j - m'} .
$$

FlashAttention rescales its running output vector by the same factor $$e^{m - m'}$$.

## Catastrophic cancellation

Overflow and underflow are loud: you see `inf` or `NaN`. Cancellation is quiet: you get a wrong number. The [[Floating-Point Numbers#Machine epsilon and the rounding error|rounding model]] shows why.

**A small example.** Suppose the computer keeps only 4 significant digits. Take $$a = 1000.4$$ and $$b = 999.6$$.

- $$a$$ is stored as 1000, an error of only 0.04%. $$b$$ fits exactly.
- The true difference is 0.8. The computed one is $$1000 - 999.6 = 0.4$$, which is 50% wrong.

The subtraction itself made no error. The error of 0.4 was already in the stored $$a$$. It was small next to 1000, and it is large next to 0.8.

**In general**, suppose $$a$$ and $$b$$ are already rounded, so we hold $$\hat a = a(1 + \delta_a)$$ and $$\hat b = b(1 + \delta_b)$$ with $$\lvert \delta_a \rvert, \lvert \delta_b \rvert \le u = \varepsilon/2$$. Subtract:

$$
\hat a - \hat b = (a - b) + a\delta_a - b\delta_b .
$$

The relative error of the difference is therefore

$$
\frac{\lvert (\hat a - \hat b) - (a - b) \rvert}{\lvert a - b \rvert} = \frac{\lvert a\delta_a - b\delta_b \rvert}{\lvert a - b \rvert} \le u \cdot \frac{\lvert a \rvert + \lvert b \rvert}{\lvert a - b \rvert} .
$$

The factor $$\kappa = (\lvert a \rvert + \lvert b \rvert)/\lvert a - b \rvert$$ is the **condition number** of subtraction. When $$a \approx b$$ it is huge: the subtraction does not create error, it *reveals* the error already sitting in $$a$$ and $$b$$, which is now large compared with the small result.

**Example: variance in fp32.** Take $$x = (9999.9,\ 10000,\ 10000.1)$$, whose variance is $$0.02/3 \approx 0.0067$$. There are two ways to compute it.

- **One pass:** $$\mathbb{E}[x^2] - \mathbb{E}[x]^2$$ subtracts two numbers near $$10^8$$. Near $$10^8$$ the fp32 gap is 8, so each term is only known to within about 4, far more than the answer itself ($$\kappa \approx 2 \times 10^8 / 0.0067 \approx 3 \times 10^{10}$$). Both terms round to exactly $$100{,}000{,}000$$ and the result is 0.
- **Two passes:** $$\mathbb{E}[(x - \bar x)^2]$$ subtracts the mean *before* squaring. This subtraction is exact and only reveals the rounding already in the inputs: fp32 stores 9999.9 as 9999.9004, so the deviations are $$(-0.0996, 0, 0.0996)$$. The result is 0.0066, 0.8% too low instead of 100% wrong.

Welford's algorithm also avoids the problem, and needs only one streaming pass.

The general lesson: **subtract nearly equal quantities as early as possible, while they are still exact**, or rewrite the formula so the subtraction disappears. `log1p(x)` and `expm1(x)` are such rewrites for $$\log(1+x)$$ and $$e^x - 1$$ at small $$x$$. In fp64, `log(1 + 1e-17)` is exactly 0 because $$1 + 10^{-17}$$ rounds to 1, while `log1p(1e-17)` returns $$10^{-17}$$.

Figure 3 runs these rewrites against their naive versions over a whole range of inputs.

<figure class="nb-fig">
<img src="/assets/img/notebook/numerical-stability-naive-vs-stable.png" alt="Three panels. a: relative error of log(1 + x) against x from 1e-18 to 1 on log axes; the direct formula is 100 percent wrong below about 6e-8 in fp32 and 1e-16 in fp64 and its error falls like u over x above that, while log1p stays below the unit roundoff of each format. b: relative error of the variance of penguin body masses against an offset added to every mass, from 1 to 10 million grams; the one-pass formula follows a dashed condition-number line up to more than 100 percent error, Welford rises to about 0.2 percent, the two-pass formula stays near 1e-7. c: cross-entropy loss for logits (0, m) against m from 0 to 120; the log-sum-exp form follows the true loss, about m, all the way; the naive softmax becomes infinite at 88.8 and the max-shifted softmax at 104; clamping p with 1e-8 flattens the loss at 18.4." loading="lazy">
<figcaption>Figure 3. Naive formulas against their stable rewrites. (a) The error of log(1 + x): the direct form fails for small x, log1p never does. (b) The variance of 342 penguin masses in fp32, after adding the same offset to all of them: the one-pass formula breaks down as the offset grows (dashed: the predicted error), the two-pass formula does not. (c) The loss for logits (0, m), which should be about m: the textbook softmax overflows at m = 88.8, clamping is silently wrong above about 18, and only LSE(z) − z_y is right everywhere. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data (b): Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## What stays in fp32

Rewrites remove most failures, but some operations are kept in higher precision as well. [[Mixed-Precision Training]] runs softmax, normalization statistics and the loss in fp32 even when matmuls run in bf16, and [[Initialization and Normalization|Layer Normalization]] adds an $$\epsilon$$ inside the square root to avoid dividing by 0.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Two classes have logits $$z = (500, 500)$$ and the first class is true. What does the textbook softmax give in fp32, and what is the cross-entropy computed as $$\mathrm{LSE}(z) - z_y$$?</summary>

$$e^{500}$$ overflows fp32 (the limit is about $$e^{88.7}$$), so the textbook formula gives `inf / inf` = `NaN`. With the shift, $$\mathrm{LSE}(z) = 500 + \log(1 + 1) = 500 + \log 2$$, and the loss is $$\log 2 \approx 0.693$$, exactly what two tied classes should give.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Subtracting the largest logit changes every number that goes into $$e^x$$. Why does it not change the softmax, and why pick the max rather than, say, the mean?</summary>

Shifting by any constant $$c$$ multiplies the numerator and the denominator by the same $$e^{-c}$$, which cancels ([Why the shift is exact](#why-the-shift-is-exact)). With $$c = \max_j z_j$$ every exponent is at most 0, so nothing overflows, and the largest term is exactly 1, so the sum is at least 1 and never 0. The mean gives neither guarantee: logits far above it can still overflow.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">To avoid `log(0)`, a colleague computes the loss as `-log(p + 1e-8)` from softmax probabilities. What is wrong with that?</summary>

It never fails loudly but caps the loss at $$-\log 10^{-8} \approx 18.4$$, so for very wrong predictions both the loss and its gradient are silently wrong, and every small $$p$$ is biased. The fix is to compute from logits, $$-\log p_y = \mathrm{LSE}(z) - z_y$$, which is what `cross_entropy` does.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Run the online softmax on $$z = (2 \mid 0, 4)$$ in two blocks. What are the running max and sum after each block, and what is $$\mathrm{LSE}(z)$$?</summary>

After the first block, $$m = 2$$ and $$\ell = 1$$. The second block has max 4, so $$m' = 4$$ and $$\ell' = 1 \cdot e^{2-4} + e^{0-4} + e^{4-4} \approx 0.1353 + 0.0183 + 1 = 1.1536$$. Then $$\mathrm{LSE}(z) = 4 + \log 1.1536 \approx 4.143$$, the same as $$\log(e^2 + e^0 + e^4)$$ computed directly.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sensor readings near 1000 vary with a standard deviation of 0.01. Why does $$\mathbb{E}[x^2] - \mathbb{E}[x]^2$$ in fp32 give garbage for their variance, and what should you use instead?</summary>

Both terms are near $$10^6$$, where the gap between fp32 numbers is $$2^{-4} = 0.0625$$, so each carries a rounding error hundreds of times larger than the true variance of $$10^{-4}$$; the subtraction only reveals it. Use the two-pass formula $$\mathbb{E}[(x - \bar x)^2]$$ or Welford's algorithm, which subtract the mean before squaring ([Catastrophic cancellation](#catastrophic-cancellation)).

</details>

## Learn more

- [Deep Learning book](https://www.deeplearningbook.org/), ch. 4 (Numerical Computation), section 4.1 (Overflow and Underflow): the softmax shift explained in two paragraphs.
- [CS231n notes, Linear Classification](https://cs231n.github.io/linear-classify/): the "Practical issues: Numeric stability" box for the softmax classifier.
- [FlashAttention (Dao et al.)](https://arxiv.org/abs/2205.14135): section 3.1 shows how the max-shifted softmax is computed block by block.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Figure 3: all the numbers.** Naive formulas against their stable rewrites (computed).

(a) log(1 + x) computed directly and with log1p. The direct form returns exactly 0 once x drops below the rounding unit u (about 6 × 10⁻⁸ in fp32, 1.1 × 10⁻¹⁶ in fp64), and above that its relative error is about u/x: the cancellation in 1 + x. log1p stays below u everywhere (worst case 5.6 × 10⁻⁸ in fp32).

(b) The variance of 342 penguin body masses (mean 4,202 g, standard deviation 801 g) computed in fp32 after adding the same offset to every mass, which leaves the true variance unchanged. The one-pass error follows u·(x̄² + s²)/s² (dashed): the rounding error of E\[x²\], magnified because the result is so much smaller. It passes 10% at an offset of 7.5 × 10⁵ g, and near the largest offsets the result means nothing: it is negative at 4.2 × 10⁶ g, 13 times the true variance at 7.5 × 10⁶ g and 0 at 10⁷ g. The two-pass formula stays within 1.2 × 10⁻⁷ throughout; Welford's streaming update stays within 2.5 × 10⁻³.

(c) Cross-entropy for two logits z = (0, m) with the first class true, in fp32; the true loss is log(1 + eᵐ) ≈ m. The textbook softmax overflows at m = 88.8 and the loss becomes inf; the max-shifted softmax followed by a log lasts until p underflows at m = 104. Clamping with log(p + 10⁻⁸) never fails loudly but caps the loss at 18.4, silently wrong for every m above about 18. Only LSE(z) − z\_y is right everywhere (within 5 × 10⁻⁷).

</div>
