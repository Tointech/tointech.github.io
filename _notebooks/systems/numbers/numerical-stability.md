---
title: Numerical Stability
status: leaf
updated: 2026-12-05
order: 2
tags: [numerics]
aliases: [Log-Sum-Exp]
---
> **Why it matters.** Two formulas that are equal on paper can behave completely differently in floating point: one returns the right probabilities, the other returns `NaN` three hours into a training run. Numerically stable rewrites — above all the log-sum-exp trick — are why every framework computes softmax, cross-entropy and log-likelihoods from logits, and why attention kernels track a running maximum.

**Builds on:** [[Floating-Point Numbers]] · [[Softmax]] · [[Cross-Entropy and KL Divergence]] · [[Logistic Regression]]<br>**Leads to:** [[Mixed-Precision Training]] · [[Quantization]] · [[FlashAttention]]
{: .nb-path}

## Intuition
Floats fail in three ways:

- **Overflow:** a result is bigger than the largest float and becomes `inf` (then `inf − inf` or `inf / inf` gives `NaN`).
- **Underflow:** a result is closer to 0 than the smallest float and becomes exactly 0 (then `log 0 = −inf`, `0/0 = NaN`).
- **Cancellation:** subtracting two nearly equal numbers wipes out the significant digits they shared.

The cure is almost never "use more bits". It is to **rewrite the formula so intermediate values stay moderate**, using an identity that is exact in real arithmetic. The star example: softmax does not change if you subtract the same constant from every logit, so subtract the largest one.

## The idea
For logits $$z \in \mathbb{R}^K$$ and $$m = \max_j z_j$$:

$$
\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}} = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}} ,
$$

because the factor $$e^{-m}$$ cancels. After the shift every exponent is $$\le 0$$ (no overflow) and the largest term is $$e^0 = 1$$ (the sum is at least 1, so no division by 0). The same shift gives the stable **log-sum-exp**:

$$
\mathrm{LSE}(z) = \log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m} .
$$

Everything in classification follows from it:

- log-softmax: $$\log \mathrm{softmax}(z)_i = z_i - \mathrm{LSE}(z)$$,
- [[Cross-Entropy]] loss for true class $$y$$: $$-\log p_y = \mathrm{LSE}(z) - z_y$$ — never form $$p$$ and then take its log,
- binary case ([[Sigmoid]]): $$\log \sigma(x) = -\log(1 + e^{-x}) = -\mathrm{LSE}(0, -x)$$, computed as $$-\big(\max(0,-x) + \log(1 + e^{-\lvert x \rvert})\big)$$.

LSE is a **smooth maximum**: $$\max_j z_j \le \mathrm{LSE}(z) \le \max_j z_j + \log K$$ (Figure 2).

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

## Worked example
**Softmax of $$z = (1000, 1001, 1002)$$.**

1. Naive: $$e^{1000}$$ overflows even in fp64, whose largest exponent argument is about $$\log(1.8 \times 10^{308}) \approx 709.8$$. All three terms are `inf`, and `inf/inf = NaN`. (The thresholds are about 88.7 in fp32 and only 11.1 in fp16.)
2. Shift: $$m = 1002$$, so $$z - m = (-2, -1, 0)$$.
3. Exponentiate: $$(e^{-2}, e^{-1}, e^{0}) = (0.1353, 0.3679, 1)$$; the sum is $$1.5032$$.
4. Divide: $$\mathrm{softmax}(z) = (0.0900, 0.2447, 0.6652)$$.
5. Loss if the true class is the first one: $$\mathrm{LSE}(z) = 1002 + \log 1.5032 = 1002.4076$$, so $$-\log p_1 = 1002.4076 - 1000 = 2.4076$$ (check: $$-\log 0.0900 = 2.408$$).

The mirror problem: for $$z = (-1000, -1001, -1002)$$ every $$e^{z_j}$$ underflows to 0 and the naive softmax is $$0/0$$ = `NaN`; the shifted version gives the same $$(0.6652, 0.2447, 0.0900)$$ in reverse.

**Sequence probabilities.** A [[Language Model]] gives each of 1000 tokens probability 0.1. The product $$0.1^{1000} = 10^{-1000}$$ underflows to 0 even in fp64 (smallest positive value $$\approx 5 \times 10^{-324}$$). The sum of logs, $$1000 \log 0.1 = -2302.59$$, is perfectly representable — always work with log-probabilities.

**Sigmoid in fp32.** For $$x = -100$$, the naive $$1/(1 + e^{100})$$ overflows the denominator ($$e^{100} \approx 2.7 \times 10^{43}$$), returns 0, and $$\log 0 = -\infty$$. The stable form gives $$\log \sigma(-100) = -(100 + \log(1 + e^{-100})) = -100.0$$.

## Where it shows up
- [[Softmax]] and [[Cross-Entropy and KL Divergence]]: PyTorch's `cross_entropy` takes logits and applies log-softmax internally; KL divergences are computed from log-probabilities.
- [[Logistic Regression]]: use `BCEWithLogitsLoss` (stable $$\log \sigma$$) instead of a sigmoid followed by `BCELoss`.
- [[Attention]] and [[FlashAttention]]: softmax over each row of scores is computed in blocks with a *running* maximum and running sum — the "online softmax", the same shift applied incrementally.
- [[Mixed-Precision Training]] keeps softmax, normalization statistics and the loss in fp32 even when matmuls run in bf16; [[Layer Normalization]] adds an $$\epsilon$$ inside the square root to avoid dividing by 0.
- [[VAE|VAEs]] predict $$\log \sigma^2$$ rather than $$\sigma^2$$, so the variance is always positive and exponentiated only when needed.

## Pitfalls
- **Computing variance as $$\mathbb{E}[x^2] - \mathbb{E}[x]^2$$.** For data like $$10^4 + \text{noise}$$ both terms are about $$10^8$$ and their difference is mostly rounding error (catastrophic cancellation). Subtract the mean first (two-pass or Welford's algorithm).
- **`log(1 + x)` and `exp(x) - 1` for tiny $$x$$.** In fp64, `log(1 + 1e-17)` is exactly 0 because $$1 + 10^{-17}$$ rounds to 1; use `log1p` and `expm1`.
- **Clamping instead of fixing.** `log(p + 1e-8)` hides the problem and biases the loss; compute from logits instead.

## Learn more
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 4 (Numerical Computation), section 4.1 (Overflow and Underflow): the softmax shift explained in two paragraphs.
- [CS231n notes, Linear Classification](https://cs231n.github.io/linear-classify/): the "Practical issues: Numeric stability" box for the softmax classifier.
- [FlashAttention (Dao et al.)](https://arxiv.org/abs/2205.14135): section 3.1 shows how the max-shifted softmax is computed block by block.
