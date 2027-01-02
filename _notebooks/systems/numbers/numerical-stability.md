---
title: Numerical Stability
updated: 2027-01-02
order: 2
tags: [numerics]
aliases: [Log-Sum-Exp]
---

> **Why it matters.** Two formulas that are equal on paper can behave completely differently in floating point: one returns the right probabilities, the other returns `NaN` ("not a number") three hours into a training run. A formula that still gives the right answer after every step has been rounded is called **numerically stable**. This note shows how to rewrite the common formulas that way. The most used rewrite, the log-sum-exp trick, is why frameworks such as PyTorch compute softmax and cross-entropy directly from the logits, the raw scores of a model, and not from probabilities.

**Builds on:** [[Floating-Point Numbers]] · [[Softmax]] · [[Cross-Entropy and KL Divergence]] · [[Logistic Regression]]<br>**Leads to:** [[Mixed-Precision Training]] · [[Quantization]] · [[FlashAttention]]
{: .nb-path}

## Three ways floats fail

A floating-point computation can go wrong in three ways:

- **Overflow:** a result is bigger than the largest float and becomes `inf` (then `inf − inf` or `inf / inf` gives `NaN`).
- **Underflow:** a result is closer to 0 than to the smallest positive float and becomes exactly 0 (then `log 0 = −inf`, `0/0 = NaN`).
- **Cancellation:** subtracting two nearly equal numbers wipes out the digits they share. For example, 3.14159 and 3.14158 each have 6 significant digits, but their difference, 0.00001, has only one.

The cure is almost never "use more bits". It is to **rewrite the formula so intermediate values stay moderate**, neither near the largest float nor near 0. The new formula must be equal to the old one on paper. The main example is softmax: it does not change if you subtract the same constant from every logit, so you can subtract the largest one first.

## Softmax without overflow

Softmax turns the logits of a model, one score per class, into probabilities: take $$e^{z_i}$$ for every logit $$z_i$$ and divide each by the sum of all of them. Now suppose training is going wrong and the logits for three classes have grown to $$z = (1000, 1001, 1002)$$. The textbook formula then returns `NaN`:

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
<figcaption>Figure 1. Softmax of the logits (1000, 1001, 1002). Top: the textbook formula. e¹⁰⁰⁰ is about 10⁴³⁴, above even the largest fp64 number (1.8 × 10³⁰⁸), so all three exponentials become inf and inf / inf is NaN (orange). Bottom: subtract the largest logit, 1002, first. Then the exponentials are e⁻² = 0.135, e⁻¹ = 0.368 and e⁰ = 1, their sum is 1.503, and dividing by it gives the right probabilities (green).</figcaption>
</figure>

### Why the shift is exact

Let $$z$$ be a list of $$K$$ logits, one for each of $$K$$ classes, and pick any constant $$c$$. Multiply the numerator and the denominator of softmax by the same number $$e^{-c}$$:

$$
\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}} = \frac{e^{z_i} \, e^{-c}}{\sum_j e^{z_j} \, e^{-c}} = \frac{e^{z_i - c}}{\sum_j e^{z_j - c}} .
$$

The result is exact for every $$c$$, so we choose the $$c$$ that is best for floats: the largest logit, which we call $$m = \max_j z_j$$. After the shift:

- every exponent $$z_j - m$$ is $$\le 0$$, so every $$e^{z_j - m}$$ is above 0 and at most 1, and nothing overflows;
- the largest term is $$e^0 = 1$$, so the denominator is at least 1: no division by 0, even if all other terms underflow.

Some terms can still underflow to 0. In fp32 this happens to logits more than about 104 below the max, because $$e^{-104} \approx 7 \times 10^{-46}$$ is less than half of the smallest positive fp32 number, $$1.4 \times 10^{-45}$$. The true probability of such a class is below $$10^{-45}$$, so storing it as 0 makes no practical difference to the probabilities.

### Where overflow starts

$$e^x$$ overflows when it passes the largest float, so the limit for $$x$$ is the logarithm of that float. In this note $$\log$$ is always the natural logarithm, the inverse of $$e^x$$.

- fp64: $$\log(1.8 \times 10^{308}) \approx 709.8$$,
- fp32 and bf16: $$\log(3.4 \times 10^{38}) \approx 88.7$$,
- fp16: $$\log(65{,}504) \approx 11.1$$, so without the shift a logit of 12 already overflows.

Very negative logits fail the other way. For $$z = (-1000, -1001, -1002)$$ every $$e^{z_j}$$ underflows to 0 and the textbook softmax is $$0/0$$ = `NaN`. With the shift, the largest logit is −1000 and the shifted ones are $$(0, -1, -2)$$. These are the numbers of Figure 1 in reverse order, so the probabilities are $$(0.665, 0.245, 0.090)$$.

## Log-sum-exp

The shift gives correct probabilities, but the cross-entropy loss is minus the *logarithm* of the true class's probability, and that can still fail. Take the logits $$z = (0, 120)$$ in fp32, where the first class is the true one. After subtracting 120 they are $$(-120, 0)$$, so the first probability is $$e^{-120} / (e^{-120} + 1) \approx 10^{-52}$$. This is below the smallest positive fp32 number ($$1.4 \times 10^{-45}$$), so it is stored as 0, and the loss $$-\log 0$$ becomes `inf`. The true loss is an ordinary number, 120.

The way out is to take the logarithm on paper, before computing any number. The log of a fraction is the log of the top minus the log of the bottom:

$$
\log \mathrm{softmax}(z)_i = \log \frac{e^{z_i}}{\sum_j e^{z_j}} = z_i - \log \sum_j e^{z_j} .
$$

The tiny probability never appears. What is left to compute is the log of a sum of exponentials, called the **log-sum-exp**. The sum can still overflow, so pull out $$e^{m}$$ in the same way as before:

$$
\mathrm{LSE}(z) = \log \sum_j e^{z_j} = \log \Big( e^{m} \sum_j e^{z_j - m} \Big) = m + \log \sum_j e^{z_j - m} .
$$

The large part, $$m$$, is added outside the exponential; only moderate numbers are exponentiated. For $$z = (0, 120)$$ we have $$m = 120$$, and the formula gives $$120 + \log(e^{-120} + 1) = 120$$. The loss is this minus the logit of the true class, $$120 - 0 = 120$$, as it should be.

The formulas used in classification all follow from it:

- log-softmax: $$\log \mathrm{softmax}(z)_i = z_i - \mathrm{LSE}(z)$$,
- [[Cross-Entropy and KL Divergence|Cross-Entropy]] loss when $$y$$ is the true class and $$p_y$$ its probability: $$-\log p_y = \mathrm{LSE}(z) - z_y$$. Never compute $$p_y$$ first and then take its log,
- two classes with one logit $$x$$, where the probability is the [[Logistic Regression|Sigmoid]] $$\sigma(x) = 1/(1 + e^{-x})$$: $$\log \sigma(x) = -\log(1 + e^{-x}) = -\mathrm{LSE}(0, -x)$$. Pulling out the larger of the two numbers 0 and $$-x$$ gives $$-\big(\max(0,-x) + \log(1 + e^{-\lvert x \rvert})\big)$$.

**The loss without the probability.** Take $$z = (1000, 1001, 1002)$$ again, with the first class true. The shifted sum was 1.5032 (Figure 1), so $$\mathrm{LSE}(z) = 1002 + \log 1.5032 = 1002 + 0.4076 = 1002.4076$$. The loss is $$-\log p_1 = 1002.4076 - 1000 = 2.4076$$. We never computed $$p_1$$. As a check, Figure 1 gives $$p_1 = 0.0900$$, and $$-\log 0.0900 = 2.408$$.

This is why PyTorch's `cross_entropy` takes logits and applies log-softmax internally. Some code instead adds a tiny number to the probability, as in `log(p + 1e-8)`, so that the log never sees 0. This is the wrong fix. For the logits $$(0, 120)$$ it returns $$-\log 10^{-8} \approx 18.4$$ where the true loss is 120, and nobody notices.

**Sigmoid in fp32.** For $$x = -100$$ the direct formula is $$1/(1 + e^{100})$$. Here $$e^{100} \approx 2.7 \times 10^{43}$$ is above the fp32 maximum of $$3.4 \times 10^{38}$$, so the denominator becomes `inf`, the result is 0, and $$\log 0 = -\infty$$. The stable form gives $$\log \sigma(-100) = -(100 + \log(1 + e^{-100})) = -100.0$$. In PyTorch, BCE stands for binary cross-entropy, the loss for two classes. `BCEWithLogitsLoss` uses the stable form; a sigmoid followed by `BCELoss` does not.

<figure class="nb-fig">
<div class="nb-widget" data-widget="logsumexp" data-config='{"format":"fp16","max":12,"gap":1}'></div>
<figcaption>Try it: softmax, log-sum-exp and the cross-entropy loss of three logits, where m is the largest and the others lie 1 and 2 below it. The naive (textbook) formula and the max shift are computed side by side, with every intermediate result rounded to the chosen format. In fp16 the logits (10, 11, 12) already break the naive softmax, because e¹² ≈ 1.6 × 10⁵ is above the fp16 maximum of 65,504; the shifted version still gives (0.090, 0.245, 0.665). Switch to fp32 and slide m to 89 for overflow (the limit is 88.7), or down to −104, where every exponential is stored as 0 and the result is 0/0. With m = 0 and a spacing of 100 the logits are (−200, −100, 0). If the first class is true, the naive loss −log p₁ is inf, while LSE − z₁ = 0 + 200 = 200 is exact. In bf16 even the logits (1000, 1001, 1002) are rounded, all to 1000, because the floats there are 4 apart.</figcaption>
</figure>

### LSE is a smooth maximum

For $$z = (1, 2, 3)$$ the log-sum-exp is $$3 + \log(e^{-2} + e^{-1} + 1) = 3.41$$, a little above the largest logit, 3. It is always close to the maximum, and we can say how close. Write the sum after the shift as $$S = \sum_j e^{z_j - m}$$. One term (the max) equals 1 and each of the $$K$$ terms is at most 1, so

$$
1 \le S \le K .
$$

Take logs and add $$m$$:

$$
\max_j z_j \le \mathrm{LSE}(z) \le \max_j z_j + \log K .
$$

For the three logits above the upper bound is $$3 + \log 3 = 4.10$$. The upper bound is reached when all logits are equal. When one logit is much larger than the others, LSE is almost exactly the max (Figure 2). Two more facts about LSE:

- Its gradient is softmax: $$\partial\, \mathrm{LSE}(z) / \partial z_i = e^{z_i} / \sum_j e^{z_j} = \mathrm{softmax}(z)_i$$. The cross-entropy loss is $$\mathrm{LSE}(z) - z_y$$, so its gradient is $$\mathrm{softmax}(z) - \text{onehot}(y)$$, where $$\text{onehot}(y)$$ is the vector with a 1 at class $$y$$ and 0 elsewhere.
- Dividing the logits by a temperature $$\tau$$ and multiplying the result by $$\tau$$ brings LSE closer to the maximum when $$\tau$$ is small. The bounds become $$\max_j z_j \le \tau\, \mathrm{LSE}(z/\tau) \le \max_j z_j + \tau \log K$$, so $$\tau\, \mathrm{LSE}(z/\tau) \to \max_j z_j$$ as $$\tau \to 0$$.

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
<figcaption>Figure 2. LSE as a smooth max for two inputs (x and 0): log(eˣ + e⁰) (blue) hugs max(x, 0) (orange, dashed) and is never more than log 2 above it — the gap is largest where the inputs tie, at x = 0. This two-input LSE is also called the softplus function, a smooth version of ReLU.</figcaption>
</figure>

## Stay in log space

The probability of a whole text is the product of the probabilities of its tokens. Suppose a [[Language Models|Language Model]] gives each token of a 1000-token text probability 0.1. The product $$0.1^{1000} = 10^{-1000}$$ underflows to 0 even in fp64 (smallest positive value $$\approx 5 \times 10^{-324}$$). The sum of logs, $$1000 \log 0.1 = 1000 \cdot (-2.30259) = -2302.59$$, is an ordinary number in every format. So work with log-probabilities and add them.

Two other examples: KL divergences are computed from log-probabilities. And a [[VAE|VAE]] (variational autoencoder), whose encoder has to output a variance $$\sigma^2$$, outputs $$\log \sigma^2$$ instead. The network may then output any number, and $$\sigma^2 = e^{\log \sigma^2}$$ is always positive.

## Online softmax

The shift needs the largest logit, but sometimes the logits arrive in blocks and you cannot see them all in advance. In [[Attention|attention]], each row of scores goes through a softmax, and a row can have many thousands of scores. [[FlashAttention]], a memory-saving way to compute attention on a GPU, processes each row block by block.

Take $$z = (1000, 1001 \mid 1002)$$, where the bar shows that the logits arrive in two blocks: first 1000 and 1001, then 1002. We want the shifted sum, the denominator of softmax.

1. **First block.** The largest logit so far is $$m = 1001$$. Shift by it and add up: $$\ell = e^{1000 - 1001} + e^{1001 - 1001} = e^{-1} + 1 = 1.3679$$.
2. **Second block.** It brings a larger logit, 1002. The old terms were shifted by 1001 and should now be shifted by 1002, one more. Subtracting 1 in every exponent is the same as multiplying the old sum by $$e^{-1}$$.
3. **Update.** The new logit itself adds $$e^{1002 - 1002} = 1$$. The new sum is $$1.3679\, e^{-1} + 1 = 0.5032 + 1 = 1.5032$$, the same as in Figure 1.

So two running numbers are enough: the max so far $$m$$, and the shifted sum so far $$\ell = \sum_{\text{seen}} e^{z_j - m}$$, where "seen" means all logits that have arrived. When a new block $$B$$ arrives with its own max $$m_B$$, the two numbers are replaced by $$m'$$ and $$\ell'$$:

$$
m' = \max(m, m_B), \qquad \ell' = \ell \, e^{m - m'} + \sum_{j \in B} e^{z_j - m'} .
$$

The factor $$e^{m - m'}$$ is the $$e^{-1}$$ of the example. Multiplying the old sum by it re-shifts every old term to the new max:

$$
\ell \, e^{m - m'} = \sum_{\text{seen}} e^{z_j - m} \, e^{m - m'} = \sum_{\text{seen}} e^{z_j - m'} .
$$

The output of attention is a sum of value vectors, each multiplied by its $$e^{z_j - m}$$ and divided by $$\ell$$ at the end. FlashAttention builds this sum block by block too, so when the max changes it multiplies the part built so far by the same factor $$e^{m - m'}$$.

## Catastrophic cancellation

Overflow and underflow are loud: you see `inf` or `NaN`. Cancellation is quiet: you get a wrong number. The [[Floating-Point Numbers#Machine epsilon and the rounding error|rounding model]] shows why.

**A small example.** Suppose the computer keeps only 4 significant digits. Take $$a = 1000.4$$ and $$b = 999.6$$.

- $$a$$ is stored as 1000, an error of only 0.04%. $$b$$ fits exactly.
- The true difference is 0.8. The computed one is $$1000 - 999.6 = 0.4$$, which is 50% wrong.

The subtraction itself made no error. The error of 0.4 was already in the stored $$a$$. It was small next to 1000, and it is large next to 0.8.

**In general**, suppose $$a$$ and $$b$$ are already rounded, so we hold $$\hat a = a(1 + \delta_a)$$ and $$\hat b = b(1 + \delta_b)$$ instead. The hats mark stored values, and $$\delta_a$$ and $$\delta_b$$ are their relative rounding errors. Each is at most $$u = \varepsilon/2$$ in size, where $$\varepsilon$$ is the machine epsilon of the format (for fp32, $$u \approx 6 \times 10^{-8}$$). Subtract:

$$
\hat a - \hat b = (a - b) + a\delta_a - b\delta_b .
$$

The relative error of the difference is therefore

$$
\frac{\lvert (\hat a - \hat b) - (a - b) \rvert}{\lvert a - b \rvert} = \frac{\lvert a\delta_a - b\delta_b \rvert}{\lvert a - b \rvert} \le u \cdot \frac{\lvert a \rvert + \lvert b \rvert}{\lvert a - b \rvert} .
$$

The factor $$\kappa = (\lvert a \rvert + \lvert b \rvert)/\lvert a - b \rvert$$ is called the **condition number** of the subtraction. It says by how much the relative error can grow. In the small example $$\kappa = (1000.4 + 999.6)/0.8 = 2500$$, so a stored value that is off by a few hundredths of a percent can make the result off by tens of percent. The closer $$a$$ and $$b$$ are, the larger $$\kappa$$. The subtraction does not create the error; it *reveals* the error already in $$a$$ and $$b$$.

**Example: variance in fp32.** Take $$x = (9999.9,\ 10000,\ 10000.1)$$. The mean is 10000, the deviations from it are $$(-0.1, 0, 0.1)$$, and the variance is the average of their squares, $$(0.01 + 0 + 0.01)/3 \approx 0.0067$$. There are two ways to compute it. Below, $$\mathbb{E}$$ means the average over the three numbers and $$\bar x$$ is their mean.

- **One pass:** $$\mathbb{E}[x^2] - \mathbb{E}[x]^2$$ needs to go through the data only once, but it subtracts two numbers near $$10000^2 = 10^8$$. Near $$10^8$$ the fp32 gap is 8, so each term is only known to within about 4, far more than the answer itself ($$\kappa \approx 2 \times 10^8 / 0.0067 \approx 3 \times 10^{10}$$). Both terms round to exactly $$100{,}000{,}000$$ and the result is 0.
- **Two passes:** $$\mathbb{E}[(x - \bar x)^2]$$ goes through the data once to get the mean and once more for the deviations, so it subtracts the mean *before* squaring. This subtraction is exact and only reveals the rounding already in the inputs: near 10000 the fp32 gap is about 0.001, so 9999.9 is stored as 9999.9004, and the deviations are $$(-0.0996, 0, 0.0996)$$. The result is 0.0066, 0.8% too low instead of 100% wrong.

Welford's algorithm also avoids the problem and needs only one pass. It keeps a running mean and a running sum of squared deviations, and updates both with each new number.

The general lesson: **subtract nearly equal quantities as early as possible, while they are still exact**, or rewrite the formula so the subtraction disappears. The functions `log1p(x)` and `expm1(x)`, found in Python, NumPy and PyTorch, are such rewrites. They compute $$\log(1+x)$$ and $$e^x - 1$$ accurately when $$x$$ is close to 0. In fp64, `log(1 + 1e-17)` is exactly 0 because $$1 + 10^{-17}$$ rounds to 1, while `log1p(1e-17)` returns $$10^{-17}$$.

Figure 3 runs these rewrites against their naive versions over a whole range of inputs.

<figure class="nb-fig">
<img src="/assets/img/notebook/numerical-stability-naive-vs-stable.png" alt="Three panels. a: relative error of log(1 + x) against x from 1e-18 to 1 on log axes; the direct formula is 100 percent wrong below about 6e-8 in fp32 and 1e-16 in fp64 and its error falls like u over x above that, while log1p stays below the unit roundoff of each format. b: relative error of the variance of penguin body masses against an offset added to every mass, from 1 to 10 million grams; the one-pass formula follows a dashed condition-number line up to more than 100 percent error, Welford rises to about 0.2 percent, the two-pass formula stays near 1e-7. c: cross-entropy loss for logits (0, m) against m from 0 to 120; the log-sum-exp form follows the true loss, about m, all the way; the naive softmax becomes infinite at 88.8 and the max-shifted softmax at 104; clamping p with 1e-8 flattens the loss at 18.4." loading="lazy">
<figcaption>Figure 3. Naive formulas against their stable rewrites. (a) The error of log(1 + x): computed directly it is 100% wrong for x below about 6 × 10⁻⁸ in fp32, while log1p stays accurate to the last digit. (b) The variance of 342 penguin masses in fp32, after adding the same offset to all of them: the one-pass formula breaks down as the offset grows (dashed: the error predicted from the condition number), the two-pass formula does not. (c) The loss for logits (0, m) with the first class true, which should be about m: the textbook softmax overflows at m = 88.8, adding 10⁻⁸ to the probability ("clamp") is silently wrong above about 18, and only LSE(z) − z_y is right everywhere. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data (b): Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## What stays in fp32

Rewrites remove most failures, but some operations are kept in higher precision as well. [[Mixed-Precision Training]] does the matrix multiplications, most of the work, in bf16, but runs softmax, the loss, and the means and variances used for normalization in fp32. A small constant helps in one more place: [[Initialization and Normalization|Layer Normalization]] divides by the standard deviation $$\sqrt{\text{variance} + \epsilon}$$, and the small $$\epsilon$$ keeps this from being 0 when all inputs are equal.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Two classes have logits $$z = (500, 500)$$ and the first class is true. What does the textbook softmax give in fp32, and what is the cross-entropy computed as $$\mathrm{LSE}(z) - z_y$$?</summary>

$$e^{500}$$ overflows fp32 (the limit is about $$e^{88.7}$$), so the textbook formula gives `inf / inf` = `NaN`. With the shift, $$\mathrm{LSE}(z) = 500 + \log(1 + 1) = 500 + \log 2$$, and the loss is $$500 + \log 2 - 500 = \log 2 \approx 0.693$$. That is right: two equal logits mean probability 1/2 each, and $$-\log \tfrac{1}{2} = \log 2$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Subtracting the largest logit changes every number that goes into $$e^x$$. Why does it not change the softmax, and why pick the max rather than, say, the mean?</summary>

Shifting by any constant $$c$$ multiplies the numerator and the denominator by the same $$e^{-c}$$, which cancels ([Why the shift is exact](#why-the-shift-is-exact)). With $$c = \max_j z_j$$ every exponent is at most 0, so nothing overflows, and the largest term is exactly 1, so the sum is at least 1 and never 0. The mean gives neither guarantee: logits far above it can still overflow.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">To avoid `log(0)`, a colleague computes the loss as `-log(p + 1e-8)` from softmax probabilities. What is wrong with that?</summary>

It never fails loudly but caps the loss at $$-\log 10^{-8} \approx 18.4$$, so for very wrong predictions both the loss and its gradient are silently wrong. Whenever $$p$$ is not much larger than $$10^{-8}$$, the added number changes the result. The fix is to compute from logits, $$-\log p_y = \mathrm{LSE}(z) - z_y$$, which is what `cross_entropy` does.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Run the online softmax on $$z = (2 \mid 0, 4)$$ in two blocks. What are the running max and sum after each block, and what is $$\mathrm{LSE}(z)$$?</summary>

After the first block, which holds only the logit 2, $$m = 2$$ and $$\ell = e^{2-2} = 1$$. The second block has max 4, so $$m' = 4$$ and $$\ell' = 1 \cdot e^{2-4} + e^{0-4} + e^{4-4} \approx 0.1353 + 0.0183 + 1 = 1.1536$$. Then $$\mathrm{LSE}(z) = 4 + \log 1.1536 \approx 4.143$$, the same as $$\log(e^2 + e^0 + e^4)$$ computed directly.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sensor readings near 1000 vary with a standard deviation of 0.01. Why does $$\mathbb{E}[x^2] - \mathbb{E}[x]^2$$ in fp32 give garbage for their variance, and what should you use instead?</summary>

Both terms are near $$10^6$$, where the gap between fp32 numbers is $$2^{-4} = 0.0625$$, so each can be off by half a gap, about 0.03. The true variance is $$0.01^2 = 10^{-4}$$, some 300 times smaller. The subtraction reveals this error. Use the two-pass formula $$\mathbb{E}[(x - \bar x)^2]$$ or Welford's algorithm, which subtract the mean before squaring ([Catastrophic cancellation](#catastrophic-cancellation)).

</details>

## Learn more

- [Deep Learning book](https://www.deeplearningbook.org/), ch. 4 (Numerical Computation), section 4.1 (Overflow and Underflow): the softmax shift explained in two paragraphs.
- [CS231n notes, Linear Classification](https://cs231n.github.io/linear-classify/): the "Practical issues: Numeric stability" box for the softmax classifier.
- [FlashAttention (Dao et al.)](https://arxiv.org/abs/2205.14135): section 3.1 shows how the max-shifted softmax is computed block by block.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Figure 3: all the numbers.** Naive formulas against their stable rewrites (computed).

(a) log(1 + x) computed directly and with log1p. The direct form returns exactly 0 once x drops below the rounding unit u (about 6 × 10⁻⁸ in fp32, 1.1 × 10⁻¹⁶ in fp64), and above that its relative error is about u/x: rounding 1 + x makes an error of about u, and the answer is only about x. log1p stays below u everywhere (worst case 5.6 × 10⁻⁸ in fp32).

(b) The variance of 342 penguin body masses (mean 4,202 g, standard deviation 801 g) computed in fp32 after adding the same offset to every mass, which leaves the true variance unchanged. The one-pass error follows u·(x̄² + s²)/s² (dashed), where x̄ is the mean after adding the offset and s the standard deviation: the rounding error of E\[x²\], magnified because the result is so much smaller. It passes 10% at an offset of 7.5 × 10⁵ g, and near the largest offsets the result means nothing: it is negative at 4.2 × 10⁶ g, 13 times the true variance at 7.5 × 10⁶ g and 0 at 10⁷ g. The two-pass formula stays within 1.2 × 10⁻⁷ throughout; Welford's streaming update stays within 2.5 × 10⁻³.

(c) Cross-entropy for two logits z = (0, m) with the first class true, in fp32; the true loss is log(1 + eᵐ) ≈ m. The textbook softmax overflows at m = 88.8 and the loss becomes inf; the max-shifted softmax followed by a log lasts until p underflows at m = 104. Clamping with log(p + 10⁻⁸) never fails loudly but caps the loss at 18.4, silently wrong for every m above about 18. Only LSE(z) − z\_y is right everywhere (within 5 × 10⁻⁷).

</div>
