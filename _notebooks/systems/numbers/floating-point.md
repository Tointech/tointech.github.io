---
title: Floating-Point Numbers
updated: 2027-01-01
order: 1
tags: [numerics, hardware]
aliases: [Floating Point, fp32, bf16, fp16]
---

> **Why it matters.** Every weight, activation and gradient in a neural network is a floating-point number, and the format you pick decides how much memory the model takes, how fast the GPU runs, and whether training diverges. Knowing what fp32, fp16, bf16 and fp8 can and cannot represent explains why LLMs train in bf16, why fp16 needs loss scaling, and why some small updates are lost.

**Builds on:** [[Neural Networks]] · [[Gradient Descent]] · [[Momentum and Adam]]<br>**Leads to:** [[Numerical Stability]] · [[Mixed-Precision Training]] · [[Quantization]] · [[Tensor Cores]]
{: .nb-path}

## Scientific notation in base 2

A float is **scientific notation in base 2 with a fixed number of digits**. Just as $$6.25 = 6.25 \times 10^0$$, in binary $$6.25 = 110.01_2 = 1.1001_2 \times 2^2$$. The computer stores three things:

- a **sign** (+ or −),
- an **exponent** (here 2): *where the point floats*, which sets the **range** (how big or small a number can be),
- a **mantissa** (here $$1001$$, the digits after the leading 1): the significant digits, which set the **precision**.

Because the number of significant digits is fixed, floats have a roughly constant *relative* error: they are dense near 0 and sparse for big numbers. Between 1 and 2 there are as many floats as between 1024 and 2048.

## Sign, exponent and mantissa

Take $$6.25 = 1.1001_2 \times 2^2$$ again and store it in fp16, which has 16 bits: 1 for the sign, 5 for the exponent and 10 for the mantissa.

1. **Sign.** The number is positive, so the sign bit is 0. A 1 would mean negative.
2. **Exponent.** The exponent here is 2, but other numbers need a negative one, and 5 bits can only hold the whole numbers 0 to 31. So the format adds a fixed number, called the **bias**, before storing. In fp16 the bias is 15, and the field holds $$2 + 15 = 17$$.
3. **Mantissa.** Every nonzero binary number starts with a 1, so that leading 1 is not stored: it is the **implicit** (or hidden) bit. Only the digits after the point are stored, filled up with zeros to 10 bits: $$1001000000_2 = 576$$. As a fraction they are worth $$576 / 2^{10} = 0.5625$$.

Reading the number back gives $$(1 + 0.5625) \times 2^{17 - 15} = 6.25$$.

The general formula does the same thing. Let $$s$$ be the sign bit, $$E$$ the $$k$$ exponent bits read as a whole number, and $$f$$ the $$p$$ mantissa bits read as a whole number. A **normal** float is worth

$$
x = (-1)^s \times \left(1 + \frac{f}{2^{p}}\right) \times 2^{E - \text{bias}}, \qquad \text{bias} = 2^{k-1} - 1 .
$$

Normal means the ordinary kind; [zero and a few others](#zero-subnormals-infinity-and-nan) have their own rules. Because the leading 1 is not stored, a float gets $$p+1$$ bits of precision for the price of $$p$$.

<figure class="nb-fig">
<svg viewBox="0 0 630 335" width="630" role="img" aria-label="Bit layouts of fp32, fp16, bf16 and two fp8 formats">
<text class="tb" x="4" y="40">fp32</text>
<rect class="f2" fill-opacity="0.35" x="60" y="24" width="16" height="22"/>
<text class="ts tc" x="68.0" y="59">1</text>
<rect class="f3" fill-opacity="0.35" x="76" y="24" width="128" height="22"/>
<text class="ts tc" x="140.0" y="59">exp 8</text>
<rect class="f1" fill-opacity="0.35" x="204" y="24" width="368" height="22"/>
<text class="ts tc" x="388.0" y="59">mantissa 23</text>
<path class="ax thin" stroke-opacity="0.3" d="M76,24v22 M92,24v22 M108,24v22 M124,24v22 M140,24v22 M156,24v22 M172,24v22 M188,24v22 M204,24v22 M220,24v22 M236,24v22 M252,24v22 M268,24v22 M284,24v22 M300,24v22 M316,24v22 M332,24v22 M348,24v22 M364,24v22 M380,24v22 M396,24v22 M412,24v22 M428,24v22 M444,24v22 M460,24v22 M476,24v22 M492,24v22 M508,24v22 M524,24v22 M540,24v22 M556,24v22"/>
<rect class="ax" x="60" y="24" width="512" height="22"/>
<text class="ts" x="60" y="74">range ±3.4×10³⁸ · ε = 2⁻²³ ≈ 1.2×10⁻⁷ (~7 digits)</text>
<text class="tb" x="4" y="122">fp16</text>
<rect class="f2" fill-opacity="0.35" x="60" y="106" width="16" height="22"/>
<text class="ts tc" x="68.0" y="141">1</text>
<rect class="f3" fill-opacity="0.35" x="76" y="106" width="80" height="22"/>
<text class="ts tc" x="116.0" y="141">exp 5</text>
<rect class="f1" fill-opacity="0.35" x="156" y="106" width="160" height="22"/>
<text class="ts tc" x="236.0" y="141">mantissa 10</text>
<path class="ax thin" stroke-opacity="0.3" d="M76,106v22 M92,106v22 M108,106v22 M124,106v22 M140,106v22 M156,106v22 M172,106v22 M188,106v22 M204,106v22 M220,106v22 M236,106v22 M252,106v22 M268,106v22 M284,106v22 M300,106v22"/>
<rect class="ax" x="60" y="106" width="256" height="22"/>
<text class="ts" x="328" y="122">range ±65,504 · ε = 2⁻¹⁰ ≈ 9.8×10⁻⁴ (~3 digits)</text>
<text class="tb" x="4" y="178">bf16</text>
<rect class="f2" fill-opacity="0.35" x="60" y="162" width="16" height="22"/>
<text class="ts tc" x="68.0" y="197">1</text>
<rect class="f3" fill-opacity="0.35" x="76" y="162" width="128" height="22"/>
<text class="ts tc" x="140.0" y="197">exp 8</text>
<rect class="f1" fill-opacity="0.35" x="204" y="162" width="112" height="22"/>
<text class="ts tc" x="260.0" y="197">mantissa 7</text>
<path class="ax thin" stroke-opacity="0.3" d="M76,162v22 M92,162v22 M108,162v22 M124,162v22 M140,162v22 M156,162v22 M172,162v22 M188,162v22 M204,162v22 M220,162v22 M236,162v22 M252,162v22 M268,162v22 M284,162v22 M300,162v22"/>
<rect class="ax" x="60" y="162" width="256" height="22"/>
<text class="ts" x="328" y="178">range ±3.4×10³⁸ · ε = 2⁻⁷ ≈ 7.8×10⁻³ (~2 digits)</text>
<text class="tb" x="4" y="234">fp8</text>
<text class="ts" x="4" y="248">E4M3</text>
<rect class="f2" fill-opacity="0.35" x="60" y="218" width="16" height="22"/>
<text class="ts tc" x="68.0" y="253">1</text>
<rect class="f3" fill-opacity="0.35" x="76" y="218" width="64" height="22"/>
<text class="ts tc" x="108.0" y="253">exp 4</text>
<rect class="f1" fill-opacity="0.35" x="140" y="218" width="48" height="22"/>
<text class="ts tc" x="164.0" y="253">3</text>
<path class="ax thin" stroke-opacity="0.3" d="M76,218v22 M92,218v22 M108,218v22 M124,218v22 M140,218v22 M156,218v22 M172,218v22"/>
<rect class="ax" x="60" y="218" width="128" height="22"/>
<text class="ts" x="200" y="234">range ±448 · ε = 2⁻³ = 0.125</text>
<text class="tb" x="4" y="290">fp8</text>
<text class="ts" x="4" y="304">E5M2</text>
<rect class="f2" fill-opacity="0.35" x="60" y="274" width="16" height="22"/>
<text class="ts tc" x="68.0" y="309">1</text>
<rect class="f3" fill-opacity="0.35" x="76" y="274" width="80" height="22"/>
<text class="ts tc" x="116.0" y="309">exp 5</text>
<rect class="f1" fill-opacity="0.35" x="156" y="274" width="32" height="22"/>
<text class="ts tc" x="172.0" y="309">2</text>
<path class="ax thin" stroke-opacity="0.3" d="M76,274v22 M92,274v22 M108,274v22 M124,274v22 M140,274v22 M156,274v22 M172,274v22"/>
<rect class="ax" x="60" y="274" width="128" height="22"/>
<text class="ts" x="200" y="290">range ±57,344 · ε = 2⁻² = 0.25</text>
<rect class="f2" fill-opacity="0.35" x="60" y="4" width="10" height="10"/>
<text class="ts" x="74" y="13">sign</text>
<rect class="f3" fill-opacity="0.35" x="110" y="4" width="10" height="10"/>
<text class="ts" x="124" y="13">exponent (sets the range)</text>
<rect class="f1" fill-opacity="0.35" x="270" y="4" width="10" height="10"/>
<text class="ts" x="284" y="13">mantissa (sets the precision)</text>
</svg>
<figcaption>Figure 1. Bit layouts, one box per bit. bf16 keeps fp32's 8 exponent bits (same range) but only 7 mantissa bits; fp16 trades range for precision. fp8 comes in two flavours: E4M3 (more precision, used for weights and activations) and E5M2 (more range, used for gradients).</figcaption>
</figure>

### Decoding a float bit by bit

Take the fp16 pattern `0 10010 1001000000` ($$k = 5$$, $$p = 10$$, bias $$= 2^4 - 1 = 15$$):

1. Sign bit 0: the number is positive.
2. Exponent field $$10010_2 = 18$$. Subtract the bias: $$18 - 15 = 3$$.
3. Mantissa field $$1001000000_2 = 576$$. Put the hidden 1 back: $$1 + 576/1024 = 1.5625$$.
4. Multiply: $$x = +1.5625 \times 2^3 = 12.5$$.

The same steps work for every format; only $$k$$, $$p$$ and the bias change. bf16 is special in one way: it is exactly the **top 16 bits of an fp32** (1 sign, 8 exponent, the first 7 mantissa bits). For example fp32 π is `0x40490FDB` and bf16 π is `0x4049`, which decodes to 3.140625. Converting fp32 to bf16 is therefore just rounding away the low 16 bits, and bf16 inherits fp32's range unchanged.

### Encoding −6.25 by hand

Going the other way, write the magnitude in base-2 scientific notation: $$6.25 = 1.5625 \times 2^2$$ and $$0.5625 = 0.1001_2$$. So: sign 1; exponent $$2 + 127 = 129 = 10000001_2$$; mantissa $$1001$$ followed by 19 zeros. The 32 bits are `1 10000001 10010000000000000000000` = `0xC0C80000`.

<figure class="nb-fig">
<div class="nb-widget" data-widget="float-bits" data-config='{"format":"fp32","value":-6.25}'></div>
<figcaption>Try it: the bits of −6.25 in fp32, as computed above. Type 0.1 to see the rounding error discussed below, switch the format to bf16 and type 257 or 1.001, or type 1e-8 in fp16. Click any bit to flip it: the exponent bits jump by powers of two, the last mantissa bit moves by one gap.</figcaption>
</figure>

### Why the exponent is biased

The exponent can be negative, but it is stored as an unsigned field with an offset (the bias) instead of in two's complement. Two reasons:

- With the exponent in the high bits and stored this way, larger positive floats have larger bit patterns, so hardware can compare floats almost like integers.
- The two extreme fields are reserved (next section), and the bias splits the rest about evenly between large and small numbers. For fp16, $$E$$ runs from 1 to 30, so the exponent runs from $$1 - 15 = -14$$ to $$30 - 15 = 15$$.

That gives the range. The largest fp16 value uses $$E = 30$$ and all mantissa bits set:

$$
x_{\max} = (2 - 2^{-10}) \times 2^{15} = 65{,}504 ,
$$

just under $$2^{\text{bias}+1} = 2^{16}$$. The smallest normal value uses $$E = 1$$ and $$f = 0$$: $$2^{1 - \text{bias}} = 2^{-14} \approx 6.1 \times 10^{-5}$$.

### Zero, subnormals, infinity and NaN

The formula above always puts a 1 in front of the point, so it can never give exactly 0, and it cannot express infinity either. So two values of the exponent field are taken out of normal use and get their own meaning:

- **$$E$$ all ones** encodes $$\pm\infty$$ (when $$f = 0$$) and NaN (when $$f \ne 0$$). Overflow produces `inf`; undefined results such as $$\infty - \infty$$ or $$0/0$$ produce NaN.
- **$$E$$ all zeros** encodes 0 (when $$f = 0$$) and the **subnormal** numbers (when $$f \ne 0$$).

**Why subnormals are needed.** In fp16 the smallest normal number is $$2^{-14}$$, and the next one is only $$2^{-24}$$ further up. With nothing between 0 and $$2^{-14}$$, the step down to 0 would be a thousand times larger than the steps just above. Two different numbers near $$2^{-14}$$ could then have a difference that is stored as 0.

**How they work.** For subnormals the hidden bit is 0 instead of 1, and the exponent is pinned at its minimum:

$$
x = (-1)^s \times \frac{f}{2^{p}} \times 2^{1 - \text{bias}} .
$$

Counting $$f = 1, 2, 3, \ldots$$ gives evenly spaced values that fill the gap above 0. They are $$2^{1-\text{bias}-p}$$ apart, which is $$2^{-24} \approx 6.0 \times 10^{-8}$$ in fp16.

**What they cost.** A subnormal has fewer significant bits (leading zeros in $$f$$ waste precision), and some hardware modes flush them to zero for speed.

The fp8 formats bend these rules. E4M3 has no infinities and only one NaN pattern per sign, so it uses the top exponent for ordinary numbers too. Its largest value is $$1.75 \times 2^{8} = 448$$, not the $$(2 - 2^{-3}) \times 2^{7} = 240$$ that the rule above would give. E5M2 follows the IEEE conventions: $$1.75 \times 2^{15} = 57{,}344$$.

**fp16's narrow range in practice.** $$300 \times 300 = 90{,}000 > 65{,}504$$ overflows to `inf`. At the other end, the smallest fp16 subnormal is $$2^{-24} \approx 6.0 \times 10^{-8}$$, so a gradient of $$10^{-8}$$ rounds to 0, and so does Adam's default $$\epsilon = 10^{-8}$$.

## The gap between floats

Because the mantissa has a fixed number of bits, every power of two starts a new block with the same number of evenly spaced values: the **absolute** gap doubles at each power of two, the **relative** gap stays about $$\varepsilon$$. Near 0 the subnormals take over and the gap stops shrinking.

<figure class="nb-fig">
<div class="nb-widget" data-widget="number-line" data-config='{"formats":["bf16","fp16"],"around":256}'></div>
<figcaption>Try it: every tick is a number the format can store, in a window around 256. Left of 256 bf16 has a gap of 1, right of it 2; fp16 has 8× more values everywhere. Slide the magnitude up toward 65,504 and fp16 runs out of range while bf16 continues; slide it below 2⁻¹⁴ and fp16’s gap stops shrinking (subnormals). Choose fp8 E5M2 and E4M3 near 1–8 to see the blocks with only 4 or 8 values each.</figcaption>
</figure>

### Machine epsilon and the rounding error

Storing a number moves it to the nearest float. How far can it move? Here is bf16, which has $$p = 7$$ mantissa bits, at three places:

| Starting at | Gap to the next float | Largest rounding error (half a gap) | Error as a share of the number |
| --- | --- | --- | --- |
| 1 | 1/128 ≈ 0.0078 | 0.0039 | 0.39% |
| 8 | 8/128 = 0.0625 | 0.031 | 0.39% |
| 1,024 | 1,024/128 = 8 | 4 | 0.39% |

Larger numbers have larger gaps, so the error grows with the number. As a share of the number it stays the same.

**In general**, look at the floats between $$2^e$$ and $$2^{e+1}$$, a range called a "binade". The exponent is fixed and the mantissa takes all $$2^p$$ values, so there are $$2^p$$ evenly spaced floats with gap

$$
\text{gap} = \frac{2^{e+1} - 2^e}{2^p} = 2^{e} \cdot 2^{-p} .
$$

For $$e = 0$$ this is the gap between 1 and the next float, the **machine epsilon** $$\varepsilon = 2^{-p}$$.

Rounding to the nearest float (the default, with ties going to the float whose last bit is 0) moves a real number $$x$$ in this binade by at most half a gap. Since $$\lvert x \rvert \ge 2^e$$, the relative error is

$$
\frac{\lvert x - \mathrm{fl}(x) \rvert}{\lvert x \rvert} \le \frac{2^{e} \cdot 2^{-p-1}}{2^e} = 2^{-p-1} = \frac{\varepsilon}{2} .
$$

The bound does not depend on $$e$$: every float carries the same *relative* precision, whatever its size. Two consequences used throughout this chapter:

- Each arithmetic operation behaves like the exact result times $$(1 + \delta)$$ with $$\lvert \delta \rvert \le \varepsilon/2$$. [[Numerical Stability]] uses this model to see how errors grow.
- $$1 + \delta$$ rounds back to exactly 1 when $$\delta < \varepsilon/2$$. Updates much smaller than the weight they are added to disappear (next sections).

$$p + 1$$ bits are worth $$(p+1) \log_{10} 2$$ decimal digits: about 7.2 for fp32, 3.3 for fp16 and 2.4 for bf16.

### Numbers that cannot be stored exactly

In binary $$0.1 = 0.0001100110011\ldots_2$$ repeats forever, so it gets rounded: fp32 stores $$0.100000001490116\ldots$$ and fp64 stores $$0.1000000000000000055511\ldots$$ That is why, in Python (fp64), `0.1 + 0.2` gives `0.30000000000000004` and `0.1 + 0.2 == 0.3` is `False`. Never test floats with `==`; compare with a tolerance, e.g. $$\lvert a - b \rvert \le 10^{-6} \max(\lvert a \rvert, \lvert b \rvert)$$.

π fares no better: fp32 stores $$3.1415927$$; fp16 and bf16 both store $$3.140625$$. Integers are exact in fp32 only up to $$2^{24} = 16{,}777{,}216$$ (so $$16{,}777{,}217$$ becomes $$16{,}777{,}216$$), and in bf16 only up to 256 (so 257 becomes 256).

### Lost updates and non-associative sums

A weight $$w = 1.0$$ receives an update of $$0.001$$. In bf16 the gap above 1 is $$\varepsilon = 2^{-7} = 0.0078125$$, and $$0.001 < \varepsilon/2 = 0.0039$$, so $$1.0 + 0.001$$ rounds to exactly $$1.0$$: the update vanishes. In fp32 the same sum is $$1.001$$. This is why [[Mixed-Precision Training]] keeps an fp32 master copy of the weights.

Rounding after every operation also breaks the laws of algebra. Float addition is not associative: in fp32, $$(10^8 + 1) - 10^8 = 0$$ but $$(10^8 - 10^8) + 1 = 1$$ (the gap between floats near $$10^8$$ is 8). Different reduction orders on a GPU therefore give slightly different results run to run.

Figure 2 shows what these rounding effects add up to over many operations.

<figure class="nb-fig">
<img src="/assets/img/notebook/floating-point-rounding-at-work.png" alt="Three panels. a: log-log plot of a running sum of 0.01 against the number of additions; the fp32 sum follows the exact line to about 10,000, the fp16 sum goes flat at 32 after 2,798 additions and the bf16 sum goes flat at 4 after 350 additions. b: error of dot products of bf16 inputs against their length from 16 to 16,384 on log axes; with a bf16 accumulator the error grows from 0.5 to 9 percent, with fp16 from 0.06 to 1.1 percent, with fp32 it stays between 1e-8 and 1.3e-6. c: excess training loss on a log scale over 3000 gradient steps of linear regression on penguins; fp32 weights fall below 1e-8, bf16 compute with fp32 master weights levels off near 2e-6, and weights stored in bf16 stop improving after about 200 steps at 0.17." loading="lazy">
<figcaption>Figure 2. What rounding does over many operations. (a) Add 0.01 again and again: bf16 gets stuck at 4 and fp16 at 32, where 0.01 is less than half the gap between floats; fp32 keeps going but drifts. (b) The error of long dot products of bf16 vectors, by the format of the running sum: up to 8.8% in bf16, almost nothing in fp32. (c) Training with bf16 weights stops early, because small updates round away; keeping an fp32 master copy fixes it. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data (c): Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Choosing between range and precision

The formats used in deep learning, side by side:

| format | bits (s/e/m) | largest value | smallest normal | $$\varepsilon$$ | bytes per 7B params |
|---|---|---|---|---|---|
| fp32 | 1/8/23 | $$\approx 3.4 \times 10^{38}$$ | $$\approx 1.2 \times 10^{-38}$$ | $$2^{-23} \approx 1.2 \times 10^{-7}$$ | 28 GB |
| fp16 | 1/5/10 | 65,504 | $$\approx 6.1 \times 10^{-5}$$ | $$2^{-10} \approx 9.8 \times 10^{-4}$$ | 14 GB |
| bf16 | 1/8/7 | $$\approx 3.4 \times 10^{38}$$ | $$\approx 1.2 \times 10^{-38}$$ | $$2^{-7} \approx 7.8 \times 10^{-3}$$ | 14 GB |
| fp8 E4M3 | 1/4/3 | 448 | $$2^{-6}$$ | $$2^{-3}$$ | 7 GB |
| fp8 E5M2 | 1/5/2 | 57,344 | $$2^{-14}$$ | $$2^{-2}$$ | 7 GB |

The table shows the trade-off. fp16 and bf16 both have 16 bits; they split them differently. Moving 3 bits from the mantissa to the exponent (fp16 to bf16) raises the largest value from 65,504 to $$3.4 \times 10^{38}$$ and makes the gap $$2^3 = 8$$ times coarser.

For training this is the right trade. Activations and gradients span many orders of magnitude, and one value outside the range becomes `inf` or 0, which can wreck a run. Coarse precision, by contrast, adds rounding noise far smaller than the noise of [[Stochastic Gradient Descent|stochastic gradients]]. The places where precision does matter, long sums and the weight update, are kept in fp32 ([[Mixed-Precision Training]]).

Recent GPUs go one step further and multiply 4-bit floats: 1 sign, 2 exponent and 1 mantissa bit, with no codes spent on infinity or NaN. Their only magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6, so these formats need a separate scale factor for every block of 16 or 32 values ([[Quantization#MXFP4 and NVFP4|MXFP4 and NVFP4]]).

## What the formats mean for training and serving

- [[Mixed-Precision Training]] computes in bf16/fp16 but keeps fp32 master weights (see lost updates above) and, for fp16, scales the loss so small gradients do not underflow (see fp16's range above).
- [[Numerical Stability]]: $$e^{x}$$ overflows fp32 already for $$x > 88.7$$, so softmax and cross-entropy need the log-sum-exp trick.
- [[How a GPU Works#Tensor Cores|Tensor Cores]] multiply bf16/fp16/fp8 inputs but accumulate sums in fp32, because adding thousands of products in bf16 would lose most digits.
- [[FLOPs and Memory of a Transformer]]: bytes per parameter (4, 2 or 1) directly set how many GPUs a model needs; [[Momentum and Adam|Adam]] states are usually kept in fp32.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Encode 0.75 in bf16: give the sign, exponent field and mantissa field, and the 16 bits in hex.</summary>

$$0.75 = 1.1_2 \times 2^{-1}$$, so the sign is 0, the exponent field is $$-1 + 127 = 126 = 01111110_2$$, and the mantissa is $$1000000$$ (the leading 1 is hidden). The bits `0 01111110 1000000` are `0x3F40`, which is also the top half of fp32's `0x3F400000`.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">fp16 has three more mantissa bits than bf16. Why do large models train in bf16 anyway?</summary>

bf16 keeps fp32's 8 exponent bits and so its range, up to about $$3.4 \times 10^{38}$$, while fp16 overflows above 65,504 and has nothing between 0 and about $$6 \times 10^{-8}$$. In training a single value out of range becomes `inf` or 0 and can wreck the run, whereas bf16's coarser rounding is small next to the noise of stochastic gradients ([Range versus precision](#choosing-between-range-and-precision)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Someone runs the whole Adam update in fp16, including the denominator $$\sqrt{v} + \epsilon$$ with the default $$\epsilon = 10^{-8}$$. What goes wrong?</summary>

The smallest fp16 subnormal is $$2^{-24} \approx 6 \times 10^{-8}$$, so $$10^{-8}$$ rounds to 0 and $$\epsilon$$ no longer protects the division: where $$v$$ underflows to 0 the update becomes `inf` or NaN. Small squared gradients in $$v$$ underflow for the same reason. This is why optimizer state is kept in fp32.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In bf16, $$1.0 + 0.001$$ rounds back to $$1.0$$. What does $$0.01 + 0.001$$ give in bf16, and why the difference?</summary>

About 0.011: $$0.01$$ lies between $$2^{-7}$$ and $$2^{-6}$$, where the gap is $$2^{-7} \cdot 2^{-7} = 2^{-14} \approx 6.1 \times 10^{-5}$$, so an update of $$0.001$$ is many gaps wide and survives (rounded by at most half a gap). Precision is relative: an update is lost when it is smaller than about $$\varepsilon/2 \approx 0.4\%$$ of the number it is added to, not when it is small in absolute terms.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two GPU runs with the same seed and data give losses that differ in the sixth digit. Is that a bug?</summary>

Not necessarily. Float addition is not associative, and parallel reductions on a GPU may add the same numbers in a different order from run to run, so results differ by rounding ([Lost updates and non-associative sums](#lost-updates-and-non-associative-sums)). Bitwise-identical runs need deterministic kernels, usually at some cost in speed.

</details>

## Learn more

- [Deep Learning book](https://www.deeplearningbook.org/), ch. 4 (Numerical Computation): overflow, underflow and conditioning in ML terms.
- [Mixed Precision Training (Micikevicius et al.)](https://arxiv.org/abs/1710.03740): sections on fp16 range, master weights and loss scaling, with gradient histograms.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lecture on resource accounting covers fp32/fp16/bf16/fp8 and their memory cost.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Rounding at work over many operations (computed).

(a) Add 0.01 to a running sum and round after every addition. bf16 stops at 4 after 350 additions: there the gap between floats is 2⁻⁵ = 0.031, and 0.01 is less than half of it, so every further addition rounds away. fp16 stops at 32 after 2,798 additions for the same reason. fp32 keeps going but drifts: after 10⁶ additions it holds 9,865 instead of 10,000.

(b) Dot products of random bf16 vectors, as a Tensor Core computes them, with the running sum kept in bf16, fp16 or fp32. The error, relative to the typical size of the sum, reaches 8.8% at length 16,384 with a bf16 accumulator, 1.1% with fp16 and 1.3 × 10⁻⁶ with fp32.

(c) Gradient descent (η = 0.01) on a linear regression predicting body mass from three measurements of 342 penguins. With the weights stored in bf16 the small updates round away: the weights stop moving after about 200 steps with the loss still 0.17 kg² above the optimum (the optimal loss is 0.15 kg², so the error has doubled). Computing in bf16 but adding the updates to an fp32 master copy, as in mixed-precision training, levels off only about 2 × 10⁻⁶ kg² above the optimum.

</div>
