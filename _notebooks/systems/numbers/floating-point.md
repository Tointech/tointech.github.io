---
title: Floating-Point Numbers
status: leaf
updated: 2026-12-05
order: 1
tags: [numerics, hardware]
aliases: [Floating Point, fp32, bf16, fp16]
---
> **Why it matters.** Every weight, activation and gradient in a neural network is a floating-point number, and the format you pick decides how much memory the model takes, how fast the GPU runs, and whether training quietly diverges. Knowing what fp32, fp16, bf16 and fp8 can and cannot represent explains why LLMs train in bf16, why fp16 needs loss scaling, and why some updates silently vanish.

**Builds on:** [[Neural Networks]] · [[Gradient Descent]] · [[Momentum and Adam]]<br>**Leads to:** [[Numerical Stability]] · [[Mixed-Precision Training]] · [[Quantization]] · [[Tensor Cores]]
{: .nb-path}

## Intuition
A float is **scientific notation in base 2 with a fixed number of digits**. Just as $$6.25 = 6.25 \times 10^0$$, in binary $$6.25 = 110.01_2 = 1.1001_2 \times 2^2$$. The computer stores three things:

- a **sign** (+ or −),
- an **exponent** (here 2): *where the point floats*, which sets the **range** (how big or small a number can be),
- a **mantissa** (here $$1001$$, the digits after the leading 1): the significant digits, which set the **precision**.

Because the number of significant digits is fixed, floats have a roughly constant *relative* error: they are dense near 0 and sparse for big numbers. Between 1 and 2 there are as many floats as between 1024 and 2048.

## The idea
A normal float with sign bit $$s$$, exponent field $$E$$ ($$k$$ bits) and mantissa field $$f$$ ($$p$$ bits) stores

$$
x = (-1)^s \times \left(1 + \frac{f}{2^{p}}\right) \times 2^{E - \text{bias}}, \qquad \text{bias} = 2^{k-1} - 1 .
$$

- The leading 1 is implicit ("hidden bit"), so $$p$$ stored bits give $$p+1$$ bits of precision.
- $$E$$ all zeros encodes 0 and the tiny *subnormal* numbers; $$E$$ all ones encodes $$\pm\infty$$ and NaN.
- **Machine epsilon** $$\varepsilon = 2^{-p}$$ is the gap between 1 and the next float. Rounding any real number to the nearest float has relative error at most $$\varepsilon/2$$, and $$1 + \delta$$ rounds back to exactly 1 when $$\delta < \varepsilon/2$$.
- **Range** comes from the exponent: the largest value is just under $$2^{\text{bias}+1}$$, the smallest normal value is $$2^{1-\text{bias}}$$.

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

| format | bits (s/e/m) | largest value | smallest normal | $$\varepsilon$$ | bytes per 7B params |
|---|---|---|---|---|---|
| fp32 | 1/8/23 | $$\approx 3.4 \times 10^{38}$$ | $$\approx 1.2 \times 10^{-38}$$ | $$2^{-23} \approx 1.2 \times 10^{-7}$$ | 28 GB |
| fp16 | 1/5/10 | 65,504 | $$\approx 6.1 \times 10^{-5}$$ | $$2^{-10} \approx 9.8 \times 10^{-4}$$ | 14 GB |
| bf16 | 1/8/7 | $$\approx 3.4 \times 10^{38}$$ | $$\approx 1.2 \times 10^{-38}$$ | $$2^{-7} \approx 7.8 \times 10^{-3}$$ | 14 GB |
| fp8 E4M3 | 1/4/3 | 448 | $$2^{-6}$$ | $$2^{-3}$$ | 7 GB |
| fp8 E5M2 | 1/5/2 | 57,344 | $$2^{-14}$$ | $$2^{-2}$$ | 7 GB |

<figure class="nb-fig">
<svg viewBox="0 0 600 115" width="600" role="img" aria-label="Representable numbers of a toy float format with 2 mantissa bits">
<line class="ax" x1="30" y1="60" x2="590" y2="60"/>
<line class="ax" x1="30" y1="60" x2="30" y2="66"/>
<text class="ts tc" x="30" y="80">0</text>
<line class="ax" x1="100" y1="60" x2="100" y2="66"/>
<text class="ts tc" x="100" y="80">1</text>
<line class="ax" x1="170" y1="60" x2="170" y2="66"/>
<text class="ts tc" x="170" y="80">2</text>
<line class="ax" x1="240" y1="60" x2="240" y2="66"/>
<text class="ts tc" x="240" y="80">3</text>
<line class="ax" x1="310" y1="60" x2="310" y2="66"/>
<text class="ts tc" x="310" y="80">4</text>
<line class="ax" x1="380" y1="60" x2="380" y2="66"/>
<text class="ts tc" x="380" y="80">5</text>
<line class="ax" x1="450" y1="60" x2="450" y2="66"/>
<text class="ts tc" x="450" y="80">6</text>
<line class="ax" x1="520" y1="60" x2="520" y2="66"/>
<text class="ts tc" x="520" y="80">7</text>
<line class="ax" x1="590" y1="60" x2="590" y2="66"/>
<text class="ts tc" x="590" y="80">8</text>
<circle class="f1" cx="47.5" cy="60" r="3.5"/>
<circle class="f1" cx="51.9" cy="60" r="3.5"/>
<circle class="f1" cx="56.2" cy="60" r="3.5"/>
<circle class="f1" cx="60.6" cy="60" r="3.5"/>
<circle class="f1" cx="65.0" cy="60" r="3.5"/>
<circle class="f1" cx="73.8" cy="60" r="3.5"/>
<circle class="f1" cx="82.5" cy="60" r="3.5"/>
<circle class="f1" cx="91.2" cy="60" r="3.5"/>
<circle class="f2" cx="100.0" cy="60" r="3.5"/>
<circle class="f1" cx="117.5" cy="60" r="3.5"/>
<circle class="f1" cx="135.0" cy="60" r="3.5"/>
<circle class="f1" cx="152.5" cy="60" r="3.5"/>
<circle class="f2" cx="170.0" cy="60" r="3.5"/>
<circle class="f1" cx="205.0" cy="60" r="3.5"/>
<circle class="f1" cx="240.0" cy="60" r="3.5"/>
<circle class="f1" cx="275.0" cy="60" r="3.5"/>
<circle class="f2" cx="310.0" cy="60" r="3.5"/>
<circle class="f1" cx="380.0" cy="60" r="3.5"/>
<circle class="f1" cx="450.0" cy="60" r="3.5"/>
<circle class="f1" cx="520.0" cy="60" r="3.5"/>
<path class="c2" d="M100.0,44 L100.0,40 L117.5,40 L117.5,44"/>
<text class="ts tc" x="108.8" y="34">gap 0.25</text>
<path class="c2" d="M170.0,44 L170.0,40 L205.0,40 L205.0,44"/>
<text class="ts tc" x="187.5" y="34">gap 0.5</text>
<path class="c2" d="M310.0,44 L310.0,40 L380.0,40 L380.0,44"/>
<text class="ts tc" x="345.0" y="34">gap 1</text>
<text class="ts" x="30" y="104">0.25 0.3125 … : the same 4 steps per power of two, so gaps double each time</text>
</svg>
<figcaption>Figure 2. Every number a toy float with 2 mantissa bits can represent between 0.25 and 7. Each power of two (orange) starts a new block of 4 equally spaced values, so the gap doubles from block to block: absolute spacing grows, relative spacing stays the same. Real formats behave the same way with more points per block.</figcaption>
</figure>

## Worked example
**1. Encode −6.25 in fp32.** $$6.25 = 1.5625 \times 2^2$$ and $$0.5625 = 0.1001_2$$. So: sign 1; exponent $$2 + 127 = 129 = 10000001_2$$; mantissa $$1001$$ followed by 19 zeros. The 32 bits are `1 10000001 10010000000000000000000` = `0xC0C80000`.

**2. 0.1 is not representable.** In binary $$0.1 = 0.0001100110011\ldots_2$$ repeats forever, so it gets rounded: fp32 stores $$0.100000001490116\ldots$$ and fp64 stores $$0.1000000000000000055511\ldots$$ That is why, in Python (fp64), `0.1 + 0.2` gives `0.30000000000000004` and `0.1 + 0.2 == 0.3` is `False`.

**3. Precision: π in three formats.** fp32 stores $$3.1415927$$; fp16 and bf16 both store $$3.140625$$. Integers are exact in fp32 only up to $$2^{24} = 16{,}777{,}216$$ (so $$16{,}777{,}217$$ becomes $$16{,}777{,}216$$), and in bf16 only up to 256 (so 257 becomes 256).

**4. A lost weight update.** A weight $$w = 1.0$$ receives an update of $$0.001$$. In bf16 the gap above 1 is $$\varepsilon = 2^{-7} = 0.0078125$$, and $$0.001 < \varepsilon/2 = 0.0039$$, so $$1.0 + 0.001$$ rounds to exactly $$1.0$$: the update vanishes. In fp32 the same sum is $$1.001$$. This is why [[Mixed-Precision Training]] keeps an fp32 master copy of the weights.

**5. fp16 range traps.** $$300 \times 300 = 90{,}000 > 65{,}504$$ overflows to `inf`. At the other end, the smallest fp16 subnormal is $$2^{-24} \approx 6.0 \times 10^{-8}$$, so a gradient of $$10^{-8}$$ — or Adam's default $$\epsilon = 10^{-8}$$ — rounds to 0.

## Where it shows up
- [[Mixed-Precision Training]] computes in bf16/fp16 but keeps fp32 master weights (example 4) and, for fp16, scales the loss so small gradients do not underflow (example 5).
- [[Numerical Stability]]: $$e^{x}$$ overflows fp32 already for $$x > 88.7$$, so softmax and cross-entropy need the log-sum-exp trick.
- [[Quantization]] goes below 8-bit floats to int8/int4 grids for inference.
- [[Tensor Cores]] multiply bf16/fp16/fp8 inputs but accumulate sums in fp32, because adding thousands of products in bf16 would lose most digits.
- [[FLOPs and Memory of a Transformer]]: bytes per parameter (4, 2 or 1) directly set how many GPUs a model needs; [[Momentum and Adam|Adam]] states are usually kept in fp32.

## Pitfalls
- **Never test floats with `==`.** Compare with a tolerance, e.g. $$\lvert a - b \rvert \le 10^{-6} \max(\lvert a \rvert, \lvert b \rvert)$$.
- **Float addition is not associative.** In fp32, $$(10^8 + 1) - 10^8 = 0$$ but $$(10^8 - 10^8) + 1 = 1$$ (the gap between floats near $$10^8$$ is 8). Different reduction orders on a GPU therefore give slightly different results run to run.
- **fp16 ≠ bf16.** Same 16 bits, opposite trade-off: fp16 has more precision but overflows at 65,504; bf16 has fp32's range but only 2–3 significant digits.

## Learn more
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 4 (Numerical Computation): overflow, underflow and conditioning in ML terms.
- [Mixed Precision Training (Micikevicius et al.)](https://arxiv.org/abs/1710.03740): sections on fp16 range, master weights and loss scaling, with gradient histograms.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lecture on resource accounting covers fp32/fp16/bf16/fp8 and their memory cost.
