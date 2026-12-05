---
title: Quantization
status: leaf
updated: 2026-12-05
order: 4
tags: [numerics, inference]
aliases: [int8, int4]
---
> **Why it matters.** When a language model generates text one token at a time, the GPU spends most of its time *reading weights from memory*, not multiplying. Storing weights in 8 or 4 bits instead of 16 cuts that traffic and the memory footprint by 2–4×: a 70B model drops from about 140 GB in bf16 to about 36 GB in 4-bit, small enough for one 80 GB GPU. Quantization is how most open models are actually served and run on laptops.

**Builds on:** [[Floating-Point Numbers]] · [[Numerical Stability]] · [[Mixed-Precision Training]] · [[Language Models]]<br>**Leads to:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Intuition
Quantization is **rounding onto a ruler with few marks**. An int8 ruler has 256 marks, int4 only 16. You choose where the ruler sits (its scale, and possibly an offset) so that it covers the values you care about, then snap every number to its nearest mark. You store the small integer plus one shared scale per tensor, row or group.

Neural network weights are mostly small and bell-shaped, so a well-placed ruler loses little. The enemy is **outliers**: one huge value stretches the ruler so much that all the ordinary values fall onto the same few marks (Figure 1, bottom).

## The idea
**Affine (asymmetric) quantization** to $$b$$ bits, with scale $$s > 0$$ and integer zero-point $$z$$:

$$
q = \mathrm{clamp}\!\left(\mathrm{round}\!\left(\frac{x}{s}\right) + z,\ q_{\min},\ q_{\max}\right), \qquad \hat{x} = s\,(q - z) .
$$

**Symmetric absmax** quantization, the common choice for weights, sets $$z = 0$$ and $$s = \max_i \lvert x_i \rvert / (2^{b-1} - 1)$$, so int8 uses levels $$-127 \dots 127$$ and int4 uses $$-7 \dots 7$$.

- **Error:** for values inside the range, $$\lvert x - \hat{x} \rvert \le s/2$$. The step $$s$$ grows with the largest value, so outliers hurt everyone sharing that scale.
- **Granularity:** one scale per tensor (cheapest, least accurate), per output channel (row), or per **group** of e.g. 128 consecutive weights (standard for 4-bit). Each fp16 scale per 128 weights costs $$16/128 = 0.125$$ extra bits per weight.
- **What gets quantized:** *weight-only* (e.g. W4A16: int4 weights, dequantized to bf16 just before the matmul) speeds up memory-bound decoding; *weights and activations* (W8A8) also lets the matmul itself run on integer or fp8 [[Tensor Cores]].
- **When:** *post-training quantization* (PTQ) quantizes a trained model, often with a small calibration set; *quantization-aware training* (QAT) simulates rounding during training so the model learns to tolerate it.

<figure class="nb-fig">
<svg viewBox="0 0 640 205" width="640" role="img" aria-label="Six values quantized to 4 bits with and without an outlier">
<text class="tb" x="40" y="26">no outlier: scale s = 1.4/7 = 0.2, every value lands near its own level</text>
<line class="ax" x1="40" y1="60" x2="600" y2="60"/>
<line class="c3 thick" x1="40.0" y1="54" x2="40.0" y2="66"/>
<text class="ts tc" x="40.0" y="80">-7</text>
<line class="c3 thick" x1="80.0" y1="54" x2="80.0" y2="66"/>
<line class="c3 thick" x1="120.0" y1="54" x2="120.0" y2="66"/>
<line class="c3 thick" x1="160.0" y1="54" x2="160.0" y2="66"/>
<line class="c3 thick" x1="200.0" y1="54" x2="200.0" y2="66"/>
<line class="c3 thick" x1="240.0" y1="54" x2="240.0" y2="66"/>
<line class="c3 thick" x1="280.0" y1="54" x2="280.0" y2="66"/>
<line class="c3 thick" x1="320.0" y1="54" x2="320.0" y2="66"/>
<text class="ts tc" x="320.0" y="80">0</text>
<line class="c3 thick" x1="360.0" y1="54" x2="360.0" y2="66"/>
<line class="c3 thick" x1="400.0" y1="54" x2="400.0" y2="66"/>
<line class="c3 thick" x1="440.0" y1="54" x2="440.0" y2="66"/>
<line class="c3 thick" x1="480.0" y1="54" x2="480.0" y2="66"/>
<line class="c3 thick" x1="520.0" y1="54" x2="520.0" y2="66"/>
<line class="c3 thick" x1="560.0" y1="54" x2="560.0" y2="66"/>
<line class="c3 thick" x1="600.0" y1="54" x2="600.0" y2="66"/>
<text class="ts tc" x="600.0" y="80">7</text>
<circle class="f2" cx="80.0" cy="40" r="4"/>
<line class="c2" x1="80.0" y1="44" x2="80.0" y2="54"/>
<circle class="f2" cx="232.0" cy="40" r="4"/>
<line class="c2" x1="232.0" y1="44" x2="240.0" y2="54"/>
<circle class="f2" cx="330.0" cy="40" r="4"/>
<line class="c2" x1="330.0" y1="44" x2="320.0" y2="54"/>
<circle class="f2" cx="382.0" cy="40" r="4"/>
<line class="c2" x1="382.0" y1="44" x2="400.0" y2="54"/>
<circle class="f2" cx="476.0" cy="40" r="4"/>
<line class="c2" x1="476.0" y1="44" x2="480.0" y2="54"/>
<circle class="f2" cx="600.0" cy="40" r="4"/>
<line class="c2" x1="600.0" y1="44" x2="600.0" y2="54"/>
<text class="tb" x="40" y="116">one outlier (7.0): s = 7/7 = 1.0, the six small values share just 3 levels</text>
<line class="ax" x1="40" y1="150" x2="600" y2="150"/>
<line class="c3 thick" x1="40.0" y1="144" x2="40.0" y2="156"/>
<text class="ts tc" x="40.0" y="170">-7</text>
<line class="c3 thick" x1="80.0" y1="144" x2="80.0" y2="156"/>
<line class="c3 thick" x1="120.0" y1="144" x2="120.0" y2="156"/>
<line class="c3 thick" x1="160.0" y1="144" x2="160.0" y2="156"/>
<line class="c3 thick" x1="200.0" y1="144" x2="200.0" y2="156"/>
<line class="c3 thick" x1="240.0" y1="144" x2="240.0" y2="156"/>
<line class="c3 thick" x1="280.0" y1="144" x2="280.0" y2="156"/>
<line class="c3 thick" x1="320.0" y1="144" x2="320.0" y2="156"/>
<text class="ts tc" x="320.0" y="170">0</text>
<line class="c3 thick" x1="360.0" y1="144" x2="360.0" y2="156"/>
<line class="c3 thick" x1="400.0" y1="144" x2="400.0" y2="156"/>
<line class="c3 thick" x1="440.0" y1="144" x2="440.0" y2="156"/>
<line class="c3 thick" x1="480.0" y1="144" x2="480.0" y2="156"/>
<line class="c3 thick" x1="520.0" y1="144" x2="520.0" y2="156"/>
<line class="c3 thick" x1="560.0" y1="144" x2="560.0" y2="156"/>
<line class="c3 thick" x1="600.0" y1="144" x2="600.0" y2="156"/>
<text class="ts tc" x="600.0" y="170">7</text>
<circle class="f2" cx="272.0" cy="130" r="4"/>
<line class="c2" x1="272.0" y1="134" x2="280.0" y2="144"/>
<circle class="f2" cx="302.4" cy="130" r="4"/>
<line class="c2" x1="302.4" y1="134" x2="320.0" y2="144"/>
<circle class="f2" cx="322.0" cy="130" r="4"/>
<line class="c2" x1="322.0" y1="134" x2="320.0" y2="144"/>
<circle class="f2" cx="332.4" cy="130" r="4"/>
<line class="c2" x1="332.4" y1="134" x2="320.0" y2="144"/>
<circle class="f2" cx="351.2" cy="130" r="4"/>
<line class="c2" x1="351.2" y1="134" x2="360.0" y2="144"/>
<circle class="f2" cx="376.0" cy="130" r="4"/>
<line class="c2" x1="376.0" y1="134" x2="360.0" y2="144"/>
<circle class="f2" cx="600.0" cy="130" r="4"/>
<line class="c2" x1="600.0" y1="134" x2="600.0" y2="144"/>
<text class="ts" x="40" y="196">orange dots: float values · green ticks: the 15 levels of signed 4-bit (−7…7) times s · lines: rounding</text>
</svg>
<figcaption>Figure 1. Symmetric 4-bit quantization of the same six values. Top: the scale fits the data and each value rounds to a nearby level. Bottom: one outlier (7.0, at the right end) sets s = 1.0, and the six ordinary values collapse onto the levels −1, 0 and 1 — most of their information is gone.</figcaption>
</figure>

## Worked example
**int8 absmax on four weights** $$x = (0.513,\ -1.309,\ 0.047,\ 2.54)$$.

1. Scale: $$s = 2.54 / 127 = 0.02$$.
2. Divide and round: $$x/s = (25.65,\ -65.45,\ 2.35,\ 127) \to q = (26,\ -65,\ 2,\ 127)$$, stored as int8.
3. Dequantize: $$\hat{x} = s\,q = (0.52,\ -1.30,\ 0.04,\ 2.54)$$.
4. Errors $$x - \hat{x} = (-0.007,\ -0.009,\ 0.007,\ 0)$$, all within $$s/2 = 0.01$$.

**Add one outlier**, $$25.4$$. Now $$s = 25.4/127 = 0.2$$, $$q = (3,\ -7,\ 0,\ 13,\ 127)$$ and $$\hat{x} = (0.6,\ -1.4,\ 0,\ 2.6,\ 25.4)$$. Errors grow tenfold (up to $$0.09$$), and the small weight $$0.047$$ becomes exactly 0. Fixes: smaller groups (the outlier only ruins its own group), keeping outliers in higher precision (LLM.int8()), or rotating/rescaling weights before quantizing.

<figure class="nb-fig">
<div class="nb-widget" data-widget="quantize" data-config='{"bits":4,"outlier":false}'></div>
<figcaption>Try it: a bell-shaped weight vector quantised with absmax scaling. Lower the bits from 8 to 2 and watch the levels thin out and the mean squared error grow quickly: each bit removed roughly halves the number of levels. Then switch on the outlier: the scale stretches to fit it and the ordinary weights collapse onto a few levels, as in the worked example.</figcaption>
</figure>

**Memory and speed for a 7B model.**

| format | bits per weight | weights |
|---|---|---|
| bf16 | 16 | 14 GB |
| int8 | 8 | 7 GB |
| int4, group 128, fp16 scales | 4.125 | 3.6 GB |

At batch size 1, generating each token reads every weight once. On an A100 80GB with roughly 2.0 TB/s of memory bandwidth, that is at least $$14 \text{ GB} / 2.0 \text{ TB/s} = 7$$ ms per token in bf16, but about $$1.8$$ ms in 4-bit — up to ~4× faster, before counting the [[KV Cache]].

## Where it shows up
- [[Memory Hierarchy and Bandwidth]] and [[Arithmetic Intensity and the Roofline Model]] explain *why* it works: small-batch decoding is memory-bound, so fewer bytes per weight means proportionally faster tokens.
- [[KV Cache]] quantization (int8 or fp8 keys and values) shrinks the other big memory consumer in long-context serving.
- [[Tensor Cores]] on recent GPUs run int8 and fp8 matmuls at roughly twice their bf16 throughput, which W8A8 and fp8 inference exploit.
- [[Mixed-Precision Training]] is the training-time cousin; fp8 training uses the same per-tensor scaling idea.
- [[Floating-Point Numbers]]: fp8 (E4M3) and 4-bit float formats are alternatives to integer grids, with levels spaced logarithmically instead of evenly.

## Pitfalls
- **Quantizing activations like weights.** Activations of large Transformers have a few channels with values 100× larger than the rest; per-tensor int8 activations then fail, which motivated LLM.int8() and its successors.
- **Forgetting the scales.** "4-bit" models really use slightly more than 4 bits per weight once group scales (and zero-points) are counted.
- **Judging by perplexity alone.** Small perplexity changes can hide larger drops on reasoning, math or long-context tasks; evaluate on what you care about.

## Learn more
- [LLM.int8() (Dettmers et al.)](https://arxiv.org/abs/2208.07339): absmax/zero-point quantization explained clearly, and why outlier features break naive int8 in large Transformers.
- [Efficiently Scaling Transformer Inference (Pope et al.)](https://arxiv.org/abs/2211.05102): why inference is memory-bound and how int8 weights change the latency/cost trade-off.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the inference chapter's arithmetic for memory-bound decoding and the effect of smaller weights.
