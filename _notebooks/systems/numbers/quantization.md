---
title: Quantization
status: leaf
updated: 2026-12-06
order: 4
tags: [numerics, inference]
aliases: [int8, int4]
---
> **Why it matters.** When a language model generates text one token at a time, the GPU spends most of its time *reading weights from memory*, not multiplying. Storing weights in 8 or 4 bits instead of 16 cuts that traffic and the memory footprint by 2–4×: a 70B model drops from about 140 GB in bf16 to about 36 GB in 4-bit, small enough for one 80 GB GPU. Quantization is how most open models are actually served and run on laptops.

**Builds on:** [[Floating-Point Numbers]] · [[Numerical Stability]] · [[Mixed-Precision Training]] · [[Language Models]]<br>**Leads to:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Rounding onto a ruler with few marks
Quantization is **rounding onto a ruler with few marks**. An int8 ruler has 256 marks, int4 only 16. You choose where the ruler sits (its scale, and possibly an offset) so that it covers the values you care about, then snap every number to its nearest mark. You store the small integer plus one shared scale per tensor, row or group.

Neural network weights are mostly small and bell-shaped, so a well-placed ruler loses little. The enemy is **outliers**: one huge value stretches the ruler so much that all the ordinary values fall onto the same few marks (try the outlier switch in the widget below).

## Scale and zero-point
The general recipe maps a real number $$x$$ to a $$b$$-bit integer $$q$$ with a **scale** $$s > 0$$ (the real-valued width of one step of the ruler) and an integer **zero-point** $$z$$ (the integer that stands for the real number 0):

$$
q = \mathrm{clamp}\!\left(\mathrm{round}\!\left(\frac{x}{s}\right) + z,\ q_{\min},\ q_{\max}\right), \qquad \hat{x} = s\,(q - z) .
$$

Read it left to right: divide by the step size to count steps, round to a whole number of steps, shift by $$z$$, and clip to the integers that fit in $$b$$ bits. Dequantizing undoes the shift and the division. Only the rounding and the clipping lose information.

### Symmetric (absmax) quantization
If the values are roughly centred on 0, as weights are, set $$z = 0$$ and make the ruler symmetric. The largest magnitude must land on the last level $$2^{b-1} - 1$$, so

$$
s = \frac{\max_i \lvert x_i \rvert}{2^{b-1} - 1} ,
$$

and int8 uses levels $$-127 \dots 127$$, int4 uses $$-7 \dots 7$$. (The extra level $$-128$$ or $$-8$$ is left unused, so that the grid is symmetric and 0 sits exactly in the middle.) This is the scheme of the worked example and the widget below.

### int8 absmax on four weights, by hand
Take four weights $$x = (0.513,\ -1.309,\ 0.047,\ 2.54)$$:

1. Scale: $$s = 2.54 / 127 = 0.02$$.
2. Divide and round: $$x/s = (25.65,\ -65.45,\ 2.35,\ 127) \to q = (26,\ -65,\ 2,\ 127)$$, stored as int8.
3. Dequantize: $$\hat{x} = s\,q = (0.52,\ -1.30,\ 0.04,\ 2.54)$$.
4. Errors $$x - \hat{x} = (-0.007,\ -0.009,\ 0.007,\ 0)$$, all within $$s/2 = 0.01$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="quantize" data-config='{"bits":4,"outlier":false}'></div>
<figcaption>Try it: a bell-shaped weight vector quantised with symmetric absmax scaling. Lower the bits from 8 to 2 and watch the levels thin out and the mean squared error grow: each bit removed roughly halves the number of levels. Then switch on the outlier: the scale stretches to fit it and the ordinary weights collapse onto a few levels around 0.</figcaption>
</figure>

### Asymmetric quantization: when the range is lopsided
Symmetric scaling wastes levels when the values are not centred. Suppose a tensor ranges over $$[-0.3,\ 1.0]$$, as mostly-positive activations after a nonlinearity might. Absmax int8 gives $$s = 1.0/127 = 0.00787$$, and the values only use the levels from $$-38$$ to $$127$$: about 35% of the ruler is never used.

Asymmetric quantization fits the ruler to $$[x_{\min}, x_{\max}]$$ instead. With unsigned levels $$0 \dots 2^b - 1$$:

$$
s = \frac{x_{\max} - x_{\min}}{2^b - 1}, \qquad z = \mathrm{round}\!\left(-\frac{x_{\min}}{s}\right) .
$$

For the example: $$s = 1.3/255 = 0.00510$$ (a 1.54× finer step) and $$z = \mathrm{round}(58.85) = 59$$. Check the ends: $$-0.3 \mapsto -59 + 59 = 0$$ and $$1.0 \mapsto 196 + 59 = 255$$.

The zero-point is an *integer* on purpose: then the real number 0 maps to $$q = z$$ and back to exactly 0. Zeros are everywhere (padding, ReLU outputs, masked entries), and they must not turn into small nonzero values.

The price is extra arithmetic. In a dot product, $$\sum_i s_w (q_{w,i} - z_w)\, s_x (q_{x,i} - z_x)$$ expands into the integer product plus cross terms with $$z$$. So in practice weights are usually symmetric and only activations sometimes get a zero-point.

## How large is the error?
Inside the range, rounding moves each value by at most half a step: $$\lvert x - \hat{x} \rvert \le s/2$$. If the rounding error is spread evenly over $$[-s/2, s/2]$$, its mean square is

$$
\mathbb{E}\big[(x - \hat x)^2\big] = \frac{1}{s} \int_{-s/2}^{s/2} e^2 \, de = \frac{s^2}{12} .
$$

Each extra bit doubles the number of levels, halves $$s$$ and divides the mean squared error by 4. Going from int8 to int4 makes the step $$127/7 \approx 18$$ times larger, about 330 times the mean squared error. Values outside the range are clipped instead, and their error can be much larger. Choosing the range is a trade between rounding error (wide range) and clipping error (narrow range); calibration methods pick it from sample data.

Integer grids are evenly spaced. fp8 (E4M3) and 4-bit float formats are the alternative: their levels are spaced logarithmically, like all [[Floating-Point Numbers|floats]], dense near 0 where most weights are and sparse in the tails.

## Granularity: per-tensor, per-channel, per-group
The step $$s$$ is set by the largest value that shares it, so the fewer values share a scale, the smaller the step. But more scales cost memory and arithmetic. The options for a weight matrix $$W$$ with $$y_j = \sum_i W_{ji} x_i$$:

**Per-tensor:** one scale for the whole matrix. Cheapest, least accurate.

**Per-output-channel:** one scale $$s_j$$ per row. This one is almost free, because the scale factors out of the sum:

$$
y_j \approx \sum_i s_j\, q_{ji}\, x_i = s_j \sum_i q_{ji}\, x_i .
$$

That is one multiplication per output, after the dot product. A scale per *input* channel would not factor out like this, since every term in the sum would have its own scale.

**Per-group:** one scale per block of e.g. 128 consecutive weights along a row. The scale changes inside the sum, so the kernel multiplies each group's partial sum by its scale (or dequantizes the weights to bf16 first). This is the standard for 4-bit, where per-channel scales lose too much. An fp16 scale per 128 weights costs $$16/128 = 0.125$$ extra bits per weight.

## Weight-only versus weights and activations
**Weight-only** (e.g. W4A16: int4 weights, bf16 activations). The weights are dequantized to bf16 on the chip, right before the matmul, which runs in bf16. Nothing is gained in FLOPs, but the bytes read from HBM shrink 4×. That is exactly what helps memory-bound decoding at small batch ([[Arithmetic Intensity and the Roofline Model|Roofline Model]]); at large batch the dequantization is extra work and the gain fades.

**Weights and activations** (W8A8, int8 or fp8). With per-channel weight scales $$s_j$$ and a per-token activation scale $$s_t$$, both scales factor out:

$$
y_{tj} \approx s_t\, s_j \sum_i q_{ti}\, q_{ji} .
$$

The sum is a pure integer dot product, accumulated in int32 on integer [[How a GPU Works#Tensor Cores|Tensor Cores]] at roughly twice the bf16 rate, and rescaled once. This helps compute-bound work such as prefill and large-batch serving. The hard part is the activations, because of outliers (next section).

## Why outliers hurt, and the fixes
An outlier inflates $$s$$ for every value sharing its scale. Append one outlier, $$25.4$$, to the four weights above. Then $$s = 25.4/127 = 0.2$$, $$q = (3,\ -7,\ 0,\ 13,\ 127)$$ and $$\hat{x} = (0.6,\ -1.4,\ 0,\ 2.6,\ 25.4)$$. Errors grow tenfold (up to $$0.09$$), and the small weight $$0.047$$ becomes exactly 0. With smaller groups that put the outlier in a group of its own, the other four weights would keep their step of 0.02; the other fixes are below.

Large Transformers have a worse version in their *activations*: beyond a few billion parameters, a handful of hidden dimensions carry values far larger than all the others, in most tokens and most layers (LLM.int8()). A per-token int8 scale then has to cover those few channels, and the ordinary channels get only a few levels.

The effect on accuracy is abrupt (Figure 1). Plain 8-bit quantization of OPT models matches 16 bits up to 2.7B parameters, then collapses once the outlier dimensions appear at 6.7B.

<figure class="nb-fig">
<img src="/assets/img/notebook/quantization-int8-accuracy-collapse.svg" alt="Line plot of mean zero-shot accuracy against OPT model size from 125M to 175B parameters. The 16-bit baseline and LLM.int8() rise together from 0.45 to about 0.77. The 8-bit baseline follows them up to 2.7B, then drops to 0.45 at 6.7B and to about 0.32 from 13B on. A vertical line at 6.7B is labelled emergence of outlier features." width="540" loading="lazy">
<figcaption>Figure 1. Mean zero-shot accuracy of OPT models on four benchmarks against model size. A standard 8-bit method (orange) keeps up with 16 bits (green) for small models and breaks down from 6.7B parameters, where outlier features emerge; LLM.int8() (blue), which keeps the outlier dimensions in fp16, stays on the 16-bit curve at every size.
<span class="nb-credit">Source: Dettmers et al. (2022), <a href="https://arxiv.org/abs/2208.07339">LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

The main fixes:

- **Keep outliers apart.** LLM.int8() does the few outlier dimensions in fp16 and the rest in int8.
- **Move the difficulty from activations to weights.** For any positive vector $$c$$, $$XW = \big(X \operatorname{diag}(c)^{-1}\big)\big(\operatorname{diag}(c)\, W\big)$$ exactly. Dividing the outlier channels of $$X$$ by large $$c_i$$ and multiplying the matching rows of $$W$$ by them flattens the activations, and weights (with per-channel scales) absorb it easily. This is the idea of SmoothQuant.
- **Rotate.** Multiplying by an orthogonal matrix $$R$$ and its transpose, $$XW = (XR)(R^\top W)$$, spreads one large channel over many, so no single value dominates.
- **Compensate the rounding.** For 4-bit weights, methods such as GPTQ round the weights one column at a time and adjust the not-yet-rounded weights to cancel the error each rounding causes on calibration activations. AWQ instead scales up the few weight channels that see large activations before rounding.

Figure 2 shows the first fix, LLM.int8()'s split of one matrix multiplication into an int8 part and a small fp16 part.

<figure class="nb-fig">
<img src="/assets/img/notebook/quantization-llm-int8.svg" alt="Schematic of LLM.int8(). An fp16 input X with two outlier columns highlighted in yellow and a weight matrix W with the matching two rows highlighted are split in two paths. The top path, 8-bit vector-wise quantization, takes the regular columns, finds absmax constants per row of X and per column of W, quantizes to int8, does an int8 matmul to int32, and dequantizes. The bottom path, 16-bit decomposition, takes the outlier columns of X and rows of W and multiplies them in fp16. The two fp16 outputs are added." width="680" loading="lazy">
<figcaption>Figure 2. LLM.int8() on a toy matrix product XW. The columns of X that contain outliers (yellow, values such as 45 and −83) and the matching rows of W are taken out and multiplied in fp16 (bottom). The remaining regular values (blue) are quantized with one absmax scale per row of X (C<sub>x</sub>) and per column of W (C<sub>w</sub>), multiplied in int8 with int32 accumulation, and rescaled by C<sub>x</sub> ⊗ C<sub>w</sub> / 127² (top). The sum of the two parts is the output; since outliers live in only a few channels, almost all the work stays in int8.
<span class="nb-credit">Source: Dettmers et al. (2022), <a href="https://arxiv.org/abs/2208.07339">LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

## A 7B model in 16, 8 and 4 bits
Weight memory of a 7B-parameter model:

| format | bits per weight | weights |
|---|---|---|
| bf16 | 16 | 14 GB |
| int8 | 8 | 7 GB |
| int4, group 128, fp16 scales | 4.125 | 3.6 GB |

At batch size 1, generating each token reads every weight once. On an A100 80GB with roughly 2.0 TB/s of memory bandwidth, that is at least $$14 \text{ GB} / 2.0 \text{ TB/s} = 7$$ ms per token in bf16, but about $$1.8$$ ms in 4-bit — up to ~4× faster, before counting the [[KV Cache]].

[[KV Cache]] quantization (int8 or fp8 keys and values) shrinks the other big memory consumer in long-context serving.

## Post-training quantization or quantization-aware training
*Post-training quantization* (PTQ) quantizes a trained model, often with a small calibration set to choose ranges. It is cheap and is how most open LLMs are quantized. *Quantization-aware training* (QAT) simulates the rounding in the forward pass during training (passing gradients straight through the rounding), so the model learns weights that tolerate it. It costs a training run and works better at very low bit widths.

Whatever the method, judge it by more than perplexity. Small perplexity changes can hide larger drops on reasoning, math or long-context tasks; evaluate on what you care about.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Quantize the weights $$(0.23,\ -0.7,\ 0.06)$$ to int4 with symmetric absmax scaling. What are $$s$$, $$q$$ and $$\hat{x}$$?</summary>

int4 uses levels $$-7 \dots 7$$, so $$s = 0.7 / 7 = 0.1$$. Then $$x/s = (2.3,\ -7,\ 0.6)$$ rounds to $$q = (2,\ -7,\ 1)$$, and $$\hat{x} = (0.2,\ -0.7,\ 0.1)$$. The errors $$(0.03,\ 0,\ -0.04)$$ are all within $$s/2 = 0.05$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A 13B model is stored in int4 with one fp16 scale per 128 weights. How large are the weights, and what is the batch-1 token-rate ceiling on an A100 (2.0 TB/s)?</summary>

At 4.125 bits per weight, $$13 \times 10^9 \times 4.125 / 8 \approx 6.7$$ GB. Reading it once per token takes about $$6.7 / 2000$$ s $$\approx 3.4$$ ms, a ceiling near 300 tokens/s, against about 77 tokens/s for the 26 GB bf16 model (before counting the KV cache).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is one scale per output channel (row of $$W$$) almost free in a matmul, while one scale per input channel is not?</summary>

In $$y_j = \sum_i W_{ji} x_i$$ every term of the sum for output $$j$$ shares the row scale $$s_j$$, so it factors out: one multiplication after the integer dot product. A per-input-channel scale differs from term to term inside the sum, so it cannot be pulled out and every product would need its own rescaling ([Granularity](#granularity-per-tensor-per-channel-per-group)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A team quantizes its model to W4A16 (int4 weights, bf16 activations) and expects prefill and large-batch serving to run about 4× faster. Why will they be disappointed?</summary>

Weight-only quantization dequantizes the weights to bf16 on the chip and runs the matmul in bf16, so the FLOPs are unchanged; only the bytes read from HBM shrink. That helps memory-bound decoding at small batch. Prefill and large batches are compute-bound, where the dequantization is extra work and the gain fades; speeding them up needs W8A8 on integer or fp8 Tensor Cores ([Weight-only versus weights and activations](#weight-only-versus-weights-and-activations)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">SmoothQuant divides some activation channels by large factors $$c_i$$ before quantizing. Why does the model's output not change, and why does this make int8 work?</summary>

The matching rows of $$W$$ are multiplied by the same $$c_i$$, and $$XW = \big(X \operatorname{diag}(c)^{-1}\big)\big(\operatorname{diag}(c)\, W\big)$$ exactly. The outlier channels of the activations shrink, so a per-token scale no longer has to stretch to cover them, and the weights, quantized with per-channel scales, absorb the larger values easily.

</details>

## Learn more
- [LLM.int8() (Dettmers et al.)](https://arxiv.org/abs/2208.07339): absmax/zero-point quantization explained clearly, and why outlier features break naive int8 in large Transformers.
- [Efficiently Scaling Transformer Inference (Pope et al.)](https://arxiv.org/abs/2211.05102): why inference is memory-bound and how int8 weights change the latency/cost trade-off.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the inference chapter's arithmetic for memory-bound decoding and the effect of smaller weights.
