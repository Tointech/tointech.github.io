---
title: Quantization
updated: 2027-01-01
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
Start with the simplest case. Let the marks on the ruler be $$s = 0.02$$ apart, and take the weight $$x = 0.513$$.

1. **Count the steps.** $$0.513 / 0.02 = 25.65$$.
2. **Round.** The nearest mark is number 26. This integer, $$q = 26$$, is what gets stored.
3. **Read it back.** $$\hat{x} = 0.02 \cdot 26 = 0.52$$, an error of 0.007.

The general recipe adds two things. An integer with $$b$$ bits has a smallest and a largest value, $$q_{\min}$$ and $$q_{\max}$$, so anything beyond them is clipped (clamped) to the limit. And when the values are not centred on 0, the ruler can be shifted by an integer $$z$$, explained [below](#asymmetric-quantization); for weights it is usually 0.

So a real number $$x$$ is mapped to a $$b$$-bit integer $$q$$ with a **scale** $$s > 0$$ (the real-valued width of one step of the ruler) and an integer **zero-point** $$z$$ (the integer that stands for the real number 0):

$$
q = \mathrm{clamp}\!\left(\mathrm{round}\!\left(\frac{x}{s}\right) + z,\ q_{\min},\ q_{\max}\right), \qquad \hat{x} = s\,(q - z) .
$$

Going back to $$\hat{x}$$ is called dequantizing. It undoes the shift and the division. Only the rounding and the clipping lose information.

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
<figcaption>Try it: a bell-shaped weight vector quantized with symmetric absmax scaling. Lower the bits from 8 to 2 and watch the levels thin out and the mean squared error grow: each bit removed roughly halves the number of levels. Then switch on the outlier: the scale stretches to fit it and the ordinary weights collapse onto a few levels around 0.</figcaption>
</figure>

### Asymmetric quantization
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

Integer grids are evenly spaced. fp8 (E4M3) and [4-bit floats](#mxfp4-and-nvfp4) are the alternative: their levels are spaced roughly logarithmically, like all [[Floating-Point Numbers|floats]], dense near 0 where most weights are and sparse in the tails.

## Granularity
The step $$s$$ is set by the largest value that shares it, so the fewer values share a scale, the smaller the step. But more scales cost memory and arithmetic. The options for a weight matrix $$W$$ with $$y_j = \sum_i W_{ji} x_i$$:

**Per-tensor:** one scale for the whole matrix. Cheapest, least accurate.

**Per-output-channel:** one scale $$s_j$$ per row. This one is almost free, because the scale factors out of the sum:

$$
y_j \approx \sum_i s_j\, q_{ji}\, x_i = s_j \sum_i q_{ji}\, x_i .
$$

That is one multiplication per output, after the dot product. A scale per *input* channel would not factor out like this, since every term in the sum would have its own scale.

**Per-group:** one scale per block of e.g. 128 consecutive weights along a row. The scale changes inside the sum, so the kernel multiplies each group's partial sum by its scale (or dequantizes the weights to bf16 first). This is the standard for 4-bit, where per-channel scales lose too much. An fp16 scale per 128 weights costs $$16/128 = 0.125$$ extra bits per weight.

### MXFP4 and NVFP4
Small groups also make 4-bit *floats* usable. With 1 sign, 2 exponent and 1 mantissa bit, they hold only the magnitudes 0, 0.5, 1, 1.5, 2, 3, 4 and 6, so every small block of values gets its own scale. Two versions are in use, the open standard [MXFP4](https://arxiv.org/abs/2310.10537) and NVIDIA's [NVFP4](https://arxiv.org/abs/2509.25149):

| format | values per scale | scale | bits per value |
|---|---|---|---|
| MXFP4 | 32 | a power of two (8 bits) | $$4 + 8/32 = 4.25$$ |
| NVFP4 | 16 | fp8 E4M3, plus one fp32 scale per tensor | $$4 + 8/16 = 4.5$$ |

Take the four weights from above, $$(0.513,\ -1.309,\ 0.047,\ 2.54)$$, as one block and round them to 4 bits in three ways (Figure 1):

- **int4** maps the largest weight to its last level, 7. The scale is $$s = 2.54/7 = 0.363$$, and the result is $$(0.36,\ -1.45,\ 0,\ 2.54)$$.
- **NVFP4** maps the largest weight to 6, the top of its grid. The scale is $$s = 2.54/6 = 0.423$$ (before $$s$$ itself is rounded to fp8). Then $$x/s = (1.21,\ -3.09,\ 0.11,\ 6)$$ rounds to $$(1,\ -3,\ 0,\ 6)$$, and $$\hat{x} = (0.42,\ -1.27,\ 0,\ 2.54)$$.
- **MXFP4** has the same grid but can only choose a power of two as its scale, here $$s = 0.5$$. The result is $$(0.5,\ -1.5,\ 0,\ 3)$$.

The float grid is finer for small values and coarser for large ones. In NVFP4 one step is 8% of the largest value up to a third of it, then 17%, then 33%. An int4 step is 14% everywhere.

<figure class="nb-fig">
<svg viewBox="0 0 620 186" width="620" role="img" aria-label="The magnitudes of four weights, 0.047, 0.513, 1.309 and 2.54, rounded on three rulers. int4 has eight evenly spaced levels from 0 to 2.54. MXFP4 has the levels 0, 0.25, 0.5, 0.75, 1, 1.5, 2 and 3. NVFP4 has the levels 0, 0.21, 0.42, 0.64, 0.85, 1.27, 1.69 and 2.54.">
<text class="tb" x="4" y="20">|x|</text>
<text class="t tc" x="119.3" y="20">0.047</text>
<text class="t tc" x="191.5" y="20">0.513</text>
<text class="t tc" x="314.9" y="20">1.309</text>
<text class="t tc" x="505.7" y="20">2.54</text>
<text class="tb" x="4" y="52">int4</text><text class="ts" x="4" y="67">s = 0.363</text>
<path class="cm thin dash" d="M119.3,28V61 M191.5,28V61 M314.9,28V61 M505.7,28V61"/>
<line class="ax" x1="112" y1="52" x2="505.7" y2="52"/>
<path class="ax" d="M112.0,45V59 M168.2,45V59 M224.5,45V59 M280.7,45V59 M337.0,45V59 M393.2,45V59 M449.5,45V59 M505.7,45V59"/>
<text class="ts tc" x="112.0" y="73">0</text>
<text class="ts tc" x="168.2" y="73">0.36</text>
<text class="ts tc" x="224.5" y="73">0.73</text>
<text class="ts tc" x="280.7" y="73">1.09</text>
<text class="ts tc" x="337.0" y="73">1.45</text>
<text class="ts tc" x="393.2" y="73">1.81</text>
<text class="ts tc" x="449.5" y="73">2.18</text>
<text class="ts tc" x="505.7" y="73">2.54</text>
<line class="c2 thick" x1="119.3" y1="52" x2="112.0" y2="52"/>
<circle class="f2" cx="112.0" cy="52" r="4.5"/>
<line class="c2 thick" x1="191.5" y1="52" x2="168.2" y2="52"/>
<circle class="f2" cx="168.2" cy="52" r="4.5"/>
<line class="c2 thick" x1="314.9" y1="52" x2="337.0" y2="52"/>
<circle class="f2" cx="337.0" cy="52" r="4.5"/>
<circle class="f2" cx="505.7" cy="52" r="4.5"/>
<text class="tb" x="4" y="106">MXFP4</text><text class="ts" x="4" y="121">s = 0.5</text>
<path class="cm thin dash" d="M119.3,82V115 M191.5,82V115 M314.9,82V115 M505.7,82V115"/>
<line class="ax" x1="112" y1="106" x2="577.0" y2="106"/>
<path class="ax" d="M112.0,99V113 M150.8,99V113 M189.5,99V113 M228.2,99V113 M267.0,99V113 M344.5,99V113 M422.0,99V113 M577.0,99V113"/>
<text class="ts tc" x="112.0" y="127">0</text>
<text class="ts tc" x="150.8" y="127">0.25</text>
<text class="ts tc" x="189.5" y="127">0.5</text>
<text class="ts tc" x="228.2" y="127">0.75</text>
<text class="ts tc" x="267.0" y="127">1</text>
<text class="ts tc" x="344.5" y="127">1.5</text>
<text class="ts tc" x="422.0" y="127">2</text>
<text class="ts tc" x="577.0" y="127">3</text>
<line class="c3 thick" x1="119.3" y1="106" x2="112.0" y2="106"/>
<circle class="f3" cx="112.0" cy="106" r="4.5"/>
<line class="c3 thick" x1="191.5" y1="106" x2="189.5" y2="106"/>
<circle class="f3" cx="189.5" cy="106" r="4.5"/>
<line class="c3 thick" x1="314.9" y1="106" x2="344.5" y2="106"/>
<circle class="f3" cx="344.5" cy="106" r="4.5"/>
<line class="c3 thick" x1="505.7" y1="106" x2="577.0" y2="106"/>
<circle class="f3" cx="577.0" cy="106" r="4.5"/>
<text class="tb" x="4" y="160">NVFP4</text><text class="ts" x="4" y="175">s = 0.423</text>
<path class="cm thin dash" d="M119.3,136V169 M191.5,136V169 M314.9,136V169 M505.7,136V169"/>
<line class="ax" x1="112" y1="160" x2="505.7" y2="160"/>
<path class="ax" d="M112.0,153V167 M144.8,153V167 M177.6,153V167 M210.4,153V167 M243.2,153V167 M308.9,153V167 M374.5,153V167 M505.7,153V167"/>
<text class="ts tc" x="112.0" y="181">0</text>
<text class="ts tc" x="144.8" y="181">0.21</text>
<text class="ts tc" x="177.6" y="181">0.42</text>
<text class="ts tc" x="210.4" y="181">0.64</text>
<text class="ts tc" x="243.2" y="181">0.85</text>
<text class="ts tc" x="308.9" y="181">1.27</text>
<text class="ts tc" x="374.5" y="181">1.69</text>
<text class="ts tc" x="505.7" y="181">2.54</text>
<line class="c1 thick" x1="119.3" y1="160" x2="112.0" y2="160"/>
<circle class="f1" cx="112.0" cy="160" r="4.5"/>
<line class="c1 thick" x1="191.5" y1="160" x2="177.6" y2="160"/>
<circle class="f1" cx="177.6" cy="160" r="4.5"/>
<line class="c1 thick" x1="314.9" y1="160" x2="308.9" y2="160"/>
<circle class="f1" cx="308.9" cy="160" r="4.5"/>
<circle class="f1" cx="505.7" cy="160" r="4.5"/>
</svg>
<figcaption>Figure 1. The four weights from above, by magnitude (dashed lines), rounded on three 4-bit rulers. Dots mark the chosen levels, coloured bars the errors. Every ruler has eight levels from 0 to its maximum. int4 spaces them evenly; the 4-bit floats put half of them in the lowest quarter. MXFP4's power-of-two scale overshoots the largest weight (3 instead of 2.54); NVFP4 has a finer choice of scales and lands on it.</figcaption>
</figure>

NVIDIA's Blackwell GPUs multiply both formats directly, at 4 to 6 times the bf16 rate, so weights *and* activations can be 4-bit, in serving and [[Mixed-Precision Training#Going below bf16|even in training]].

## Weight-only versus weights and activations
Two things can slow a model down: reading the weights from memory, and doing the arithmetic. Which of them is the limit decides what quantization can gain.

- **Memory is the limit** when one user receives text token by token. Every new token needs all the weights once, but little arithmetic with each, so the GPU mostly waits for memory.
- **Arithmetic is the limit** when a long prompt is read in one go (called *prefill*), or when many users are served together in a large batch. Each weight is then used many times after it has been read.

The [[Arithmetic Intensity and the Roofline Model|Roofline Model]] makes this precise later.

**Weight-only** (e.g. W4A16: int4 weights, bf16 activations). The weights are stored in 4 bits and dequantized to bf16 on the chip, right before the matmul, which runs in bf16. Nothing is gained in arithmetic, but the bytes read from the GPU's main memory (HBM) shrink 4×. That is exactly what helps in the first case, generating token by token at small batch. At large batch the dequantization is extra work and the gain fades.

**Weights and activations** (W8A8, int8 or fp8). Here both sides of the multiplication are small numbers, so the arithmetic itself gets cheaper. With per-channel weight scales $$s_j$$ and a per-token activation scale $$s_t$$, both scales factor out:

$$
y_{tj} \approx s_t\, s_j \sum_i q_{ti}\, q_{ji} .
$$

The sum is a pure integer dot product, accumulated in int32 on integer [[How a GPU Works#Tensor Cores|Tensor Cores]], and rescaled once. On NVIDIA GPUs from the A100 to the B200 this runs at roughly twice the bf16 rate, which helps compute-bound work such as prefill and large-batch serving. Newer chips give that speed to fp8 instead: a Rubin GPU is rated at 17.5 PFLOP/s in fp8 and 4 in bf16, but only 0.25 in int8 ([specifications](https://www.nvidia.com/en-us/data-center/hgx/)). The hard part is the activations, because of outliers (next section).

## Why outliers hurt, and the fixes
An outlier inflates $$s$$ for every value sharing its scale. Append one outlier, $$25.4$$, to the four weights above. Then $$s = 25.4/127 = 0.2$$, $$q = (3,\ -7,\ 0,\ 13,\ 127)$$ and $$\hat{x} = (0.6,\ -1.4,\ 0,\ 2.6,\ 25.4)$$. Errors grow tenfold (up to $$0.09$$), and the small weight $$0.047$$ becomes exactly 0. With smaller groups that put the outlier in a group of its own, the other four weights would keep their step of 0.02; the other fixes are below.

Large Transformers have a worse version in their *activations*: beyond a few billion parameters, a handful of hidden dimensions carry values far larger than all the others, in most tokens and most layers (LLM.int8()). A per-token int8 scale then has to cover those few channels, and the ordinary channels get only a few levels.

The effect on accuracy is abrupt (Figure 2). Plain 8-bit quantization of OPT models matches 16 bits up to 2.7B parameters, then collapses once the outlier dimensions appear at 6.7B.

<figure class="nb-fig">
<img src="/assets/img/notebook/quantization-int8-accuracy-collapse.svg" alt="Line plot of mean zero-shot accuracy against OPT model size from 125M to 175B parameters. The 16-bit baseline and LLM.int8() rise together from 0.45 to about 0.77. The 8-bit baseline follows them up to 2.7B, then drops to 0.45 at 6.7B and to about 0.32 from 13B on. A vertical line at 6.7B is labelled emergence of outlier features." width="540" loading="lazy">
<figcaption>Figure 2. Mean zero-shot accuracy of OPT models on four benchmarks against model size. A standard 8-bit method (orange) keeps up with 16 bits (green) for small models and breaks down from 6.7B parameters, where outlier features emerge; LLM.int8() (blue), which keeps the outlier dimensions in fp16, stays on the 16-bit curve at every size.
<span class="nb-credit">Source: Dettmers et al. (2022), <a href="https://arxiv.org/abs/2208.07339">LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

The main fixes:

- **Keep outliers apart.** LLM.int8() does the few outlier dimensions in fp16 and the rest in int8.
- **Move the difficulty from activations to weights.** Take two activations $$(1,\ 50)$$ and their weights $$(0.8,\ 0.02)$$. The product is $$1 \cdot 0.8 + 50 \cdot 0.02 = 1.8$$. Now divide the large activation by 25 and multiply its weight by 25: $$(1,\ 2)$$ and $$(0.8,\ 0.5)$$ also give $$0.8 + 1 = 1.8$$. The result is the same, and the outlier is gone. In general, for any positive vector $$c$$, $$XW = \big(X \operatorname{diag}(c)^{-1}\big)\big(\operatorname{diag}(c)\, W\big)$$ exactly: each channel of $$X$$ is divided by $$c_i$$ and the matching row of $$W$$ is multiplied by it. The weights, with their per-channel scales, absorb this easily. This is the idea of SmoothQuant.
- **Rotate.** Multiplying by an orthogonal matrix $$R$$ and its transpose, $$XW = (XR)(R^\top W)$$, spreads one large channel over many, so no single value dominates. QuaRot uses random rotations, SpinQuant learned ones.
- **Compensate the rounding.** For 4-bit weights, methods such as GPTQ round the weights one column at a time and adjust the not-yet-rounded weights to cancel the error each rounding causes on calibration activations. AWQ instead scales up the few weight channels that see large activations before rounding.

Figure 3 shows the first fix, LLM.int8()'s split of one matrix multiplication into an int8 part and a small fp16 part.

<figure class="nb-fig">
<img src="/assets/img/notebook/quantization-llm-int8.svg" alt="Schematic of LLM.int8(). An fp16 input X with two outlier columns highlighted in yellow and a weight matrix W with the matching two rows highlighted are split in two paths. The top path, 8-bit vector-wise quantization, takes the regular columns, finds absmax constants per row of X and per column of W, quantizes to int8, does an int8 matmul to int32, and dequantizes. The bottom path, 16-bit decomposition, takes the outlier columns of X and rows of W and multiplies them in fp16. The two fp16 outputs are added." width="680" loading="lazy">
<figcaption>Figure 3. LLM.int8() on a toy matrix product XW. The columns of X that contain outliers (yellow, values such as 45 and −83) and the matching rows of W are taken out and multiplied in fp16 (bottom). The remaining regular values (blue) are quantized with one absmax scale per row of X (C<sub>x</sub>) and per column of W (C<sub>w</sub>), multiplied in int8 with int32 accumulation, and rescaled by C<sub>x</sub> ⊗ C<sub>w</sub> / 127² (top). The sum of the two parts is the output; since outliers live in only a few channels, almost all the work stays in int8.
<span class="nb-credit">Source: Dettmers et al. (2022), <a href="https://arxiv.org/abs/2208.07339">LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

## A 7B model in 16, 8 and 4 bits
Weight memory of a 7B-parameter model:

| format | bits per weight | weights |
|---|---|---|
| bf16 | 16 | 14 GB |
| int8 | 8 | 7 GB |
| int4, group 128, fp16 scales | 4.125 | 3.6 GB |
| NVFP4 | 4.5 | 3.9 GB |

At batch size 1, generating each token reads every weight once. On an A100 80GB with roughly 2.0 TB/s of memory bandwidth, that is at least $$14 \text{ GB} / 2.0 \text{ TB/s} = 7$$ ms per token in bf16, but about $$1.8$$ ms in 4-bit, up to ~4× faster, before counting the [[KV Cache]].

[[KV Cache]] quantization (int8 or fp8 keys and values) shrinks the other big memory consumer in long-context serving.

## Post-training quantization or quantization-aware training
*Post-training quantization* (PTQ) quantizes a trained model, often with a small calibration set to choose ranges. It is cheap and is how most open LLMs are quantized. *Quantization-aware training* (QAT) simulates the rounding in the forward pass during training (passing gradients straight through the rounding), so the model learns weights that tolerate it. It costs a training run and works better at very low bit widths. Some open models are now released already trained this way, with most of their weights in 4 bits: gpt-oss in MXFP4, Kimi K2 Thinking in int4.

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

In $$y_j = \sum_i W_{ji} x_i$$ every term of the sum for output $$j$$ shares the row scale $$s_j$$, so it factors out: one multiplication after the integer dot product. A per-input-channel scale differs from term to term inside the sum, so it cannot be pulled out and every product would need its own rescaling ([Granularity](#granularity)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A team quantizes its model to W4A16 (int4 weights, bf16 activations) and expects prefill and large-batch serving to run about 4× faster. Why will they be disappointed?</summary>

Weight-only quantization dequantizes the weights to bf16 on the chip and runs the matmul in bf16, so the FLOPs are unchanged; only the bytes read from HBM shrink. That helps memory-bound decoding at small batch. Prefill and large batches are compute-bound, where the dequantization is extra work and the gain fades; speeding them up needs low-precision activations as well, such as W8A8 on integer or fp8 Tensor Cores ([Weight-only versus weights and activations](#weight-only-versus-weights-and-activations)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">SmoothQuant divides some activation channels by large factors $$c_i$$ before quantizing. Why does the model's output not change, and why does this make int8 work?</summary>

The matching rows of $$W$$ are multiplied by the same $$c_i$$, and $$XW = \big(X \operatorname{diag}(c)^{-1}\big)\big(\operatorname{diag}(c)\, W\big)$$ exactly. The outlier channels of the activations shrink, so a per-token scale no longer has to stretch to cover them, and the weights, quantized with per-channel scales, absorb the larger values easily.

</details>

## Learn more
- [LLM.int8() (Dettmers et al.)](https://arxiv.org/abs/2208.07339): absmax/zero-point quantization explained clearly, and why outlier features break naive int8 in large Transformers.
- [Efficiently Scaling Transformer Inference (Pope et al.)](https://arxiv.org/abs/2211.05102): why inference is memory-bound and how int8 weights change the latency/cost trade-off.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the inference chapter's arithmetic for memory-bound decoding and the effect of smaller weights.
