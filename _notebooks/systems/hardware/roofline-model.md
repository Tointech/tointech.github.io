---
title: Arithmetic Intensity and the Roofline Model
updated: 2027-01-01
order: 3
tags: [hardware, performance]
aliases: [Roofline Model, Arithmetic Intensity]
---
> **Why it matters.** Every GPU kernel is limited either by how fast the chip can do math or by how fast it can move data from memory. One number, the FLOPs per byte moved (the *arithmetic intensity*), tells you which, before you run anything. It explains why big matmuls hit 70–80% of peak while LayerNorm or batch-1 LLM decoding hit about 1%, and what to change (batch more, fuse, quantize) to go faster.

**Builds on:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Matrix Multiplication]] · [[Floating-Point Numbers]]<br>**Leads to:** [[Kernels and Compilers]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]] · [[KV Cache]] · [[Comparing GPUs]]
{: .nb-path}

## The chef and the waiter
Think of a kitchen. The chef (compute) can chop 300 vegetables a minute, but a single waiter (memory bandwidth) brings in only 2 crates a minute. If each crate needs little chopping, the chef stands idle waiting for crates: you are **memory-bound**. If each crate needs a lot of work, the waiter keeps up and the chef is the bottleneck: you are **compute-bound**. What decides it is *work per crate*, which corresponds to arithmetic intensity.

## Arithmetic intensity
For a kernel that does $$F$$ floating-point operations and moves $$B$$ bytes between HBM and the chip:

$$
I = \frac{F}{B} \quad \text{(FLOPs per byte)}.
$$

**Count the right bytes.** Intensity is about traffic to the memory level that is the bottleneck (usually HBM). Data reused from cache or shared memory does not count. This is how tiling raises intensity.

## The roofline formula
A processor has two limits: its peak compute $$\pi$$ (FLOP/s) and its memory bandwidth $$\beta$$ (bytes/s). An A100 has about $$\pi = 312$$ TFLOP/s in bf16 and $$\beta = 2.0$$ TB/s. Give it a kernel that does $$F = 10^{11}$$ FLOPs and moves $$B = 10^9$$ bytes:

- The math needs at least $$F/\pi = 10^{11} / (312 \times 10^{12}) \approx 0.32$$ ms.
- The data need at least $$B/\beta = 10^9 / (2.0 \times 10^{12}) = 0.5$$ ms.

The two overlap, so the time is roughly the longer one, 0.5 ms, and the kernel is memory-bound. Doing $$10^{11}$$ FLOPs in 0.5 ms is a speed of 200 TFLOP/s, less than the 312 the chip could do.

The intensity gives the same speed directly. This kernel does $$I = 10^{11}/10^9 = 100$$ FLOPs per byte, and $$2.0 \times 10^{12}$$ bytes arrive per second, so it does $$2.0 \times 10^{12} \times 100 = 200 \times 10^{12}$$ FLOPs per second. With a higher intensity it would get faster, until it reached the peak of 312.

In general:

$$
T \approx \max\!\left(\frac{F}{\pi}, \frac{B}{\beta}\right), \qquad \text{attainable FLOP/s} = \frac{F}{T} = \min(\pi,\ \beta \cdot I).
$$

On a log-log plot, $$\min(\pi, \beta I)$$ is a slanted line (the higher the bandwidth, the higher the line) meeting a flat ceiling (peak compute): the **roofline**. They meet at the **ridge point** $$I^\star = \pi / \beta$$. Kernels with $$I < I^\star$$ are memory-bound; with $$I > I^\star$$ compute-bound.

Figure 1 shows the knee in a measurement: a fused kernel that reads a tensor once, multiplies it by 2 `repeat` times, and writes it once, so each extra repeat adds FLOPs without adding bytes.

<figure class="nb-fig">
<img src="/assets/img/notebook/roofline-model-measured-roofline.png" alt="Three log-log panels against repeat count from 1 to 256: runtime in microseconds stays flat near 100 until repeat 32 and then rises steeply; achieved teraflops climbs linearly toward a green peak line near 10; achieved memory bandwidth stays flat and then drops after repeat 32." width="680" loading="lazy">
<figcaption>Figure 1. The roofline measured on a GPU. Up to about 32 repeats the runtime (left) does not change: the kernel is memory-bound, the extra multiplies are free, and achieved FLOP/s climbs along the bandwidth slope (middle) while bandwidth stays flat just below its peak line (right; the values are in TB/s, although the original label says GB). Past the ridge the kernel becomes compute-bound: FLOP/s flattens just under the peak line, runtime grows with the work, and achieved bandwidth falls.
<span class="nb-credit">Source: Horace He (2022), <a href="https://horace.io/brrr_intro.html">Making Deep Learning Go Brrrr From First Principles</a>.</span></figcaption>
</figure>

### The ridge point of an A100
For an A100 80GB with [[Floating-Point Numbers|bf16]] [[How a GPU Works#Tensor Cores|Tensor Cores]]: $$\pi \approx 312$$ TFLOP/s and $$\beta \approx 2.0$$ TB/s, so

$$
I^\star \approx \frac{312 \times 10^{12}}{2.0 \times 10^{12}} \approx 156 \text{ FLOPs/byte}.
$$

To use the Tensor Cores fully, a kernel must do about 156 FLOPs for every byte it reads or writes. (For an H100 SXM, about 989 TFLOP/s and 3.35 TB/s give a ridge near 295, because compute grew faster than bandwidth. In bf16 the next generations went the other way: about 280 on a B200 and 210 on Rubin.)

**There are two ceilings.** FP32 math on ordinary cores has a much lower roof (≈ 19.5 TFLOP/s on an A100) than bf16 Tensor Cores; a matmul accidentally run in plain FP32 can be up to 16× slower (TF32 Tensor Cores, when enabled, narrow the gap).

**Real kernels stay below the roof.** Small or oddly shaped matrices (dimensions not multiples of 8/16) do not reach the [[How a GPU Works#Tensor Cores|Tensor Cores]] ceiling; real kernels typically top out around 70–80% of it.

## Intensity of a matrix multiplication
A matrix multiplication $$C = AB$$ with $$A \in \mathbb{R}^{m \times k}$$, $$B \in \mathbb{R}^{k \times n}$$ in a 2-byte format does $$2mkn$$ FLOPs (a multiply and an add per term) and, at best, moves each matrix once: $$2(mk + kn + mn)$$ bytes. For square $$n \times n$$ matrices:

$$
I = \frac{2n^3}{3 \cdot 2n^2} = \frac{n}{3},
$$

which grows with $$n$$, so big matmuls are compute-bound. Elementwise ops do $$O(1)$$ FLOPs per element no matter the size, so their intensity does not grow: it is $$1/6$$ for an add and only a few FLOPs per byte for costlier functions.

### Only as intense as the smallest dimension
What happens if the matrices are not square? Multiply an $$8 \times 4096$$ matrix (8 tokens) by a $$4096 \times 4096$$ weight matrix. Almost all the bytes belong to the weights, and each weight is used for only 8 multiply-adds, one per token. That is 16 FLOPs for a 2-byte number, so the intensity is about 8, although two of the three dimensions are large. A square matmul with $$n = 4096$$ has $$4096/3 \approx 1365$$.

For general shapes, cancel the 2s and divide the numerator and the denominator by $$mkn$$:

$$
I = \frac{2mkn}{2(mk + kn + mn)} = \frac{mkn}{mk + kn + mn} = \frac{1}{\frac{1}{n} + \frac{1}{m} + \frac{1}{k}} .
$$

The sum in the denominator is dominated by its largest term, $$1/\min(m, k, n)$$, so $$I < \min(m, k, n)$$. In the example, $$1/8$$ is far larger than the two terms $$1/4096$$, and $$I$$ comes out just below 8. Square matrices give $$1/(3/n) = n/3$$. But if one dimension is small, the matmul is memory-bound no matter how large the others are.

In a Transformer layer, $$k$$ and $$n$$ are model widths (thousands) and $$m$$ is the number of tokens processed together. With $$m = b$$ tokens and a $$d \times d$$ weight:

$$
I = \frac{1}{\frac{1}{b} + \frac{2}{d}} = \frac{bd}{d + 2b} \approx b \quad (b \ll d) .
$$

So the intensity is roughly the number of tokens that share the weights. Training and prefill process thousands of tokens at once and are compute-bound; decoding one token per sequence is not (examples 3 and 4).

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"matmul","size":4096}'></div>
<figcaption>Try it: the roofline of an A100 80GB (approximate peaks; dashed: the FP32 roof without Tensor Cores). A 4096 × 4096 matmul (I ≈ 1365) sits on the flat compute roof; shrink it to n = 64 and it slides down the bandwidth slope. Pick the elementwise add (I = 1/6) or the matrix × vector product (I ≈ 1) of the examples below, and compare naive attention with FlashAttention at the same sequence length.</figcaption>
</figure>

## Four kernels on an A100, by hand
All on an A100 80GB in bf16 (2 bytes per number), $$\pi \approx 312$$ TFLOP/s, $$\beta \approx 2.0$$ TB/s.

**1. Elementwise add** $$c = a + b$$ with $$n = 10^8$$: $$F = 10^8$$, $$B = 3 \cdot 2 \cdot 10^8 = 6 \times 10^8$$ bytes, so $$I = 1/6$$: memory time 0.3 ms against 0.3 µs of math, memory-bound by a factor of 1000 (the example in [[How a GPU Works]]); attained speed $$\beta I \approx 0.33$$ TFLOP/s.

**2. Square matmul**, $$n = 4096$$: $$F = 2 \cdot 4096^3 \approx 1.37 \times 10^{11}$$; $$B = 3 \cdot 2 \cdot 4096^2 \approx 1.01 \times 10^8$$ bytes (100.7 MB); $$I = 4096/3 \approx 1365 > 156$$.
Math time $$\approx 0.44$$ ms vs memory time $$\approx 0.05$$ ms: compute-bound, as it should be.

**3. Matrix × vector** (one token through a $$4096 \times 4096$$ weight, as in batch-1 decoding): $$F = 2 \cdot 4096^2 \approx 3.36 \times 10^7$$; the weight alone is $$2 \cdot 4096^2 \approx 3.36 \times 10^7$$ bytes, so $$I \approx 1$$.
Memory time $$\approx 16.8\ \mu\text{s}$$; math time $$\approx 0.11\ \mu\text{s}$$. The GPU is idle 99% of the time.

**4. Batching fixes example 3.** With $$b$$ tokens sharing the same weight, $$F = 2b \cdot 4096^2$$ while the bytes barely change, so $$I \approx b$$ (exactly $$bn/(n + 2b)$$ counting inputs and outputs, by the formula above). Setting $$bn/(n+2b) = 156$$ gives $$b \approx 170$$ tokens: that is roughly the batch an LLM server needs before decoding stops being bandwidth-bound.

## Climbing the roofline
- [[FLOPs and Memory of a Transformer]]: training-time matmuls have large batch × sequence dimensions and sit near the ceiling; this is where "model FLOPs utilization" (MFU) numbers come from.
- [[KV Cache]] and decoding in [[Language Models]]: each new token reads all weights and cached keys/values, so the time per token ≈ bytes / bandwidth; batching raises intensity.
- [[Quantization]] to int8/int4 halves or quarters the bytes per weight, which speeds up memory-bound decoding almost proportionally even if the math is unchanged.
- [[FlashAttention]] does not reduce attention FLOPs; it raises intensity by keeping the $$n \times n$$ scores in on-chip SRAM instead of writing them to HBM.
- Kernel fusion (e.g. `torch.compile`) merges elementwise ops such as [[Activation Functions]] and [[Initialization and Normalization|Layer Normalization]] so their data crosses HBM once.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">What is the arithmetic intensity of a square $$64 \times 64$$ bf16 matmul, and what FLOP rate can it reach at best on an A100?</summary>

$$I = n/3 \approx 21$$ FLOPs per byte ($$2 \cdot 64^3 = 524{,}288$$ FLOPs over $$3 \cdot 2 \cdot 64^2 = 24{,}576$$ bytes). That is below the ridge of 156, so it is memory-bound and reaches at most $$\beta I \approx 2.0 \times 10^{12} \times 21.3 \approx 43$$ TFLOP/s, about 14% of the 312 TFLOP/s peak.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A matmul multiplies a $$1 \times 8192$$ vector by an $$8192 \times 8192$$ matrix. The matrix is huge, so why is the kernel still memory-bound?</summary>

The intensity is $$1 / (1/m + 1/k + 1/n)$$, and the term for the smallest dimension dominates, so $$I < \min(m, k, n) = 1$$. Each weight is loaded and used for a single multiply-add; making the other two dimensions larger adds bytes and FLOPs in the same proportion ([Only as intense as the smallest dimension](#only-as-intense-as-the-smallest-dimension)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An H100 SXM has about 3.2 times the A100's bf16 FLOP/s. How much faster should a large, memory-bound LayerNorm run on it?</summary>

About $$3.35 / 2.0 \approx 1.7$$ times, the ratio of bandwidths. A memory-bound kernel sits on the slanted part of the roofline, where attained FLOP/s is $$\beta I$$, so the peak compute does not enter at all.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With $$d = 4096$$, about how many tokens $$b$$ must share each weight before decoding stops being bandwidth-bound on an H100 SXM (ridge about 295)?</summary>

Solve $$bd/(d + 2b) = 295$$: $$4096\,b = 295 \cdot 4096 + 590\,b$$, so $$b \approx 1{,}208{,}000 / 3506 \approx 345$$ tokens, about twice the 170 an A100 needs. The ridge sets the batch a GPU needs: on Rubin, where it is near 210 in bf16, about 230 tokens are enough.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The weights of example 3 (one token through a $$4096 \times 4096$$ weight) are stored in int4 instead of bf16. What happens to the intensity and to the time?</summary>

The FLOPs stay $$2 \cdot 4096^2$$ but the weight shrinks to 0.5 bytes per number, so $$I \approx 4$$ FLOPs per byte. That is still far below the ridge, so the kernel stays memory-bound, and its time drops with the bytes, from about 16.8 µs to about 4.2 µs.

</details>

## Learn more
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): the compute-bound / memory-bound / overhead-bound picture with PyTorch examples.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the opening chapter on rooflines (arithmetic intensity of matmuls, communication rooflines).
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the GPU and kernels lectures and the resource-accounting exercises.
- Williams, Waterman and Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures" (2009): the original roofline paper.
