---
title: Arithmetic Intensity and the Roofline Model
status: leaf
updated: 2026-12-05
order: 3
tags: [hardware, performance]
aliases: [Roofline Model, Arithmetic Intensity]
---
> **Why it matters.** Every GPU kernel is limited either by how fast the chip can do math or by how fast it can move data from memory. One number — FLOPs per byte moved, the *arithmetic intensity* — tells you which, before you run anything. It explains why big matmuls hit 70–80% of peak while LayerNorm or batch-1 LLM decoding hit a few percent, and what to change (batch more, fuse, quantize) to go faster.

**Builds on:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Matrix Multiplication]] · [[Floating-Point Numbers]]<br>**Leads to:** [[Tensor Cores]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]] · [[KV Cache]]
{: .nb-path}

## Intuition
Think of a kitchen. The chef (compute) can chop 300 vegetables a minute, but a single waiter (memory bandwidth) brings in only 2 crates a minute. If each crate needs little chopping, the chef stands idle waiting for crates: you are **memory-bound**. If each crate needs a lot of work, the waiter keeps up and the chef is the bottleneck: you are **compute-bound**. What decides it is *work per crate* — arithmetic intensity.

## The idea
For a kernel that does $$F$$ floating-point operations and moves $$B$$ bytes between HBM and the chip:

$$
I = \frac{F}{B} \quad \text{(FLOPs per byte)}.
$$

A processor with peak compute $$\pi$$ (FLOP/s) and memory bandwidth $$\beta$$ (bytes/s) needs at least $$F/\pi$$ seconds for the math and $$B/\beta$$ for the data. Since the two overlap, the time is roughly the larger one:

$$
T \approx \max\!\left(\frac{F}{\pi}, \frac{B}{\beta}\right), \qquad \text{attainable FLOP/s} = \frac{F}{T} = \min(\pi,\ \beta \cdot I).
$$

On a log-log plot, $$\min(\pi, \beta I)$$ is a slanted line (slope = bandwidth) meeting a flat ceiling (peak compute): the **roofline**. They meet at the **ridge point** $$I^\star = \pi / \beta$$. Kernels with $$I < I^\star$$ are memory-bound; with $$I > I^\star$$ compute-bound.

For an A100 80GB with [[bf16]] [[Tensor Cores]]: $$\pi \approx 312$$ TFLOP/s and $$\beta \approx 2.0$$ TB/s, so

$$
I^\star \approx \frac{312 \times 10^{12}}{2.0 \times 10^{12}} \approx 156 \text{ FLOPs/byte}.
$$

To use the Tensor Cores fully, a kernel must do about 156 FLOPs for every byte it reads or writes. (For an H100 SXM, about 989 TFLOP/s and 3.35 TB/s give a ridge near 295: compute grew faster than bandwidth, so the bar keeps rising.)

**Matrix multiplication** $$C = AB$$ with $$A \in \mathbb{R}^{m \times k}$$, $$B \in \mathbb{R}^{k \times n}$$ in a 2-byte format does $$2mkn$$ FLOPs (a multiply and an add per term) and, at best, moves each matrix once: $$2(mk + kn + mn)$$ bytes. For square $$n \times n$$ matrices:

$$
I = \frac{2n^3}{3 \cdot 2n^2} = \frac{n}{3},
$$

which grows with $$n$$ — big matmuls are compute-bound. Elementwise ops do $$O(1)$$ FLOPs per element no matter the size, so their intensity stays below 1.

<figure class="nb-fig">
<svg viewBox="0 0 600 320" width="600" role="img" aria-label="Log-log roofline of an A100 with an elementwise add, a matrix-vector product and a large matmul">
<line class="grid" x1="70.0" y1="30" x2="70.0" y2="270"/>
<text class="ts tc" x="70.0" y="286">0.1</text>
<line class="grid" x1="170.0" y1="30" x2="170.0" y2="270"/>
<text class="ts tc" x="170.0" y="286">1</text>
<line class="grid" x1="270.0" y1="30" x2="270.0" y2="270"/>
<text class="ts tc" x="270.0" y="286">10</text>
<line class="grid" x1="370.0" y1="30" x2="370.0" y2="270"/>
<text class="ts tc" x="370.0" y="286">100</text>
<line class="grid" x1="470.0" y1="30" x2="470.0" y2="270"/>
<text class="ts tc" x="470.0" y="286">1000</text>
<line class="grid" x1="570.0" y1="30" x2="570.0" y2="270"/>
<text class="ts tc" x="570.0" y="286">10⁴</text>
<line class="grid" x1="70" y1="270.0" x2="570" y2="270.0"/>
<text class="ts" x="62" y="274.0" text-anchor="end">0.1</text>
<line class="grid" x1="70" y1="210.0" x2="570" y2="210.0"/>
<text class="ts" x="62" y="214.0" text-anchor="end">1</text>
<line class="grid" x1="70" y1="150.0" x2="570" y2="150.0"/>
<text class="ts" x="62" y="154.0" text-anchor="end">10</text>
<line class="grid" x1="70" y1="90.0" x2="570" y2="90.0"/>
<text class="ts" x="62" y="94.0" text-anchor="end">100</text>
<line class="grid" x1="70" y1="30.0" x2="570" y2="30.0"/>
<text class="ts" x="62" y="34.0" text-anchor="end">1000</text>
<line class="ax" x1="70" y1="270" x2="570" y2="270"/><line class="ax" x1="70" y1="270" x2="70" y2="30"/>
<text class="t tc" x="320.0" y="304">arithmetic intensity (FLOPs per byte of HBM traffic)</text>
<text class="t" x="8" y="18">attainable TFLOP/s</text>
<path class="c1 thick" d="M70.0,251.9 L389.3,60.4 L570,60.4"/>
<path class="cm dash" d="M268.9,132.6 L570,132.6"/>
<text class="ts" x="566" y="126.6" text-anchor="end">FP32 CUDA cores ≈ 19.5</text>
<text class="ts" x="566" y="54.4" text-anchor="end">bf16 Tensor Cores ≈ 312</text>
<line class="cm dash" x1="389.3" y1="60.4" x2="389.3" y2="270"/>
<text class="ts" x="393.3" y="264">ridge ≈ 156</text>
<text class="ts" transform="translate(217.7,155.3) rotate(-31.0)">slope = 2 TB/s</text>
<circle class="f2" cx="92.2" cy="238.6" r="5"/>
<text class="ts" x="100.2" y="252.6">x + y (elementwise)</text>
<circle class="f2" cx="170.0" cy="191.9" r="5"/>
<text class="ts" x="178.0" y="205.9">matrix × vector (decode)</text>
<circle class="f3" cx="483.5" cy="60.4" r="5"/>
<text class="ts" x="477.5" y="78.4" text-anchor="end">4096² matmul</text>
<text class="ts" x="77.9" y="61.4">memory-bound ←</text>
<text class="ts" x="430.2" y="173.9">→ compute-bound</text>
</svg>
<figcaption>Figure 1. Roofline of an A100 80GB (approximate peaks). Below the ridge at ≈ 156 FLOPs/byte the attainable speed is bandwidth × intensity; above it, the flat compute ceiling. An elementwise add (I = 1/6) and a matrix-vector product (I ≈ 1) sit far down the slope; a 4096 × 4096 matmul (I ≈ 1365) reaches the ceiling.</figcaption>
</figure>

## Worked example
All on an A100 80GB in bf16 (2 bytes per number), $$\pi \approx 312$$ TFLOP/s, $$\beta \approx 2.0$$ TB/s.

**1. Elementwise add** $$c = a + b$$ with $$n = 10^8$$: $$F = 10^8$$, $$B = 3 \cdot 2 \cdot 10^8 = 6 \times 10^8$$ bytes, so $$I = 1/6$$.
Memory time $$6 \times 10^8 / 2 \times 10^{12} = 0.3$$ ms; math time $$10^8 / 312 \times 10^{12} \approx 0.3\ \mu\text{s}$$. Memory-bound by a factor of 1000; attained speed $$\beta I \approx 0.33$$ TFLOP/s.

**2. Square matmul**, $$n = 4096$$: $$F = 2 \cdot 4096^3 \approx 1.37 \times 10^{11}$$; $$B = 3 \cdot 2 \cdot 4096^2 \approx 1.01 \times 10^8$$ bytes (100.7 MB); $$I = 4096/3 \approx 1365 > 156$$.
Math time $$\approx 0.44$$ ms vs memory time $$\approx 0.05$$ ms: compute-bound, as it should be.

**3. Matrix × vector** (one token through a $$4096 \times 4096$$ weight, as in batch-1 decoding): $$F = 2 \cdot 4096^2 \approx 3.36 \times 10^7$$; the weight alone is $$2 \cdot 4096^2 \approx 3.36 \times 10^7$$ bytes, so $$I \approx 1$$.
Memory time $$\approx 16.8\ \mu\text{s}$$; math time $$\approx 0.11\ \mu\text{s}$$. The GPU is idle 99% of the time.

**4. Batching fixes example 3.** With $$b$$ tokens sharing the same weight, $$F = 2b \cdot 4096^2$$ while the bytes barely change, so $$I \approx b$$ (exactly $$bn/(n + 2b)$$ counting inputs and outputs). Setting $$bn/(n+2b) = 156$$ gives $$b \approx 170$$ tokens: that is roughly the batch an LLM server needs before decoding stops being bandwidth-bound.

## Where it shows up
- [[FLOPs and Memory of a Transformer]]: training-time matmuls have large batch × sequence dimensions and sit near the ceiling; this is where "model FLOPs utilization" (MFU) numbers come from.
- [[KV Cache]] and decoding in [[Language Models]]: each new token reads all weights and cached keys/values, so decode speed ≈ bytes / bandwidth; batching raises intensity.
- [[Quantization]] to int8/int4 halves or quarters the bytes per weight, which speeds up memory-bound decoding almost proportionally even if the math is unchanged.
- [[FlashAttention]] does not reduce attention FLOPs; it raises intensity by keeping the $$n \times n$$ scores in on-chip SRAM instead of writing them to HBM.
- Kernel fusion (e.g. `torch.compile`) merges elementwise ops such as [[Activation Functions]] and [[Layer Normalization]] so their data crosses HBM once.

## Pitfalls
- **Peak numbers are for dense, well-shaped matmuls.** Small or oddly shaped matrices (dimensions not multiples of 8/16) do not reach the [[Tensor Cores]] ceiling; real kernels typically top out around 70–80% of it.
- **Count the right bytes.** Intensity is about traffic to the memory level that is the bottleneck (usually HBM). Data reused from cache or shared memory does not count — which is exactly how tiling raises intensity.
- **Two ceilings.** FP32 math on ordinary cores has a much lower roof (≈ 19.5 TFLOP/s on an A100) than bf16 Tensor Cores; a matmul accidentally run in plain FP32 can be up to 16× slower (TF32 Tensor Cores, when enabled, narrow the gap).

## Learn more
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): the compute-bound / memory-bound / overhead-bound picture with PyTorch examples.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the opening chapter on rooflines (arithmetic intensity of matmuls, communication rooflines).
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the GPU and kernels lectures and the resource-accounting exercises.
- Williams, Waterman and Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures" (2009): the original roofline paper.
