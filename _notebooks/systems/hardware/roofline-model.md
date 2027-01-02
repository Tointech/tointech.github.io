---
title: Arithmetic Intensity and the Roofline Model
updated: 2027-01-02
order: 3
tags: [hardware, performance]
aliases: [Roofline Model, Arithmetic Intensity]
---
> **Why it matters.** Every GPU kernel (a program running on the GPU) is limited either by how fast the chip can calculate or by how fast it can move data from memory. One number tells you which, before you run anything: the floating-point operations (FLOPs) the kernel does per byte it moves, called its *arithmetic intensity*. It explains why large matrix multiplications (matmuls) reach 70–80% of the chip's peak speed, while LayerNorm, or an LLM that writes for one user at a time, reaches about 1%. It also tells you what to change to go faster: process more inputs together (larger batches), join several kernels into one (fusion), or store the numbers in fewer bits (quantization).

**Builds on:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Matrix Multiplication]] · [[Floating-Point Numbers]]<br>**Leads to:** [[Kernels and Compilers]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]] · [[KV Cache]] · [[Comparing GPUs]]
{: .nb-path}

## The chef and the waiter
Think of a kitchen. The chef (compute) can chop 300 vegetables a minute, but a single waiter (memory bandwidth) brings in only 2 crates a minute. If each crate needs little chopping, the chef stands idle waiting for crates: you are **memory-bound**. If each crate needs a lot of work, the waiter keeps up and the chef is the bottleneck: you are **compute-bound**. What decides it is the *work per crate*. The chef can keep up with $$300 / 2 = 150$$ vegetables per crate; with fewer he waits, with more the crates pile up. Work per crate corresponds to FLOPs per byte, the arithmetic intensity.

## Arithmetic intensity
For a kernel that does $$F$$ floating-point operations and moves $$B$$ bytes between HBM (the GPU's main memory) and the chip, the arithmetic intensity is

$$
I = \frac{F}{B} \quad \text{(FLOPs per byte)}.
$$

**Count the right bytes.** $$B$$ counts only the traffic to the level of memory that is the bottleneck, which is usually HBM. A number that is loaded once from HBM and then used 100 times from cache or shared memory (the small fast memories on the chip) counts once. Tiling, computing a matmul in square pieces that fit into shared memory, raises the intensity in exactly this way.

## The roofline formula
A processor has two limits: its peak compute $$\pi$$, the most FLOPs it can do per second (here a name, not the number 3.14), and its memory bandwidth $$\beta$$, the bytes its memory delivers per second. An A100, the example GPU of the last two notes, has about $$\pi = 312$$ TFLOP/s ($$312 \times 10^{12}$$ FLOPs per second) in the 2-byte format bf16 and $$\beta = 2.0$$ TB/s. Give it a kernel that does $$F = 10^{11}$$ FLOPs and moves $$B = 10^9$$ bytes:

- The math needs at least $$F/\pi = 10^{11} / (312 \times 10^{12}) \approx 0.32$$ ms.
- The data need at least $$B/\beta = 10^9 / (2.0 \times 10^{12}) = 0.5$$ ms.

A GPU does both at once: while some threads calculate, others wait for their data. So the time is roughly the longer of the two, 0.5 ms, and not their sum. The data take longer, so the kernel is memory-bound. Doing $$10^{11}$$ FLOPs in 0.5 ms is a speed of 200 TFLOP/s, less than the 312 the chip could do.

The intensity gives the same speed directly. This kernel does $$I = 10^{11}/10^9 = 100$$ FLOPs per byte, and $$2.0 \times 10^{12}$$ bytes arrive per second, so it does $$2.0 \times 10^{12} \times 100 = 200 \times 10^{12}$$ FLOPs per second. With a higher intensity it would get faster, until it reached the peak of 312.

In general, with $$T$$ for the time of the kernel:

$$
T \approx \max\!\left(\frac{F}{\pi}, \frac{B}{\beta}\right), \qquad \text{attainable FLOP/s} = \frac{F}{T} = \min(\pi,\ \beta \cdot I).
$$

Plot this speed against $$I$$, with logarithmic scales on both axes. For small $$I$$ the speed is $$\beta I$$: twice the intensity gives twice the speed, a slanted line that lies higher when the bandwidth is higher. For large $$I$$ the speed stays at $$\pi$$, a flat line. Together they look like the edge of a roof, which gives the **roofline** its name. The two lines meet where $$\beta I = \pi$$, at the **ridge point** $$I^\star = \pi / \beta$$. Kernels with $$I < I^\star$$ are memory-bound; kernels with $$I > I^\star$$ are compute-bound.

Figure 1 shows this bend in a measurement. The kernel reads each element of a tensor once, multiplies it by 2 as many times as the number `repeat` says, and writes it once. The repeated multiplications happen in registers, so each extra one adds FLOPs without adding bytes, and the intensity grows in proportion to `repeat`.

<figure class="nb-fig">
<img src="/assets/img/notebook/roofline-model-measured-roofline.png" alt="Three log-log panels against repeat count from 1 to 256: runtime in microseconds stays flat near 100 until repeat 32 and then rises steeply; achieved teraflops climbs linearly toward a green peak line near 10; achieved memory bandwidth stays flat and then drops after repeat 32." width="680" loading="lazy">
<figcaption>Figure 1. The roofline measured on a GPU. Up to about 32 repeats the runtime (left) does not change: the kernel is memory-bound, and the extra multiplications cost no time, because they are done while the chip would otherwise wait for data. The FLOP/s it reaches therefore climb (middle), while the bandwidth stays just below its peak line (right; the values are in TB/s, although the original label says GB). Past the ridge the kernel is compute-bound: the FLOP/s stay just under their peak line, the runtime grows with the work, and the bandwidth it uses falls.
<span class="nb-credit">Source: Horace He (2022), <a href="https://horace.io/brrr_intro.html">Making Deep Learning Go Brrrr From First Principles</a>.</span></figcaption>
</figure>

### The ridge point of an A100
For an A100 80GB that multiplies [[Floating-Point Numbers|bf16]] matrices on its [[How a GPU Works#Tensor Cores|Tensor Cores]], the units built for this, $$\pi \approx 312$$ TFLOP/s and $$\beta \approx 2.0$$ TB/s, so

$$
I^\star \approx \frac{312 \times 10^{12}}{2.0 \times 10^{12}} \approx 156 \text{ FLOPs/byte}.
$$

To use the Tensor Cores fully, a kernel must do about 156 FLOPs for every byte it reads or writes. On the H100 (SXM version), the next generation, about 989 TFLOP/s and 3.35 TB/s give a ridge near 295: compute grew 3.2 times and bandwidth only 1.7 times. In bf16 the two generations after that went the other way, with about 280 on a B200 and 210 on Rubin ([[Comparing GPUs]] has their numbers).

**There are two ceilings.** 32-bit arithmetic (FP32) on the ordinary cores has a much lower flat roof, about 19.5 TFLOP/s on an A100, than bf16 on the Tensor Cores with 312 TFLOP/s. A matmul that is accidentally run in plain FP32 can therefore be up to $$312 / 19.5 = 16$$ times slower. PyTorch can also run FP32 matmuls on the Tensor Cores in a shortened format, TF32, if you allow it; the difference is then smaller.

**Real kernels stay below the roof.** The peak assumes that every unit is busy in every clock cycle. [[How a GPU Works#Tensor Cores|Tensor Cores]] multiply small tiles of fixed size, so matrices whose dimensions are not multiples of 8 or 16 leave some tiles partly empty, and small matrices do not give enough work to all units. Even large, well-shaped matmuls typically reach only about 70–80% of the peak.

## Intensity of a matrix multiplication
A matrix multiplication $$C = AB$$ with $$A \in \mathbb{R}^{m \times k}$$, $$B \in \mathbb{R}^{k \times n}$$ in a 2-byte format does $$2mkn$$ FLOPs (a multiply and an add per term) and, at best, moves each of the three matrices once: $$2(mk + kn + mn)$$ bytes, 2 bytes for every entry of $$A$$, $$B$$ and $$C$$. For square $$n \times n$$ matrices:

$$
I = \frac{2n^3}{3 \cdot 2n^2} = \frac{n}{3},
$$

which grows with $$n$$: twice the size means 8 times the FLOPs but only 4 times the bytes. On an A100 a square matmul can be compute-bound once $$n/3 > 156$$, that is, for $$n$$ above about 470. Elementwise operations do the same few FLOPs for each element, whatever the size of the tensor, so their intensity does not grow. An addition $$c = a + b$$ does 1 FLOP for three 2-byte numbers moved, an intensity of $$1/6$$. Functions that need more arithmetic per element reach only a few FLOPs per byte.

### Only as intense as the smallest dimension
What happens if the matrices are not square? Multiply an $$8 \times 4096$$ matrix (8 tokens) by a $$4096 \times 4096$$ weight matrix. Almost all the bytes belong to the weights, and each weight is used for only 8 multiply-adds, one per token. That is 16 FLOPs for a 2-byte number, so the intensity is about $$16 / 2 = 8$$, although two of the three dimensions are 4096. A square matmul with $$n = 4096$$ has an intensity of $$4096/3 \approx 1365$$.

For general shapes, cancel the 2s and divide the numerator and the denominator by $$mkn$$:

$$
I = \frac{2mkn}{2(mk + kn + mn)} = \frac{mkn}{mk + kn + mn} = \frac{1}{\frac{1}{n} + \frac{1}{m} + \frac{1}{k}} .
$$

The largest of the three terms in the denominator belongs to the smallest dimension: it is $$1/\min(m, k, n)$$. The whole sum is larger than this one term, so $$I < \min(m, k, n)$$. In the example, $$1/8 = 0.125$$ is far larger than the two terms $$1/4096 \approx 0.00024$$, and $$I$$ comes out at 7.97. Square matrices give $$1/(3/n) = n/3$$, as before. So if one dimension is smaller than the ridge point, 156 on an A100, the matmul is memory-bound no matter how large the others are.

In a Transformer layer, $$k$$ and $$n$$ are model widths (thousands) and $$m$$ is the number of tokens processed together. Put $$m = b$$ tokens and $$k = n = d$$, a $$d \times d$$ weight matrix, into the formula:

$$
I = \frac{1}{\frac{1}{b} + \frac{2}{d}} = \frac{bd}{d + 2b} \approx b \quad (b \ll d) .
$$

Here $$b \ll d$$ means that $$b$$ is much smaller than $$d$$. So the intensity is roughly the number of tokens that share the weights. Training processes thousands of tokens at once, and so does prefill, the first pass of an LLM over the whole prompt; both are compute-bound. Decoding, which then produces the answer one token at a time for each sequence, is not (examples 3 and 4 below).

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"matmul","size":4096}'></div>
<figcaption>Try it: the roofline of an A100 80GB (approximate peaks; dashed: the FP32 roof without Tensor Cores). A 4096 × 4096 matmul (I ≈ 1365) sits on the flat compute roof; shrink it to n = 64 and it slides down the bandwidth slope. Pick the elementwise add (I = 1/6) or the matrix × vector product (I ≈ 1) of the examples below, and compare naive attention, which writes its table of scores to HBM, with FlashAttention, which does not, at the same sequence length.</figcaption>
</figure>

## Four kernels on an A100, by hand
All on an A100 80GB in bf16 (2 bytes per number), $$\pi \approx 312$$ TFLOP/s, $$\beta \approx 2.0$$ TB/s.

**1. Elementwise add** $$c = a + b$$ with $$n = 10^8$$: $$F = 10^8$$, $$B = 3 \cdot 2 \cdot 10^8 = 6 \times 10^8$$ bytes, so $$I = 1/6$$: memory time 0.3 ms against about 5 µs of math on the ordinary FP32 cores (19.5 TFLOP/s; the Tensor Cores only multiply matrices), memory-bound by a factor of about 60 (the example in [[How a GPU Works]]); attained speed $$\beta I \approx 0.33$$ TFLOP/s.

**2. Square matmul**, $$n = 4096$$: $$F = 2 \cdot 4096^3 \approx 1.37 \times 10^{11}$$; $$B = 3 \cdot 2 \cdot 4096^2 \approx 1.01 \times 10^8$$ bytes (100.7 MB); $$I = 4096/3 \approx 1365 > 156$$.
The arithmetic needs $$F/\pi \approx 0.44$$ ms and the data need $$B/\beta \approx 0.05$$ ms: the kernel is compute-bound, as an intensity above the ridge point of 156 says.

**3. Matrix × vector** (one token through a $$4096 \times 4096$$ weight matrix, as when an LLM decodes for a single user): $$F = 2 \cdot 4096^2 \approx 3.36 \times 10^7$$; the weights alone are $$2 \cdot 4096^2 \approx 3.36 \times 10^7$$ bytes, so $$I \approx 1$$.
The data need $$\approx 16.8\ \mu\text{s}$$, the arithmetic $$\approx 0.11\ \mu\text{s}$$. The Tensor Cores are idle 99% of the time.

**4. Batching fixes example 3.** With $$b$$ tokens sharing the same weight, $$F = 2b \cdot 4096^2$$ while the bytes barely change, so $$I \approx b$$. Counting the inputs and outputs as well, the formula above gives exactly $$bn/(n + 2b)$$ with $$n = 4096$$. Setting $$bn/(n+2b) = 156$$ gives $$b \approx 170$$ tokens. An LLM server must therefore decode for roughly 170 sequences together before these matmuls stop being memory-bound.

## Climbing the roofline
The notes that follow use the roofline again and again. Here is where each one fits in:
- [[FLOPs and Memory of a Transformer]]: in training, the number of tokens per matmul is the batch size times the sequence length, often thousands, so these matmuls lie on the flat part. "Model FLOPs utilization" (MFU) states which fraction of the peak a training run really reaches.
- [[KV Cache]] and decoding in [[Language Models]]: each new token reads all weights and the stored keys and values of the earlier tokens, so the time per token is about these bytes divided by the bandwidth. Batching raises the intensity, as in example 4.
- [[Quantization]] to 8-bit or 4-bit integers (int8, int4) halves or quarters the 2 bytes per weight. Memory-bound decoding then becomes almost 2 or 4 times faster, even if the number of FLOPs is unchanged.
- [[FlashAttention]] does not reduce attention FLOPs; it raises the intensity. For a sequence of $$n$$ tokens, attention computes an $$n \times n$$ table of scores; FlashAttention computes it in pieces that stay in the fast memory on the chip (SRAM) and never writes the table to HBM.
- Kernel fusion (done by `torch.compile` in PyTorch, for example) joins elementwise operations such as [[Activation Functions]] and [[Initialization and Normalization|Layer Normalization]] into one kernel. Their data are then read from HBM and written back once, and not once per operation.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">What is the arithmetic intensity of a square $$64 \times 64$$ bf16 matmul, and what FLOP rate can it reach at best on an A100?</summary>

$$I = n/3 \approx 21$$ FLOPs per byte ($$2 \cdot 64^3 = 524{,}288$$ FLOPs over $$3 \cdot 2 \cdot 64^2 = 24{,}576$$ bytes). That is below the ridge of 156, so it is memory-bound and reaches at most $$\beta I \approx 2.0 \times 10^{12} \times 21.3 \approx 43$$ TFLOP/s, about 14% of the 312 TFLOP/s peak.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A matmul multiplies a $$1 \times 8192$$ vector by an $$8192 \times 8192$$ matrix. The matrix is huge, so why is the kernel still memory-bound?</summary>

The intensity is $$1 / (1/m + 1/k + 1/n)$$, here with $$m = 1$$ and $$k = n = 8192$$. The sum is larger than its term $$1/m = 1$$, so $$I < \min(m, k, n) = 1$$. Each weight is loaded and used for a single multiply-add; making the other two dimensions larger adds bytes and FLOPs in the same proportion ([Only as intense as the smallest dimension](#only-as-intense-as-the-smallest-dimension)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An H100 SXM has about 3.2 times the A100's bf16 FLOP/s. How much faster should a large, memory-bound LayerNorm run on it?</summary>

About $$3.35 / 2.0 \approx 1.7$$ times, the ratio of the two bandwidths (3.35 TB/s and 2.0 TB/s). A memory-bound kernel sits on the slanted part of the roofline, where attained FLOP/s is $$\beta I$$, so the peak compute does not enter at all.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With a $$d \times d$$ weight matrix and $$d = 4096$$, about how many tokens $$b$$ must share the weights before decoding stops being memory-bound on an H100 SXM (ridge about 295)?</summary>

The intensity is $$bd/(d + 2b)$$. Set $$bd/(d + 2b) = 295$$ and multiply by $$d + 2b$$: $$4096\,b = 295 \cdot 4096 + 590\,b$$, so $$b \approx 1{,}208{,}000 / 3506 \approx 345$$ tokens, about twice the 170 an A100 needs. The ridge sets the batch a GPU needs: on Rubin, two generations after the H100, where it is near 210 in bf16, about 230 tokens are enough.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The weights of example 3 (one token through a $$4096 \times 4096$$ weight) are stored in int4 (4 bits per number) instead of bf16. What happens to the intensity and to the time?</summary>

The FLOPs stay $$2 \cdot 4096^2$$ but each weight shrinks from 2 bytes to half a byte, so 2 FLOPs per weight now give $$I \approx 4$$ FLOPs per byte. That is still far below the ridge, so the kernel stays memory-bound, and its time drops with the bytes, from about 16.8 µs to about 4.2 µs.

</details>

## Learn more
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): the compute-bound / memory-bound / overhead-bound picture with PyTorch examples.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the opening chapter on rooflines (arithmetic intensity of matmuls, communication rooflines).
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the GPU and kernels lectures and the resource-accounting exercises.
- Williams, Waterman and Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures" (2009): the original roofline paper.
