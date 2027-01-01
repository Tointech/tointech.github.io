---
title: Memory Hierarchy and Bandwidth
updated: 2027-01-01
order: 2
tags: [hardware, memory]
aliases: [HBM, SRAM, Memory Bandwidth]
---

> **Why it matters.** On a modern GPU, moving a number usually costs far more time than computing with it. Memory comes in levels, from tiny and fast (registers, on-chip SRAM) to huge and slow (HBM, then CPU memory), and fast ML code keeps data in the fast levels as much as possible. This explains tiling, kernel fusion, [[FlashAttention]], why LLM decoding speed is set by HBM bandwidth, and why LLM serving is limited by the size of the [[KV Cache]].

**Builds on:** [[How a GPU Works]] · [[Floating-Point Numbers]]<br>**Leads to:** [[Arithmetic Intensity and the Roofline Model]] · [[Kernels and Compilers]] · [[FlashAttention]] · [[KV Cache]]
{: .nb-path}

## How fast can a 7B model talk?

Start with a question that has nothing to do with FLOPs. A 7B-parameter language model is served in [[Floating-Point Numbers|bf16]] on one A100 80GB, answering one user at a time. How many tokens per second can it generate at most?

To produce one token, the model runs one forward pass. Every weight matrix multiplies the current token's vector, so every one of the $$7 \times 10^9$$ weights must travel from GPU memory to the compute units once per token. In bf16 that is

$$
7 \times 10^9 \times 2 \text{ bytes} = 14 \text{ GB per token}.
$$

The A100's main memory (HBM) delivers about 2.0 TB/s. So just reading the weights takes

$$
\frac{14 \times 10^9 \text{ B}}{2.0 \times 10^{12} \text{ B/s}} = 7 \text{ ms},
$$

which caps generation at about $$1 / 7\ \text{ms} \approx 140$$ tokens per second. The arithmetic is tiny by comparison: about $$2 \times 7 \times 10^9 = 1.4 \times 10^{10}$$ FLOPs per token, which the Tensor Cores (about 312 TFLOP/s in bf16) finish in 0.045 ms. The GPU spends more than 99% of the step waiting for bytes.

Nothing about the math would change this answer. A GPU twice as fast at FLOPs gives the same 140 tokens/s; a GPU with more bandwidth helps directly (an H100 SXM at about 3.35 TB/s reads the 14 GB in about 4.2 ms, roughly 240 tokens/s); storing the weights in 4 bits ([[Quantization|int4]], 3.5 GB) cuts the read to about 1.75 ms. This note is about the machinery behind that calculation: where data lives on a GPU, how fast each place is, and how kernels are written to read slow memory as rarely as possible.

## The levels of memory on a GPU

A number used by a Tensor Core may come from five places. The closer to the cores, the smaller and faster. Approximate figures for an NVIDIA A100 80GB (SXM), as in [[How a GPU Works]]:

<figure class="nb-fig">
<svg viewBox="0 0 640 260" width="640" role="img" aria-label="Memory pyramid of an A100: registers, shared memory, L2, HBM, host memory, with sizes and bandwidths">
<text class="ts" x="10" y="18">size (A100 80GB, approx.)</text>
<text class="ts" x="630" y="18" text-anchor="end">bandwidth / note</text>
<polygon class="f2" fill-opacity="0.75" points="290.0,30 350.0,30 375.7,66 264.3,66"/>
<text class="t tc" x="320" y="53">registers</text>
<text class="ts" x="10" y="53">256 KB / SM, ≈27 MB total</text>
<text class="ts" x="630" y="53" text-anchor="end">private to one thread</text>
<polygon class="f2" fill-opacity="0.5" points="261.4,70 378.6,70 404.3,106 235.7,106"/>
<text class="t tc" x="320" y="93">shared mem / L1</text>
<text class="ts" x="10" y="93">≤192 KB / SM, ≈20 MB total</text>
<text class="ts" x="630" y="93" text-anchor="end">≈19 TB/s total</text>
<polygon class="f3" fill-opacity="0.4" points="232.9,110 407.1,110 432.9,146 207.1,146"/>
<text class="t tc" x="320" y="133">L2 cache</text>
<text class="ts" x="10" y="133">40 MB</text>
<text class="ts" x="630" y="133" text-anchor="end">shared by all SMs</text>
<polygon class="f1" fill-opacity="0.4" points="204.3,150 435.7,150 461.4,186 178.6,186"/>
<text class="t tc" x="320" y="173">HBM2e</text>
<text class="ts" x="10" y="173">80 GB</text>
<text class="ts" x="630" y="173" text-anchor="end">≈2.0 TB/s</text>
<polygon class="fm" fill-opacity="1" points="175.7,190 464.3,190 490.0,226 150.0,226"/>
<text class="t tc" x="320" y="213">CPU DRAM (host)</text>
<text class="ts" x="10" y="213">100s of GB – TBs</text>
<text class="ts" x="630" y="213" text-anchor="end">≈32 GB/s (PCIe 4.0)</text>
<text class="ts tc" x="320" y="246">each level down: bigger, slower, farther from the cores</text>
</svg>
<figcaption>Figure 1. The memory hierarchy of an A100 80GB (approximate). Registers and shared memory are on-chip SRAM inside each of the 108 SMs; the 19 TB/s is the combined shared-memory bandwidth of all SMs. From SRAM to HBM the bandwidth drops about 10×, from HBM to host memory over PCIe about 60× more.</figcaption>
</figure>

- **Registers.** 256 KB per SM, about 27 MB over 108 SMs. Each thread owns a few dozen to a couple of hundred 32-bit registers. Operands for arithmetic come from here; access is essentially free.
- **Shared memory / L1.** Up to 192 KB of SRAM per SM, split between a hardware-managed L1 cache and *shared memory*, a scratchpad the programmer fills explicitly and all threads of a block can read. Each SM can deliver 128 bytes per clock from it; over 108 SMs at about 1.41 GHz that is $$128 \times 108 \times 1.41 \times 10^9 \approx 19.5$$ TB/s, the "19 TB/s" quoted in the [[FlashAttention]] paper.
- **L2 cache.** 40 MB on the chip, shared by all SMs. It catches re-reads: if two SMs need the same tile of a matrix, the second often finds it here.
- **HBM (high-bandwidth memory).** 80 GB of stacked DRAM in the same package as the chip, at about 2.0 TB/s. This is where weights, activations, gradients, optimizer state and the [[KV Cache]] live. "GPU memory" in an out-of-memory error means HBM.
- **Host memory.** The CPU's DRAM, reached over PCIe 4.0 at about 32 GB/s in each direction for an x16 link. Large, but about 60× slower than HBM: copying 14 GB of weights from the host takes about 0.44 s, a lifetime next to a 7 ms decode step.

Two more links matter once there are several GPUs. GPUs in one server talk over NVLink (about 600 GB/s in total per A100), and servers talk over a network such as InfiniBand, slower still. They shape [[Data Parallelism]], [[Tensor and Pipeline Parallelism]] and [[Collective Communication]].

**Why not make everything SRAM?** SRAM stores a bit in six transistors and sits next to the logic, so it is fast but takes a lot of chip area per byte. DRAM stores a bit as charge in one capacitor, so it is dense but slow to access, and it sits off the chip. Chip area is finite, so the fast levels are measured in megabytes and the large ones in gigabytes. Every level is a compromise between capacity and speed, which is why there are so many of them.

<figure class="nb-fig">
<div class="nb-widget" data-widget="data-movement" data-config='{"bytes":14000000000,"latency":true}'></div>
<figcaption>Try it: the time to move the same bytes at each level, computed as a fixed latency plus bytes divided by bandwidth, on a log time axis (A100 80GB, approximate figures; the latencies are assumed round numbers). The 14 GB of a 7B model's bf16 weights take 7 ms from HBM and about 0.44 s from host memory over PCIe. Pick the 32 KB tile and every level is dominated by latency instead; untick the latency to see the bandwidth term alone. The register bandwidth counts only the operands of the FP32 units, so it is a lower bound, and faded bars mark payloads larger than the level can hold.</figcaption>
</figure>

## Bandwidth and latency are different limits

Two numbers describe a memory, and they fail in different ways.

- **Latency** is how long one request waits for its first byte. A load from HBM takes several hundred clock cycles.
- **Bandwidth** is how many bytes per second arrive once requests are streaming.

A highway is the usual picture: latency is how long the drive takes, bandwidth is how many cars per hour pass a point. Adding lanes does not shorten the drive, and a short drive does not help if there is one lane.

### Hiding latency needs bytes in flight

GPUs deal with latency by not waiting for it. An SM keeps many warps resident (up to 64 warps, 2048 threads, on an A100) and switches to a warp whose data has arrived while others wait ([[How a GPU Works#Hiding latency|hiding latency]]). How much parallel work is enough?

Go back to the highway. If the drive takes 10 minutes and 30 cars should arrive every minute, then $$10 \times 30 = 300$$ cars must be on the road at any moment. With fewer cars there are gaps, however many lanes the road has. Memory works the same way, with bytes in place of cars. A memory with bandwidth $$\beta$$ and latency $$\lambda$$ is fully used only if

$$
\text{bytes in flight} = \beta \times \lambda .
$$

This is **Little's law** from queueing theory.

Now put in the numbers of an A100. Suppose an HBM load takes 600 cycles at 1.41 GHz, about 425 ns (an assumed round number; the order of magnitude is what matters). Then keeping 2.0 TB/s busy needs

$$
2.0 \times 10^{12}\ \text{B/s} \times 425 \times 10^{-9}\ \text{s} \approx 850\ \text{KB in flight}.
$$

Shared among 108 SMs, this is about 7.9 KB per SM. An SM holds up to 2048 threads, so each of them must have about one 4-byte load under way at any moment.

A kernel with too few threads, or threads that issue one load and then wait for it, cannot reach full bandwidth even though the bandwidth exists. This is one reason small kernels on small tensors run far below every roof.

### What latency hiding cannot fix

Once enough requests are in flight, latency is hidden and bandwidth is the limit. No amount of thread switching helps then: if a kernel needs 14 GB per step and the pipe carries 2.0 TB/s, it takes 7 ms. Latency is a problem of too little parallelism; bandwidth is a problem of too many bytes. The fixes differ: more warps or more independent work for the first, *fewer bytes* for the second. The rest of this note is about fewer bytes.

Both limits are easy to measure on any computer. Figure 2 does it on one core of a server CPU, whose caches (L1, L2, L3) play the part of the GPU's SRAM and L2, and whose DRAM plays the part of HBM.

<figure class="nb-fig">
<img src="/assets/img/notebook/memory-hierarchy-cpu-cliffs.png" alt="Three panels measured on one CPU core, with dashed lines at the L1, L2 and L3 cache sizes. a: time per load of a random pointer chase on a log scale against working-set size from 4 KB to 1 GB, a staircase of plateaus at 1.1 ns, 3.3 ns, 14 ns and 109 ns. b: read bandwidth of a sequential sum against working-set size, 80 GB/s in L1, about 52 to 56 GB/s in L2 and L3, 22 GB/s from DRAM. c: useful bandwidth against the stride between the 8-byte words read from a 256 MB array, falling from 20 GB/s at stride 8 to 3.7 GB/s at 64 bytes, about 2 GB/s beyond and 1.1 GB/s at 4,096 bytes, close to a dashed line for 22 GB/s times the used share of each 64-byte cache line." loading="lazy">
<figcaption>Figure 2. Latency and bandwidth on one CPU core. (a) Latency, when each load must wait for the one before: it steps up at every cache size, from 1.1 ns to 109 ns, a factor of 100. (b) Bandwidth, when the loads can overlap: it falls only from 80 to 22 GB/s. (c) Memory always moves whole 64-byte lines, so reading one 8-byte word per stride wastes the rest: useful bandwidth drops from 20 to 3.7 GB/s at a 64-byte stride. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Figure drawn for this notebook (measured on a server CPU).</span></figcaption>
</figure>

## Reusing data

Compare the two headline numbers of the A100: about $$312 \times 10^{12}$$ FLOP/s and $$2.0 \times 10^{12}$$ B/s of HBM. In the time one byte arrives from HBM, the Tensor Cores could do about 156 FLOPs. A kernel that does less work than that per HBM byte leaves the cores idle. The [[Arithmetic Intensity and the Roofline Model|Roofline Model]] turns this ratio into a rule; here we look at the three techniques that raise it.

### Tiling

In a matrix multiplication every entry of $$A$$ is needed by a whole row of outputs. A kernel that fetches it from HBM separately for each output does 1 multiply-add per number loaded. A **tiled** kernel loads a $$T \times k_t$$ slice of $$A$$ and a $$k_t \times T$$ slice of $$B$$ into shared memory and lets all $$T^2$$ outputs of its tile use them. Each loaded number is then used $$T$$ times:

$$
\frac{\text{FLOPs}}{\text{numbers loaded}} = \frac{2 T^2 k_t}{2 T k_t} = T .
$$

The larger the tile, the more reuse, but a tile must fit in shared memory and its accumulators in registers, so the size of SRAM sets the ceiling on reuse. [[How a GPU Works#How a matmul reuses data|How a GPU Works]] works through $$T = 128$$ in detail. The same pattern, sized to the same SRAM, is the core of [[FlashAttention]], where the "tile" is a block of queries and the data reused is a block of keys and values.

### Fusion

Elementwise operations cannot reuse data: each input element is used once. What they can avoid is *round trips*. Take a bias add, a scale and a GELU applied to an activation tensor of $$M$$ elements in bf16. As three separate kernels, each reads $$2M$$ bytes and writes $$2M$$:

$$
\text{unfused: } 3 \times (2M + 2M) = 12M \text{ bytes}, \qquad \text{fused: } 2M + 2M = 4M \text{ bytes}.
$$

The fused kernel keeps the intermediate values in registers, does the same FLOPs and runs about 3× faster, because the time was all in the bytes. This is what `torch.compile`, XLA and hand-written fused kernels (fused LayerNorm, fused softmax, fused Adam) do. Fusion also saves the per-kernel launch overhead of a few microseconds, which matters for small tensors.

### Recompute instead of store

Sometimes the cheapest way to get a number back is to compute it again. If a value costs a few FLOPs per byte to recompute but would cost a round trip through HBM to store and reload, recomputing wins whenever the kernel is memory-bound. FlashAttention's backward pass recomputes the attention scores instead of saving them, and activation checkpointing ([[FLOPs and Memory of a Transformer#Activation memory|Activation memory]]) recomputes a whole layer's forward pass to save memory capacity.

## Access patterns and coalescing

HBM delivers data in chunks. On NVIDIA GPUs a global-memory access is served in 32-byte *sectors*, and the memory system combines the requests of the 32 threads of a warp into as few sectors as possible. So *which* addresses a warp reads matters, not just how many bytes it uses.

**Coalesced.** Thread $$i$$ reads element $$i$$ of an fp32 array. The 32 threads read 32 consecutive 4-byte words, 128 contiguous bytes: exactly 4 sectors. Every byte fetched is used.

**Strided.** Thread $$i$$ reads element $$32i$$, for example walking down a column of a row-major matrix with 32 columns. Each thread's 4 bytes fall in a different sector, so the warp fetches $$32 \times 32 = 1024$$ bytes to use 128. Effective bandwidth drops 8× even though "the same amount of data" was read.

This is why tensor layout matters in practice. A PyTorch `.transpose()` or `.permute()` only changes strides; the next kernel may then read memory in a strided pattern. Calling `.contiguous()` pays one copy to put the elements back in row-major order so later kernels read them coalesced. Kernels that must read a matrix "the wrong way", such as a transpose, stage tiles through shared memory: read rows coalesced from HBM, then read columns from SRAM, where strided access is cheap (as long as it avoids *bank conflicts*, threads of a warp hitting the same one of shared memory's 32 banks).

## Memory capacity

Bandwidth sets how fast a step runs; capacity sets whether it runs at all. At each level the question is the same: does the working set fit?

- **In SRAM**, per thread block: a matmul tile or a FlashAttention block must fit in about 100–200 KB, which caps the tile size and therefore the reuse.
- **In HBM**, per GPU: training state at 16 bytes per parameter with [[Mixed-Precision Training|mixed-precision]] Adam (112 GB for 7B, more than one 80 GB card), activations, and at inference the weights plus the [[KV Cache]]. When it does not fit, the model is sharded over GPUs ([[Data Parallelism|ZeRO]], [[Tensor and Pipeline Parallelism|Model Parallelism]]) rather than spilled to host memory, because PCIe is so slow.
- **In host memory**: offloading optimizer state or KV cache blocks to the CPU is possible and used in practice, but only when the transfer can overlap with other work, since every byte crosses a 32 GB/s link.

## Back to decoding

The opening example is now a one-line roofline argument. Batch-1 decoding multiplies each weight matrix by a single vector: about 2 FLOPs per 2-byte weight, an intensity near 1 FLOP/byte, two orders of magnitude below the 156 the chip needs. Its speed is therefore

$$
\text{tokens/s} \approx \frac{\text{HBM bandwidth}}{\text{bytes read per token}} = \frac{2.0 \times 10^{12}}{14 \times 10^9} \approx 140 .
$$

Each way to go faster attacks the denominator or adds reuse:

- **Fewer bytes per weight**: [[Quantization]] to int8 or int4 halves or quarters the time per step.
- **More tokens per byte**: batching $$b$$ sequences reuses each weight $$b$$ times per read, so the step takes about as long but yields $$b$$ tokens ([[Inference Serving]]). The [[KV Cache]] read grows with the batch, though, and soon dominates.
- **More tokens per step**: [[Inference Serving|Speculative Decoding]] checks several drafted tokens in one pass over the weights.

The same reasoning, "count the bytes that cross the slowest link", decides almost every systems question in the rest of this part of the book.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A 7B model in bf16 does not fit next to its KV cache, so someone keeps the weights in host memory and streams them over PCIe 4.0 x16 (32 GB/s) for every token. What token rate can that reach?</summary>

Each token needs all 14 GB of weights, and $$14 / 32 \approx 0.44$$ s per token, about 2 tokens per second against 140 from HBM. That is why models that do not fit are sharded over GPUs rather than streamed from host memory, and why offloading is used only when the transfer can overlap with other work.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Kernel A, launched with few threads, reaches 20% of HBM bandwidth. Kernel B reaches 95% but still takes too long. Which one gets faster with more threads or more independent loads?</summary>

Only A. It has too few bytes in flight to cover the latency, so by Little's law more outstanding loads fill the pipe. B is already bandwidth-bound; more parallel work cannot help, and the only fix is to move fewer bytes: fusion, reuse through tiling, or a smaller data type ([Bandwidth and latency are different limits](#bandwidth-and-latency-are-different-limits)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Thread $$i$$ of a warp reads fp32 element $$32i$$ instead of element $$i$$. The warp still uses 128 bytes, so is the speed the same?</summary>

No. Memory is served in 32-byte sectors, and each thread's 4 bytes now land in a different sector, so the warp fetches $$32 \times 32 = 1024$$ bytes to use 128: effective bandwidth drops 8×. Contiguous reads, or a `.contiguous()` copy after a transpose, restore coalesced access ([Access patterns](#access-patterns-and-coalescing)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Batch-1 decoding of a 7B model on an A100 gives about 140 tokens/s. Roughly what total rate do you get when serving 8 users at once, and what eventually limits it?</summary>

Each weight read from HBM is now used for 8 tokens, and the step still takes about 7 ms, so the total is about $$8 \times 140 \approx 1100$$ tokens/s while each user still sees about 140. The KV cache, which every sequence must read at every step, grows with the batch and eventually dominates the bytes per step.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Assume an HBM load on an H100 also takes about 425 ns. How many bytes must be in flight to keep its 3.35 TB/s busy, and how much is that per SM (132 SMs)?</summary>

By Little's law, $$3.35 \times 10^{12} \times 425 \times 10^{-9} \approx 1.4$$ MB, about 10.8 KB per SM, against 7.9 KB on an A100. A faster memory needs more parallel work to reach its bandwidth, so small kernels fall even further below the roof on newer GPUs.

</details>

## Learn more

- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): the "memory bandwidth" section and why operator fusion helps.
- [FlashAttention paper](https://arxiv.org/abs/2205.14135): Figure 1 (left) and Section 2.1 summarize the GPU memory hierarchy and how IO-awareness exploits it.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): the "GPU Memory" section of the programming model, and the "Memory Performance" section on access patterns (coalescing, shared memory bank conflicts).
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): the lectures on GPU architecture, latency hiding and bandwidth-bound programs.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Latency and bandwidth measured on one core of a server CPU (32 KB L1 and 512 KB L2 per core, 32 MB L3 shared by 8 cores).

(a) Latency: each load's address comes from the previous load, in random order, so nothing can overlap. The time per load steps up at every cache size, from 1.1 ns in L1 to 109 ns from DRAM, a factor of 100.

(b) Bandwidth: a sequential sum issues independent loads that the core and its prefetchers keep in flight. It falls only from 80 GB/s in L1 to 22 GB/s from DRAM, a factor of 3.6. By Little's law, 22 GB/s × 109 ns ≈ 2.4 KB, about 38 cache lines, must be in flight to get there.

(c) The CPU version of coalescing (below): memory moves whole 64-byte lines, so reading one 8-byte word per stride wastes the rest of each line. Useful bandwidth drops from 20 GB/s for contiguous words to 3.7 GB/s at a 64-byte stride, close to the dashed line (DRAM rate × share of each line used), and to about 2 GB/s for larger strides (1.1 GB/s at 4,096 bytes).

</div>
