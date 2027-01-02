---
title: Memory Hierarchy and Bandwidth
updated: 2027-01-02
order: 2
tags: [hardware, memory]
aliases: [HBM, SRAM, Memory Bandwidth]
---

> **Why it matters.** On a modern GPU, moving a number usually costs far more time than computing with it. (In the vector add of the last note it was 60 times more.) Memory comes in levels. The smallest and fastest are the registers and the shared memory inside each SM, the small processors of which a GPU is made; both are SRAM, fast memory on the chip itself. Then come the chip's L2 cache, the GPU's large main memory (HBM) and, slowest of all, the memory of the CPU. Fast ML code reads the slow levels as rarely as it can. This one idea is behind tiling (computing a matrix product piece by piece), kernel fusion (joining several GPU programs into one) and [[FlashAttention]]. It also explains why the speed at which an LLM writes is set by HBM bandwidth, and why the number of users it can serve is limited by the size of the [[KV Cache]], the stored keys and values of the text so far.

**Builds on:** [[How a GPU Works]] · [[Floating-Point Numbers]]<br>**Leads to:** [[Arithmetic Intensity and the Roofline Model]] · [[Kernels and Compilers]] · [[FlashAttention]] · [[KV Cache]]
{: .nb-path}

## How fast can a 7B model talk?

Start with a question whose answer has almost nothing to do with FLOPs. A language model with 7 billion (7B) parameters is served in [[Floating-Point Numbers|bf16]], 2 bytes per number, on one A100, the data-center GPU with 80 GB of memory from the last note, answering one user at a time. How many tokens per second can it generate at most?

To produce one token, the model runs one forward pass. Every weight matrix multiplies the current token's vector, so every one of the $$7 \times 10^9$$ weights must travel from GPU memory to the compute units once per token. In bf16 that is

$$
7 \times 10^9 \times 2 \text{ bytes} = 14 \text{ GB per token}.
$$

The A100's main memory (HBM) delivers about 2.0 TB/s. So just reading the weights takes

$$
\frac{14 \times 10^9 \text{ B}}{2.0 \times 10^{12} \text{ B/s}} = 7 \text{ ms},
$$

which caps generation at about $$1 / 7\ \text{ms} \approx 140$$ tokens per second. The arithmetic is tiny by comparison: about $$2 \times 7 \times 10^9 = 1.4 \times 10^{10}$$ FLOPs per token, a multiplication and an addition for each weight. The Tensor Cores, the units that multiply matrices at about 312 TFLOP/s in bf16, could finish them in $$1.4 \times 10^{10} / 312 \times 10^{12} \approx 0.045$$ ms. That is less than 1% of the 7 ms; for the rest of the step they wait for bytes.

Faster arithmetic would not change this answer: a GPU twice as fast at FLOPs gives the same 140 tokens/s. More bandwidth helps directly: the H100 (SXM version), the generation after the A100, has about 3.35 TB/s, reads the 14 GB in about 4.2 ms and so reaches roughly 240 tokens/s. Fewer bytes help as well: with the weights stored in 4 bits instead of 16 ([[Quantization|int4]]), the 14 GB become 3.5 GB, and the read takes about 1.75 ms. This note explains what stands behind that calculation: where data lives on a GPU, how fast each place is, and how kernels are written to read slow memory as rarely as possible.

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
<figcaption>Figure 1. The memory hierarchy of an A100 80GB (approximate). Registers and shared memory are on-chip SRAM inside each of the 108 SMs; the 19 TB/s is the combined shared-memory bandwidth of all SMs. Host memory is the memory of the CPU, and PCIe is the connection between CPU and GPU. From shared memory to HBM the bandwidth drops about 10× (19 to 2 TB/s), from HBM to host memory about 60× more (2000 to 32 GB/s).</figcaption>
</figure>

- **Registers.** 256 KB per SM, about 27 MB over 108 SMs. Each thread owns a few dozen to a couple of hundred registers of 32 bits, each holding one number: with all 2048 threads that an SM can hold, 32 registers per thread. Every arithmetic instruction takes its inputs from registers and writes its result into one, and the cores almost never have to wait for them.
- **Shared memory / L1.** Up to 192 KB of SRAM per SM, split into two uses. The L1 cache is filled by the hardware, which keeps copies of recently read data. *Shared memory* is filled by the program itself, and all threads of a block (a group of up to 1024 threads on one SM) can read it. Each SM can deliver 128 bytes per clock cycle from it; over 108 SMs at about 1.41 GHz that is $$128 \times 108 \times 1.41 \times 10^9 \approx 19.5$$ TB/s, the "19 TB/s" quoted in the [[FlashAttention]] paper.
- **L2 cache.** 40 MB on the chip, shared by all SMs. It saves repeated reads from HBM: if two SMs need the same tile (small piece) of a matrix, the second often finds it here.
- **HBM (high-bandwidth memory).** 80 GB at about 2.0 TB/s. It consists of DRAM, the kind of memory also used in ordinary computers, with the memory chips stacked on top of each other and mounted in the same housing (package) as the GPU chip. Everything a model needs is kept here: weights, activations, gradients, the optimizer's running averages and the [[KV Cache]]. "GPU memory" in an out-of-memory error means HBM.
- **Host memory.** The DRAM of the CPU; "host" means the computer in which the GPU sits. The GPU reaches it over PCIe, the standard connection for plug-in cards in a computer. Version 4.0 with 16 parallel lanes ("x16") carries about 32 GB/s in each direction. Host memory can be terabytes large, but this path is about 60× slower than HBM: copying the 14 GB of weights from the host takes $$14 / 32 \approx 0.44$$ s, compared with 7 ms from HBM.

Two more links matter once there are several GPUs. GPUs in one server exchange data over NVLink, a direct connection between them (about 600 GB/s in total per A100). Servers exchange data over a network; InfiniBand, a fast network for data centers, is a common choice and is slower still. These two speeds decide how the work is best divided in [[Data Parallelism]], [[Tensor and Pipeline Parallelism]] and [[Collective Communication]], and [[NVLink, PCIe and Interconnects]] compares them.

**Why not make everything SRAM?** SRAM stores one bit in six transistors, the tiny switches a chip is made of. It sits next to the computing units, so it is fast, but it takes a lot of chip area per byte. DRAM stores one bit as electric charge in a single capacitor with one transistor. It needs much less area per bit, but reading the small charge is slow, and the DRAM sits outside the GPU chip. The area of a chip is limited, so the fast levels hold megabytes and the slow ones gigabytes. No single memory is both large and fast, and that is why there are several levels.

<figure class="nb-fig">
<div class="nb-widget" data-widget="data-movement" data-config='{"bytes":14000000000,"latency":true}'></div>
<figcaption>Try it: the time to move the same bytes at each level. It is computed as a fixed waiting time (the latency, explained in the next section) plus the bytes divided by the bandwidth. The time axis is logarithmic: each step multiplies the time by a fixed factor (A100 80GB, approximate figures; the latencies are assumed round numbers). The 14 GB of a 7B model's bf16 weights take 7 ms from HBM and about 0.44 s from host memory over PCIe. Pick the 32 KB tile, and at every level most of the time is latency instead; untick the latency to see the bandwidth part alone. The register bandwidth counts only the numbers the FP32 cores read and write, so the true value is higher. Faded bars mark an amount of data that is larger than the level can hold.</figcaption>
</figure>

## Bandwidth and latency are different limits

Two numbers describe how fast a memory is, and either of them can be the one that slows a kernel down.

- **Latency** is how long one request waits for its first byte. A load (a read of one value into a register) from HBM takes several hundred clock cycles, the chip's basic time steps; on an A100 one cycle is about 0.7 ns.
- **Bandwidth** is how many bytes per second arrive when many requests are sent without a pause.

A highway is the usual picture: latency is how long the drive takes, bandwidth is how many cars per hour pass a point. Adding lanes does not shorten the drive, and a short drive does not help if there is one lane.

### Hiding latency needs bytes in flight

GPUs deal with latency by not waiting for it. An SM holds many warps (groups of 32 threads) at once, up to 64 warps or 2048 threads on an A100, and switches to a warp whose data has arrived while others wait ([[How a GPU Works#Hiding latency|hiding latency]]). How much parallel work is enough?

Go back to the highway. If the drive takes 10 minutes and 30 cars should arrive every minute, then $$10 \times 30 = 300$$ cars must be on the road at any moment, because all the cars that will arrive in the next 10 minutes have already left. With fewer cars there are gaps, however many lanes the road has. Memory works the same way, with bytes in place of cars. Bytes that have been requested and have not arrived yet are called "in flight". A memory with bandwidth $$\beta$$ (bytes per second) and latency $$\lambda$$ (seconds) is fully used only if

$$
\text{bytes in flight} = \beta \times \lambda .
$$

This is **Little's law** from queueing theory.

Now put in the numbers of an A100. Suppose an HBM load takes 600 cycles at 1.41 GHz, which is $$600 / 1.41 \approx 425$$ ns. (The 600 is an assumed round number; the result is meant to show the rough size only.) Then keeping 2.0 TB/s busy needs

$$
2.0 \times 10^{12}\ \text{B/s} \times 425 \times 10^{-9}\ \text{s} \approx 850\ \text{KB in flight}.
$$

Shared among 108 SMs, this is about 7.9 KB per SM. An SM holds up to 2048 threads, and $$7900 / 2048 \approx 4$$ bytes. So every thread of a completely filled SM must have about one 4-byte load (one fp32 number) in flight at any moment.

A kernel with fewer threads than that, or with long pauses between the loads of a thread, cannot reach the full bandwidth of the memory. This is one reason why kernels on small tensors reach neither the peak bandwidth nor the peak arithmetic speed of the chip.

### What latency hiding cannot fix

Once enough requests are in flight, latency is hidden and bandwidth is the limit. Switching between threads no longer helps then: if a kernel needs 14 GB per step and the memory delivers 2.0 TB/s, it takes 7 ms, however many threads there are. Latency hurts when there is too little parallel work; bandwidth hurts when there are too many bytes. The fixes differ: more warps or more independent work for the first, *fewer bytes* for the second. The rest of this note is about fewer bytes.

Both limits are easy to measure on any computer. Figure 2 does it on one core of a server CPU. A CPU also has levels of memory: three caches, L1 (32 KB, the fastest), L2 (512 KB) and L3 (32 MB), and then the large DRAM. The caches correspond to the GPU's shared memory and L2 cache, and the DRAM corresponds to HBM.

<figure class="nb-fig">
<img src="/assets/img/notebook/memory-hierarchy-cpu-cliffs.png" alt="Three panels measured on one CPU core, with dashed lines at the L1, L2 and L3 cache sizes. a: time per load of a random pointer chase on a log scale against working-set size from 4 KB to 1 GB, a staircase of plateaus at 1.1 ns, 3.3 ns, 14 ns and 109 ns. b: read bandwidth of a sequential sum against working-set size, 80 GB/s in L1, about 52 to 56 GB/s in L2 and L3, 22 GB/s from DRAM. c: useful bandwidth against the stride between the 8-byte words read from a 256 MB array, falling from 20 GB/s at stride 8 to 3.7 GB/s at 64 bytes, about 2 GB/s beyond and 1.1 GB/s at 4,096 bytes, close to a dashed line for 22 GB/s times the used share of each 64-byte cache line." loading="lazy">
<figcaption>Figure 2. Latency and bandwidth on one CPU core. (a) Latency, measured with loads that must each wait for the one before. The horizontal axis is the amount of data the program works on. Each time this amount outgrows a cache, the time per load steps up, from 1.1 ns in L1 to 109 ns in DRAM, a factor of 100. (b) Bandwidth, measured with loads that can overlap: it falls only from 80 to 22 GB/s. (c) Memory always moves whole blocks of 64 bytes, called cache lines. The stride is the distance from one 8-byte number that is read to the next. At a stride of 64 bytes only 8 of the 64 bytes of each line are used, and the useful bandwidth drops from 20 to 3.7 GB/s. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Figure drawn for this notebook (measured on a server CPU).</span></figcaption>
</figure>

## Reusing data

Now to moving fewer bytes. Compare how fast the A100 computes with how fast its memory delivers: about $$312 \times 10^{12}$$ FLOP/s and $$2.0 \times 10^{12}$$ B/s of HBM. In the time one byte arrives from HBM, the Tensor Cores could do about $$312 / 2.0 = 156$$ FLOPs. A kernel that does fewer FLOPs per HBM byte leaves the cores idle part of the time; it is called memory-bound. The [[Arithmetic Intensity and the Roofline Model|Roofline Model]] turns this into a rule. Here we look at three techniques that let a kernel do its work with fewer bytes from HBM.

### Tiling

In a matrix multiplication $$C = AB$$ every entry of $$A$$ is needed by a whole row of outputs. A kernel that fetches the entry from HBM again for each output uses every number it loads for a single multiply-add. Since a multiply-add needs two numbers (one of $$A$$, one of $$B$$) and is 2 FLOPs, that makes 1 FLOP per number loaded. A **tiled** kernel computes a square piece of $$T \times T$$ outputs, a tile, at once. It loads a $$T \times k_t$$ slice of $$A$$ and a $$k_t \times T$$ slice of $$B$$ into shared memory, where $$k_t$$ is the number of columns of $$A$$ handled at a time, and lets all $$T^2$$ outputs of its tile use them. Every output does $$k_t$$ multiply-adds with the $$2Tk_t$$ numbers. Each loaded number is then used $$T$$ times:

$$
\frac{\text{FLOPs}}{\text{numbers loaded}} = \frac{2 T^2 k_t}{2 T k_t} = T .
$$

The larger the tile, the more reuse. But the two slices must fit in shared memory and the running sums of the $$T^2$$ outputs in registers, so the size of these two on-chip memories limits the reuse. [[How a GPU Works#How a matmul reuses data|How a GPU Works]] works through $$T = 128$$ in detail. [[FlashAttention]] works the same way within the same shared memory: there the tile is a block of queries, and the data that is reused is a block of keys and values.

### Fusion

Elementwise operations cannot reuse data: each input element is used once. What they can avoid is writing a result to HBM only to read it back in the next kernel. Take three operations applied one after the other to a tensor of $$M$$ elements in bf16: adding a bias, multiplying by a number, and the activation function GELU. As three separate kernels ("unfused"), each reads $$2M$$ bytes and writes $$2M$$. Joined into one kernel ("fused"), they read and write once:

$$
\text{unfused: } 3 \times (2M + 2M) = 12M \text{ bytes}, \qquad \text{fused: } 2M + 2M = 4M \text{ bytes}.
$$

The fused kernel keeps the intermediate values in registers, does the same FLOPs and runs about 3× faster, because nearly all the time was spent on moving bytes and there are now a third as many. Compilers do this automatically: `torch.compile` for PyTorch and XLA, the compiler behind JAX. Some fused kernels are also written by hand, for example for LayerNorm, softmax and the update step of the Adam optimizer. Fusion also saves launches: each kernel costs a few microseconds to start, which is a large share of the time when the tensors are small.

### Recompute instead of store

Sometimes the cheapest way to get a number back is to compute it again. Storing a value means writing it to HBM and reading it back later, and in that time the cores could do about 156 FLOPs for every byte moved. If the value can be recomputed from data that is already on the chip with only a few FLOPs, recomputing is faster. The backward pass of FlashAttention does this: it computes the attention scores a second time instead of saving the whole table of them. Recomputing can also save space instead of time. Activation checkpointing ([[FLOPs and Memory of a Transformer#Activation memory|Activation memory]]) does not keep the activations of every layer and runs parts of the forward pass again during the backward pass. That costs extra time but lets a larger model or batch fit in memory.

## Access patterns and coalescing

HBM delivers data in chunks. On NVIDIA GPUs, data from HBM arrives in pieces of 32 bytes called *sectors*, even if a thread needs only 4 of them, and the memory system combines the requests of the 32 threads of a warp into as few sectors as possible. So *which* addresses a warp reads matters, not just how many bytes it uses.

**Coalesced.** Thread $$i$$ reads element $$i$$ of an fp32 array. The 32 threads of a warp read 32 numbers of 4 bytes that lie next to each other, 128 bytes in all: exactly 4 sectors. Every byte fetched is used.

**Strided.** Thread $$i$$ reads element $$32i$$, for example to read one column of a matrix with 32 columns that is stored row after row (row-major order). The numbers it needs are now $$32 \times 4 = 128$$ bytes apart. Each thread's 4 bytes fall in a different sector, so the warp fetches $$32 \times 32 = 1024$$ bytes to use 128. The useful bandwidth drops 8×, although the warp asked for the same number of values.

So the order in which a tensor lies in memory affects speed. In PyTorch, `.transpose()` and `.permute()` do not move any data. They only change the strides, the numbers that say how far apart neighbouring elements of each dimension lie in memory, and the next kernel may then read memory in a strided pattern. Calling `.contiguous()` copies the tensor once into row-major order, and all later kernels can read it coalesced.

A kernel that transposes a matrix has to read or write it along the columns in any case. It therefore works tile by tile: it reads the rows of a tile coalesced from HBM into shared memory, then reads the columns from there. Strided access to shared memory costs nothing extra, with one exception. Shared memory is divided into 32 parts (banks) that each serve one number per cycle; if several threads of a warp need the same bank, they must take turns, which is called a *bank conflict*.

## Memory capacity

Bandwidth sets how fast a step runs; capacity sets whether it runs at all. At each level the question is the same: does the data that the computation needs at the same time (its working set) fit?

- **In SRAM**, per thread block: a matmul tile or a FlashAttention block must fit in about 100–200 KB, which limits the tile size and therefore the reuse.
- **In HBM**, per GPU: in training with [[Mixed-Precision Training|mixed precision]] and the Adam optimizer, every parameter takes 16 bytes. These are 2 for the bf16 weight, 2 for its gradient, 4 for the exact fp32 copy of the weight and 8 for Adam's two running averages. A 7B model then needs 112 GB, more than one 80 GB card, and the activations come on top. In inference, HBM must hold the weights and the [[KV Cache]]. What does not fit on one GPU is split (sharded) over several GPUs, as in [[ZeRO and FSDP|ZeRO]] or [[Tensor and Pipeline Parallelism|Model Parallelism]], and usually not kept in host memory, because PCIe is so slow.
- **In host memory**: some data can still be moved there for a while, which is called offloading, for example the optimizer's averages or parts of the KV cache that are not needed right now. It pays off only when the transfer can run at the same time as other work, since every byte crosses a 32 GB/s link.

## Back to decoding

Return to the 7B model of the beginning. Decoding, the generation of text token by token, for a single user (batch size 1) multiplies each weight matrix by a single vector. That is about 2 FLOPs per 2-byte weight, or 1 FLOP per byte, about 156 times less than the chip needs to stay busy. So the memory sets its speed:

$$
\text{tokens/s} \approx \frac{\text{HBM bandwidth}}{\text{bytes read per token}} = \frac{2.0 \times 10^{12}}{14 \times 10^9} \approx 140 .
$$

Each way to go faster either reads fewer bytes or gets more tokens out of the same bytes:

- **Fewer bytes per weight**: [[Quantization]] to int8 (1 byte per weight) or int4 (half a byte) halves or quarters the time per step.
- **More tokens per byte**: generating for $$b$$ users together (a batch) uses each weight $$b$$ times per read, so the step takes about as long but yields $$b$$ tokens ([[Inference Serving]]). This has a limit, because every user has a [[KV Cache]] of their own that is also read in every step. Once the caches of the batch together are larger than the 14 GB of weights, most of the time goes into reading them.
- **More tokens per step**: [[Inference Serving|Speculative Decoding]] lets a small, fast model guess the next few tokens; the large model then checks all of them in one pass over its weights and keeps the correct ones.

The method used here, counting the bytes that must pass through the slowest connection and dividing by its speed, returns in many of the following notes.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A 7B model in bf16 does not fit next to its KV cache, so someone keeps the weights in host memory and streams them over PCIe 4.0 x16 (32 GB/s) for every token. What token rate can that reach?</summary>

Each token needs all 14 GB of weights, and $$14 / 32 \approx 0.44$$ s per token, about 2 tokens per second against 140 from HBM. That is why models that do not fit are sharded over GPUs rather than streamed from host memory, and why offloading is used only when the transfer can overlap with other work.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Kernel A, launched with few threads, reaches 20% of HBM bandwidth. Kernel B reaches 95% but still takes too long. Which one gets faster with more threads or more independent loads?</summary>

Only A. It has too few bytes in flight to cover the latency, so by Little's law more loads under way at the same time raise its bandwidth. B already uses almost all the bandwidth there is; more parallel work cannot help, and the only fix is to move fewer bytes: fusion, reuse through tiling, or a smaller data type ([Bandwidth and latency are different limits](#bandwidth-and-latency-are-different-limits)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Thread $$i$$ of a warp reads fp32 element $$32i$$ instead of element $$i$$. The warp still uses 128 bytes, so is the speed the same?</summary>

No. Memory is served in 32-byte sectors, and each thread's 4 bytes now land in a different sector, so the warp fetches $$32 \times 32 = 1024$$ bytes to use 128: effective bandwidth drops 8×. Contiguous reads, or a `.contiguous()` copy after a transpose, restore coalesced access ([Access patterns](#access-patterns-and-coalescing)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Decoding with a 7B model in bf16 for one user on an A100 gives about 140 tokens/s. Roughly what total rate do you get when serving 8 users at once, and what eventually limits it?</summary>

Each weight read from HBM is now used for 8 tokens, and the step still takes about 7 ms, so the total is about $$8 \times 140 \approx 1100$$ tokens/s while each user still sees about 140. The KV cache, which every sequence must read at every step, grows with the batch and eventually dominates the bytes per step.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Assume an HBM load on an H100 also takes about 425 ns. How many bytes must be in flight to keep its 3.35 TB/s busy, and how much is that per SM (132 SMs)?</summary>

By Little's law, $$3.35 \times 10^{12} \times 425 \times 10^{-9} \approx 1.4$$ MB, about 10.8 KB per SM, against 7.9 KB on an A100. A faster memory needs more parallel work to reach its bandwidth, so kernels on small tensors use an even smaller share of the bandwidth on newer GPUs.

</details>

## Learn more

- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): the "memory bandwidth" section and why operator fusion helps.
- [FlashAttention paper](https://arxiv.org/abs/2205.14135): Figure 1 (left) and Section 2.1 summarize the GPU memory hierarchy and how IO-awareness exploits it.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): the "GPU Memory" section of the programming model, and the "Memory Performance" section on access patterns (coalescing, shared memory bank conflicts).
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): the lectures on GPU architecture, latency hiding and bandwidth-bound programs.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Latency and bandwidth measured on one core of a server CPU (32 KB L1 and 512 KB L2 per core, 32 MB L3 shared by 8 cores).

(a) Latency: each load's address comes from the previous load, in random order, so nothing can overlap. The time per load steps up at every cache size, from 1.1 ns in L1 to 109 ns from DRAM, a factor of 100.

(b) Bandwidth: a sequential sum issues independent loads that the core keeps in flight, with the help of its prefetchers (circuits that guess which data comes next and request it early). It falls only from 80 GB/s in L1 to 22 GB/s from DRAM, a factor of 3.6. By Little's law, 22 GB/s × 109 ns ≈ 2.4 KB, about 38 cache lines of 64 bytes, must be in flight to get there.

(c) The CPU version of [coalescing](#access-patterns-and-coalescing): memory moves whole 64-byte lines, so reading one 8-byte number per stride (the distance between the numbers read) wastes the rest of each line. Useful bandwidth drops from 20 GB/s for contiguous words to 3.7 GB/s at a 64-byte stride, close to the dashed line (DRAM rate × share of each line used), and to about 2 GB/s for larger strides (1.1 GB/s at 4,096 bytes).

</div>
