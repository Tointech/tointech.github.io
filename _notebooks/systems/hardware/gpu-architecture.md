---
title: How a GPU Works
updated: 2027-01-01
order: 1
tags: [hardware, gpu]
aliases: [GPU, CUDA, Tensor Cores]
---
> **Why it matters.** Deep learning became practical when people moved [[Matrix Multiplication|matrix multiplications]] from CPUs to GPUs, which run tens of thousands of simple threads at once. Knowing what is inside a GPU (many small processors, called SMs, that share a large but comparatively slow memory, HBM) explains why matmuls are fast, why elementwise ops are "free" in FLOPs but not in time, and why tricks like kernel fusion and [[FlashAttention]] matter.

**Builds on:** [[Matrices]] · [[Neural Networks]] · [[Floating-Point Numbers]]<br>**Leads to:** [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]] · [[Comparing GPUs]] · [[Monitoring GPUs]] · [[CUDA, Drivers and Python Environments]]
{: .nb-path}

## A stadium full of calculators
A CPU is a handful of very smart workers: each core runs one stream of instructions as fast as possible, with big caches and branch predictors to avoid ever waiting. A GPU is a stadium full of people with calculators: each one is slow and simple, but they all do the *same* operation on *different* numbers at the same time.

That fits neural networks perfectly. A layer like $$y = Wx$$ is millions of independent multiply-adds, and an activation such as [[Activation Functions|ReLU]] is the same tiny function applied to every element. The GPU's job is to keep all those calculators busy. The arithmetic is easy; the hard part is **getting the numbers to them fast enough**.

## Inside the chip
A GPU chip is a grid of small processors, called **streaming multiprocessors (SMs)**. Each SM has its own

- **FP32 cores**, the ordinary units for 32-bit arithmetic;
- **Tensor Cores**, which multiply small matrices in a single instruction ([explained below](#tensor-cores));
- **registers** and **shared memory**, small and very fast places for the numbers in use right now.

All SMs share an **L2 cache** on the chip and the off-chip **high-bandwidth memory (HBM)**, which is much larger and slower. The model and its data live in HBM.

Approximate numbers for an NVIDIA A100 80GB (SXM), where 1 TFLOP/s means $$10^{12}$$ floating-point operations per second:

- 108 SMs; each has 64 FP32 cores, 4 Tensor Cores (below), a 256 KB register file and up to 192 KB of combined L1 cache / shared memory.
- 40 MB L2 cache shared by all SMs; 80 GB of HBM2e at about 2.0 TB/s.
- Peak about 19.5 TFLOP/s in FP32 on the ordinary cores, but about 312 TFLOP/s in [[Floating-Point Numbers|bf16]] on the Tensor Cores (dense matmul).

<figure class="nb-fig">
<svg viewBox="0 0 640 300" width="640" role="img" aria-label="Block diagram of a GPU: SMs around an L2 cache, HBM stacks on the package, and the inside of one SM">
<rect class="ax" x="10" y="20" width="390" height="250" rx="6"/>
<text class="ts" x="16" y="14">GPU package (A100, simplified)</text>
<rect class="f3" fill-opacity="0.3" x="20" y="45" width="40" height="55"/>
<text class="ts tc" x="40" y="76">HBM</text>
<rect class="f3" fill-opacity="0.3" x="20" y="115" width="40" height="55"/>
<text class="ts tc" x="40" y="146">HBM</text>
<rect class="f3" fill-opacity="0.3" x="20" y="185" width="40" height="55"/>
<text class="ts tc" x="40" y="216">HBM</text>
<rect class="f3" fill-opacity="0.3" x="350" y="45" width="40" height="55"/>
<text class="ts tc" x="370" y="76">HBM</text>
<rect class="f3" fill-opacity="0.3" x="350" y="115" width="40" height="55"/>
<text class="ts tc" x="370" y="146">HBM</text>
<rect class="f3" fill-opacity="0.3" x="350" y="185" width="40" height="55"/>
<text class="ts tc" x="370" y="216">HBM</text>
<rect class="ax thick" x="70" y="30" width="270" height="230"/>
<rect class="f1" fill-opacity="0.3" x="82" y="42" width="36" height="26"/>
<text class="ts tc" x="100.0" y="59">SM</text>
<rect class="f1" fill-opacity="0.3" x="126" y="42" width="36" height="26"/>
<text class="ts tc" x="144.0" y="59">SM</text>
<rect class="f1" fill-opacity="0.3" x="170" y="42" width="36" height="26"/>
<text class="ts tc" x="188.0" y="59">SM</text>
<rect class="f1" fill-opacity="0.3" x="214" y="42" width="36" height="26"/>
<text class="ts tc" x="232.0" y="59">SM</text>
<rect class="f1" fill-opacity="0.3" x="258" y="42" width="36" height="26"/>
<text class="ts tc" x="276.0" y="59">SM</text>
<rect class="f1" fill-opacity="0.3" x="302" y="42" width="36" height="26"/>
<text class="ts tc" x="320.0" y="59">SM</text>
<rect class="f1" fill-opacity="0.3" x="82" y="74" width="36" height="26"/>
<text class="ts tc" x="100.0" y="91">SM</text>
<rect class="f1" fill-opacity="0.3" x="126" y="74" width="36" height="26"/>
<text class="ts tc" x="144.0" y="91">SM</text>
<rect class="f1" fill-opacity="0.3" x="170" y="74" width="36" height="26"/>
<text class="ts tc" x="188.0" y="91">SM</text>
<rect class="f1" fill-opacity="0.3" x="214" y="74" width="36" height="26"/>
<text class="ts tc" x="232.0" y="91">SM</text>
<rect class="f1" fill-opacity="0.3" x="258" y="74" width="36" height="26"/>
<text class="ts tc" x="276.0" y="91">SM</text>
<rect class="f1" fill-opacity="0.3" x="302" y="74" width="36" height="26"/>
<text class="ts tc" x="320.0" y="91">SM</text>
<rect class="f1" fill-opacity="0.3" x="82" y="186" width="36" height="26"/>
<text class="ts tc" x="100.0" y="203">SM</text>
<rect class="f1" fill-opacity="0.3" x="126" y="186" width="36" height="26"/>
<text class="ts tc" x="144.0" y="203">SM</text>
<rect class="f1" fill-opacity="0.3" x="170" y="186" width="36" height="26"/>
<text class="ts tc" x="188.0" y="203">SM</text>
<rect class="f1" fill-opacity="0.3" x="214" y="186" width="36" height="26"/>
<text class="ts tc" x="232.0" y="203">SM</text>
<rect class="f1" fill-opacity="0.3" x="258" y="186" width="36" height="26"/>
<text class="ts tc" x="276.0" y="203">SM</text>
<rect class="f1" fill-opacity="0.3" x="302" y="186" width="36" height="26"/>
<text class="ts tc" x="320.0" y="203">SM</text>
<rect class="f1" fill-opacity="0.3" x="82" y="218" width="36" height="26"/>
<text class="ts tc" x="100.0" y="235">SM</text>
<rect class="f1" fill-opacity="0.3" x="126" y="218" width="36" height="26"/>
<text class="ts tc" x="144.0" y="235">SM</text>
<rect class="f1" fill-opacity="0.3" x="170" y="218" width="36" height="26"/>
<text class="ts tc" x="188.0" y="235">SM</text>
<rect class="f1" fill-opacity="0.3" x="214" y="218" width="36" height="26"/>
<text class="ts tc" x="232.0" y="235">SM</text>
<rect class="f1" fill-opacity="0.3" x="258" y="218" width="36" height="26"/>
<text class="ts tc" x="276.0" y="235">SM</text>
<rect class="f1" fill-opacity="0.3" x="302" y="218" width="36" height="26"/>
<text class="ts tc" x="320.0" y="235">SM</text>
<rect class="f2" fill-opacity="0.3" x="82" y="112" width="246" height="66"/>
<text class="t tc" x="205" y="142">L2 cache</text>
<text class="ts tc" x="205" y="160">40 MB, shared by all SMs</text>
<path class="cm dash" d="M338,42 L440,20 M338,68 L440,270"/>
<rect class="ax thick" x="440" y="20" width="190" height="250"/>
<text class="tb" x="450" y="40">one SM</text>
<rect class="fm" x="450" y="54" width="170" height="32"/>
<text class="t tc" x="535.0" y="75">4 warp schedulers</text>
<rect class="f1" fill-opacity="0.3" x="450" y="96" width="170" height="32"/>
<text class="t tc" x="535.0" y="117">64 FP32 cores</text>
<rect class="f2" fill-opacity="0.3" x="450" y="138" width="170" height="32"/>
<text class="t tc" x="535.0" y="159">4 Tensor Cores</text>
<rect class="fm" x="450" y="180" width="170" height="32"/>
<text class="t tc" x="535.0" y="201">registers 256 KB</text>
<rect class="f3" fill-opacity="0.3" x="450" y="222" width="170" height="32"/>
<text class="t tc" x="535.0" y="243">L1 / shared 192 KB</text>
<text class="ts" x="16" y="290">HBM ↔ L2 ↔ SMs: ~2 TB/s total from 80 GB of HBM2e</text>
</svg>
<figcaption>Figure 1. A GPU is many SMs (blue, 24 of A100's 108 drawn) sharing an L2 cache (orange) and off-chip HBM (green; the full chip design has six HBM stacks, the A100 uses five of them). Each SM has its own cores, Tensor Cores, registers and fast shared memory; everything an SM computes on must first travel in from HBM.</figcaption>
</figure>

## Kernels, warps and blocks
You write a **kernel**: a function that every thread runs on its own piece of data. Threads are organized in a hierarchy:

- a **warp** = 32 threads that execute the same instruction in lockstep (SIMT: single instruction, multiple threads);
- a **block** = up to 1024 threads that run on one SM and can share its shared memory;
- a **grid** = all the blocks of one kernel launch, spread over all SMs.

Because a warp shares one instruction stream, branches cost extra: if threads in one warp take different `if` branches, the warp runs both branches one after the other (warp divergence).

Each thread finds its element from its block and thread index. A vector-add kernel in CUDA C++:

```cuda
__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;   // global index of this thread
  if (i < n) c[i] = a[i] + b[i];
}
add<<<(n + 255) / 256, 256>>>(a, b, c, n);         // grid of blocks, 256 threads each
```

GPU calls are asynchronous: Python returns before the kernel finishes, so time code with `torch.cuda.synchronize()` (or CUDA events), or you measure only the launch.

<figure class="nb-fig">
<svg viewBox="0 0 610 158" width="610" role="img" aria-label="CUDA thread hierarchy: grid of blocks, block of warps, warp of 32 threads">
<text class="tb" x="20" y="20">grid (one kernel launch)</text>
<rect class="f1" fill-opacity="0.3" x="20" y="32" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="60" y="32" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="100" y="32" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="140" y="32" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="20" y="66" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="60" y="66" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="100" y="66" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="140" y="66" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="20" y="100" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="60" y="100" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="100" y="100" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="140" y="100" width="34" height="28"/>
<text class="ts" x="20" y="148">4096 blocks, spread over 108 SMs</text>
<line class="c1" x1="184" y1="80" x2="216" y2="80"/>
<polygon class="f1" points="224,80 215,75 215,85"/>
<text class="tb" x="232" y="20">one block = 256 threads</text>
<rect class="f2" fill-opacity="0.3" x="232" y="32.0" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="44.5" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="57.0" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="69.5" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="82.0" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="94.5" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="107.0" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="119.5" width="150" height="10"/>
<text class="ts" x="232" y="148">= 8 warps, run on one SM</text>
<line class="c1" x1="392" y1="80" x2="424" y2="80"/>
<polygon class="f1" points="432,80 423,75 423,85"/>
<text class="tb" x="440" y="20">one warp = 32 threads</text>
<line class="c3" x1="442" y1="40" x2="442" y2="120"/>
<line class="c3" x1="447" y1="40" x2="447" y2="120"/>
<line class="c3" x1="452" y1="40" x2="452" y2="120"/>
<line class="c3" x1="457" y1="40" x2="457" y2="120"/>
<line class="c3" x1="462" y1="40" x2="462" y2="120"/>
<line class="c3" x1="467" y1="40" x2="467" y2="120"/>
<line class="c3" x1="472" y1="40" x2="472" y2="120"/>
<line class="c3" x1="477" y1="40" x2="477" y2="120"/>
<line class="c3" x1="482" y1="40" x2="482" y2="120"/>
<line class="c3" x1="487" y1="40" x2="487" y2="120"/>
<line class="c3" x1="492" y1="40" x2="492" y2="120"/>
<line class="c3" x1="497" y1="40" x2="497" y2="120"/>
<line class="c3" x1="502" y1="40" x2="502" y2="120"/>
<line class="c3" x1="507" y1="40" x2="507" y2="120"/>
<line class="c3" x1="512" y1="40" x2="512" y2="120"/>
<line class="c3" x1="517" y1="40" x2="517" y2="120"/>
<line class="c3" x1="522" y1="40" x2="522" y2="120"/>
<line class="c3" x1="527" y1="40" x2="527" y2="120"/>
<line class="c3" x1="532" y1="40" x2="532" y2="120"/>
<line class="c3" x1="537" y1="40" x2="537" y2="120"/>
<line class="c3" x1="542" y1="40" x2="542" y2="120"/>
<line class="c3" x1="547" y1="40" x2="547" y2="120"/>
<line class="c3" x1="552" y1="40" x2="552" y2="120"/>
<line class="c3" x1="557" y1="40" x2="557" y2="120"/>
<line class="c3" x1="562" y1="40" x2="562" y2="120"/>
<line class="c3" x1="567" y1="40" x2="567" y2="120"/>
<line class="c3" x1="572" y1="40" x2="572" y2="120"/>
<line class="c3" x1="577" y1="40" x2="577" y2="120"/>
<line class="c3" x1="582" y1="40" x2="582" y2="120"/>
<line class="c3" x1="587" y1="40" x2="587" y2="120"/>
<line class="c3" x1="592" y1="40" x2="592" y2="120"/>
<line class="c3" x1="597" y1="40" x2="597" y2="120"/>
<text class="ts" x="440" y="136">same instruction,</text>
<text class="ts" x="440" y="148">32 different elements</text>
</svg>
<figcaption>Figure 2. The CUDA thread hierarchy for a vector add of 2²⁰ elements: 4096 blocks of 256 threads; each block is 8 warps; each warp runs one instruction on 32 elements at once.</figcaption>
</figure>

### Hiding latency
A read from HBM takes hundreds of clock cycles. Instead of waiting, an SM keeps many warps resident (up to 2048 threads per SM on an A100) and switches to a warp whose data has arrived. This works only if there is plenty of parallel work, which is one reason GPUs like big batches.

## The memory hierarchy
A number travels through several levels of memory on its way to an arithmetic unit. Each level closer to the cores is smaller and faster. On an A100 80GB:

| level | where | size | shared by |
|---|---|---|---|
| registers | inside each SM | 256 KB per SM (about 27 MB in total) | one thread |
| shared memory / L1 | inside each SM | up to 192 KB per SM | the threads of one block |
| L2 cache | on the chip | 40 MB | all SMs |
| HBM | off the chip, same package | 80 GB at about 2.0 TB/s | all SMs |

Registers and shared memory are on-chip SRAM: a few to a few tens of cycles away, with far more total bandwidth than HBM. HBM is large but hundreds of cycles away, and its bandwidth is the narrowest pipe in the system.

Put the two headline numbers side by side. The Tensor Cores can do about $$312 \times 10^{12}$$ FLOP/s, HBM delivers about $$2.0 \times 10^{12}$$ bytes/s. In the time HBM delivers one byte, the chip could do about 156 FLOPs. A kernel that does less work than that per byte it reads from HBM leaves the cores waiting: it is **memory-bound**.

So the whole game is **reuse**: load a number from HBM once, then use it many times from registers or shared memory. An elementwise op cannot do this, since each input is used once; it is memory-bound whatever you do. A matmul can, because each entry of $$A$$ is needed by a whole row of outputs. Whether it actually reuses its data depends on how the kernel is written (tiling, below).

### Where does the time go in a vector add?
Take the vector add above with $$n = 10^8$$ elements in [[Floating-Point Numbers|bf16]] (2 bytes each). The kernel reads $$a$$ and $$b$$ and writes $$c$$: $$3 \times 2 \times 10^8 = 6 \times 10^8$$ bytes $$= 0.6$$ GB, and does $$10^8$$ additions.

- Memory time on an A100: $$0.6 \text{ GB} / 2.0 \text{ TB/s} = 0.3$$ ms.
- Math time even on the FP32 cores: $$10^8 / 19.5 \times 10^{12} \approx 5\ \mu\text{s}$$.

The arithmetic is **60× faster** than moving the data, so the kernel runs at about $$10^8 / 0.3\text{ ms} \approx 0.33$$ TFLOP/s, roughly 0.1% of the Tensor Core peak. Elementwise ops are limited by memory bandwidth, not by FLOPs; the [[Arithmetic Intensity and the Roofline Model|Roofline Model]] turns this into a rule.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"add","size":67108864}'></div>
<figcaption>Try it: the elementwise add sits far down the bandwidth slope at about 0.1% of the Tensor Core peak. Switch the operation to a matmul and raise its size to watch it climb onto the flat compute roof; switch the GPU to see that an H100 speeds up memory-bound kernels only by its bandwidth ratio (about 1.7×), not by its FLOP ratio.</figcaption>
</figure>

Elementwise layers ([[Activation Functions]], residual adds, [[Initialization and Normalization|Layer Normalization]], [[Softmax]]) are all bandwidth-bound like this vector add, so compilers *fuse* chains of them into one kernel that reads the data from HBM once.

Very small kernels hit a third limit besides memory and math: overhead. Each launch costs a few microseconds of CPU/driver time; many small ops on small tensors leave the GPU idle. Bigger batches, fusion and CUDA graphs help.

### How a matmul reuses data
Take $$C = AB$$ in bf16 with an inner dimension $$k$$.

**Naive kernel.** One thread per output $$C_{ij}$$ reads row $$i$$ of $$A$$ and column $$j$$ of $$B$$ from HBM and does $$k$$ multiply-adds. That is $$2k$$ numbers loaded for $$2k$$ FLOPs: 1 FLOP per number, or 0.5 FLOP per byte. If nothing were caught by a cache, it would run about 300 times below the 156 FLOPs/byte the chip needs, even though the same entries of $$A$$ and $$B$$ are being loaded over and over by neighbouring threads.

**Sharing the numbers.** Now let one block compute several outputs together, say a tile of $$2 \times 2$$ outputs. For one step along $$k$$ it needs 2 numbers from $$A$$ (one for each row of the tile) and 2 numbers from $$B$$ (one for each column), so it loads 4 numbers. All 4 outputs use them for one multiply-add each, which is 8 FLOPs. That gives 2 FLOPs per number, twice as many as the naive kernel, because every number now serves two outputs. A larger tile shares each number among more outputs.

**Tiled kernel.** In general, each block computes a $$T \times T$$ tile of $$C$$ and keeps it in registers. It walks along $$k$$ in slices of width $$k_t$$. For each slice:

1. The block's threads load a $$T \times k_t$$ slice of $$A$$ and a $$k_t \times T$$ slice of $$B$$ into shared memory: $$2Tk_t$$ numbers from HBM.
2. Every one of the $$T^2$$ outputs does $$k_t$$ multiply-adds with them: $$2T^2 k_t$$ FLOPs, all from shared memory and registers.

Figure 3 shows the walk along $$k$$ for one tile.

<figure class="nb-fig">
<img src="/assets/img/notebook/gpu-architecture-matmul-tiling.png" alt="Matrices A (M by K), B (K by N) and C (M by N) drawn as grids. One 3 by 3 tile of C is purple. The matching rows of A are split into a light-green and a dark-green 3 by 3 tile along K, and the matching columns of B into a light-blue and a dark-blue tile. Below, the equation: purple tile equals light-green times light-blue plus dark-green times dark-blue." width="400" loading="lazy">
<figcaption>Figure 3. Tiling C = AB. One block owns the purple tile of C. It loads the first slice of A's rows (light green) and B's columns (light blue) into shared memory and accumulates their product, then does the same with the next slice (dark green, dark blue), and so on along K. Every number loaded is used by a whole row or column of the tile, not by one output.
<span class="nb-credit">Source: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Tiling". Apache-2.0.</span></figcaption>
</figure>

The intensity is

$$
\frac{2T^2 k_t \text{ FLOPs}}{2Tk_t \text{ numbers}} = T \text{ FLOPs per number} = \frac{T}{2} \text{ FLOPs per byte (bf16)} .
$$

Each number loaded is now used $$T$$ times instead of once.

How large can the tile be? Take $$T = 128$$ and $$k_t = 32$$:

- The two slices take $$2 \cdot 128 \cdot 32 \cdot 2 = 16$$ KB of shared memory, so there is room to load the next slice while the current one is used (double buffering).
- The $$128 \times 128$$ tile of running sums is kept in fp32 and takes 64 KB, spread over the registers of the block's threads.

The tile size is limited by exactly these two capacities.

With $$T = 128$$ the kernel does 64 FLOPs for each byte it loads. If every slice came from HBM, that would still be less than the 156 the chip needs. In practice neighbouring blocks need the same slices of $$A$$ and $$B$$ and often find them in the 40 MB L2 cache, so real HBM traffic is lower still. That is how a large matmul climbs past the ridge and onto the compute roof of the [[Arithmetic Intensity and the Roofline Model|Roofline Model]]. The same move, loading a tile into SRAM and doing all the work on it before writing anything back, is the core of [[FlashAttention]].

## Tensor Cores
Nearly all the advertised FLOPs of a modern GPU come from **Tensor Cores**: units inside each SM that multiply small matrix tiles in a single instruction. A warp issues one *matrix multiply-accumulate* $$D = AB + C$$ on a tile (for example $$16 \times 16 \times 16$$ with $$A, B$$ in fp16), while the accumulator $$C, D$$ is usually kept in fp32.

- **Why they are so fast.** On an A100, each SM's 4 Tensor Cores together do 1024 dense fp16/bf16 multiply-adds per clock, against 64 on its FP32 cores: 16× more. Over 108 SMs at about 1.4 GHz that is roughly 312 TFLOP/s versus 19.5 TFLOP/s (approximate peaks).
- **Low precision in, 32 bits out.** Inputs are fp16, [[Floating-Point Numbers|bf16]], TF32 or int8 (fp8 too on H100-class GPUs); the products are summed in fp32 (int32 for int8 inputs), because adding thousands of terms in bf16 would lose most digits. This is the hardware half of [[Mixed-Precision Training]]; int8/fp8 paths serve [[Quantization]].
- **Shapes matter.** Dimensions that are multiples of 8 or 16 (better 64) map onto whole tiles; anything else is padded or falls back to slower paths. That is why vocabularies get padded, e.g. GPT-2's 50,257 tokens to 50,304 = 64 × 786.
- **You rarely program them directly.** cuBLAS/cuDNN matmuls and convolutions use them when inputs are 16-bit (PyTorch `autocast`), or TF32 for fp32 matmuls when enabled; custom kernels reach them through warp-level `mma` / WMMA instructions or Triton tiles staged through shared memory.

Only matrix multiplications fit this mould. Softmax, normalization, activations and residual adds run on the ordinary cores, and as the example above shows, their real limit is memory anyway.

## What the hardware means for training and serving
Token-by-token decoding in [[Language Models]] reads all weights and the [[KV Cache]] from HBM for every step, so it is limited by HBM bandwidth.

One GPU's 80 GB is not enough for big models: [[Data Parallelism]] and [[Tensor and Pipeline Parallelism]] split work across GPUs linked by NVLink.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A ReLU reads and writes a bf16 tensor of $$5 \times 10^8$$ elements on an A100 (2.0 TB/s, 19.5 TFLOP/s on the FP32 cores). Roughly how long do the memory traffic and the arithmetic each take?</summary>

It reads 1 GB and writes 1 GB, so memory takes $$2 \times 10^9 / 2.0 \times 10^{12} = 1$$ ms. The $$5 \times 10^8$$ comparisons take $$5 \times 10^8 / 19.5 \times 10^{12} \approx 26\ \mu\text{s}$$, about 40 times less. The kernel's time is set by memory, as for the vector add.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Both an elementwise add and a matmul read their inputs from the same HBM. Why can a matmul run near the Tensor Core peak while the add never can?</summary>

Reuse. In an add each input is used once, so it gets at most one FLOP per number loaded, far below the 156 FLOPs per byte an A100 needs. In a matmul each entry of $$A$$ is needed by a whole row of outputs, and a tiled kernel keeps slices in shared memory and registers so that each number loaded from HBM is used $$T$$ times ([Tiling](#how-a-matmul-reuses-data)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You time a matmul in PyTorch with two calls to `time.time()` around it and get 20 microseconds for a huge matrix. What went wrong?</summary>

GPU calls are asynchronous: Python returns as soon as the kernel is launched, so you measured the launch, not the work. Call `torch.cuda.synchronize()` before reading the clock each time (or use CUDA events).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Doubling the tile from $$T = 128$$ to $$T = 256$$ would double the reuse. Why does it not fit on an A100 SM?</summary>

The fp32 accumulator tile would be $$256 \times 256 \times 4$$ bytes $$= 256$$ KB, the whole 256 KB register file of the SM, leaving nothing for anything else (the $$T = 128$$ tile needs 64 KB). Tile size is capped by registers and shared memory, which is why real kernels also lean on the L2 cache for further reuse.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In a kernel, even-numbered threads take one branch of an `if` and odd-numbered threads take the other, both of similar length. What happens to its speed?</summary>

Every warp of 32 threads contains both kinds, and a warp runs one instruction stream, so it executes both branches one after the other with half its threads idle each time (warp divergence). That branch region runs about twice as slowly; arranging the work so that whole warps take the same branch avoids it.

</details>

## Learn more
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): compute vs memory bandwidth vs overhead, and operator fusion — the best first read.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): the lectures on GPU architecture and CUDA programming (SIMD/SIMT, warps, latency hiding).
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): the "Programming Model" section (kernels, thread hierarchy, memory hierarchy) and, under "Advanced Kernel Programming", the hardware implementation (SIMT, warps).
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): its GPU chapter, on how SMs, HBM and NVLink set the limits for LLM training and inference.
