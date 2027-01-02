---
title: How a GPU Works
updated: 2027-01-02
order: 1
tags: [hardware, gpu]
aliases: [GPU, CUDA, Tensor Cores]
---
> **Why it matters.** Deep learning became practical when people moved [[Matrix Multiplication|matrix multiplications]] from CPUs, the general-purpose processors of every computer, to GPUs, chips that run tens of thousands of simple threads at once (a thread is one sequence of instructions, carried out step by step). A GPU contains many small processors, called SMs, that share a large but comparatively slow memory, HBM. That one fact explains three things: why matrix multiplications ("matmuls") run fast; why operations on one element at a time, such as adding two vectors, cost few FLOPs (floating-point operations, single additions or multiplications) and still take a lot of time; and why it pays to join several small GPU programs into one (kernel fusion) or to reorganize attention so that it moves less data ([[FlashAttention]]).

**Builds on:** [[Matrices]] · [[Neural Networks]] · [[Floating-Point Numbers]]<br>**Leads to:** [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]] · [[Comparing GPUs]] · [[Monitoring GPUs]] · [[CUDA, Drivers and Python Environments]]
{: .nb-path}

## A stadium full of calculators
A CPU is like a small group of very skilled workers. Each of its cores (a core is one unit that computes) runs one stream of instructions as fast as possible. Much of the chip is spent on avoiding waits: big caches, which are small fast memories that keep copies of recently used data, and branch predictors, which guess which way an `if` will go. A GPU is a stadium full of people with calculators: each one is slow and simple, but they all do the *same* operation on *different* numbers at the same time.

That fits neural networks perfectly. A layer like $$y = Wx$$ with a $$4096 \times 4096$$ matrix $$W$$ is about 17 million multiply-adds (multiply two numbers, add the result to a sum), and the 4096 outputs can be computed independently of each other; an activation such as [[Activation Functions|ReLU]] is the same tiny function applied to every element. The GPU's job is to keep all those calculators busy. The arithmetic is easy; the hard part is **getting the numbers to them fast enough**.

## Inside the chip
A GPU chip is a grid of small processors, called **streaming multiprocessors (SMs)**. Each SM has its own parts:

- **FP32 cores**, the ordinary units for 32-bit arithmetic;
- **Tensor Cores**, which multiply small matrices in a single instruction ([explained below](#tensor-cores));
- **registers** and **shared memory**, small and very fast places for the numbers in use right now.

All SMs share two more memories. The **L2 cache** is on the chip and keeps copies of data that was used recently ("L2" means level 2; level 1 is the smaller cache inside each SM). The **high-bandwidth memory (HBM)** sits in separate chips next to the GPU chip. It is about 2000 times larger than the L2 cache in the example below, and slower. This is the "GPU memory" in which the model and its data must fit.

The example GPU in this note is the NVIDIA A100 with 80 GB of memory, a data-center GPU (in its SXM version, a module mounted directly on the server's board rather than a plug-in card). Its approximate numbers follow. 1 TFLOP/s means $$10^{12}$$ floating-point operations per second, and 1 TB/s means $$10^{12}$$ bytes per second:

- 108 SMs; each has 64 FP32 cores, 4 Tensor Cores, 256 KB of registers and up to 192 KB of memory used both as level-1 (L1) cache, which the hardware fills by itself, and as shared memory, which the program fills.
- 40 MB L2 cache shared by all SMs; 80 GB of HBM2e (one generation of HBM) that can be read or written at about 2.0 TB/s. This speed is its **bandwidth**.
- Peak speed, if every unit were busy all the time: about 19.5 TFLOP/s in FP32 on the ordinary cores, but about 312 TFLOP/s in [[Floating-Point Numbers|bf16]] (the 2-byte format) on the Tensor Cores, which can only multiply matrices. The [section on Tensor Cores](#tensor-cores) derives both numbers.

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
<figcaption>Figure 1. A GPU is many SMs (blue, 24 of A100's 108 drawn) sharing an L2 cache (orange) and off-chip HBM (green; the full chip design has six HBM stacks, the A100 uses five of them). Each SM has its own cores, Tensor Cores, registers and fast shared memory; everything an SM computes on must first travel in from HBM. The warp schedulers decide which group of threads runs next; the next section explains warps.</figcaption>
</figure>

## Kernels, warps and blocks
A program for the GPU is called a **kernel**: one function that every thread runs on its own piece of data. To add two vectors, for example, each thread runs the same line `c[i] = a[i] + b[i]` with its own value of `i`. Threads are grouped at three levels:

- a **warp** = 32 threads that execute the same instruction at the same moment, each on its own data (NVIDIA calls this SIMT: single instruction, multiple threads);
- a **block** = up to 1024 threads (32 warps) that run on one SM and can exchange data through its shared memory;
- a **grid** = all the blocks of one kernel launch, spread over all SMs.

Because a warp shares one instruction stream, branches can cost extra. If some threads of a warp need the `if` part and the others need the `else` part, the warp runs both parts one after the other, and the threads that do not need the current part wait. This is called warp divergence.

Each thread works out which element is its own from the number of its block and its number inside the block. Here is a kernel that adds two vectors of length `n`, written in CUDA C++, NVIDIA's language for GPU programs:

```cuda
__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;   // global index of this thread
  if (i < n) c[i] = a[i] + b[i];
}
add<<<(n + 255) / 256, 256>>>(a, b, c, n);         // grid of blocks, 256 threads each
```

In the code, `blockIdx.x` is the block's number, `blockDim.x` is the number of threads per block (256 here) and `threadIdx.x` is the thread's number in its block. Thread 3 of block 2 therefore handles element $$2 \times 256 + 3 = 515$$. The last line launches the kernel: between `<<<` and `>>>` stand the number of blocks and the threads per block. The expression `(n + 255) / 256` is $$n / 256$$ rounded up, so no element is left out, and the test `if (i < n)` stops the spare threads of the last block from writing past the end.

GPU calls are **asynchronous**: the CPU only puts the kernel in a queue and continues, so Python moves to its next line before the kernel has finished. To measure how long a kernel takes, call `torch.cuda.synchronize()`, which waits until the GPU is done, before each reading of the clock (or use CUDA events, time stamps that the GPU itself records). Otherwise you measure only the launch.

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
<figcaption>Figure 2. The CUDA thread hierarchy for a vector add of 2²⁰ = 1,048,576 elements: 4096 blocks of 256 threads, one thread per element; each block is 256 / 32 = 8 warps; each warp runs one instruction on 32 elements at once.</figcaption>
</figure>

### Hiding latency
A chip works in steps called clock cycles; the A100 makes about 1.4 billion of them per second (1.4 GHz). A read from HBM takes hundreds of cycles, and this waiting time is called **latency**. Instead of standing still, an SM holds many warps at the same time (up to 64 on an A100, which is 2048 threads) and in each cycle runs warps whose data has already arrived. This works only if there are enough warps to switch to: 108 SMs with 2048 threads each hold about 221,000 threads. That is one reason why GPUs reach their speed on big batches and not on single small inputs.

## The memory hierarchy
A number travels through several levels of memory on its way to an arithmetic unit. Each level closer to the cores is smaller and faster. On an A100 80GB:

| level | where | size | shared by |
|---|---|---|---|
| registers | inside each SM | 256 KB per SM (about 27 MB in total) | one thread |
| shared memory / L1 | inside each SM | up to 192 KB per SM | the threads of one block |
| L2 cache | on the chip | 40 MB | all SMs |
| HBM | off the chip, same package | 80 GB at about 2.0 TB/s | all SMs |

The total of 27 MB for the registers is $$108 \times 256$$ KB. Registers and shared memory are SRAM, a fast kind of memory built into the chip itself: reading them takes a few to a few tens of cycles, and all SMs can read their own at the same time. HBM is large, but a read takes hundreds of cycles, and all 108 SMs share its 2.0 TB/s. That makes it the slowest of the four levels in both respects.

Now compare how fast the chip can compute with how fast HBM can deliver numbers. The Tensor Cores can do about $$312 \times 10^{12}$$ FLOP/s, HBM delivers about $$2.0 \times 10^{12}$$ bytes/s. In the time HBM delivers one byte, the chip could do about $$312 / 2.0 = 156$$ FLOPs. A kernel that does fewer than 156 FLOPs per byte it reads or writes in HBM leaves the Tensor Cores waiting for data. Its speed is set by the memory, and we call it **memory-bound**.

To get more FLOPs out of each byte, a kernel needs **reuse**: load a number from HBM once, then use it many times from registers or shared memory. An elementwise operation (one that handles each element separately, such as an addition of two vectors) cannot do this, because each input is used only once. It stays memory-bound however the kernel is written. A matmul $$C = AB$$ can, because the entry $$A_{ij}$$ is needed for every output in row $$i$$ of $$C$$. Whether it really reuses its data depends on how the kernel is written; [the tiled kernel below](#how-a-matmul-reuses-data) shows how.

### Where does the time go in a vector add?
Take the vector add above with $$n = 10^8$$ elements in [[Floating-Point Numbers|bf16]] (2 bytes each). The kernel reads $$a$$ and $$b$$ and writes $$c$$, so it moves three vectors: $$3 \times 2 \times 10^8 = 6 \times 10^8$$ bytes $$= 0.6$$ GB, and does $$10^8$$ additions.

- Memory time on an A100: $$0.6 \text{ GB} / 2.0 \text{ TB/s} = 0.3$$ ms.
- Arithmetic time at the peak speed of the FP32 cores, which do the additions (Tensor Cores cannot): $$10^8 / 19.5 \times 10^{12} \approx 5\ \mu\text{s}$$.

The arithmetic is **60× faster** than moving the data, so the kernel takes about 0.3 ms in all. It runs at about $$10^8 / 0.3\text{ ms} \approx 0.33$$ TFLOP/s, roughly 0.1% of the 312 TFLOP/s the Tensor Cores can reach. Elementwise operations are limited by memory bandwidth, not by the speed of arithmetic; the [[Arithmetic Intensity and the Roofline Model|Roofline Model]] turns this into a rule.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"add","size":67108864}'></div>
<figcaption>Try it: the horizontal axis is the number of FLOPs a kernel does per byte it moves, the vertical axis is the speed it can reach. On the sloping part of the line memory sets the limit, on the flat part the arithmetic units do. The elementwise add sits far down the slope, at about 0.1% of the Tensor Core peak. Switch the operation to a matmul and raise its size to watch it climb onto the flat part. Switch the GPU to the H100, the generation after the A100: memory-bound kernels become faster only by the ratio of the two bandwidths (about 1.7×), not by the ratio of the peak speeds.</figcaption>
</figure>

Layers that do only a few FLOPs per element ([[Activation Functions]], residual adds, [[Initialization and Normalization|Layer Normalization]], [[Softmax]]) are memory-bound like this vector add. Compilers, the programs that translate your model into kernels, therefore *fuse* chains of them into one kernel. Three separate operations on one vector would read it from HBM and write it back three times. The fused kernel reads each element once, does all three operations on it in the registers, and writes it once, which is a third of the traffic.

Very small kernels meet a third limit besides memory and arithmetic: overhead, the time spent on starting a kernel and not on its work. Each launch costs a few microseconds of work on the CPU, in Python and in the driver (the software that passes commands to the GPU). If the kernel itself needs only one microsecond, the GPU is idle most of the time. Three remedies make the launches matter less: bigger batches give each launch more work, fusion needs fewer launches, and a CUDA graph records a whole sequence of kernels once and then launches it as one unit.

### How a matmul reuses data
Take $$C = AB$$ in bf16, where $$k$$ is the inner dimension: the number of columns of $$A$$, which equals the number of rows of $$B$$.

**Naive kernel.** One thread per output $$C_{ij}$$ reads row $$i$$ of $$A$$ and column $$j$$ of $$B$$ from HBM and does $$k$$ multiply-adds. That is $$2k$$ numbers loaded for $$2k$$ FLOPs (a multiplication and an addition each time): 1 FLOP per number, or 0.5 FLOP per byte, since a bf16 number has 2 bytes. The chip needs 156 FLOPs per byte to stay busy. If no cache helped, this kernel would therefore reach only about $$0.5 / 156 \approx 1/300$$ of the peak speed. It is also wasteful: all outputs in row $$i$$ of $$C$$ need the same row $$i$$ of $$A$$, and each of their threads loads it again.

**Sharing the numbers.** Now let one block compute several outputs together, say a tile of $$2 \times 2$$ outputs (a tile is a small square or rectangular piece of a matrix). For one step along $$k$$ it needs 2 numbers from $$A$$ (one for each row of the tile) and 2 numbers from $$B$$ (one for each column), so it loads 4 numbers. All 4 outputs use them for one multiply-add each, which is 8 FLOPs. That gives 2 FLOPs per number, twice as many as the naive kernel, because every number now serves two outputs. A larger tile shares each number among more outputs.

**Tiled kernel.** In general, each block computes a $$T \times T$$ tile of $$C$$ and keeps it in registers. It walks along $$k$$ in slices of width $$k_t$$, for example 32 columns of $$A$$ and 32 rows of $$B$$ at a time. For each slice:

1. The block's threads load a $$T \times k_t$$ slice of $$A$$ and a $$k_t \times T$$ slice of $$B$$ into shared memory: $$2Tk_t$$ numbers from HBM.
2. Every one of the $$T^2$$ outputs does $$k_t$$ multiply-adds with them: $$2T^2 k_t$$ FLOPs, all from shared memory and registers.

Figure 3 shows the walk along $$k$$ for one tile.

<figure class="nb-fig">
<img src="/assets/img/notebook/gpu-architecture-matmul-tiling.png" alt="Matrices A (M by K), B (K by N) and C (M by N) drawn as grids. One 3 by 3 tile of C is purple. The matching rows of A are split into a light-green and a dark-green 3 by 3 tile along K, and the matching columns of B into a light-blue and a dark-blue tile. Below, the equation: purple tile equals light-green times light-blue plus dark-green times dark-blue." width="400" loading="lazy">
<figcaption>Figure 3. Tiling C = AB. One block owns the purple tile of C. It loads the first slice of A's rows (light green) and B's columns (light blue) into shared memory and accumulates their product, then does the same with the next slice (dark green, dark blue), and so on along K. Every number loaded is used by a whole row or column of the tile, not by one output.
<span class="nb-credit">Source: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Tiling". Apache-2.0.</span></figcaption>
</figure>

The number of FLOPs per number loaded, or per byte, is called the **arithmetic intensity** of the kernel. Here it is

$$
\frac{2T^2 k_t \text{ FLOPs}}{2Tk_t \text{ numbers}} = T \text{ FLOPs per number} = \frac{T}{2} \text{ FLOPs per byte (bf16)} .
$$

Each number loaded is now used $$T$$ times instead of once, and for $$T = 2$$ the formula gives the 2 FLOPs per number of the small example.

How large can the tile be? Take $$T = 128$$ and $$k_t = 32$$:

- The two slices (one of $$A$$, one of $$B$$) at 2 bytes per number take $$2 \cdot 128 \cdot 32 \cdot 2 = 16$$ KB. The SM has up to 192 KB of shared memory, so there is room to load the next slice while the current one is used. This is called double buffering, and it keeps the cores from waiting between slices.
- The $$128 \times 128$$ tile of running sums is kept in fp32, 4 bytes per number, and takes $$128 \cdot 128 \cdot 4 = 64$$ KB. It is spread over the registers of the block's threads, which hold 256 KB per SM.

These two capacities, shared memory and registers, limit how large the tile can be.

With $$T = 128$$ the kernel does $$T / 2 = 64$$ FLOPs for each byte it loads. If every slice came from HBM, that would still be less than the 156 the chip needs. But all blocks that compute tiles in the same rows of $$C$$ need the same slices of $$A$$, and all blocks in the same columns need the same slices of $$B$$. Often another block has loaded a slice shortly before, and it is found in the 40 MB L2 cache, so less has to come from HBM. That is how a large matmul gets above 156 FLOPs per byte of HBM traffic. From there on the arithmetic units set its speed, not the memory; the [[Arithmetic Intensity and the Roofline Model|Roofline Model]] draws this as a slope that ends in a flat roof, with memory as the limit on the slope and arithmetic as the limit on the roof. The same idea, loading a tile into SRAM and doing all the work on it before writing anything back, is the core of [[FlashAttention]].

## Tensor Cores
On the A100, 312 TFLOP/s against 19.5 TFLOP/s: nearly all the advertised speed of a modern GPU comes from **Tensor Cores**, units inside each SM that multiply small matrix tiles in a single instruction. The instruction is a *matrix multiply-accumulate* $$D = AB + C$$: it multiplies the tiles $$A$$ and $$B$$ and adds the product to the running sums $$C$$. The 32 threads of a warp issue it together. In the size $$16 \times 16 \times 16$$, for example, $$A$$ and $$B$$ are $$16 \times 16$$ tiles in fp16, and one instruction does $$16^3 = 4096$$ multiply-adds. The running sums $$C$$ and $$D$$ are usually kept in fp32.

- **Why they are so fast.** On an A100, each SM's 4 Tensor Cores together do 1024 fp16 or bf16 multiply-adds per clock cycle, against 64 on its FP32 cores: 16× more. A multiply-add counts as 2 FLOPs. With 108 SMs and 1.41 billion cycles per second this gives $$108 \times 1024 \times 2 \times 1.41 \times 10^9 \approx 312 \times 10^{12}$$ FLOP/s, and with 64 in place of 1024 it gives 19.5 TFLOP/s.
- **Low precision in, 32 bits out.** Inputs are fp16, [[Floating-Point Numbers|bf16]], TF32 (fp32 numbers of which the Tensor Core uses only the leading 19 bits) or int8, the 8-bit integers; the H100 and later GPUs also take fp8, the 8-bit floats. The products are summed in fp32, or in 32-bit integers for int8 inputs. The reason is that bf16 keeps only 2 to 3 decimal digits, so once a sum of thousands of terms has grown, the next small terms would be rounded away. [[Mixed-Precision Training]] relies on this combination, and [[Quantization]] uses the 8-bit inputs.
- **Shapes matter.** Matrix dimensions that are multiples of 8 or 16 (better 64) split into whole tiles. With any other size the last tile is only partly filled: it is padded, that is, filled up with zeros that cost the same time, or a slower kernel is used. That is why vocabularies are often padded: the 50,257 tokens of GPT-2, for example, become 50,304 = 64 × 786.
- **You rarely program them directly.** PyTorch calls NVIDIA's libraries, cuBLAS for matmuls and cuDNN for convolutions and other layers, and these use the Tensor Cores by themselves when the inputs are 16-bit (which PyTorch's `autocast` arranges). For fp32 matmuls they do so if you allow TF32. Only people who write their own kernels deal with Tensor Cores directly: through the `mma` instructions of CUDA (WMMA is their simpler interface), or through Triton, a language for writing kernels in Python. In both cases the tiles are first loaded into shared memory, as in the tiled kernel above.

Tensor Cores can do nothing but matrix multiplications (a convolution can be rewritten as one). Softmax, normalization, activations and residual adds run on the ordinary cores. For them this is no great loss: as the vector add showed, their limit is the memory, so faster arithmetic would not help.

## What the hardware means for training and serving
When one of the [[Language Models]] writes a text, it produces one token at a time. For every token it must read all its weights from HBM, and also the [[KV Cache]], the stored keys and values of the earlier tokens. With a single text, each weight is used for only one multiply-add, so there is no reuse, and the speed is limited by HBM bandwidth. A model with 14 GB of weights, for example, cannot produce more than about $$2000 / 14 \approx 140$$ tokens per second on an A100, which reads 2000 GB/s.

The 80 GB of one GPU are not enough for a model of, say, 70 billion parameters, which needs 140 GB in bf16. [[Tensor and Pipeline Parallelism]] therefore splits the model over several GPUs, and [[Data Parallelism]] splits the training data over them to go faster. The GPUs exchange their results over NVLink, NVIDIA's direct connection between GPUs.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A ReLU reads and writes a bf16 tensor of $$5 \times 10^8$$ elements on an A100 (2.0 TB/s, 19.5 TFLOP/s on the FP32 cores). Roughly how long do the memory traffic and the arithmetic each take?</summary>

At 2 bytes per element it reads 1 GB and writes 1 GB, so memory takes $$2 \times 10^9 / 2.0 \times 10^{12} = 1$$ ms. The $$5 \times 10^8$$ comparisons take $$5 \times 10^8 / 19.5 \times 10^{12} \approx 26\ \mu\text{s}$$, about 40 times less. The kernel's time is set by memory, as for the vector add.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Both an elementwise add and a matmul read their inputs from the same HBM. Why can a matmul run near the Tensor Core peak while the add never can?</summary>

Reuse. In an add each input is used once, so it gets at most one FLOP per number loaded, which is 0.5 FLOP per byte in bf16, far below the 156 FLOPs per byte an A100 needs. In a matmul each entry of $$A$$ is needed by a whole row of outputs, and a tiled kernel that computes $$T \times T$$ outputs together keeps slices of $$A$$ and $$B$$ in shared memory, so that each number loaded from HBM is used $$T$$ times ([Tiling](#how-a-matmul-reuses-data)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You time a matmul in PyTorch with two calls to `time.time()` around it and get 20 microseconds for a huge matrix. What went wrong?</summary>

GPU calls are asynchronous: Python returns as soon as the kernel is launched, so you measured the launch, not the work. Call `torch.cuda.synchronize()` before reading the clock each time (or use CUDA events).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Doubling the side of the tile of outputs from $$T = 128$$ to $$T = 256$$ would double the reuse. Why does it not fit on an A100 SM?</summary>

The tile of running sums, kept in fp32 at 4 bytes per number, would take $$256 \times 256 \times 4$$ bytes $$= 256$$ KB, the whole 256 KB register file of the SM, leaving nothing for anything else (the $$T = 128$$ tile needs 64 KB). Tile size is capped by registers and shared memory, which is why real kernels also rely on the L2 cache, where blocks find slices that other blocks have just loaded.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In a kernel, even-numbered threads take one branch of an `if` and odd-numbered threads take the other, both of similar length. What happens to its speed?</summary>

Every warp of 32 threads contains threads of both kinds, and a warp runs one instruction stream, so it executes both branches one after the other with half its threads idle each time (warp divergence). That branch region runs about twice as slowly; arranging the work so that whole warps take the same branch avoids it.

</details>

## Learn more
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): compute vs memory bandwidth vs overhead, and operator fusion — the best first read.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): the lectures on GPU architecture and CUDA programming (SIMD/SIMT, warps, latency hiding).
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): the "Programming Model" section (kernels, thread hierarchy, memory hierarchy) and, under "Advanced Kernel Programming", the hardware implementation (SIMT, warps).
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): its GPU chapter, on how SMs, HBM and NVLink set the limits for LLM training and inference.
