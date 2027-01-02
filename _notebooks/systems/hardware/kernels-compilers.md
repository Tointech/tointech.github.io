---
title: Kernels and Compilers
updated: 2027-01-02
order: 4
tags: [hardware, compilers]
aliases: [Triton, torch.compile, Kernel Fusion, CUDA Kernels]
---
> **Why it matters.** A line of PyTorch such as `y = torch.softmax(x, -1)` becomes one or more *kernels*, programs that run on the GPU. How the work is divided into kernels can decide whether a model runs at 5% or at 60% of the GPU's peak speed. With very many small kernels, the GPU waits for the CPU, which has to start each of them. With many separate kernels that do little arithmetic on each number, it waits for its memory. This note explains the remedies. Fusion joins several kernels into one. Triton is a language for writing kernels in Python, without CUDA, NVIDIA's own C++ language for the GPU. `torch.compile` is PyTorch's compiler, which writes and joins kernels automatically.

**Builds on:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]]<br>**Leads to:** [[Activation Checkpointing]] · [[FlashAttention]] · [[Inference Serving]]
{: .nb-path}

## From a line of Python to kernels on the GPU
Run `y = torch.nn.functional.gelu(x @ W + b)` in ordinary PyTorch. It multiplies a tensor `x` by a weight matrix `W`, adds a bias `b` and applies the activation function GELU, as one layer of an MLP does. Ordinary PyTorch is called *eager*, because it runs every operation immediately, without looking at what comes next. Three things happen, one after the other, each time the line executes:

1. The Python interpreter calls `matmul`. The dispatcher, the part of PyTorch that picks the right kernel, checks the number formats, the shapes and where the tensors are stored, and reserves memory for the output. Then it asks the CUDA driver, the software that passes commands to the GPU, to **launch** (start) a matmul kernel from cuBLAS, NVIDIA's library of ready-made matrix kernels. The launch only goes into a queue, and Python continues at once; the GPU runs the kernel later.
2. The same for `+ b`: another dispatch, another launch, an elementwise kernel (one that treats each number separately) that reads the matmul output from HBM, the GPU's main memory, and writes a new tensor there.
3. The same for `gelu`: a third kernel that reads that tensor and writes `y`.

A **kernel**, as in [[How a GPU Works#Kernels, warps and blocks|How a GPU Works]], is one function that many threads run on the GPU, each on its own data. Eager PyTorch turns (roughly) every operation into one kernel. That is simple and flexible, because the program can use any Python code between the operations, such as loops and `if` statements. But it has two costs. Each launch takes the CPU a fixed time, however small the kernel is. And between two kernels the data make a detour through HBM: the first kernel writes its result to memory, and the next one reads it back.

### Three ways to be slow
Horace He's "Making Deep Learning Go Brrrr" names three things that can set the time of a step (one pass of training, or one generated token). The [[Arithmetic Intensity and the Roofline Model|Roofline Model]] gives the formula for the first two. A kernel that does $$F$$ FLOPs and moves $$B$$ bytes, on a GPU that can do at most $$\pi$$ FLOPs and move at most $$\beta$$ bytes per second, takes about

$$
T_{\text{kernel}} \approx \max\!\left(\frac{F}{\pi}, \frac{B}{\beta}\right) ,
$$

because the GPU calculates and moves data at the same time, so the slower of the two counts. In addition, the GPU can start a kernel only after the CPU has launched it. So a step can be:

- **compute-bound**: $$F/\pi$$ is the larger term. This is the case for large matmuls. Kernels that get closer to the peak, or a number format with fewer bits, make them faster.
- **memory-bound**: $$B/\beta$$ is the larger term. This is the case for elementwise operations, normalizations and reductions (operations that turn many numbers into one, such as a sum or a maximum). Here **fusion** helps, because it moves fewer bytes.
- **overhead-bound**: the CPU launches kernels more slowly than the GPU finishes them. This happens with small tensors, with many tiny operations, and when an LLM generates text for a single user. The remedies are fewer launches, **CUDA graphs** (many launches recorded as one, explained [below](#cuda-graphs)), or bigger batches, which make each kernel longer.

This note is mostly about the second and third case, because that is where compilers help.

### When does overhead matter?
Suppose eager PyTorch needs about 10 µs of CPU time for each operation (Python, dispatcher and driver together). The real number depends on the computer and the operation; PyTorch's profiler, a tool that records when each kernel is launched and run, shows it. Take a GELU on a tensor of $$2^{20}$$ (about a million) elements in bf16, 2 bytes each. It reads $$2 \times 2^{20}$$ bytes and writes as many. The A100 80GB, the example GPU of these notes, has about 2.0 TB/s of HBM bandwidth, so

$$
T_{\text{GELU}} \approx \frac{4 \times 2^{20} \text{ bytes}}{2.0 \times 10^{12} \text{ bytes/s}} \approx 2.1\ \mu\text{s} .
$$

The GPU needs 2.1 µs for the kernel, and the CPU needs 10 µs to launch the next one. If such kernels follow each other, the GPU works 2.1 µs out of every 10 and is idle about 80% of the time. So when most kernels take less time on the GPU than a launch takes on the CPU, the step is overhead-bound, and a faster kernel does not help. This is why small models, small batches and the generation of text token by token are often limited by Python and not by the GPU.

## Kernel fusion
An A100 needs about 156 FLOPs for every byte moved to keep its arithmetic units busy (the ridge point of the [roofline](#three-ways-to-be-slow)). Elementwise operations and reductions do only a few FLOPs per byte, so their time is the time for moving their bytes. Fusing a chain of them into one kernel keeps the intermediate values in registers or shared memory, the small fast memories on the chip, and writes only the final result to HBM.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"layernorm","size":16777216}'></div>
<figcaption>Try it: LayerNorm does about 7 FLOPs per element, reads 2 bytes and writes 2 bytes, which is 7 / 4 = 1.75 FLOPs per byte, about 90 times less than the 156 at the ridge. A bigger tensor does not change this ratio, because FLOPs and bytes grow together. Only moving fewer bytes does, and that is the purpose of fusion.</figcaption>
</figure>

Figure 1 shows what this costs in a real model: one layer of BERT, a Transformer that reads text, trained in PyTorch. The normalizations (softmax, LayerNorm) and the elementwise operations (adding biases, dropout, activation functions) do about 0.2% of the FLOPs but take almost 40% of the runtime, nearly all of it for moving bytes.

<figure class="nb-fig">
<img src="/assets/img/notebook/kernels-compilers-bert-flops-runtime.png" alt="Table with columns operator class, percent of FLOPs and percent of runtime. Tensor contraction: 99.80 percent of FLOPs, 61.0 percent of runtime. Statistical normalization: 0.17 and 25.5. Element-wise: 0.03 and 13.5." width="420" loading="lazy">
<figcaption>Figure 1. Share of FLOPs and of runtime by operator class when training a BERT-large encoder layer in PyTorch. Matrix multiplications ("tensor contraction" in the table) do almost all the arithmetic but take only 61% of the time; the memory-bound normalizations and elementwise ops take the other 39%, which is the time fusion can win back.
<span class="nb-credit">Source: Ivanov et al. (2021), <a href="https://arxiv.org/abs/2007.00072">Data Movement Is All You Need: A Case Study on Optimizing Transformers</a>, Table 1.</span></figcaption>
</figure>

### Softmax, kernel by kernel
Take a [[Softmax]] over each row of a bf16 tensor `x` with $$M$$ elements in total. We write it out step by step: subtract the largest value of the row, so that the exponentials cannot overflow ([[Numerical Stability]]), exponentiate, and divide by the sum of the row. In eager mode these are five kernels. Count the bytes each one moves between HBM and the chip, at 2 bytes per element. The maximum and the sum are only one number per row, so we ignore their bytes:

| kernel | reads | writes | bytes |
|---|---|---|---|
| `m = x.max(-1)` | $$x$$ | (one number per row) | $$2M$$ |
| `t = x - m` | $$x$$ | $$t$$ | $$4M$$ |
| `e = t.exp()` | $$t$$ | $$e$$ | $$4M$$ |
| `s = e.sum(-1)` | $$e$$ | (one number per row) | $$2M$$ |
| `y = e / s` | $$e$$ | $$y$$ | $$4M$$ |

The total is $$16M$$ bytes. In a fused kernel, one block of threads loads a whole row into the fast memory on the chip (SRAM), computes the maximum, the exponentials, the sum and the division there, and writes the row once. It moves

$$
\underbrace{2M}_{\text{read } x} + \underbrace{2M}_{\text{write } y} = 4M \text{ bytes},
$$

a quarter of the traffic, so about 4× faster for the same FLOPs. It also needs no HBM space for the intermediate tensors $$t$$ and $$e$$.

<figure class="nb-fig">
<svg viewBox="0 0 600 170" width="600" role="img" aria-label="HBM traffic of softmax: five eager kernels move 16M bytes, one fused kernel moves 4M bytes">
<text class="t" x="112" y="49" text-anchor="end">eager: 5 kernels</text>
<rect class="f1" fill-opacity="0.45" x="120.0" y="30" width="50.0" height="28"/>
<rect class="ax thin" x="120.0" y="30" width="50.0" height="28"/>
<text class="ts tc" x="145.0" y="48">max</text>
<text class="ts tc" x="145.0" y="72">read x</text>
<rect class="f2" fill-opacity="0.45" x="170.0" y="30" width="100.0" height="28"/>
<rect class="ax thin" x="170.0" y="30" width="100.0" height="28"/>
<text class="ts tc" x="220.0" y="48">sub</text>
<text class="ts tc" x="220.0" y="72">x → t</text>
<rect class="f3" fill-opacity="0.45" x="270.0" y="30" width="100.0" height="28"/>
<rect class="ax thin" x="270.0" y="30" width="100.0" height="28"/>
<text class="ts tc" x="320.0" y="48">exp</text>
<text class="ts tc" x="320.0" y="72">t → e</text>
<rect class="f1" fill-opacity="0.45" x="370.0" y="30" width="50.0" height="28"/>
<rect class="ax thin" x="370.0" y="30" width="50.0" height="28"/>
<text class="ts tc" x="395.0" y="48">sum</text>
<text class="ts tc" x="395.0" y="72">read e</text>
<rect class="f2" fill-opacity="0.45" x="420.0" y="30" width="100.0" height="28"/>
<rect class="ax thin" x="420.0" y="30" width="100.0" height="28"/>
<text class="ts tc" x="470.0" y="48">div</text>
<text class="ts tc" x="470.0" y="72">e → y</text>
<text class="tb" x="526.0" y="49">16M bytes</text>
<text class="t" x="112" y="109" text-anchor="end">fused: 1 kernel</text>
<rect class="f3" fill-opacity="0.45" x="120.0" y="90" width="100.0" height="28"/>
<rect class="ax thin" x="120.0" y="90" width="100.0" height="28"/>
<text class="ts tc" x="170.0" y="108">softmax</text>
<text class="ts tc" x="170.0" y="132">x → y</text>
<text class="tb" x="226.0" y="109">4M bytes</text>
<line class="ax" x1="120" y1="150" x2="520" y2="150"/>
<line class="ax" x1="120" y1="150" x2="120" y2="154"/><text class="ts tc" x="120" y="166">0M</text>
<line class="ax" x1="220" y1="150" x2="220" y2="154"/><text class="ts tc" x="220" y="166">4M</text>
<line class="ax" x1="320" y1="150" x2="320" y2="154"/><text class="ts tc" x="320" y="166">8M</text>
<line class="ax" x1="420" y1="150" x2="420" y2="154"/><text class="ts tc" x="420" y="166">12M</text>
<line class="ax" x1="520" y1="150" x2="520" y2="154"/><text class="ts tc" x="520" y="166">16M</text>
</svg>
<figcaption>Figure 2. HBM traffic of a row softmax over M bf16 elements. Each of the five eager kernels reads the full tensor, and three of them also write it (16M bytes in total); one fused kernel reads x once and writes y once (4M bytes).</figcaption>
</figure>

When a row is too long for SRAM, writing out the softmax takes two passes over it: one to find the sum, and one to divide by it. But attention does not need the softmax itself, only a weighted sum made with it. For that, a single pass is enough with the online softmax trick: keep the largest value seen so far and the sum computed with it, and whenever a larger value appears, multiply the sum by a correction factor ([[Numerical Stability]] works through an example). This trick is what lets [[FlashAttention]] fuse a whole attention layer into one kernel.

### Fusing into a matmul's epilogue
The time of a large matmul is set by arithmetic, but its *output* is still written to HBM, and an elementwise operation right after it reads that output back. How much does this cost? Take the first layer of the MLP in a Transformer with about 7 billion parameters. It multiplies $$m = 8192$$ tokens, vectors of length $$d = 4096$$, by a $$d \times 4d$$ weight matrix, then adds a bias and applies GELU.

1. The output of the matmul has $$m \times 4d = 8192 \times 16{,}384 \approx 1.34 \times 10^8$$ numbers. In bf16 that is about 0.27 GB.
2. In eager mode a tensor of this size is moved four more times: the addition of the bias reads it and writes it, and then GELU reads it and writes it.

In the formula, the 2 in front stands for the 2 bytes per number. Each term in the bracket is one read and one write of $$4md$$ numbers, the first for the bias, the second for GELU:

$$
\text{extra bytes} = 2 \times (2 \cdot 4md + 2 \cdot 4md) = 32\,md \approx 1.07 \text{ GB} .
$$

At 2 TB/s this takes about 0.54 ms. The matmul itself does $$2 \cdot m \cdot d \cdot 4d \approx 1.1 \times 10^{12}$$ FLOPs. That takes about 3.5 ms at the A100's peak of 312 TFLOP/s, and about 5 ms at 70% of the peak, which is what real matmuls reach. So the two elementwise operations, which do almost no arithmetic, add 10–15% to the time of the layer ($$0.54 / 5$$ and $$0.54 / 3.5$$).

A fused **epilogue** avoids this. It is a piece of extra work at the end of the matmul kernel. The kernel computes the output in small square tiles that it holds in registers. Before it writes a finished tile to HBM, it adds the bias and applies GELU to it. The four extra passes through HBM disappear.

### What fusion can and cannot do
Fusion helps when one operation produces a tensor, the next one uses it, and the second is memory-bound. Three cases are common: a chain of elementwise (also called pointwise) operations; an elementwise operation followed by a reduction, as in softmax or LayerNorm; and elementwise operations just before a matmul (a prologue) or just after it (an epilogue).

Fusion cannot help a single operation, such as one addition of two big tensors, because there is no intermediate result to save. It also stops where a reduction over all the data must be finished before the next step can start: the softmax of a very long row needs the complete sum before the first division. Sometimes a mathematical trick such as the online softmax removes this obstacle, but finding such tricks is still mostly human work.

In training there is one more difficulty. The backward pass needs some intermediate values of the forward pass, and a fused forward kernel never writes $$t$$ or $$e$$ to memory. Either it writes the needed values after all, or the backward pass computes them again. Compilers decide this for each tensor; computing values again in order to save memory is the idea of [[Activation Checkpointing]].

## Writing kernels in Triton
In CUDA C++ you say what each single thread does. You choose which thread loads which element, copy pieces of the data into shared memory yourself, make the threads wait for each other where needed, and arrange the reads so that neighbouring threads read neighbouring numbers ([[Memory Hierarchy and Bandwidth#Access patterns and coalescing|coalescing]]). **Triton**, a language and compiler from OpenAI that is used inside Python, works at a higher level: you say what a whole **block** of threads does. You write one *program* that works on whole tiles (here: vectors or small matrices) at once, and launch many copies of it, one for each piece of the data. The compiler decides how the threads, the registers and the shared memory carry out each operation on a tile.

### The block program model
A Triton kernel is a Python function decorated with `@triton.jit`. Inside it:

- `tl.program_id(axis)` gives the number of this copy of the program (0, 1, 2, ...), so that each copy can work on its own part of the data;
- `tl.arange(0, BLOCK)` builds the vector 0, 1, 2, ..., `BLOCK` − 1. These are the positions of the `BLOCK` elements that one program handles;
- `tl.load(ptr + offsets, mask=...)` and `tl.store(...)` move whole tiles between HBM and the chip. Here `ptr` is the address where the tensor starts. The mask marks which positions really exist, for the case that the data end in the middle of a tile;
- arithmetic, `tl.max`, `tl.sum`, `tl.exp` and `tl.dot` (a matrix product) act on whole tiles.

Here is the fused softmax of Figure 2, with one program per row. The row has `n_cols` elements, and `row_stride` is the distance in memory from one row to the next. `BLOCK` is `n_cols` rounded up to a power of two, because Triton requires that for tile sizes:

```python
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(y_ptr, x_ptr, n_cols, row_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)                       # one program instance per row
    cols = tl.arange(0, BLOCK)                   # BLOCK >= n_cols, a power of two
    mask = cols < n_cols
    x = tl.load(x_ptr + row * row_stride + cols, mask=mask, other=-float("inf"))
    x = x.to(tl.float32)                         # do the math in fp32
    x = x - tl.max(x, axis=0)                    # the row stays in registers
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(y_ptr + row * row_stride + cols, y.to(y_ptr.dtype.element_ty), mask=mask)

# launch: a grid of n_rows programs
# softmax_kernel[(n_rows,)](y, x, n_cols, x.stride(0), BLOCK=triton.next_power_of_2(n_cols))
```

Nothing in it mentions single threads. The compiler divides the vector of `BLOCK` elements among the threads of the program, lets neighbouring threads read neighbouring elements, and makes the threads combine their results for `tl.max` and `tl.sum`. Positions beyond the end of the row are filled with `-inf`. The exponential turns them into 0, so they do not change the sum.

### A tiled matmul in a few lines
The [[How a GPU Works#How a matmul reuses data|tiled matmul]] needs hundreds of lines in CUDA and only a few in Triton. For $$C = AB$$, where $$A$$ is $$M \times K$$ and $$B$$ is $$K \times N$$, each program computes one $$B_M \times B_N$$ tile of $$C$$. It walks along $$K$$ in steps of $$B_K$$, loads the matching pieces of $$A$$ and $$B$$, and adds their product to the tile. In the code, `s_am` is the distance in memory between two neighbouring rows of $$A$$ and `s_ak` the distance between two neighbouring columns, and the same for the other four. To keep it short there are no masks, so $$M$$, $$N$$ and $$K$$ must be multiples of the tile sizes:

```python
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  s_am, s_ak, s_bk, s_bn, s_cm, s_cn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)           # rows of this output tile
    rn = pid_n * BN + tl.arange(0, BN)           # columns of this output tile
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)   # fp32 accumulator in registers
    for k in range(0, K, BK):
        a = tl.load(a_ptr + rm[:, None] * s_am + (k + rk)[None, :] * s_ak)
        b = tl.load(b_ptr + (k + rk)[:, None] * s_bk + rn[None, :] * s_bn)
        acc += tl.dot(a, b)                      # runs on the Tensor Cores
    # epilogue: a bias add or activation could be applied to acc here, for free
    tl.store(c_ptr + rm[:, None] * s_cm + rn[None, :] * s_cn, acc.to(tl.bfloat16))
```

How often is each loaded number used? Each loop iteration loads $$B_M B_K + B_K B_N$$ numbers and does $$2 B_M B_N B_K$$ FLOPs. With $$B_M = B_N = 128$$:

$$
\frac{2 \cdot 128 \cdot 128 \cdot B_K}{128 B_K + 128 B_K} = 128 \text{ FLOPs per number} = 64 \text{ FLOPs per byte in bf16},
$$

the same intensity as the hand-tiled CUDA kernel in [[How a GPU Works]], because it is the same algorithm. But Triton takes over the difficult parts. It turns `tl.dot` into instructions for the Tensor Cores, the GPU's units for multiplying matrices, and it loads the next slice of $$B_K$$ columns while the current `tl.dot` is still running. The line with the comment "epilogue" is the place for a fused bias or GELU.

### Autotuning
Which tile sizes $$B_M, B_N, B_K$$ are fastest depends on the GPU and on the shapes of the matrices. A bigger tile uses each loaded number more often. But it must fit in registers and shared memory, and it means fewer programs, which may not be enough to keep all SMs (the GPU's small processors) busy. The number of threads per program and the number of slices loaded in advance matter as well. So one tries it out: Triton's `@triton.autotune` takes a list of settings, measures each of them when the kernel is first called with a given shape, and remembers the fastest. The Triton tutorials also change the order of the programs, so that programs running at the same time need the same rows of $$A$$ and columns of $$B$$ and find them in the L2 cache, which all SMs share. On large matmuls this saves further reads from HBM.

For a plain matmul, a well-tuned Triton kernel is usually about as fast as cuBLAS, so there is little reason to write one. Triton is useful for the kernels that no library offers: fused normalizations, new variants of attention, matmuls whose weights are stored in 4 or 8 bits and converted back just before the multiplication (in the prologue), or a new optimizer. They take tens of lines of Python, where CUDA would need hundreds.

## torch.compile
Writing kernels by hand for every model is too much work. A **compiler** looks at the whole computation, finds groups of operations that can be fused, and writes the kernels itself. `torch.compile(model)` in PyTorch 2 does this in three stages: TorchDynamo records the operations, AOTAutograd prepares the backward pass, and TorchInductor writes the kernels.

### Graph capture with TorchDynamo
To optimize across ops, the compiler first needs to see them together, as a *graph*: a record of which operations run and which output goes into which input. For `gelu(x @ W + b)` the graph is matmul → add → GELU, and from it a compiler can see that the add and the GELU can be fused. Eager PyTorch has no such graph: it just runs Python, one line after another.

**TorchDynamo** builds the graph while your function is being called:

1. It steps in just before Python runs the function, at a point that the standard Python interpreter provides for this purpose (defined in the document PEP 523), and reads the function's bytecode, the low-level instructions that Python would execute.
2. It goes through these instructions without computing anything: in place of the real tensors it uses placeholders that only know their shape and number format. Every operation on a tensor is written into the graph (PyTorch's format for it is called FX).
3. Ordinary Python (loops over layers, attribute lookups, if-statements on configuration flags) is executed at this moment, and only its result counts. Recording the operations in this way is called tracing. A loop over 32 layers, for example, leaves the operations of 32 layers in the graph and no loop.

The recorded graph is reused in later calls. Two mechanisms make sure that the results stay correct:

- **Guards.** The graph is valid only for what was true while tracing: the number formats of the tensors, the devices they are on, their shapes, and the values of the Python flags used in an `if`. Dynamo records these conditions as guards and checks them on every call. If one fails, for example because a sequence has a new length, Dynamo traces and compiles again. That takes seconds or longer, so a program that triggers it often becomes slow. The remedy is to mark the dimension as dynamic, which tells the compiler that its size may change.
- **Graph breaks.** Some code cannot be traced. An example is an `if` that depends on the *value* of a tensor (`if loss.item() > 0:`), because a placeholder has no value; others are a print or a call into a library Dynamo does not know. Such code ends the current graph, runs in ordinary Python, and a new graph starts after it. The result stays correct, but operations before and after the break cannot be fused, so a model with many graph breaks gains little speed. `torch._dynamo.explain` and the compile logs list them.

### The backward pass with AOTAutograd
For training, the backward pass must be compiled too. In eager mode, autograd works out the backward pass while the program runs. **AOTAutograd** ("ahead-of-time autograd") does this before the run: it takes the recorded forward graph, adds the operations of the backward pass and gets one joint graph. A program called the *partitioner* then splits it into a forward graph and a backward graph.

The split has to settle one question. The backward pass needs some intermediate values of the forward pass. For $$y = e^x$$, for example, the derivative is $$e^x$$ again. For each such value there are two options:

- the forward pass saves the tensor, which costs memory;
- the backward pass computes it again, which costs FLOPs.

The partitioner looks for the place to cut the joint graph in two where the tensors that cross the cut are as small as possible in total. These are the tensors that must be saved. (This is a well-known problem on graphs, called min-cut.) Results that take only a few FLOPs per element, such as the exponential above, are often computed again inside the fused backward kernels and not stored. This is [[Activation Checkpointing]] (saving memory by computing activations again), done automatically for single operations.

### Code generation with TorchInductor
**TorchInductor** turns the graphs into kernels. It groups elementwise operations and reductions into fused kernels and writes them as Triton code for GPUs (and as C++ code for CPUs). Matmuls and convolutions usually go to NVIDIA's ready-made libraries, cuBLAS and cuDNN, and the elementwise operations before and after them are fused with their other neighbours. Two settings are useful to know:

- `mode="max-autotune"` also writes several Triton kernels for each matmul, measures them against the library kernel and keeps the fastest for each shape, so compiling takes longer; on a GPU it also turns on CUDA graphs (`"max-autotune-no-cudagraphs"` leaves them off);
- `mode="reduce-overhead"` wraps the compiled code in **CUDA graphs**, below, to cut launch overhead.

How much faster a model gets depends on where its time went before. In the training of a large model most of the time goes into matmuls, which were already fast, so the gain is small. Models with many small or elementwise operations gain much more. JAX, Google's library for machine learning, works the same way: `jax.jit` traces a whole function, and the XLA compiler fuses its operations and puts them in order, for GPUs and for TPUs, Google's own chips.

## CUDA graphs
Fusion reduces the number of kernels, but many remain. An LLM that generates one token (a decoding step) still runs hundreds of them: for each of, say, 32 layers there are matmuls, attention, normalizations and additions.

A **CUDA graph** records a sequence of kernel launches once, together with their arguments (the memory addresses and sizes given to each kernel), and then starts the whole sequence with a single launch, called a replay. The CPU cost of the replay is about that of one launch, and the GPU runs the kernels back to back. In PyTorch you run the code once inside `with torch.cuda.graph(g):` to record it, and later call `g.replay()`.

<figure class="nb-fig">
<svg viewBox="0 0 600 230" width="600" role="img" aria-label="Timeline: in eager mode the GPU waits for each kernel launch; a CUDA graph launches all kernels at once">
<text class="tb" x="10" y="18">eager PyTorch</text>
<text class="t" x="122" y="45" text-anchor="end">CPU (Python)</text>
<text class="t" x="122" y="75" text-anchor="end">GPU</text>
<rect class="f2" fill-opacity="0.3" x="130.0" y="29" width="60.0" height="22"/>
<rect class="ax thin" x="130.0" y="29" width="60.0" height="22"/>
<text class="ts tc" x="160.0" y="44">launch 1</text>
<rect class="f1" fill-opacity="0.6" x="190.0" y="59" width="24.0" height="22"/>
<rect class="ax thin" x="190.0" y="59" width="24.0" height="22"/>
<text class="ts tc" x="202.0" y="74">k1</text>
<rect class="f2" fill-opacity="0.3" x="190.0" y="29" width="60.0" height="22"/>
<rect class="ax thin" x="190.0" y="29" width="60.0" height="22"/>
<text class="ts tc" x="220.0" y="44">launch 2</text>
<rect class="f1" fill-opacity="0.6" x="250.0" y="59" width="24.0" height="22"/>
<rect class="ax thin" x="250.0" y="59" width="24.0" height="22"/>
<text class="ts tc" x="262.0" y="74">k2</text>
<rect class="f2" fill-opacity="0.3" x="250.0" y="29" width="60.0" height="22"/>
<rect class="ax thin" x="250.0" y="29" width="60.0" height="22"/>
<text class="ts tc" x="280.0" y="44">launch 3</text>
<rect class="f1" fill-opacity="0.6" x="310.0" y="59" width="24.0" height="22"/>
<rect class="ax thin" x="310.0" y="59" width="24.0" height="22"/>
<text class="ts tc" x="322.0" y="74">k3</text>
<rect class="f2" fill-opacity="0.3" x="310.0" y="29" width="60.0" height="22"/>
<rect class="ax thin" x="310.0" y="29" width="60.0" height="22"/>
<text class="ts tc" x="340.0" y="44">launch 4</text>
<rect class="f1" fill-opacity="0.6" x="370.0" y="59" width="24.0" height="22"/>
<rect class="ax thin" x="370.0" y="59" width="24.0" height="22"/>
<text class="ts tc" x="382.0" y="74">k4</text>
<rect class="f2" fill-opacity="0.3" x="370.0" y="29" width="60.0" height="22"/>
<rect class="ax thin" x="370.0" y="29" width="60.0" height="22"/>
<text class="ts tc" x="400.0" y="44">launch 5</text>
<rect class="f1" fill-opacity="0.6" x="430.0" y="59" width="24.0" height="22"/>
<rect class="ax thin" x="430.0" y="59" width="24.0" height="22"/>
<text class="ts tc" x="442.0" y="74">k5</text>
<rect class="f2" fill-opacity="0.3" x="430.0" y="29" width="60.0" height="22"/>
<rect class="ax thin" x="430.0" y="29" width="60.0" height="22"/>
<text class="ts tc" x="460.0" y="44">launch 6</text>
<rect class="f1" fill-opacity="0.6" x="490.0" y="59" width="24.0" height="22"/>
<rect class="ax thin" x="490.0" y="59" width="24.0" height="22"/>
<text class="ts tc" x="502.0" y="74">k6</text>
<text class="ts" x="520.0" y="74">done at 64 µs</text>
<text class="tb" x="10" y="118">CUDA graph</text>
<text class="t" x="122" y="145" text-anchor="end">CPU (Python)</text>
<text class="t" x="122" y="175" text-anchor="end">GPU</text>
<rect class="f2" fill-opacity="0.3" x="130.0" y="129" width="60.0" height="22"/>
<rect class="ax thin" x="130.0" y="129" width="60.0" height="22"/>
<text class="ts tc" x="160.0" y="144">replay</text>
<rect class="f1" fill-opacity="0.6" x="190.0" y="159" width="24.0" height="22"/>
<rect class="ax thin" x="190.0" y="159" width="24.0" height="22"/>
<text class="ts tc" x="202.0" y="174">k1</text>
<rect class="f1" fill-opacity="0.6" x="214.0" y="159" width="24.0" height="22"/>
<rect class="ax thin" x="214.0" y="159" width="24.0" height="22"/>
<text class="ts tc" x="226.0" y="174">k2</text>
<rect class="f1" fill-opacity="0.6" x="238.0" y="159" width="24.0" height="22"/>
<rect class="ax thin" x="238.0" y="159" width="24.0" height="22"/>
<text class="ts tc" x="250.0" y="174">k3</text>
<rect class="f1" fill-opacity="0.6" x="262.0" y="159" width="24.0" height="22"/>
<rect class="ax thin" x="262.0" y="159" width="24.0" height="22"/>
<text class="ts tc" x="274.0" y="174">k4</text>
<rect class="f1" fill-opacity="0.6" x="286.0" y="159" width="24.0" height="22"/>
<rect class="ax thin" x="286.0" y="159" width="24.0" height="22"/>
<text class="ts tc" x="298.0" y="174">k5</text>
<rect class="f1" fill-opacity="0.6" x="310.0" y="159" width="24.0" height="22"/>
<rect class="ax thin" x="310.0" y="159" width="24.0" height="22"/>
<text class="ts tc" x="322.0" y="174">k6</text>
<text class="ts" x="340.0" y="174">done at 34 µs</text>
<line class="ax" x1="130" y1="200" x2="550" y2="200"/>
<line class="ax" x1="130" y1="200" x2="130" y2="204"/><text class="ts tc" x="130" y="216">0</text>
<line class="ax" x1="190" y1="200" x2="190" y2="204"/><text class="ts tc" x="190" y="216">10</text>
<line class="ax" x1="250" y1="200" x2="250" y2="204"/><text class="ts tc" x="250" y="216">20</text>
<line class="ax" x1="310" y1="200" x2="310" y2="204"/><text class="ts tc" x="310" y="216">30</text>
<line class="ax" x1="370" y1="200" x2="370" y2="204"/><text class="ts tc" x="370" y="216">40</text>
<line class="ax" x1="430" y1="200" x2="430" y2="204"/><text class="ts tc" x="430" y="216">50</text>
<line class="ax" x1="490" y1="200" x2="490" y2="204"/><text class="ts tc" x="490" y="216">60</text>
<line class="ax" x1="550" y1="200" x2="550" y2="204"/><text class="ts tc" x="550" y="216">70</text>
<text class="ts" x="546" y="228" text-anchor="end">µs</text>
</svg>
<figcaption>Figure 3. Six small kernels of 4 µs each, with 10 µs of CPU time per launch (illustrative numbers). In eager mode each kernel starts only when the CPU has launched it, so the GPU is busy 6 × 4 = 24 µs out of 64. A CUDA graph launches all six with one replay of 10 µs, and the GPU runs them without a break, so they are done after 10 + 24 = 34 µs.</figcaption>
</figure>

Figure 4 shows the same pattern in a real recording (trace) made with the PyTorch profiler, together with the opposite case, where the kernels are large enough that the CPU stays ahead.

<figure class="nb-fig">
<img src="/assets/img/notebook/kernels-compilers-overhead-trace.png" alt="Two PyTorch profiler timelines. Top: a CPU row of aten::cos calls, each linked by an arrow to a tiny GPU kernel on the row below, with long idle gaps between kernels. Bottom: the same aten::cos calls on the CPU, but the GPU row is filled by long back-to-back elementwise kernels, with arrows pointing far ahead in time." width="680" loading="lazy">
<figcaption>Figure 4. Two profiler traces of repeated <code>torch.cos</code> calls; in each, the upper rows are CPU work (blue: the PyTorch op, pink: the launch) and the bottom row is the GPU. Top, small tensors: each GPU kernel (orange slivers) lasts a few µs and then waits for the next launch, so the GPU is mostly idle, the overhead-bound case of Figure 3. Bottom, large tensors: the kernels are long, the CPU queues launches far ahead of the GPU, and the GPU never waits.
<span class="nb-credit">Source: Horace He (2022), <a href="https://horace.io/brrr_intro.html">Making Deep Learning Go Brrrr From First Principles</a>.</span></figcaption>
</figure>

The price is that nothing may change. A graph replays exactly what was recorded:

- **Fixed shapes**, since the sizes given to each kernel, the number of threads and the choice of kernel were recorded too. An LLM server therefore records one graph for each of several batch sizes, for example 1, 2, 4, 8, and fills up each batch with dummy entries (padding) to the next recorded size. vLLM, a widely used program for serving LLMs, does this for the decoding step.
- **Fixed memory addresses.** The kernels read and write the same addresses every time. So new inputs must be copied to the recorded place before each replay, and the next replay overwrites the outputs.
- **No CPU work inside**: no `if` in Python that depends on the value of a tensor, no point where the CPU waits for the GPU, and no new memory that was not reserved during the recording.

The decoding loop of [[Inference Serving]] meets these conditions well, because it runs the same small kernels with the same shapes for every token.

### Is decoding overhead-bound?
Let a model with 7 billion parameters (7B) in bf16 generate text for a single user on an A100 80GB. Each step must read all 14 GB of weights, so the GPU time is at least $$14 \text{ GB} / 2.0 \text{ TB/s} = 7$$ ms ([[KV Cache]]). Assume about 15 kernels per layer, 480 for 32 layers. On average each kernel then runs about $$7 \text{ ms} / 480 \approx 15\ \mu\text{s}$$ on the GPU. A launch takes 10 µs as assumed above, so the CPU is just fast enough.

Now take a model with 1 billion parameters and 16 layers. Reading its 2 GB of weights takes at least 1 ms, and its $$16 \times 15 = 240$$ kernels run about 4 µs each. But launching 240 kernels at 10 µs each takes the CPU 2.4 ms. So the step takes at least 2.4 ms, and the GPU is idle more than half of the time. With a CUDA graph the launches cost almost nothing, and the step is back at about the 1 ms set by the bandwidth. So the smaller the model, the more it is limited by overhead, and the more it gains from CUDA graphs.

## Where to start in practice
1. **Profile before optimizing.** Profiling means recording what takes how long. `torch.profiler` (or NVIDIA's Nsight Systems) shows a timeline of the launches on the CPU and the kernels on the GPU, like Figure 4. Gaps between the kernels on the GPU row mean overhead. Many short elementwise kernels in a row mean that something could be fused. A matmul far below 70% of the GPU's peak TFLOP/s usually means unsuitable dimensions (not multiples of 64 or so) or fp32 where bf16 was intended.
2. **Try `torch.compile`** on the model or on the function that takes most of the time, check for graph breaks and recompilations, then try `mode="reduce-overhead"` for inference and small batches.
3. **Use library kernels for the hard parts**: fused attention ([[FlashAttention]], through `scaled_dot_product_attention`), fused optimizers, fused cross-entropy.
4. **Write a Triton kernel** only when the profile shows a group of kernels that the compiler did not fuse and that takes a noticeable share of the time.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Three elementwise ops (scale, add bias, GELU) run one after another on a bf16 tensor of $$10^9$$ elements on an A100 (2.0 TB/s). How long do they take as three eager kernels, and as one fused kernel?</summary>

Each eager kernel reads the whole tensor (2 GB) and writes it (2 GB), $$4 \times 10^9$$ bytes, so three of them move 12 GB: about 6 ms. The fused kernel reads $$x$$ once and writes the result once, 4 GB: about 2 ms. Same FLOPs, a third of the time, because the time of these operations is the time for moving their bytes.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A profiler trace shows short kernels on the GPU row with long gaps between them, and the GPU busy about 20% of the time. Would a faster GPU help?</summary>

No. The GPU is waiting for the CPU to launch the next kernel: the step is overhead-bound. A faster GPU would finish each kernel sooner and then wait longer for the next launch. The fixes reduce the number of launches or make each one do more work: fusion, CUDA graphs (`mode="reduce-overhead"`) or bigger batches ([When does overhead matter?](#when-does-overhead-matter)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the note, a 7B model in bf16 generates text for one user on an A100 with 480 kernels per token, and the CPU, at 10 µs per launch, is just fast enough. Is the same model overhead-bound on an H100, the next GPU generation with 3.35 TB/s?</summary>

Yes. Reading 14 GB of weights takes $$14 / 3.35 \approx 4.2$$ ms, so the 480 kernels average about 8.7 µs each, less than the 10 µs launch. The CPU needs $$480 \times 10\ \mu\text{s} = 4.8$$ ms to launch them all, so the faster memory is wasted unless the step is captured in a CUDA graph.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After wrapping a model in `torch.compile`, most batches are fast but every batch with a new sequence length stalls for seconds. What is happening?</summary>

Dynamo's guards record the shapes the graph was traced with; a new sequence length fails a guard, so the function is traced and compiled again. Mark the dimension as dynamic, or pad sequences to a few fixed lengths, so that one compiled graph serves them all ([Graph capture](#graph-capture-with-torchdynamo)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a server that uses CUDA graphs for decoding capture one graph per batch size (1, 2, 4, 8, ...) and pad each batch up?</summary>

A CUDA graph replays exactly what was recorded, including the sizes given to each kernel and the choice of kernel, so its shapes cannot change. A batch of 5 has no graph of its own; padding it to 8 lets the server replay the size-8 graph, which costs some wasted work but far less than launching hundreds of kernels from Python.

</details>

## Learn more
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): compute-, memory- and overhead-bound regimes, operator fusion, and why Python overhead matters, with PyTorch measurements.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the GPU and kernels lectures, and the assignment where you write a Triton kernel for FlashAttention.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): the programming model (grids, blocks, shared memory) and the section on CUDA graphs.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): the GPU architecture and CUDA lectures, for the thread-level model Triton abstracts away.
- Tillet, Kung and Cox, "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations" (MAPL 2019): the original Triton paper and its block-level programming model.
