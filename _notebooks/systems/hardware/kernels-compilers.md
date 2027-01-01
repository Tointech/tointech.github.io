---
title: Kernels and Compilers
updated: 2027-01-01
order: 4
tags: [hardware, compilers]
aliases: [Triton, torch.compile, Kernel Fusion, CUDA Kernels]
---
> **Why it matters.** A line of PyTorch such as `y = torch.softmax(x, -1)` becomes one or more *kernels*, programs that run on the GPU. How those kernels are cut decides whether the model runs at 5% or 60% of the hardware's peak: too many small kernels and the GPU waits for the CPU, too many separate elementwise kernels and it waits for memory. Fusion, Triton and `torch.compile` are the tools that fix this without hand-writing CUDA, and they are behind most of the speed of modern training and serving stacks.

**Builds on:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]]<br>**Leads to:** [[Activation Checkpointing]] · [[FlashAttention]] · [[Inference Serving]]
{: .nb-path}

## From a line of Python to kernels on the GPU
Run `y = torch.nn.functional.gelu(x @ W + b)` in ordinary (*eager*) PyTorch. Three things happen, one after the other, each time the line executes:

1. The Python interpreter calls `matmul`. PyTorch's dispatcher checks dtypes, devices and shapes, allocates the output, and asks the CUDA driver to **launch** a matmul kernel from cuBLAS. The call returns as soon as the launch is queued; the GPU runs it later.
2. The same for `+ b`: another dispatch, another launch, an elementwise kernel that reads the matmul output from HBM and writes a new tensor.
3. The same for `gelu`: a third kernel that reads that tensor and writes `y`.

A **kernel**, as in [[How a GPU Works#Kernels, warps and blocks|How a GPU Works]], is one function that a grid of thread blocks runs on the GPU. Eager PyTorch maps (roughly) one operator to one kernel. That is simple and flexible, since any Python control flow works, but it has two costs. Every kernel pays a fixed CPU-side launch cost, and every kernel boundary is a trip through HBM: the producer writes its output to memory and the consumer reads it back.

### Three ways to be slow
Horace He's "Making Deep Learning Go Brrrr" sorts the time of a step into three buckets, and the roofline adds the formula. For a kernel that does $$F$$ FLOPs and moves $$B$$ bytes on a GPU with peak compute $$\pi$$ and bandwidth $$\beta$$:

$$
T_{\text{kernel}} \approx \max\!\left(\frac{F}{\pi}, \frac{B}{\beta}\right) ,
$$

and the GPU only gets to run it if the CPU has launched it in time. So a step can be:

- **compute-bound**: $$F/\pi$$ dominates. Large matmuls; the fix is better kernels and lower precision.
- **memory-bound**: $$B/\beta$$ dominates. Elementwise ops, normalizations, reductions; the fix is **fusion**, moving fewer bytes.
- **overhead-bound**: the CPU cannot issue kernels as fast as the GPU finishes them. Small tensors, many tiny ops, batch-1 decoding; the fix is fewer launches, **CUDA graphs**, or bigger batches.

The [[Arithmetic Intensity and the Roofline Model|Roofline Model]] treats the first two. This note is mostly about the second and third, which is where compilers earn their keep.

### When does overhead matter?
Suppose eager PyTorch spends about 10 µs of CPU time per operator (Python, dispatcher and driver together; the real number depends on the machine and the op, so measure it with the profiler). A GELU on a tensor of $$2^{20}$$ bf16 elements reads 2 MiB and writes 2 MiB. On an A100 80GB with about 2.0 TB/s of HBM bandwidth:

$$
T_{\text{GELU}} \approx \frac{4 \times 2^{20} \text{ bytes}}{2.0 \times 10^{12} \text{ bytes/s}} \approx 2.1\ \mu\text{s} .
$$

The GPU finishes the kernel five times faster than the CPU can launch the next one, so it idles about 80% of the time. The rule of thumb: when a typical kernel takes less time on the GPU than its launch takes on the CPU, you are overhead-bound, and no faster kernel will help. This is why small models, small batches and token-by-token decoding are often limited by Python, not by the GPU.

## Kernel fusion
Elementwise and reduction ops have intensity far below the A100's ridge point of about 156 FLOPs per byte, so their time is their bytes. Fusing a chain of them into one kernel keeps the intermediate values in registers or shared memory and writes only the final result.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"layernorm","size":16777216}'></div>
<figcaption>Try it: LayerNorm does about 7 FLOPs per element while reading and writing 2 bytes each way, about 1.75 FLOPs per byte, two orders of magnitude left of the ridge. Making it bigger never moves it up the slope; only moving fewer bytes does, which is what fusion is for.</figcaption>
</figure>

Figure 1 shows what this costs in a real model, a BERT encoder layer in PyTorch: the normalizations (softmax, LayerNorm) and elementwise ops (bias, dropout, activations) account for about 0.2% of the FLOPs but almost 40% of the runtime, all of it spent moving bytes.

<figure class="nb-fig">
<img src="/assets/img/notebook/kernels-compilers-bert-flops-runtime.png" alt="Table with columns operator class, percent of FLOPs and percent of runtime. Tensor contraction: 99.80 percent of FLOPs, 61.0 percent of runtime. Statistical normalization: 0.17 and 25.5. Element-wise: 0.03 and 13.5." width="420" loading="lazy">
<figcaption>Figure 1. Share of FLOPs and of runtime by operator class when training a BERT-large encoder layer in PyTorch. Matrix multiplications do almost all the arithmetic but take only 61% of the time; the memory-bound normalizations and elementwise ops take the other 39%, which is the time fusion can win back.
<span class="nb-credit">Source: Ivanov et al. (2021), <a href="https://arxiv.org/abs/2007.00072">Data Movement Is All You Need: A Case Study on Optimizing Transformers</a>, Table 1.</span></figcaption>
</figure>

### Softmax, kernel by kernel
Take a row-wise [[Softmax]] of a bf16 tensor with $$M$$ elements, written in the numerically stable way of [[Numerical Stability|Log-Sum-Exp]]: subtract the row max, exponentiate, divide by the row sum. In eager mode that is five kernels. Count the HBM bytes of each (2 bytes per element; the row maxima and sums are tiny and ignored):

| kernel | reads | writes | bytes |
|---|---|---|---|
| `m = x.max(-1)` | $$x$$ | (one number per row) | $$2M$$ |
| `t = x - m` | $$x$$ | $$t$$ | $$4M$$ |
| `e = t.exp()` | $$t$$ | $$e$$ | $$4M$$ |
| `s = e.sum(-1)` | $$e$$ | (one number per row) | $$2M$$ |
| `y = e / s` | $$e$$ | $$y$$ | $$4M$$ |

The total is $$16M$$ bytes. A fused kernel in which each program loads a whole row into SRAM, computes max, exp, sum and divide there, and writes the row once, moves

$$
\underbrace{2M}_{\text{read } x} + \underbrace{2M}_{\text{write } y} = 4M \text{ bytes},
$$

a quarter of the traffic, so about 4× faster for the same FLOPs. It also never allocates $$t$$ and $$e$$.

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
<figcaption>Figure 2. HBM traffic of a row softmax over M bf16 elements. Five eager kernels each read and write the full tensor (16M bytes in total); one fused kernel reads x once and writes y once (4M bytes).</figcaption>
</figure>

When a row is too long for SRAM, writing out the softmax takes two passes over it: one to find the sum, and one to divide by it. But attention does not need the softmax itself, only a weighted sum made with it. For that, a single pass is enough with the online softmax trick: keep a running max and a running sum, and rescale the sum whenever the max changes. That is exactly the step that lets [[FlashAttention]] fuse a whole attention layer into one kernel.

### Fusing into a matmul's epilogue
A matmul is compute-bound, but its *output* still crosses HBM, and an elementwise op right after it reads that output back. How much does this cost? Take the first MLP layer of a 7B-class model: $$m = 8192$$ tokens, $$d = 4096$$, a $$d \times 4d$$ weight, then bias and GELU.

1. The output of the matmul has $$m \times 4d = 8192 \times 16{,}384 \approx 1.34 \times 10^8$$ numbers. In bf16 that is about 0.27 GB.
2. In eager mode this tensor crosses HBM four more times: the bias add reads it and writes it, and then GELU reads it and writes it.

The factor 2 in front is the 2 bytes per number, and each bracket term is one read and one write:

$$
\text{extra bytes} = 2 \times (2 \cdot 4md + 2 \cdot 4md) = 32\,md \approx 1.07 \text{ GB} .
$$

At 2 TB/s this takes about 0.54 ms. The matmul itself is $$2 \cdot m \cdot d \cdot 4d \approx 1.1 \times 10^{12}$$ FLOPs, about 3.5 ms at the 312 TFLOP/s peak and closer to 5 ms at a realistic 70%. So the two "free" elementwise ops add 10–15% to the layer.

A fused **epilogue** avoids this. It is a piece of extra work at the end of the matmul kernel: the kernel applies the bias and GELU to its accumulator tile while the tile is still in registers, and only then writes it. The extra traffic disappears.

### What fusion can and cannot do
Fusion helps where there is a producer and a consumer of the same tensor and the consumer is memory-bound: pointwise chains, a pointwise op into a reduction (as in softmax or LayerNorm), and epilogues and prologues of matmuls. It cannot help a single op that is already memory-bound on its own (one big elementwise op reading two inputs), and it cannot fuse across a point where a full reduction must finish before anything can continue, unless an algebraic trick such as the online softmax removes the dependency. Finding such tricks is still mostly human work.

In training there is one more catch. The backward pass needs some intermediates of the forward pass. A fused forward kernel that never writes $$t$$ or $$e$$ to memory must either still save something for the backward pass or recompute it there. Compilers decide this per tensor, which connects fusion to [[Activation Checkpointing]].

## Writing kernels in Triton
CUDA C++ makes you program single threads: you choose which thread loads which element, stage tiles into shared memory by hand, synchronize, avoid bank conflicts, and arrange for coalesced loads. **Triton**, a Python-embedded language and compiler from OpenAI, raises the unit of programming from a thread to a **block**. You write one *program* that operates on whole tiles (vectors or small matrices) at once, launch a grid of program instances, and the compiler decides how threads, warps, registers and shared memory implement each tile operation.

### The block program model
A Triton kernel is a Python function decorated with `@triton.jit`. Inside it:

- `tl.program_id(axis)` says which instance of the grid this is, like `blockIdx` in CUDA;
- `tl.arange(0, BLOCK)` builds a vector of offsets, so one program handles `BLOCK` elements;
- `tl.load(ptr + offsets, mask=...)` and `tl.store(...)` move whole tiles between HBM and on-chip memory; the mask handles the ragged edge;
- arithmetic, `tl.max`, `tl.sum`, `tl.exp` and `tl.dot` act on whole tiles.

Here is the fused softmax of Figure 2, one program per row:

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

Nothing in it mentions threads or warps. The compiler splits the `BLOCK`-wide vector over the threads of the program, makes the loads coalesced, and implements `tl.max` and `tl.sum` as reductions across those threads. Masked-out lanes load `-inf`, which the exponential turns into 0, so padding does not change the sum.

### A tiled matmul in a few lines
The [[How a GPU Works#How a matmul reuses data|tiled matmul]] is where the block model shines. Each program computes one $$B_M \times B_N$$ tile of $$C = AB$$ and walks along $$K$$ in steps of $$B_K$$ (masks omitted, so this sketch assumes the sizes divide evenly):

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

Count the reuse. Each loop iteration loads $$B_M B_K + B_K B_N$$ numbers and does $$2 B_M B_N B_K$$ FLOPs. With $$B_M = B_N = 128$$:

$$
\frac{2 \cdot 128 \cdot 128 \cdot B_K}{128 B_K + 128 B_K} = 128 \text{ FLOPs per number} = 64 \text{ FLOPs per byte in bf16},
$$

the same intensity as the hand-tiled CUDA kernel in [[How a GPU Works]], because it is the same algorithm. What Triton adds is that `tl.dot` maps to Tensor Core instructions, the compiler pipelines the loads of the next $$B_K$$ slice behind the current `tl.dot`, and the epilogue comment above is where a fused bias or GELU goes.

### Autotuning
The best $$B_M, B_N, B_K$$, the number of warps per program and the pipeline depth depend on the GPU and the shapes: a bigger tile means more reuse but fewer programs to spread over the SMs, and must fit in registers and shared memory. Triton's `@triton.autotune` decorator takes a list of configurations, times each on the first call for a given shape, and caches the winner. The Triton tutorials also reorder programs so that those running at the same time share rows of $$A$$ and columns of $$B$$ in the L2 cache, which saves further HBM traffic on large matmuls.

For matmuls, a well-tuned Triton kernel is usually close to cuBLAS. Its real value is everything around them: fused normalizations, fused attention variants, quantized matmuls with dequantization in the prologue, custom optimizers. These are kernels no library ships, written in tens of lines of Python instead of hundreds of lines of CUDA.

## torch.compile
Writing kernels by hand for every model does not scale. A **compiler** looks at the whole computation, finds the fusible groups, and generates the kernels itself. `torch.compile(model)` in PyTorch 2 does this in three stages.

### Graph capture with TorchDynamo
To optimize across ops, the compiler first needs to see them together, as a *graph*: a record of which operations run and which output goes into which input. For `gelu(x @ W + b)` the graph is matmul → add → GELU, and from it a compiler can see that the add and the GELU can be fused. Eager PyTorch has no such graph: it just runs Python, one line after another.

**TorchDynamo** builds the graph while your function is being called:

1. It steps in just before Python runs the function, through a hook that CPython provides (the PEP 523 API), and reads the function's bytecode, the low-level instructions that Python would execute.
2. It goes through these instructions symbolically, with placeholders instead of real tensors, and records every tensor operation into an FX graph, PyTorch's format for such graphs.
3. Ordinary Python (loops over layers, attribute lookups, if-statements on configuration flags) is executed at this moment, called trace time, and disappears from the graph. A loop over 32 layers, for example, leaves the operations of 32 layers in the graph and no loop.

Two mechanisms make this safe:

- **Guards.** The graph is only valid for what was assumed while tracing: tensor dtypes, devices, shapes (or which dimensions are dynamic), the values of Python flags it branched on. Dynamo records these as guards and checks them on every call. If a guard fails, for example a new sequence length, it traces and compiles again. Frequent recompilation is a common performance bug; marking dimensions as dynamic avoids it.
- **Graph breaks.** Code Dynamo cannot trace, such as a branch on a tensor's *value* (`if loss.item() > 0:`), a print, or a call into an unsupported library, ends the current graph. That code runs in ordinary Python and a new graph starts after it. The program stays correct but fusion cannot cross the break, so a model with many graph breaks gets little speedup. `torch._dynamo.explain` and the compile logs list them.

### The backward pass with AOTAutograd
For training, the backward pass must be compiled too. **AOTAutograd** traces the autograd backward of the captured forward graph ahead of time, giving one joint forward-backward graph. A *partitioner* then splits it into a forward graph and a backward graph.

The split has to settle one question. The backward pass needs some intermediate values of the forward pass. For $$y = e^x$$, for example, the derivative is $$e^x$$ again. For each such value there are two options:

- the forward pass saves the tensor, which costs memory;
- the backward pass computes it again, which costs FLOPs.

The partitioner frames this choice as a min-cut problem: it looks for the place to cut the joint graph in two where the tensors that cross the cut, which are the ones to save, are as small as possible. Cheap pointwise results are often recomputed inside the fused backward kernels instead of being stored. This is [[Activation Checkpointing]] (saving memory by computing activations again) done automatically at the granularity of single ops.

### Code generation with TorchInductor
**TorchInductor** lowers the graphs to kernels. It groups pointwise ops and reductions into fused kernels and emits them as Triton code on GPUs (and C++ with OpenMP on CPUs). Matmuls and convolutions usually go to cuBLAS or cuDNN, while pointwise ops before and after them may be fused into neighbouring kernels. Two modes matter in practice:

- `mode="max-autotune"` also benchmarks Triton matmul templates against the library kernels and picks the fastest for each shape, which takes longer to compile; on a GPU it also turns on CUDA graphs (`"max-autotune-no-cudagraphs"` leaves them off);
- `mode="reduce-overhead"` wraps the compiled code in **CUDA graphs**, below, to cut launch overhead.

Typical results are a modest speedup for large, matmul-dominated training (the matmuls were already fast) and much larger ones for models with many small or elementwise ops. JAX takes the same approach by default: `jax.jit` traces a whole function into XLA's intermediate representation, and the XLA compiler fuses and schedules it, on TPUs as well as GPUs.

## CUDA graphs
Fusion reduces the number of kernels. It cannot remove the ones that remain, and a decoding step of an LLM still runs hundreds of them: for each of 32 layers, matmuls, attention, normalizations and adds.

A **CUDA graph** records a sequence of kernel launches once, with their arguments, and lets you replay the whole sequence with a single launch. The CPU cost of the replay is about that of one launch, and the GPU runs the kernels back to back. In PyTorch you capture with `torch.cuda.graph(g)` around a warm-up call and later call `g.replay()`.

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
<figcaption>Figure 3. Six small kernels of 4 µs each, with 10 µs of CPU time per launch (illustrative numbers). In eager mode each kernel starts only when the CPU has launched it, so the GPU is busy 24 µs out of 64. A CUDA graph launches all six with one replay and the GPU runs them back to back.</figcaption>
</figure>

Figure 4 shows the same pattern in a real PyTorch profiler trace, together with the opposite case, where the kernels are large enough that the CPU stays ahead.

<figure class="nb-fig">
<img src="/assets/img/notebook/kernels-compilers-overhead-trace.png" alt="Two PyTorch profiler timelines. Top: a CPU row of aten::cos calls, each linked by an arrow to a tiny GPU kernel on the row below, with long idle gaps between kernels. Bottom: the same aten::cos calls on the CPU, but the GPU row is filled by long back-to-back elementwise kernels, with arrows pointing far ahead in time." width="680" loading="lazy">
<figcaption>Figure 4. Two profiler traces of repeated <code>torch.cos</code> calls; in each, the upper rows are CPU work (blue: the PyTorch op, pink: the launch) and the bottom row is the GPU. Top, small tensors: each GPU kernel (orange slivers) lasts a few µs and then waits for the next launch, so the GPU is mostly idle, the overhead-bound case of Figure 3. Bottom, large tensors: the kernels are long, the CPU queues launches far ahead of the GPU, and the GPU never waits.
<span class="nb-credit">Source: Horace He (2022), <a href="https://horace.io/brrr_intro.html">Making Deep Learning Go Brrrr From First Principles</a>.</span></figcaption>
</figure>

The price is rigidity. A graph replays exactly what was recorded:

- **Fixed shapes**, since kernel arguments, grid sizes and the choice of kernel are frozen. Servers capture one graph per batch size in a set (for example 1, 2, 4, 8, ...) and pad each batch up to the nearest captured size. vLLM does this for the decoding step.
- **Fixed memory addresses.** Inputs must be copied into the same static buffers before each replay, and outputs are overwritten by the next replay.
- **No CPU work inside**: no Python branching on tensor values, no host-device synchronization, no allocation the graph did not see during capture.

That fits the decoding loop of [[Inference Serving]] almost perfectly: the same small kernels with the same shapes, thousands of times per second.

### Is decoding overhead-bound?
Take batch-1 decoding of a 7B model in bf16 on an A100 80GB. Each step must read all 14 GB of weights, so the GPU time is at least $$14 \text{ GB} / 2.0 \text{ TB/s} = 7$$ ms ([[KV Cache]]). Assume about 15 kernels per layer, 480 for 32 layers. On average each kernel then runs about $$7 \text{ ms} / 480 \approx 15\ \mu\text{s}$$ on the GPU, so at 10 µs per launch the CPU keeps up, barely.

Now take a 1B model with 16 layers. The weights are 2 GB, the step is at least 1 ms, and the 240 kernels average about 4 µs each. The CPU cannot launch 240 kernels in 1 ms at 10 µs each; it needs 2.4 ms, so the step takes at least that and the GPU idles more than half the time. CUDA graphs bring the step back to about the 1 ms set by bandwidth. Smaller models are *more* overhead-bound, not less, which is why serving stacks compile and capture graphs for them first.

## Where to start in practice
1. **Profile before optimizing.** `torch.profiler` (or Nsight Systems) shows a timeline of CPU launches and GPU kernels. Gaps between kernels on the GPU row mean overhead; many short elementwise kernels mean missing fusion; a matmul far below the expected TFLOP/s means bad shapes (dimensions that are not multiples of 64 or so) or the wrong precision.
2. **Try `torch.compile`** on the model or the hot function, check for graph breaks and recompilations, then try `mode="reduce-overhead"` for inference and small batches.
3. **Use library kernels for the hard parts**: fused attention ([[FlashAttention]], through `scaled_dot_product_attention`), fused optimizers, fused cross-entropy.
4. **Write a Triton kernel** only when profiling shows one fusion the compiler misses that matters.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Three elementwise ops (scale, add bias, GELU) run one after another on a bf16 tensor of $$10^9$$ elements on an A100 (2.0 TB/s). How long do they take as three eager kernels, and as one fused kernel?</summary>

Each eager kernel reads and writes the whole tensor, $$4 \times 10^9$$ bytes, so three of them move 12 GB: about 6 ms. The fused kernel reads $$x$$ once and writes the result once, 4 GB: about 2 ms. Same FLOPs, a third of the time, because the time of these ops is their bytes.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A profiler trace shows short kernels on the GPU row with long gaps between them, and the GPU busy about 20% of the time. Would a faster GPU help?</summary>

No. The GPU is waiting for the CPU to launch the next kernel: the step is overhead-bound, and a faster GPU would only make the gaps relatively longer. The fixes reduce the number of launches or make each one do more work: fusion, CUDA graphs (`mode="reduce-overhead"`) or bigger batches ([When does overhead matter?](#when-does-overhead-matter)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The note found batch-1 decoding of a 7B model on an A100 barely keeps ahead of a 10 µs launch cost with 480 kernels. Is the same model on an H100 (3.35 TB/s) overhead-bound?</summary>

Yes. Reading 14 GB of weights takes $$14 / 3.35 \approx 4.2$$ ms, so the 480 kernels average about 8.7 µs each, less than the 10 µs launch. The CPU needs $$480 \times 10\ \mu\text{s} = 4.8$$ ms to launch them all, so the faster memory is wasted unless the step is captured in a CUDA graph.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After wrapping a model in `torch.compile`, most batches are fast but every batch with a new sequence length stalls for seconds. What is happening?</summary>

Dynamo's guards record the shapes the graph was traced with; a new sequence length fails a guard, so the function is traced and compiled again. Mark the dimension as dynamic, or pad sequences to a few fixed lengths, so that one compiled graph serves them all ([Graph capture](#graph-capture-with-torchdynamo)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a server that uses CUDA graphs for decoding capture one graph per batch size (1, 2, 4, 8, ...) and pad each batch up?</summary>

A CUDA graph replays exactly what was recorded, including kernel arguments, grid sizes and the choice of kernel, so its shapes are frozen. A batch of 5 has no graph of its own; padding it to 8 lets the server replay the size-8 graph, which costs some wasted work but far less than launching hundreds of kernels from Python.

</details>

## Learn more
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): compute-, memory- and overhead-bound regimes, operator fusion, and why Python overhead matters, with PyTorch measurements.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the GPU and kernels lectures, and the assignment where you write a Triton kernel for FlashAttention.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): the programming model (grids, blocks, shared memory) and the section on CUDA graphs.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): the GPU architecture and CUDA lectures, for the thread-level model Triton abstracts away.
- Tillet, Kung and Cox, "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations" (MAPL 2019): the original Triton paper and its block-level programming model.
