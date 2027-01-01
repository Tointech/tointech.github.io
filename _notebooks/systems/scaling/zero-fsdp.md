---
title: ZeRO and FSDP
updated: 2027-01-01
order: 6
tags: [scaling, distributed]
aliases: [ZeRO, FSDP, Fully Sharded Data Parallel]
---
> **Why it matters.** Plain [[Data Parallelism|data parallelism]] stores the whole training state, 16 bytes per parameter with mixed-precision Adam, on every GPU: 112 GB for a 7B model, more than any single 80 GB card. ZeRO and its PyTorch implementation FSDP keep the data-parallel computation but store each piece of that state on only one GPU and fetch it just in time. This is how most models from a few billion to tens of billions of parameters are trained today, often with no change to the model code.

**Builds on:** [[Data Parallelism]] · [[Collective Communication]] · [[Mixed-Precision Training]] · [[FLOPs and Memory of a Transformer]]<br>**Leads to:** [[Tensor and Pipeline Parallelism]] · [[Activation Checkpointing]]
{: .nb-path}

## Redundancy in data parallelism
In DDP, $$p$$ GPUs each hold a full copy of the training state. With [[Mixed-Precision Training|mixed-precision]] [[Momentum and Adam|Adam]] and $$N$$ parameters that is ([[FLOPs and Memory of a Transformer#Bytes per parameter|Bytes per parameter]])

$$
\underbrace{2N}_{\text{bf16 weights}} + \underbrace{2N}_{\text{bf16 gradients}} + \underbrace{12N}_{\text{fp32 master copy, Adam } m, v} = 16N \text{ bytes per GPU}.
$$

Across the cluster that is $$16Np$$ bytes to store $$16N$$ bytes of distinct information. Each GPU uses its copy of $$m$$ and $$v$$ once per step, for a cheap elementwise update that every other GPU repeats on identical numbers. **ZeRO** (Zero Redundancy Optimizer, Rajbhandari et al.) removes the redundancy: partition the state into $$p$$ slices, make GPU $$k$$ the only owner of slice $$k$$, and move data over the network only when someone else needs it. The computation stays exactly data parallelism: each GPU still runs the full model on its own part of the batch, and the result is the same SGD or Adam step on the full batch.

### The two collectives it needs
ZeRO is built from two collectives of [[Collective Communication]], the two halves of a ring all-reduce. For a buffer of $$\Psi$$ bytes split into $$p$$ slices:

- **reduce-scatter**: every GPU contributes a full buffer, and GPU $$k$$ receives the *sum* of slice $$k$$ over all GPUs;
- **all-gather**: GPU $$k$$ contributes slice $$k$$, and every GPU receives the full buffer.

With the ring algorithm each sends and receives $$\frac{p-1}{p}\Psi \approx \Psi$$ bytes per GPU, and an all-reduce is exactly a reduce-scatter followed by an all-gather, $$\approx 2\Psi$$. This identity is why the first two stages of ZeRO cost no extra communication.

## Three stages of sharding
Each stage shards one more kind of state. Write $$N$$ for the number of parameters and $$p$$ for the number of data-parallel GPUs.

**Stage 1: shard the optimizer state.** GPU $$k$$ keeps the fp32 master weights and Adam moments only for its $$1/p$$ slice of the parameters. After the backward pass, instead of all-reducing the gradients, the GPUs **reduce-scatter** them: GPU $$k$$ receives the summed (then averaged) gradient of its own slice, which is all it needs to update that slice. An **all-gather** then sends each slice's new bf16 weights to everyone, so all GPUs start the next step with the full weights. Memory per GPU:

$$
M_1 = 2N + 2N + \frac{12N}{p} .
$$

**Stage 2: also shard the gradients.** GPU $$k$$ only ever uses the reduced gradient of its own slice. So during the backward pass, as soon as a bucket of gradients has been reduce-scattered, every GPU can free the parts it does not own. Same communication as stage 1:

$$
M_2 = 2N + \frac{2N + 12N}{p} .
$$

**Stage 3: also shard the weights.** Each GPU keeps only its slice of the weights too. Before a layer runs, an all-gather assembles its full weights, the layer computes, and the gathered copy is freed. The backward pass gathers each layer's weights again, computes its gradients, and reduce-scatters them. Memory per GPU:

$$
M_3 = \frac{2N + 2N + 12N}{p} = \frac{16N}{p} ,
$$

plus the few layers that are gathered at any moment. PyTorch's **FSDP** (Fully Sharded Data Parallel) implements stage 3 by default and can be configured to behave like stage 2.

### The ZeRO paper's example
The ZeRO paper illustrates the stages with a 7.5B-parameter model on 64 GPUs. Plugging $$N = 7.5 \times 10^9$$ and $$p = 64$$ into the formulas:

- DDP: $$16 \cdot 7.5 = 120$$ GB per GPU.
- Stage 1: $$4 \cdot 7.5 + 12 \cdot 7.5 / 64 \approx 30 + 1.4 = 31.4$$ GB.
- Stage 2: $$2 \cdot 7.5 + 14 \cdot 7.5 / 64 \approx 15 + 1.6 = 16.6$$ GB.
- Stage 3: $$16 \cdot 7.5 / 64 \approx 1.9$$ GB.

Stage 1 alone removes three quarters of the memory, because optimizer state is 12 of the 16 bytes. Stage 3 makes the per-GPU state shrink without limit as GPUs are added, so the largest trainable model grows linearly with the cluster.

<figure class="nb-fig">
<img src="/assets/img/notebook/zero-fsdp-stage-memory.png" alt="Diagram with four rows, Baseline, P_os, P_os+g and P_os+g+p, each showing GPU 0, GPU i and GPU N-1 as stacked bars of parameters (blue), gradients (orange) and optimizer states (green). Baseline bars are full on every GPU; in later rows more of each bar is reduced to a thin slice per GPU. Columns on the right give the memory formula and the value for K = 12, 7.5B parameters and 64 GPUs: 120 GB, 31.4 GB, 16.6 GB and 1.9 GB." width="640" loading="lazy">
<figcaption>Figure 1. The three stages for the example above, in the paper's notation (Ψ parameters, K = 12 bytes of optimizer state per parameter, N<sub>d</sub> = 64 GPUs). In the baseline every GPU holds all three kinds of state; P<sub>os</sub> (stage 1), P<sub>os+g</sub> (stage 2) and P<sub>os+g+p</sub> (stage 3) each leave one more of them as a 1/N<sub>d</sub> slice per GPU. The green optimizer state is the biggest block, which is why stage 1 already saves most of the memory.
<span class="nb-credit">Source: Rajbhandari et al. (2020), <a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a>, Fig. 1.</span></figcaption>
</figure>

### A 7B model on one 8-GPU server
For the 7B model, 112 GB of training state, on 8 A100 80GB GPUs:

| strategy | per-GPU state | formula |
|---|---|---|
| DDP | 112 GB | $$16N$$ |
| ZeRO-1 | 38.5 GB | $$4N + 12N/8$$ |
| ZeRO-2 | 26.25 GB | $$2N + 14N/8$$ |
| ZeRO-3 / FSDP | 14 GB | $$16N/8$$ |

DDP does not fit at all. ZeRO-1 fits with about 40 GB left for activations; ZeRO-3 leaves about 65 GB. Activations are not touched by any stage, because each GPU still runs the whole model on its own micro-batch. Those are the job of [[Activation Checkpointing]].

<figure class="nb-fig">
<div class="nb-widget" data-widget="parallelism" data-config='{"params_b":7,"gpus":8,"strategy":"zero3"}'></div>
<figcaption>Try it: a 7B model with mixed-precision Adam. Plain data parallelism keeps all 112 GB of training state on every GPU, so it cannot fit in 80 GB however many GPUs you add. Step through ZeRO-1, 2 and 3 to see the optimizer states, then the gradients, then the weights divided by the number of GPUs, and raise the GPU count to watch ZeRO-3 keep shrinking. The orange activations do not shrink; the checkpointing toggle does that.</figcaption>
</figure>

## What a sharded step costs in communication
Count the bytes each GPU sends per step in units of the bf16 model size $$\Psi = 2N$$, approximating the ring factor $$(p-1)/p$$ by 1:

- **DDP**: one all-reduce of the gradients, $$2\Psi$$.
- **Stages 1 and 2**: a reduce-scatter of the gradients ($$\Psi$$) plus an all-gather of the updated weights ($$\Psi$$), $$2\Psi$$. The same bytes as DDP, so the memory saving is free.
- **Stage 3**: an all-gather of the weights in the forward pass ($$\Psi$$), another in the backward pass ($$\Psi$$), and a reduce-scatter of the gradients ($$\Psi$$), $$3\Psi$$. No all-gather is needed after the optimizer step, since the next forward pass gathers the weights anyway.

So ZeRO-3 moves **1.5×** the bytes of DDP. Worse, its all-gathers sit on the critical path: a layer cannot start until its weights arrive, while DDP's all-reduce only has to finish before the optimizer step. Whether stage 3 is nearly free or painfully slow therefore depends on overlapping those gathers with computation.

## The FSDP schedule
FSDP groups the model's parameters into **units**, usually one per Transformer block plus a root unit for whatever is left (embeddings, the final norm and output layer). The unit is the granularity of everything: a unit's parameters are gathered together, used together, and freed together. One training step then runs:

1. **Forward, unit by unit**: all-gather the unit's weights, run its forward, free the gathered weights (keeping only the local shard).
2. **Backward, unit by unit in reverse**: all-gather the unit's weights again, run its backward to get the full gradients of its parameters, reduce-scatter those gradients so each GPU keeps the averaged gradient of its own shard, then free the gathered weights and full gradients.
3. **Optimizer step**: each GPU updates its own shard with its own gradient shard and its own Adam state. No communication.

Done naively, each all-gather stalls the GPU. FSDP instead **prefetches**: while unit $$i$$ computes, the all-gather for unit $$i+1$$ (in the forward pass) or unit $$i-1$$ (in the backward pass) already runs on a separate CUDA stream. In the backward pass the next unit's all-gather is usually issued before the current unit's reduce-scatter, so the weights needed next are not stuck behind gradient traffic.

<figure class="nb-fig">
<svg viewBox="0 0 620 190" width="620" role="img" aria-label="FSDP schedule for four units: all-gathers prefetched on the communication stream overlap with forward and backward compute; reduce-scatters follow each backward">
<text class="t" x="62" y="55" text-anchor="end">compute</text>
<text class="t" x="62" y="95" text-anchor="end">comm</text>
<rect class="f3" fill-opacity="0.5" x="94.5" y="38" width="36.8" height="24"/>
<rect class="ax thin" x="94.5" y="38" width="36.8" height="24"/>
<text class="ts tc" x="112.9" y="54">F1</text>
<rect class="f3" fill-opacity="0.5" x="131.2" y="38" width="36.8" height="24"/>
<rect class="ax thin" x="131.2" y="38" width="36.8" height="24"/>
<text class="ts tc" x="149.6" y="54">F2</text>
<rect class="f3" fill-opacity="0.5" x="168.0" y="38" width="36.8" height="24"/>
<rect class="ax thin" x="168.0" y="38" width="36.8" height="24"/>
<text class="ts tc" x="186.4" y="54">F3</text>
<rect class="f3" fill-opacity="0.5" x="204.8" y="38" width="36.8" height="24"/>
<rect class="ax thin" x="204.8" y="38" width="36.8" height="24"/>
<text class="ts tc" x="223.1" y="54">F4</text>
<rect class="f3" fill-opacity="0.5" x="266.0" y="38" width="73.5" height="24"/>
<rect class="ax thin" x="266.0" y="38" width="73.5" height="24"/>
<text class="ts tc" x="302.8" y="54">B4</text>
<rect class="f3" fill-opacity="0.5" x="339.5" y="38" width="73.5" height="24"/>
<rect class="ax thin" x="339.5" y="38" width="73.5" height="24"/>
<text class="ts tc" x="376.2" y="54">B3</text>
<rect class="f3" fill-opacity="0.5" x="413.0" y="38" width="73.5" height="24"/>
<rect class="ax thin" x="413.0" y="38" width="73.5" height="24"/>
<text class="ts tc" x="449.8" y="54">B2</text>
<rect class="f3" fill-opacity="0.5" x="486.5" y="38" width="73.5" height="24"/>
<rect class="ax thin" x="486.5" y="38" width="73.5" height="24"/>
<text class="ts tc" x="523.2" y="54">B1</text>
<rect class="fm" fill-opacity="0.5" x="584.5" y="38" width="24.5" height="24"/>
<rect class="ax thin" x="584.5" y="38" width="24.5" height="24"/>
<text class="ts tc" x="596.8" y="54">opt</text>
<rect class="f1" fill-opacity="0.5" x="70.0" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="70.0" y="78" width="24.5" height="24"/>
<text class="ts tc" x="82.2" y="94">AG1</text>
<rect class="f1" fill-opacity="0.5" x="94.5" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="94.5" y="78" width="24.5" height="24"/>
<text class="ts tc" x="106.8" y="94">AG2</text>
<rect class="f1" fill-opacity="0.5" x="131.2" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="131.2" y="78" width="24.5" height="24"/>
<text class="ts tc" x="143.5" y="94">AG3</text>
<rect class="f1" fill-opacity="0.5" x="168.0" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="168.0" y="78" width="24.5" height="24"/>
<text class="ts tc" x="180.2" y="94">AG4</text>
<rect class="f1" fill-opacity="0.5" x="241.5" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="241.5" y="78" width="24.5" height="24"/>
<text class="ts tc" x="253.8" y="94">AG4</text>
<rect class="f1" fill-opacity="0.5" x="266.0" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="266.0" y="78" width="24.5" height="24"/>
<text class="ts tc" x="278.2" y="94">AG3</text>
<rect class="f1" fill-opacity="0.5" x="339.5" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="339.5" y="78" width="24.5" height="24"/>
<text class="ts tc" x="351.8" y="94">AG2</text>
<rect class="f2" fill-opacity="0.5" x="364.0" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="364.0" y="78" width="24.5" height="24"/>
<text class="ts tc" x="376.2" y="94">RS4</text>
<rect class="f1" fill-opacity="0.5" x="413.0" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="413.0" y="78" width="24.5" height="24"/>
<text class="ts tc" x="425.2" y="94">AG1</text>
<rect class="f2" fill-opacity="0.5" x="437.5" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="437.5" y="78" width="24.5" height="24"/>
<text class="ts tc" x="449.8" y="94">RS3</text>
<rect class="f2" fill-opacity="0.5" x="486.5" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="486.5" y="78" width="24.5" height="24"/>
<text class="ts tc" x="498.8" y="94">RS2</text>
<rect class="f2" fill-opacity="0.5" x="560.0" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="560.0" y="78" width="24.5" height="24"/>
<text class="ts tc" x="572.2" y="94">RS1</text>
<line class="cm dash" x1="253.8" y1="26" x2="253.8" y2="112"/>
<text class="ts tc" x="155.8" y="24">forward</text><text class="ts tc" x="425.2" y="24">backward</text>
<line class="ax" x1="70" y1="122" x2="609.0" y2="122"/><text class="ts" x="609.0" y="136" text-anchor="end">time →</text>
<rect class="f3" fill-opacity="0.5" x="20" y="156" width="12" height="12"/><text class="ts" x="36" y="166">compute a unit (F forward, B backward)</text>
<rect class="f1" fill-opacity="0.5" x="272.79999999999995" y="156" width="12" height="12"/><text class="ts" x="288.79999999999995" y="166">AG all-gather weights</text>
<rect class="f2" fill-opacity="0.5" x="430.4" y="156" width="12" height="12"/><text class="ts" x="446.4" y="166">RS reduce-scatter grads</text>
</svg>
<figcaption>Figure 2. The FSDP schedule for a model with four units (schematic, times not to scale). The all-gather (AG) of the next unit runs on the communication stream while the current unit computes, so only the first gather of each pass is exposed. In the backward pass each unit's weights are gathered again, and its gradients are reduce-scattered (RS) as soon as its backward ends. The optimizer step touches only local shards.</figcaption>
</figure>

### When does prefetching hide the gathers?
The next unit's weights must arrive before the current unit has finished computing. Otherwise the GPU waits. Take one Transformer block of a 7B model, about $$2 \times 10^8$$ parameters, on an A100 running at half its peak (156 TFLOP/s) with NVLink at 300 GB/s:

- **Gathering** its bf16 weights moves 0.4 GB, which takes about 1.3 ms.
- **Computing** its forward pass on 4,096 tokens costs $$2 \cdot 2 \times 10^8 \cdot 4{,}096 \approx 1.6 \times 10^{12}$$ FLOPs, which takes about 10.5 ms. The gather is hidden.
- With only 256 tokens the computation takes 0.66 ms. The gather is now the longer of the two, and the GPU waits.

So what matters is how many tokens each GPU processes. The general condition gives the smallest number that is enough. Take one unit with $$n_u$$ parameters and let each GPU process $$b$$ tokens per micro-batch. The forward pass of the unit costs about $$2 n_u b$$ FLOPs ([[FLOPs and Memory of a Transformer#FLOPs of the forward pass|2 FLOPs per parameter per token]]); at peak $$\pi$$ (FLOPs per second) and utilization $$u$$ (the fraction of the peak really reached) that takes

$$
t_{\text{comp}} = \frac{2 n_u b}{u \pi} .
$$

Gathering the unit's bf16 weights moves about $$2 n_u$$ bytes per GPU; at per-GPU link bandwidth $$\beta$$ that takes

$$
t_{\text{comm}} = \frac{2 n_u}{\beta} .
$$

The gather hides behind the previous unit's compute if $$t_{\text{comp}} \ge t_{\text{comm}}$$:

$$
\frac{2 n_u b}{u \pi} \ge \frac{2 n_u}{\beta}
\quad \Longleftrightarrow \quad
b \ge \frac{u \pi}{\beta} .
$$

The unit size cancels: the condition is on **tokens per GPU**, and it is an [[Arithmetic Intensity and the Roofline Model|arithmetic intensity]] condition in disguise. Each gathered weight byte must be used by enough tokens. The backward pass has twice the FLOPs and twice the bytes (a gather and a reduce-scatter), so it gives the same condition.

With an A100's $$\pi \approx 312$$ TFLOP/s and $$u = 0.5$$:

- inside one server over NVLink, $$\beta \approx 300$$ GB/s per direction: $$b \ge 156 \times 10^{12} / 300 \times 10^9 = 520$$ tokens;
- across servers, all eight GPUs of a server need the same weights, so each byte enters the server only once and NVLink passes it on. What counts is the network bandwidth of the whole server ([[Collective Communication#Where the links are fast and slow|Where the links are fast and slow]]). With one 200 Gb/s adapter per GPU that is $$8 \times 25 = 200$$ GB/s: $$b \ge 780$$ tokens. With a single such adapter per server it is 25 GB/s: $$b \ge 6{,}240$$ tokens.

One 4096-token sequence per GPU is plenty inside a node, and across nodes too when every GPU has its own adapter; with one adapter per server you need two. Real collectives stay below these peaks, so leave a margin. Below the threshold FSDP becomes communication-bound, which is a common reason it "scales badly".

### Unit size and peak memory
The unit size does not change the overlap condition, but it sets two other costs. **Memory**: at any moment a GPU holds its shards, the gathered weights of the current and the prefetched unit, and in the backward pass the current unit's full gradients. For a 7B-class block, $$n_u = 12d^2 \approx 2.0 \times 10^8$$ parameters with $$d = 4096$$, a gathered unit is about 0.4 GB in bf16, so the overhead is around 1–1.5 GB on top of the 14 GB of shards. Wrapping the whole model as one unit would gather all 14 GB at once and defeat the purpose. **Latency**: every collective pays a fixed startup cost, so units that are too small (single linear layers) turn the step into hundreds of small collectives. One Transformer block per unit balances the two.

## FSDP in PyTorch
Two generations of the API exist. The original `FullyShardedDataParallel` wrapper, now deprecated, flattens all parameters of a unit into one contiguous `FlatParameter` and shards that buffer evenly, which makes each gather a single large collective. `fully_shard` (often called FSDP2), the one to use in new code, shards each parameter separately along its first dimension as a distributed tensor (DTensor) and still gathers a unit in one collective. This makes per-parameter handling such as freezing some weights, mixing dtypes or saving sharded checkpoints simpler. Both run the schedule above.

Once the process group exists, sharding a model with `fully_shard` takes a few lines, and the training loop stays the same:

```python
import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for block in model.layers:         # one unit per Transformer block
    fully_shard(block, mp_policy=mp)
fully_shard(model, mp_policy=mp)   # root unit: whatever is left
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)   # built last, so it sees only the shards
```

### Sharding strategies
The same machinery covers the whole family:

| strategy | behaves like | memory per GPU |
|---|---|---|
| no sharding | DDP | $$16N$$ |
| shard gradients and optimizer | ZeRO-2 | $$2N + 14N/p$$ |
| full sharding | ZeRO-3 | $$16N/p$$ |
| hybrid sharding | ZeRO-3 inside a group, DDP across groups | $$16N/g$$ |

With `fully_shard`, full sharding is the default (`reshard_after_forward=True` for every unit but the root). Setting `reshard_after_forward=False` keeps the gathered weights until the backward pass, which gives the second row. A 2D device mesh, replicas first and shards second, gives the last.

**Hybrid sharding** (HSDP) uses the network's shape. With full sharding over many servers, every gather crosses the slow network between them. Hybrid sharding keeps the gathers inside one server:

1. Form groups of $$g$$ GPUs, typically one 8-GPU server. The weights are sharded only within the group, so all-gathers stay on NVLink.
2. Across the $$p/g$$ groups the model is replicated, as in DDP. Each GPU all-reduces only the gradients of its own shard with the GPUs holding the same shard in other servers: about $$2\Psi/g$$ bytes per GPU over the slow network.

With full sharding all $$3\Psi$$ cross between servers, still $$3\Psi/g$$ per GPU when the adapters of a server share the load, and two thirds of that are gathers that a layer has to wait for. The price of hybrid sharding is memory: $$16N/g$$ instead of $$16N/p$$.

Figure 3 draws this layout for two 8-GPU servers.

<figure class="nb-fig">
<img src="/assets/img/notebook/zero-fsdp-hybrid-sharding.svg" alt="A FlatParameter split into eight shards numbered 0 to 7. Below, sixteen GPUs, ranks 0 to 15, in two rows of eight. Each row is a sharding group (pink); rank 0 to 7 hold shards 0 to 7, and ranks 8 to 15 also hold shards 0 to 7. Each column, such as ranks 0 and 8, is a replication group (blue) holding the same shard." width="560" loading="lazy">
<figcaption>Figure 3. Hybrid sharding on 16 GPUs with groups of g = 8. Each row (a sharding group, typically one server) splits the flattened parameters into 8 shards, one per GPU, and all-gathers them over NVLink. Each column (a replication group) holds the same shard on different servers, so the gradients of that shard are all-reduced only between the two GPUs in the column.
<span class="nb-credit">Source: Zhao et al. (2023), <a href="https://arxiv.org/abs/2304.11277">PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel</a>, Fig. 4. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

### Mixed precision inside FSDP
FSDP usually keeps each shard of the parameters in fp32, casts it to bf16 *before* the all-gather (so the gather moves 2 bytes per parameter, not 4), runs the forward and backward in bf16, and reduce-scatters the gradients in bf16 or fp32. The sharded gradient and the Adam moments live in fp32. Bookkeeping per parameter: fp32 shard 4, fp32 gradient shard 4, Adam $$m$$ and $$v$$ 8, still 16 bytes divided by $$p$$, with the bf16 copies existing only while a unit is gathered.

### Things that break
- **Touching parameters outside forward.** Between units the parameters are only shards. Code that reads a weight directly, for example tied input and output embeddings that live in different units, or a custom norm computed on a weight, must run inside the unit that owns it or gather it explicitly.
- **Checkpoints.** Gathering the whole model in one `state_dict()`, the default of the old wrapper, can run a GPU out of memory. Large runs save *sharded* checkpoints, each rank writing its own slice, and reshard on load if the GPU count changes. With `fully_shard`, `state_dict()` returns only the local shards, and `torch.distributed.checkpoint` saves and reloads them.
- **Gradient clipping.** The global gradient norm needs a sum of squares over all shards, so it is an all-reduce of one number per GPU. Clipping each shard locally would give a different update on each rank. `torch.nn.utils.clip_grad_norm_` handles this for `fully_shard` models; the old wrapper needs its own `clip_grad_norm_` method.

## CPU and NVMe offload
When even $$16N/p$$ is too much, or there are few GPUs, ZeRO-Offload moves the optimizer state and the optimizer step to the CPU. Each step the GPUs send their gradient shards to host memory over PCIe, the CPU runs Adam on the fp32 state, and the updated bf16 weights come back. The GPU then holds only bf16 weights (sharded or not) and activations.

Whether this is affordable is again a bandwidth question. Take the 7B model and PCIe 4.0 x16 at about 32 GB/s ([[Memory Hierarchy and Bandwidth]]).

**ZeRO-3 on 8 GPUs.** Each GPU's gradient shard is $$2N / 8 = 1.75$$ GB. It takes about 55 ms down and as long back up, against a step of several seconds when each GPU processes a few 4096-token sequences. That is affordable, especially since the transfers overlap with the backward pass. The CPU Adam step itself is limited by host memory bandwidth, since it reads and writes the 12 bytes per parameter of state.

**One GPU and no sharding.** The transfer is the full 14 GB each way, about 0.44 s per direction, and the CPU update of 84 GB of state dominates.

That is why offload is the tool for fine-tuning a large model on a small machine, not for large clusters. ZeRO-Infinity extends the same idea to NVMe SSDs for models whose state does not fit in host memory either.

<figure class="nb-fig">
<img src="/assets/img/notebook/zero-fsdp-offload-dataflow.png" alt="Left: a dataflow graph of one training step with nodes FWD, BWD, param update and float2half, and data nodes for 16-bit activations, parameters and gradients and 32-bit parameters, momentum and variance, with edges labelled 2M, 4M and 12M. Right: the same graph split into a GPU part holding a FWD-BWD super node and a CPU part holding an update super node with the 32-bit state, connected by a 2M gradient edge down and a 2M parameter edge up." width="640" loading="lazy">
<figcaption>Figure 4. Where ZeRO-Offload cuts the training step, for a model with M parameters. Left: the dataflow of one step, with each edge labelled by its size in bytes. Right: forward and backward stay on the GPU; the fp32 parameters, momentum and variance and the update stay on the CPU. Only the 16-bit gradients (2M bytes) go down over PCIe and the 16-bit parameters (2M bytes) come back up; the 12M-byte traffic of the optimizer state never crosses the bus.
<span class="nb-credit">Source: Ren et al. (2021), <a href="https://arxiv.org/abs/2101.06840">ZeRO-Offload: Democratizing Billion-Scale Model Training</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

## When to add tensor parallelism
FSDP alone takes most runs a long way. Three things eventually force a second dimension of parallelism, **tensor parallelism**: cutting each weight matrix into $$t$$ pieces, so that $$t$$ GPUs compute every layer together on the same tokens. The next note explains how ([[Tensor and Pipeline Parallelism]]); here only the reasons matter.

**The global batch.** Data parallelism cannot split a sequence, so every GPU processes at least one. On 4,096 GPUs with 4096-token sequences that is about 17M tokens per step, five times what the gathers need and often beyond the batch size at which more data per step still speeds up training. With tensor parallelism of degree $$t$$, $$t$$ GPUs share one micro-batch, so the smallest global batch is $$t$$ times smaller.

It does not make the gathers any easier to hide. Each GPU gathers only a $$1/t$$ slice of every matrix, but does only $$1/t$$ of the FLOPs, so a server still needs its $$8 \times 780 = 6{,}240$$ tokens. With $$t = 8$$ that is two sequences per server instead of eight, about 4M tokens per step on the 4,096 GPUs.

**Activations.** FSDP shards state, not activations. Every GPU stores the activations of its own micro-batch for every layer, about 18 GB for one 4096-token sequence of a 7B model without recomputation. Tensor parallelism (with sequence parallelism) divides most of them by $$t$$; checkpointing trades them for compute.

**One layer must fit and be fast.** FSDP gathers a whole unit on every GPU and runs it there. For a 70B model with 80 layers, a block is about 0.9B parameters, 1.75 GB gathered in bf16: still fine. But per-GPU compute per layer does not shrink as GPUs are added, so at some point the only way to make each step faster is to split the layers themselves.

The common recipe for large dense models is therefore 2D: tensor parallelism of degree 8 inside each server, where its per-layer all-reduces run on NVLink, and FSDP (or ZeRO-1, with pipeline parallelism) across servers. For example, a 70B model on 64 GPUs with FSDP alone has $$16 \cdot 70 / 64 = 17.5$$ GB of state per GPU, which fits, but needs at least one sequence per GPU, 64 per step; with $$t = 8$$, two sequences per server are enough to hide the cross-node gathers, 16 per step.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Redo the prefetch condition for H100s (989 TFLOP/s, $$u = 0.5$$): how many tokens per GPU hide the gathers over 450 GB/s NVLink, and across 8-GPU servers with one 400 Gb/s network adapter per GPU?</summary>

$$b \ge u\pi/\beta$$: $$4.9 \times 10^{14} / 4.5 \times 10^{11} \approx 1{,}100$$ tokens inside a server. Across servers the eight adapters share the gathered bytes, so $$\beta = 8 \times 50 = 400$$ GB/s (400 Gb/s is 50 GB/s) and $$4.9 \times 10^{14} / 4 \times 10^{11} \approx 1{,}200$$ tokens. Compute grew faster than the links, so a faster GPU needs more tokens per GPU, not fewer ([When does prefetching hide the gathers?](#when-does-prefetching-hide-the-gathers)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">ZeRO stages 1 and 2 cut memory several-fold. Why do they send no more bytes than DDP?</summary>

An all-reduce is exactly a reduce-scatter followed by an all-gather. DDP's gradient all-reduce is replaced by a reduce-scatter of the gradients (each GPU gets the summed gradient of the slice it updates) and an all-gather of the updated weights: the same two halves, about $$2\Psi$$ in all. Only stage 3, which also gathers the weights before each layer in both passes, costs more, about $$3\Psi$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">To keep things simple, someone wraps the whole 7B model as one FSDP unit. What goes wrong?</summary>

The unit is what gets gathered, so every GPU would gather all 14 GB of bf16 weights at once, losing the memory saving of stage 3, and with a single unit there is no next unit whose gather can overlap with compute. One Transformer block per unit keeps the overhead to about 1–1.5 GB and lets prefetching hide the gathers ([Unit size and peak memory](#unit-size-and-peak-memory)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A 7B model trains on 8 servers of 8 GPUs. Compare full sharding over all 64 GPUs with hybrid sharding in groups of 8: state per GPU, and bytes per GPU over the slow network.</summary>

Full sharding: $$112 / 64 = 1.75$$ GB of state, but all three collectives span the servers. Each server moves about $$3\Psi \approx 42$$ GB per step over the network, 5.3 GB per GPU if its eight adapters share the load, and two thirds of that are gathers that a layer has to wait for. Hybrid sharding: $$16N/8 = 14$$ GB of state, with the gathers on NVLink and only about $$2\Psi/8 = 3.5$$ GB per GPU over the network, all of it gradients that no layer waits for. With 80 GB GPUs the extra memory is cheap, and the slow link is off the critical path ([Sharding strategies](#sharding-strategies)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Under FSDP, a colleague clips gradients by computing the norm of each GPU's local gradient shard. Why is that wrong?</summary>

The clipping threshold applies to the norm of the whole gradient. Each rank would see only its own shard's norm and scale its shard by a different factor, so the update would no longer be the clipped full gradient. The global norm needs the sum of squares over all shards, an all-reduce of one number per GPU ([Things that break](#things-that-break)).

</details>

## Learn more
- [ZeRO paper (Rajbhandari et al.)](https://arxiv.org/abs/1910.02054): the memory breakdown, the three stages ($$P_{os}$$, $$P_{os+g}$$, $$P_{os+g+p}$$) and their communication analysis.
- [PyTorch FSDP paper (Zhao et al.)](https://arxiv.org/abs/2304.11277): units, the flat-parameter design, prefetching, hybrid sharding and measured scaling.
- [ZeRO-Offload paper (Ren et al.)](https://arxiv.org/abs/2101.06840): what to move to the CPU and why the optimizer step is the right piece.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the ZeRO sections, with diagrams of each stage and measured throughput.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapter on parallelizing training, which derives when FSDP is compute-bound from the same roofline argument as above, and the chapter on GPUs, which repeats it for H100 clusters.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the parallelism lectures, and the assignment where you implement DDP and optimizer-state sharding.
