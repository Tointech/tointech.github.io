---
title: Data Parallelism
status: leaf
updated: 2026-12-06
order: 3
tags: [scaling, distributed]
aliases: [DDP, FSDP, ZeRO]
---
> **Why it matters.** The simplest way to train on many GPUs is to give each one a copy of the model and a different slice of the batch, then average the gradients. Data parallelism is how almost every large run gets its throughput, and its sharded form (ZeRO / FSDP) is how a model whose 16 bytes per parameter of training state exceeds one GPU still trains, without changing a line of the model code.

**Builds on:** [[Stochastic Gradient Descent]] · [[Mixed-Precision Training]] · [[Memory Hierarchy and Bandwidth]] · [[FLOPs and Memory of a Transformer]]<br>**Leads to:** [[Model Parallelism]] · [[Collective Communication]]
{: .nb-path}

## Splitting the batch, not the model
Training a 7B model on $$2 \times 10^{12}$$ tokens takes about $$8.4 \times 10^{22}$$ FLOPs ([[FLOPs and Memory of a Transformer#A 7B model by hand|A 7B model by hand]]): about 7,800 days on one A100 at a realistic 40% utilization. The only way to finish in a week is to use about a thousand GPUs at once. The question is how to divide the work.

The easiest thing to divide is the data. A [[Stochastic Gradient Descent|Mini-batch]] gradient is an average over examples, and averages split cleanly. So: put a full copy of the model on each of $$p$$ GPUs, give each a different $$B/p$$ examples of the batch, let each compute a gradient on its own examples, average the $$p$$ gradients, and have every GPU apply the same update. That is **data parallelism**, and in PyTorch it is `DistributedDataParallel` (DDP).

### Why the averaged gradient is exactly the big-batch gradient
Let the mini-batch loss be the mean of per-example losses $$\ell_i(\theta)$$ over a batch of size $$B$$:

$$
L(\theta) = \frac{1}{B} \sum_{i=1}^{B} \ell_i(\theta) .
$$

Split the batch into $$p$$ shards $$S_1, \dots, S_p$$ of $$B/p$$ examples each, and let GPU $$k$$ compute the mean loss on its shard:

$$
L_k(\theta) = \frac{p}{B} \sum_{i \in S_k} \ell_i(\theta) .
$$

The full loss is the mean of the shard losses:

$$
\frac{1}{p} \sum_{k=1}^{p} L_k(\theta) = \frac{1}{p} \cdot \frac{p}{B} \sum_{k=1}^{p} \sum_{i \in S_k} \ell_i(\theta) = \frac{1}{B} \sum_{i=1}^{B} \ell_i(\theta) = L(\theta) .
$$

The gradient is linear, so the same holds for gradients:

$$
\nabla L(\theta) = \frac{1}{p} \sum_{k=1}^{p} \nabla L_k(\theta) .
$$

So $$p$$ GPUs each doing a small batch, followed by an average, perform **one SGD (or Adam) step on the full batch $$B$$**, up to floating-point rounding in the order of summation. Nothing about the optimization changes; only the wall-clock time does.

Two details break this equality if you are careless:

- **Unequal shard sizes.** In language modelling the loss is often a mean over *tokens*, and with padding or packing the shards may contain different numbers of real tokens $$n_k$$. The mean of per-GPU means is then not the global token mean. The fix is to all-reduce the sums and the counts separately (or weight each $$L_k$$ by $$n_k / \sum_j n_j$$).
- **Per-batch statistics.** [[Initialization and Normalization|Batch Normalization]] computes statistics over each GPU's local batch, so DDP silently trains with smaller BN batches unless you synchronize them (`SyncBatchNorm`). Layer normalization, used by Transformers, has no such issue.

## One DDP training step
1. **Start identical.** At startup, rank 0 broadcasts its initial weights so every replica begins with the same $$\theta$$.
2. **Forward and backward** on the local shard of the batch, independently on each GPU.
3. **All-reduce** the gradients: afterwards every GPU holds $$\frac{1}{p} \sum_k \nabla L_k$$.
4. **Optimizer step** on every GPU with the same gradient. The replicas stay identical without ever sending weights again.

Step 3 is the only communication. Its operation, the **all-reduce**, sums a buffer across all GPUs and leaves the result on every one; it is the subject of [[Collective Communication]].

### The cost of the all-reduce
With the ring algorithm, each GPU sends and receives about

$$
2 \, \frac{p - 1}{p} \, \times \text{(gradient bytes)}
$$

per step ([[Collective Communication]] derives this). The factor approaches 2 as $$p$$ grows, so the traffic per GPU barely depends on the number of GPUs. That is what makes data parallelism scale.

For a 7B model with bf16 gradients (14 GB) on 8 GPUs:

$$
2 \cdot \frac{7}{8} \cdot 14\ \text{GB} = 24.5\ \text{GB per GPU per step}.
$$

Over NVLink within one A100 server (about 300 GB/s in each direction per GPU) that is at least about 80 ms. Compare the compute: if each GPU processes 4 sequences of 4096 tokens, the step costs $$6 \cdot 7 \times 10^9 \cdot 16{,}384 \approx 6.9 \times 10^{14}$$ FLOPs per GPU, about 5.5 s at 40% of 312 TFLOP/s. Communication is about 1.5% of the step even if nothing overlaps. Between servers the link is roughly ten times slower, which is where the next trick matters.

### Overlapping communication with the backward pass
The backward pass produces gradients layer by layer, from the last layer to the first. The gradient of the last layer is final long before the first layer's gradient exists. DDP exploits this: it groups parameters into **buckets** (25 MB by default in PyTorch) in reverse order and launches the all-reduce of a bucket as soon as all of its gradients are ready, while the backward pass keeps computing earlier layers. Bucketing balances two costs: one all-reduce per tensor would pay the fixed latency of a collective thousands of times, while one all-reduce for everything could only start after the backward pass ends.

With enough compute per step, all communication except the last bucket hides behind the backward pass. **Gradient accumulation** helps in the same direction: run several micro-batches, accumulate their gradients locally (in PyTorch, inside `no_sync()`), and all-reduce once. Compute per step grows, communication does not.

## Where the memory goes
Data parallelism divides the *compute*, but not the *memory*: every GPU holds the full model. With [[Mixed-Precision Training|mixed-precision]] [[Momentum and Adam|Adam]] that is 16 bytes per parameter ([[FLOPs and Memory of a Transformer#Bytes per parameter|Bytes per parameter]]):

$$
\underbrace{2N}_{\text{bf16 weights}} + \underbrace{2N}_{\text{bf16 gradients}} + \underbrace{4N + 4N + 4N}_{\text{fp32 master copy, Adam } m, v} = 16N \text{ bytes}.
$$

For $$N = 7 \times 10^9$$ that is 112 GB, more than an 80 GB GPU, before a single activation. Adding GPUs does not help: each of the 8 or 1,000 replicas still needs 112 GB. And it is wasteful. All $$p$$ GPUs hold identical copies of the optimizer state, and each GPU's copy of $$m$$ and $$v$$ for a given parameter is used for one small elementwise update per step.

## ZeRO: shard what is redundant
The ZeRO idea (Zero Redundancy Optimizer) is to keep the data-parallel computation but store each piece of training state on only one GPU, fetching it when needed. It comes in three stages, each sharding one more kind of state across the $$p$$ GPUs.

<figure class="nb-fig">
<svg viewBox="0 0 640 300" width="640" role="img" aria-label="Data parallelism on four GPUs: each holds a full copy of weights, gradients and optimizer state; with ZeRO-3 each holds one quarter">
<text class="tb" x="10" y="18">DDP: every GPU holds a full copy (W, G, Adam state)</text>
<rect class="ax" x="10" y="28" width="147" height="92" rx="5"/>
<text class="ts" x="16" y="43">GPU 0 · data shard 0</text>
<text class="ts" x="16" y="63">W</text>
<rect class="f1" fill-opacity="0.75" x="50" y="52" width="100" height="14"/>
<text class="ts" x="16" y="83">G</text>
<rect class="f1" fill-opacity="0.35" x="50" y="72" width="100" height="14"/>
<text class="ts" x="16" y="103">Adam</text>
<rect class="f3" fill-opacity="0.5" x="50" y="92" width="100" height="14"/>
<text class="ts" x="16" y="114">16N bytes</text>
<rect class="ax" x="167" y="28" width="147" height="92" rx="5"/>
<text class="ts" x="173" y="43">GPU 1 · data shard 1</text>
<text class="ts" x="173" y="63">W</text>
<rect class="f1" fill-opacity="0.75" x="207" y="52" width="100" height="14"/>
<text class="ts" x="173" y="83">G</text>
<rect class="f1" fill-opacity="0.35" x="207" y="72" width="100" height="14"/>
<text class="ts" x="173" y="103">Adam</text>
<rect class="f3" fill-opacity="0.5" x="207" y="92" width="100" height="14"/>
<text class="ts" x="173" y="114">16N bytes</text>
<rect class="ax" x="324" y="28" width="147" height="92" rx="5"/>
<text class="ts" x="330" y="43">GPU 2 · data shard 2</text>
<text class="ts" x="330" y="63">W</text>
<rect class="f1" fill-opacity="0.75" x="364" y="52" width="100" height="14"/>
<text class="ts" x="330" y="83">G</text>
<rect class="f1" fill-opacity="0.35" x="364" y="72" width="100" height="14"/>
<text class="ts" x="330" y="103">Adam</text>
<rect class="f3" fill-opacity="0.5" x="364" y="92" width="100" height="14"/>
<text class="ts" x="330" y="114">16N bytes</text>
<rect class="ax" x="481" y="28" width="147" height="92" rx="5"/>
<text class="ts" x="487" y="43">GPU 3 · data shard 3</text>
<text class="ts" x="487" y="63">W</text>
<rect class="f1" fill-opacity="0.75" x="521" y="52" width="100" height="14"/>
<text class="ts" x="487" y="83">G</text>
<rect class="f1" fill-opacity="0.35" x="521" y="72" width="100" height="14"/>
<text class="ts" x="487" y="103">Adam</text>
<rect class="f3" fill-opacity="0.5" x="521" y="92" width="100" height="14"/>
<text class="ts" x="487" y="114">16N bytes</text>
<line class="c2 thick" x1="158" y1="74" x2="165" y2="74"/>
<polygon class="f2" points="167,74 162,70 162,78"/>
<line class="c2 thick" x1="315" y1="74" x2="322" y2="74"/>
<polygon class="f2" points="324,74 319,70 319,78"/>
<line class="c2 thick" x1="472" y1="74" x2="479" y2="74"/>
<polygon class="f2" points="481,74 476,70 476,78"/>
<path class="c2 dash" d="M598,121 L598,128 L42,128 L42,121"/>
<polygon class="f2" points="42,120 38,126 46,126"/>
<text class="ts tc" x="320" y="142">ring all-reduce of the gradients G after every backward pass</text>
<text class="tb" x="10" y="165">ZeRO-3 / FSDP: each GPU keeps one quarter of each</text>
<rect class="ax" x="10" y="175" width="147" height="92" rx="5"/>
<text class="ts" x="16" y="190">GPU 0 · data shard 0</text>
<text class="ts" x="16" y="210">W</text>
<rect class="fm" x="50" y="199" width="100" height="14"/>
<rect class="f1" fill-opacity="0.75" x="50.0" y="199" width="25.0" height="14"/>
<text class="ts" x="16" y="230">G</text>
<rect class="fm" x="50" y="219" width="100" height="14"/>
<rect class="f1" fill-opacity="0.35" x="50.0" y="219" width="25.0" height="14"/>
<text class="ts" x="16" y="250">Adam</text>
<rect class="fm" x="50" y="239" width="100" height="14"/>
<rect class="f3" fill-opacity="0.5" x="50.0" y="239" width="25.0" height="14"/>
<text class="ts" x="16" y="261">16N/4 bytes</text>
<rect class="ax" x="167" y="175" width="147" height="92" rx="5"/>
<text class="ts" x="173" y="190">GPU 1 · data shard 1</text>
<text class="ts" x="173" y="210">W</text>
<rect class="fm" x="207" y="199" width="100" height="14"/>
<rect class="f1" fill-opacity="0.75" x="232.0" y="199" width="25.0" height="14"/>
<text class="ts" x="173" y="230">G</text>
<rect class="fm" x="207" y="219" width="100" height="14"/>
<rect class="f1" fill-opacity="0.35" x="232.0" y="219" width="25.0" height="14"/>
<text class="ts" x="173" y="250">Adam</text>
<rect class="fm" x="207" y="239" width="100" height="14"/>
<rect class="f3" fill-opacity="0.5" x="232.0" y="239" width="25.0" height="14"/>
<text class="ts" x="173" y="261">16N/4 bytes</text>
<rect class="ax" x="324" y="175" width="147" height="92" rx="5"/>
<text class="ts" x="330" y="190">GPU 2 · data shard 2</text>
<text class="ts" x="330" y="210">W</text>
<rect class="fm" x="364" y="199" width="100" height="14"/>
<rect class="f1" fill-opacity="0.75" x="414.0" y="199" width="25.0" height="14"/>
<text class="ts" x="330" y="230">G</text>
<rect class="fm" x="364" y="219" width="100" height="14"/>
<rect class="f1" fill-opacity="0.35" x="414.0" y="219" width="25.0" height="14"/>
<text class="ts" x="330" y="250">Adam</text>
<rect class="fm" x="364" y="239" width="100" height="14"/>
<rect class="f3" fill-opacity="0.5" x="414.0" y="239" width="25.0" height="14"/>
<text class="ts" x="330" y="261">16N/4 bytes</text>
<rect class="ax" x="481" y="175" width="147" height="92" rx="5"/>
<text class="ts" x="487" y="190">GPU 3 · data shard 3</text>
<text class="ts" x="487" y="210">W</text>
<rect class="fm" x="521" y="199" width="100" height="14"/>
<rect class="f1" fill-opacity="0.75" x="596.0" y="199" width="25.0" height="14"/>
<text class="ts" x="487" y="230">G</text>
<rect class="fm" x="521" y="219" width="100" height="14"/>
<rect class="f1" fill-opacity="0.35" x="596.0" y="219" width="25.0" height="14"/>
<text class="ts" x="487" y="250">Adam</text>
<rect class="fm" x="521" y="239" width="100" height="14"/>
<rect class="f3" fill-opacity="0.5" x="596.0" y="239" width="25.0" height="14"/>
<text class="ts" x="487" y="261">16N/4 bytes</text>
</svg>
<figcaption>Figure 1. Four-way data parallelism. Top: in DDP every GPU holds the full weights W, gradients G and Adam state (16N bytes) and works on its own shard of the batch; a ring all-reduce averages G. Bottom: with ZeRO-3 (FSDP) GPU k owns only the k-th quarter of each, 16N/4 bytes, and the full weights of a layer exist only briefly while that layer runs.</figcaption>
</figure>

**Stage 1: shard the optimizer state.** GPU $$k$$ keeps the fp32 master weights and Adam moments only for its $$1/p$$ slice of the parameters. After the backward pass, instead of an all-reduce, the GPUs do a **reduce-scatter**: GPU $$k$$ receives only the summed gradient of its own slice. It updates its slice, and an **all-gather** sends the new bf16 weights of each slice to everyone. A reduce-scatter followed by an all-gather moves exactly the same bytes as an all-reduce (that is how a ring all-reduce works), so stage 1 is free in communication. Memory per GPU:

$$
2N + 2N + \frac{12N}{p} .
$$

**Stage 2: also shard the gradients.** Since GPU $$k$$ only needs the reduced gradient of its slice, it can drop the rest as soon as each bucket is reduce-scattered. Still the same communication:

$$
2N + \frac{2N + 12N}{p} .
$$

**Stage 3: also shard the weights.** Each GPU keeps only its slice of the bf16 weights too. Before a layer runs, an **all-gather** assembles its full weights, the layer computes, and the gathered copy is freed. The backward pass gathers each layer's weights again, then reduce-scatters its gradients. Memory per GPU:

$$
\frac{2N + 2N + 12N}{p} = \frac{16N}{p} .
$$

PyTorch's **FSDP** (Fully Sharded Data Parallel) implements stage 3 (its sharding strategies also offer the stage-2 behaviour).

### ZeRO's own example
The ZeRO paper illustrates the stages with a 7.5B model on 64 GPUs. Plugging $$N = 7.5 \times 10^9$$, $$p = 64$$ into the formulas:

- DDP: $$16 \cdot 7.5 = 120$$ GB per GPU.
- Stage 1: $$4 \cdot 7.5 + 12 \cdot 7.5 / 64 \approx 30 + 1.4 = 31.4$$ GB.
- Stage 2: $$2 \cdot 7.5 + 14 \cdot 7.5 / 64 \approx 15 + 1.6 = 16.6$$ GB.
- Stage 3: $$16 \cdot 7.5 / 64 \approx 1.9$$ GB.

Stages 1 and 2 remove most of the memory for free, because optimizer state is three quarters of the total. Stage 3 removes the rest, at a price.

### What stage 3 costs
Count the traffic per step, in units of the bf16 model size $$\Psi = 2N$$ bytes, and approximate the ring factor $$2(p-1)/p \approx 2$$:

- DDP and stages 1–2: one all-reduce of the gradients, that is a reduce-scatter plus an all-gather, $$\approx 2\Psi$$ per GPU.
- Stage 3: all-gather the weights in the forward pass ($$\Psi$$), again in the backward pass ($$\Psi$$), reduce-scatter the gradients ($$\Psi$$): $$3\Psi$$.

So ZeRO-3 moves **1.5×** the bytes of DDP, and, worse, the weight all-gathers sit on the critical path: a layer cannot start until its weights arrive. Implementations prefetch the next layer's weights while the current one computes, which hides the gathers when there is enough compute per layer, that is, a large enough batch per GPU.

### A 7B model on 8 GPUs
Take the 7B model, 112 GB of training state, on one 8-GPU A100 server:

| strategy | per-GPU state | formula |
|---|---|---|
| DDP | 112 GB | $$16N$$ |
| ZeRO-1 | 38.5 GB | $$4N + 12N/8$$ |
| ZeRO-2 | 26.25 GB | $$2N + 14N/8$$ |
| ZeRO-3 / FSDP | 14 GB | $$16N/8$$ |

DDP does not fit on an 80 GB card at all. ZeRO-1 does, with about 40 GB left for activations; ZeRO-3 leaves about 65 GB. On top comes activation memory, which no stage of ZeRO touches.

<figure class="nb-fig">
<div class="nb-widget" data-widget="parallelism" data-config='{"params_b":7,"gpus":8,"strategy":"zero3"}'></div>
<figcaption>Try it: a 7B model with mixed-precision Adam. Plain data parallelism keeps all 112 GB of training state on every GPU, so it cannot fit in 80 GB however many GPUs you add; step through ZeRO-1, 2 and 3 to see the optimizer states, then gradients, then weights divided by the number of GPUs. Activations do not shrink: try activation checkpointing for that.</figcaption>
</figure>

## The limits of data parallelism
**Activations are not sharded.** Each GPU runs the full model on its own micro-batch, so it stores that micro-batch's activations for every layer, about 18 GB for one 4096-token sequence of a 7B model ([[FLOPs and Memory of a Transformer#Activation memory|Activation memory]]). ZeRO cannot reduce this. The tools are smaller micro-batches with gradient accumulation, and **activation checkpointing**, which stores only each layer's input and recomputes the rest in the backward pass at the cost of about one extra forward pass (roughly a third more compute).

**The global batch grows with $$p$$.** The batch per optimizer step is

$$
B = p \times (\text{micro-batch per GPU}) \times (\text{accumulation steps}) .
$$

With 1,024 GPUs and even one 4096-token sequence each, $$B$$ is already 4M tokens. Larger batches give less noisy gradients, but beyond some size (the *critical batch size*, which depends on the task and grows during training) they stop reducing the number of steps needed, so extra GPUs buy no extra speed. The learning rate and warmup usually have to be retuned when $$B$$ changes ([[Stochastic Gradient Descent]]).

**Communication across nodes.** Within a server, NVLink makes the all-reduce cheap. Between servers it crosses the network, roughly an order of magnitude slower per GPU. Big runs therefore often use *hybrid* sharding: ZeRO-3 inside a node, where all-gathers are fast, and plain replication across nodes, where only gradients are exchanged.

**One layer must still fit.** ZeRO-3 gathers a whole layer's weights on every GPU, and every GPU computes every layer for its own examples. When single matmuls get too big or too slow for one GPU, the model itself must be split, which is [[Tensor and Pipeline Parallelism]]. In practice the three are combined, with data parallelism as the outermost dimension because it communicates least often.

## Learn more
- [ZeRO paper (Rajbhandari et al.)](https://arxiv.org/abs/1910.02054): the memory breakdown and the three sharding stages, with their communication costs.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the data parallelism and ZeRO sections, with diagrams and measured throughput.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on collectives (all-reduce, all-gather, reduce-scatter) and on parallelizing training.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lectures on parallelism, where you implement DDP and optimizer-state sharding yourself.
