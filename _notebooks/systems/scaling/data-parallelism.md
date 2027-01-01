---
title: Data Parallelism
updated: 2027-01-01
order: 5
tags: [scaling, distributed]
aliases: [DDP]
---
> **Why it matters.** The simplest way to train on many GPUs is to give each one a copy of the model and a different slice of the batch, then average the gradients. Data parallelism is how almost every large run gets its throughput, and its sharded form (ZeRO / FSDP) is how a model whose 16 bytes per parameter of training state exceeds one GPU still trains, without changing a line of the model code.

**Builds on:** [[Stochastic Gradient Descent]] · [[Mixed-Precision Training]] · [[Memory Hierarchy and Bandwidth]] · [[FLOPs and Memory of a Transformer]]<br>**Leads to:** [[ZeRO and FSDP]] · [[Activation Checkpointing]] · [[Model Parallelism]] · [[Collective Communication]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## Splitting the batch
Training a 7B model on $$2 \times 10^{12}$$ tokens takes about $$8.4 \times 10^{22}$$ FLOPs ([[FLOPs and Memory of a Transformer#A 7B model by hand|A 7B model by hand]]): about 7,800 days on one A100 at a realistic 40% utilization. The only way to finish in a week is to use about a thousand GPUs at once. The question is how to divide the work.

The easiest thing to divide is the data. A [[Stochastic Gradient Descent|Mini-batch]] gradient is an average over examples, and averages split cleanly. So: put a full copy of the model on each of $$p$$ GPUs, give each a different $$B/p$$ examples of the batch, let each compute a gradient on its own examples, average the $$p$$ gradients, and have every GPU apply the same update. That is **data parallelism**, and in PyTorch it is `DistributedDataParallel` (DDP).

### Why the averaged gradient is exactly the big-batch gradient
Take a batch of 4 examples whose gradients for some weight are 1, 3, 5 and 7. One GPU with the whole batch would average them: $$(1 + 3 + 5 + 7)/4 = 4$$. Two GPUs split the batch. The first averages 1 and 3 and gets 2; the second averages 5 and 7 and gets 6. The average of 2 and 6 is 4 again.

This holds in general. Let the mini-batch loss be the mean of per-example losses $$\ell_i(\theta)$$ over a batch of size $$B$$:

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

- **Unequal shard sizes.** Suppose the first GPU above had only the example with gradient 1, and the second had 3, 5 and 7. Their means are 1 and 5, and the average of those is 3, not 4. In language modelling this happens easily: the loss is often a mean over *tokens*, and with padding or packing the shards may contain different numbers of real tokens $$n_k$$. The fix is to all-reduce the sums and the counts separately, or to multiply each $$L_k$$ by $$p \, n_k / \sum_j n_j$$ before the backward pass. (The factor $$p$$ is needed because DDP still divides the summed gradients by $$p$$.) In the example the factors are $$2 \cdot 1/4 = 0.5$$ and $$2 \cdot 3/4 = 1.5$$, and $$(0.5 \cdot 1 + 1.5 \cdot 5)/2 = 4$$.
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
The backward pass produces gradients layer by layer, from the last layer to the first. The gradient of the last layer is final long before the first layer's gradient exists. DDP exploits this: it groups parameters into **buckets** (25 MB by default in PyTorch) in reverse order and launches the all-reduce of a bucket as soon as all of its gradients are ready, while the backward pass keeps computing earlier layers. Bucketing balances two costs: one all-reduce per tensor would pay the fixed latency of a collective hundreds of times, while one all-reduce for everything could only start after the backward pass ends.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-parallelism-overlap-bucketing.png" alt="Two timelines of one training step for a three-layer model. Top: GPU computation runs forward 0, 1, 2 and backward 2, 1, 0, while a communication row below shows many small all-reduce blocks, one per gradient tensor, starting during the backward pass and continuing after it. Bottom: the same computation, with only three larger all-reduce blocks, one per layer bucket, each starting as soon as that layer's backward finishes and the last ending shortly after the backward pass." width="640" loading="lazy">
<figcaption>Figure 1. Overlapping the all-reduce (purple) with the backward pass (orange) for a model of three layers. Top: an all-reduce per gradient tensor starts as soon as that tensor is ready, so most communication already hides behind the backward pass, but as many small collectives that each pay the fixed latency. Bottom: buckets group the gradients into one all-reduce per layer, fewer and larger messages, so communication finishes sooner and the optimizer step can start earlier.
<span class="nb-credit">Source: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Data Parallelism". Apache-2.0.</span></figcaption>
</figure>

With enough compute per step, all communication except the last bucket hides behind the backward pass. **Gradient accumulation** helps in the same direction: run several micro-batches, accumulate their gradients locally (in PyTorch, inside `no_sync()`), and all-reduce once. Compute per step grows, communication does not.

<figure class="nb-fig">
<div class="nb-widget" data-widget="dp-step" data-config='{"params_b":7,"gpus":8,"micro":4,"accum":1,"gpu":"a100","net":"25"}'></div>
<figcaption>Try it: one DDP step of the 7B model above on 8 A100s with 4 sequences of 4,096 tokens per GPU: about 5.5 s of compute against 82 ms of all-reduce. Go past 8 GPUs and the all-reduce must cross servers (inside each server over NVLink, then one eighth of the data over the network), so its cost grows while the compute per GPU stays the same; cut the work to 1 sequence per GPU and the communication share grows further. The overlap switch and gradient accumulation hide it again, and the readout shows how the global batch grows with every GPU you add. Assumptions: compute = 6 × parameters × tokens at 40% of the bf16 peak, bf16 gradients, 8 GPUs per server, all-reduce times from bandwidth alone at the link peaks, memory not checked.</figcaption>
</figure>

## Where the memory goes
Data parallelism divides the *compute*, but not the *memory*: every GPU holds the full model. With [[Mixed-Precision Training|mixed-precision]] [[Momentum and Adam|Adam]] that is 16 bytes per parameter ([[FLOPs and Memory of a Transformer#Bytes per parameter|Bytes per parameter]]):

$$
\underbrace{2N}_{\text{bf16 weights}} + \underbrace{2N}_{\text{bf16 gradients}} + \underbrace{4N + 4N + 4N}_{\text{fp32 master copy, Adam } m, v} = 16N \text{ bytes}.
$$

For $$N = 7 \times 10^9$$ that is 112 GB, more than an 80 GB GPU, before a single activation. Adding GPUs does not help: each of the 8 or 1,000 replicas still needs 112 GB. And it is wasteful. All $$p$$ GPUs hold identical copies of the optimizer state, and each GPU's copy of $$m$$ and $$v$$ for a given parameter is used for one small elementwise update per step.

## ZeRO
The ZeRO idea (Zero Redundancy Optimizer) is to keep the data-parallel computation but store each piece of training state on only one GPU, fetching it when needed. Of the 16 bytes per parameter, 12 are optimizer state (the fp32 master copy, $$m$$ and $$v$$), 2 are gradients and 2 are weights. ZeRO comes in three stages, and each stage divides one more of these three parts by $$p$$, the largest part first.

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
<figcaption>Figure 2. Four-way data parallelism. Top: in DDP every GPU holds the full weights W, gradients G and Adam state (16N bytes) and works on its own shard of the batch; a ring all-reduce averages G. Bottom: with ZeRO-3 (FSDP) GPU k owns only the k-th quarter of each, 16N/4 bytes, and the full weights of a layer exist only briefly while that layer runs.</figcaption>
</figure>

- **Stage 1** shards the optimizer state: the gradient all-reduce becomes a reduce-scatter (each GPU gets the summed gradient of its own slice and updates it) plus an all-gather of the new weights, the same bytes as an all-reduce. Memory per GPU: $$4N + 12N/p$$.
- **Stage 2** also shards the gradients, again at no extra communication: $$2N + 14N/p$$.
- **Stage 3** also shards the weights, gathering each layer just before it runs: $$16N/p$$, at about 1.5× the communication of DDP. PyTorch's **FSDP** implements it.

For the 7B model on 8 GPUs that is 38.5 GB (stage 1), 26.25 GB (stage 2) and 14 GB (stage 3) per GPU instead of 112 GB. [[ZeRO and FSDP]] derives these numbers, the communication cost, the layer-by-layer FSDP schedule with prefetching, CPU offload, and when to combine sharding with tensor parallelism.

## The limits of data parallelism
**Activations are not sharded.** Each GPU runs the full model on its own micro-batch, so it stores that micro-batch's activations for every layer, about 18 GB for one 4096-token sequence of a 7B model ([[FLOPs and Memory of a Transformer#Activation memory|Activation memory]]). ZeRO cannot reduce this. The tools are smaller micro-batches with gradient accumulation, and **activation checkpointing**, which stores only each layer's input and recomputes the rest in the backward pass at the cost of about one extra forward pass (roughly a third more compute).

**The global batch grows with $$p$$.** The batch per optimizer step is

$$
B = p \times (\text{micro-batch per GPU}) \times (\text{accumulation steps}) .
$$

With 1,024 GPUs and even one 4096-token sequence each, $$B$$ is already 4M tokens. Larger batches give less noisy gradients, but beyond some size (the *critical batch size*, which depends on the task and grows during training) they stop reducing the number of steps needed, so extra GPUs do not make training faster. The learning rate and warmup usually have to be retuned when $$B$$ changes ([[Stochastic Gradient Descent]]).

**Communication across nodes.** Within a server, NVLink makes the all-reduce cheap. Between servers it crosses the network, roughly an order of magnitude slower per GPU. Big runs therefore often use *hybrid* sharding: ZeRO-3 inside a node, where all-gathers are fast, and plain replication across nodes, where only gradients are exchanged.

Figure 3 shows two of these limits in a measurement: memory per GPU does not shrink as replicas are added, and beyond a few nodes the all-reduce eats into throughput.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-parallelism-scaling-limits.svg" alt="Two panels against data-parallel degree 8, 16, 32, 64, 128 and 256. Left: bars of throughput in tokens per second per GPU fall from about 40,000 to about 15,700, with drops of 6.3, 6.0, 12.0, 15.0 and 40.6 percent marked. Right: memory usage per GPU stays flat at about 36.7 GB." width="680" loading="lazy">
<figcaption>Figure 3. Measured data-parallel scaling of one training setup from 8 to 256 GPUs. Left: throughput per GPU drops slowly up to 32 GPUs and then faster, losing 40% between 128 and 256, as the gradient all-reduce over the network stops hiding behind compute. Right: memory per GPU does not change at all, because every replica holds the full model and its own activations.
<span class="nb-credit">Source: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Data Parallelism". Apache-2.0.</span></figcaption>
</figure>

**One layer must still fit.** ZeRO-3 gathers a whole layer's weights on every GPU, and every GPU computes every layer for its own examples. When single matmuls get too big or too slow for one GPU, the model itself must be split, which is [[Tensor and Pipeline Parallelism]]. In practice the three are combined, with data parallelism as the outermost dimension because it communicates least often.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A 7B model with mixed-precision Adam runs out of memory on one 80 GB GPU. Will DDP on 8 such GPUs make it fit?</summary>

No. DDP divides the compute, not the memory: every replica still holds the full 112 GB of weights, gradients, master copy and Adam state ($$16N$$ bytes), plus its own activations. Sharding that state with ZeRO or FSDP is what makes it fit ([Where the memory goes](#where-the-memory-goes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Eight GPUs each compute a gradient on their own 4 sequences and average the results. Why is that exactly one optimizer step on a batch of 32 sequences, not an approximation?</summary>

The full-batch loss is the mean of the per-shard mean losses when the shards are equal in size, and the gradient is linear, so the average of the shard gradients equals the gradient of the full batch. Only the order of the floating-point sums differs ([Why the averaged gradient is exactly the big-batch gradient](#why-the-averaged-gradient-is-exactly-the-big-batch-gradient)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">GPU A has 1000 real tokens with mean loss 2.0 and GPU B has 3000 with mean loss 1.0. DDP averages the two per-GPU means. What does it report, and what is the true token mean?</summary>

The mean of the means is $$(2.0 + 1.0)/2 = 1.5$$, but the token mean is $$(1000 \cdot 2.0 + 3000 \cdot 1.0)/4000 = 1.25$$; each token of A counts three times as much as a token of B, in the loss and in the gradient. All-reduce the loss sums and the token counts separately, or multiply each GPU's mean by $$p \, n_k / \sum_j n_j$$ before DDP averages. Here that is 0.5 for A and 1.5 for B, and $$(0.5 \cdot 2.0 + 1.5 \cdot 1.0)/2 = 1.25$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Using ZeRO's per-GPU formulas, how much memory does a 13B model's training state need on each of 8 GPUs under DDP and under ZeRO stages 1, 2 and 3?</summary>

With $$N = 1.3 \times 10^{10}$$: DDP $$16N = 208$$ GB; stage 1 $$4N + 12N/8 = 52 + 19.5 = 71.5$$ GB; stage 2 $$2N + 14N/8 = 26 + 22.75 = 48.75$$ GB; stage 3 $$16N/8 = 26$$ GB. Only stages 2 and 3 leave real room for activations on an 80 GB GPU.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A run uses 256 GPUs, 2 sequences of 4096 tokens per GPU per micro-batch, and 4 accumulation steps. What is the global batch, and why might adding more GPUs not speed up training?</summary>

$$B = 256 \times 2 \times 4 \times 4096 \approx 8.4$$M tokens per step. More GPUs grow $$B$$ further, and beyond the critical batch size a bigger batch no longer cuts the number of steps needed, so the extra GPUs buy little speed; the learning rate and warmup also need retuning when $$B$$ changes ([The limits of data parallelism](#the-limits-of-data-parallelism)).

</details>

## Learn more
- [ZeRO paper (Rajbhandari et al.)](https://arxiv.org/abs/1910.02054): the memory breakdown and the three sharding stages, with their communication costs.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the data parallelism and ZeRO sections, with diagrams and measured throughput.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on collectives (all-reduce, all-gather, reduce-scatter) and on parallelizing training.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lectures on parallelism, where you implement DDP and optimizer-state sharding yourself.
