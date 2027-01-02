---
title: Activation Checkpointing
updated: 2027-01-02
order: 8
tags: [scaling, memory]
aliases: [Gradient Checkpointing, Rematerialization]
---
> **Why it matters.** Backpropagation needs the intermediate values of the forward pass, the *activations*. For a Transformer they grow with batch size, sequence length and depth, and soon take more memory than the weights. A model with 7 billion parameters (7B) has 14 GB of weights at 2 bytes each, but needs about 18 GB of activations for one sequence of 4096 tokens, and 146 GB for one of 32k tokens. Spreading the weights, gradients and optimizer state over several GPUs ([[ZeRO and FSDP]]) does not make them smaller. Activation checkpointing stores only a few activations and computes the rest again during the backward pass. This cuts activation memory by 10 times or more, for about a third more compute, and it is switched on in nearly every long-context or large-model training run.

**Builds on:** [[Backpropagation]] · [[FLOPs and Memory of a Transformer]] · [[ZeRO and FSDP]] · [[Kernels and Compilers]]<br>**Leads to:** [[FlashAttention]]
{: .nb-path}

## Why the forward pass must remember
Take one linear layer $$Y = XW$$ inside a network, with input $$X$$ and weights $$W$$. Call the loss $$\mathcal{L}$$. In the backward pass, [[Backpropagation]] receives the gradient of the loss with respect to the layer's output, $$G = \partial \mathcal{L} / \partial Y$$, and computes

$$
\frac{\partial \mathcal{L}}{\partial W} = X^\top G, \qquad \frac{\partial \mathcal{L}}{\partial X} = G W^\top .
$$

The weight gradient needs $$X$$, the layer's *input from the forward pass*. Other operations need something too, because their derivative depends on it: GELU needs its input, softmax its output, and dropout its mask (the record of which numbers it set to zero). The backward pass goes through the layers in the opposite order, last layer first, so every such tensor must be kept from the moment the forward pass creates it until the backward pass reaches it. At the peak, right when the backward pass begins, all of them are in memory at once.

### How much is that for a Transformer?
[[FLOPs and Memory of a Transformer#Activation memory|Activation memory]] counts it for one Transformer layer with hidden size $$d$$, $$a$$ heads, sequence length $$s$$ and $$b$$ sequences in the micro-batch, at 2 bytes per number. Adding up everything the layer must keep gives

$$
\text{per layer: } 34\, sbd + 5\, a s^2 b \ \text{bytes} .
$$

The term $$5as^2b$$ comes from attention: each head has a score for every pair of tokens, $$s^2$$ of them, and the softmax and dropout work on these scores. [[FlashAttention]], the subject of the next note, computes attention without storing them, so with it the cost is $$34\,sbd$$ per layer. Take a 7B model ($$d = 4096$$, $$L = 32$$ layers) and one sequence ($$b = 1$$). With $$s = 4096$$, one layer needs $$34 \cdot 4096 \cdot 4096 \approx 0.57 \times 10^9$$ bytes:

| context $$s$$ | per layer $$34\,sbd$$ | all 32 layers |
|---|---|---|
| 4,096 | 0.57 GB | 18.3 GB |
| 32,768 | 4.6 GB | 146 GB |

Compare this with the training state (weights, gradients and optimizer state). It takes 16 bytes per parameter, 112 GB for 7B, and FSDP spreads it over 8 GPUs, 14 GB on each. At a context of 4k tokens, the activations of one sequence are already larger than that; at 32k, one sequence does not fit on an 80 GB GPU. DDP, ZeRO and FSDP do not help with this, because in all of them each GPU runs the whole model on its own sequences.

## Trade compute for memory
The same input and the same weights always give the same activations. So any activation can be thrown away and computed again later, as long as an earlier one is kept to start from. That is **activation checkpointing** (also called gradient checkpointing or rematerialization):

1. **Forward pass.** Split the $$L$$ layers into segments. Run the forward pass normally, but inside a segment free every intermediate as soon as the next operation has used it. Keep only each segment's input, the *checkpoint*.
2. **Backward pass.** When the backward pass reaches a segment, rerun that segment's forward from its checkpoint, this time keeping all intermediates, then run the segment's backward and free them.

Only one segment's full activations exist at a time, plus the checkpoints.

### Checkpointing every layer
The usual choice for Transformers is one segment per layer. The checkpoint is the layer's input: one vector of $$d$$ numbers for each of the $$sb$$ tokens, so $$sbd$$ numbers or $$2sbd$$ bytes. Peak memory is all checkpoints plus one layer's full activations during its recomputation:

$$
M_{\text{ckpt}} = \underbrace{2sbd \cdot L}_{\text{layer inputs}} + \underbrace{34\,sbd}_{\text{one layer, recomputed}} = (2L + 34)\, sbd ,
$$

against $$34\,sbd \cdot L$$ without checkpointing. For $$L = 32$$:

$$
\frac{2 \cdot 32 + 34}{34 \cdot 32} = \frac{98}{1088} \approx 0.09 .
$$

That is 11 times less memory. For the 7B model with 4096 tokens, the checkpoints take $$2 \cdot 4096 \cdot 4096 \cdot 32$$ bytes, 1.07 GB. With 0.57 GB for the layer being recomputed, the total is about 1.6 GB instead of 18.3 GB.

<figure class="nb-fig">
<div class="nb-widget" data-widget="parallelism" data-config='{"params_b":7,"gpus":8,"strategy":"zero3","checkpointing":true}'></div>
<figcaption>Try it: a 7B model under ZeRO-3 on 8 GPUs, one 4096-token sequence per GPU (the widget assumes FlashAttention, so no s² term). Toggle checkpointing off and the orange activations grow from under 2 GB to about 19 GB; switch the strategy to DDP, where every GPU holds the full 112 GB of training state, and that state alone no longer fits in 80 GB.</figcaption>
</figure>

### What recomputation costs
During the backward pass every layer's forward runs a second time. For a model with $$N$$ parameters, the forward pass costs about $$2N$$ FLOPs per token and the backward pass about $$4N$$ ([[FLOPs and Memory of a Transformer#Why training costs 6N|why training is 6N]]). With full recomputation:

$$
\frac{2N + 2N + 4N}{2N + 4N} = \frac{8N}{6N} = \frac{4}{3} ,
$$

33% more FLOPs per step. The extra time measured in practice is close to that: 30% for the deep networks of Chen et al. (next section), and 39% for a layer of a 22B model and 36% for a 1T model in Korthikanti et al. (below). This is why papers distinguish **model FLOPs utilization** (MFU, which counts only the $$6N$$ a step needs mathematically) from **hardware FLOPs utilization** (HFU, which also counts recomputed FLOPs). With full checkpointing, only $$6N$$ of every $$8N$$ FLOPs count for MFU, so a run with 50% HFU has an MFU of $$50\% \times 6/8 = 37.5\%$$. To compare how fast two runs train, use MFU.

## The √L schedule
Is one layer per segment the best choice? Long segments need few checkpoints, but the whole segment must be held in memory while it is recomputed. Short segments are the other way round. Try it on a chain of 16 layers, where each layer's only activation is its output, 1 unit of memory. Storing everything takes 16 units. With segments of 4 layers there are $$16/4 = 4$$ checkpoints, and the segment being recomputed adds 4 more units, 8 in total. For other segment lengths $$k$$:

| layers per segment $$k$$ | checkpoints | segment being recomputed | peak |
|---|---|---|---|
| 1 | 16 | 1 | 17 |
| 2 | 8 | 2 | 10 |
| 4 | 4 | 4 | 8 |
| 8 | 2 | 8 | 10 |
| 16 | 1 | 16 | 17 |

The best choice is in the middle, $$k = 4 = \sqrt{16}$$, and it halves the memory.

Chen et al. ("Training Deep Nets with Sublinear Memory Cost", 2016) answered the question for a general chain of layers. Let each layer keep activations of size $$A$$ when stored in full, and let a checkpoint (one layer's input) have size $$c$$ (in the table, both are 1 unit). With segments of $$k$$ layers there are $$L/k$$ checkpoints and one segment of $$k$$ layers is recomputed at a time:

$$
M(k) = \frac{L}{k}\, c + k A .
$$

The first term falls with $$k$$, the second grows. Set the derivative to zero:

$$
\frac{dM}{dk} = -\frac{L c}{k^2} + A = 0
\quad \Longrightarrow \quad
k^\star = \sqrt{\frac{L c}{A}} ,
$$

and substituting back,

$$
M(k^\star) = \frac{L c}{\sqrt{Lc/A}} + \sqrt{\frac{Lc}{A}}\, A = 2\sqrt{L c A} .
$$

For a plain chain in which each layer's only activation is its output ($$c = A$$), $$k^\star = \sqrt{L}$$ and the memory falls from $$LA$$ to $$2\sqrt{L}\,A$$: **memory grows like $$\sqrt{L}$$ instead of $$L$$**. The compute cost does not depend on $$k$$: whatever the segment length, each layer is recomputed exactly once, so the price is always one extra forward pass.

Chen et al. checked the prediction on residual networks of 100 to 1,000 layers (Figure 1). With ordinary training, memory grows in proportion to depth. Reusing memory that is no longer needed makes it smaller by a constant factor, but it still grows in proportion. With checkpoints placed as above, which the paper calls the sublinear plan, ten times more layers need only about 2.5 times more memory (from about 1.6 to 4 GB), not far from the $$\sqrt{10} \approx 3.2$$ of the formula.

<figure class="nb-fig">
<img src="/assets/img/notebook/activation-checkpointing-sublinear-memory.svg" alt="Log-log plot of intermediate feature map memory in GB against number of layers from about 100 to 1024 for deep residual networks. Four parallel straight lines with slope one: no optimization from about 16 to 150 GB, inplace, sharing, and drop bn, relu from about 4.5 to 34 GB. A much flatter line, sublinear plan, rises only from about 1.6 to 4 GB." width="480" loading="lazy">
<figcaption>Figure 1. Memory for the activations (feature maps) of deep residual networks against depth, on log-log axes, where a power L^n is a straight line of slope n. Without optimization, with in-place operations (the output overwrites the input) and with memory sharing, memory grows in proportion to the number of layers: parallel lines of slope 1, shifted down by a constant factor. The √L checkpointing plan (blue) is much flatter, with a slope close to the ½ predicted above, because √L is L to the power ½.
<span class="nb-credit">Source: Chen et al. (2016), <a href="https://arxiv.org/abs/1604.06174">Training Deep Nets with Sublinear Memory Cost</a>, Fig. 5(a).</span></figcaption>
</figure>

### Why Transformers checkpoint every layer
In the chain above, a layer's activations were as large as its input. In a Transformer layer they are much larger: the input is $$c = 2sbd$$ bytes, but the activations kept inside are $$A = 34\,sbd$$, 17 times more. So $$c/A = 2/34$$ and

$$
k^\star = \sqrt{\frac{2L}{34}} = \sqrt{\frac{L}{17}} \approx 1.4 \quad \text{for } L = 32 .
$$

The optimum is at about one layer per segment. A segment must have a whole number of layers, so put $$k = 1$$ and $$k = 2$$ into $$M(k) = (2L/k + 34k)\, sbd$$: $$M(1) = (64 + 34)\, sbd = 98\, sbd$$ and $$M(2) = (32 + 68)\, sbd = 100\, sbd$$, so $$k = 1$$ needs slightly less at 32 layers. Deeper models have more checkpoints, so there longer segments are better: at $$L = 80$$, $$M(1) = 194\, sbd$$ and $$M(2) = 148\, sbd$$, so checkpointing every second layer saves about a quarter. Most training libraries still checkpoint every layer, because it is simple and the difference is small compared with the 11 times already saved.

<figure class="nb-fig">
<svg viewBox="0 0 520 270" width="520" role="img" aria-label="Peak activation memory against checkpoint segment length for 32 layers">
<line class="grid" x1="70" y1="220.0" x2="490" y2="220.0"/><text class="ts" x="64" y="224.0" text-anchor="end">0.00</text>
<line class="grid" x1="70" y1="174.5" x2="490" y2="174.5"/><text class="ts" x="64" y="178.5" text-anchor="end">0.25</text>
<line class="grid" x1="70" y1="129.1" x2="490" y2="129.1"/><text class="ts" x="64" y="133.1" text-anchor="end">0.50</text>
<line class="grid" x1="70" y1="83.6" x2="490" y2="83.6"/><text class="ts" x="64" y="87.6" text-anchor="end">0.75</text>
<line class="grid" x1="70" y1="38.2" x2="490" y2="38.2"/><text class="ts" x="64" y="42.2" text-anchor="end">1.00</text>
<line class="ax" x1="70" y1="220" x2="490" y2="220"/><line class="ax" x1="70" y1="20" x2="70" y2="220"/>
<line class="ax" x1="70.0" y1="220" x2="70.0" y2="224"/><text class="ts tc" x="70.0" y="236">1</text>
<line class="ax" x1="154.0" y1="220" x2="154.0" y2="224"/><text class="ts tc" x="154.0" y="236">2</text>
<line class="ax" x1="238.0" y1="220" x2="238.0" y2="224"/><text class="ts tc" x="238.0" y="236">4</text>
<line class="ax" x1="322.0" y1="220" x2="322.0" y2="224"/><text class="ts tc" x="322.0" y="236">8</text>
<line class="ax" x1="406.0" y1="220" x2="406.0" y2="224"/><text class="ts tc" x="406.0" y="236">16</text>
<line class="ax" x1="490.0" y1="220" x2="490.0" y2="224"/><text class="ts tc" x="490.0" y="236">32</text>
<text class="ts tc" x="280.0" y="254">layers per segment k (log scale)</text>
<text class="ts" x="20" y="14">peak memory ÷ no checkpointing</text>
<path class="c1 thick" d="M70.0,32.5 L75.3,40.0 L80.6,47.3 L85.9,54.1 L91.3,60.7 L96.6,66.9 L101.9,72.9 L107.2,78.5 L112.5,83.9 L117.8,89.1 L123.2,93.9 L128.5,98.6 L133.8,103.0 L139.1,107.2 L144.4,111.1 L149.7,114.9 L155.1,118.4 L160.4,121.8 L165.7,124.9 L171.0,127.9 L176.3,130.7 L181.6,133.4 L187.0,135.8 L192.3,138.1 L197.6,140.3 L202.9,142.3 L208.2,144.1 L213.5,145.8 L218.9,147.4 L224.2,148.8 L229.5,150.1 L234.8,151.2 L240.1,152.2 L245.4,153.1 L250.8,153.8 L256.1,154.5 L261.4,155.0 L266.7,155.3 L272.0,155.6 L277.3,155.7 L282.7,155.7 L288.0,155.6 L293.3,155.3 L298.6,155.0 L303.9,154.5 L309.2,153.8 L314.6,153.1 L319.9,152.2 L325.2,151.2 L330.5,150.1 L335.8,148.8 L341.1,147.4 L346.5,145.8 L351.8,144.1 L357.1,142.3 L362.4,140.3 L367.7,138.1 L373.0,135.8 L378.4,133.4 L383.7,130.7 L389.0,127.9 L394.3,124.9 L399.6,121.8 L404.9,118.4 L410.3,114.9 L415.6,111.1 L420.9,107.2 L426.2,103.0 L431.5,98.6 L436.8,93.9 L442.2,89.1 L447.5,83.9 L452.8,78.5 L458.1,72.9 L463.4,66.9 L468.7,60.7 L474.1,54.1 L479.4,47.3 L484.7,40.0 L490.0,32.5"/>
<path class="c2 thick" d="M70.0,203.6 L75.3,203.8 L80.6,204.0 L85.9,204.1 L91.3,204.3 L96.6,204.3 L101.9,204.4 L107.2,204.4 L112.5,204.4 L117.8,204.4 L123.2,204.3 L128.5,204.2 L133.8,204.1 L139.1,203.9 L144.4,203.7 L149.7,203.5 L155.1,203.2 L160.4,202.9 L165.7,202.6 L171.0,202.3 L176.3,201.9 L181.6,201.5 L187.0,201.0 L192.3,200.5 L197.6,200.0 L202.9,199.4 L208.2,198.8 L213.5,198.2 L218.9,197.5 L224.2,196.7 L229.5,195.9 L234.8,195.1 L240.1,194.2 L245.4,193.3 L250.8,192.3 L256.1,191.3 L261.4,190.2 L266.7,189.1 L272.0,187.9 L277.3,186.6 L282.7,185.3 L288.0,183.9 L293.3,182.4 L298.6,180.9 L303.9,179.3 L309.2,177.6 L314.6,175.8 L319.9,174.0 L325.2,172.0 L330.5,170.0 L335.8,167.9 L341.1,165.6 L346.5,163.3 L351.8,160.8 L357.1,158.3 L362.4,155.6 L367.7,152.8 L373.0,149.9 L378.4,146.8 L383.7,143.6 L389.0,140.2 L394.3,136.7 L399.6,133.0 L404.9,129.2 L410.3,125.2 L415.6,121.0 L420.9,116.6 L426.2,112.0 L431.5,107.2 L436.8,102.2 L442.2,97.0 L447.5,91.5 L452.8,85.8 L458.1,79.8 L463.4,73.6 L468.7,67.0 L474.1,60.2 L479.4,53.1 L484.7,45.6 L490.0,37.8"/>
<circle class="f1" cx="280.0" cy="155.7" r="4.5"/><text class="t" x="280.0" y="143.7" text-anchor="middle">k = √32 ≈ 5.7: 0.35</text>
<circle class="f2" cx="70.0" cy="203.6" r="4.5"/><text class="t" x="78.0" y="195.6">k = 1: 0.09</text>
<text class="ts" x="165.6" y="107.3">equal-size layers</text>
<text class="ts" x="371.1" y="178.9">Transformer layers</text>
</svg>
<figcaption>Figure 2. Peak activation memory with checkpoints every k layers, for 32 layers, relative to storing everything. Blue: a chain of equal layers whose only activation is the output; the optimum k = √32 ≈ 5.7 keeps 35% of the memory. Orange: Transformer layers, whose internal activations are 17 times their input; the optimum is near k = 1 and keeps only 9%.</figcaption>
</figure>

Applying the idea recursively (checkpoint within segments, and within those) makes memory grow only like $$\log L$$, while the compute grows like $$L \log L$$ instead of $$L$$, because layers are recomputed several times. Chen et al. describe this as well. In practice the per-layer scheme is already so cheap in memory that the recursion is rarely worth its extra forward passes.

## Selective recomputation
Full recomputation throws away every activation inside a layer. But some activations take a lot of memory and only a few FLOPs to recompute, and others the reverse. It is better to recompute the first kind and to store the second.

### The attention scores
The attention scores, the $$5as^2b$$ term, are the clearest case: at long context they are the largest activation, and they are cheap to recompute. Recomputing them means redoing the core of attention from the stored queries, keys and values $$Q$$, $$K$$, $$V$$: the matrix multiplication (matmul) $$QK^\top$$ that gives the scores, the softmax, and the product with $$V$$.

How cheap is that? The two products of the core cost $$2bs^2d$$ FLOPs each, $$4bs^2d$$ together. The forward pass of the full layer costs $$24bsd^2 + 4bs^2d$$, where $$24bsd^2$$ is for the weight matrices. When $$s = d$$, these are in the ratio 4 to $$24 + 4 = 28$$. A whole training step costs as much as three forward passes ($$6N$$ against $$2N$$), so $$3 \cdot 28 = 84$$ on the same scale, and redoing the core adds $$4/84 \approx 4.8\%$$. In general:

$$
\frac{4bs^2d}{3\,(24bsd^2 + 4bs^2d)} = \frac{s}{3\,(6d + s)} ,
$$

which for $$s = d = 4096$$ is the $$1/21 \approx 4.8\%$$ just found.

Korthikanti et al. ("Reducing Activation Recomputation in Large Transformer Models", [arXiv 2205.05198](https://arxiv.org/abs/2205.05198)) call this **selective activation recomputation**: recompute only the attention core and store everything else, which removes the $$5as^2b$$ term for a few percent of extra compute instead of 33%. They combine it with tensor and sequence parallelism ([[Tensor and Pipeline Parallelism#What gets divided|What gets divided]]), which split the work of each layer over $$t$$ GPUs. Then the remaining $$34\,sbd$$ is split too, and each GPU keeps $$34\,sbd / t$$ per layer.

[[FlashAttention]] does the same recomputation inside its own code for the backward pass, so with it the attention scores are never stored.

<figure class="nb-fig">
<img src="/assets/img/notebook/activation-checkpointing-selective-attention.png" alt="Block diagram of a self-attention layer: input X, a linear layer XW producing Q, K and V, a matrix product of Q and K, softmax, dropout, and a product with V giving output Y. A red dashed outline encloses Q, K, V, the two products, softmax and dropout." width="600" loading="lazy">
<figcaption>Figure 3. The region of a self-attention block that selective recomputation drops (red dashed line): the score matmul, softmax, dropout and the product with V. These produce the s × s tensors of the 5as²b term but cost little to recompute from the stored Q, K and V; the linear projection outside the region is kept.
<span class="nb-credit">Source: Korthikanti et al. (2022), <a href="https://arxiv.org/abs/2205.05198">Reducing Activation Recomputation in Large Transformer Models</a>, Fig. 3.</span></figcaption>
</figure>

### Pointwise ops
Within the remaining $$34\,sbd$$, some tensors are outputs of matmuls (Q, K, V, the attention output, the MLP's up-projection), and recomputing them means redoing a matmul. Others come from pointwise operations, which treat each number or each token by itself, on tensors that are stored anyway: GELU's output (8 of the 34) from GELU's input, the two LayerNorm outputs that feed the matmuls (4) from the LayerNorm inputs, and the dropout masks (2) from the saved state of the random-number generator. Recomputing these $$8 + 4 + 2 = 14$$ takes only a few FLOPs per number, while a matmul takes thousands, and it cuts the memory per layer from $$34\,sbd$$ to about $$20\,sbd$$.

This rule, save the matmul outputs and recompute the pointwise operations, is available in the common libraries. In PyTorch you choose it with `create_selective_checkpoint_contexts` ([In PyTorch](#in-pytorch)). PyTorch's compiler, `torch.compile`, makes roughly the same choice on its own when it merges pointwise operations into one GPU program ([[Kernels and Compilers]]). In JAX, Google's library for array programs, it is `jax.checkpoint` with `policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable`. Do not confuse this policy with JAX's `checkpoint_dots`, which saves every matrix product, including the $$s \times s$$ attention scores.

Figure 4 compares no recomputation, selective recomputation and full recomputation for a model with 8 billion parameters as the sequence grows.

<figure class="nb-fig">
<img src="/assets/img/notebook/activation-checkpointing-recompute-memory.svg" alt="Three panels of stacked bars for an 8B model at sequence lengths 1024, 2048, 4096 and 8192, titled Recomputation None, selective and full. Each bar stacks model parameters, gradients and optimizer states, about 100 GB together, plus activations in orange; a red line marks 80 GB. With no recomputation activations grow to about 350 GB at 8192 tokens; with selective recomputation they stay below about 35 GB; with full recomputation they are barely visible." width="680" loading="lazy">
<figcaption>Figure 4. Estimated memory of an 8B model (no sharding) against sequence length under three recomputation policies. Without recomputation the activations (orange) grow quadratically with the sequence because of the attention scores and dominate at 8192 tokens. Selective recomputation removes that term and leaves a small, linearly growing remainder; full recomputation removes almost all activation memory, at the cost of a whole extra forward pass. The parameters, gradients and optimizer states alone already exceed the 80 GB line, which is what [[ZeRO and FSDP]] addresses.
<span class="nb-credit">Source: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Activation recomputation". Apache-2.0.</span></figcaption>
</figure>

## In PyTorch
In PyTorch, you call each Transformer block through the function `checkpoint`:

```python
from torch.utils.checkpoint import checkpoint

class Model(nn.Module):
    def forward(self, x):
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=False)   # store x, recompute block
        return self.head(x)
```

Inside `checkpoint`, the block's forward runs without saving its intermediates; only `x` and the block's arguments are kept. In the backward pass, autograd (the part of PyTorch that computes gradients) runs the block again and then computes its gradients. Points to know:

- **Pass `use_reentrant=False`.** PyTorch has two versions of checkpointing, and this argument chooses between them. PyTorch recommends the one with `False`, and a future release will raise an error if you do not choose. This version also stops recomputing as soon as every tensor the backward pass needs is back.
- **Randomness must repeat.** Dropout in the recomputed forward must draw the same mask. `checkpoint` saves the state of the random-number generator (RNG) before the first run and restores it for the recomputation (the default `preserve_rng_state=True`).
- **Side effects happen twice.** Anything the forward changes outside its outputs, such as a counter or the running averages that batch normalization keeps of its inputs, is updated again during recomputation.
- **With FSDP**, the recomputation needs the block's full weights. FSDP gathers them before the block's backward anyway, so if FSDP and `checkpoint` both work on one Transformer block at a time, recomputing adds FLOPs but no communication.
- **With pipeline parallelism**, the layers are divided into $$p$$ stages on different GPUs. Under the 1F1B schedule, in which each stage alternates one forward and one backward pass, a stage holds the activations of up to $$p$$ micro-batches at once ([[Tensor and Pipeline Parallelism]]). A micro-batch that is only waiting for its backward pass then needs just its layer inputs, $$34/2 = 17$$ times less memory than its full activations. This is often what makes deep pipelines fit.

For selective recomputation, give `checkpoint` a list of the operations whose outputs should be stored:

```python
from functools import partial
from torch.utils.checkpoint import create_selective_checkpoint_contexts

keep = [torch.ops.aten.mm.default, torch.ops.aten.addmm.default]   # store matmul outputs, recompute the rest
context_fn = partial(create_selective_checkpoint_contexts, keep)
x = checkpoint(block, x, use_reentrant=False, context_fn=context_fn)
```

The names starting with `aten` are PyTorch's internal names for its operations. An `nn.Linear` layer without a bias runs as `aten.mm` (a matrix multiplication); with a bias, the default, it runs as `aten.addmm` (a matrix multiplication plus an addition). With both in the list, the outputs of all linear layers are kept. Attention runs as a separate operation: add it too, or it is recomputed.

## Offloading instead of recomputing
A third option is to keep every activation, but in CPU memory (offloading): copy it there during the forward pass, and back before the backward pass needs it. In PyTorch, run the forward pass inside `with torch.autograd.graph.save_on_cpu(pin_memory=True):`. This costs no FLOPs, but the copies go over PCIe, the link between CPU and GPU. They can run while the GPU computes. So the question is whether a layer's copies finish within the time the layer computes.

Take one layer of the 7B model at $$s = 4096$$, $$b = 1$$ on an A100 that reaches 40% of its peak of 312 TFLOP/s, about $$1.25 \times 10^{14}$$ FLOP/s. Its forward pass is $$24bsd^2 + 4bs^2d \approx 1.9 \times 10^{12}$$ FLOPs, which takes about 15 ms. The A100's PCIe link (version 4.0, 16 lanes) carries about 32 GB/s:

- offloading all $$34\,sbd = 570$$ MB of the layer's activations takes about 18 ms, longer than the layer's compute, so the GPU would wait;
- offloading only the checkpoint, $$2sbd = 34$$ MB, takes about 1 ms, so it is done long before the layer is.

So offloading and checkpointing can be combined: checkpoint every layer and offload the checkpoints. The GPU then holds one layer's activations plus the few checkpoints being copied. This amount hardly depends on the number of layers, and the price is still one extra forward pass. This makes it possible to train on very long sequences with fewer GPUs.

## When to turn it on
Checkpointing costs real compute, so it is worth it only when memory is what limits you:

- **Short context, enough memory.** The 7B model under FSDP on 8 GPUs has about $$80 - 14 = 66$$ GB free per GPU. Without checkpointing that fits 3 sequences of 4096 tokens (18.3 GB each, 55 GB together), a micro-batch of 12k tokens, already large enough for the matmuls to run near peak. With checkpointing about 40 sequences would fit (1.64 GB each), but the GPU would do hardly more FLOPs per second than with 3. Each token would take about a third more time, and you would gain nothing. Leave it off, or use selective recomputation only.
- **Long context.** At $$s = 32{,}768$$ one sequence needs 146 GB without checkpointing. With it: $$2 \cdot 32{,}768 \cdot 4096 \cdot 32 \approx 8.6$$ GB of checkpoints plus 4.6 GB for one layer, about 13 GB. That fits on the GPU, so here training is only possible with checkpointing ([[Long Context]]).
- **Large models.** They have more layers, and wider ones, and a pipeline stage keeps the activations of several micro-batches at once. So full or selective checkpointing is standard there.

If memory runs out, try these steps in order: FlashAttention, which needs no extra compute; then selective recomputation of the cheap operations; then full checkpointing of every layer; then offloading the checkpoints. You can also make the micro-batch smaller and add up the gradients of several micro-batches before each update (gradient accumulation), as long as the GPU still runs near its peak at the smaller size.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A 13B-class model has $$d = 5120$$ and $$L = 40$$ layers and uses FlashAttention. How much activation memory does one 4096-token sequence need without checkpointing, and with a checkpoint at every layer?</summary>

Here $$b = 1$$, so $$sbd = 4096 \cdot 5120 \approx 2.1 \times 10^7$$. Without checkpointing, $$34\,sbd \cdot 40 \approx 28.5$$ GB. With per-layer checkpoints, $$(2 \cdot 40 + 34)\, sbd = 114\, sbd \approx 2.4$$ GB, about 12 times less.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Moving from DDP to ZeRO-3 on 8 GPUs cut the training state per GPU eightfold. Why did the activation memory per GPU not shrink at all?</summary>

ZeRO and FSDP shard the weights, gradients and optimizer state, but each GPU still runs the whole model forward and backward on its own sequences, so it holds the full activations of those sequences. Only recomputation, a smaller micro-batch, or splitting each sequence's activations across GPUs (tensor and sequence parallelism) reduces them.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Run A reports 50% FLOPs utilization with full activation checkpointing; run B reports 42% without it. Which one trains faster per token?</summary>

Run B, if the 50% of A counts the recomputed forward pass (hardware FLOPs utilization). Full recomputation does $$8N$$ FLOPs per token for the $$6N$$ the step needs, so A's model FLOPs utilization is $$50\% \times 6/8 = 37.5\%$$, below B's 42%. Compare runs by MFU ([What it costs](#what-recomputation-costs)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">For a chain of equal layers the best segment length is $$\sqrt{L}$$, about 6 for 32 layers. Why do Transformers checkpoint every layer instead?</summary>

A Transformer layer's internal activations ($$34\,sbd$$) are 17 times its input ($$2sbd$$), so recomputing a long segment takes a lot of memory, while a checkpoint takes little. With $$c = 2sbd$$ for a checkpoint and $$A = 34\,sbd$$ for a layer, $$k^\star = \sqrt{Lc/A} = \sqrt{32 \cdot 2/34} \approx 1.4$$; with $$k = 6$$ the peak would be about $$(32/6) \cdot 2 + 6 \cdot 34 \approx 215\, sbd$$, against $$98\, sbd$$ for $$k = 1$$ ([Why Transformers checkpoint every layer](#why-transformers-checkpoint-every-layer)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your model trains at 4k context with a 12k-token micro-batch per GPU, the matmuls already run near peak, and memory is fine. Should you turn on full checkpointing to fit a larger micro-batch?</summary>

No. The matmuls already run near peak, so a larger micro-batch can hardly make them faster, while full recomputation adds about a third more compute per token. Each token would take longer, with nothing gained. Leave it off, or use selective recomputation; turn full checkpointing on when memory is what limits you, as at long context ([When to turn it on](#when-to-turn-it-on)).

</details>

## Learn more
- Chen, Xu, Zhang and Guestrin, "Training Deep Nets with Sublinear Memory Cost" ([arXiv 1604.06174](https://arxiv.org/abs/1604.06174)): the √L segment scheme and its recursive O(log L) version.
- Korthikanti et al., "Reducing Activation Recomputation in Large Transformer Models" ([arXiv 2205.05198](https://arxiv.org/abs/2205.05198)): the 34sbd + 5as²b count, selective recomputation, and sequence parallelism.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the activation recomputation section, with memory profiles of full and selective recomputation.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the resource-accounting and systems lectures, where activation memory is counted by hand.
