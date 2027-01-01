---
title: Mixed-Precision Training
updated: 2027-01-01
order: 3
tags: [numerics, training]
aliases: [Mixed Precision]
---
> **Why it matters.** GPUs multiply 16-bit numbers many times faster than 32-bit ones, and 16-bit activations take half the memory. But training purely in 16 bits loses small updates and small gradients. Mixed-precision training does the heavy matrix math in bf16 or fp16 and keeps the few numerically sensitive pieces in fp32. It is the default way every large model, including every modern LLM, is trained.

**Builds on:** [[Floating-Point Numbers]] · [[Numerical Stability]] · [[Backpropagation]] · [[Momentum and Adam]]<br>**Leads to:** [[Quantization]] · [[Tensor Cores]] · [[FLOPs and Memory of a Transformer]] · [[Data Parallelism]] · [[Debugging Training]]
{: .nb-path}

## A pocket calculator and a ledger in ink
Think of a careful accountant who does rough arithmetic on a pocket calculator but keeps the ledger in ink. The many intermediate computations (matrix multiplies in the forward and backward pass) tolerate 2–3 significant digits. The **ledger**, meaning the weights themselves, which receive millions of tiny updates, does not: in bf16, $$1.0 + 0.001$$ rounds back to $$1.0$$, so a 16-bit-only model can simply stop learning.

So we keep two copies of the weights: an **fp32 master copy** that receives the updates, and a **16-bit copy** used for computation. With fp16 there is a second problem, its small range, which is fixed by **loss scaling**.

## One mixed-precision training step
One training step (Figure 1):

1. Cast the fp32 master weights to bf16 (or fp16).
2. Forward pass with 16-bit inputs; [[How a GPU Works#Tensor Cores|Tensor Cores]] accumulate the dot products in fp32. Reductions that are sensitive (softmax, normalization statistics, the loss) run in fp32 ([[Numerical Stability]]).
3. fp16 only: multiply the loss by a scale $$S$$ (e.g. $$2^{16}$$) before backpropagating. By the [[Chain Rule]], every gradient is multiplied by $$S$$ too, which lifts tiny gradients into fp16's range.
4. Backward pass in 16 bits gives gradients $$S\, \nabla L$$.
5. Unscale in fp32: $$g = (S \nabla L)/S$$. If any value is `inf`/`NaN`, skip this step and halve $$S$$; after many good steps (e.g. 2000), double $$S$$ (**dynamic loss scaling**).
6. Update the fp32 master weights with the optimizer, whose states ([[Momentum and Adam|Adam]]'s $$m$$ and $$v$$) are also fp32.

With **bf16** step 3 is usually unnecessary: bf16 has fp32's exponent range, so gradients rarely underflow. That is the main reason bf16 replaced fp16 for large-model training on A100/H100-class GPUs.

<figure class="nb-fig">
<svg viewBox="0 0 620 245" width="620" role="img" aria-label="Mixed-precision training loop with fp32 master weights and bf16 compute">
<rect class="c1 thick" x="20" y="30" width="170" height="46" rx="6"/>
<text class="t tc" x="105.0" y="49">fp32 master weights</text>
<text class="ts tc" x="105.0" y="66">the copy that is updated</text>
<rect class="c2 thick" x="225" y="30" width="170" height="46" rx="6"/>
<text class="t tc" x="310.0" y="49">bf16 copy of weights</text>
<text class="ts tc" x="310.0" y="66">cast once per step</text>
<rect class="c2 thick" x="430" y="30" width="170" height="46" rx="6"/>
<text class="t tc" x="515.0" y="49">forward pass</text>
<text class="ts tc" x="515.0" y="66">bf16 matmuls, fp32 accumulate</text>
<rect class="c1 thick" x="430" y="150" width="170" height="46" rx="6"/>
<text class="t tc" x="515.0" y="169">loss in fp32</text>
<text class="ts tc" x="515.0" y="186">× S (loss scale, fp16 only)</text>
<rect class="c2 thick" x="225" y="150" width="170" height="46" rx="6"/>
<text class="t tc" x="310.0" y="169">backward pass</text>
<text class="ts tc" x="310.0" y="186">bf16 / fp16 gradients</text>
<rect class="c1 thick" x="20" y="150" width="170" height="46" rx="6"/>
<text class="t tc" x="105.0" y="169">unscale ÷ S, check inf</text>
<text class="ts tc" x="105.0" y="186">fp32 Adam step (m, v fp32)</text>
<line class="ax" x1="190" y1="53" x2="223" y2="53"/>
<polygon class="f1" points="223.0,53.0 215.0,57.0 215.0,49.0"/>
<line class="ax" x1="395" y1="53" x2="428" y2="53"/>
<polygon class="f1" points="428.0,53.0 420.0,57.0 420.0,49.0"/>
<line class="ax" x1="515" y1="76" x2="515" y2="148"/>
<polygon class="f1" points="515.0,148.0 511.0,140.0 519.0,140.0"/>
<line class="ax" x1="430" y1="173" x2="397" y2="173"/>
<polygon class="f1" points="397.0,173.0 405.0,169.0 405.0,177.0"/>
<line class="ax" x1="225" y1="173" x2="192" y2="173"/>
<polygon class="f1" points="192.0,173.0 200.0,169.0 200.0,177.0"/>
<line class="ax" x1="105" y1="150" x2="105" y2="78"/>
<polygon class="f1" points="105.0,78.0 109.0,86.0 101.0,86.0"/>
<rect class="c1 thick" x="20" y="222" width="22" height="12" rx="3"/><text class="ts" x="48" y="232">fp32</text>
<rect class="c2 thick" x="100" y="222" width="22" height="12" rx="3"/><text class="ts" x="128" y="232">16-bit (bf16 or fp16)</text>
</svg>
<figcaption>Figure 1. One mixed-precision step. The expensive matrix math (orange) runs in 16 bits; the master weights, loss and optimizer update (blue) stay in fp32. The loss scale S is needed for fp16, usually not for bf16.</figcaption>
</figure>

## Why the master weights must be fp32
A weight $$w = 1.0$$ gets an update of $$5 \times 10^{-4}$$ at each of 100 steps.

- Pure bf16: the gap above 1.0 is $$2^{-7} = 0.0078$$, half of that is $$0.0039 > 0.0005$$, so every sum rounds back to 1.0. After 100 steps, $$w = 1.0$$, so the model has learned nothing.
- fp32 master: $$w = 1.0 + 100 \times 0.0005 = 1.05$$ (fp32 gives 1.0499964). Cast to bf16 for the next forward pass it is 1.046875. The computation copy is coarse, but the progress is kept.

Lost updates show up in real training. In Figure 2, a speech-recognition model trained with fp16 arithmetic but no fp32 master copy ends with a clearly higher loss than the fp32 baseline, while the run with a master copy matches it.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixed-precision-master-copy-curves.png" alt="Training cost against epoch number, from 0 to 20, for three runs with training curves and dev-set points. The fp32 baseline (blue) and mixed precision with an fp32 weight copy (orange) fall together to about 5. Mixed precision without an fp32 weight copy (green) falls more slowly and levels off around 10 to 11 for training and about 8 on the dev set." width="520" loading="lazy">
<figcaption>Figure 2. Training a Mandarin speech-recognition model in fp32 (blue), in fp16 arithmetic with fp32 master weights (orange), and in fp16 without them (green); lines are training cost, dots the dev-set cost. With the master copy the curves match the baseline; without it, small updates are rounded away and the model plateaus at a much higher cost.
<span class="nb-credit">Source: Micikevicius et al. (2018), <a href="https://arxiv.org/abs/1710.03740">Mixed Precision Training</a>, Fig. 2(a).</span></figcaption>
</figure>

**The optimizer states stay in fp32 too.** [[Momentum and Adam|Adam]] keeps a running average $$v$$ of the squared gradients. The two 16-bit formats damage it in different ways.

In fp16 the numbers are too small. Squared gradients are often below $$10^{-8}$$, and Adam's $$\epsilon = 10^{-8}$$ itself rounds to 0.

In bf16 the range is fine, but the changes are too small. With $$\beta_2 = 0.999$$ one step changes $$v$$ by $$0.001\,(g^2 - v)$$. Take $$v = 1.5$$ and a step whose gradient is 0. The new value should be 1.4985, but the nearest bf16 numbers are 1.5 and 1.4922, so it rounds back to 1.5. However many such steps follow, $$v$$ stays at 1.5.

In general, half a bf16 gap is 0.2 to 0.4% of $$v$$, so the change rounds away unless $$g^2$$ is at least 3 to 5 times $$v$$. A $$v$$ stored in bf16 can grow but never shrink again.

A smaller $$\beta_2$$ gives changes large enough to survive: with $$\beta_2 = 0.95$$ the same step gives 1.425, which bf16 stores as 1.4219. DeepSeek-V3 trained with $$\beta_2 = 0.95$$ and kept $$m$$ and $$v$$ in bf16 without visible loss, but its master weights stayed in fp32 ([report](https://arxiv.org/abs/2412.19437), section 3.3).

## Loss scaling
**The problem.** A gradient of $$10^{-8}$$ is below fp16's smallest subnormal ($$2^{-24} \approx 6.0 \times 10^{-8}$$), so fp16 stores it as 0. The weight then gets no update from it, however many steps you train.

**The fix.** Multiply the loss by a large number $$S$$ before the backward pass. Every gradient becomes $$S$$ times larger, large enough for fp16 to store. Before the update, divide by $$S$$ again in fp32, where tiny numbers are no problem. For the gradient $$10^{-8}$$:

| $$S$$ | scaled gradient | stored in fp16 | divided by $$S$$ in fp32 | error |
|---|---|---|---|---|
| 1 (no scaling) | $$10^{-8}$$ | 0 | 0 | 100% |
| 1,024 | $$1.024 \times 10^{-5}$$ | $$1.0252 \times 10^{-5}$$ (subnormal) | $$1.0012 \times 10^{-8}$$ | 0.1% |
| $$2^{16} = 65{,}536$$ | $$6.5536 \times 10^{-4}$$ | $$6.5517 \times 10^{-4}$$ (normal) | $$0.99972 \times 10^{-8}$$ | 0.03% |

**The limit.** $$S$$ cannot be as large as you like, because large gradients are multiplied too. With $$S = 65{,}536$$, a gradient of $$2 \times 10^{-3}$$ becomes $$131$$, which is fine, but anything above about 1.0 would exceed 65,504 and overflow. The step is then skipped and $$S$$ halved. Dynamic scaling keeps $$S$$ as large as possible without overflow.

Figure 3 shows why this matters in a real network: a large share of the gradients lies below fp16's smallest number, while most of fp16's range above them goes unused.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixed-precision-gradient-histogram.png" alt="Histogram of activation gradient magnitudes on a log2 axis from minus 60 to plus 16, with the percentage of values on a log axis. A tall bar at zero holds 67 percent. The remaining values form a hump centred near 2 to the minus 28. A red line at 2 to the minus 24 marks where values become zero in FP16, a blue line at 2 to the minus 14 ends the denormal range, and the representable range extends to 2 to the 15, with no gradients above about 2 to the minus 10." width="560" loading="lazy">
<figcaption>Figure 3. Activation gradients collected while training an SSD object detector in fp32, by magnitude (log₂). Apart from the exact zeros (left bar, 67%), most values lie left of the red line at 2⁻²⁴ and would flush to zero in fp16, and almost all the rest sit in the subnormal range; nothing comes near the top of fp16's range at 2¹⁵. Multiplying the loss by S = 2ᵏ moves every value k powers of two to the right, into the representable range (the bars differ in width; most cover two powers of two). In fp16 this network diverged without loss scaling, and S = 8 was enough to match fp32: the gradients between 2⁻²⁷ and 2⁻²⁴ mattered, the smaller ones did not.
<span class="nb-credit">Source: Micikevicius et al. (2018), <a href="https://arxiv.org/abs/1710.03740">Mixed Precision Training</a>, Fig. 3.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="loss-scaling" data-config='{"scale":1}'></div>
<figcaption>Try it: an illustrative histogram of gradient magnitudes (one bar per power of two) against what fp16 can store. Unscaled, more than half of the gradients flush to zero. Raise the loss scale S: every bar moves right by log₂ S; around 2¹²–2¹⁶ almost nothing underflows, and by 2²⁴ the largest gradients overflow to inf, which is the signal for dynamic loss scaling to halve S. Switch to bf16 and nothing is lost at any scale.</figcaption>
</figure>

**bf16 is not more accurate than fp16.** bf16 has less precision (8 vs 11 significant bits); it wins on range and stability, not on accuracy per value.

## Memory per parameter
Bytes per parameter when training with [[Momentum and Adam|Adam]]:

| | weights | grads | master copy | Adam $$m, v$$ | total |
|---|---|---|---|---|---|
| fp32 training | 4 B | 4 B | — | 8 B | 16 B |
| mixed (bf16) | 2 B | 2 B | 4 B | 8 B | 16 B |

Surprise: the parameter-related memory is the *same* 16 bytes per parameter (112 GB for a 7B model). The wins are elsewhere: activations are half the size, and the matmuls run on Tensor Cores. On an A100 that is roughly 312 TFLOP/s in bf16 versus roughly 19.5 TFLOP/s in plain fp32.

## Reductions stay in fp32
Summing thousands of bf16 numbers in bf16 loses most digits; softmax, norms, the loss and gradient accumulation across micro-batches should be fp32.

NVIDIA's Nemotron 3 Ultra (550B parameters, 2026) shows what happens otherwise. To save communication, its developers switched the accumulation of the output layer's gradient from fp32 to bf16. That layer also receives gradients from two auxiliary losses with weight 0.05 each, and in bf16 these small terms round away next to the main one. The loss diverged after about 8 trillion tokens; going back to an earlier checkpoint and to fp32 made training stable again ([report](https://arxiv.org/abs/2606.15007), section 2.7).

## autocast and GradScaler in PyTorch
PyTorch splits the recipe into two tools. `autocast` picks a precision for each operation: matmuls and convolutions run in 16 bits; softmax, layer norm and the loss run in fp32. `GradScaler` does the dynamic loss scaling. The comments refer to the [steps above](#one-mixed-precision-training-step).

```python
model = Net().cuda()                                  # fp32 parameters: the master copy
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)  # so m and v are fp32 too
scaler = torch.amp.GradScaler("cuda")                 # fp16 only; S starts at 65536

for x, y in loader:
    x, y = x.cuda(), y.cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = F.cross_entropy(model(x), y)           # steps 1-2: fp16 matmuls, fp32 loss
    scaler.scale(loss).backward()                     # steps 3-4: gradients times S
    scaler.unscale_(opt)                              # step 5: divide by S, look for inf
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)                                  # step 6, skipped if there was an inf
    scaler.update()                                   # adjust S: halve it or let it grow
    opt.zero_grad()
```

For bf16, write `dtype=torch.bfloat16` and drop the scaler: `loss.backward()`, clip, `opt.step()`. Here the parameters themselves are the fp32 master copy and their gradients are fp32 as well, so the count is again 4 + 4 + 8 = 16 bytes per parameter; the 16-bit copies of the weights exist only during the forward and backward pass.

Do not call `model.half()` or `model.bfloat16()` here. That casts the parameters themselves, the gradients and Adam states follow, and with no fp32 copy left you are back to pure 16-bit training, the green curve of Figure 2.

## Going below bf16
- [[Data Parallelism]] all-reduces gradients across GPUs, often in bf16 to halve the communication; ZeRO/FSDP shard the fp32 master weights and Adam states, the 12 of the 16 bytes per parameter above.
- [[Quantization]] pushes the same idea further for inference: no master copy is needed, so weights can drop to int8 or int4.
- fp8 training on H100-class GPUs uses the same recipe with a scale factor per tensor, or per small block of a tensor: loss scaling generalized to every tensor. DeepSeek-V3 (671B parameters) was trained this way, with fp8 matmuls and fp32 master weights. Its GPUs kept only about 14 bits when summing fp8 products, so the partial sums were moved to fp32 every 128 terms.
- 4-bit matmuls are the newest step: Nemotron 3 Ultra was pretrained on 20 trillion tokens in [[Quantization#MXFP4 and NVFP4|NVFP4]], with the embeddings, the attention projections and the last 16 of its 108 layers in higher precision.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For a 13B model trained with mixed-precision Adam, how many GB do the bf16 weights and gradients take, and how many the fp32 master copy and Adam states?</summary>

The bf16 weights and gradients are $$13 \times 10^9 \times 4 = 52$$ GB; the master copy and $$m, v$$ are $$13 \times 10^9 \times 12 = 156$$ GB, 208 GB in all. Three quarters of the training state is fp32 bookkeeping, which is why ZeRO and FSDP shard it first.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">If the forward pass only ever sees bf16 weights, why keep an fp32 copy at all?</summary>

Because the updates accumulate there. A typical update is far smaller than half the gap between bf16 numbers near the weight ($$0.0039$$ near 1.0), so added to a bf16 weight it rounds away and the model stops learning. In fp32 a hundred updates of $$5 \times 10^{-4}$$ add up to 0.05, and the bf16 copy cast from it carries that progress ([Why the master weights must be fp32](#why-the-master-weights-must-be-fp32)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague switches from fp32 to mixed-precision Adam to fit a model that is out of memory because of its parameters and optimizer state. Will that help?</summary>

No. Mixed precision still needs 16 bytes per parameter, the same as fp32 training: the 16-bit weights and gradients save 4 bytes, and the fp32 master copy adds them back. It halves the activations and runs the matmuls on Tensor Cores, but parameter memory needs sharding ([[ZeRO and FSDP]]) or fewer trainable parameters ([Memory](#memory-per-parameter)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In fp16 training, the largest gradient is about 0.5 and the smallest that matters is about $$10^{-7}$$. Which power-of-two loss scale $$S$$ is the largest that avoids overflow, and does it rescue the small gradients?</summary>

$$S = 2^{16} = 65{,}536$$: the largest gradient becomes 32,768, below 65,504, while $$2^{17}$$ would give 65,536 and overflow. The smallest becomes $$6.6 \times 10^{-3}$$, a normal fp16 number, far above the $$6 \times 10^{-8}$$ underflow limit.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A training run moves from fp16 to bf16. Which part of the recipe can usually be dropped, and which parts must stay?</summary>

Loss scaling can go: bf16 has fp32's exponent range, so gradients rarely underflow. The fp32 master weights and fp32 reductions (softmax, norms, the loss) must stay, because bf16 has even less precision than fp16, 8 significant bits against 11. The optimizer states normally stay in fp32 for the same reason.

</details>

## Learn more
- [Mixed Precision Training (Micikevicius et al.)](https://arxiv.org/abs/1710.03740): the original recipe — fp32 master weights, loss scaling, fp32 accumulation — with the gradient histogram that motivates scaling.
- [PyTorch: Automatic Mixed Precision examples](https://pytorch.org/docs/stable/notes/amp_examples.html): the same loop with gradient accumulation, gradient penalties and several models or optimizers.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the section on mixed-precision training (fp16, bf16, fp8) and its memory accounting.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the resource-accounting lecture on float formats, memory and mixed precision.
