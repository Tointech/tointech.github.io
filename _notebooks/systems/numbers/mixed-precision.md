---
title: Mixed-Precision Training
status: leaf
updated: 2026-12-05
order: 3
tags: [numerics, training]
aliases: [Mixed Precision]
---
> **Why it matters.** GPUs multiply 16-bit numbers many times faster than 32-bit ones, and 16-bit activations take half the memory — but training purely in 16 bits loses small updates and small gradients. Mixed-precision training does the heavy matrix math in bf16 or fp16 and keeps the few numerically sensitive pieces in fp32. It is the default way every large model, including every modern LLM, is trained.

**Builds on:** [[Floating-Point Numbers]] · [[Numerical Stability]] · [[Backpropagation]] · [[Momentum and Adam]]<br>**Leads to:** [[Quantization]] · [[Tensor Cores]] · [[FLOPs and Memory of a Transformer]] · [[Data Parallelism]]
{: .nb-path}

## Intuition
Think of a careful accountant who does rough arithmetic on a pocket calculator but keeps the ledger in ink. The many intermediate computations (matrix multiplies in the forward and backward pass) tolerate 2–3 significant digits. The **ledger** — the weights themselves, which receive millions of tiny updates — does not: in bf16, $$1.0 + 0.001$$ rounds back to $$1.0$$, so a 16-bit-only model can simply stop learning.

So we keep two copies of the weights: an **fp32 master copy** that receives the updates, and a **16-bit copy** used for computation. With fp16 there is a second problem — its small range — fixed by **loss scaling**.

## The idea
One training step (Figure 1):

1. Cast the fp32 master weights to bf16 (or fp16).
2. Forward pass with 16-bit inputs; [[Tensor Cores]] accumulate the dot products in fp32. Reductions that are sensitive (softmax, normalization statistics, the loss) run in fp32 ([[Numerical Stability]]).
3. fp16 only: multiply the loss by a scale $$S$$ (e.g. $$2^{16}$$) before backpropagating. By the [[Chain Rule]], every gradient is multiplied by $$S$$ too, which lifts tiny gradients into fp16's range.
4. Backward pass in 16 bits gives gradients $$S\, \nabla L$$.
5. Unscale in fp32: $$g = (S \nabla L)/S$$. If any value is `inf`/`NaN`, skip this step and halve $$S$$; after many good steps (e.g. 2000), double $$S$$ (**dynamic loss scaling**).
6. Update the fp32 master weights with the optimizer, whose states ([[Adam]]'s $$m$$ and $$v$$) are also fp32.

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

<figure class="nb-fig">
<svg viewBox="0 0 620 215" width="620" role="img" aria-label="Loss scaling shifts gradients into the fp16 representable range">
<rect class="fm" x="215.0" y="30" width="350.0" height="140"/>
<line class="ax" x1="40" y1="170" x2="600" y2="170"/>
<line class="ax" x1="75.0" y1="170" x2="75.0" y2="174"/>
<text class="ts tc" x="75.0" y="186">-40</text>
<line class="ax" x1="145.0" y1="170" x2="145.0" y2="174"/>
<text class="ts tc" x="145.0" y="186">-32</text>
<line class="ax" x1="215.0" y1="170" x2="215.0" y2="174"/>
<text class="ts tc" x="215.0" y="186">-24</text>
<line class="ax" x1="285.0" y1="170" x2="285.0" y2="174"/>
<text class="ts tc" x="285.0" y="186">-16</text>
<line class="ax" x1="355.0" y1="170" x2="355.0" y2="174"/>
<text class="ts tc" x="355.0" y="186">-8</text>
<line class="ax" x1="425.0" y1="170" x2="425.0" y2="174"/>
<text class="ts tc" x="425.0" y="186">0</text>
<line class="ax" x1="495.0" y1="170" x2="495.0" y2="174"/>
<text class="ts tc" x="495.0" y="186">8</text>
<line class="ax" x1="565.0" y1="170" x2="565.0" y2="174"/>
<text class="ts tc" x="565.0" y="186">16</text>
<text class="t tc" x="320.0" y="204">log₂ of gradient magnitude</text>
<path class="c2 thick" d="M40.0,170.0 L45.8,170.0 L51.7,170.0 L57.5,170.0 L63.3,170.0 L69.2,170.0 L75.0,170.0 L80.8,169.9 L86.7,169.8 L92.5,169.7 L98.3,169.5 L104.2,169.2 L110.0,168.6 L115.8,167.7 L121.7,166.4 L127.5,164.5 L133.3,161.7 L139.2,158.0 L145.0,152.9 L150.8,146.5 L156.7,138.6 L162.5,129.1 L168.3,118.2 L174.2,106.2 L180.0,93.6 L185.8,81.0 L191.7,69.1 L197.5,58.8 L203.3,50.8 L209.2,45.7 L215.0,44.0 L220.8,45.7 L226.7,50.8 L232.5,58.8 L238.3,69.1 L244.2,81.0 L250.0,93.6 L255.8,106.2 L261.7,118.2 L267.5,129.1 L273.3,138.6 L279.2,146.5 L285.0,152.9 L290.8,158.0 L296.7,161.7 L302.5,164.5 L308.3,166.4 L314.2,167.7 L320.0,168.6 L325.8,169.2 L331.7,169.5 L337.5,169.7 L343.3,169.8 L349.2,169.9 L355.0,170.0 L360.8,170.0 L366.7,170.0 L372.5,170.0 L378.3,170.0 L384.2,170.0 L390.0,170.0 L395.8,170.0 L401.7,170.0 L407.5,170.0 L413.3,170.0 L419.2,170.0 L425.0,170.0 L430.8,170.0 L436.7,170.0 L442.5,170.0 L448.3,170.0 L454.2,170.0 L460.0,170.0 L465.8,170.0 L471.7,170.0 L477.5,170.0 L483.3,170.0 L489.2,170.0 L495.0,170.0 L500.8,170.0 L506.7,170.0 L512.5,170.0 L518.3,170.0 L524.2,170.0 L530.0,170.0 L535.8,170.0 L541.7,170.0 L547.5,170.0 L553.3,170.0 L559.2,170.0 L565.0,170.0 L570.8,170.0 L576.7,170.0 L582.5,170.0 L588.3,170.0 L594.2,170.0 L600.0,170.0"/>
<path class="c1 thick dash" d="M180.0,170.0 L185.8,170.0 L191.7,170.0 L197.5,170.0 L203.3,170.0 L209.2,170.0 L215.0,170.0 L220.8,169.9 L226.7,169.8 L232.5,169.7 L238.3,169.5 L244.2,169.2 L250.0,168.6 L255.8,167.7 L261.7,166.4 L267.5,164.5 L273.3,161.7 L279.2,158.0 L285.0,152.9 L290.8,146.5 L296.7,138.6 L302.5,129.1 L308.3,118.2 L314.2,106.2 L320.0,93.6 L325.8,81.0 L331.7,69.1 L337.5,58.8 L343.3,50.8 L349.2,45.7 L355.0,44.0 L360.8,45.7 L366.7,50.8 L372.5,58.8 L378.3,69.1 L384.2,81.0 L390.0,93.6 L395.8,106.2 L401.7,118.2 L407.5,129.1 L413.3,138.6 L419.2,146.5 L425.0,152.9 L430.8,158.0 L436.7,161.7 L442.5,164.5 L448.3,166.4 L454.2,167.7 L460.0,168.6 L465.8,169.2 L471.7,169.5 L477.5,169.7 L483.3,169.8 L489.2,169.9 L495.0,170.0 L500.8,170.0 L506.7,170.0 L512.5,170.0 L518.3,170.0 L524.2,170.0 L530.0,170.0 L535.8,170.0 L541.7,170.0 L547.5,170.0 L553.3,170.0 L559.2,170.0 L565.0,170.0 L570.8,170.0 L576.7,170.0 L582.5,170.0 L588.3,170.0 L594.2,170.0 L600.0,170.0"/>
<line class="cm dash" x1="215.0" y1="30" x2="215.0" y2="170"/>
<line class="cm dash" x1="302.5" y1="30" x2="302.5" y2="170"/>
<line class="cm dash" x1="565.0" y1="30" x2="565.0" y2="170"/>
<text class="ts tc" x="215.0" y="24">2⁻²⁴ smallest</text>
<text class="ts tc" x="302.5" y="42">2⁻¹⁴ normal</text>
<text class="ts tc" x="565.0" y="24">65,504 ≈ 2¹⁶</text>
<text class="ts" x="48.8" y="70">flushed</text><text class="ts" x="48.8" y="83">to zero</text>
<text class="t" x="118.8" y="62.9">raw grads</text>
<text class="t" x="398.8" y="62.9">× S = 2¹⁶</text>
</svg>
<figcaption>Figure 2. Why fp16 needs loss scaling (illustrative distribution). fp16 can represent magnitudes only in the shaded window, from 2⁻²⁴ to 65,504. If raw gradients (orange) are centred near 2⁻²⁴, half of them flush to zero. Multiplying the loss by S = 2¹⁶ shifts every log₂ magnitude right by 16 (blue), into the window.</figcaption>
</figure>

## Worked example
**1. The lost update.** A weight $$w = 1.0$$ gets an update of $$5 \times 10^{-4}$$ at each of 100 steps.

- Pure bf16: the gap above 1.0 is $$2^{-7} = 0.0078$$, half of that is $$0.0039 > 0.0005$$, so every sum rounds back to 1.0. After 100 steps, $$w = 1.0$$ — no learning.
- fp32 master: $$w = 1.0 + 100 \times 0.0005 = 1.05$$ (fp32 gives 1.0499964). Cast to bf16 for the next forward pass it is 1.046875 — the computation copy is coarse, but the progress is kept.

**2. Loss scaling in fp16.** A gradient of $$10^{-8}$$ is below fp16's smallest subnormal ($$2^{-24} \approx 6.0 \times 10^{-8}$$), so it becomes 0.

- With $$S = 1024$$: $$1.024 \times 10^{-5}$$ is a subnormal in fp16, stored as $$1.0252 \times 10^{-5}$$; unscaled in fp32 it is $$1.0012 \times 10^{-8}$$ (0.1% error).
- With $$S = 2^{16} = 65536$$: $$6.55 \times 10^{-4}$$ is a normal fp16 number; unscaled it is $$0.99972 \times 10^{-8}$$ (0.03% error).
- But a gradient of $$2 \times 10^{-3}$$ becomes $$131$$, and anything above about 1.0 would exceed 65,504 and overflow — the step is skipped and $$S$$ halved. Dynamic scaling keeps $$S$$ as large as possible without overflow.

**3. Memory per parameter with Adam.**

| | weights | grads | master copy | Adam $$m, v$$ | total |
|---|---|---|---|---|---|
| fp32 training | 4 B | 4 B | — | 8 B | 16 B |
| mixed (bf16) | 2 B | 2 B | 4 B | 8 B | 16 B |

Surprise: the parameter-related memory is the *same* 16 bytes per parameter (112 GB for a 7B model). The wins are elsewhere: activations are half the size, and the matmuls run on Tensor Cores — on an A100, roughly 312 TFLOP/s in bf16 versus roughly 19.5 TFLOP/s in plain fp32.

## Where it shows up
- [[Tensor Cores]] are what make 16-bit (and fp8) matmuls fast; they multiply in low precision and accumulate in fp32.
- [[FLOPs and Memory of a Transformer]]: the 16 bytes per parameter above is the starting point for every "will it fit?" calculation.
- [[Data Parallelism]] all-reduces gradients across GPUs, often in bf16 to halve the communication; ZeRO/FSDP shard the fp32 master weights and Adam states.
- [[Quantization]] pushes the same idea further for inference: no master copy is needed, so weights can drop to int8 or int4.
- fp8 training on H100-class GPUs uses the same recipe with per-tensor scale factors — loss scaling generalized to every tensor.

## Pitfalls
- **Casting the optimizer state to 16 bits.** Adam's $$v$$ holds squared gradients (often $$< 10^{-8}$$) and its $$\epsilon = 10^{-8}$$ rounds to 0 in fp16; keep optimizer states in fp32.
- **Doing reductions in 16 bits.** Summing thousands of bf16 numbers in bf16 loses most digits; softmax, norms, the loss and gradient accumulation across micro-batches should be fp32.
- **Assuming bf16 always beats fp16.** bf16 has less precision (8 vs 11 significant bits); it wins on range and stability, not on accuracy per value.

## Learn more
- [Mixed Precision Training (Micikevicius et al.)](https://arxiv.org/abs/1710.03740): the original recipe — fp32 master weights, loss scaling, fp32 accumulation — with the gradient histogram that motivates scaling.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the section on mixed-precision training (fp16, bf16, fp8) and its memory accounting.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the resource-accounting lecture on float formats, memory and mixed precision.
