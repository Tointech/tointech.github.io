---
title: FLOPs and Memory of a Transformer
status: leaf
updated: 2026-12-05
order: 1
tags: [scaling, transformer]
aliases: [Counting FLOPs]
---
> **Why it matters.** Before you train or serve a model you should know, within a factor of two, how many FLOPs it needs, how many bytes it occupies, and how long that will take on your GPUs. A few multiplications answer "does a 7B model fit on one GPU?", "how many GPU-days is this run?" and "why is generation slow?" — and they explain why sharding, FlashAttention and the KV cache exist.

**Builds on:** [[Transformer]] · [[Matrix Multiplication]] · [[Backpropagation]] · [[Momentum and Adam|Adam]] · [[Mixed-Precision Training]] · [[Roofline Model]]<br>**Leads to:** [[Data Parallelism]] · [[Model Parallelism]] · [[FlashAttention]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Intuition
A Transformer is almost entirely [[Matrix Multiplication|matrix multiplications]]. Multiplying an $$m \times k$$ matrix by a $$k \times n$$ matrix takes $$mkn$$ multiply-adds, i.e. $$2mkn$$ FLOPs. When one token passes through a linear layer with weight matrix $$W$$, every weight is used in exactly one multiply-add. So the rule of thumb is simply: **2 FLOPs per parameter per token** for the forward pass.

Memory is bookkeeping too: count the **bytes per parameter** for everything you must keep (weights, gradients, optimizer state), then add the activations and caches that grow with batch size and sequence length.

## The idea
**Parameters.** With model width $$d$$, $$L$$ layers, an MLP of width $$4d$$ and vocabulary $$V$$, each layer has four $$d \times d$$ attention projections and two $$d \times 4d$$ MLP matrices (Figure 1):

$$
N \approx L \cdot (4d^2 + 8d^2) + Vd = 12 L d^2 + Vd ,
$$

ignoring biases and norms (they are $$O(d)$$, negligible). Gated MLPs (SwiGLU) use three matrices of width about $$\tfrac{8}{3}d$$, which keeps the same $$8d^2$$.

<figure class="nb-fig">
<svg viewBox="0 0 500 200" width="500" role="img" aria-label="Weight matrices of one Transformer layer drawn as d by d squares">
<text class="tb" x="20" y="24">attention: 4 × (d × d)</text>
<rect class="f1" fill-opacity="0.35" x="20" y="40" width="36" height="36"/>
<rect class="ax" x="20" y="40" width="36" height="36"/>
<text class="t tc" x="38.0" y="63.0">Q</text>
<rect class="f1" fill-opacity="0.35" x="66" y="40" width="36" height="36"/>
<rect class="ax" x="66" y="40" width="36" height="36"/>
<text class="t tc" x="84.0" y="63.0">K</text>
<rect class="f1" fill-opacity="0.35" x="112" y="40" width="36" height="36"/>
<rect class="ax" x="112" y="40" width="36" height="36"/>
<text class="t tc" x="130.0" y="63.0">V</text>
<rect class="f1" fill-opacity="0.35" x="158" y="40" width="36" height="36"/>
<rect class="ax" x="158" y="40" width="36" height="36"/>
<text class="t tc" x="176.0" y="63.0">O</text>
<text class="tb" x="230" y="24">MLP: (d × 4d) + (4d × d)</text>
<rect class="f2" fill-opacity="0.35" x="230" y="40" width="144" height="36"/>
<path class="ax thin" stroke-opacity="0.4" d="M266,40v36 M302,40v36 M338,40v36"/>
<rect class="ax" x="230" y="40" width="144" height="36"/>
<text class="t tc" x="302" y="63.0">W_up</text>
<rect class="f2" fill-opacity="0.35" x="394" y="40" width="36" height="144"/>
<path class="ax thin" stroke-opacity="0.4" d="M394,76h36 M394,112h36 M394,148h36"/>
<rect class="ax" x="394" y="40" width="36" height="144"/>
<text class="t" x="438" y="117">W_down</text>
<text class="ts" x="20" y="100">each square = d × d = d² weights</text>
<text class="t" x="20" y="136">4d² + 8d² = 12d² parameters per layer</text>
<text class="ts" x="20" y="156">d = 4096, 32 layers: 12 · 4096² · 32 ≈ 6.4 B</text>
<text class="ts" x="20" y="174">+ embeddings 32,000 × 4096 ≈ 0.13 B</text>
</svg>
<figcaption>Figure 1. One Transformer layer in units of d × d: four attention projections (blue) and an MLP whose up- and down-projections are four squares each (orange). Twelve squares, so about 12d² parameters per layer.</figcaption>
</figure>

**Compute.** Per token, the forward pass costs about $$2N$$ FLOPs. The backward pass costs about twice that, because each linear layer needs two matmuls of the same size: one for the gradient with respect to its input (to keep [[Backpropagation]] going) and one for the gradient with respect to its weights. Hence, for training on $$D$$ tokens:

$$
C_{\text{train}} \approx 6 N D .
$$

Attention adds a term that does not involve parameters: the scores $$QK^\top$$ and the weighted sum with $$V$$ each cost about $$2 n_{\text{ctx}} d$$ FLOPs per token per layer, so the forward pass gets an extra $$4 L\, n_{\text{ctx}}\, d$$ per token. Relative to $$2N \approx 24 L d^2$$ this is $$n_{\text{ctx}} / (6d)$$: small for short contexts, dominant for very long ones.

**Memory.** Bytes per parameter:

- *Inference in bf16:* 2 bytes per parameter (weights only), plus the [[KV Cache]].
- *Training with [[Mixed-Precision Training|mixed precision]] and [[Momentum and Adam|Adam]]:* bf16 weights (2) + bf16 gradients (2) + fp32 master weights (4) + Adam first moment $$m$$ (4) + second moment $$v$$ (4) $$= 16$$ bytes per parameter.
- *Activations* saved for the backward pass grow with batch size $$b$$, sequence length $$s$$ and $$L$$. A commonly used estimate for 16-bit training is about $$34\, s b d$$ bytes per layer, plus $$5\, a s^2 b$$ bytes if the $$a$$ heads' attention-score matrices are stored.
- *KV cache* at inference: for each token and layer, keep one key and one value vector per KV head: $$2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot (\text{bytes per number})$$ bytes per token.

**Utilization.** Model FLOPs utilization (MFU) is the achieved $$6N \times$$ (tokens per second) divided by the GPU's peak FLOP/s. Well-tuned large runs often land somewhere around 30–50%.

<figure class="nb-fig">
<svg viewBox="0 0 640 195" width="640" role="img" aria-label="Memory of a 7B model: 16 GB for inference, 112 GB for training state">
<text class="t" x="10" y="59">inference, bf16</text>
<rect class="f1" fill-opacity="0.35" x="170.0" y="40" width="49.0" height="28"/>
<rect class="ax thin" x="170.0" y="40" width="49.0" height="28"/>
<text class="ts tc" x="194.5" y="58">weights 14</text>
<rect class="f2" fill-opacity="0.6" x="219.0" y="40" width="7.4" height="28"/>
<rect class="ax thin" x="219.0" y="40" width="7.4" height="28"/>
<text class="tb" x="232.3" y="59">16.1 GB</text>
<text class="ts" x="276.4" y="34">+ KV cache 2.1 (4096 tokens)</text>
<text class="t" x="10" y="119">training, Adam</text>
<rect class="f1" fill-opacity="0.35" x="170.0" y="100" width="49.0" height="28"/>
<rect class="ax thin" x="170.0" y="100" width="49.0" height="28"/>
<text class="ts tc" x="194.5" y="118">W 14</text>
<rect class="f2" fill-opacity="0.35" x="219.0" y="100" width="49.0" height="28"/>
<rect class="ax thin" x="219.0" y="100" width="49.0" height="28"/>
<text class="ts tc" x="243.5" y="118">grad 14</text>
<rect class="f3" fill-opacity="0.45" x="268.0" y="100" width="98.0" height="28"/>
<rect class="ax thin" x="268.0" y="100" width="98.0" height="28"/>
<text class="ts tc" x="317.0" y="118">fp32 copy 28</text>
<rect class="f3" fill-opacity="0.3" x="366.0" y="100" width="98.0" height="28"/>
<rect class="ax thin" x="366.0" y="100" width="98.0" height="28"/>
<text class="ts tc" x="415.0" y="118">Adam m 28</text>
<rect class="f3" fill-opacity="0.15" x="464.0" y="100" width="98.0" height="28"/>
<rect class="ax thin" x="464.0" y="100" width="98.0" height="28"/>
<text class="ts tc" x="513.0" y="118">Adam v 28</text>
<text class="tb" x="568.0" y="119">112 GB</text>
<line class="ax" x1="170" y1="150" x2="590.0" y2="150"/>
<line class="ax" x1="170.0" y1="150" x2="170.0" y2="155"/>
<text class="ts tc" x="170.0" y="168">0</text>
<line class="ax" x1="240.0" y1="150" x2="240.0" y2="155"/>
<text class="ts tc" x="240.0" y="168">20</text>
<line class="ax" x1="310.0" y1="150" x2="310.0" y2="155"/>
<text class="ts tc" x="310.0" y="168">40</text>
<line class="ax" x1="380.0" y1="150" x2="380.0" y2="155"/>
<text class="ts tc" x="380.0" y="168">60</text>
<line class="ax" x1="450.0" y1="150" x2="450.0" y2="155"/>
<text class="ts tc" x="450.0" y="168">80</text>
<line class="ax" x1="520.0" y1="150" x2="520.0" y2="155"/>
<text class="ts tc" x="520.0" y="168">100</text>
<line class="ax" x1="590.0" y1="150" x2="590.0" y2="155"/>
<text class="ts tc" x="590.0" y="168">120</text>
<text class="ts tc" x="380.0" y="186">GB (excluding activations)</text>
<line class="c2 thick dash" x1="450.0" y1="20" x2="450.0" y2="150"/>
<text class="ts" x="332.0" y="90">one A100 80GB →</text>
</svg>
<figcaption>Figure 2. A 7B-parameter model. Serving it in bf16 needs 14 GB of weights plus the KV cache; training it with mixed-precision Adam needs 16 bytes per parameter = 112 GB before any activations — more than one 80 GB GPU holds.</figcaption>
</figure>

## Worked example
Take a 7B-class model with $$d = 4096$$, $$L = 32$$, $$32$$ heads of size $$d_{\text{head}} = 128$$, and a vocabulary of $$V = 32{,}000$$.

1. **Parameters.** $$12 \cdot 4096^2 \cdot 32 = 6{,}442{,}450{,}944 \approx 6.4$$B in the layers, plus $$32{,}000 \cdot 4096 \approx 0.13$$B for the input embedding (another 0.13B if the output layer is separate): about 6.6–6.7B. Below we round to $$N = 7 \times 10^9$$.
2. **Weights.** In bf16: $$7 \times 10^9 \times 2 \text{ B} = 14$$ GB. Training state: $$7 \times 10^9 \times 16 \text{ B} = 112$$ GB, which already exceeds one A100 80GB, so the optimizer state must be sharded ([[ZeRO]]) or the model split ([[Model Parallelism]]).
3. **Training compute** for $$D = 2 \times 10^{12}$$ tokens: $$6 \cdot 7 \times 10^9 \cdot 2 \times 10^{12} = 8.4 \times 10^{22}$$ FLOPs. An A100 peaks at roughly 312 TFLOP/s in dense bf16; at 40% MFU that is about $$1.25 \times 10^{14}$$ FLOP/s, so the run needs about $$6.7 \times 10^8$$ GPU-seconds $$\approx 7{,}800$$ GPU-days — roughly 7.6 days on 1,024 A100s.
4. **Attention overhead** at $$n_{\text{ctx}} = 4096$$: $$4 \cdot 32 \cdot 4096 \cdot 4096 \approx 2.1 \times 10^9$$ extra FLOPs per token, versus $$2N \approx 1.4 \times 10^{10}$$: about 15% more.
5. **Activations** for one 4096-token sequence ($$b = 1$$): $$34 \cdot 4096 \cdot 4096 \cdot 32 \approx 18$$ GB, plus $$5 \cdot 32 \cdot 4096^2 \cdot 32 \approx 86$$ GB if every layer stored its attention scores. That second number is why [[FlashAttention]] never materializes the score matrix.
6. **Generation.** The KV cache costs $$2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288$$ bytes $$= 0.5$$ MiB per token, so 2 GiB for a 4096-token context (32 GiB for a batch of 16). Each decoding step at batch size 1 must also read all 14 GB of weights; at roughly 2 TB/s of HBM bandwidth (A100 80GB) that alone takes about 7 ms, i.e. at most ~140 tokens/s — however many FLOP/s the GPU has.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":32,"kv_heads":32,"head_dim":128,"context":4096,"batch":16,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Try it: the 7B model of step 6, serving a batch of 16 requests of 4096 tokens: 0.5 MiB per token, 32 GiB of cache on top of 14 GB of weights. Cut the KV heads from 32 to 8 (grouped-query attention) or the bytes from 2 to 1 (fp8 cache) and see how many more requests or tokens fit in 80 GB.</figcaption>
</figure>

## Where it shows up
- [[Data Parallelism]]: the 16 bytes/parameter of training state is what [[ZeRO]] and [[FSDP]] shard across GPUs.
- [[Model Parallelism]]: when weights or activations do not fit on one GPU, layers or matrices are split, and the FLOP count tells you how much communication you can hide.
- [[FlashAttention]] removes the $$O(n_{\text{ctx}}^2)$$ attention-score memory and its HBM traffic, without changing the FLOPs.
- [[KV Cache]]: the per-token formula above sets the batch size and context length you can serve; [[Quantization]] of weights and cache shrinks the bytes.
- [[Roofline Model]]: training matmuls are compute-bound (high FLOPs per byte), while batch-1 decoding is memory-bound (about 2 FLOPs per 2-byte weight read).

## Pitfalls
- **FLOPs vs FLOP/s.** FLOPs is an amount of work, FLOP/s a rate; time = FLOPs / (achieved FLOP/s), and achieved is well below peak.
- **6ND is a floor.** Activation recomputation (checkpointing) adds another forward pass (about $$8ND$$), and long contexts add the attention term.
- **GB vs GiB.** $$10^9$$ vs $$2^{30}$$ bytes differ by 7%; GPU memory is usually quoted in GB, tools often print GiB.

## Learn more
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lecture on resource accounting (counting FLOPs and memory for training).
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapter on Transformer math (parameter, FLOP and memory counts) and the one on inference.
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): KV cache size, memory-bound vs compute-bound decoding, with worked numbers.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the section on memory usage in training (weights, gradients, optimizer states, activations).
