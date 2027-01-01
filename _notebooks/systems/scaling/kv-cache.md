---
title: KV Cache
updated: 2027-01-01
order: 10
tags: [scaling, inference]
---
> **Why it matters.** When a language model generates text one token at a time, the keys and values of all earlier tokens never change, so recomputing them at every step would be pure waste. Caching them makes each decoding step cheap in FLOPs, but the cache becomes the main consumer of GPU memory and bandwidth in LLM serving. Its size decides how many users one GPU can serve, which is why grouped-query attention, fp8 caches and paged memory exist.

**Builds on:** [[Attention]] · [[Next-Token Prediction]] · [[Quantization]] · [[Memory Hierarchy and Bandwidth]] · [[Roofline Model]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]]<br>**Leads to:** [[Inference Serving]]
{: .nb-path}

## What generation recomputes
A decoder-only [[Language Models|language model]] generates by [[Next-Token Prediction|next-token prediction]]: run the model on the prefix $$x_1, \dots, x_t$$, sample $$x_{t+1}$$ from the last position's distribution ([[Decoding and Sampling]]), append it, repeat.

Done literally, every step runs the whole prefix through the model again: 1 token, then 2, then 3, and so on. Writing 1,000 tokens this way processes $$1 + 2 + \dots + 1000 = 500{,}500$$ tokens, although only 1,000 of them were new. In general, with $$N$$ parameters, step $$t$$ costs about $$2N t$$ FLOPs, so generating $$T$$ tokens costs about $$2N \sum_t t \approx N T^2$$: quadratic in the length, and almost all of it is repeated work.

Why repeated? Because earlier tokens cannot see later ones. In "The cat sat", the causal mask lets "cat" look only at "The" and itself. When "sat" is added, nothing that "cat" looks at has changed, so the model computes exactly the same numbers for "cat" as before.

To check this for every layer, look at what one layer computes for token $$i$$. Its query, key and value are linear maps of that token's hidden state, $$q_i = h_i W_Q$$, $$k_i = h_i W_K$$, $$v_i = h_i W_V$$. So it is enough to show that $$h_i$$ in every layer depends only on tokens $$1, \dots, i$$. Go up layer by layer:

- in layer 1, $$h_i$$ is the embedding of $$x_i$$ plus its position: it depends on token $$i$$ only;
- if every hidden state $$h_j$$ with $$j \le i$$ in layer $$\ell$$ depends only on tokens $$\le j$$, then layer $$\ell$$'s attention output at position $$i$$ mixes only $$v_1, \dots, v_i$$, so $$h_i$$ in layer $$\ell + 1$$ again depends only on tokens $$\le i$$.

Appending token $$t+1$$ therefore changes **nothing** about positions $$1, \dots, t$$ in any layer. Their keys and values are the same numbers at every later step. The only new work at step $$t+1$$ is the new token's own path through the network: its projections, its MLPs, and its attention over the earlier tokens.

## The cache
So store them. For every layer, keep a growing matrix of keys and one of values. At each decoding step:

1. run the new token through each layer, computing its $$q$$, $$k$$, $$v$$;
2. **append** $$k$$ and $$v$$ to that layer's cache;
3. attend: scores $$q \cdot k_j / \sqrt{d_{\text{head}}}$$ against all $$t$$ cached keys, softmax, weighted sum of the $$t$$ cached values.

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="One decoding step: the new token query attends to all cached keys and values; one new key and value column is appended per layer">
<text class="t" x="10" y="60">K cache</text>
<rect class="f1" fill-opacity="0.35" x="90" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="124" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="158" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="192" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="226" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="260" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="294" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="328" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="362" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="396" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="430" y="40" width="31" height="28"/>
<rect class="f2" fill-opacity="0.8" x="464" y="40" width="31" height="28"/>
<text class="t" x="10" y="170">V cache</text>
<rect class="f3" fill-opacity="0.35" x="90" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="124" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="158" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="192" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="226" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="260" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="294" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="328" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="362" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="396" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="430" y="150" width="31" height="28"/>
<rect class="f2" fill-opacity="0.8" x="464" y="150" width="31" height="28"/>
<text class="ts tc" x="105" y="30">The</text>
<text class="ts tc" x="139" y="30">cat</text>
<text class="ts tc" x="173" y="30">sat</text>
<text class="ts tc" x="207" y="30">on</text>
<text class="ts tc" x="241" y="30">the</text>
<text class="ts tc" x="275" y="30">mat</text>
<text class="ts tc" x="309" y="30">and</text>
<text class="ts tc" x="343" y="30">then</text>
<text class="ts tc" x="377" y="30">it</text>
<text class="ts tc" x="411" y="30">fell</text>
<text class="ts tc" x="445" y="30">a</text>
<text class="ts tc" x="479" y="30">new</text>
<rect class="f2" fill-opacity="0.8" x="528" y="100" width="60" height="28"/><text class="t tc" x="558" y="119">q (new)</text>
<line class="c1 thin" x1="528" y1="108" x2="105" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="139" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="173" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="207" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="241" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="275" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="309" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="343" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="377" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="411" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="445" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="479" y2="69"/>
<text class="ts" x="90" y="198">blue: the new query scores every cached key; green: the softmax weights mix every cached value</text>
<line class="c3 thin dash" x1="528" y1="122" x2="105" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="139" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="173" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="207" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="241" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="275" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="309" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="343" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="377" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="411" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="445" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="479" y2="150"/>
<text class="ts" x="90" y="216">orange: the key and value of the new token, computed once and appended</text>
<text class="ts" x="90" y="234">the same strips exist in every layer (and for every KV head)</text>
</svg>
<figcaption>Figure 1. One decoding step in one layer. The new token computes its key and value once and appends them (orange); its query scores all cached keys, and the softmax weights mix all cached values. The other tokens' keys and values are reused, never recomputed.</figcaption>
</figure>

The cost of a step is now about $$2N$$ FLOPs for the weights, plus attention over the cache, which grows linearly in $$t$$ ($$4 \, t \, d$$ per layer, [[FLOPs and Memory of a Transformer#Attention FLOPs|Attention FLOPs]]), instead of $$2Nt$$. For a prompt of 1,000 tokens followed by 1,000 generated ones, the weight FLOPs of the generation phase drop from $$2N \sum_{t=1001}^{2000} t \approx 2N \cdot 1.5 \times 10^6$$ to $$2N \cdot 1000$$: 1,500× less. Nobody generates without a cache.

## How big it is
Per token, each layer stores one key and one value vector for each of its $$n_{\text{kv}}$$ key/value heads, each of size $$d_{\text{head}}$$. With $$L$$ layers and $$b$$ bytes per number:

$$
\text{cache bytes per token} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b .
$$

The 2 counts keys and values. Total cache memory multiplies this by the context length and the number of sequences in the batch.

**A 7B-class model** with $$L = 32$$, 32 KV heads of size 128, in bf16 ($$b = 2$$):

$$
2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288 \text{ bytes} = 0.5 \text{ MiB per token}.
$$

A 4096-token context needs $$4096 \times 0.5$$ MiB $$= 2$$ GiB, and a batch of 16 such sequences 32 GiB: more than twice the 14 GB of weights.

**Llama 2 70B** uses [[Attention#Sharing keys and values with MQA and GQA|grouped-query attention]] with 8 KV heads over its 80 layers:

$$
2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 = 327{,}680 \text{ bytes} = 320 \text{ KiB per token},
$$

1.25 GiB for 4096 tokens, less per token than the 7B model with full multi-head attention, despite being ten times larger.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":32,"kv_heads":32,"head_dim":128,"context":4096,"batch":1,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Try it: a 7B-class model (32 layers, 32 KV heads of size 128, bf16) needs 2 GiB of cache per 4096-token request. Raise the batch until the cache fills what is left of the GPU after the 14 GB of weights, at about 30 requests. Then set KV heads to 8: the same batch needs a quarter of the memory, so you can raise it again, to about 120 requests.</figcaption>
</figure>

## Prefill and decode
Serving a request has two phases with opposite performance profiles.

**Prefill** processes the whole prompt of $$P$$ tokens in one forward pass, in parallel, and writes all their keys and values into the cache. Every weight matrix multiplies a $$P \times d$$ block of activations, so each weight byte read from HBM is used about $$P$$ times. The arithmetic intensity is about $$P$$ FLOPs per byte ([[Arithmetic Intensity and the Roofline Model#Only as intense as the smallest dimension|Roofline Model]]), above the A100's ridge of about 156 for any prompt of a few hundred tokens: prefill is **compute-bound**, and [[FlashAttention]] handles its attention.

**Decode** produces one token per sequence per step. Each step must read every weight and, for each sequence, its whole cache, to do a few FLOPs per byte. It is **memory-bound**, and its speed is set by bytes divided by HBM bandwidth ([[Memory Hierarchy and Bandwidth#How fast can a 7B model talk?|How fast can a 7B model talk?]]).

### Batching helps the weights, not the cache
Serving $$B$$ sequences together makes each decode step a $$B \times d$$ by $$d \times d$$ matmul: the weights are read once and used $$B$$ times, so their cost per token falls as $$1/B$$. That is why servers batch ([[Inference Serving]]).

The attention part does not get this benefit. Each sequence attends to *its own* cache, so a bigger batch reads proportionally more cache bytes. For the 7B model above, with 14 GB of weights and 2.15 GB (2 GiB) of cache per 4096-token sequence, each generated token pays for:

| batch $$B$$ | weights read per token | cache read per token |
|---|---|---|
| 1 | 14 GB | 2.15 GB |
| 10 | 1.4 GB | 2.15 GB |
| 30 | 0.47 GB | 2.15 GB |

From a batch of 7 on, most of the bytes are cache.

Reading these bytes is also what limits the speed. To see why, count the attention FLOPs and bytes for one sequence with $$t$$ cached tokens, $$h$$ query heads and $$n_{\text{kv}}$$ KV heads per layer:

$$
\text{FLOPs} = 2 \cdot 2 \cdot h \, d_{\text{head}} \, t \ \ (\text{scores and weighted sum}), \qquad \text{bytes} = 2 \cdot n_{\text{kv}} \, d_{\text{head}} \, t \cdot 2 \ \ (\text{read } K \text{ and } V \text{ in bf16}),
$$

$$
\text{intensity} = \frac{4 h \, d_{\text{head}} \, t}{4 n_{\text{kv}} \, d_{\text{head}} \, t} = \frac{h}{n_{\text{kv}}} \text{ FLOPs per byte}.
$$

With multi-head attention ($$h = n_{\text{kv}}$$) that is 1 FLOP per byte, whatever the batch or the context. Grouped-query attention raises it to the group size ($$h / n_{\text{kv}} = 8$$ for Llama 2 70B), which is still far below the ridge. Decode attention is memory-bound by construction, and at long contexts and large batches **the cache, not the weights, dominates the bytes of every step**.

## How many users fit on one A100
Serve a 7B model in bf16 on an A100 80GB with 4096-token requests. The weights take 14 GB, leaving about 66 GB for the cache (ignoring activations and framework overhead, which take a few GB in practice).

**Full multi-head attention** (32 KV heads): 2 GiB $$\approx 2.15$$ GB per request, so

$$
\left\lfloor \frac{66}{2.15} \right\rfloor = 30 \text{ requests}.
$$

A decode step then reads $$14 + 30 \cdot 2.15 \approx 78$$ GB, about 39 ms at 2.0 TB/s, for 30 tokens: about 770 tokens/s. Five sixths of the bytes are cache.

**Grouped-query attention with 8 KV heads** (as in Mistral 7B and Llama 3 8B, which have 32 layers, 32 query heads and 8 KV heads of size 128): 0.5 GiB $$\approx 0.54$$ GB per request, so 122 requests fit. The step reads about $$14 + 122 \cdot 0.54 \approx 80$$ GB, again about 40 ms, but now for 122 tokens: about 3,100 tokens/s, 4× the throughput from the same memory and bandwidth.

The point generalizes. Per-token throughput in decode is roughly (HBM bandwidth) / (bytes per token), and at scale the bytes per token are mostly cache. Every byte removed from the cache is both memory for more users and time saved on every step.

## Making the cache smaller
Each factor of the size formula has been attacked.

- **Fewer KV heads ($$n_{\text{kv}}$$).** Multi-query attention keeps one KV head, grouped-query attention a few ([[Attention#Sharing keys and values with MQA and GQA|MQA and GQA]]). Going from 32 to 8 KV heads cuts the cache 4× at little cost in quality, which is why GQA is now standard. Multi-head latent attention (used in DeepSeek-V2 to V3.2) goes further: for each token and layer it caches one compressed latent vector, from which keys and values are reconstructed, plus a short key shared by all heads that carries the position. In DeepSeek-V3 that is 61 layers × (512 + 64) numbers, about 69 KiB per token in bf16, less than a quarter of Llama 2 70B's.
- **Fewer bytes ($$b$$).** [[Quantization|Quantizing]] the cache to int8 or fp8 halves it, int4 quarters it. Keys tend to have outlier channels, so per-channel or per-group scales matter here as they do for weights.
- **Fewer tokens ($$t$$).** Sliding-window attention lets each token attend only to the last $$W$$ tokens, so the cache stops growing at $$W$$ per layer; some models alternate window layers with full-attention layers. Eviction schemes drop tokens judged unimportant, at some risk to quality.
- **Fewer layers holding their own cache.** Some architectures share one layer's keys and values across neighbouring layers. [[State-Space Models#Hybrids|Hybrid models]] go further and replace most attention layers with recurrent ones, whose state keeps a fixed size however long the context gets.

Figure 2 shows the first of these: how many key and value heads the queries share.

<figure class="nb-fig">
<img src="/assets/img/notebook/kv-cache-gqa.png" alt="Three panels of coloured bars for values (orange), keys (red) and queries (blue). Multi-head: eight value heads, eight key heads and eight query heads, each query linked to its own key. Grouped-query: four value and four key heads, each linked to a pair of the eight query heads. Multi-query: one value and one key head, linked to all eight query heads." width="640" loading="lazy">
<figcaption>Figure 2. Multi-head, grouped-query and multi-query attention with eight query heads. Only keys and values (red and orange) are cached, so the cache shrinks with the number of KV heads: by 2× for the four groups drawn here, and by 8× for multi-query attention, while every query head is kept.
<span class="nb-credit">Source: Ainslie et al. (2023), <a href="https://arxiv.org/abs/2305.13245">GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

### Paged memory
A cache that grows one token at a time is awkward to allocate. A naive server reserves a contiguous buffer for the maximum length of each request up front. Most requests end far earlier, so much of the reserved memory is never used, and the gaps between buffers of different sizes fragment the rest. Figure 3 shows the three kinds of waste.

<figure class="nb-fig">
<img src="/assets/img/notebook/kv-cache-fragmentation.svg" alt="A row of memory slots holding the KV cache of two requests. Request A: seven slots for its prompt tokens, one slot for a token already generated, one slot for the current iteration, two reserved slots for future tokens, then 2038 slots that will never be used. Then two empty slots between the buffers, labelled external fragmentation. Request B: three prompt slots, one current slot, one reserved slot, then 507 slots never used." width="680" loading="lazy">
<figcaption>Figure 3. KV cache memory under contiguous pre-allocation, for two requests (one word per slot). Each buffer is sized for the maximum length, so beyond the slots in use it holds <em>reserved</em> slots that will be filled later, and a long tail that the request ends before reaching (<em>internal fragmentation</em>: 2038 slots for request A, 507 for B). The gap between the two buffers is too small for another request (<em>external fragmentation</em>). Paging removes the tail and the gaps.
<span class="nb-credit">Source: Kwon et al. (2023), <a href="https://arxiv.org/abs/2309.06180">Efficient Memory Management for Large Language Model Serving with PagedAttention</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

vLLM's **PagedAttention** borrows virtual memory from operating systems. The cache is stored in small blocks of a fixed size (16 tokens in the paper; vLLM's default has been 64 since version 0.34), which may lie anywhere in memory. A per-sequence block table records where each block is, and the attention kernel follows the table. A sequence takes a new block only when its last one is full, so waste is under one block per sequence. With blocks of 16, a request of 100 tokens takes 7 blocks and wastes 12 slots.

Blocks can also be **shared**. Requests with the same system prompt, or several samples of one prompt, point to the same physical blocks for the common prefix and copy a block only when they diverge. **Prefix caching** keeps such blocks around between requests so a repeated prompt skips its prefill.

When even paged GPU memory runs out, servers either preempt a request (drop its cache and recompute it later, or swap its blocks to host memory) or refuse new work. That scheduling is the subject of [[Inference Serving]].

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A model has 40 layers and 8 KV heads of size 128, with the cache in bf16. How large is its cache per token, and for one 32,768-token context?</summary>

$$2 \cdot 40 \cdot 8 \cdot 128 \cdot 2 = 163{,}840$$ bytes, 160 KiB per token. A 32,768-token context then needs $$32{,}768 \times 160$$ KiB $$= 5$$ GiB, for one sequence.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why may the keys and values of earlier tokens be cached at all, instead of being recomputed when a new token is appended?</summary>

With a causal mask, the hidden state of token $$i$$ in every layer depends only on tokens $$1, \dots, i$$, so appending token $$t+1$$ changes nothing at positions $$1, \dots, t$$. Their keys and values are the same numbers at every later step; only the new token's own path is new work ([What generation recomputes](#what-generation-recomputes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Batching 64 sequences makes each weight byte serve 64 tokens. Does it make the KV-cache reads cheaper per token in the same way?</summary>

No. Each sequence attends to its own cache, so a batch of 64 reads 64 caches. The attention intensity is $$h / n_{\text{kv}}$$ FLOPs per byte (1 with full multi-head attention), whatever the batch or the context, so at long contexts and large batches the cache dominates the bytes of every step ([Batching helps the weights, not the cache](#batching-helps-the-weights-not-the-cache)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Llama 2 70B (320 KiB of cache per token) is served in bf16 on two 80 GB GPUs. Ignoring other overheads, how many 4096-token requests fit at once?</summary>

The weights take 140 GB of the 160 GB, leaving about 20 GB. Each request needs $$4096 \times 320$$ KiB $$= 1.25$$ GiB $$\approx 1.34$$ GB, so $$\lfloor 20 / 1.34 \rfloor = 14$$ requests. Without grouped-query attention (64 KV heads instead of 8) each would need 8 times as much, and only one would fit.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A server reserves a contiguous 8192-token cache buffer per request, but requests use 1000 tokens on average. What share of the reserved memory is wasted, and how does PagedAttention avoid it?</summary>

About $$7192 / 8192 \approx 88\%$$ of each buffer is never used, and the gaps between buffers fragment the rest. PagedAttention stores the cache in small fixed blocks (16 to 64 tokens) mapped by a per-sequence block table and takes a new block only when the last one is full, so the waste is under one block per sequence ([Paged memory](#paged-memory)).

</details>

## Learn more
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): KV cache size, prefill vs decode, and when decoding is memory- or compute-bound.
- [Efficiently Scaling Transformer Inference (Pope et al.)](https://arxiv.org/abs/2211.05102): partitioning and multi-query attention for large-scale serving, with latency/throughput trade-offs.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on Transformer inference and serving.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lectures on inference: prefill, decode and the KV cache.
