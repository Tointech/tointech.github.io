---
title: KV Cache
updated: 2027-01-02
order: 10
tags: [scaling, inference]
---
> **Why it matters.** When a language model generates text one token at a time, the keys and values of all earlier tokens never change, so it makes no sense to compute them again at every step. Keep them in memory instead: this store is the KV cache. Each new token then needs few FLOPs, but the cache becomes large. When a GPU serves many users, it can take more memory than the model itself, and reading it can take most of the time. Its size decides how many users one GPU can serve. This note shows how to compute that size and how it is made smaller.

**Builds on:** [[Attention]] · [[Next-Token Prediction]] · [[Quantization]] · [[Memory Hierarchy and Bandwidth]] · [[Roofline Model]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]]<br>**Leads to:** [[Inference Serving]]
{: .nb-path}

## What generation recomputes
A [[Language Models|language model]] writes text by [[Next-Token Prediction|next-token prediction]]. Run the model on the text so far (the prefix), the tokens $$x_1, \dots, x_t$$. At the last position it gives a probability for every possible next token. Sample $$x_{t+1}$$ from these ([[Decoding and Sampling]]), append it, and repeat.

Done exactly like this, every step runs the whole prefix through the model again: 1 token, then 2, then 3, and so on. Writing 1,000 tokens this way processes $$1 + 2 + \dots + 1000 = 500{,}500$$ tokens, although only 1,000 of them were new. In general, a model with $$N$$ parameters needs about $$2N$$ FLOPs per token, so step $$t$$, with $$t$$ tokens, costs about $$2N t$$. Generating $$T$$ tokens costs about $$2N (1 + 2 + \dots + T) \approx 2N \cdot T^2 / 2 = N T^2$$ FLOPs: a text twice as long costs four times as much, and almost all of it is repeated work.

Why repeated? Because earlier tokens cannot see later ones. In "The cat sat", the causal mask, which hides later tokens in attention, lets "cat" look only at "The" and itself. When "sat" is added, nothing that "cat" looks at has changed, so the model computes exactly the same numbers for "cat" as before.

To check this for every layer, look at what one layer computes for token $$i$$. The layer receives one vector $$h_i$$ for it, the hidden state, and multiplies this by weight matrices to get the query, key and value: $$q_i = h_i W_Q$$, $$k_i = h_i W_K$$, $$v_i = h_i W_V$$. The weights are fixed, so the key and value can change only if $$h_i$$ changes. We therefore show that $$h_i$$ in every layer depends only on tokens $$1, \dots, i$$. Go up layer by layer:

- in layer 1, $$h_i$$ is the embedding of $$x_i$$ plus its position: it depends on token $$i$$ only;
- if every hidden state $$h_j$$ with $$j \le i$$ in layer $$\ell$$ depends only on tokens $$\le j$$, then layer $$\ell$$'s attention output at position $$i$$ mixes only $$v_1, \dots, v_i$$, and its MLP treats each position by itself, so $$h_i$$ in layer $$\ell + 1$$ again depends only on tokens $$\le i$$.

Appending token $$t+1$$ therefore changes **nothing** about positions $$1, \dots, t$$ in any layer. Their keys and values are the same numbers at every later step. The only new work at step $$t+1$$ is for the new token itself: in each layer its query, key and value, its attention over the earlier tokens, and its MLP.

## The cache
So store the keys and values instead of recomputing them. For every layer, keep one matrix of keys and one of values, and add a row to each with every new token. At each decoding step:

1. run the new token through each layer, computing its $$q$$, $$k$$, $$v$$;
2. **append** $$k$$ and $$v$$ to that layer's cache;
3. compute attention in each head: the scores $$q \cdot k_j / \sqrt{d_{\text{head}}}$$ with all $$t$$ cached keys, where $$d_{\text{head}}$$ is the length of a key in one head, then the softmax, then the weighted sum of the $$t$$ cached values.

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

A step now costs about $$2N$$ FLOPs for the weights instead of $$2Nt$$, because only one token goes through the model. Attention over the cache adds $$4 \, t \, d$$ per layer for a model of width $$d$$ ([[FLOPs and Memory of a Transformer#Attention FLOPs|Attention FLOPs]]), which grows in proportion to $$t$$. Take a prompt of 1,000 tokens followed by 1,000 generated ones. Without a cache, the generation steps process 1,001 tokens, then 1,002, up to 2,000, on average about 1,500. So the FLOPs for the weights drop from $$2N \sum_{t=1001}^{2000} t \approx 2N \cdot 1.5 \times 10^6$$ to $$2N \cdot 1000$$, 1,500 times less. This is why practically every system that generates text uses a cache.

## How big it is
Per token, each layer stores one key and one value vector per head, each of $$d_{\text{head}}$$ numbers. Write $$n_{\text{kv}}$$ for the number of heads that have their own keys and values (KV heads); in standard multi-head attention, that is every head. With $$L$$ layers and $$b$$ bytes per number:

$$
\text{cache bytes per token} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b .
$$

The 2 counts keys and values. Total cache memory multiplies this by the context length and the number of sequences in the batch.

**A typical model with 7 billion parameters (7B)** has $$L = 32$$ layers and 32 KV heads of size 128. In bf16 ($$b = 2$$):

$$
2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288 \text{ bytes} = 0.5 \text{ MiB per token}.
$$

(A KiB is 1,024 bytes, a MiB is 1,024 KiB and a GiB is 1,024 MiB, about 1.07 GB.) A context of 4096 tokens needs $$4096 \times 0.5$$ MiB $$= 2$$ GiB, and a batch of 16 such sequences needs 32 GiB. That is more than twice the 14 GB of weights ($$7 \times 10^9$$ numbers of 2 bytes).

**Llama 2 70B**, an open model with 70 billion parameters, uses [[Attention#Sharing keys and values with MQA and GQA|grouped-query attention]], in which groups of query heads share one key and value head. It has 64 query heads but only 8 KV heads of size 128, in each of its 80 layers:

$$
2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 = 327{,}680 \text{ bytes} = 320 \text{ KiB per token},
$$

or 1.25 GiB for 4096 tokens. That is less per token than for the 7B model above, which has a key and value for every head, although this model is ten times larger.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":32,"kv_heads":32,"head_dim":128,"context":4096,"batch":1,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Try it: a 7B-class model (32 layers, 32 KV heads of size 128, bf16) needs 2 GiB of cache per request (one user's text) of 4096 tokens. Raise the batch until the cache fills what is left of the GPU after the 14 GB of weights, at about 30 requests. Then set KV heads to 8: the same batch needs a quarter of the memory, so you can raise it again, to about 120 requests.</figcaption>
</figure>

## Prefill and decode
A user sends a prompt, and the server answers it. Such a request has two phases, and a different part of the GPU limits the speed of each.

**Prefill** processes the whole prompt of $$P$$ tokens in one forward pass, in parallel, and writes all their keys and values into the cache. Each weight is read once from the GPU's main memory (HBM) and used for all $$P$$ tokens. That is 2 FLOPs per token for a weight of 2 bytes, so the arithmetic intensity is about $$P$$ FLOPs per byte ([[Arithmetic Intensity and the Roofline Model#Only as intense as the smallest dimension|Roofline Model]]). An A100 can do about 156 FLOPs in the time it takes to read one byte (its ridge point). A prompt of a few hundred tokens is above that, so prefill is **compute-bound**: the arithmetic sets the speed. Its attention is computed with [[FlashAttention]].

**Decode** produces one token per sequence per step. Each step must read every weight and, for each sequence, its whole cache, and it does only a few FLOPs with each byte. So decode is **memory-bound**: the time of a step is about the number of bytes read divided by the HBM bandwidth ([[Memory Hierarchy and Bandwidth#How fast can a 7B model talk?|How fast can a 7B model talk?]]).

### Batching helps the weights, not the cache
Suppose the server generates for $$B$$ sequences at once. Each step then sends $$B$$ tokens through the model, one from each sequence. The weights are read once and used $$B$$ times, so their cost per token falls as $$1/B$$. That is why servers batch ([[Inference Serving]]).

The attention part does not get this benefit. Each sequence attends to *its own* cache, so twice as many sequences means twice as many cache bytes to read. Take the 7B model above, with 14 GB of weights and 2.15 GB (2 GiB) of cache per 4096-token sequence. With a batch of 10, each token's share of the weights is $$14 / 10 = 1.4$$ GB, but it still needs its own 2.15 GB of cache:

| batch $$B$$ | weights read per token | cache read per token |
|---|---|---|
| 1 | 14 GB | 2.15 GB |
| 10 | 1.4 GB | 2.15 GB |
| 30 | 0.47 GB | 2.15 GB |

From a batch of 7 on ($$14 / 7 = 2$$ GB of weights per token), most of the bytes are cache.

Reading the cache also takes longer than computing with it. To see this, count the attention FLOPs and bytes for one sequence with $$t$$ cached tokens, $$h$$ query heads and $$n_{\text{kv}}$$ KV heads per layer. Each query head multiplies and adds (2 FLOPs) once per number in the keys, for the scores, and once per number in the values, for the weighted sum:

$$
\text{FLOPs} = 2 \cdot 2 \cdot h \, d_{\text{head}} \, t \ \ (\text{scores and weighted sum}), \qquad \text{bytes} = 2 \cdot n_{\text{kv}} \, d_{\text{head}} \, t \cdot 2 \ \ (\text{read } K \text{ and } V \text{ in bf16}),
$$

$$
\text{intensity} = \frac{4 h \, d_{\text{head}} \, t}{4 n_{\text{kv}} \, d_{\text{head}} \, t} = \frac{h}{n_{\text{kv}}} \text{ FLOPs per byte}.
$$

With multi-head attention ($$h = n_{\text{kv}}$$) that is 1 FLOP per byte, whatever the batch or the context. With grouped-query attention it is the number of query heads that share one KV head ($$h / n_{\text{kv}} = 64 / 8 = 8$$ for Llama 2 70B), still far below the 156 of an A100. So attention in decode is always memory-bound, and at long contexts and large batches **the cache, not the weights, dominates the bytes of every step**.

## How many users fit on one A100
Serve a 7B model in bf16 on an A100 80GB with 4096-token requests. The weights take 14 GB, leaving about $$80 - 14 = 66$$ GB for the cache. (This ignores the memory for activations and for the serving software itself, a few GB in practice.)

**Full multi-head attention** (32 KV heads): 2 GiB $$\approx 2.15$$ GB per request, so

$$
\left\lfloor \frac{66}{2.15} \right\rfloor = 30 \text{ requests}.
$$

A decode step then reads $$14 + 30 \cdot 2.15 \approx 78$$ GB. At the A100's 2.0 TB/s that takes about 39 ms, and it gives 30 tokens, one for each request: $$30 / 0.039 \approx 770$$ tokens/s. Of the 78 GB, 64 are cache, about five sixths.

**Grouped-query attention with 8 KV heads** (as in Mistral 7B and Llama 3 8B, which have 32 layers, 32 query heads and 8 KV heads of size 128): 0.5 GiB $$\approx 0.54$$ GB per request, so $$\lfloor 66 / 0.54 \rfloor = 122$$ requests fit. The step reads about $$14 + 122 \cdot 0.54 \approx 80$$ GB, again about 40 ms, but now for 122 tokens: about 3,100 tokens/s. The same GPU writes 4 times as many tokens per second.

In general, the number of tokens per second in decode is roughly the HBM bandwidth divided by the bytes read per token. With many users these bytes are mostly cache. So a smaller cache helps twice: more users fit in the memory, and each step takes less time per user.

## Making the cache smaller
The cache size is a product: 2 × layers × KV heads × head size × bytes per number, times the number of tokens. There are ways to make most of these factors smaller.

- **Fewer KV heads ($$n_{\text{kv}}$$).** Multi-query attention keeps one KV head, grouped-query attention a few ([[Attention#Sharing keys and values with MQA and GQA|MQA and GQA]]). Going from 32 to 8 KV heads cuts the cache 4× at little cost in quality, which is why GQA is now standard. Multi-head latent attention (used in DeepSeek-V2 to V3.2) goes further. For each token and layer it caches one short vector, from which the keys and values of all heads are computed when needed, plus a small key, shared by all heads, that carries the position. In DeepSeek-V3 these have 512 and 64 numbers, so over its 61 layers that is 61 × (512 + 64) numbers of 2 bytes, about 69 KiB per token in bf16, less than a quarter of Llama 2 70B's.
- **Fewer bytes ($$b$$).** [[Quantization|Quantizing]] the cache, which means storing its numbers with fewer bits, to int8 or fp8 (1 byte instead of 2) halves it, and int4 quarters it. In keys, a few positions of the vector (channels) often hold much larger numbers than the rest. With one scale factor for everything, these would leave little precision for the others, so each channel or small group gets its own scale, as is done for weights.
- **Fewer tokens ($$t$$).** Sliding-window attention lets each token attend only to the last $$W$$ tokens, so each layer never stores more than $$W$$ tokens; some models alternate such layers with full-attention layers. Other methods remove tokens that seem unimportant from the cache (eviction), at some risk to quality, because a removed token may be needed later.
- **Fewer layers holding their own cache.** Some architectures share one layer's keys and values across neighbouring layers. [[State-Space Models#Hybrids|Hybrid models]] go further and replace most attention layers with recurrent ones, which summarize all earlier tokens in a state of fixed size, however long the context gets.

Figure 2 shows the first of these: how many key and value heads the queries share.

<figure class="nb-fig">
<img src="/assets/img/notebook/kv-cache-gqa.png" alt="Three panels of coloured bars for values (orange), keys (red) and queries (blue). Multi-head: eight value heads, eight key heads and eight query heads, each query linked to its own key. Grouped-query: four value and four key heads, each linked to a pair of the eight query heads. Multi-query: one value and one key head, linked to all eight query heads." width="640" loading="lazy">
<figcaption>Figure 2. Multi-head, grouped-query and multi-query attention with eight query heads. Only keys and values (red and orange) are cached, so the cache shrinks with the number of KV heads: by 2× for the four groups drawn here, and by 8× for multi-query attention, while every query head is kept.
<span class="nb-credit">Source: Ainslie et al. (2023), <a href="https://arxiv.org/abs/2305.13245">GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

### Paged memory
The cache grows one token at a time, and the server does not know in advance how long an answer will be. A simple server therefore reserves, for each request, one unbroken piece of memory (a buffer) long enough for the maximum length. Most requests end far earlier, so much of the reserved memory is never used. Between buffers of different sizes there are also gaps too small to hold another one. Figure 3 shows the three kinds of waste.

<figure class="nb-fig">
<img src="/assets/img/notebook/kv-cache-fragmentation.svg" alt="A row of memory slots holding the KV cache of two requests. Request A: seven slots for its prompt tokens, one slot for a token already generated, one slot for the current iteration, two reserved slots for future tokens, then 2038 slots that will never be used. Then two empty slots between the buffers, labelled external fragmentation. Request B: three prompt slots, one current slot, one reserved slot, then 507 slots never used." width="680" loading="lazy">
<figcaption>Figure 3. KV cache memory under contiguous pre-allocation, for two requests (one word per slot). Each buffer is sized for the maximum length, so beyond the slots in use it holds <em>reserved</em> slots that will be filled later, and a long tail that the request ends before reaching (<em>internal fragmentation</em>: 2038 slots for request A, 507 for B). The gap between the two buffers is too small for another request (<em>external fragmentation</em>). Paging removes the tail and the gaps.
<span class="nb-credit">Source: Kwon et al. (2023), <a href="https://arxiv.org/abs/2309.06180">Efficient Memory Management for Large Language Model Serving with PagedAttention</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

**PagedAttention**, used in the serving program vLLM, solves this in the way an operating system manages a computer's memory (paging). The cache is stored in small blocks of a fixed size (16 tokens in the paper; vLLM's default has been 64 since version 0.34), which may lie anywhere in memory. For each sequence, a table records where its blocks are, and the GPU program that computes attention looks them up there. A sequence takes a new block only when its last one is full, so waste is under one block per sequence. With blocks of 16, a request of 100 tokens takes 7 blocks, which have room for $$7 \times 16 = 112$$ tokens, and wastes 12 slots.

Blocks can also be **shared**. Many requests begin with the same text, for example the same system prompt (the instructions a service puts before every user message). Their tables can point to the same blocks for that common beginning. A block is copied only when the texts start to differ inside it. **Prefix caching** keeps such blocks after a request has ended, so that the next request with the same beginning skips the prefill of that part.

If GPU memory still runs out, a server can stop a running request for a while (preemption). It either drops the request's cache and recomputes it later, or moves its blocks to CPU memory. Or it can let new requests wait. [[Inference Serving]] covers these choices.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A model has 40 layers and 8 KV heads of size 128, with the cache in bf16. How large is its cache per token, and for one 32,768-token context?</summary>

Keys and values (2) times layers, KV heads, head size and bytes per number: $$2 \cdot 40 \cdot 8 \cdot 128 \cdot 2 = 163{,}840$$ bytes, 160 KiB per token. A 32,768-token context then needs $$32{,}768 \times 160$$ KiB $$= 5$$ GiB, for one sequence.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why may the keys and values of earlier tokens be cached at all, instead of being recomputed when a new token is appended?</summary>

With a causal mask, the hidden state of token $$i$$ in every layer depends only on tokens $$1, \dots, i$$, so appending token $$t+1$$ changes nothing at positions $$1, \dots, t$$. Their keys and values are the same numbers at every later step; only the work for the new token itself is new ([What generation recomputes](#what-generation-recomputes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Batching 64 sequences makes each weight byte serve 64 tokens. Does it make the KV-cache reads cheaper per token in the same way?</summary>

No. Each sequence attends to its own cache, so a batch of 64 reads 64 caches. Attention does $$h / n_{\text{kv}}$$ FLOPs per byte read (query heads divided by KV heads, 1 with full multi-head attention), whatever the batch or the context, so at long contexts and large batches the cache dominates the bytes of every step ([Batching helps the weights, not the cache](#batching-helps-the-weights-not-the-cache)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Llama 2 70B (320 KiB of cache per token) is served in bf16 on two 80 GB GPUs. Ignoring other overheads, how many 4096-token requests fit at once?</summary>

The weights take 140 GB of the 160 GB, leaving about 20 GB. Each request needs $$4096 \times 320$$ KiB $$= 1.25$$ GiB $$\approx 1.34$$ GB, so $$\lfloor 20 / 1.34 \rfloor = 14$$ requests. Without grouped-query attention (64 KV heads instead of 8) each would need 8 times as much, about 10.7 GB, and only one would fit.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A server reserves a contiguous 8192-token cache buffer per request, but requests use 1000 tokens on average. What share of the reserved memory is wasted, and how does PagedAttention avoid it?</summary>

About $$7192 / 8192 \approx 88\%$$ of each buffer is never used, and some memory is lost in the gaps between buffers. PagedAttention stores the cache in small blocks of fixed size (16 to 64 tokens), keeps a table of each sequence's blocks, and takes a new block only when the last one is full, so the waste is under one block per sequence ([Paged memory](#paged-memory)).

</details>

## Learn more
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): KV cache size, prefill vs decode, and when decoding is memory- or compute-bound.
- [Efficiently Scaling Transformer Inference (Pope et al.)](https://arxiv.org/abs/2211.05102): partitioning and multi-query attention for large-scale serving, with latency/throughput trade-offs.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on Transformer inference and serving.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lectures on inference: prefill, decode and the KV cache.
