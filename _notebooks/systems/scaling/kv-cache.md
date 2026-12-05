---
title: KV Cache
status: seed
updated: 2026-12-05
order: 5
tags: [scaling, inference]
---
> **Why it matters.** When a language model generates text one token at a time, the keys and values of all earlier tokens never change, so recomputing them at every step would be pure waste. Caching them makes each decoding step cheap in FLOPs — but the cache becomes the main consumer of GPU memory in LLM serving, which is why so many inference tricks exist to shrink it.

**Builds on:** [[Attention]] · [[Next-Token Prediction]] · [[Quantization]] · [[Memory Hierarchy and Bandwidth]] · [[Roofline Model]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]]<br>**Leads to:** [[AI Systems]] (end of the book)
{: .nb-path}

*Not written yet — outline below.*

## To write
- Why it works: with causal [[Attention]], token $$t$$'s key and value depend only on tokens $$\le t$$; store them per layer and append one new $$(k, v)$$ pair per step, so step $$t$$ costs $$O(t)$$ attention work instead of recomputing all $$t$$ tokens.
- Size: $$2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot \text{bytes}$$ per token; for 32 layers, 32 KV heads of size 128 in bf16 that is 0.5 MiB per token, 2 GiB for 4096 tokens, 32 GiB for a batch of 16.
- Prefill vs decode: prefill processes the prompt in parallel (compute-bound); decode reads all weights and the whole cache for one token per sequence (memory-bound), so throughput comes from batching many sequences.
- Shrinking the cache: multi-query and grouped-query attention (fewer KV heads; 8 instead of 32 gives 4× less), [[Quantization|int8/fp8 caches]], sliding-window attention, and paged memory allocation (vLLM's PagedAttention) to avoid fragmentation.
- Worked example idea: maximum batch size for 4096-token requests on an 80 GB GPU after 14 GB of 7B weights, with 32 vs 8 KV heads.
- Figure idea: a growing K/V cache strip per layer, with the new query attending to all cached columns at one decode step.

## Learn more
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): KV cache size, prefill vs decode, and when decoding is memory- or compute-bound.
- [Efficiently Scaling Transformer Inference (Pope et al.)](https://arxiv.org/abs/2211.05102): partitioning and multi-query attention for large-scale serving, with latency/throughput trade-offs.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on Transformer inference and serving.
