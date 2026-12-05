---
title: Inference Serving
status: seed
updated: 2026-12-05
order: 6
tags: [scaling, inference]
aliases: [Continuous Batching, Speculative Decoding]
---
> **Why it matters.** A trained model is only useful if it answers quickly and cheaply. LLM serving is a juggling act between latency for each user and throughput for the GPU: decoding is memory-bound, requests arrive at random and have very different lengths, and the KV cache fills memory. Continuous batching, paged caches and speculative decoding are the tricks that make chat models affordable.

**Builds on:** [[Decoding and Sampling]] · [[Quantization]] · [[Arithmetic Intensity and the Roofline Model]] · [[FLOPs and Memory of a Transformer]] · [[KV Cache]]<br>**Leads to:** [[Collective Communication]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The metrics: time to first token (set by prefill), time per output token (set by decode), throughput in tokens per second per GPU, and cost per million tokens.
- Why batching is nearly free during decode: each step reads all weights once whatever the batch size, so until the step becomes compute-bound ([[Arithmetic Intensity and the Roofline Model|Roofline Model]]) more sequences per step means more tokens for the same time.
- Static vs continuous (iteration-level) batching: finished sequences leave and new ones join at every step, instead of the whole batch waiting for its longest member; paged [[KV Cache]] memory (vLLM's PagedAttention) to avoid fragmentation.
- Speculative decoding: a small draft model proposes $$k$$ tokens, the large model checks them all in one forward pass, and an accept/reject rule keeps the output distribution exactly that of the large model.
- Worked example idea: a 7B model in bf16 on one A100 80GB, batch 1 vs batch 32: roughly the same ~7 ms per step (weights dominate), so about 32× more tokens per second, until the KV cache runs out of memory.
- Figure idea: a timeline of four requests under static and under continuous batching, showing the idle slots that continuous batching fills.

## Learn more
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): latency and throughput of prefill and decode, and how batch size moves you along the roofline.
- [Efficiently Scaling Transformer Inference (Pope et al.)](https://arxiv.org/abs/2211.05102): the latency/throughput/cost trade-offs of serving large models across many chips.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on Transformer inference and serving.
