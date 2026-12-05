---
title: Memory Hierarchy and Bandwidth
status: seed
updated: 2026-12-05
order: 2
tags: [hardware, memory]
aliases: [HBM, SRAM, Memory Bandwidth]
---
> **Why it matters.** On a modern GPU, moving a number usually costs far more time than computing with it. Memory comes in levels, from tiny and fast (registers, on-chip SRAM) to huge and slow (HBM, then CPU memory), and fast ML code is mostly the art of keeping data in the fast levels — the idea behind tiling, kernel fusion, [[FlashAttention]] and the [[KV Cache]] budget.

**Builds on:** [[How a GPU Works]] · [[Floating-Point Numbers]]<br>**Leads to:** [[Arithmetic Intensity and the Roofline Model]] · [[FlashAttention]] · [[KV Cache]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The levels on an A100 80GB (approximate): registers (256 KB per SM, about 27 MB in total), L1 / shared memory SRAM (up to 192 KB per SM), L2 cache (40 MB), HBM2e (80 GB at about 2.0 TB/s), then CPU memory over PCIe 4.0 (about 32 GB/s each way). Each step down is bigger and much slower.
- Bandwidth vs latency: bandwidth is bytes per second once data streams; latency is the wait for the first byte; GPUs hide latency with many warps but cannot hide a lack of bandwidth.
- Locality and tiling: load a tile into shared memory once and reuse it many times; for a tiled matmul, larger tiles mean more FLOPs per byte read from HBM.
- Access patterns: coalesced reads (neighbouring threads read neighbouring addresses) vs strided reads; why tensor layout and `.contiguous()` matter.
- Worked example idea: a 7B-parameter model in [[Floating-Point Numbers|bf16]] is 14 GB; reading it once from HBM at about 2.0 TB/s takes about 7 ms, so batch-1 decoding on one A100 tops out near 140 tokens/s no matter how fast the math is.
- Figure idea: a pyramid (registers → SRAM → L2 → HBM → host DRAM) with sizes on one side and bandwidths on the other.

## Learn more
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): the "memory bandwidth" section and why operator fusion helps.
- [FlashAttention paper](https://arxiv.org/abs/2205.14135): Figure 1 (left) and Section 2.1 summarize the GPU memory hierarchy and how IO-awareness exploits it.
- [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/): the memory hierarchy section of the programming model, and the performance guidelines on memory access.
