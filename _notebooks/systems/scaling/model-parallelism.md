---
title: Tensor and Pipeline Parallelism
status: seed
updated: 2026-12-05
order: 3
tags: [scaling, distributed]
aliases: [Model Parallelism]
---
> **Why it matters.** When a single layer's matrices or a model's activations no longer fit on one GPU — or when one GPU per replica would be too slow — you split the model itself. Tensor parallelism splits each matrix multiplication across GPUs; pipeline parallelism splits the stack of layers. Together with data parallelism they form the "3D parallelism" used to train the largest Transformers.

**Builds on:** [[Matrix Multiplication]] · [[Transformer]] · [[How a GPU Works]] · [[FLOPs and Memory of a Transformer]] · [[Data Parallelism]]<br>**Leads to:** [[FlashAttention]] · [[KV Cache]] · [[Collective Communication]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Splitting a matmul: column-split $$W$$ so each GPU computes part of the output, or row-split it so each GPU computes a partial sum that must be added (all-reduce).
- Megatron-style tensor parallelism of a Transformer block: column-parallel up-projection, row-parallel down-projection, so the MLP needs one all-reduce in the forward pass; attention is split by heads the same way.
- Why tensor parallelism stays inside one node: it communicates in every layer, so it needs fast GPU-to-GPU links (NVLink), not the slower network between nodes.
- Pipeline parallelism: assign consecutive layers to stages, stream micro-batches; with $$p$$ stages and $$m$$ micro-batches the idle "bubble" fraction of a GPipe-style schedule is $$\frac{p-1}{m+p-1}$$; the 1F1B schedule reduces activation memory.
- Combining TP × PP × DP (and sequence/context parallelism for long inputs); a worked example idea: how 8-way TP within a node and 4 pipeline stages divide a 70B model's 140 GB of bf16 weights.
- Figure idea: one MLP block split over 2 GPUs (column then row split, one all-reduce), next to a 4-stage pipeline timeline with the bubble shaded.

<figure class="nb-fig">
<div class="nb-widget" data-widget="parallelism" data-config='{"params_b":70,"gpus":8,"strategy":"tp"}'></div>
<figcaption>Try it: a 70B model split 8 ways with tensor parallelism still holds 140 GB of training state per GPU, so real runs combine it with pipeline stages and ZeRO across nodes. Compare tensor and pipeline parallelism: both divide the weights, but tensor parallelism also splits activations, while a pipeline stage keeps several micro-batches in flight.</figcaption>
</figure>

## Learn more
- [Megatron-LM paper (Shoeybi et al.)](https://arxiv.org/abs/1909.08053): intra-layer (tensor) parallelism of Transformer MLP and attention blocks.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the tensor, sequence, context and pipeline parallelism sections, and how to combine them.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): sharded matrix multiplication and the cost of each parallelism strategy.
