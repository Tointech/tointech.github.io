---
title: Data Parallelism
status: seed
updated: 2026-12-05
order: 2
tags: [scaling, distributed]
aliases: [DDP, FSDP, ZeRO]
---
> **Why it matters.** The simplest way to train on many GPUs is to give each one a copy of the model and a different slice of the batch, then average the gradients. Data parallelism is how almost every large run gets its throughput, and its sharded form (ZeRO / FSDP) is how a model whose 16 bytes/parameter of training state exceeds one GPU still trains.

**Builds on:** [[Stochastic Gradient Descent]] · [[Mixed-Precision Training]] · [[Memory Hierarchy and Bandwidth]] · [[FLOPs and Memory of a Transformer]]<br>**Leads to:** [[Model Parallelism]] · [[Collective Communication]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Plain data parallelism (PyTorch DDP): $$p$$ replicas, each computes gradients on $$B/p$$ examples; an all-reduce averages them, so the update equals one [[Stochastic Gradient Descent|Mini-batch]] [[Stochastic Gradient Descent|SGD]] step on the full batch $$B$$.
- The all-reduce (see [[Collective Communication]]): a ring all-reduce sends and receives about $$2\frac{p-1}{p}$$ times the gradient size per GPU, nearly independent of $$p$$; overlapping it with the backward pass by bucketing gradients.
- ZeRO stages: shard optimizer state (stage 1), plus gradients (stage 2), plus parameters (stage 3, = PyTorch FSDP); memory per GPU goes from $$16N$$ toward $$16N/p$$ bytes at the cost of extra all-gathers.
- Worked example idea: a 7B model (112 GB of training state) on 8 GPUs with ZeRO-3 → 14 GB of state per GPU, plus activations.
- Limits: global batch size grows with $$p$$ (with optimization consequences), and per-GPU activations do not shrink — gradient accumulation and activation checkpointing help.
- Figure idea: four GPUs, each with a full model copy and its own data shard, joined by an all-reduce ring; below, the same with ZeRO-3 shards.

<figure class="nb-fig">
<div class="nb-widget" data-widget="parallelism" data-config='{"params_b":7,"gpus":8,"strategy":"zero3"}'></div>
<figcaption>Try it: a 7B model with mixed-precision Adam. Plain data parallelism keeps all 112 GB of training state on every GPU, so it cannot fit in 80 GB however many GPUs you add; step through ZeRO-1, 2 and 3 to see the optimizer states, then gradients, then weights divided by the number of GPUs. Activations do not shrink: try activation checkpointing for that.</figcaption>
</figure>

## Learn more
- [ZeRO paper (Rajbhandari et al.)](https://arxiv.org/abs/1910.02054): the memory breakdown and the three sharding stages, with their communication costs.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the data parallelism and ZeRO sections, with diagrams and measured throughput.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on collectives (all-reduce, all-gather, reduce-scatter) and on parallelizing training.
