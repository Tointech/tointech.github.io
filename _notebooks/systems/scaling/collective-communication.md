---
title: Collective Communication
status: seed
updated: 2026-12-05
order: 7
tags: [scaling, distributed]
aliases: [All-Reduce, NCCL]
---
> **Why it matters.** As soon as a model trains or serves on more than one GPU, the GPUs must exchange gradients, activations or weight shards at every step. A few standard group operations (all-reduce, all-gather, reduce-scatter, all-to-all) cover almost all of it, and knowing their cost tells you whether a parallel setup will be limited by compute or by the wires between GPUs.

**Builds on:** [[Memory Hierarchy and Bandwidth]] · [[Data Parallelism]] · [[Tensor and Pipeline Parallelism]] · [[Inference Serving]]<br>**Leads to:** [[AI Systems]] (end of the book)
{: .nb-path}

*Not written yet — outline below.*

## To write
- The primitives on $$p$$ GPUs: broadcast, reduce, all-reduce, all-gather, reduce-scatter and all-to-all (used to route tokens in mixture-of-experts models).
- All-reduce = reduce-scatter followed by all-gather; the ring algorithm sends about $$2\frac{p-1}{p} N$$ bytes per GPU for an $$N$$-byte buffer, almost independent of $$p$$.
- A simple cost model: time $$\approx \alpha + \text{bytes} / \beta$$ (latency plus bandwidth), and why fast links inside a node (NVLink) and slower ones between nodes (InfiniBand or Ethernet) shape where each kind of parallelism is placed.
- Which collective each strategy uses: [[Data Parallelism|DDP]] all-reduces gradients, [[Data Parallelism|ZeRO]]/[[Data Parallelism|FSDP]] all-gather weights and reduce-scatter gradients, tensor parallelism all-reduces activations twice per layer.
- Worked example idea: all-reducing the bf16 gradients of a 7B model (14 GB) on 8 GPUs moves about $$2 \cdot \tfrac{7}{8} \cdot 14 \approx 24.5$$ GB per GPU per step, and how bucketing overlaps this with the backward pass.
- Figure idea: four GPUs in a ring, with the chunks of a reduce-scatter then an all-gather moving one hop per step.

## Learn more
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapter on collectives and their costs, and how they appear in each parallelism strategy.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the data-parallel, ZeRO and tensor-parallel sections, with the communication each one needs.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): the lectures on communication and synchronization costs in parallel programs.
