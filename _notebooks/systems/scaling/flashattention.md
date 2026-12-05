---
title: FlashAttention
status: seed
updated: 2026-12-05
order: 4
tags: [scaling, attention]
---
> **Why it matters.** Standard attention writes the full $$n \times n$$ score matrix to slow GPU memory and reads it back, so for long sequences it is limited by memory traffic, not arithmetic. FlashAttention computes exactly the same result in tiles that stay in fast on-chip SRAM, cutting memory from $$O(n^2)$$ to $$O(n)$$ and making long-context training and inference practical.

**Builds on:** [[Attention]] · [[Softmax]] · [[Numerical Stability]] · [[Memory Hierarchy and Bandwidth]] · [[Roofline Model]] · [[FLOPs and Memory of a Transformer]]<br>**Leads to:** [[KV Cache]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The problem: naive attention computes $$S = QK^\top$$, $$P = \mathrm{softmax}(S)$$, $$O = PV$$ as separate kernels; $$S$$ and $$P$$ are $$n \times n$$ and make round trips through HBM — a memory-bound pattern on the [[Roofline Model|roofline]].
- Tiling: load blocks of $$Q$$, $$K$$, $$V$$ into SRAM, compute a block of scores, and immediately use it — the $$n \times n$$ matrix is never stored.
- Online softmax: keep a running max $$m$$ and running sum $$\ell$$ per row and rescale earlier partial outputs by $$e^{m_{\text{old}} - m_{\text{new}}}$$ — the same max-shift trick as [[Numerical Stability|Log-Sum-Exp]], applied incrementally; the result is exact, not an approximation.
- Backward pass: recompute the score blocks from $$Q$$, $$K$$ and the saved row statistics instead of storing $$P$$ — more FLOPs, far fewer bytes, faster overall.
- Worked example idea: HBM bytes moved by naive vs tiled attention for $$n = 4096$$, $$d_{\text{head}} = 128$$, one head, and the activation memory saved per layer (the 86 GB example in [[FLOPs and Memory of a Transformer|Counting FLOPs]]).
- Figure idea: the $$n \times n$$ score matrix split into tiles, with one $$Q$$-block row sweeping over $$K/V$$ blocks while $$m$$ and $$\ell$$ update.

<figure class="nb-fig">
<div class="nb-widget" data-widget="flash-tiling" data-config='{"n":1024,"d":64,"block":128}'></div>
<figcaption>Try it: one attention head with N = 1024 and d = 64, computed tile by tile. Press Step to load one K/V block and fill one tile of scores for the current Q block; the N × N matrix is never written to HBM. Change the block size: bigger blocks cut the K/V re-reads, until the tiles no longer fit in the SM’s fast memory.</figcaption>
</figure>

## Learn more
- [FlashAttention paper (Dao et al.)](https://arxiv.org/abs/2205.14135): the IO-aware analysis, the tiled algorithm with online softmax, and the recomputation in the backward pass.
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): why memory bandwidth, not FLOPs, limits most operations, and why kernel fusion helps.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lectures on GPUs and kernels, where you implement a FlashAttention-style kernel yourself.
