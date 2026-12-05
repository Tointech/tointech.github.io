---
title: Attention
status: seed
updated: 2026-12-05
tags: [deep-learning]
---
## In one line
Each token builds its output as a weighted average of all tokens' values, with weights from query–key similarity.

## Key ideas
- Scaled dot-product attention: $$\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$.
- Weights come from a [[Softmax]] over each row of scores.
- Built from [[Matrices|matrix products]]; cost is $$O(n^2 d)$$ for $$n$$ tokens (see [[Big-O Notation]]).
- The main building block of the [[Transformer]].

## Related
[[Machine Learning]]
