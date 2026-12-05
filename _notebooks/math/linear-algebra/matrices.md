---
title: Matrices
status: seed
updated: 2026-12-05
tags: [linear-algebra]
---
## In one line
A matrix $$A \in \mathbb{R}^{m \times n}$$ is a linear map from $$\mathbb{R}^n$$ to $$\mathbb{R}^m$$.

## Key ideas
- Product: $$(AB)_{ij} = \sum_k A_{ik} B_{kj}$$, defined when the inner sizes match.
- Multiplying an $$m \times n$$ by an $$n \times p$$ matrix costs $$O(mnp)$$ operations (see [[Big-O Notation]]).
- Matrix products are the core operation in [[Attention]] and in [[Backpropagation]].

## Related
[[Mathematics]]
