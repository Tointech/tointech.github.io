---
title: Cosine Similarity
status: seed
updated: 2026-12-05
tags: [foundations]
parents: [Distance Measures]
---
## In one line
The cosine of the angle between two vectors: $$\cos(x, y) = \dfrac{x \cdot y}{\lVert x \rVert \, \lVert y \rVert}$$, from −1 (opposite) to 1 (same direction).

## Key ideas
- Compares direction only, not length; common for text and image embeddings.
- For unit-length vectors, $$\lVert x - y \rVert^2 = 2 - 2\cos(x, y)$$, so it ranks neighbours the same way as [[Euclidean Distance]].
- The dot products in [[Attention]] are an unnormalised version of it.
- Cosine distance $$1 - \cos(x, y)$$ is not a true metric: it can break the triangle inequality.
