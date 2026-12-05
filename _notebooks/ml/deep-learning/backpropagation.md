---
title: Backpropagation
status: seed
updated: 2026-12-05
tags: [deep-learning]
---
## In one line
Compute the gradient of the loss with respect to every parameter by applying the [[Chain Rule]] backwards through the network.

## Key ideas
- One forward pass stores intermediate values; one backward pass reuses them.
- Each layer passes back a gradient, which is a product with its Jacobian (see [[Matrices]]).
- The result is used by [[Gradient Descent]].

## Related
[[Machine Learning]]
