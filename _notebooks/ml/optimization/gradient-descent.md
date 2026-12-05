---
title: Gradient Descent
status: seed
updated: 2026-12-05
tags: [optimization]
---
## In one line
Minimise a loss $$L(\theta)$$ by repeatedly stepping against its gradient: $$\theta \leftarrow \theta - \eta \nabla_\theta L(\theta)$$.

## Key ideas
- $$\eta$$ is the learning rate: too large diverges, too small is slow.
- Stochastic gradient descent uses a mini-batch estimate of the gradient.
- The gradient itself comes from [[Backpropagation]].

## Related
[[Machine Learning]]
