---
title: Residual Connections
status: seed
updated: 2026-12-05
order: 5
tags: [deep-learning]
aliases: [ResNet, Skip Connections]
---
> **Why it matters.** Before 2015, adding layers past about 20 made networks *worse*, even on their training data, because gradients faded on the way down. A residual connection lets each block add a correction to its input instead of replacing it, and suddenly 100+ layer networks trained easily. Every modern CNN and every Transformer is built this way.

**Builds on:** [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]] · [[Initialization and Normalization]]<br>**Leads to:** [[CNN]] · [[Transformer]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The degradation problem: a deeper plain network has higher *training* error than a shallower one, so it is an optimisation problem, not overfitting.
- The block $$y = x + F(x)$$: the layers only learn the residual $$F$$, and doing nothing ($$F = 0$$) is easy.
- Why gradients survive: $$\partial y / \partial x = I + \partial F / \partial x$$, so the identity gives every layer a direct path to the loss ([[Backpropagation]]).
- Worked example idea: a scalar chain of 20 layers with local derivative 0.5 passes back $$0.5^{20} \approx 10^{-6}$$ of the gradient; with residual blocks whose $$F' = -0.1$$ it passes back $$0.9^{20} \approx 0.12$$.
- Variants: projection shortcuts when shapes change, pre-activation / pre-norm blocks, and the "residual stream" view of the [[Transformer]].
- Figure idea: a plain block next to a residual block, with the skip arrow going around two layers into a ⊕.

## Learn more
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): ch. 11 (Residual networks), including why they help gradients and how they interact with normalization.
- [Dive into Deep Learning](https://d2l.ai/): the Modern Convolutional Neural Networks chapter, section on residual networks (ResNet), with code.
- [CS231n course notes](https://cs231n.github.io/): the CNN architectures section (ResNet).
