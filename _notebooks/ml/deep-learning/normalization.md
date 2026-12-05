---
title: Initialization and Normalization
status: seed
updated: 2026-12-05
order: 4
tags: [deep-learning]
aliases: [Layer Normalization, Batch Normalization]
---
> **Why it matters.** A deep network trains only if signals and gradients keep a sensible scale as they pass through many layers. Careful weight initialization sets that scale at step 0; normalization layers (BatchNorm, LayerNorm) keep it there during training, and LayerNorm sits in every [[Transformer]] block.

**Builds on:** [[Expectation and Variance]] · [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]]<br>**Leads to:** [[Residual Connections]] · [[Dropout]] · [[CNN]] · [[Transformer]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The problem: with random weights of the wrong scale, activations and gradients grow or shrink geometrically with depth (exploding / vanishing).
- Variance-preserving initialization: Xavier/Glorot ($$\mathrm{Var}(w) = 1/n_{\text{in}}$$ for tanh) and He/Kaiming ($$2/n_{\text{in}}$$ for ReLU), derived from $$\mathrm{Var}(\sum_i w_i x_i) = n \, \mathrm{Var}(w) \mathrm{Var}(x)$$.
- Batch Normalization: standardize each feature over the mini-batch, then rescale with learned $$\gamma, \beta$$; train vs eval behaviour (running statistics); standard in [[CNN|CNNs]].
- Layer Normalization: standardize over the features of a single example, $$\mathrm{LN}(x) = \gamma \odot (x - \mu)/\sqrt{\sigma^2 + \epsilon} + \beta$$; independent of batch size, so it suits sequences and the [[Transformer]]; RMSNorm as the cheaper variant.
- Worked example idea: LayerNorm of $$x = (1, 2, 3, 6)$$: mean 3, variance 3.5, output $$\approx (-1.07, -0.53, 0, 1.60)$$.
- Figure idea: histogram of activations at layers 1, 5, 10 with too-small, too-large and He initialization.

## Learn more
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 2: Setting up the Data and the Loss", sections on weight initialization and batch normalization.
- [Dive into Deep Learning](https://d2l.ai/): sections on numerical stability and initialization, and on batch normalization.
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): ch. 7 (Gradients and initialization) and ch. 11 (Residual networks, including batch normalization).
