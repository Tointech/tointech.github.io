---
title: Activation Functions
status: seed
updated: 2026-12-05
order: 2
tags: [deep-learning]
aliases: [ReLU]
---
> **Why it matters.** The nonlinearity between layers is what lets a [[Neural Networks|neural network]] be more than one big linear map, and its shape decides how well gradients flow through a deep stack during [[Backpropagation]].

**Builds on:** [[Neural Networks]] · [[Sigmoid]] · [[Derivatives]]<br>**Leads to:** [[Backpropagation]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Why a nonlinearity is needed: without it, $$W^{(2)} W^{(1)} x$$ is a single linear layer.
- Sigmoid and tanh: smooth and bounded, but saturate; the sigmoid's derivative is at most $$0.25$$, so gradients shrink layer after layer (vanishing gradients).
- ReLU $$\max(0, z)$$: derivative exactly 1 or 0, cheap, sparse; the "dead ReLU" problem; Leaky ReLU as a fix.
- GELU and SiLU/Swish, the smooth ReLU-like functions used in [[Transformer]] MLPs; gated variants (SwiGLU).
- Worked example idea: gradient through 10 sigmoid layers ($$0.25^{10} \approx 10^{-6}$$) vs 10 active ReLU layers (1).

<figure class="nb-fig">
<div class="nb-widget" data-widget="activations" data-config='{"fns":["relu","leaky","sigmoid","tanh","gelu","silu"],"derivative":true}'></div>
<figcaption>Try it: pick a function (or click its name) to see f(x) on top and its slope f′(x) below; hover to move x. Compare where each slope is close to 0 (saturation) and where it is exactly 0 (a dead ReLU).</figcaption>
</figure>

## Learn more
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 1", section on commonly used activation functions.
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 6 (Deep Feedforward Networks), section on hidden units.
- [Dive into Deep Learning](https://d2l.ai/): Multilayer Perceptrons chapter, activation functions with plots of their derivatives.
