---
title: Momentum and Adam
status: seed
updated: 2026-12-05
order: 3
tags: [optimization]
aliases: [Adam, Momentum]
---
> **Why it matters.** Plain [[SGD]] zig-zags across narrow valleys and crawls along flat ones. Momentum and Adam fix both by averaging past gradients and rescaling each parameter's step; AdamW is the default optimizer for training a [[Transformer]].

**Builds on:** [[Gradient Descent]] · [[Stochastic Gradient Descent]] · [[Expectation and Variance]]<br>**Leads to:** [[Neural Networks]] · [[Transformer]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Momentum (heavy ball): a velocity $$v \leftarrow \beta v + g$$, step $$\theta \leftarrow \theta - \eta v$$; oscillating components cancel, consistent ones add up (up to $$1/(1-\beta)$$ times, e.g. 10× for $$\beta = 0.9$$). Nesterov momentum as a look-ahead variant.
- RMSProp: divide each coordinate by a running root-mean-square of its gradients, so steep and flat directions get similar effective step sizes.
- Adam = momentum + RMSProp: first and second moment estimates $$m_t, v_t$$, bias correction $$\hat m_t = m_t/(1-\beta_1^t)$$, update $$\theta \leftarrow \theta - \eta \, \hat m_t / (\sqrt{\hat v_t} + \epsilon)$$; defaults $$\beta_1 = 0.9, \beta_2 = 0.999$$.
- AdamW: decoupled weight decay (why L2 in the loss is not the same as weight decay under Adam); link to [[Regularization]].
- Worked example idea: two steps of Adam by hand on $$L(w) = (w-3)^2$$, showing the first step has size ≈ η regardless of the gradient scale.
- Figure idea: GD vs momentum vs Adam paths on the elongated quadratic from [[Gradient Descent]] (Figure 1 there).

## Learn more
- [Distill, Why Momentum Really Works](https://distill.pub/2017/momentum/): the whole article; interactive analysis of momentum on quadratics.
- [Sebastian Ruder, An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/): sections on Momentum, Nesterov, Adagrad, RMSprop and Adam.
- [Dive into Deep Learning](https://d2l.ai/): Optimization Algorithms chapter (Momentum, RMSProp, Adam sections with code).
