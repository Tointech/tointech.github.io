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

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.03,"momentum":0.7,"steps":40}'></div>
<figcaption>Try it: the elongated bowl L = ½(x² + 10y²) from [[Gradient Descent]], with η = 0.03 and 40 steps. With momentum β = 0.7 the loss ends near 5·10⁻⁶; set β to 0 and plain gradient descent is still at 0.7, crawling along the shallow x-direction. Push β to 0.9 and the path overshoots and spirals, ending at 0.3: too much momentum. Momentum also tolerates larger steps: heavy-ball is stable up to η = 2(1 + β)/10, which is 0.34 for β = 0.7, against 0.2 for plain gradient descent.</figcaption>
</figure>

## Learn more
- [Distill, Why Momentum Really Works](https://distill.pub/2017/momentum/): the whole article; interactive analysis of momentum on quadratics.
- [Sebastian Ruder, An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/): sections on Momentum, Nesterov, Adagrad, RMSprop and Adam.
- [Dive into Deep Learning](https://d2l.ai/): Optimization Algorithms chapter (Momentum, RMSProp, Adam sections with code).
