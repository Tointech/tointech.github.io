---
title: Recurrent Neural Networks
status: seed
updated: 2026-12-05
order: 2
tags: [deep-learning, sequences]
aliases: [RNN]
---
> **Why it matters.** Text, speech and time series come as sequences of varying length. A recurrent network reads them one step at a time while carrying a hidden state, a running summary of everything seen so far. RNNs were the standard sequence model before [[Attention]], and their weaknesses explain why the [[Transformer]] took over.

**Builds on:** [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]]<br>**Leads to:** [[Embeddings]] · [[Attention]] · [[Language Models]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The recurrence $$h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b)$$ and output $$\hat y_t = W_{hy} h_t$$: the same weights at every time step.
- Backpropagation through time: unroll the loop into a deep network and apply [[Backpropagation]].
- Vanishing and exploding gradients: the gradient through $$T$$ steps contains $$T$$ factors of $$W_{hh}$$ (its largest [[Eigenvalues|eigenvalue]] decides which); gradient clipping.
- LSTM and GRU gates as a learned "keep / forget" switch that lets information and gradients survive many steps.
- The bottleneck: one fixed-size vector must summarize the whole past, and steps cannot be computed in parallel; [[Attention]] removes both limits.
- Figure idea: the RNN cell drawn folded (with a loop) and unrolled over 4 time steps.

<figure class="nb-fig">
<div class="nb-widget" data-widget="rnn-unroll" data-config='{"rho":0.9,"T":30,"tanh":true}'></div>
<figcaption>Try it: backpropagation through time in an RNN with 8 hidden units and W = ρ·(orthogonal matrix). The gradient norm at step t is at most ρ^(T−t) (dashed): move ρ just below or above 1 and see it vanish or explode over 30 steps; switch off tanh to see the pure geometric rate.</figcaption>
</figure>

## Learn more
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 10 (Sequence Modeling: Recurrent and Recursive Nets).
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): lectures and notes on recurrent networks, vanishing gradients and LSTMs.
- [colah's blog](https://colah.github.io/): "Understanding LSTM Networks", the classic diagram-first explanation of the LSTM.
