---
layout: notebook-book
title: Notation
author: Claude (AI)
published: false
description: The symbols used across the AI Notebook, in one place.
permalink: /notebooks/notation/
alt_url: /vi/notebooks/notation/
nav: false
---

<div class="post notebook-note">
<nav class="nb-crumbs"><span><a href="{{ '/notebooks/' | relative_url }}">notebook</a> / Notation</span></nav>
<header class="post-header"><div class="nb-title-row"><div class="nb-title-text"><h1 class="post-title">Notation</h1></div></div></header>
<article class="post-content" markdown="1">

The notes follow the usual conventions of machine-learning textbooks. A note that uses a symbol differently says so
where it does. When you meet an equation, read it slowly: say what kind of object every symbol is (number, vector,
matrix, function) and what its shape is. Most confusion goes away after that.

## Numbers, vectors and matrices

| Symbol                                                             | Meaning                                                                                                     |
| ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| $$a, \lambda, \eta$$                                               | A scalar (one number): plain italic or Greek letters.                                                       |
| $$\mathbf{x}$$ (or $$x$$)                                          | A vector: bold lowercase. A column vector unless said otherwise. Plain $$x$$ where nothing can be confused. |
| $$x_i$$                                                            | The $$i$$-th entry of $$\mathbf{x}$$, or the $$i$$-th example in a dataset (the note says which).           |
| $$W, X, A$$                                                        | A matrix: capital letter. $$X$$ is usually the data matrix, one example per row.                            |
| $$W_{ij}$$                                                         | The entry in row $$i$$, column $$j$$.                                                                       |
| $$\mathbb{R}^d$$, $$\mathbb{R}^{m \times n}$$                      | Vectors with $$d$$ real entries; matrices with $$m$$ rows and $$n$$ columns.                                |
| $$A^\top$$                                                         | Transpose: rows become columns.                                                                             |
| $$\mathbf{x} \cdot \mathbf{y} = \mathbf{x}^\top \mathbf{y}$$       | Dot product, $$\sum_i x_i y_i$$.                                                                            |
| $$\lVert \mathbf{x} \rVert$$, $$\lVert \mathbf{x} \rVert_1$$       | Euclidean (L2) length; L1 norm $$\sum_i \lvert x_i \rvert$$.                                                |
| $$\mathbf{x} \odot \mathbf{y}$$                                    | Element-wise product (same shapes, multiply entry by entry).                                                |
| $$I$$, $$A^{-1}$$, $$\det A$$, $$\operatorname{diag}(\mathbf{v})$$ | Identity matrix; inverse; determinant; the diagonal matrix with $$\mathbf{v}$$ on the diagonal.             |

See [Vectors](../math/linear-algebra/vectors/), [Matrices](../math/linear-algebra/matrices/) and
[Dot Product and Norms](../math/linear-algebra/dot-product/).

## Calculus

| Symbol                                      | Meaning                                                                                     |
| ------------------------------------------- | ------------------------------------------------------------------------------------------- |
| $$f'(x)$$, $$\dfrac{df}{dx}$$               | Derivative of a one-variable function.                                                      |
| $$\dfrac{\partial f}{\partial x_i}$$        | Partial derivative: change $$x_i$$ only, keep the other inputs fixed.                       |
| $$\nabla f$$, $$\nabla_\theta \mathcal{L}$$ | Gradient: the vector of all partial derivatives, same shape as the input ($$\theta$$ here). |
| $$J$$, $$H$$                                | Jacobian (derivatives of a vector-valued function) and Hessian (second derivatives).        |

See [Derivatives](../math/calculus/derivatives/), [Partial Derivatives and Gradients](../math/calculus/gradients/) and
[Jacobian, Hessian and Matrix Calculus](../math/calculus/jacobian-hessian/).

## Probability

| Symbol                                             | Meaning                                                                            |
| -------------------------------------------------- | ---------------------------------------------------------------------------------- |
| $$p(x)$$                                           | Probability (discrete) or density (continuous) of $$x$$.                           |
| $$p(y \mid x)$$                                    | Probability of $$y$$ given $$x$$.                                                  |
| $$p_\theta$$                                       | A model's distribution, with parameters $$\theta$$.                                |
| $$x \sim p$$                                       | $$x$$ is drawn from the distribution $$p$$.                                        |
| $$\mathcal{N}(\mu, \sigma^2)$$                     | Gaussian with mean $$\mu$$ and variance $$\sigma^2$$ (not the standard deviation). |
| $$\mathbb{E}[X]$$, $$\mathbb{E}_{x \sim p}[f(x)]$$ | Expectation (average); the subscript says over which distribution.                 |
| $$\operatorname{Var}(X)$$                          | Variance.                                                                          |
| $$\hat\theta$$, $$\hat y$$                         | A hat marks an estimate or a prediction.                                           |
| $$\mathbb{1}[\text{condition}]$$                   | Indicator: 1 if the condition holds, else 0.                                       |
| $$\propto$$                                        | Proportional to (equal up to a constant factor).                                   |
| $$\mathrm{KL}(p \,\Vert\, q)$$                     | KL divergence of $$p$$ and $$q$$; not symmetric: swapping them changes the value.  |

See [Random Variables and Distributions](../math/probability/random-variables/) and
[Expectation and Variance](../math/probability/expectation-variance/).

## Machine learning

| Symbol                                   | Meaning                                                                                     |
| ---------------------------------------- | ------------------------------------------------------------------------------------------- |
| $$\theta$$ (also $$W, \mathbf{b}$$)      | The parameters (weights and biases) a model learns.                                         |
| $$\mathcal{D} = \{(x_i, y_i)\}_{i=1}^n$$ | A dataset of $$n$$ examples: inputs $$x_i$$ with labels $$y_i$$.                            |
| $$n$$, $$d$$, $$B$$                      | Number of examples, number of features (dimensions), batch size.                            |
| $$\mathcal{L}$$                          | The loss, usually averaged over the examples in a batch.                                    |
| $$\eta$$                                 | Learning rate.                                                                              |
| $$\sigma(z)$$                            | The sigmoid $$1/(1 + e^{-z})$$. Next to a mean, $$\sigma$$ is a standard deviation instead. |
| $$\operatorname{softmax}(\mathbf{z})_i$$ | $$e^{z_i} / \sum_j e^{z_j}$$: turns scores into probabilities.                              |
| $$\log$$                                 | Natural logarithm. $$\log_2$$ when information is counted in bits.                          |
| $$\arg\min_\theta f(\theta)$$            | The $$\theta$$ at which $$f$$ is smallest (not the smallest value itself).                  |
| $$\approx$$                              | Approximately equal (a rounded number or an approximation).                                 |

## Language models and reinforcement learning

| Symbol                          | Meaning                                                                                                                                          |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| $$x$$, $$y$$                    | The prompt and the response. $$y_t$$ is the response's $$t$$-th token, $$y_{<t}$$ the tokens before it.                                          |
| $$Q, K, V$$                     | In attention: the query, key and value matrices. $$d_k$$ is the width of a key, $$h$$ the number of heads.                                       |
| $$T$$                           | Temperature when sampling tokens. In other places the number of steps or tokens.                                                                 |
| $$s$$, $$a$$, $$r$$             | State, action and reward; $$s'$$ is the next state.                                                                                              |
| $$\pi_\theta(a \mid s)$$        | A policy: the probability of action $$a$$ in state $$s$$. For a language model, $$\pi_\theta(y \mid x)$$ is the probability of a whole response. |
| $$\tau$$                        | A trajectory (one episode). In other places a temperature (contrastive learning) or a confidence threshold (semi-supervised learning).           |
| $$\gamma$$, $$G_t$$             | Discount factor; the return, the discounted sum of the rewards after step $$t$$.                                                                 |
| $$V^\pi(s)$$, $$Q^\pi(s, a)$$   | Expected return from state $$s$$, and from taking action $$a$$ there. Not the $$V$$ and $$Q$$ of attention.                                      |
| $$A^\pi(s, a)$$                 | Advantage $$Q^\pi(s, a) - V^\pi(s)$$: how much better $$a$$ is than what the policy does on average.                                             |
| $$\pi_{\text{ref}}$$, $$\beta$$ | The frozen reference model that RLHF and DPO stay close to; the weight of the KL penalty that keeps them there.                                  |

See [Attention](../ml/architectures/attention/), [Markov Decision Processes](../ml/reinforcement-learning/markov-decision-processes/),
[Policy Gradients](../ml/reinforcement-learning/policy-gradients/) and [RLHF and DPO](../ml/llms/rlhf-dpo/).

## Systems units

| Unit                        | Meaning                                                                                                             |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| B, KB, MB, GB, TB           | Bytes, in powers of 1000 (1 GB = $$10^9$$ bytes), as GPU makers and bandwidth figures use them.                     |
| KiB, MiB, GiB               | Powers of 1024 (1 GiB = $$2^{30}$$ bytes), as operating systems often report memory.                                |
| FLOPs                       | A number of floating-point operations (a multiply-add counts as 2).                                                 |
| FLOP/s, TFLOP/s             | Operations per second; T = $$10^{12}$$.                                                                             |
| 7B, 70B                     | A model with 7 or 70 billion parameters.                                                                            |
| fp32, bf16, fp16, fp8, int8 | Number formats: 4, 2, 2, 1 and 1 bytes per value. See [Floating-Point Numbers](../systems/numbers/floating-point/). |

</article>
</div>
