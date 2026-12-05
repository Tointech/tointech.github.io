---
title: Stochastic Gradient Descent
status: leaf
updated: 2026-12-05
order: 2
tags: [optimization]
aliases: [SGD, Mini-batch]
---
> **Why it matters.** The exact gradient of a training loss is an average over *every* example, and with millions of examples one exact step costs a full pass over the data. Stochastic gradient descent estimates the gradient from a small random **mini-batch** instead, so it takes thousands of cheap, noisy steps in the time [[Gradient Descent]] takes one. It is how essentially every deep network is trained.

**Builds on:** [[Gradient Descent]] · [[Expectation and Variance]] · [[Loss Functions]] · [[Linear Regression]]<br>**Leads to:** [[Momentum and Adam]] · [[Neural Networks]] · [[Backpropagation]]
{: .nb-path}

## Intuition
Imagine estimating the average height in a country. You do not need to measure everyone: measuring 100 random people gives a good, if slightly noisy, answer, and it is 100,000 times cheaper. The full-data gradient is also just an average (of per-example gradients), so a random sample estimates it well.

The price is noise. Each step points *roughly* downhill rather than exactly downhill, so the path wobbles. Early in training this hardly matters, because you are far from the minimum and any downhill-ish step helps. Near the minimum the noise keeps the parameters jittering around it, which is why the learning rate is usually decreased over time.

## The idea
Most training losses are averages over $$N$$ examples:

$$
L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \ell_i(\theta), \qquad \nabla L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \nabla \ell_i(\theta),
$$

where $$\ell_i$$ is the loss on example $$i$$. SGD samples a mini-batch $$B$$ of $$b$$ indices (typically 32 to a few thousand) and uses

$$
\hat g = \frac{1}{b} \sum_{i \in B} \nabla \ell_i(\theta), \qquad \theta \leftarrow \theta - \eta \, \hat g .
$$

Two facts make this work:

- **Unbiased.** If $$B$$ is drawn uniformly at random, $$\mathbb{E}[\hat g] = \nabla L(\theta)$$: on average the step is the true gradient step (see [[Expectation]]).
- **Variance shrinks with batch size.** If the per-example gradients have variance $$\sigma^2$$ and the batch is sampled with replacement, $$\mathrm{Var}[\hat g] = \sigma^2 / b$$. Quadrupling the batch only halves the noise's standard deviation, while costing four times as much compute per step.

In practice the data are shuffled once per **epoch** (one pass over the data) and cut into consecutive mini-batches. "SGD" in papers almost always means mini-batch SGD; the original version uses $$b = 1$$.

**Learning-rate schedules.** With a constant $$\eta$$, SGD converges to a *noise ball* around the minimum whose size grows with $$\eta$$. Decaying $$\eta$$ (step decay, cosine decay, or $$\eta_t \propto 1/t$$ in theory) shrinks the ball. Deep learning schedules usually also start with a short **warm-up** where $$\eta$$ ramps up from near zero.

<figure class="nb-fig">
<div class="nb-widget" data-widget="sgd" data-config='{"n":40,"lr":0.15,"batch":1,"steps":60}'></div>
<figcaption>Figure 1. Fitting ŷ = w·x + b to 40 points by squared loss, from the same start. Full-batch gradient descent (blue) follows a smooth path to the minimum (green); SGD with one random example per step (orange) gets to the same region about as fast, at 1/40 of the cost per step, but then keeps jittering around the minimum, and its loss curve (right) stalls on a noisy plateau. Try it: raise the batch size and the jitter shrinks (at 40 the two paths coincide); lower η and the plateau drops, at the price of a slower start. Click the plot to start elsewhere.</figcaption>
</figure>

## Worked example
Fit $$\hat y = w x$$ (no bias) to three points $$(x, y) = (1, 2), (2, 4), (3, 5)$$ with per-example loss $$\ell_i(w) = (w x_i - y_i)^2$$, whose gradient is $$\nabla \ell_i(w) = 2 x_i (w x_i - y_i)$$. Start at $$w = 1$$ with $$\eta = 0.05$$.

**Per-example gradients at w = 1:**

- point 1: $$2 \cdot 1 \cdot (1 - 2) = -2$$
- point 2: $$2 \cdot 2 \cdot (2 - 4) = -8$$
- point 3: $$2 \cdot 3 \cdot (3 - 5) = -12$$

**Full gradient** (the average): $$(-2 - 8 - 12)/3 = -22/3 \approx -7.33$$. The full-batch step gives $$w = 1 + 0.05 \cdot 7.33 = 1.367$$.

**SGD with b = 1** picks one point at random. The three possible steps land at $$w = 1.1$$, $$1.4$$ or $$1.6$$. Their average is $$(1.1 + 1.4 + 1.6)/3 = 1.367$$, exactly the full-batch step: the estimate is unbiased.

**Noise:** the gradient estimate has variance $$\big((-2 + 7.33)^2 + (-8 + 7.33)^2 + (-12 + 7.33)^2\big)/3 \approx 16.9$$ (standard deviation about 4.1, more than half the size of the gradient itself). Averaging $$b$$ independently drawn examples divides this variance by $$b$$.

The least-squares answer is $$w^\star = \sum x_i y_i / \sum x_i^2 = 25/14 \approx 1.786$$. Every possible SGD step moves toward it, some more than others.

## Where it shows up
- [[Data Parallelism]] splits one big mini-batch across many GPUs: each computes the gradient on its share and the gradients are averaged, which is exactly the mini-batch estimate above.
- [[Q-Learning]] and [[Policy Gradients]] use the same idea with gradients estimated from sampled experience.

## Pitfalls
- **Not shuffling.** If the data are sorted (say, all cats then all dogs), consecutive mini-batches are not random samples and training can oscillate badly.
- **Comparing losses step by step.** Mini-batch losses are noisy; look at a moving average or the full validation loss.
- **Changing the batch size without retuning η.** A larger batch means less noise per step, and usually wants a larger learning rate.

## Learn more
- [CS229 lecture notes](https://cs229.stanford.edu/): batch vs stochastic gradient descent for least squares, in the linear regression chapter.
- [Sebastian Ruder, An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/): sections on batch, stochastic and mini-batch gradient descent and their challenges.
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 8 (Optimization for Training Deep Models), the sections on mini-batch algorithms and SGD.
- [Dive into Deep Learning](https://d2l.ai/): the Optimization Algorithms chapter, with runnable SGD and minibatch SGD code.
