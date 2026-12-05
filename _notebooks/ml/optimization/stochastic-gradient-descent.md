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
<svg viewBox="0 0 560 300" width="560" role="img" aria-label="Full-batch gradient descent path versus noisy stochastic gradient descent path on the loss contours of a linear regression">
<ellipse class="cm thin" cx="202.0" cy="135.7" rx="21.8" ry="7.6" transform="rotate(53.6 202.0 135.7)"/>
<ellipse class="cm thin" cx="202.0" cy="135.7" rx="43.5" ry="15.3" transform="rotate(53.6 202.0 135.7)"/>
<ellipse class="cm thin" cx="202.0" cy="135.7" rx="68.8" ry="24.1" transform="rotate(53.6 202.0 135.7)"/>
<ellipse class="cm thin" cx="202.0" cy="135.7" rx="97.3" ry="34.1" transform="rotate(53.6 202.0 135.7)"/>
<ellipse class="cm thin" cx="202.0" cy="135.7" rx="137.7" ry="48.2" transform="rotate(53.6 202.0 135.7)"/>
<path class="c2" d="M46.0,259.0 L113.2,175.3 L164.3,139.0 L173.2,132.5 L172.9,133.4 L200.0,117.6 L175.2,147.5 L168.9,139.6 L172.6,130.2 L187.8,121.2 L202.5,114.2 L193.6,119.4 L170.5,147.2 L235.8,106.9 L202.9,132.3 L194.7,143.2 L211.2,122.9 L187.5,140.1 L187.9,138.4 L180.2,119.8 L187.2,109.1 L177.1,125.9 L236.6,100.6 L227.4,106.3 L189.3,122.5 L185.8,125.2 L168.7,142.0 L184.0,122.9 L174.9,129.5 L192.0,108.5 L196.6,102.9 L196.9,103.3 L196.6,103.7 L169.0,135.4 L177.1,125.8 L168.0,116.6 L177.5,105.6 L174.4,114.9 L202.6,101.4 L177.1,116.4 L178.2,113.3 L184.6,105.9 L175.1,118.9 L232.9,94.4 L160.7,124.1 L146.6,140.3 L226.8,101.8 L213.8,117.1 L212.8,119.7 L206.1,111.2 L182.6,125.1 L197.0,107.2 L185.9,122.6 L184.2,127.6 L179.5,134.1 L190.8,120.0 L179.5,108.4 L170.1,124.1 L166.9,128.5 L236.4,99.9 L232.6,107.0"/>
<path class="c1 thick" d="M46.0,259.0 L156.9,176.6 L190.5,151.2 L200.6,143.2 L203.4,140.5 L204.2,139.5 L204.2,139.0 L204.1,138.6 L204.0,138.4 L203.8,138.1 L203.7,137.9 L203.5,137.7 L203.4,137.6 L203.3,137.4 L203.2,137.3 L203.1,137.1 L203.0,137.0 L202.9,136.9 L202.8,136.8 L202.8,136.7 L202.7,136.6 L202.6,136.5 L202.6,136.5 L202.5,136.4 L202.5,136.3 L202.4,136.3 L202.4,136.2 L202.4,136.2 L202.3,136.1 L202.3,136.1 L202.3,136.1 L202.3,136.0 L202.2,136.0 L202.2,136.0 L202.2,136.0 L202.2,135.9 L202.2,135.9 L202.2,135.9 L202.2,135.9 L202.1,135.9 L202.1,135.9 L202.1,135.8 L202.1,135.8 L202.1,135.8 L202.1,135.8 L202.1,135.8 L202.1,135.8 L202.1,135.8 L202.1,135.8 L202.1,135.8 L202.1,135.8 L202.1,135.8 L202.1,135.8 L202.1,135.8 L202.1,135.7 L202.0,135.7 L202.0,135.7 L202.0,135.7 L202.0,135.7 L202.0,135.7 L202.0,135.7"/>
<circle class="fm" cx="46.0" cy="259.0" r="6"/><text class="t" x="54.0" y="263.0">start</text>
<circle class="f3" cx="202.0" cy="135.7" r="4"/>
<line class="c1 thick" x1="330" y1="22" x2="354" y2="22"/><text class="t" x="360" y="26">full batch (all 40 points)</text>
<line class="c2" x1="330" y1="42" x2="354" y2="42"/><text class="t" x="360" y="46">SGD (1 random point/step)</text>
<text class="ts" x="500" y="296">slope w →</text>
<text class="ts" x="4" y="14">bias b ↑</text>
</svg>
<figcaption>Figure 1. Fitting ŷ = w·x + b to 40 points by squared loss, 60 steps with η = 0.15 from the same start. Full-batch GD (blue) follows a smooth path to the minimum (green). SGD with one random example per step (orange) reaches the same region just as quickly, at 1/40 of the cost per step, but then keeps jittering around the minimum instead of settling.</figcaption>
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
- [[Neural Networks]] are trained with mini-batch SGD or a variant; [[Backpropagation]] computes the mini-batch gradient $$\hat g$$.
- [[Momentum and Adam]] average successive noisy gradients, which both damps the noise and speeds up progress along flat directions.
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
