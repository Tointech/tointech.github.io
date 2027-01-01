---
title: Stochastic Gradient Descent
updated: 2027-01-01
order: 3
tags: [optimization]
aliases: [SGD, Mini-batch]
---

> **Why it matters.** The exact gradient of a training loss is an average over *every* example, and with millions of examples one exact step costs a full pass over the data. Stochastic gradient descent estimates the gradient from a small random **mini-batch** instead, so it takes thousands of cheap, noisy steps in the time [[Gradient Descent]] takes one. It is how essentially every deep network is trained.

**Builds on:** [[Gradient Descent]] · [[Expectation and Variance]] · [[Loss Functions]] · [[Linear Regression]]<br>**Leads to:** [[Momentum and Adam]] · [[Neural Networks]] · [[Backpropagation]] · [[Data Parallelism]] · [[Debugging Training]] · [[Hyperparameter Tuning]] · [[PyTorch Essentials]]
{: .nb-path}

## A gradient is an average, so sample it

Imagine estimating the average height in a country. You do not need to measure everyone: measuring 100 random people gives a good, if slightly noisy, answer, and it is 100,000 times cheaper. The full-data gradient is also just an average, so a random sample estimates it well. Most training losses average over $$N$$ examples:

$$
L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \ell_i(\theta), \qquad \nabla L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \nabla \ell_i(\theta),
$$

where $$\ell_i$$ is the loss on example $$i$$. SGD samples a mini-batch $$B$$ of $$b$$ indices (typically 32 to a few thousand) and uses

$$
\hat g = \frac{1}{b} \sum_{i \in B} \nabla \ell_i(\theta), \qquad \theta \leftarrow \theta - \eta \, \hat g .
$$

In practice the data are shuffled once per **epoch** (one pass over the data) and cut into consecutive mini-batches. The shuffle matters: if the data are sorted (say, all cats then all dogs), consecutive mini-batches are not random samples and training can oscillate badly. "SGD" in papers almost always means mini-batch SGD; the original version uses $$b = 1$$.

The price is noise. Each step points *roughly* downhill rather than exactly downhill, so the path wobbles. Two facts make the trade worth it: the estimate is right on average, and its noise shrinks in a predictable way with $$b$$.

The two walkers below take the same number of steps, but orange looks at one example per step and blue at all 40. Orange does 40 times less work. What does it lose?

<figure class="nb-fig">
<div class="nb-widget" data-widget="sgd" data-config='{"n":40,"lr":0.15,"batch":1,"steps":60,"play":true}'></div>
<figcaption>Figure 1. Fitting a line ŷ = w·x + b to 40 points. Blue looks at all 40 points before every step; orange looks at one random point. Both start at the same place, and the green dot is the minimum. Press ▶, then change the batch size and η. Click the plot to start elsewhere.</figcaption>
</figure>

What to notice:

- Orange reaches the neighbourhood of the minimum in about as many steps as blue.
- Then it never settles. It keeps jittering around the minimum, and its loss (right) stops falling.
- A larger batch makes the jitter smaller. At batch size 40 the two paths are the same.
- A smaller η also makes the jitter smaller, but the start is slower.

## Why the mini-batch gradient is unbiased

If every example is equally likely to be picked, then the average over all possible picks is the average over the data, and that average is the full gradient. So a single step may point the wrong way, but the steps are right on average: $$\mathbb{E}[\hat g] = \nabla L(\theta)$$. This is what **unbiased** means.

Draw one index $$i$$ uniformly from $$\{1, \dots, N\}$$. Each example has probability $$1/N$$, so the expected gradient is ([[Expectation and Variance|expectation]])

$$
\mathbb{E}\big[\nabla \ell_i(\theta)\big] = \sum_{i=1}^{N} \frac{1}{N}\, \nabla \ell_i(\theta) = \nabla L(\theta).
$$

A mini-batch averages $$b$$ such draws, and expectation is linear, so

$$
\mathbb{E}[\hat g] = \frac{1}{b}\sum_{j=1}^{b} \mathbb{E}\big[\nabla \ell_{i_j}(\theta)\big] = \frac{1}{b} \cdot b \cdot \nabla L(\theta) = \nabla L(\theta).
$$

This only needs each drawn index to be uniform on its own, so it also holds when the batch is drawn without replacement (as with a shuffled epoch).

## How the noise scales with batch size

Averaging cancels noise: when one example pulls too far left and another too far right, the pulls partly cancel. But the cancelling gets slower as the batch grows. Suppose the gradient of a single example is typically off by 8. Then the gradient of a batch of $$b$$ independent examples is typically off by $$8/\sqrt{b}$$:

| Batch size $$b$$ | Cost per step | Typical error |
|---|---|---|
| 1 | 1 | 8 |
| 4 | 4 | 4 |
| 16 | 16 | 2 |
| 64 | 64 | 1 |

Each row costs four times as much as the one above and only halves the error.

**Where $$\sqrt{b}$$ comes from.** Call $$\sigma^2$$ the variance of the single-example gradients around their mean (above, $$\sigma = 8$$). For a batch of $$b$$ examples drawn independently, the variance is $$b$$ times smaller, $$\operatorname{Var}[\hat g] = \sigma^2 / b$$, and the typical error is its square root, $$\sigma/\sqrt{b}$$.

In symbols, $$\sigma^2 = \frac{1}{N}\sum_i \lVert \nabla \ell_i(\theta) - \nabla L(\theta) \rVert^2$$ (the total variance over all coordinates). If the $$b$$ indices are drawn independently (with replacement), the variance of a sum of independent terms is the sum of their variances:

$$
\operatorname{Var}[\hat g] = \frac{1}{b^2} \sum_{j=1}^{b} \operatorname{Var}\big[\nabla \ell_{i_j}\big] = \frac{1}{b^2} \cdot b\, \sigma^2 = \frac{\sigma^2}{b}.
$$

Without replacement the draws are slightly negatively correlated and the variance is a bit smaller, $$\frac{\sigma^2}{b} \cdot \frac{N - b}{N - 1}$$, which correctly drops to 0 when $$b = N$$ (the full gradient).

So the noise's standard deviation falls like $$1/\sqrt{b}$$, while the cost per step grows like $$b$$. Whether a larger batch is worth it depends on how the noise compares with the signal $$\lVert \nabla L \rVert$$:

- Early in training $$\lVert \nabla L \rVert$$ is large, any downhill-ish step helps, and small batches are efficient.
- Near a minimum $$\nabla L \to 0$$ but $$\sigma$$ does not, so the noise dominates and larger batches (or smaller steps) pay off.

The batch size at which the noise is about as large as the signal is an estimate of the **critical batch size**. Setting $$\sigma^2/b = \lVert \nabla L \rVert^2$$ gives $$b = \sigma^2 / \lVert \nabla L \rVert^2$$, a ratio sometimes called the gradient noise scale. With $$\sigma = 8$$ and a full gradient of size 1, it is 64. Below the critical batch size, doubling $$b$$ roughly halves the number of steps needed; well above it, extra examples per step are mostly wasted.

## Fitting y = wx to three points by hand

Fit $$\hat y = w x$$ (no bias) to three points $$(x, y) = (1, 2), (2, 4), (3, 5)$$ with per-example loss $$\ell_i(w) = (w x_i - y_i)^2$$, whose gradient is $$\nabla \ell_i(w) = 2 x_i (w x_i - y_i)$$. Start at $$w = 1$$ with $$\eta = 0.05$$.

**Per-example gradients at w = 1:**

- point 1: $$2 \cdot 1 \cdot (1 - 2) = -2$$
- point 2: $$2 \cdot 2 \cdot (2 - 4) = -8$$
- point 3: $$2 \cdot 3 \cdot (3 - 5) = -12$$

**Full gradient** (the average): $$(-2 - 8 - 12)/3 = -22/3 \approx -7.33$$. The full-batch step gives $$w = 1 + 0.05 \cdot 7.33 = 1.367$$.

**SGD with b = 1** picks one point at random. The three possible steps land at $$w = 1.1$$, $$1.4$$ or $$1.6$$. Their average is $$(1.1 + 1.4 + 1.6)/3 = 1.367$$, exactly the full-batch step: the estimate is unbiased.

**Noise:** the gradient estimate has variance $$\big((-2 + 7.33)^2 + (-8 + 7.33)^2 + (-12 + 7.33)^2\big)/3 \approx 16.9$$ (standard deviation about 4.1, more than half the size of the gradient itself). Averaging $$b$$ independently drawn examples divides this variance by $$b$$.

The least-squares answer is $$w^\star = \sum x_i y_i / \sum x_i^2 = 25/14 \approx 1.786$$. Every possible SGD step moves toward it, some more than others. But at $$w^\star$$ itself the per-example gradients are $$-0.43$$, $$-1.71$$ and $$+2.14$$: they average to zero, yet each single one is not zero, so SGD keeps moving. That is the next section.

## Why SGD never quite settles

The jitter in Figure 1 has a simple cause. Near the minimum the true slope is almost zero, but the noise is not, so every step still kicks the point a little. With a constant $$\eta$$, SGD ends up moving around inside a **noise ball** around the minimum.

How big is the ball? Two effects balance. The noise kicks the point away from the minimum, and the slope of the valley pulls it back.

- A larger $$\eta$$ makes every kick bigger, so the ball grows.
- A larger batch has less noise, so the ball shrinks.
- A more sharply curved valley pulls back harder, so the ball shrinks.

In one dimension, for a valley of curvature $$a$$ and gradient noise of variance $$s^2/b$$, the variance of the position is about $$\eta s^2 / (2ab)$$.

<details class="nb-more" markdown="1">
<summary markdown="span">How big is the ball? The 1-D calculation</summary>

Let $$L(w) = \tfrac{a}{2} w^2$$ (minimum at 0, curvature $$a$$), and model the mini-batch gradient as the true gradient plus independent noise, $$\hat g = a w + \xi$$ with $$\mathbb{E}[\xi] = 0$$ and $$\operatorname{Var}[\xi] = s^2 / b$$. One step:

$$
w_{t+1} = w_t - \eta (a w_t + \xi_t) = (1 - \eta a)\, w_t - \eta\, \xi_t .
$$

The mean shrinks by $$1 - \eta a$$ per step, just as in [[Gradient Descent]], so it goes to 0. The variance $$v_t = \operatorname{Var}[w_t]$$ obeys ($$\xi_t$$ is independent of $$w_t$$)

$$
v_{t+1} = (1 - \eta a)^2\, v_t + \eta^2 \frac{s^2}{b}.
$$

It settles where $$v_{t+1} = v_t = v$$:

$$
v = \frac{\eta^2 s^2 / b}{1 - (1 - \eta a)^2} = \frac{\eta^2 s^2 / b}{\eta a\,(2 - \eta a)} = \frac{\eta\, s^2}{a\, b\,(2 - \eta a)} \approx \frac{\eta\, s^2}{2 a b} \quad (\eta a \ll 1).
$$

</details>

The size of the ball grows with the learning rate and shrinks with the batch size, through the ratio $$\eta / b$$. Halving $$\eta$$ or doubling $$b$$ halves the variance. In the three-point example ($$a = 28/3$$, $$s^2 = 2.57$$ at $$w^\star$$, $$\eta = 0.05$$, $$b = 1$$) the formula predicts a spread of about $$0.09$$ around $$w^\star = 1.786$$; a simulation gives about $$0.10$$ (the formula ignores that the noise also depends on $$w$$).

This is also why mini-batch losses look noisy even when training is going well: judge progress by a moving average or by the full validation loss, not step by step.

Figure 2 checks both formulas, the $$\sigma^2/b$$ noise and the $$\eta/b$$ noise ball, on a real model: softmax regression on 1797 handwritten digits.

<figure class="nb-fig">
<img src="/assets/img/notebook/stochastic-gradient-descent-digits.png" alt="Three panels for softmax regression on the scikit-learn digits. a: log-log plot of the mean squared error of the mini-batch gradient against batch size from 1 to 1797, measured at the optimum; points sampled with replacement lie on the line sigma squared over b, and points sampled without replacement follow a dashed curve that bends down to zero at the full dataset. b: training loss gap on a log scale over 30 epochs from zero weights at learning rate 0.2; batch size 1 (orange) drops fast and then fluctuates around 0.2, batch size 16 (green) drops and fluctuates around 0.01, and full-batch gradient descent (blue) declines slowly in a straight line to about 0.7. c: log-log plot of the stationary loss gap against eta over b for 16 runs with four learning rates and four batch sizes; the points from all batch sizes fall on one line, eta sigma squared over 4b, bending above it only at the largest eta over b." loading="lazy">
<figcaption>Figure 2. The two formulas measured on 1797 handwritten digits. (a) The noise falls as 1/b, as predicted. (b) For the same amount of computing, one example per step gets close fastest but stays noisy; batch size 16 settles much lower; full batch has hardly started. (c) How far training stays above the minimum depends only on η/b, as long as the steps are small. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: scikit-learn digits (UCI Optical Recognition of Handwritten Digits, Alpaydin and Kaynak 1998, CC BY 4.0). Figure drawn for this notebook (measured on a server CPU).</span></figcaption>
</figure>

## Learning-rate schedules

The noise ball suggests the classic recipe: a large $$\eta$$ early, to travel fast while the gradient signal is strong, and a small $$\eta$$ late, to shrink the ball. Theory for convex problems uses $$\eta_t \propto 1/t$$ or $$1/\sqrt{t}$$; deep learning uses smoother shapes. The most common today is **linear warmup followed by cosine decay**. With peak rate $$\eta_{\max}$$, floor $$\eta_{\min}$$, $$W$$ warmup steps and $$T$$ steps in total:

$$
\eta_t = \eta_{\max}\,\frac{t}{W} \quad (t < W), \qquad \eta_t = \eta_{\min} + \tfrac12(\eta_{\max} - \eta_{\min})\Big(1 + \cos\Big(\pi\,\frac{t - W}{T - W}\Big)\Big) \quad (t \ge W).
$$

For example, take $$T = 1000$$ steps, $$W = 50$$ warmup steps and a floor of 10% of the peak, as in Figure 3:

| Step $$t$$ | Learning rate, as a share of the peak |
|---|---|
| 25 | 0.5 (halfway through the warmup) |
| 50 | 1 (the peak) |
| 525 | 0.55 (halfway through the decay) |
| 1000 | 0.1 (the floor) |

The cosine starts flat (little decay early, while progress is fast), falls fastest in the middle, and flattens again as it reaches $$\eta_{\min}$$. Llama 2, for example, used 2000 warmup steps and a cosine decay to 10% of the peak rate.

**Why warm up?** At initialization the network is far from any good region, gradients can be large, and the curvature can be high. Recall from [[Gradient Descent]] that a step is only stable when $$\eta$$ is below about $$2/\lambda_{\max}$$: the peak rate that is fine later can make the first steps diverge (a loss spike, or NaN). Ramping up gives the parameters time to move into a calmer region first. With [[Momentum and Adam|Adam]] there is a second reason: its per-parameter step sizes come from running averages of squared gradients, which are poor estimates during the first steps.

**Why decay at the end?** Lowering $$\eta$$ shrinks the noise ball, so the loss typically drops noticeably during the final decay. That observation underlies the **warmup-stable-decay** (WSD) schedule: hold $$\eta$$ constant after warmup and decay only in a short final phase. Its advantage is flexibility: the constant phase can be stopped at any point and branched into a decay, so one run serves several training lengths.

<figure class="nb-fig">
<svg viewBox="0 0 600 240" width="600" role="img" aria-label="Learning rate against training step for warmup plus cosine decay and for warmup-stable-decay">
<line class="grid" x1="60" y1="40" x2="540" y2="40"/>
<line class="grid" x1="60" y1="120" x2="540" y2="120"/>
<line class="grid" x1="60" y1="184" x2="540" y2="184"/>
<line class="ax" x1="60" y1="200" x2="548" y2="200"/>
<line class="ax" x1="60" y1="200" x2="60" y2="32"/>
<text class="ts" x="54" y="44" text-anchor="end">η_max</text>
<text class="ts" x="54" y="124" text-anchor="end">0.5</text>
<text class="ts" x="54" y="188" text-anchor="end">0.1</text>
<text class="ts tc" x="60" y="214">0</text>
<text class="ts tc" x="252" y="214">400</text>
<text class="ts tc" x="444" y="214">800</text>
<text class="ts tc" x="540" y="214">1000</text>
<line class="cm dash" x1="84" y1="40" x2="84" y2="200"/>
<text class="ts" x="88" y="194">warmup (50 steps)</text>
<path class="c1 thick" d="M60,200 L64.8,168 L69.6,136 L74.4,104 L79.2,72 L84,40 L91.7,40.1 L99.5,40.4 L107.2,40.9 L114.9,41.6 L122.6,42.5 L130.4,43.6 L138.1,44.9 L145.8,46.4 L153.6,48.1 L161.3,50 L169,52 L176.7,54.2 L184.5,56.6 L192.2,59.1 L199.9,61.8 L207.7,64.6 L215.4,67.5 L223.1,70.6 L230.8,73.8 L238.6,77.1 L246.3,80.5 L254,84 L261.8,87.6 L269.5,91.2 L277.2,94.9 L284.9,98.7 L292.7,102.4 L300.4,106.3 L308.1,110.1 L315.9,113.9 L323.6,117.7 L331.3,121.6 L339.1,125.3 L346.8,129.1 L354.5,132.8 L362.2,136.4 L370,140 L377.7,143.5 L385.4,146.9 L393.2,150.2 L400.9,153.4 L408.6,156.5 L416.3,159.4 L424.1,162.2 L431.8,164.9 L439.5,167.4 L447.3,169.8 L455,172 L462.7,174 L470.4,175.9 L478.2,177.6 L485.9,179.1 L493.6,180.4 L501.4,181.5 L509.1,182.4 L516.8,183.1 L524.5,183.6 L532.3,183.9 L540,184"/>
<path class="c2 thick dash" d="M60,200 L84,40 L444,40 L540,184"/>
<text class="t tc" x="300" y="234">training step t (of T = 1000)</text>
<line class="c1 thick" x1="330" y1="70" x2="354" y2="70"/>
<text class="ts" x="360" y="74">warmup + cosine decay</text>
<line class="c2 thick dash" x1="330" y1="90" x2="354" y2="90"/>
<text class="ts" x="360" y="94">warmup-stable-decay</text>
<text class="tb tc" x="300" y="22">Learning rate during training (η_min = 0.1 η_max)</text>
</svg>
<figcaption>Figure 3. Two common schedules over 1000 steps with 50 warmup steps. Cosine (blue) decays smoothly from the peak to the floor; it is halfway down at the midpoint of the decay. Warmup-stable-decay (orange) holds the peak and decays only over the last 200 steps, so the same run can be stopped and decayed at any length.</figcaption>
</figure>

## Batch size and learning rate together

Because the noise ball depends on $$\eta / b$$, the two cannot be tuned independently. Changing the batch size without retuning $$\eta$$ is a common mistake.

**The rule for SGD.** A common heuristic is the **linear scaling rule**: when the batch grows by a factor $$k$$, multiply $$\eta$$ by $$k$$ too (usually together with a warmup). Going from batch size 256 to 1024 is $$k = 4$$, so $$\eta = 0.1$$ becomes $$0.4$$. The intuition: $$k$$ small steps on $$k$$ different mini-batches move about as far as one step of $$k$$ times the size on the combined batch, as long as the gradient changes little over those steps.

**When it breaks down.** The rule fails once $$b$$ passes the critical batch size, or once $$k\eta$$ exceeds the stability limit from [[Gradient Descent]].

**The rule for Adam.** For [[Momentum and Adam|Adam]] the usual heuristic is gentler: multiply $$\eta$$ by $$\sqrt{k}$$, which is 2 in the example ([[Hyperparameter Tuning#Batch size and learning rate move together|Hyperparameter Tuning]]).

Large batches matter because of hardware: [[Data Parallelism]] splits one big mini-batch across many GPUs, each computes the gradient on its share, and the gradients are averaged, which is exactly the estimate $$\hat g$$ above. The same sampled-gradient idea drives reinforcement learning, where [[Q-Learning]] and [[Policy Gradients]] estimate gradients from sampled experience.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">At the current parameter, four training examples have gradients $$-4, 0, 2, 6$$. What is the full gradient, the variance of a one-example estimate, and the standard deviation of a mini-batch estimate with $$b = 4$$ drawn with replacement?</summary>

The full gradient is the mean, $$4/4 = 1$$. The deviations are $$-5, -1, 1, 5$$, so $$\sigma^2 = (25 + 1 + 1 + 25)/4 = 13$$. With $$b = 4$$ the variance is $$13/4 = 3.25$$, a standard deviation of about $$1.8$$, still larger than the gradient itself.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The training file is sorted by class (all cats, then all dogs), and mini-batches are taken in file order without shuffling. What goes wrong?</summary>

Consecutive mini-batches are no longer random samples, so each gradient is a biased estimate of the full gradient: for a while the model only sees cats and is pushed toward "cat", then only dogs. Training oscillates badly. Shuffle the data every epoch.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You move a working SGD setup from batch size 256 to 2048 to use more GPUs, keeping the same learning rate. What should you expect, and what is the usual adjustment?</summary>

With the same $$\eta$$ each step moves about as far as before but you take 8 times fewer steps per epoch, so progress per epoch drops. The linear scaling rule multiplies $$\eta$$ by 8, usually with a warmup, and holds until the batch passes the critical batch size or $$8\eta$$ exceeds the stability limit.

</details>

## Learn more

- [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf): batch vs stochastic gradient descent for least squares, in the linear regression chapter.
- [Sebastian Ruder, An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/): sections on batch, stochastic and mini-batch gradient descent and their challenges.
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 8 (Optimization for Training Deep Models), the sections on mini-batch algorithms and SGD.
- [Dive into Deep Learning](https://d2l.ai/): the Optimization Algorithms chapter, with runnable SGD and minibatch SGD code.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Mini-batch noise measured on softmax regression for the 1797 scikit-learn digits (64 pixels plus a bias, L2 penalty 0.01). (a) At the optimum W\*, the per-example gradients have total variance σ² = 2.60. Averaging 400 random mini-batches of each size, the squared error of ĝ follows σ²/b within a few percent from b = 1 to b = 1797 when sampling with replacement; without replacement it follows σ²/b · (N − b)/(N − 1) and is exactly zero for the full batch.

(b) The trade-off in training, all three at η = 0.2, against epochs (equal compute). One example per step gets close fastest but then fluctuates around a loss gap of about 0.2; b = 16 settles around 0.01; full-batch gradient descent takes only 30 steps in 30 epochs and is still at 0.74.

(c) The noise ball: runs started at W\* with η from 0.05 to 0.4 and b from 1 to 64. Summing the 1-D result over directions (each contributes a·v/2 = ηs²/(4b) to the loss) predicts a stationary excess loss of ησ²/(4b), whatever the curvature; the measurements from all four batch sizes fall on that one line, within 13% for every run with η/b ≤ 0.025: to first order only η/b matters. At the largest step (η = 0.4, b = 1) the measured excess is 2.8 times the prediction, where the small-step approximation and the assumption of noise independent of W both fail.

</div>
