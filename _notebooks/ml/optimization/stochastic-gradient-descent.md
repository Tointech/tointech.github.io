---
title: Stochastic Gradient Descent
updated: 2027-01-02
order: 3
tags: [optimization]
aliases: [SGD, Mini-batch]
---

> **Why it matters.** The exact gradient of a training loss is an average over *every* example. With a million examples, [[Gradient Descent]] must go through all of them before it can make a single step. Stochastic gradient descent estimates the gradient from a small random group of examples, a **mini-batch**. With 100 examples per step it makes 10,000 steps for the same amount of computing. Each step is less accurate, but together they usually get much further. Neural networks are almost always trained this way.

**Builds on:** [[Gradient Descent]] · [[Expectation and Variance]] · [[Loss Functions]] · [[Linear Regression]]<br>**Leads to:** [[Momentum and Adam]] · [[Neural Networks]] · [[Backpropagation]] · [[Data Parallelism]] · [[Debugging Training]] · [[Hyperparameter Tuning]] · [[PyTorch Essentials]]
{: .nb-path}

## A gradient is an average, so sample it

Imagine estimating the average height in a country of 10 million people. You do not need to measure everyone. Measuring 100 people chosen at random gives an answer that is only slightly off, for 100,000 times less work. The gradient over all the data is an average too, so a random sample of the examples can estimate it. Most training losses are averages over the $$N$$ training examples:

$$
L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \ell_i(\theta), \qquad \nabla L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \nabla \ell_i(\theta),
$$

where $$\ell_i$$ is the loss on example $$i$$ and $$\theta$$ stands for all parameters. Stochastic gradient descent (SGD) picks $$b$$ examples at random. The set $$B$$ of their numbers is the mini-batch, and $$b$$ is the **batch size**, often between 32 and a few thousand. It averages the gradients of these examples only and makes an ordinary gradient descent step with the result ($$\eta$$ is the learning rate):

$$
\hat g = \frac{1}{b} \sum_{i \in B} \nabla \ell_i(\theta), \qquad \theta \leftarrow \theta - \eta \, \hat g .
$$

In practice the examples are put in random order and cut into consecutive mini-batches, so that each example is used once. One such pass over the data is called an **epoch**, and for the next one the order is shuffled again. The shuffling is needed. If the data are sorted, for example all cats first and then all dogs, the first mini-batches contain only cats and do not represent the data. In the original version of SGD, $$b$$ was 1. Today "SGD" almost always means the version with mini-batches.

The estimate is not exact. Its error, which changes randomly from step to step, is called **noise**. A step therefore points only roughly downhill, and the path wobbles. SGD still works because of two facts, which the next two sections explain: the estimate is right on average, and its noise shrinks with $$b$$ in a way we can calculate.

In the figure below, two paths take the same number of steps. Orange looks at one example per step and blue at all 40, so orange does 40 times less work. What does it lose?

<figure class="nb-fig">
<div class="nb-widget" data-widget="sgd" data-config='{"n":40,"lr":0.15,"batch":1,"steps":60,"play":true}'></div>
<figcaption>Figure 1. Fitting a line ŷ = w·x + b to 40 points (here b is the intercept of the line, not the batch size). Blue looks at all 40 points before every step; orange looks at one random point. Both start at the same place, and the green dot is the minimum. Press ▶, then change the batch size and η. Click the plot to start elsewhere.</figcaption>
</figure>

What to notice:

- Orange reaches the neighbourhood of the minimum in about as many steps as blue.
- After that it never comes to rest. It keeps jumping around the minimum, and its loss (right) stops falling.
- With a larger batch the jumps are smaller. At batch size 40 the two paths are the same, because both use all 40 points.
- With a smaller η the jumps are also smaller, but the way to the minimum takes more steps.

## Why the mini-batch gradient is unbiased

If every example is equally likely to be picked, then the average over all possible picks is the average over the data, and that average is the full gradient. So a single step may point the wrong way, but the steps are right on average: $$\mathbb{E}[\hat g] = \nabla L(\theta)$$. This is what **unbiased** means.

To see this, draw the number $$i$$ of one example at random from $$\{1, \dots, N\}$$. Each has probability $$1/N$$. The expected gradient is the sum of all possible gradients times their probabilities ([[Expectation and Variance|expectation]]):

$$
\mathbb{E}\big[\nabla \ell_i(\theta)\big] = \sum_{i=1}^{N} \frac{1}{N}\, \nabla \ell_i(\theta) = \nabla L(\theta).
$$

A mini-batch averages $$b$$ such draws; call their numbers $$i_1, \dots, i_b$$. The expectation of a sum is the sum of the expectations, so

$$
\mathbb{E}[\hat g] = \frac{1}{b}\sum_{j=1}^{b} \mathbb{E}\big[\nabla \ell_{i_j}(\theta)\big] = \frac{1}{b} \cdot b \cdot \nabla L(\theta) = \nabla L(\theta).
$$

The draws need not be independent for this. It is enough that every draw, looked at alone, picks each example with probability $$1/N$$. So the result also holds for a mini-batch in which no example appears twice, as in a shuffled epoch.

## How the noise scales with batch size

Averaging reduces noise: when the gradient of one example is too large and that of another too small, the errors partly cancel. But each further reduction needs more and more examples. Suppose that the gradient of a single example typically differs from the full gradient by 8 (a number chosen for this example). Then the average over $$b$$ independent examples typically differs by $$8/\sqrt{b}$$:

| Batch size $$b$$ | Cost per step | Typical error |
|---|---|---|
| 1 | 1 | 8 |
| 4 | 4 | 4 |
| 16 | 16 | 2 |
| 64 | 64 | 1 |

Each row costs four times as much as the one above and only halves the error.

**Where $$\sqrt{b}$$ comes from.** Call $$\sigma^2$$ the average squared distance between the gradient of one example and the full gradient, $$\sigma^2 = \frac{1}{N}\sum_i \lVert \nabla \ell_i(\theta) - \nabla L(\theta) \rVert^2$$. This is the variance of the single-example gradient, added up over all parameters. The typical error of one example is $$\sigma$$, which was 8 above.

Draw the $$b$$ examples independently, so that the same one may be drawn twice. The variance of a sum of independent terms is the sum of their variances, which gives $$b\,\sigma^2$$. Dividing the sum by $$b$$ divides its variance by $$b^2$$:

$$
\operatorname{Var}[\hat g] = \frac{1}{b^2} \sum_{j=1}^{b} \operatorname{Var}\big[\nabla \ell_{i_j}\big] = \frac{1}{b^2} \cdot b\, \sigma^2 = \frac{\sigma^2}{b}.
$$

The typical error is the square root of this, $$\sigma/\sqrt{b}$$. If no example may be drawn twice, the variance is a little smaller, $$\frac{\sigma^2}{b} \cdot \frac{N - b}{N - 1}$$. For $$b = N$$ this is 0, as it must be, because the mini-batch then contains all the data.

Is a larger batch worth its cost? That depends on how the noise compares with the length of the full gradient, $$\lVert \nabla L \rVert$$:

- Early in training the full gradient is usually long. Even a noisy estimate then points roughly downhill, and small batches give the most progress for the computing used.
- Near a minimum the full gradient goes to 0, but the gradients of single examples do not, so $$\sigma$$ stays above 0. The steps are then mostly noise, and larger batches or a smaller learning rate help.

The batch size at which the noise is about as large as the full gradient is an estimate of the **critical batch size**. Setting $$\sigma^2/b = \lVert \nabla L \rVert^2$$ gives $$b = \sigma^2 / \lVert \nabla L \rVert^2$$, a ratio also called the gradient noise scale. With $$\sigma = 8$$ and a full gradient of length 1, it is 64. Well below the critical batch size, doubling $$b$$ roughly halves the number of steps needed, so the total work stays the same. Well above it, doubling $$b$$ doubles the work per step but saves few steps.

## Fitting y = wx to three points by hand

This small example shows all of this with numbers. Fit the line $$\hat y = w x$$ through the origin to three points $$(x, y) = (1, 2), (2, 4), (3, 5)$$. The loss of one example is the squared error $$\ell_i(w) = (w x_i - y_i)^2$$, and its derivative is $$\nabla \ell_i(w) = 2 x_i (w x_i - y_i)$$. We choose to start at $$w = 1$$ with the learning rate $$\eta = 0.05$$.

**Per-example gradients at w = 1:**

- point 1: $$2 \cdot 1 \cdot (1 - 2) = -2$$
- point 2: $$2 \cdot 2 \cdot (2 - 4) = -8$$
- point 3: $$2 \cdot 3 \cdot (3 - 5) = -12$$

**Full gradient** (the average): $$(-2 - 8 - 12)/3 = -22/3 \approx -7.33$$. A step of gradient descent with all three points (a **full-batch** step) gives $$w = 1 + 0.05 \cdot 7.33 = 1.367$$.

**SGD with b = 1** picks one point at random. With point 1 it lands at $$1 + 0.05 \cdot 2 = 1.1$$, with point 2 at $$1 + 0.05 \cdot 8 = 1.4$$, and with point 3 at $$1 + 0.05 \cdot 12 = 1.6$$. The average of the three is $$(1.1 + 1.4 + 1.6)/3 = 1.367$$, exactly the full-batch step: the estimate is unbiased.

**Noise:** the variance is the average squared distance of the three gradients from their mean, $$\big((-2 + 7.33)^2 + (-8 + 7.33)^2 + (-12 + 7.33)^2\big)/3 \approx 16.9$$ (standard deviation about 4.1, more than half the size of the gradient itself). Averaging $$b$$ independently drawn examples divides this variance by $$b$$.

The best weight, where the full gradient is zero, is $$w^\star = \sum x_i y_i / \sum x_i^2 = (2 + 8 + 15)/(1 + 4 + 9) = 25/14 \approx 1.786$$. From $$w = 1$$, all three possible steps move toward it. But look at $$w^\star$$ itself. There the gradients of the three examples are $$-0.43$$, $$-1.71$$ and $$+2.14$$. Their average is zero, so gradient descent would stop. SGD uses only one of them, and none of them is zero, so it moves away from the best weight again.

## Why SGD never quite settles

The jumping in Figure 1 has the same cause. Near the minimum the full gradient is almost zero, but the noise is not, so every step still moves the point a little in a random direction. With a constant $$\eta$$, SGD ends up moving around in a region near the minimum, often called the **noise ball**.

How big is this region? Two effects balance. The noise moves the point away from the minimum, and the slope of the valley brings it back.

- A larger $$\eta$$ makes every random move larger, so the ball grows.
- A larger batch has less noise, so the ball shrinks.
- In a more sharply curved valley the slope grows faster away from the minimum and brings the point back more strongly, so the ball shrinks.

For a single parameter this can be calculated. Let $$a$$ be the curvature of the valley (the second derivative of the loss), and let $$s^2$$ be the variance of the gradient of one example, so that a batch has variance $$s^2/b$$. Then, after many steps, the position varies around the minimum with a variance of about $$\eta s^2 / (2ab)$$.

<details class="nb-more" markdown="1">
<summary markdown="span">How big is the ball? The 1-D calculation</summary>

Let $$L(w) = \tfrac{a}{2} w^2$$, with its minimum at 0 and curvature $$a$$. Its full gradient is $$aw$$. We describe the mini-batch gradient as the full gradient plus noise $$\xi$$ (xi), $$\hat g = a w + \xi$$, where the noise has mean 0 and variance $$s^2 / b$$ and is independent from step to step. One step is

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

The learning rate and the batch size appear only as the ratio $$\eta / b$$. So halving $$\eta$$ has the same effect as doubling $$b$$: both halve the variance.

Take the three-point example. The average loss is $$\tfrac13 \sum_i (w x_i - y_i)^2$$, and its second derivative is $$a = \tfrac23 (1 + 4 + 9) = 28/3$$. At $$w^\star$$ the three gradients $$-0.43$$, $$-1.71$$ and $$2.14$$ have mean 0 and average square $$s^2 = 2.57$$. With $$\eta = 0.05$$ and $$b = 1$$, the exact formula derived in the box gives a standard deviation of about $$0.09$$ around $$w^\star = 1.786$$. A simulation of SGD gives about $$0.10$$. It is a little larger because the noise grows when $$w$$ is away from $$w^\star$$, which the formula leaves out.

The loss measured on one mini-batch also goes up and down at random, even when training goes well. To see whether the model improves, look at the average over many steps, or at the loss on the whole validation set.

Figure 2 tests both formulas, $$\sigma^2/b$$ for the noise and $$\eta/b$$ for the noise ball, on a real model: softmax regression on 1797 images of handwritten digits.

<figure class="nb-fig">
<img src="/assets/img/notebook/stochastic-gradient-descent-digits.png" alt="Three panels for softmax regression on the scikit-learn digits. a: log-log plot of the mean squared error of the mini-batch gradient against batch size from 1 to 1797, measured at the optimum; points sampled with replacement lie on the line sigma squared over b, and points sampled without replacement follow a dashed curve that bends down to zero at the full dataset. b: training loss gap on a log scale over 30 epochs from zero weights at learning rate 0.2; batch size 1 (orange) drops fast and then fluctuates around 0.2, batch size 16 (green) drops and fluctuates around 0.01, and full-batch gradient descent (blue) declines slowly in a straight line to about 0.7. c: log-log plot of the stationary loss gap against eta over b for 16 runs with four learning rates and four batch sizes; the points from all batch sizes fall on one line, eta sigma squared over 4b, bending above it only at the largest eta over b." loading="lazy">
<figcaption>Figure 2. The two formulas measured on 1797 handwritten digits. (a) The squared error of the mini-batch gradient falls as 1/b, as predicted. (b) The loss gap is the loss minus its lowest possible value. For the same amount of computing, one example per step gets close fastest but then stays at a gap of about 0.2; batch size 16 comes down to about 0.01; with the full batch there are only 30 steps, and the gap is still about 0.7. (c) The gap at which training stays depends only on η/b, as long as the steps are small. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: scikit-learn digits (UCI Optical Recognition of Handwritten Digits, Alpaydin and Kaynak 1998, CC BY 4.0). Figure drawn for this notebook (measured on a server CPU).</span></figcaption>
</figure>

## Learning-rate schedules

This suggests changing $$\eta$$ during training: large at first, to cover the distance quickly, and small at the end, to shrink the noise ball. A plan that gives the learning rate for every step is called a **schedule**. The mathematical theory of SGD for convex losses lets $$\eta$$ fall in proportion to $$1/t$$ or $$1/\sqrt{t}$$, where $$t$$ is the step number. For neural networks a common choice is **linear warmup followed by cosine decay**. The learning rate first rises in a straight line from 0 to its largest value $$\eta_{\max}$$ (the **peak**) during $$W$$ steps, the **warmup**. Then it falls along a cosine curve to a smallest value $$\eta_{\min}$$ (the **floor**) at the last step $$T$$:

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

For step 525, for instance, the fraction inside the cosine is $$475/950 = \tfrac12$$ and $$\cos(\pi/2) = 0$$, so the share is $$0.1 + \tfrac12 \times 0.9 = 0.55$$. The curve falls slowly just after the peak, fastest in the middle, and slowly again near the floor. The language model Llama 2, for example, was trained with 2000 warmup steps and a cosine decay to 10% of the peak.

**Why warm up?** The starting weights of a network are random. The gradients can then be large and the curvature can be high. In [[Gradient Descent]] we saw that steps are only stable when $$\eta$$ is below about $$2/\lambda_{\max}$$, where $$\lambda_{\max}$$ is the largest curvature. So a learning rate that works well later can be too large for the first steps, and the loss suddenly rises or becomes NaN (numbers too large for the computer). Starting small gives the weights time to move to a place where the larger rate is stable. The next note adds a second reason for the method called [[Momentum and Adam|Adam]]: it sets step sizes from averages over past gradients, and after only a few steps these averages are not yet reliable.

**Why decay at the end?** A smaller $$\eta$$ shrinks the noise ball, so the loss usually falls visibly when the learning rate goes down. The schedule called **warmup-stable-decay** (WSD) is built on this. After the warmup, $$\eta$$ stays constant for most of the training, and it goes down only in a short last phase. With the cosine the total number of steps $$T$$ must be fixed before training starts. With WSD it need not be: save the model at any time during the constant phase and run the decay from there. So one long run can give finished models of several training lengths.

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

The noise ball depends on $$\eta / b$$. So if you change the batch size, the best learning rate usually changes too, and it should be adjusted.

**The rule for SGD.** A common rule of thumb is the **linear scaling rule**: when the batch becomes $$k$$ times larger, multiply $$\eta$$ by $$k$$ too, usually together with a warmup. This keeps $$\eta/b$$ the same. Going from batch size 256 to 1024 is $$k = 4$$, so $$\eta = 0.1$$ becomes $$0.4$$. Another way to see it: with the large batch you make one step where you made 4 steps before, so this step should be 4 times as long. The two ways end at nearly the same place if the gradient changes little during the 4 small steps.

**Where the rule stops working.** Above the critical batch size, the extra examples hardly improve the steps. And $$k\eta$$ must stay below the stability limit $$2/\lambda_{\max}$$ from [[Gradient Descent]].

**The rule for Adam.** For [[Momentum and Adam|Adam]], the method of the next note, $$\eta$$ is usually multiplied only by $$\sqrt{k}$$, which is 2 in the example. [[Hyperparameter Tuning#Batch size and learning rate move together|Hyperparameter Tuning]] explains why.

Why use large batches at all? Because many processors can then work at the same time. In [[Data Parallelism]], one large mini-batch is divided among several graphics processors (GPUs). Each computes the gradient for its part, and the average of these is the estimate $$\hat g$$ above. Gradients estimated from random samples also appear in reinforcement learning, where a program learns from its own trials ([[Q-Learning]], [[Policy Gradients]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">At the current parameter, four training examples have gradients $$-4, 0, 2, 6$$. What is the full gradient, the variance of a one-example estimate, and the standard deviation of a mini-batch estimate with $$b = 4$$ drawn with replacement?</summary>

The full gradient is the mean, $$(-4 + 0 + 2 + 6)/4 = 1$$. The distances from this mean are $$-5, -1, 1, 5$$, so the variance of one example is $$\sigma^2 = (25 + 1 + 1 + 25)/4 = 13$$. For a mini-batch of 4 independent draws it is $$13/4 = 3.25$$. The standard deviation is $$\sqrt{3.25} \approx 1.8$$, still larger than the gradient itself, which is 1. (Four draws with replacement need not contain all four examples; that is why the noise is not zero.)

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The training file is sorted by class (all cats, then all dogs), and mini-batches are taken in file order without shuffling. What goes wrong?</summary>

The mini-batches are no longer random samples, so their gradients are wrong even on average. For the first half of the epoch the model sees only cats and learns to answer "cat" for every image. In the second half it sees only dogs and learns to answer "dog". In the next epoch this repeats. Shuffle the data before every epoch.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You move a working SGD setup from batch size 256 to 2048 to use more GPUs, keeping the same learning rate. What should you expect, and what is the usual adjustment?</summary>

The batch is $$2048/256 = 8$$ times larger, so each epoch has 8 times fewer steps. With the same $$\eta$$ each step moves about as far as before, so the model makes less progress per epoch. The linear scaling rule multiplies $$\eta$$ by 8, usually with a warmup. This works as long as the batch is below the critical batch size and $$8\eta$$ is below the stability limit.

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
