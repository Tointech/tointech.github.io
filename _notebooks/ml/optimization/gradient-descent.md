---
title: Gradient Descent
updated: 2027-01-02
order: 2
tags: [optimization]
aliases: [GD]
---

> **Why it matters.** Training a model means finding parameters that make a loss small. For linear regression a formula gives the answer, but for most models, logistic regression and neural networks among them, there is none. Gradient descent needs only the gradient of the loss: start somewhere, compute which way is downhill, take a small step, and repeat. The neural networks in the later chapters are all trained by some version of it.

**Builds on:** [[Derivatives]] · [[Gradients]] · [[Loss Functions]] · [[Linear Regression]]<br>**Leads to:** [[Stochastic Gradient Descent]] · [[Momentum and Adam]] · [[Convexity]] · [[Backpropagation]]
{: .nb-path}

## Walking downhill

You are standing on a foggy hillside and want to reach the valley floor. You cannot see the valley, but you can feel the slope under your feet. The sensible plan: face the steepest downhill direction, take a step, feel the slope again, repeat.

The loss $$L(\theta)$$ is the height of the hill, and the parameters $$\theta$$ are your position. The [[Gradient]] $$\nabla_\theta L$$ is the vector of the slopes along each parameter, and it points in the direction of steepest ascent. So you step the opposite way, along $$-\nabla_\theta L$$. What you must choose is the **step size**. With tiny steps you need very many of them. With a huge step you jump across the valley and land higher up on the other side.

The valley below has one parameter $$w$$, and its lowest point is at $$w = 3$$. A step size of 0.1 is slow, and 0.5 lands exactly on the lowest point. What will 0.9 do: climb out of the valley, or still get there?

<figure class="nb-fig">
<div class="nb-widget" data-widget="valley" data-config='{"lr":0.1}'></div>
<figcaption>A ball in the valley L(w) = (w − 3)², starting at w = 0. Each step is the step size times the slope under the ball. Pick a step size, then press ▶.</figcaption>
</figure>

What to notice:

- The steps get shorter by themselves near the bottom, because the slope gets flatter.
- At 0.9 the ball jumps over the lowest point every time and still gets closer to it. After each step it is exactly as high as with 0.1: both step sizes shorten the distance to $$w = 3$$ to 80% of what it was, one on the same side and the other on the opposite side.
- At 1.1 every jump lands higher than the last one. For every step size above 1, the ball moves away from the bottom of this valley. Where this limit comes from is worked out below.

As a formula, one step is

$$
\theta_{t+1} = \theta_t - \eta \, \nabla_\theta L(\theta_t)
$$

- $$\theta_t$$: all parameters after $$t$$ steps (a vector, possibly with billions of entries).
- $$\nabla_\theta L(\theta_t)$$: the gradient, one partial derivative per parameter.
- $$\eta > 0$$ (eta): the step size, called the **learning rate** in machine learning. We choose it before training (a **hyperparameter**).

The algorithm in full:

1. Choose starting values $$\theta_0$$: random ones for neural networks; for linear models zeros are fine.
2. For $$t = 0, 1, 2, \dots$$: compute $$g_t = \nabla_\theta L(\theta_t)$$ and set $$\theta_{t+1} = \theta_t - \eta g_t$$.
3. Stop when the gradient is close to zero, when the loss on validation data (examples not used for the steps) no longer falls, or when the time you can spend is used up.

## Why a small step always helps

Look closely enough at any smooth hill and it looks like a straight slope. On a straight slope, a step downhill always takes you lower. So if the step is small enough for the hill to look nearly straight, the loss goes down.

Try it on the valley above, $$L(w) = (w - 3)^2$$, at $$w = 0$$. The loss is 9 and the slope is −6. With $$\eta = 0.01$$ the step leads to $$w = 0.06$$. A straight slope would predict the loss $$9 - 6 \times 0.06 = 8.64$$. The true value is $$(0.06 - 3)^2 = 8.6436$$, almost the same.

In general, write $$g = \nabla_\theta L(\theta)$$ for the gradient. A first-order [[Taylor Expansion]] replaces the loss near $$\theta$$ by a straight slope. For the step $$-\eta g$$ it gives

$$
L(\theta - \eta g) \approx L(\theta) - \eta \, g^\top g = L(\theta) - \eta \lVert g \rVert^2 .
$$

The squared length $$\lVert g \rVert^2$$ is positive unless the gradient is zero. So the loss becomes smaller, as long as $$\eta$$ is small enough for the approximation to be good.

Why step along $$-g$$ and not in some other downhill direction? A step $$u$$ of length 1 changes the straight-slope loss by the dot product $$g^\top u$$. Among all vectors of length 1, this dot product is smallest when $$u$$ points exactly opposite to $$g$$ (the Cauchy–Schwarz inequality, [[Dot Product and Norms]]). So for a given short length, a step along $$-g$$ lowers the loss the most.

## How big can the step be?

The limit depends on the **curvature** of the loss, its second derivative, which says how quickly the slope changes. Take the simplest valley, $$L(w) = \tfrac{a}{2} w^2$$ with $$a > 0$$. Its lowest point is $$w = 0$$, its slope at $$w$$ is $$aw$$, and its curvature is $$a$$ everywhere. One step changes $$w$$ to $$w - \eta a w = (1 - \eta a)\, w$$. So the distance to the lowest point is multiplied by the factor $$1 - \eta a$$ at every step, and there are four cases:

- $$0 < \eta < 1/a$$: the factor is between 0 and 1, and $$w$$ approaches 0 from one side.
- $$\eta = 1/a$$: the factor is 0, and one step lands exactly on the minimum.
- $$1/a < \eta < 2/a$$: the factor is between −1 and 0. Each step jumps to the other side, but ends closer to 0.
- $$\eta > 2/a$$: the factor is below −1. Each step jumps to the other side and ends further away. Gradient descent (GD) **diverges**.

### Three step sizes on (w − 3)²

Return to the valley of the ball, $$L(w) = (w - 3)^2$$, starting from $$w_0 = 0$$. The derivative is $$L'(w) = 2(w - 3)$$, so one step subtracts $$2\eta (w - 3)$$ from $$w$$. The second derivative is 2, so $$a = 2$$, and the limit is $$2/a = 1$$, as the ball showed.

**η = 0.1** (the distance to 3 is multiplied by $$1 - 2\eta = 0.8$$ each step):

| step $$t$$ | $$w_t$$ | gradient $$2(w_t - 3)$$ | loss $$L(w_t)$$ |
|---|---|---|---|
| 0 | 0 | −6 | 9 |
| 1 | 0 − 0.1·(−6) = 0.6 | −4.8 | 5.76 |
| 2 | 0.6 + 0.48 = 1.08 | −3.84 | 3.6864 |
| 3 | 1.464 | −3.072 | 2.3593 |
| 4 | 1.7712 | −2.4576 | 1.5099 |

Each new $$w$$ is the old $$w$$ minus 0.1 times the old gradient. Each step removes 20% of the remaining distance: $$3 - w_t = 3 \cdot 0.8^t$$. The loss is the square of this distance, so it is multiplied by $$0.8^2 = 0.64$$ per step.

**η = 0.5** gives factor $$1 - 2 \cdot 0.5 = 0$$: one step from 0 lands on $$w_1 = 0 + 0.5 \cdot 6 = 3$$ exactly.

**η = 1.1** gives factor $$1 - 2.2 = -1.2$$: $$w$$ goes $$0 \to 6.6 \to -1.32 \to 8.184 \to -3.22$$, and the loss goes $$9 \to 12.96 \to 18.66 \to 26.87 \to 38.70$$. It is multiplied by $$1.2^2 = 1.44$$ at every step.

## Narrow valleys

Real models have many parameters, and the loss is steeper in some directions than in others. One learning rate has to serve all of them. Take the bowl of Figure 1, $$L = \tfrac12(x^2 + 10y^2)$$, with its lowest point at $$(0, 0)$$. Here $$x$$ and $$y$$ are the two parameters. The second derivative, the curvature, is 1 along $$x$$ and 10 along $$y$$. The gradient is $$(x, 10y)$$, so a step changes each parameter without using the other one, and the rule above holds for each: a step multiplies $$x$$ by $$1 - \eta$$ and $$y$$ by $$1 - 10\eta$$.

| $$\eta$$ | Factor for $$x$$ | Factor for $$y$$ | What happens |
|---|---|---|---|
| 0.03 | 0.97 | 0.7 | $$y$$ shrinks quickly, $$x$$ very slowly |
| 0.19 | 0.81 | −0.9 | both shrink, and $$y$$ flips sign at every step |
| 0.21 | 0.79 | −1.1 | $$y$$ grows at every step: GD diverges |

The steep direction $$y$$ limits how large $$\eta$$ can be: it must stay below $$2/10 = 0.2$$. The flat direction $$x$$ alone would allow values up to 2, but it has to use the same small $$\eta$$, so it needs many steps.

**The general case.** The same happens for other losses. The [[Hessian]] is the matrix of all second derivatives, and its eigenvalues are the curvatures in its eigenvector directions. Near a minimum $$\theta^\ast$$ where all these curvatures are positive, a smooth loss looks like a bowl (second-order [[Taylor Expansion]]). So it is enough to study a bowl. (In a direction with curvature 0 this picture fails, and GD can be much slower there.) Take

$$
L(\theta) = \tfrac12 (\theta - \theta^\ast)^\top A\, (\theta - \theta^\ast),
$$

where $$A$$ is the Hessian, a symmetric matrix with positive [[Eigenvalues]] $$\lambda_1 \ge \dots \ge \lambda_d > 0$$, one for each of the $$d$$ parameters. In Figure 1, $$A$$ has 1 and 10 on its diagonal and $$\theta^\ast = (0, 0)$$. The gradient is $$A(\theta - \theta^\ast)$$.

The axes of such a bowl are the eigenvectors of $$A$$, and they need not be the axes of the parameters. Along each of them gradient descent behaves exactly like the valley with one parameter above. In the direction of eigenvector $$i$$, every step multiplies the remaining distance by $$1 - \eta\lambda_i$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Why the directions do not disturb each other</summary>

Track the error $$e_t = \theta_t - \theta^\ast$$ through one step:

$$
e_{t+1} = e_t - \eta A e_t = (I - \eta A)\, e_t.
$$

Now change coordinates to the eigenvectors of $$A$$. Write $$A = Q \Lambda Q^\top$$ with $$Q$$ orthogonal and $$\Lambda$$ diagonal, and let $$c_t = Q^\top e_t$$ be the error measured along each eigenvector. Multiplying the step by $$Q^\top$$ and using $$Q^\top Q = I$$:

$$
c_{t+1} = Q^\top (I - \eta Q \Lambda Q^\top)\, Q\, c_t = (I - \eta \Lambda)\, c_t .
$$

$$I - \eta\Lambda$$ is diagonal, so the coordinates do not interact: along eigenvector $$i$$ the error is multiplied by $$1 - \eta\lambda_i$$ every step, exactly the 1-D story above with $$a = \lambda_i$$. After $$t$$ steps, $$c_{t,i} = (1 - \eta\lambda_i)^t\, c_{0,i}$$.

</details>

**Stability.** For the distance to shrink in every direction, every factor must lie between −1 and 1, that is $$\lvert 1 - \eta\lambda_i \rvert < 1$$. This means $$\eta < 2/\lambda_i$$ for every $$i$$. The smallest of these limits belongs to the largest eigenvalue, the steepest direction:

$$
0 < \eta < \frac{2}{\lambda_{\max}}.
$$

**Speed.** After many steps, what remains is mostly the error in the slowest direction. That is the direction whose factor is largest in size, $$\rho(\eta) = \max_i \lvert 1 - \eta\lambda_i \rvert$$ (rho). A smaller $$\rho$$ means faster progress. The largest factor always belongs to the flattest or to the steepest direction, because the others lie in between:

- The flattest direction has the factor $$1 - \eta\lambda_{\min}$$. If $$\eta$$ is small, it is close to 1, which is slow.
- The steepest direction has the factor $$1 - \eta\lambda_{\max}$$. If $$\eta$$ is above $$1/\lambda_{\max}$$, this is negative, the steps jump to the other side, and its size is $$\eta\lambda_{\max} - 1$$. It grows with $$\eta$$.

Raising $$\eta$$ makes the first factor smaller and the second one larger. The larger of the two is smallest when they are equal:

$$
1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1 \quad\Longrightarrow\quad \eta^\ast = \frac{2}{\lambda_{\min} + \lambda_{\max}}, \qquad \rho^\ast = \frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}} = \frac{\kappa - 1}{\kappa + 1},
$$

where $$\kappa = \lambda_{\max} / \lambda_{\min}$$ (kappa) is the **condition number**, the ratio of the largest to the smallest curvature. In Figure 1 the eigenvalues are 1 and 10. So the best learning rate is $$\eta^\ast = 2/11 = 0.18$$, and each step multiplies the error by $$\rho^\ast = 9/11 = 0.82$$.

How many steps make the error 1000 times smaller? We need $$(\rho^\ast)^t = 1/1000$$, so $$t = \ln 1000 / (-\ln \rho^\ast)$$. This is about 34 steps for $$\kappa = 10$$, about 345 for $$\kappa = 100$$, and about 3,450 for $$\kappa = 1000$$. The number of steps grows in proportion to $$\kappa$$.

So long, narrow valleys are slow because one learning rate must serve every direction. Feature scaling, described next, makes $$\kappa$$ smaller. [[Momentum and Adam]] covers two other remedies: **momentum**, which continues part of the previous step, and a separate step size for each parameter.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.19,"momentum":0,"steps":40,"play":true,"start":[-4,2.5]}'></div>
<figcaption>Figure 1. The bowl L = ½(x² + 10y²), with curvatures 1 and 10. Press ▶: at η = 0.19, x shrinks by 0.81 per step, but y changes sign at each step (factor −0.9), so the path zig-zags across the valley. Then try η = 0.03 (no zig-zag, but x shrinks only by 0.97 per step) and η just above 0.2 (the point moves further and further away). The second slider, momentum, sets how much of the previous step is added to the next one. At a small η, a momentum of 0.9 covers the flat direction much faster. Click the plot to start somewhere else.</figcaption>
</figure>

A narrow valley often comes only from the units of the features. In a linear model the curvature along a weight is the average of the squared feature values, up to a constant factor. Measure the same length in millimetres instead of metres, and its values become 1000 times larger and the curvature a million times larger. So first **standardize** each feature: subtract its mean and divide by its standard deviation. Then all features have the same spread, and $$\kappa$$ is usually much smaller.

Figure 2 measures this on real data: predict the body mass of penguins from the length of the flipper and the depth of the bill with [[Linear Regression]]. The mean squared error of a linear model is exactly a quadratic bowl, so the analysis above holds without approximation.

<figure class="nb-fig">
<img src="/assets/img/notebook/gradient-descent-penguins.png" alt="Three panels for least-squares regression of penguin body mass on flipper length and bill depth. a: loss contours over the two weights in original units form long, thin vertical ellipses; the gradient-descent path from the origin makes one long jump to the valley floor and then crawls a short way up the valley, ending well below the minimum (black cross) after 40 steps. b: after standardizing the features the contours are mildly tilted ellipses; the path reaches the minimum in about ten visible steps. c: loss gap relative to the start on a log scale against step, up to 300 steps; the standardized run (blue) falls below 10 to the minus 12 within about 45 steps, while the original-units run (red) drops once and then declines along a straight line only to about 10 to the minus 6 at step 300; dashed lines show the predicted rates, parallel to the measured ones." loading="lazy">
<figcaption>Figure 2. Predicting the body mass of 342 penguins from two measurements. The axes of (a) and (b) are the two weights, and the curves join points with equal loss. (a) In millimetres the valley is long and thin: after 40 steps one weight has covered less than a third of the way to its best value. (b) With standardized inputs the path makes one turn and reaches the minimum in about ten visible steps. (c) The loss gap is the loss minus its lowest possible value. Standardized, it becomes a million times smaller in 21 steps; in the original units this takes about 300. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Smoothness and the descent lemma

In a bowl the curvature is the same everywhere, and it tells us how large $$\eta$$ can be. In most losses the curvature changes from place to place. We can still give a guarantee if the curvature never exceeds some number $$\beta$$ (beta), in any direction and at any point. (Many books call this number $$L$$, which here is the loss.)

Such a loss is called **$$\beta$$-smooth**. The precise condition is about two points $$a$$ and $$b$$: the gradients there differ by at most $$\beta$$ times the distance between the points, $$\lVert \nabla L(a) - \nabla L(b) \rVert \le \beta \lVert a - b \rVert$$. For example, $$(w - 3)^2$$ has the gradient $$2(w - 3)$$. Moving $$w$$ by 1 changes it by 2, so $$\beta = 2$$.

Then the loss can never rise faster than a bowl with curvature $$\beta$$. Start at any point $$\theta$$, with gradient $$g = \nabla L(\theta)$$. At every other point $$\theta'$$, the loss is at most the straight slope plus a term for the largest allowed curvature:

$$
L(\theta') \le L(\theta) + g^\top (\theta' - \theta) + \frac{\beta}{2}\lVert \theta' - \theta \rVert^2 .
$$

From this one can prove: for any learning rate $$\eta < 2/\beta$$, every step lowers the loss, unless the gradient is already zero. With $$\eta = 1/\beta$$ the drop that can be guaranteed is largest: at least $$\lVert g \rVert^2 / (2\beta)$$. In the valley $$(w - 3)^2$$ with $$\beta = 2$$, this is $$\eta = 0.5$$, the step that landed on the lowest point. At $$w = 0$$ the guaranteed drop is $$(-6)^2 / 4 = 9$$, the whole height.

<details class="nb-more" markdown="1">
<summary markdown="span">The proof, and how fast the gradient shrinks</summary>

Plug in the GD step $$\theta' = \theta - \eta g$$:

$$
L(\theta - \eta g) \le L(\theta) - \eta \lVert g \rVert^2 + \frac{\beta \eta^2}{2}\lVert g \rVert^2 = L(\theta) - \eta\Big(1 - \frac{\beta\eta}{2}\Big)\lVert g \rVert^2 .
$$

This **descent lemma** makes the Taylor argument precise. For $$\eta < 2/\beta$$ the bracket is positive and every step lowers the loss; $$\eta = 1/\beta$$ gives the largest guaranteed drop, $$\lVert g \rVert^2 / (2\beta)$$. Adding up the drops over $$T$$ steps (they cannot exceed the total height $$L(\theta_0) - L_{\min}$$) gives

$$
\min_{t < T} \lVert g_t \rVert^2 \le \frac{2\beta\,\big(L(\theta_0) - L_{\min}\big)}{T}.
$$

</details>

Each step lowers the loss by an amount that depends on the length of the gradient. A loss that is never negative cannot fall forever, so after many steps the gradient must become close to zero. This holds for non-convex losses too, such as those of neural networks. But a gradient near zero does not mean that the lowest point is near. For a convex loss it does ([[Convexity]]). For other losses GD may also be in a higher valley, near a **saddle point** (flat, but with a way down in some direction) or on a flat plain. In networks with many parameters, saddle points and flat regions, where progress is slow, seem to be a bigger problem than high valleys.

## Setting the learning rate

In practice, try values that differ by a factor of 10: 0.1, 0.01, 0.001 and so on. If the loss grows quickly, or the program reports NaN ("not a number", the result of numbers too large for the computer), $$\eta$$ is usually too large. If the loss hardly changes, $$\eta$$ is probably too small.

Why not compute the limit $$2/\lambda_{\max}$$ instead? For a bowl we could. But in a neural network the curvature changes while we train, and it even reacts to $$\eta$$. Experiments with GD that uses all training examples at every step showed this. The largest curvature $$\lambda_{\max}$$, called the **sharpness**, rises during training until it stays near $$2/\eta$$, just at the limit. This is called the **edge of stability**. The loss then still falls over many steps, but it goes up in some of them. So in practice people try a few learning rates. They also change the learning rate during training by a fixed plan, a **schedule** ([[Stochastic Gradient Descent]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Run two steps of gradient descent on $$L(w) = 2(w - 1)^2$$ from $$w_0 = 3$$ with $$\eta = 0.1$$. Above which learning rate would it diverge?</summary>

The gradient is $$4(w - 1)$$. At $$w_0 = 3$$ it is 8, so $$w_1 = 3 - 0.1 \times 8 = 2.2$$. There it is $$4 \times 1.2 = 4.8$$, so $$w_2 = 2.2 - 0.1 \times 4.8 = 1.72$$. The distance to the minimum at $$w = 1$$ goes from 2 to 1.2 to 0.72: each step multiplies it by $$1 - 4\eta = 0.6$$. The curvature (second derivative) is 4, so gradient descent diverges for $$\eta > 2/4 = 0.5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A quadratic loss has Hessian eigenvalues 0.5 and 50. What is the largest stable learning rate, the best fixed learning rate, and the error factor per step at that best rate?</summary>

The steepest direction limits the learning rate: $$\eta < 2/50 = 0.04$$. The best rate is 2 divided by the sum of the smallest and the largest eigenvalue, $$\eta^\ast = 2/(0.5 + 50) \approx 0.0396$$. The condition number is $$\kappa = 50/0.5 = 100$$, so each step multiplies the error by $$\rho^\ast = (\kappa - 1)/(\kappa + 1) = 99/101 \approx 0.98$$. This takes about 345 steps to shrink the error 1000-fold (see [Narrow valleys](#narrow-valleys)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">One feature is a length in millimetres (values in the thousands) and another a ratio between 0 and 1. Why does gradient descent on a linear model train slowly, and what is the fix?</summary>

A small change in the weight of the millimetre feature is multiplied by values in the thousands, so it changes the predictions, and with them the loss, very much. The same change in the other weight has almost no effect. So the loss is very steep in one direction and very flat in the other, and the condition number is huge. The learning rate must be small enough for the steep direction, and then the other weight needs a very large number of steps. The fix is to standardize the features first. In Figure 2 this lowers $$\kappa$$ from 78 to 3.8.

</details>

## Learn more

- [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf): the linear regression chapter introduces batch gradient descent (the LMS rule) and stochastic gradient descent side by side.
- [Mathematics for Machine Learning](https://mml-book.github.io/): ch. 7 (Continuous Optimization), section 7.1 on gradient descent and step sizes.
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 4 (Numerical Computation) explains gradient-based optimization, the Hessian and the condition number.
- [Distill, Why Momentum Really Works](https://distill.pub/2017/momentum/): a whole interactive article on bowls like the one in Figure 1.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): the "Gradient descent, how neural networks learn" chapter for the visual picture.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Gradient descent on a real quadratic: predict body mass (kg) of 342 penguins from flipper length and bill depth by least squares, features centred, starting from w = 0, with η = 1/λmax. (a) In millimetres, flipper length varies about 14 mm and bill depth about 2 mm, so the Hessian's eigenvalues are 198 and 2.5 and κ = 78. The first step wipes out the error along the steep direction; then each step shrinks the rest by only 1 − 1/κ = 0.987, and after 40 steps the bill-depth weight has covered less than a third of the way to its optimum.

(b) Standardized, κ = 3.8 (what remains comes only from the −0.58 correlation between the two features), and the path reaches the minimum quickly.

(c) The loss gap: standardized, it falls by a factor of a million in 21 steps; in original units it takes 300 steps to get to 1.6 × 10⁻⁶. Measured slopes match the predicted rate (1 − 1/κ)²ᵗ (dashed), a straight line on this log scale.

</div>
