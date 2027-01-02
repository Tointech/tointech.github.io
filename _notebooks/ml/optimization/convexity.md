---
title: Convexity
updated: 2027-01-02
order: 1
tags: [optimization]
aliases: [Convex]
---

> **Why it matters.** Training a model means finding the parameters with the lowest loss. A **convex** loss has the shape of a single valley, so a method that walks downhill with suitable steps, such as [[Gradient Descent]], approaches the lowest value, and we can say in advance how many steps are enough. Linear regression, logistic regression and SVMs have convex losses; neural networks do not. This note shows how to recognize a convex loss, what it guarantees, and what is known about training without that guarantee.

**Builds on:** [[Gradient Descent]] · [[Hessian]] · [[Eigenvalues]] · [[Linear Regression]] · [[Logistic Regression]]<br>**Leads to:** [[Neural Networks]] · [[Backpropagation]]
{: .nb-path}

## One valley or many?

[[Gradient Descent]], the subject of the next note, looks for the lowest point of a loss by taking small steps downhill. It only uses the slope at the point where it is. On the right-hand curve of Figure 1 it can walk into the shallow valley on the right and stop there. The slope at the bottom is 0, and nothing at that point tells it that a deeper valley exists further left. The bottom of the shallow valley is a **local minimum**: lower than all points near it. The lowest point of the whole curve is the **global minimum**. On the left-hand curve there is only one valley, and wherever you start, downhill leads to its bottom.

What is the difference between the two curves? Pick any two points on the graph and join them by a straight segment, a **chord**. On the left the chord never goes below the graph, whichever two points you pick. On the right the chord between the two minima passes below the hump between them. Functions of the first kind are called **convex**. The rest of this note shows why this one condition rules out false valleys.

<figure class="nb-fig">
<svg viewBox="0 0 600 260" width="600" role="img" aria-label="Left: a convex function with a chord lying above the graph. Right: a non-convex function with two local minima and a chord that dips below the graph">
<line class="ax" x1="20" y1="215" x2="280" y2="215"/>
<path class="c1 thick" d="M20.0,98.0 L23.8,104.5 L27.5,110.7 L31.3,116.7 L35.1,122.5 L38.8,128.1 L42.6,133.4 L46.4,138.5 L50.1,143.5 L53.9,148.1 L57.7,152.6 L61.4,156.9 L65.2,160.9 L69.0,164.7 L72.8,168.3 L76.5,171.7 L80.3,174.8 L84.1,177.7 L87.8,180.4 L91.6,182.9 L95.4,185.2 L99.1,187.3 L102.9,189.1 L106.7,190.7 L110.4,192.1 L114.2,193.2 L118.0,194.2 L121.7,194.9 L125.5,195.4 L129.3,195.7 L133.0,195.8 L136.8,195.6 L140.6,195.2 L144.3,194.6 L148.1,193.8 L151.9,192.8 L155.7,191.5 L159.4,190.1 L163.2,188.4 L167.0,186.4 L170.7,184.3 L174.5,181.9 L178.3,179.4 L182.0,176.6 L185.8,173.5 L189.6,170.3 L193.3,166.9 L197.1,163.2 L200.9,159.3 L204.6,155.2 L208.4,150.8 L212.2,146.3 L215.9,141.5 L219.7,136.5 L223.5,131.2 L227.2,125.8 L231.0,120.1 L234.8,114.3 L238.6,108.2 L242.3,101.8 L246.1,95.3 L249.9,88.5 L253.6,81.6 L257.4,74.3 L261.2,66.9 L264.9,59.3 L268.7,51.4 L272.5,43.3 L276.2,35.0 L280.0,26.5"/>
<line class="c2 thick" x1="43.6" y1="134.8" x2="244.5" y2="98.0"/>
<circle class="f2" cx="43.6" cy="134.8" r="4"/>
<circle class="f2" cx="244.5" cy="98.0" r="4"/>
<text class="tb tc" x="150" y="248">convex: every chord lies above</text>
<text class="t" x="112.3" y="110.2">chord</text>
<line class="ax" x1="320" y1="215" x2="580" y2="215"/>
<path class="c1 thick" d="M320.0,114.4 L323.8,133.6 L327.5,150.3 L331.3,164.5 L335.1,176.5 L338.8,186.4 L342.6,194.5 L346.4,200.8 L350.1,205.5 L353.9,208.7 L357.7,210.7 L361.4,211.5 L365.2,211.2 L369.0,210.0 L372.8,208.0 L376.5,205.3 L380.3,202.1 L384.1,198.3 L387.8,194.2 L391.6,189.8 L395.4,185.2 L399.1,180.4 L402.9,175.7 L406.7,170.9 L410.4,166.2 L414.2,161.6 L418.0,157.3 L421.7,153.2 L425.5,149.4 L429.3,145.9 L433.0,142.8 L436.8,140.0 L440.6,137.7 L444.3,135.8 L448.1,134.3 L451.9,133.3 L455.7,132.7 L459.4,132.5 L463.2,132.8 L467.0,133.5 L470.7,134.5 L474.5,135.9 L478.3,137.7 L482.0,139.7 L485.8,142.0 L489.6,144.4 L493.3,147.0 L497.1,149.7 L500.9,152.5 L504.6,155.1 L508.4,157.7 L512.2,160.0 L515.9,162.1 L519.7,163.7 L523.5,164.9 L527.2,165.5 L531.0,165.4 L534.8,164.6 L538.6,162.7 L542.3,159.9 L546.1,155.9 L549.9,150.5 L553.6,143.8 L557.4,135.4 L561.2,125.3 L564.9,113.3 L568.7,99.2 L572.5,82.9 L576.2,64.2 L580.0,42.9"/>
<line class="c2 thick" x1="362.2" y1="211.5" x2="528.8" y2="165.6"/>
<circle class="f2" cx="362.2" cy="211.5" r="4"/>
<circle class="f2" cx="528.8" cy="165.6" r="4"/>
<text class="tb tc" x="450" y="248">non-convex: a chord dips below</text>
<text class="ts tc" x="362.2" y="229.5">global min</text>
<text class="ts tc" x="528.8" y="183.6">local min</text>
</svg>
<figcaption>Figure 1. Left: a convex function and one of its chords. Right: a non-convex function with a global and a local minimum, and the chord joining them.</figcaption>
</figure>

## Convex sets and convex functions

First we need a way to write "a point between $$x$$ and $$y$$". It is $$\lambda x + (1 - \lambda) y$$ with a number $$\lambda$$ (lambda) from 0 to 1. For $$\lambda = 1$$ it is $$x$$, for $$\lambda = 0$$ it is $$y$$, and for $$\lambda = \tfrac12$$ it is the midpoint.

A set $$C$$ is **convex** if the segment between any two of its points stays inside it: for $$x, y \in C$$ and $$0 \le \lambda \le 1$$, the point $$\lambda x + (1 - \lambda) y$$ is in $$C$$. A full disc is convex. So is everything on one side of a line or plane, a **half-space** $$\{x : a^\top x \le b\}$$, and so is the set of all probability vectors (entries at least 0 that sum to 1). A ring is not convex, because the segment between two opposite points crosses the hole. If a point has to lie in several convex sets at once, the allowed points again form a convex set. So a set described by many linear inequalities, each of them a half-space, is convex. The sets of allowed points in [[Constrained Optimization and Lagrange Multipliers|constrained problems]] are often of this kind.

A function $$f$$ (defined on a convex set, so that it has a value everywhere between two points) is **convex** if no chord goes below the graph:

$$
f\big(\lambda x + (1 - \lambda) y\big) \le \lambda f(x) + (1 - \lambda) f(y) \qquad \text{for all } x, y \text{ and } 0 \le \lambda \le 1 .
$$

The left side is the function at a point between $$x$$ and $$y$$; the right side is the height of the chord at the same point. For $$f(x) = x^2$$, take the points 0 and 2 and $$\lambda = \tfrac12$$. The midpoint is 1, where the function is $$f(1) = 1$$. The chord joins the heights $$f(0) = 0$$ and $$f(2) = 4$$, so halfway it has height $$(0 + 4)/2 = 2$$, which is higher.

The function is **strictly convex** if the chord lies truly above the graph everywhere between its two ends ($$<$$ instead of $$\le$$ for $$x \neq y$$ and $$0 < \lambda < 1$$). The graph then has no straight pieces: $$x^2$$ is strictly convex, while $$\lvert x \rvert$$ is convex but not strictly. A function $$f$$ is **concave** if $$-f$$ is convex, like a hill instead of a valley. Finding the top of a concave function is the same problem as finding the bottom of a convex one.

The definition uses two points with weights $$\lambda$$ and $$1 - \lambda$$. The same holds for many points whose weights are probabilities, and is then called **Jensen's inequality**: $$f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$$ for convex $$f$$. In the example, let $$X$$ be 0 or 2 with probability $$\tfrac12$$ each. The square of the average is 1, and the average of the squares is 2. This inequality was used to prove that the KL divergence is never negative ([[Cross-Entropy and KL Divergence]]).

## Three equivalent tests

The first test is the definition itself. But checking every chord is a lot of work. For functions that have derivatives there are two other tests that give the same answer and are easier.

### The first-order condition

Draw a tangent line to a convex curve at any point. The curve never drops below it. For $$f(x) = x^2$$ at $$x = 1$$ the slope is 2, so the tangent line has height $$1 + 2(y - 1) = 2y - 1$$ at $$y$$. At $$y = 3$$ the line is at 5 and the curve at 9. At any $$y$$ the gap is $$y^2 - (2y - 1) = (y - 1)^2$$, a square, so it is never negative.

With several inputs, the gradient $$\nabla f(x)$$ takes the place of the slope, and a tangent plane takes the place of the line. A function that has a gradient everywhere is convex if and only if no tangent plane goes above the graph:

$$
f(y) \ge f(x) + \nabla f(x)^\top (y - x) \qquad \text{for all } x, y .
$$

**Why the definition implies it.** Rewrite the chord inequality with $$t = 1 - \lambda$$ as $$f(x + t(y - x)) \le f(x) + t\,\big(f(y) - f(x)\big)$$. Move $$f(x)$$ to the left and divide by $$t > 0$$:

$$
\frac{f\big(x + t(y - x)\big) - f(x)}{t} \le f(y) - f(x) .
$$

The left side is the average slope of $$f$$ over a small move from $$x$$ toward $$y$$. As $$t \to 0$$ it becomes the slope at $$x$$ in that direction, $$\nabla f(x)^\top (y - x)$$. Moving $$f(x)$$ back to the other side gives the tangent inequality.

This form is used in most proofs about convex functions. The tangent plane is the best linear approximation near $$x$$ ([[Taylor Series]]), and it is computed only from the value and the gradient at one point. For a general function it says nothing about far away places. For a convex function it gives a value that $$f$$ never falls below, anywhere (a **global lower bound**).

### The second-order condition

With one input, the second derivative $$f''(x)$$ says how the slope changes. If $$f''(x) \ge 0$$ everywhere, the slope never decreases from left to right, the curve only bends upward, and $$f$$ is convex. For $$x^2$$ it is 2 everywhere. With several inputs the second derivatives form a matrix, the [[Hessian]] $$\nabla^2 f(x)$$, and the curve must not bend downward in any direction $$\mathbf{h}$$. A function with second derivatives is convex if and only if its Hessian is **positive semidefinite** everywhere, which means

$$
\mathbf{h}^\top \nabla^2 f(x)\, \mathbf{h} \ge 0 \qquad \text{for all } x \text{ and all directions } \mathbf{h}.
$$

The number $$\mathbf{h}^\top \nabla^2 f\, \mathbf{h}$$ is the second derivative of $$f$$ along the line through $$x$$ in direction $$\mathbf{h}$$. So the condition says that $$f$$ is convex along every line, and every chord lies on some line. An equivalent condition is that all [[Eigenvalues|eigenvalues]] of $$\nabla^2 f(x)$$ are $$\ge 0$$.

Here is the test on two functions from earlier notes:

- **Softplus**, $$f(z) = \log(1 + e^z)$$. This is the loss of [[Logistic Regression]] for an example with label 0 and score $$z$$. Its derivative is the sigmoid, $$f'(z) = \sigma(z)$$, and the derivative of that is $$f''(z) = \sigma(z)(1 - \sigma(z))$$. Both factors lie between 0 and 1, so the product is positive, and softplus is convex.
- **Log-sum-exp**, $$f(z) = \log \sum_k e^{z_k}$$, the logarithm of the denominator in [[Softmax]]. Its Hessian is $$\operatorname{diag}(p) - p\,p^\top$$, where $$p = \operatorname{softmax}(z)$$ is the vector of probabilities and $$\operatorname{diag}(p)$$ is the matrix with $$p$$ on the diagonal and 0 elsewhere. For any $$\mathbf{h}$$,

$$
\mathbf{h}^\top \big(\operatorname{diag}(p) - p\,p^\top\big) \mathbf{h} = \sum_k p_k h_k^2 - \Big(\sum_k p_k h_k\Big)^2 .
$$

This is a variance. Draw an index $$K$$ at random, with $$K = k$$ having probability $$p_k$$, and look at the number $$h_K$$. The first sum is the average of its square, and the second part is the square of its average. A variance is $$\ge 0$$, so log-sum-exp is convex.

## Why every local minimum is global

Suppose $$x$$ is a local minimum of a convex $$f$$, and suppose that some point $$y$$ far away is lower, $$f(y) < f(x)$$. We show that this is impossible. Walk from $$x$$ toward $$y$$. The chord goes down all the way from $$f(x)$$ to $$f(y)$$, and the graph is not above the chord. So at every point $$\lambda x + (1 - \lambda) y$$ with $$0 \le \lambda < 1$$,

$$
f\big(\lambda x + (1 - \lambda) y\big) \le \lambda f(x) + (1 - \lambda) f(y) < f(x) .
$$

With $$\lambda$$ close to 1, for example 0.999, such a point is very close to $$x$$ and still lower than $$x$$. But a local minimum is lower than, or equal to, all points near it. So $$x$$ cannot be one, and no lower point $$y$$ can exist.

The tangent test gives another useful fact. If $$\nabla f(x) = 0$$, the tangent inequality becomes $$f(y) \ge f(x)$$ for every $$y$$. So for a convex function, **a point where the gradient is zero is a global minimum**. For other functions it may also be a local minimum, a maximum or neither.

Two more facts follow:

- If two points both have the lowest value, the chord between them is flat, and the graph can be neither above it nor below the lowest value. So every point between them has the lowest value too. The lowest points are therefore either a single point or one connected flat region, never two separate valleys. (A convex function may also have no lowest point: $$e^x$$ falls toward 0 forever and never reaches it.)
- A strictly convex function has at most one lowest point, because with two of them the function at the midpoint would have to lie below the lowest value.

## How fast gradient descent converges

For a convex loss, gradient descent with a small enough step approaches the lowest value. How fast depends on how different the **curvature** (the second derivative) is in different directions. Write $$\theta_t$$ for the parameters after $$t$$ steps. One step of gradient descent is $$\theta_{t+1} = \theta_t - \eta\,\nabla L(\theta_t)$$. It moves against the gradient, and the **learning rate** $$\eta$$ (eta) sets the size of the step.

**An example.** Take the bowl $$L(x, y) = \tfrac12(x^2 + 10y^2)$$. Its second derivative is 1 along $$x$$ and 10 along $$y$$, and its lowest point is $$(0, 0)$$. Its gradient is $$(x, 10y)$$. One step changes $$x$$ to $$x - \eta x$$ and $$y$$ to $$y - 10\eta y$$, so it multiplies $$x$$ by $$1 - \eta$$ and $$y$$ by $$1 - 10\eta$$.

1. The steep direction $$y$$ needs a small learning rate. If $$\eta$$ is above $$2/10$$, the factor $$1 - 10\eta$$ is below −1, and $$y$$ grows at every step. With $$\eta = 1/10$$ the factor is 0, and $$y$$ reaches 0 in one step.
2. The flat direction $$x$$ has to use the same $$\eta$$. With $$\eta = 1/10$$ its factor is 0.9, so after 10 steps $$x$$ is still at $$0.9^{10} = 0.35$$ of its starting value.

The larger the ratio between the two curvatures, here 10, the longer the flat direction takes.

**In general.** Assume that in every direction and at every point the curvature is at least $$\mu > 0$$ (mu) and at most $$\beta$$ (beta). In other words, all eigenvalues of the Hessian lie between these two numbers. The upper limit is called **$$\beta$$-smoothness**, and the lower one **$$\mu$$-strong convexity**. Their ratio $$\kappa = \beta/\mu$$ (kappa) is the **condition number**. In the example, $$\mu = 1$$, $$\beta = 10$$ and $$\kappa = 10$$.

Write $$L^\ast$$ for the lowest value of the loss. Two facts work together. Each step lowers the loss by an amount that grows with the squared length of the gradient. And strong convexity makes the gradient long whenever the loss is far above $$L^\ast$$. With learning rate $$\eta = 1/\beta$$ this gives

$$
L(\theta_{t+1}) - L^\ast \le \Big(1 - \frac{\mu}{\beta}\Big) \big(L(\theta_t) - L^\ast\big) = \Big(1 - \frac{1}{\kappa}\Big) \big(L(\theta_t) - L^\ast\big) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Where the factor comes from, in three steps</summary>

**Step 1: each step makes progress.** Because the curvature is at most $$\beta$$, the loss lies below a parabola-shaped bowl of curvature $$\beta$$ that touches it at $$\theta_t$$. The step with $$\eta = 1/\beta$$ goes to the lowest point of this bowl, which is $$\lVert \nabla L(\theta_t) \rVert^2 / (2\beta)$$ below the start. The loss is at least as low there. (The next note derives this, under the name descent lemma.)

$$
L(\theta_{t+1}) \le L(\theta_t) - \frac{1}{2\beta}\, \lVert \nabla L(\theta_t) \rVert^2 .
$$

**Step 2: a large gap forces a large gradient.** Because the curvature is at least $$\mu$$, the loss also lies above a bowl of curvature $$\mu$$ that touches it at a point $$\theta$$. With $$g = \nabla L(\theta)$$, this holds for every other point $$\theta'$$:

$$
L(\theta') \ge L(\theta) + g^\top (\theta' - \theta) + \frac{\mu}{2}\, \lVert \theta' - \theta \rVert^2 .
$$

The right side is smallest at $$\theta' = \theta - g/\mu$$, where it equals $$L(\theta) - \lVert g \rVert^2 / (2\mu)$$. The left side is at least the minimum $$L^\ast$$ for every $$\theta'$$, so

$$
L^\ast \ge L(\theta) - \frac{\lVert g \rVert^2}{2\mu} \quad \Rightarrow \quad \lVert g \rVert^2 \ge 2\mu\, \big(L(\theta) - L^\ast\big) .
$$

**Step 3: combine.** Put step 2 into step 1 and subtract $$L^\ast$$ from both sides. The result is the bound above.

</details>

So every step multiplies the gap $$L(\theta_t) - L^\ast$$ by at most $$1 - 1/\kappa$$. This is called **linear convergence**, because the gap becomes a straight line when its logarithm is plotted against the number of steps.

With $$\kappa = 10$$ the factor is $$0.9$$. To make the gap a million times smaller we need $$0.9^T \le 10^{-6}$$, which holds after $$\ln(10^6)/(-\ln 0.9) \approx 131$$ steps. With $$\kappa = 1000$$ the factor is 0.999, and the same formula gives about 13,800 steps. These are upper limits. In the bowl of the example, $$x$$ shrinks by 0.9 per step and the loss contains $$x^2$$, so the gap shrinks by $$0.9^2$$, and half as many steps are enough. (Figure 2 of [[Gradient Descent]] measures this.)

The number of parameters does not appear in this bound, only the condition number. A large $$\kappa$$ means a long narrow valley, and there gradient descent is slow. Two remedies come later. [[Momentum and Adam|Momentum]] remembers earlier steps, and on bowl-shaped losses the number of steps then grows with $$\sqrt\kappa$$ instead of $$\kappa$$. **Preconditioning** uses a different step size in each direction, so that the valley becomes rounder.

If some directions are completely flat ($$\mu = 0$$), gradient descent on a convex loss still approaches the lowest value, if there is a lowest point $$\theta^\ast$$, but more slowly. After $$T$$ steps with $$\eta = 1/\beta$$ the guarantee is $$L(\theta_T) - L^\ast \le \beta\, \lVert \theta_0 - \theta^\ast \rVert^2 / (2T)$$. To halve this bound, $$T$$ must be doubled, so each further halving costs twice as many steps as the one before.

## Which ML losses are convex

We do not have to compute a Hessian for every loss. Three rules build new convex functions from known ones:

- **Nonnegative sums**: if $$f$$ and $$g$$ are convex and $$a, b \ge 0$$, then $$af + bg$$ is convex. A training loss is an average of per-example losses, so it is convex if each one is.
- **A linear function inside**: if $$f$$ is convex, then $$f(A\theta + b)$$ is a convex function of $$\theta$$, for any matrix $$A$$ and vector $$b$$. (A function of the form $$A\theta + b$$ is called **affine**.) When $$\theta$$ moves along a straight line, so does $$A\theta + b$$, so a chord of the new function is a chord of $$f$$.
- **Maximum of two functions**: if $$f$$ and $$g$$ are convex, so is the function that takes the larger of the two values at each point, $$\max(f, g)$$. Its chord is not below the chord of $$f$$ nor that of $$g$$, so it is not below either graph.

With these rules, each model of the earlier notes needs only one line. In every case the model computes a score that is **linear in the parameters**, and the loss is a convex function of that score. In the table, $$x$$ and $$y$$ are the input and target of one example, which are fixed numbers, and $$w$$ or $$W$$ holds the parameters. For logistic regression and the SVM the label $$y$$ is +1 or −1. For softmax $$y$$ is the number of the correct class, so $$z_y$$ is its score.

| model | per-example loss | why convex |
|---|---|---|
| [[Linear Regression]] | $$(y - w^\top x)^2$$ | convex square of an affine function of $$w$$ |
| [[Logistic Regression]] | $$\log(1 + e^{-y\, w^\top x})$$ | softplus (convex) of an affine function |
| [[Softmax]] regression | $$-z_y + \log \sum_k e^{z_k}$$, $$z = Wx$$ | log-sum-exp (convex) plus a linear term |
| [[Support Vector Machines]] | $$\max(0,\ 1 - y\, w^\top x)$$ | maximum of two affine functions |
| L2 or L1 [[Regularization]] | $$\lambda \lVert w \rVert_2^2$$ or $$\lambda \lVert w \rVert_1$$ | norms are convex |

A convex loss does not always have exactly one best solution. There may be many. In linear regression with the same length stored twice, once in metres and once in centimetres, many pairs of weights give the same predictions, and they form a line of equally good solutions. In terms of the Hessian: for the sum of squared errors it is $$2X^\top X$$, where $$X$$ is the matrix with one example per row. Its eigenvalues are never negative. They are all positive only if no feature column is a combination of the others ([[Span, Basis and Rank]]), and then the solution is unique. Adding an L2 penalty $$\lambda \lVert w \rVert_2^2$$ adds $$2\lambda$$ to every eigenvalue. Then all curvatures are at least $$2\lambda$$, the loss is strongly convex, and there is exactly one best solution.

There may also be none. If a line separates the two classes perfectly, the loss of logistic regression without a penalty keeps falling toward 0 as the weights grow, and no finite weights are best.

Convexity also helps inside deep learning. Suppose we take a neural network that is already trained, keep its weights fixed (**frozen**), use its outputs as features, and train only a linear regression or logistic regression on top. This is called a **linear probe**, and it is used to test how much information the features contain. Since the features are now fixed numbers, the loss is convex in the new weights. Every minimum is global, and with an L2 penalty there is only one, so the result does not depend on the starting point.

## Neural networks are not convex

A neural network passes its input through several layers, and each layer multiplies by its own weights. Even the smallest case is not convex. Take two weights one after the other: the input $$x$$ is multiplied by $$w_1$$, and the result by $$w_2$$, so the prediction is $$w_1 w_2 x$$. Train it on a single example with $$x = 1$$ and $$y = 1$$, using the squared loss:

$$
L(w_1, w_2) = (w_1 w_2 - 1)^2 .
$$

Both $$(1, 1)$$ and $$(-1, -1)$$ give the product 1 and so loss 0. Their midpoint $$(0, 0)$$ gives loss $$(0 - 1)^2 = 1$$, above the chord between them, which has height 0. So $$L$$ is not convex.

The point $$(0, 0)$$ is interesting. Its gradient, $$\big(2(w_1 w_2 - 1)\,w_2,\ 2(w_1 w_2 - 1)\,w_1\big)$$, is zero there, but it is not a minimum. If both weights grow to 0.1, the loss falls to $$(0.01 - 1)^2 = 0.980$$. If one becomes 0.1 and the other −0.1, it rises to $$(-0.01 - 1)^2 = 1.020$$. Such a point, lower in some directions and higher in others, is a **saddle point**. In the Hessian this shows as eigenvalues of both signs: here it is $$\begin{bmatrix} 0 & -2 \\ -2 & 0 \end{bmatrix}$$, with eigenvalues $$+2$$ and $$-2$$.

Real networks have the same properties with many more weights.

- **Equal copies of every solution.** Take a layer of a [[Neural Networks|neural network]] and exchange two of its units together with all their incoming and outgoing weights. The network computes the same function, but the weights are a different point. A layer with $$n$$ units can be ordered in $$n!$$ ways, so 10 units already give $$10! = 3{,}628{,}800$$ copies of a solution. If the loss were convex, the average of two copies would be equally good. In practice such an average mixes unrelated units and usually gives a bad network.
- **Saddle points.** Points where the gradient is zero and some eigenvalues of the Hessian are negative are very common, mostly where the loss is still high.
- **Products of weights.** Each layer multiplies the result of the one before, so the output contains products such as $$w_1 w_2$$ above, and the output is no longer linear in the parameters. The rule used for the table does not apply.

## Why gradient descent works anyway

So none of the guarantees above hold for neural networks. Still, they are trained every day with [[Stochastic Gradient Descent]] (SGD), which is gradient descent with the gradient estimated from a few examples at a time. Why this works is not fully understood, but several partial answers are well supported.

- **Saddle points do not hold the optimizer.** At a saddle some direction leads down. After a tiny push in that direction, gradient descent moves further and further away. The random start and the noise of SGD provide such a push. So in practice training does not stop at a saddle that has a downward-curving direction, but it can become slow near one.
- **Bad local minima seem rare in large networks.** Experiments were made with networks that have more parameters than needed to fit the training data (**over-parameterized** networks). Repeated runs of SGD ended with similarly low training loss. Different solutions could often be connected by a path along which the loss stays low. So the good solutions seem to form large connected regions and not separate holes.
- **Near a minimum the loss looks convex.** Around a minimum, the loss is approximately a bowl, with no negative curvature ([[Taylor Series]]). So the speed analysis above describes the end of training approximately, even if it does not describe the beginning.
- **The very lowest training loss is not needed.** What counts is the error on new data ([[Overfitting and Generalization]]). Many minima fit the training data, and they can differ in this error. Which one the optimizer reaches depends on the learning rate, on how many examples are used per step, and on the structure of the network.

The slow-down near a saddle is easy to see on a two-dimensional example (Figure 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/convexity-optimizers-saddle-point.png" alt="A 3-D saddle surface, curving up along one horizontal axis and down along the other, with optimizer paths drawn on it. Legend: SGD (red), Momentum (green), NAG (magenta), Adagrad (blue), Adadelta (yellow), RMSprop (black). The red path stays at the saddle point, the green and magenta paths have moved a little, the blue and black paths run down the falling side, and the yellow path has left the plotted surface." width="480" loading="lazy">
<figcaption>Figure 2. Six optimizers started near the saddle point of a surface that curves up in one direction and down in the other, shown part-way through the run. Plain gradient descent (red, labelled SGD) barely moves, because near the saddle the gradient along the downward direction is tiny. The other five are variants of gradient descent, and most of them are explained in the note Momentum and Adam. Momentum and its variant NAG (green, magenta) add up earlier steps and gain speed only slowly here. Adagrad, RMSprop and Adadelta (blue, black, yellow) adjust the step size for each coordinate separately. They enlarge the step in the direction with the tiny gradient and go down that side.
<span class="nb-credit">Source: Sebastian Ruder (2016), <a href="https://arxiv.org/abs/1609.04747">An overview of gradient descent optimization algorithms</a>, Fig. 4b (animation frame by Alec Radford).</span></figcaption>
</figure>

In practice, this means the following. If a convex model gives poor results, the optimizer has not stopped in a wrong valley. Either it has not run long enough, or the model or the data are the problem. For a neural network the result can depend on the start and on the settings of the optimizer. The convex theory still helps there to understand what happens over a few steps: which learning rates are too large, why narrow valleys are slow, and why the methods in [[Momentum and Adam]] help. How the weights are first chosen and how the network is built also matter; later chapters cover both.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Is $$f(x, y) = x^2 + 3xy + y^2$$ convex?</summary>

No. Its second derivatives form the Hessian $$\begin{bmatrix} 2 & 3 \\ 3 & 2 \end{bmatrix}$$, with eigenvalues $$2 \pm 3$$, that is $$5$$ and $$-1$$. One of them is negative. Its eigenvector is $$(1, -1)$$, and along this direction the function curves down: $$f(t, -t) = t^2 - 3t^2 + t^2 = -t^2$$. Along $$x$$ and along $$y$$ alone the function curves up (the 2s on the diagonal), but that is not enough; no direction may curve down.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Gradient descent with $$\eta = 1/\beta$$ on a strongly convex loss with condition number $$\kappa = 100$$: how many steps are enough to cut the gap to the optimum by a factor of $$10^4$$?</summary>

Each step multiplies the gap by at most $$1 - 1/\kappa = 0.99$$. The cut is guaranteed once $$0.99^T \le 10^{-4}$$, that is after $$T \ge \ln(10^4)/(-\ln 0.99) \approx 9.21/0.01005 \approx 917$$ steps. It may come sooner: on a bowl-shaped (quadratic) loss the gap shrinks by at least the square of this factor per step, so at most half as many steps are needed.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Least squares is convex, so it always has exactly one best weight vector." Is that right?</summary>

No. Convexity guarantees that every minimum is global, not that there is only one. If one feature is a combination of the others, for example the same length in metres and in centimetres, different weight vectors give the same predictions. Then $$X^\top X$$ has an eigenvalue 0, and the best weight vectors form a whole line or plane. An L2 penalty makes all eigenvalues positive, and then exactly one weight vector is best.

</details>

## Learn more

- [EE364a Convex Optimization](https://web.stanford.edu/class/ee364a/) and [Boyd & Vandenberghe's book](https://web.stanford.edu/~boyd/cvxbook/): ch. 2 (Convex sets) and ch. 3 (Convex functions).
- [Mathematics for Machine Learning](https://mml-book.github.io/): ch. 7 (Continuous Optimization), section 7.3 on convex optimization.
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 8 (Optimization for Training Deep Models) on local minima, saddle points and non-convexity.
