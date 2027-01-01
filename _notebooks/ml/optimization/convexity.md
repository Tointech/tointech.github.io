---
title: Convexity
updated: 2027-01-01
order: 1
tags: [optimization]
aliases: [Convex]
---

> **Why it matters.** For a convex loss every local minimum is a global minimum, so [[Gradient Descent]] provably finds the best answer, at a rate you can predict. Linear regression, logistic regression and SVMs are convex; neural networks are not. Knowing the difference tells you which guarantees you can count on and why deep learning works without them.

**Builds on:** [[Gradient Descent]] · [[Hessian]] · [[Eigenvalues]] · [[Linear Regression]] · [[Logistic Regression]]<br>**Leads to:** [[Neural Networks]] · [[Backpropagation]]
{: .nb-path}

## One valley or many?

[[Gradient Descent]], the subject of the next note, looks for the lowest point of a loss by taking small steps downhill. It only sees the slope where it stands. On the right-hand curve of Figure 1 it can roll into the shallow valley on the right and stop there, with no local signal that a deeper valley exists. On the left-hand curve that cannot happen: there is one valley, and wherever you start, downhill leads to it.

The property that separates the two is about chords. Pick any two points on the graph and join them by a straight segment. On the left the segment always lies above the graph. On the right the segment between the two minima dips below the hump between them. Functions of the first kind are **convex**, and that single geometric condition is what makes optimization easy.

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

A set $$C$$ is **convex** if the segment between any two of its points stays inside it: for $$x, y \in C$$ and $$0 \le \lambda \le 1$$, the point $$\lambda x + (1 - \lambda) y$$ is in $$C$$. Balls, half-spaces $$\{x : a^\top x \le b\}$$, the probability simplex and every subspace are convex. A ring (annulus) or a crescent is not. Intersections of convex sets are convex, so a set described by many linear inequality constraints is convex: the feasible sets of [[Constrained Optimization and Lagrange Multipliers|constrained problems]] often are.

A function $$f$$ (defined on a convex set) is **convex** if every chord lies above the graph:

$$
f\big(\lambda x + (1 - \lambda) y\big) \le \lambda f(x) + (1 - \lambda) f(y) \qquad \text{for all } x, y \text{ and } 0 \le \lambda \le 1 .
$$

The left side is the function at a point between $$x$$ and $$y$$; the right side is the chord at the same point. For $$f(x) = x^2$$, take the points 0 and 2 and $$\lambda = \tfrac12$$. The function at the midpoint is $$f(1) = 1$$, and the chord there has height $$(0 + 4)/2 = 2$$, which is higher.

The function is **strictly convex** if the inequality is strict for $$x \neq y$$ and $$0 < \lambda < 1$$ (no flat stretches). A function is **concave** if $$-f$$ is convex; maximizing a concave function is the same problem as minimizing a convex one.

Applied to many points with weights instead of two, the definition becomes **Jensen's inequality**, $$f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$$ for convex $$f$$. That is the step that proves KL divergence is never negative ([[Cross-Entropy and KL Divergence]]) and the step behind the evidence lower bound of [[Autoencoders and VAEs|VAEs]].

## Three equivalent tests

Checking chords directly is awkward. For differentiable functions there are two easier tests.

### The first-order condition

Draw a tangent line to a convex curve at any point. The curve never drops below it. For $$f(x) = x^2$$ at $$x = 1$$ the slope is 2, so the tangent line has height $$1 + 2(y - 1) = 2y - 1$$ at $$y$$. At $$y = 3$$ the line is at 5 and the curve at 9. The gap is $$y^2 - (2y - 1) = (y - 1)^2$$, which is never negative.

In general, a differentiable $$f$$ is convex if and only if every tangent plane lies below the graph:

$$
f(y) \ge f(x) + \nabla f(x)^\top (y - x) \qquad \text{for all } x, y .
$$

**Why the definition implies it.** Rewrite the chord inequality with $$t = 1 - \lambda$$ as $$f(x + t(y - x)) \le f(x) + t\,\big(f(y) - f(x)\big)$$. Move $$f(x)$$ to the left and divide by $$t > 0$$:

$$
\frac{f\big(x + t(y - x)\big) - f(x)}{t} \le f(y) - f(x) .
$$

As $$t \to 0$$ the left side becomes the directional derivative $$\nabla f(x)^\top (y - x)$$, and rearranging gives the tangent inequality.

This is the most useful form. It says the local linear approximation ([[Taylor Series]]) is a **global under-estimator**: what the gradient sees at one point gives a guaranteed lower bound everywhere.

### The second-order condition

A twice-differentiable $$f$$ is convex if and only if its [[Hessian]] is positive semidefinite everywhere:

$$
\mathbf{h}^\top \nabla^2 f(x)\, \mathbf{h} \ge 0 \qquad \text{for all } x \text{ and all directions } \mathbf{h},
$$

equivalently all [[Eigenvalues|eigenvalues]] of $$\nabla^2 f(x)$$ are $$\ge 0$$. In one dimension, $$f''(x) \ge 0$$: the slope never decreases. The idea is that $$\mathbf{h}^\top \nabla^2 f\, \mathbf{h}$$ is the second derivative of $$f$$ along the line through $$x$$ in direction $$\mathbf{h}$$, and a function is convex exactly when it is convex along every line.

Two checks:

- **Softplus** $$f(z) = \log(1 + e^z)$$, the logistic loss when $$z$$ is minus the margin. $$f'(z) = \sigma(z)$$ and $$f''(z) = \sigma(z)(1 - \sigma(z)) > 0$$. Convex.
- **Log-sum-exp** $$f(z) = \log \sum_k e^{z_k}$$, the normalizer of [[Softmax]]. Its Hessian is $$\operatorname{diag}(p) - p\,p^\top$$ with $$p = \operatorname{softmax}(z)$$. For any $$\mathbf{h}$$,

$$
\mathbf{h}^\top \big(\operatorname{diag}(p) - p\,p^\top\big) \mathbf{h} = \sum_k p_k h_k^2 - \Big(\sum_k p_k h_k\Big)^2 ,
$$

which is the variance of $$h_K$$ when the index $$K$$ is drawn from $$p$$. A variance is $$\ge 0$$, so log-sum-exp is convex.

## Why every local minimum is global

Suppose $$x$$ is a local minimum of a convex $$f$$ but some $$y$$ has $$f(y) < f(x)$$. Walk from $$x$$ toward $$y$$. By the chord inequality, at every point $$\lambda x + (1 - \lambda) y$$ with $$\lambda < 1$$,

$$
f\big(\lambda x + (1 - \lambda) y\big) \le \lambda f(x) + (1 - \lambda) f(y) < f(x) .
$$

Points arbitrarily close to $$x$$ (take $$\lambda$$ near 1) are strictly lower, so $$x$$ was not a local minimum. Contradiction. With the first-order test it is even shorter: if $$\nabla f(x) = 0$$, the tangent inequality reads $$f(y) \ge f(x)$$ for every $$y$$. **A zero gradient is a certificate of global optimality.**

Two more consequences. The set of minimizers is convex (if two points are optimal, so is the segment between them), so there is either one minimum or a connected flat set of them, never isolated competing valleys. And a strictly convex function has at most one minimizer.

## How fast gradient descent converges

Convexity says where gradient descent ends up. How fast it gets there depends on how much the curvature differs between directions. One step of gradient descent is $$\theta_{t+1} = \theta_t - \eta\,\nabla L(\theta_t)$$, where the **learning rate** $$\eta$$ sets the size of the step.

**An example.** Take the bowl $$L(x, y) = \tfrac12(x^2 + 10y^2)$$, with curvature 1 along $$x$$ and 10 along $$y$$. Its gradient is $$(x, 10y)$$, so one step multiplies $$x$$ by $$1 - \eta$$ and $$y$$ by $$1 - 10\eta$$.

1. The steep direction $$y$$ needs a small step. With $$\eta = 1/10$$ it reaches 0 in one step.
2. The flat direction $$x$$ has to use the same $$\eta$$, so it shrinks only by a factor 0.9 per step.

The larger the ratio between the two curvatures, here 10, the longer the flat direction takes.

**In general.** Assume the curvature is bounded on both sides: every eigenvalue of the Hessian lies between $$\mu > 0$$ and $$\beta$$. The upper bound is **$$\beta$$-smoothness** (the [[Gradient Descent]] note uses it for the descent lemma); the lower bound is **$$\mu$$-strong convexity**. Their ratio $$\kappa = \beta/\mu$$ is the **condition number**.

Two facts work together. Each step makes progress in proportion to the squared gradient, and strong convexity makes the gradient large whenever the loss is far above its minimum $$L^\ast$$. With learning rate $$\eta = 1/\beta$$ this gives

$$
L(\theta_{t+1}) - L^\ast \le \Big(1 - \frac{\mu}{\beta}\Big) \big(L(\theta_t) - L^\ast\big) = \Big(1 - \frac{1}{\kappa}\Big) \big(L(\theta_t) - L^\ast\big) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Where the factor comes from, in three steps</summary>

**Step 1: each step makes progress.** With learning rate $$\eta = 1/\beta$$, the descent lemma gives

$$
L(\theta_{t+1}) \le L(\theta_t) - \frac{1}{2\beta}\, \lVert \nabla L(\theta_t) \rVert^2 .
$$

**Step 2: a large gap forces a large gradient.** Strong convexity means the loss lies above a quadratic around any point $$\theta$$, with $$g = \nabla L(\theta)$$:

$$
L(\theta') \ge L(\theta) + g^\top (\theta' - \theta) + \frac{\mu}{2}\, \lVert \theta' - \theta \rVert^2 .
$$

The right side is smallest at $$\theta' = \theta - g/\mu$$, where it equals $$L(\theta) - \lVert g \rVert^2 / (2\mu)$$. The left side is at least the minimum $$L^\ast$$ for every $$\theta'$$, so

$$
L^\ast \ge L(\theta) - \frac{\lVert g \rVert^2}{2\mu} \quad \Rightarrow \quad \lVert g \rVert^2 \ge 2\mu\, \big(L(\theta) - L^\ast\big) .
$$

**Step 3: combine.** Put step 2 into step 1 and subtract $$L^\ast$$ from both sides. The result is the bound above.

</details>

The gap to the optimum shrinks by at least a fixed factor every step: **linear convergence** (linear on a log plot). With $$\kappa = 10$$, the factor is $$0.9$$, and cutting the gap by $$10^6$$ takes at most $$\ln(10^6)/(-\ln 0.9) \approx 131$$ steps. With $$\kappa = 1000$$ it takes at most about 13,800. (On a quadratic bowl the gap shrinks by the square of this factor, $$(1 - 1/\kappa)^2$$, so half as many steps are enough; Figure 2 of [[Gradient Descent]] measures that rate.) The condition number, not the dimension, sets the cost; that is why the narrow valleys in [[Gradient Descent]] are slow, and why [[Momentum and Adam|momentum]] (which improves the dependence to $$\sqrt\kappa$$ on quadratics) and preconditioning help.

Without strong convexity ($$\mu = 0$$, flat directions allowed) gradient descent still converges, but only as $$L(\theta_T) - L^\ast \le \beta\, \lVert \theta_0 - \theta^\ast \rVert^2 / (2T)$$: halving the gap doubles the steps.

## Which ML losses are convex

Rather than checking Hessians each time, build convex functions from a few rules:

- **Nonnegative sums**: if $$f$$ and $$g$$ are convex and $$a, b \ge 0$$, then $$af + bg$$ is convex. A training loss is an average of per-example losses, so it is convex if each one is.
- **Affine pre-composition**: if $$f$$ is convex, so is $$\theta \mapsto f(A\theta + b)$$. A straight line in $$\theta$$ maps to a straight line in $$A\theta + b$$, so chords are preserved.
- **Pointwise maximum**: $$\max(f, g)$$ of convex functions is convex. A chord above both graphs is above their maximum.

Now the classical models follow in one line each. The common pattern: a convex function of a quantity that is **linear in the parameters**.

| model | per-example loss | why convex |
|---|---|---|
| [[Linear Regression]] | $$(y - w^\top x)^2$$ | convex square of an affine function of $$w$$ |
| [[Logistic Regression]] | $$\log(1 + e^{-y\, w^\top x})$$ | softplus (convex) of an affine function |
| [[Softmax]] regression | $$-z_y + \log \sum_k e^{z_k}$$, $$z = Wx$$ | log-sum-exp (convex) plus a linear term |
| [[Support Vector Machines]] | $$\max(0,\ 1 - y\, w^\top x)$$ | maximum of two affine functions |
| L2 or L1 [[Regularization]] | $$\lambda \lVert w \rVert_2^2$$ or $$\lambda \lVert w \rVert_1$$ | norms are convex |

Convex is not the same as having a unique minimum. Least squares has Hessian $$2X^\top X$$, which is positive semidefinite always, but positive definite (strictly convex) only if the feature columns are independent ([[Span, Basis and Rank]]). With collinear features the minimizers form a line, as convexity allows. Adding an L2 penalty adds $$2\lambda$$ to every eigenvalue, making the problem strongly convex with $$\mu \ge 2\lambda$$. Similarly, logistic regression on linearly separable data has no minimizer at all: the loss keeps decreasing as $$\lVert w \rVert \to \infty$$.

A useful corollary for deep learning: training only a linear layer (or a logistic head) on top of **frozen** features is a convex problem. Linear probes, used to evaluate [[Contrastive Learning|self-supervised]] representations, have no bad local minima for that reason; with an L2 penalty the optimum is also unique, so the result is reproducible.

## Neural networks are not convex

The simplest possible "network" already breaks convexity. Take two weights in a chain, predicting $$w_1 w_2 x$$, and fit the single example $$x = 1$$, $$y = 1$$ with squared loss:

$$
L(w_1, w_2) = (w_1 w_2 - 1)^2 .
$$

Both $$(1, 1)$$ and $$(-1, -1)$$ give loss 0. Their midpoint $$(0, 0)$$ gives loss $$1$$, above the chord value 0, so $$L$$ is not convex. At the origin the gradient is zero but the Hessian is $$\begin{bmatrix} 0 & -2 \\ -2 & 0 \end{bmatrix}$$, with eigenvalues $$+2$$ and $$-2$$: a **saddle point**. The minimizers form a hyperbola $$w_1 w_2 = 1$$, which is not a convex set.

Real networks have the same features on a huge scale.

- **Symmetries.** Swap two hidden units of an [[Neural Networks|MLP]] (their incoming and outgoing weights together) and the function is unchanged. A layer with $$n$$ hidden units has $$n!$$ copies of every minimum. Averaging two of them typically mixes unrelated units and gives a bad network, so the loss cannot be convex. ReLU networks have another symmetry: scale a unit's input weights by $$c > 0$$ and its output weights by $$1/c$$.
- **Saddles.** Points where the gradient vanishes but some Hessian eigenvalues are negative are abundant, especially at high loss.
- **The product structure.** Composing layers multiplies weights, as in $$w_1 w_2$$ above, and products of parameters are not convex.

## Why gradient descent works anyway

None of the convex guarantees apply, yet SGD trains networks reliably. The full answer is open, but several pieces are well supported.

- **Saddles are unstable.** A saddle has a direction of negative curvature, and along it gradient descent is repelled; with random initialization and the noise of [[Stochastic Gradient Descent|SGD]], iterates do not get stuck at strict saddles in practice, though they can slow down near them.
- **Bad local minima seem rare in large networks.** Empirical studies of large, over-parameterized networks find that the local minima SGD reaches have similar, low training loss, and that different solutions are often connected by low-loss paths. Many parameter settings fit the data, and they form large connected regions rather than isolated holes.
- **Locally, it looks convex.** Near a reasonable minimum the loss is approximately quadratic with a positive semidefinite Hessian ([[Taylor Series]]), so the convex analysis above describes the end of training even if not the beginning.
- **The goal is not the global minimum.** For [[Overfitting and Generalization|generalization]] the exact training optimum does not matter much; which of the many good minima the optimizer finds, shaped by learning rate, batch size and architecture, matters more.

The slow-down near a saddle is easy to see on a two-dimensional example (Figure 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/convexity-optimizers-saddle-point.png" alt="A 3-D saddle surface, curving up along one horizontal axis and down along the other, with optimizer paths drawn on it. Legend: SGD (red), Momentum (green), NAG (magenta), Adagrad (blue), Adadelta (yellow), RMSprop (black). The red path stays at the saddle point, the green and magenta paths have moved a little, the blue and black paths run down the falling side, and the yellow path has left the plotted surface." width="480" loading="lazy">
<figcaption>Figure 2. Six optimizers started near the saddle point of a surface that curves up in one direction and down in the other, shown part-way through the run. Plain gradient descent (red) barely moves: near the saddle the gradient along the escape direction is tiny. Momentum and Nesterov (green, magenta) build up speed only slowly, while the per-coordinate methods (Adagrad, RMSprop, Adadelta) rescale that small component and head down the negative-curvature side.
<span class="nb-credit">Source: Sebastian Ruder (2016), <a href="https://arxiv.org/abs/1609.04747">An overview of gradient descent optimization algorithms</a>, Fig. 4b (animation frame by Alec Radford).</span></figcaption>
</figure>

So the practical lesson: for convex models, trust the optimizer and tune for speed; for neural networks, the convex picture explains the local behaviour (step sizes, conditioning, why [[Momentum and Adam]] help), while initialization, normalization and architecture take care of the global landscape.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Is $$f(x, y) = x^2 + 3xy + y^2$$ convex?</summary>

No. Its Hessian is $$\begin{bmatrix} 2 & 3 \\ 3 & 2 \end{bmatrix}$$, with eigenvalues $$2 \pm 3$$, that is $$5$$ and $$-1$$. Along $$(1, -1)$$ the function curves down: $$f(t, -t) = -t^2$$. A positive diagonal is not enough; all eigenvalues must be non-negative.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Gradient descent with $$\eta = 1/\beta$$ on a strongly convex loss with condition number $$\kappa = 100$$: how many steps are enough to cut the gap to the optimum by a factor of $$10^4$$?</summary>

Each step multiplies the gap by at most $$1 - 1/\kappa = 0.99$$. The cut is guaranteed once $$0.99^T \le 10^{-4}$$, that is after $$T \ge \ln(10^4)/(-\ln 0.99) \approx 9.21/0.01005 \approx 917$$ steps. It may come sooner: a quadratic needs at most half as many.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Least squares is convex, so it always has exactly one best weight vector." Is that right?</summary>

No. Convex guarantees that every minimum is global, not that there is only one. With collinear features $$X^\top X$$ is singular and the minimizers form a whole line or plane. An L2 penalty makes the problem strongly convex and the minimizer unique.

</details>

## Learn more

- [EE364a Convex Optimization](https://web.stanford.edu/class/ee364a/) and [Boyd & Vandenberghe's book](https://web.stanford.edu/~boyd/cvxbook/): ch. 2 (Convex sets) and ch. 3 (Convex functions).
- [Mathematics for Machine Learning](https://mml-book.github.io/): ch. 7 (Continuous Optimization), section 7.3 on convex optimization.
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 8 (Optimization for Training Deep Models) on local minima, saddle points and non-convexity.
