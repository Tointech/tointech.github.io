---
title: Taylor Series
updated: 2027-01-01
order: 5
tags: [calculus]
aliases: [Taylor Expansion]
---

> **Why it matters.** Near any point, a smooth function looks like a polynomial: a constant, then a line (the gradient), then a parabola (the curvature). Almost every argument about why an optimizer works, which learning rate is safe, or why Newton's method converges so fast is an argument about the first two or three terms of this polynomial.

**Builds on:** [[Derivatives]] · [[Partial Derivatives and Gradients]] · [[Jacobian, Hessian and Matrix Calculus]]<br>**Leads to:** [[Gradient Descent]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

## A polynomial that copies the function at one point

A calculator cannot bend a wire into a cosine. It can only add and multiply. So how does it get $$\cos 2$$?

The answer is a polynomial: a constant, plus a multiple of $$x$$, plus a multiple of $$x^2$$, and so on. It needs only adding and multiplying. With the right multiples it copies the cosine closely, and the more terms you add, the further the copy reaches.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/taylor-series.svg" alt="" width="120" height="84">
<div markdown="1">

**Copying a curve.** Suppose you may only use $$1, x, x^2, x^3, \dots$$, and you want to copy $$\cos x$$ near $$x = 0$$. Which curve would you start with, and what would you fix next?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="taylor" data-config='{"fn":"cos","order":0}'></div>
<figcaption>Press the button to add one term at a time. The orange curve is the polynomial; the green band shows where it is within 0.1 of cos x. Then try eˣ, and ln(1 + x), which has a surprise.</figcaption>
</figure>

What to notice:

- **Order 0** only gets the height right: a flat line at 1.
- **Order 2** also gets the bend right. The parabola $$1 - x^2/2$$ is good for $$x$$ between −1 and 1: at 1 it gives 0.5, and $$\cos 1 = 0.540$$.
- **Order 4** repairs the parabola where it falls too fast, and stays close out to $$x = \pm 2$$ (−0.333 against $$\cos 2 = -0.416$$).
- **Each new term leaves the match at 0 untouched** and makes the good region wider.

The idea is to match the function at one point: first its height, then its slope, then its bend, and so on. What remains is to find the right coefficients.

How would you compute $$e^{0.1}$$ with only multiplication and addition? You know everything about $$e^x$$ at $$x = 0$$: its value is 1, and so is every derivative. So look for a polynomial $$p(h) = c_0 + c_1 h + c_2 h^2 + \dots$$ that agrees with the function at $$0$$ in value, slope, curvature, and so on.

Each coefficient controls exactly one derivative at $$h = 0$$, so they can be chosen one at a time without disturbing each other. That is why adding a term in the animation never spoils the match at 0.

Do this for $$e^h$$, where the value and every derivative at 0 must be 1:

1. **Value.** At $$h = 0$$ only $$c_0$$ is left of $$p$$, so $$c_0 = 1$$.
2. **Slope.** $$p'(h) = c_1 + 2c_2 h + 3c_3 h^2 + \dots$$, which is $$c_1$$ at $$h = 0$$. So $$c_1 = 1$$.
3. **Second derivative.** $$p''(h) = 2c_2 + 6c_3 h + \dots$$, which is $$2c_2$$ at $$h = 0$$. So $$c_2 = \tfrac12$$.
4. **Third derivative.** $$p^{(3)}(h) = 6c_3 + \dots$$, which is $$6c_3$$ at $$h = 0$$. So $$c_3 = \tfrac16$$.

With these four terms, $$e^{0.1} \approx 1 + 0.1 + 0.005 + 0.000167 = 1.105167$$. The true value is $$1.105171$$.

The pattern holds for every $$k$$. Differentiating $$h^k$$ exactly $$k$$ times brings down the factors $$k, k-1, \dots, 1$$ and leaves the constant $$k!$$. All lower powers have become 0 by then, and all higher powers still contain $$h$$, so they are 0 at $$h = 0$$. What is left is

$$
p^{(k)}(0) = k!\, c_k .
$$

Matching the $$k$$-th derivative of $$f$$ at a point $$a$$ gives $$c_k = f^{(k)}(a)/k!$$. This is the **Taylor series** of $$f$$ around $$a$$:

$$
f(a + h) = f(a) + f'(a)\, h + \frac{f''(a)}{2}\, h^2 + \frac{f'''(a)}{6}\, h^3 + \dots = \sum_{k=0}^{\infty} \frac{f^{(k)}(a)}{k!}\, h^k .
$$

Here $$h$$ is the displacement from $$a$$, and $$f^{(k)}$$ is the $$k$$-th [[Derivatives|derivative]]. Stopping after the $$h^n$$ term gives the **order-$$n$$ Taylor polynomial**. The $$k!$$ is not a convention: it undoes the $$k!$$ that differentiation creates.

## Value, slope, curvature

Each of the first three terms has a meaning you can see.

- $$f(a)$$: where you are. The order-0 approximation says "nothing changes".
- $$f'(a)\, h$$: the tangent line. It is the best linear guess, and its error shrinks like $$h^2$$.
- $$\tfrac12 f''(a)\, h^2$$: the bend. If $$f''(a) > 0$$ the function curves up away from the tangent; if $$f''(a) < 0$$ it curves down.

The terms after that matter less and less for small $$h$$, because $$h^3, h^4, \dots$$ shrink faster than $$h^2$$. That is the whole reason the expansion is useful: locally, a function is its first few terms.

Take $$\cos x$$ around $$0$$. Its derivatives at 0 cycle through $$1, 0, -1, 0, 1, \dots$$, so

$$
\cos x = 1 - \frac{x^2}{2} + \frac{x^4}{24} - \frac{x^6}{720} + \dots
$$

These are the terms the animation adds: the flat line, the bend down, the correction back up. The odd powers are missing because $$\cos x$$ is symmetric around 0.

## How many terms do you need?

A good rule of thumb: **the error is about as big as the first term you dropped.** The two examples below show this in numbers.

The exact statement looks almost the same. After the order-$$n$$ term, the error equals the next term with one change: its derivative is taken at some point $$\xi$$ between $$a$$ and $$a + h$$, instead of at $$a$$ itself:

$$
f(a + h) - \sum_{k=0}^{n} \frac{f^{(k)}(a)}{k!}\, h^k = \frac{f^{(n+1)}(\xi)}{(n+1)!}\, h^{n+1} .
$$

You do not know $$\xi$$, but for a small $$h$$ it is close to $$a$$. The error is then close to the next term of the series, which is the rule of thumb.

### e to the 0.1

For $$e^x$$ every derivative is $$e^x$$, so $$e^{h} = 1 + h + h^2/2 + h^3/6 + \dots$$. At $$h = 0.1$$:

| order | approximation | error |
|---|---|---|
| 1 | 1.1 | 5.2·10⁻³ |
| 2 | 1.105 | 1.7·10⁻⁴ |
| 3 | 1.1051667 | 4.3·10⁻⁶ |
| 4 | 1.1051708 | 8.5·10⁻⁸ |

Each extra term gains a factor of 30 to 50 in accuracy, and each error is close to the next term ($$0.1^2/2 = 5 \cdot 10^{-3}$$, $$0.1^3/6 = 1.7 \cdot 10^{-4}$$). At $$h = 1$$ the terms shrink only through the factorial: to get $$e$$ to within $$10^{-6}$$ you need order 9 (error $$3 \cdot 10^{-7}$$). The farther you go from the expansion point, the more terms you pay for.

### log(1 + x) is about x, but only nearby

The derivatives of $$\ln(1 + x)$$ at $$0$$ give

$$
\ln(1 + x) = x - \frac{x^2}{2} + \frac{x^3}{3} - \frac{x^4}{4} + \dots
$$

For small $$x$$ the first term is enough: $$\ln(1.1) = 0.0953$$ against $$0.1$$, and with the square term $$0.095$$. This is why a small relative change $$x$$ is the same as a change of $$x$$ in log space, and why libraries provide `log1p(x)`, which computes $$\ln(1 + x)$$ accurately when $$x$$ is tiny and $$1 + x$$ would round to 1 in [[Floating-Point Numbers|floating point]].

Now choose ln(1 + x) in the animation at the top and add terms. The green band grows, reaches $$x = 1$$ and stops there. This series has a **radius of convergence** of 1. At $$x = 1.5$$ the partial sums go $$1.5, 0.375, 1.5, 0.23, 1.75, -0.15, 2.30, \dots$$ and swing wider forever, while $$\ln 2.5 = 0.916$$. The function is perfectly smooth at $$1.5$$; the series fails because $$\ln(1 + x)$$ blows up at $$x = -1$$, at distance 1 from the expansion point. A Taylor approximation is a local statement, and "local" has a size.

Figure 1 computes both effects: the partial sums of $$\ln(1 + x)$$ on either side of the radius, and the error of the polynomials for $$e^h$$ as the step $$h$$ shrinks. Its third panel anticipates the gradient-descent section below.

<figure class="nb-fig">
<img src="/assets/img/notebook/taylor-series-convergence.png" alt="Three panels. a: ln(1 + x) in black with its Taylor polynomials of order 2, 5, 10 and 25 around 0; all hug the curve between −1 and 1, and beyond the dashed line at x = 1 the higher orders shoot off upward or downward. b: log–log plot of the error of the order-1 to order-4 polynomials of e to the h against h from 0.001 to 1; four straight lines of slope 2, 3, 4 and 5, with dots at h = 0.1. c: a logistic-regression loss on penguin data along the negative gradient as a function of the learning rate, in black, with the order-1 tangent line falling straight down and the order-2 parabola almost on top of the true curve; dotted lines mark the parabola's minimum η* and twice it, where the loss is back near its starting value." loading="lazy">
<figcaption>Figure 1. (a) Inside x = 1 more terms help; beyond it every extra term makes things worse. (b) For e^h, each order gives a straight line on log–log axes: the higher the order, the faster the error falls as h shrinks. (c) A real loss (black) and its order-2 parabola are almost the same curve, all the way past the best step η*. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data (c): Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook (computed).</span></figcaption>
</figure>

## Taylor series in many variables

A loss depends on millions of parameters, but the picture stays the same. Stand at $$\mathbf{x}$$, pick a direction $$\mathbf{h}$$ and walk in a straight line. Along that walk the height is an ordinary curve, with a slope and a bend:

$$
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h} + \frac12\, \mathbf{h}^\top H(\mathbf{x})\, \mathbf{h} .
$$

The [[Gradient]] $$\nabla f$$ plays the role of $$f'$$: a dot product with the step gives the linear change. The [[Hessian]] $$H$$, the matrix of second partial derivatives, plays the role of $$f''$$: the quadratic form $$\mathbf{h}^\top H \mathbf{h}$$ is the curvature along $$\mathbf{h}$$, times $$\lVert \mathbf{h} \rVert^2$$.

<details class="nb-more" markdown="1">
<summary markdown="span">The derivation: reduce it to one variable</summary>

Walk along the straight line from $$\mathbf{x}$$ in direction $$\mathbf{h}$$ and record the height:

$$
g(t) = f(\mathbf{x} + t\,\mathbf{h}), \qquad g(0) = f(\mathbf{x}), \qquad g(1) = f(\mathbf{x} + \mathbf{h}) .
$$

By the multivariable [[Chain Rule]], the first two derivatives of $$g$$ at $$t = 0$$ are

$$
g'(0) = \sum_i \frac{\partial f}{\partial x_i}\, h_i = \nabla f(\mathbf{x})^\top \mathbf{h},
$$

$$
g''(0) = \sum_i \sum_j \frac{\partial^2 f}{\partial x_i\, \partial x_j}\, h_i h_j = \mathbf{h}^\top H(\mathbf{x})\, \mathbf{h} .
$$

Plug them into the one-variable series $$g(1) \approx g(0) + g'(0) + \tfrac12 g''(0)$$, and you get the formula above.

</details>

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: how close does the formula get for $$\log(e^{x_1} + e^{x_2})$$ near $$(0, 0)$$?</summary>

Take $$f(\mathbf{x}) = \log(e^{x_1} + e^{x_2})$$, the smooth max behind [[Softmax]], at $$\mathbf{x} = (0, 0)$$. There $$f = \log 2 = 0.6931$$, the gradient is the softmax $$p = (\tfrac12, \tfrac12)$$, and the Hessian is $$\operatorname{diag}(p) - p\,p^\top$$, whose entries are $$\pm\tfrac14$$. For the step $$\mathbf{h} = (0.2, -0.1)$$:

1. Linear term: $$p^\top \mathbf{h} = 0.1 - 0.05 = 0.05$$, so order 1 gives $$0.7431$$.
2. Quadratic term: $$\mathbf{h}^\top H \mathbf{h} = \tfrac14 (h_1 - h_2)^2 = \tfrac14 \cdot 0.09 = 0.0225$$; half of it is $$0.01125$$, so order 2 gives $$0.75440$$.
3. Exact: $$\log(e^{0.2} + e^{-0.1}) = 0.75436$$.

The linear guess is off by $$0.011$$, the quadratic one by $$0.00004$$.

</details>

## Why gradient descent works, and how far it may step

**Downhill in fog.** You stand on a hillside in fog and can feel only the slope under your feet. How far dare you step downhill before you might end up higher?

[[Gradient Descent]] moves from $$\theta$$ to $$\theta - \eta g$$, where $$g = \nabla L(\theta)$$ and $$\eta > 0$$ is the learning rate. Put $$\mathbf{h} = -\eta g$$ in the expansion, first to order 1:

$$
L(\theta - \eta g) \approx L(\theta) - \eta\, g^\top g = L(\theta) - \eta\, \lVert g \rVert^2 .
$$

The change is negative whenever $$g \neq 0$$. So a small enough step against the gradient always lowers the loss. "Small enough" is exactly the condition for dropping the quadratic term. Keep it:

$$
L(\theta - \eta g) \approx L(\theta) - \eta\, \lVert g \rVert^2 + \frac{\eta^2}{2}\, g^\top H g .
$$

**An example.** Take $$L(w) = (w - 3)^2$$ at $$w = 1$$. The loss is 4, the gradient is $$g = -4$$ and the second derivative is 2, so the formula gives $$4 - 16\eta + 16\eta^2$$:

| $$\eta$$ | Loss after one step |
| --- | --- |
| 0.1 | 2.56 |
| 0.5 | 0 |
| 0.9 | 2.56 |
| 1 | 4 |
| 1.25 | 9 |

The loss falls until $$\eta = 0.5$$, then rises. At $$\eta = 1$$ it is back where it started, and beyond that the step makes things worse.

The general formula behaves the same way. It is a parabola in $$\eta$$: the linear part pulls the loss down, and the quadratic part (if $$g^\top H g > 0$$) pushes it back up. Three facts follow:

- The best step along $$-g$$ minimizes the parabola: $$\eta^\ast = \lVert g \rVert^2 / (g^\top H g)$$. In the example, $$16/32 = 0.5$$.
- The loss goes *up* once $$\eta > 2\lVert g \rVert^2 / (g^\top H g)$$, twice the best step.
- Any $$\eta < 2/\lambda_{\max}$$ is safe whatever the direction of $$g$$. Here $$\lambda_{\max}$$ is the largest [[Eigenvalues|eigenvalue]] of $$H$$, the strongest curvature in any direction, so $$g^\top H g \le \lambda_{\max} \lVert g \rVert^2$$. The limit in the previous point is therefore never smaller than $$2/\lambda_{\max}$$.

Figure 1c shows the parabola on a real logistic-regression loss: it tracks the true loss closely from $$\eta = 0$$ to past $$2\eta^\ast$$.

On a quadratic loss the expansion is exact, and the last point is the familiar rule $$\eta < 2/\lambda_{\max}$$. In the example the curvature is $$2$$, so any $$\eta$$ below $$1$$ converges and $$\eta = 0.5$$ lands on the minimum in one step, as [[Gradient Descent]] shows. On a non-quadratic loss the same reasoning holds as long as the curvature stays bounded, which is the descent lemma in that note.

The largest curvature limits the step, but the directions with small curvature would need a larger one. The ratio $$\lambda_{\max} / \lambda_{\min}$$, the condition number, then decides how slowly these flat directions converge; [[Momentum and Adam]] are attempts to fix that.

## Newton's method

Gradient descent uses only the linear term and then guesses a step size. If you trust the quadratic term too, you can do better: minimize the quadratic model directly. In one variable, the model $$f(x) + f'(x) h + \tfrac12 f''(x) h^2$$ has its minimum where its derivative in $$h$$ is zero:

$$
f'(x) + f''(x)\, h = 0 \quad \Rightarrow \quad h = -\frac{f'(x)}{f''(x)} .
$$

In many variables the same computation, with the gradient of the quadratic model set to zero, gives the **Newton step**

$$
\mathbf{h} = -H^{-1} \nabla f(\mathbf{x}) .
$$

### Newton on e^x − 2x

Minimize $$f(x) = e^x - 2x$$. Its minimum is at $$e^x = 2$$, i.e. $$x^\ast = \ln 2 = 0.693147$$. With $$f'(x) = e^x - 2$$ and $$f''(x) = e^x$$, the update is $$x \leftarrow x - (e^x - 2)/e^x = x - 1 + 2e^{-x}$$. From $$x_0 = 0$$:

| step | x | error x − ln 2 |
|---|---|---|
| 1 | 1.0 | 3.1·10⁻¹ |
| 2 | 0.735759 | 4.3·10⁻² |
| 3 | 0.694042 | 9.0·10⁻⁴ |
| 4 | 0.6931476 | 4.0·10⁻⁷ |
| 5 | 0.6931472 | 8·10⁻¹⁴ |

Near the answer the error roughly **squares** each step (quadratic convergence): $$10^{-2}$$ becomes $$10^{-4}$$, then $$10^{-7}$$, then $$10^{-14}$$. The reason is Taylor again: the quadratic model is wrong only by the cubic term, so the step is wrong by an amount proportional to the error squared.

### Why Newton's method is not used to train networks

For a large network, the curvature matrix is too big to compute and its estimates are noisy. The point Newton's method jumps to can also be a maximum instead of a minimum.

On an exactly quadratic loss Newton lands on the minimum in one step, whatever the condition number, because it rescales every eigen-direction of $$H$$ by its own curvature. Three things stand in the way for deep learning:

- **Cost.** $$H$$ has $$n^2$$ entries and solving with it costs about $$n^3$$ operations; for $$n = 10^9$$ parameters that is out of reach ([[Jacobian, Hessian and Matrix Calculus]]).
- **Non-convexity.** Newton jumps to the stationary point of the quadratic model, which is a maximum or saddle when $$H$$ has negative eigenvalues. In a neural network it would happily walk to saddle points.
- **Noise.** With [[Stochastic Gradient Descent|mini-batches]], both $$\nabla f$$ and $$H$$ are noisy estimates, and $$H^{-1}$$ amplifies the noise in low-curvature directions.

What survives are cheap stand-ins: quasi-Newton methods such as L-BFGS build a low-rank curvature estimate from recent gradients, and Adam divides each coordinate by a running scale of its gradients, a diagonal and very rough relative of $$H^{-1}$$. In between sit K-FAC ([Martens and Grosse, 2015](https://arxiv.org/abs/1503.05671)) and Shampoo ([Gupta et al., 2018](https://arxiv.org/abs/1802.09568)): for each $$m \times n$$ weight matrix they rescale the gradient with two small matrices, one $$m \times m$$ and one $$n \times n$$, instead of one $$mn \times mn$$ matrix.

## Other places the expansion appears

Keeping only the first two or three terms is useful in many other parts of ML. These examples use ideas from later notes, so you can skip them on a first reading.

- **Propagating uncertainty (the delta method).** If $$X$$ has mean $$\mu$$ and small spread, $$f(X) \approx f(\mu) + f'(\mu)(X - \mu)$$, so $$\mathrm{Var}[f(X)] \approx f'(\mu)^2\, \mathrm{Var}[X]$$ ([[Expectation and Variance]]). For $$X$$ with mean 10 and standard deviation 1, $$\ln X$$ has standard deviation about $$1/10 = 0.1$$.
- **KL divergence is locally quadratic.** KL measures how far one distribution is from another. Expanding $$\mathrm{KL}(p_\theta \,\Vert\, p_{\theta + \delta})$$ to second order in $$\delta$$ gives $$\tfrac12\, \delta^\top F \delta$$, where $$F$$ is the Fisher information matrix (the zeroth- and first-order terms vanish because KL is 0 and minimal at $$\delta = 0$$). For a coin with $$p = 0.5$$, $$F = 1/(p(1 - p)) = 4$$, so moving to $$p = 0.6$$ costs about $$\tfrac12 \cdot 4 \cdot 0.1^2 = 0.020$$ nats; the exact value is $$0.0204$$. This is the basis of natural-gradient methods and of trust regions in [[Policy Gradients]] ([[Cross-Entropy and KL Divergence]]).
- **Linearizing a network.** A network $$f(x; \theta)$$ expanded to first order in its weights around $$\theta_0$$ is linear in $$\theta - \theta_0$$. When very wide networks barely move their weights during training, this linear model describes training well (the neural tangent kernel view); real networks usually move far enough that it breaks down.
- **Where it fails.** ReLU networks are only piecewise smooth, so the expansion holds within one linear region, and the loss of a deep network can change curvature within a single step. Learning-rate warmup and gradient clipping are used partly because the quadratic model is reliable only close to the current point.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Use the order-2 Taylor polynomial of $$\sqrt{x}$$ around $$a = 4$$ to estimate $$\sqrt{4.2}$$.</summary>

$$f(4) = 2$$, $$f'(x) = \tfrac12 x^{-1/2}$$ gives $$\tfrac14$$, and $$f''(x) = -\tfrac14 x^{-3/2}$$ gives $$-\tfrac1{32}$$. With $$h = 0.2$$: $$2 + 0.05 - \tfrac1{64} \cdot 0.04 = 2.049375$$. The true value is $$2.0493902$$, an error of about $$1.5 \cdot 10^{-5}$$, close to the size of the dropped cubic term.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$\ln(1 + x)$$ is perfectly smooth at $$x = 1.5$$. Why does its Taylor series around 0 not converge there?</summary>

The series has radius of convergence 1, set by the blow-up of $$\ln(1 + x)$$ at $$x = -1$$, at distance 1 from the expansion point. Beyond that distance the partial sums swing wider and wider, however smooth the function is at the point itself. A Taylor approximation is a local statement, and "local" has a size (see [log(1 + x) is about x, but only nearby](#log1--x-is-about-x-but-only-nearby)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">At the current point the gradient is $$g = (2, 1)$$ and the Hessian is $$H = \mathrm{diag}(1, 4)$$. According to the quadratic model, what is the best step size along $$-g$$, and from which step size does the loss go up?</summary>

$$\lVert g \rVert^2 = 5$$ and $$g^\top H g = 4 + 4 = 8$$, so $$\eta^\ast = 5/8 = 0.625$$. The loss rises above its current value once $$\eta > 2\eta^\ast = 1.25$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You apply Newton's method to minimize $$\cos x$$, starting at $$x = 0.5$$. Where does the first step go, and why is that bad?</summary>

$$f' = -\sin x$$ and $$f'' = -\cos x$$, so the step is $$h = -f'/f'' = -\tan 0.5 \approx -0.546$$, landing at $$x \approx -0.046$$, next to the maximum at 0. Newton jumps to the stationary point of the quadratic model, and with negative curvature that point is a maximum. The same happens along negative-eigenvalue directions of a network's Hessian.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A measured quantity $$X$$ has mean 4 and standard deviation 0.2. About how large is the standard deviation of $$\sqrt{X}$$?</summary>

To first order, $$\sqrt{X} \approx \sqrt{\mu} + f'(\mu)(X - \mu)$$ with $$f'(4) = \tfrac14$$, so the standard deviation is about $$\tfrac14 \cdot 0.2 = 0.05$$. This is the delta method from [Other places the expansion appears](#other-places-the-expansion-appears).

</details>

## Learn more

- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): the chapter "Taylor series".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5, the sections on Taylor series and on linearization and multivariate Taylor series.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3.1 (the second-order Taylor argument for step sizes).

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** (a) Inside the radius of convergence, adding terms helps: at x = 0.5 the order-25 polynomial is off by 4·10⁻¹⁰. Beyond x = 1 adding terms makes things worse, since every order swings away from ln(1 + x) in its own direction.

(b) For e^h the order-n error falls like h^(n+1), a straight line of slope n + 1 on log–log axes; the dots at h = 0.1 are the errors in the table (5.2·10⁻³, 1.7·10⁻⁴, 4.3·10⁻⁶, 8.5·10⁻⁸).

(c) A real, non-quadratic loss: logistic regression predicting sex from standardized body mass and bill depth for 333 penguins, from a starting point away from the optimum, walked along −g. The order-2 model puts the best step at η* = ‖g‖²/(gᵀHg) = 8.6, where the true loss falls from 0.574 to 0.249 (the model predicts 0.242). At 2η* the loss is back up to 0.542, close to where it started, as the parabola predicts.

</div>
