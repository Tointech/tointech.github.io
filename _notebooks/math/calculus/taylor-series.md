---
title: Taylor Series
updated: 2027-01-02
order: 5
tags: [calculus]
aliases: [Taylor Expansion]
---

> **Why it matters.** Close to any point, a smooth function is almost the same as a polynomial, a sum of a constant, a multiple of $$x$$, a multiple of $$x^2$$ and so on. The constant gives the height, the $$x$$ term the slope and the $$x^2$$ term the curvature. In machine learning the function is usually the loss. Its first two or three terms tell us why gradient descent lowers it, how long a step may be, and why Newton's method needs so few steps.

**Builds on:** [[Derivatives]] · [[Partial Derivatives and Gradients]] · [[Jacobian, Hessian and Matrix Calculus]]<br>**Leads to:** [[Gradient Descent]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

## A polynomial that copies the function at one point

Adding and multiplying are easy for a computer. But how could it get $$\cos 2$$ with only these two operations?

One way is a **polynomial**: a constant, plus a multiple of $$x$$, plus a multiple of $$x^2$$, and so on. Computing it needs only adding and multiplying. With the right multiples, called **coefficients**, it is very close to the cosine near one chosen point. The more terms you add, the farther from that point it stays close. The highest power that is used is called the **order**.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/taylor-series.svg" alt="" width="120" height="84">
<div markdown="1">

**Copying a curve.** Suppose you may only use $$1, x, x^2, x^3, \dots$$, and you want to copy $$\cos x$$ near $$x = 0$$. Which curve would you start with, and what would you fix next?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="taylor" data-config='{"fn":"cos","order":0}'></div>
<figcaption>Press the button to add one term at a time. The orange curve is the polynomial; the green band shows where it differs from cos x by at most 0.1. Then choose eˣ, and after that ln(1 + x), where the band stops growing. A later section explains why.</figcaption>
</figure>

What to notice:

- **Order 0** is a constant. It only gets the height at 0 right: $$\cos 0 = 1$$, so it is a flat line at 1.
- **Order 2** also gets the bend right. The parabola $$1 - x^2/2$$ is close for $$x$$ between −1 and 1: at 1 it gives 0.5, and $$\cos 1 = 0.540$$.
- **Order 4** is $$1 - x^2/2 + x^4/24$$. The new term lifts the curve where the parabola falls too fast. It stays close out to $$x = \pm 2$$, where it gives $$1 - 2 + 0.667 = -0.333$$, and $$\cos 2 = -0.416$$.
- **Each new term changes nothing at 0 itself.** The height, slope and bend that were already right stay right, and the green band gets wider.

So the polynomial copies the function at one point: first its height, then its slope, then its bend, and so on. What remains is to find the coefficients.

Take $$e^x$$ as the example, and suppose we want $$e^{0.1}$$. At $$x = 0$$ we know everything about this function. Its value is $$e^0 = 1$$, and since $$e^x$$ is its own derivative, all its derivatives are 1 there too. So look for a polynomial $$p(h) = c_0 + c_1 h + c_2 h^2 + \dots$$ whose value and derivatives at $$h = 0$$ are all 1. Here $$h$$ is the distance from 0, and $$c_0, c_1, \dots$$ are the coefficients we need.

Each coefficient decides exactly one of these numbers, so we can find them one at a time:

1. **Value.** At $$h = 0$$ all terms with $$h$$ are 0, and only $$c_0$$ is left. So $$c_0 = 1$$.
2. **Slope.** $$p'(h) = c_1 + 2c_2 h + 3c_3 h^2 + \dots$$, which is $$c_1$$ at $$h = 0$$. It must be 1, so $$c_1 = 1$$.
3. **Second derivative.** $$p''(h) = 2c_2 + 6c_3 h + \dots$$, which is $$2c_2$$ at $$h = 0$$. It must be 1, so $$c_2 = \tfrac12$$.
4. **Third derivative.** $$p^{(3)}(h) = 6c_3 + \dots$$, which is $$6c_3$$ at $$h = 0$$. It must be 1, so $$c_3 = \tfrac16$$.

With these four terms and $$h = 0.1$$: $$e^{0.1} \approx 1 + 0.1 + \tfrac12 \cdot 0.01 + \tfrac16 \cdot 0.001 = 1 + 0.1 + 0.005 + 0.000167 = 1.105167$$. The true value is $$1.105171$$.

The same works for every power $$k$$. Each derivative brings the current exponent down as a factor, so differentiating $$h^k$$ exactly $$k$$ times gives $$k \cdot (k-1) \cdots 1$$, a number called "$$k$$ factorial" and written $$k!$$. For example, $$3! = 3 \cdot 2 \cdot 1 = 6$$. After these $$k$$ steps the lower powers have become 0, and the higher powers still contain $$h$$, so they are 0 at $$h = 0$$. Writing $$p^{(k)}$$ for the $$k$$-th derivative, what is left is

$$
p^{(k)}(0) = k!\, c_k .
$$

Now take any smooth function $$f$$ and any point $$a$$. The polynomial should have the same $$k$$-th derivative at distance 0 as $$f$$ has at $$a$$, so $$k!\, c_k = f^{(k)}(a)$$, which gives $$c_k = f^{(k)}(a)/k!$$. The sum with these coefficients is the **Taylor series** of $$f$$ around $$a$$:

$$
f(a + h) = f(a) + f'(a)\, h + \frac{f''(a)}{2}\, h^2 + \frac{f'''(a)}{6}\, h^3 + \dots = \sum_{k=0}^{\infty} \frac{f^{(k)}(a)}{k!}\, h^k .
$$

Here $$h$$ is the distance from $$a$$, and the sum sign with $$\infty$$ means that the terms go on without end. In practice we stop after some term. Stopping after the $$h^n$$ term gives the **order-$$n$$ Taylor polynomial**. The $$k!$$ in the denominator cancels the $$k!$$ that appears when $$h^k$$ is differentiated $$k$$ times.

## Value, slope, curvature

Each of the first three terms describes something you can see in the curve:

- $$f(a)$$ is the height at $$a$$. With only this term, the approximation says that the function does not change.
- $$f'(a)\, h$$ adds the slope. The result is the tangent line from [[Derivatives]], and its error shrinks like $$h^2$$.
- $$\tfrac12 f''(a)\, h^2$$ adds the bend. If $$f''(a) > 0$$ the curve lies above its tangent near $$a$$; if $$f''(a) < 0$$ it lies below.

For small $$h$$ the later terms matter less and less, because $$h^3, h^4, \dots$$ are much smaller than $$h^2$$. For $$h = 0.1$$ the powers are $$0.01$$, $$0.001$$ and $$0.0001$$. This is why the first few terms are enough close to $$a$$.

Now we can find the terms of the widget. Take $$f(x) = \cos x$$ and $$a = 0$$, so that $$h = x$$. The derivatives of $$\cos x$$ are $$-\sin x$$, $$-\cos x$$, $$\sin x$$, and then $$\cos x$$ again. At 0 they are $$0, -1, 0, 1$$, and this repeats. Dividing by $$k!$$ gives

$$
\cos x = 1 - \frac{x^2}{2} + \frac{x^4}{24} - \frac{x^6}{720} + \dots
$$

These are the terms that the widget adds: the flat line, the bend down, and the correction back up. The odd powers are missing because $$\cos x$$ has the same value at $$x$$ and $$-x$$, and odd powers do not.

## How many terms do you need?

For small $$h$$ there is a simple rule: **the error is about as big as the first term you left out.** The table below shows this in numbers.

The exact statement looks almost the same. If you stop after the term of order $$n$$, the error equals the next term with one change. Its derivative is not taken at $$a$$, but at some point $$\xi$$ (the Greek letter xi) between $$a$$ and $$a + h$$:

$$
f(a + h) - \sum_{k=0}^{n} \frac{f^{(k)}(a)}{k!}\, h^k = \frac{f^{(n+1)}(\xi)}{(n+1)!}\, h^{n+1} .
$$

The left side is the function minus its Taylor polynomial, which is the error. The formula does not say where $$\xi$$ is. But for a small $$h$$ it is close to $$a$$, so the derivative at $$\xi$$ is close to the derivative at $$a$$. The error is then close to the next term of the series, as the rule says.

### e to the 0.1

Around 0, the series of $$e^h$$ is $$e^{h} = 1 + h + h^2/2 + h^3/6 + \dots$$, as found above. This table shows the first orders at $$h = 0.1$$, where the true value is 1.1051709:

| order | approximation | error |
|---|---|---|
| 1 | 1.1 | 5.2·10⁻³ |
| 2 | 1.105 | 1.7·10⁻⁴ |
| 3 | 1.1051667 | 4.3·10⁻⁶ |
| 4 | 1.1051708 | 8.5·10⁻⁸ |

Each extra term makes the error 30 to 50 times smaller. And each error is close to the first term left out: for order 1 that is $$0.1^2/2 = 5 \cdot 10^{-3}$$, for order 2 it is $$0.1^3/6 = 1.7 \cdot 10^{-4}$$.

Farther away from 0 you need more terms. At $$h = 1$$ all powers $$h^k$$ are 1, so the terms shrink only because of the $$k!$$ in the denominator. To get $$e^1 = e$$ with an error below $$10^{-6}$$ you need order 9, which has an error of $$3 \cdot 10^{-7}$$.

### log(1 + x) is about x, but only nearby

The first four derivatives of $$\ln(1 + x)$$ are $$(1 + x)^{-1}$$, $$-(1 + x)^{-2}$$, $$2(1 + x)^{-3}$$ and $$-6(1 + x)^{-4}$$. At $$0$$ the function is $$\ln 1 = 0$$ and these are $$1, -1, 2, -6$$. Dividing by $$1!, 2!, 3!, 4!$$, that is by $$1, 2, 6, 24$$, gives

$$
\ln(1 + x) = x - \frac{x^2}{2} + \frac{x^3}{3} - \frac{x^4}{4} + \dots
$$

For small $$x$$ the first term is already close: at $$x = 0.1$$ it gives $$0.1$$, the first two give $$0.1 - 0.005 = 0.095$$, and the true value is $$\ln(1.1) = 0.0953$$.

This has two practical uses. First, a change by a few percent can be read off from logarithms. If a price rises by 5%, it is multiplied by 1.05, and its logarithm rises by $$\ln 1.05 \approx 0.049$$, almost 0.05. Second, it solves a rounding problem. A computer stores only about 16 digits of a number, so $$1 + 10^{-17}$$ is rounded to 1, and its logarithm comes out as 0 instead of $$10^{-17}$$ ([[Floating-Point Numbers]]). Libraries therefore offer a function `log1p(x)`, which computes $$\ln(1 + x)$$ without first adding 1.

Now choose ln(1 + x) in the widget at the top and add terms. The green band grows, but it never gets past $$x = 1$$. At $$x = 1.5$$ the results after 1, 2, 3, … terms are $$1.5, 0.375, 1.5, 0.23, 1.75, -0.15, 2.30, \dots$$. They swing more and more widely, while the true value is $$\ln 2.5 = 0.916$$.

The function itself has no problem at $$1.5$$. The problem is on the other side: at $$x = -1$$ the function is $$\ln 0$$, which does not exist, and close to it the values go to $$-\infty$$. This point is at distance 1 from 0, where we built the series. The series then only works up to distance 1, on both sides. This distance is called its **radius of convergence**. So for some functions, adding more terms helps only within a fixed distance. For $$e^x$$ and $$\cos x$$ there is no such limit.

Figure 1 shows both effects: what happens to $$\ln(1 + x)$$ on either side of $$x = 1$$, and how the error for $$e^h$$ falls as $$h$$ gets smaller. Its third panel belongs to the section on gradient descent below.

<figure class="nb-fig">
<img src="/assets/img/notebook/taylor-series-convergence.png" alt="Three panels. a: ln(1 + x) in black with its Taylor polynomials of order 2, 5, 10 and 25 around 0; all hug the curve between −1 and 1, and beyond the dashed line at x = 1 the higher orders shoot off upward or downward. b: log–log plot of the error of the order-1 to order-4 polynomials of e to the h against h from 0.001 to 1; four straight lines of slope 2, 3, 4 and 5, with dots at h = 0.1. c: a logistic-regression loss on penguin data along the negative gradient as a function of the learning rate, in black, with the order-1 tangent line falling straight down and the order-2 parabola almost on top of the true curve; dotted lines mark the parabola's minimum η* and twice it, where the loss is back near its starting value." loading="lazy">
<figcaption>Figure 1. (a) ln(1 + x) in black and its polynomials of order 2, 5, 10 and 25. Up to x = 1 more terms help. Beyond it, higher orders are farther off. (b) The error for e^h at orders 1 to 4. On both axes each mark is 10 times the one before. Each order gives a straight line, and the higher the order, the faster the error falls as h shrinks. (c) The loss of a real model after one gradient step, for different learning rates η (black). The order-2 parabola is almost the same curve, also beyond the best step η*. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data (c): Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook (computed).</span></figcaption>
</figure>

## Taylor series in many variables

A loss can depend on millions of parameters, but the same idea works. Stand at the point $$\mathbf{x}$$, choose a step $$\mathbf{h}$$ and walk along it in a straight line. The height along this walk is a function of one variable, with a slope and a bend. That gives the formula known from [[Jacobian, Hessian and Matrix Calculus]]:

$$
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h} + \frac12\, \mathbf{h}^\top H(\mathbf{x})\, \mathbf{h} .
$$

The three terms are again height, slope and bend:

- The [[Gradient]] $$\nabla f$$, the vector of partial derivatives, takes the place of $$f'$$. Its dot product with the step is the change predicted by the slope.
- The [[Hessian]] $$H$$, the matrix of second partial derivatives, takes the place of $$f''$$. The number $$\mathbf{h}^\top H \mathbf{h}$$ is the curvature in the direction of $$\mathbf{h}$$ times the squared length $$\lVert \mathbf{h} \rVert^2$$, just as $$f''$$ was multiplied by $$h^2$$.

<details class="nb-more" markdown="1">
<summary markdown="span">The derivation: reduce it to one variable</summary>

Walk along the straight line from $$\mathbf{x}$$ to $$\mathbf{x} + \mathbf{h}$$. Let $$t$$ be the part of the way you have done, from 0 to 1, and $$g(t)$$ the height there:

$$
g(t) = f(\mathbf{x} + t\,\mathbf{h}), \qquad g(0) = f(\mathbf{x}), \qquad g(1) = f(\mathbf{x} + \mathbf{h}) .
$$

When $$t$$ grows, every coordinate $$x_i$$ changes at the rate $$h_i$$. So by the [[Chain Rule]], adding up the paths through all coordinates, the first two derivatives of $$g$$ at $$t = 0$$ are

$$
g'(0) = \sum_i \frac{\partial f}{\partial x_i}\, h_i = \nabla f(\mathbf{x})^\top \mathbf{h},
$$

$$
g''(0) = \sum_i \sum_j \frac{\partial^2 f}{\partial x_i\, \partial x_j}\, h_i h_j = \mathbf{h}^\top H(\mathbf{x})\, \mathbf{h} .
$$

The Taylor series of $$g$$ around 0, for a step of length 1, is $$g(1) \approx g(0) + g'(0) + \tfrac12 g''(0)$$. Insert the two derivatives, and you get the formula above.

</details>

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: how close does the formula get for $$\log(e^{x_1} + e^{x_2})$$ near $$(0, 0)$$?</summary>

Here $$\log$$ is the natural logarithm. At $$\mathbf{x} = (0, 0)$$ the function is $$\log(1 + 1) = \log 2 = 0.6931$$. Its partial derivatives are $$e^{x_i}/(e^{x_1} + e^{x_2})$$, which is the [[Softmax|softmax]] function. So at $$(0, 0)$$ the gradient is $$p = (\tfrac12, \tfrac12)$$. The Hessian is the Jacobian of softmax from the previous note, $$\operatorname{diag}(p) - p\,p^\top$$. Its diagonal entries are $$\tfrac12 - \tfrac14 = \tfrac14$$ and the others $$-\tfrac14$$. Take the step $$\mathbf{h} = (0.2, -0.1)$$:

1. The slope term is $$p^\top \mathbf{h} = \tfrac12 \cdot 0.2 - \tfrac12 \cdot 0.1 = 0.05$$, so order 1 gives $$0.6931 + 0.05 = 0.7431$$.
2. For the bend, multiplying out gives $$\mathbf{h}^\top H \mathbf{h} = \tfrac14 (h_1 - h_2)^2 = \tfrac14 \cdot 0.3^2 = 0.0225$$. Half of it is $$0.01125$$, so order 2 gives $$0.75440$$.
3. The exact value is $$\log(e^{0.2} + e^{-0.1}) = 0.75436$$.

The error is $$0.011$$ for order 1 and $$0.00004$$ for order 2.

</details>

## Why gradient descent works, and how far it may step

**Downhill in fog.** You stand on a hillside in fog and can feel only the slope under your feet. How far can you step downhill before you might end up higher than you were?

[[Gradient Descent]] has the same problem. Let $$\theta$$ (the Greek letter theta) be the vector of all parameters of the model, $$L(\theta)$$ the loss and $$g = \nabla L(\theta)$$ its gradient. One step moves from $$\theta$$ to $$\theta - \eta g$$, where $$\eta > 0$$ is the learning rate. So the step is $$\mathbf{h} = -\eta g$$. Put it into the Taylor formula, first without the Hessian term:

$$
L(\theta - \eta g) \approx L(\theta) - \eta\, g^\top g = L(\theta) - \eta\, \lVert g \rVert^2 .
$$

The squared length $$\lVert g \rVert^2$$ is positive unless the gradient is zero. So the predicted change $$-\eta\, \lVert g \rVert^2$$ is negative, and the loss goes down. But the prediction leaves out the Hessian term, so it holds only if the step is small enough. To see how small, keep that term:

$$
L(\theta - \eta g) \approx L(\theta) - \eta\, \lVert g \rVert^2 + \frac{\eta^2}{2}\, g^\top H g .
$$

**An example.** Take a loss with one parameter, $$L(w) = (w - 3)^2$$, at $$w = 1$$. The loss is $$(1 - 3)^2 = 4$$, the gradient is $$g = 2(1 - 3) = -4$$ and the second derivative is $$H = 2$$. So $$\lVert g \rVert^2 = 16$$ and $$g^\top H g = 2 \cdot 16 = 32$$, and the formula gives $$4 - 16\eta + 16\eta^2$$:

| $$\eta$$ | Loss after one step |
| --- | --- |
| 0.1 | 2.56 |
| 0.5 | 0 |
| 0.9 | 2.56 |
| 1 | 4 |
| 1.25 | 9 |

The loss gets lower as $$\eta$$ grows to $$0.5$$, and then higher again. At $$\eta = 1$$ it is back at 4, where it started. For a larger $$\eta$$ the step ends at a higher loss than before.

The general formula works the same way. As a function of $$\eta$$ it is a parabola. The term with $$\eta$$ lowers the loss, and the term with $$\eta^2$$ raises it if $$g^\top H g > 0$$, that is, if the loss curves upward in the direction of the step. Three facts follow:

- **The best learning rate** is where the parabola is lowest. There its derivative $$-\lVert g \rVert^2 + \eta\, g^\top H g$$ is zero, so $$\eta^\ast = \lVert g \rVert^2 / (g^\top H g)$$. In the example this is $$16/32 = 0.5$$.
- **The loss goes up** once $$\eta > 2\lVert g \rVert^2 / (g^\top H g)$$, which is twice the best learning rate. In the example this is 1.
- **Any $$\eta < 2/\lambda_{\max}$$ lowers the loss**, whatever the direction of $$g$$. Here $$\lambda_{\max}$$ is the largest [[Eigenvalues|eigenvalue]] of $$H$$, the strongest curvature in any direction. So $$g^\top H g$$ is at most $$\lambda_{\max} \lVert g \rVert^2$$, and the limit in the previous point is at least $$2/\lambda_{\max}$$.

Figure 1c shows this parabola for the loss of a real model. It stays close to the true loss for all learning rates from $$\eta = 0$$ to beyond $$2\eta^\ast$$.

If the loss contains only terms up to second order, as in the example, the formula is exact and has no error. Then the limit $$\eta < 2/\lambda_{\max}$$ holds at every step. In the example the curvature is $$2$$ everywhere, so gradient descent reaches the minimum for any $$\eta$$ below $$1$$, and $$\eta = 0.5$$ gets there in one step. For other losses the curvature changes from point to point. The same argument still works if the curvature never exceeds a fixed number, which is then used in place of $$\lambda_{\max}$$. This result is called the descent lemma, and [[Gradient Descent]] explains it.

The direction with the strongest curvature limits the learning rate. In directions with small curvature the slope is small, and with this learning rate the steps there are short. How slow they are depends on the ratio $$\lambda_{\max} / \lambda_{\min}$$, the condition number. [[Momentum and Adam]] are two methods that speed up these directions.

## Newton's method

Gradient descent uses only the slope term, and we have to choose the learning rate ourselves. Newton's method also uses the bend. It takes the first three terms of the Taylor series, which form a parabola, and goes directly to its lowest point. In one variable the parabola is $$f(x) + f'(x) h + \tfrac12 f''(x) h^2$$. If $$f''(x) > 0$$, it is lowest where its derivative with respect to $$h$$ is zero:

$$
f'(x) + f''(x)\, h = 0 \quad \Rightarrow \quad h = -\frac{f'(x)}{f''(x)} .
$$

In many variables, the gradient of the three terms with respect to $$\mathbf{h}$$ is $$\nabla f(\mathbf{x}) + H\mathbf{h}$$. Setting it to zero gives the **Newton step**

$$
\mathbf{h} = -H^{-1} \nabla f(\mathbf{x}) .
$$

### Newton on e^x − 2x

Find the minimum of $$f(x) = e^x - 2x$$. The derivatives are $$f'(x) = e^x - 2$$ and $$f''(x) = e^x$$. The minimum is where $$e^x = 2$$, at $$x^\ast = \ln 2 = 0.693147$$, so we can check the method. One Newton step replaces $$x$$ by $$x - (e^x - 2)/e^x = x - 1 + 2e^{-x}$$. Start from $$x_0 = 0$$. The first step gives $$0 - 1 + 2 = 1$$, and so on:

| step | x | error x − ln 2 |
|---|---|---|
| 1 | 1.0 | 3.1·10⁻¹ |
| 2 | 0.735759 | 4.3·10⁻² |
| 3 | 0.694042 | 9.0·10⁻⁴ |
| 4 | 0.6931476 | 4.0·10⁻⁷ |
| 5 | 0.6931472 | 8·10⁻¹⁴ |

Close to the minimum, each error is about half the **square** of the one before: $$(4.3 \cdot 10^{-2})^2 / 2 \approx 9 \cdot 10^{-4}$$. So the number of correct digits roughly doubles at every step. This is called quadratic convergence. The reason is again the first term left out. The parabola ignores the term with $$h^3$$, whose derivative is proportional to $$h^2$$. So the place where the derivative is zero is wrong by an amount proportional to the square of the distance from the minimum.

### Why Newton's method is not used to train networks

If the loss contains only terms up to second order, Newton's method reaches the minimum in one step, whatever the condition number. It divides the step in each eigenvector direction of $$H$$ by the curvature in that direction. For deep networks three things prevent its use:

- **Cost.** With $$n$$ parameters, $$H$$ has $$n^2$$ entries, and solving the equations for the step takes about $$n^3$$ operations. For $$n = 10^9$$ that is $$10^{18}$$ entries and $$10^{27}$$ operations.
- **The step can lead to the wrong kind of point.** Newton's method goes to the place where the gradient of the approximation is zero. If $$H$$ has negative eigenvalues, this is not a minimum but a maximum or a saddle point, where the function goes up in some directions and down in others. The loss of a neural network has many points where $$H$$ has negative eigenvalues.
- **Noise.** In training, the gradient and $$H$$ are estimated from a small random part of the data, a [[Stochastic Gradient Descent|mini-batch]], so both contain random errors. Newton's method divides by the curvature. Where the curvature is small, this makes the random errors large.

In practice, cheaper methods are used that replace $$H$$ by something simpler:

- **L-BFGS** never computes $$H$$. It estimates the curvature from how the gradient changed over the last few steps.
- **Adam** divides each coordinate of the step by the typical size of its recent gradients. This is like replacing $$H$$ by a matrix that has entries only on the diagonal, and it is a very rough replacement.
- **K-FAC** ([Martens and Grosse, 2015](https://arxiv.org/abs/1503.05671)) and **Shampoo** ([Gupta et al., 2018](https://arxiv.org/abs/1802.09568)) lie in between. A weight matrix of size $$m \times n$$ has $$mn$$ weights, so its part of the Hessian would be an $$mn \times mn$$ matrix. They use two small matrices instead, one $$m \times m$$ and one $$n \times n$$.

## Other places the expansion appears

Keeping only the first two or three terms is useful in many other parts of ML. The examples below use ideas from later notes, so you can skip them on a first reading.

- **How uncertainty passes through a function (the delta method).** Let $$X$$ be a random quantity with mean $$\mu$$ whose values stay close to $$\mu$$. Then $$f(X) \approx f(\mu) + f'(\mu)(X - \mu)$$: deviations from the mean are multiplied by the slope $$f'(\mu)$$. The variance is the average squared deviation, so $$\mathrm{Var}[f(X)] \approx f'(\mu)^2\, \mathrm{Var}[X]$$ ([[Expectation and Variance]]). For example, let $$X$$ have mean 10 and standard deviation 1. The slope of $$\ln x$$ at 10 is $$1/10$$, so $$\ln X$$ has a standard deviation of about $$0.1 \cdot 1 = 0.1$$.
- **Small changes of a probability distribution.** The KL divergence is a number that measures how far one distribution is from another ([[Cross-Entropy and KL Divergence]]). Let $$p_\theta$$ be a distribution with parameters $$\theta$$, and change them by a small $$\delta$$. The KL divergence between the old and the new one is 0 at $$\delta = 0$$ and never negative, so 0 is its minimum. The height term and the slope term are therefore 0, and the bend is the first term left: $$\mathrm{KL}(p_\theta \,\Vert\, p_{\theta + \delta}) \approx \tfrac12\, \delta^\top F \delta$$. The matrix of second derivatives $$F$$ is called the Fisher information matrix. For a coin that shows heads with probability $$p = 0.5$$, $$F = 1/(p(1 - p)) = 4$$. Changing $$p$$ to $$0.6$$ gives about $$\tfrac12 \cdot 4 \cdot 0.1^2 = 0.020$$, and the exact value is $$0.0204$$. Some training methods in [[Policy Gradients]] use this to keep each update of a model small.
- **Replacing a network by a linear model.** The output of a network $$f(x; \theta)$$ depends on its input $$x$$ and its weights $$\theta$$. Keep the terms up to first order around the starting weights $$\theta_0$$, and the output depends linearly on the change $$\theta - \theta_0$$. In very wide networks, with very many neurons per layer, the weights can move so little during training that this linear model describes the training well. This is the idea of the neural tangent kernel. In networks used in practice the weights usually move too far for it.
- **Where the approximation fails.** A network with ReLU has kinks, points where the slope jumps. The Taylor formula holds only between two kinks. Also, the curvature of the loss of a deep network can change within a single training step. So the approximation can be trusted only close to the current point. This is one reason for two common precautions: starting with a small learning rate and raising it slowly (**warmup**), and shortening gradients that are too long (**gradient clipping**).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Use the order-2 Taylor polynomial of $$\sqrt{x}$$ around $$a = 4$$ to estimate $$\sqrt{4.2}$$.</summary>

The function is $$f(x) = \sqrt{x} = x^{1/2}$$ with $$f(4) = 2$$. Its derivatives are $$f'(x) = \tfrac12 x^{-1/2}$$, which is $$\tfrac14$$ at 4, and $$f''(x) = -\tfrac14 x^{-3/2}$$, which is $$-\tfrac1{32}$$ at 4. With $$h = 0.2$$: $$2 + \tfrac14 \cdot 0.2 - \tfrac12 \cdot \tfrac1{32} \cdot 0.04 = 2 + 0.05 - 0.000625 = 2.049375$$. The true value is $$2.0493902$$. The error is about $$1.5 \cdot 10^{-5}$$, close to the first term left out, the one with $$h^3$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$\ln(1 + x)$$ has no jump and no kink at $$x = 1.5$$. Why does adding more terms of its Taylor series around 0 not bring you closer to the true value there?</summary>

Because of what happens at $$x = -1$$. There the function is $$\ln 0$$, which does not exist, and close to it the values go to $$-\infty$$. This point is at distance 1 from 0, so the series works only up to distance 1, on both sides. At 1.5 the results swing more and more widely as you add terms (see [log(1 + x) is about x, but only nearby](#log1--x-is-about-x-but-only-nearby)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">At the current point the gradient is $$g = (2, 1)$$ and the Hessian is $$H = \mathrm{diag}(1, 4)$$. According to the Taylor formula with the Hessian term, which learning rate lowers the loss most in one step, and above which one does the loss go up?</summary>

$$\lVert g \rVert^2 = 2^2 + 1^2 = 5$$ and $$g^\top H g = 1 \cdot 2^2 + 4 \cdot 1^2 = 8$$. So the best learning rate is $$\eta^\ast = \lVert g \rVert^2 / (g^\top H g) = 5/8 = 0.625$$. The loss goes up for $$\eta > 2\eta^\ast = 1.25$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You apply Newton's method to minimize $$\cos x$$, starting at $$x = 0.5$$. Where does the first step go, and why is that bad?</summary>

With $$f'(x) = -\sin x$$ and $$f''(x) = -\cos x$$ the step is $$h = -f'/f'' = -\sin x/\cos x = -\tan x$$. At 0.5 this is $$-\tan 0.5 \approx -0.546$$, so you land at $$x \approx -0.046$$. That is next to 0, where $$\cos x$$ has its maximum, not a minimum. The reason is that $$f''(0.5)$$ is negative, so the approximating parabola opens downward, and the point where its slope is zero is its highest point.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A measured quantity $$X$$ has mean 4 and standard deviation 0.2. About how large is the standard deviation of $$\sqrt{X}$$?</summary>

Keep only the slope term: $$\sqrt{X} \approx \sqrt{\mu} + f'(\mu)(X - \mu)$$ with $$\mu = 4$$. The slope of $$\sqrt{x}$$ is $$\tfrac12 x^{-1/2}$$, which is $$\tfrac14$$ at 4. Deviations from the mean are multiplied by this slope, so the standard deviation is about $$\tfrac14 \cdot 0.2 = 0.05$$. This is the delta method from [Other places the expansion appears](#other-places-the-expansion-appears).

</details>

## Learn more

- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): the chapter "Taylor series".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5, the sections on Taylor series and on linearization and multivariate Taylor series.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3.1 (the Taylor formula with the Hessian, used to choose the learning rate).

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** (a) For x between −1 and 1, adding terms helps: at x = 0.5 the polynomial of order 25 has an error of 4·10⁻¹⁰. Beyond x = 1 adding terms makes the error larger. Some orders go up, others down.

(b) For e^h the order-n error falls like h^(n+1), which is a straight line of slope n + 1 when both axes are logarithmic; the dots at h = 0.1 are the errors in the table (5.2·10⁻³, 1.7·10⁻⁴, 4.3·10⁻⁶, 8.5·10⁻⁸).

(c) The loss of a logistic regression, a model that predicts the probability of one of two classes. Here it predicts the sex of 333 penguins from their standardized body mass and bill depth. We start at weights that are not the best ones and take one step along −g with learning rate η. The Taylor formula with the Hessian term puts the best learning rate at η* = ‖g‖²/(gᵀHg) = 8.6, where the true loss falls from 0.574 to 0.249 (the formula predicts 0.242). At 2η* the loss is back up to 0.542, close to where it started, as the parabola predicts.

</div>
