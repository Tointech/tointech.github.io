---
title: Derivatives
updated: 2027-01-02
order: 1
tags: [calculus]
aliases: [Derivative]
---

> **Why it matters.** A model contains numbers that it learns, called **parameters**. The **loss** is one number that says how wrong the model's predictions are. Training means changing the parameters a little at a time so that the loss goes down. The derivative tells you, for a tiny change of a parameter, how much the loss changes and whether it goes up or down, so you know which way to move. The training algorithms of deep learning, called optimizers, use the derivative, or its version for many parameters, the gradient.

**Builds on:** school algebra only — the calculus chapter starts here<br>**Leads to:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Taylor Series]] · [[Gradient Descent]]
{: .nb-path}

## Zoom in until the curve is straight

Take a smooth curve, one without jumps or corners, such as $$y = x^2$$. Zoom in far enough on one of its points and the curve looks like a straight line. The **slope** of a line says how far it rises for each unit you go to the right: a line that rises by 6 over a width of 2 has slope 6/2 = 3.

The **derivative** at a point is the slope of the line you see when you zoom in there. If you move $$x$$ to the right by a tiny amount, the output changes by about (slope) × (that amount). The derivative of a function $$f$$ at the point $$x$$ is written $$f'(x)$$, read "f prime of x".

- Positive slope: the function is going up. To decrease it, move left.
- Negative slope: the function is going down. To decrease it, move right.
- Zero slope: a flat spot. It may be a minimum (lower than everything nearby), a maximum (higher than everything nearby) or part of a plateau (a flat stretch). It can also be none of these: $$f(x) = x^3$$ has $$f'(0) = 0$$, but it rises before 0 and goes on rising after 0. Such a point is called a flat inflection point.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/derivatives.svg" alt="" width="120" height="84">
<div markdown="1">

**Two points, moving closer.** Draw a line through two points of the curve $$y = x^2$$. Now slide the second point toward the first one. Does the slope of the line grow without end, jump around, or settle on one number?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="derivative" data-config='{"f":"x2","x":1,"h":1}'></div>
<figcaption>Press Play: h, the horizontal distance between the two points, shrinks from 1 to almost 0. At the start the points are (1, 1) and (2, 4), so the orange line through them has slope (4 − 1)/(2 − 1) = 3. It turns into the green line, the tangent, which touches the curve at (1, 1) and has slope 2. You can also drag either point.</figcaption>
</figure>

What to notice:

- **The slope settles.** It is 3 at h = 1, 2.1 at h = 0.1 and 2.01 at h = 0.01 (worked out below). As long as h is positive, it stays above 2.
- **The two lines merge.** When the points almost touch, the orange line and the green one look the same.
- **It works from the other side too.** Drag the second point to the left of the first, so that h is negative. At h = −0.1 the slope is (0.81 − 1)/(−0.1) = 1.9, and as h shrinks it comes up to 2 from below.

Figure 1 zooms in on a function that looks complicated at first sight, $$f(x) = \sin(x^x)$$: raise $$x$$ to its own power, then take the sine.

<figure class="nb-fig">
<img src="/assets/img/notebook/derivatives-zoom-to-a-line.png" alt="Three line plots of f(x) = sin(x to the power x). Left, x from 0 to 3: the curve oscillates faster and faster between −1 and 1. Middle, x from 1.75 to 2.25: a single smooth dip down to −1 near x = 2.1. Right, x from 2.000 to 2.010: a straight line falling from about −0.757 to −0.80." width="680" loading="lazy">
<figcaption>Figure 1. Zooming in on f(x) = sin(xˣ). (a) For x from 0 to 3 the function swings up and down, faster and faster. (b) For x from 1.75 to 2.25 we see a single smooth dip. (c) For x from 2.0 to 2.01 it looks like a straight line. It falls by about 0.043 over a width of 0.01, so its slope is about −0.043/0.01 = −4.3. The exact derivative at 2 is f′(2) ≈ −4.4.
<span class="nb-credit">Source: Zhang, Lipton, Li and Smola (2023), <a href="https://en-v2.d2l.ai/chapter_appendix-mathematics-for-deep-learning/single-variable-calculus.html">Dive into Deep Learning</a>, first edition, Sec. 22.3.1 (three plots placed side by side). CC BY-SA 4.0.</span></figcaption>
</figure>

## The derivative as a limit of secant slopes

Take two points on the graph of $$f$$, one at $$x$$ and one at $$x + h$$. Their heights are $$f(x)$$ and $$f(x + h)$$. The line through them is called a **secant** line, and its slope is the difference in height divided by the width $$h$$. The derivative is the number that this slope approaches as $$h$$ gets closer and closer to 0. Such a number is called a **limit** and is written with $$\lim$$:

$$
f'(x) = \frac{df}{dx} = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}.
$$

The symbol $$\frac{df}{dx}$$ is a second way to write $$f'(x)$$. It reminds us of a small change in $$f$$ divided by the small change in $$x$$ that caused it. As $$h$$ shrinks, the secant line turns into the **tangent** line, the line that touches the curve at $$x$$ and has slope $$f'(x)$$.

Here is the limit in numbers, for the curve from the widget, $$f(x) = x^2$$ at $$x = 1$$. We have $$f(1) = 1$$ and $$f(1 + h) = (1 + h)^2$$, so the slope $$\frac{f(1 + h) - f(1)}{h}$$ is:

- $$h = 1$$: $$(2^2 - 1)/1 = (4 - 1)/1 = 3$$ (where the widget starts)
- $$h = 0.1$$: $$(1.1^2 - 1)/0.1 = (1.21 - 1)/0.1 = 2.1$$
- $$h = 0.01$$: $$(1.01^2 - 1)/0.01 = (1.0201 - 1)/0.01 = 2.01$$

The values approach $$2$$. Algebra shows why, and it works for any $$x$$:

$$
\frac{(x + h)^2 - x^2}{h} = \frac{2xh + h^2}{h} = 2x + h .
$$

As $$h$$ goes to 0, only $$2x$$ is left. So the derivative of $$x^2$$ is $$f'(x) = 2x$$, and at $$x = 1$$ it is $$2$$.

Not every function has a derivative everywhere. The absolute value $$\lvert x \rvert$$ has a corner at 0. So does **ReLU**, a function used inside neural networks, which gives 0 for negative inputs and leaves positive inputs unchanged. For $$\lvert x \rvert$$ at 0 the secant slope is $$\lvert h \rvert / h$$, which is $$+1$$ for every $$h > 0$$ and $$-1$$ for every $$h < 0$$. For ReLU the two values are $$+1$$ and $$0$$. The two sides do not approach the same number, so there is no single limit and no derivative at 0. Software that trains networks then uses one fixed number between the two one-sided slopes. Such a number is called a **subgradient**.

You can see the corner in the widget at the top of this note: pick $$\lvert x \rvert$$, set $$x = 0$$ and compare a small positive h with a small negative one.

## The tangent line as an approximation

Near the point $$x$$, the curve and its tangent line are almost the same. Start at height $$f(x)$$ and go a distance $$h$$ to the right. The line has slope $$f'(x)$$, so it rises by $$f'(x)\, h$$:

$$
f(x + h) \approx f(x) + f'(x)\, h \qquad (\text{small } h).
$$

This is called the **linear approximation**. For $$f(x) = x^2$$ at $$x = 1$$ it says $$f(1.1) \approx 1 + 2 \cdot 0.1 = 1.2$$, and the exact value is $$1.1^2 = 1.21$$. Learning with gradients is built on this formula, because it predicts how the loss changes when a parameter moves a little. Figure 2 shows that the prediction is good only close to the point.

<figure class="nb-fig">
<img src="/assets/img/notebook/derivatives-tangent-lines.png" alt="Plot of f(x) = sin x for x from minus pi to pi, with three straight tangent lines. A dashed magenta line touches the curve at its minimum near x = -1.5 and is almost flat. A dash-dotted green line passes through the origin with slope 1. A dotted red line touches the curve near x = 2 with a negative slope. Each line lies on the curve near its touching point and separates from it further away." width="460" loading="lazy">
<figcaption>Figure 2. The sine function (blue) and its tangent lines at x = −1.5, 0 and 2. The derivative of sin x is cos x, so the three slopes are cos(−1.5) ≈ 0.07, cos 0 = 1 and cos 2 ≈ −0.42. Close to its point each line lies on the curve. Farther away the curve bends off and the gap grows, roughly with the square of the distance: twice as far, four times the gap. For the line at 0 the gap grows with the cube of the distance (twice as far, eight times the gap), because the sine curve does not bend at that point.
<span class="nb-credit">Source: Zhang, Lipton, Li and Smola (2023), <a href="https://en-v2.d2l.ai/chapter_appendix-mathematics-for-deep-learning/single-variable-calculus.html">Dive into Deep Learning</a>, first edition, Sec. 22.3.2.3, "Linear Approximation". CC BY-SA 4.0.</span></figcaption>
</figure>

### How good is the tangent line?

That depends on the step $$h$$. If you halve the step, the change in $$f$$ also becomes about half as large, but the error of the tangent line becomes about four times smaller. To see why, give the error a name. It is what is left when you subtract the tangent line from $$f$$:

$$
f(x + h) = f(x) + f'(x)\, h + \text{error}(h).
$$

For $$f(x) = x^2$$ we can multiply out and read off the error:

$$
(x + h)^2 = x^2 + 2x\, h + h^2 .
$$

The first term is $$f(x)$$. The second is $$f'(x)\, h$$, because $$f'(x) = 2x$$. So the error is $$h^2$$. At $$h = 0.1$$ it is $$0.01$$, and at $$h = 0.05$$ it is $$0.0025$$, four times smaller.

For other smooth functions the error is about $$\tfrac12 f''(x)\, h^2$$. Here $$f''$$ is the **second derivative**, the derivative of $$f'$$. It says how fast the slope itself changes, which is how strongly the curve bends, its **curvature**. For $$x^2$$ the slope is $$2x$$, so $$f'' = 2$$ and the formula gives $$\tfrac12 \cdot 2 \cdot h^2 = h^2$$, as before. [[Taylor Series]] shows where the formula comes from.

The error shrinks **faster than** $$h$$: even after dividing it by $$h$$, it still goes to 0. For $$x^2$$, $$\text{error}(h)/h = h^2/h = h \to 0$$. Only the slope $$f'(x)$$ has this property. With the slope $$2x + 0.5$$ instead, the error would be $$h^2 - 0.5h$$, and dividing by $$h$$ gives $$h - 0.5$$, which goes to $$-0.5$$ and not to 0. This property can also be used as the definition of the derivative, and in that form it carries over to functions of many variables.

This matters for training. A training step moves a parameter by $$h$$ and expects the loss to change by $$f'(x)\, h$$, as the tangent line says. That is reliable only while the error, about $$\tfrac12 f''(x)\, h^2$$, is small compared with $$f'(x)\, h$$. If the curve bends strongly or the step is long, the loss can go up instead of down. This is why training steps cannot be arbitrarily long.

### One step of learning

Take a loss with one parameter $$w$$, $$L(w) = (w - 3)^2$$. It is smallest at $$w = 3$$, where it is 0. Multiplied out it is $$w^2 - 6w + 9$$, so its derivative is $$L'(w) = 2w - 6 = 2(w - 3)$$ (the rules used here are in the next section).

- **Look at the slope.** Start at $$w = 1$$. There $$L(1) = (1 - 3)^2 = 4$$ and $$L'(1) = 2(1 - 3) = -4$$. The slope is negative, so increasing $$w$$ lowers the loss.
- **Take a step against the slope.** How far to go is set by a small number that we choose, the **learning rate** $$\eta$$ (the Greek letter eta). With $$\eta = 0.1$$: $$w \leftarrow 1 - 0.1 \cdot (-4) = 1.4$$. The arrow means "replace $$w$$ by". The step is $$h = 0.4$$.
- **Check the new loss.** $$L(1.4) = (1.4 - 3)^2 = 2.56$$, down from $$4$$.

The linear approximation predicted $$L(1) + L'(1)\, h = 4 + (-4)(0.4) = 2.4$$. The gap to the true value is $$2.56 - 2.4 = 0.16$$. With $$L'' = 2$$, this is exactly the error term $$\tfrac12 L''\, h^2 = \tfrac12 \cdot 2 \cdot 0.4^2$$.

Now take a step 5 times longer, with $$\eta = 0.5$$. Then $$h = 0.5 \cdot 4 = 2$$, and the linear approximation predicts a loss of $$4 + (-4)(2) = -4$$. That is impossible, because a square is never negative. The true loss at $$w = 3$$ is $$0$$. The error is $$\tfrac12 \cdot 2 \cdot 2^2 = 4$$, as large as the loss we started from.

[[Gradient Descent]] repeats this kind of step many times, for all the parameters of a model at once.

## Where the derivative rules come from

You do not have to compute a limit for every new function. These rules cover the functions in these notes. In them, $$n$$, $$a$$ and $$b$$ are fixed numbers, $$f$$ and $$g$$ are functions of $$x$$, and $$e \approx 2.718$$ is the base of the natural logarithm $$\ln$$.

- **Power:** $$\frac{d}{dx} x^n = n x^{n-1}$$, for example $$\frac{d}{dx} x^3 = 3x^2$$. **Exponential:** $$\frac{d}{dx} e^x = e^x$$. **Log:** $$\frac{d}{dx} \ln x = 1/x$$.
- **Sum and constant:** $$(a f + b g)' = a f' + b g'$$, for example $$(5x^2 + 2x)' = 10x + 2$$. A constant on its own has derivative 0.
- **Product:** $$(f g)' = f' g + f g'$$, for example $$(x^2 e^x)' = 2x\, e^x + x^2 e^x$$.
- **Composition** (the output of $$g$$ is the input of $$f$$): $$(f(g(x)))' = f'(g(x))\, g'(x)$$. This is the [[Chain Rule]], which has its own note.

Picture the product rule as a rectangle with sides $$f$$ and $$g$$. Move $$x$$ by a small $$h$$, and the sides grow by about $$f'h$$ and $$g'h$$. The area $$fg$$ grows by two thin strips, $$f'h \cdot g$$ and $$f \cdot g'h$$. It also grows by a tiny corner, $$f'h \cdot g'h$$, which contains $$h^2$$ and is therefore much smaller than the strips. Divide by $$h$$, let $$h$$ go to 0, and the two strips give the two terms of the rule.

<details class="nb-more" markdown="1">
<summary markdown="span">Where these rules come from</summary>

They follow from the linear approximation: replace every function by its tangent line, multiply out, and keep only the terms proportional to $$h$$. The product rule, for example, where $$f$$, $$f'$$, $$g$$ and $$g'$$ without brackets mean the values at $$x$$:

$$
f(x + h)\, g(x + h) \approx \big(f + f' h\big)\big(g + g' h\big)
$$

$$
= f g + (f' g + f g')\, h + f' g'\, h^2 .
$$

The coefficient of $$h$$ is the derivative, $$f'g + fg'$$; the $$h^2$$ term, the corner of the rectangle, still goes to 0 after dividing by $$h$$, so it drops out. The power rule is the same expansion with $$n$$ factors: $$(x + h)^n = x^n + n x^{n-1} h + (\text{terms with } h^2, h^3, \dots)$$.

The exponential and the log need one more fact: $$e^h \approx 1 + h$$ for small $$h$$, the property that makes $$e$$ special. It gives $$e^{x+h} = e^x e^h \approx e^x + e^x h$$, so the derivative of $$e^x$$ is $$e^x$$. For the log, differentiate both sides of $$e^{\ln x} = x$$ with the chain rule: $$e^{\ln x}\, (\ln x)' = 1$$, so $$(\ln x)' = 1/x$$. These two also extend the power rule to exponents that are not 1, 2, 3, …, such as the $$-1$$ in the next example. For $$x > 0$$ we can write $$x^n = e^{n \ln x}$$, and the chain rule gives the derivative $$e^{n \ln x} \cdot n/x = n x^{n-1}$$.

</details>

### The sigmoid's derivative

The **sigmoid** is the function $$\sigma(z) = 1/(1 + e^{-z})$$, where $$\sigma$$ is the Greek letter sigma. It turns any number $$z$$ into a number between 0 and 1: $$\sigma(0) = 1/(1 + 1) = 0.5$$, $$\sigma(5) \approx 0.993$$ and $$\sigma(-5) \approx 0.007$$. Its slope has a short formula, $$\sigma'(z) = \sigma(z)\,(1 - \sigma(z))$$.

The sigmoid is steepest at $$z = 0$$, where the slope is $$0.5 \cdot (1 - 0.5) = 0.25$$. Far away on both sides it is almost flat: at $$z = 5$$ the slope is $$0.993 \cdot 0.007 \approx 0.007$$. The length of a training step is the learning rate times the slope, so on those flat parts the steps are tiny and learning is slow.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: can you derive this formula from the rules above?</summary>

Write $$\sigma(z) = 1/(1 + e^{-z}) = (1 + e^{-z})^{-1}$$. ([[Logistic Regression]] uses this function to turn a score into a probability.) Apply the power rule to the outside and the chain rule to the inside ($$\frac{d}{dz} e^{-z} = -e^{-z}$$):

$$
\sigma'(z) = -(1 + e^{-z})^{-2} \cdot (-e^{-z}) = \frac{e^{-z}}{(1 + e^{-z})^2} .
$$

Split the fraction into two factors:

$$
\sigma'(z) = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z)\,\big(1 - \sigma(z)\big),
$$

because $$1 - \sigma(z) = \frac{(1 + e^{-z}) - 1}{1 + e^{-z}} = \frac{e^{-z}}{1 + e^{-z}}$$. The derivative is written in terms of the output $$\sigma(z)$$. A network has already computed that output when it made its prediction, so training can reuse it. At $$z = 0$$: $$\sigma = 0.5$$, so $$\sigma'(0) = 0.25$$. This is the steepest slope it has, since $$s(1 - s)$$ is largest at $$s = 0.5$$. When $$z$$ is far from 0, $$\sigma$$ is near 0 or 1 and $$\sigma'$$ is near 0. The sigmoid is then called **saturated**, and learning is slow. This is one reason why other [[Activation Functions]], such as ReLU, replaced the sigmoid in the inner layers of networks.

</details>

## Checking derivatives numerically

Suppose you worked out a derivative by hand, or wrote code for it. How do you know it is right? Compare it with a slope you measure directly: change the input by a small $$h$$, see how much the output changes, and divide. This is called a **finite difference**.

The simplest version is the secant slope from the start of this note, $$\frac{f(x + h) - f(x)}{h}$$, which steps to one side only. The **central difference** uses one step to the right and one to the left. The two points are then $$2h$$ apart:

$$
\frac{f(x + h) - f(x - h)}{2h} .
$$

Here are both for $$f(x) = x^3$$ at $$x = 1$$, where the true derivative is 3:

| $$h$$ | One-sided | Central |
| --- | --- | --- |
| 0.1 | 3.31 | 3.01 |
| 0.01 | 3.0301 | 3.0001 |

The first row comes from $$1.1^3 = 1.331$$ and $$0.9^3 = 0.729$$: one-sided $$(1.331 - 1)/0.1 = 3.31$$, central $$(1.331 - 0.729)/0.2 = 3.01$$.

In the second row the step is 10 times smaller. The one-sided error goes from 0.31 to 0.0301, about 10 times smaller, but the central error goes from 0.01 to 0.0001, 100 times smaller. The reason is the error term $$\tfrac12 f''(x)\, h^2$$ of the tangent line. It is the same for a step to the right and a step to the left, because $$(-h)^2 = h^2$$, so it cancels when you subtract the two values. The error that is left shrinks like $$h^2$$ instead of $$h$$. For $$x^2$$ nothing is left: at $$x = 1$$ with $$h = 0.1$$ you get $$(1.1^2 - 0.9^2)/0.2 = (1.21 - 0.81)/0.2 = 2$$ exactly, while the one-sided quotient gave $$2.1$$. So use the central difference to check a derivative.

Finite differences have two limits:

- **They are too slow for training.** To get the derivative for one parameter you must change that parameter and compute the loss again. A model with a million parameters needs at least a million extra computations of the loss for a single training step.
- **$$h$$ must not be too small.** A computer rounds every number. When $$h$$ is tiny, the two function values agree in almost all their digits, and the rounding error can be as large as the difference you want to measure. For $$x^3$$ at $$x = 1$$ with $$h = 10^{-15}$$, ordinary 64-bit arithmetic gives a one-sided slope of about 3.33 instead of 3.

[[Debugging Training#Checking a gradient by finite differences|Debugging Training]] turns this into a test for parts of a network that you program yourself: which $$h$$ to use, and how small the error should be.

## From one variable to millions

- [[Partial Derivatives and Gradients]] take derivatives one variable at a time and collect them into a vector, the gradient.
- [[Backpropagation]] computes derivatives of the loss with respect to millions of weights using the [[Chain Rule]].
- [[Taylor Series]] extends $$f(x + h) \approx f(x) + f'(x) h$$ with more terms, starting with the curvature $$f''$$.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For $$f(x) = x^3$$ at $$x = 2$$, compute the secant slope $$\frac{f(x + h) - f(x)}{h}$$ with $$h = 0.1$$ and compare it with $$f'(2)$$.</summary>

Here $$f(2) = 2^3 = 8$$ and $$f(2.1) = 2.1^3 = 9.261$$, so the secant slope is $$(9.261 - 8)/0.1 = 12.61$$. The derivative is $$f'(x) = 3x^2$$, so $$f'(2) = 3 \cdot 2^2 = 12$$. Multiplying out $$(x + h)^3$$ shows that the secant slope is exactly $$3x^2 + 3xh + h^2$$. The gap is therefore $$3xh + h^2 = 0.6 + 0.01 = 0.61$$, and it goes to 0 as $$h \to 0$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Same function and point: what does the central difference $$\frac{f(x + h) - f(x - h)}{2h}$$ give with $$h = 0.1$$?</summary>

With $$2.1^3 = 9.261$$ and $$1.9^3 = 6.859$$ you get $$(9.261 - 6.859)/0.2 = 2.402/0.2 = 12.01$$. The error is $$0.01$$, instead of $$0.61$$ for the one-sided slope. The $$h^2$$ terms of the two sides cancel, so the error shrinks like $$h^2$$ rather than $$h$$ ([Checking derivatives numerically](#checking-derivatives-numerically)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Gradient descent reaches a point where $$f'(x) = 0$$. Is it a minimum?</summary>

Not necessarily. A zero slope only says the function is flat there: it can be a minimum, a maximum, a plateau or a flat inflection point, like $$f(x) = x^3$$ at 0. You need more information, such as the values of $$f$$ on both sides of the point, or the second derivative: if $$f'' > 0$$ there, the slope goes from negative to positive, and the point is a minimum.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The sign of the derivative tells you which way is downhill. Why can't you then take one very large step that way and reach the minimum at once?</summary>

The step relies on the tangent line, $$f(x + h) \approx f(x) + f'(x)\, h$$, which leaves out an error of about $$\tfrac12 f''(x)\, h^2$$. For a small $$h$$ this error is much smaller than $$f'(x)\, h$$. For a large $$h$$ it can be as big as the loss itself. The step may then jump past the minimum and end at a higher loss than before (see [One step of learning](#one-step-of-learning)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A neuron passes its sum $$z$$ through the sigmoid and outputs $$\sigma(z) = 0.9$$. Another outputs $$0.999$$. What is $$\sigma'(z)$$ for each, and what does that mean for learning?</summary>

With $$\sigma' = \sigma(1 - \sigma)$$: $$0.9 \cdot 0.1 = 0.09$$ and $$0.999 \cdot 0.001 \approx 0.001$$, against the maximum of 0.25 at $$\sigma = 0.5$$. Training steps are proportional to this slope. The second neuron is saturated, its slope is about 90 times smaller than that of the first, and its weights hardly change.

</details>

## Learn more

- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chapter 2 "The paradox of the derivative" and chapter 3 "Derivative formulas through geometry".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5 (Vector Calculus), section 5.1 on differentiation of univariate functions.
- [Dive into Deep Learning](https://d2l.ai/): the preliminaries section "Calculus".
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3 (Gradient-Based Optimization) for the one-variable picture of descent.
