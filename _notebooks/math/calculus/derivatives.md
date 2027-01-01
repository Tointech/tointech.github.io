---
title: Derivatives
updated: 2027-01-01
order: 1
tags: [calculus]
aliases: [Derivative]
---

> **Why it matters.** Training a model means nudging its parameters so the loss goes down. The derivative tells you, for a tiny nudge, how much the loss changes and in which direction, so you know which way to move. Optimizers in deep learning use the derivative, or its many-variable version, the gradient.

**Builds on:** school algebra only — the calculus chapter starts here<br>**Leads to:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Taylor Series]] · [[Gradient Descent]]
{: .nb-path}

## Zoom in until the curve is straight

Zoom in far enough on a smooth curve and it looks like a straight line. The **derivative** at a point is the slope of that line: "if I move $$x$$ right by a tiny amount, the output moves by (slope) × (that amount)".

- Positive slope: the function is going up. To decrease it, move left.
- Negative slope: the function is going down. To decrease it, move right.
- Zero slope: a flat spot. It may be a minimum, a maximum or a plateau. It is not always a minimum: $$f(x) = x^3$$ has $$f'(0) = 0$$ at a flat inflection point.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/derivatives.svg" alt="" width="120" height="84">
<div markdown="1">

**Two points, moving closer.** Draw a line through two points of the curve $$y = x^2$$. Now slide the second point toward the first one. Does the slope of the line run away, jump around, or settle on one number?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="derivative" data-config='{"f":"x2","x":1,"h":1}'></div>
<figcaption>Press Play: h shrinks from 1 to almost 0. The orange line through the two points starts with slope (4 − 1)/1 = 3 and turns into the green tangent of slope 2. You can also drag either point.</figcaption>
</figure>

What to notice:

- **The slope settles.** 3, then 2.1, then 2.01, and it never goes below 2.
- **The two lines merge.** When the points almost touch, the orange line and the green one look the same.
- **It works from the other side too.** Drag h to a small negative number: the slope comes up to 2 from below.

Figure 1 shows the zoom on a function that is anything but simple at first sight.

<figure class="nb-fig">
<img src="/assets/img/notebook/derivatives-zoom-to-a-line.png" alt="Three line plots of f(x) = sin(x to the power x). Left, x from 0 to 3: the curve oscillates faster and faster between −1 and 1. Middle, x from 1.75 to 2.25: a single smooth dip down to −1 near x = 2.1. Right, x from 2.000 to 2.010: a straight line falling from about −0.757 to −0.80." width="680" loading="lazy">
<figcaption>Figure 1. Zooming in on f(x) = sin(xˣ). (a) On [0, 3] the function oscillates wildly. (b) On [1.75, 2.25] it is a smooth curve. (c) On [2.0, 2.01] it is indistinguishable from a straight line, falling about 0.043 over a width of 0.01: a slope of about −4.3, close to f′(2) ≈ −4.4.
<span class="nb-credit">Source: Zhang, Lipton, Li and Smola (2023), <a href="https://en-v2.d2l.ai/chapter_appendix-mathematics-for-deep-learning/single-variable-calculus.html">Dive into Deep Learning</a>, first edition, Sec. 22.3.1 (three plots placed side by side). CC BY-SA 4.0.</span></figcaption>
</figure>

## The derivative as a limit of secant slopes

The derivative of $$f$$ at $$x$$ is the limit of the slope of a **secant** line through two nearby points:

$$
f'(x) = \frac{df}{dx} = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}.
$$

As $$h$$ shrinks, the secant line turns into the **tangent** line.

The same limit in numbers. For $$f(x) = x^2$$ at $$x = 1$$, compute $$\frac{f(1 + h) - f(1)}{h}$$:

- $$h = 1$$: $$(4 - 1)/1 = 3$$ (the widget's starting secant)
- $$h = 0.1$$: $$(1.21 - 1)/0.1 = 2.1$$
- $$h = 0.01$$: $$(1.0201 - 1)/0.01 = 2.01$$

The values approach $$2$$, and indeed $$f'(x) = 2x$$ gives $$f'(1) = 2$$. (Exactly: $$\frac{(1+h)^2 - 1}{h} = 2 + h$$.)

Not every function has a derivative everywhere. $$\lvert x \rvert$$ and ReLU have a kink at 0. For $$\lvert x \rvert$$ the quotient is $$+1$$ for every $$h > 0$$ and $$-1$$ for every $$h < 0$$ (for ReLU, $$+1$$ and $$0$$), so there is no single limit. In practice frameworks just pick a value (a "subgradient") there.

You can see it in the first figure: pick $$\lvert x \rvert$$, set $$x = 0$$ and compare a small positive h with a small negative one.

## The tangent line as an approximation

Near $$x$$, the function is well described by its tangent line:

$$
f(x + h) \approx f(x) + f'(x)\, h \qquad (\text{small } h).
$$

This "linear approximation" is the single idea behind gradient-based learning. Figure 2 shows how local it is.

<figure class="nb-fig">
<img src="/assets/img/notebook/derivatives-tangent-lines.png" alt="Plot of f(x) = sin x for x from minus pi to pi, with three straight tangent lines. A dashed magenta line touches the curve at its minimum near x = -1.5 and is almost flat. A dash-dotted green line passes through the origin with slope 1. A dotted red line touches the curve near x = 2 with a negative slope. Each line lies on the curve near its touching point and separates from it further away." width="460" loading="lazy">
<figcaption>Figure 2. The sine function (blue) and its tangent lines at x = −1.5, 0 and 2. Each line has the slope f′(x) = cos x at its point and matches the curve closely nearby; a short distance away the curve bends off and the gap grows, roughly with the square of the distance (with its cube for the line at 0, where f″ = 0).
<span class="nb-credit">Source: Zhang, Lipton, Li and Smola (2023), <a href="https://en-v2.d2l.ai/chapter_appendix-mathematics-for-deep-learning/single-variable-calculus.html">Dive into Deep Learning</a>, first edition, Sec. 22.3.2.3, "Linear Approximation". CC BY-SA 4.0.</span></figcaption>
</figure>

### How good is the tangent line?

Very good, as long as the step is small. Halve the step and the error becomes about four times smaller: it behaves like $$h^2$$, while the change itself behaves like $$h$$.

"Approximately" can be made precise, and the precise version is the definition that carries over to many variables. Write the error of the tangent line as

$$
f(x + h) = f(x) + f'(x)\, h + \text{error}(h).
$$

For $$f(x) = x^2$$ the error is exact and easy to see:

$$
(x + h)^2 = x^2 + 2x\, h + h^2 ,
$$

so the tangent term is $$2x\,h$$ and the error is $$h^2$$. Halve the step and the error drops by a factor of 4. In general, for a smooth $$f$$ the error is about $$\tfrac12 f''(x)\, h^2$$ (the next term of the [[Taylor Series]]). The key property: the error shrinks **faster than** $$h$$, i.e. $$\text{error}(h) / h \to 0$$. That is what makes $$f'(x)$$ *the* best slope: any other slope would leave an error proportional to $$h$$.

This has a direct practical meaning. A gradient step trusts the tangent line, and the trust is good only while the $$h^2$$ term is small compared with the $$h$$ term. Large curvature or a large step breaks it, which is why learning rates cannot be arbitrarily big.

### One step of learning

Take a one-parameter loss $$L(w) = (w - 3)^2$$, minimized at $$w = 3$$. Then $$L'(w) = 2(w - 3)$$.

- At $$w = 1$$: $$L(1) = 4$$ and $$L'(1) = -4$$. Negative slope, so increasing $$w$$ lowers the loss.
- Step against the slope with learning rate $$\eta = 0.1$$: $$w \leftarrow 1 - 0.1 \cdot (-4) = 1.4$$.
- New loss: $$L(1.4) = (1.4 - 3)^2 = 2.56$$, down from $$4$$. The linear approximation predicted $$4 + (-4)(0.4) = 2.4$$, which is close because the step was small. The gap $$2.56 - 2.4 = 0.16$$ is exactly the error term $$\tfrac12 L''\, h^2 = \tfrac12 \cdot 2 \cdot 0.4^2$$: a step 5 times larger ($$h = 2$$, $$\eta = 0.5$$) would leave an error of 4, as large as the loss itself.

[[Gradient Descent]] is this step in many dimensions: step against the derivative, repeat.

## Where the derivative rules come from

The rules you need:

- **Power:** $$\frac{d}{dx} x^n = n x^{n-1}$$. **Exponential:** $$\frac{d}{dx} e^x = e^x$$. **Log:** $$\frac{d}{dx} \ln x = 1/x$$.
- **Sum and constant:** $$(a f + b g)' = a f' + b g'$$.
- **Product:** $$(f g)' = f' g + f g'$$.
- **Composition:** $$(f(g(x)))' = f'(g(x))\, g'(x)$$ (the [[Chain Rule]], which has its own note).

Picture the product rule as a rectangle with sides $$f$$ and $$g$$. Make both sides a little longer. The area grows by two thin strips, plus a tiny corner so small that it does not matter. The two strips are the two terms of the rule.

<details class="nb-more" markdown="1">
<summary markdown="span">Where these rules come from</summary>

They follow from the linear approximation: replace every function by its tangent line, multiply out, and keep only the terms proportional to $$h$$. The product rule, for example:

$$
f(x + h)\, g(x + h) \approx \big(f + f' h\big)\big(g + g' h\big)
$$

$$
= f g + (f' g + f g')\, h + f' g'\, h^2 .
$$

The coefficient of $$h$$ is the derivative, $$f'g + fg'$$; the $$h^2$$ term vanishes faster than $$h$$ and drops out. Picture a rectangle with sides $$f$$ and $$g$$: growing both sides adds two thin strips ($$f'h \cdot g$$ and $$f \cdot g'h$$) and a tiny corner rectangle ($$f'g'h^2$$) that does not matter in the limit. The power rule is the same expansion with $$n$$ factors: $$(x + h)^n = x^n + n x^{n-1} h + (\text{terms with } h^2, h^3, \dots)$$.

The exponential and the log need one more fact: $$e^h \approx 1 + h$$ for small $$h$$, the property that makes $$e$$ special. It gives $$e^{x+h} = e^x e^h \approx e^x + e^x h$$, so the derivative of $$e^x$$ is $$e^x$$. For the log, differentiate both sides of $$e^{\ln x} = x$$ with the chain rule: $$e^{\ln x}\, (\ln x)' = 1$$, so $$(\ln x)' = 1/x$$. These two also extend the power rule to any exponent, such as the $$-1$$ in the next example: for $$x > 0$$, $$x^n = e^{n \ln x}$$ has derivative $$e^{n \ln x} \cdot n/x = n x^{n-1}$$.

</details>

### The sigmoid's derivative

The sigmoid squashes any number into the range from 0 to 1. Its slope has a short formula, $$\sigma'(z) = \sigma(z)\,(1 - \sigma(z))$$. It is steepest in the middle, with slope 0.25 at $$z = 0$$, and almost flat far away on both sides. On those flat parts learning slows down.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: can you derive this formula from the rules above?</summary>

Take $$\sigma(z) = 1/(1 + e^{-z}) = (1 + e^{-z})^{-1}$$, the squashing function of [[Logistic Regression]]. Apply the power rule to the outside and the chain rule to the inside ($$\frac{d}{dz} e^{-z} = -e^{-z}$$):

$$
\sigma'(z) = -(1 + e^{-z})^{-2} \cdot (-e^{-z}) = \frac{e^{-z}}{(1 + e^{-z})^2} .
$$

Split the fraction into two factors:

$$
\sigma'(z) = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z)\,\big(1 - \sigma(z)\big),
$$

because $$1 - \sigma(z) = \frac{(1 + e^{-z}) - 1}{1 + e^{-z}} = \frac{e^{-z}}{1 + e^{-z}}$$. The derivative is written in terms of the output, so backpropagation can reuse the value it already computed in the forward pass. At $$z = 0$$: $$\sigma = 0.5$$, so $$\sigma'(0) = 0.25$$. This is the steepest slope it has, since $$s(1 - s)$$ is largest at $$s = 0.5$$. For $$\lvert z \rvert$$ large, $$\sigma$$ is near 0 or 1 and $$\sigma'$$ is near 0: the "saturation" that slows learning, and one reason [[Activation Functions]] like ReLU replaced the sigmoid in hidden layers.

</details>

## Checking derivatives numerically

Suppose you worked out a derivative by hand, or wrote code for it. How do you know it is right? Compare it with a slope you measure directly: change the input by a small $$h$$, see how much the output changes, and divide. This is called a **finite difference**.

The simplest version is the quotient from the start of this note, $$\frac{f(x + h) - f(x)}{h}$$, which steps to one side only. The **central difference** steps to both sides:

$$
\frac{f(x + h) - f(x - h)}{2h} .
$$

Here are both for $$f(x) = x^3$$ at $$x = 1$$, where the true derivative is 3:

| $$h$$ | One-sided | Central |
| --- | --- | --- |
| 0.1 | 3.31 | 3.01 |
| 0.01 | 3.0301 | 3.0001 |

With a step 10 times smaller, the one-sided error becomes about 10 times smaller, but the central error becomes 100 times smaller. The reason is the error term $$\tfrac12 f''(x)\, h^2$$ of the tangent line. It is the same for a step to the right and a step to the left, so it cancels when you subtract the two values. The error that is left shrinks like $$h^2$$ instead of $$h$$. (For $$x^2$$ nothing is left: at $$x = 1$$ with $$h = 0.1$$ you get $$(1.21 - 0.81)/0.2 = 2$$ exactly, while the one-sided quotient gave $$2.1$$.) So use the central difference to check a gradient.

Finite differences have two limits:

- **They are too slow for training.** They need at least one extra evaluation of the function for every parameter, and a model can have millions.
- **$$h$$ must not be too small.** A computer rounds every number. When $$h$$ is tiny, the two function values agree in almost all their digits, and the rounding error is larger than the difference you want to measure.

[[Debugging Training#Checking a gradient by finite differences|Debugging Training]] turns this into a test for layers you write yourself: which $$h$$ to use, and how small the error should be.

## From one variable to millions

- [[Partial Derivatives and Gradients]] take derivatives one variable at a time and collect them into a vector.
- [[Backpropagation]] computes derivatives of the loss with respect to millions of weights using the [[Chain Rule]].
- [[Taylor Series]] extends $$f(x + h) \approx f(x) + f'(x) h$$ with curvature terms.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For $$f(x) = x^3$$ at $$x = 2$$, compute the secant slope $$\frac{f(x + h) - f(x)}{h}$$ with $$h = 0.1$$ and compare it with $$f'(2)$$.</summary>

$$(2.1^3 - 8)/0.1 = (9.261 - 8)/0.1 = 12.61$$, while $$f'(2) = 3 \cdot 2^2 = 12$$. The quotient is exactly $$3x^2 + 3xh + h^2$$, so the gap $$0.61$$ is the error term, which shrinks as $$h \to 0$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Same function and point: what does the central difference $$\frac{f(x + h) - f(x - h)}{2h}$$ give with $$h = 0.1$$?</summary>

$$(9.261 - 6.859)/0.2 = 2.402/0.2 = 12.01$$, an error of $$0.01$$ instead of $$0.61$$. The $$h^2$$ terms of the two sides cancel, so the error shrinks like $$h^2$$ rather than $$h$$, which is why gradient checking uses it ([Checking derivatives numerically](#checking-derivatives-numerically)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Gradient descent reaches a point where $$f'(x) = 0$$. Is it a minimum?</summary>

Not necessarily. A zero slope only says the function is flat there: it can be a minimum, a maximum, a plateau or a flat inflection point, like $$f(x) = x^3$$ at 0. You need more information, such as the sign of $$f''$$ or the values around the point.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The sign of the derivative tells you which way is downhill. Why can't you then take one very large step that way and reach the minimum at once?</summary>

The step trusts the tangent line $$f(x + h) \approx f(x) + f'(x)\, h$$, and the neglected error grows like $$\tfrac12 f''(x)\, h^2$$. For small $$h$$ it is negligible; for large $$h$$ it can be as big as the loss itself, and the step may overshoot and increase the loss (see [One step of learning](#one-step-of-learning)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A sigmoid unit outputs $$\sigma(z) = 0.9$$, and another outputs $$0.999$$. What is $$\sigma'(z)$$ for each, and what does that mean for learning?</summary>

With $$\sigma' = \sigma(1 - \sigma)$$: $$0.9 \cdot 0.1 = 0.09$$ and $$0.999 \cdot 0.001 \approx 0.001$$, against the maximum of 0.25 at $$\sigma = 0.5$$. A saturated unit passes back almost no gradient, so its inputs barely learn.

</details>

## Learn more

- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chapter 2 "The paradox of the derivative" and chapter 3 "Derivative formulas through geometry".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5 (Vector Calculus), section 5.1 on differentiation of univariate functions.
- [Dive into Deep Learning](https://d2l.ai/): the preliminaries section "Calculus".
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3 (Gradient-Based Optimization) for the one-variable picture of descent.
