---
title: Derivatives
status: leaf
updated: 2026-12-05
order: 1
tags: [calculus]
aliases: [Derivative]
---
> **Why it matters.** Training a model means nudging its parameters so the loss goes down. The derivative tells you, for a tiny nudge, how much the loss changes and in which direction — so it tells you which way to move. Every optimizer in deep learning is built on this one number (and its many-variable version, the gradient).

**Builds on:** school algebra only — the calculus chapter starts here<br>**Leads to:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Taylor Series]] · [[Gradient Descent]]
{: .nb-path}

## Intuition
Zoom in far enough on a smooth curve and it looks like a straight line. The **derivative** at a point is the slope of that line: "if I move $$x$$ right by a tiny amount, the output moves by (slope) × (that amount)".

- Positive slope: the function is going up — to decrease it, move left.
- Negative slope: going down — move right.
- Zero slope: a flat spot — maybe a minimum, maximum or plateau.

## The idea
The derivative of $$f$$ at $$x$$ is the limit of the slope of a **secant** line through two nearby points:

$$
f'(x) = \frac{df}{dx} = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}.
$$

As $$h$$ shrinks, the secant line turns into the **tangent** line. Near $$x$$, the function is well described by that line:

$$
f(x + h) \approx f(x) + f'(x)\, h \qquad (\text{small } h).
$$

This "linear approximation" is the single idea behind gradient-based learning.

<figure class="nb-fig">
<div class="nb-widget" data-widget="derivative" data-config='{"f":"x2","x":1,"h":1}'></div>
<figcaption>Try it: for f(x) = x² at x = 1, the secant to x + h = 2 has slope (4 − 1)/1 = 3. Slide h toward 0 (from either side) and the orange secant turns into the green tangent of slope f′(1) = 2. Then pick |x|, set x = 0 and compare small positive and negative h.</figcaption>
</figure>

The rules you need (each follows from the limit):

- **Power:** $$\frac{d}{dx} x^n = n x^{n-1}$$. **Exponential:** $$\frac{d}{dx} e^x = e^x$$. **Log:** $$\frac{d}{dx} \ln x = 1/x$$.
- **Sum and constant:** $$(a f + b g)' = a f' + b g'$$.
- **Product:** $$(f g)' = f' g + f g'$$.
- **Composition:** $$(f(g(x)))' = f'(g(x))\, g'(x)$$ — the [[Chain Rule]], important enough for its own note.

## Worked example
**1. The limit, numerically.** For $$f(x) = x^2$$ at $$x = 1$$, compute $$\frac{f(1 + h) - f(1)}{h}$$:

- $$h = 1$$: $$(4 - 1)/1 = 3$$ (the widget's starting secant)
- $$h = 0.1$$: $$(1.21 - 1)/0.1 = 2.1$$
- $$h = 0.01$$: $$(1.0201 - 1)/0.01 = 2.01$$

The values approach $$2$$, and indeed $$f'(x) = 2x$$ gives $$f'(1) = 2$$. (Exactly: $$\frac{(1+h)^2 - 1}{h} = 2 + h$$.)

**2. One step of learning.** Take a one-parameter loss $$L(w) = (w - 3)^2$$, minimized at $$w = 3$$. Then $$L'(w) = 2(w - 3)$$.

- At $$w = 1$$: $$L(1) = 4$$ and $$L'(1) = -4$$. Negative slope, so increasing $$w$$ lowers the loss.
- Step against the slope with learning rate $$\eta = 0.1$$: $$w \leftarrow 1 - 0.1 \cdot (-4) = 1.4$$.
- New loss: $$L(1.4) = (1.4 - 3)^2 = 2.56$$, down from $$4$$. The linear approximation predicted $$4 + (-4)(0.4) = 2.4$$ — close, because the step was small.

**3. The sigmoid.** For $$\sigma(z) = 1/(1 + e^{-z})$$ one can show $$\sigma'(z) = \sigma(z)\,(1 - \sigma(z))$$. At $$z = 0$$: $$\sigma = 0.5$$, so $$\sigma'(0) = 0.25$$ — the steepest it ever gets.

## Where it shows up
- [[Gradient Descent]] is example 2 in many dimensions: step against the derivative, repeat.
- [[Partial Derivatives and Gradients]] take derivatives one variable at a time and collect them into a vector.
- [[Backpropagation]] computes derivatives of the loss with respect to millions of weights using the [[Chain Rule]].
- [[Logistic Regression]] and [[Activation Functions]] rely on derivatives like $$\sigma' = \sigma(1 - \sigma)$$; when they are near 0, learning stalls.
- [[Taylor Series]] extends $$f(x + h) \approx f(x) + f'(x) h$$ with curvature terms.

## Pitfalls
- **Zero derivative does not mean minimum.** $$f(x) = x^3$$ has $$f'(0) = 0$$ at a flat inflection point.
- **Not every function is differentiable everywhere.** $$\lvert x \rvert$$ and ReLU have a kink at 0: the quotient is $$+1$$ for every $$h > 0$$ and $$-1$$ for every $$h < 0$$, so there is no single limit. In practice frameworks just pick a value (a "subgradient") there.
- **Finite differences are for checking, not training.** They need one extra evaluation per parameter and suffer from round-off when $$h$$ is tiny.

## Learn more
- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chapter 2 "The paradox of the derivative" and chapter 3 "Derivative formulas through geometry".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5 (Vector Calculus), section 5.1 on differentiation of univariate functions.
- [Dive into Deep Learning](https://d2l.ai/): the preliminaries section "Calculus".
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3 (Gradient-Based Optimization) for the one-variable picture of descent.
