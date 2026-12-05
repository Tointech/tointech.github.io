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
<svg viewBox="0 0 480 250" width="480" role="img" aria-label="Parabola x squared with its tangent line at x=1 (slope 2) and a secant line (slope 3)">
<line class="ax" x1="12" y1="230" x2="372" y2="230"/>
<line class="ax" x1="60" y1="242" x2="60" y2="30"/>
<text class="ts tc" x="180" y="246">1</text>
<text class="ts tc" x="300" y="246">2</text>
<line class="ax" x1="56" y1="190" x2="60" y2="190"/>
<text class="ts tc" x="50" y="194">1</text>
<line class="ax" x1="56" y1="150" x2="60" y2="150"/>
<text class="ts tc" x="50" y="154">2</text>
<line class="ax" x1="56" y1="110" x2="60" y2="110"/>
<text class="ts tc" x="50" y="114">3</text>
<line class="ax" x1="56" y1="70" x2="60" y2="70"/>
<text class="ts tc" x="50" y="74">4</text>
<path class="c1 thick" d="M18,225.1 L23.2,226.2 L28.4,227.2 L33.6,228.1 L38.7,228.7 L43.9,229.3 L49.1,229.7 L54.3,229.9 L59.5,230 L64.7,229.9 L69.9,229.7 L75.1,229.4 L80.2,228.9 L85.4,228.2 L90.6,227.4 L95.8,226.4 L101,225.3 L106.2,224.1 L111.4,222.7 L116.5,221.1 L121.7,219.4 L126.9,217.6 L132.1,215.6 L137.3,213.4 L142.5,211.1 L147.7,208.7 L152.8,206.1 L158,203.3 L163.2,200.4 L168.4,197.4 L173.6,194.2 L178.8,190.8 L184,187.3 L189.2,183.7 L194.3,179.9 L199.5,175.9 L204.7,171.8 L209.9,167.6 L215.1,163.2 L220.3,158.6 L225.5,154 L230.6,149.1 L235.8,144.1 L241,139 L246.2,133.7 L251.4,128.2 L256.6,122.7 L261.8,116.9 L266.9,111 L272.1,105 L277.3,98.8 L282.5,92.5 L287.7,86 L292.9,79.4 L298.1,72.6 L303.3,65.6 L308.4,58.5 L313.6,51.3 L318.8,43.9 L324,36.4"/>
<path class="c2 thick" d="M96,246 L348,78"/>
<path class="c3 dash" d="M132,238 L330,40"/>
<line class="cm dash" x1="180" y1="190" x2="300" y2="190"/>
<line class="cm dash" x1="300" y1="190" x2="300" y2="70"/>
<text class="ts tc" x="240" y="205">h = 1</text>
<text class="ts" x="306" y="130">f(2) − f(1) = 3</text>
<circle class="f1" cx="180" cy="190" r="4.5"/>
<circle class="f3" cx="300" cy="70" r="4"/>
<text class="f1" x="272" y="81.6" font-size="13" text-anchor="end">f(x) = x²</text>
<text class="f2" x="352" y="82" font-size="12" text-anchor="start">tangent, slope 2</text>
<text class="f3" x="334" y="44" font-size="12" text-anchor="start">secant, slope 3</text>
<text class="ts" x="186" y="208">(1, 1)</text>
</svg>
<figcaption>Figure 1. f(x) = x². The secant through x = 1 and x = 2 has slope (4 − 1)/1 = 3. As the second point slides toward x = 1, the slope approaches the tangent's slope f′(1) = 2.</figcaption>
</figure>

The rules you need (each follows from the limit):

- **Power:** $$\frac{d}{dx} x^n = n x^{n-1}$$. **Exponential:** $$\frac{d}{dx} e^x = e^x$$. **Log:** $$\frac{d}{dx} \ln x = 1/x$$.
- **Sum and constant:** $$(a f + b g)' = a f' + b g'$$.
- **Product:** $$(f g)' = f' g + f g'$$.
- **Composition:** $$(f(g(x)))' = f'(g(x))\, g'(x)$$ — the [[Chain Rule]], important enough for its own note.

## Worked example
**1. The limit, numerically.** For $$f(x) = x^2$$ at $$x = 1$$, compute $$\frac{f(1 + h) - f(1)}{h}$$:

- $$h = 1$$: $$(4 - 1)/1 = 3$$ (the secant in Figure 1)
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
- **Not every function is differentiable everywhere.** $$\lvert x \rvert$$ and ReLU have a kink at 0; in practice frameworks just pick a value (a "subgradient") there.
- **Finite differences are for checking, not training.** They need one extra evaluation per parameter and suffer from round-off when $$h$$ is tiny.

## Learn more
- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chapter 2 "The paradox of the derivative" and chapter 3 "Derivative formulas through geometry".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5 (Vector Calculus), section 5.1 on differentiation of univariate functions.
- [Dive into Deep Learning](https://d2l.ai/): the preliminaries section "Calculus".
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3 (Gradient-Based Optimization) for the one-variable picture of descent.
