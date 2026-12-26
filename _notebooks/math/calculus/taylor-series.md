---
title: Taylor Series
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 5
tags: [calculus]
aliases: [Taylor Expansion]
---
> **Why it matters.** Near any point, a smooth function looks like a polynomial: a constant, then a line (the gradient), then a parabola (the curvature). Almost every argument about why an optimizer works, which learning rate is safe, or why Newton's method converges so fast is an argument about the first two or three terms of this polynomial.

**Builds on:** [[Derivatives]] · [[Partial Derivatives and Gradients]] · [[Jacobian, Hessian and Matrix Calculus]]<br>**Leads to:** [[Gradient Descent]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

## A polynomial that copies the function at one point

How would you compute $$e^{0.1}$$ with only multiplication and addition? You know everything about $$e^x$$ at $$x = 0$$: its value is 1, and so is every derivative. So look for a polynomial $$p(h) = c_0 + c_1 h + c_2 h^2 + \dots$$ that agrees with the function at $$0$$ in value, slope, curvature, and so on.

The trick is that each coefficient controls exactly one derivative at $$h = 0$$. Differentiate $$h^k$$ exactly $$k$$ times and you get the constant $$k!$$; differentiate it fewer times and a power of $$h$$ survives, which is $$0$$ at $$h = 0$$; differentiate it more times and you get $$0$$. So

$$
p^{(k)}(0) = k!\, c_k .
$$

Asking $$p^{(k)}(0) = f^{(k)}(a)$$ for the function $$f$$ around a point $$a$$ fixes $$c_k = f^{(k)}(a)/k!$$. This is the **Taylor series** of $$f$$ around $$a$$:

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

The first-order approximation is the flat line $$1$$: the slope at the top of the hill is zero. The second-order term adds the downward bend, and the fourth-order term corrects the parabola as it falls too fast.

<figure class="nb-fig">
<svg viewBox="0 0 560 300" width="560" role="img" aria-label="cos x and its Taylor polynomials of order 1, 2 and 4 around 0">
<defs><clipPath id="taylor-clip"><rect x="40" y="20" width="500" height="240"/></clipPath></defs>
<line class="grid" x1="40.0" y1="20" x2="40.0" y2="260"/>
<line class="grid" x1="102.5" y1="20" x2="102.5" y2="260"/>
<line class="grid" x1="165.0" y1="20" x2="165.0" y2="260"/>
<line class="grid" x1="227.5" y1="20" x2="227.5" y2="260"/>
<line class="grid" x1="290.0" y1="20" x2="290.0" y2="260"/>
<line class="grid" x1="352.5" y1="20" x2="352.5" y2="260"/>
<line class="grid" x1="415.0" y1="20" x2="415.0" y2="260"/>
<line class="grid" x1="477.5" y1="20" x2="477.5" y2="260"/>
<line class="grid" x1="540.0" y1="20" x2="540.0" y2="260"/>
<line class="grid" x1="40" y1="247.4" x2="540" y2="247.4"/>
<line class="grid" x1="40" y1="184.2" x2="540" y2="184.2"/>
<line class="grid" x1="40" y1="121.1" x2="540" y2="121.1"/>
<line class="grid" x1="40" y1="57.9" x2="540" y2="57.9"/>
<line class="ax" x1="40" y1="121.1" x2="540" y2="121.1"/>
<line class="ax" x1="290.0" y1="20" x2="290.0" y2="260"/>
<text class="ts tc" x="40.0" y="135.1">-4</text>
<text class="ts tc" x="165.0" y="135.1">-2</text>
<text class="ts tc" x="415.0" y="135.1">2</text>
<text class="ts tc" x="540.0" y="135.1">4</text>
<text class="ts" x="278.0" y="51.9">1</text>
<g clip-path="url(#taylor-clip)">
<path class="c2 thick dash" d="M40.0,57.9 L46.3,57.9 L52.5,57.9 L58.7,57.9 L65.0,57.9 L71.2,57.9 L77.5,57.9 L83.8,57.9 L90.0,57.9 L96.2,57.9 L102.5,57.9 L108.8,57.9 L115.0,57.9 L121.2,57.9 L127.5,57.9 L133.8,57.9 L140.0,57.9 L146.2,57.9 L152.5,57.9 L158.8,57.9 L165.0,57.9 L171.2,57.9 L177.5,57.9 L183.8,57.9 L190.0,57.9 L196.2,57.9 L202.5,57.9 L208.8,57.9 L215.0,57.9 L221.3,57.9 L227.5,57.9 L233.8,57.9 L240.0,57.9 L246.3,57.9 L252.5,57.9 L258.8,57.9 L265.0,57.9 L271.2,57.9 L277.5,57.9 L283.8,57.9 L290.0,57.9 L296.3,57.9 L302.5,57.9 L308.8,57.9 L315.0,57.9 L321.2,57.9 L327.5,57.9 L333.8,57.9 L340.0,57.9 L346.2,57.9 L352.5,57.9 L358.8,57.9 L365.0,57.9 L371.3,57.9 L377.5,57.9 L383.8,57.9 L390.0,57.9 L396.2,57.9 L402.5,57.9 L408.8,57.9 L415.0,57.9 L421.3,57.9 L427.5,57.9 L433.8,57.9 L440.0,57.9 L446.2,57.9 L452.5,57.9 L458.8,57.9 L465.0,57.9 L471.2,57.9 L477.5,57.9 L483.8,57.9 L490.0,57.9 L496.3,57.9 L502.5,57.9 L508.8,57.9 L515.0,57.9 L521.2,57.9 L527.5,57.9 L533.8,57.9 L540.0,57.9"/>
<path class="c3 thick" d="M127.5,271.4 L133.8,255.3 L140.0,239.8 L146.2,224.9 L152.5,210.7 L158.8,197.2 L165.0,184.2 L171.2,171.9 L177.5,160.2 L183.8,149.2 L190.0,138.7 L196.2,128.9 L202.5,119.8 L208.8,111.3 L215.0,103.4 L221.3,96.1 L227.5,89.5 L233.8,83.5 L240.0,78.1 L246.3,73.4 L252.5,69.3 L258.8,65.8 L265.0,62.9 L271.2,60.7 L277.5,59.2 L283.8,58.2 L290.0,57.9 L296.3,58.2 L302.5,59.2 L308.8,60.7 L315.0,62.9 L321.2,65.8 L327.5,69.3 L333.8,73.4 L340.0,78.1 L346.2,83.5 L352.5,89.5 L358.8,96.1 L365.0,103.4 L371.3,111.3 L377.5,119.8 L383.8,128.9 L390.0,138.7 L396.2,149.2 L402.5,160.2 L408.8,171.9 L415.0,184.2 L421.3,197.2 L427.5,210.7 L433.8,224.9 L440.0,239.8 L446.2,255.3 L452.5,271.4"/>
<path class="c1 thick" d="M65.0,25.2 L71.2,49.8 L77.5,71.3 L83.8,89.7 L90.0,105.3 L96.2,118.3 L102.5,128.9 L108.8,137.3 L115.0,143.7 L121.2,148.3 L127.5,151.1 L133.8,152.5 L140.0,152.5 L146.2,151.3 L152.5,149.1 L158.8,146.0 L165.0,142.1 L171.2,137.6 L177.5,132.6 L183.8,127.2 L190.0,121.5 L196.2,115.6 L202.5,109.7 L208.8,103.7 L215.0,97.9 L221.3,92.3 L227.5,86.8 L233.8,81.7 L240.0,77.0 L246.3,72.7 L252.5,68.9 L258.8,65.6 L265.0,62.9 L271.2,60.7 L277.5,59.2 L283.8,58.2 L290.0,57.9 L296.3,58.2 L302.5,59.2 L308.8,60.7 L315.0,62.9 L321.2,65.6 L327.5,68.9 L333.8,72.7 L340.0,77.0 L346.2,81.7 L352.5,86.8 L358.8,92.3 L365.0,97.9 L371.3,103.7 L377.5,109.7 L383.8,115.6 L390.0,121.5 L396.2,127.2 L402.5,132.6 L408.8,137.6 L415.0,142.1 L421.3,146.0 L427.5,149.1 L433.8,151.3 L440.0,152.5 L446.2,152.5 L452.5,151.1 L458.8,148.3 L465.0,143.7 L471.2,137.3 L477.5,128.9 L483.8,118.3 L490.0,105.3 L496.3,89.7 L502.5,71.3 L508.8,49.8 L515.0,25.2"/>
<path class="ax thick" d="M40.0,162.3 L46.3,166.9 L52.5,171.0 L58.7,174.6 L65.0,177.7 L71.2,180.2 L77.5,182.1 L83.8,183.4 L90.0,184.1 L96.2,184.2 L102.5,183.6 L108.8,182.4 L115.0,180.6 L121.2,178.2 L127.5,175.2 L133.8,171.7 L140.0,167.6 L146.2,163.1 L152.5,158.2 L158.8,152.9 L165.0,147.3 L171.2,141.5 L177.5,135.4 L183.8,129.2 L190.0,122.9 L196.2,116.6 L202.5,110.3 L208.8,104.2 L215.0,98.2 L221.3,92.4 L227.5,86.9 L233.8,81.8 L240.0,77.1 L246.3,72.7 L252.5,68.9 L258.8,65.6 L265.0,62.9 L271.2,60.7 L277.5,59.2 L283.8,58.2 L290.0,57.9 L296.3,58.2 L302.5,59.2 L308.8,60.7 L315.0,62.9 L321.2,65.6 L327.5,68.9 L333.8,72.7 L340.0,77.1 L346.2,81.8 L352.5,86.9 L358.8,92.4 L365.0,98.2 L371.3,104.2 L377.5,110.3 L383.8,116.6 L390.0,122.9 L396.2,129.2 L402.5,135.4 L408.8,141.5 L415.0,147.3 L421.3,152.9 L427.5,158.2 L433.8,163.1 L440.0,167.6 L446.2,171.7 L452.5,175.2 L458.8,178.2 L465.0,180.6 L471.2,182.4 L477.5,183.6 L483.8,184.2 L490.0,184.1 L496.3,183.4 L502.5,182.1 L508.8,180.2 L515.0,177.7 L521.2,174.6 L527.5,171.0 L533.8,166.9 L540.0,162.3"/>
</g>
<circle class="f2" cx="290.0" cy="57.9" r="4"/>
<rect class="fb" x="184" y="185" width="216" height="72"/>
<line class="ax thick" x1="190" y1="195" x2="214" y2="195"/><text class="t" x="220" y="199">cos x</text>
<line class="c2 thick dash" x1="190" y1="213" x2="214" y2="213"/><text class="t" x="220" y="217">order 1: 1</text>
<line class="c3 thick" x1="190" y1="231" x2="214" y2="231"/><text class="t" x="220" y="235">order 2: 1 − x²/2</text>
<line class="c1 thick" x1="190" y1="249" x2="214" y2="249"/><text class="t" x="220" y="253">order 4: 1 − x²/2 + x⁴/24</text>
</svg>
<figcaption>Figure 1. cos x (black) and its Taylor polynomials around 0 (orange dot). Order 1 is flat, because the slope at a maximum is zero. Order 2, the parabola 1 − x²/2, is good for x between −1 and 1 (0.5 against cos 1 = 0.540). Order 4 stays close out to x = ±2 (−0.333 against cos 2 = −0.416) and then shoots up. More terms buy a wider window.</figcaption>
</figure>

## How many terms do you need?

The error after the order-$$n$$ term has a clean form (Lagrange's remainder): for some point $$\xi$$ between $$a$$ and $$a + h$$,

$$
f(a + h) - \sum_{k=0}^{n} \frac{f^{(k)}(a)}{k!}\, h^k = \frac{f^{(n+1)}(\xi)}{(n+1)!}\, h^{n+1} .
$$

So the error is roughly the first term you dropped. Two examples make this concrete.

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

But this series has a **radius of convergence** of 1. At $$x = 1.5$$ the partial sums go $$1.5, 0.375, 1.5, 0.23, 1.75, -0.15, 2.30, \dots$$ and swing wider forever, while $$\ln 2.5 = 0.916$$. The function is perfectly smooth at $$1.5$$; the series fails because $$\ln(1 + x)$$ blows up at $$x = -1$$, at distance 1 from the expansion point. A Taylor approximation is a local statement, and "local" has a size.

Figure 2 computes both effects: the partial sums of $$\ln(1 + x)$$ on either side of the radius, and the error of the polynomials for $$e^h$$ as the step $$h$$ shrinks. Its third panel anticipates the gradient-descent section below.

<figure class="nb-fig">
<img src="/assets/img/notebook/taylor-series-convergence.png" alt="Three panels. a: ln(1 + x) in black with its Taylor polynomials of order 2, 5, 10 and 25 around 0; all hug the curve between −1 and 1, and beyond the dashed line at x = 1 the higher orders shoot off upward or downward. b: log–log plot of the error of the order-1 to order-4 polynomials of e to the h against h from 0.001 to 1; four straight lines of slope 2, 3, 4 and 5, with dots at h = 0.1. c: a logistic-regression loss on penguin data along the negative gradient as a function of the learning rate, in black, with the order-1 tangent line falling straight down and the order-2 parabola almost on top of the true curve; dotted lines mark the parabola's minimum η* and twice it, where the loss is back near its starting value." loading="lazy">
<figcaption>Figure 2. Taylor polynomials computed end to end. (a) Inside the radius of convergence, adding terms helps: at x = 0.5 the order-25 polynomial is off by 4·10⁻¹⁰. Beyond x = 1 adding terms makes things worse, since every order swings away from ln(1 + x) in its own direction. (b) For e^h the order-n error falls like h^(n+1), a straight line of slope n + 1 on log–log axes; the dots at h = 0.1 are the errors in the table (5.2·10⁻³, 1.7·10⁻⁴, 4.3·10⁻⁶, 8.5·10⁻⁸). (c) A real, non-quadratic loss: logistic regression predicting sex from standardized body mass and bill depth for 333 penguins, from a starting point away from the optimum, walked along −g. The order-2 model puts the best step at η* = ‖g‖²/(gᵀHg) = 8.6, where the true loss falls from 0.574 to 0.249 (the model predicts 0.242). At 2η* the loss is back up to 0.542, close to where it started, as the parabola predicts.
<span class="nb-credit">Data (c): Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook (computed).</span></figcaption>
</figure>

## Many variables: gradient and Hessian

A loss depends on millions of parameters, so we need the expansion of $$f(\mathbf{x} + \mathbf{h})$$ for vectors. The cleanest route reduces it to one variable. Walk along the straight line from $$\mathbf{x}$$ in direction $$\mathbf{h}$$ and record the height:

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

Plug them into the one-variable series $$g(1) \approx g(0) + g'(0) + \tfrac12 g''(0)$$:

$$
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h} + \frac12\, \mathbf{h}^\top H(\mathbf{x})\, \mathbf{h} .
$$

The [[Gradient]] $$\nabla f$$ plays the role of $$f'$$: a dot product with the step gives the linear change. The [[Hessian]] $$H$$, the matrix of second partial derivatives, plays the role of $$f''$$: the quadratic form $$\mathbf{h}^\top H \mathbf{h}$$ is the curvature along $$\mathbf{h}$$, times $$\lVert \mathbf{h} \rVert^2$$.

**A check with log-sum-exp.** Take $$f(\mathbf{x}) = \log(e^{x_1} + e^{x_2})$$, the smooth max behind [[Softmax]], at $$\mathbf{x} = (0, 0)$$. There $$f = \log 2 = 0.6931$$, the gradient is the softmax $$p = (\tfrac12, \tfrac12)$$, and the Hessian is $$\operatorname{diag}(p) - p\,p^\top$$, whose entries are $$\pm\tfrac14$$. For the step $$\mathbf{h} = (0.2, -0.1)$$:

1. Linear term: $$p^\top \mathbf{h} = 0.1 - 0.05 = 0.05$$, so order 1 gives $$0.7431$$.
2. Quadratic term: $$\mathbf{h}^\top H \mathbf{h} = \tfrac14 (h_1 - h_2)^2 = \tfrac14 \cdot 0.09 = 0.0225$$; half of it is $$0.01125$$, so order 2 gives $$0.75440$$.
3. Exact: $$\log(e^{0.2} + e^{-0.1}) = 0.75436$$.

The linear guess is off by $$0.011$$, the quadratic one by $$0.00004$$.

## Why gradient descent works, and how far it may step

[[Gradient Descent]] moves from $$\theta$$ to $$\theta - \eta g$$, where $$g = \nabla L(\theta)$$ and $$\eta > 0$$ is the learning rate. Put $$\mathbf{h} = -\eta g$$ in the expansion, first to order 1:

$$
L(\theta - \eta g) \approx L(\theta) - \eta\, g^\top g = L(\theta) - \eta\, \lVert g \rVert^2 .
$$

The change is negative whenever $$g \neq 0$$. So a small enough step against the gradient always lowers the loss. "Small enough" is exactly the condition for dropping the quadratic term. Keep it:

$$
L(\theta - \eta g) \approx L(\theta) - \eta\, \lVert g \rVert^2 + \frac{\eta^2}{2}\, g^\top H g .
$$

This is a parabola in $$\eta$$. The linear part pulls the loss down, the quadratic part (if $$g^\top H g > 0$$) pushes it back up. Read off three facts:

- The best step along $$-g$$ minimizes the parabola: $$\eta^\ast = \lVert g \rVert^2 / (g^\top H g)$$.
- The loss goes *up* once $$\eta > 2\lVert g \rVert^2 / (g^\top H g)$$, twice the best step.
- Because $$g^\top H g \le \lambda_{\max} \lVert g \rVert^2$$ (the largest [[Eigenvalues|eigenvalue]] of $$H$$ bounds the curvature in every direction), any $$\eta < 2/\lambda_{\max}$$ is safe in every direction.

Figure 2c shows the parabola on a real logistic-regression loss: it tracks the true loss closely from $$\eta = 0$$ to past $$2\eta^\ast$$.

On a quadratic loss the expansion is exact, and the last point is the familiar rule $$\eta < 2/\lambda_{\max}$$. For $$L(w) = (w - 3)^2$$ the curvature is $$2$$, so any $$\eta$$ below $$1$$ converges and $$\eta = 0.5$$ lands on the minimum in one step, as [[Gradient Descent]] shows. On a non-quadratic loss the same reasoning holds as long as the curvature stays bounded, which is the descent lemma in that note. The ratio $$\lambda_{\max} / \lambda_{\min}$$, the condition number, then decides how slowly the flat directions converge; [[Momentum and Adam]] are attempts to fix that.

## Newton's method: jump to the bottom of the parabola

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

On an exactly quadratic loss Newton lands on the minimum in one step, whatever the condition number, because it rescales every eigen-direction of $$H$$ by its own curvature. Three things stand in the way for deep learning:

- **Cost.** $$H$$ has $$n^2$$ entries and solving with it costs about $$n^3$$ operations; for $$n = 10^9$$ parameters that is out of reach ([[Jacobian, Hessian and Matrix Calculus]]).
- **Non-convexity.** Newton jumps to the stationary point of the quadratic model, which is a maximum or saddle when $$H$$ has negative eigenvalues. In a neural network it would happily walk to saddle points.
- **Noise.** With [[Stochastic Gradient Descent|mini-batches]], both $$\nabla f$$ and $$H$$ are noisy estimates, and $$H^{-1}$$ amplifies the noise in low-curvature directions.

What survives are cheap stand-ins: quasi-Newton methods such as L-BFGS build a low-rank curvature estimate from recent gradients, and Adam divides each coordinate by a running scale of its gradients, a diagonal and very rough relative of $$H^{-1}$$. In between sit K-FAC ([Martens and Grosse, 2015](https://arxiv.org/abs/1503.05671)) and Shampoo ([Gupta et al., 2018](https://arxiv.org/abs/1802.09568)): for each $$m \times n$$ weight matrix they rescale the gradient with two small matrices, one $$m \times m$$ and one $$n \times n$$, instead of one $$mn \times mn$$ matrix.

## Other places the expansion appears

The same "keep two terms" move shows up all over ML.

- **Propagating uncertainty (the delta method).** If $$X$$ has mean $$\mu$$ and small spread, $$f(X) \approx f(\mu) + f'(\mu)(X - \mu)$$, so $$\mathrm{Var}[f(X)] \approx f'(\mu)^2\, \mathrm{Var}[X]$$ ([[Expectation and Variance]]). For $$X$$ with mean 10 and standard deviation 1, $$\ln X$$ has standard deviation about $$1/10 = 0.1$$.
- **KL divergence is locally quadratic.** Expanding $$\mathrm{KL}(p_\theta \,\Vert\, p_{\theta + \delta})$$ to second order in $$\delta$$ gives $$\tfrac12\, \delta^\top F \delta$$, where $$F$$ is the Fisher information matrix (the zeroth- and first-order terms vanish because KL is 0 and minimal at $$\delta = 0$$). For a coin with $$p = 0.5$$, $$F = 1/(p(1 - p)) = 4$$, so moving to $$p = 0.6$$ costs about $$\tfrac12 \cdot 4 \cdot 0.1^2 = 0.020$$ nats; the exact value is $$0.0204$$. This is the basis of natural-gradient methods and of trust regions in [[Policy Gradients]] ([[Cross-Entropy and KL Divergence]]).
- **Linearizing a network.** A network $$f(x; \theta)$$ expanded to first order in its weights around $$\theta_0$$ is linear in $$\theta - \theta_0$$. When very wide networks barely move their weights during training, this linear model describes training well (the neural tangent kernel view); real networks usually move far enough that it breaks down.
- **Where it fails.** ReLU networks are only piecewise smooth, so the expansion holds within one linear region, and the loss of a deep network can change curvature within a single step. Learning-rate warmup and gradient clipping are practical admissions that the quadratic model is trustworthy only in a small neighbourhood.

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
