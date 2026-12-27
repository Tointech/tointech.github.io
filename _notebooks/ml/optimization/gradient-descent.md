---
title: Gradient Descent
updated: 2026-12-27
order: 2
tags: [optimization]
aliases: [GD]
---

> **Why it matters.** Training a model means finding parameters that make a loss small, and for almost every interesting model there is no formula for the answer. Gradient descent is the universal fallback: start somewhere, compute which way is downhill, take a small step, repeat. Every neural network you will meet is trained by some version of it.

**Builds on:** [[Derivatives]] · [[Gradients]] · [[Loss Functions]] · [[Linear Regression]]<br>**Leads to:** [[Stochastic Gradient Descent]] · [[Momentum and Adam]] · [[Convexity]] · [[Backpropagation]]
{: .nb-path}

## Walking downhill

You are standing on a foggy hillside and want to reach the valley floor. You cannot see the valley, but you can feel the slope under your feet. The sensible plan: face the steepest downhill direction, take a step, feel the slope again, repeat.

The loss $$L(\theta)$$ is the height of the hill, the parameters $$\theta$$ are your position, and the [[Gradient]] $$\nabla_\theta L$$ points straight *uphill*. So you step in the direction $$-\nabla_\theta L$$. The only real decision is the **step size**: tiny steps waste time, huge steps overshoot the valley and land higher up on the other side.

In the valley below, a step size of 0.1 is slow and 0.5 lands exactly on the lowest point. What will 0.9 do: climb out of the valley, or still get there?

<figure class="nb-fig">
<div class="nb-widget" data-widget="valley" data-config='{"lr":0.1}'></div>
<figcaption>A ball in the valley L(w) = (w − 3)², starting at w = 0. Each step is the step size times the slope under the ball. Pick a step size, then press ▶.</figcaption>
</figure>

What to notice:

- The steps get shorter by themselves near the bottom, because the slope gets flatter. Nobody has to slow the ball down.
- At 0.9 the ball jumps over the lowest point every time and still gets there. After each step it is exactly as high as with 0.1.
- At 1.1 every jump lands higher than the last one. Above 1 this valley cannot be descended at all.

Repeat until the loss stops improving:

$$
\theta_{t+1} = \theta_t - \eta \, \nabla_\theta L(\theta_t)
$$

- $$\theta_t$$: all parameters after $$t$$ steps (a vector, possibly with billions of entries).
- $$\nabla_\theta L(\theta_t)$$: the gradient, one partial derivative per parameter.
- $$\eta > 0$$: the **learning rate** (step size), the most important hyperparameter in deep learning.

The algorithm in full:

1. Initialize $$\theta_0$$ (randomly for neural networks, zeros are fine for linear models).
2. For $$t = 0, 1, 2, \dots$$: compute $$g_t = \nabla_\theta L(\theta_t)$$ and set $$\theta_{t+1} = \theta_t - \eta g_t$$.
3. Stop when $$\lVert g_t \rVert$$ is tiny, the validation loss stops improving, or the compute budget runs out.

## Why a small step always helps

Look closely enough at any smooth hill and it looks like a straight slope. On a straight slope, a step downhill always takes you lower. So as long as the step is small enough for the hill to look straight, the loss must go down.

A first-order [[Taylor Expansion]] around $$\theta$$ with step $$-\eta g$$, where $$g = \nabla_\theta L(\theta)$$, gives

$$
L(\theta - \eta g) \approx L(\theta) - \eta \, g^\top g = L(\theta) - \eta \lVert g \rVert^2 ,
$$

which is smaller than $$L(\theta)$$ whenever $$g \neq 0$$ and $$\eta$$ is small enough for the linear approximation to hold. By Cauchy–Schwarz (see [[Dot Product and Norms]]), $$-g$$ is the direction in which a unit step decreases $$L$$ the fastest.

## How big can the step be?

Take a 1-D quadratic $$L(w) = \tfrac{a}{2} w^2$$ with curvature $$a > 0$$. The update is $$w \leftarrow w - \eta a w = (1 - \eta a)\, w$$, so the error is multiplied by $$1 - \eta a$$ every step:

- $$0 < \eta < 1/a$$: shrinks smoothly; $$\eta = 1/a$$: lands exactly on the minimum in one step;
- $$1/a < \eta < 2/a$$: overshoots and oscillates, but still converges;
- $$\eta > 2/a$$: the error grows every step, so GD **diverges**.

### Three step sizes on (w − 3)²

Minimize $$L(w) = (w - 3)^2$$ starting from $$w_0 = 0$$. The derivative is $$L'(w) = 2(w - 3)$$, so the update is $$w \leftarrow w - 2\eta (w - 3)$$. The curvature is $$a = 2$$, so we expect convergence for $$\eta < 2/a = 1$$.

**η = 0.1** (the distance to 3 is multiplied by $$1 - 2\eta = 0.8$$ each step):

| step $$t$$ | $$w_t$$ | gradient $$2(w_t - 3)$$ | loss $$L(w_t)$$ |
|---|---|---|---|
| 0 | 0 | −6 | 9 |
| 1 | 0 − 0.1·(−6) = 0.6 | −4.8 | 5.76 |
| 2 | 0.6 + 0.48 = 1.08 | −3.84 | 3.6864 |
| 3 | 1.464 | −3.072 | 2.3593 |
| 4 | 1.7712 | −2.4576 | 1.5099 |

Each step removes the same fraction of the remaining error: $$3 - w_t = 3 \cdot 0.8^t$$, so the loss falls by a factor $$0.64$$ per step.

**η = 0.5** gives factor $$1 - 2 \cdot 0.5 = 0$$: one step from 0 lands on $$w_1 = 0 + 0.5 \cdot 6 = 3$$ exactly.

**η = 1.1** gives factor $$1 - 2.2 = -1.2$$: $$w$$ goes $$0 \to 6.6 \to -1.32 \to 8.184 \to -3.22$$, and the loss goes $$9 \to 12.96 \to 18.66 \to 26.87 \to 38.70$$. Too large a step makes things worse every time.

## Narrow valleys: one eigen-direction at a time

Near a minimum $$\theta^\ast$$ where every Hessian eigenvalue is positive, a smooth loss looks like a quadratic bowl (second-order [[Taylor Expansion]]), so the quadratic case tells us how GD behaves there. (Along a direction with eigenvalue 0 the higher-order terms decide, and GD can be much slower.) Take

$$
L(\theta) = \tfrac12 (\theta - \theta^\ast)^\top A\, (\theta - \theta^\ast),
$$

where $$A$$ is the [[Hessian]], symmetric with positive [[Eigenvalues]] $$\lambda_1 \ge \dots \ge \lambda_d > 0$$. The gradient is $$A(\theta - \theta^\ast)$$.

The bowl can be cut along its own axes, the eigenvectors of $$A$$, and along each axis gradient descent behaves exactly like the 1-D valley above. In direction $$i$$, every step multiplies the remaining distance by $$1 - \eta\lambda_i$$.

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

**Stability.** Every factor must have $$\lvert 1 - \eta\lambda_i \rvert < 1$$, and the strictest one is the steepest direction:

$$
0 < \eta < \frac{2}{\lambda_{\max}}.
$$

**Speed.** The slowest coordinate sets the pace. With rate $$\rho(\eta) = \max_i \lvert 1 - \eta\lambda_i \rvert$$, only the two extremes matter: $$1 - \eta\lambda_{\min}$$ (the flattest direction, too slow if $$\eta$$ is small) and $$\eta\lambda_{\max} - 1$$ (the steepest, overshooting if $$\eta$$ is large). The best $$\eta$$ balances them:

$$
1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1 \quad\Longrightarrow\quad \eta^\ast = \frac{2}{\lambda_{\min} + \lambda_{\max}}, \qquad \rho^\ast = \frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}} = \frac{\kappa - 1}{\kappa + 1},
$$

where $$\kappa = \lambda_{\max} / \lambda_{\min}$$ is the **condition number**. In Figure 1, $$\lambda = 1$$ and $$10$$, so $$\eta^\ast = 2/11 = 0.18$$ and the error shrinks by $$\rho^\ast = 9/11 = 0.82$$ per step. To shrink the error 1000-fold takes about 34 steps at $$\kappa = 10$$, about 345 at $$\kappa = 100$$, and about 3,450 at $$\kappa = 1000$$: the number of steps grows in proportion to $$\kappa$$. Long, narrow valleys are slow because one learning rate must serve every direction. Feature scaling, preconditioning (Adam's per-parameter step sizes) and [[Momentum and Adam|momentum]] all attack $$\kappa$$.

<figure class="nb-fig">
<svg viewBox="0 0 600 240" width="600" role="img" aria-label="Gradient descent paths on elongated elliptical contours for a small and a large learning rate">
<ellipse class="cm thin" cx="300.0" cy="120.0" rx="28.0" ry="8.9"/>
<ellipse class="cm thin" cx="300.0" cy="120.0" rx="56.0" ry="17.7"/>
<ellipse class="cm thin" cx="300.0" cy="120.0" rx="88.5" ry="28.0"/>
<ellipse class="cm thin" cx="300.0" cy="120.0" rx="137.2" ry="43.4"/>
<ellipse class="cm thin" cx="300.0" cy="120.0" rx="194.0" ry="61.3"/>
<ellipse class="cm thin" cx="300.0" cy="120.0" rx="250.4" ry="79.2"/>
<path class="c1 thick" d="M62.0,50.0 L69.1,71.0 L76.1,85.7 L82.8,96.0 L89.3,103.2 L95.6,108.2 L101.8,111.8 L107.7,114.2 L113.5,116.0 L119.1,117.2 L124.5,118.0 L129.8,118.6 L134.9,119.0 L139.8,119.3 L144.6,119.5 L149.3,119.7 L153.8,119.8 L158.2,119.8 L162.4,119.9 L166.6,119.9 L170.6,119.9 L174.5,120.0 L178.2,120.0 L181.9,120.0 L185.4,120.0 L188.9,120.0 L192.2,120.0 L195.4,120.0 L198.6,120.0 L201.6,120.0 L204.6,120.0 L207.4,120.0 L210.2,120.0 L212.9,120.0 L215.5,120.0 L218.0,120.0 L220.5,120.0 L222.9,120.0 L225.2,120.0 L227.4,120.0 L229.6,120.0"/>
<circle class="f1" cx="62.0" cy="50.0" r="2.4"/>
<circle class="f1" cx="69.1" cy="71.0" r="2.4"/>
<circle class="f1" cx="76.1" cy="85.7" r="2.4"/>
<circle class="f1" cx="82.8" cy="96.0" r="2.4"/>
<circle class="f1" cx="89.3" cy="103.2" r="2.4"/>
<circle class="f1" cx="95.6" cy="108.2" r="2.4"/>
<circle class="f1" cx="101.8" cy="111.8" r="2.4"/>
<circle class="f1" cx="107.7" cy="114.2" r="2.4"/>
<circle class="f1" cx="113.5" cy="116.0" r="2.4"/>
<circle class="f1" cx="119.1" cy="117.2" r="2.4"/>
<circle class="f1" cx="124.5" cy="118.0" r="2.4"/>
<circle class="f1" cx="129.8" cy="118.6" r="2.4"/>
<circle class="f1" cx="134.9" cy="119.0" r="2.4"/>
<circle class="f1" cx="139.8" cy="119.3" r="2.4"/>
<circle class="f1" cx="144.6" cy="119.5" r="2.4"/>
<circle class="f1" cx="149.3" cy="119.7" r="2.4"/>
<circle class="f1" cx="153.8" cy="119.8" r="2.4"/>
<circle class="f1" cx="158.2" cy="119.8" r="2.4"/>
<circle class="f1" cx="162.4" cy="119.9" r="2.4"/>
<circle class="f1" cx="166.6" cy="119.9" r="2.4"/>
<circle class="f1" cx="170.6" cy="119.9" r="2.4"/>
<circle class="f1" cx="174.5" cy="120.0" r="2.4"/>
<circle class="f1" cx="178.2" cy="120.0" r="2.4"/>
<circle class="f1" cx="181.9" cy="120.0" r="2.4"/>
<circle class="f1" cx="185.4" cy="120.0" r="2.4"/>
<circle class="f1" cx="188.9" cy="120.0" r="2.4"/>
<circle class="f1" cx="192.2" cy="120.0" r="2.4"/>
<circle class="f1" cx="195.4" cy="120.0" r="2.4"/>
<circle class="f1" cx="198.6" cy="120.0" r="2.4"/>
<circle class="f1" cx="201.6" cy="120.0" r="2.4"/>
<circle class="f1" cx="204.6" cy="120.0" r="2.4"/>
<circle class="f1" cx="207.4" cy="120.0" r="2.4"/>
<circle class="f1" cx="210.2" cy="120.0" r="2.4"/>
<circle class="f1" cx="212.9" cy="120.0" r="2.4"/>
<circle class="f1" cx="215.5" cy="120.0" r="2.4"/>
<circle class="f1" cx="218.0" cy="120.0" r="2.4"/>
<circle class="f1" cx="220.5" cy="120.0" r="2.4"/>
<circle class="f1" cx="222.9" cy="120.0" r="2.4"/>
<circle class="f1" cx="225.2" cy="120.0" r="2.4"/>
<circle class="f1" cx="227.4" cy="120.0" r="2.4"/>
<circle class="f1" cx="229.6" cy="120.0" r="2.4"/>
<path class="c2 thick" d="M62.0,50.0 L107.2,183.0 L143.8,63.3 L173.5,171.0 L197.5,74.1 L217.0,161.3 L232.8,82.8 L245.6,153.5 L255.9,89.9 L264.3,147.1 L271.1,95.6 L276.6,142.0 L281.0,100.2 L284.6,137.8 L287.5,104.0 L289.9,134.4 L291.8,107.0 L293.4,131.7 L294.6,109.5"/>
<circle class="f2" cx="62.0" cy="50.0" r="2.4"/>
<circle class="f2" cx="107.2" cy="183.0" r="2.4"/>
<circle class="f2" cx="143.8" cy="63.3" r="2.4"/>
<circle class="f2" cx="173.5" cy="171.0" r="2.4"/>
<circle class="f2" cx="197.5" cy="74.1" r="2.4"/>
<circle class="f2" cx="217.0" cy="161.3" r="2.4"/>
<circle class="f2" cx="232.8" cy="82.8" r="2.4"/>
<circle class="f2" cx="245.6" cy="153.5" r="2.4"/>
<circle class="f2" cx="255.9" cy="89.9" r="2.4"/>
<circle class="f2" cx="264.3" cy="147.1" r="2.4"/>
<circle class="f2" cx="271.1" cy="95.6" r="2.4"/>
<circle class="f2" cx="276.6" cy="142.0" r="2.4"/>
<circle class="f2" cx="281.0" cy="100.2" r="2.4"/>
<circle class="f2" cx="284.6" cy="137.8" r="2.4"/>
<circle class="f2" cx="287.5" cy="104.0" r="2.4"/>
<circle class="f2" cx="289.9" cy="134.4" r="2.4"/>
<circle class="f2" cx="291.8" cy="107.0" r="2.4"/>
<circle class="f2" cx="293.4" cy="131.7" r="2.4"/>
<circle class="f2" cx="294.6" cy="109.5" r="2.4"/>
<circle class="fm" cx="62.0" cy="50.0" r="6"/>
<text class="t" x="54.0" y="38.0">start</text>
<circle class="f3" cx="300.0" cy="120.0" r="4"/>
<text class="ts" x="306.0" y="136.0">minimum</text>
<line class="c1 thick" x1="380" y1="18" x2="404" y2="18"/><text class="t" x="410" y="22">η = 0.03: smooth but slow</text>
<line class="c2 thick" x1="380" y1="38" x2="404" y2="38"/><text class="t" x="410" y="42">η = 0.19: fast but zig-zags</text>
</svg>
<figcaption>Figure 1. Gradient descent on L(x, y) = ½x² + 5y² (curvatures 1 and 10) from the same start. With η = 0.03 (blue, 40 steps) the steep y-direction settles quickly but the shallow x-direction crawls (factor 0.97 per step). With η = 0.19 (orange, 18 steps) x shrinks by 0.81 per step, but y flips sign each step (factor −0.9) and zig-zags across the valley. Any η above 2/10 = 0.2 diverges.</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.19,"momentum":0,"steps":40,"play":true,"start":[-4,2.5]}'></div>
<figcaption>Try it: the same bowl as Figure 1, L = ½(x² + 10y²). Press ▶ and watch the zig-zag at η = 0.19. Then try η = 0.03 (no zig-zag, but slow) and η just above 0.2 (it flies away). At a small η, a momentum of 0.9 covers the flat direction much faster. Click the plot to start somewhere else.</figcaption>
</figure>

This is also why feature scaling matters. If one feature is in metres and another in millimetres, the loss surface is a very thin valley (huge $$\kappa$$). Standardize inputs first.

Figure 2 measures this on a real least-squares problem, where the loss is exactly quadratic and the analysis above applies without approximation.

<figure class="nb-fig">
<img src="/assets/img/notebook/gradient-descent-penguins.png" alt="Three panels for least-squares regression of penguin body mass on flipper length and bill depth. a: loss contours over the two weights in original units form long, thin vertical ellipses; the gradient-descent path from the origin makes one long jump to the valley floor and then crawls a short way up the valley, ending well below the minimum (black cross) after 40 steps. b: after standardizing the features the contours are mildly tilted ellipses; the path reaches the minimum in about ten visible steps. c: loss gap relative to the start on a log scale against step, up to 300 steps; the standardized run (blue) falls below 10 to the minus 12 within about 45 steps, while the original-units run (red) drops once and then declines along a straight line only to about 10 to the minus 6 at step 300; dashed lines show the predicted rates, parallel to the measured ones." loading="lazy">
<figcaption>Figure 2. Predicting the body mass of 342 penguins from two measurements. (a) In millimetres the valley is long and thin: after 40 steps one weight is still less than a third of the way. (b) With standardized inputs the path goes straight to the minimum. (c) Standardized, the loss gap falls a million times in 21 steps; in the original units it takes about 300. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Beyond quadratics: smoothness and the descent lemma

Real losses are not quadratic, but the same bound holds if the curvature never exceeds some $$\beta$$ (often written $$L$$ in the literature): the loss is **$$\beta$$-smooth** when its gradient changes at most $$\beta$$ times as fast as $$\theta$$, $$\lVert \nabla L(a) - \nabla L(b) \rVert \le \beta \lVert a - b \rVert$$. Then the loss lies under a quadratic around any point:

$$
L(\theta') \le L(\theta) + g^\top (\theta' - \theta) + \frac{\beta}{2}\lVert \theta' - \theta \rVert^2 .
$$

This is enough for a guarantee. For any step size $$\eta < 2/\beta$$, **every** step lowers the loss, unless the ground is already flat. The safest choice is $$\eta = 1/\beta$$, which has the largest guaranteed drop.

<details class="nb-more" markdown="1">
<summary markdown="span">The proof, and how fast the gradient shrinks</summary>

Plug in the GD step $$\theta' = \theta - \eta g$$:

$$
L(\theta - \eta g) \le L(\theta) - \eta \lVert g \rVert^2 + \frac{\beta \eta^2}{2}\lVert g \rVert^2 = L(\theta) - \eta\Big(1 - \frac{\beta\eta}{2}\Big)\lVert g \rVert^2 .
$$

This **descent lemma** makes the Taylor argument precise. For $$\eta < 2/\beta$$ the bracket is positive and every step lowers the loss; $$\eta = 1/\beta$$ gives the largest guaranteed drop, $$\lVert g \rVert^2 / (2\beta)$$. Adding up the drops over $$T$$ steps (they cannot exceed the total height $$L(\theta_0) - L_{\min}$$) gives

$$
\min_{t < T} \lVert g_t \rVert^2 \le \frac{2\beta\,\big(L(\theta_0) - L_{\min}\big)}{T},
$$

</details>

The loss cannot keep dropping forever, so over many steps the gradient must become small. This holds for non-convex losses too: GD always reaches a flat point. Whether that point is a global minimum needs more, such as [[Convexity]]. For neural networks GD finds *a* low point, not *the* lowest; in high dimensions saddle points and flat regions are a bigger practical issue than bad local minima.

## Setting the learning rate, and what comes next

In deep learning the curvature is not fixed. Full-batch GD on neural networks has been observed to increase the sharpness $$\lambda_{\max}$$ until it hovers around $$2/\eta$$, the edge of stability, where the loss keeps falling but not monotonically. This is one reason learning rates in practice are found by trying a few values and are changed over training by a schedule ([[Stochastic Gradient Descent]]).

Loss exploding or becoming NaN usually means $$\eta$$ is too big; loss barely moving means too small. Try values on a log scale (1e-1, 1e-2, 1e-3, ...).

Where GD goes from here:

- [[Linear Regression]] and [[Logistic Regression]] are fit by GD when the data are large or no closed form exists.
- [[Backpropagation]] is the algorithm that computes $$\nabla_\theta L$$ for a [[Neural Networks|neural network]] efficiently; [[Stochastic Gradient Descent]] replaces the exact gradient by a cheap mini-batch estimate, which is what is actually run in practice.
- [[Convexity]] is the condition under which GD is guaranteed to find the global minimum; [[Policy Gradients]] run the same idea uphill (gradient *ascent*) on expected reward.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Run two steps of gradient descent on $$L(w) = 2(w - 1)^2$$ from $$w_0 = 3$$ with $$\eta = 0.1$$. Above which learning rate would it diverge?</summary>

The gradient is $$4(w - 1)$$. Step 1: $$w_1 = 3 - 0.1 \times 8 = 2.2$$; step 2: $$w_2 = 2.2 - 0.1 \times 4.8 = 1.72$$. The distance to 1 shrinks by $$1 - 4\eta = 0.6$$ per step. The curvature is 4, so it diverges for $$\eta > 2/4 = 0.5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is a small enough step along $$-\nabla L$$ guaranteed to lower the loss whenever the gradient is not zero?</summary>

To first order, $$L(\theta - \eta g) \approx L(\theta) - \eta \lVert g \rVert^2$$, which is below $$L(\theta)$$ for $$g \ne 0$$ once $$\eta$$ is small enough for the linear approximation to hold. The descent lemma makes this exact for a $$\beta$$-smooth loss: any $$\eta < 2/\beta$$ works (see [Beyond quadratics](#beyond-quadratics-smoothness-and-the-descent-lemma)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Gradient descent on a neural network has driven the gradient norm almost to zero. Has it found the global minimum?</summary>

Not necessarily. The descent lemma only guarantees that the gradient becomes small, that is, a flat point: it may be a local minimum, a saddle point or a plateau. Only for convex losses does a zero gradient certify the global minimum.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A quadratic loss has Hessian eigenvalues 0.5 and 50. What is the largest stable learning rate, the best fixed learning rate, and the error factor per step at that best rate?</summary>

Stability needs $$\eta < 2/50 = 0.04$$. The best rate is $$\eta^\ast = 2/(0.5 + 50) \approx 0.0396$$, giving $$\rho^\ast = (\kappa - 1)/(\kappa + 1) = 99/101 \approx 0.98$$ with $$\kappa = 100$$: about 345 steps to shrink the error 1000-fold (see [Narrow valleys](#narrow-valleys-one-eigen-direction-at-a-time)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">One feature is a length in millimetres (values in the thousands) and another a ratio between 0 and 1. Why does gradient descent on a linear model train slowly, and what is the fix?</summary>

The loss curves far more steeply along the large-valued feature's weight, so the Hessian's condition number is huge: the learning rate must be small enough for the steep direction and then crawls along the flat one. Standardize the features first; Figure 2 shows $$\kappa$$ falling from 78 to 3.8.

</details>

## Learn more

- [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf): the linear regression chapter introduces batch gradient descent (the LMS rule) and stochastic gradient descent side by side.
- [Mathematics for Machine Learning](https://mml-book.github.io/): ch. 7 (Continuous Optimization), section 7.1 on gradient descent and step sizes.
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 4 (Numerical Computation) explains gradient-based optimization, the Hessian and the condition number.
- [Distill, Why Momentum Really Works](https://distill.pub/2017/momentum/): interactive version of Figure 1; play with the step size and watch GD diverge.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): the "Gradient descent, how neural networks learn" chapter for the visual picture.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Gradient descent on a real quadratic: predict body mass (kg) of 342 penguins from flipper length and bill depth by least squares, features centred, starting from w = 0, with η = 1/λmax. (a) In millimetres, flipper length varies about 14 mm and bill depth about 2 mm, so the Hessian's eigenvalues are 198 and 2.5 and κ = 78. The first step wipes out the error along the steep direction; then each step shrinks the rest by only 1 − 1/κ = 0.987, and after 40 steps the bill-depth weight has covered less than a third of the way to its optimum.

(b) Standardized, κ = 3.8 (what remains comes only from the −0.58 correlation between the two features), and the path reaches the minimum directly.

(c) The loss gap: standardized, it falls by a factor of a million in 21 steps; in original units it takes 300 steps to get to 1.6 × 10⁻⁶. Measured slopes match the predicted rate (1 − 1/κ)²ᵗ (dashed), a straight line on this log scale.

</div>
