---
title: Gradient Descent
status: leaf
updated: 2026-12-05
order: 1
tags: [optimization]
aliases: [GD]
---
> **Why it matters.** Training a model means finding parameters that make a loss small, and for almost every interesting model there is no formula for the answer. Gradient descent is the universal fallback: start somewhere, compute which way is downhill, take a small step, repeat. Every neural network you will meet is trained by some version of it.

**Builds on:** [[Derivatives]] · [[Gradients]] · [[Loss Functions]] · [[Linear Regression]]<br>**Leads to:** [[Stochastic Gradient Descent]] · [[Momentum and Adam]] · [[Convexity]] · [[Backpropagation]]
{: .nb-path}

## Intuition
You are standing on a foggy hillside and want to reach the valley floor. You cannot see the valley, but you can feel the slope under your feet. The sensible plan: face the steepest downhill direction, take a step, feel the slope again, repeat.

The loss $$L(\theta)$$ is the height of the hill, the parameters $$\theta$$ are your position, and the [[Gradient]] $$\nabla_\theta L$$ points straight *uphill*. So you step in the direction $$-\nabla_\theta L$$. The only real decision is the **step size**: tiny steps waste time, huge steps overshoot the valley and land higher up on the other side.

## The idea
Repeat until the loss stops improving:

$$
\theta_{t+1} = \theta_t - \eta \, \nabla_\theta L(\theta_t)
$$

- $$\theta_t$$: all parameters after $$t$$ steps (a vector, possibly with billions of entries).
- $$\nabla_\theta L(\theta_t)$$: the gradient, one partial derivative per parameter.
- $$\eta > 0$$: the **learning rate** (step size), the most important hyperparameter in deep learning.

**Why it goes down.** A first-order [[Taylor Expansion]] around $$\theta$$ with step $$-\eta g$$, where $$g = \nabla_\theta L(\theta)$$, gives

$$
L(\theta - \eta g) \approx L(\theta) - \eta \, g^\top g = L(\theta) - \eta \lVert g \rVert^2 ,
$$

which is smaller than $$L(\theta)$$ whenever $$g \neq 0$$ and $$\eta$$ is small enough for the linear approximation to hold. By Cauchy–Schwarz (see [[Dot Product and Norms]]), $$-g$$ is the direction in which a unit step decreases $$L$$ the fastest.

**How big can the step be?** Take a 1-D quadratic $$L(w) = \tfrac{a}{2} w^2$$ with curvature $$a > 0$$. The update is $$w \leftarrow w - \eta a w = (1 - \eta a)\, w$$, so the error is multiplied by $$1 - \eta a$$ every step:

- $$0 < \eta < 1/a$$: shrinks smoothly; $$\eta = 1/a$$: lands exactly on the minimum in one step;
- $$1/a < \eta < 2/a$$: overshoots and oscillates, but still converges;
- $$\eta > 2/a$$: the error grows every step, so GD **diverges**.

In many dimensions, a quadratic bowl has a different curvature along each eigenvector of its [[Hessian]] (its [[Eigenvalues]] $$\lambda_i$$), and each direction is multiplied by $$1 - \eta \lambda_i$$. Stability needs $$\eta < 2/\lambda_{\max}$$, but progress along the flattest direction is only $$\eta \lambda_{\min}$$ per step. The ratio $$\kappa = \lambda_{\max} / \lambda_{\min}$$ (the **condition number**) therefore decides how slow plain GD is: long, narrow valleys are hard.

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
<figcaption>Figure 1. Gradient descent on L(x, y) = ½x² + 5y² (curvatures 1 and 10), 40 steps from the same start. With η = 0.03 (blue) the steep y-direction settles quickly but the shallow x-direction crawls (factor 0.97 per step). With η = 0.19 (orange) x shrinks by 0.81 per step, but y flips sign each step (factor −0.9) and zig-zags across the valley. Any η above 2/10 = 0.2 diverges.</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.19,"momentum":0,"steps":40,"start":[-4,2.5]}'></div>
<figcaption>Try it: the same bowl as Figure 1, L = ½(x² + 10y²). At η = 0.19 the path zig-zags across the steep y-direction; lower η to 0.03 and it stops zig-zagging but crawls along x; push η just past 0.2 and it diverges. Then, at a small η, raise the momentum to 0.9 and watch the shallow direction get covered much faster. Click the plot to start somewhere else.</figcaption>
</figure>

The algorithm in full:

1. Initialise $$\theta_0$$ (randomly for neural networks, zeros are fine for linear models).
2. For $$t = 0, 1, 2, \dots$$: compute $$g_t = \nabla_\theta L(\theta_t)$$ and set $$\theta_{t+1} = \theta_t - \eta g_t$$.
3. Stop when $$\lVert g_t \rVert$$ is tiny, the validation loss stops improving, or the compute budget runs out.

## Worked example
Minimise $$L(w) = (w - 3)^2$$ starting from $$w_0 = 0$$. The derivative is $$L'(w) = 2(w - 3)$$, so the update is $$w \leftarrow w - 2\eta (w - 3)$$. The curvature is $$a = 2$$, so we expect convergence for $$\eta < 2/a = 1$$.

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

## Where it shows up
- [[Linear Regression]] and [[Logistic Regression]] are fit by GD when the data are large or no closed form exists.
- [[Stochastic Gradient Descent]] replaces the exact gradient by a cheap estimate from a mini-batch; this is what is actually run in practice.
- [[Momentum and Adam]] fix the zig-zag in Figure 1 by averaging gradients and rescaling each coordinate.
- [[Backpropagation]] is the algorithm that computes $$\nabla_\theta L$$ for a [[Neural Networks|neural network]] efficiently.
- [[Convexity]] is the condition under which GD is guaranteed to find the global minimum; [[Policy Gradients]] run the same idea uphill (gradient *ascent*) on expected reward.

## Pitfalls
- **Wrong learning rate.** Loss exploding or becoming NaN usually means $$\eta$$ is too big; loss barely moving means too small. Try values on a log scale (1e-1, 1e-2, 1e-3, ...).
- **Unscaled features.** If one feature is in metres and another in millimetres, the loss surface is a very thin valley (huge $$\kappa$$). Standardise inputs first.
- **Non-convex losses.** For neural networks GD finds *a* low point, not *the* lowest; in high dimensions saddle points and flat regions are a bigger practical issue than bad local minima.

## Learn more
- [CS229 lecture notes](https://cs229.stanford.edu/): the linear regression chapter introduces batch gradient descent (the LMS rule) and stochastic gradient descent side by side.
- [Mathematics for Machine Learning](https://mml-book.github.io/): ch. 7 (Continuous Optimization), section 7.1 on gradient descent and step sizes.
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 4 (Numerical Computation) explains gradient-based optimization, the Hessian and the condition number.
- [Distill, Why Momentum Really Works](https://distill.pub/2017/momentum/): interactive version of Figure 1; play with the step size and watch GD diverge.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): the "Gradient descent, how neural networks learn" chapter for the visual picture.
