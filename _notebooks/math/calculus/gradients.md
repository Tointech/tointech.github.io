---
title: Partial Derivatives and Gradients
updated: 2027-01-01
order: 2
tags: [calculus]
aliases: [Gradient, Gradients, Partial Derivatives]
---

> **Why it matters.** A real model has millions of parameters, not one. The gradient packs the slope with respect to every parameter into a single vector that points in the direction of steepest increase of the loss. Most training methods repeatedly take a small step against the gradient.

**Builds on:** [[Derivatives]] · [[Vectors]] · [[Dot Product and Norms]]<br>**Leads to:** [[Chain Rule]] · [[Jacobian, Hessian and Matrix Calculus]] · [[Lagrange Multipliers]] · [[Gradient Descent]]
{: .nb-path}

## The loss as a landscape

Picture the loss as a hilly landscape over the parameter plane, drawn as a contour map (lines of equal height). Standing at one spot:

- A **partial derivative** is the slope you feel walking due east (only $$x$$ changes) or due north (only $$y$$ changes).
- The **gradient** combines them into an arrow. It points straight uphill, perpendicular to the contour line you stand on, and its length is how steep the hill is.
- Walking **against** the gradient is the fastest way down. This is what gradient descent does.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/gradients.svg" alt="" width="120" height="84">
<div markdown="1">

**On a hillside.** Now stand on one spot of the hillside and turn slowly, all the way round. In how many directions is the ground level? And how does the slope change in between?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="slope-dial" data-config='{}'></div>
<figcaption>Press Play. Left: the contours of the hill f(x, y) = x² + 3y², seen from above. You stand at (1, 1) and the blue arrow is the direction you face. Right: the slope you feel in that direction.</figcaption>
</figure>

What to notice:

- **One direction is steepest up**, the orange arrow ∇f. The slope there is 6.32.
- **Exactly the opposite direction is steepest down**, with slope −6.32.
- **Two directions are level.** They run along the contour line, at a right angle to the orange arrow.
- **All other slopes lie on one smooth wave.** Two numbers, the slope to the east (2) and to the north (6), fix the whole wave.

The rest of this note turns each of these four sentences into a short derivation, using the running example $$f(x, y) = x^2 + 3y^2$$ (Figure 1).

<figure class="nb-fig">
<svg viewBox="0 0 460 285" width="460" role="img" aria-label="Contours of f(x,y)=x^2+3y^2 with gradient arrows perpendicular to the contours">
<line class="grid" x1="14" y1="140" x2="446" y2="140"/>
<line class="grid" x1="230" y1="269.6" x2="230" y2="10.4"/>
<path class="cm" d="M278,140 L277.9,138.2 L277.6,136.4 L277.1,134.6 L276.4,132.8 L275.5,131.1 L274.3,129.4 L273,127.7 L271.6,126.1 L269.9,124.6 L268.1,123.1 L266.1,121.7 L263.9,120.4 L261.6,119.2 L259.2,118 L256.7,117 L254,116 L251.2,115.1 L248.4,114.4 L245.4,113.8 L242.4,113.2 L239.4,112.8 L236.3,112.5 L233.1,112.3 L230,112.3 L226.9,112.3 L223.7,112.5 L220.6,112.8 L217.6,113.2 L214.6,113.8 L211.6,114.4 L208.8,115.1 L206,116 L203.3,117 L200.8,118 L198.4,119.2 L196.1,120.4 L193.9,121.7 L191.9,123.1 L190.1,124.6 L188.4,126.1 L187,127.7 L185.7,129.4 L184.5,131.1 L183.6,132.8 L182.9,134.6 L182.4,136.4 L182.1,138.2 L182,140 L182.1,141.8 L182.4,143.6 L182.9,145.4 L183.6,147.2 L184.5,148.9 L185.7,150.6 L187,152.3 L188.4,153.9 L190.1,155.4 L191.9,156.9 L193.9,158.3 L196.1,159.6 L198.4,160.8 L200.8,162 L203.3,163 L206,164 L208.8,164.9 L211.6,165.6 L214.6,166.2 L217.6,166.8 L220.6,167.2 L223.7,167.5 L226.9,167.7 L230,167.7 L233.1,167.7 L236.3,167.5 L239.4,167.2 L242.4,166.8 L245.4,166.2 L248.4,165.6 L251.2,164.9 L254,164 L256.7,163 L259.2,162 L261.6,160.8 L263.9,159.6 L266.1,158.3 L268.1,156.9 L269.9,155.4 L271.6,153.9 L273,152.3 L274.3,150.6 L275.5,148.9 L276.4,147.2 L277.1,145.4 L277.6,143.6 L277.9,141.8 L278,140"/>
<text class="ts" x="281" y="137">1</text>
<path class="cm" d="M326,140 L325.8,136.4 L325.2,132.8 L324.2,129.2 L322.7,125.7 L320.9,122.2 L318.7,118.8 L316.1,115.5 L313.1,112.3 L309.8,109.2 L306.2,106.3 L302.2,103.5 L297.9,100.8 L293.3,98.3 L288.4,96 L283.3,93.9 L278,92 L272.5,90.3 L266.7,88.8 L260.9,87.5 L254.8,86.5 L248.7,85.6 L242.5,85 L236.3,84.7 L230,84.6 L223.7,84.7 L217.5,85 L211.3,85.6 L205.2,86.5 L199.1,87.5 L193.3,88.8 L187.5,90.3 L182,92 L176.7,93.9 L171.6,96 L166.7,98.3 L162.1,100.8 L157.8,103.5 L153.8,106.3 L150.2,109.2 L146.9,112.3 L143.9,115.5 L141.3,118.8 L139.1,122.2 L137.3,125.7 L135.8,129.2 L134.8,132.8 L134.2,136.4 L134,140 L134.2,143.6 L134.8,147.2 L135.8,150.8 L137.3,154.3 L139.1,157.8 L141.3,161.2 L143.9,164.5 L146.9,167.7 L150.2,170.8 L153.8,173.7 L157.8,176.5 L162.1,179.2 L166.7,181.7 L171.6,184 L176.7,186.1 L182,188 L187.5,189.7 L193.3,191.2 L199.1,192.5 L205.2,193.5 L211.3,194.4 L217.5,195 L223.7,195.3 L230,195.4 L236.3,195.3 L242.5,195 L248.7,194.4 L254.8,193.5 L260.9,192.5 L266.7,191.2 L272.5,189.7 L278,188 L283.3,186.1 L288.4,184 L293.3,181.7 L297.9,179.2 L302.2,176.5 L306.2,173.7 L309.8,170.8 L313.1,167.7 L316.1,164.5 L318.7,161.2 L320.9,157.8 L322.7,154.3 L324.2,150.8 L325.2,147.2 L325.8,143.6 L326,140"/>
<text class="ts" x="329" y="137">4</text>
<path class="cm" d="M374,140 L373.7,134.6 L372.8,129.1 L371.2,123.8 L369.1,118.5 L366.4,113.3 L363,108.2 L359.1,103.2 L354.7,98.4 L349.7,93.8 L344.2,89.4 L338.3,85.2 L331.8,81.2 L324.9,77.5 L317.7,74 L310,70.9 L302,68 L293.7,65.4 L285.1,63.2 L276.3,61.3 L267.3,59.7 L258.1,58.5 L248.8,57.6 L239.4,57 L230,56.9 L220.6,57 L211.2,57.6 L201.9,58.5 L192.7,59.7 L183.7,61.3 L174.9,63.2 L166.3,65.4 L158,68 L150,70.9 L142.3,74 L135.1,77.5 L128.2,81.2 L121.7,85.2 L115.8,89.4 L110.3,93.8 L105.3,98.4 L100.9,103.2 L97,108.2 L93.6,113.3 L90.9,118.5 L88.8,123.8 L87.2,129.1 L86.3,134.6 L86,140 L86.3,145.4 L87.2,150.9 L88.8,156.2 L90.9,161.5 L93.6,166.7 L97,171.8 L100.9,176.8 L105.3,181.6 L110.3,186.2 L115.8,190.6 L121.7,194.8 L128.2,198.8 L135.1,202.5 L142.3,206 L150,209.1 L158,212 L166.3,214.6 L174.9,216.8 L183.7,218.7 L192.7,220.3 L201.9,221.5 L211.2,222.4 L220.6,223 L230,223.1 L239.4,223 L248.8,222.4 L258.1,221.5 L267.3,220.3 L276.3,218.7 L285.1,216.8 L293.7,214.6 L302,212 L310,209.1 L317.7,206 L324.9,202.5 L331.8,198.8 L338.3,194.8 L344.2,190.6 L349.7,186.2 L354.7,181.6 L359.1,176.8 L363,171.8 L366.4,166.7 L369.1,161.5 L371.2,156.2 L372.8,150.9 L373.7,145.4 L374,140"/>
<text class="ts" x="377" y="137">9</text>
<path class="cm" d="M422,140 L421.6,132.7 L420.4,125.5 L418.3,118.4 L415.5,111.3 L411.8,104.4 L407.4,97.6 L402.2,91 L396.3,84.6 L389.6,78.4 L382.3,72.5 L374.4,66.9 L365.8,61.6 L356.6,56.7 L346.9,52.1 L336.7,47.8 L326,44 L314.9,40.6 L303.5,37.6 L291.7,35 L279.7,32.9 L267.5,31.3 L255.1,30.1 L242.6,29.4 L230,29.1 L217.4,29.4 L204.9,30.1 L192.5,31.3 L180.3,32.9 L168.3,35 L156.5,37.6 L145.1,40.6 L134,44 L123.3,47.8 L113.1,52.1 L103.4,56.7 L94.2,61.6 L85.6,66.9 L77.7,72.5 L70.4,78.4 L63.7,84.6 L57.8,91 L52.6,97.6 L48.2,104.4 L44.5,111.3 L41.7,118.4 L39.6,125.5 L38.4,132.7 L38,140 L38.4,147.3 L39.6,154.5 L41.7,161.6 L44.5,168.7 L48.2,175.6 L52.6,182.4 L57.8,189 L63.7,195.4 L70.4,201.6 L77.7,207.5 L85.6,213.1 L94.2,218.4 L103.4,223.3 L113.1,227.9 L123.3,232.2 L134,236 L145.1,239.4 L156.5,242.4 L168.3,245 L180.3,247.1 L192.5,248.7 L204.9,249.9 L217.4,250.6 L230,250.9 L242.6,250.6 L255.1,249.9 L267.5,248.7 L279.7,247.1 L291.7,245 L303.5,242.4 L314.9,239.4 L326,236 L336.7,232.2 L346.9,227.9 L356.6,223.3 L365.8,218.4 L374.4,213.1 L382.3,207.5 L389.6,201.6 L396.3,195.4 L402.2,189 L407.4,182.4 L411.8,175.6 L415.5,168.7 L418.3,161.6 L420.4,154.5 L421.6,147.3 L422,140"/>
<text class="ts" x="425" y="137">16</text>
<line class="c2 thick" x1="278" y1="92" x2="285.1" y2="70.8"/>
<polygon class="f2" points="287.6,63.2 288.5,71.9 281.7,69.7"/>
<circle class="f2" cx="278" cy="92" r="3"/>
<line class="c2 thick" x1="134" y1="140" x2="122.8" y2="140"/>
<polygon class="f2" points="114.8,140 122.8,136.4 122.8,143.6"/>
<circle class="f2" cx="134" cy="140" r="3"/>
<line class="c2 thick" x1="230" y1="223.1" x2="230" y2="265"/>
<polygon class="f2" points="230,273 226.4,265 233.6,265"/>
<circle class="f2" cx="230" cy="223.1" r="3"/>
<line class="c2 thick" x1="350" y1="186" x2="368.7" y2="207.5"/>
<polygon class="f2" points="374,213.5 366,209.9 371.5,205.1"/>
<circle class="f2" cx="350" cy="186" r="3"/>
<line class="c2 thick" x1="86" y1="66.7" x2="61.6" y2="29.4"/>
<polygon class="f2" points="57.2,22.7 64.6,27.4 58.6,31.4"/>
<circle class="f2" cx="86" cy="66.7" r="3"/>
<line class="c3 thick" x1="278" y1="92" x2="270.9" y2="113.2"/>
<polygon class="f3" points="268.4,120.8 267.5,112.1 274.3,114.3"/>
<circle class="f1" cx="230" cy="140" r="4"/>
<text class="ts" x="236" y="156">minimum</text>
<text class="f2" x="293.6" y="65.2" font-size="12" text-anchor="start">∇f(1, 1) = (2, 6)</text>
<text class="f3" x="262.4" y="124.8" font-size="12" text-anchor="end">−∇f</text>
</svg>
<figcaption>Figure 1. Contours of f(x, y) = x² + 3y² (levels 1, 4, 9, 16). Each orange gradient arrow is perpendicular to its contour and points uphill; arrows are longer where contours are packed tighter. The green arrow −∇f at (1, 1) is the steepest-descent step. Arrows drawn at 0.1 × their true length.</figcaption>
</figure>

## Partial derivatives and the gradient

For $$f(x_1, \dots, x_n)$$, the partial derivative with respect to $$x_i$$ treats all other variables as constants:

$$
\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(\dots, x_i + h, \dots) - f(\dots, x_i, \dots)}{h}.
$$

The **gradient** is the vector of all partial derivatives:

$$
\nabla f(\mathbf{x}) = \left( \frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_n} \right).
$$

For $$f(x, y) = x^2 + 3y^2$$ at $$(1, 1)$$, where $$f = 4$$: $$\partial f / \partial x = 2x = 2$$ (treat $$3y^2$$ as a constant) and $$\partial f / \partial y = 6y = 6$$, so $$\nabla f(1, 1) = (2, 6)$$. A numerical check of the first partial: $$\frac{f(1.001, 1) - f(1, 1)}{0.001} = \frac{4.002001 - 4}{0.001} = 2.001 \approx 2$$. ✓

## The linear approximation is a dot product

The one-variable linear approximation becomes a [[Dot Product]]:

$$
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x}) \cdot \mathbf{h}.
$$

Why a dot product? Make the move $$\mathbf{h} = (h_1, h_2)$$ in two legs, one coordinate at a time. The first leg changes only $$x_1$$, by $$h_1$$, so by the one-variable approximation $$f$$ changes by about $$\frac{\partial f}{\partial x_1} h_1$$. The second leg changes only $$x_2$$, so $$f$$ changes by about $$\frac{\partial f}{\partial x_2} h_2$$ (the partial is taken at a point only $$h_1$$ away, which for small steps and a smooth $$f$$ is essentially the same value). Add the legs:

$$
\Delta f \approx \frac{\partial f}{\partial x_1} h_1 + \frac{\partial f}{\partial x_2} h_2 = \nabla f \cdot \mathbf{h} .
$$

With $$n$$ variables there are $$n$$ legs and $$n$$ terms. So each partial derivative is an exchange rate ("loss per unit of $$x_i$$"), and the total change is the sum of the exchange rates times the amounts moved. Check at $$(1, 1)$$, where $$\nabla f = (2, 6)$$: the move $$\mathbf{h} = (0.01, 0.02)$$ is predicted to change $$f$$ by $$2 \cdot 0.01 + 6 \cdot 0.02 = 0.14$$, and indeed $$f(1.01, 1.02) = 1.0201 + 3.1212 = 4.1413$$, up by $$0.1413$$.

## Why the gradient points uphill

Stand at $$(1, 1)$$, where $$\nabla f = (2, 6)$$, and try a few directions. Describe each one by a **unit vector** $$\mathbf{u}$$, an arrow of length 1. By the dot-product formula, the slope in that direction is $$\nabla f \cdot \mathbf{u}$$:

| Direction | $$\mathbf{u}$$ | Slope |
| --- | --- | --- |
| East | $$(1, 0)$$ | $$2$$ |
| North | $$(0, 1)$$ | $$6$$ |
| Diagonal | $$(1, 1)/\sqrt2$$ | $$(2 + 6)/\sqrt2 \approx 5.66$$ |
| Along the gradient | $$(2, 6)/\sqrt{40}$$ | $$40/\sqrt{40} = \sqrt{40} \approx 6.32$$ |

The gradient direction is the steepest of the four. The $$y$$ direction is three times steeper than the $$x$$ direction, so the gradient is mostly "go up in $$y$$".

**Why it beats every other direction.** Walk from $$\mathbf{x}$$ in a unit direction $$\mathbf{u}$$. After a distance $$t$$ you are at $$\mathbf{x} + t\mathbf{u}$$, and the approximation with $$\mathbf{h} = t\mathbf{u}$$ gives $$f(\mathbf{x} + t\mathbf{u}) \approx f(\mathbf{x}) + t\, \nabla f \cdot \mathbf{u}$$. The slope you feel, change in $$f$$ per unit distance, is the **directional derivative**

$$
D_{\mathbf{u}} f = \nabla f \cdot \mathbf{u} = \lVert \nabla f \rVert\, \lVert \mathbf{u} \rVert \cos\theta = \lVert \nabla f \rVert \cos\theta ,
$$

where $$\theta$$ is the angle between $$\mathbf{u}$$ and the gradient. Only $$\cos\theta$$ depends on the direction you choose, so:

- $$\theta = 0$$ ($$\mathbf{u}$$ along $$\nabla f$$): the largest possible slope, $$\lVert \nabla f \rVert$$. This is **steepest ascent**, and it is the Cauchy–Schwarz inequality of [[Dot Product and Norms]] in action: $$\nabla f \cdot \mathbf{u}$$ can never exceed $$\lVert \nabla f \rVert$$.
- $$\theta = 180°$$ ($$\mathbf{u}$$ along $$-\nabla f$$): the most negative slope, $$-\lVert \nabla f \rVert$$. **Steepest descent**, the direction of [[Gradient Descent]].
- $$\theta = 90°$$: slope 0. You are walking along the contour.

**"Steepest" depends on how you measure a step.** So far, the length of a step was its ordinary straight-line length (the Euclidean or L2 norm). Suppose the rule is instead that each coordinate may move by at most $$\epsilon$$ (the L∞ norm). Then the best step moves every coordinate by the full $$\epsilon$$, each in its own downhill direction: $$-\epsilon\, \mathrm{sign}(\nabla f)$$. At $$(1, 1)$$ that is $$(-\epsilon, -\epsilon)$$, with equal moves in $$x$$ and $$y$$, although $$y$$ is three times steeper. This is one way to understand [[Momentum and Adam|Adam]], an optimizer covered later that rescales each coordinate separately.

### Why the gradient is perpendicular to the contours

A contour is a curve on which $$f$$ is constant. If you walk along it, $$f$$ does not change, so the slope in the tangent direction $$\mathbf{t}$$ is 0. By the formula above, $$\nabla f \cdot \mathbf{t} = 0$$: the gradient is orthogonal to every direction along the contour. Check with numbers: the contour $$x^2 + 3y^2 = 4$$ at $$(1, 1)$$ has tangent direction $$(3, -1)$$, and $$(2, 6) \cdot (3, -1) = 6 - 6 = 0$$. ✓ It also explains Figure 1's spacing: where contours are packed tightly, a small step crosses many levels, so the slope $$\lVert \nabla f \rVert$$ is large.

## Stepping against the gradient

One gradient-descent step with learning rate $$\eta = 0.1$$ from $$(1, 1)$$: $$(1, 1) - 0.1\,(2, 6) = (0.8, 0.4)$$, and $$f(0.8, 0.4) = 0.64 + 0.48 = 1.12$$, down from $$4$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":2,"b":6,"lr":0.1,"momentum":0,"steps":12,"start":[1,1]}'></div>
<figcaption>Try it: the same f(x, y) = x² + 3y², written as ½(2x² + 6y²). From (1, 1) each step is −η∇f, so every segment leaves its contour at a right angle; the first one lands on (0.8, 0.4) as computed above. Click farther out to start elsewhere, and push η up to 0.3, just below the limit 1/3 found in the next paragraph: y now overshoots and changes sign at every step (each step multiplies it by 1 − 6η = −0.8). Past 1/3 it diverges.</figcaption>
</figure>

**A step can be too long.** With $$\eta = 0.4$$ the step from $$(1, 1)$$ lands at $$(0.2, -1.4)$$, and $$f$$ rises from $$4$$ to $$5.92$$. To see why, look at one coordinate at a time. The gradient is $$(2x, 6y)$$, so a step multiplies $$x$$ by $$1 - 2\eta$$ and $$y$$ by $$1 - 6\eta$$. If $$1 - 6\eta$$ is below $$-1$$, $$y$$ jumps to the other side of 0 and lands farther away than it started, and the same happens at every step. That is the case for any $$\eta > 2/6 = 1/3$$.

| $$\eta$$ | $$x$$ is multiplied by | $$y$$ is multiplied by | $$f$$ after one step |
| --- | --- | --- | --- |
| 0.1 | 0.8 | 0.4 | 1.12 |
| 0.3 | 0.4 | −0.8 | 2.08 |
| 0.4 | 0.2 | −1.4 | 5.92 |

**The gradient does not have to point at the minimum.** It only describes the slope at the current point. At $$(1, 1)$$ the step direction is $$-\nabla f = (-2, -6)$$, mostly "go down in $$y$$". The direction to the minimum $$(0, 0)$$ is $$(-1, -1)$$, with equal parts of $$x$$ and $$y$$.

Both effects get stronger when the contours are more elongated, and they are why plain gradient descent zig-zags. [[Jacobian, Hessian and Matrix Calculus]] makes this exact with the eigenvalues of the Hessian, the matrix of second derivatives.

Units and scales matter for the same reason. If one feature is in metres and another in millimetres, the gradient is dominated by one coordinate and the contours are long thin ellipses. Normalizing inputs makes contours rounder.

## The least-squares gradient, derived

Mean squared error in [[Linear Regression]]: the data matrix $$X$$ has one example per row ($$\mathbf{x}_i^\top$$, with entries $$x_{ij}$$), the targets are $$\mathbf{y}$$, and the weights are $$\mathbf{w}$$. Define the residuals $$r_i = \mathbf{x}_i^\top \mathbf{w} - y_i$$ (prediction minus target). Then

$$
L(\mathbf{w}) = \frac1n \sum_{i=1}^{n} r_i^2 .
$$

Ask for one weight at a time: if I raise this weight a little, how does each error change? Add up the answers, stack them for all weights, and you get

$$
\nabla_{\mathbf{w}} L = \frac{2}{n} X^\top (X\mathbf{w} - \mathbf{y}) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: can you derive this, one weight at a time?</summary>

Take one partial derivative at a time, as the definition says. The residual $$r_i = \sum_j x_{ij} w_j - y_i$$ depends on $$w_j$$ with slope $$x_{ij}$$, and $$\frac{d}{dr} r^2 = 2r$$, so

$$
\frac{\partial L}{\partial w_j} = \frac1n \sum_{i=1}^{n} 2\, r_i\, x_{ij} .
$$

The sum $$\sum_i x_{ij} r_i$$ is column $$j$$ of $$X$$ dotted with the residual vector $$\mathbf{r}$$, i.e. entry $$j$$ of $$X^\top \mathbf{r}$$. Stacking all $$j$$:

$$
\nabla_{\mathbf{w}} L = \frac{2}{n} X^\top (X\mathbf{w} - \mathbf{y}).
$$

</details>

In words: the residuals are sent back through the features. A weight gets a large gradient when its feature is large exactly where the errors are large.

**With numbers.** Fit a line to the points $$(0, 1), (1, 2), (2, 4)$$. The two weights are the intercept and the slope, so each row is $$\mathbf{x}_i = (1, x_i)$$, where the 1 multiplies the intercept. Start from $$\mathbf{w} = (0, 0)$$. Every prediction is then 0, and the residuals are $$\mathbf{r} = (-1, -2, -4)$$.

1. The intercept's feature is always 1, so its entry of $$X^\top \mathbf{r}$$ is $$1 \cdot (-1) + 1 \cdot (-2) + 1 \cdot (-4) = -7$$.
2. The slope's feature is $$x_i$$, so its entry is $$0 \cdot (-1) + 1 \cdot (-2) + 2 \cdot (-4) = -10$$.
3. Multiply by $$2/n = \tfrac23$$: $$\nabla L = \tfrac23 (-7, -10) \approx (-4.67, -6.67)$$.

Both entries are negative, so to lower the loss, raise the intercept and the slope. (This dataset reappears in [[Jacobian, Hessian and Matrix Calculus]], where the same gradient is derived from a matrix identity and set to zero.)

**Check the shapes.** $$X^\top$$ is $$d \times n$$ and $$\mathbf{r}$$ has $$n$$ entries, so the gradient has $$d$$ entries, like $$\mathbf{w}$$. A gradient always has the same shape as the thing it differentiates with respect to, which makes this a quick test for mistakes.

Figure 2 runs this gradient on real data. The model predicts a penguin's body mass from two measurements, both in millimetres, which turns out to be enough to give the scale problem from the previous section.

<figure class="nb-fig">
<img src="/assets/img/notebook/gradients-penguins.png" alt="Three panels. a: contour lines of the mean squared error over two weights, one per millimetre of flipper length and one per millimetre of bill depth, forming a very narrow, almost vertical valley around the minimum (black cross); orange arrows show the gradient direction at four points, each crossing the contours at a right angle; a blue gradient-descent path zig-zags left and right across the valley and creeps slowly down it. b: the slope of the loss along a unit direction plotted against its angle to the gradient; 24 orange finite-difference measurements sit exactly on the black cosine curve, highest at 0 degrees, zero at 90 and 270, lowest at 180. c: loss above its minimum on a log scale against gradient-descent steps; the standardized-feature run drops below 10 to the minus 8 within about 15 steps, while the raw-unit run falls along a slow straight line and needs about 250 steps to reach 10 to the minus 6." loading="lazy">
<figcaption>Figure 2. The least-squares gradient on 342 penguins. (a) In raw millimetres the loss is a narrow valley: the gradient points across it, and 40 steps bounce from wall to wall. (b) The slope in every direction follows the cosine wave of the opening figure. (c) After rescaling the features, 13 steps are enough instead of 256. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## What the rest of the book builds on the gradient

- [[Gradient Descent]] repeats $$\boldsymbol\theta \leftarrow \boldsymbol\theta - \eta \nabla L(\boldsymbol\theta)$$; [[Stochastic Gradient Descent]] estimates $$\nabla L$$ from a mini-batch.
- [[Backpropagation]] is an efficient way to get $$\nabla L$$ for all weights of a network at once, via the [[Chain Rule]].
- [[Jacobian, Hessian and Matrix Calculus]]: stack gradients of several outputs into a Jacobian; take the gradient of the gradient to get the Hessian (curvature).
- [[Momentum and Adam]] reshape the raw gradient (averaging it, rescaling each coordinate) before stepping; [[Convexity]] says when following it is guaranteed to find the minimum.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For $$f(x, y) = x^2 y + y$$, compute $$\nabla f(2, 1)$$ and use it to predict the change in $$f$$ for the move $$\mathbf{h} = (0.01, 0.02)$$.</summary>

$$\partial f/\partial x = 2xy = 4$$ and $$\partial f/\partial y = x^2 + 1 = 5$$, so $$\nabla f = (4, 5)$$. Predicted change: $$4 \cdot 0.01 + 5 \cdot 0.02 = 0.14$$. Exactly, $$f(2.01, 1.02) = 5.140902$$, up by $$0.1409$$ from $$f(2, 1) = 5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Same point. In which unit directions does $$f$$ not change to first order?</summary>

Those with $$\nabla f \cdot \mathbf{u} = 0$$, i.e. perpendicular to $$(4, 5)$$: $$\mathbf{u} = \pm (5, -4)/\sqrt{41}$$. These are the two ways along the contour through $$(2, 1)$$ (see [Why the gradient is perpendicular to the contours](#why-the-gradient-is-perpendicular-to-the-contours)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is the gradient the direction of steepest increase, and not just some uphill direction?</summary>

The slope along a unit direction $$\mathbf{u}$$ is $$\nabla f \cdot \mathbf{u} = \lVert \nabla f \rVert \cos\theta$$. Only $$\cos\theta$$ depends on the choice of $$\mathbf{u}$$, and it is largest, 1, when $$\mathbf{u}$$ points along $$\nabla f$$. Any other direction gives a smaller slope.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Does $$-\nabla f$$ point toward the minimum of the function?</summary>

In general no: it is the steepest local direction, not a pointer to the destination. For $$f = x^2 + 3y^2$$ at $$(1, 1)$$, $$-\nabla f = (-2, -6)$$ while the minimum lies in direction $$(-1, -1)$$. On elongated contours this mismatch makes gradient descent zig-zag.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">One input feature is measured in metres and another in millimetres. What happens to gradient descent on a linear model, and what is the usual fix?</summary>

The loss becomes a long, narrow valley, so the gradient points mostly across it: a learning rate small enough for the steep direction makes progress along the flat one very slow, and steps zig-zag. Standardizing each feature makes the contours rounder; in Figure 2 this cut the steps needed from 256 to 13.

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5 (Vector Calculus), sections 5.2 (partial differentiation and gradients) and 5.3 (gradients of vector-valued functions).
- [CS229](https://cs229.stanford.edu/main_notes.pdf): the main lecture notes, chapter 1 on linear regression and the LMS / gradient-descent update.
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): "Linear algebra and calculus refresher", the matrix-calculus part (gradient, Hessian).
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3 (Gradient-Based Optimization).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** The least-squares gradient ∇L = (2/n) Xᵀ(Xw − y) on 342 Palmer penguins, predicting body mass (kg) from flipper length and bill depth (both centred, in mm). (a) Flipper length varies seven times more than bill depth (standard deviations 14.0 mm and 2.0 mm), so the loss is a narrow valley with condition number 78. The gradient (orange, drawn at a fixed length) is perpendicular to the contours and points almost straight across the valley, not toward the minimum. 40 steps of gradient descent bounce from wall to wall.

(b) At the top orange point, the slope along a unit direction u measured by finite differences equals ‖∇L‖ cos θ = 16.5 cos θ to within 2·10⁻¹⁰: steepest along the gradient, zero along the contour, most negative against it.

(c) With the best fixed learning rate for each, the loss gets within 10⁻⁶ kg² of its minimum after 256 steps in raw millimetres but after 13 steps once each feature is standardized (condition number 3.8).

</div>
