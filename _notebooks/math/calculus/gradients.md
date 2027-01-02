---
title: Partial Derivatives and Gradients
updated: 2027-01-02
order: 2
tags: [calculus]
aliases: [Gradient, Gradients, Partial Derivatives]
---

> **Why it matters.** A real model has not one parameter but often millions. Each parameter has its own slope: how much the loss, the number that measures how wrong the model is, changes when only that parameter moves. The gradient collects all these slopes in one vector, and this vector points in the direction in which the loss increases fastest. Most training methods repeatedly take a small step in the opposite direction.

**Builds on:** [[Derivatives]] · [[Vectors]] · [[Dot Product and Norms]]<br>**Leads to:** [[Chain Rule]] · [[Jacobian, Hessian and Matrix Calculus]] · [[Lagrange Multipliers]] · [[Gradient Descent]]
{: .nb-path}

## The loss as a landscape

Suppose a model has only two parameters, $$x$$ and $$y$$. Every pair $$(x, y)$$ is a place on a map, and the loss at that pair is the height of the ground there. So the loss is a landscape with hills and valleys. We draw it as on a hiking map, with **contour lines**: all points on one line have the same height. East is the direction of larger $$x$$, and north is the direction of larger $$y$$. Standing at one spot:

- A **partial derivative** is the slope you feel when you walk due east (only $$x$$ changes) or due north (only $$y$$ changes).
- The **gradient** is the arrow whose two entries are these two slopes. It points in the steepest uphill direction, at a right angle to the contour line you stand on. Its length is the slope in that direction.
- Walking **against** the gradient is the fastest way down. This is what the training method called gradient descent does.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/gradients.svg" alt="" width="120" height="84">
<div markdown="1">

**On a hillside.** Now stand on one spot of the hillside and turn slowly, all the way round. In how many directions is the ground level? And how does the slope change in between?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="slope-dial" data-config='{}'></div>
<figcaption>Press Play. Left: the contour lines of the landscape f(x, y) = x² + 3y², seen from above. You stand at (1, 1) and the blue arrow is the direction you face. Right: the slope you feel in that direction.</figcaption>
</figure>

What to notice:

- **One direction is steepest up**, the orange arrow. It is the gradient, written ∇f (read “nabla f” or “grad f”). The slope in that direction is 6.32.
- **Exactly the opposite direction is steepest down**, with slope −6.32.
- **Two directions are level.** They run along the contour line, at a right angle to the orange arrow.
- **All other slopes lie on one smooth wave.** Two numbers, the slope to the east (2) and the slope to the north (6), fix the whole wave.

The rest of this note shows where these numbers come from and why the four statements are true. The example is always the function from the widget, $$f(x, y) = x^2 + 3y^2$$. Figure 1 shows its contours and its gradient at several points.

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
<figcaption>Figure 1. Contours of f(x, y) = x² + 3y² at the heights 1, 4, 9 and 16. Each orange arrow is the gradient at the dot where it starts. It is perpendicular to the contour there and points uphill. The arrows are longer where the contours lie closer together. The green arrow −∇f at (1, 1) points in the direction of steepest descent. All arrows are drawn at 0.1 × their true length.</figcaption>
</figure>

## Partial derivatives and the gradient

Start with $$f(x, y) = x^2 + 3y^2$$ at the point $$(1, 1)$$, where $$f = 1 + 3 = 4$$. To get the slope to the east, change only $$x$$ and treat $$y$$ as a fixed number. Then $$3y^2$$ is a constant with derivative 0, and $$x^2$$ has derivative $$2x$$, which is $$2$$ at $$x = 1$$. To get the slope to the north, treat $$x$$ as fixed. Then only $$3y^2$$ counts, with derivative $$6y$$, which is $$6$$ at $$y = 1$$.

These are the two **partial derivatives**. They are written with a curly $$\partial$$ instead of $$d$$: $$\partial f / \partial x = 2x$$ and $$\partial f / \partial y = 6y$$. The gradient collects them in a vector, $$\nabla f(x, y) = (2x, 6y)$$, so $$\nabla f(1, 1) = (2, 6)$$.

We can check the first one with a small step $$h = 0.001$$ to the east: $$\frac{f(1.001, 1) - f(1, 1)}{0.001} = \frac{4.002001 - 4}{0.001} = 2.001 \approx 2$$. ✓

A function can have any number of variables. For $$f(x_1, \dots, x_n)$$, the partial derivative with respect to $$x_i$$ is the limit of the same quotient, where only the $$i$$-th variable changes and the dots stand for the variables that stay fixed:

$$
\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(\dots, x_i + h, \dots) - f(\dots, x_i, \dots)}{h}.
$$

The **gradient** is the vector of all $$n$$ partial derivatives. The bold $$\mathbf{x}$$ is the point $$(x_1, \dots, x_n)$$:

$$
\nabla f(\mathbf{x}) = \left( \frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_n} \right).
$$

## The linear approximation is a dot product

In one variable, a small step $$h$$ changes $$f$$ by about $$f'(x)\, h$$, slope times step ([[Derivatives]]). With several variables the step is a vector $$\mathbf{h}$$, with one entry for each variable. The slope is replaced by the gradient, and the product becomes a [[Dot Product]], the sum of the products of matching entries:

$$
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x}) \cdot \mathbf{h}.
$$

To see why, take two variables and the step $$\mathbf{h} = (h_1, h_2)$$. Walk it in two legs. The first leg changes only $$x_1$$, by $$h_1$$, so $$f$$ changes by about $$\frac{\partial f}{\partial x_1} h_1$$. The second leg changes only $$x_2$$, by $$h_2$$, so $$f$$ changes by about $$\frac{\partial f}{\partial x_2} h_2$$. (The second leg starts at a point that is $$h_1$$ away from the first, so its slope is slightly different. For a smooth $$f$$ and a small $$h_1$$ the difference is small enough to ignore.) Add the two legs. The symbol $$\Delta f$$ means "the change in $$f$$":

$$
\Delta f \approx \frac{\partial f}{\partial x_1} h_1 + \frac{\partial f}{\partial x_2} h_2 = \nabla f \cdot \mathbf{h} .
$$

With $$n$$ variables there are $$n$$ legs and $$n$$ terms. Each partial derivative works like a price: it says how much $$f$$ changes per unit of $$x_i$$. Multiply each price by the amount you move, and add.

Check it at $$(1, 1)$$, where $$\nabla f = (2, 6)$$, with the step $$\mathbf{h} = (0.01, 0.02)$$. The predicted change is $$2 \cdot 0.01 + 6 \cdot 0.02 = 0.14$$. The true value is $$f(1.01, 1.02) = 1.01^2 + 3 \cdot 1.02^2 = 1.0201 + 3.1212 = 4.1413$$. Since $$f(1, 1) = 4$$, the true change is $$0.1413$$.

## Why the gradient points uphill

Stand at $$(1, 1)$$ again, where $$\nabla f = (2, 6)$$, and try a few directions. To compare slopes fairly, every direction must be a step of the same length. So describe each direction by a **unit vector** $$\mathbf{u}$$, an arrow of length 1. You get one by dividing an arrow by its length: $$(1, 1)$$ has length $$\sqrt{1 + 1} = \sqrt2$$, and $$(2, 6)$$ has length $$\sqrt{4 + 36} = \sqrt{40}$$. By the formula above, the change in $$f$$ per unit of distance, which is the slope, is $$\nabla f \cdot \mathbf{u}$$:

| Direction | $$\mathbf{u}$$ | Slope |
| --- | --- | --- |
| East | $$(1, 0)$$ | $$2$$ |
| North | $$(0, 1)$$ | $$6$$ |
| Diagonal | $$(1, 1)/\sqrt2$$ | $$(2 + 6)/\sqrt2 \approx 5.66$$ |
| Along the gradient | $$(2, 6)/\sqrt{40}$$ | $$(2 \cdot 2 + 6 \cdot 6)/\sqrt{40} = \sqrt{40} \approx 6.32$$ |

The gradient direction is the steepest of the four, with the slope 6.32 from the widget. The slope to the north is three times the slope to the east, so the gradient points mostly north.

**Why it beats every other direction.** Walk from $$\mathbf{x}$$ in a unit direction $$\mathbf{u}$$. After a distance $$t$$ you are at $$\mathbf{x} + t\mathbf{u}$$. The linear approximation with the step $$\mathbf{h} = t\mathbf{u}$$ gives $$f(\mathbf{x} + t\mathbf{u}) \approx f(\mathbf{x}) + t\, \nabla f \cdot \mathbf{u}$$. So per unit of distance $$f$$ changes by $$\nabla f \cdot \mathbf{u}$$. This slope is called the **directional derivative**, written $$D_{\mathbf{u}} f$$. A dot product equals the two lengths times the cosine of the angle between the vectors ([[Dot Product and Norms]]), and $$\lVert \mathbf{u} \rVert = 1$$, so

$$
D_{\mathbf{u}} f = \nabla f \cdot \mathbf{u} = \lVert \nabla f \rVert\, \lVert \mathbf{u} \rVert \cos\theta = \lVert \nabla f \rVert \cos\theta ,
$$

where $$\theta$$ (the Greek letter theta) is the angle between $$\mathbf{u}$$ and the gradient. The length $$\lVert \nabla f \rVert$$ is fixed by the place where you stand. Only $$\cos\theta$$ depends on the direction you choose, and it lies between −1 and 1. This is the wave in the widget. It gives three cases:

- $$\theta = 0°$$, $$\mathbf{u}$$ points along $$\nabla f$$: $$\cos\theta = 1$$, and the slope is $$\lVert \nabla f \rVert$$, the largest possible. This is the direction of **steepest ascent**.
- $$\theta = 180°$$, $$\mathbf{u}$$ points along $$-\nabla f$$: $$\cos\theta = -1$$, and the slope is $$-\lVert \nabla f \rVert$$, the most negative possible. This is the direction of **steepest descent**, used by [[Gradient Descent]].
- $$\theta = 90°$$: $$\cos\theta = 0$$, and the slope is 0. You are walking along the contour line. There are two such directions, one on each side of the gradient.

**"Steepest" depends on how you measure a step.** So far all steps had the same ordinary length, the L2 norm. Suppose the rule is different: each coordinate may move by at most a small number $$\epsilon$$ (the Greek letter epsilon). This limits the L∞ norm of the step, its largest entry. To go down as far as possible under this rule, move every coordinate by the full $$\epsilon$$, each in its own downhill direction. That step is $$-\epsilon\, \mathrm{sign}(\nabla f)$$, where $$\mathrm{sign}$$ replaces each entry by $$+1$$ or $$-1$$. At $$(1, 1)$$ both slopes are positive, so the step is $$(-\epsilon, -\epsilon)$$: $$x$$ and $$y$$ move equally far, although $$f$$ is three times steeper in $$y$$. This is one way to understand [[Momentum and Adam|Adam]], a training method covered later that adjusts the step size for each coordinate separately.

### Why the gradient is perpendicular to the contours

A contour is a curve on which $$f$$ is constant. If you walk along it, $$f$$ does not change, so the slope in that direction is 0. Call the direction $$\mathbf{t}$$; it is the direction of the tangent, the line that touches the contour at the point where you stand. By the formula above, $$\nabla f \cdot \mathbf{t} = 0$$, and a dot product of 0 means a right angle.

Check it with numbers. The contour through $$(1, 1)$$ is the curve $$x^2 + 3y^2 = 4$$. A nearby point on it is $$(1.03, 0.9898)$$, because $$1.03^2 + 3 \cdot 0.9898^2 \approx 4$$. To get there you go 0.03 to the east and about 0.01 to the south, so the contour runs in the direction $$(3, -1)$$. And indeed $$(2, 6) \cdot (3, -1) = 6 - 6 = 0$$. ✓

This also explains the spacing in Figure 1. Where the contours lie close together, a short walk crosses many of them, so the height changes fast and the slope $$\lVert \nabla f \rVert$$ is large.

## Stepping against the gradient

One step of gradient descent goes from the current point against the gradient. The learning rate $$\eta$$, a small number we choose, scales the step. From $$(1, 1)$$ with $$\eta = 0.1$$ and the gradient $$(2, 6)$$: $$(1, 1) - 0.1\,(2, 6) = (1 - 0.2,\ 1 - 0.6) = (0.8, 0.4)$$. The height there is $$f(0.8, 0.4) = 0.8^2 + 3 \cdot 0.4^2 = 0.64 + 0.48 = 1.12$$, down from $$4$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":2,"b":6,"lr":0.1,"momentum":0,"steps":12,"start":[1,1]}'></div>
<figcaption>Try it: the same f(x, y) = x² + 3y², written as ½(2x² + 6y²). Each step is −η∇f, so every segment leaves its contour at a right angle. The first step goes from (1, 1) to (0.8, 0.4), as computed above. Click farther out to start elsewhere. Then push η up to 0.3: y now jumps across 0 and changes sign at every step, because each step multiplies it by 1 − 6η = −0.8. Above η = 1/3, the limit found in the next paragraph, the points move farther away from the minimum at every step.</figcaption>
</figure>

**A step can be too long.** With $$\eta = 0.4$$ the step from $$(1, 1)$$ lands at $$(1 - 0.8,\ 1 - 2.4) = (0.2, -1.4)$$, and $$f$$ rises from $$4$$ to $$0.2^2 + 3 \cdot 1.4^2 = 5.92$$. To see why, look at one coordinate at a time. The gradient is $$(2x, 6y)$$, so a step replaces $$x$$ by $$x - \eta \cdot 2x = (1 - 2\eta)\, x$$ and $$y$$ by $$(1 - 6\eta)\, y$$. Every step multiplies $$y$$ by the same factor $$1 - 6\eta$$. If this factor is below $$-1$$, $$y$$ jumps to the other side of 0 and lands farther away than it started, and this happens again at every step. The factor is below $$-1$$ when $$6\eta > 2$$, which means $$\eta > 1/3$$.

| $$\eta$$ | $$x$$ is multiplied by | $$y$$ is multiplied by | $$f$$ after one step |
| --- | --- | --- | --- |
| 0.1 | 0.8 | 0.4 | 1.12 |
| 0.3 | 0.4 | −0.8 | 2.08 |
| 0.4 | 0.2 | −1.4 | 5.92 |

**The gradient does not have to point at the minimum.** It only describes the slope at the current point. At $$(1, 1)$$ the step direction is $$-\nabla f = (-2, -6)$$, three times as far in $$y$$ as in $$x$$. But the minimum is at $$(0, 0)$$, and the way there is $$(-1, -1)$$, equally far in $$x$$ and $$y$$.

Both effects get stronger when the contours are longer and narrower. Across a narrow valley the slope is steep, so the steps mainly jump from one side to the other, and $$\eta$$ must be small to keep these jumps from growing. Along the valley the slope is small, and with a small $$\eta$$ there is little progress. The path then looks like a zig-zag. [[Jacobian, Hessian and Matrix Calculus]] computes how fast this goes from the second derivatives of the loss.

The units of the data can cause exactly this. A length of 2 metres is the number 2, but in millimetres it is 2,000. In a model that multiplies each input number, called a **feature**, by a weight, the slope for a weight is proportional to the size of its feature (the next section shows this). If one feature is in metres and another in millimetres, the slope for the second weight is usually far larger, and the contours of the loss are long and narrow. The usual remedy is to **standardize** every feature: subtract its average and divide by its standard deviation, the typical distance from the average. All features then have a similar size, and the contours become rounder.

## The least-squares gradient, derived

[[Linear Regression]] predicts a number, such as the price of a house, as a weighted sum of features. We have $$n$$ examples with $$d$$ features each.

- $$\mathbf{x}_i$$ is the vector with the features of example $$i$$, and $$x_{ij}$$ is its $$j$$-th feature.
- $$X$$ is the matrix with one example per row, so row $$i$$ is $$\mathbf{x}_i^\top$$.
- $$\mathbf{w}$$ is the vector of the $$d$$ weights that the model learns. The prediction for example $$i$$ is $$\mathbf{x}_i^\top \mathbf{w}$$, and $$X\mathbf{w}$$ contains all $$n$$ predictions.
- $$y_i$$ is the correct value for example $$i$$, called the **target**, and $$\mathbf{y}$$ contains all targets.

The error on example $$i$$ is called its **residual**: $$r_i = \mathbf{x}_i^\top \mathbf{w} - y_i$$, prediction minus target. The loss is the average of the squared residuals, the **mean squared error**:

$$
L(\mathbf{w}) = \frac1n \sum_{i=1}^{n} r_i^2 .
$$

To get the gradient, take one weight at a time and ask: if I raise this weight a little, how does each squared residual change? Average the answers over the examples. Doing this for all $$d$$ weights and writing the results as one vector gives

$$
\nabla_{\mathbf{w}} L = \frac{2}{n} X^\top (X\mathbf{w} - \mathbf{y}) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: can you derive this, one weight at a time?</summary>

Written out, the residual is $$r_i = \sum_j x_{ij} w_j - y_i$$. If only $$w_j$$ changes, $$r_i$$ changes $$x_{ij}$$ times as much. The square $$r_i^2$$ changes $$2r_i$$ times as much as $$r_i$$, because $$\frac{d}{dr} r^2 = 2r$$. Multiply the two rates (this is the [[Chain Rule]], the topic of the next note) and average over the examples:

$$
\frac{\partial L}{\partial w_j} = \frac1n \sum_{i=1}^{n} 2\, r_i\, x_{ij} .
$$

The sum $$\sum_i x_{ij} r_i$$ is the dot product of column $$j$$ of $$X$$ with the vector of residuals $$\mathbf{r} = X\mathbf{w} - \mathbf{y}$$. Column $$j$$ of $$X$$ is row $$j$$ of $$X^\top$$, so this is entry $$j$$ of $$X^\top \mathbf{r}$$. Writing all entries as one vector:

$$
\nabla_{\mathbf{w}} L = \frac{2}{n} X^\top (X\mathbf{w} - \mathbf{y}).
$$

</details>

In words: for each weight, multiply every residual by the feature that this weight multiplies, and add. A weight gets a large slope when its feature is large on the same examples where the errors are large, and when these products do not cancel.

**With numbers.** Fit a line to the three points $$(0, 1), (1, 2), (2, 4)$$. In each pair the first number is the input and the second is the target. A line has two weights: the intercept $$w_1$$ and the slope $$w_2$$, with the prediction $$w_1 + w_2 \cdot \text{input}$$. So the features of each example are 1 and the input, and

$$
X = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{bmatrix}, \qquad \mathbf{y} = \begin{bmatrix} 1 \\ 2 \\ 4 \end{bmatrix} .
$$

Start from $$\mathbf{w} = (0, 0)$$. Every prediction is then 0, and the residuals, prediction minus target, are $$\mathbf{r} = (-1, -2, -4)$$.

1. The intercept's feature is always 1 (the first column of $$X$$), so the first entry of $$X^\top \mathbf{r}$$ is $$1 \cdot (-1) + 1 \cdot (-2) + 1 \cdot (-4) = -7$$.
2. The slope's feature is the input (the second column), so the second entry is $$0 \cdot (-1) + 1 \cdot (-2) + 2 \cdot (-4) = -10$$.
3. There are $$n = 3$$ examples, so multiply by $$2/n = \tfrac23$$: $$\nabla L = \tfrac23 (-7, -10) \approx (-4.67, -6.67)$$.

Both entries are negative: the loss goes down when a weight goes up. So a step against the gradient raises the intercept and the slope. ([[Jacobian, Hessian and Matrix Calculus]] uses the same three points again to find the best line.)

**Check the shapes.** $$X$$ has $$n$$ rows and $$d$$ columns, so $$X^\top$$ is $$d \times n$$. Times $$\mathbf{r}$$, which has $$n$$ entries, it gives a vector with $$d$$ entries, as many as $$\mathbf{w}$$. This is always so: a gradient has one entry for each variable. If your result has a different shape, there is a mistake in it.

Figure 2 uses this gradient on real data. The model predicts the body mass of a penguin from two features, the length of its flipper and the depth of its bill. Both are in millimetres, but the flipper lengths differ much more from penguin to penguin than the bill depths do. That is enough to give the long, narrow contours from the previous section.

<figure class="nb-fig">
<img src="/assets/img/notebook/gradients-penguins.png" alt="Three panels. a: contour lines of the mean squared error over two weights, one per millimetre of flipper length and one per millimetre of bill depth, forming a very narrow, almost vertical valley around the minimum (black cross); orange arrows show the gradient direction at four points, each crossing the contours at a right angle; a blue gradient-descent path zig-zags left and right across the valley and creeps slowly down it. b: the slope of the loss along a unit direction plotted against its angle to the gradient; 24 orange finite-difference measurements sit exactly on the black cosine curve, highest at 0 degrees, zero at 90 and 270, lowest at 180. c: loss above its minimum on a log scale against gradient-descent steps; the standardized-feature run drops below 10 to the minus 8 within about 15 steps, while the raw-unit run falls along a slow straight line and needs about 250 steps to reach 10 to the minus 6." loading="lazy">
<figcaption>Figure 2. The least-squares gradient on 342 penguins. (a) The two axes are the two weights. With the features in millimetres the loss is a narrow valley. The gradient (orange) points across it, and 40 steps of gradient descent (blue) jump from one side to the other. (b) The slope at one point, measured in 24 directions (dots), follows the cosine wave from the widget. (c) The loss above its minimum after each step. With standardized features 13 steps bring it within 10⁻⁶ of the minimum, instead of 256. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## What the rest of the book builds on the gradient

- [[Gradient Descent]] repeats the step $$\boldsymbol\theta \leftarrow \boldsymbol\theta - \eta \nabla L(\boldsymbol\theta)$$, where $$\boldsymbol\theta$$ is the vector of all parameters. [[Stochastic Gradient Descent]] saves work by computing $$\nabla L$$ from a small random part of the data, called a mini-batch.
- [[Backpropagation]] computes $$\nabla L$$ for all weights of a neural network in one go, with the [[Chain Rule]].
- [[Jacobian, Hessian and Matrix Calculus]] covers functions with several outputs, whose gradients form a matrix called the Jacobian. It also covers the Hessian, the matrix of second derivatives, which describes how the loss curves.
- [[Momentum and Adam]] change the gradient before each step: they average it over recent steps, and Adam also rescales each coordinate. [[Convexity]] says for which losses gradient descent is sure to approach the lowest point.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For $$f(x, y) = x^2 y + y$$, compute $$\nabla f(2, 1)$$ and use it to predict the change in $$f$$ for the move $$\mathbf{h} = (0.01, 0.02)$$.</summary>

With $$y$$ fixed, $$\partial f/\partial x = 2xy$$, which is $$2 \cdot 2 \cdot 1 = 4$$. With $$x$$ fixed, $$\partial f/\partial y = x^2 + 1 = 5$$. So $$\nabla f(2, 1) = (4, 5)$$. The predicted change is $$4 \cdot 0.01 + 5 \cdot 0.02 = 0.14$$. The exact values are $$f(2, 1) = 5$$ and $$f(2.01, 1.02) = 5.140902$$, a change of about $$0.1409$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Same function and point, where $$\nabla f = (4, 5)$$. In which unit directions is the slope of $$f$$ zero?</summary>

Those with $$\nabla f \cdot \mathbf{u} = 0$$, which are perpendicular to $$(4, 5)$$. The vector $$(5, -4)$$ is one, because $$4 \cdot 5 + 5 \cdot (-4) = 0$$. Its length is $$\sqrt{25 + 16} = \sqrt{41}$$, so the unit directions are $$\mathbf{u} = \pm (5, -4)/\sqrt{41}$$. These are the two ways along the contour through $$(2, 1)$$ (see [Why the gradient is perpendicular to the contours](#why-the-gradient-is-perpendicular-to-the-contours)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is the gradient the direction of steepest increase, and not just some uphill direction?</summary>

The slope along a unit direction $$\mathbf{u}$$ is $$\nabla f \cdot \mathbf{u} = \lVert \nabla f \rVert \cos\theta$$, where $$\theta$$ is the angle between $$\mathbf{u}$$ and the gradient. Only $$\cos\theta$$ depends on the choice of $$\mathbf{u}$$, and it is largest, 1, when $$\mathbf{u}$$ points along $$\nabla f$$. Any other direction gives a smaller slope.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Does $$-\nabla f$$ point toward the minimum of the function?</summary>

In general no. It is the steepest direction at the point where you stand, and the minimum may lie in another direction. For $$f(x, y) = x^2 + 3y^2$$ at $$(1, 1)$$, $$-\nabla f = (-2, -6)$$, while the way to the minimum at $$(0, 0)$$ is $$(-1, -1)$$. The longer and narrower the contours, the larger this difference can be, and the more gradient descent zig-zags.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">One input feature is measured in metres and another in millimetres. What happens to gradient descent on a linear model, and what is the usual fix?</summary>

The numbers in millimetres are usually much larger, so the loss is much steeper in the weight of that feature. Its contours form a long, narrow valley. The learning rate must be small because of the steep direction, and then progress along the flat direction is very slow. The usual fix is to standardize each feature (subtract its average, divide by its standard deviation), which makes the contours rounder. In Figure 2 this cut the steps needed from 256 to 13.

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5 (Vector Calculus), sections 5.2 (partial differentiation and gradients) and 5.3 (gradients of vector-valued functions).
- [CS229](https://cs229.stanford.edu/main_notes.pdf): the main lecture notes, chapter 1 on linear regression and the LMS / gradient-descent update.
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): "Linear algebra and calculus refresher", the matrix-calculus part (gradient, Hessian).
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3 (Gradient-Based Optimization).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** The least-squares gradient ∇L = (2/n) Xᵀ(Xw − y) on 342 Palmer penguins, predicting body mass (kg) from flipper length and bill depth (both in mm, with the average subtracted). (a) Flipper length varies seven times more than bill depth (standard deviations 14.0 mm and 2.0 mm), so the loss is a narrow valley. Its condition number is 78: the loss curves 78 times more strongly across the valley than along it. The gradient (orange, drawn at a fixed length) is perpendicular to the contours and points almost straight across the valley, not toward the minimum. 40 steps of gradient descent bounce from wall to wall.

(b) At the top orange point, the slope along a unit direction u was measured by finite differences, that is, by taking a tiny step and dividing the change in the loss by its length. It equals ‖∇L‖ cos θ with ‖∇L‖ = 16.5, to within 2·10⁻¹⁰: steepest along the gradient, zero along the contour, most negative against it.

(c) Each run uses the fixed learning rate that works fastest for it. The loss is a squared error in kg, so its unit is kg². It gets within 10⁻⁶ kg² of its minimum after 256 steps with the features in millimetres, but after 13 steps once each feature is standardized (condition number 3.8).

</div>
