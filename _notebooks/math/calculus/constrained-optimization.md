---
title: Constrained Optimization and Lagrange Multipliers
updated: 2027-01-01
order: 6
tags: [calculus, optimization]
aliases: [Lagrange Multipliers]
---

> **Why it matters.** Many problems are "make this as small as possible, but obey these rules": a unit-length direction of maximum variance, a probability vector that sums to 1, a classifier whose margin constraints all hold. Lagrange multipliers turn such constrained problems into ordinary "set the gradient to zero" problems, the KKT conditions extend them to inequalities, and the dual problem they lead to is what support vector machines and the kernel trick are built on.

**Builds on:** [[Partial Derivatives and Gradients]] · [[Jacobian, Hessian and Matrix Calculus]] · [[Taylor Series]]<br>**Leads to:** [[Entropy]] · [[Principal Component Analysis]] · [[Support Vector Machines]] · [[Convexity]]
{: .nb-path}

## A fence of fixed length

You have 20 m of fence and want a rectangular pen of maximum area. With sides $$x$$ and $$y$$ the problem is

$$
\text{maximize } xy \quad \text{subject to} \quad x + y = 10 .
$$

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/constrained-optimization.svg" alt="" width="120" height="84">
<div markdown="1">

**The shape of the pen.** Should the pen be long and thin, or square? And suppose you stand at one point of the line $$x + y = 10$$: how could you tell, without trying the others, that you cannot do better?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="constrained" data-config='{"x":1}'></div>
<figcaption>Press Play. The point walks along the orange line x + y = 10. The thick blue curve joins all pens with the same area as the current one. The blue arrow is ∇f, the orange one ∇g (arrow lengths are not to scale).</figcaption>
</figure>

What to notice:

- **While the blue curve crosses the line, you can do better.** The green arrow shows which way to slide.
- **At (5, 5) the curve only touches the line.** The green arrow has vanished.
- **At that moment the two arrows point the same way.** This is the test we were looking for, and it works for any constraint.

Here you can **substitute**: $$y = 10 - x$$, so the area is $$x(10 - x) = 10x - x^2$$. Its derivative $$10 - 2x$$ is zero at $$x = 5$$, so the best pen is a square, $$x = y = 5$$, with area 25.

Substitution works when you can solve the constraint for one variable. Usually you cannot: "$$w$$ has unit length" in 1000 dimensions, or "the probabilities sum to 1 and none is negative", or a hundred margin constraints at once. We need a method that keeps the constraint as it is.

## At the optimum the gradients line up

Write the problem in standard form: minimize (or maximize) $$f(\mathbf{x})$$ over $$\mathbf{x} \in \mathbb{R}^n$$ subject to $$g(\mathbf{x}) = 0$$. Here $$f$$ is the **objective** and the set where $$g = 0$$ is the **constraint surface** (for the fence, $$g(x, y) = x + y - 10$$, a line).

Start with the fence. Along the line $$x + y = 10$$ you can only move in the direction $$\mathbf{d} = (1, -1)$$ or its opposite. The slope of $$f = xy$$ in that direction is $$\nabla f \cdot \mathbf{d}$$, with $$\nabla f = (y, x)$$.

- At $$(2, 8)$$, $$\nabla f = (8, 2)$$ and the slope is $$8 - 2 = 6$$. Sliding along the line increases the area, so this is not the best pen.
- At $$(5, 5)$$, $$\nabla f = (5, 5)$$ and the slope is $$5 - 5 = 0$$. Sliding in either direction gains nothing to first order.

So at the best pen, $$\nabla f$$ is perpendicular to the line. The gradient of the constraint, $$\nabla g = (1, 1)$$, is perpendicular to the line at every point. Two arrows perpendicular to the same line must be parallel.

The same argument works for any constraint. It uses two facts about [[Gradient|gradients]]. (A point or a move is called **feasible** if it satisfies the constraint.)

1. $$\nabla g$$ is perpendicular to the constraint surface. Moving along the surface keeps $$g = 0$$, so the first-order change $$\nabla g^\top \mathbf{d}$$ is zero for every direction $$\mathbf{d}$$ tangent to it.
2. If $$\nabla f$$ had any component along the surface, you could slide in that direction (or its opposite), stay feasible, and change $$f$$ to first order ([[Taylor Series]]). So at a constrained optimum, $$\nabla f$$ has **no tangent component**.

A vector perpendicular to the surface is a multiple of $$\nabla g$$. So at the optimum

$$
\nabla f(\mathbf{x}^\ast) = -\lambda\, \nabla g(\mathbf{x}^\ast) \quad \text{for some number } \lambda .
$$

The sign is a convention; the number $$\lambda$$ is the **Lagrange multiplier**. Geometrically: the level curve of $$f$$ through the optimum is **tangent** to the constraint. A level curve that crossed the constraint would mean that on one side $$f$$ is higher and on the other lower, so you could still improve.

<figure class="nb-fig">
<svg viewBox="0 0 420 380" width="420" role="img" aria-label="Contours of f = xy and the constraint line x + y = 10 touching at (5, 5), where both gradients point the same way">
<line class="ax" x1="40" y1="360" x2="400" y2="360"/>
<line class="ax" x1="40" y1="360" x2="40" y2="20"/>
<text class="ts tc" x="203.6" y="374">5</text>
<text class="ts" x="22" y="209.5">5</text>
<text class="ts tc" x="367.3" y="374">10</text>
<text class="ts" x="22" y="54.9">10</text>
<text class="ts" x="394" y="354">x</text>
<text class="ts" x="46" y="30">y</text>
<path class="c1" d="M66.8,20.0 L72.4,79.2 L78.1,120.9 L83.7,151.8 L89.4,175.6 L95.0,194.5 L100.7,209.9 L106.3,222.7 L112.0,233.5 L117.6,242.7 L123.3,250.6 L128.9,257.6 L134.6,263.7 L140.2,269.1 L145.8,274.0 L151.5,278.3 L157.1,282.3 L162.8,285.9 L168.4,289.1 L174.1,292.1 L179.7,294.8 L185.4,297.4 L191.0,299.7 L196.7,301.9 L202.3,303.9 L208.0,305.8 L213.6,307.6 L219.3,309.2 L224.9,310.8 L230.6,312.2 L236.2,313.6 L241.9,314.9 L247.5,316.1 L253.2,317.3 L258.8,318.4 L264.5,319.4 L270.1,320.4 L275.7,321.4 L281.4,322.3 L287.0,323.1 L292.7,324.0 L298.3,324.8 L304.0,325.5 L309.6,326.2 L315.3,326.9 L320.9,327.6 L326.6,328.2 L332.2,328.8 L337.9,329.4 L343.5,330.0 L349.2,330.6 L354.8,331.1 L360.5,331.6 L366.1,332.1 L371.8,332.6 L377.4,333.0 L383.1,333.5 L388.7,333.9 L394.4,334.3 L400.0,334.7"/>
<text class="ts" x="386.0" y="330.7">9</text>
<path class="c1" d="M87.6,20.0 L92.9,54.0 L98.2,81.9 L103.5,105.1 L108.8,124.7 L114.1,141.5 L119.4,156.1 L124.7,168.8 L130.0,180.1 L135.3,190.1 L140.6,199.0 L145.8,207.1 L151.1,214.4 L156.4,221.0 L161.7,227.0 L167.0,232.6 L172.3,237.7 L177.6,242.4 L182.9,246.7 L188.2,250.8 L193.5,254.6 L198.8,258.1 L204.1,261.4 L209.4,264.4 L214.7,267.3 L220.0,270.1 L225.3,272.6 L230.6,275.1 L235.9,277.4 L241.2,279.5 L246.4,281.6 L251.7,283.6 L257.0,285.4 L262.3,287.2 L267.6,288.9 L272.9,290.5 L278.2,292.1 L283.5,293.5 L288.8,294.9 L294.1,296.3 L299.4,297.6 L304.7,298.9 L310.0,300.1 L315.3,301.2 L320.6,302.3 L325.9,303.4 L331.2,304.4 L336.5,305.4 L341.8,306.4 L347.1,307.3 L352.3,308.2 L357.6,309.0 L362.9,309.9 L368.2,310.7 L373.5,311.5 L378.8,312.2 L384.1,313.0 L389.4,313.7 L394.7,314.4 L400.0,315.0"/>
<text class="ts" x="386.0" y="311.0">16</text>
<path class="c1 thick" d="M114.4,20.0 L119.2,40.8 L124.1,59.2 L128.9,75.5 L133.7,90.2 L138.6,103.5 L143.4,115.5 L148.3,126.4 L153.1,136.4 L157.9,145.6 L162.8,154.0 L167.6,161.9 L172.5,169.1 L177.3,175.8 L182.2,182.1 L187.0,188.0 L191.8,193.4 L196.7,198.6 L201.5,203.4 L206.4,208.0 L211.2,212.3 L216.0,216.3 L220.9,220.2 L225.7,223.8 L230.6,227.3 L235.4,230.6 L240.2,233.7 L245.1,236.7 L249.9,239.5 L254.8,242.2 L259.6,244.8 L264.5,247.3 L269.3,249.7 L274.1,252.0 L279.0,254.2 L283.8,256.3 L288.7,258.3 L293.5,260.2 L298.3,262.1 L303.2,263.9 L308.0,265.6 L312.9,267.3 L317.7,268.9 L322.5,270.5 L327.4,272.0 L332.2,273.5 L337.1,274.9 L341.9,276.2 L346.7,277.6 L351.6,278.8 L356.4,280.1 L361.3,281.3 L366.1,282.5 L371.0,283.6 L375.8,284.7 L380.6,285.8 L385.5,286.8 L390.3,287.8 L395.2,288.8 L400.0,289.8"/>
<text class="ts" x="386.0" y="285.8">25</text>
<path class="c1" d="M147.1,20.0 L151.4,33.1 L155.7,45.2 L160.0,56.4 L164.3,66.9 L168.5,76.7 L172.8,85.8 L177.1,94.4 L181.4,102.5 L185.7,110.0 L190.0,117.2 L194.3,123.9 L198.5,130.3 L202.8,136.4 L207.1,142.1 L211.4,147.5 L215.7,152.7 L220.0,157.7 L224.3,162.4 L228.5,166.9 L232.8,171.2 L237.1,175.3 L241.4,179.2 L245.7,183.0 L250.0,186.6 L254.3,190.0 L258.6,193.4 L262.8,196.6 L267.1,199.7 L271.4,202.6 L275.7,205.5 L280.0,208.3 L284.3,210.9 L288.6,213.5 L292.8,216.0 L297.1,218.4 L301.4,220.7 L305.7,222.9 L310.0,225.1 L314.3,227.2 L318.6,229.3 L322.8,231.2 L327.1,233.2 L331.4,235.0 L335.7,236.8 L340.0,238.6 L344.3,240.3 L348.6,242.0 L352.9,243.6 L357.1,245.2 L361.4,246.7 L365.7,248.2 L370.0,249.6 L374.3,251.1 L378.6,252.4 L382.9,253.8 L387.1,255.1 L391.4,256.4 L395.7,257.6 L400.0,258.8"/>
<text class="ts" x="148.7" y="32.0">36</text>
<path class="c1" d="M185.8,20.0 L189.4,28.3 L193.0,36.1 L196.7,43.6 L200.3,50.8 L203.9,57.6 L207.6,64.2 L211.2,70.5 L214.8,76.5 L218.5,82.3 L222.1,87.8 L225.7,93.1 L229.4,98.2 L233.0,103.2 L236.6,107.9 L240.2,112.5 L243.9,116.9 L247.5,121.1 L251.1,125.2 L254.8,129.2 L258.4,133.0 L262.0,136.8 L265.7,140.3 L269.3,143.8 L272.9,147.2 L276.6,150.5 L280.2,153.6 L283.8,156.7 L287.4,159.7 L291.1,162.6 L294.7,165.4 L298.3,168.1 L302.0,170.8 L305.6,173.4 L309.2,175.9 L312.9,178.3 L316.5,180.7 L320.1,183.1 L323.8,185.3 L327.4,187.5 L331.0,189.7 L334.6,191.8 L338.3,193.8 L341.9,195.8 L345.5,197.8 L349.2,199.7 L352.8,201.5 L356.4,203.4 L360.1,205.1 L363.7,206.9 L367.3,208.6 L371.0,210.2 L374.6,211.9 L378.2,213.4 L381.8,215.0 L385.5,216.5 L389.1,218.0 L392.7,219.5 L396.4,220.9 L400.0,222.3"/>
<text class="ts" x="187.4" y="32.0">49</text>
<line class="c2 thick" x1="40.0" y1="50.9" x2="367.3" y2="360.0"/>
<text class="t" x="314.4" y="308.4">x + y = 10</text>
<circle class="f2" cx="203.6" cy="205.5" r="5"/>
<line class="c1 thick" x1="203.6" y1="205.5" x2="260.0" y2="152.2"/><polygon class="f1" points="265.8,146.7 262.7,155.1 257.3,149.3"/>
<line class="c2 thick" x1="203.6" y1="205.5" x2="227.3" y2="183.1"/><polygon class="f2" points="233.1,177.6 230.0,186.0 224.5,180.2"/>
<text class="t" x="271.8" y="150.7">∇f = (5, 5)</text>
<text class="t" x="241.1" y="195.6">∇g = (1, 1)</text>
<text class="t" x="159.6" y="223.5">(5, 5)</text>
<text class="ts" x="300" y="60">contours xy = c</text>
</svg>
<figcaption>Figure 1. Maximizing f = xy on the line x + y = 10 (orange). The blue curves are level sets xy = 9, 16, 25, 36, 49. Moving along the line, f rises until the line just touches the level set xy = 25 at (5, 5), and falls after. There the contour is tangent to the line, so ∇f = (y, x) = (5, 5) and ∇g = (1, 1) point the same way: ∇f = 5 ∇g. (Arrow lengths are not to scale.)</figcaption>
</figure>

## The Lagrangian

Package the objective and the constraint into one function, the **Lagrangian**:

$$
\mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) + \lambda\, g(\mathbf{x}) .
$$

Set all its partial derivatives to zero:

$$
\nabla_{\mathbf{x}} \mathcal{L} = \nabla f + \lambda \nabla g = 0, \qquad \frac{\partial \mathcal{L}}{\partial \lambda} = g(\mathbf{x}) = 0 .
$$

The first equation is the tangency condition; the second is the constraint itself. So the constrained problem in $$n$$ variables becomes an unconstrained stationarity problem in $$n + 1$$ variables. With $$m$$ equality constraints $$g_1, \dots, g_m$$ you add one multiplier per constraint, $$\mathcal{L} = f + \sum_i \lambda_i g_i$$, and $$\nabla f$$ must lie in the span of the $$\nabla g_i$$.

**The fence again.** Maximize $$f = xy$$ with $$g = x + y - 10$$. Maximizing $$f$$ is minimizing $$-f$$, but for stationarity the sign does not matter; take $$\mathcal{L} = xy - \lambda (x + y - 10)$$:

1. $$\partial \mathcal{L} / \partial x = y - \lambda = 0$$, so $$y = \lambda$$.
2. $$\partial \mathcal{L} / \partial y = x - \lambda = 0$$, so $$x = \lambda$$.
3. $$\partial \mathcal{L} / \partial \lambda = -(x + y - 10) = 0$$, so $$2\lambda = 10$$ and $$\lambda = 5$$.

So $$x = y = 5$$, area 25, as before, without solving the constraint for a variable.

### What the multiplier means

The multiplier $$\lambda$$ also has a meaning of its own. It is the **price of the constraint**: how fast the best achievable value changes when you relax the constraint. Replace 10 by a budget $$c$$. The best pen is $$x = y = c/2$$ with area $$f^\ast(c) = c^2/4$$, so

$$
\frac{d f^\ast}{d c} = \frac{c}{2} = 5 \quad \text{at } c = 10,
$$

exactly the $$\lambda$$ we found. Raising the budget $$x + y$$ from 10 to 10.1 adds about $$5 \times 0.1 = 0.5$$ m² of area (exactly $$5.05^2 - 25 = 0.5025$$). The sign follows the convention: here $$\mathcal{L} = f - \lambda g$$; with $$\mathcal{L} = f + \lambda g$$ the same rate is $$-\lambda$$. In economics $$\lambda$$ is called a shadow price; in the SVM below, a large multiplier marks a training point that holds the solution in place.

### Checking a stationary point

The Lagrange conditions are necessary, not sufficient: they find maxima, minima and saddle points on the constraint alike, and you still compare the candidates (or use [[Convexity]] to know there is only one). They also need $$\nabla g \neq 0$$ at the optimum; if the constraint surface has a kink or a cusp there, the tangency argument breaks.

## Three results from one method

The same method gives three results that are used in many other notes.

### The maximum-entropy distribution is uniform

If all you know is that the probabilities add up to 1, nothing singles out any outcome. The most uncertain choice treats them all alike: $$1/K$$ each.

The [[Entropy]] $$H(p) = -\sum_k p_k \log p_k$$ of a distribution $$p = (p_1, \dots, p_K)$$ over $$K$$ outcomes measures this uncertainty. It is 0 when one outcome is certain, and it grows as the probability is spread out. So the question is: which $$p$$ has the largest $$H(p)$$? The constraint is $$\sum_k p_k = 1$$. With $$\mathcal{L} = -\sum_k p_k \log p_k + \lambda \big(\sum_k p_k - 1\big)$$:

$$
\frac{\partial \mathcal{L}}{\partial p_k} = -\log p_k - 1 + \lambda = 0 \quad \Rightarrow \quad p_k = e^{\lambda - 1} .
$$

The right side does not depend on $$k$$, so all $$p_k$$ are equal, and the constraint gives $$p_k = 1/K$$, with $$H = \log K$$. (We ignored $$p_k \ge 0$$; it turns out inactive, which the KKT section below makes precise.)

### Softmax is a maximum-entropy choice

Reward high scores, but also reward spreading the probability. The best compromise between the two wishes is exactly the softmax. The temperature $$T$$ says how much the spread is worth.

In symbols: maximize $$\sum_k p_k z_k + T\, H(p)$$ over distributions $$p$$, where $$z_k$$ are scores and $$T > 0$$ is a temperature. The first term wants all mass on the best score, the second wants spread. For two outcomes with scores 1 and 0, and $$T = 1$$:

| $$p$$ | Average score | Entropy | Total |
| --- | --- | --- | --- |
| $$(1, 0)$$, all on the best | 1 | 0 | 1 |
| $$(0.5, 0.5)$$, evenly spread | 0.5 | 0.693 | 1.193 |
| $$(0.731, 0.269)$$, the softmax | 0.731 | 0.582 | 1.313 |

The softmax has the highest total. To see that it always wins, add the constraint $$\sum_k p_k = 1$$ with a multiplier, as before. Stationarity gives $$z_k - T(\log p_k + 1) + \lambda = 0$$, so $$\log p_k = z_k / T + \text{const}$$ and, after normalizing,

$$
p_k = \frac{e^{z_k / T}}{\sum_j e^{z_j / T}} .
$$

This is [[Softmax]] with temperature: the distribution that collects the most score for a given amount of randomness. The same calculation gives the optimal policy of entropy-regularized RL and the closed form behind [[RLHF and DPO|DPO]].

### The direction of maximum variance is the top eigenvector

Turn a unit arrow $$\mathbf{w}$$ until the data are most spread out along it. At the best angle the two gradients line up again, and here that condition reads $$\Sigma\mathbf{w} = \lambda\mathbf{w}$$: an eigenvector.

[[Principal Component Analysis]] looks for the unit vector $$\mathbf{w}$$ along which data with covariance $$\Sigma$$ vary most: maximize $$\mathbf{w}^\top \Sigma \mathbf{w}$$ subject to $$\mathbf{w}^\top \mathbf{w} = 1$$. Without the constraint the objective grows without bound by scaling $$\mathbf{w}$$. With $$\mathcal{L} = \mathbf{w}^\top \Sigma \mathbf{w} - \lambda(\mathbf{w}^\top \mathbf{w} - 1)$$ and the identities from [[Jacobian, Hessian and Matrix Calculus]]:

$$
\nabla_{\mathbf{w}} \mathcal{L} = 2\Sigma \mathbf{w} - 2\lambda \mathbf{w} = 0 \quad \Rightarrow \quad \Sigma \mathbf{w} = \lambda \mathbf{w} .
$$

The stationary points are the [[Eigenvectors|eigenvectors]] of $$\Sigma$$, and at each one the objective is $$\mathbf{w}^\top \Sigma \mathbf{w} = \lambda\, \mathbf{w}^\top \mathbf{w} = \lambda$$. So the maximum is the eigenvector with the **largest eigenvalue**, and the multiplier is the variance captured. For $$\Sigma = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$ the answer is $$\mathbf{w} = (1, 1)/\sqrt2$$ with variance 3; the other stationary point, $$(1, -1)/\sqrt2$$ with variance 1, is the minimum.

## Inequality constraints and the KKT conditions

Most real constraints are inequalities: a probability is $$\ge 0$$, a margin is $$\ge 1$$, a norm is $$\le r$$. Write them as $$h_j(\mathbf{x}) \le 0$$ and minimize $$f$$. At the optimum each inequality is in one of two states.

- **Inactive** ($$h_j < 0$$): the point is strictly inside, the constraint has no say locally, and it should not affect the gradient condition.
- **Active** ($$h_j = 0$$): the point is on the boundary, like standing against a wall. The downhill direction $$-\nabla f$$ may now point straight into the wall, because you cannot go there. It must not point along the wall or back into the allowed region: you could then still lower $$f$$.

The example below shows both states. (In a corner several walls push back together; the stationarity condition below covers that case.)

### A one-dimensional example

Minimize $$f(x) = (x - 2)^2$$ subject to $$x \le c$$, i.e. $$h(x) = x - c \le 0$$, with Lagrangian $$\mathcal{L} = (x - 2)^2 + \mu (x - c)$$ and multiplier $$\mu$$.

- **$$c = 3$$.** The unconstrained minimum $$x = 2$$ is feasible. The constraint is inactive, $$\mu = 0$$, and $$f'(2) = 0$$.
- **$$c = 1$$.** The minimum is pushed against the wall, $$x^\ast = 1$$. Stationarity gives $$2(1 - 2) + \mu = 0$$, so $$\mu = 2$$. The objective would like to move right (its derivative is $$-2$$) and the wall pushes back with force $$\mu = 2$$.

As before, the multiplier is a price: $$f^\ast(c) = (c - 2)^2$$ for $$c < 2$$, and $$-\,df^\ast/dc = 2(2 - c) = 2$$ at $$c = 1$$. Loosening the wall by a small $$\delta$$ lowers the best loss by about $$2\delta$$.

### The four conditions

The **Karush–Kuhn–Tucker (KKT) conditions** collect this into one list. For minimizing $$f$$ subject to $$g_i(\mathbf{x}) = 0$$ and $$h_j(\mathbf{x}) \le 0$$, with $$\mathcal{L} = f + \sum_i \lambda_i g_i + \sum_j \mu_j h_j$$, an optimum (under mild regularity conditions) satisfies:

1. **Stationarity:** $$\nabla f + \sum_i \lambda_i \nabla g_i + \sum_j \mu_j \nabla h_j = 0$$.
2. **Primal feasibility:** $$g_i(\mathbf{x}) = 0$$ and $$h_j(\mathbf{x}) \le 0$$.
3. **Dual feasibility:** $$\mu_j \ge 0$$. The wall can only push, not pull.
4. **Complementary slackness:** $$\mu_j\, h_j(\mathbf{x}) = 0$$ for each $$j$$. Either the constraint is active ($$h_j = 0$$) or its multiplier is zero ($$\mu_j = 0$$).

Complementary slackness is the formal version of the two cases above, and it is what makes support vector machines sparse.

Figure 2 checks the conditions on a real fit: least squares with a budget on the size of the weights, $$h(\mathbf{w}) = \lVert \mathbf{w} \rVert^2 - c \le 0$$. Stationarity reads $$2A\mathbf{w} - 2\mathbf{b} + 2\mu\mathbf{w} = 0$$ (with $$A = X^\top X / n$$, $$\mathbf{b} = X^\top \mathbf{y} / n$$), so for each $$\mu$$ the candidate is $$\mathbf{w} = (A + \mu I)^{-1}\mathbf{b}$$, and $$\mu$$ is tuned until the budget is met exactly.

<figure class="nb-fig">
<img src="/assets/img/notebook/constrained-optimization-penguins.png" alt="Three panels. a: grey elliptical contours of a least-squares loss over two weights, an orange disc of radius 0.4 for the constraint, and the constrained optimum on the disc's edge where a blue contour just touches the circle; at that point a blue arrow (gradient of the loss) points into the disc and an orange arrow (gradient of the constraint) points out of it along the same line; a dashed curve runs from the origin through the optimum to the unconstrained minimum outside the disc. b: the best achievable loss against the budget c, falling steeply and flattening at c = 0.46, with a dashed tangent of slope −0.62 at c = 0.16. c: the multiplier μ from the KKT conditions against c as a black curve falling from about 10 to 0 at c = 0.46, with orange dots for numerically measured slopes lying exactly on it." loading="lazy">
<figcaption>Figure 2. Fitting a line to penguin data with a budget on the size of the weights. (a) The best allowed point is where a loss contour first touches the circle, and there the two gradients line up again. (b) The multiplier is the slope of this curve: the gain from a slightly larger budget. (c) Once the budget is large enough, the constraint stops mattering and the multiplier is 0. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Duality

The Lagrangian also gives a second, often easier, problem. It looks for the best guaranteed lower bound on the answer.

**An example.** Minimize $$x^2$$ subject to $$x \ge 1$$, i.e. $$h = 1 - x \le 0$$. The answer is 1, at $$x = 1$$. Suppose you did not know it.

1. Drop the constraint and add a price $$\mu \ge 0$$ for breaking it: minimize $$x^2 + \mu(1 - x)$$ over all $$x$$.
2. At every allowed point $$1 - x \le 0$$, so this new function is never above $$x^2$$ there. Its minimum over all $$x$$ is therefore never above the true answer.
3. The minimum is at $$x = \mu/2$$, and its value is $$q(\mu) = \mu - \mu^2/4$$.

So each price gives a floor that the true answer cannot be below:

| $$\mu$$ | Floor $$q(\mu)$$ |
| --- | --- |
| 0 | 0 |
| 1 | 0.75 |
| 2 | 1 |
| 3 | 0.75 |

The highest floor is 1, at $$\mu = 2$$, and here it equals the true answer. This $$\mu = 2$$ is also the multiplier in the KKT conditions: $$2x - \mu = 0$$ at $$x = 1$$.

**In general.** For fixed multipliers, minimize the Lagrangian over $$\mathbf{x}$$ with no constraints at all. That defines the **dual function**

$$
q(\lambda, \mu) = \min_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \lambda, \mu) .
$$

For any $$\lambda$$ and any $$\mu \ge 0$$, the value of $$q$$ is a guaranteed floor: no allowed point can go below it (**weak duality**). Looking for the highest of these floors is the **dual problem**. Its value $$d^\ast$$ can never exceed the true optimum $$p^\ast$$, and what is left between them is the **duality gap**.

<details class="nb-more" markdown="1">
<summary markdown="span">The proof, and the dual problem written out</summary>

**Weak duality.** Let $$\tilde{\mathbf{x}}$$ be any feasible point and $$\mu \ge 0$$. Then $$g_i(\tilde{\mathbf{x}}) = 0$$ and $$\mu_j h_j(\tilde{\mathbf{x}}) \le 0$$, so

$$
q(\lambda, \mu) \le \mathcal{L}(\tilde{\mathbf{x}}, \lambda, \mu) = f(\tilde{\mathbf{x}}) + \sum_j \mu_j h_j(\tilde{\mathbf{x}}) \le f(\tilde{\mathbf{x}}) .
$$

Every dual value is a lower bound on every feasible value, so the best bound, the **dual problem** $$d^\ast = \max_{\lambda,\, \mu \ge 0} q(\lambda, \mu)$$, satisfies $$d^\ast \le p^\ast$$, the primal optimum. The difference $$p^\ast - d^\ast \ge 0$$ is the **duality gap**. The dual function is a minimum of functions that are affine in $$(\lambda, \mu)$$, so it is always concave: the dual problem is a nice one even when the primal is not.

</details>

**Strong duality.** For [[Convexity|convex]] problems (convex $$f$$ and $$h_j$$, affine $$g_i$$) and a strictly feasible point (Slater's condition), the gap is zero: $$d^\ast = p^\ast$$, and the KKT conditions are not only necessary but sufficient.

The example above is such a problem: its highest floor, 1, equals the true optimum, so the gap is zero.

## The SVM dual only needs dot products

A hard-margin [[Support Vector Machines|support vector machine]] separates points $$\mathbf{x}_i$$ with labels $$y_i \in \{-1, +1\}$$ by the hyperplane $$\mathbf{w}^\top \mathbf{x} + b = 0$$ with the widest margin:

$$
\min_{\mathbf{w}, b} \ \tfrac12 \lVert \mathbf{w} \rVert^2 \quad \text{subject to} \quad y_i(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1, \quad i = 1, \dots, n .
$$

The constraint says that every point lies on its correct side, outside the empty strip between the two classes. That strip is the margin. Its width is $$2/\lVert \mathbf{w} \rVert$$, so making $$\mathbf{w}$$ short makes the margin wide.

Give every point its own multiplier $$\alpha_i$$ and form the dual, as in the previous section: minimize the Lagrangian over $$\mathbf{w}$$ and $$b$$, which removes them. What remains is a problem about the $$\alpha_i$$ only, and in it the data appear only as dot products $$\mathbf{x}_i^\top \mathbf{x}_j$$. The weights come back as $$\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$$.

<details class="nb-more" markdown="1">
<summary markdown="span">From the margin problem to its dual, step by step</summary>

Give constraint $$i$$ the multiplier $$\alpha_i \ge 0$$. The Lagrangian is

$$
\mathcal{L} = \tfrac12 \lVert \mathbf{w} \rVert^2 + \sum_i \alpha_i \big(1 - y_i(\mathbf{w}^\top \mathbf{x}_i + b)\big) .
$$

Minimize over $$\mathbf{w}$$ and $$b$$:

$$
\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{w} - \sum_i \alpha_i y_i \mathbf{x}_i = 0 \quad \Rightarrow \quad \mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i ,
$$

$$
\frac{\partial \mathcal{L}}{\partial b} = -\sum_i \alpha_i y_i = 0 .
$$

Substitute back. The $$b$$ term vanishes by the second condition, and $$\sum_i \alpha_i y_i \mathbf{w}^\top \mathbf{x}_i = \mathbf{w}^\top \mathbf{w}$$ by the first, so $$\tfrac12 \lVert \mathbf{w} \rVert^2 - \lVert \mathbf{w} \rVert^2 = -\tfrac12 \lVert \mathbf{w} \rVert^2$$ and the dual is

$$
\max_{\alpha \ge 0} \ \sum_i \alpha_i - \frac12 \sum_i \sum_j \alpha_i \alpha_j\, y_i y_j\, \mathbf{x}_i^\top \mathbf{x}_j \quad \text{subject to} \quad \sum_i \alpha_i y_i = 0 .
$$

</details>

The SVM chapter builds on two consequences.

- **Sparsity.** By complementary slackness, $$\alpha_i > 0$$ only for points exactly on the margin, $$y_i(\mathbf{w}^\top \mathbf{x}_i + b) = 1$$. These **support vectors** alone determine $$\mathbf{w}$$; moving any other point (without crossing the margin) changes nothing.
- **Kernels.** The data enter only through dot products $$\mathbf{x}_i^\top \mathbf{x}_j$$, and so does prediction, since $$\mathbf{w}^\top \mathbf{x} = \sum_i \alpha_i y_i\, \mathbf{x}_i^\top \mathbf{x}$$. Replace every dot product by a kernel $$k(\mathbf{x}_i, \mathbf{x}_j)$$, a dot product in some feature space, and you get a nonlinear classifier without ever computing the features.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it by hand: which line separates $$(1, 1)$$ from $$(-1, -1)$$ with the widest margin?</summary>

Take $$\mathbf{x}_1 = (1, 1)$$ with $$y_1 = +1$$ and $$\mathbf{x}_2 = (-1, -1)$$ with $$y_2 = -1$$. The constraint $$\alpha_1 y_1 + \alpha_2 y_2 = 0$$ forces $$\alpha_1 = \alpha_2 = \alpha$$. The four terms $$y_i y_j \mathbf{x}_i^\top \mathbf{x}_j$$ are all $$2$$, so the dual objective is $$2\alpha - \tfrac12 \cdot 8\alpha^2 = 2\alpha - 4\alpha^2$$, maximized at $$\alpha = 1/4$$ with value $$1/4$$. Then $$\mathbf{w} = \tfrac14 (1, 1) - \tfrac14 (-1, -1) = (\tfrac12, \tfrac12)$$ and $$b = 0$$. Check: the primal value $$\tfrac12 \lVert \mathbf{w} \rVert^2 = \tfrac14$$ equals the dual value (zero gap); both points have $$y_i \mathbf{w}^\top \mathbf{x}_i = 1$$, so both are support vectors; and the margin width $$2/\lVert \mathbf{w} \rVert = 2\sqrt2$$ is the full distance between the points.

</details>

## Constraints in modern ML

Hard constraints are rarer in deep learning than in classical ML, but the ideas reappear.

- **Penalties are multipliers in disguise.** For a convex loss, minimizing $$L(\theta) + \lambda \lVert \theta \rVert^2$$ ([[Regularization]]) is the Lagrangian of "minimize $$L$$ subject to $$\lVert \theta \rVert^2 \le r$$" for a matching budget $$r$$; turning the weight-decay knob is choosing the price instead of the budget.
- **KL constraints.** Trust-region methods in [[Policy Gradients]] and the KL penalty of [[RLHF and DPO|RLHF]] keep a new policy close to an old one; the penalty coefficient plays the role of a multiplier, and some methods adapt it like a dual variable.
- **Projections.** Simple constraints (a probability simplex, a norm ball) are often handled by taking a gradient step and projecting back onto the feasible set, which is what the KKT conditions of "nearest feasible point" compute.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Use a Lagrange multiplier to minimize $$x^2 + y^2$$ subject to $$x + 2y = 5$$.</summary>

With $$\mathcal{L} = x^2 + y^2 + \lambda(x + 2y - 5)$$: $$2x + \lambda = 0$$ and $$2y + 2\lambda = 0$$, so $$x = -\lambda/2$$ and $$y = -\lambda$$. The constraint gives $$-5\lambda/2 = 5$$, so $$\lambda = -2$$, the point is $$(1, 2)$$ and the minimum is 5. Check: $$\nabla f = (2, 4)$$ is a multiple of $$\nabla g = (1, 2)$$, as tangency requires.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why must $$\nabla f$$ be a multiple of $$\nabla g$$ at a constrained optimum?</summary>

$$\nabla g$$ is perpendicular to the constraint surface. If $$\nabla f$$ had a component along the surface, you could move a little in that direction (or the opposite one), stay feasible and improve $$f$$. So at the optimum $$\nabla f$$ has no tangent part, which means it is parallel to $$\nabla g$$ (see [At the optimum the gradients line up](#at-the-optimum-the-gradients-line-up)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You solve the Lagrange equations and find a stationary point. Can you conclude that it is the minimum?</summary>

Not by itself. The conditions are necessary, not sufficient: maxima, minima and saddle points on the constraint all satisfy them. In the PCA problem, for example, both eigenvectors are stationary but one is the maximum and the other the minimum. Compare the candidates, or use [[Convexity]]: for a convex problem the KKT conditions are also sufficient.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the fence problem the multiplier is $$\lambda = 5$$. Without solving again, about how much area do you gain if $$x + y$$ may be 10.2 instead of 10?</summary>

The multiplier is the price of the constraint, $$df^\ast/dc = 5$$, so the gain is about $$5 \times 0.2 = 1$$ m². The exact value is $$5.1^2 - 25 = 1.01$$ m².

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After training a hard-margin SVM, you delete a training point whose multiplier is $$\alpha_i = 0$$ and train again. What changes?</summary>

Nothing. A point with $$\alpha_i = 0$$ is not a support vector: neither $$\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$$ nor $$\sum_i \alpha_i y_i = 0$$ uses it. So the old $$\mathbf{w}$$, $$b$$ and the other multipliers still satisfy all the KKT conditions of the smaller problem, and because that problem is convex, they are its solution. Only points on the margin, with $$\alpha_i > 0$$, hold the solution in place.

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/): ch. 7 (Continuous Optimization), section 7.2 on constrained optimization and Lagrange multipliers.
- [Boyd & Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/): ch. 5 (Duality), the Lagrangian, the dual problem and the KKT conditions.
- [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf): the support vector machine chapter, its section on Lagrange duality.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Least squares on 342 Palmer penguins (body mass in kg from standardized flipper length and bill length, which are correlated at 0.66), subject to ‖w‖² ≤ c. (a) The unconstrained minimum w = (0.68, 0.03) lies outside the budget c = 0.16. The constrained optimum w\* = (0.37, 0.14) is where a contour of L first touches the circle. There ∇L and ∇h are antiparallel, ∇L = −μ∇h with μ = 0.62, which is stationarity of the Lagrangian. The dashed curve collects the optima for every budget.

(b) The best loss f\*(c) has slope −μ at c = 0.16: raising the budget to 0.17 lowers the loss by 0.0059 kg², about 0.62 × 0.01.

(c) The multiplier from the KKT conditions (black) equals the measured −df\*/dc (dots, finite differences) to within 2·10⁻⁷. Past c = 0.46, the size of the unconstrained solution, the constraint is inactive and complementary slackness sets μ = 0. Read the other way, μ is the weight-decay coefficient of ridge regression (usually written λ): choosing it is choosing the price instead of the budget.

</div>
