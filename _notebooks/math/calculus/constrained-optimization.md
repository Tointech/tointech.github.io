---
title: Constrained Optimization and Lagrange Multipliers
updated: 2027-01-02
order: 6
tags: [calculus, optimization]
aliases: [Lagrange Multipliers]
---

> **Why it matters.** Many problems ask for the smallest or largest value of something while a rule must be obeyed: the best probabilities, but they must sum to 1; or the best direction, but the vector must have length 1. In such problems the gradient at the best point is usually not zero, so "set the gradient to zero" does not find it. The method of Lagrange multipliers adds one new variable per rule, and then setting derivatives to zero works again. The KKT conditions extend it to rules with "at most" or "at least". Both are used later to explain softmax, principal component analysis and support vector machines.

**Builds on:** [[Partial Derivatives and Gradients]] · [[Jacobian, Hessian and Matrix Calculus]] · [[Taylor Series]]<br>**Leads to:** [[Entropy]] · [[Principal Component Analysis]] · [[Support Vector Machines]] · [[Convexity]]
{: .nb-path}

## A fence of fixed length

You have 20 m of fence and want a rectangular pen of maximum area. With sides $$x$$ and $$y$$, in metres, the area is $$xy$$. The fence has two sides of each length, so $$2x + 2y = 20$$, or $$x + y = 10$$. The problem is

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
<figcaption>Press Play. The point walks along the orange line x + y = 10. Each point stands for one pen with sides x and y. The thick blue curve joins all pens with the same area as the current one. The blue arrow ∇f is the gradient of the area f = xy. The orange arrow ∇g is the gradient of g = x + y − 10, which is zero on the line (arrow lengths are not to scale).</figcaption>
</figure>

What to notice:

- **While the blue curve crosses the line, you can do better.** The green arrow shows which way along the line the area grows.
- **At (5, 5) the curve only touches the line.** The green arrow is gone: no direction along the line increases the area.
- **At (5, 5) the blue and the orange arrow point the same way.** At the other points they do not. This is a way to recognize the best point without trying the others, and the next section shows why it works.

In this example there is also a shorter way, **substitution**. The constraint gives $$y = 10 - x$$, so the area is $$x(10 - x) = 10x - x^2$$. Its derivative $$10 - 2x$$ is zero at $$x = 5$$, so the best pen is a square, $$x = y = 5$$, with area 25.

Substitution works when you can solve the constraint for one variable. Often this is difficult. If a vector with 1000 entries must have length 1, solving for one entry gives a square root of all the others, with two possible signs. If there are a hundred constraints, you would have to solve all of them together. So we need a method that keeps the constraint as it is.

## At the optimum the gradients line up

In general, we minimize or maximize a function $$f(\mathbf{x})$$ of a vector $$\mathbf{x}$$ with $$n$$ entries, and only points with $$g(\mathbf{x}) = 0$$ are allowed. The function $$f$$ is called the **objective**. The set of points where $$g = 0$$ is called the **constraint surface**. For the fence, $$f(x, y) = xy$$ and $$g(x, y) = x + y - 10$$, and the constraint surface is a line.

Start with the fence. Along the line $$x + y = 10$$, if $$x$$ grows by 1, $$y$$ must fall by 1. So you can only move in the direction $$\mathbf{d} = (1, -1)$$ or the opposite one. How much $$f$$ changes for such a move is given, for small moves, by the dot product $$\nabla f \cdot \mathbf{d}$$ ([[Partial Derivatives and Gradients]]). The partial derivatives of $$xy$$ are $$y$$ and $$x$$, so $$\nabla f = (y, x)$$.

- At $$(2, 8)$$, $$\nabla f = (8, 2)$$ and the dot product is $$8 \cdot 1 + 2 \cdot (-1) = 6$$. Moving in the direction $$\mathbf{d}$$ increases the area, so this is not the best pen.
- At $$(5, 5)$$, $$\nabla f = (5, 5)$$ and the dot product is $$5 - 5 = 0$$. The slope is zero in both directions along the line.

A dot product of zero means a right angle. So at the best pen, $$\nabla f$$ is perpendicular to the line. The gradient of the constraint, $$\nabla g = (1, 1)$$, is perpendicular to the line at every point, because $$(1, 1) \cdot (1, -1) = 0$$. In the plane, two arrows perpendicular to the same line are parallel.

The same argument works for other constraints. A point is called **feasible** if it satisfies the constraint. A direction is called **tangent** to the constraint surface at a point if it runs along the surface there. Two facts are needed:

1. $$\nabla g$$ is perpendicular to the constraint surface. Along the surface $$g$$ stays 0, so its slope $$\nabla g^\top \mathbf{d}$$ is zero for every tangent direction $$\mathbf{d}$$.
2. At the best point, $$\nabla f$$ is also perpendicular to the surface. Suppose its slope $$\nabla f^\top \mathbf{d}$$ were not zero for some tangent direction $$\mathbf{d}$$. Then a small move in that direction would make $$f$$ larger and a small move in the opposite direction would make it smaller ([[Taylor Series]]). Both moves stay on the surface, so the point would be neither the maximum nor the minimum.

One equation $$g = 0$$ removes one direction of movement, so only one direction is perpendicular to the surface, the direction of $$\nabla g$$ (if $$\nabla g$$ is not zero). So $$\nabla f$$ must be a multiple of $$\nabla g$$. Writing $$\mathbf{x}^\ast$$ for the best point, also called the **optimum**:

$$
\nabla f(\mathbf{x}^\ast) = -\lambda\, \nabla g(\mathbf{x}^\ast) \quad \text{for some number } \lambda .
$$

The number $$\lambda$$ (the Greek letter lambda) is called the **Lagrange multiplier**. The minus sign is a choice that makes the next formula simpler. For the fence, $$(5, 5) = 5 \cdot (1, 1)$$, so with this sign $$\lambda = -5$$.

You can also see this in the level curves of $$f$$, the curves on which $$f$$ has the same value. At the optimum the level curve is tangent to the constraint: it touches it without crossing. If it crossed, the constraint would have points with a higher $$f$$ on one side of the curve and points with a lower $$f$$ on the other, so you could still do better.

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
<figcaption>Figure 1. Maximizing f = xy on the line x + y = 10 (orange). Each blue curve is a level curve, along which the area xy has the same value: 9, 16, 25, 36 or 49. Moving along the line, f rises until the line just touches the curve xy = 25 at (5, 5), and falls after that. There the curve is tangent to the line, so ∇f = (y, x) = (5, 5) and ∇g = (1, 1) point the same way: ∇f = 5 ∇g. (Arrow lengths are not to scale.)</figcaption>
</figure>

## The Lagrangian

At the optimum two things must hold: $$\nabla f + \lambda \nabla g = 0$$ and $$g = 0$$. Both can be obtained from one function, the **Lagrangian**:

$$
\mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) + \lambda\, g(\mathbf{x}) .
$$

Set all its partial derivatives to zero. Here $$\nabla_{\mathbf{x}}$$ is the gradient with respect to the entries of $$\mathbf{x}$$ only:

$$
\nabla_{\mathbf{x}} \mathcal{L} = \nabla f + \lambda \nabla g = 0, \qquad \frac{\partial \mathcal{L}}{\partial \lambda} = g(\mathbf{x}) = 0 .
$$

The first equation says that the two gradients are parallel, and the second is the constraint itself. A point where all these derivatives are zero is called a **stationary point** of $$\mathcal{L}$$. So a problem in $$n$$ variables with a constraint becomes a system of equations in $$n + 1$$ variables, the entries of $$\mathbf{x}$$ and $$\lambda$$.

If there are $$m$$ constraints $$g_1 = 0, \dots, g_m = 0$$, each gets its own multiplier, and $$\mathcal{L} = f + \sum_i \lambda_i g_i$$. Then $$\nabla f$$ must be a sum of multiples of the gradients $$\nabla g_i$$.

**The fence again.** Here $$f = xy$$ and $$g = x + y - 10$$. We may also write the multiplier with a minus sign, $$\mathcal{L} = xy - \lambda (x + y - 10)$$. This finds the same point, only $$\lambda$$ changes its sign, and here it comes out positive:

1. $$\partial \mathcal{L} / \partial x = y - \lambda = 0$$, so $$y = \lambda$$.
2. $$\partial \mathcal{L} / \partial y = x - \lambda = 0$$, so $$x = \lambda$$.
3. $$\partial \mathcal{L} / \partial \lambda = -(x + y - 10) = 0$$, so $$x + y = 10$$. With $$x = y = \lambda$$ this gives $$2\lambda = 10$$ and $$\lambda = 5$$.

So $$x = y = 5$$ with area 25, as before. This time we did not have to solve the constraint for one variable.

### What the multiplier means

The multiplier tells you how fast the best value changes when the constraint is changed a little. Suppose you get more fence, so that $$x + y = c$$ instead of 10. The best pen is still a square, $$x = y = c/2$$, and its area is $$f^\ast(c) = (c/2)^2 = c^2/4$$. Its derivative is

$$
\frac{d f^\ast}{d c} = \frac{c}{2} = 5 \quad \text{at } c = 10,
$$

which is the $$\lambda$$ we found. If $$x + y$$ rises from 10 to 10.1, the area grows by about $$5 \times 0.1 = 0.5$$ m² (exactly $$5.05^2 - 25 = 0.5025$$). So $$\lambda$$ is like a **price of the constraint**: it says how much one more metre of $$x + y$$ is worth, in square metres of area. In economics it is called a shadow price.

The sign depends on how the Lagrangian is written. With $$\mathcal{L} = f - \lambda g$$, as here, the rate is $$\lambda$$. With $$\mathcal{L} = f + \lambda g$$ it is $$-\lambda$$.

### Checking a stationary point

The Lagrange equations hold at the optimum, but they can hold at other points too. They find maxima, minima and also points that are neither. So you still have to compare the points they give. For the fence there is only one, with area 25. At the ends of the line, $$(0, 10)$$ and $$(10, 0)$$, the area is 0, so this point is the maximum. For convex problems, a class of problems described in [[Convexity]], a point that satisfies the equations is always a minimum.

The argument also needs $$\nabla g \neq 0$$ at the optimum, because a zero vector has no direction. Where $$\nabla g = 0$$, the equations can miss the best point. So such points have to be checked separately.

## Three results from one method

The same method gives three results that later notes use. They contain ideas from those notes, which are explained briefly here.

### The maximum-entropy distribution is uniform

Suppose an experiment has $$K$$ possible outcomes, and all you know is that their probabilities sum to 1. Which probabilities should you choose if you do not want to favour any outcome? The natural answer is $$1/K$$ for each, the uniform distribution. The Lagrange method gives the same answer when we ask for the most uncertain distribution.

The uncertainty is measured by the [[Entropy]] $$H(p) = -\sum_k p_k \log p_k$$, where $$p = (p_1, \dots, p_K)$$ are the probabilities and $$\log$$ is the natural logarithm. For two outcomes, $$p = (1, 0)$$ has entropy 0, because the result is certain (a term with $$p_k = 0$$ counts as 0). For $$p = (0.5, 0.5)$$ it is $$\log 2 = 0.693$$. So the question is which $$p$$ has the largest $$H(p)$$ under the constraint $$\sum_k p_k = 1$$. The Lagrangian is $$\mathcal{L} = -\sum_k p_k \log p_k + \lambda \big(\sum_k p_k - 1\big)$$. By the product rule, the derivative of $$p_k \log p_k$$ is $$\log p_k + 1$$, so

$$
\frac{\partial \mathcal{L}}{\partial p_k} = -\log p_k - 1 + \lambda = 0 \quad \Rightarrow \quad p_k = e^{\lambda - 1} .
$$

The value $$e^{\lambda - 1}$$ is the same for every $$k$$, so all $$p_k$$ are equal. Since they sum to 1, $$p_k = 1/K$$, and the entropy is $$-K \cdot \tfrac1K \log \tfrac1K = \log K$$. Probabilities must also satisfy $$p_k \ge 0$$, and we left that out. It does no harm, because the result $$1/K$$ is positive anyway.

### Softmax is a maximum-entropy choice

A model often gives each possible answer a score $$z_k$$, and [[Softmax|softmax]] turns the scores into probabilities. Softmax is also the solution of a problem with a constraint. Look for probabilities that give a high average score, but that are also spread out, so that the entropy is high.

In symbols: maximize $$\sum_k p_k z_k + T\, H(p)$$ over all distributions $$p$$. The first term is the average score. It is largest when the best answer gets probability 1. The second term is largest when all probabilities are equal. The number $$T > 0$$, called the temperature, says how much the entropy counts compared with the score. Take two outcomes with scores 1 and 0, and $$T = 1$$. Softmax gives $$e^1/(e^1 + e^0) = 2.718/3.718 = 0.731$$ for the first:

| $$p$$ | Average score | Entropy | Total |
| --- | --- | --- | --- |
| $$(1, 0)$$, all on the best | 1 | 0 | 1 |
| $$(0.5, 0.5)$$, evenly spread | 0.5 | 0.693 | 1.193 |
| $$(0.731, 0.269)$$, the softmax | 0.731 | 0.582 | 1.313 |

Of these three, the softmax has the highest total. To show that it is the best of all, add the constraint $$\sum_k p_k = 1$$ with a multiplier, as before. Setting the derivative with respect to $$p_k$$ to zero gives $$z_k - T(\log p_k + 1) + \lambda = 0$$. Solve for the logarithm: $$\log p_k = z_k / T + \lambda / T - 1$$. The part $$\lambda / T - 1$$ is the same for all $$k$$, so $$p_k$$ is $$e^{z_k / T}$$ times a common factor. The constraint says that the sum is 1, so this factor is one over the sum of all $$e^{z_j / T}$$:

$$
p_k = \frac{e^{z_k / T}}{\sum_j e^{z_j / T}} .
$$

This is [[Softmax]] with temperature. A small $$T$$ puts nearly all probability on the best score, and a large $$T$$ makes the probabilities nearly equal. The same calculation is used in reinforcement learning, where a model learns from rewards: there the scores are the expected rewards of the possible actions. It is also a step in the derivation of [[RLHF and DPO|DPO]], a method for training language models on human preferences.

### The direction of maximum variance is the top eigenvector

Picture the data as a cloud of points, and turn an arrow $$\mathbf{w}$$ of length 1 until the cloud is most spread out along it. Finding this direction is the task of [[Principal Component Analysis]].

The spread is measured by the variance, the average squared distance from the mean. The variances of all entries and how they vary together are collected in the **covariance matrix** $$\Sigma$$, a symmetric matrix. The variance of the data along $$\mathbf{w}$$ is then $$\mathbf{w}^\top \Sigma \mathbf{w}$$. So the problem is to maximize $$\mathbf{w}^\top \Sigma \mathbf{w}$$ subject to $$\mathbf{w}^\top \mathbf{w} = 1$$. The constraint is needed because without it a longer $$\mathbf{w}$$ would always give a larger value. The Lagrangian is $$\mathcal{L} = \mathbf{w}^\top \Sigma \mathbf{w} - \lambda(\mathbf{w}^\top \mathbf{w} - 1)$$. From [[Jacobian, Hessian and Matrix Calculus]] we know that the gradient of $$\mathbf{w}^\top \Sigma \mathbf{w}$$ is $$2\Sigma\mathbf{w}$$ and that of $$\mathbf{w}^\top \mathbf{w}$$ is $$2\mathbf{w}$$, so

$$
\nabla_{\mathbf{w}} \mathcal{L} = 2\Sigma \mathbf{w} - 2\lambda \mathbf{w} = 0 \quad \Rightarrow \quad \Sigma \mathbf{w} = \lambda \mathbf{w} .
$$

This is the equation of an eigenvector, so the stationary points are the [[Eigenvectors|eigenvectors]] of $$\Sigma$$ with length 1. At each of them the variance is $$\mathbf{w}^\top \Sigma \mathbf{w} = \lambda\, \mathbf{w}^\top \mathbf{w} = \lambda$$, the eigenvalue. So the maximum is the eigenvector with the **largest eigenvalue**, and the multiplier is the variance along it.

For example, take $$\Sigma = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$. Multiplying it by $$(1, 1)$$ gives $$(3, 3)$$, and by $$(1, -1)$$ gives $$(1, -1)$$. So these are eigenvectors with eigenvalues 3 and 1. Scaled to length 1, $$\mathbf{w} = (1, 1)/\sqrt2$$ is the direction of largest variance, 3, and $$(1, -1)/\sqrt2$$ is the direction of smallest variance, 1.

## Inequality constraints and the KKT conditions

Many constraints are not equations but inequalities. A probability must be at least 0, or the length of a vector must be at most some number. Write each of them as $$h_j(\mathbf{x}) \le 0$$. For example, $$x \le 3$$ becomes $$x - 3 \le 0$$. From here on we always minimize $$f$$. At the optimum each inequality is in one of two states.

- **Inactive** ($$h_j < 0$$): the point is strictly inside the allowed region. Small moves in every direction are allowed, so near this point it is as if the constraint did not exist.
- **Active** ($$h_j = 0$$): the point is on the boundary, like somebody standing against a wall. The direction in which $$f$$ falls fastest, $$-\nabla f$$, can then point straight into the wall, where you cannot go. But it cannot point partly along the wall or back into the allowed region, because then a small allowed move would lower $$f$$.

The example below shows both states. (In a corner the point touches several walls at once. The general conditions further down cover that case too.)

### A one-dimensional example

Minimize $$f(x) = (x - 2)^2$$ subject to $$x \le c$$. Here $$h(x) = x - c$$. The multiplier of an inequality is usually called $$\mu$$ (the Greek letter mu), so the Lagrangian is $$\mathcal{L} = (x - 2)^2 + \mu (x - c)$$. Setting its derivative with respect to $$x$$ to zero gives $$2(x - 2) + \mu = 0$$. Try two values of $$c$$:

- **$$c = 3$$.** Without the constraint the minimum is at $$x = 2$$, and $$2 \le 3$$, so it is allowed. The constraint is inactive. The equation gives $$\mu = 0$$.
- **$$c = 1$$.** Now $$x = 2$$ is not allowed. For $$x \le 1$$ the function falls as $$x$$ grows, so the best allowed point is the boundary, $$x^\ast = 1$$. The constraint is active. The equation gives $$2(1 - 2) + \mu = 0$$, so $$\mu = 2$$. You can think of $$\mu$$ as the force of the wall: the derivative $$f'(1) = -2$$ says that $$f$$ falls to the right, and the wall pushes back with the same strength.

As with the fence, the multiplier says how fast the best value changes when the constraint changes. For $$c < 2$$ the best value is $$f^\ast(c) = (c - 2)^2$$, with derivative $$2(c - 2)$$, which is $$-2$$ at $$c = 1$$. So moving the wall to the right by a small $$\delta$$ lowers the best value by about $$2\delta$$, and $$2$$ is $$\mu$$.

### The four conditions

The **Karush–Kuhn–Tucker (KKT) conditions** put all this into one list. Minimize $$f$$ subject to equations $$g_i(\mathbf{x}) = 0$$ and inequalities $$h_j(\mathbf{x}) \le 0$$, with the Lagrangian $$\mathcal{L} = f + \sum_i \lambda_i g_i + \sum_j \mu_j h_j$$. The optimum satisfies the four conditions below. This needs an extra assumption about the constraints, as $$\nabla g \neq 0$$ was needed above. It is enough, for example, that the gradients of all active constraints are linearly independent.

1. **Stationarity:** $$\nabla f + \sum_i \lambda_i \nabla g_i + \sum_j \mu_j \nabla h_j = 0$$. The gradient of the Lagrangian with respect to $$\mathbf{x}$$ is zero.
2. **Primal feasibility:** $$g_i(\mathbf{x}) = 0$$ and $$h_j(\mathbf{x}) \le 0$$. The point obeys all constraints. ("Primal" means that this is about the original problem.)
3. **Dual feasibility:** $$\mu_j \ge 0$$. The gradient $$\nabla h_j$$ points out of the allowed region, because $$h_j$$ grows in that direction. At the wall, $$-\nabla f = \mu_j \nabla h_j$$ must also point out of it, so $$\mu_j$$ cannot be negative. In the picture, a wall can push but not pull. ("Dual" means that this is about the multipliers.)
4. **Complementary slackness:** $$\mu_j\, h_j(\mathbf{x}) = 0$$ for each $$j$$. A product is zero if one factor is zero. So either the constraint is active ($$h_j = 0$$) or its multiplier is zero ($$\mu_j = 0$$).

In the example, $$c = 3$$ gave $$\mu = 0$$ and $$h = 2 - 3 = -1$$, and $$c = 1$$ gave $$\mu = 2$$ and $$h = 0$$. Both products are 0.

Figure 2 checks the conditions on real data. A linear model predicts the body mass of penguins from two measurements, with a weight for each. The loss is the mean squared error $$L(\mathbf{w}) = \tfrac1n \lVert X\mathbf{w} - \mathbf{y} \rVert^2$$, where $$X$$ holds the measurements of the $$n$$ penguins, one per row, and $$\mathbf{y}$$ their masses. In addition, the squared length of the weights may be at most a budget $$c$$, so $$h(\mathbf{w}) = \lVert \mathbf{w} \rVert^2 - c \le 0$$.

With $$A = X^\top X / n$$ and $$\mathbf{b} = X^\top \mathbf{y} / n$$, the gradient of the loss is $$2A\mathbf{w} - 2\mathbf{b}$$ and the gradient of $$h$$ is $$2\mathbf{w}$$. So stationarity reads $$2A\mathbf{w} - 2\mathbf{b} + 2\mu\mathbf{w} = 0$$. Solving for the weights gives $$\mathbf{w} = (A + \mu I)^{-1}\mathbf{b}$$. A larger $$\mu$$ gives shorter weights, and we choose $$\mu$$ so that $$\lVert \mathbf{w} \rVert^2$$ is exactly $$c$$. If the weights for $$\mu = 0$$ already fit into the budget, we keep them.

<figure class="nb-fig">
<img src="/assets/img/notebook/constrained-optimization-penguins.png" alt="Three panels. a: grey elliptical contours of a least-squares loss over two weights, an orange disc of radius 0.4 for the constraint, and the constrained optimum on the disc's edge where a blue contour just touches the circle; at that point a blue arrow (gradient of the loss) points into the disc and an orange arrow (gradient of the constraint) points out of it along the same line; a dashed curve runs from the origin through the optimum to the unconstrained minimum outside the disc. b: the best achievable loss against the budget c, falling steeply and flattening at c = 0.46, with a dashed tangent of slope −0.62 at c = 0.16. c: the multiplier μ from the KKT conditions against c as a black curve falling from about 10 to 0 at c = 0.46, with orange dots for numerically measured slopes lying exactly on it." loading="lazy">
<figcaption>Figure 2. A linear model for penguin data with a budget c for the squared length of the weights. (a) The axes are the two weights. Grey curves join weights with the same loss, and the orange disc holds the allowed weights. The best allowed point is where a curve of equal loss first touches the disc, and there the two gradients lie on one line again. (b) The best loss for each budget. The dashed line is the tangent at c = 0.16. Its slope is −μ, so μ says how much the loss falls for a slightly larger budget. (c) The multiplier μ for each budget. From c = 0.46 on, the constraint is inactive and μ is 0. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Duality

Sometimes the best value is hard to find, but the Lagrangian can give a number that the best value cannot be below. Finding the largest such number is a second problem, called the dual problem. In the next section it turns out to be more useful than the original one.

**An example.** Minimize $$x^2$$ subject to $$x \ge 1$$. The answer is 1, at $$x = 1$$. Suppose you did not know it. In the form from above, the constraint is $$h = 1 - x \le 0$$.

1. Drop the constraint and add a price $$\mu \ge 0$$ for breaking it: minimize the Lagrangian $$x^2 + \mu(1 - x)$$ over all $$x$$.
2. At every allowed point $$1 - x \le 0$$, so the added term is zero or negative, and the new function is at most $$x^2$$ there. At $$x = 1$$ it is therefore at most 1. Its minimum over all $$x$$ is at most that, so it cannot be above the true answer.
3. The derivative $$2x - \mu$$ is zero at $$x = \mu/2$$. The value there, as a function of the price, is $$q(\mu) = \mu^2/4 + \mu - \mu^2/2 = \mu - \mu^2/4$$.

So each price gives a floor, a number that the true answer cannot be below:

| $$\mu$$ | Floor $$q(\mu)$$ |
| --- | --- |
| 0 | 0 |
| 1 | 0.75 |
| 2 | 1 |
| 3 | 0.75 |

The highest floor is 1, at $$\mu = 2$$, and here it equals the true answer. This $$\mu = 2$$ is also the multiplier in the KKT conditions: stationarity says $$2x - \mu = 0$$, and $$x = 1$$.

**In general.** Choose fixed multipliers and minimize the Lagrangian over all $$\mathbf{x}$$, without any constraint. The result depends only on the multipliers and is called the **dual function**

$$
q(\lambda, \mu) = \min_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \lambda, \mu) .
$$

For any $$\lambda$$ and any $$\mu \ge 0$$, the value of $$q$$ is a floor: $$f$$ is not below it at any feasible point. This is called **weak duality**. Looking for the highest floor is the **dual problem**, and the original problem is called the **primal problem**. The best value $$d^\ast$$ of the dual is never above the best value $$p^\ast$$ of the primal. The difference $$p^\ast - d^\ast$$ is called the **duality gap**. In the example both are 1, so the gap is 0.

<details class="nb-more" markdown="1">
<summary markdown="span">The proof, and the dual problem written out</summary>

**Weak duality.** Let $$\tilde{\mathbf{x}}$$ be any feasible point and $$\mu \ge 0$$, which means that every $$\mu_j \ge 0$$. At a feasible point $$g_i(\tilde{\mathbf{x}}) = 0$$, so the terms with $$\lambda_i$$ are 0. And $$h_j(\tilde{\mathbf{x}}) \le 0$$, so $$\mu_j h_j(\tilde{\mathbf{x}}) \le 0$$. Since $$q$$ is the minimum over all points, it is at most the value at $$\tilde{\mathbf{x}}$$:

$$
q(\lambda, \mu) \le \mathcal{L}(\tilde{\mathbf{x}}, \lambda, \mu) = f(\tilde{\mathbf{x}}) + \sum_j \mu_j h_j(\tilde{\mathbf{x}}) \le f(\tilde{\mathbf{x}}) .
$$

So every value of $$q$$ is at most every value of $$f$$ at a feasible point. The same is then true for the largest value of $$q$$. Written out, the dual problem is $$d^\ast = \max_{\lambda,\, \mu \ge 0} q(\lambda, \mu)$$, and we have shown $$d^\ast \le p^\ast$$.

For a fixed $$\mathbf{x}$$, the Lagrangian is a linear function of the multipliers plus a constant. The dual function is the minimum of many such functions, and a minimum of straight lines or planes always bends downward: it is concave. A concave function has no local maximum that is lower than another maximum. So the dual problem has this good property even when the primal problem does not.

</details>

**Strong duality.** For some problems the gap is always zero, $$d^\ast = p^\ast$$. This holds if two things are true. First, the problem is [[Convexity|convex]]: $$f$$ and all $$h_j$$ are convex, which roughly means bowl-shaped, and all $$g_i$$ are linear plus a constant. Second, there is a point with all $$g_i = 0$$ and all $$h_j < 0$$, strictly below 0. This is called Slater's condition. For such problems every point that satisfies the KKT conditions is an optimum.

The example above is such a problem: $$x^2$$ is convex, $$1 - x$$ is linear plus a constant, and at $$x = 2$$ the constraint is strictly below 0.

## The SVM dual only needs dot products

A [[Support Vector Machines|support vector machine]] (SVM) separates two classes of points. Each point $$\mathbf{x}_i$$ has a label $$y_i$$, which is $$+1$$ for one class and $$-1$$ for the other. The model is the boundary $$\mathbf{w}^\top \mathbf{x} + b = 0$$, a line in two dimensions, a plane in three, and a **hyperplane** in general. On one side $$\mathbf{w}^\top \mathbf{x} + b$$ is positive, on the other negative. The **hard-margin** SVM assumes that the two classes can be separated completely, and looks for the boundary with the widest empty strip around it:

$$
\min_{\mathbf{w}, b} \ \tfrac12 \lVert \mathbf{w} \rVert^2 \quad \text{subject to} \quad y_i(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1, \quad i = 1, \dots, n .
$$

For a point with $$y_i = +1$$ the constraint says $$\mathbf{w}^\top \mathbf{x}_i + b \ge 1$$, and for one with $$y_i = -1$$ it says $$\mathbf{w}^\top \mathbf{x}_i + b \le -1$$. So every point lies on its correct side, and no point lies in the strip where $$\mathbf{w}^\top \mathbf{x} + b$$ is between $$-1$$ and $$1$$. This strip is the **margin**. Going one unit in the direction of $$\mathbf{w}$$ raises $$\mathbf{w}^\top \mathbf{x}$$ by $$\lVert \mathbf{w} \rVert$$, so to go from $$-1$$ to $$1$$ you need the distance $$2/\lVert \mathbf{w} \rVert$$. This is the width of the margin. A shorter $$\mathbf{w}$$ makes it wider, which is why we minimize $$\lVert \mathbf{w} \rVert^2$$. The factor $$\tfrac12$$ does not change the best $$\mathbf{w}$$ and makes the derivative simpler.

Each point gives one constraint, and each constraint gets its own multiplier, here called $$\alpha_i \ge 0$$. Form the dual as in the previous section: minimize the Lagrangian over $$\mathbf{w}$$ and $$b$$. The minimum is at $$\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$$, a sum of multiples of the data points. Inserting this leaves a problem with only the $$\alpha_i$$ as unknowns. In it the data appear only in dot products $$\mathbf{x}_i^\top \mathbf{x}_j$$ between two points.

<details class="nb-more" markdown="1">
<summary markdown="span">From the margin problem to its dual, step by step</summary>

Written in the form "at most 0", constraint $$i$$ is $$1 - y_i(\mathbf{w}^\top \mathbf{x}_i + b) \le 0$$. With multipliers $$\alpha_i \ge 0$$ the Lagrangian is

$$
\mathcal{L} = \tfrac12 \lVert \mathbf{w} \rVert^2 + \sum_i \alpha_i \big(1 - y_i(\mathbf{w}^\top \mathbf{x}_i + b)\big) .
$$

To minimize over $$\mathbf{w}$$ and $$b$$, set both derivatives to zero:

$$
\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{w} - \sum_i \alpha_i y_i \mathbf{x}_i = 0 \quad \Rightarrow \quad \mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i ,
$$

$$
\frac{\partial \mathcal{L}}{\partial b} = -\sum_i \alpha_i y_i = 0 .
$$

Insert both results into the Lagrangian. Its second part is $$\sum_i \alpha_i - \sum_i \alpha_i y_i \mathbf{w}^\top \mathbf{x}_i - b \sum_i \alpha_i y_i$$. The last term is 0 by the second result. By the first result, $$\sum_i \alpha_i y_i \mathbf{w}^\top \mathbf{x}_i = \mathbf{w}^\top \mathbf{w} = \lVert \mathbf{w} \rVert^2$$. So what remains is $$\sum_i \alpha_i + \tfrac12 \lVert \mathbf{w} \rVert^2 - \lVert \mathbf{w} \rVert^2 = \sum_i \alpha_i - \tfrac12 \lVert \mathbf{w} \rVert^2$$. Writing out $$\lVert \mathbf{w} \rVert^2$$ with the sum for $$\mathbf{w}$$ gives the dual problem

$$
\max_{\alpha \ge 0} \ \sum_i \alpha_i - \frac12 \sum_i \sum_j \alpha_i \alpha_j\, y_i y_j\, \mathbf{x}_i^\top \mathbf{x}_j \quad \text{subject to} \quad \sum_i \alpha_i y_i = 0 .
$$

</details>

The note on support vector machines uses two consequences.

- **Only a few points count.** By complementary slackness, $$\alpha_i > 0$$ is possible only if the constraint of point $$i$$ is active, $$y_i(\mathbf{w}^\top \mathbf{x}_i + b) = 1$$. Such a point lies exactly on the edge of the margin. The points with $$\alpha_i > 0$$ are called **support vectors**. All others have $$\alpha_i = 0$$ and add nothing to the sum for $$\mathbf{w}$$. You can move them, as long as they stay outside the margin and on their side, and the boundary stays the same.
- **Kernels.** The prediction also needs only dot products, since $$\mathbf{w}^\top \mathbf{x} = \sum_i \alpha_i y_i\, \mathbf{x}_i^\top \mathbf{x}$$. So you can replace every dot product by another function $$k(\mathbf{x}_i, \mathbf{x}_j)$$, called a **kernel**, that is the dot product of some new features of the two points. For points in the plane, $$k(\mathbf{x}, \mathbf{z}) = (\mathbf{x}^\top \mathbf{z})^2$$ is the dot product of the features $$(x_1^2, \sqrt2\, x_1 x_2, x_2^2)$$ and the same features of $$\mathbf{z}$$. With $$\mathbf{x} = (1, 2)$$ and $$\mathbf{z} = (3, 1)$$, both ways give 25: $$(3 + 2)^2$$, and $$1 \cdot 9 + 2\sqrt2 \cdot 3\sqrt2 + 4 \cdot 1$$. The boundary is then a curve in the original plane, and you never have to compute the features. This is called the kernel trick.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it by hand: which line separates $$(1, 1)$$ from $$(-1, -1)$$ with the widest margin?</summary>

Take $$\mathbf{x}_1 = (1, 1)$$ with $$y_1 = +1$$ and $$\mathbf{x}_2 = (-1, -1)$$ with $$y_2 = -1$$.

1. The constraint $$\alpha_1 y_1 + \alpha_2 y_2 = 0$$ reads $$\alpha_1 - \alpha_2 = 0$$, so both multipliers are equal. Call them $$\alpha$$.
2. The dot products are $$\mathbf{x}_1^\top \mathbf{x}_1 = \mathbf{x}_2^\top \mathbf{x}_2 = 2$$ and $$\mathbf{x}_1^\top \mathbf{x}_2 = -2$$. Multiplied by the labels, all four terms $$y_i y_j \mathbf{x}_i^\top \mathbf{x}_j$$ are $$2$$. So the double sum is $$8\alpha^2$$, and the dual objective is $$2\alpha - \tfrac12 \cdot 8\alpha^2 = 2\alpha - 4\alpha^2$$.
3. Its derivative $$2 - 8\alpha$$ is zero at $$\alpha = 1/4$$, where the value is $$\tfrac12 - \tfrac14 = \tfrac14$$.
4. The weights are $$\mathbf{w} = \tfrac14 (1, 1) - \tfrac14 (-1, -1) = (\tfrac12, \tfrac12)$$. The first point is on the edge of the margin, so $$\mathbf{w}^\top \mathbf{x}_1 + b = 1 + b = 1$$, which gives $$b = 0$$.

So the boundary is $$\tfrac12 x_1 + \tfrac12 x_2 = 0$$, the line $$x_2 = -x_1$$. To check, the primal value $$\tfrac12 \lVert \mathbf{w} \rVert^2 = \tfrac12 \cdot \tfrac12 = \tfrac14$$ equals the dual value, so the gap is zero. The margin width is $$2/\lVert \mathbf{w} \rVert = 2\sqrt2$$, which is the distance between the two points. No strip between them can be wider.

</details>

## Constraints in modern ML

Deep learning mostly works with an added penalty instead of a strict constraint. The ideas of this note still appear in several places. The last two examples use terms from later notes.

- **A penalty works like a multiplier.** [[Regularization]] often adds a penalty for large weights to the loss and minimizes $$L(\theta) + \lambda \lVert \theta \rVert^2$$, where $$\theta$$ holds all weights. Compare this with minimizing $$L$$ subject to $$\lVert \theta \rVert^2 \le r$$. The Lagrangian of that problem is the same function minus the constant $$\lambda r$$, which does not change where the minimum is. So for a convex loss, each $$\lambda$$ gives the solution for some budget $$r$$. The strength $$\lambda$$ of the penalty is often called weight decay. Choosing it is choosing the price instead of the budget.
- **Keeping a new model close to an old one.** In reinforcement learning, the rule by which a model chooses its actions is called a policy. Trust-region methods ([[Policy Gradients]]) improve the policy under the constraint that it stays close to the old one. The distance is measured by the KL divergence, a number for how different two distributions are. [[RLHF and DPO|RLHF]], which trains language models on human feedback, uses a KL penalty instead of a constraint. The factor in front of this penalty plays the role of the multiplier, and some methods adjust it during training until the distance has the wanted size.
- **Projections.** For simple constraints you can take a normal gradient step and then go to the nearest feasible point. This is called a projection. If the weights must have length at most 1 and a step ends at $$(3, 4)$$, which has length 5, the nearest feasible point is $$(3, 4)/5 = (0.6, 0.8)$$. Finding the nearest feasible point is itself a problem with a constraint, and the KKT conditions give this answer.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Use a Lagrange multiplier to minimize $$x^2 + y^2$$ subject to $$x + 2y = 5$$.</summary>

The Lagrangian is $$\mathcal{L} = x^2 + y^2 + \lambda(x + 2y - 5)$$. Setting the derivatives to zero gives $$2x + \lambda = 0$$ and $$2y + 2\lambda = 0$$, so $$x = -\lambda/2$$ and $$y = -\lambda$$. Insert both into the constraint: $$-\lambda/2 - 2\lambda = -5\lambda/2 = 5$$, so $$\lambda = -2$$. The point is $$(1, 2)$$ and the value is $$1 + 4 = 5$$. It is a minimum: $$x^2 + y^2$$ is the squared distance from the origin, which grows without limit in both directions along the line. To check the gradients, $$\nabla f = (2x, 2y) = (2, 4)$$ is 2 times $$\nabla g = (1, 2)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why must $$\nabla f$$ be a multiple of $$\nabla g$$ at a constrained optimum?</summary>

$$\nabla g$$ is perpendicular to the constraint surface. If $$\nabla f$$ were not perpendicular to it, $$f$$ would have a slope in some direction along the surface. You could then move a little in that direction or the opposite one, stay feasible and improve $$f$$. So at the optimum both gradients are perpendicular to the surface, which means they are parallel (see [At the optimum the gradients line up](#at-the-optimum-the-gradients-line-up)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You solve the Lagrange equations and find a stationary point. Can you conclude that it is the minimum?</summary>

No. The equations hold at maxima and minima, and also at points that are neither. In the example with the covariance matrix, both eigenvectors satisfy them, but one is the maximum and the other the minimum. You have to compare the points you found. Only for a convex problem ([[Convexity]]) can you be sure that the point is a minimum.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the fence problem the multiplier is $$\lambda = 5$$. Without solving again, about how much area do you gain if $$x + y$$ may be 10.2 instead of 10?</summary>

The multiplier says how fast the best area grows with $$c = x + y$$: $$df^\ast/dc = 5$$. So the gain is about $$5 \times 0.2 = 1$$ m². To check, the exact best pen has sides 5.1, and $$5.1^2 - 25 = 1.01$$ m².

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After training a hard-margin SVM, you delete a training point whose multiplier is $$\alpha_i = 0$$ and train again. What changes?</summary>

Nothing. The point adds nothing to $$\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$$ or to the condition $$\sum_i \alpha_i y_i = 0$$, because its $$\alpha_i$$ is 0. So without it, the old $$\mathbf{w}$$, $$b$$ and the other multipliers still satisfy all KKT conditions. The problem is convex, so a point that satisfies them is the solution. Only the support vectors, the points with $$\alpha_i > 0$$, determine the boundary.

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/): ch. 7 (Continuous Optimization), section 7.2 on constrained optimization and Lagrange multipliers.
- [Boyd & Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/): ch. 5 (Duality), the Lagrangian, the dual problem and the KKT conditions.
- [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf): the support vector machine chapter, its section on Lagrange duality.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** The data are 342 Palmer penguins. The model predicts the body mass in kg from flipper length and bill length, both standardized (shifted and scaled to mean 0 and standard deviation 1). The correlation between the two lengths is 0.66. The constraint is ‖w‖² ≤ c. (a) The unconstrained minimum w = (0.68, 0.03) lies outside the budget c = 0.16. The constrained optimum w\* = (0.37, 0.14) is where a curve of equal loss first touches the circle with radius √0.16 = 0.4. There ∇L and ∇h point in opposite directions: ∇L = −μ∇h with μ = 0.62, which is the stationarity condition. The dashed curve joins the optima for all budgets.

(b) The best loss f\*(c) has slope −μ at c = 0.16: raising the budget to 0.17 lowers the loss by 0.0059 kg², about 0.62 × 0.01.

(c) The multiplier from the KKT conditions (black) agrees with the slope −df\*/dc measured from the losses at two nearby budgets (dots), with differences of at most 2·10⁻⁷. The solution without a constraint has ‖w‖² = 0.46. For larger budgets the constraint is inactive, so μ = 0 by complementary slackness. Ridge regression is least squares with the penalty μ‖w‖² added to the loss, where μ is usually written λ. It gives the same weights.

</div>
