---
title: "Jacobian, Hessian and Matrix Calculus"
updated: 2027-01-01
order: 4
tags: [calculus, linear-algebra]
aliases: [Jacobian and Hessian, Matrix Calculus, Jacobian, Hessian]
---

> **Why it matters.** A layer maps a vector to a vector, and its weights form a matrix, so its derivatives are matrices too. The Jacobian is the derivative of a whole layer (backpropagation is a chain of Jacobian products), matrix calculus gives the gradient with respect to a weight matrix (the two matmuls of every backward pass), and the Hessian is the curvature of the loss, which explains why training is fast in some directions and slow in others.

**Builds on:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Matrices]] · [[Eigenvalues and Eigenvectors]]<br>**Leads to:** [[Taylor Series]] · [[Backpropagation]] · [[Linear Regression]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

## From slope to gradient to Jacobian

A derivative is the best linear approximation of a function near a point. For one input and one output that approximation is a number (a slope). For $$n$$ inputs and one output it is a vector (the gradient). For $$n$$ inputs and $$m$$ outputs it must be a linear map from $$\mathbb{R}^n$$ to $$\mathbb{R}^m$$. That map is a matrix, called the **Jacobian**.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/jacobian-hessian.svg" alt="" width="120" height="84">
<div markdown="1">

**Under the magnifying glass.** A function bends a neat square grid into curves. Now zoom in on one point, further and further. Do the lines stay curved?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="jacobian" data-config='{"p":[-2,1]}'></div>
<figcaption>Press Play. Left: a small square around the point (−2, 1). Right: what the curved map f(x, y) = (x + sin y, y + sin x) makes of it. The dashed orange grid is what one matrix J would make of it.</figcaption>
</figure>

What to notice:

- **From far away the lines are bent**, and the two grids clearly differ.
- **Close up they are straight, parallel and evenly spaced.** That is exactly what a matrix does to a grid.
- **Each point has its own matrix.** Choose another point and J changes.

## The Jacobian of a layer

For $$f: \mathbb{R}^n \to \mathbb{R}^m$$, the Jacobian is the $$m \times n$$ matrix of all first partial derivatives,

$$
J_{ij} = \frac{\partial f_i}{\partial x_j}, \qquad f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + J\,\mathbf{h}.
$$

Row $$i$$ is the gradient of output $$i$$; column $$j$$ says how all outputs respond to input $$j$$.

Take the map from the figure above, $$f(x, y) = (x + \sin y,\ y + \sin x)$$, at the point $$(-2, 1)$$. The first row holds the derivatives of $$x + \sin y$$, the second those of $$y + \sin x$$:

$$
J = \begin{bmatrix} 1 & \cos y \\ \cos x & 1 \end{bmatrix} \approx \begin{bmatrix} 1 & 0.54 \\ -0.42 & 1 \end{bmatrix} .
$$

Now move by $$\mathbf{h} = (0.01, 0.02)$$. The matrix predicts that the outputs change by $$J\mathbf{h} \approx (0.0208, 0.0158)$$. The true change is $$(0.0206, 0.0159)$$.

Three Jacobians you meet in every network:

- **Linear layer** $$\mathbf{y} = W\mathbf{x} + \mathbf{b}$$: $$J = W$$. A linear map is its own best linear approximation.
- **Element-wise activation** such as ReLU: output $$i$$ depends only on input $$i$$, so $$J$$ is diagonal, with $$1$$ where $$x_i > 0$$ and $$0$$ elsewhere.
- **Softmax** $$\mathbf{s} = \mathrm{softmax}(\mathbf{z})$$, which turns scores $$\mathbf{z}$$ into probabilities $$\mathbf{s}$$: $$\partial s_i / \partial z_j = s_i(\delta_{ij} - s_j)$$, where $$\delta_{ij}$$ is 1 if $$i = j$$ and 0 otherwise. As a matrix, $$J = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$$. Every output depends on every input, because the probabilities must sum to 1.

### Deriving the softmax Jacobian

Raise one score and its own share goes up, but all the other shares must go down, because the shares always add up to 1. The formula $$s_i\delta_{ij} - s_i s_j$$ says just this. For shares $$(0.7, 0.2, 0.1)$$, raising the first score changes them at the rates $$0.7 - 0.7 \cdot 0.7 = 0.21$$, $$-0.2 \cdot 0.7 = -0.14$$ and $$-0.1 \cdot 0.7 = -0.07$$, which add up to 0.

<details class="nb-more" markdown="1">
<summary markdown="span">The derivation, two checks and the link to cross-entropy</summary>

Write $$s_i = e^{z_i} / S$$ with the normalizer $$S = \sum_k e^{z_k}$$. Note $$\partial S / \partial z_j = e^{z_j}$$. Apply the quotient rule $$(u/v)' = (u'v - uv')/v^2$$ with $$u = e^{z_i}$$, $$v = S$$:

$$
\frac{\partial s_i}{\partial z_j} = \frac{\delta_{ij}\, e^{z_i}\, S - e^{z_i}\, e^{z_j}}{S^2}
$$

$$
= \delta_{ij}\, \frac{e^{z_i}}{S} - \frac{e^{z_i}}{S}\cdot\frac{e^{z_j}}{S} = s_i\, \delta_{ij} - s_i s_j .
$$

Here $$\delta_{ij}$$ is 1 if $$i = j$$ and 0 otherwise: the numerator of $$s_i$$ depends only on $$z_i$$, but the shared denominator depends on every $$z_j$$. Two sanity checks follow from the formula. Each column sums to 0 ($$\sum_i (s_i\delta_{ij} - s_i s_j) = s_j - s_j = 0$$): the probabilities always add to 1, so their changes add to 0. Each row also sums to 0: adding the same constant to every logit does not change the softmax. The payoff comes when softmax is followed by cross-entropy with a one-hot target $$\mathbf{y}$$: the vector–Jacobian product collapses to $$\partial L / \partial \mathbf{z} = \mathbf{s} - \mathbf{y}$$, the clean gradient used in [[Softmax]] and [[Logistic Regression]].

</details>

## Backpropagation multiplies Jacobians without building them

**The problem: Jacobians are large.** A ReLU layer with 4096 inputs and 4096 outputs has a Jacobian with $$4096^2 \approx 16.8$$ million entries, all but 4096 of them zero. Building such a matrix for every layer and multiplying them all would be very wasteful.

**Only a row is needed.** For a composition, Jacobians multiply: $$J_{f \circ g}(\mathbf{x}) = J_f(g(\mathbf{x}))\, J_g(\mathbf{x})$$. This is the [[Chain Rule]]'s sum over paths, done by matrix multiplication. When the last function is a scalar loss $$L$$, the leftmost factor is a row vector $$\partial L / \partial \mathbf{y}$$. A row times a matrix is again a row, so starting from the loss you only ever carry a row. Each step is a product $$\frac{\partial L}{\partial \mathbf{y}} J$$, called a **vector–Jacobian product**.

**Each layer has a shortcut for its product**, so the matrix $$J$$ is never built:

- **ReLU:** keep the entries of the row where the input was positive and set the others to 0. For the inputs $$(0.5, -2, 1)$$, the row $$(3, -1, 2)$$ becomes $$(3, 0, 2)$$.
- **Linear layer:** multiply by $$W$$, which the layer already stores.

[[Backpropagation]] computes exactly these products, from the loss backward.

**Row or column?** With one row per output, the derivative of a scalar loss is a $$1 \times n$$ row, and the chain rule reads $$\frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{y}} J$$. For a linear layer that is $$\boldsymbol\delta^\top W$$, where $$\boldsymbol\delta$$ is the column of the numbers $$\partial L / \partial y_i$$. A gradient is usually stored as a column, so you mostly see the transpose, $$\nabla_{\mathbf{x}} L = J^\top \nabla_{\mathbf{y}} L$$, here $$W^\top \boldsymbol\delta$$. Books differ: Mathematics for Machine Learning writes gradients as rows, the Deep Learning book as columns. The numbers are the same, so check shapes before you copy an identity. From here on, gradients are columns.

## Gradients with respect to a weight matrix

For a scalar loss $$L$$ and a weight matrix $$W \in \mathbb{R}^{m \times n}$$, the gradient $$\partial L / \partial W$$ is the $$m \times n$$ matrix of the partials $$\partial L / \partial W_{ij}$$ — **the same shape as $$W$$** (it is what `W.grad` holds). Checking shapes catches most mistakes. A few identities cover most derivations (column vectors, $$A$$ a constant matrix):

$$
\nabla_{\mathbf{x}}\, (\mathbf{a}^\top \mathbf{x}) = \mathbf{a}, \qquad
\nabla_{\mathbf{x}}\, (\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\,\mathbf{x}, \qquad
\nabla_{\mathbf{x}}\, \lVert A\mathbf{x} - \mathbf{b} \rVert^2 = 2A^\top (A\mathbf{x} - \mathbf{b}).
$$

### Where the identities come from

Each identity is ordinary partial derivatives, written as a sum and then packed back into matrices. The middle one is the many-variable version of a rule you know, $$\frac{d}{dx} a x^2 = 2ax$$.

<details class="nb-more" markdown="1">
<summary markdown="span">The three derivations</summary>

The first: $$\mathbf{a}^\top \mathbf{x} = \sum_i a_i x_i$$, so $$\partial / \partial x_k = a_k$$. For the second, write the double sum

$$
\mathbf{x}^\top A \mathbf{x} = \sum_i \sum_j x_i\, A_{ij}\, x_j .
$$

The variable $$x_k$$ appears in two kinds of terms: those with $$i = k$$, contributing $$\sum_j A_{kj} x_j = (A\mathbf{x})_k$$, and those with $$j = k$$, contributing $$\sum_i x_i A_{ik} = (A^\top \mathbf{x})_k$$. (The term with $$i = j = k$$ is $$A_{kk} x_k^2$$, whose derivative $$2A_{kk}x_k$$ is split between the two.) So

$$
\frac{\partial}{\partial x_k}\, \mathbf{x}^\top A \mathbf{x} = (A\mathbf{x})_k + (A^\top \mathbf{x})_k
\quad\Longrightarrow\quad
\nabla_{\mathbf{x}}\, (\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\,\mathbf{x},
$$

which is $$2A\mathbf{x}$$ when $$A$$ is symmetric. The third follows from the first two. Expand the square:

$$
\lVert A\mathbf{x} - \mathbf{b} \rVert^2 = \mathbf{x}^\top (A^\top A)\, \mathbf{x} - 2\, (A^\top \mathbf{b})^\top \mathbf{x} + \mathbf{b}^\top \mathbf{b} .
$$

The first term is a quadratic form with the symmetric matrix $$A^\top A$$ (gradient $$2A^\top A\mathbf{x}$$), the second is linear (gradient $$-2A^\top \mathbf{b}$$), the third is constant. Adding them gives $$2A^\top (A\mathbf{x} - \mathbf{b})$$, the same result [[Partial Derivatives and Gradients]] gets entry by entry for least squares.

</details>

### A linear layer inside a network

Let $$\mathbf{y} = W\mathbf{x}$$ and let $$\boldsymbol\delta = \partial L / \partial \mathbf{y}$$ arrive from the layers above. Since $$y_i = \sum_j W_{ij} x_j$$, the weight $$W_{ij}$$ only touches $$y_i$$, with slope $$x_j$$, so $$\partial L / \partial W_{ij} = \delta_i x_j$$. In matrix form:

$$
\frac{\partial L}{\partial W} = \boldsymbol\delta\, \mathbf{x}^\top \ (m \times n), \qquad
\frac{\partial L}{\partial \mathbf{x}} = W^\top \boldsymbol\delta \ (n).
$$

For a batch stored as rows, $$Y = X W^\top$$ with $$X \in \mathbb{R}^{B \times n}$$, the same reasoning gives $$\partial L / \partial W = \Delta^\top X$$ and $$\partial L / \partial X = \Delta W$$, where the rows of $$\Delta$$ are the $$\boldsymbol\delta$$'s. These are the two matrix multiplications of every backward pass, and the shapes alone almost force the formulas.

<figure class="nb-fig">
<svg viewBox="0 0 470 205" width="470" role="img" aria-label="The outer product of a 3 by 1 column delta and a 1 by 2 row x transpose gives a 3 by 2 gradient, the same shape as W">
<rect class="fm cm thin" x="30" y="50" width="30" height="90"/>
<line class="cm thin" x1="30" y1="80" x2="60" y2="80"/>
<line class="cm thin" x1="30" y1="110" x2="60" y2="110"/>
<text class="t tc" x="45" y="70">1</text>
<text class="t tc" x="45" y="100">−2</text>
<text class="t tc" x="45" y="130">0</text>
<text class="tb tc" x="45" y="30">δ</text>
<text class="ts tc" x="45" y="44">3×1</text>
<text class="t tc" x="80" y="100">×</text>
<rect class="fm cm thin" x="100" y="80" width="60" height="30"/>
<line class="cm thin" x1="130" y1="80" x2="130" y2="110"/>
<text class="t tc" x="115" y="100">1</text>
<text class="t tc" x="145" y="100">2</text>
<text class="tb tc" x="130" y="60">xᵀ</text>
<text class="ts tc" x="130" y="74">1×2</text>
<text class="t tc" x="185" y="100">=</text>
<rect class="f2" fill-opacity="0.18" x="210" y="50" width="60" height="90"/>
<rect class="c2" x="210" y="50" width="60" height="90"/>
<line class="c2 thin" x1="240" y1="50" x2="240" y2="140"/>
<line class="c2 thin" x1="210" y1="80" x2="270" y2="80"/>
<line class="c2 thin" x1="210" y1="110" x2="270" y2="110"/>
<text class="t tc" x="225" y="70">1</text>
<text class="t tc" x="255" y="70">2</text>
<text class="t tc" x="225" y="100">−2</text>
<text class="t tc" x="255" y="100">−4</text>
<text class="t tc" x="225" y="130">0</text>
<text class="t tc" x="255" y="130">0</text>
<text class="tb tc" x="240" y="30">∂L/∂W</text>
<text class="ts tc" x="240" y="44">3×2</text>
<rect class="f1" fill-opacity="0.18" x="350" y="50" width="60" height="90"/>
<rect class="c1" x="350" y="50" width="60" height="90"/>
<line class="c1 thin" x1="380" y1="50" x2="380" y2="140"/>
<line class="c1 thin" x1="350" y1="80" x2="410" y2="80"/>
<line class="c1 thin" x1="350" y1="110" x2="410" y2="110"/>
<text class="t tc" x="365" y="70">1</text>
<text class="t tc" x="395" y="70">2</text>
<text class="t tc" x="365" y="100">0</text>
<text class="t tc" x="395" y="100">−1</text>
<text class="t tc" x="365" y="130">3</text>
<text class="t tc" x="395" y="130">1</text>
<text class="tb tc" x="380" y="30">W</text>
<text class="ts tc" x="380" y="44">3×2</text>
<text class="ts tc" x="310" y="100">same shape</text>
<text class="ts tc" x="235" y="172">entry (i, j) of the gradient is δᵢ · xⱼ: how much the error at output i</text>
<text class="ts tc" x="235" y="188">is to blame, times how strongly input j was flowing through Wᵢⱼ</text>
</svg>
<figcaption>Figure 1. The weight gradient of a linear layer is an outer product: a 3×1 column δ times a 1×2 row xᵀ gives a 3×2 matrix, exactly the shape of W. Numbers from the hand calculation below.</figcaption>
</figure>

### A linear layer's gradients by hand

The numbers of Figure 1. Let

$$
W = \begin{bmatrix} 1 & 2 \\ 0 & -1 \\ 3 & 1 \end{bmatrix}, \qquad \mathbf{x} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}, \qquad L = \tfrac12 \lVert W\mathbf{x} - \mathbf{t} \rVert^2, \quad \mathbf{t} = (4, 0, 5).
$$

- Forward: $$\mathbf{y} = W\mathbf{x} = (5, -2, 5)$$ and $$L = \tfrac12 (1 + 4 + 0) = 2.5$$.
- From above: $$\boldsymbol\delta = \mathbf{y} - \mathbf{t} = (1, -2, 0)$$.
- Weights: $$\partial L / \partial W = \boldsymbol\delta \mathbf{x}^\top = \begin{bmatrix} 1 & 2 \\ -2 & -4 \\ 0 & 0 \end{bmatrix}$$. The last row is zero: output 3 was already right, so its weights are not blamed.
- Input: $$\partial L / \partial \mathbf{x} = W^\top \boldsymbol\delta$$ $$= (1 \cdot 1 + 0 \cdot (-2) + 3 \cdot 0,\ 2 \cdot 1 + (-1)(-2) + 1 \cdot 0)$$ $$= (1, 4)$$.
- Check one entry: raise $$W_{21}$$ from 0 to 0.001. Then $$y_2 = -1.999$$, $$L = \tfrac12 (1 + 3.996001) = 2.4980005$$, and the slope is $$-0.0019995 / 0.001 \approx -2$$, the $$(2, 1)$$ entry. ✓

## The Hessian matrix

Go one level deeper for a scalar loss: how does the gradient itself change as you move? That is again a matrix, the **Hessian**. It measures curvature: a bowl that is steep in one direction and flat in another has very different Hessian eigenvalues, and gradient descent struggles on it.

For a scalar $$f(\mathbf{x})$$, the Hessian is the $$n \times n$$ matrix of second partial derivatives — the Jacobian of the gradient:

$$
H_{ij} = \frac{\partial^2 f}{\partial x_i\, \partial x_j}, \qquad
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h} + \tfrac12\, \mathbf{h}^\top H\, \mathbf{h}.
$$

For smooth functions the order of differentiation does not matter, so $$H$$ is symmetric and has real eigenvalues with orthogonal [[Eigenvalues and Eigenvectors|eigenvectors]]. What those eigenvalues say is the subject of the next three sections.

### Minimum, maximum or saddle

At a point where the gradient is zero, the linear term drops out and the Hessian alone decides what happens nearby: $$f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \tfrac12\, \mathbf{h}^\top H\, \mathbf{h}$$. Written in the eigenvector coordinates $$\mathbf{y}$$ of $$H$$, the quadratic form is $$\mathbf{h}^\top H \mathbf{h} = \sum_i \lambda_i y_i^2$$ ([[Eigenvalues and Eigenvectors]]), so each eigenvalue is the **curvature** along its eigenvector.

- All eigenvalues positive: every direction curves up, a bowl, so the point is a local minimum. All negative: a maximum.
- Mixed signs: a **saddle**, as for $$f = x^2 - y^2$$ with $$H = \mathrm{diag}(2, -2)$$, which curves up along $$x$$ and down along $$y$$.
- Some eigenvalues zero: flat directions, where the second-order test cannot decide.

### Why a large condition number slows gradient descent

**A bowl and a canyon.** Two valleys: one round like a bowl, one long and narrow like a canyon. You walk downhill with steps of a fixed size rule. In which valley do you reach the bottom sooner?

The **condition number** $$\kappa = \lambda_{\max} / \lambda_{\min}$$ measures how elongated the bowl is. To see exactly what it does, run gradient descent on a quadratic bowl with its minimum at $$\mathbf{0}$$:

$$
f(\mathbf{x}) = \tfrac12\, \mathbf{x}^\top H \mathbf{x}, \qquad \nabla f(\mathbf{x}) = H\mathbf{x} .
$$

Look along one eigenvector at a time. There the problem has a single variable, and every step multiplies the distance that is left by the same number, $$1 - \eta\lambda_i$$.

**An example.** Let the curvature be 1 in the flat direction and 10 in the steep one, and start at distance 1 from the minimum in both. Here is what each learning rate does:

| $$\eta$$ | Flat direction: each step multiplies by | Steep direction: each step multiplies by | Distances after 10 steps (flat, steep) |
| --- | --- | --- | --- |
| 0.05 | 0.95 | 0.5 | 0.60, 0.001 |
| 0.18 | 0.82 | −0.8 | 0.14, 0.11 |
| 0.25 | 0.75 | −1.5 | 0.06, 57.7 |

With $$\eta = 0.05$$ the steep direction is finished quickly, but the flat one has barely moved. With $$\eta = 0.25$$ the flat direction goes faster, but the steep one blows up. One learning rate has to serve both directions, and the larger the difference in curvature, the worse the compromise.

**The general case.** The table follows from one short calculation.

One step with learning rate $$\eta$$ is

$$
\mathbf{x}_{t+1} = \mathbf{x}_t - \eta H \mathbf{x}_t = (I - \eta H)\, \mathbf{x}_t .
$$

In the eigenvector coordinates of $$H$$ this matrix is diagonal, so the problem splits into independent one-dimensional problems. The coordinate $$y_i$$ along eigenvector $$i$$ evolves as

$$
y_{i,t+1} = (1 - \eta \lambda_i)\, y_{i,t}, \qquad \text{so} \qquad y_{i,t} = (1 - \eta \lambda_i)^t\, y_{i,0} .
$$

The factor $$1 - \eta\lambda_i$$ tells you what happens in each direction:

- **Stability.** Every coordinate shrinks only if $$\lvert 1 - \eta \lambda_i \rvert < 1$$, i.e. $$0 < \eta < 2/\lambda_i$$, for every $$i$$. The steepest direction is the binding one: $$\eta < 2/\lambda_{\max}$$.
- **Zig-zag.** If $$\eta\lambda_{\max} > 1$$, the factor for the steep direction is negative: the iterate overshoots and flips sides every step.
- **Crawl.** The flattest direction shrinks by $$1 - \eta\lambda_{\min}$$ per step. With $$\eta$$ just under $$2/\lambda_{\max}$$ that is just above $$1 - 2\lambda_{\min}/\lambda_{\max} = 1 - 2/\kappa$$: close to 1 when $$\kappa$$ is large.

The best single learning rate balances the two ends: $$\eta = 2/(\lambda_{\min} + \lambda_{\max})$$, where the flattest and the steepest direction shrink by the same factor, $$(\kappa - 1)/(\kappa + 1)$$ in size. Even with this best choice, a large $$\kappa$$ is slow:

- For $$\kappa = 10$$ the factor is $$9/11 \approx 0.82$$, and cutting the error by 100× takes about 23 steps.
- For $$\kappa = 1000$$ the factor is $$0.998$$, and it takes about 2,300 steps.

A problem with a large $$\kappa$$ is called **ill-conditioned**. Input standardization, normalization layers and the per-coordinate rescaling of [[Momentum and Adam|Adam]] are partly motivated by making the effective $$\kappa$$ smaller.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.18,"momentum":0,"steps":30,"start":[-4,2]}'></div>
<figcaption>Try it: f(x, y) = ½(x² + 10y²) has Hessian diag(1, 10) and condition number 10. Gradient descent must keep η below 2/10 = 0.2 to stay stable in the steep y direction; η = 0.18 is close to the best fixed step 2/11: each step flips the sign of the y error and leaves 0.8 of its size, and leaves 0.82 of the x error, so neither can go faster without slowing the other. Lower η and the zig-zag stops but x crawls even slower; add momentum to speed up the flat direction.</figcaption>
</figure>

### Newton's method, and why deep learning does without it

**Newton's method** jumps to the minimum of the quadratic approximation, $$\mathbf{h} = -H^{-1} \nabla f$$. (That point is a minimum only if every eigenvalue of $$H$$ is positive; otherwise it is a saddle or a maximum, see [[Taylor Series]].) On a quadratic bowl it lands exactly on the minimum in one step, whatever $$\kappa$$ is. For a network with $$n$$ parameters, though, $$H$$ has $$n^2$$ entries ($$10^{18}$$ for a billion parameters), so deep learning uses first-order methods, with [[Momentum and Adam]] adding cheap per-coordinate rescaling instead of true curvature.

What you can afford is a product of $$H$$ with one vector. The Hessian is the Jacobian of the gradient, so a small move along $$\mathbf{v}$$ changes the gradient like this:

$$
\nabla f(\mathbf{x} + \epsilon \mathbf{v}) \approx \nabla f(\mathbf{x}) + \epsilon H\mathbf{v} .
$$

The **Hessian–vector product** $$H\mathbf{v}$$ therefore says how the gradient changes as you move along $$\mathbf{v}$$. Automatic differentiation computes it exactly, for a small multiple of the cost of one gradient, and never stores $$H$$.

This is enough to find $$\lambda_{\max}$$, which sets the largest stable learning rate, even for a large network. The method is power iteration ([[Eigenvalues and Eigenvectors]]):

1. Start from a random vector and repeat $$\mathbf{v} \leftarrow H\mathbf{v} / \lVert H\mathbf{v} \rVert$$. This finds the eigenvalue of largest size.
2. If it is positive, it is $$\lambda_{\max}$$, and you are done.
3. If it is negative, say $$-c$$, run the same iteration on $$H + cI$$. Adding $$cI$$ raises every eigenvalue by $$c$$, so none is negative any more and the iteration finds $$\lambda_{\max} + c$$. Subtract $$c$$ from the result.

### Gradient and Hessian of least squares

Fitting a line to three points is small enough to compute everything by hand: the gradient, the curvature, the best line, and how large a step may be.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it by hand: what is the best line through $$(0, 1)$$, $$(1, 2)$$, $$(2, 4)$$?</summary>

Fit a line $$\hat y = w_0 + w_1 x$$ to the points $$(0, 1), (1, 2), (2, 4)$$. With the design matrix $$X$$ (rows $$(1, x_i)$$) the loss is $$L(\mathbf{w}) = \lVert X\mathbf{w} - \mathbf{y} \rVert^2$$, so by the identity above

$$
\nabla L = 2X^\top (X\mathbf{w} - \mathbf{y}), \qquad H = 2X^\top X = \begin{bmatrix} 6 & 6 \\ 6 & 10 \end{bmatrix}.
$$

- Setting the gradient to zero gives the **normal equations** $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$: $$\begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix} \mathbf{w} = \begin{bmatrix} 7 \\ 10 \end{bmatrix}$$, so $$\mathbf{w} = (5/6,\ 3/2) \approx (0.83, 1.5)$$.
- Check: the residuals $$X\mathbf{w} - \mathbf{y} = (-1/6,\ 1/3,\ -1/6)$$ sum to 0 and are orthogonal to the $$x$$ column: $$0 \cdot (-\tfrac16) + 1 \cdot \tfrac13 + 2 \cdot (-\tfrac16) = 0$$. ✓
- The Hessian is constant (the loss is quadratic) with eigenvalues $$8 \pm \sqrt{40} \approx 14.3$$ and $$1.7$$: both positive, so this is the unique minimum, and $$\kappa \approx 8.5$$. Gradient descent on this loss needs $$\eta < 2/14.3 \approx 0.14$$, and even with the best fixed step its error shrinks only by a factor $$(\kappa - 1)/(\kappa + 1) \approx 0.79$$ per step, while Newton's method solves it in one step (it is the normal equations).

</details>

The same analysis works on a real regression with 12 features (Figure 2). The loss is now averaged over the $$n$$ examples, so the Hessian is $$2X^\top X / n$$, a 12 × 12 matrix, and every prediction of the condition-number section can be checked against an actual gradient-descent run.

<figure class="nb-fig">
<img src="/assets/img/notebook/jacobian-hessian-wine-curvature.png" alt="Three panels. a: the 12 eigenvalues of the least-squares Hessian for the wine data on a log scale, sorted; with raw units they fall from about 200,000 to 0.016, with standardized features from 9.3 to 0.21. b: absolute error of gradient descent along three eigenvectors against the step, on a log scale; measured circles sit exactly on straight lines; the largest- and smallest-eigenvalue directions shrink slowly with factors −0.96 and +0.96, the sixth direction quickly with factor 0.74. c: loss above its minimum against the step on a log scale; gradient descent drops fast at first and then falls along a slow straight line, staying below the dashed worst-case line; an arrow marks that Newton's method reaches the minimum after one step." loading="lazy">
<figcaption>Figure 2. The curvature of a real loss: predicting the alcohol in 178 wines. (a) The eigenvalues of the Hessian: rescaling the features brings the condition number from 1.2·10⁷ down to 45. (b) Along each eigenvector the error shrinks by its own fixed factor per step. (c) Gradient descent needs many steps; one Newton step lands on the minimum. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn). Figure drawn for this notebook.</span></figcaption>
</figure>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A linear layer $$\mathbf{y} = W\mathbf{x}$$ has $$W = \begin{bmatrix} 1 & 0 & 2 \\ 1 & 1 & 0 \end{bmatrix}$$, input $$\mathbf{x} = (3, 1, 0)$$, and receives $$\boldsymbol\delta = \partial L / \partial \mathbf{y} = (2, -1)$$. Compute $$\partial L / \partial W$$ and $$\partial L / \partial \mathbf{x}$$.</summary>

$$\partial L / \partial W = \boldsymbol\delta\, \mathbf{x}^\top = \begin{bmatrix} 6 & 2 & 0 \\ -3 & -1 & 0 \end{bmatrix}$$, a $$2 \times 3$$ matrix like $$W$$. $$\partial L / \partial \mathbf{x} = W^\top \boldsymbol\delta = (2 - 1,\ 0 - 1,\ 4 + 0) = (1, -1, 4)$$, three entries like $$\mathbf{x}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">At a point with zero gradient, the Hessian is $$H = \begin{bmatrix} 2 & 4 \\ 4 & 2 \end{bmatrix}$$. Both diagonal entries are positive; is the point a minimum?</summary>

No. The eigenvalues are $$2 + 4 = 6$$ (eigenvector $$(1, 1)$$) and $$2 - 4 = -2$$ (eigenvector $$(1, -1)$$). Mixed signs make it a saddle: for $$f = x^2 + 4xy + y^2$$, moving along $$(1, -1)$$ gives $$f(t, -t) = -2t^2$$. The signs of the eigenvalues decide, not the diagonal entries.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A quadratic loss has Hessian eigenvalues 0.5 and 50. What is the largest stable learning rate for gradient descent, and roughly how fast does the error shrink with the best fixed one?</summary>

Stability needs $$\eta < 2/\lambda_{\max} = 0.04$$. The condition number is $$\kappa = 100$$, so even the best fixed step $$\eta = 2/(\lambda_{\min} + \lambda_{\max})$$ shrinks the error only by $$99/101 \approx 0.98$$ per step: about 230 steps for a 100-fold reduction (see [Why a large condition number slows gradient descent](#why-a-large-condition-number-slows-gradient-descent)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Newton's method solves a quadratic in one step whatever its condition number. Why do deep networks still train with first-order methods?</summary>

Newton needs the Hessian, which has $$n^2$$ entries for $$n$$ parameters: $$10^{18}$$ for a billion parameters, far too many to store, let alone invert. Gradient methods need only $$n$$ numbers per step, and optimizers such as Adam add a cheap per-coordinate rescaling instead of true curvature.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A ReLU layer of width 4096 sits inside a network. What does backpropagation do with its Jacobian?</summary>

It never builds it. The Jacobian is diagonal, with 1 where the input was positive and 0 elsewhere, so the vector–Jacobian product $$\boldsymbol\delta^\top J$$ is just $$\boldsymbol\delta$$ with a mask applied element by element. Building it would mean about 16.8 million entries, all but 4096 of them zero.

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5 (Vector Calculus), the sections on gradients of vector-valued functions (Jacobian), gradients of matrices, useful identities, and higher-order derivatives.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3.1 (Beyond the Gradient: Jacobian and Hessian Matrices); chapter 6, section 6.5 (Back-Propagation) for gradients of tensors.
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): "Linear algebra and calculus refresher", the matrix-calculus part (gradient, Hessian, useful identities).
- [Boyd & Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/): chapter 9 (Unconstrained Minimization), on gradient descent, condition number and Newton's method.
- [JAX, The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html): Jacobian–vector, vector–Jacobian and Hessian–vector products in a few lines of code.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** The Hessian of a real least-squares loss: predicting the alcohol content of 178 wines from their 12 other chemical measurements. (a) Eigenvalues of H = (2/n) XᵀX. In raw units the condition number is 1.2·10⁷: the largest eigenvalue comes almost entirely from proline, measured in mg/L with values in the hundreds. After standardizing each feature, κ = 45.

(b) Gradient descent on the standardized loss with the best fixed step η = 2/(λ\_min + λ\_max) = 0.21, with the error w − w\* written in the eigenvector coordinates of H. Each coordinate shrinks by exactly its own factor 1 − ηλᵢ per step: −0.96 along the steepest direction (the error flips sign every step), +0.96 along the flattest, and +0.74 along a middle direction, which falls below 10⁻⁸ within 60 steps.

(c) The loss therefore needs 25 steps to fall 100-fold and is still 1.6·10⁻⁴ above its minimum after 60 steps. The dashed line is the worst case ((κ − 1)/(κ + 1))²ᵗ. One Newton step, w = −H⁻¹∇L(0), lands on the minimum up to rounding error.

</div>
