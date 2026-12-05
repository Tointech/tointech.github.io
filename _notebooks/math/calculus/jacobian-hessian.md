---
title: "Jacobian, Hessian and Matrix Calculus"
status: leaf
updated: 2026-12-05
order: 4
tags: [calculus, linear-algebra]
aliases: [Jacobian and Hessian, Matrix Calculus, Jacobian, Hessian]
---
> **Why it matters.** A layer maps a vector to a vector, and its weights form a matrix, so its derivatives are matrices too. The Jacobian is the derivative of a whole layer (backpropagation is a chain of Jacobian products), matrix calculus gives the gradient with respect to a weight matrix (the two matmuls of every backward pass), and the Hessian is the curvature of the loss, which explains why training is fast in some directions and painfully slow in others.

**Builds on:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Matrices]] · [[Eigenvalues and Eigenvectors]]<br>**Leads to:** [[Taylor Series]] · [[Backpropagation]] · [[Linear Regression]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

## Intuition
A derivative is the best linear approximation of a function near a point. For one input and one output that approximation is a number (a slope). For $$n$$ inputs and one output it is a vector (the gradient). For $$n$$ inputs and $$m$$ outputs it must be a linear map from $$\mathbb{R}^n$$ to $$\mathbb{R}^m$$ — a matrix: the **Jacobian**.

Go one level deeper for a scalar loss: how does the gradient itself change as you move? That is again a matrix, the **Hessian**. It measures curvature: a bowl that is steep in one direction and flat in another has very different Hessian eigenvalues, and gradient descent struggles on it.

## The Jacobian
For $$f: \mathbb{R}^n \to \mathbb{R}^m$$, the Jacobian is the $$m \times n$$ matrix of all first partial derivatives,

$$
J_{ij} = \frac{\partial f_i}{\partial x_j}, \qquad f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + J\,\mathbf{h}.
$$

Row $$i$$ is the gradient of output $$i$$; column $$j$$ says how all outputs respond to input $$j$$. Three Jacobians you meet in every network:

- **Linear layer** $$\mathbf{y} = W\mathbf{x} + \mathbf{b}$$: $$J = W$$. A linear map is its own best linear approximation.
- **Element-wise activation** such as ReLU: output $$i$$ depends only on input $$i$$, so $$J$$ is diagonal, with $$1$$ where $$x_i > 0$$ and $$0$$ elsewhere.
- **Softmax** $$\mathbf{s} = \mathrm{softmax}(\mathbf{z})$$: $$\partial s_i / \partial z_j = s_i(\delta_{ij} - s_j)$$, i.e. $$J = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$$. Every output depends on every input, because the probabilities must sum to 1.

**Chain rule.** For a composition, Jacobians multiply: $$J_{f \circ g}(\mathbf{x}) = J_f(g(\mathbf{x}))\, J_g(\mathbf{x})$$ — the [[Chain Rule]]'s sum over paths, done by matrix multiplication. When the last function is a scalar loss $$L$$, the leftmost factor is a row vector $$\partial L / \partial \mathbf{y}$$, and the product $$\frac{\partial L}{\partial \mathbf{y}} J$$ is a **vector–Jacobian product**. [[Backpropagation]] computes exactly these, from the loss backward, and never builds a Jacobian: for ReLU the product is an element-wise mask, for a linear layer it is $$W^\top \boldsymbol\delta$$. (The ReLU Jacobian of a 4096-wide layer would have $$4096^2 \approx 16.8$$ million entries, all but 4096 of them zero.)

## Matrix calculus: gradients with respect to matrices
For a scalar loss $$L$$ and a weight matrix $$W \in \mathbb{R}^{m \times n}$$, the gradient $$\partial L / \partial W$$ is the $$m \times n$$ matrix of the partials $$\partial L / \partial W_{ij}$$ — **the same shape as $$W$$** (it is what `W.grad` holds). Checking shapes catches most mistakes. A few identities cover most derivations (column vectors, $$A$$ a constant matrix):

$$
\nabla_{\mathbf{x}}\, (\mathbf{a}^\top \mathbf{x}) = \mathbf{a}, \qquad
\nabla_{\mathbf{x}}\, (\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\,\mathbf{x}, \qquad
\nabla_{\mathbf{x}}\, \lVert A\mathbf{x} - \mathbf{b} \rVert^2 = 2A^\top (A\mathbf{x} - \mathbf{b}).
$$

**A linear layer inside a network.** Let $$\mathbf{y} = W\mathbf{x}$$ and let $$\boldsymbol\delta = \partial L / \partial \mathbf{y}$$ arrive from the layers above. Since $$y_i = \sum_j W_{ij} x_j$$, the weight $$W_{ij}$$ only touches $$y_i$$, with slope $$x_j$$, so $$\partial L / \partial W_{ij} = \delta_i x_j$$. In matrix form:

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
<figcaption>Figure 1. The weight gradient of a linear layer is an outer product: a 3×1 column δ times a 1×2 row xᵀ gives a 3×2 matrix, exactly the shape of W. Numbers from the worked example below.</figcaption>
</figure>

## The Hessian
For a scalar $$f(\mathbf{x})$$, the Hessian is the $$n \times n$$ matrix of second partial derivatives — the Jacobian of the gradient:

$$
H_{ij} = \frac{\partial^2 f}{\partial x_i\, \partial x_j}, \qquad
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h} + \tfrac12\, \mathbf{h}^\top H\, \mathbf{h}.
$$

For smooth functions the order of differentiation does not matter, so $$H$$ is symmetric and has real eigenvalues with orthogonal [[Eigenvalues and Eigenvectors|eigenvectors]]. Each eigenvalue is the **curvature** along its eigenvector:

- All eigenvalues positive: a bowl — a point with zero gradient is a local minimum. All negative: a maximum. Mixed signs: a **saddle**, as for $$f = x^2 - y^2$$ with $$H = \mathrm{diag}(2, -2)$$, which curves up along $$x$$ and down along $$y$$.
- The **condition number** $$\kappa = \lambda_{\max} / \lambda_{\min}$$ measures how elongated the bowl is. On a quadratic, gradient descent is stable only for $$\eta < 2/\lambda_{\max}$$, and then the error along the flattest direction still keeps at least a fraction $$1 - 2/\kappa$$ of itself after every step: a large $$\kappa$$ means zig-zagging across the steep direction while crawling along the flat one.
- **Newton's method** jumps to the minimum of the quadratic approximation, $$\mathbf{h} = -H^{-1} \nabla f$$. On a quadratic it lands exactly on the minimum in one step, whatever $$\kappa$$ is. For a network with $$n$$ parameters, though, $$H$$ has $$n^2$$ entries — $$10^{18}$$ for a billion parameters — so deep learning uses first-order methods, with [[Momentum and Adam]] adding cheap per-coordinate rescaling instead of true curvature.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.18,"momentum":0,"steps":30,"start":[-4,2]}'></div>
<figcaption>Try it: f(x, y) = ½(x² + 10y²) has Hessian diag(1, 10) and condition number 10. Gradient descent must keep η below 2/10 = 0.2 to stay stable in the steep y direction; at η = 0.18 it zig-zags in y while crawling along x. Lower η and the zig-zag stops but x crawls even slower; add momentum to speed up the flat direction.</figcaption>
</figure>

## Worked example
**1. A linear layer's gradients (Figure 1).** Let

$$
W = \begin{bmatrix} 1 & 2 \\ 0 & -1 \\ 3 & 1 \end{bmatrix}, \qquad \mathbf{x} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}, \qquad L = \tfrac12 \lVert W\mathbf{x} - \mathbf{t} \rVert^2, \quad \mathbf{t} = (4, 0, 5).
$$

- Forward: $$\mathbf{y} = W\mathbf{x} = (5, -2, 5)$$ and $$L = \tfrac12 (1 + 4 + 0) = 2.5$$.
- From above: $$\boldsymbol\delta = \mathbf{y} - \mathbf{t} = (1, -2, 0)$$.
- Weights: $$\partial L / \partial W = \boldsymbol\delta \mathbf{x}^\top = \begin{bmatrix} 1 & 2 \\ -2 & -4 \\ 0 & 0 \end{bmatrix}$$. The last row is zero: output 3 was already right, so its weights are not blamed.
- Input: $$\partial L / \partial \mathbf{x} = W^\top \boldsymbol\delta = (1 \cdot 1 + 0 \cdot (-2) + 3 \cdot 0,\ 2 \cdot 1 + (-1)(-2) + 1 \cdot 0) = (1, 4)$$.
- Check one entry: raise $$W_{21}$$ from 0 to 0.001. Then $$y_2 = -1.999$$, $$L = \tfrac12 (1 + 3.996001) = 2.4980005$$, and the slope is $$-0.0019995 / 0.001 \approx -2$$, the $$(2, 1)$$ entry. ✓

**2. Least squares, gradient and Hessian.** Fit a line $$\hat y = w_0 + w_1 x$$ to the points $$(0, 1), (1, 2), (2, 4)$$. With the design matrix $$X$$ (rows $$(1, x_i)$$) the loss is $$L(\mathbf{w}) = \lVert X\mathbf{w} - \mathbf{y} \rVert^2$$, so by the identity above

$$
\nabla L = 2X^\top (X\mathbf{w} - \mathbf{y}), \qquad H = 2X^\top X = \begin{bmatrix} 6 & 6 \\ 6 & 10 \end{bmatrix}.
$$

- Setting the gradient to zero gives the **normal equations** $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$: $$\begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix} \mathbf{w} = \begin{bmatrix} 7 \\ 10 \end{bmatrix}$$, so $$\mathbf{w} = (5/6,\ 3/2) \approx (0.83, 1.5)$$.
- Check: the residuals $$X\mathbf{w} - \mathbf{y} = (-1/6,\ 1/3,\ -1/6)$$ sum to 0 and are orthogonal to the $$x$$ column: $$0 \cdot (-\tfrac16) + 1 \cdot \tfrac13 + 2 \cdot (-\tfrac16) = 0$$. ✓
- The Hessian is constant (the loss is quadratic) with eigenvalues $$8 \pm \sqrt{40} \approx 14.3$$ and $$1.7$$: both positive, so this is the unique minimum, and $$\kappa \approx 8.5$$. Gradient descent on this loss needs $$\eta < 2/14.3 \approx 0.14$$.

## Learn more
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5 (Vector Calculus), the sections on gradients of vector-valued functions (Jacobian), gradients of matrices, useful identities, and higher-order derivatives.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3.1 (Beyond the Gradient: Jacobian and Hessian Matrices); chapter 6, section 6.5 (Back-Propagation) for gradients of tensors.
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): "Linear algebra and calculus refresher", the matrix-calculus part (gradient, Hessian, useful identities).
- [Boyd & Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/): chapter 9 (Unconstrained Minimization), on gradient descent, condition number and Newton's method.
