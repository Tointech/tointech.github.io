---
title: "Jacobian, Hessian and Matrix Calculus"
updated: 2027-01-02
order: 4
tags: [calculus, linear-algebra]
aliases: [Jacobian and Hessian, Matrix Calculus, Jacobian, Hessian]
---

> **Why it matters.** A layer of a network takes a vector and returns a vector, so it has one derivative for every pair of an output and an input. These derivatives form a matrix, the Jacobian. Backpropagation multiplies the Jacobians of all layers. The weights of a layer are a matrix too, and this note shows how to take the derivative of the loss with respect to all of them at once. The Hessian is the matrix of second derivatives. It says how strongly the loss curves in each direction, which explains why training is fast in some directions and slow in others.

**Builds on:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Matrices]] · [[Eigenvalues and Eigenvectors]]<br>**Leads to:** [[Taylor Series]] · [[Backpropagation]] · [[Linear Regression]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

## From slope to gradient to Jacobian

A derivative predicts how the output changes when the input moves by a small step. What kind of object it is depends on how many numbers go in and out:

- **One input, one output.** The derivative is one number, the slope. Multiply it by the step.
- **$$n$$ inputs, one output.** It is a vector of $$n$$ slopes, the gradient. Take its dot product with the step.
- **$$n$$ inputs, $$m$$ outputs.** Each output has its own gradient with $$n$$ entries. Stacked as rows they form a matrix with $$m$$ rows and $$n$$ columns, called the **Jacobian**. Multiply it by the step to get the change in all $$m$$ outputs.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/jacobian-hessian.svg" alt="" width="120" height="84">
<div markdown="1">

**Under the magnifying glass.** A function bends a neat square grid into curves. Now zoom in on one point, further and further. Do the lines stay curved?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="jacobian" data-config='{"p":[-2,1]}'></div>
<figcaption>Press Play. Left: a small square around the point (−2, 1). Right: where the function f(x, y) = (x + sin y, y + sin x) sends this square. It takes two numbers and returns two numbers, and it bends the lines of the grid. The dashed orange grid is the prediction of one matrix J, the Jacobian at (−2, 1).</figcaption>
</figure>

What to notice:

- **From far away the lines are bent**, and the two grids clearly differ.
- **Close up they are straight, parallel and evenly spaced.** That is what a matrix does to a grid ([[Matrices]]), so close up the function and its matrix J do almost the same thing.
- **Each point has its own matrix.** Choose another point and J changes.

## The Jacobian of a layer

Let $$f$$ take $$n$$ numbers and return $$m$$ numbers $$f_1, \dots, f_m$$. The Jacobian $$J$$ is the $$m \times n$$ matrix whose entry in row $$i$$, column $$j$$ is the partial derivative of output $$i$$ with respect to input $$j$$. For a small step $$\mathbf{h}$$ it predicts the change in the outputs:

$$
J_{ij} = \frac{\partial f_i}{\partial x_j}, \qquad f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + J\,\mathbf{h}.
$$

Row $$i$$ is the gradient of output $$i$$. Column $$j$$ says how all outputs change when only input $$j$$ changes.

Take the function from the figure above, $$f(x, y) = (x + \sin y,\ y + \sin x)$$, at the point $$(-2, 1)$$. The first row holds the derivatives of $$x + \sin y$$ with respect to $$x$$ and $$y$$, the second those of $$y + \sin x$$. The numbers come from $$\cos 1 \approx 0.54$$ and $$\cos(-2) \approx -0.42$$:

$$
J = \begin{bmatrix} 1 & \cos y \\ \cos x & 1 \end{bmatrix} \approx \begin{bmatrix} 1 & 0.54 \\ -0.42 & 1 \end{bmatrix} .
$$

Now move by $$\mathbf{h} = (0.01, 0.02)$$. The matrix predicts the changes $$1 \cdot 0.01 + 0.54 \cdot 0.02 \approx 0.0208$$ and $$-0.42 \cdot 0.01 + 1 \cdot 0.02 = 0.0158$$. Computing $$f$$ at both points gives the true changes, $$0.0206$$ and $$0.0159$$.

Three kinds of functions are found in most networks. Their Jacobians are:

- **Linear layer** $$\mathbf{y} = W\mathbf{x} + \mathbf{b}$$, with weights $$W$$ and a fixed vector $$\mathbf{b}$$: $$J = W$$. Output $$i$$ is $$\sum_j W_{ij} x_j + b_i$$, and its derivative with respect to $$x_j$$ is $$W_{ij}$$.
- **A function applied to each entry separately**, such as ReLU, which keeps positive numbers and replaces negative ones by 0. Output $$i$$ depends only on input $$i$$, so all entries of $$J$$ off the diagonal are 0. On the diagonal there is $$1$$ where $$x_i > 0$$ and $$0$$ where $$x_i < 0$$.
- **Softmax** turns a vector of scores $$\mathbf{z}$$ into positive shares $$\mathbf{s}$$ that add up to 1, so that they can be read as probabilities: $$s_i = e^{z_i} / \sum_k e^{z_k}$$. Its derivatives are $$\partial s_i / \partial z_j = s_i(\delta_{ij} - s_j)$$, where the symbol $$\delta_{ij}$$ is 1 if $$i = j$$ and 0 otherwise. As a matrix, $$J = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$$, where $$\mathrm{diag}(\mathbf{s})$$ has the entries of $$\mathbf{s}$$ on the diagonal and zeros elsewhere.

### Deriving the softmax Jacobian

Raise one score and its own share goes up. All the other shares go down, because the shares always add up to 1. Take the shares $$\mathbf{s} = (0.7, 0.2, 0.1)$$ and raise the first score, so $$j = 1$$ and $$s_j = 0.7$$. By the formula $$s_i\delta_{ij} - s_i s_j$$ the three shares change at the rates $$0.7 - 0.7 \cdot 0.7 = 0.21$$, $$-0.2 \cdot 0.7 = -0.14$$ and $$-0.1 \cdot 0.7 = -0.07$$. These add up to 0, as they must.

<details class="nb-more" markdown="1">
<summary markdown="span">The derivation, two checks and the link to cross-entropy</summary>

Write $$s_i = e^{z_i} / S$$ where $$S = \sum_k e^{z_k}$$ is the sum in the denominator. Only one term of $$S$$ contains $$z_j$$, so $$\partial S / \partial z_j = e^{z_j}$$. The derivative of a fraction is $$(u/v)' = (u'v - uv')/v^2$$. Use it with $$u = e^{z_i}$$, $$v = S$$:

$$
\frac{\partial s_i}{\partial z_j} = \frac{\delta_{ij}\, e^{z_i}\, S - e^{z_i}\, e^{z_j}}{S^2}
$$

$$
= \delta_{ij}\, \frac{e^{z_i}}{S} - \frac{e^{z_i}}{S}\cdot\frac{e^{z_j}}{S} = s_i\, \delta_{ij} - s_i s_j .
$$

The factor $$\delta_{ij}$$ appears because the numerator $$e^{z_i}$$ changes with $$z_j$$ only if $$i = j$$, while the denominator changes with every $$z_j$$. Two checks of the formula: Each column sums to 0 ($$\sum_i (s_i\delta_{ij} - s_i s_j) = s_j - s_j = 0$$): the probabilities always add to 1, so their changes add to 0. Each row also sums to 0: adding the same constant to every score does not change the shares.

Softmax is mostly used together with a loss called **cross-entropy**, $$L = -\ln s_c$$, where $$c$$ is the number of the correct class: the loss is small when the share of the correct class is close to 1. Since the derivative of $$-\ln s_c$$ is $$-1/s_c$$, the chain rule gives $$\partial L / \partial z_j = -\frac{1}{s_c}\, s_c(\delta_{cj} - s_j) = s_j - \delta_{cj}$$. Let $$\mathbf{y}$$ be the vector with a 1 at position $$c$$ and zeros elsewhere. Then $$\partial L / \partial \mathbf{z} = \mathbf{s} - \mathbf{y}$$, the shares minus the correct answer. [[Softmax]] and [[Logistic Regression]] use this result.

</details>

## Backpropagation multiplies Jacobians without building them

**The problem: Jacobians are large.** A ReLU layer with 4096 inputs and 4096 outputs has a Jacobian with $$4096^2 \approx 16.8$$ million entries. All entries off the diagonal are zero, so at most 4096 of them are not. Building such a matrix for every layer and multiplying them all would waste memory and time.

**Only a row is needed.** The [[Chain Rule]] says that the derivative of a chain of layers is the product of their Jacobians, with the last layer on the left. In training, the last function is the loss $$L$$, which is a single number. So the leftmost factor is a single row, $$\partial L / \partial \mathbf{y}$$: the derivatives of the loss with respect to the outputs $$\mathbf{y}$$ of the last layer. A row times a matrix is again a row. If you start multiplying at the loss, you therefore never need more than a row. Each step is a product $$\frac{\partial L}{\partial \mathbf{y}} J$$, called a **vector–Jacobian product**.

**The matrix $$J$$ is never built**, because each kind of layer has a quicker way to compute its product:

- **ReLU:** keep the entries of the row where the input was positive and set the others to 0. For the inputs $$(0.5, -2, 1)$$, the Jacobian has the diagonal $$1, 0, 1$$, so the row $$(3, -1, 2)$$ becomes $$(3, 0, 2)$$.
- **Linear layer:** multiply the row by $$W$$. This matrix is the Jacobian, and the layer has it in memory anyway.

[[Backpropagation]] computes these products, one layer after another, starting at the loss.

**Row or column?** With one row per output, the derivative of the loss with respect to $$n$$ inputs is a $$1 \times n$$ row, and the chain rule reads $$\frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{y}} J$$. But gradients are usually written as columns. Let $$\boldsymbol\delta$$ (the Greek letter delta) be the column of the numbers $$\partial L / \partial y_i$$. For a linear layer, where $$J = W$$, the row is $$\boldsymbol\delta^\top W$$, and the same numbers as a column are $$W^\top \boldsymbol\delta$$. In general, $$\nabla_{\mathbf{x}} L = J^\top \nabla_{\mathbf{y}} L$$, where $$\nabla_{\mathbf{x}}$$ means the gradient with respect to $$\mathbf{x}$$. Books differ: Mathematics for Machine Learning writes gradients as rows, the Deep Learning book as columns. So check the shapes before you copy a formula. From here on, gradients are columns.

## Gradients with respect to a weight matrix

The loss $$L$$ is one number, and it depends on every entry of the weight matrix $$W$$. Its derivatives $$\partial L / \partial W_{ij}$$ are arranged like the weights themselves: if $$W$$ has $$m$$ rows and $$n$$ columns, then $$\partial L / \partial W$$ is also an $$m \times n$$ matrix, **the same shape as $$W$$**. In PyTorch this is the matrix stored in `W.grad`. If a formula gives another shape, it is wrong.

Three formulas cover many derivations. In them $$\mathbf{a}$$, $$\mathbf{b}$$ and the matrix $$A$$ are constant, and $$\mathbf{x}$$ varies:

$$
\nabla_{\mathbf{x}}\, (\mathbf{a}^\top \mathbf{x}) = \mathbf{a}, \qquad
\nabla_{\mathbf{x}}\, (\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\,\mathbf{x}, \qquad
\nabla_{\mathbf{x}}\, \lVert A\mathbf{x} - \mathbf{b} \rVert^2 = 2A^\top (A\mathbf{x} - \mathbf{b}).
$$

### Where the identities come from

The first says that the gradient of a weighted sum is the vector of weights: $$3x_1 + 5x_2$$ has the gradient $$(3, 5)$$.

The second is the version for many variables of a rule you know, $$\frac{d}{dx} a x^2 = 2ax$$. The function $$x_1^2 + 3x_2^2$$ is $$\mathbf{x}^\top A \mathbf{x}$$ with $$A = \begin{bmatrix} 1 & 0 \\ 0 & 3 \end{bmatrix}$$. Here $$A^\top = A$$, so the formula gives $$2A\mathbf{x} = (2x_1, 6x_2)$$, the gradient found in [[Partial Derivatives and Gradients]].

The third is the squared length of an error, the kind of loss used in least squares. All three are proved by writing out the sums and taking ordinary partial derivatives.

<details class="nb-more" markdown="1">
<summary markdown="span">The three derivations</summary>

The first: $$\mathbf{a}^\top \mathbf{x} = \sum_i a_i x_i$$, so its derivative with respect to $$x_k$$ is $$a_k$$. For the second, write the product as a double sum

$$
\mathbf{x}^\top A \mathbf{x} = \sum_i \sum_j x_i\, A_{ij}\, x_j .
$$

The variable $$x_k$$ appears in two kinds of terms: those with $$i = k$$, contributing $$\sum_j A_{kj} x_j = (A\mathbf{x})_k$$, and those with $$j = k$$, contributing $$\sum_i x_i A_{ik} = (A^\top \mathbf{x})_k$$. (The term with $$i = j = k$$ is $$A_{kk} x_k^2$$, whose derivative $$2A_{kk}x_k$$ is split between the two.) So

$$
\frac{\partial}{\partial x_k}\, \mathbf{x}^\top A \mathbf{x} = (A\mathbf{x})_k + (A^\top \mathbf{x})_k
\quad\Longrightarrow\quad
\nabla_{\mathbf{x}}\, (\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\,\mathbf{x},
$$

which is $$2A\mathbf{x}$$ when $$A$$ is symmetric ($$A^\top = A$$). The third follows from the first two. A squared length is the dot product of a vector with itself. Multiply it out:

$$
\lVert A\mathbf{x} - \mathbf{b} \rVert^2 = \mathbf{x}^\top (A^\top A)\, \mathbf{x} - 2\, (A^\top \mathbf{b})^\top \mathbf{x} + \mathbf{b}^\top \mathbf{b} .
$$

The first term has the form of the second formula, with the symmetric matrix $$A^\top A$$, so its gradient is $$2A^\top A\mathbf{x}$$. The second is a weighted sum of the $$x_i$$, with gradient $$-2A^\top \mathbf{b}$$. The third does not contain $$\mathbf{x}$$. Adding them gives $$2A^\top (A\mathbf{x} - \mathbf{b})$$, the same result [[Partial Derivatives and Gradients]] gets entry by entry for least squares.

</details>

### A linear layer inside a network

Take a linear layer $$\mathbf{y} = W\mathbf{x}$$ with $$n$$ inputs and $$m$$ outputs. Suppose backpropagation has already computed $$\boldsymbol\delta = \partial L / \partial \mathbf{y}$$, the derivatives of the loss with respect to the layer's outputs. We want the derivatives with respect to its weights and its inputs. Output $$i$$ is $$y_i = \sum_j W_{ij} x_j$$. The weight $$W_{ij}$$ appears only in this output, where it is multiplied by $$x_j$$. So by the chain rule $$\partial L / \partial W_{ij} = \delta_i x_j$$. The matrix with these entries is a column times a row, called an **outer product**. The derivative with respect to the inputs is the product $$W^\top \boldsymbol\delta$$ from above. The shapes are in brackets:

$$
\frac{\partial L}{\partial W} = \boldsymbol\delta\, \mathbf{x}^\top \ (m \times n), \qquad
\frac{\partial L}{\partial \mathbf{x}} = W^\top \boldsymbol\delta \ (n).
$$

In training, a layer processes $$B$$ examples at once, called a batch. Store them as the rows of a matrix $$X$$ with shape $$B \times n$$, and the outputs as the rows of $$Y = X W^\top$$. Let $$\Delta$$ be the $$B \times m$$ matrix whose rows are the vectors $$\boldsymbol\delta$$ of the examples. Adding up the outer products of all examples gives $$\partial L / \partial W = \Delta^\top X$$, and the inputs get $$\partial L / \partial X = \Delta W$$. These are the two matrix multiplications that each linear layer needs in the backward pass. You can check the shapes: $$(m \times B)(B \times n) = m \times n$$, like $$W$$, and $$(B \times m)(m \times n) = B \times n$$, like $$X$$.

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
<figcaption>Figure 1. The weight gradient of a linear layer is an outer product: a 3×1 column δ times a 1×2 row xᵀ gives a 3×2 matrix, the same shape as W. The numbers come from the calculation below.</figcaption>
</figure>

### A linear layer's gradients by hand

Here is the calculation behind Figure 1. The layer has 2 inputs and 3 outputs, $$\mathbf{t}$$ is the vector of target outputs, and the loss is half the squared distance between output and target:

$$
W = \begin{bmatrix} 1 & 2 \\ 0 & -1 \\ 3 & 1 \end{bmatrix}, \qquad \mathbf{x} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}, \qquad L = \tfrac12 \lVert W\mathbf{x} - \mathbf{t} \rVert^2, \quad \mathbf{t} = (4, 0, 5).
$$

- Forward: $$\mathbf{y} = W\mathbf{x} = (1 + 4,\ 0 - 2,\ 3 + 2) = (5, -2, 5)$$. The errors are $$\mathbf{y} - \mathbf{t} = (1, -2, 0)$$, so $$L = \tfrac12 (1 + 4 + 0) = 2.5$$.
- Outputs: the derivative of $$\tfrac12 (y_i - t_i)^2$$ with respect to $$y_i$$ is $$y_i - t_i$$, so $$\boldsymbol\delta = \mathbf{y} - \mathbf{t} = (1, -2, 0)$$.
- Weights: $$\partial L / \partial W = \boldsymbol\delta \mathbf{x}^\top = \begin{bmatrix} 1 & 2 \\ -2 & -4 \\ 0 & 0 \end{bmatrix}$$. The last row is zero, because output 3 already equals its target and its weights need no change.
- Input: $$\partial L / \partial \mathbf{x} = W^\top \boldsymbol\delta$$ $$= (1 \cdot 1 + 0 \cdot (-2) + 3 \cdot 0,\ 2 \cdot 1 + (-1)(-2) + 1 \cdot 0)$$ $$= (1, 4)$$.
- Check one entry: raise $$W_{21}$$ from 0 to 0.001. Since $$x_1 = 1$$, $$y_2$$ rises from $$-2$$ to $$-1.999$$, and $$L = \tfrac12 (1 + 3.996001) = 2.4980005$$. The loss changed by $$-0.0019995$$, so the slope is $$-0.0019995 / 0.001 \approx -2$$. This is the entry in row 2, column 1. ✓

## The Hessian matrix

The gradient says how steep a function is at one point. When you move, the gradient changes too, and the **Hessian** describes how. Take $$f(x, y) = x^2 + 3y^2$$ with gradient $$(2x, 6y)$$. Differentiate each entry of the gradient with respect to $$x$$ and $$y$$ once more:

$$
H = \begin{bmatrix} 2 & 0 \\ 0 & 6 \end{bmatrix} .
$$

The slope in the $$x$$ direction changes by 2 per unit of $$x$$, the slope in the $$y$$ direction by 6 per unit of $$y$$. So $$f$$ curves three times more strongly along $$y$$ than along $$x$$.

In general, for a function $$f$$ of $$n$$ variables with one number as output, the Hessian is the $$n \times n$$ matrix of second partial derivatives. The entry $$H_{ij}$$ is found by differentiating first with respect to $$x_j$$ and then with respect to $$x_i$$. In other words, it is the Jacobian of the gradient. With it, the linear approximation gets one more term, the many-variable version of $$\tfrac12 f''(x)\, h^2$$ from [[Derivatives]]:

$$
H_{ij} = \frac{\partial^2 f}{\partial x_i\, \partial x_j}, \qquad
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h} + \tfrac12\, \mathbf{h}^\top H\, \mathbf{h}.
$$

Check it for the example at $$(1, 1)$$ with the step $$\mathbf{h} = (0.1, 0.2)$$. There $$f = 4$$ and $$\nabla f = (2, 6)$$. The gradient term is $$2 \cdot 0.1 + 6 \cdot 0.2 = 1.4$$. The Hessian term is $$\tfrac12 (2 \cdot 0.1^2 + 6 \cdot 0.2^2) = 0.13$$. The sum $$4 + 1.4 + 0.13 = 5.53$$ is exactly $$f(1.1, 1.2)$$, because $$f$$ contains only squares. For other functions a small error remains.

For smooth functions it does not matter which derivative is taken first, so $$H_{ij} = H_{ji}$$ and $$H$$ is symmetric. A symmetric matrix has perpendicular [[Eigenvalues and Eigenvectors|eigenvectors]], directions in which it only stretches, each by a factor called the eigenvalue. The next three sections use these eigenvalues.

### Minimum, maximum or saddle

At a point where the gradient is zero, the gradient term drops out. What happens nearby is then decided by the Hessian alone: $$f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \tfrac12\, \mathbf{h}^\top H\, \mathbf{h}$$. Describe the step $$\mathbf{h}$$ by how far it goes along each eigenvector of $$H$$, and call these distances $$y_1, \dots, y_n$$. Then $$\mathbf{h}^\top H \mathbf{h} = \sum_i \lambda_i y_i^2$$, where $$\lambda_i$$ are the eigenvalues ([[Eigenvalues and Eigenvectors]]). So each eigenvalue is the **curvature**, the second derivative of $$f$$, along its eigenvector.

- All eigenvalues positive: $$f$$ goes up in every direction, like a bowl, so the point is a minimum, at least compared with the points nearby (a **local minimum**). All negative: $$f$$ goes down in every direction, and the point is a local maximum.
- Some positive, some negative: a **saddle point**. An example is $$f = x^2 - y^2$$ at $$(0, 0)$$, with $$H = \mathrm{diag}(2, -2)$$. It goes up along $$x$$ and down along $$y$$.
- Some eigenvalues zero and the others of one sign: along the eigenvectors with eigenvalue 0 the Hessian term is 0, so this test cannot decide. For example, $$x^4$$ and $$x^3$$ both have second derivative 0 at 0, but only the first has a minimum there.

### Why a large condition number slows gradient descent

**A bowl and a canyon.** Imagine two valleys, one round like a bowl, one long and narrow like a canyon. You walk down both with gradient descent, so each step is a learning rate times the slope. In which valley do you get to the bottom sooner?

The shape of the valley is measured by the **condition number** $$\kappa = \lambda_{\max} / \lambda_{\min}$$ (the Greek letter kappa), the largest eigenvalue of the Hessian divided by the smallest. For a round bowl it is 1. For $$x^2 + 3y^2$$ it is $$6/2 = 3$$. To see its effect, run gradient descent on a function that contains only second-order terms and has its minimum at $$\mathbf{0}$$. All eigenvalues of $$H$$ are positive, and the gradient follows from the second formula above, because $$H$$ is symmetric:

$$
f(\mathbf{x}) = \tfrac12\, \mathbf{x}^\top H \mathbf{x}, \qquad \nabla f(\mathbf{x}) = H\mathbf{x} .
$$

Look along one eigenvector at a time. There $$f$$ is $$\tfrac12 \lambda y^2$$, where $$y$$ is the distance from the minimum and $$\lambda$$ the eigenvalue. Its derivative is $$\lambda y$$, so a step with learning rate $$\eta$$ leads to $$y - \eta\lambda y = (1 - \eta\lambda)\, y$$. Every step multiplies the distance by the same number, $$1 - \eta\lambda$$.

**An example.** Let the curvature be $$\lambda = 1$$ in the flat direction and $$\lambda = 10$$ in the steep one, and start at distance 1 from the minimum in both. The table shows three learning rates. In the last column, $$0.60$$ is $$0.95^{10}$$, and the sign is left out:

| $$\eta$$ | Flat direction: each step multiplies by | Steep direction: each step multiplies by | Distances after 10 steps (flat, steep) |
| --- | --- | --- | --- |
| 0.05 | 0.95 | 0.5 | 0.60, 0.001 |
| 0.18 | 0.82 | −0.8 | 0.14, 0.11 |
| 0.25 | 0.75 | −1.5 | 0.06, 57.7 |

With $$\eta = 0.05$$ the steep direction is finished after a few steps, but in the flat one 60% of the distance is still left. With $$\eta = 0.25$$ the flat direction goes faster, but in the steep one the distance grows at every step. One learning rate has to serve both directions. The larger the difference in curvature, the slower the best compromise.

**The general case.** Now the same with matrices.

Let $$\mathbf{x}_t$$ be the point after $$t$$ steps. One step with learning rate $$\eta$$ subtracts $$\eta$$ times the gradient $$H\mathbf{x}_t$$ ($$I$$ is the identity matrix, which changes nothing):

$$
\mathbf{x}_{t+1} = \mathbf{x}_t - \eta H \mathbf{x}_t = (I - \eta H)\, \mathbf{x}_t .
$$

Describe $$\mathbf{x}_t$$ by its coordinates along the eigenvectors of $$H$$, and call the one along eigenvector $$i$$ $$y_{i,t}$$. Each of them is multiplied by its own number at every step and does not influence the others. After $$t$$ steps the number has been applied $$t$$ times:

$$
y_{i,t+1} = (1 - \eta \lambda_i)\, y_{i,t}, \qquad \text{so} \qquad y_{i,t} = (1 - \eta \lambda_i)^t\, y_{i,0} .
$$

The factor $$1 - \eta\lambda_i$$ tells you what happens in each direction:

- **Limit for the learning rate.** The coordinate $$y_i$$ shrinks only if $$1 - \eta \lambda_i$$ lies between $$-1$$ and 1, which means $$0 < \eta < 2/\lambda_i$$. This must hold for every $$i$$. The largest eigenvalue gives the strictest limit: $$\eta < 2/\lambda_{\max}$$. A learning rate below this limit is called **stable**.
- **Zig-zag.** If $$\eta\lambda_{\max} > 1$$, the factor for the steepest direction is negative. The point then jumps to the other side of the minimum at every step.
- **Slow progress in the flattest direction.** There each step multiplies the distance by $$1 - \eta\lambda_{\min}$$. Even at the limit $$\eta = 2/\lambda_{\max}$$ this is $$1 - 2\lambda_{\min}/\lambda_{\max} = 1 - 2/\kappa$$. For $$\kappa = 1000$$ that is 0.998, so a step removes only 0.2% of the distance.

The best fixed learning rate makes the slowest direction as fast as possible. This happens when the flattest and the steepest direction shrink equally fast, $$1 - \eta\lambda_{\min} = -(1 - \eta\lambda_{\max})$$. Solving for $$\eta$$ gives $$\eta = 2/(\lambda_{\min} + \lambda_{\max})$$, and both factors then have the size $$(\kappa - 1)/(\kappa + 1)$$. Even with this choice, a large $$\kappa$$ is slow:

- For $$\kappa = 10$$ the factor is $$9/11 \approx 0.82$$, and it takes about 23 steps until the distance is 100 times smaller ($$0.82^{23} \approx 0.01$$).
- For $$\kappa = 1000$$ the factor is $$999/1001 \approx 0.998$$, and it takes about 2,300 steps.

A problem with a large $$\kappa$$ is called **ill-conditioned**. Several common techniques are used partly because they can make $$\kappa$$ smaller: standardizing the input features, normalization layers, which rescale the values inside a network, and [[Momentum and Adam|Adam]], which adjusts the step size for each coordinate.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.18,"momentum":0,"steps":30,"start":[-4,2]}'></div>
<figcaption>Try it: f(x, y) = ½(x² + 10y²) is the example from the table: curvature 1 along x, 10 along y, condition number 10. Gradient descent is stable for η below 2/10 = 0.2. The value η = 0.18 is close to the best one, 2/11. Each step multiplies y by −0.8, so it changes sign, and x by 0.82. Lower η below 0.1 and the zig-zag stops, but x shrinks even more slowly. Momentum, which adds part of the previous step to each new step, speeds up the flat direction.</figcaption>
</figure>

### Newton's method, and why deep learning does without it

Gradient descent knows only the slope. **Newton's method** also uses the curvature. It takes the approximation with the Hessian from above and goes directly to the point where the gradient of that approximation is zero. After a step $$\mathbf{h}$$ the gradient is about $$\nabla f + H\mathbf{h}$$. Setting this to zero gives $$\mathbf{h} = -H^{-1} \nabla f$$, where $$H^{-1}$$ is the inverse matrix.

On the example with curvatures 1 and 10, the gradient at $$(1, 1)$$ is $$(1, 10)$$. Newton's method divides each entry by its curvature, so $$\mathbf{h} = (-1, -1)$$ and one step reaches the minimum. This works for any $$\kappa$$, as long as $$f$$ contains only terms up to second order. (If some eigenvalues of $$H$$ are negative, the point it goes to is a saddle point or a maximum, see [[Taylor Series]].)

But the Hessian of a network with $$n$$ parameters has $$n^2$$ entries. For a billion parameters that is $$10^{18}$$, far too many to store. Deep learning therefore uses **first-order methods**, which need only the gradient. Adam ([[Momentum and Adam]]) also divides each coordinate by a number of its own, but it computes this number from past gradients and not from the curvature.

What can be computed is the product of $$H$$ with one vector $$\mathbf{v}$$. The Hessian is the Jacobian of the gradient, so a small step $$\epsilon\mathbf{v}$$, with a small number $$\epsilon$$, changes the gradient like this:

$$
\nabla f(\mathbf{x} + \epsilon \mathbf{v}) \approx \nabla f(\mathbf{x}) + \epsilon H\mathbf{v} .
$$

So the **Hessian–vector product** $$H\mathbf{v}$$ says how fast the gradient changes when you move along $$\mathbf{v}$$. Software that differentiates programs with the chain rule (**automatic differentiation**) can compute it without ever storing $$H$$. The cost is only a few times the cost of one gradient.

This is enough to find $$\lambda_{\max}$$, and with it the limit $$2/\lambda_{\max}$$ for the learning rate, even for a large network. The method is power iteration: multiply a vector by the matrix again and again, and it turns toward the eigenvector whose eigenvalue has the largest absolute value ([[Eigenvalues and Eigenvectors]]).

1. Start from a random vector and repeat $$\mathbf{v} \leftarrow H\mathbf{v} / \lVert H\mathbf{v} \rVert$$. Dividing by the length keeps $$\mathbf{v}$$ at length 1. At the end, the factor by which $$H$$ stretches $$\mathbf{v}$$ is the eigenvalue.
2. If it is positive, it is $$\lambda_{\max}$$, and you are done.
3. If it is negative, say $$-c$$, run the same iteration on $$H + cI$$. This adds $$c$$ to every eigenvalue, because $$(H + cI)\mathbf{v} = \lambda\mathbf{v} + c\mathbf{v}$$ for an eigenvector $$\mathbf{v}$$. Now no eigenvalue is negative, and the iteration finds the largest one, $$\lambda_{\max} + c$$. Subtract $$c$$ from the result.

### Gradient and Hessian of least squares

Least squares means choosing the weights that make the sum of the squared errors as small as possible. For a line through three points everything can be computed by hand: the gradient, the curvature, the best line, and how large the learning rate may be.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it by hand: what is the best line through $$(0, 1)$$, $$(1, 2)$$, $$(2, 4)$$?</summary>

The line is $$\hat y = w_0 + w_1 x$$, where $$\hat y$$ is the prediction, $$w_0$$ the intercept and $$w_1$$ the slope. Each point gives one row $$(1, x_i)$$ of the matrix $$X$$, and $$\mathbf{y} = (1, 2, 4)$$ holds the targets. The loss is the sum of the squared errors, $$L(\mathbf{w}) = \lVert X\mathbf{w} - \mathbf{y} \rVert^2$$. (In [[Partial Derivatives and Gradients]] it was the average, which only adds the factor $$1/3$$.) By the third formula, with $$\mathbf{w}$$ in the place of $$\mathbf{x}$$:

$$
\nabla L = 2X^\top (X\mathbf{w} - \mathbf{y}), \qquad H = 2X^\top X = \begin{bmatrix} 6 & 6 \\ 6 & 10 \end{bmatrix}.
$$

- The entries of $$X^\top X$$ are sums over the three points: the number of points, 3, the sum of the $$x_i$$, $$0 + 1 + 2 = 3$$, and the sum of their squares, $$0 + 1 + 4 = 5$$. In the same way $$X^\top \mathbf{y} = (1 + 2 + 4,\ 0 + 2 + 8) = (7, 10)$$.
- At the minimum the gradient is zero. This gives the **normal equations** $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$: $$\begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix} \mathbf{w} = \begin{bmatrix} 7 \\ 10 \end{bmatrix}$$. Subtracting the first equation from the second leaves $$2w_1 = 3$$, so $$w_1 = 3/2$$. Then $$3w_0 = 7 - 4.5$$, so $$w_0 = 5/6 \approx 0.83$$.
- Check: the errors, prediction minus target, are $$X\mathbf{w} - \mathbf{y} = (-1/6,\ 1/3,\ -1/6)$$. The gradient is zero if both columns of $$X$$ have dot product 0 with them. For the column of ones this is their sum, $$-\tfrac16 + \tfrac13 - \tfrac16 = 0$$, and for the $$x$$ column $$0 \cdot (-\tfrac16) + 1 \cdot \tfrac13 + 2 \cdot (-\tfrac16) = 0$$. ✓
- The Hessian does not depend on $$\mathbf{w}$$, because the loss contains only terms up to second order. The eigenvalues of a $$2 \times 2$$ matrix add up to the sum of its diagonal, here $$16$$, and multiply to its determinant, here $$60 - 36 = 24$$. This gives $$8 \pm \sqrt{40}$$, which is about $$14.3$$ and $$1.7$$. Both are positive, so the loss is a bowl and this is its only minimum. The condition number is $$\kappa \approx 8.5$$.
- Gradient descent on this loss needs $$\eta < 2/14.3 \approx 0.14$$. Even with the best fixed learning rate, the slowest direction only shrinks by the factor $$(\kappa - 1)/(\kappa + 1) \approx 0.79$$ per step. Newton's method needs one step.

</details>

Figure 2 does the same for real data: predicting the alcohol content of wines from 12 features. The loss is now averaged over the $$n$$ examples, so the Hessian is $$2X^\top X / n$$, a 12 × 12 matrix. The circles are measured in an actual gradient-descent run, and the lines are the predictions of the section on the condition number.

<figure class="nb-fig">
<img src="/assets/img/notebook/jacobian-hessian-wine-curvature.png" alt="Three panels. a: the 12 eigenvalues of the least-squares Hessian for the wine data on a log scale, sorted; with raw units they fall from about 200,000 to 0.016, with standardized features from 9.3 to 0.21. b: absolute error of gradient descent along three eigenvectors against the step, on a log scale; measured circles sit exactly on straight lines; the largest- and smallest-eigenvalue directions shrink slowly with factors −0.96 and +0.96, the sixth direction quickly with factor 0.74. c: loss above its minimum against the step on a log scale; gradient descent drops fast at first and then falls along a slow straight line, staying below the dashed worst-case line; an arrow marks that Newton's method reaches the minimum after one step." loading="lazy">
<figcaption>Figure 2. The curvature of a real loss: predicting the alcohol in 178 wines. (a) The 12 eigenvalues of the Hessian. Standardizing the features brings the condition number from 1.2·10⁷ down to 45. (b) Along each eigenvector the distance to the best weights is multiplied by a fixed factor at every step. (c) The loss above its minimum. Gradient descent needs 25 steps to make it 100 times smaller. One Newton step reaches the minimum. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn). Figure drawn for this notebook.</span></figcaption>
</figure>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A linear layer $$\mathbf{y} = W\mathbf{x}$$ has $$W = \begin{bmatrix} 1 & 0 & 2 \\ 1 & 1 & 0 \end{bmatrix}$$, input $$\mathbf{x} = (3, 1, 0)$$, and the derivatives of the loss with respect to the outputs are $$\boldsymbol\delta = \partial L / \partial \mathbf{y} = (2, -1)$$. Compute $$\partial L / \partial W$$ and $$\partial L / \partial \mathbf{x}$$.</summary>

Entry $$(i, j)$$ is $$\delta_i x_j$$, so $$\partial L / \partial W = \boldsymbol\delta\, \mathbf{x}^\top = \begin{bmatrix} 2 \cdot 3 & 2 \cdot 1 & 2 \cdot 0 \\ -1 \cdot 3 & -1 \cdot 1 & -1 \cdot 0 \end{bmatrix} = \begin{bmatrix} 6 & 2 & 0 \\ -3 & -1 & 0 \end{bmatrix}$$, a $$2 \times 3$$ matrix like $$W$$. For the inputs, take the dot product of each column of $$W$$ with $$\boldsymbol\delta$$: $$\partial L / \partial \mathbf{x} = W^\top \boldsymbol\delta = (2 - 1,\ 0 - 1,\ 4 + 0) = (1, -1, 4)$$, three entries like $$\mathbf{x}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">At a point with zero gradient, the Hessian is $$H = \begin{bmatrix} 2 & 4 \\ 4 & 2 \end{bmatrix}$$. Both diagonal entries are positive; is the point a minimum?</summary>

No. Multiplying out shows $$H(1, 1) = (6, 6)$$ and $$H(1, -1) = (-2, 2)$$, so the eigenvalues are 6 along $$(1, 1)$$ and $$-2$$ along $$(1, -1)$$. One is positive and one is negative, so it is a saddle point. An example with this Hessian is $$f = x^2 + 4xy + y^2$$ at $$(0, 0)$$. Along $$(1, -1)$$ it goes down: $$f(t, -t) = t^2 - 4t^2 + t^2 = -2t^2$$. The diagonal entries only describe the curvature along the $$x$$ and $$y$$ axes.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A loss with only terms up to second order has a Hessian with eigenvalues 0.5 and 50. Below which learning rate is gradient descent stable, and how fast does the distance to the minimum shrink with the best fixed one?</summary>

It is stable for $$\eta < 2/\lambda_{\max} = 2/50 = 0.04$$. The condition number is $$\kappa = 50/0.5 = 100$$. With the best fixed learning rate $$\eta = 2/(\lambda_{\min} + \lambda_{\max})$$ each step multiplies the distance in the slowest directions by $$(\kappa - 1)/(\kappa + 1) = 99/101 \approx 0.98$$. It takes about 230 steps to make it 100 times smaller (see [Why a large condition number slows gradient descent](#why-a-large-condition-number-slows-gradient-descent)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On a loss with only terms up to second order, Newton's method needs one step, whatever the condition number. Why are deep networks still trained with first-order methods, which use only the gradient?</summary>

Newton needs the Hessian, which has $$n^2$$ entries for $$n$$ parameters: $$10^{18}$$ for a billion parameters, far too many to store, and the method also has to solve a system of equations with this matrix. The gradient has only $$n$$ entries. Training methods such as Adam keep a few more numbers per parameter to adjust the step size for each one.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A network contains a ReLU layer with 4096 inputs and 4096 outputs. What does backpropagation do with its Jacobian?</summary>

It never builds it. The Jacobian has 1 on the diagonal where the input was positive, and 0 everywhere else. So to multiply the row $$\boldsymbol\delta^\top$$ by $$J$$, it is enough to set the entries of $$\boldsymbol\delta$$ to 0 where the input was negative. The full matrix would have about 16.8 million entries, and at most 4096 of them are not zero.

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5 (Vector Calculus), the sections on gradients of vector-valued functions (Jacobian), gradients of matrices, useful identities, and higher-order derivatives.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3.1 (Beyond the Gradient: Jacobian and Hessian Matrices); chapter 6, section 6.5 (Back-Propagation) for gradients of tensors.
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): "Linear algebra and calculus refresher", the matrix-calculus part (gradient, Hessian, useful identities).
- [Boyd & Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/): chapter 9 (Unconstrained Minimization), on gradient descent, condition number and Newton's method.
- [JAX, The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html): Jacobian–vector, vector–Jacobian and Hessian–vector products in a few lines of code.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** The Hessian of a real least-squares loss: predicting the alcohol content of 178 wines from their 12 other chemical measurements. (a) Eigenvalues of H = (2/n) XᵀX. With the features in their original units the condition number is 1.2·10⁷. The largest eigenvalue comes almost entirely from one feature, the amount of proline (an amino acid), which is measured in mg/L and has values in the hundreds. After standardizing each feature, κ = 45.

(b) Gradient descent with standardized features and the best fixed learning rate η = 2/(λ\_min + λ\_max) = 0.21. Here w\* are the best weights, and the error w − w\* is described by its coordinates along the eigenvectors of H. Each coordinate is multiplied by its own factor 1 − ηλᵢ per step: −0.96 along the steepest direction (the error flips sign every step), +0.96 along the flattest, and +0.74 along a middle direction, which falls below 10⁻⁸ within 60 steps.

(c) The loss therefore needs 25 steps to fall 100-fold and is still 1.6·10⁻⁴ above its minimum after 60 steps. The dashed line is the worst case ((κ − 1)/(κ + 1))²ᵗ after t steps; the exponent is 2t and not t because the loss grows with the square of the distance. One Newton step from w = 0, which gives w = −H⁻¹∇L(0), lands on the minimum up to rounding error.

</div>
