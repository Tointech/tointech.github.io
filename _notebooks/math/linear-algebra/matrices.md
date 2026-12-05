---
title: Matrices
status: leaf
updated: 2026-12-05
order: 3
tags: [linear-algebra]
aliases: [Matrix, Matrix Multiplication]
---
> **Why it matters.** A neural-network layer, a linear regression, a rotation of an image, a batch of embeddings — all are matrices. Most of the compute in deep learning is matrix multiplication, which is why GPUs are built around it. Understanding a matrix as "a machine that transforms vectors" makes all of these feel like one idea.

**Builds on:** [[Vectors]] · [[Dot Product and Norms]]<br>**Leads to:** [[Span, Basis and Rank]] · [[Eigenvalues and Eigenvectors]] · [[Linear Regression]] · [[Neural Networks]] · [[How a GPU Works]]
{: .nb-path}

## Intuition
A matrix is a rectangular table of numbers, but the useful picture is a **function**: feed in a vector, get out a vector. Matrices are exactly the functions that keep grid lines straight, parallel and evenly spaced, and keep the origin fixed — they stretch, rotate, shear and flip space, but never bend it.

The whole transformation is pinned down by where the basis vectors go. In 2-D: wherever $$\mathbf{e}_1 = (1, 0)$$ lands is the **first column**, wherever $$\mathbf{e}_2 = (0, 1)$$ lands is the **second column**. Everything else follows by linearity.

## The idea
A matrix $$A \in \mathbb{R}^{m \times n}$$ has $$m$$ rows and $$n$$ columns and maps $$\mathbf{x} \in \mathbb{R}^n$$ to $$A\mathbf{x} \in \mathbb{R}^m$$. There are two equivalent ways to compute $$A\mathbf{x}$$:

- **Row view:** entry $$i$$ of $$A\mathbf{x}$$ is the dot product of row $$i$$ with $$\mathbf{x}$$: $$(A\mathbf{x})_i = \sum_j A_{ij} x_j$$.
- **Column view:** $$A\mathbf{x} = x_1 \mathbf{a}_1 + x_2 \mathbf{a}_2 + \dots + x_n \mathbf{a}_n$$, a linear combination of the columns $$\mathbf{a}_j$$.

**Matrix multiplication** is composition: $$AB$$ means "apply $$B$$, then $$A$$". For $$A \in \mathbb{R}^{m \times k}$$ and $$B \in \mathbb{R}^{k \times n}$$,

$$
(AB)_{ij} = \sum_{l=1}^{k} A_{il} B_{lj},
$$

the dot product of row $$i$$ of $$A$$ with column $$j$$ of $$B$$. The inner sizes ($$k$$) must match, and the result is $$m \times n$$. It costs about $$m \cdot k \cdot n$$ multiply-adds.

Key facts: $$AB \ne BA$$ in general; $$(AB)^\top = B^\top A^\top$$; the **identity** $$I$$ leaves every vector alone; the **inverse** $$A^{-1}$$ (if it exists) undoes $$A$$. The **determinant** $$\det A$$ is the factor by which $$A$$ scales areas (volumes); $$\det A = 0$$ means space is squashed flat and $$A$$ has no inverse.

<figure class="nb-fig">
<svg viewBox="0 0 540 255" width="540" role="img" aria-label="The matrix A maps the unit square and grid to a parallelogram grid">
<line class="grid" x1="15" y1="243.5" x2="15" y2="36.5"/>
<line class="grid" x1="60" y1="243.5" x2="60" y2="36.5"/>
<line class="grid" x1="105" y1="243.5" x2="105" y2="36.5"/>
<line class="grid" x1="150" y1="243.5" x2="150" y2="36.5"/>
<line class="grid" x1="195" y1="243.5" x2="195" y2="36.5"/>
<line class="grid" x1="240" y1="243.5" x2="240" y2="36.5"/>
<line class="grid" x1="285" y1="243.5" x2="285" y2="36.5"/>
<line class="grid" x1="330" y1="243.5" x2="330" y2="36.5"/>
<line class="grid" x1="375" y1="243.5" x2="375" y2="36.5"/>
<line class="grid" x1="6" y1="230" x2="384" y2="230"/>
<line class="grid" x1="6" y1="185" x2="384" y2="185"/>
<line class="grid" x1="6" y1="140" x2="384" y2="140"/>
<line class="grid" x1="6" y1="95" x2="384" y2="95"/>
<line class="grid" x1="6" y1="50" x2="384" y2="50"/>
<line class="ax" x1="6" y1="230" x2="384" y2="230"/>
<line class="ax" x1="150" y1="243.5" x2="150" y2="36.5"/>
<path class="fm cm" d="M150,230 L195,230 L195,185 L150,185 Z"/>
<path class="fm c1" d="M150,230 L240,185 L195,140 L105,185 Z"/>
<line class="c1 thin" x1="150" y1="230" x2="60" y2="140"/>
<line class="c1 thin" x1="150" y1="230" x2="330" y2="140"/>
<line class="c1 thin" x1="240" y1="185" x2="150" y2="95"/>
<line class="c1 thin" x1="105" y1="185" x2="285" y2="95"/>
<line class="c1 thin" x1="330" y1="140" x2="240" y2="50"/>
<line class="c1 thin" x1="60" y1="140" x2="240" y2="50"/>
<line class="c2 thin" x1="150" y1="230" x2="188" y2="230"/>
<polygon class="f2" points="195,230 188,233.2 188,226.8"/>
<line class="c3 thin" x1="150" y1="230" x2="150" y2="192"/>
<polygon class="f3" points="150,185 153.2,192 146.8,192"/>
<line class="c2 thick" x1="150" y1="230" x2="232" y2="189"/>
<polygon class="f2" points="240,185 233.8,192.6 230.1,185.4"/>
<line class="c3 thick" x1="150" y1="230" x2="111.4" y2="191.4"/>
<polygon class="f3" points="105,185 114.2,188.5 108.5,194.2"/>
<text class="f2" x="246" y="199" font-size="12" text-anchor="start">Ae₁ = (2, 1)</text>
<text class="f3" x="99" y="179" font-size="12" text-anchor="end">Ae₂ = (−1, 1)</text>
<text class="ts" x="191" y="246">e₁</text>
<text class="ts" x="132" y="187">e₂</text>
<circle class="f1" cx="285" cy="95" r="4"/>
<text class="t" x="293" y="99">A(2, 1) = (3, 3)</text>
<text class="t" x="420" y="40">A = [ 2  −1 ]</text>
<text class="t" x="443" y="58">[ 1   1 ]</text>
<text class="ts" x="420" y="90">grey: unit square</text>
<text class="ts" x="420" y="106">blue: its image,</text>
<text class="ts" x="420" y="122">area = det A = 3</text>
<text class="ts" x="420" y="146">grid lines stay</text>
<text class="ts" x="420" y="162">straight, parallel</text>
<text class="ts" x="420" y="178">and evenly spaced</text>
</svg>
<figcaption>Figure 1. The matrix with columns (2, 1) and (−1, 1) sends e₁ to its first column and e₂ to its second. The unit square becomes a parallelogram of area det A = 2·1 − (−1)·1 = 3, and the point (2, 1) lands on (3, 3).</figcaption>
</figure>

## Worked example
Let

$$
A = \begin{bmatrix} 2 & -1 \\ 1 & 1 \end{bmatrix}, \qquad
B = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} \ (\text{rotate by } 90°), \qquad
\mathbf{x} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}.
$$

1. Row view: $$A\mathbf{x} = (2\cdot 2 + (-1)\cdot 1,\ 1\cdot 2 + 1\cdot 1) = (3, 3)$$.
2. Column view: $$A\mathbf{x} = 2\,(2, 1) + 1\,(-1, 1) = (4 - 1,\ 2 + 1) = (3, 3)$$. Same answer, and it is the dot in Figure 1.
3. Determinant: $$\det A = 2 \cdot 1 - (-1) \cdot 1 = 3$$ — the blue parallelogram has area 3.
4. Order matters: $$AB = \begin{bmatrix} -1 & -2 \\ 1 & -1 \end{bmatrix}$$ but $$BA = \begin{bmatrix} -1 & -1 \\ 2 & -1 \end{bmatrix}$$. Check one entry: $$(AB)_{11} = (\text{row 1 of } A)\cdot(\text{column 1 of } B) = 2\cdot 0 + (-1)\cdot 1 = -1$$. "Rotate, then apply $$A$$" is not "apply $$A$$, then rotate".
5. A neural layer: with 3 inputs and 2 outputs, a weight matrix $$W \in \mathbb{R}^{2 \times 3}$$ and bias $$\mathbf{b}$$ compute $$W\mathbf{x} + \mathbf{b}$$. For a batch of 64 inputs stacked as rows of $$X \in \mathbb{R}^{64 \times 3}$$, the whole batch is one product $$X W^\top \in \mathbb{R}^{64 \times 2}$$.

## Where it shows up
- [[Neural Networks]]: every fully connected layer is $$\mathbf{h} = \sigma(W\mathbf{x} + \mathbf{b})$$, a matrix product followed by a nonlinearity.
- [[Linear Regression]] stacks the data into a design matrix $$X$$ and predicts $$\hat{\mathbf{y}} = X\mathbf{w}$$; the closed-form solution solves $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$.
- [[Attention]] is built from three matrix products: $$Q = XW_Q$$, the score matrix $$QK^\top$$, and the weighted sum of values.
- [[Eigenvalues and Eigenvectors]] and [[Singular Value Decomposition|SVD]] reveal the directions a matrix stretches most — the basis of [[PCA]].
- [[How a GPU Works]]: GPUs and their tensor cores are designed to do huge matrix multiplications fast.

## Pitfalls
- **Shapes first.** Before multiplying, write the shapes: $$(m \times k)(k \times n) \to (m \times n)$$. Most bugs are a missing transpose.
- **Element-wise vs. matrix product.** `A * B` in NumPy/PyTorch is element-wise; `A @ B` is matrix multiplication.
- **Don't invert to solve.** To solve $$A\mathbf{x} = \mathbf{b}$$, use a solver (`np.linalg.solve`), not `inv(A) @ b` — it is faster and more accurate.

## Learn more
- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 3 "Linear transformations and matrices", chapter 4 "Matrix multiplication as composition", chapter 6 "The determinant".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 2, sections 2.2 (matrices) and 2.7 (linear mappings).
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, sections 2.2–2.3 (multiplying matrices and vectors; identity and inverse).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chapter 2, "Solving Linear Equations" (elimination and matrix multiplication).
