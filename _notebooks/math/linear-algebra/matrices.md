---
title: Matrices
updated: 2027-01-01
order: 4
tags: [linear-algebra]
aliases: [Matrix, Matrix Multiplication]
---

> **Why it matters.** Neural-network layers, linear regression, image rotations and batches of embeddings are all written as matrices. Most of the compute in deep learning is matrix multiplication, which is why GPUs are built around it. It helps to think of a matrix as a function that transforms vectors, because that view covers all of these cases.

**Builds on:** [[Vectors]] · [[Dot Product and Norms]]<br>**Leads to:** [[Span, Basis and Rank]] · [[Eigenvalues and Eigenvectors]] · [[Linear Regression]] · [[Neural Networks]] · [[How a GPU Works]]
{: .nb-path}

## A matrix is a function that moves space

A matrix is a rectangular table of numbers, but the useful picture is a **function**: feed in a vector, get out a vector. Matrices are exactly the functions that keep grid lines straight, parallel and evenly spaced, and keep the origin fixed. They can stretch, rotate, shear and flip space, but they never bend it.

To know the whole transformation, you only need to know where the basis vectors go. In 2-D, wherever $$\mathbf{e}_1 = (1, 0)$$ lands is the **first column**, wherever $$\mathbf{e}_2 = (0, 1)$$ lands is the **second column**. Everything else follows by linearity.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/matrices.svg" alt="" width="120" height="84">
<div markdown="1">

**Four numbers, a whole plane.** This matrix has just four numbers: the landing points of the two basic arrows. Pick any other point of the grid. Can you tell where it will land before you press Play?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="matrix-transform" data-config='{"m":[[2,-1],[1,1]],"x":[2,1]}'></div>
<figcaption>Press Play. A = [2 −1; 1 1] sends e₁ to its first column (2, 1) and e₂ to its second column (−1, 1); the unit square becomes a parallelogram of area det A = 3, and the point x = (2, 1) lands on Ax = (3, 3). Try the presets: a rotation keeps areas (det 1), the projection squashes the plane onto a line (det 0), the reflection flips it (det −1).</figcaption>
</figure>

What to notice:

- **Straight lines stay straight** and parallel lines stay parallel. Nothing bends.
- **The four numbers are two landing points.** The first column is where the arrow (1, 0) lands, the second column is where (0, 1) lands.
- **Everything else follows.** The point (2, 1) is 2 steps of the first arrow and 1 of the second, before and after.

## Computing Ax by rows or by columns

A matrix $$A \in \mathbb{R}^{m \times n}$$ has $$m$$ rows and $$n$$ columns and maps $$\mathbf{x} \in \mathbb{R}^n$$ to $$A\mathbf{x} \in \mathbb{R}^m$$. There are two equivalent ways to compute $$A\mathbf{x}$$:

- **Row view:** entry $$i$$ of $$A\mathbf{x}$$ is the dot product of row $$i$$ with $$\mathbf{x}$$: $$(A\mathbf{x})_i = \sum_j A_{ij} x_j$$.
- **Column view:** $$A\mathbf{x} = x_1 \mathbf{a}_1 + x_2 \mathbf{a}_2 + \dots + x_n \mathbf{a}_n$$, a linear combination of the columns $$\mathbf{a}_j$$.

The column view is the one to remember: it says $$A\mathbf{x}$$ is "$$x_1$$ copies of where $$\mathbf{e}_1$$ went, plus $$x_2$$ copies of where $$\mathbf{e}_2$$ went, …". That is exactly why the columns are the images of the basis vectors: $$\mathbf{x} = x_1 \mathbf{e}_1 + \dots + x_n \mathbf{e}_n$$, and a linear map sends a linear combination to the same combination of the images.

The running example of this note is the widget's matrix, together with a 90° rotation $$B$$:

$$
A = \begin{bmatrix} 2 & -1 \\ 1 & 1 \end{bmatrix}, \qquad
B = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} \ (\text{rotate by } 90°), \qquad
\mathbf{x} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}.
$$

- Row view: $$A\mathbf{x} = (2\cdot 2 + (-1)\cdot 1,\ 1\cdot 2 + 1\cdot 1) = (3, 3)$$.
- Column view: $$A\mathbf{x} = 2\,(2, 1) + 1\,(-1, 1) = (4 - 1,\ 2 + 1) = (3, 3)$$. Same answer: the point Ax in the widget.

## Determinant and inverse

The **determinant** $$\det A$$ is the factor by which $$A$$ scales areas (volumes in 3-D and up), with a minus sign if it flips orientation. For a $$2 \times 2$$ matrix $$\begin{bmatrix} a & b \\ c & d \end{bmatrix}$$ the unit square goes to the parallelogram spanned by the columns $$(a, c)$$ and $$(b, d)$$, whose signed area is $$ad - bc$$. For our $$A$$: $$\det A = 2 \cdot 1 - (-1) \cdot 1 = 3$$, which is the area of the shaded parallelogram in the widget.

The **identity** $$I$$ leaves every vector alone. The **inverse** $$A^{-1}$$, if it exists, undoes $$A$$: $$A^{-1}A = I$$.

Some matrices cannot be undone. Take the projection $$P = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$$, which keeps the first coordinate and sets the second to 0. It sends $$(2, 1)$$ to $$(2, 0)$$, and it also sends $$(2, 5)$$ to $$(2, 0)$$. If you are only given the output $$(2, 0)$$, you cannot tell which input it came from, so no matrix can bring you back.

The determinant detects this. $$P$$ flattens the whole plane onto a line, so every area becomes 0 and $$\det P = 0$$. In general, a square matrix has an inverse exactly when its determinant is not 0.

In code, don't compute the inverse to solve $$A\mathbf{x} = \mathbf{b}$$. Use a solver (`np.linalg.solve`), not `inv(A) @ b`, because it is faster and more accurate.

## Matrix multiplication is composition

Why is the product of two matrices defined by that odd "row times column" rule? Because it is the only rule that makes $$(AB)\mathbf{x} = A(B\mathbf{x})$$: one matrix that does "apply $$B$$, then $$A$$" in a single step.

You already know how to find any matrix: watch where the two basic arrows land. Under "first B, then A", the first arrow goes to the first column of B, and A then sends that column somewhere. So each column of $$AB$$ is $$A$$ applied to a column of $$B$$. Written out entry by entry, this is "row times column".

<details class="nb-more" markdown="1">
<summary markdown="span">Deriving the rule step by step</summary>

Derive it. Call the columns of $$B$$ $$\mathbf{b}_1, \dots, \mathbf{b}_n$$. By the column view,

$$
B\mathbf{x} = x_1 \mathbf{b}_1 + \dots + x_n \mathbf{b}_n .
$$

Now apply $$A$$. Because $$A$$ is linear, it can be applied to each term separately:

$$
A(B\mathbf{x}) = x_1 (A\mathbf{b}_1) + \dots + x_n (A\mathbf{b}_n) .
$$

This is again "a combination of columns, with weights $$x_j$$", so the composed map is a matrix whose column $$j$$ is $$A\mathbf{b}_j$$:

$$
AB = \big[\, A\mathbf{b}_1 \ \ A\mathbf{b}_2 \ \cdots \ A\mathbf{b}_n \,\big].
$$

Entry $$i$$ of $$A\mathbf{b}_j$$ is row $$i$$ of $$A$$ dotted with $$\mathbf{b}_j$$ (the row view), which gives the familiar formula

$$
(AB)_{ij} = \sum_{l=1}^{k} A_{il} B_{lj}.
$$

</details>

So the rule follows from composing two linear maps.

### Why the shapes must match

For $$A \in \mathbb{R}^{m \times k}$$ and $$B \in \mathbb{R}^{k \times n}$$: $$B$$ takes vectors in $$\mathbb{R}^n$$ to $$\mathbb{R}^k$$, and $$A$$ takes vectors in $$\mathbb{R}^k$$ to $$\mathbb{R}^m$$. The output of $$B$$ must be a valid input of $$A$$, so the **inner sizes** ($$k$$) must agree, and the composed map goes from $$\mathbb{R}^n$$ to $$\mathbb{R}^m$$, so the result is $$m \times n$$:

$$
(m \times k)\,(k \times n) \to (m \times n).
$$

In the sum $$\sum_l A_{il} B_{lj}$$, the index $$l$$ runs over the $$k$$ intermediate coordinates: a mismatch would mean pairing numbers that do not correspond. In code, write the shapes down before multiplying; most bugs are a missing transpose. And note that `A * B` in NumPy/PyTorch is element-wise, while `A @ B` is matrix multiplication.

**Cost.** The result has $$m \cdot n$$ entries, each a dot product of length $$k$$, so a product costs $$m k n$$ multiply-adds, usually counted as $$2mkn$$ FLOPs. Two $$4096 \times 4096$$ matrices take $$2 \cdot 4096^3 \approx 1.4 \times 10^{11}$$ FLOPs. This count is the unit of almost every cost estimate in [[FLOPs and Memory of a Transformer]].

### The outer-product view

There is a third way to read a product. It starts from a column times a row, called an **outer product**. For example,

$$
\begin{bmatrix} 2 \\ 1 \end{bmatrix} \begin{bmatrix} 3 & 4 \end{bmatrix} = \begin{bmatrix} 6 & 8 \\ 3 & 4 \end{bmatrix}.
$$

The result is a full matrix, but it holds little information: both rows are multiples of $$(3, 4)$$, and both columns are multiples of $$(2, 1)$$. Such a matrix has only one independent direction. We say it has **rank 1** ([[Span, Basis and Rank]] explains rank in full).

Every matrix product is a sum of such pieces. In the usual formula you fix an entry $$(i, j)$$ and sum over the inner index $$l$$. Here you fix $$l$$ first, and take the whole matrix that it contributes:

$$
AB = \sum_{l=1}^{k} (\text{column } l \text{ of } A)\,(\text{row } l \text{ of } B).
$$

Each term is an $$m \times n$$ matrix of rank 1. So a product with inner size $$k$$ is a sum of $$k$$ rank-1 pieces, and its rank is at most $$k$$.

ML uses this view in two places you will meet later:

- [[Fine-Tuning and LoRA|LoRA]] writes a large $$d \times d$$ update as $$(d \times r)(r \times d)$$ with a small $$r$$. The update is then a sum of only $$r$$ pieces, so there are far fewer numbers to train.
- The gradient of a weight matrix over a batch is a sum of one outer product per example ([[Jacobian, Hessian and Matrix Calculus]]).

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: do the rank-1 pieces of the running example add up to $$AB$$?</summary>

Check on the running example: column 1 of $$A$$, $$(2, 1)$$, times row 1 of $$B$$, $$(0, -1)$$, gives $$\begin{bmatrix} 0 & -2 \\ 0 & -1 \end{bmatrix}$$; column 2 of $$A$$, $$(-1, 1)$$, times row 2 of $$B$$, $$(1, 0)$$, gives $$\begin{bmatrix} -1 & 0 \\ 1 & 0 \end{bmatrix}$$. Their sum is $$\begin{bmatrix} -1 & -2 \\ 1 & -1 \end{bmatrix}$$, which is $$AB$$ computed entry by entry in the next section.

</details>

### Order matters, and the transpose reverses it

**Turn first or stretch first.** Turn a photo by 90° and then stretch it. Or stretch it first and then turn it. Do you get the same picture?

$$AB \ne BA$$ in general, because "rotate, then stretch" is a different map from "stretch, then rotate". With the running example, $$AB = \begin{bmatrix} -1 & -2 \\ 1 & -1 \end{bmatrix}$$ but $$BA = \begin{bmatrix} -1 & -1 \\ 2 & -1 \end{bmatrix}$$. Check one entry: $$(AB)_{11} = (\text{row 1 of } A)\cdot(\text{column 1 of } B) = 2\cdot 0 + (-1)\cdot 1 = -1$$. "Rotate, then apply $$A$$" is not "apply $$A$$, then rotate".

Figure 1 applies these maps to a photograph. Place the photo in the unit square and send every point $$\mathbf{x}$$ of it to $$M\mathbf{x}$$. Each output pixel is computed by solving $$M\mathbf{x} = \mathbf{p}$$ for the point $$\mathbf{x}$$ it came from.

<figure class="nb-fig">
<img src="/assets/img/notebook/matrices-photo-transforms.png" alt="Four panels on the same scale. a: a photograph of a pagoda filling the unit square, with an orange arrow along e₁ at the bottom and a blue arrow along e₂ on the left. b: the photo after A = [2 −1; 1 1], sheared into a parallelogram with corners at 0, (2, 1), (1, 2) and (−1, 1); the orange arrow now ends at (2, 1), the blue one at (−1, 1). c: the photo after AB, a parallelogram lying to the left of the origin with the pagoda upside down and tilted. d: the photo after BA, a different parallelogram standing up to the left of the origin, the pagoda on its side. Panels b to d note that the area is multiplied by 3; the dashed unit square marks where the photo started." loading="lazy">
<figcaption>Figure 1. The matrices of the running example applied to a photo. (a) The original. (b) After A: straight lines stay straight, the area is 3 times larger. (c) First rotate, then A. (d) First A, then rotate. The two results differ, so the order matters. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Photo: Daniel Buechele, CC BY 2.0 (scikit-learn sample image china.jpg). Figure drawn for this notebook.</span></figcaption>
</figure>

Composition also explains the product rule $$\det(AB) = \det A \cdot \det B$$: scaling areas by $$\det B$$ and then by $$\det A$$ scales them by the product. Both $$AB$$ and $$BA$$ above have determinant $$3 \cdot 1 = 3$$: the order changes the map, not the area factor.

The transpose reverses the order: $$(AB)^\top = B^\top A^\top$$. Entry $$(i, j)$$ of the left side is $$(AB)_{ji} = \sum_l A_{jl} B_{li} = \sum_l (B^\top)_{il} (A^\top)_{lj}$$, which is entry $$(i, j)$$ of the right side. The shapes agree too: $$(n \times k)(k \times m)$$.

## Layers, batches and the rest of ML

A neural layer with 3 inputs and 2 outputs has a weight matrix $$W \in \mathbb{R}^{2 \times 3}$$ and a bias $$\mathbf{b}$$. For one input $$\mathbf{x}$$, written as a column, it computes $$W\mathbf{x} + \mathbf{b}$$.

In practice many inputs are processed together. A batch of 64 inputs is stored with one input per **row**, as $$X \in \mathbb{R}^{64 \times 3}$$. Because the inputs are now rows, the formula is transposed: $$(W\mathbf{x})^\top = \mathbf{x}^\top W^\top$$. Doing this for all 64 rows at once gives one product, $$X W^\top$$, and then $$\mathbf{b}$$ is added to every row. The shapes agree: $$(64 \times 3)(3 \times 2) \to (64 \times 2)$$, one row of 2 outputs per input.

The same few products appear all over ML:

- [[Neural Networks]]: every fully connected layer is $$\mathbf{h} = \sigma(W\mathbf{x} + \mathbf{b})$$, a matrix product followed by a nonlinearity.
- [[Linear Regression]] stacks the data into a design matrix $$X$$ and predicts $$\hat{\mathbf{y}} = X\mathbf{w}$$; the closed-form solution solves $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$.
- [[Attention]] is built from three kinds of matrix product: projections such as $$Q = XW_Q$$, the score matrix $$QK^\top$$, and the weighted sum of values.
- [[Eigenvalues and Eigenvectors]] and [[Singular Value Decomposition|SVD]] reveal the directions a matrix stretches most — the basis of [[PCA]].
- [[How a GPU Works]]: GPUs and their tensor cores are designed to do huge matrix multiplications fast.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Compute $$A\mathbf{x}$$ for $$A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$$ and $$\mathbf{x} = (1, -1)$$, once with the row view and once with the column view.</summary>

Rows: $$(1 \cdot 1 + 2 \cdot (-1),\ 3 \cdot 1 + 4 \cdot (-1)) = (-1, -1)$$. Columns: $$1 \cdot (1, 3) - 1 \cdot (2, 4) = (-1, -1)$$. The two views always agree; the column view shows $$A\mathbf{x}$$ as a combination of where the basis vectors went.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Write the matrix that sends $$\mathbf{e}_1$$ to $$(0, 2)$$ and $$\mathbf{e}_2$$ to $$(1, 0)$$. What does its determinant say about the map?</summary>

The images are the columns: $$M = \begin{bmatrix} 0 & 1 \\ 2 & 0 \end{bmatrix}$$. $$\det M = 0 \cdot 0 - 1 \cdot 2 = -2$$: the map doubles areas and flips orientation.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You want to rotate points with $$R$$ first and then stretch them with $$S$$. Which single matrix does that, $$SR$$ or $$RS$$?</summary>

$$SR$$, because $$(SR)\mathbf{x} = S(R\mathbf{x})$$: the matrix next to the vector acts first. $$RS$$ would stretch first and then rotate, which is a different map in general (see [Order matters, and the transpose reverses it](#order-matters-and-the-transpose-reverses-it)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does $$A = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$$ have no inverse? Find two different inputs that it sends to the same output.</summary>

$$\det A = 4 - 4 = 0$$: the second column is twice the first, so the whole plane is squashed onto the line through $$(1, 2)$$. For example $$A(2, -1) = (0, 0) = A(0, 0)$$. Once two inputs share an output, no matrix can tell which one to return.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A batch $$X$$ of 32 embeddings of size 768 (stored as rows) goes through a linear layer with $$W \in \mathbb{R}^{256 \times 768}$$. Which product gives the outputs, what shape is the result, and about how many FLOPs does it take?</summary>

$$XW^\top$$: $$(32 \times 768)(768 \times 256) \to 32 \times 256$$, one output row per example. It costs $$2 \cdot 32 \cdot 768 \cdot 256 \approx 1.26 \times 10^7$$ FLOPs. Writing `X @ W` fails on the shapes, and so does `X * W`: it is the element-wise product, which cannot pair 32 rows with 256.

</details>

## Learn more

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 3 "Linear transformations and matrices", chapter 4 "Matrix multiplication as composition", chapter 6 "The determinant".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 2, sections 2.2 (matrices) and 2.7 (linear mappings).
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, sections 2.2–2.3 (multiplying matrices and vectors; identity and inverse).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chapter 2, "Solving Linear Equations" (elimination); matrix multiplication is in section 1.4 of the 6th edition and section 2.4 of the 5th.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** The running example's matrices applied to a photograph. (a) The photo fills the unit square; the arrows are e₁ (orange) and e₂ (blue).

(b) A sends e₁ to its first column (2, 1) and e₂ to its second column (−1, 1), and the rest of the picture follows: straight lines stay straight, parallel lines stay parallel, and the area grows by det A = 3.

(c, d) Composition in both orders. AB = \[−1 −2; 1 −1\] first rotates the photo by 90° and then applies A; BA = \[−1 −1; 2 −1\] applies A and then rotates. The two pictures differ, so AB ≠ BA, but both have area 3, because det(AB) = det(BA) = det A · det B = 3.

</div>
