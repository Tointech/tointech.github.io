---
title: Matrices
updated: 2027-01-02
order: 4
tags: [linear-algebra]
aliases: [Matrix, Matrix Multiplication]
---

> **Why it matters.** A layer of a neural network, a prediction with linear regression and a rotation of an image are all computed with matrices. Most of the computing in deep learning is matrix multiplication, which is why the processors used for it, GPUs, are built to do it fast. It helps to think of a matrix as a function that takes a vector and returns a vector, because that view covers all of these cases.

**Builds on:** [[Vectors]] · [[Dot Product and Norms]]<br>**Leads to:** [[Span, Basis and Rank]] · [[Eigenvalues and Eigenvectors]] · [[Linear Regression]] · [[Neural Networks]] · [[How a GPU Works]]
{: .nb-path}

## A matrix is a function that moves space

A matrix is a rectangular table of numbers. The useful way to see it is as a **function**: feed in a vector, get out a vector. If you apply it to every point of the plane, the whole plane moves. A matrix can stretch, rotate or flip the plane, or slant it so that squares become parallelograms (a **shear**). It never bends it: grid lines stay straight, parallel and evenly spaced, and the origin stays where it is.

To know where every point goes, you only need to know where two arrows go: $$\mathbf{e}_1 = (1, 0)$$, one step to the right, and $$\mathbf{e}_2 = (0, 1)$$, one step up. They are called the **basis vectors** of the plane, because every point can be reached with them: $$(2, 1)$$ is 2 steps of $$\mathbf{e}_1$$ plus 1 step of $$\mathbf{e}_2$$. The place where $$\mathbf{e}_1$$ lands is the **first column** of the matrix, and the place where $$\mathbf{e}_2$$ lands is the **second column**. The point $$(2, 1)$$ then lands at 2 times the first column plus 1 time the second.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/matrices.svg" alt="" width="120" height="84">
<div markdown="1">

**Four numbers, a whole plane.** This matrix has just four numbers: the landing points of the two basic arrows. Pick any other point of the grid. Can you tell where it will land before you press Play?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="matrix-transform" data-config='{"m":[[2,-1],[1,1]],"x":[2,1]}'></div>
<figcaption>Press Play. The matrix is A = [2 −1; 1 1], where the semicolon separates the rows: the first row is 2, −1 and the second is 1, 1. Its first column (2, 1) is where e₁ lands, and its second column (−1, 1) is where e₂ lands. The point x = (2, 1) lands on Ax = 2 · (2, 1) + 1 · (−1, 1) = (3, 3). The shaded square with side 1 becomes a parallelogram with area 3. This area factor is called the determinant, det A, and is explained below. Try the other matrices on the buttons: a rotation keeps areas (det 1), the projection squashes the plane onto a line (det 0), the reflection flips it (det −1).</figcaption>
</figure>

What to notice:

- **Straight lines stay straight** and parallel lines stay parallel. Nothing bends.
- **The four numbers are two landing points.** The first column is where the arrow (1, 0) lands, the second column is where (0, 1) lands.
- **Everything else follows.** The point (2, 1) is 2 steps of the first arrow and 1 of the second, before and after the move.

## Computing Ax by rows or by columns

Take the matrix of the figure and the point $$\mathbf{x}$$, and a second matrix $$B$$ that turns the plane by 90° counterclockwise. We use all three through the whole note:

$$
A = \begin{bmatrix} 2 & -1 \\ 1 & 1 \end{bmatrix}, \qquad
B = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} \ (\text{rotate by } 90°), \qquad
\mathbf{x} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}.
$$

There are two ways to compute $$A\mathbf{x}$$, and they give the same result:

- **Row view:** take the dot product of each row of $$A$$ with $$\mathbf{x}$$. The first row $$(2, -1)$$ gives $$2\cdot 2 + (-1)\cdot 1 = 3$$, the second row $$(1, 1)$$ gives $$1\cdot 2 + 1\cdot 1 = 3$$. So $$A\mathbf{x} = (3, 3)$$.
- **Column view:** multiply each column by the matching entry of $$\mathbf{x}$$ and add: $$A\mathbf{x} = 2\,(2, 1) + 1\,(-1, 1) = (4 - 1,\ 2 + 1) = (3, 3)$$.

In general, a matrix with $$m$$ rows and $$n$$ columns is written $$A \in \mathbb{R}^{m \times n}$$ ("m by n"). It takes a vector with $$n$$ entries and returns one with $$m$$ entries. The number in row $$i$$ and column $$j$$ is written $$A_{ij}$$, and the whole column $$j$$ is written $$\mathbf{a}_j$$. Then:

- **Row view:** entry $$i$$ of the result is $$(A\mathbf{x})_i = \sum_j A_{ij} x_j$$, the dot product of row $$i$$ with $$\mathbf{x}$$.
- **Column view:** $$A\mathbf{x} = x_1 \mathbf{a}_1 + x_2 \mathbf{a}_2 + \dots + x_n \mathbf{a}_n$$, a linear combination of the columns.

The column view shows what the matrix does. The input is $$\mathbf{x} = x_1 \mathbf{e}_1 + \dots + x_n \mathbf{e}_n$$, where $$\mathbf{e}_j$$ has a 1 in place $$j$$ and zeros elsewhere. The output is the same combination of the places where the $$\mathbf{e}_j$$ land. A function that works like this, keeping sums and multiples, is called **linear**. Every matrix is a linear function.

## Determinant and inverse

The **determinant** $$\det A$$ is the factor by which $$A$$ multiplies areas. In 3 dimensions it is the factor for volumes. It gets a minus sign if the matrix flips the plane over, like a mirror. For a $$2 \times 2$$ matrix $$\begin{bmatrix} a & b \\ c & d \end{bmatrix}$$, the square with side 1 becomes the parallelogram whose sides are the columns $$(a, c)$$ and $$(b, d)$$. The area of this parallelogram, with its sign, is $$ad - bc$$. For our $$A$$ this is $$\det A = 2 \cdot 1 - (-1) \cdot 1 = 3$$, the area of the shaded parallelogram in the figure.

The **identity** $$I = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$$ leaves every vector where it is. The **inverse** $$A^{-1}$$, if it exists, undoes $$A$$: applying $$A$$ and then $$A^{-1}$$ brings every vector back. As a formula, $$A^{-1}A = I$$, where writing two matrices next to each other means applying the right one first, then the left one. The next section explains how to compute such a product.

Some matrices cannot be undone. Take the projection $$P = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$$, which keeps the first entry and sets the second to 0. It sends $$(2, 1)$$ to $$(2, 0)$$, and it also sends $$(2, 5)$$ to $$(2, 0)$$. If you are only given the output $$(2, 0)$$, you cannot tell which input it came from, so no matrix can bring you back.

The determinant detects this. $$P$$ flattens the whole plane onto a line, and a line has no area, so $$\det P = 1 \cdot 0 - 0 \cdot 0 = 0$$. In general, a **square** matrix, one with as many rows as columns, has an inverse exactly when its determinant is not 0.

Often you know the output $$\mathbf{b}$$ and want the input: find $$\mathbf{x}$$ with $$A\mathbf{x} = \mathbf{b}$$. On paper the answer is $$\mathbf{x} = A^{-1}\mathbf{b}$$. In code, use a solver such as `np.linalg.solve(A, b)` instead of `inv(A) @ b`. It finds $$\mathbf{x}$$ without computing the inverse, which takes fewer steps and gives smaller rounding errors.

## Matrix multiplication is composition

Suppose you want to turn the plane with $$B$$ and then apply $$A$$. Is there one matrix that does both in a single step? There is. It is called the **product** $$AB$$, and it is defined so that $$(AB)\mathbf{x} = A(B\mathbf{x})$$ for every $$\mathbf{x}$$. The matrix next to the vector acts first.

To find this matrix, watch where the two basis vectors land. First $$B$$ sends $$\mathbf{e}_1$$ to its first column, $$(0, 1)$$. Then $$A$$ sends $$(0, 1)$$ to $$0 \cdot (2, 1) + 1 \cdot (-1, 1) = (-1, 1)$$. That is the first column of $$AB$$. In the same way, $$B$$ sends $$\mathbf{e}_2$$ to $$(-1, 0)$$, and $$A$$ sends this to $$-1 \cdot (2, 1) + 0 \cdot (-1, 1) = (-2, -1)$$, the second column:

$$
AB = \begin{bmatrix} -1 & -2 \\ 1 & -1 \end{bmatrix} .
$$

So each column of $$AB$$ is $$A$$ applied to a column of $$B$$. Every single entry is then a row of $$A$$ times a column of $$B$$. For example, the top left entry is row 1 of $$A$$, $$(2, -1)$$, times column 1 of $$B$$, $$(0, 1)$$: $$2\cdot 0 + (-1)\cdot 1 = -1$$. This is the "row times column" rule from school.

<details class="nb-more" markdown="1">
<summary markdown="span">Deriving the rule step by step</summary>

Here is the same argument for matrices of any size. Call the columns of $$B$$ $$\mathbf{b}_1, \dots, \mathbf{b}_n$$. By the column view,

$$
B\mathbf{x} = x_1 \mathbf{b}_1 + \dots + x_n \mathbf{b}_n .
$$

Now apply $$A$$. It is linear, which means that it keeps sums and multiples, so it can be applied to each term separately:

$$
A(B\mathbf{x}) = x_1 (A\mathbf{b}_1) + \dots + x_n (A\mathbf{b}_n) .
$$

This is again a combination of columns with the weights $$x_j$$. So doing both steps is the same as applying one matrix, whose column $$j$$ is $$A\mathbf{b}_j$$:

$$
AB = \big[\, A\mathbf{b}_1 \ \ A\mathbf{b}_2 \ \cdots \ A\mathbf{b}_n \,\big].
$$

Entry $$i$$ of $$A\mathbf{b}_j$$ is the dot product of row $$i$$ of $$A$$ with $$\mathbf{b}_j$$ (the row view). Let $$k$$ be the number of entries in each row of $$A$$, which is also the number of rows of $$B$$. Then

$$
(AB)_{ij} = \sum_{l=1}^{k} A_{il} B_{lj}.
$$

</details>

So the rule is not an arbitrary choice. It follows from doing one linear function after another.

### Why the shapes must match

Suppose $$B$$ has 2 rows and 3 columns, and $$A$$ has 4 rows and 2 columns. $$B$$ takes vectors with 3 entries and returns vectors with 2 entries. $$A$$ takes vectors with 2 entries and returns 4. So the output of $$B$$ fits into $$A$$, and $$AB$$ takes 3 entries and returns 4: it is a $$4 \times 3$$ matrix. In the other order it does not work, because $$A$$ returns 4 entries and $$B$$ needs 3.

In general, $$A \in \mathbb{R}^{m \times k}$$ and $$B \in \mathbb{R}^{k \times n}$$ can be multiplied as $$AB$$ because the **inner sizes** are both $$k$$. The outer sizes give the shape of the result:

$$
(m \times k)\,(k \times n) \to (m \times n).
$$

In code, write the shapes down before multiplying. If they do not fit, a matrix may be stored with its rows and columns swapped. Note also that in NumPy and PyTorch `A @ B` is the matrix product, while `A * B` multiplies each entry of `A` by the entry of `B` in the same place, which is a different operation.

**Cost.** The result has $$m \cdot n$$ entries. Each is a dot product of length $$k$$, with $$k$$ multiplications and about as many additions. So a product costs about $$2mkn$$ calculations. One addition or multiplication of decimal numbers in a computer is called a **FLOP** (floating-point operation). Two $$4096 \times 4096$$ matrices take $$2 \cdot 4096^3 \approx 1.4 \times 10^{11}$$ FLOPs, about 140 billion. [[FLOPs and Memory of a Transformer]] uses this count to estimate the cost of a language model.

### The outer-product view

There is a third way to read a product. It starts from a column times a row, called an **outer product**. Here a $$2 \times 1$$ matrix is multiplied by a $$1 \times 2$$ matrix, so the result is $$2 \times 2$$, and each entry is one number of the column times one number of the row:

$$
\begin{bmatrix} 2 \\ 1 \end{bmatrix} \begin{bmatrix} 3 & 4 \end{bmatrix} = \begin{bmatrix} 6 & 8 \\ 3 & 4 \end{bmatrix}.
$$

The result has four numbers, but they are not independent of each other: both rows are multiples of $$(3, 4)$$, and both columns are multiples of $$(2, 1)$$. Whatever input you feed in, the output lies on the line through $$(2, 1)$$. Such a matrix is said to have **rank 1** ([[Span, Basis and Rank]] explains rank in full).

Every matrix product is a sum of such pieces. The first piece is the first column of $$A$$ times the first row of $$B$$, the second piece is the second column of $$A$$ times the second row of $$B$$, and so on:

$$
AB = \sum_{l=1}^{k} (\text{column } l \text{ of } A)\,(\text{row } l \text{ of } B).
$$

This is the same sum as in the row-times-column rule, only in a different order. There you take one entry of the result and add up its $$k$$ products. Here you take the $$l$$-th product of all entries at once. With inner size $$k$$ there are $$k$$ pieces of rank 1 (or 0, if a column or row is zero). Their sum has rank at most $$k$$, because every output is a combination of only the $$k$$ columns of $$A$$.

ML uses this view in two places you will meet later:

- [[Fine-Tuning and LoRA|LoRA]] adapts a trained model by adding a change to its large matrices. Instead of a full $$d \times d$$ matrix, the change is written as a product $$(d \times r)(r \times d)$$ with a small $$r$$. For $$d = 4096$$ and $$r = 8$$, the full matrix has $$4096^2 \approx 16.8$$ million numbers, while the two factors together have only $$2 \cdot 4096 \cdot 8 = 65{,}536$$.
- To train a weight matrix, you need to know how the error changes with each of its entries. For a group of training examples, the table of these changes is a sum of one outer product per example ([[Jacobian, Hessian and Matrix Calculus]]).

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: do the rank-1 pieces of the running example add up to $$AB$$?</summary>

Take $$A = \begin{bmatrix} 2 & -1 \\ 1 & 1 \end{bmatrix}$$ and $$B = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$$. Column 1 of $$A$$, $$(2, 1)$$, times row 1 of $$B$$, $$(0, -1)$$, gives $$\begin{bmatrix} 0 & -2 \\ 0 & -1 \end{bmatrix}$$. Column 2 of $$A$$, $$(-1, 1)$$, times row 2 of $$B$$, $$(1, 0)$$, gives $$\begin{bmatrix} -1 & 0 \\ 1 & 0 \end{bmatrix}$$. Their sum is $$\begin{bmatrix} -1 & -2 \\ 1 & -1 \end{bmatrix}$$, which is the $$AB$$ found above.

</details>

### Order matters, and the transpose reverses it

**Turn first or stretch first.** Turn a photo by 90° and then stretch it. Or stretch it first and then turn it. Do you get the same picture?

In general you do not, so $$AB \ne BA$$. With our two matrices, $$AB = \begin{bmatrix} -1 & -2 \\ 1 & -1 \end{bmatrix}$$ means "rotate by 90°, then apply $$A$$". The other order, "apply $$A$$, then rotate", is $$BA = \begin{bmatrix} -1 & -1 \\ 2 & -1 \end{bmatrix}$$. Its first column, for example, is $$B$$ applied to the first column of $$A$$: $$B$$ turns $$(2, 1)$$ by 90° into $$(-1, 2)$$.

Figure 1 shows this on a photograph. The photo is placed in the square with side 1, and each point $$\mathbf{x}$$ of it is moved to $$M\mathbf{x}$$, where $$M$$ is one of the matrices $$A$$, $$AB$$ and $$BA$$.

<figure class="nb-fig">
<img src="/assets/img/notebook/matrices-photo-transforms.png" alt="Four panels on the same scale. a: a photograph of a pagoda filling the unit square, with an orange arrow along e₁ at the bottom and a blue arrow along e₂ on the left. b: the photo after A = [2 −1; 1 1], sheared into a parallelogram with corners at 0, (2, 1), (1, 2) and (−1, 1); the orange arrow now ends at (2, 1), the blue one at (−1, 1). c: the photo after AB, a parallelogram lying to the left of the origin with the pagoda upside down and tilted. d: the photo after BA, a different parallelogram standing up to the left of the origin, the pagoda on its side. Panels b to d note that the area is multiplied by 3; the dashed unit square marks where the photo started." loading="lazy">
<figcaption>Figure 1. The matrices of the running example applied to a photo. (a) The original. (b) After A: straight lines stay straight, the area is 3 times larger. (c) First rotate, then A. (d) First A, then rotate. The two results differ, so the order matters. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Photo: Daniel Buechele, CC BY 2.0 (scikit-learn sample image china.jpg). Figure drawn for this notebook.</span></figcaption>
</figure>

The area factors multiply: $$\det(AB) = \det A \cdot \det B$$. The reason is that $$AB$$ first multiplies areas by $$\det B$$ and then by $$\det A$$. A rotation does not change areas, so $$\det B = 1$$, and both $$AB$$ and $$BA$$ have determinant $$3 \cdot 1 = 3$$. The order changes where points land, but not the area.

The **transpose** $$A^\top$$ of a matrix swaps rows and columns: the first row of $$A$$ becomes the first column of $$A^\top$$, and so on, so $$(A^\top)_{ij} = A_{ji}$$. Transposing a product reverses the order: $$(AB)^\top = B^\top A^\top$$. The shapes show why the order has to change. If $$A$$ is $$m \times k$$ and $$B$$ is $$k \times n$$, then $$A^\top$$ is $$k \times m$$ and $$B^\top$$ is $$n \times k$$, and only $$(n \times k)(k \times m)$$ always fits. The entries agree too: entry $$(i, j)$$ of $$(AB)^\top$$ is $$(AB)_{ji}$$, row $$j$$ of $$A$$ times column $$i$$ of $$B$$. In $$B^\top A^\top$$, entry $$(i, j)$$ is row $$i$$ of $$B^\top$$ times column $$j$$ of $$A^\top$$, which are the same two lists of numbers.

## Layers, batches and the rest of ML

In [[Vectors]], one neuron multiplied its inputs by its weights and added the results: a dot product. A **layer** is a group of neurons that all receive the same inputs. With 3 inputs and 2 neurons, the weights form a matrix $$W \in \mathbb{R}^{2 \times 3}$$, one row per neuron. Each neuron also adds a number of its own, called its **bias**; the vector $$\mathbf{b}$$ holds both. So for one input $$\mathbf{x}$$, written as a column, the layer computes $$W\mathbf{x} + \mathbf{b}$$.

In practice many inputs are processed together, as a **batch**. A batch of 64 inputs is stored with one input per **row**, as $$X \in \mathbb{R}^{64 \times 3}$$. Each input is now a row $$\mathbf{x}^\top$$ instead of a column, so we need the transposed formula: $$(W\mathbf{x})^\top = \mathbf{x}^\top W^\top$$. Doing this for all 64 rows at once gives one product, $$X W^\top$$, and then $$\mathbf{b}$$ is added to every row. The shapes fit: $$(64 \times 3)(3 \times 2) \to (64 \times 2)$$, one row of 2 outputs per input.

Later notes use the same products:

- [[Neural Networks]]: a layer computes $$\mathbf{h} = \sigma(W\mathbf{x} + \mathbf{b})$$, where $$\sigma$$ is a function applied to each entry afterwards, such as setting negative numbers to 0.
- [[Linear Regression]] stores the data in a matrix $$X$$, one example per row, and computes all predictions at once as $$\hat{\mathbf{y}} = X\mathbf{w}$$, where $$\mathbf{w}$$ holds the weights. The best weights are found by solving $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$, where $$\mathbf{y}$$ holds the true values.
- [[Attention]] uses three kinds of matrix products. One turns the words, the rows of $$X$$, into queries, $$Q = XW_Q$$, and keys in the same way. One computes all dot products of queries and keys at once, $$QK^\top$$. The last one adds up information from the words with the resulting weights.
- [[Eigenvalues and Eigenvectors]] and [[Singular Value Decomposition|SVD]] find the directions in which a matrix stretches most. [[PCA]] uses them to describe data with fewer numbers.
- [[How a GPU Works]]: GPUs contain special units, called tensor cores on NVIDIA chips, that do nothing but multiply small matrices.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Compute $$A\mathbf{x}$$ for $$A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$$ and $$\mathbf{x} = (1, -1)$$, once with the row view and once with the column view.</summary>

Rows: $$(1 \cdot 1 + 2 \cdot (-1),\ 3 \cdot 1 + 4 \cdot (-1)) = (-1, -1)$$. Columns: $$1 \cdot (1, 3) - 1 \cdot (2, 4) = (-1, -1)$$. Both views give the same result, as always.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Write the matrix that sends $$\mathbf{e}_1$$ to $$(0, 2)$$ and $$\mathbf{e}_2$$ to $$(1, 0)$$. What does its determinant say about the map?</summary>

The landing points are the columns: $$M = \begin{bmatrix} 0 & 1 \\ 2 & 0 \end{bmatrix}$$. Its determinant is $$\det M = 0 \cdot 0 - 1 \cdot 2 = -2$$. The 2 means that the map doubles areas, and the minus sign that it flips the plane over, like a mirror.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You want to rotate points with $$R$$ first and then stretch them with $$S$$. Which single matrix does that, $$SR$$ or $$RS$$?</summary>

$$SR$$, because $$(SR)\mathbf{x} = S(R\mathbf{x})$$: the matrix next to the vector acts first. $$RS$$ would stretch first and then rotate, which is a different map in general (see [Order matters, and the transpose reverses it](#order-matters-and-the-transpose-reverses-it)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does $$A = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$$ have no inverse? Find two different inputs that it sends to the same output.</summary>

$$\det A = 1 \cdot 4 - 2 \cdot 2 = 0$$. The second column is twice the first, so every output is a multiple of $$(1, 2)$$ and the whole plane is squashed onto one line. For example, $$(2, -1)$$ goes to $$2 \cdot (1, 2) - 1 \cdot (2, 4) = (0, 0)$$, and $$(0, 0)$$ also goes to $$(0, 0)$$. Once two inputs share an output, no matrix can tell which one to return.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A batch $$X$$ of 32 embeddings of size 768 (stored as rows) goes through a layer without bias, with $$W \in \mathbb{R}^{256 \times 768}$$. Which product gives the outputs, what shape is the result, and about how many FLOPs does it take?</summary>

$$XW^\top$$: the shapes are $$(32 \times 768)(768 \times 256) \to 32 \times 256$$, one output row per example. It costs $$2 \cdot 32 \cdot 768 \cdot 256 \approx 1.26 \times 10^7$$ FLOPs, about 12.6 million. Writing `X @ W` fails, because the inner sizes 768 and 256 differ. `X * W` fails too: it multiplies entries in the same place, and 32 rows cannot be paired with 256.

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
