---
title: Span, Basis and Rank
updated: 2027-01-02
order: 5
tags: [linear-algebra]
aliases: [Rank, Basis, Linear Independence]
---

> **Why it matters.** A matrix or a dataset can have thousands of columns, but many of them may repeat what the others already say. The rank counts how many are really different. It tells you whether a set of equations has exactly one solution, and why a regression can have infinitely many equally good answers when one input can be computed from the others. It also explains how a method such as LoRA can adapt a large model by training well under 1% of its numbers.

**Builds on:** [[Vectors]] · [[Matrices]]<br>**Leads to:** [[Eigenvalues and Eigenvectors]] · [[Singular Value Decomposition]] · [[PCA]]
{: .nb-path}

## Which points can you reach?

Take a few arrows and walk along them, as far as you like, forwards or backwards. The places you can reach are called the **span** of the arrows. Some sets of arrows reach everywhere. Others leave you stuck on a line, however many arrows you have.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/span-basis-rank.svg" alt="" width="120" height="84">
<div markdown="1">

**Only two directions.** Start with two arrows in the plane. Can you reach every point? And what if both arrows point along the same line?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="span" data-config='{"a":[2,1],"b":[-1,1]}'></div>
<figcaption>Press Play. Each green dot is a point reached by some number of steps along a = (2, 1) and along b = (−1, 1). For example, 1 step along a and 2 steps along b lead to (2, 1) + 2 · (−1, 1) = (0, 3). Then press “same direction”, which turns b onto the line of a, and play again.</figcaption>
</figure>

What to notice:

- **Two different directions reach the whole plane.** With half steps you see a grid of dots; with all real numbers there are no gaps.
- **Two arrows on one line reach only that line.** The second arrow adds no new point.
- **What counts is the number of independent directions**, not the number of arrows. That number is called the **rank**. It is 2 in the first case and 1 in the second.

The same works in 3 dimensions. Suppose you may move only along two directions, $$\mathbf{a} = (1, 0, 1)$$ and $$\mathbf{b} = (0, 1, 1)$$, as far as you like, forwards or backwards. With $$c_1$$ steps along $$\mathbf{a}$$ and $$c_2$$ steps along $$\mathbf{b}$$ you reach

$$
c_1 \mathbf{a} + c_2 \mathbf{b} = (c_1,\ c_2,\ c_1 + c_2), \qquad c_1, c_2 \in \mathbb{R}.
$$

Such a sum is a **linear combination** of $$\mathbf{a}$$ and $$\mathbf{b}$$ ([[Vectors]]), and the set of all of them is their **span**. In every point you can reach, the third entry is the sum of the first two. These points form a plane through the origin. The point $$(1, 1, 5)$$ is not on it, because $$1 + 1 = 2$$ and not 5, so no choice of $$c_1$$ and $$c_2$$ reaches it.

Now take $$\mathbf{c} = (1, \tfrac12, 1)$$ and $$\mathbf{d} = 2\mathbf{c} = (2, 1, 2)$$. These are two vectors again, but every step along $$\mathbf{d}$$ could also be made with two steps along $$\mathbf{c}$$. Any combination $$c_1 \mathbf{c} + c_2 \mathbf{d} = (c_1 + 2c_2)\, \mathbf{c}$$ is a multiple of $$\mathbf{c}$$, so the span is only a line.

<figure class="nb-fig">
<svg viewBox="0 0 600 300" width="600" role="img" aria-label="Left: two independent vectors in 3-D span a plane. Right: two parallel vectors span only a line.">
<polygon class="f1" fill-opacity="0.15" points="124.1,252.2 253.7,122.6 182.4,44.8 52.8,174.4"/>
<polygon class="c1 thin" points="124.1,252.2 253.7,122.6 182.4,44.8 52.8,174.4"/>
<line class="ax" x1="150.0" y1="160.0" x2="255.6" y2="160.0"/>
<text class="ts" x="259.6" y="164.0">x</text>
<line class="ax" x1="150.0" y1="160.0" x2="91.9" y2="202.2"/>
<text class="ts" x="79.9" y="206.2">y</text>
<line class="ax" x1="150.0" y1="160.0" x2="150.0" y2="64.0"/>
<text class="ts" x="154.0" y="60.0">z</text>
<line class="c2 thick" x1="150.0" y1="160.0" x2="191.6" y2="118.4"/><polygon class="f2" points="198.0,112.0 194.8,121.5 188.5,115.2"/>
<line class="c3 thick" x1="150.0" y1="160.0" x2="129.7" y2="137.8"/><polygon class="f3" points="123.6,131.2 133.0,134.8 126.4,140.9"/>
<text class="t" x="204.0" y="114.0">a = (1, 0, 1)</text>
<text class="t" x="31.6" y="133.2">b = (0, 1, 1)</text>
<circle class="f1" cx="172.6" cy="104.3" r="3.5"/>
<text class="ts" x="178.6" y="100.3">0.8a + 0.6b</text>
<text class="tb tc" x="150" y="290">span{a, b}: a plane (rank 2)</text>
<line class="c1 thick" stroke-opacity="0.35" x1="383.9" y1="233.0" x2="530.0" y2="71.7"/>
<line class="ax" x1="450.0" y1="160.0" x2="555.6" y2="160.0"/>
<text class="ts" x="559.6" y="164.0">x</text>
<line class="ax" x1="450.0" y1="160.0" x2="391.9" y2="202.2"/>
<text class="ts" x="379.9" y="206.2">y</text>
<line class="ax" x1="450.0" y1="160.0" x2="450.0" y2="64.0"/>
<text class="ts" x="454.0" y="60.0">z</text>
<line class="c3 thick" x1="450.0" y1="160.0" x2="499.6" y2="105.2"/><polygon class="f3" points="505.7,98.6 503.0,108.3 496.3,102.2"/>
<line class="c2 thick" x1="450.0" y1="160.0" x2="471.8" y2="135.9"/><polygon class="f2" points="477.8,129.3 475.1,139.0 468.5,132.9"/>
<text class="t" x="485.8" y="141.3">c = (1, ½, 1)</text>
<text class="t" x="513.7" y="102.6">d = 2c</text>
<text class="tb tc" x="450" y="290">span{c, d}: only a line (rank 1)</text>
</svg>
<figcaption>Figure 1. Left: a = (1, 0, 1) and b = (0, 1, 1) point in different directions, so their combinations fill a plane (shaded); the dot is 0.8a + 0.6b. Right: d = 2c points along c, so all combinations stay on one line. Two vectors, but one direction.</figcaption>
</figure>

A span is always a **subspace**. This means that it contains the origin $$\mathbf{0}$$, and that adding two of its points, or multiplying one by a number, never leads out of it. Lines and planes through the origin are subspaces. A plane that misses the origin is not one, because it does not contain $$\mathbf{0}$$.

## Linear independence

In the right picture of Figure 1, one vector could be dropped without losing any point. In the left picture, both are needed. Vectors are **dependent** if one of them is a linear combination of the others, and **linearly independent** if none is.

There is a way to test this without trying each vector in turn. Ask which combinations of the vectors $$\mathbf{v}_1, \dots, \mathbf{v}_k$$ give the zero vector. Taking 0 times each of them always works. The vectors are independent if this is the only way:

$$
c_1 \mathbf{v}_1 + \dots + c_k \mathbf{v}_k = \mathbf{0} \quad \Rightarrow \quad c_1 = \dots = c_k = 0 .
$$

The arrow reads "implies". If there is another way, some number $$c_i$$ is not zero. You can then divide by it and write $$\mathbf{v}_i$$ as a combination of the others, so the vectors are dependent, and $$\mathbf{v}_i$$ adds nothing to the span.

**Example.** $$(1, 0)$$, $$(0, 1)$$ and $$(1, 1)$$ are dependent, because

$$
1 \cdot (1, 0) + 1 \cdot (0, 1) - 1 \cdot (1, 1) = (0, 0) .
$$

Written differently, $$(1, 1) = (1, 0) + (0, 1)$$. Any two of the three vectors are independent, because they do not lie on one line, and any two already span the whole plane. A third vector in the plane is therefore always a combination of them. In the same way, in $$\mathbb{R}^n$$ you can never have more than $$n$$ independent vectors.

Independence makes descriptions **unique**: every point in the span can be written as a combination of the vectors in only one way. To see why, suppose a point had two descriptions, one with the numbers $$c_i$$ and one with the numbers $$c'_i$$, so that $$\mathbf{x} = \sum_i c_i \mathbf{v}_i = \sum_i c'_i \mathbf{v}_i$$. Subtracting one from the other gives $$\sum_i (c_i - c'_i) \mathbf{v}_i = \mathbf{0}$$. For independent vectors, all the numbers in such a sum must be zero, so $$c_i = c'_i$$ for every $$i$$. With dependent vectors, the same point has infinitely many descriptions. This causes the problem with regression [further below](#collinear-features-in-linear-regression).

## Basis, dimension and coordinates

A **basis** of a subspace is a set of vectors that is just large enough: the vectors span the subspace, and they are independent, so none of them can be left out. The plane in Figure 1 has the basis $$\mathbf{a}, \mathbf{b}$$, and the line has the basis $$\mathbf{c}$$. A subspace has many bases, but all of them have the same number of vectors. That number is the **dimension** of the subspace: 2 for the plane, 1 for the line.

The numbers that describe a point in a basis are its **coordinates**. Usually we use the standard basis $$\mathbf{e}_1 = (1, 0)$$, $$\mathbf{e}_2 = (0, 1)$$. In it, the point $$\mathbf{x} = (3, 1)$$ has the coordinates 3 and 1, because $$\mathbf{x} = 3\mathbf{e}_1 + 1\mathbf{e}_2$$. Now take another basis, $$\mathbf{b}_1 = (1, 1)$$ and $$\mathbf{b}_2 = (1, -1)$$. We need the numbers $$c_1, c_2$$ with $$c_1 \mathbf{b}_1 + c_2 \mathbf{b}_2 = (3, 1)$$. Comparing first and second entries gives two equations; adding them gives $$2c_1 = 4$$:

$$
c_1 + c_2 = 3, \quad c_1 - c_2 = 1 \quad \Rightarrow \quad c_1 = 2, \ c_2 = 1 .
$$

Check: $$2(1, 1) + 1(1, -1) = (3, 1)$$. ✓ So the same point has the coordinates $$(2, 1)$$ in the new basis. The point did not move; only its description changed. This is called a **change of basis**.

With a matrix it becomes one formula. Let $$B$$ be the matrix with $$\mathbf{b}_1$$ and $$\mathbf{b}_2$$ as its columns, and $$\mathbf{c} = (c_1, c_2)$$. By the column view of [[Matrices]], $$B\mathbf{c} = c_1 \mathbf{b}_1 + c_2 \mathbf{b}_2 = \mathbf{x}$$, so the new coordinates are $$\mathbf{c} = B^{-1}\mathbf{x}$$.

Two kinds of bases are especially convenient.

- **Orthonormal bases.** Here all basis vectors have length 1 and are perpendicular to each other. Then no equations have to be solved: each coordinate is a [[Dot Product|dot product]], $$c_i = \mathbf{b}_i^\top \mathbf{x}$$. The reason is that in $$\mathbf{b}_1^\top (c_1 \mathbf{b}_1 + c_2 \mathbf{b}_2)$$ the first product is $$c_1 \cdot 1$$ and the second is $$c_2 \cdot 0$$. For the matrix this means $$B^{-1} = B^\top$$. Our $$\mathbf{b}_1$$ and $$\mathbf{b}_2$$ are perpendicular but have length $$\sqrt2$$, so they become orthonormal after dividing by $$\sqrt2$$.
- **Eigenbases.** An [[Eigenvectors|eigenvector]] of a matrix $$A$$ is a vector that $$A$$ only stretches, without turning it off its line. If a basis consists of eigenvectors, applying $$A$$ multiplies each coordinate by a number. The next two notes, [[Eigenvalues and Eigenvectors]] and [[Singular Value Decomposition]], are about finding such bases.

## The rank of a matrix

Take a matrix $$A$$ with $$m$$ rows and $$n$$ columns. By the column view of [[Matrices]], the output $$A\mathbf{x}$$ is the combination of the columns of $$A$$ with the numbers $$x_1, \dots, x_n$$. So the set of all possible outputs is the span of the columns. It is called the **column space**, and its dimension is the **rank** of $$A$$:

$$
\operatorname{rank}(A) = \text{number of independent columns} = \dim(\text{column space}) .
$$

Here $$\dim$$ means dimension. The number of independent **rows** is always the same number, which is not obvious; the elimination below shows why. Since there are only $$m$$ rows and $$n$$ columns, the rank is at most the smaller of the two: $$\operatorname{rank}(A) \le \min(m, n)$$. A matrix that reaches this limit has **full rank**.

### Rank by elimination

Take

$$
A = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \\ 1 & 0 & 1 \end{bmatrix} .
$$

It has three columns, but column 3 is column 1 plus column 2: $$(1, 2, 1) + (2, 4, 0) = (3, 6, 1)$$. Columns 1 and 2 are not multiples of each other, so the rank is 2. In a bigger matrix such a relation is hard to see. **Elimination**, the school method for solving equations, finds the rank step by step.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: can you find the rank by elimination?</summary>

We subtract multiples of one row from another row. This changes the columns, but not the relations between them: if column 3 is column 1 plus column 2 before the step, it still is afterwards. So the rank stays the same. Subtract 2 times row 1 from row 2, and row 1 from row 3:

$$
\begin{bmatrix} 1 & 2 & 3 \\ 0 & 0 & 0 \\ 0 & -2 & -2 \end{bmatrix} .
$$

Two rows are left that are not zero. Row 1 starts in column 1 and the last row starts in column 2, so neither is a multiple of the other, and the matrix has 2 independent rows. Columns 1 and 2 are independent for the same reason, and column 3 is still their sum, so there are also 2 independent columns. Each row that is left brings one independent column with it. This is why the two counts agree for every matrix.

The rank is 2, so the column space is a plane in $$\mathbb{R}^3$$. An equation $$A\mathbf{x} = \mathbf{b}$$ has a solution only if $$\mathbf{b}$$ lies on this plane, and a vector $$\mathbf{b}$$ chosen at random almost never does.

</details>

### Rank-one matrices

The simplest matrices apart from the zero matrix have rank 1. Each is a column times a row, the outer product $$\mathbf{u}\mathbf{v}^\top$$ from [[Matrices]]. With $$\mathbf{u} = (1, 2)$$ and $$\mathbf{v} = (3, 4)$$,

$$
\mathbf{u}\mathbf{v}^\top = \begin{bmatrix} 3 & 4 \\ 6 & 8 \end{bmatrix} .
$$

Column 1 is $$3\mathbf{u}$$ and column 2 is $$4\mathbf{u}$$. In general, column $$j$$ is $$v_j \mathbf{u}$$, so all columns lie on the line through $$\mathbf{u}$$.

Every matrix of rank $$r$$ can be written as a sum of $$r$$ matrices of rank 1. The [[Singular Value Decomposition]] does this so that the first few pieces already come as close to the matrix as possible.

Two rules say what happens to the rank when you multiply or add:

- **A product cannot have more rank than either factor:** $$\operatorname{rank}(AB) \le \min(\operatorname{rank} A, \operatorname{rank} B)$$. To compute $$AB\mathbf{x}$$, the vector passes through $$B$$ first and $$A$$ second. The outputs of $$B$$ fill only $$\operatorname{rank} B$$ dimensions, and $$A$$ cannot make more out of them. And everything that comes out is an output of $$A$$, so it lies in the column space of $$A$$.
- **A sum has at most the two ranks added:** $$\operatorname{rank}(A + B) \le \operatorname{rank} A + \operatorname{rank} B$$. Each column of the sum is a column of $$A$$ plus a column of $$B$$, so it can be built from the independent columns of both together.

The first rule matters in [[Attention]]. There, each of the $$n$$ words or word pieces (tokens) of a text has a query and a key, two vectors with $$d_k$$ entries. They are the rows of two matrices $$Q$$ and $$K$$ of size $$n \times d_k$$, and $$QK^\top$$ is the $$n \times n$$ table of all their dot products. By the rule, the rank of this table is at most $$d_k$$, however long the text. With $$n = 1000$$ and $$d_k = 64$$, the table has a million entries, but its rank is at most 64.

## Null space and rank–nullity

The rank counts the directions that come out. Other directions get lost. The **null space** of $$A$$ is the set of all inputs that $$A$$ sends to zero, written $$\{\mathbf{x} : A\mathbf{x} = \mathbf{0}\}$$ ("all x with Ax = 0"). In the $$3 \times 3$$ matrix $$A$$ above, column 3 is column 1 plus column 2. So column 1 + column 2 − column 3 is zero, which means

$$
A \begin{bmatrix} 1 \\ 1 \\ -1 \end{bmatrix} = \mathbf{0},
$$

and every multiple of $$(1, 1, -1)$$ is in the null space too.

The **rank–nullity theorem** says that the dimensions of the column space and of the null space add up to $$n$$, the number of columns, which is also the number of entries of the input:

$$
\operatorname{rank}(A) + \dim(\text{null space of } A) = n .
$$

Each of the $$n$$ dimensions of the input either survives in the output or is sent to zero. For our $$A$$, the rank is 2 and the null space is a line, so $$2 + 1 = 3$$.

With these two spaces you can tell how many solutions a system of equations $$A\mathbf{x} = \mathbf{b}$$ has:

- There is a solution exactly when $$\mathbf{b}$$ is in the column space, because the column space is the set of all outputs.
- If $$\mathbf{x}_0$$ is one solution and $$\mathbf{z}$$ is in the null space, then $$\mathbf{x}_0 + \mathbf{z}$$ is also a solution, because $$A\mathbf{z} = \mathbf{0}$$ adds nothing. All solutions have this form. So a solution is the only one exactly when the null space contains nothing but $$\mathbf{0}$$, which means that the rank is $$n$$.
- A square matrix has an inverse exactly when it has full rank. This is the same as saying that its determinant is not 0.

<figure class="nb-fig">
<div class="nb-widget" data-widget="matrix-transform" data-config='{"m":[[1,2],[0.5,1]],"x":[2,-1],"show_eigen":true}'></div>
<figcaption>Press Play. The matrix has the columns (1, 0.5) and (2, 1). The second is twice the first, so the rank is 1. The whole grid collapses onto the line through (1, 0.5), the square becomes a segment, and det A = 1 · 1 − 2 · 0.5 = 0. The marked point x = (2, −1) lands on the origin, because 2 · (1, 0.5) − 1 · (2, 1) = (0, 0), so it lies in the null space. Change any entry a little and the rank jumps back to 2. This is why exact rank is a delicate notion on a computer, where numbers are rounded.</figcaption>
</figure>

## Collinear features in linear regression

[[Linear Regression]] predicts a number, called the **target**, by multiplying each input feature by a weight and adding the results. It learns the weights $$\mathbf{w}$$ from examples. What happens if one feature can be computed from the others, say $$x_3 = x_1 + x_2$$? Such features are called **collinear**. They are common. A table of purchases may contain the net price, the tax and the total price. Take four examples, one per row, where the third column is the sum of the first two:

$$
X = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 2 \\ 2 & 1 & 3 \end{bmatrix} .
$$

Suppose the target of each example is $$y = x_1 + x_2$$, so the four targets are 1, 1, 2 and 3. The weights $$\mathbf{w} = (1, 1, 0)$$ predict them perfectly. But $$(0, 0, 1)$$ is perfect too, because $$x_3$$ already holds the sum. So is $$(-9, -9, 10)$$: for the last example, $$(2, 1, 3)$$, it gives $$-9 \cdot 2 - 9 \cdot 1 + 10 \cdot 3 = 3$$.

These solutions differ by multiples of $$(-1, -1, 1)$$: starting from $$(1, 1, 0)$$, adding it once gives $$(0, 0, 1)$$ and adding it 10 times gives $$(-9, -9, 10)$$. This vector is in the null space of $$X$$, so adding it changes the weights and leaves every prediction the same. The predictions are unique, but the weights are not. Then you cannot read from the weights how important a feature is: the same model gives the first feature the weight 1, 0 or −9.

The formula for the weights breaks down for the same reason. The usual method, **least squares**, picks the weights with the smallest sum of squared errors. These weights solve the **normal equations** $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$, where $$\mathbf{y}$$ is the vector of targets ([[Linear Regression]] derives them). If $$X^\top X$$ has an inverse, the solution is $$\mathbf{w} = (X^\top X)^{-1} X^\top \mathbf{y}$$. But $$X^\top X$$ always has the same rank as $$X$$, here 2, and it is a $$3 \times 3$$ matrix:

$$
X^\top X = \begin{bmatrix} 6 & 3 & 9 \\ 3 & 3 & 6 \\ 9 & 6 & 15 \end{bmatrix}, \qquad \det(X^\top X) = 0 .
$$

It has no inverse. There are three standard ways out:

- **Drop the redundant feature.** Without $$x_3$$, the only perfect weights are $$(1, 1)$$.
- **Pseudo-inverse.** Among all the perfect solutions, pick the one with the smallest length. Here that is $$(\tfrac13, \tfrac13, \tfrac23)$$, with length 0.82 against 1.41 for $$(1, 1, 0)$$. The pseudo-inverse is a matrix that computes this solution; the [[Singular Value Decomposition|SVD]] shows how.
- **Ridge regression.** Solve $$(X^\top X + \lambda I)\mathbf{w} = X^\top \mathbf{y}$$ instead, with a small number $$\lambda > 0$$ ([[Regularization]]). This matrix always has an inverse, because it sends no vector $$\mathbf{u}$$ other than $$\mathbf{0}$$ to zero. To see this, take the dot product of the output with $$\mathbf{u}$$: $$\mathbf{u}^\top (X^\top X + \lambda I)\mathbf{u} = \lVert X\mathbf{u} \rVert^2 + \lambda \lVert \mathbf{u} \rVert^2$$. The last part is greater than 0, so the output cannot be zero.

Two related situations cause the same trouble:

- **More features than examples.** With $$n$$ examples and $$d$$ features, $$X$$ has $$n$$ rows and $$d$$ columns. If $$d > n$$, then $$\operatorname{rank}(X) \le n < d$$. The $$d \times d$$ matrix $$X^\top X$$ has the same rank, so it never has an inverse.
- **Nearly collinear features.** If $$x_3$$ is almost, but not exactly, $$x_1 + x_2$$, then $$X^\top X$$ has an inverse, but it still sends one direction almost to zero. Moving the weights along that direction hardly changes the predictions. So a small change in the data can move the best weights a long way.

In the second case the rank is full, and yet the weights cannot be trusted. So in practice it is not enough to know the rank. You want to know how close the matrix is to having a lower rank. The singular values in the note [[Singular Value Decomposition]] measure this.

Figure 2 shows real data with a rank that is not full, a regression with exactly collinear features, and one with nearly collinear features.

<figure class="nb-fig">
<img src="/assets/img/notebook/span-basis-rank-collinearity.png" alt="Three panels. a: the 64 singular values of the digits data matrix on a log scale; 61 blue points decline gently from about 2000 to 1, then three red points sit near 10 to the minus 15 or at zero, far below a dashed rounding-error line. b: mean squared error of a penguin regression against a step t away from the minimum-norm solution; along the null direction the curve is perfectly flat at 0.139, along the flipper weight it is a parabola. c: scatter of 1000 bootstrap estimates of two regression weights; least-squares estimates (blue) form a long thin cloud running from upper left to lower right; ridge estimates (orange) form a shorter cloud pulled toward the upper left." loading="lazy">
<figcaption>Figure 2. Rank in real data. (a) The singular values of a table of digit images, which measure how much the data vary in each of 64 directions. The table has 64 columns, one per pixel, but rank 61: three pixels are blank in every image, and three singular values are zero up to rounding. (b) An exactly collinear regression. Moving the weights along the null-space direction leaves the error unchanged (flat line), moving one weight alone does not (curve). (c) Nearly collinear features. Each dot shows the two weights found on one random resample of the data. The least-squares weights (blue) scatter widely along one direction, the ridge weights (orange) less. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: (a) Optical Recognition of Handwritten Digits (Alpaydin and Kaynak), UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn); (b, c) Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Low rank in deep learning

The large weight matrices of trained networks almost always have full rank in the exact sense, because small random differences between their entries make an exact relation between columns very unlikely. But a matrix of much lower rank can often do nearly the same job. Several methods use this.

- **LoRA.** [[Fine-Tuning and LoRA|LoRA]] adapts a trained model to a new task. It keeps a weight matrix $$W \in \mathbb{R}^{d \times d}$$ fixed and learns only a change to it, $$\Delta W = BA$$, with $$B \in \mathbb{R}^{d \times r}$$ and $$A \in \mathbb{R}^{r \times d}$$. By the product rule above, this change has rank at most $$r$$. For $$d = 4096$$ and $$r = 8$$ that is $$2 \cdot 4096 \cdot 8 = 65{,}536$$ numbers to train instead of $$4096^2 = 16{,}777{,}216$$, about 0.4%.
- **Factorized layers.** An $$m \times n$$ weight matrix $$W$$ can be replaced by a product $$UV$$, where $$U$$ is $$m \times r$$ and $$V$$ is $$r \times n$$. Instead of $$mn$$ numbers you then store $$mr + rn = r(m + n)$$, and multiplying a vector takes fewer steps in the same proportion. This saves something when $$r$$ is smaller than $$mn/(m + n)$$. For $$m = n = 1000$$, that means $$r < 500$$.
- **Embeddings.** Count how often each word appears near each other word in a large collection of texts, and write the counts in a table. This table can be approximated by a product of two matrices of low rank. The rows of the first matrix then serve as [[Embeddings|word vectors]] with far fewer entries than the rows of the table.
- **Bottlenecks.** Some layers reduce $$d$$ numbers to a smaller number $$r$$ and then expand them again. An [[Autoencoders and VAEs|autoencoder]], which learns to compress its input, is an example. If such a layer uses only matrix products, its rank is at most $$r$$, because everything has to pass through $$r$$ numbers.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Find the rank of $$A = \begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 0 \\ 3 & 6 & 1 \end{bmatrix}$$ and a nonzero vector in its null space.</summary>

Row 3 is row 1 plus row 2, and rows 1 and 2 are not multiples of each other, so there are 2 independent rows and the rank is 2. By the rank–nullity theorem, the null space has dimension $$3 - 2 = 1$$. Column 2 is twice column 1, so 2 times column 1 minus column 2 is zero: $$A(2, -1, 0) = \mathbf{0}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Write $$\mathbf{x} = (4, 5)$$ in the basis $$\mathbf{b}_1 = (1, 2)$$, $$\mathbf{b}_2 = (1, -1)$$.</summary>

We need $$c_1(1, 2) + c_2(1, -1) = (4, 5)$$. The first entries give $$c_1 + c_2 = 4$$, the second $$2c_1 - c_2 = 5$$. Adding the equations gives $$3c_1 = 9$$, so $$c_1 = 3$$ and $$c_2 = 1$$. Check: $$3(1, 2) + 1(1, -1) = (4, 5)$$. So the coordinates in this basis are $$(3, 1)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Are $$(1, 2, 3)$$, $$(4, 5, 6)$$ and $$(7, 8, 9)$$ a basis of $$\mathbb{R}^3$$?</summary>

No. $$(7, 8, 9) = 2\,(4, 5, 6) - (1, 2, 3)$$, so the three vectors are dependent and span only a plane. A basis of $$\mathbb{R}^3$$ needs three independent vectors. It is not enough that no two of them lie on one line.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A regression has a column of ones, whose weight is added to every prediction (the intercept). It also has three columns that encode a category such as red, green or blue: each example has a 1 in the column of its category and 0 in the other two (one-hot columns). Why are its weights not unique, and what is the simplest fix?</summary>

Every example belongs to exactly one category, so the three one-hot columns always add up to the column of ones. The features are collinear, and $$X^\top X$$ has no inverse. For example, you can add 1 to the weight of the intercept and subtract 1 from the three category weights, and every prediction stays the same. Drop one of the one-hot columns, or use ridge regression or the pseudo-inverse (see [Collinear features in linear regression](#collinear-features-in-linear-regression)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">LoRA with rank $$r = 16$$ is applied to a $$1024 \times 1024$$ weight matrix. How many numbers are trained, and what is the largest possible rank of the update?</summary>

$$B$$ is $$1024 \times 16$$ and $$A$$ is $$16 \times 1024$$: $$2 \cdot 1024 \cdot 16 = 32{,}768$$ numbers, against $$1024^2 = 1{,}048{,}576$$ for the full matrix (about 3%). The rank of $$BA$$ is at most 16, because a product cannot have more rank than its factors. So whatever the input, the change that the update adds to the output lies in a space of at most 16 dimensions.

</details>

## Learn more

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 2 "Linear combinations, span, and basis vectors" and chapter 7 "Inverse matrices, column space and null space".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 2, sections 2.5 (linear independence) and 2.6 (basis and rank).
- [Linear Algebra Done Right (Axler)](https://linear.axler.net/): chapter 2, "Finite-Dimensional Vector Spaces".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Rank and collinearity in real data. (a) The 1797 × 64 matrix of handwritten digit images (one row per image, one column per pixel) has rank 61. Its singular values, explained in the next notes, say how strongly the table stretches in each of 64 perpendicular directions, and the rank is the number of them that are not zero. Three edge pixels are blank in every image, so their columns are zero and three singular values are 0 up to rounding errors (≤ 5·10⁻¹⁵, against a largest one of 2193). The other 61 fall gradually to 0.86.

(b) Body mass of 342 penguins regressed on an intercept, one-hot columns for the three species and flipper length: 5 columns, rank 4, because the three species columns add up to the intercept column. So z = (1, −1, −1, −1, 0) is in the null space and can be added to the weights without changing any prediction. Along it the loss, the average squared error, stays exactly at its minimum, 0.139 kg², while any other direction, such as changing the flipper weight, raises it. The fit is unique; the weights are not.

(c) Bill length predicted from flipper length and body mass (standardized), which are correlated at 0.87, so both rise and fall together. The matrix XᵀX/n, with n the number of penguins, stretches the direction (1, 1)/√2 by 1.87 and the direction (1, −1)/√2 by only 0.13 (its eigenvalues, explained in the next note). The regression was repeated on 1000 bootstrap resamples, each made by drawing penguins from the data at random with repetition. Across them, the least-squares weights (blue) swing 4.3 times more along (1, −1)/√2, the direction that is almost sent to zero, than along (1, 1)/√2. Ridge regression with λ = 0.1 n (orange) shrinks the swing in both weights from 0.41–0.43 to 0.24–0.26 (standard deviations).

</div>
