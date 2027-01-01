---
title: Span, Basis and Rank
updated: 2027-01-01
order: 5
tags: [linear-algebra]
aliases: [Rank, Basis, Linear Independence]
---

> **Why it matters.** A matrix or a dataset can have thousands of columns but only a handful of truly independent directions. Rank counts them. It decides whether a linear system has a unique answer, why regression with collinear features has infinitely many solutions, and why low-rank tricks such as LoRA can fine-tune a large model with a tiny fraction of its parameters.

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
<figcaption>Press Play. Each green dot is a point reached by some number of steps along a = (2, 1) and along b = (−1, 1). Then press “same direction” and play again.</figcaption>
</figure>

What to notice:

- **Two different directions reach the whole plane.** With half steps you see a grid of dots; with all real numbers there are no gaps.
- **Two arrows on one line reach only that line.** The second arrow is a passenger: it adds nothing.
- **What counts is the number of different directions**, not the number of arrows. That number is the **rank**.

The same works in 3-D. Suppose you may move only along two directions, $$\mathbf{a} = (1, 0, 1)$$ and $$\mathbf{b} = (0, 1, 1)$$ in 3-D, as far as you like, forwards or backwards. Every place you can reach has the form

$$
c_1 \mathbf{a} + c_2 \mathbf{b} = (c_1,\ c_2,\ c_1 + c_2), \qquad c_1, c_2 \in \mathbb{R}.
$$

Such a sum is a **linear combination** of $$\mathbf{a}$$ and $$\mathbf{b}$$, and the set of all of them is their **span**. Here the span is a plane through the origin: every reachable point has third coordinate equal to the sum of the first two. The point $$(1, 1, 5)$$ is not on it, so no choice of $$c_1, c_2$$ reaches it.

Now take $$\mathbf{c} = (1, \tfrac12, 1)$$ and $$\mathbf{d} = 2\mathbf{c}$$. Two vectors again, but $$\mathbf{d}$$ adds nothing new: any combination $$c_1 \mathbf{c} + c_2 \mathbf{d} = (c_1 + 2c_2)\, \mathbf{c}$$ is a multiple of $$\mathbf{c}$$. The span is only a line.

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

The span is always a **subspace**: it contains $$\mathbf{0}$$ (take all coefficients zero), and sums and multiples of reachable points are reachable. Lines and planes through the origin are subspaces; a plane that misses the origin is not.

## Linear independence

The difference between the two pictures is whether one vector is redundant. Vectors $$\mathbf{v}_1, \dots, \mathbf{v}_k$$ are **linearly independent** if the only combination that gives zero is the trivial one:

$$
c_1 \mathbf{v}_1 + \dots + c_k \mathbf{v}_k = \mathbf{0} \quad \Rightarrow \quad c_1 = \dots = c_k = 0 .
$$

Otherwise they are **dependent**: some nonzero $$c_i$$ lets you solve for $$\mathbf{v}_i$$ in terms of the others, so $$\mathbf{v}_i$$ is redundant and adds nothing to the span.

**Example.** $$(1, 0)$$, $$(0, 1)$$ and $$(1, 1)$$ are dependent, because

$$
1 \cdot (1, 0) + 1 \cdot (0, 1) - 1 \cdot (1, 1) = (0, 0) .
$$

Any two of them are independent, and any two already span the whole plane. In $$\mathbb{R}^n$$ you can never have more than $$n$$ independent vectors.

Why independence matters: it makes coordinates **unique**. If $$\mathbf{x} = \sum_i c_i \mathbf{v}_i = \sum_i c'_i \mathbf{v}_i$$, subtract to get $$\sum_i (c_i - c'_i) \mathbf{v}_i = \mathbf{0}$$; independence forces $$c_i = c'_i$$. With dependent vectors the same point has infinitely many descriptions, and that is exactly the regression problem below.

## Basis, dimension and coordinates

A **basis** of a subspace is a set of vectors that spans it and is independent. Equivalently, it is a spanning set with no redundant vectors, or an independent set that cannot be enlarged. Every basis of a subspace has the same number of vectors; that number is its **dimension**. The plane in Figure 1 has dimension 2 (basis $$\mathbf{a}, \mathbf{b}$$), the line dimension 1 (basis $$\mathbf{c}$$).

The standard basis $$\mathbf{e}_1 = (1, 0), \mathbf{e}_2 = (0, 1)$$ is only one choice. Take instead $$\mathbf{b}_1 = (1, 1)$$ and $$\mathbf{b}_2 = (1, -1)$$. The point $$\mathbf{x} = (3, 1)$$ has standard coordinates $$(3, 1)$$, but in the new basis we need $$c_1, c_2$$ with $$c_1 \mathbf{b}_1 + c_2 \mathbf{b}_2 = \mathbf{x}$$:

$$
c_1 + c_2 = 3, \quad c_1 - c_2 = 1 \quad \Rightarrow \quad c_1 = 2, \ c_2 = 1 .
$$

Check: $$2(1, 1) + 1(1, -1) = (3, 1)$$. ✓ In matrix form, with the basis vectors as the columns of $$B$$, $$\mathbf{x} = B\mathbf{c}$$, so the new coordinates are $$\mathbf{c} = B^{-1}\mathbf{x}$$. This is a **change of basis**. The point did not move; only its description did.

Two special cases come back all the time.

- **Orthonormal bases.** If the basis vectors are unit length and mutually perpendicular, $$B^{-1} = B^\top$$ and each coordinate is just a [[Dot Product|dot product]], $$c_i = \mathbf{b}_i^\top \mathbf{x}$$. Our $$\mathbf{b}_1, \mathbf{b}_2$$ become orthonormal after dividing by $$\sqrt2$$.
- **Eigenbases.** In a basis of [[Eigenvectors|eigenvectors]] of a matrix $$A$$, applying $$A$$ just scales each coordinate. Choosing the right basis is how [[Eigenvalues and Eigenvectors]], the [[Singular Value Decomposition|SVD]] and [[PCA]] make hard problems simple.

## The rank of a matrix

A matrix $$A$$ of size $$m \times n$$ maps $$\mathbf{x} \in \mathbb{R}^n$$ to $$A\mathbf{x} \in \mathbb{R}^m$$, and $$A\mathbf{x}$$ is a combination of the columns of $$A$$ with coefficients $$x_1, \dots, x_n$$ ([[Matrices]]). So the set of all outputs is the span of the columns, the **column space**. Its dimension is the **rank** of $$A$$:

$$
\operatorname{rank}(A) = \text{number of independent columns} = \dim(\text{column space}) .
$$

A remarkable fact: the number of independent **rows** is the same. So $$\operatorname{rank}(A) \le \min(m, n)$$, and a matrix is **full rank** when equality holds.

### Rank by elimination

Take

$$
A = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \\ 1 & 0 & 1 \end{bmatrix} .
$$

It has three columns, but only two different directions: column 3 is column 1 plus column 2. So its rank is 2. Elimination finds this without any clever looking.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: can you find the rank by elimination?</summary>

Row operations (subtracting multiples of one row from another) do not change which combinations of columns vanish, so they keep the rank. Subtract 2 × row 1 from row 2, and row 1 from row 3:

$$
\begin{bmatrix} 1 & 2 & 3 \\ 0 & 0 & 0 \\ 0 & -2 & -2 \end{bmatrix} .
$$

Two nonzero rows with pivots in columns 1 and 2, so the rank is 2. You can see it directly too: row 2 is twice row 1, and column 3 is column 1 plus column 2. Three columns, two directions. The column space is a plane in $$\mathbb{R}^3$$, and most vectors $$\mathbf{b}$$ are not in it, so $$A\mathbf{x} = \mathbf{b}$$ usually has no solution.

</details>

### Rank-one matrices

The simplest nonzero matrices have rank 1. They are a column times a row, an outer product $$\mathbf{u}\mathbf{v}^\top$$. With $$\mathbf{u} = (1, 2)$$ and $$\mathbf{v} = (3, 4)$$,

$$
\mathbf{u}\mathbf{v}^\top = \begin{bmatrix} 3 & 4 \\ 6 & 8 \end{bmatrix} .
$$

Column 1 is $$3\mathbf{u}$$ and column 2 is $$4\mathbf{u}$$. In general column $$j$$ is $$v_j \mathbf{u}$$, so all columns lie on one line.

Larger ranks are built from these: every rank-$$r$$ matrix is a sum of $$r$$ rank-one matrices. The [[Singular Value Decomposition]] finds the best such sum.

Two rules say what happens to the rank when you multiply or add:

- **A product cannot have more rank than either factor:** $$\operatorname{rank}(AB) \le \min(\operatorname{rank} A, \operatorname{rank} B)$$. To compute $$AB\mathbf{x}$$, the vector passes through $$B$$ first and $$A$$ second. Directions that $$B$$ has crushed are gone before $$A$$ sees them, and everything that comes out lies in the column space of $$A$$.
- **A sum has at most the two ranks added:** $$\operatorname{rank}(A + B) \le \operatorname{rank} A + \operatorname{rank} B$$. Its columns are built from the columns of $$A$$ and the columns of $$B$$ together.

The first rule has a consequence in [[Attention]], where a sequence of $$n$$ tokens gives an $$n \times n$$ table of scores $$QK^\top$$, with $$Q$$ and $$K$$ of size $$n \times d_k$$. Its rank is at most $$d_k$$, however long the sequence. With $$n = 1000$$ and $$d_k = 64$$, the table has a million entries but rank at most 64.

## Null space and rank–nullity

The other side of rank is what gets lost. The **null space** of $$A$$ is the set of inputs sent to zero, $$\{\mathbf{x} : A\mathbf{x} = \mathbf{0}\}$$. For our $$A$$, column 3 = column 1 + column 2 means

$$
A \begin{bmatrix} 1 \\ 1 \\ -1 \end{bmatrix} = \mathbf{0},
$$

and every multiple of $$(1, 1, -1)$$ is in the null space too.

The **rank–nullity theorem** says the two dimensions add up to the number of inputs:

$$
\operatorname{rank}(A) + \dim(\text{null space of } A) = n .
$$

In words: each of the $$n$$ input dimensions either survives as an output direction or is crushed to zero. For our $$A$$: $$2 + 1 = 3$$.

This sorts out every linear system $$A\mathbf{x} = \mathbf{b}$$:

- A solution exists exactly when $$\mathbf{b}$$ is in the column space.
- If $$\mathbf{x}_0$$ is one solution, all solutions are $$\mathbf{x}_0 + \mathbf{z}$$ with $$\mathbf{z}$$ in the null space. So the solution is unique exactly when the null space is just $$\{\mathbf{0}\}$$, i.e. rank $$= n$$.
- A square matrix is invertible exactly when it has full rank, which is when its determinant is nonzero.

<figure class="nb-fig">
<div class="nb-widget" data-widget="matrix-transform" data-config='{"m":[[1,2],[0.5,1]],"x":[2,-1],"show_eigen":true}'></div>
<figcaption>Try it: the matrix with columns (1, 0.5) and (2, 1) has parallel columns, so rank 1. The whole grid collapses onto the line through (1, 0.5), the unit square becomes a flat segment, and det A = 0. The marked point x = (2, −1) spans the null space: it lands on the origin (eigenvalue 0). Nudge any entry slightly and the rank jumps back to 2: in floating point, exact rank deficiency is fragile.</figcaption>
</figure>

## Collinear features in linear regression

[[Linear Regression]] predicts a target as a weighted sum of features, and learns the weights $$\mathbf{w}$$ from data. What happens if one feature is a combination of the others, say $$x_3 = x_1 + x_2$$? This is common: total price = net price + tax, or one-hot columns plus a constant column. Take four examples, one per row:

$$
X = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 2 \\ 2 & 1 & 3 \end{bmatrix} .
$$

Suppose the target is $$y = x_1 + x_2$$. The weights $$\mathbf{w} = (1, 1, 0)$$ fit it perfectly. But $$(0, 0, 1)$$ fits perfectly too, because $$x_3$$ already holds the sum. So does $$(-9, -9, 10)$$: for the last example it gives $$-9 \cdot 2 - 9 \cdot 1 + 10 \cdot 3 = 3$$, the same as $$2 + 1$$.

All these solutions differ by multiples of $$(-1, -1, 1)$$, which is in the null space of $$X$$: adding it changes the weights and leaves every prediction the same. So the predictions are unique and the weights are not. Reading "feature importance" off such weights is meaningless.

The formula for the weights breaks down for the same reason. Least squares leads to the normal equations $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$, with the solution $$\mathbf{w} = (X^\top X)^{-1} X^\top \mathbf{y}$$. This needs $$X^\top X$$ to be invertible. But $$X^\top X$$ always has the same rank as $$X$$, here 2, and it is a $$3 \times 3$$ matrix:

$$
X^\top X = \begin{bmatrix} 6 & 3 & 9 \\ 3 & 3 & 6 \\ 9 & 6 & 15 \end{bmatrix}, \qquad \det(X^\top X) = 0 .
$$

It has no inverse. Three standard ways out:

- **Drop the redundant feature** (e.g. one of the one-hot columns when there is an intercept).
- **Pseudo-inverse.** Among all solutions, pick the one with smallest norm. Here that is $$(\tfrac13, \tfrac13, \tfrac23)$$, which spreads the weight over the correlated columns. The [[Singular Value Decomposition|SVD]] computes it.
- **Ridge regression.** Solve $$(X^\top X + \lambda I)\mathbf{w} = X^\top \mathbf{y}$$ with a small $$\lambda > 0$$ ([[Regularization]]). This matrix is always invertible, because it sends no nonzero vector $$\mathbf{u}$$ to zero: $$\mathbf{u}^\top (X^\top X + \lambda I)\mathbf{u} = \lVert X\mathbf{u} \rVert^2 + \lambda \lVert \mathbf{u} \rVert^2 > 0$$.

Two related situations are worth knowing:

- **More features than examples** ($$d > n$$). Then $$\operatorname{rank}(X) \le n < d$$, so $$X^\top X$$ is never invertible.
- **Nearly collinear features.** If $$x_3$$ is almost, but not exactly, $$x_1 + x_2$$, then $$X^\top X$$ is invertible, but it still sends one direction almost to zero. Moving the weights along that direction hardly changes the fit, so small changes in the data can move them a long way.

In the second case the rank is full, and yet the trouble is the same. So in practice the useful question is how close a matrix is to having lower rank. The singular values in [[Singular Value Decomposition]] answer it.

Figure 2 shows all three situations in real data: a rank-deficient data matrix, an exactly collinear regression, and a nearly collinear one.

<figure class="nb-fig">
<img src="/assets/img/notebook/span-basis-rank-collinearity.png" alt="Three panels. a: the 64 singular values of the digits data matrix on a log scale; 61 blue points decline gently from about 2000 to 1, then three red points sit near 10 to the minus 15 or at zero, far below a dashed rounding-error line. b: mean squared error of a penguin regression against a step t away from the minimum-norm solution; along the null direction the curve is perfectly flat at 0.139, along the flipper weight it is a parabola. c: scatter of 1000 bootstrap estimates of two regression weights; least-squares estimates (blue) form a long thin cloud running from upper left to lower right; ridge estimates (orange) form a shorter cloud pulled toward the upper left." loading="lazy">
<figcaption>Figure 2. Rank in real data. (a) The digit images have 64 pixel columns but rank 61, because three pixels are always blank. (b) An exactly collinear regression: moving along one direction changes the weights but not the loss. (c) Nearly collinear features: the weights swing widely along one direction; ridge regression calms them. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: (a) Optical Recognition of Handwritten Digits (Alpaydin and Kaynak), UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn); (b, c) Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Low rank in deep learning

Big weight matrices are full rank in the exact sense (random noise sees to that), but much of their action is often concentrated in a few directions. Several methods use that.

- **LoRA.** [[Fine-Tuning and LoRA|LoRA]] freezes a weight matrix $$W \in \mathbb{R}^{d \times d}$$ and learns an update of rank $$r$$, $$\Delta W = BA$$ with $$B \in \mathbb{R}^{d \times r}$$ and $$A \in \mathbb{R}^{r \times d}$$. By the product rule above, $$\operatorname{rank}(BA) \le r$$. For $$d = 4096$$ and $$r = 8$$ that is $$2 \cdot 4096 \cdot 8 = 65{,}536$$ trainable numbers instead of $$4096^2 = 16{,}777{,}216$$, about 0.4%.
- **Factorized layers.** Replacing $$W$$ ($$m \times n$$) by a product $$UV$$ with inner size $$r$$ cuts both parameters and multiply-adds from $$mn$$ to $$r(m + n)$$. It is worth it when $$r$$ is well below $$mn/(m + n)$$.
- **Embeddings.** A word–context co-occurrence matrix is approximately low rank; factoring it gives dense [[Embeddings|word vectors]], the classical route to word embeddings.
- **Bottlenecks.** Any layer that maps $$d$$ dimensions down to $$r < d$$ and back up, as in an attention head with $$d_k < d$$ or an [[Autoencoders and VAEs|autoencoder]], computes a function of rank at most $$r$$ if it is linear: the information has to pass through $$r$$ numbers.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Find the rank of $$A = \begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 0 \\ 3 & 6 & 1 \end{bmatrix}$$ and a nonzero vector in its null space.</summary>

Row 3 is row 1 plus row 2, and rows 1 and 2 are not multiples of each other, so the rank is 2. By rank–nullity the null space has dimension $$3 - 2 = 1$$. Column 2 is twice column 1, so $$A(2, -1, 0) = \mathbf{0}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Write $$\mathbf{x} = (4, 5)$$ in the basis $$\mathbf{b}_1 = (1, 2)$$, $$\mathbf{b}_2 = (1, -1)$$.</summary>

Solve $$c_1 + c_2 = 4$$ and $$2c_1 - c_2 = 5$$: adding gives $$3c_1 = 9$$, so $$c_1 = 3$$ and $$c_2 = 1$$. Check: $$3(1, 2) + 1(1, -1) = (4, 5)$$. The point is the same; only its description changed.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Are $$(1, 2, 3)$$, $$(4, 5, 6)$$ and $$(7, 8, 9)$$ a basis of $$\mathbb{R}^3$$?</summary>

No. $$(7, 8, 9) = 2\,(4, 5, 6) - (1, 2, 3)$$, so the three vectors are dependent and span only a plane. Three vectors in $$\mathbb{R}^3$$ form a basis only if they are independent, and "they look different" is not a proof.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A regression has an intercept column plus one-hot columns for all three categories of a feature. Why are its weights not unique, and what is the simplest fix?</summary>

The three one-hot columns always add up to the intercept column, so the data matrix has a null-space direction and $$X^\top X$$ is singular. Adding that direction to the weights leaves every prediction unchanged. Drop one of the one-hot columns, or use ridge regression or the pseudo-inverse (see [Collinear features in linear regression](#collinear-features-in-linear-regression)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">LoRA with rank $$r = 16$$ is applied to a $$1024 \times 1024$$ weight matrix. How many numbers are trained, and what is the largest possible rank of the update?</summary>

$$B$$ is $$1024 \times 16$$ and $$A$$ is $$16 \times 1024$$: $$2 \cdot 1024 \cdot 16 = 32{,}768$$ numbers, against $$1024^2 = 1{,}048{,}576$$ for the full matrix (about 3%). Since $$\operatorname{rank}(BA) \le 16$$, the update can change the layer in at most 16 independent directions.

</details>

## Learn more

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 2 "Linear combinations, span, and basis vectors" and chapter 7 "Inverse matrices, column space and null space".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 2, sections 2.5 (linear independence) and 2.6 (basis and rank).
- [Linear Algebra Done Right (Axler)](https://linear.axler.net/): chapter 2, "Finite-Dimensional Vector Spaces".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Rank and collinearity in real data. (a) The 1797 × 64 matrix of handwritten digit images (one row per image, one column per pixel) has rank 61. Three edge pixels are blank in every image, so their columns are zero and three singular values are 0 up to rounding (≤ 5·10⁻¹⁵, against a largest one of 2193). The other 61 fall gently to 0.86, with no clear gap.

(b) Body mass of 342 penguins regressed on an intercept, one-hot columns for the three species and flipper length: 5 columns, rank 4. The null-space direction z = (1, −1, −1, −1, 0) can be added to the weights for free. Along it the loss stays exactly at its minimum, 0.139 kg², while any other direction, such as changing the flipper weight, raises it. The fit is unique; the weights are not.

(c) Bill length predicted from flipper length and body mass (standardized), which are correlated at 0.87, so XᵀX/n has eigenvalues 1.87 and 0.13. Refitting on 1000 bootstrap resamples, the least-squares weights (blue) swing 4.3 times more along the near-null direction (1, −1)/√2 than along (1, 1)/√2. Ridge regression with λ = 0.1 n (orange) shrinks the swing in both weights from 0.41–0.43 to 0.24–0.26 (standard deviations).

</div>
