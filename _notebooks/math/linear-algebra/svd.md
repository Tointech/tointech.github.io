---
title: Singular Value Decomposition
updated: 2027-01-02
order: 7
tags: [linear-algebra]
aliases: [SVD]
---

> **Why it matters.** Every matrix, even one that is not square, does three things in a row: it turns, it stretches along perpendicular axes, and it turns again. The singular value decomposition (SVD) finds these axes and how much each is stretched. This gives you a reliable way to compute the rank on a computer, and the best way to replace a large matrix by one of low rank, which needs fewer numbers. It also gives you the pseudo-inverse, which solves least-squares problems, and [[PCA]].

**Builds on:** [[Eigenvalues and Eigenvectors]] · [[Span, Basis and Rank]]<br>**Leads to:** [[PCA]] · [[Linear Regression]] · [[Embeddings]]
{: .nb-path}

## Every matrix turns a circle into an ellipse

A matrix moves every point of the plane, and the result can look complicated. The **singular value decomposition** says that it is always the same three steps: turn, stretch, turn again. The easiest way to see this is to watch what happens to a circle.

Take the matrix

$$
A = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}
$$

and apply it to every point of the unit circle, which is the set of all vectors of length 1.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/svd.svg" alt="" width="120" height="84">
<div markdown="1">

**A circle goes in.** What shape comes out? And if you draw two perpendicular arrows inside the circle, can they still be perpendicular afterwards?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="svd" data-config='{"m":[[3,0],[4,5]]}'></div>
<figcaption>Press Play. The orange arrow v₁ = (1, 1)/√2 and the green arrow v₂ = (−1, 1)/√2 start perpendicular. After three steps the circle is an ellipse, and the arrows lie along its long and short axes. Their lengths are now σ₁ = √45 ≈ 6.71 and σ₂ = √5 ≈ 2.24. The section "The 2 × 2 example by hand" shows how to find these arrows and lengths.</figcaption>
</figure>

What to notice:

- **The circle becomes an ellipse.** Turning a circle changes nothing, stretching it along two perpendicular axes makes an ellipse, and turning an ellipse leaves it an ellipse.
- **The two arrows end up perpendicular again**, along the axes of the ellipse. Most perpendicular pairs do not. For example, $$(1, 0)$$ and $$(0, 1)$$ go to $$(3, 4)$$ and $$(0, 5)$$, whose dot product is 20, not 0.
- **Only the middle step changes the shape.** The first and last steps just turn the picture.

Now give the parts names. The two special input directions are the unit vectors $$\mathbf{v}_1$$ and $$\mathbf{v}_2$$. The matrix sends them to two perpendicular directions, given by the unit vectors $$\mathbf{u}_1$$ and $$\mathbf{u}_2$$, and stretches them by the factors $$\sigma_1 \ge \sigma_2$$ (sigma):

$$
A\mathbf{v}_1 = \sigma_1 \mathbf{u}_1, \qquad A\mathbf{v}_2 = \sigma_2 \mathbf{u}_2 .
$$

The SVD says that such directions and factors exist for **every** matrix.

This differs from [[Eigenvalues and Eigenvectors|eigenvectors]]. An eigenvector must stay on its own line, $$A\mathbf{v} = \lambda \mathbf{v}$$. Such directions need not be perpendicular, some matrices have no real ones, and only square matrices can have them. Here the output direction $$\mathbf{u}$$ may differ from the input direction $$\mathbf{v}$$. With this freedom, perpendicular directions can be found for every matrix.

## The decomposition

The three steps of the animation are three matrices. Put the input directions $$\mathbf{v}_i$$ in the columns of a matrix $$V$$ and the output directions $$\mathbf{u}_i$$ in the columns of a matrix $$U$$. Put the factors $$\sigma_i$$ on the diagonal of a matrix $$\Sigma$$ (capital sigma), with zeros everywhere else. (In other notes, $$\Sigma$$ is the covariance matrix. Here it is not.)

1. Column $$i$$ of $$AV$$ is $$A\mathbf{v}_i$$, and column $$i$$ of $$U\Sigma$$ is $$\sigma_i \mathbf{u}_i$$.
2. By the equations above, $$A\mathbf{v}_i = \sigma_i \mathbf{u}_i$$. So all columns agree, and $$AV = U\Sigma$$.
3. The columns of $$V$$ are perpendicular unit vectors, so $$V^{-1} = V^\top$$ ([[Span, Basis and Rank]]). Multiply both sides by $$V^\top$$ on the right:

$$
A = U \Sigma V^\top .
$$

To apply $$A$$ to a vector $$\mathbf{x}$$, compute $$A\mathbf{x} = U\big(\Sigma (V^\top \mathbf{x})\big)$$ from right to left, as in the animation:

1. $$V^\top$$ **rotates** $$\mathbf{x}$$. This rotation puts $$\mathbf{v}_1$$ on the first coordinate axis, $$\mathbf{v}_2$$ on the second, and so on.
2. $$\Sigma$$ **stretches** axis $$i$$ by $$\sigma_i$$. If $$A$$ has fewer rows than columns, it also drops the last entries. If it has more rows, it adds zeros at the end.
3. $$U$$ **rotates** the result, so that the first axis lands on $$\mathbf{u}_1$$, the second on $$\mathbf{u}_2$$, and so on.

(A rotation here may include a reflection, as in a mirror.)

For a matrix $$A$$ with $$m$$ rows and $$n$$ columns, the inputs have $$n$$ entries and the outputs have $$m$$:

- $$V$$ is $$n \times n$$ and orthogonal ($$V^\top V = I$$); its columns $$\mathbf{v}_i$$ are the **right singular vectors**, an orthonormal basis of the input space.
- $$U$$ is $$m \times m$$ and orthogonal; its columns $$\mathbf{u}_i$$ are the **left singular vectors**, an orthonormal basis of the output space.
- $$\Sigma$$ is $$m \times n$$, zero except for the **singular values** $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$ on its diagonal.

Most applications use another form of the same formula. A product of two matrices can be written as a sum of columns times rows ([[Matrices]]). Here this gives one piece $$\sigma_i \mathbf{u}_i \mathbf{v}_i^\top$$ for each singular value. Each piece is a matrix of rank 1, and the piece with the largest stretch comes first:

$$
A = \sum_{i=1}^{r} \sigma_i\, \mathbf{u}_i \mathbf{v}_i^\top ,
$$

where $$r$$ is the number of singular values that are not zero. The matrix of the animation has two pieces (the vectors are computed by hand below):

$$
\begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix} = \begin{bmatrix} 1.5 & 1.5 \\ 4.5 & 4.5 \end{bmatrix} + \begin{bmatrix} 1.5 & -1.5 \\ -0.5 & 0.5 \end{bmatrix} .
$$

The squared entries of $$A$$ add up to $$9 + 0 + 16 + 25 = 50$$. Those of the first piece, with $$\sigma_1^2 = 45$$, add up to 45, and those of the second, with $$\sigma_2^2 = 5$$, add up to 5. So the first piece holds 90% of this sum, and the second is a smaller correction.

The sum uses only the first $$r$$ columns of $$U$$ and $$V$$, because the others would be multiplied by zero. Keeping only these columns gives the **compact SVD**, with $$U_r$$ of size $$m \times r$$, $$\Sigma_r$$ of size $$r \times r$$, and $$V_r$$ of size $$n \times r$$. Libraries can also return the **thin SVD**, for example with `np.linalg.svd(A, full_matrices=False)`. It keeps the first $$\min(m, n)$$ columns, including those whose singular value is zero.

## Where the SVD comes from

Why does such a perpendicular pair always exist, and how do you find it? Look at lengths. The squared length of a vector is its dot product with itself, so the squared length of $$A\mathbf{x}$$ is $$(A\mathbf{x})^\top (A\mathbf{x}) = \mathbf{x}^\top (A^\top A)\, \mathbf{x}$$. The matrix $$A^\top A$$ is **symmetric**, because its transpose is $$A^\top A$$ again. A symmetric matrix always has perpendicular eigenvectors that form a basis ([[Eigenvalues and Eigenvectors]]). These eigenvectors are the $$\mathbf{v}_i$$.

So to find the SVD, compute the eigenvectors of $$A^\top A$$, which are the $$\mathbf{v}_i$$. Each $$\sigma_i$$ is the square root of the eigenvalue that belongs to $$\mathbf{v}_i$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Why it works: building the SVD step by step</summary>

Start again from the squared length of $$A\mathbf{x}$$:

$$
\lVert A\mathbf{x} \rVert^2 = \mathbf{x}^\top A^\top A\, \mathbf{x} .
$$

The matrix $$A^\top A$$ is $$n \times n$$ and symmetric. By the spectral theorem ([[Eigenvalues and Eigenvectors]]) it has an orthonormal basis of eigenvectors $$\mathbf{v}_1, \dots, \mathbf{v}_n$$. Call their eigenvalues $$\lambda_1, \dots, \lambda_n$$, sorted from the largest to the smallest. Now build the SVD from them:

1. Put $$\mathbf{x} = \mathbf{v}_i$$ into the formula. Since $$A^\top A \mathbf{v}_i = \lambda_i \mathbf{v}_i$$ and $$\mathbf{v}_i$$ has length 1, we get $$\lVert A\mathbf{v}_i \rVert^2 = \mathbf{v}_i^\top A^\top A \mathbf{v}_i = \lambda_i$$. A squared length is never negative, so $$\lambda_i \ge 0$$, and we can set $$\sigma_i = \sqrt{\lambda_i} = \lVert A\mathbf{v}_i \rVert$$.
2. For $$\sigma_i > 0$$, set $$\mathbf{u}_i = A\mathbf{v}_i / \sigma_i$$. This is a vector divided by its own length, so it is a unit vector, and $$A\mathbf{v}_i = \sigma_i \mathbf{u}_i$$.
3. The $$\mathbf{u}_i$$ are perpendicular to each other, because $$A^\top A \mathbf{v}_j = \lambda_j \mathbf{v}_j$$ and the $$\mathbf{v}_i$$ are perpendicular:

   $$
   \mathbf{u}_i^\top \mathbf{u}_j = \frac{\mathbf{v}_i^\top A^\top A\, \mathbf{v}_j}{\sigma_i \sigma_j} = \frac{\lambda_j\, \mathbf{v}_i^\top \mathbf{v}_j}{\sigma_i \sigma_j} = 0 \quad \text{for } i \neq j .
   $$

4. The $$\mathbf{u}_i$$ found so far are $$r$$ vectors, one for each nonzero $$\sigma_i$$. If $$r < m$$, add any perpendicular unit vectors until you have an orthonormal basis of $$\mathbb{R}^m$$, the space of vectors with $$m$$ entries. In $$U\Sigma V^\top$$ they are multiplied by zero, so the choice does not matter.

So **the singular values are the square roots of the eigenvalues of $$A^\top A$$**, and the right singular vectors are its eigenvectors. The same argument with $$AA^\top$$ shows that the left singular vectors are the eigenvectors of $$AA^\top$$. If $$A$$ is symmetric and has no negative eigenvalue, its formula $$Q\Lambda Q^\top$$ from [[Eigenvalues and Eigenvectors]] is already an SVD. If a symmetric matrix has a negative eigenvalue $$\lambda_i$$, then $$\sigma_i = \lvert \lambda_i \rvert$$ and $$\mathbf{u}_i = -\mathbf{v}_i$$.

</details>

### The 2 × 2 example by hand

For $$A = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}$$:

1. $$A^\top A = \begin{bmatrix} 3 & 4 \\ 0 & 5 \end{bmatrix} \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix} = \begin{bmatrix} 25 & 20 \\ 20 & 25 \end{bmatrix}$$.
2. For its eigenvalues, try the vectors $$(1, 1)$$ and $$(-1, 1)$$: $$\begin{bmatrix} 25 & 20 \\ 20 & 25 \end{bmatrix}$$ sends $$(1, 1)$$ to $$(45, 45)$$ and $$(-1, 1)$$ to $$(-5, 5)$$. So the eigenvalues are $$45$$ and $$5$$. Divided by their length $$\sqrt2$$, the eigenvectors are $$\mathbf{v}_1 = (1, 1)/\sqrt2$$ and $$\mathbf{v}_2 = (-1, 1)/\sqrt2$$.
3. Singular values: $$\sigma_1 = \sqrt{45} \approx 6.708$$ and $$\sigma_2 = \sqrt5 \approx 2.236$$.
4. $$A\mathbf{v}_1 = (3, 9)/\sqrt2$$. Dividing by $$\sigma_1 = \sqrt{45}$$ gives $$(3, 9)/\sqrt{90}$$. Since $$\sqrt{90} = 3\sqrt{10}$$, this is $$\mathbf{u}_1 = (1, 3)/\sqrt{10}$$.
5. $$A\mathbf{v}_2 = (-3, 1)/\sqrt2$$. Dividing by $$\sigma_2 = \sqrt5$$ gives $$\mathbf{u}_2 = (-3, 1)/\sqrt{10}$$.
6. Two checks. The output directions are perpendicular: $$\mathbf{u}_1^\top \mathbf{u}_2 = (-3 + 3)/10 = 0$$ ✓. And $$\sigma_1 \sigma_2 = \sqrt{225} = 15$$ equals $$\det A = 3 \cdot 5 - 0 \cdot 4 = 15$$ ✓. It must, because the determinant says how much $$A$$ enlarges areas. Rotations do not change areas, so only the two stretches do.

So

$$
A = \underbrace{\frac{1}{\sqrt{10}}\begin{bmatrix} 1 & -3 \\ 3 & 1 \end{bmatrix}}_{U}\ \underbrace{\begin{bmatrix} \sqrt{45} & 0 \\ 0 & \sqrt5 \end{bmatrix}}_{\Sigma}\ \underbrace{\frac{1}{\sqrt2}\begin{bmatrix} 1 & 1 \\ -1 & 1 \end{bmatrix}}_{V^\top} .
$$

The signs are not fixed. If you flip both $$\mathbf{v}_2$$ and $$\mathbf{u}_2$$, the SVD is still correct, so a library may return other signs. With the signs chosen here, $$U$$ and $$V^\top$$ are rotations without a reflection, the ones in the animation.

Programs that compute an SVD usually do not calculate $$A^\top A$$, because that makes rounding errors worse (see **Condition number** below). They work on $$A$$ itself, with iterative methods that lose less accuracy. When $$A$$ has many more rows than columns and full accuracy is not needed, going through $$A^\top A$$ is still a common shortcut. In scikit-learn, [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) does this by default when the data have fewer than 1000 features and more than 10 times as many samples as features.

## What the singular values tell you

**Rank.** Applying the sum of pieces to a vector gives $$A\mathbf{x} = \sum_i \sigma_i (\mathbf{v}_i^\top \mathbf{x})\, \mathbf{u}_i$$. So every output is a combination of the $$\mathbf{u}_i$$ with $$\sigma_i > 0$$. The [[Rank|rank]] is the number of independent directions among the outputs, so it is the number of nonzero singular values. The SVD also gives you bases of two spaces from [[Span, Basis and Rank]]. The vectors $$\mathbf{u}_1, \dots, \mathbf{u}_r$$ are a basis of the column space, which contains all outputs. The vectors $$\mathbf{v}_{r+1}, \dots, \mathbf{v}_n$$ are a basis of the null space, which contains the inputs sent to zero.

**Numerical rank.** Computers round numbers, so a singular value that should be zero usually comes out as a tiny number instead. A matrix with the singular values $$(10, 3, 10^{-9})$$ has rank 3 on paper. But the third is ten billion times smaller than the first, and may be only a rounding error, so in practice you treat the rank as 2. The reliable way to measure rank on a computer is therefore to count the singular values above a small threshold. The full list of singular values is called the **spectrum**. The faster it falls, the fewer pieces you need to describe the matrix well.

**Largest stretch.** The largest singular value, $$\sigma_1 = \max_{\lVert \mathbf{x} \rVert = 1} \lVert A\mathbf{x} \rVert$$, is the greatest length that $$A$$ gives to any vector of length 1. It is called the **spectral norm** and written $$\lVert A \rVert_2$$. For our example it is 6.71, although no entry is larger than 5. For a layer of a network that multiplies by $$A$$, it also limits how much the output can change: if the input moves by a distance $$\delta$$ (delta), the output moves by at most $$\sigma_1 \delta$$. Such a limit is called a Lipschitz constant. Spectral normalization divides a weight matrix by an estimate of $$\sigma_1$$, so that this limit becomes about 1. It is used in [[Generative Adversarial Networks|GANs]] for the discriminator, the network that judges whether an image is real, so that a small change in the image cannot change its output much.

**Condition number.** This number says how much solving $$A\mathbf{x} = \mathbf{b}$$ can magnify an error in $$\mathbf{b}$$. Take $$A = \begin{bmatrix} 1 & 0 \\ 0 & 0.001 \end{bmatrix}$$. For $$\mathbf{b} = (1, 0)$$ the solution is $$(1, 0)$$. Now change $$\mathbf{b}$$ to $$(1, 0.001)$$. This change has length 0.001, which is 0.1% of the length of $$\mathbf{b}$$. The solution becomes $$(1, 1)$$. It has changed by $$(0, 1)$$, which has length 1, or 100% of the length of the old solution. The error grew 1000 times, because solving divides the second entry by the small stretch 0.001.

An error given as a percentage like this is called a relative error. For a square invertible matrix, the most it can grow is the largest stretch divided by the smallest, $$\kappa = \sigma_1 / \sigma_n$$ (kappa). Here it is $$1 / 0.001 = 1000$$.

This is also why calculating $$A^\top A$$ is risky. Its singular values are $$\sigma_i^2$$, so its condition number is $$\kappa^2$$. If $$\kappa = 10^4$$, it becomes $$10^8$$. The common number format float32 keeps about 7 significant digits, so its rounding errors are around $$10^{-7}$$ of a number. Multiplied by $$10^8$$, such an error can be larger than the result itself.

## The best low-rank approximation

**A photo in 20 pieces.** A grayscale photograph is a matrix: each entry is the brightness of one pixel. The photo in Figure 1 has 427 rows and 427 columns, so it is a sum of 427 rank-one pieces. If you keep only the 20 with the largest singular values, will you still recognize the picture?

To keep only the first $$k$$ pieces, stop the sum after $$k$$ terms:

$$
A_k = \sum_{i=1}^{k} \sigma_i\, \mathbf{u}_i \mathbf{v}_i^\top .
$$

The **Eckart–Young theorem** says that no other matrix of rank $$k$$ or less is closer to $$A$$. "Closer" means that the difference between the two matrices has a smaller norm. This holds for the spectral norm from above and for the Frobenius norm $$\lVert \cdot \rVert_F$$, the square root of the sum of all squared entries. The size of the error depends only on the singular values that were dropped:

$$
\lVert A - A_k \rVert_2 = \sigma_{k+1}, \qquad \lVert A - A_k \rVert_F = \sqrt{\sigma_{k+1}^2 + \dots + \sigma_r^2} .
$$

Here is the idea. The SVD sorts the directions of $$A$$ by how much they are stretched. The outputs of a rank-$$k$$ matrix have only $$k$$ independent directions, so the best choice is to keep the $$k$$ directions with the largest stretch.

### A rank-one approximation by hand

For a small $$2 \times 3$$ matrix you can check the theorem with pencil and paper. The one below has the singular values 5 and 3, so its best rank-one version should have an error of exactly 3.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it by hand: the best rank-one version of a 2 × 3 matrix</summary>

Take

$$
B = \begin{bmatrix} 3 & 2 & 2 \\ 2 & 3 & -2 \end{bmatrix} .
$$

Here it is easier to start from $$BB^\top = \begin{bmatrix} 17 & 8 \\ 8 & 17 \end{bmatrix}$$, which is only $$2 \times 2$$, while $$B^\top B$$ is $$3 \times 3$$. It sends $$(1, 1)$$ to $$(25, 25)$$ and $$(1, -1)$$ to $$(9, -9)$$. So its eigenvalues are $$25$$ and $$9$$, and $$\sigma_1 = 5$$, $$\sigma_2 = 3$$. The eigenvectors of $$BB^\top$$ are the left singular vectors, so $$\mathbf{u}_1 = (1, 1)/\sqrt2$$. The right one follows from $$\mathbf{v}_1 = B^\top \mathbf{u}_1 / \sigma_1 = (5, 5, 0)/(5\sqrt2) = (1, 1, 0)/\sqrt2$$. The best rank-one approximation is

$$
B_1 = 5\, \mathbf{u}_1 \mathbf{v}_1^\top = \frac{5}{2}\begin{bmatrix} 1 & 1 & 0 \\ 1 & 1 & 0 \end{bmatrix} = \begin{bmatrix} 2.5 & 2.5 & 0 \\ 2.5 & 2.5 & 0 \end{bmatrix},
$$

$$
B - B_1 = \begin{bmatrix} 0.5 & -0.5 & 2 \\ -0.5 & 0.5 & -2 \end{bmatrix} .
$$

The error has four entries of size 0.5 and two of size 2. Their squares add up to $$4 \cdot 0.25 + 2 \cdot 4 = 9 = \sigma_2^2$$, so the Frobenius error is 3, as the theorem says. In $$B_1$$ both rows are the same, $$(2.5, 2.5, 0)$$, which is the average of the two rows of $$B$$. The error holds how far each row of $$B$$ is from that average, such as 2 and −2 in the third column.

</details>

### How much storage this saves

To store a rank-$$k$$ approximation of an $$m \times n$$ matrix, you need $$k$$ columns of $$U$$ with $$m$$ numbers each, $$k$$ columns of $$V$$ with $$n$$ numbers each, and $$k$$ singular values. Together these are $$k(m + n + 1)$$ numbers instead of $$mn$$. For a grayscale image with $$512 \times 512 = 262{,}144$$ pixels:

| rank k | numbers stored | fraction of 262,144 |
|---|---|---|
| 5 | 5,125 | 2.0% |
| 20 | 20,500 | 7.8% |
| 50 | 51,250 | 19.6% |

How good each version looks depends on how fast the singular values of the image fall. In the photograph in Figure 1 they fall fast: the 50th is only 1.3% of the first. Random noise is different. There the 50th is still 80% of the first, so noise is spread over all the pieces. If a photo is noisy, dropping the later pieces therefore removes much of the noise and only a little of the picture.

<figure class="nb-fig">
<img src="/assets/img/notebook/svd-photo-low-rank.png" alt="Five panels. a: singular values on a log scale against their index for a 427 by 427 grayscale photo (blue) and for simulated noise of the same size (orange); the photo's values drop from 266 to about 3 within the first 50 and keep falling, the noise's values start near 4 and decline slowly. b: relative error of the rank-k approximation against k on a log axis; the blue Eckart–Young curve for the photo falls from 0.29 at k = 1 to zero, with circles for directly measured errors lying on it; the orange curve for the noisy photo, measured against the clean photo, follows it down to a minimum of 0.126 at k = 53 (dashed line) and then rises to 0.153. c to e: the rank-5, rank-20 and rank-50 reconstructions of the photo, a pagoda by a lake; rank 5 shows only blurred horizontal and vertical bands, rank 20 shows the building clearly, rank 50 adds the trees and roof detail. Captions under the images give 2.3%, 9.4% and 23.4% of the numbers stored, with errors of 18.0%, 13.2% and 9.6%." loading="lazy">
<figcaption>Figure 1. The SVD of a 427 × 427 grayscale photograph. (a) Its singular values (blue) fall fast, while those of random noise of the same size (orange) fall slowly. (b) The error when only k pieces are kept. The measured errors (circles) lie on the line that the Eckart–Young theorem predicts. For a noisy copy of the photo (orange), the error is smallest at k = 53 and then rises, because later pieces add mostly noise. (c–e) Keeping 5, 20 and 50 pieces needs 2.3%, 9.4% and 23.4% of the numbers. With 20 pieces you can already recognize the building. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Photo: Daniel Buechele, CC BY 2.0 (scikit-learn sample image china.jpg). Noise simulated. Figure drawn for this notebook.</span></figcaption>
</figure>

## The pseudo-inverse and least squares

What if $$A\mathbf{x} = \mathbf{b}$$ has no exact solution, or infinitely many? Run the three steps backwards. First undo the rotation $$U$$. Then divide by each $$\sigma_i$$ instead of multiplying, and use 0 for the directions with $$\sigma_i = 0$$, because you cannot divide by zero. Finally undo the rotation $$V^\top$$. The result is a least-squares solution: no other $$\mathbf{x}$$ makes the length of $$A\mathbf{x} - \mathbf{b}$$ smaller. [[Linear Regression]] looks for the same kind of solution.

<details class="nb-more" markdown="1">
<summary markdown="span">The formula, and why tiny singular values are dangerous</summary>

Written as matrices, the three steps backwards are

$$
A^{+} = V \Sigma^{+} U^\top, \qquad \Sigma^{+} = \text{transpose of } \Sigma \text{ with each nonzero } \sigma_i \text{ replaced by } 1/\sigma_i .
$$

The matrix $$A^{+}$$ is called the **Moore–Penrose pseudo-inverse**. It gives $$\mathbf{x}^{+} = A^{+}\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top \mathbf{b}}{\sigma_i}\, \mathbf{v}_i$$. In each term, $$\mathbf{u}_i^\top \mathbf{b}$$ is how much of $$\mathbf{b}$$ lies along the output direction $$\mathbf{u}_i$$, the division undoes the stretch, and $$\mathbf{v}_i$$ is the input direction it came from.

Parts of $$\mathbf{b}$$ that $$A$$ cannot produce are ignored. What remains of the error $$A\mathbf{x} - \mathbf{b}$$ is then as small as possible. Directions in the null space get the weight 0, because they would make $$\mathbf{x}$$ longer without changing $$A\mathbf{x}$$. So among all least-squares solutions, $$\mathbf{x}^{+}$$ is the shortest. This is how the regression with dependent columns in [[Span, Basis and Rank]] gets the answer $$(\tfrac13, \tfrac13, \tfrac23)$$.

The formula also shows a danger. If $$\sigma_i = 0.001$$, any noise in $$\mathbf{u}_i^\top \mathbf{b}$$ is multiplied by 1000. There are two common cures. You can **truncate**, which means to treat every $$\sigma_i$$ below a threshold as zero. Or you can use **ridge regression**, which adds a penalty $$\lambda \lVert \mathbf{x} \rVert^2$$ for long solutions; here $$\lambda > 0$$ is a number you choose, not an eigenvalue. Its solution has $$\sigma_i / (\sigma_i^2 + \lambda)$$ in place of $$1/\sigma_i$$. With $$\lambda = 0.01$$, a stretch of $$\sigma_i = 10$$ gives 0.09999 instead of 0.1, almost no change. But $$\sigma_i = 0.001$$ gives about 0.1 instead of 1000. So ridge regression, a form of [[Regularization]], weakens the small directions gradually, where truncation removes them completely.

</details>

## PCA is the SVD of the centred data

Picture the data as a cloud of points. PCA looks for the directions in which the cloud is longest. The SVD gives them directly. Put the data into a matrix $$X$$ with one example per row and one feature per column, and subtract from each column its mean, so that the cloud is centred at the origin. Let $$n$$ now be the number of examples, and let $$X = U\Sigma V^\top$$ be the SVD. Then:

- the directions that [[Principal Component Analysis|PCA]] looks for, called principal directions, are the right singular vectors $$\mathbf{v}_i$$;
- the variance along direction $$i$$ is $$\sigma_i^2 / (n - 1)$$;
- the coordinates of the examples along these directions, called principal component scores, are the rows of $$XV = U\Sigma$$.

To see why, use the covariance matrix, which for centred data is $$C = X^\top X / (n - 1)$$. PCA takes its eigenvectors, and the eigenvalues are the variances along them ([[Eigenvalues and Eigenvectors]]). Put $$X = U\Sigma V^\top$$ into the formula. Since $$U^\top U = I$$, the matrix $$U$$ drops out:

$$
C = \frac{V \Sigma^\top U^\top U \Sigma V^\top}{n - 1} = V\, \frac{\Sigma^\top \Sigma}{n - 1}\, V^\top .
$$

The matrix in the middle is diagonal, with the numbers $$\sigma_i^2 / (n - 1)$$. So this has the form $$Q\Lambda Q^\top$$: the columns of $$V$$ are the eigenvectors of $$C$$, and $$\sigma_i^2/(n-1)$$ are its eigenvalues. The scores follow from $$XV = U\Sigma V^\top V = U\Sigma$$, because $$V^\top V = I$$.

Computing PCA from the SVD of $$X$$, and not from $$X^\top X$$, avoids squaring the condition number. For large data you often need only the first $$k$$ singular vectors. Power iteration ([[Eigenvalues and Eigenvectors]]) and randomized SVD, which first multiplies $$X$$ by a few random vectors to get a much smaller matrix, find them without computing the full SVD. By the Eckart–Young theorem, keeping only the first $$k$$ directions is also the rank-$$k$$ version of the centred data with the smallest squared error.

## Low-rank structure in models

Some large matrices in machine learning are like the photograph: a few directions hold most of the content. This is used to make layers smaller, to adapt a model by training few numbers, and to find problems in training.

- **Embeddings from word counts.** An [[Embeddings|embedding]] is a vector that stands for a word. Latent semantic analysis starts from a table that counts how often each word occurs in each document. It reweights the counts, for example so that words found in every document count less, and keeps the first $$k$$ singular vectors. The rows of $$U_k \Sigma_k$$ are then the word vectors. Later methods such as word2vec learn similar vectors by predicting which words occur near each other. It has been shown that their training objective implicitly factorizes a matrix too: one that measures how much more often two words occur together than by chance, minus a constant.
- **Compressing a trained layer.** Replace an $$m \times n$$ weight matrix $$W$$ by its first $$k$$ pieces, stored as the two matrices $$U_k \Sigma_k$$ ($$m \times k$$) and $$V_k^\top$$ ($$k \times n$$). One layer becomes two smaller ones, and the number of multiplications per input falls from $$mn$$ to $$k(m + n)$$. For $$m = 1000$$, $$n = 800$$ and $$k = 30$$, that is 54,000 instead of 800,000.
- **Low-rank adapters.** To adapt a trained model to a new task, [[Fine-Tuning and LoRA|LoRA]] keeps $$W$$ fixed and learns only a change $$\Delta W$$, written as a product of two thin matrices as above. This assumes that the change can be described well by a few directions, even if $$W$$ itself cannot.
- **Finding problems in training.** Put the output vectors of a layer for many inputs into the rows of a matrix and look at its singular values. If a few are much larger than all the others, the vectors use only a few of their dimensions. In [[Contrastive Learning]] this is a known failure called collapse: different inputs get nearly the same vector, or vectors in only a few directions.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Find the singular values and singular vectors of $$A = \begin{bmatrix} 0 & 2 \\ 1 & 0 \end{bmatrix}$$.</summary>

$$A^\top A = \begin{bmatrix} 1 & 0 \\ 0 & 4 \end{bmatrix}$$. It multiplies $$(0, 1)$$ by 4 and $$(1, 0)$$ by 1. So $$\sigma_1 = \sqrt4 = 2$$ with $$\mathbf{v}_1 = (0, 1)$$, and $$\sigma_2 = 1$$ with $$\mathbf{v}_2 = (1, 0)$$. Then $$\mathbf{u}_1 = A\mathbf{v}_1 / 2 = (1, 0)$$ and $$\mathbf{u}_2 = A\mathbf{v}_2 / 1 = (0, 1)$$. Check: $$\det A = 0 \cdot 0 - 2 \cdot 1 = -2$$, and $$\sigma_1 \sigma_2 = 2 = \lvert \det A \rvert$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The shear $$\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$$ has both eigenvalues equal to 1. Does that mean it stretches no vector?</summary>

No. $$A^\top A = \begin{bmatrix} 1 & 1 \\ 1 & 2 \end{bmatrix}$$ has the characteristic equation $$(1 - \lambda)(2 - \lambda) - 1 = \lambda^2 - 3\lambda + 1 = 0$$, with the solutions $$(3 \pm \sqrt5)/2 \approx 2.618$$ and $$0.382$$. The singular values are their square roots, $$\sigma_1 \approx 1.618$$ and $$\sigma_2 \approx 0.618$$. So some vectors become 1.618 times as long and others shrink to 0.618 of their length. Eigenvalues only describe vectors that stay on their line. Singular values describe the largest and smallest stretch over all vectors, and for a matrix that is not symmetric the two can differ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A matrix has singular values 10, 4, 2 and 1. What are the spectral and Frobenius errors of its best rank-2 approximation, and what fraction of its Frobenius norm is that?</summary>

The best rank-2 approximation drops 2 and 1. By the Eckart–Young theorem, the spectral error is the largest dropped value, $$\sigma_3 = 2$$, and the Frobenius error is $$\sqrt{2^2 + 1^2} = \sqrt5 \approx 2.24$$. The Frobenius norm of the whole matrix is the same formula with nothing kept, $$\lVert A \rVert_F = \sqrt{100 + 16 + 4 + 1} = 11$$. So the errors are about 18% and 20% of it (see [The best low-rank approximation](#the-best-low-rank-approximation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You store a $$1000 \times 800$$ matrix as its rank-30 truncated SVD. How many numbers do you keep, compared with the full matrix?</summary>

$$30 \cdot (1000 + 800 + 1) = 54{,}030$$ numbers instead of $$1000 \cdot 800 = 800{,}000$$, about 6.8%. Whether the approximation is good depends on the singular values after the 30th. The error is the square root of the sum of their squares, so it is small only if they are small.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Solving a least-squares problem with the pseudo-inverse gives huge, unstable weights. The smallest nonzero singular value of $$A$$ is $$10^{-6}$$. Why does that matter, and what can you do?</summary>

The pseudo-inverse divides $$\mathbf{u}_i^\top \mathbf{b}$$, the part of $$\mathbf{b}$$ along $$\mathbf{u}_i$$, by $$\sigma_i$$. With $$\sigma_i = 10^{-6}$$, any noise in that part is multiplied by $$10^6$$. You can treat such tiny singular values as zero (truncation). Or you can use ridge regression, which replaces $$1/\sigma_i$$ by $$\sigma_i / (\sigma_i^2 + \lambda)$$ with a chosen $$\lambda > 0$$. For $$\lambda = 0.01$$ this is about $$10^{-4}$$ instead of $$10^6$$.

</details>

## Learn more

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): the chapters on linear transformations, change of basis and eigenvectors are the best visual preparation for this note.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 4 (Matrix Decompositions), the sections on singular value decomposition and matrix approximation.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, section 2.8 (Singular Value Decomposition) and 2.9 (Moore–Penrose pseudoinverse).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): the chapter on the singular value decomposition.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** (a) Its singular values fall fast: σ₁ = 266, and σ₅₀ is 1.3% of σ₁. The noise is a matrix of the same size filled with simulated random numbers from a normal distribution with mean 0 and standard deviation 0.1, where 0 is a black pixel and 1 a white one (random seed 0). Its σ₅₀ is still 80% of its σ₁.

(b) Relative Frobenius error ‖A − Aₖ‖_F / ‖A‖_F, the error as a fraction of the norm of the whole photo. The line is the Eckart–Young formula, the square root of the sum of the dropped σᵢ²; the circles are errors measured by building Aₖ and subtracting, and they agree to 2·10⁻¹⁶. Rank 1 already holds 91% of the squared norm. The squared error is the remaining 9% or so, which is why the error starts at only 29%. The orange curve adds the noise to the photo, truncates the noisy SVD, and measures against the clean photo. The noise alone is a 15.3% error; keeping 53 components lowers it to 12.6%, because past about the 40th component the photo's singular values are smaller than the noise's largest ones, so later components carry more noise than picture.

(c–e) Rank-5, -20 and -50 reconstructions. By the storage count above, k(m + n + 1) numbers, they need 2.3%, 9.4% and 23.4% of the 182,329 pixels; the relative errors are 18.0%, 13.2% and 9.6%. Rank 5 gives only the coarse layout, built from horizontal and vertical bands (each term uᵢvᵢᵀ is an outer product); rank 20 gives the building; rank 50 adds most of the fine detail.

</div>
