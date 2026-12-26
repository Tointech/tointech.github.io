---
title: Singular Value Decomposition
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 7
tags: [linear-algebra]
aliases: [SVD]
---
> **Why it matters.** Every matrix, even a rectangular one, is a rotation, a stretch along perpendicular axes, and another rotation. The SVD finds those axes and stretches. That one fact gives the rank of a matrix in a numerically honest way, the best low-rank approximation (compression, LoRA-style factorizations), the pseudo-inverse used in least squares, and PCA.

**Builds on:** [[Eigenvalues and Eigenvectors]] · [[Span, Basis and Rank]]<br>**Leads to:** [[PCA]] · [[Linear Regression]] · [[Embeddings]]
{: .nb-path}

## Every matrix turns a circle into an ellipse

Take the matrix

$$
A = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}
$$

and apply it to every point of the unit circle. Because $$A$$ is linear, the circle becomes an ellipse (Figure 1). An ellipse has two perpendicular axes, a long one and a short one. So there must be two perpendicular unit vectors $$\mathbf{v}_1, \mathbf{v}_2$$ on the circle that land on the two axes, at lengths $$\sigma_1 \ge \sigma_2$$ along perpendicular unit directions $$\mathbf{u}_1, \mathbf{u}_2$$:

$$
A\mathbf{v}_1 = \sigma_1 \mathbf{u}_1, \qquad A\mathbf{v}_2 = \sigma_2 \mathbf{u}_2 .
$$

That is all the SVD says. Compare [[Eigenvalues and Eigenvectors|eigenvectors]], which ask for directions that stay put ($$A\mathbf{v} = \lambda \mathbf{v}$$): those need not be perpendicular, need not be real, and need a square matrix. Here we allow the output direction $$\mathbf{u}$$ to differ from the input direction $$\mathbf{v}$$, and in exchange we always get perpendicular axes, for every matrix.

<figure class="nb-fig">
<svg viewBox="0 0 560 345" width="560" role="img" aria-label="The matrix [[3,0],[4,5]] maps the unit circle to an ellipse; the right singular vectors v1, v2 map to the ellipse axes sigma1 u1 and sigma2 u2">
<line class="ax" x1="25" y1="175" x2="215" y2="175"/>
<line class="ax" x1="120" y1="80" x2="120" y2="270"/>
<path class="c1 thick" d="M190.0,175.0 L189.7,168.9 L188.9,162.8 L187.6,156.9 L185.8,151.1 L183.4,145.4 L180.6,140.0 L177.3,134.8 L173.6,130.0 L169.5,125.5 L165.0,121.4 L160.2,117.7 L155.0,114.4 L149.6,111.6 L143.9,109.2 L138.1,107.4 L132.2,106.1 L126.1,105.3 L120.0,105.0 L113.9,105.3 L107.8,106.1 L101.9,107.4 L96.1,109.2 L90.4,111.6 L85.0,114.4 L79.8,117.7 L75.0,121.4 L70.5,125.5 L66.4,130.0 L62.7,134.8 L59.4,140.0 L56.6,145.4 L54.2,151.1 L52.4,156.9 L51.1,162.8 L50.3,168.9 L50.0,175.0 L50.3,181.1 L51.1,187.2 L52.4,193.1 L54.2,198.9 L56.6,204.6 L59.4,210.0 L62.7,215.2 L66.4,220.0 L70.5,224.5 L75.0,228.6 L79.8,232.3 L85.0,235.6 L90.4,238.4 L96.1,240.8 L101.9,242.6 L107.8,243.9 L113.9,244.7 L120.0,245.0 L126.1,244.7 L132.2,243.9 L138.1,242.6 L143.9,240.8 L149.6,238.4 L155.0,235.6 L160.2,232.3 L165.0,228.6 L169.5,224.5 L173.6,220.0 L177.3,215.2 L180.6,210.0 L183.4,204.6 L185.8,198.9 L187.6,193.1 L188.9,187.2 L189.7,181.1 L190.0,175.0 Z"/>
<line class="c2 thick" x1="120.0" y1="175.0" x2="163.8" y2="131.2"/><polygon class="f2" points="169.5,125.5 166.7,134.0 161.0,128.3"/>
<line class="c3 thick" x1="120.0" y1="175.0" x2="163.8" y2="218.8"/><polygon class="f3" points="169.5,224.5 161.0,221.7 166.7,216.0"/>
<text class="t" x="173.5" y="121.5">v₁</text>
<text class="t" x="173.5" y="238.5">v₂</text>
<text class="tb tc" x="120" y="338">unit circle</text>
<line class="ax thick" x1="225.0" y1="175.0" x2="282.0" y2="175.0"/><polygon class="f1" points="290.0,175.0 282.0,179.0 282.0,171.0"/>
<text class="t tc" x="258" y="163">A = UΣVᵀ</text>
<text class="ts tc" x="258" y="197">(right panel at ⅓ scale)</text>
<line class="ax" x1="290" y1="175" x2="520" y2="175"/>
<line class="ax" x1="405" y1="23" x2="405" y2="327"/>
<path class="c1 thick" d="M475.0,81.7 L474.7,71.9 L473.9,62.8 L472.6,54.7 L470.8,47.4 L468.4,41.1 L465.6,35.8 L462.3,31.6 L458.6,28.5 L454.5,26.5 L450.0,25.6 L445.2,25.9 L440.0,27.3 L434.6,29.8 L428.9,33.4 L423.1,38.2 L417.2,43.9 L411.1,50.6 L405.0,58.3 L398.9,66.9 L392.8,76.3 L386.9,86.5 L381.1,97.3 L375.4,108.7 L370.0,120.6 L364.8,133.0 L360.0,145.6 L355.5,158.5 L351.4,171.5 L347.7,184.5 L344.4,197.5 L341.6,210.3 L339.2,222.8 L337.4,235.0 L336.1,246.7 L335.3,257.8 L335.0,268.3 L335.3,278.1 L336.1,287.2 L337.4,295.3 L339.2,302.6 L341.6,308.9 L344.4,314.2 L347.7,318.4 L351.4,321.5 L355.5,323.5 L360.0,324.4 L364.8,324.1 L370.0,322.7 L375.4,320.2 L381.1,316.6 L386.9,311.8 L392.8,306.1 L398.9,299.4 L405.0,291.7 L411.1,283.1 L417.2,273.7 L423.1,263.5 L428.9,252.7 L434.6,241.3 L440.0,229.4 L445.2,217.0 L450.0,204.4 L454.5,191.5 L458.6,178.5 L462.3,165.5 L465.6,152.5 L468.4,139.7 L470.8,127.2 L472.6,115.0 L473.9,103.3 L474.7,92.2 L475.0,81.7 Z"/>
<line class="c2 thick" x1="405.0" y1="175.0" x2="452.0" y2="34.1"/><polygon class="f2" points="454.5,26.5 455.8,35.4 448.2,32.8"/>
<line class="c3 thick" x1="405.0" y1="175.0" x2="446.9" y2="189.0"/><polygon class="f3" points="454.5,191.5 445.6,192.8 448.2,185.2"/>
<text class="t" text-anchor="end" x="442.5" y="32.5">σ₁u₁ (σ₁ ≈ 6.71)</text>
<text class="t" x="424.5" y="215.5">σ₂u₂ (σ₂ ≈ 2.24)</text>
<text class="tb tc" x="405" y="338">its image under A</text>
</svg>
<figcaption>Figure 1. A = [[3, 0], [4, 5]] maps the unit circle (left) onto an ellipse (right, drawn at a third of the scale). The perpendicular inputs v₁ = (1, 1)/√2 and v₂ = (1, −1)/√2 land on the ellipse’s axes, which are again perpendicular: A stretches v₁ by σ₁ = √45 ≈ 6.71 and v₂ by σ₂ = √5 ≈ 2.24. No other pair of perpendicular inputs stays perpendicular.</figcaption>
</figure>

## The decomposition

Stack the input directions as the columns of $$V$$, the output directions as the columns of $$U$$, and the stretches on the diagonal of $$\Sigma$$. The relations $$A\mathbf{v}_i = \sigma_i \mathbf{u}_i$$ become $$AV = U\Sigma$$, and since $$V$$ has orthonormal columns, $$V^{-1} = V^\top$$:

$$
A = U \Sigma V^\top .
$$

For an $$m \times n$$ matrix $$A$$:

- $$V$$ is $$n \times n$$ and orthogonal ($$V^\top V = I$$); its columns $$\mathbf{v}_i$$ are the **right singular vectors**, an orthonormal basis of the input space.
- $$U$$ is $$m \times m$$ and orthogonal; its columns $$\mathbf{u}_i$$ are the **left singular vectors**, an orthonormal basis of the output space.
- $$\Sigma$$ is $$m \times n$$, zero except for the **singular values** $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$ on its diagonal.

Read $$A\mathbf{x} = U\big(\Sigma (V^\top \mathbf{x})\big)$$ from right to left. $$V^\top$$ rotates (or reflects) $$\mathbf{x}$$ so that the $$\mathbf{v}_i$$ line up with the coordinate axes. $$\Sigma$$ stretches axis $$i$$ by $$\sigma_i$$, and drops or pads dimensions when $$m \neq n$$. $$U$$ rotates the result into place. Rotate, stretch, rotate.

Multiplying out the product gives the form that most applications use, a sum of rank-one pieces ordered by importance:

$$
A = \sum_{i=1}^{r} \sigma_i\, \mathbf{u}_i \mathbf{v}_i^\top ,
$$

where $$r$$ is the number of nonzero singular values. Only the first $$r$$ columns of $$U$$ and $$V$$ matter here; keeping just those gives the **compact SVD**, with $$U_r$$ of size $$m \times r$$, $$\Sigma_r$$ of size $$r \times r$$, and $$V_r$$ of size $$n \times r$$. (The **thin SVD** that libraries return, for example `np.linalg.svd(A, full_matrices=False)`, keeps the first $$\min(m, n)$$ columns, including those whose singular value is zero.)

## Where the SVD comes from: the eigenvectors of AᵀA

Why do such perpendicular axes always exist? Look at the length of $$A\mathbf{x}$$:

$$
\lVert A\mathbf{x} \rVert^2 = \mathbf{x}^\top A^\top A\, \mathbf{x} .
$$

The matrix $$A^\top A$$ is $$n \times n$$ and symmetric, and its eigenvalues are $$\ge 0$$ because they equal $$\lVert A\mathbf{x} \rVert^2$$ at unit eigenvectors. So by the spectral theorem ([[Eigenvalues and Eigenvectors]]) it has an orthonormal basis of eigenvectors $$\mathbf{v}_1, \dots, \mathbf{v}_n$$ with eigenvalues $$\lambda_1 \ge \dots \ge \lambda_n \ge 0$$. Build the SVD from them:

1. Set $$\sigma_i = \sqrt{\lambda_i}$$. Then $$\lVert A\mathbf{v}_i \rVert^2 = \mathbf{v}_i^\top A^\top A \mathbf{v}_i = \lambda_i$$, so $$\sigma_i = \lVert A\mathbf{v}_i \rVert$$.
2. For $$\sigma_i > 0$$, set $$\mathbf{u}_i = A\mathbf{v}_i / \sigma_i$$, a unit vector, so that $$A\mathbf{v}_i = \sigma_i \mathbf{u}_i$$ by construction.
3. The $$\mathbf{u}_i$$ are perpendicular, because the $$\mathbf{v}_i$$ are eigenvectors:

   $$
   \mathbf{u}_i^\top \mathbf{u}_j = \frac{\mathbf{v}_i^\top A^\top A\, \mathbf{v}_j}{\sigma_i \sigma_j} = \frac{\lambda_j\, \mathbf{v}_i^\top \mathbf{v}_j}{\sigma_i \sigma_j} = 0 \quad \text{for } i \neq j .
   $$

4. If $$r < m$$, complete the $$\mathbf{u}_i$$ to an orthonormal basis of $$\mathbb{R}^m$$ with any extra vectors; they get multiplied by zero.

So **the singular values are the square roots of the eigenvalues of $$A^\top A$$**, the right singular vectors are its eigenvectors, and (by the same argument with $$AA^\top$$) the left singular vectors are the eigenvectors of $$AA^\top$$. For a symmetric matrix with nonnegative eigenvalues the SVD and the eigendecomposition coincide; for a symmetric matrix with some negative eigenvalues, $$\sigma_i = \lvert \lambda_i \rvert$$ and the sign moves into $$U$$.

### The 2 × 2 example by hand

For $$A = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}$$:

1. $$A^\top A = \begin{bmatrix} 3 & 4 \\ 0 & 5 \end{bmatrix} \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix} = \begin{bmatrix} 25 & 20 \\ 20 & 25 \end{bmatrix}$$.
2. Its eigenvalues are $$25 \pm 20$$, i.e. $$45$$ and $$5$$, with eigenvectors $$\mathbf{v}_1 = (1, 1)/\sqrt2$$ and $$\mathbf{v}_2 = (1, -1)/\sqrt2$$.
3. Singular values: $$\sigma_1 = \sqrt{45} \approx 6.708$$ and $$\sigma_2 = \sqrt5 \approx 2.236$$.
4. $$A\mathbf{v}_1 = (3, 9)/\sqrt2$$; divide by $$\sqrt{45}$$ to get $$\mathbf{u}_1 = (1, 3)/\sqrt{10}$$.
5. $$A\mathbf{v}_2 = (3, -1)/\sqrt2$$; divide by $$\sqrt5$$ to get $$\mathbf{u}_2 = (3, -1)/\sqrt{10}$$.
6. Checks: $$\mathbf{u}_1^\top \mathbf{u}_2 = (3 - 3)/10 = 0$$ ✓. $$\sigma_1 \sigma_2 = \sqrt{225} = 15 = \det A$$ ✓, as it must be: rotations do not change area, so the area factor is the product of the stretches.

So

$$
A = \underbrace{\frac{1}{\sqrt{10}}\begin{bmatrix} 1 & 3 \\ 3 & -1 \end{bmatrix}}_{U}\ \underbrace{\begin{bmatrix} \sqrt{45} & 0 \\ 0 & \sqrt5 \end{bmatrix}}_{\Sigma}\ \underbrace{\frac{1}{\sqrt2}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}}_{V^\top} .
$$

General SVD routines do not form $$A^\top A$$, because that squares the condition number (see below); they work on $$A$$ itself, with more stable iterative methods. When $$A$$ has many more rows than columns and full accuracy is not needed, going through $$A^\top A$$ is still a common shortcut: scikit-learn's [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) does it by default for fewer than 1000 features and more than 10 times as many samples.

## What the singular values tell you

**Rank.** $$A\mathbf{x} = \sum_i \sigma_i (\mathbf{v}_i^\top \mathbf{x})\, \mathbf{u}_i$$, so the outputs are spanned by the $$\mathbf{u}_i$$ with $$\sigma_i > 0$$. The [[Rank|rank]] is the number of nonzero singular values. The SVD also hands you bases of the subspaces from [[Span, Basis and Rank]]: $$\mathbf{u}_1, \dots, \mathbf{u}_r$$ span the column space and $$\mathbf{v}_{r+1}, \dots, \mathbf{v}_n$$ span the null space.

**Numerical rank.** In floating point, a singular value is rarely exactly zero. A matrix with singular values $$(10, 3, 10^{-9})$$ is rank 3 on paper and rank 2 for every practical purpose. Counting singular values above a tolerance is the reliable way to measure rank, and the shape of the whole spectrum (how fast $$\sigma_i$$ decays) says how compressible a matrix is.

**Largest stretch.** $$\sigma_1 = \max_{\lVert \mathbf{x} \rVert = 1} \lVert A\mathbf{x} \rVert$$ is the **spectral norm** $$\lVert A \rVert_2$$, the most any input can be amplified. For our example it is 6.71, though no entry exceeds 5. For a linear layer this is its Lipschitz constant, which is why spectral normalization (dividing a weight matrix by an estimate of $$\sigma_1$$) is used to keep [[Generative Adversarial Networks|GAN]] discriminators smooth.

**Condition number.** For a square invertible matrix, $$\kappa = \sigma_1 / \sigma_n$$. Solving $$A\mathbf{x} = \mathbf{b}$$ can amplify relative errors in $$\mathbf{b}$$ by up to $$\kappa$$. Since the singular values of $$A^\top A$$ are $$\sigma_i^2$$, forming $$A^\top A$$ squares the condition number: $$\kappa = 10^4$$ becomes $$10^8$$, beyond what float32 (about 7 significant digits) can resolve.

## The best low-rank approximation

Cut the sum after $$k$$ terms:

$$
A_k = \sum_{i=1}^{k} \sigma_i\, \mathbf{u}_i \mathbf{v}_i^\top .
$$

The **Eckart–Young theorem** says that no matrix of rank $$k$$ is closer to $$A$$, in both the spectral norm and the Frobenius norm (the square root of the sum of squared entries), and the error is exactly what was cut:

$$
\lVert A - A_k \rVert_2 = \sigma_{k+1}, \qquad \lVert A - A_k \rVert_F = \sqrt{\sigma_{k+1}^2 + \dots + \sigma_r^2} .
$$

The intuition: the SVD sorts the directions of $$A$$ by how much they stretch, and a rank-$$k$$ matrix can only reproduce $$k$$ directions, so the best it can do is keep the $$k$$ strongest.

### A rank-one approximation by hand

Take

$$
B = \begin{bmatrix} 3 & 2 & 2 \\ 2 & 3 & -2 \end{bmatrix} .
$$

Here the $$2 \times 2$$ matrix $$BB^\top = \begin{bmatrix} 17 & 8 \\ 8 & 17 \end{bmatrix}$$ is the easier one: eigenvalues $$25$$ and $$9$$, so $$\sigma_1 = 5$$ and $$\sigma_2 = 3$$. The top left singular vector is $$\mathbf{u}_1 = (1, 1)/\sqrt2$$, and $$\mathbf{v}_1 = B^\top \mathbf{u}_1 / \sigma_1 = (5, 5, 0)/(5\sqrt2) = (1, 1, 0)/\sqrt2$$. The best rank-one approximation is

$$
B_1 = 5\, \mathbf{u}_1 \mathbf{v}_1^\top = \frac{5}{2}\begin{bmatrix} 1 & 1 & 0 \\ 1 & 1 & 0 \end{bmatrix} = \begin{bmatrix} 2.5 & 2.5 & 0 \\ 2.5 & 2.5 & 0 \end{bmatrix},
$$

$$
B - B_1 = \begin{bmatrix} 0.5 & -0.5 & 2 \\ -0.5 & 0.5 & -2 \end{bmatrix} .
$$

The squared entries of the error sum to $$4 \cdot 0.25 + 2 \cdot 4 = 9 = \sigma_2^2$$, exactly as Eckart–Young promises. The rank-one part captures what the two rows share (both are large in the first two columns); the remainder is the part where they disagree.

### Storage: why compression works

A rank-$$k$$ approximation of an $$m \times n$$ matrix stores $$k$$ columns of $$U$$, $$k$$ of $$V$$ and $$k$$ singular values: $$k(m + n + 1)$$ numbers instead of $$mn$$. For a $$512 \times 512$$ grayscale image:

| rank k | numbers stored | fraction of 262,144 |
|---|---|---|
| 5 | 5,125 | 2.0% |
| 20 | 20,500 | 7.8% |
| 50 | 51,250 | 19.6% |

How good each looks depends on how fast the image's singular values decay. For natural photographs they decay quickly: a handful of terms gives the coarse layout, and a few dozen give most of the detail. Noise, by contrast, is spread over all the singular values, which is why truncating the SVD also denoises. Figure 2 measures both claims on a real photograph.

<figure class="nb-fig">
<img src="/assets/img/notebook/svd-photo-low-rank.png" alt="Five panels. a: singular values on a log scale against their index for a 427 by 427 grayscale photo (blue) and for simulated noise of the same size (orange); the photo's values drop from 266 to about 3 within the first 50 and keep falling, the noise's values start near 4 and decline slowly. b: relative error of the rank-k approximation against k on a log axis; the blue Eckart–Young curve for the photo falls from 0.29 at k = 1 to zero, with circles for directly measured errors lying on it; the orange curve for the noisy photo, measured against the clean photo, follows it down to a minimum of 0.126 at k = 53 (dashed line) and then rises to 0.153. c to e: the rank-5, rank-20 and rank-50 reconstructions of the photo, a pagoda by a lake; rank 5 shows only blurred horizontal and vertical bands, rank 20 shows the building clearly, rank 50 adds the trees and roof detail. Captions under the images give 2.3%, 9.4% and 23.4% of the numbers stored, with errors of 18.0%, 13.2% and 9.6%." loading="lazy">
<figcaption>Figure 2. The SVD of a 427 × 427 grayscale photograph. (a) Its singular values fall fast: σ₁ = 266, and σ₅₀ is 1.3% of σ₁. For a matrix of simulated Gaussian noise (sd 0.1 on a 0–1 pixel scale, seed 0), σ₅₀ is still 80% of σ₁. (b) Relative Frobenius error ‖A − Aₖ‖_F / ‖A‖_F. The line is the Eckart–Young formula, the square root of the sum of the dropped σᵢ²; the circles are errors measured by building Aₖ and subtracting, and they agree to 2·10⁻¹⁶. Rank 1 already holds 91% of the squared norm, which is why the error starts at only 29%. The orange curve adds the noise to the photo, truncates the noisy SVD, and measures against the clean photo. The noise alone is a 15.3% error; keeping 53 components lowers it to 12.6%, because past about the 40th component the photo's singular values are smaller than the noise's largest ones, so later components carry more noise than picture. (c–e) Rank-5, -20 and -50 reconstructions. By the storage count above, k(m + n + 1) numbers, they need 2.3%, 9.4% and 23.4% of the 182,329 pixels; the relative errors are 18.0%, 13.2% and 9.6%. Rank 5 gives only the coarse layout, built from horizontal and vertical bands (each term uᵢvᵢᵀ is an outer product); rank 20 gives the building; rank 50 adds most of the fine detail.
<span class="nb-credit">Photo: Daniel Buechele, CC BY 2.0 (scikit-learn sample image china.jpg). Noise simulated. Figure drawn for this notebook.</span></figcaption>
</figure>

## The pseudo-inverse and least squares

When $$A\mathbf{x} = \mathbf{b}$$ has no exact solution, or infinitely many, the SVD still gives a canonical answer. Invert what can be inverted:

$$
A^{+} = V \Sigma^{+} U^\top, \qquad \Sigma^{+} = \text{transpose of } \Sigma \text{ with each nonzero } \sigma_i \text{ replaced by } 1/\sigma_i .
$$

This **Moore–Penrose pseudo-inverse** gives $$\mathbf{x}^{+} = A^{+}\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top \mathbf{b}}{\sigma_i}\, \mathbf{v}_i$$. Read it term by term: project $$\mathbf{b}$$ onto each output direction, undo the stretch, and map back to the input direction. Directions that $$A$$ cannot reach are ignored (so the residual is as small as possible, the least-squares solution of [[Linear Regression]]), and null-space directions get zero weight (so among all least-squares solutions it has the smallest norm). That is how the collinear regression in [[Span, Basis and Rank]] gets the answer $$(\tfrac13, \tfrac13, \tfrac23)$$.

The formula also shows the danger: a tiny $$\sigma_i$$ divides by almost zero and blows up any noise in $$\mathbf{u}_i^\top \mathbf{b}$$. Two cures: **truncate** (treat $$\sigma_i$$ below a threshold as zero), or use **ridge regression**, whose solution in the same basis replaces $$1/\sigma_i$$ by $$\sigma_i / (\sigma_i^2 + \lambda)$$. For large $$\sigma_i$$ that is about $$1/\sigma_i$$; for small ones it goes smoothly to zero. [[Regularization]] is a soft truncation of the SVD.

## PCA is the SVD of the centered data

Put $$n$$ examples with $$d$$ features into the rows of $$X$$ and subtract the mean of each column. The covariance matrix is $$C = X^\top X / (n - 1)$$. With $$X = U\Sigma V^\top$$,

$$
C = \frac{V \Sigma^\top U^\top U \Sigma V^\top}{n - 1} = V\, \frac{\Sigma^\top \Sigma}{n - 1}\, V^\top .
$$

That is an eigendecomposition of $$C$$. So:

- the principal directions of [[Principal Component Analysis|PCA]] are the right singular vectors $$\mathbf{v}_i$$;
- the variance along direction $$i$$ is $$\sigma_i^2 / (n - 1)$$;
- the coordinates of the examples in that basis (the principal component scores) are $$XV = U\Sigma$$.

Computing PCA by an SVD of $$X$$ rather than an eigendecomposition of $$X^\top X$$ avoids squaring the condition number, and for large data only the top $$k$$ singular vectors are needed, which randomized SVD or power iteration find cheaply. By Eckart–Young, projecting onto the top $$k$$ directions is also the rank-$$k$$ reconstruction with the smallest squared error.

## Low-rank structure in models

- **Embeddings from co-occurrences.** Latent semantic analysis takes a word–document count matrix (after a reweighting) and keeps the top $$k$$ singular vectors; the rows of $$U_k \Sigma_k$$ are word vectors. Later methods such as word2vec learn similar [[Embeddings]] directly, and their training objective has been shown to implicitly factorize a shifted co-occurrence statistic.
- **Compressing a trained layer.** Replace a weight matrix $$W$$ by its truncated SVD, stored as two thin factors $$U_k \Sigma_k$$ and $$V_k^\top$$. A layer becomes two smaller layers; the cost drops from $$mn$$ to $$k(m + n)$$ multiply-adds per input.
- **Low-rank adapters.** [[Fine-Tuning and LoRA|LoRA]] learns the update $$\Delta W$$ directly as a product of two thin matrices, betting that the change needed for a new task has a fast-decaying spectrum even if $$W$$ does not.
- **Diagnosing training.** The singular value spectrum of weight matrices or of a batch of representations is a common diagnostic: a few dominant singular values mean the layer, or the representation, effectively uses few dimensions (for example, collapse in [[Contrastive Learning]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Find the singular values and singular vectors of $$A = \begin{bmatrix} 0 & 2 \\ 1 & 0 \end{bmatrix}$$.</summary>

$$A^\top A = \begin{bmatrix} 1 & 0 \\ 0 & 4 \end{bmatrix}$$, so $$\sigma_1 = 2$$ with $$\mathbf{v}_1 = (0, 1)$$ and $$\sigma_2 = 1$$ with $$\mathbf{v}_2 = (1, 0)$$. Then $$\mathbf{u}_1 = A\mathbf{v}_1 / 2 = (1, 0)$$ and $$\mathbf{u}_2 = A\mathbf{v}_2 / 1 = (0, 1)$$. Check: $$\sigma_1 \sigma_2 = 2 = \lvert \det A \rvert$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The shear $$\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$$ has both eigenvalues equal to 1. Does that mean it stretches no vector?</summary>

No. Its singular values are the square roots of the eigenvalues of $$A^\top A = \begin{bmatrix} 1 & 1 \\ 1 & 2 \end{bmatrix}$$, namely $$(3 \pm \sqrt5)/2$$, so $$\sigma_1 \approx 1.618$$ and $$\sigma_2 \approx 0.618$$. Eigenvalues describe directions that stay on their line; singular values describe the largest and smallest stretch, and for a non-symmetric matrix they can differ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A matrix has singular values 10, 4, 2 and 1. What are the spectral and Frobenius errors of its best rank-2 approximation, and what fraction of its Frobenius norm is that?</summary>

By Eckart–Young, the spectral error is $$\sigma_3 = 2$$ and the Frobenius error is $$\sqrt{2^2 + 1^2} = \sqrt5 \approx 2.24$$. The whole matrix has $$\lVert A \rVert_F = \sqrt{100 + 16 + 4 + 1} = 11$$, so the relative error is about 20% (see [The best low-rank approximation](#the-best-low-rank-approximation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You store a $$1000 \times 800$$ matrix as its rank-30 truncated SVD. How many numbers do you keep, compared with the full matrix?</summary>

$$30 \cdot (1000 + 800 + 1) = 54{,}030$$ numbers against $$800{,}000$$, about 6.8%. Whether that is a good approximation depends on how fast the singular values after the 30th fall off.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Solving a least-squares problem with the pseudo-inverse gives huge, unstable weights. The smallest nonzero singular value of $$A$$ is $$10^{-6}$$. Why does that matter, and what can you do?</summary>

The pseudo-inverse divides the component $$\mathbf{u}_i^\top \mathbf{b}$$ by $$\sigma_i$$, so noise along that direction is multiplied by $$10^6$$. Treat tiny singular values as zero (truncation), or use ridge regression, which replaces $$1/\sigma_i$$ by $$\sigma_i / (\sigma_i^2 + \lambda)$$ and so damps small directions smoothly.

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 4 (Matrix Decompositions), the sections on singular value decomposition and matrix approximation.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, section 2.8 (Singular Value Decomposition) and 2.9 (Moore–Penrose pseudoinverse).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): the chapter on the singular value decomposition.
