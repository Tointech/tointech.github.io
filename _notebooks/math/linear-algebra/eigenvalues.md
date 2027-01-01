---
title: Eigenvalues and Eigenvectors
updated: 2027-01-01
order: 6
tags: [linear-algebra]
aliases: [Eigenvalues, Eigenvectors]
---

> **Why it matters.** A matrix can look like a confusing mix of stretching and shearing, but often it has a few special directions where it acts like plain multiplication by a number. Finding them explains what [[PCA]] keeps, why some optimization problems are slow (the [[Hessian]]'s eigenvalues), and whether repeated multiplications in a deep or recurrent network blow up or vanish.

**Builds on:** [[Matrices]] · [[Span, Basis and Rank]]<br>**Leads to:** [[Singular Value Decomposition]] · [[PCA]] · [[Jacobian, Hessian and Matrix Calculus]] · [[Convexity]]
{: .nb-path}

## Directions that only get stretched

Apply a matrix to every vector in the plane. Most vectors get knocked off the line they were on. But a few special vectors stay on their own line. The matrix only stretches, shrinks or flips them. Those are **eigenvectors** ("own vectors"), and the stretch factor is the **eigenvalue**.

If you describe space using the eigenvectors as axes, a complicated matrix becomes simple: "stretch by 3 along this axis, by 1 along that one".

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/eigenvalues.svg" alt="" width="120" height="84">
<div markdown="1">

**Looking for a special arrow.** Turn an arrow x slowly through all directions and compare it with Ax, the place where the matrix sends it. How many special directions does this matrix have?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="eigen-spin" data-config='{"m":[[2,1],[1,2]]}'></div>
<figcaption>Press Play. The blue arrow x turns; the orange arrow is Ax for A = [2 1; 1 2]. Twice during the half turn, the two fall on the same line (green).</figcaption>
</figure>

What to notice:

- **Almost every arrow is knocked off its line.** The orange arrow points somewhere else.
- **Two directions are special.** At 45° the arrow only gets 3 times longer. At 135° it does not change at all.
- **Not every matrix has such directions.** Try the 90° rotation: nothing ever lines up.

<figure class="nb-fig">
<svg viewBox="0 0 520 330" width="520" role="img" aria-label="The matrix maps the unit circle to an ellipse; eigenvectors keep their direction">
<line class="ax" x1="23.8" y1="165" x2="326.2" y2="165"/>
<line class="ax" x1="175" y1="316.2" x2="175" y2="13.8"/>
<line class="cm dash" x1="32.2" y1="307.8" x2="317.8" y2="22.2"/>
<line class="cm dash" x1="82.6" y1="72.6" x2="267.4" y2="257.4"/>
<path class="cm" d="M217,165 L216.9,162.3 L216.6,159.5 L216.2,156.8 L215.6,154.1 L214.8,151.5 L213.8,148.9 L212.7,146.4 L211.4,144 L209.9,141.7 L208.3,139.4 L206.6,137.3 L204.7,135.3 L202.7,133.4 L200.6,131.7 L198.3,130.1 L196,128.6 L193.6,127.3 L191.1,126.2 L188.5,125.2 L185.9,124.4 L183.2,123.8 L180.5,123.4 L177.7,123.1 L175,123 L172.3,123.1 L169.5,123.4 L166.8,123.8 L164.1,124.4 L161.5,125.2 L158.9,126.2 L156.4,127.3 L154,128.6 L151.7,130.1 L149.4,131.7 L147.3,133.4 L145.3,135.3 L143.4,137.3 L141.7,139.4 L140.1,141.7 L138.6,144 L137.3,146.4 L136.2,148.9 L135.2,151.5 L134.4,154.1 L133.8,156.8 L133.4,159.5 L133.1,162.3 L133,165 L133.1,167.7 L133.4,170.5 L133.8,173.2 L134.4,175.9 L135.2,178.5 L136.2,181.1 L137.3,183.6 L138.6,186 L140.1,188.3 L141.7,190.6 L143.4,192.7 L145.3,194.7 L147.3,196.6 L149.4,198.3 L151.7,199.9 L154,201.4 L156.4,202.7 L158.9,203.8 L161.5,204.8 L164.1,205.6 L166.8,206.2 L169.5,206.6 L172.3,206.9 L175,207 L177.7,206.9 L180.5,206.6 L183.2,206.2 L185.9,205.6 L188.5,204.8 L191.1,203.8 L193.6,202.7 L196,201.4 L198.3,199.9 L200.6,198.3 L202.7,196.6 L204.7,194.7 L206.6,192.7 L208.3,190.6 L209.9,188.3 L211.4,186 L212.7,183.6 L213.8,181.1 L214.8,178.5 L215.6,175.9 L216.2,173.2 L216.6,170.5 L216.9,167.7 L217,165"/>
<path class="c1" d="M259,123 L261.6,117.6 L263.8,112.4 L265.6,107.4 L267,102.7 L268,98.2 L268.7,94.1 L268.9,90.2 L268.7,86.6 L268.2,83.4 L267.2,80.5 L265.8,78 L264.1,75.9 L262,74.2 L259.5,72.8 L256.6,71.8 L253.4,71.3 L249.8,71.1 L245.9,71.3 L241.8,72 L237.3,73 L232.6,74.4 L227.6,76.2 L222.4,78.4 L217,81 L211.4,83.9 L205.7,87.2 L199.8,90.8 L193.8,94.7 L187.8,99 L181.7,103.5 L175.5,108.2 L169.4,113.3 L163.3,118.5 L157.2,123.9 L151.2,129.5 L145.3,135.3 L139.5,141.2 L133.9,147.2 L128.5,153.3 L123.3,159.4 L118.2,165.5 L113.5,171.7 L109,177.8 L104.7,183.8 L100.8,189.8 L97.2,195.7 L93.9,201.4 L91,207 L88.4,212.4 L86.2,217.6 L84.4,222.6 L83,227.3 L82,231.8 L81.3,235.9 L81.1,239.8 L81.3,243.4 L81.8,246.6 L82.8,249.5 L84.2,252 L85.9,254.1 L88,255.8 L90.5,257.2 L93.4,258.2 L96.6,258.7 L100.2,258.9 L104.1,258.7 L108.2,258 L112.7,257 L117.4,255.6 L122.4,253.8 L127.6,251.6 L133,249 L138.6,246.1 L144.3,242.8 L150.2,239.2 L156.2,235.3 L162.2,231 L168.3,226.5 L174.5,221.8 L180.6,216.7 L186.7,211.5 L192.8,206.1 L198.8,200.5 L204.7,194.7 L210.5,188.8 L216.1,182.8 L221.5,176.7 L226.7,170.6 L231.8,164.5 L236.5,158.3 L241,152.2 L245.3,146.2 L249.2,140.2 L252.8,134.3 L256.1,128.6 L259,123"/>
<line class="c3 thick" x1="175" y1="165" x2="257.7" y2="82.3"/>
<polygon class="f3" points="264.1,75.9 260.6,85.1 254.9,79.4"/>
<line class="c1 thick" x1="175" y1="165" x2="199" y2="141"/>
<polygon class="f1" points="204.7,135.3 201.6,143.5 196.5,138.4"/>
<line class="c3 thick" x1="175" y1="165" x2="198.3" y2="188.3"/>
<polygon class="f3" points="204.7,194.7 195.5,191.2 201.2,185.5"/>
<line class="c2 thin" x1="175" y1="165" x2="251.8" y2="126.6"/>
<polygon class="f2" points="259,123 253.5,129.8 250.2,123.4"/>
<line class="c2 thick" x1="175" y1="165" x2="209" y2="165"/>
<polygon class="f2" points="217,165 209,168.6 209,161.4"/>
<text class="f3" x="270.1" y="77.9" font-size="12" text-anchor="start">Av₁ = 3v₁</text>
<text class="f3" x="216.7" y="200.7" font-size="12" text-anchor="start">Av₂ = 1·v₂</text>
<text class="f2" x="265" y="127" font-size="12" text-anchor="start">Ae₁ = (2, 1)</text>
<text class="f1" x="196.7" y="133.3" font-size="12" text-anchor="end">v₁</text>
<text class="t" x="350" y="50">A = [ 2  1 ]</text>
<text class="t" x="373" y="68">[ 1  2 ]</text>
<text class="ts" x="350" y="100">unit circle (grey) →</text>
<text class="ts" x="350" y="116">ellipse (blue)</text>
<text class="ts" x="350" y="144">green: eigenvectors stay</text>
<text class="ts" x="350" y="160">on their dashed line,</text>
<text class="ts" x="350" y="176">only stretched (×3, ×1)</text>
<text class="ts" x="350" y="204">orange: e₁ = (1, 0) is</text>
<text class="ts" x="350" y="220">knocked off its line</text>
</svg>
<figcaption>Figure 1. The symmetric matrix A = [2 1; 1 2] turns the unit circle into an ellipse. Its eigenvectors (green) stay on their dashed lines: v₁ along (1, 1) is stretched ×3, v₂ along (1, −1) is kept ×1. The ellipse's axes are exactly the eigen-directions. A generic vector such as e₁ (orange) changes direction.</figcaption>
</figure>

## The characteristic equation

A nonzero vector $$\mathbf{v}$$ is an eigenvector of a square matrix $$A$$ with eigenvalue $$\lambda$$ if

$$
A\mathbf{v} = \lambda \mathbf{v}.
$$

How do you find such a $$\lambda$$ without trying every direction? Move everything to one side. Since $$\lambda \mathbf{v}$$ is the same as $$\lambda I \mathbf{v}$$, the equation becomes

$$
(A - \lambda I)\mathbf{v} = \mathbf{0}.
$$

So the matrix $$A - \lambda I$$ sends the nonzero vector $$\mathbf{v}$$ to zero. It also sends $$\mathbf{0}$$ to zero. Two different inputs share one output, so this matrix has no inverse, and a square matrix has no inverse exactly when its determinant is 0 ([[Matrices]]). Therefore

$$
\det(A - \lambda I) = 0 \quad (\text{the characteristic equation}).
$$

This equation contains only $$\lambda$$; the unknown $$\mathbf{v}$$ is gone. Solve it for $$\lambda$$ first. Then put each $$\lambda$$ back into $$(A - \lambda I)\mathbf{v} = \mathbf{0}$$ and solve for $$\mathbf{v}$$.

Two checks are useful: the eigenvalues sum to the **trace** (sum of the diagonal) and multiply to the **determinant**.

### The matrix of Figure 1 by hand

Let $$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$.

1. Characteristic equation: $$\det(A - \lambda I) = (2 - \lambda)^2 - 1 = \lambda^2 - 4\lambda + 3 = (\lambda - 1)(\lambda - 3) = 0$$, so $$\lambda_1 = 3$$, $$\lambda_2 = 1$$.
2. Checks: trace $$= 2 + 2 = 4 = 3 + 1$$ and $$\det A = 4 - 1 = 3 = 3 \cdot 1$$. ✓
3. Eigenvector for $$\lambda = 3$$: $$(A - 3I)\mathbf{v} = \mathbf{0}$$ gives $$-v_1 + v_2 = 0$$, so $$\mathbf{v}_1 = (1, 1)$$. Check: $$A(1, 1) = (3, 3) = 3\,(1, 1)$$. ✓
4. Eigenvector for $$\lambda = 1$$: $$v_1 + v_2 = 0$$, so $$\mathbf{v}_2 = (1, -1)$$. Check: $$A(1, -1) = (1, -1)$$. ✓
5. Not an eigenvector: $$A(1, 0) = (2, 1)$$, which is not a multiple of $$(1, 0)$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="matrix-transform" data-config='{"m":[[2,1],[1,2]],"show_eigen":true}'></div>
<figcaption>Try it: for A = [2 1; 1 2] the green dashed lines are the eigen-directions (1, 1) and (1, −1); along them A only stretches, by λ = 3 and λ = 1. Change an entry and watch the lines turn; the eigenvalues always add up to the trace and multiply to det A. The rotation preset has no real eigenvector, and the shear keeps only one direction.</figcaption>
</figure>

### Missing and ambiguous eigenvectors

- **Not every matrix has real eigenvectors.** A 90° rotation moves every direction, so its eigenvalues are complex ($$\pm i$$); a shear $$\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$$ has the repeated eigenvalue 1 but only one eigen-direction (try both in the widget).
- **Eigenvectors are only defined up to scale.** $$(1, 1)$$, $$(2, 2)$$ and $$(-1, -1)$$ are the same eigen-direction; libraries return unit-length ones with an arbitrary sign.

## Powers of a matrix

What happens if you apply the same matrix many times? Take the example matrix $$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$ and the vector $$(1, 0)$$, and ask for $$A^{10}(1, 0)$$. Doing ten multiplications is slow. Eigenvectors give a shortcut.

1. Split the vector into eigenvectors: $$(1, 0) = \tfrac12 (1, 1) + \tfrac12 (1, -1)$$.
2. Apply $$A$$ once. Each part is only multiplied by its eigenvalue, 3 or 1: $$A(1, 0) = \tfrac12 \cdot 3\,(1, 1) + \tfrac12 \cdot 1\,(1, -1) = (2, 1)$$.
3. Apply it ten times. Each part is multiplied by its eigenvalue ten times: $$A^{10}(1, 0) = \tfrac12 \cdot 3^{10} (1, 1) + \tfrac12 (1, -1) = (29525, 29524)$$.

The result points almost exactly along $$(1, 1)$$: the part with the largest eigenvalue has taken over. Repeating the multiplication to find that direction is called **power iteration**.

The same works for any $$n \times n$$ matrix $$A$$ that has $$n$$ linearly independent eigenvectors $$\mathbf{v}_1, \dots, \mathbf{v}_n$$. They form a basis, so any vector can be split as $$\mathbf{x} = c_1 \mathbf{v}_1 + \dots + c_n \mathbf{v}_n$$, and

$$
A\mathbf{x} = c_1 \lambda_1 \mathbf{v}_1 + \dots + c_n \lambda_n \mathbf{v}_n ,
\qquad
A^t\mathbf{x} = c_1 \lambda_1^t \mathbf{v}_1 + \dots + c_n \lambda_n^t \mathbf{v}_n .
$$

The same fact can be written with matrices. Put the eigenvectors in the columns of $$V$$ and the eigenvalues on the diagonal of $$\Lambda$$. Column $$i$$ of $$AV$$ is $$A\mathbf{v}_i$$, and column $$i$$ of $$V\Lambda$$ is $$\lambda_i \mathbf{v}_i$$. These are equal, so $$AV = V\Lambda$$, and multiplying by $$V^{-1}$$ on the right gives

$$
A = V \Lambda V^{-1}, \qquad A^t = V \Lambda^t V^{-1}
$$

(in $$A^t = V\Lambda V^{-1} V\Lambda V^{-1} \cdots$$ every inner $$V^{-1}V$$ cancels). Read right to left: $$V^{-1}$$ finds the coordinates $$c_i$$, $$\Lambda^t$$ scales each one, $$V$$ assembles the result.

This is why eigenvalues matter for [[Recurrent Neural Networks]], which multiply by the same weight matrix at every step, and for very deep networks. After $$t$$ steps each part has been multiplied by $$\lambda_i^t$$:

- If $$\lvert \lambda_i \rvert > 1$$, the part explodes: $$1.1^{50} \approx 117$$.
- If $$\lvert \lambda_i \rvert < 1$$, it dies out: $$0.9^{50} \approx 0.005$$.

Gradients passing back through the steps scale in the same way. These are the exploding and vanishing gradients of recurrent networks.

## Symmetric matrices

For a **symmetric** matrix ($$A = A^\top$$, e.g. a covariance matrix or a Hessian) things are simpler: the eigenvalues are real and the eigenvectors can be chosen orthonormal. Then $$V$$ is an orthogonal matrix $$Q$$, its inverse is just $$Q^\top$$, and

$$
A = Q \Lambda Q^\top ,
$$

with the eigenvectors as the columns of $$Q$$ and the eigenvalues on the diagonal of $$\Lambda$$. Read right to left: rotate into the eigenvector axes, stretch each axis by its $$\lambda$$, rotate back. Geometrically, a symmetric matrix is a pure stretch along perpendicular axes, with no rotation or shear mixed in. That is why it turns the unit circle into an ellipse whose axes are its eigenvectors (Figure 1).

<details class="nb-more" markdown="1">
<summary markdown="span">Proof: why the eigenvectors are perpendicular and the eigenvalues real</summary>

**Why the eigenvectors are orthogonal.** Take two eigenvectors with different eigenvalues, $$A\mathbf{v}_1 = \lambda_1 \mathbf{v}_1$$ and $$A\mathbf{v}_2 = \lambda_2 \mathbf{v}_2$$. Compute the number $$\mathbf{v}_1^\top A \mathbf{v}_2$$ in two ways. Letting $$A$$ act to the right:

$$
\mathbf{v}_1^\top (A \mathbf{v}_2) = \lambda_2\, \mathbf{v}_1^\top \mathbf{v}_2 .
$$

Letting it act to the left, using $$A^\top = A$$:

$$
\mathbf{v}_1^\top A \mathbf{v}_2 = (A^\top \mathbf{v}_1)^\top \mathbf{v}_2 = (A \mathbf{v}_1)^\top \mathbf{v}_2 = \lambda_1\, \mathbf{v}_1^\top \mathbf{v}_2 .
$$

Subtract: $$(\lambda_1 - \lambda_2)\, \mathbf{v}_1^\top \mathbf{v}_2 = 0$$. Since $$\lambda_1 \ne \lambda_2$$, the dot product $$\mathbf{v}_1^\top \mathbf{v}_2$$ must be 0. Symmetry was the only thing used: it lets $$A$$ "move across" the dot product. (When an eigenvalue repeats, its eigenvectors fill a whole plane or higher-dimensional subspace, and you can pick an orthonormal basis inside it, so the conclusion still holds. This is the **spectral theorem**.)

**Why the eigenvalues are real.** Allow, for a moment, a complex eigenvector: $$A\mathbf{v} = \lambda\mathbf{v}$$. Multiply on the left by the conjugate transpose $$\bar{\mathbf{v}}^\top$$:

$$
\bar{\mathbf{v}}^\top A \mathbf{v} = \lambda\, \bar{\mathbf{v}}^\top \mathbf{v} = \lambda \lVert \mathbf{v} \rVert^2 .
$$

For real symmetric $$A$$ the left side equals its own complex conjugate (conjugating gives $$\mathbf{v}^\top A \bar{\mathbf{v}}$$, a single number, which equals its transpose $$\bar{\mathbf{v}}^\top A^\top \mathbf{v} = \bar{\mathbf{v}}^\top A \mathbf{v}$$), so it is real. And $$\lVert \mathbf{v} \rVert^2 > 0$$ is real. Hence $$\lambda$$ is real. A rotation, which is not symmetric, is the standard example that fails this (see [Finding them](#the-characteristic-equation)).

</details>

For non-symmetric matrices, eigenvectors need not be orthogonal (and may not exist, as above). The [[Singular Value Decomposition]] generalizes the idea to any rectangular matrix and always gives orthogonal directions.

## Quadratic forms and the largest eigenvalue

Two later ideas ask the same question about a symmetric matrix: for a unit direction $$\mathbf{u}$$, how big is the number $$\mathbf{u}^\top A \mathbf{u}$$? In [[PCA]], $$A$$ is the covariance matrix and $$\mathbf{u}^\top A \mathbf{u}$$ is the variance of the data along $$\mathbf{u}$$. For a loss, $$A$$ is the [[Hessian]] and $$\mathbf{u}^\top A \mathbf{u}$$ is the curvature along $$\mathbf{u}$$.

Start with an example. Take $$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$, with eigenvalues 3 along $$(1, 1)$$ and 1 along $$(1, -1)$$.

- Along the first eigenvector, $$\mathbf{u} = (1, 1)/\sqrt2$$, the number is 3, the first eigenvalue.
- Along the second, $$\mathbf{u} = (1, -1)/\sqrt2$$, it is 1, the second eigenvalue.
- Along $$\mathbf{u} = (1, 0)$$, halfway between the two, it is 2, which is the average $$3 \cdot \tfrac12 + 1 \cdot \tfrac12$$.

This holds in general. A direction $$\mathbf{u}$$ lies partly along each eigenvector, and $$\mathbf{u}^\top A \mathbf{u}$$ averages the eigenvalues with those shares as weights.

To see why, write $$\mathbf{y} = Q^\top \mathbf{u}$$ (the coordinates of $$\mathbf{u}$$ along the orthonormal eigenvectors; still $$\lVert \mathbf{y} \rVert = 1$$, because a rotation keeps lengths). Then

$$
\mathbf{u}^\top A \mathbf{u} = \mathbf{u}^\top Q \Lambda Q^\top \mathbf{u} = \mathbf{y}^\top \Lambda \mathbf{y} = \lambda_1 y_1^2 + \dots + \lambda_n y_n^2 .
$$

The weights $$y_i^2$$ are non-negative and sum to 1, so $$\mathbf{u}^\top A \mathbf{u}$$ is a **weighted average of the eigenvalues**.

What follows from $$\mathbf{u}^\top A \mathbf{u}$$ being an average:

- It always lies between $$\lambda_{\min}$$ and $$\lambda_{\max}$$, and it reaches $$\lambda_{\max}$$ exactly when $$\mathbf{u}$$ is the top eigenvector. So "the direction of maximum variance" in PCA is the top eigenvector of the covariance, and the variance it captures is $$\lambda_{\max}$$.
- If every $$\lambda_i > 0$$, then $$\mathbf{u}^\top A \mathbf{u} > 0$$ in every direction: $$A$$ is **positive definite**, and the function $$\mathbf{x}^\top A \mathbf{x}$$ is a bowl. Mixed signs give a saddle: up in some directions, down in others. This is the second-derivative test of [[Jacobian, Hessian and Matrix Calculus]].
- If $$\lambda_{\max}$$ is much larger than $$\lambda_{\min} > 0$$, the bowl is a narrow valley, steep across and nearly flat along. This makes [[Gradient Descent]] zig-zag. The ratio $$\lambda_{\max} / \lambda_{\min}$$ is called the condition number.
- A twice-differentiable function is [[Convexity|convex]] exactly when its Hessian has no negative eigenvalues anywhere, so that it never curves downward.

Figure 2 shows on real covariance matrices that the eigenvectors are the axes of the data and that the variance stays between the two eigenvalues. Its last panel shows the power iteration from [Powers of a matrix](#powers-of-a-matrix).

<figure class="nb-fig">
<img src="/assets/img/notebook/eigenvalues-covariance.png" alt="Three panels. a: scatter of standardized flipper length against body mass for 342 penguins, a cloud stretched along the diagonal, with a grey ellipse, a long orange arrow v₁ along the diagonal (λ₁ = 1.88) and a short green arrow v₂ perpendicular to it (λ₂ = 0.13). b: the variance of the data along a unit direction u plotted against the direction's angle from −90 to 90 degrees; a black curve and blue measured dots rise and fall between a green dashed line at 0.13 (reached at −45 degrees) and an orange dashed line at 1.88 (reached at 45 degrees). c: on a log scale, the angle between the power-iteration vector and the top eigenvector of the wine correlation matrix falls from about 65 degrees to 0.00001 degrees in 25 steps, along a straight dashed line of slope 0.53 per step." loading="lazy">
<figcaption>Figure 2. Eigenvectors of real data. (a) The eigenvectors of the covariance matrix are the axes of the penguin cloud. (b) The variance along each direction (dots) stays between the two eigenvalues and touches them at the eigenvectors. (c) Multiplying again and again by the same matrix turns any start toward the top eigenvector. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: (a, b) Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0; (c) Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn). Figure drawn for this notebook.</span></figcaption>
</figure>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Find the eigenvalues and eigenvectors of $$A = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$$, and check them against the trace and determinant.</summary>

$$\det(A - \lambda I) = (4 - \lambda)(3 - \lambda) - 2 = \lambda^2 - 7\lambda + 10 = (\lambda - 5)(\lambda - 2)$$, so $$\lambda = 5$$ and $$\lambda = 2$$. For 5: $$-v_1 + v_2 = 0$$ gives $$(1, 1)$$; for 2: $$2v_1 + v_2 = 0$$ gives $$(1, -2)$$, and indeed $$A(1, -2) = (2, -4)$$. Trace $$7 = 5 + 2$$ and determinant $$12 - 2 = 10 = 5 \cdot 2$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A recurrent network multiplies by the same matrix at every step, and that matrix has eigenvalues 1.1 and 0.9. Roughly what happens to the two eigen-components after 50 steps?</summary>

They are multiplied by $$1.1^{50} \approx 117$$ and $$0.9^{50} \approx 0.005$$. The first explodes, the second vanishes, and the largest eigenvalue's direction dominates: eigenvalues only slightly away from 1 are already enough for exploding and vanishing gradients (see [Powers of a matrix](#powers-of-a-matrix)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A textbook gives the eigenvector $$(1, 1)/\sqrt2$$, but your library returns $$(-0.707, -0.707)$$. Is something wrong?</summary>

No. Eigenvectors are defined only up to scale, and $$A(-\mathbf{v}) = \lambda(-\mathbf{v})$$ whenever $$A\mathbf{v} = \lambda\mathbf{v}$$. Libraries return unit vectors with an arbitrary sign, so code should never depend on that sign.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a 2-D rotation by 90° have no real eigenvectors, although every symmetric matrix has a full set?</summary>

An eigenvector must stay on its own line, and a 90° rotation moves every direction off its line; its eigenvalues are the complex numbers $$\pm i$$. Symmetry is what guarantees real eigenvalues and orthogonal eigenvectors, and a rotation is not symmetric.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A covariance matrix has eigenvalues 5, 2 and 0.5. What range can the variance of the data along a unit direction take, and what is it for a direction that lies halfway between the first two eigenvectors?</summary>

The variance $$\mathbf{u}^\top \Sigma \mathbf{u}$$ is a weighted average of the eigenvalues, so it lies between 0.5 and 5. Halfway between the first two eigenvectors the weights are $$y^2 = (\tfrac12, \tfrac12, 0)$$, so the variance is $$\tfrac12 \cdot 5 + \tfrac12 \cdot 2 = 3.5$$.

</details>

## Learn more

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 14, "Eigenvectors and eigenvalues" (and chapter 13, "Change of basis", just before it).
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 4 (Matrix Decompositions), sections on eigenvalues/eigenvectors and eigendecomposition.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, section 2.7 (Eigendecomposition).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chapter 6, "Eigenvalues and Eigenvectors".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Eigenvectors of real covariance matrices. (a) Flipper length and body mass of 342 Palmer penguins, standardized, have covariance matrix Σ ≈ \[1 0.87; 0.87 1\]. Like A = \[2 1; 1 2\] in Figure 1, it has eigenvectors (1, 1)/√2 and (1, −1)/√2, here with eigenvalues λ₁ = 1.88 and λ₂ = 0.13, that is 1 ± 0.87 up to rounding. (They add up to the trace, 2.01. It is not exactly 2 because the features were standardized with n while the covariance divides by n − 1.) The eigenvectors are the axes of the cloud.

(b) The variance of the data projected on a unit vector u, measured in 19 directions (dots), equals the quadratic form uᵀΣu (curve). As a weighted average of the eigenvalues it never leaves the band \[λ₂, λ₁\], and it touches the edges exactly at the eigenvectors, ±45°. This is why the first principal component is the top eigenvector.

(c) Power iteration on the 13 × 13 correlation matrix of the wine data, starting from the all-ones direction. Each multiplication shrinks the other components, relative to the top one, to at most λ₂/λ₁ = 2.50/4.71 = 0.53 of their size, so the angle to the top eigenvector falls from 65° to 10⁻⁵° in 25 steps.

</div>
