---
title: Eigenvalues and Eigenvectors
updated: 2027-01-02
order: 6
tags: [linear-algebra]
aliases: [Eigenvalues, Eigenvectors]
---

> **Why it matters.** A matrix usually turns and stretches different vectors in different ways. But many matrices have a few special directions in which they only multiply by a number. These directions tell you a lot. [[PCA]] uses them to find the directions in which data vary most. They show why training can be slow when a loss is steep in one direction and nearly flat in another. And they predict what happens when a network multiplies by the same matrix again and again: whether the numbers grow without limit or shrink to zero.

**Builds on:** [[Matrices]] · [[Span, Basis and Rank]]<br>**Leads to:** [[Singular Value Decomposition]] · [[PCA]] · [[Jacobian, Hessian and Matrix Calculus]] · [[Convexity]]
{: .nb-path}

## Directions that only get stretched

Apply a matrix to every vector in the plane. Most vectors are turned: they no longer point along the line they were on. A few special vectors stay on their own line, and the matrix only makes them longer or shorter, or flips them to point the opposite way. For example, $$\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$ sends $$(1, 0)$$ to $$(2, 1)$$, which is a new direction. But it sends $$(1, 1)$$ to $$(3, 3)$$, which is 3 times the same vector. Such a vector is called an **eigenvector** ("own vector"), and the factor, here 3, is its **eigenvalue**.

If you use the eigenvectors as the axes, the matrix becomes easy to describe. The one above stretches by 3 along one axis and by 1 along the other, which means that it changes nothing there.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/eigenvalues.svg" alt="" width="120" height="84">
<div markdown="1">

**Looking for a special arrow.** Turn an arrow x slowly through all directions and compare it with Ax, the place where the matrix sends it. How many special directions does this matrix have?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="eigen-spin" data-config='{"m":[[2,1],[1,2]]}'></div>
<figcaption>Press Play. The blue arrow x turns; the orange arrow is Ax for the matrix above, A = [2 1; 1 2], with rows (2, 1) and (1, 2). Twice during the half turn, both arrows lie on the same line (green).</figcaption>
</figure>

What to notice:

- **Almost every arrow is turned off its line.** The orange arrow points somewhere else.
- **Two directions are special.** At 45°, along (1, 1), the arrow only gets 3 times longer. At 135°, along (−1, 1), it does not change at all.
- **Not every matrix has such directions.** Choose the 90° rotation: every arrow is turned by 90°, so none stays on its line.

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
<text class="ts" x="350" y="220">turned off its line</text>
</svg>
<figcaption>Figure 1. The matrix A = [2 1; 1 2] turns the circle of all vectors of length 1 (grey) into an ellipse (blue). Its eigenvectors (green) stay on their dashed lines: v₁ along (1, 1) becomes 3 times as long, v₂ along (1, −1) keeps its length. For this matrix the two lines are also the axes of the ellipse; the section on symmetric matrices explains why. Other vectors, such as e₁ = (1, 0) in orange, change direction.</figcaption>
</figure>

## The characteristic equation

In symbols, a vector $$\mathbf{v}$$ is an eigenvector of a square matrix $$A$$ with the eigenvalue $$\lambda$$ (lambda, a number) if

$$
A\mathbf{v} = \lambda \mathbf{v}.
$$

The zero vector is not counted as an eigenvector, because it solves this equation for every $$\lambda$$ and so tells us nothing.

How do you find $$\lambda$$ without trying every direction? Move everything to one side. The identity matrix $$I$$ changes nothing, so $$\lambda \mathbf{v}$$ is the same as $$\lambda I \mathbf{v}$$, and the equation becomes

$$
(A - \lambda I)\mathbf{v} = \mathbf{0}.
$$

So the matrix $$A - \lambda I$$, which is $$A$$ with $$\lambda$$ subtracted from each number on the diagonal, sends the nonzero vector $$\mathbf{v}$$ to zero. It also sends $$\mathbf{0}$$ to zero. Two different inputs give the same output, so this matrix has no inverse. A square matrix has no inverse exactly when its determinant is 0 ([[Matrices]]). Therefore

$$
\det(A - \lambda I) = 0 \quad (\text{the characteristic equation}).
$$

This equation contains only $$\lambda$$; the unknown $$\mathbf{v}$$ is gone. So solve it for $$\lambda$$ first. Then put each $$\lambda$$ back into $$(A - \lambda I)\mathbf{v} = \mathbf{0}$$ and solve for $$\mathbf{v}$$.

Two checks help to find mistakes. The eigenvalues add up to the sum of the numbers on the diagonal of $$A$$, called the **trace**. And multiplied together they give the **determinant** of $$A$$.

### The matrix of Figure 1 by hand

Let $$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$.

1. Characteristic equation. Subtracting $$\lambda$$ on the diagonal gives $$\begin{bmatrix} 2 - \lambda & 1 \\ 1 & 2 - \lambda \end{bmatrix}$$, and its determinant is $$(2 - \lambda)(2 - \lambda) - 1 \cdot 1 = \lambda^2 - 4\lambda + 3 = (\lambda - 1)(\lambda - 3)$$. This is 0 for $$\lambda_1 = 3$$ and $$\lambda_2 = 1$$.
2. Checks: trace $$= 2 + 2 = 4 = 3 + 1$$ and $$\det A = 4 - 1 = 3 = 3 \cdot 1$$. ✓
3. Eigenvector for $$\lambda = 3$$: the matrix $$A - 3I = \begin{bmatrix} -1 & 1 \\ 1 & -1 \end{bmatrix}$$ must send $$\mathbf{v} = (v_1, v_2)$$ to zero. Both rows say $$v_1 = v_2$$, so we can take $$\mathbf{v}_1 = (1, 1)$$. Check: $$A(1, 1) = (3, 3) = 3\,(1, 1)$$. ✓
4. Eigenvector for $$\lambda = 1$$: now $$A - I = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$$, and both rows say $$v_1 + v_2 = 0$$, so we can take $$\mathbf{v}_2 = (1, -1)$$. Check: $$A(1, -1) = (1, -1)$$. ✓
5. Not an eigenvector: $$A(1, 0) = (2, 1)$$, which is not a multiple of $$(1, 0)$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="matrix-transform" data-config='{"m":[[2,1],[1,2]],"show_eigen":true}'></div>
<figcaption>Press Play. For A = [2 1; 1 2], the green dashed lines are the directions of the eigenvectors, (1, 1) and (1, −1). Along them A only stretches, by λ = 3 and λ = 1. Change an entry and watch the lines turn. The two eigenvalues always add up to the trace and multiply to det A. For the rotation there are no green lines, and for the shear there is only one.</figcaption>
</figure>

### Missing and ambiguous eigenvectors

- **Some matrices have no real eigenvectors.** A 90° rotation turns every vector off its line. Its characteristic equation is $$\lambda^2 + 1 = 0$$, which no real number solves. Its solutions are the complex numbers $$\pm i$$, where $$i$$ is defined by $$i^2 = -1$$.
- **Some have fewer directions than expected.** The shear $$\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$$ has the characteristic equation $$(1 - \lambda)^2 = 0$$, so 1 is its only eigenvalue. It counts twice in the two checks above: the trace is $$1 + 1 = 2$$ and the determinant is $$1 \cdot 1 = 1$$. But only the vectors along $$(1, 0)$$ stay on their line. You can choose both matrices in the figure above.
- **The length and sign of an eigenvector are not fixed.** $$(1, 1)$$, $$(2, 2)$$ and $$(-1, -1)$$ lie on the same line, and $$A$$ multiplies each of them by 3. Software usually returns the one with length 1, and its sign can be either.

## Powers of a matrix

What happens if you apply the same matrix many times? Take $$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$ and the vector $$(1, 0)$$, and apply $$A$$ ten times. This is written $$A^{10}(1, 0)$$. Instead of doing ten multiplications, use the eigenvectors $$(1, 1)$$ and $$(1, -1)$$.

1. Write the vector as a combination of the eigenvectors: $$(1, 0) = \tfrac12 (1, 1) + \tfrac12 (1, -1)$$. In the second entry, $$\tfrac12 - \tfrac12 = 0$$.
2. Apply $$A$$ once. Each part is only multiplied by its eigenvalue, 3 or 1: $$A(1, 0) = \tfrac12 \cdot 3\,(1, 1) + \tfrac12 \cdot 1\,(1, -1) = (2, 1)$$.
3. Apply it ten times. The first part is multiplied by 3 ten times, which gives $$3^{10} = 59049$$, and the second by 1 ten times: $$A^{10}(1, 0) = \tfrac12 \cdot 3^{10} (1, 1) + \tfrac12 (1, -1) = (29525, 29524)$$.

The two entries are almost equal, so the result points almost exactly along $$(1, 1)$$. The part with the larger eigenvalue has grown 59049 times, while the other has stayed the same. So multiplying again and again turns almost any starting vector toward the eigenvector whose eigenvalue has the largest absolute value. Computers use this to find that eigenvector; the method is called **power iteration**.

The same works for any $$n \times n$$ matrix $$A$$ that has $$n$$ linearly independent eigenvectors $$\mathbf{v}_1, \dots, \mathbf{v}_n$$, with the eigenvalues $$\lambda_1, \dots, \lambda_n$$. They form a basis ([[Span, Basis and Rank]]), so any vector can be written as $$\mathbf{x} = c_1 \mathbf{v}_1 + \dots + c_n \mathbf{v}_n$$. Applying $$A$$ once, and then $$t$$ times, gives

$$
A\mathbf{x} = c_1 \lambda_1 \mathbf{v}_1 + \dots + c_n \lambda_n \mathbf{v}_n ,
\qquad
A^t\mathbf{x} = c_1 \lambda_1^t \mathbf{v}_1 + \dots + c_n \lambda_n^t \mathbf{v}_n .
$$

The same fact can be written with matrices. Put the eigenvectors in the columns of a matrix $$V$$. Put the eigenvalues on the diagonal of a matrix $$\Lambda$$ (capital lambda), with zeros everywhere else. Column $$i$$ of $$AV$$ is $$A\mathbf{v}_i$$, and column $$i$$ of $$V\Lambda$$ is $$\lambda_i \mathbf{v}_i$$. These are equal, so $$AV = V\Lambda$$. Multiplying by $$V^{-1}$$ on the right gives the first formula:

$$
A = V \Lambda V^{-1}, \qquad A^t = V \Lambda^t V^{-1}
$$

The second formula follows because in $$A^t = V\Lambda V^{-1} V\Lambda V^{-1} \cdots$$ every $$V^{-1}V$$ in the middle is the identity and drops out. Applied to a vector, the matrix on the right acts first. So $$V^{-1}$$ finds the coordinates $$c_i$$ of the vector, $$\Lambda^t$$ multiplies each by $$\lambda_i^t$$, and $$V$$ puts the vector together again. This is the calculation from the example.

This matters for [[Recurrent Neural Networks]]. They read a text or another sequence step by step, and multiply by the same weight matrix at every step. After $$t$$ steps, each part has been multiplied by $$\lambda_i^t$$:

- If $$\lvert \lambda_i \rvert > 1$$, the part grows quickly. With $$\lambda_i = 1.1$$ and 50 steps, the factor is $$1.1^{50} \approx 117$$.
- If $$\lvert \lambda_i \rvert < 1$$, it shrinks toward 0. With $$\lambda_i = 0.9$$, the factor is $$0.9^{50} \approx 0.005$$.

Training such a network uses **gradients**, numbers that say how each weight should change. They are computed by going back through the steps, and are multiplied by the matrix (transposed) each time, so they grow or shrink in the same way. This is called the problem of exploding and vanishing gradients.

## Symmetric matrices

A matrix is **symmetric** if it equals its own transpose, $$A = A^\top$$, so that the number in row $$i$$, column $$j$$ is the same as in row $$j$$, column $$i$$. Our example $$\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$ is symmetric. Such matrices have neither of the two problems from [Missing and ambiguous eigenvectors](#missing-and-ambiguous-eigenvectors), no real eigenvectors or too few of them: all eigenvalues are real numbers, and you can always choose eigenvectors that have length 1, are perpendicular to each other and form a basis, an orthonormal basis ([[Span, Basis and Rank]]). A matrix with such vectors as its columns is called **orthogonal** and is often written $$Q$$. Its inverse is its transpose, $$Q^{-1} = Q^\top$$. So the formula $$A = V \Lambda V^{-1}$$ becomes

$$
A = Q \Lambda Q^\top ,
$$

with the eigenvectors as the columns of $$Q$$ and the eigenvalues on the diagonal of $$\Lambda$$. The matrix on the right acts first. $$Q^\top$$ turns the eigenvectors onto the coordinate axes, $$\Lambda$$ stretches each axis by its eigenvalue, and $$Q$$ turns everything back. (One of the two turns can also include a reflection.) So a symmetric matrix only stretches, along perpendicular axes, and a negative eigenvalue also flips its axis. This is why the circle in Figure 1 becomes an ellipse whose axes are the eigenvectors.

<details class="nb-more" markdown="1">
<summary markdown="span">Proof: why the eigenvectors are perpendicular and the eigenvalues real</summary>

**Why the eigenvectors are orthogonal.** Take two eigenvectors with different eigenvalues, $$A\mathbf{v}_1 = \lambda_1 \mathbf{v}_1$$ and $$A\mathbf{v}_2 = \lambda_2 \mathbf{v}_2$$. Compute the number $$\mathbf{v}_1^\top A \mathbf{v}_2$$ in two ways. First multiply $$A$$ with the vector on its right:

$$
\mathbf{v}_1^\top (A \mathbf{v}_2) = \lambda_2\, \mathbf{v}_1^\top \mathbf{v}_2 .
$$

Now multiply it with the vector on its left. Here we use $$\mathbf{v}_1^\top A = (A^\top \mathbf{v}_1)^\top$$, the rule for the transpose of a product ([[Matrices]]), and then $$A^\top = A$$:

$$
\mathbf{v}_1^\top A \mathbf{v}_2 = (A^\top \mathbf{v}_1)^\top \mathbf{v}_2 = (A \mathbf{v}_1)^\top \mathbf{v}_2 = \lambda_1\, \mathbf{v}_1^\top \mathbf{v}_2 .
$$

Both results are the same number. Subtract them: $$(\lambda_1 - \lambda_2)\, \mathbf{v}_1^\top \mathbf{v}_2 = 0$$. Since $$\lambda_1 \ne \lambda_2$$, the dot product $$\mathbf{v}_1^\top \mathbf{v}_2$$ must be 0, so the vectors are perpendicular. If several independent eigenvectors share one eigenvalue, every combination of them is also an eigenvector, and you can choose perpendicular ones among these. That there are always enough eigenvectors to form a basis needs a longer proof. The full statement is called the **spectral theorem**.

**Why the eigenvalues are real.** Suppose $$\lambda$$ and the entries of $$\mathbf{v}$$ could be complex numbers, $$a + bi$$. The **conjugate** of such a number, written with a bar, is $$a - bi$$. A number that equals its conjugate has $$b = 0$$, so it is real. Multiply $$A\mathbf{v} = \lambda\mathbf{v}$$ on the left by $$\bar{\mathbf{v}}^\top$$, the conjugates of the entries of $$\mathbf{v}$$ written as a row:

$$
\bar{\mathbf{v}}^\top A \mathbf{v} = \lambda\, \bar{\mathbf{v}}^\top \mathbf{v} = \lambda \lVert \mathbf{v} \rVert^2 .
$$

Here $$\lVert \mathbf{v} \rVert^2$$ is the sum of the numbers $$(a + bi)(a - bi) = a^2 + b^2$$, so it is real and greater than 0. The left side is real too. Its conjugate is $$\mathbf{v}^\top A \bar{\mathbf{v}}$$, because $$A$$ is real. This is a single number, so it equals its own transpose, $$\bar{\mathbf{v}}^\top A^\top \mathbf{v}$$. And because $$A^\top = A$$, that is $$\bar{\mathbf{v}}^\top A \mathbf{v}$$, the number we started with. So $$\lambda$$ is one real number divided by another, and therefore real. For a rotation, $$A^\top$$ is not $$A$$, and the argument fails (see [The characteristic equation](#the-characteristic-equation)).

</details>

If a matrix is not symmetric, its eigenvectors need not be perpendicular, and there may be too few of them, as for the shear above. If it is not square, it has none at all, because the output has a different number of entries than the input. The [[Singular Value Decomposition]] finds perpendicular directions for every matrix.

## Quadratic forms and the largest eigenvalue

Two later notes ask the same question about a symmetric matrix $$A$$: for a vector $$\mathbf{u}$$ of length 1, how big is the number $$\mathbf{u}^\top A \mathbf{u}$$? To compute it, apply $$A$$ to $$\mathbf{u}$$ and take the dot product of the result with $$\mathbf{u}$$.

- In [[PCA]], $$A$$ is the **covariance matrix** of the data, a table of how much each feature varies and how much each pair of features varies together. Then $$\mathbf{u}^\top A \mathbf{u}$$ is the variance of the data in the direction $$\mathbf{u}$$, which says how widely the data spread in that direction.
- In training, $$A$$ is the [[Hessian]], the table of second derivatives of the loss. Then $$\mathbf{u}^\top A \mathbf{u}$$ is the curvature of the loss in the direction $$\mathbf{u}$$, which says how quickly its slope changes.

Start with an example. Take $$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$, with eigenvalues 3 along $$(1, 1)$$ and 1 along $$(1, -1)$$.

- Along the first eigenvector, $$\mathbf{u} = (1, 1)/\sqrt2$$, we have $$A\mathbf{u} = 3\mathbf{u}$$. The number is $$3\,\mathbf{u}^\top\mathbf{u} = 3$$, the first eigenvalue.
- Along the second, $$\mathbf{u} = (1, -1)/\sqrt2$$, we have $$A\mathbf{u} = \mathbf{u}$$, and the number is 1, the second eigenvalue.
- Along $$\mathbf{u} = (1, 0)$$, halfway between the two, $$A\mathbf{u} = (2, 1)$$ and the number is $$1 \cdot 2 + 0 \cdot 1 = 2$$. This is the average of the two eigenvalues, $$3 \cdot \tfrac12 + 1 \cdot \tfrac12$$.

In general, $$\mathbf{u}^\top A \mathbf{u}$$ is always an average of the eigenvalues. An eigenvalue counts more the closer $$\mathbf{u}$$ lies to its eigenvector.

To see why, let $$\mathbf{y} = Q^\top \mathbf{u}$$. Its entries $$y_1, \dots, y_n$$ are the coordinates of $$\mathbf{u}$$ along the orthonormal eigenvectors. Turning a vector does not change its length, so $$\mathbf{y}$$ also has length 1. Then

$$
\mathbf{u}^\top A \mathbf{u} = \mathbf{u}^\top Q \Lambda Q^\top \mathbf{u} = \mathbf{y}^\top \Lambda \mathbf{y} = \lambda_1 y_1^2 + \dots + \lambda_n y_n^2 .
$$

Squares are never negative, and $$y_1^2 + \dots + y_n^2 = \lVert \mathbf{y} \rVert^2 = 1$$. So the numbers $$y_i^2$$ are the weights of an average, and $$\mathbf{u}^\top A \mathbf{u}$$ is a **weighted average of the eigenvalues**. In the third case above, $$\mathbf{u} = (1, 0)$$ has the coordinates $$y_1 = y_2 = 1/\sqrt2$$, so both weights are $$\tfrac12$$.

An average lies between the smallest and the largest of its numbers. Four facts follow from this. Here $$\lambda_{\min}$$ and $$\lambda_{\max}$$ are the smallest and the largest eigenvalue.

- **Largest value.** $$\mathbf{u}^\top A \mathbf{u}$$ always lies between $$\lambda_{\min}$$ and $$\lambda_{\max}$$, and it reaches $$\lambda_{\max}$$ when $$\mathbf{u}$$ is an eigenvector for $$\lambda_{\max}$$, called the **top eigenvector**. So the direction in which data vary most, which PCA looks for, is the top eigenvector of the covariance matrix, and the variance in that direction is $$\lambda_{\max}$$.
- **Sign.** If all eigenvalues are positive, then $$\mathbf{u}^\top A \mathbf{u} > 0$$ in every direction. Such a matrix is called **positive definite**, and the graph of the function $$\mathbf{x}^\top A \mathbf{x}$$ is a bowl with its lowest point at $$\mathbf{0}$$. If some are positive and some negative, the graph rises from $$\mathbf{0}$$ in some directions and falls in others, like a saddle. [[Jacobian, Hessian and Matrix Calculus]] uses this to tell minima from other flat points.
- **Shape of the bowl.** If $$\lambda_{\max}$$ is much larger than $$\lambda_{\min} > 0$$, the bowl is a narrow valley: steep across and nearly flat along. [[Gradient Descent]], which always steps downhill, then jumps from one steep side to the other and moves only slowly along the valley. The ratio $$\lambda_{\max} / \lambda_{\min}$$ is called the **condition number**.
- **Convexity.** A function that has second derivatives is [[Convexity|convex]], which means that it never curves downward, exactly when its Hessian has no negative eigenvalue at any point.

Figure 2 shows this on real data. In panels a and b, the data are the flipper length and body mass of penguins. Panel c shows the power iteration from [Powers of a matrix](#powers-of-a-matrix).

<figure class="nb-fig">
<img src="/assets/img/notebook/eigenvalues-covariance.png" alt="Three panels. a: scatter of standardized flipper length against body mass for 342 penguins, a cloud stretched along the diagonal, with a grey ellipse, a long orange arrow v₁ along the diagonal (λ₁ = 1.88) and a short green arrow v₂ perpendicular to it (λ₂ = 0.13). b: the variance of the data along a unit direction u plotted against the direction's angle from −90 to 90 degrees; a black curve and blue measured dots rise and fall between a green dashed line at 0.13 (reached at −45 degrees) and an orange dashed line at 1.88 (reached at 45 degrees). c: on a log scale, the angle between the power-iteration vector and the top eigenvector of the wine correlation matrix falls from about 65 degrees to 0.00001 degrees in 25 steps, along a straight dashed line of slope 0.53 per step." loading="lazy">
<figcaption>Figure 2. Eigenvectors of real data. (a) Each dot is a penguin. The eigenvectors of the covariance matrix (arrows) point along the long and the short axis of the cloud. (b) The variance of the data in each direction (dots) stays between the two eigenvalues (dashed lines) and reaches them at the eigenvectors. (c) Power iteration with a 13 × 13 matrix from wine data: after each multiplication, the angle between the vector and the top eigenvector is smaller. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: (a, b) Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0; (c) Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn). Figure drawn for this notebook.</span></figcaption>
</figure>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Find the eigenvalues and eigenvectors of $$A = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$$, and check them against the trace and determinant.</summary>

Subtracting $$\lambda$$ on the diagonal and taking the determinant gives $$(4 - \lambda)(3 - \lambda) - 1 \cdot 2 = \lambda^2 - 7\lambda + 10 = (\lambda - 5)(\lambda - 2)$$, so $$\lambda = 5$$ and $$\lambda = 2$$.

For $$\lambda = 5$$, the first row of $$A - 5I$$ says $$-v_1 + v_2 = 0$$, which gives $$(1, 1)$$. Check: $$A(1, 1) = (5, 5)$$. For $$\lambda = 2$$, the first row of $$A - 2I$$ says $$2v_1 + v_2 = 0$$, which gives $$(1, -2)$$. Check: $$A(1, -2) = (2, -4)$$.

The trace is $$4 + 3 = 7 = 5 + 2$$, and the determinant is $$12 - 2 = 10 = 5 \cdot 2$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A recurrent network multiplies by the same matrix at every step, and that matrix has eigenvalues 1.1 and 0.9. Write the starting vector as a part along each of the two eigenvectors. Roughly what happens to these two parts after 50 steps?</summary>

They are multiplied by $$1.1^{50} \approx 117$$ and $$0.9^{50} \approx 0.005$$. The first part becomes more than 100 times as large and the second almost disappears, so the vector turns toward the first eigenvector. Eigenvalues that differ from 1 by only 0.1 are already enough for this (see [Powers of a matrix](#powers-of-a-matrix)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A textbook gives the eigenvector $$(1, 1)/\sqrt2$$, but your library returns $$(-0.707, -0.707)$$. Is something wrong?</summary>

No. $$1/\sqrt2 \approx 0.707$$, so the library returned the same vector with the opposite sign. If $$A\mathbf{v} = \lambda\mathbf{v}$$, then also $$A(-\mathbf{v}) = \lambda(-\mathbf{v})$$, so both are eigenvectors. Code should never depend on the sign that a library happens to return.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a rotation of the plane by 90° have no real eigenvectors, although every symmetric matrix has enough of them to form a basis?</summary>

An eigenvector must stay on its own line, and a 90° rotation turns every vector off its line. Its eigenvalues are the complex numbers $$\pm i$$. The guarantee of real eigenvalues and perpendicular eigenvectors holds only for symmetric matrices, and the rotation $$\begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$$ is not symmetric: it has −1 in one corner and 1 in the opposite one.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A covariance matrix has eigenvalues 5, 2 and 0.5. What range can the variance of the data along a unit direction take, and what is it for a direction that lies halfway between the first two eigenvectors?</summary>

The variance $$\mathbf{u}^\top \Sigma \mathbf{u}$$, where $$\Sigma$$ is the covariance matrix, is a weighted average of the eigenvalues, so it lies between 0.5 and 5. Halfway between the first two eigenvectors, $$\mathbf{u}$$ has equal coordinates along both and 0 along the third. The squares of the coordinates add up to 1, so they are $$\tfrac12, \tfrac12, 0$$, and the variance is $$\tfrac12 \cdot 5 + \tfrac12 \cdot 2 = 3.5$$.

</details>

## Learn more

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 14, "Eigenvectors and eigenvalues" (and chapter 13, "Change of basis", just before it).
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 4 (Matrix Decompositions), sections on eigenvalues/eigenvectors and eigendecomposition.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, section 2.7 (Eigendecomposition).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chapter 6, "Eigenvalues and Eigenvectors".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Eigenvectors of real covariance matrices. (a) Flipper length and body mass of 342 Palmer penguins were standardized, so that both have mean 0 and the same spread. Their covariance matrix is Σ ≈ \[1 0.87; 0.87 1\]. Like A = \[2 1; 1 2\] in Figure 1, it has eigenvectors (1, 1)/√2 and (1, −1)/√2, here with eigenvalues λ₁ = 1.88 and λ₂ = 0.13, that is 1 ± 0.87 up to rounding. (They add up to the trace, 2.01. It is not exactly 2 because the features were standardized with n while the covariance divides by n − 1.) The eigenvectors point along the axes of the cloud.

(b) For 19 directions u, each penguin is projected onto u (its dot product with u), and the variance of these numbers is plotted (dots). It equals uᵀΣu (curve). As a weighted average of the eigenvalues, it never leaves the band from λ₂ to λ₁, and it touches the edges exactly at the eigenvectors, at ±45°. PCA calls the top eigenvector the first principal component.

(c) Power iteration with the 13 × 13 correlation matrix of the wine data, which is the covariance matrix of the 13 standardized measurements. The starting vector has 1 in every entry. Its two largest eigenvalues are 4.71 and 2.50. Each multiplication therefore shrinks the other parts, compared with the part along the top eigenvector, to at most λ₂/λ₁ = 2.50/4.71 = 0.53 of their size, so the angle to the top eigenvector falls from 65° to 10⁻⁵° in 25 steps.

</div>
