---
title: Singular Value Decomposition
status: seed
updated: 2026-12-05
order: 6
tags: [linear-algebra]
aliases: [SVD]
---
> **Why it matters.** Every matrix — even a rectangular one — is a rotation, a stretch along perpendicular axes, and another rotation. The SVD finds those axes, which gives PCA, the best low-rank approximation of a matrix, and the pseudo-inverse used in least squares.

**Builds on:** [[Eigenvalues and Eigenvectors]] · [[Span, Basis and Rank]]<br>**Leads to:** [[PCA]] · [[Linear Regression]] · [[Embeddings]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Statement: $$A = U \Sigma V^\top$$ with orthonormal $$U, V$$ and nonnegative singular values on the diagonal of $$\Sigma$$; geometric reading (rotate, stretch, rotate).
- Link to eigenvalues: singular values are square roots of the eigenvalues of $$A^\top A$$.
- Rank = number of nonzero singular values; Eckart–Young: keeping the top $$k$$ gives the best rank-$$k$$ approximation.
- Example idea: SVD of a small 2×2 matrix by hand; compressing a grayscale image with $$k = 5, 20, 50$$.
- ML uses: PCA via SVD of the centered data matrix, pseudo-inverse for least squares, low-rank factorization of embedding/weight matrices.
- Figure idea: unit circle → ellipse with the singular vectors as its axes.

## Learn more
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 4 (Matrix Decompositions), the sections on singular value decomposition and matrix approximation.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, section 2.8 (Singular Value Decomposition) and 2.9 (Moore–Penrose pseudoinverse).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): the chapter on the singular value decomposition.
