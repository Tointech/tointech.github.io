---
title: Span, Basis and Rank
status: seed
updated: 2026-12-05
order: 4
tags: [linear-algebra]
aliases: [Rank, Basis, Linear Independence]
---
> **Why it matters.** Rank tells you how many truly independent directions a matrix (or a dataset) has — why low-rank tricks compress models, and why some regression problems have no unique answer.

**Builds on:** [[Vectors]] · [[Matrices]]<br>**Leads to:** [[Eigenvalues and Eigenvectors]] · [[Singular Value Decomposition]] · [[PCA]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Span: all linear combinations of a set of vectors; picture two vectors in 3-D spanning a plane.
- Linear independence: no vector is a combination of the others; example (1, 0), (0, 1), (1, 1) is dependent.
- Basis and dimension: a minimal spanning set; coordinates depend on the basis (change of basis).
- Rank = number of independent columns = dimension of the column space; rank-nullity theorem in words.
- ML angle: rank-deficient $$X^\top X$$ in [[Linear Regression]] (collinear features); low-rank weight updates.
- Figure idea: two vectors spanning a plane vs. two parallel vectors spanning only a line.

## Learn more
- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 2 "Linear combinations, span, and basis vectors" and chapter 7 "Inverse matrices, column space and null space".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 2, sections 2.5 (linear independence) and 2.6 (basis and rank).
- [Linear Algebra Done Right (Axler)](https://linear.axler.net/): chapter 2, "Finite-Dimensional Vector Spaces".
