---
title: Convexity
status: seed
updated: 2026-12-05
order: 4
tags: [optimization]
aliases: [Convex]
---
> **Why it matters.** For a convex loss every local minimum is a global minimum, so [[Gradient Descent]] provably finds the best answer. Linear and logistic regression are convex; neural networks are not, and knowing the difference explains which guarantees you can and cannot count on.

**Builds on:** [[Gradient Descent]] · [[Hessian]] · [[Eigenvalues]] · [[Linear Regression]] · [[Logistic Regression]]<br>**Leads to:** [[Neural Networks]] · [[Backpropagation]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Convex sets and convex functions: the chord lies above the graph, $$f(\lambda x + (1-\lambda) y) \le \lambda f(x) + (1-\lambda) f(y)$$.
- Equivalent tests: first-order (the tangent plane is a global under-estimator) and second-order (the [[Hessian]] is positive semidefinite, all eigenvalues $$\ge 0$$).
- Why local = global, and what strong convexity and smoothness buy: linear convergence of GD at a rate set by the condition number.
- Examples: squared loss in [[Linear Regression]], cross-entropy in [[Logistic Regression]], hinge loss in [[SVM]]; operations that preserve convexity (sums, max, affine maps).
- Non-convexity of [[Neural Networks]]: permutation symmetry of hidden units, saddle points, why SGD works anyway.
- Figure idea: a convex 1-D function with a chord above it next to a non-convex one with two local minima.

## Learn more
- [EE364a Convex Optimization](https://web.stanford.edu/class/ee364a/) and [Boyd & Vandenberghe's book](https://web.stanford.edu/~boyd/cvxbook/): ch. 2 (Convex sets) and ch. 3 (Convex functions).
- [Mathematics for Machine Learning](https://mml-book.github.io/): ch. 7 (Continuous Optimization), section 7.3 on convex optimization.
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 8 (Optimization for Training Deep Models) on local minima, saddle points and non-convexity.
