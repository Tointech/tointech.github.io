---
title: Support Vector Machines
status: seed
updated: 2026-12-05
order: 5
tags: [supervised, classification]
aliases: [SVM]
---
> **Why it matters.** Among all lines that separate two classes, the SVM picks the one with the widest margin, which tends to generalize well; with the kernel trick it draws non-linear boundaries while still solving a convex problem. It was the state of the art before deep learning and is still the cleanest example of margins, duality and kernels.

**Builds on:** [[Logistic Regression]] · [[Dot Product and Norms]] · [[Loss Functions]] · [[Euclidean Distance]] · [[Lagrange Multipliers]]<br>**Leads to:** [[Convexity]] · [[Neural Networks]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Hard margin: maximize $$2 / \lVert w \rVert$$ subject to $$y_i (w^\top x_i + b) \ge 1$$; support vectors are the points on the margin.
- Soft margin: hinge loss $$\max(0, 1 - y_i(w^\top x_i + b))$$ plus $$\lambda \lVert w \rVert^2$$; compare with the logistic loss.
- Figure: separable 2D data, the max-margin line, the two margin lines, circled support vectors.
- Dual problem and the kernel trick: only dot products $$x_i^\top x_j$$ appear, so replace them by $$K(x_i, x_j)$$ (polynomial, RBF).
- Worked example: margin width for a given $$w$$; which points are support vectors.

## Learn more
- [CS229 main lecture notes](https://cs229.stanford.edu/): the chapters on kernel methods and support vector machines.
- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 12 "Classification with Support Vector Machines".
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 9 "Support Vector Machines".
