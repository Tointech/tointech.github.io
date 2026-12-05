---
title: Jacobian and Hessian
status: seed
updated: 2026-12-05
order: 4
tags: [calculus]
aliases: [Jacobian, Hessian]
---
> **Why it matters.** The Jacobian is the derivative of a vector-valued function (a whole layer), so backpropagation is a chain of Jacobian products; the Hessian is the curvature of the loss, which explains why training is fast in some directions and painfully slow in others.

**Builds on:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Matrices]] · [[Eigenvalues and Eigenvectors]]<br>**Leads to:** [[Taylor Series]] · [[Matrix Calculus]] · [[Backpropagation]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Jacobian of $$f: \mathbb{R}^n \to \mathbb{R}^m$$: the $$m \times n$$ matrix of partials $$\partial f_i / \partial x_j$$; examples: linear layer ($$J = W$$), element-wise ReLU (diagonal 0/1 matrix).
- Vector chain rule as a Jacobian product; vector–Jacobian products are what backprop actually computes (never the full matrix).
- Hessian: matrix of second partials of a scalar loss; symmetric; example $$f = x^2 + 3y^2$$ has Hessian diag(2, 6).
- Eigenvalues of the Hessian = curvatures; condition number and zig-zagging gradient descent; saddle points (mixed signs).
- Newton's method in one line: step $$-H^{-1}\nabla f$$; why it is too expensive for large networks.
- Figure idea: a saddle $$x^2 - y^2$$ and a bowl, with the Hessian eigen-directions drawn on the contours.

## Learn more
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5, sections on gradients of vector-valued functions (Jacobian) and higher-order derivatives.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3.1 (Beyond the Gradient: Jacobian and Hessian Matrices).
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): "Linear algebra and calculus refresher", matrix calculus part.
