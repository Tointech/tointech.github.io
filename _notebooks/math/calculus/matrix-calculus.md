---
title: Matrix Calculus
status: seed
updated: 2026-12-05
order: 6
tags: [calculus, linear-algebra]
---
> **Why it matters.** Models are written with vectors and matrices, so their gradients are too: the gradient of a loss with respect to a weight matrix is itself a matrix of the same shape. A handful of identities and one bookkeeping trick let you derive these gradients by hand, which is how the normal equations of linear regression and the update rules of backpropagation are obtained.

**Builds on:** [[Partial Derivatives and Gradients]] · [[Jacobian and Hessian]] · [[Chain Rule]] · [[Matrices]]<br>**Leads to:** [[Linear Regression]] · [[Neural Networks]] · [[Backpropagation]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Layout convention: for a scalar loss $$L$$ and a matrix $$W \in \mathbb{R}^{m \times n}$$, $$\partial L / \partial W$$ is also $$m \times n$$; checking shapes catches most mistakes.
- The core identities: $$\nabla_x (a^\top x) = a$$, $$\nabla_x (x^\top A x) = (A + A^\top) x$$, $$\nabla_x \lVert x \rVert^2 = 2x$$.
- The differential trick: write $$dL = \mathrm{tr}(G^\top dW)$$, then $$G$$ is the gradient; it turns matrix derivatives into algebra.
- Worked example idea: $$\nabla_w \lVert Xw - y \rVert^2 = 2 X^\top (Xw - y)$$, set to zero to get the normal equations $$X^\top X w = X^\top y$$.
- A linear layer $$y = Wx$$ inside a network: $$\partial L / \partial W = \delta\, x^\top$$ and $$\partial L / \partial x = W^\top \delta$$ with $$\delta = \partial L / \partial y$$, the two matmuls of every backward pass.
- Figure idea: the shapes of $$\delta$$ ($$m \times 1$$), $$x^\top$$ ($$1 \times n$$) and their outer product ($$m \times n$$, same as $$W$$) drawn as blocks.

## Learn more
- [Mathematics for Machine Learning](https://mml-book.github.io/): ch. 5 (Vector Calculus), the sections on gradients of matrices and useful identities for computing gradients.
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 6, section 6.5 (Back-Propagation), which works with gradients of tensors.
- [Dive into Deep Learning](https://d2l.ai/): the Preliminaries chapter, sections on calculus and automatic differentiation.
