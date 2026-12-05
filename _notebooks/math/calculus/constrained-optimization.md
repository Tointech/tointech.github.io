---
title: Constrained Optimization and Lagrange Multipliers
status: seed
updated: 2026-12-05
order: 7
tags: [calculus, optimization]
aliases: [Lagrange Multipliers]
---
> **Why it matters.** Many problems are "make this as small as possible, but stay on these rules": a unit-length direction of maximum variance, a probability vector that sums to 1, a classifier whose margin constraints all hold. Lagrange multipliers turn such constrained problems into ordinary "set the gradient to zero" problems, and their dual view is the heart of support vector machines.

**Builds on:** [[Partial Derivatives and Gradients]] · [[Jacobian, Hessian and Matrix Calculus]] · [[Taylor Series]]<br>**Leads to:** [[Entropy]] · [[Principal Component Analysis]] · [[Support Vector Machines]] · [[Convexity]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The problem: minimise $$f(x)$$ subject to $$g(x) = 0$$. At the optimum the [[Gradient]] of $$f$$ is parallel to that of $$g$$: $$\nabla f = -\lambda \nabla g$$ (otherwise you could slide along the constraint and still go downhill).
- The Lagrangian $$\mathcal{L}(x, \lambda) = f(x) + \lambda\, g(x)$$; setting all its partial derivatives to zero recovers both the tangency condition and the constraint.
- Inequality constraints $$h(x) \le 0$$: the KKT conditions and complementary slackness (a multiplier is zero unless its constraint is active).
- Duality in one paragraph: the dual function, weak duality, and why convex problems have zero duality gap; the [[SVM]] dual only involves dot products.
- Worked example ideas: maximise $$xy$$ subject to $$x + y = 10$$ (answer $$x = y = 5$$, maximum 25); the maximum-[[Entropy]] distribution over $$K$$ outcomes is uniform; maximising $$w^\top \Sigma w$$ with $$\lVert w \rVert = 1$$ gives the top eigenvector ([[PCA]]).
- Figure idea: contours of $$f$$ and the constraint curve, touching tangentially at the optimum, with both gradients drawn there.

## Learn more
- [Mathematics for Machine Learning](https://mml-book.github.io/): ch. 7 (Continuous Optimization), section 7.2 on constrained optimization and Lagrange multipliers.
- [Boyd & Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/): ch. 5 (Duality), the Lagrangian, the dual problem and the KKT conditions.
- [CS229 lecture notes](https://cs229.stanford.edu/): the support vector machine chapter, its section on Lagrange duality.
