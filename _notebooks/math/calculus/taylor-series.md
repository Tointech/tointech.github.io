---
title: Taylor Series
status: seed
updated: 2026-12-05
order: 5
tags: [calculus]
aliases: [Taylor Expansion]
---
> **Why it matters.** Near any point, a smooth function looks like a polynomial: a line (gradient), then a parabola (curvature). Almost every argument about why an optimizer works — or which learning rate is safe — starts from this local approximation.

**Builds on:** [[Derivatives]] · [[Partial Derivatives and Gradients]] · [[Jacobian, Hessian and Matrix Calculus]]<br>**Leads to:** [[Gradient Descent]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- One variable: $$f(x + h) = f(x) + f'(x) h + \tfrac12 f''(x) h^2 + \dots$$; meaning of each term.
- Example: $$e^x$$ and $$\ln(1 + x) \approx x$$ for small $$x$$; how many terms you need for a given accuracy.
- Many variables: $$f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f^\top \mathbf{h} + \tfrac12 \mathbf{h}^\top H \mathbf{h}$$.
- Why gradient descent works: the first-order term decreases $$f$$ for small steps; the second-order term limits the step size ($$\eta < 2/\lambda_{\max}$$ on a quadratic).
- Newton's method as "jump to the minimum of the quadratic approximation".
- Figure idea: $$\cos x$$ with its 1st, 2nd and 4th order approximations around 0.

## Learn more
- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): the chapter "Taylor series".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5, the sections on Taylor series and on linearization and multivariate Taylor series.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 4, section 4.3.1 (the second-order Taylor argument for step sizes).
