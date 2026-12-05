---
title: Linear Regression
status: leaf
updated: 2026-12-05
order: 1
tags: [supervised, regression]
---
> **Why it matters.** Linear regression is the "hello world" of ML and still a workhorse: it has a closed-form solution, a clean probabilistic story (squared loss = Gaussian noise), and it is literally the last layer of most neural networks. Every idea you meet later (loss, gradient, regularization, generalization) is easiest to see here first.

**Builds on:** [[Matrices]] · [[Partial Derivatives and Gradients]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Loss Functions]]<br>**Leads to:** [[Logistic Regression]] · [[Gradient Descent]] · [[Regularization]] · [[Neural Networks]]
{: .nb-path}

## Intuition

Draw the straight line that passes "as close as possible" to a cloud of points. Closeness is measured vertically: for each point, the gap between the actual $$y$$ and the line's prediction is its **residual**. Least squares picks the line that makes the sum of squared residuals smallest, literally the smallest total area of the squares in Figure 1.

## The idea

**Model.** With features $$x \in \mathbb{R}^d$$ and parameters $$\theta$$,

$$
\hat{y} = h_\theta(x) = \theta_0 + \theta_1 x_1 + \dots + \theta_d x_d = \theta^\top x,
$$

where we prepend a constant feature $$x_0 = 1$$ so the intercept $$\theta_0$$ is part of $$\theta$$. Stack the $$n$$ inputs as rows of a design [[Matrices|matrix]] $$X \in \mathbb{R}^{n \times (d+1)}$$ and the targets as $$y \in \mathbb{R}^n$$; then all predictions are $$X\theta$$.

**Loss.** Mean squared error,

$$
J(\theta) = \frac{1}{n} \lVert X\theta - y \rVert^2 = \frac{1}{n}\sum_{i=1}^n (\theta^\top x_i - y_i)^2.
$$

**Solution.** The [[Partial Derivatives and Gradients|gradient]] is $$\nabla_\theta J = \frac{2}{n} X^\top (X\theta - y)$$. Setting it to zero gives the **normal equations**:

$$
X^\top X \, \theta = X^\top y \quad\Longrightarrow\quad \hat\theta = (X^\top X)^{-1} X^\top y.
$$

Geometrically, $$X\hat\theta$$ is the orthogonal projection of $$y$$ onto the column space of $$X$$: the residual vector is perpendicular to every feature column. For big data (or no inverse), run [[Gradient Descent]] on $$J$$ instead; $$J$$ is convex, so it reaches the same minimum.

**Why squares? (probabilistic view)** Assume $$y = \theta^\top x + \varepsilon$$ with $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$ ([[Gaussian Distribution]]). The log-likelihood of the data is

$$
\log p(y \mid X, \theta) = -\frac{1}{2\sigma^2} \sum_{i=1}^n (y_i - \theta^\top x_i)^2 - \frac{n}{2}\log(2\pi\sigma^2),
$$

so [[Maximum Likelihood Estimation]] of $$\theta$$ is exactly least squares.

"Linear" means linear in $$\theta$$, not in $$x$$: features like $$x^2$$ or $$\sin x$$ are allowed, which is how the polynomial fits in [[Overfitting and Generalization]] were made.

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"points":[[0,1],[1,3],[2,2],[3,6]],"degree":1,"squares":true}'></div>
<figcaption>Figure 1. Least squares on the four points of the worked example. Orange dashes are the residuals and each grey square has area rᵢ²; the fitted line ŷ = 0.9 + 1.4x makes the total grey area as small as possible (MSE 1.05). Try it: drag a point and the line re-fits instantly; drag (2, 2) far down and watch one outlier tilt the whole line, because its square grows quadratically. Click to add points, double-click to remove them, and raise the degree to fit a polynomial, which is still linear regression on the features 1, x, x², …</figcaption>
</figure>

## Worked example

Four points: $$(0, 1), (1, 3), (2, 2), (3, 6)$$.

$$
X = \begin{pmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{pmatrix}, \quad
X^\top X = \begin{pmatrix} 4 & 6 \\ 6 & 14 \end{pmatrix}, \quad
X^\top y = \begin{pmatrix} 12 \\ 25 \end{pmatrix}.
$$

The determinant is $$4 \cdot 14 - 6 \cdot 6 = 20$$, so

$$
\hat\theta = \frac{1}{20}\begin{pmatrix} 14 & -6 \\ -6 & 4 \end{pmatrix}\begin{pmatrix} 12 \\ 25 \end{pmatrix} = \frac{1}{20}\begin{pmatrix} 18 \\ 28 \end{pmatrix} = \begin{pmatrix} 0.9 \\ 1.4 \end{pmatrix}.
$$

The fitted line is $$\hat{y} = 0.9 + 1.4x$$. Predictions $$0.9, 2.3, 3.7, 5.1$$; residuals $$y - \hat{y} = 0.1, 0.7, -1.7, 0.9$$ (they sum to 0, as they always do with an intercept). Sum of squares $$0.01 + 0.49 + 2.89 + 0.81 = 4.2$$, so the MSE is $$1.05$$.

Shortcut for one feature: slope $$= \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2} = \frac{7}{5} = 1.4$$ and intercept $$= \bar{y} - 1.4\bar{x} = 3 - 2.1 = 0.9$$.

## Where it shows up

- [[Regularization]]: ridge regression adds $$\lambda \lVert \theta \rVert^2$$, giving $$(X^\top X + \lambda I)^{-1} X^\top y$$. It also cures the main numerical weakness: correlated features make $$X^\top X$$ nearly singular and $$\hat\theta$$ unstable (in code, use a least-squares solver based on QR or the SVD, never an explicit inverse).
- [[Neural Networks]] end in a linear layer; a network is linear regression on learned features.
- [[Principal Component Analysis]] also minimizes squared error, but perpendicular to a subspace rather than vertically.
- Outliers pull the line hard because errors are squared (try it in Figure 1); the robust losses in [[Loss Functions]] limit their pull.

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/): Part I, linear regression (LMS, the normal equations, the probabilistic interpretation).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 3 "Linear Regression".
- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 9 "Linear Regression" (MLE, MAP and the Bayesian view, with the projection picture).
- [Dive into Deep Learning](https://d2l.ai/): the "Linear Neural Networks for Regression" chapter, for the minibatch-SGD implementation.
