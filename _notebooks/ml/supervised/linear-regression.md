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
<svg viewBox="0 0 520 276" width="520" role="img" aria-label="Least-squares line through four points with vertical residuals and their squares">
<line class="grid" x1="60" y1="250" x2="60" y2="25.6"/>
<line class="grid" x1="94" y1="250" x2="94" y2="25.6"/>
<line class="grid" x1="128" y1="250" x2="128" y2="25.6"/>
<line class="grid" x1="162" y1="250" x2="162" y2="25.6"/>
<line class="grid" x1="196" y1="250" x2="196" y2="25.6"/>
<line class="grid" x1="43" y1="250" x2="206.2" y2="250"/>
<line class="grid" x1="43" y1="216" x2="206.2" y2="216"/>
<line class="grid" x1="43" y1="182" x2="206.2" y2="182"/>
<line class="grid" x1="43" y1="148" x2="206.2" y2="148"/>
<line class="grid" x1="43" y1="114" x2="206.2" y2="114"/>
<line class="grid" x1="43" y1="80" x2="206.2" y2="80"/>
<line class="grid" x1="43" y1="46" x2="206.2" y2="46"/>
<line class="ax" x1="43" y1="250" x2="209.6" y2="250"/>
<line class="ax" x1="60" y1="250" x2="60" y2="18.8"/>
<text class="ts tc" x="94" y="264">1</text>
<text class="ts tc" x="128" y="264">2</text>
<text class="ts tc" x="162" y="264">3</text>
<text class="ts tc" x="196" y="264">4</text>
<text class="ts tc" x="50" y="220">1</text>
<text class="ts tc" x="50" y="186">2</text>
<text class="ts tc" x="50" y="152">3</text>
<text class="ts tc" x="50" y="118">4</text>
<text class="ts tc" x="50" y="84">5</text>
<text class="ts tc" x="50" y="50">6</text>
<text class="ts tc" x="60" y="264">0</text>
<rect class="fm" x="60" y="216" width="3.4" height="3.4"/>
<rect class="fm" x="94" y="148" width="23.8" height="23.8"/>
<rect class="fm" x="128" y="124.2" width="57.8" height="57.8"/>
<rect class="fm" x="162" y="46" width="30.6" height="30.6"/>
<path class="c1 thick" d="M43,243.2 L198.4,25.6"/>
<line class="c2 thick dash" x1="60" y1="216" x2="60" y2="219.4"/>
<circle class="f2" cx="60" cy="216" r="4.5"/>
<circle class="f1" cx="60" cy="219.4" r="2.5"/>
<line class="c2 thick dash" x1="94" y1="148" x2="94" y2="171.8"/>
<circle class="f2" cx="94" cy="148" r="4.5"/>
<circle class="f1" cx="94" cy="171.8" r="2.5"/>
<line class="c2 thick dash" x1="128" y1="182" x2="128" y2="124.2"/>
<circle class="f2" cx="128" cy="182" r="4.5"/>
<circle class="f1" cx="128" cy="124.2" r="2.5"/>
<line class="c2 thick dash" x1="162" y1="46" x2="162" y2="76.6"/>
<circle class="f2" cx="162" cy="46" r="4.5"/>
<circle class="f1" cx="162" cy="76.6" r="2.5"/>
<text class="ts" x="68" y="231.7">+0.1</text>
<text class="ts" x="64" y="163.9">+0.7</text>
<text class="ts" x="136" y="157.1">−1.7</text>
<text class="ts" x="132" y="65.3">+0.9</text>
<text class="t" x="180.7" y="34.1" text-anchor="end">ŷ = 0.9 + 1.4x</text>
<text class="tb" x="290" y="60">residuals rᵢ = yᵢ − ŷᵢ</text>
<text class="t" x="290" y="82">squared: 0.01, 0.49, 2.89, 0.81</text>
<text class="t" x="290" y="104">sum = 4.20 (grey area)</text>
<text class="t" x="290" y="126">MSE = 4.20 / 4 = 1.05</text>
<text class="ts" x="290" y="160">No other line has a smaller</text>
<text class="ts" x="290" y="175">total grey area.</text>
</svg>
<figcaption>Figure 1. Least squares on the four points of the worked example. Orange dashes are the residuals; each grey square has area rᵢ², and the fitted line ŷ = 0.9 + 1.4x is the one that makes the total grey area as small as possible.</figcaption>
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

- [[Logistic Regression]] keeps the linear score $$\theta^\top x$$ and passes it through a sigmoid for classification.
- [[Regularization]]: ridge regression adds $$\lambda \lVert \theta \rVert^2$$, giving $$(X^\top X + \lambda I)^{-1} X^\top y$$.
- [[Gradient Descent]] is the scalable alternative to the normal equations.
- [[Neural Networks]] end in a linear layer; a network is linear regression on learned features.
- [[Principal Component Analysis]] also minimizes squared error, but perpendicular to a subspace rather than vertically.

## Pitfalls

- Correlated features make $$X^\top X$$ nearly singular, so $$\hat\theta$$ becomes unstable; use ridge or a least-squares solver (QR, SVD), not an explicit inverse.
- Outliers pull the line hard because errors are squared; see robust losses in [[Loss Functions]].
- A good fit does not imply causation, and extrapolating far beyond the data range is risky.

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/): Part I, linear regression (LMS, the normal equations, the probabilistic interpretation).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 3 "Linear Regression".
- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 9 "Linear Regression" (MLE, MAP and the Bayesian view, with the projection picture).
- [Dive into Deep Learning](https://d2l.ai/): the "Linear Neural Networks for Regression" chapter, for the minibatch-SGD implementation.
