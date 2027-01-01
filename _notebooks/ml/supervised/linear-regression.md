---
title: Linear Regression
updated: 2027-01-01
order: 1
tags: [supervised, regression]
---
> **Why it matters.** Linear regression is one of the simplest ML models and is still widely used. It has a closed-form solution, a clean probabilistic story (squared loss = Gaussian noise), and it is the last layer of most neural networks. Every idea you meet later (loss, gradient, regularization, generalization) is easiest to see here first.

**Builds on:** [[Matrices]] · [[Partial Derivatives and Gradients]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Loss Functions]]<br>**Leads to:** [[Logistic Regression]] · [[Gradient Descent]] · [[Regularization]] · [[Neural Networks]]
{: .nb-path}

## The line closest to the points

Draw the straight line that passes "as close as possible" to a cloud of points. Closeness is measured vertically: for each point, the gap between the actual $$y$$ and the line's prediction is its **residual**. Least squares picks the line that makes the sum of squared residuals smallest, literally the smallest total area of the squares in Figure 1.

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"points":[[0,1],[1,3],[2,2],[3,6]],"degree":1,"squares":true}'></div>
<figcaption>Figure 1. Least squares on the four points worked by hand below. Orange dashes are the residuals and each grey square has area rᵢ²; the fitted line ŷ = 0.9 + 1.4x makes the total grey area as small as possible (MSE 1.05). Try it: drag a point and the line re-fits instantly; drag (2, 2) far down and watch one outlier tilt the whole line, because its square grows quadratically. Click to add points, double-click to remove them, and raise the degree to fit a polynomial, which is still linear regression on the features 1, x, x², …</figcaption>
</figure>

**Model.** With features $$x \in \mathbb{R}^d$$ and parameters $$\theta$$,

$$
\hat{y} = h_\theta(x) = \theta_0 + \theta_1 x_1 + \dots + \theta_d x_d = \theta^\top x,
$$

where we prepend a constant feature $$x_0 = 1$$ so the intercept $$\theta_0$$ is part of $$\theta$$. Stack the $$n$$ inputs as rows of a design [[Matrices|matrix]] $$X \in \mathbb{R}^{n \times (d+1)}$$ and the targets as $$y \in \mathbb{R}^n$$; then all predictions are $$X\theta$$.

"Linear" means linear in $$\theta$$, not in $$x$$: features like $$x^2$$ or $$\sin x$$ are allowed, which is how the polynomial fits in [[Overfitting and Generalization]] were made.

**Loss.** Mean squared error,

$$
J(\theta) = \frac{1}{n} \lVert X\theta - y \rVert^2 = \frac{1}{n}\sum_{i=1}^n (\theta^\top x_i - y_i)^2.
$$

## The normal equations, step by step

We want the $$\theta$$ where the bowl $$J$$ is flat. Drop the constant $$\frac{1}{n}$$ for a moment (it does not move the minimum) and expand the squared length:

$$
\lVert X\theta - y \rVert^2 = (X\theta - y)^\top (X\theta - y)
$$

$$
= \theta^\top X^\top X \theta - \theta^\top X^\top y - y^\top X \theta + y^\top y
$$

$$
= \theta^\top X^\top X \theta - 2\, y^\top X \theta + y^\top y.
$$

The last step uses that $$y^\top X\theta$$ is a single number, so it equals its own transpose $$\theta^\top X^\top y$$. Now take the [[Partial Derivatives and Gradients|gradient]] term by term with two rules from [[Matrix Calculus]]: $$\nabla_\theta(\theta^\top A \theta) = 2A\theta$$ for a symmetric $$A$$, and $$\nabla_\theta(b^\top \theta) = b$$. With $$A = X^\top X$$ and $$b = X^\top y$$:

$$
\nabla_\theta \lVert X\theta - y \rVert^2 = 2 X^\top X \theta - 2 X^\top y = 2 X^\top (X\theta - y).
$$

So $$\nabla_\theta J = \frac{2}{n} X^\top (X\theta - y)$$. In words, entry $$j$$ is $$\frac{2}{n}\sum_i (\theta^\top x_i - y_i)\, x_{ij}$$: how much the prediction errors line up with feature $$j$$. Setting the gradient to zero gives the **normal equations**:

$$
X^\top X \, \theta = X^\top y \quad\Longrightarrow\quad \hat\theta = (X^\top X)^{-1} X^\top y.
$$

**Why this is a minimum, and when it is unique.** The [[Hessian]] of $$J$$ is $$\frac{2}{n} X^\top X$$. For any direction $$v$$, $$v^\top X^\top X v = \lVert Xv \rVert^2 \ge 0$$, so the bowl never curves down: $$J$$ is [[Convexity|convex]] and every flat point is a global minimum.

There can still be more than one minimum. Suppose you enter the same feature $$x$$ twice, so the model is $$\theta_0 + \theta_1 x + \theta_2 x$$. Only the sum $$\theta_1 + \theta_2$$ affects the predictions. If the best slope is 1.4, then $$(\theta_1, \theta_2) = (1.4, 0)$$, $$(0.7, 0.7)$$ and $$(5, -3.6)$$ all give exactly the same line, and the data cannot choose between them.

In general, the minimum is unique exactly when $$Xv \ne 0$$ for every $$v \ne 0$$, which means that no change of $$\theta$$ leaves all predictions the same. This holds when the columns of $$X$$ are linearly independent ([[Span, Basis and Rank|full column rank]]). It fails if two features are copies of each other, or if there are fewer examples than parameters ($$n < d + 1$$).

Infinitely many $$\theta$$ then fit equally well, and something else has to choose. The pseudo-inverse (via the [[Singular Value Decomposition|SVD]]) picks the one with the smallest norm, which is $$(0.7, 0.7)$$ in the example. [[Regularization]] picks a unique one too.

## The geometric view

Look at the problem in $$\mathbb{R}^n$$, one axis per training example. The targets $$y$$ are one point there. The predictions $$X\theta = \theta_0 x^{(0)} + \theta_1 x^{(1)} + \dots$$ are combinations of the columns $$x^{(j)}$$ of $$X$$, so whatever $$\theta$$ we pick, $$X\theta$$ lies in the **column space** of $$X$$: a flat subspace of dimension $$d + 1$$ inside $$\mathbb{R}^n$$. Usually $$y$$ is not in it (the data are noisy), so no $$\theta$$ fits exactly.

Least squares asks for the point of the subspace at the smallest [[Euclidean Distance]] from $$y$$. The closest point of a plane is the foot of the perpendicular (Figure 2). So the residual $$y - X\hat\theta$$ must be perpendicular to every column:

$$
X^\top (y - X\hat\theta) = 0.
$$

That is the normal equations again, now with a meaning: **at the optimum the residual is orthogonal to every feature**. If it still correlated with some feature, moving along that feature would shrink it. Three consequences:

- With an intercept, one column is all ones, so $$\mathbf{1}^\top r = 0$$: the residuals sum to zero.
- The map $$y \mapsto \hat y = X(X^\top X)^{-1}X^\top y = Py$$ is a projection: $$P^2 = P$$ (projecting twice changes nothing) and $$P^\top = P$$.
- With an intercept, $$\bar y \mathbf{1}$$ also lies in the column space, so Pythagoras splits the data: $$\lVert y - \bar y \mathbf{1} \rVert^2 = \lVert \hat y - \bar y \mathbf{1} \rVert^2 + \lVert y - \hat y \rVert^2$$ (total = explained + residual sum of squares). The share explained, $$R^2 = 1 - \text{RSS}/\text{TSS}$$, is the usual goodness-of-fit number.

<figure class="nb-fig">
<svg viewBox="0 0 560 250" width="560" role="img" aria-label="The target vector y projected orthogonally onto the plane spanned by the columns of X; the residual is perpendicular to the plane">
<path class="fm" d="M89.2,228.6 L386.8,228.6 L510.8,157 L213.2,157 Z"/>
<path class="cm thin" d="M89.2,228.6 L386.8,228.6 L510.8,157 L213.2,157 Z"/>
<text class="ts" x="436" y="212">column space of X:</text>
<text class="ts" x="436" y="226">all predictions Xθ</text>
<line class="c3 thick" x1="150" y1="215" x2="234" y2="215"/>
<polygon class="f3" points="243,215 234,219 234,211"/>
<text class="ts" x="214" y="226">x⁽⁰⁾</text>
<line class="c3 thick" x1="150" y1="215" x2="207.2" y2="182"/>
<polygon class="f3" points="215,177.5 209.2,185.5 205.2,178.5"/>
<text class="ts" x="220" y="185">x⁽¹⁾</text>
<line class="c1 thick" x1="150" y1="215" x2="368.5" y2="46"/>
<polygon class="f1" points="375.6,40.5 370.9,49.2 366,42.8"/>
<text class="tb" x="382" y="44">y (targets)</text>
<line class="c2 thick" x1="150" y1="215" x2="366.8" y2="172.4"/>
<polygon class="f2" points="375.6,170.7 367.5,176.4 366,168.5"/>
<text class="tb" x="384" y="182">ŷ = Xθ̂</text>
<line class="c2 thick dash" x1="375.6" y1="170.7" x2="375.6" y2="40.5"/>
<path class="ax" d="M361.6,173.4 L361.6,159.8 L375.6,157"/>
<text class="t" x="383" y="110">r = y − ŷ</text>
<text class="ts" x="383" y="126">⊥ every column: Xᵀr = 0</text>
<circle class="f1" cx="235.3" cy="198" r="3.5"/>
<line class="cm dash" x1="235.3" y1="198" x2="375.6" y2="40.5"/>
<text class="ts" x="196" y="104">Xθ for another θ:</text>
<text class="ts" x="196" y="118">farther from y</text>
<circle class="f1" cx="150" cy="215" r="3"/>
<text class="ts" x="132" y="214">0</text>
</svg>
<figcaption>Figure 2. Least squares as a projection, drawn for n = 3 examples and two columns. Every prediction vector Xθ lies in the shaded plane spanned by the columns of X (green). The closest one to y is its orthogonal projection ŷ (orange); the residual (dashed) meets the plane at a right angle. Any other Xθ (blue dot) is farther away, by Pythagoras.</figcaption>
</figure>

## Four points by hand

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

**Check the geometry.** The residual vector $$r = (0.1, 0.7, -1.7, 0.9)$$ should be orthogonal to both columns of $$X$$. Against the ones column: $$0.1 + 0.7 - 1.7 + 0.9 = 0$$. Against the $$x$$ column: $$0 \cdot 0.1 + 1 \cdot 0.7 + 2 \cdot (-1.7) + 3 \cdot 0.9 = 0.7 - 3.4 + 2.7 = 0$$. Both are zero, as promised.

**How much is explained?** With $$\bar y = 3$$, the total sum of squares is $$(1-3)^2 + (3-3)^2 + (2-3)^2 + (6-3)^2 = 14$$. The fitted values minus the mean are $$(-2.1, -0.7, 0.7, 2.1)$$, with squares summing to $$9.8$$. Indeed $$14 = 9.8 + 4.2$$ (Pythagoras), and $$R^2 = 1 - 4.2/14 = 0.7$$: the line explains 70% of the variation in $$y$$.

Shortcut for one feature: slope $$= \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2} = \frac{7}{5} = 1.4$$ and intercept $$= \bar{y} - 1.4\bar{x} = 3 - 2.1 = 0.9$$.

## Why squares? Gaussian noise

Assume each target is the line plus Gaussian noise, $$y_i = \theta^\top x_i + \varepsilon_i$$ with independent $$\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$$ ([[Gaussian Distribution]]). Then one target has density

$$
p(y_i \mid x_i, \theta) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Big(-\frac{(y_i - \theta^\top x_i)^2}{2\sigma^2}\Big).
$$

The examples are independent, so the likelihood is the product of these, and the log turns the product into a sum:

$$
\log p(y \mid X, \theta) = -\frac{1}{2\sigma^2} \sum_{i=1}^n (y_i - \theta^\top x_i)^2 - \frac{n}{2}\log(2\pi\sigma^2).
$$

Only the first term depends on $$\theta$$, and it is minus a positive constant times the sum of squares. So [[Maximum Likelihood Estimation]] of $$\theta$$ is exactly least squares, whatever $$\sigma$$ is. Maximizing over $$\sigma^2$$ as well gives $$\hat\sigma^2 = \frac{1}{n}\sum_i r_i^2$$, the training MSE. The flip side: squared loss is the right choice when the noise is roughly Gaussian, and a poor one when it has heavy tails. Outliers pull the line hard because their errors are squared (drag a point far away in Figure 1); the robust losses in [[Loss Functions]] limit their pull.

Figure 3 runs the whole recipe on real measurements.

<figure class="nb-fig">
<img src="/assets/img/notebook/linear-regression-penguins.png" alt="Three panels. a: body mass against flipper length for 342 penguins with the least-squares line and orange vertical residuals. b: histogram of the residuals with a Gaussian curve of standard deviation 0.39 kg on top. c: circular contours of the squared loss over intercept and slope, with a gradient-descent path of orange dots running straight to the minimum found by the normal equations." loading="lazy">
<figcaption>Figure 3. Least squares on 342 Palmer penguins: predict body mass from flipper length. (a) The fitted line: 20 mm more flipper goes with about 1 kg more body mass. Read the slope only in this direction: the regression of flipper length on body mass gives 15 mm per kilogram, not 20. (b) The residuals are roughly bell-shaped and centred on zero, the noise model that makes squared loss the maximum-likelihood choice. (c) The loss J(θ) over intercept and slope. With the feature standardized the bowl is round, so gradient descent heads straight for the closed-form minimum; with raw millimetres it would be a long, narrow valley.
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Closed form or gradient descent?

Forming $$X^\top X$$ costs about $$n d^2$$ operations and solving the $$d \times d$$ system about $$d^3$$. That is instant for $$d$$ in the hundreds, but not for a million features or data that do not fit in memory. One step of [[Gradient Descent]] costs only about $$nd$$ (two matrix-vector products), and a [[Stochastic Gradient Descent|mini-batch]] step much less; since $$J$$ is convex, they reach the same minimum. How fast depends on how elongated the bowl is, which is set by the eigenvalues of $$X^\top X$$: correlated or unscaled features make it a narrow valley.

The closed form has one numerical weakness. When two features are almost copies of each other, $$X^\top X$$ is nearly singular: many different $$\theta$$ fit almost equally well, so a tiny change in the data, or a rounding error, can move $$\hat\theta$$ a long way.

Forming $$X^\top X$$ makes this worse. The **condition number** of $$X$$ is its largest singular value divided by its smallest, and it measures how much small errors can be amplified ([[Singular Value Decomposition]]). Forming $$X^\top X$$ squares it: a condition number of $$10^6$$ becomes $$10^{12}$$, while a float64 number holds only about 16 digits. In code, use a least-squares solver that works on $$X$$ itself through QR or the SVD, never an explicit inverse.

[[Regularization|Ridge]] regression removes the near-singularity itself. It adds $$\lambda \lVert \theta \rVert^2$$ to the sum of squares $$\lVert X\theta - y \rVert^2$$, which gives $$\hat\theta = (X^\top X + \lambda I)^{-1} X^\top y$$ and makes the matrix safely invertible for any $$\lambda > 0$$.

## A building block for bigger models

Linear regression keeps reappearing inside larger models. [[Neural Networks]] end in a linear layer, so a network is linear regression on learned features. [[Principal Component Analysis]] also minimizes squared error, but measured perpendicular to a subspace rather than vertically. And [[Logistic Regression]] keeps the linear score but changes the noise model, from Gaussian to Bernoulli.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Fit a least-squares line to the points $$(0, 1), (1, 2), (2, 6)$$ and check that the residuals are orthogonal to both columns of $$X$$.</summary>

With $$\bar x = 1$$ and $$\bar y = 3$$, the slope is $$\frac{(-1)(-2) + 0 + (1)(3)}{1 + 0 + 1} = 2.5$$ and the intercept $$3 - 2.5 = 0.5$$. Predictions $$0.5, 3, 5.5$$ give residuals $$0.5, -1, 0.5$$: they sum to 0 (ones column), and $$0 \times 0.5 + 1 \times (-1) + 2 \times 0.5 = 0$$ ($$x$$ column).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why must the least-squares residual be orthogonal to every feature column?</summary>

The predictions $$X\theta$$ range over the column space of $$X$$, and the closest point of a subspace to $$y$$ is the foot of the perpendicular. If the residual still correlated with some feature, moving $$\theta$$ along that feature would shrink it. Writing this condition down, $$X^\top(y - X\hat\theta) = 0$$, gives the normal equations (see [The geometric view](#the-geometric-view)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Linear regression can only fit straight lines." Is that true?</summary>

No. "Linear" means linear in the parameters $$\theta$$, not in $$x$$. With features $$1, x, x^2, x^3$$ the model fits a cubic, and the same normal equations solve it; the polynomial fits in [[Overfitting and Generalization]] are made this way.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model with an intercept has two features: temperature in °C and the same temperature in °F. What happens to the normal equations, and what can you do?</summary>

Since $$F = 1.8\,C + 32$$, the °F column is a combination of the °C column and the ones column, so $$X$$ lacks full column rank and $$X^\top X$$ is singular: infinitely many $$\theta$$ fit equally well. Drop one of the columns, use the pseudo-inverse (minimum-norm solution), or add a ridge penalty, which makes $$X^\top X + \lambda I$$ invertible.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You have a million features and ten million examples. Why fit by gradient descent rather than the closed form?</summary>

The closed form needs $$X^\top X$$, about $$n d^2 = 10^{19}$$ operations and a $$10^6 \times 10^6$$ matrix, then a $$d^3$$ solve. One gradient step costs about $$nd = 10^{13}$$, a mini-batch step far less, and since the loss is convex they reach the same minimum.

</details>

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): Part I, linear regression (LMS, the normal equations, the probabilistic interpretation).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 3 "Linear Regression".
- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 9 "Linear Regression" (MLE, MAP and the Bayesian view, with the projection picture).
- [Dive into Deep Learning](https://d2l.ai/): the "Linear Regression" chapter, for the minibatch-SGD implementation.
