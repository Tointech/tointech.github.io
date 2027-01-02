---
title: Linear Regression
updated: 2027-01-02
order: 1
tags: [supervised, regression]
---
> **Why it matters.** Linear regression predicts a number, such as the price of a house, as a weighted sum of the inputs. It is one of the simplest ML models and is still widely used. Its best weights can be computed directly with one formula (a **closed-form solution**), without training step by step. The same weighted sum is the last layer of most neural networks. Ideas you meet again later are also easiest to see here first: the loss (one number that says how wrong the model is), its gradient, and regularization (a penalty on large weights).

**Builds on:** [[Matrices]] · [[Partial Derivatives and Gradients]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Loss Functions]]<br>**Leads to:** [[Logistic Regression]] · [[Gradient Descent]] · [[Regularization]] · [[Neural Networks]]
{: .nb-path}

## The line closest to the points

Draw the straight line that passes "as close as possible" to a cloud of points. Closeness is measured vertically. For each point, take the actual value $$y$$ and subtract the value the line predicts at the same $$x$$. This gap is the **residual** of the point. For example, if the point is $$(1, 3)$$ and the line has height 2.3 at $$x = 1$$, the residual is $$3 - 2.3 = 0.7$$.

**Least squares** squares every residual, adds the squares, and picks the line with the smallest sum. In Figure 1 each squared residual is drawn as a square whose side is the residual, so the best line is the one with the smallest total grey area.

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"points":[[0,1],[1,3],[2,2],[3,6]],"degree":1,"squares":true}'></div>
<figcaption>Figure 1. Least squares on the four points worked by hand below. Orange dashes are the residuals, and the grey square at point number i has area rᵢ², its residual rᵢ squared. The fitted line ŷ = 0.9 + 1.4x (ŷ, "y hat", is the prediction) makes the total grey area as small as possible. That area is 4.2, which divided by 4 points is a mean squared error (MSE) of 1.05. Try it: drag a point and the line re-fits instantly. Drag (2, 2) far down and watch this one far-off point, an outlier, tilt the whole line: a residual twice as long makes a square four times as big. Click to add points, double-click to remove them, and raise the degree to fit a curve such as a + bx + cx² (degree 2). That is still linear regression, as explained below.</figcaption>
</figure>

**Model.** In Figure 1 the input is one number $$x$$. In general an input has $$d$$ numbers $$x_1, \dots, x_d$$, called **features**: for a house, its floor area, number of bedrooms and age ($$d = 3$$). The model multiplies each feature $$x_j$$ by its own number $$\theta_j$$ (theta) and adds a starting value $$\theta_0$$. The numbers $$\theta_0, \dots, \theta_d$$ are the **parameters**, which we want to find from the data:

$$
\hat{y} = h_\theta(x) = \theta_0 + \theta_1 x_1 + \dots + \theta_d x_d = \theta^\top x .
$$

Here $$h_\theta$$ is the name of the function that turns an input into a prediction $$\hat{y}$$. In Figure 1, $$\theta_0 = 0.9$$ is the **intercept**, the height of the line at $$x = 0$$, and $$\theta_1 = 1.4$$ is the slope. To write the whole sum as one dot product $$\theta^\top x$$, we put a constant feature $$x_0 = 1$$ in front of every input, so that $$\theta_0$$ is multiplied by 1. The input $$x = 2$$ becomes $$(1, 2)$$, and the prediction is $$0.9 \cdot 1 + 1.4 \cdot 2 = 3.7$$.

Now take all $$n$$ training examples together. Write input number $$i$$, with its 1 in front, as row $$i$$ of a [[Matrices|matrix]] $$X$$, called the **design matrix**. It has $$n$$ rows and $$d + 1$$ columns. Collect the $$n$$ true values, the **targets**, in a vector $$y$$. Row $$i$$ of $$X$$ times $$\theta$$ is the prediction for example $$i$$, so the vector $$X\theta$$ holds all $$n$$ predictions.

"Linear" means that the prediction is a weighted sum with the parameters $$\theta$$ as weights. The features themselves may be anything we can compute from the input. With the features $$1, x, x^2$$ the prediction $$\theta_0 + \theta_1 x + \theta_2 x^2$$ is a curve in $$x$$ but still a weighted sum. The polynomial fits in [[Overfitting and Generalization]] were made this way.

**Loss.** We measure how wrong a choice of $$\theta$$ is by the **mean squared error** (MSE), the average of the squared residuals over the $$n$$ examples. Here $$x_i$$ is the input of example $$i$$ (with its 1 in front) and $$y_i$$ its target. The double bars are the length of a vector, and a squared length is the sum of the squared entries:

$$
J(\theta) = \frac{1}{n} \lVert X\theta - y \rVert^2 = \frac{1}{n}\sum_{i=1}^n (\theta^\top x_i - y_i)^2.
$$

## The normal equations, step by step

As $$\theta$$ changes, the loss $$J(\theta)$$ forms a bowl, because it is a sum of squares. We want its lowest point. There the bowl is flat, so the gradient (the vector of slopes of $$J$$ along each $$\theta_j$$) is zero. Drop the constant $$\frac{1}{n}$$ for a moment: dividing every loss by the same $$n$$ does not change which $$\theta$$ is best. A squared length is a dot product of a vector with itself, $$\lVert v \rVert^2 = v^\top v$$, so we can expand:

$$
\lVert X\theta - y \rVert^2 = (X\theta - y)^\top (X\theta - y)
$$

$$
= \theta^\top X^\top X \theta - \theta^\top X^\top y - y^\top X \theta + y^\top y
$$

$$
= \theta^\top X^\top X \theta - 2\, y^\top X \theta + y^\top y.
$$

The last step uses that $$y^\top X\theta$$ is a single number, so it equals its own transpose $$\theta^\top X^\top y$$. Now take the [[Partial Derivatives and Gradients|gradient]] with respect to $$\theta$$, written $$\nabla_\theta$$, term by term. Two rules from [[Matrix Calculus]] are enough. They are the vector versions of "the derivative of $$a\theta^2$$ is $$2a\theta$$" and "the derivative of $$b\theta$$ is $$b$$": $$\nabla_\theta(\theta^\top A \theta) = 2A\theta$$ for a symmetric matrix $$A$$, and $$\nabla_\theta(b^\top \theta) = b$$. The first term has $$A = X^\top X$$. The second has $$b = X^\top y$$, because $$b^\top = y^\top X$$. The third, $$y^\top y$$, does not contain $$\theta$$, so its gradient is zero:

$$
\nabla_\theta \lVert X\theta - y \rVert^2 = 2 X^\top X \theta - 2 X^\top y = 2 X^\top (X\theta - y).
$$

Putting $$\frac{1}{n}$$ back, $$\nabla_\theta J = \frac{2}{n} X^\top (X\theta - y)$$. Entry $$j$$ of it is $$\frac{2}{n}\sum_i (\theta^\top x_i - y_i)\, x_{ij}$$, where $$x_{ij}$$ is feature $$j$$ of example $$i$$. Each error is multiplied by that feature and the products are added. The sum is far from zero when the line predicts too high for examples with a high $$x_{ij}$$ and too low for those with a low one; then changing $$\theta_j$$ reduces the loss. Setting the gradient to zero gives the **normal equations**, and multiplying both sides by the inverse of $$X^\top X$$ solves them. The solution is called $$\hat\theta$$:

$$
X^\top X \, \theta = X^\top y \quad\Longrightarrow\quad \hat\theta = (X^\top X)^{-1} X^\top y.
$$

**Why this is a minimum, and when it is unique.** A flat point could also be a maximum, so we check the curvature. The [[Hessian]], the matrix of second derivatives, tells how $$J$$ bends. Here it is $$\frac{2}{n} X^\top X$$. Along a direction $$v$$ the curvature is $$\frac{2}{n} v^\top X^\top X v = \frac{2}{n}\lVert Xv \rVert^2$$, which is a squared length and so never negative. The loss never bends downwards in any direction. Such a function is called [[Convexity|convex]], and every flat point of it is a global minimum: no other $$\theta$$ has a lower loss.

There can still be more than one minimum. Suppose you enter the same feature $$x$$ twice, so the model is $$\theta_0 + \theta_1 x + \theta_2 x$$. Only the sum $$\theta_1 + \theta_2$$ affects the predictions. If the best slope is 1.4, as in Figure 1, then $$(\theta_1, \theta_2) = (1.4, 0)$$, $$(0.7, 0.7)$$ and $$(5, -3.6)$$ all sum to 1.4. They give exactly the same line, and the data cannot choose between them.

In general, changing $$\theta$$ by a vector $$v$$ changes the predictions by $$Xv$$. The minimum is unique exactly when $$Xv \ne 0$$ for every $$v \ne 0$$, which means that no change of $$\theta$$ leaves all predictions the same. This holds when no column of $$X$$ is a weighted sum of the others. The columns are then called linearly independent, and $$X$$ has [[Span, Basis and Rank|full column rank]]. It fails if two features are copies of each other, or if there are fewer examples than parameters ($$n < d + 1$$): one point, for example, does not fix a line with two parameters.

When it fails, infinitely many $$\theta$$ fit equally well, $$X^\top X$$ has no inverse, and something else has to choose. The **pseudo-inverse**, a replacement for the inverse that always exists and is computed with the [[Singular Value Decomposition]] (SVD), picks the $$\theta$$ with the smallest length. Among the three pairs above that is $$(0.7, 0.7)$$: its squared length is $$0.49 + 0.49 = 0.98$$, against $$1.96$$ for $$(1.4, 0)$$ and $$37.96$$ for $$(5, -3.6)$$. [[Regularization]], a penalty on large weights, also leaves a single best $$\theta$$.

## The geometric view

So far each training example was one point in the picture. Now look at the same problem in another space, $$\mathbb{R}^n$$, which has one axis per training example. All $$n$$ targets together are a single vector $$y$$ there. With three examples whose targets are 1, 3 and 2, it is the point $$(1, 3, 2)$$.

The predictions are also a vector in this space. Write $$x^{(j)}$$ for column $$j$$ of $$X$$, the values of feature $$j$$ over all examples. Then $$X\theta = \theta_0 x^{(0)} + \theta_1 x^{(1)} + \dots$$ is a weighted sum of the columns. All the vectors we can reach this way, for every possible $$\theta$$, form the **column space** of $$X$$. With two independent columns it is a plane through the origin; with $$d + 1$$ independent columns it is a flat space of dimension $$d + 1$$. Usually $$y$$ is not in it, because the points do not lie exactly on a line, so no $$\theta$$ fits exactly.

The length of $$y - X\theta$$ is the [[Euclidean Distance]] between the targets and the predictions, and its square is the sum of squared residuals. So least squares asks for the point of the column space closest to $$y$$. The closest point of a plane is the one straight below, where the connecting line meets the plane at a right angle (Figure 2). The vector of residuals $$r = y - X\hat\theta$$ must therefore be perpendicular to every column. Two vectors are perpendicular when their dot product is 0, and $$X^\top r$$ collects the dot products of $$r$$ with all columns:

$$
X^\top (y - X\hat\theta) = 0.
$$

Multiplying out gives $$X^\top X \hat\theta = X^\top y$$, the normal equations again, now with a meaning: **at the best $$\theta$$, the residual vector is perpendicular (orthogonal) to every feature column**. If its dot product with some column were not zero, adding a small multiple of that column to the predictions, in the right direction, would make the residual vector shorter. Three consequences:

- With an intercept, one column of $$X$$ is $$\mathbf{1}$$, the vector of all ones. Its dot product with $$r$$ is the sum of the residuals, so $$\mathbf{1}^\top r = 0$$ says that the residuals sum to zero.
- The predictions are $$\hat y = X\hat\theta = X(X^\top X)^{-1}X^\top y$$. Call the matrix in front of $$y$$ by one letter, $$P$$, so $$\hat y = Py$$. It drops $$y$$ straight onto the column space, which is called an **orthogonal projection**. A point already in that space stays where it is, so projecting twice changes nothing: $$P^2 = P$$. Also $$P^\top = P$$.
- With an intercept we can measure how much of the variation in $$y$$ the line explains. Let $$\bar y$$ be the average target. The vector $$\bar y \mathbf{1}$$ predicts this average for every example, and it also lies in the column space. So $$y$$, $$\hat y$$ and $$\bar y \mathbf{1}$$ form a right triangle with the right angle at $$\hat y$$, and Pythagoras gives $$\lVert y - \bar y \mathbf{1} \rVert^2 = \lVert \hat y - \bar y \mathbf{1} \rVert^2 + \lVert y - \hat y \rVert^2$$. The left side is the total sum of squares (TSS), the first term on the right is the explained part, and the last is the residual sum of squares (RSS). The share explained is called $$R^2 = 1 - \text{RSS}/\text{TSS}$$. It is 1 when the line goes through every point and 0 when it predicts no better than the average.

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

Now fit the line of Figure 1 by hand. The four points are $$(0, 1), (1, 3), (2, 2), (3, 6)$$. The first number of each is $$x$$ and the second is $$y$$, so the first column of $$X$$ is all ones, the second holds $$0, 1, 2, 3$$, and $$y = (1, 3, 2, 6)$$. The entries of $$X^\top X$$ are dot products between these columns:

- ones with ones: $$1 + 1 + 1 + 1 = 4$$
- ones with $$x$$: $$0 + 1 + 2 + 3 = 6$$
- $$x$$ with $$x$$: $$0 + 1 + 4 + 9 = 14$$

The entries of $$X^\top y$$ are dot products of the two columns with $$y$$: $$1 + 3 + 2 + 6 = 12$$ and $$0 \cdot 1 + 1 \cdot 3 + 2 \cdot 2 + 3 \cdot 6 = 25$$.

$$
X = \begin{pmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{pmatrix}, \quad
X^\top X = \begin{pmatrix} 4 & 6 \\ 6 & 14 \end{pmatrix}, \quad
X^\top y = \begin{pmatrix} 12 \\ 25 \end{pmatrix}.
$$

To invert the 2×2 matrix $$X^\top X$$, swap the two diagonal entries, flip the sign of the other two, and divide by the determinant $$4 \cdot 14 - 6 \cdot 6 = 20$$. Then multiply by $$X^\top y$$:

$$
\hat\theta = \frac{1}{20}\begin{pmatrix} 14 & -6 \\ -6 & 4 \end{pmatrix}\begin{pmatrix} 12 \\ 25 \end{pmatrix} = \frac{1}{20}\begin{pmatrix} 18 \\ 28 \end{pmatrix} = \begin{pmatrix} 0.9 \\ 1.4 \end{pmatrix}.
$$

The 18 is $$14 \cdot 12 - 6 \cdot 25$$ and the 28 is $$-6 \cdot 12 + 4 \cdot 25$$. The fitted line is $$\hat{y} = 0.9 + 1.4x$$. Putting in $$x = 0, 1, 2, 3$$:

| $$x$$ | Target $$y$$ | Prediction $$\hat y$$ | Residual $$y - \hat y$$ | Squared |
| --- | --- | --- | --- | --- |
| 0 | 1 | 0.9 | 0.1 | 0.01 |
| 1 | 3 | 2.3 | 0.7 | 0.49 |
| 2 | 2 | 3.7 | −1.7 | 2.89 |
| 3 | 6 | 5.1 | 0.9 | 0.81 |
| | | | **Sum: 0** | **Sum: 4.2** |

The MSE is $$4.2 / 4 = 1.05$$.

**Check the geometry.** The residual vector $$r = (0.1, 0.7, -1.7, 0.9)$$ should be orthogonal to both columns of $$X$$. Against the ones column: $$0.1 + 0.7 - 1.7 + 0.9 = 0$$. Against the $$x$$ column: $$0 \cdot 0.1 + 1 \cdot 0.7 + 2 \cdot (-1.7) + 3 \cdot 0.9 = 0.7 - 3.4 + 2.7 = 0$$. Both are zero, as the normal equations require.

**How much is explained?** The average target is $$\bar y = (1 + 3 + 2 + 6)/4 = 3$$, so the total sum of squares is $$(1-3)^2 + (3-3)^2 + (2-3)^2 + (6-3)^2 = 4 + 0 + 1 + 9 = 14$$. The predictions minus this average are $$(-2.1, -0.7, 0.7, 2.1)$$, and their squares sum to $$4.41 + 0.49 + 0.49 + 4.41 = 9.8$$. Adding the 4.2 from the residuals gives 14 again, as Pythagoras says. So $$R^2 = 1 - 4.2/14 = 0.7$$: the line explains 70% of the variation in $$y$$.

**A shortcut.** With only one feature, the normal equations simplify to a formula that needs no matrix. The average input is $$\bar x = (0 + 1 + 2 + 3)/4 = 1.5$$. For each point, multiply "how far $$x$$ is from its average" by "how far $$y$$ is from its average": $$(-1.5)(-2) + (-0.5)(0) + (0.5)(-1) + (1.5)(3) = 7$$. Divide by the sum of the squared distances of $$x$$: $$2.25 + 0.25 + 0.25 + 2.25 = 5$$. That is the slope, $$\theta_1 = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2} = \frac{7}{5} = 1.4$$. The line always passes through the point of averages $$(\bar x, \bar y)$$, which gives the intercept $$\theta_0 = \bar{y} - 1.4\bar{x} = 3 - 2.1 = 0.9$$.

## Why squares? Gaussian noise

Why add up squares, and not, say, absolute values? One reason comes from probability. Assume each target is the value on the line plus a random error, $$y_i = \theta^\top x_i + \varepsilon_i$$. The errors $$\varepsilon_i$$ (epsilon), called **noise**, are independent and come from a [[Gaussian Distribution]] with mean 0 and variance $$\sigma^2$$, written $$\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$$. Then $$y_i$$ is Gaussian too, with the same variance but with its mean on the line, at $$\theta^\top x_i$$. Its density is the Gaussian formula with that mean:

$$
p(y_i \mid x_i, \theta) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Big(-\frac{(y_i - \theta^\top x_i)^2}{2\sigma^2}\Big).
$$

The **likelihood** is the density of all the observed targets together, seen as a function of $$\theta$$. The examples are independent, so it is the product of the $$n$$ densities above. Taking the log turns the product into a sum:

$$
\log p(y \mid X, \theta) = -\frac{1}{2\sigma^2} \sum_{i=1}^n (y_i - \theta^\top x_i)^2 - \frac{n}{2}\log(2\pi\sigma^2).
$$

Only the first term depends on $$\theta$$, and it is minus a positive constant times the sum of squares. [[Maximum Likelihood Estimation]] picks the $$\theta$$ that makes this as high as possible, which means making the sum of squares as low as possible. That is exactly least squares, whatever $$\sigma$$ is. Maximizing over $$\sigma^2$$ as well gives $$\hat\sigma^2 = \frac{1}{n}\sum_i r_i^2$$, where $$r_i$$ is the residual of example $$i$$. This is the MSE on the training data.

The argument works only if the noise is roughly Gaussian. Gaussian noise almost never produces an error of, say, ten times $$\sigma$$. In data where such extreme errors do occur (the noise then has **heavy tails**), squared loss is a poor choice: a few outliers pull the line strongly towards themselves because their errors are squared, as you saw by dragging a point in Figure 1. The robust losses in [[Loss Functions]] limit their pull by not squaring large errors.

Figure 3 shows the fitted line, the residuals and the loss for real measurements.

<figure class="nb-fig">
<img src="/assets/img/notebook/linear-regression-penguins.png" alt="Three panels. a: body mass against flipper length for 342 penguins with the least-squares line and orange vertical residuals. b: histogram of the residuals with a Gaussian curve of standard deviation 0.39 kg on top. c: circular contours of the squared loss over intercept and slope, with a gradient-descent path of orange dots running straight to the minimum found by the normal equations." loading="lazy">
<figcaption>Figure 3. Least squares on 342 Palmer penguins: predict body mass from flipper length. (a) The fitted line: 20 mm more flipper goes with about 1 kg more body mass. Read the slope only in this direction. A second regression that predicts flipper length from body mass gives 15 mm per kilogram, not 20, because it minimizes the errors in flipper length instead of those in mass. (b) The residuals are roughly bell-shaped and centred on zero, which is what the Gaussian noise model assumes. (c) The loss J(θ) over intercept and slope, seen from above; each ring joins points of equal loss. The flipper lengths were first standardized (subtract their mean, divide by their standard deviation). The bowl is then round, so gradient descent, which walks downhill step by step, heads straight for the minimum given by the normal equations. With raw millimetres the bowl would be a long, narrow valley.
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Closed form or gradient descent?

The matrix $$X^\top X$$ has about $$d^2$$ entries, and each is a dot product over $$n$$ examples, so computing it costs about $$n d^2$$ operations. Solving the system of about $$d$$ equations then costs about $$d^3$$. With $$d = 100$$ features that is about a million operations for the solve, which takes a computer a fraction of a second. With a million features it is $$10^{18}$$.

[[Gradient Descent]] avoids both costs. It starts from some $$\theta$$ and repeatedly takes a small step downhill, against the gradient $$\frac{2}{n} X^\top (X\theta - y)$$. One step needs a product with $$X$$ and one with $$X^\top$$, about $$nd$$ operations each. A [[Stochastic Gradient Descent|mini-batch]] step estimates the gradient from a few examples only, perhaps 100 instead of all $$n$$, and is cheaper by the same factor. It also never needs all the data in memory at once. Since $$J$$ is convex, there is no false minimum to get stuck in: gradient descent with a small enough step size approaches the same minimal loss, and mini-batch steps do so if the step size is made smaller over time.

How many steps this takes depends on how stretched the bowl is. The eigenvalues of $$X^\top X$$ give the curvature along the bowl's main axes. If the largest is much bigger than the smallest, the bowl is a narrow valley and progress along it is slow. This happens when features are strongly correlated, or have very different scales, such as one in millimetres and one in kilometres.

The closed form has one numerical weakness. When two features are almost copies of each other, $$X^\top X$$ is nearly singular, that is, close to a matrix with no inverse. Many different $$\theta$$ then fit almost equally well, so a tiny change in the data, or a rounding error, can move $$\hat\theta$$ a long way.

Forming $$X^\top X$$ makes this worse. The singular values of $$X$$ say how much $$X$$ stretches vectors along its main directions ([[Singular Value Decomposition]]). The **condition number** of $$X$$ is the largest one divided by the smallest, and it measures how much small relative errors can be amplified. Forming $$X^\top X$$ squares it: a condition number of $$10^6$$ becomes $$10^{12}$$. A float64, the usual 64-bit number in scientific code, holds only about 16 digits, so up to 12 of them can be lost and about 4 remain reliable. In code, use a least-squares solver, such as `numpy.linalg.lstsq`, instead of computing an inverse. Such solvers split $$X$$ itself into simpler matrices, by the SVD or the QR decomposition (an orthogonal times a triangular matrix), and never form $$X^\top X$$.

[[Regularization|Ridge]] regression removes the near-singularity itself. It adds a penalty $$\lambda \lVert \theta \rVert^2$$ to the sum of squares $$\lVert X\theta - y \rVert^2$$, where the number $$\lambda > 0$$ (lambda) sets how strongly large weights are punished. Repeating the gradient calculation gives $$\hat\theta = (X^\top X + \lambda I)^{-1} X^\top y$$, where $$I$$ is the identity matrix. Adding $$\lambda I$$ raises every eigenvalue of $$X^\top X$$ by $$\lambda$$. They were at least 0, so now all are at least $$\lambda$$, and a matrix with no zero eigenvalue always has an inverse.

## A building block for bigger models

Linear regression keeps reappearing inside larger models. A [[Neural Networks|neural network]] that predicts a number usually ends in a weighted sum, as here, but its earlier layers compute the features from the data instead of taking them as given. [[Principal Component Analysis]] also looks for the line (or plane) closest to the points, but measures the distance perpendicular to the line instead of vertically. And [[Logistic Regression]], the next note, keeps the weighted sum but predicts a yes/no answer. Its targets follow a Bernoulli distribution (a coin flip with probability $$p$$) instead of a Gaussian.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Fit a least-squares line to the points $$(0, 1), (1, 2), (2, 6)$$ and check that the residuals are orthogonal to both columns of $$X$$.</summary>

Use the shortcut for one feature. The averages are $$\bar x = (0 + 1 + 2)/3 = 1$$ and $$\bar y = (1 + 2 + 6)/3 = 3$$. The slope is $$\frac{(-1)(-2) + (0)(-1) + (1)(3)}{1 + 0 + 1} = \frac{5}{2} = 2.5$$, and the intercept is $$\bar y - 2.5\,\bar x = 3 - 2.5 = 0.5$$. The line $$0.5 + 2.5x$$ predicts $$0.5, 3, 5.5$$, so the residuals are $$1 - 0.5 = 0.5$$, $$2 - 3 = -1$$ and $$6 - 5.5 = 0.5$$. Their dot product with the ones column is $$0.5 - 1 + 0.5 = 0$$, and with the $$x$$ column $$0 \times 0.5 + 1 \times (-1) + 2 \times 0.5 = 0$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why must the least-squares residual be orthogonal to every feature column?</summary>

The predictions $$X\theta$$ are weighted sums of the columns of $$X$$, and together they fill a flat space, the column space. The point of a flat space closest to $$y$$ is the one where the connecting line, which is the residual vector, meets the space at a right angle. If the residual still had a nonzero dot product with some feature column, changing that feature's $$\theta_j$$ a little would make the residual shorter. Writing "all dot products are zero" as one equation, $$X^\top(y - X\hat\theta) = 0$$, gives the normal equations (see [The geometric view](#the-geometric-view)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Linear regression can only fit straight lines." Is that true?</summary>

No. "Linear" means that the prediction is a weighted sum with the parameters $$\theta$$ as weights; the features may be curved functions of $$x$$. With features $$1, x, x^2, x^3$$ the model is the cubic curve $$\theta_0 + \theta_1 x + \theta_2 x^2 + \theta_3 x^3$$. Each feature is one column of $$X$$, and the same normal equations give the best $$\theta$$; the polynomial fits in [[Overfitting and Generalization]] are made this way.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model with an intercept has two features: temperature in °C and the same temperature in °F. What happens to the normal equations, and what can you do?</summary>

A temperature of $$C$$ degrees Celsius is $$F = 1.8\,C + 32$$ degrees Fahrenheit. So the °F column is 1.8 times the °C column plus 32 times the ones column, and it adds nothing new. The columns are not linearly independent, $$X^\top X$$ has no inverse, and infinitely many $$\theta$$ fit equally well. Drop one of the two temperature columns. Or use the pseudo-inverse, which picks the shortest of these $$\theta$$, or add a ridge penalty, because $$X^\top X + \lambda I$$ has an inverse.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You have a million features and ten million examples. Why fit by gradient descent rather than the closed form?</summary>

Here $$d = 10^6$$ and $$n = 10^7$$. The closed form needs $$X^\top X$$, which costs about $$n d^2 = 10^7 \cdot 10^{12} = 10^{19}$$ operations and is a matrix with $$10^6 \times 10^6 = 10^{12}$$ entries. Solving the system adds about $$d^3 = 10^{18}$$. One gradient step costs about $$nd = 10^{13}$$, a million times less than forming $$X^\top X$$, and a mini-batch of 100 examples costs about $$100\,d = 10^8$$. Since the loss is convex, these steps lead to the same lowest loss.

</details>

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): Part I, linear regression (LMS, the normal equations, the probabilistic interpretation).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 3 "Linear Regression".
- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 9 "Linear Regression" (MLE, MAP and the Bayesian view, with the projection picture).
- [Dive into Deep Learning](https://d2l.ai/): the "Linear Regression" chapter, for the minibatch-SGD implementation.
