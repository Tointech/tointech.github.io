---
title: Regularization
updated: 2027-01-02
order: 4
tags: [foundations, regularization]
aliases: [Dropout]
---

> **Why it matters.** A flexible model can fit the accidents of its training examples and then do badly on new data (overfitting). Regularization is any change that reduces this without collecting more data. The most common form adds a penalty that keeps the weights small. It goes by different names: ridge regression for linear models, weight decay for neural networks. Another form, dropout, switches off random parts of a neural network during training.

**Builds on:** [[Overfitting and Generalization]] · [[Loss Functions]] · [[Dot Product and Norms]] · [[MAP Estimation]] · [[Expectation and Variance]]<br>**Leads to:** [[Linear Regression]] · [[Neural Networks]] · [[Momentum and Adam]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

## A penalty on complexity

Figure 1 below fits ten noisy points with a polynomial of degree 9, $$b + w_1 x + w_2 x^2 + \dots + w_9 x^9$$. Its weights $$w_1, \dots, w_9$$ can be chosen so that the curve passes through every point, but they then become huge, with opposite signs that nearly cancel at the points. Between the points they do not cancel, and the curve swings wildly. The training loss only looks at the points, so it does not mind. We therefore add a second term that prefers small weights. The **penalized objective**, the quantity we now minimize, is

$$
J(\theta) = \hat{R}(\theta) + \lambda\, \Omega(\theta) .
$$

Here $$\theta$$ stands for all the parameters of the model. $$\hat{R}(\theta)$$ is the training loss, the average loss over the $$n$$ training examples (see [[Loss Functions]]). $$\Omega(\theta) \ge 0$$ (capital omega) is the penalty: a number that grows with the size of the parameters. $$\lambda \ge 0$$ (lambda) says how much the penalty counts. With $$\lambda = 0$$ there is no penalty, and we are back to minimizing the training loss alone. With a very large $$\lambda$$ the penalty outweighs the loss, and the best choice is to make $$\Omega(\theta)$$ almost zero, whatever the data say.

The two standard penalties use [[Dot Product and Norms|norms]] of the weight vector $$w$$, which are two ways to measure its size. Take $$w = (3, -1)$$ as an example:

- **L2** (ridge regression, "weight decay"): $$\Omega(w) = \lVert w \rVert_2^2 = \sum_j w_j^2$$, the sum of the squares. For the example it is $$9 + 1 = 10$$.
- **L1** (the lasso): $$\Omega(w) = \lVert w \rVert_1 = \sum_j \lvert w_j \rvert$$, the sum of the sizes without their signs. For the example it is $$3 + 1 = 4$$.

The constant $$b$$ that the model adds to every prediction, also called the bias, is usually not penalized: it moves the whole curve up or down and does not make it swing more. For a similar reason, neural networks usually leave their biases out of weight decay, together with the scaling numbers inside their normalization layers ([[Initialization and Normalization]]).

The word bias has a second meaning, from [[Overfitting and Generalization]]: there it is the error of a model that is off on average, while variance is the scatter of its predictions from one training set to the next. A penalty lowers the variance, because the model no longer follows every noisy point. It raises the bias, because all weights are pulled toward zero. With a well-chosen $$\lambda$$ the variance falls by more than the bias rises, and the error on new data goes down.

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"degree":9,"test":true,"ridge":true,"lambda":0}'></div>
<figcaption>Figure 1. Try it: a degree-9 polynomial through ten noisy points of sin(2πx) passes through every one of them and misses the held-out points badly. Raise the ridge penalty λ: at λ ≈ 0.0001 the wiggles vanish and the held-out error drops about eightfold; keep raising it and the curve flattens toward a constant (underfitting). The best λ is the one with the lowest held-out error, and finding it is the job of a validation set, examples kept out of training for such choices.</figcaption>
</figure>

## Ridge regression in closed form

Take [[Linear Regression]], which predicts each target as a weighted sum of the features. Put the features of the $$n$$ examples in the rows of a matrix $$X \in \mathbb{R}^{n \times d}$$ (the design matrix) and the targets in $$y \in \mathbb{R}^n$$. The predictions are then $$Xw$$, one per example. Here we add up the squared errors instead of averaging them, which only changes the scale of $$\lambda$$. The ridge objective is the sum of squared errors plus the L2 penalty:

$$
J(w) = \lVert y - Xw \rVert_2^2 + \lambda \lVert w \rVert_2^2 .
$$

At the minimum the gradient is zero, and for this objective we can solve for $$w$$ directly, without small training steps (a **closed form**). One step per line, with $$I$$ the identity matrix, which has ones on its diagonal and zeros elsewhere:

$$
\nabla_w J = -2 X^\top (y - Xw) + 2 \lambda w = 0
$$

$$
X^\top X w + \lambda w = X^\top y
$$

$$
\hat w_{\text{ridge}} = (X^\top X + \lambda I)^{-1} X^\top y .
$$

Ordinary least squares, the same model without a penalty, has the solution $$(X^\top X)^{-1} X^\top y$$. The only change is $$\lambda$$ added to each diagonal entry of $$X^\top X$$. That has a second benefit. Least squares needs the inverse of $$X^\top X$$, and this inverse does not exist when one feature can be computed from the others (the same length in metres and in feet, for example) or when there are more features than examples, $$d > n$$. Ridge always has an inverse: the eigenvalues of $$X^\top X + \lambda I$$ are those of $$X^\top X$$, which are never negative, plus $$\lambda$$. So they are all positive, and a symmetric matrix with only positive eigenvalues can be inverted.

### What ridge does, direction by direction

Ridge does not shrink all weights by the same amount. What matters is how much the data vary. If a feature (or a combination of features) hardly changes from one example to the next, the data say little about its weight. Take one such combination, a direction, and let $$s$$ be the sum of its squared values over the examples. Least squares gives it some coefficient, and ridge multiplies this coefficient by $$s/(s + \lambda)$$. With $$\lambda = 1$$:

| $$s$$ | Factor $$s/(s + 1)$$ | Effect |
|---|---|---|
| 100 | 0.99 | almost untouched |
| 1 | 0.5 | halved |
| 0.01 | 0.0099 | almost zero |

So ridge shrinks most where the data vary least. That is where the least-squares estimate is unreliable: it divides by $$s$$ (shown below), and dividing by 0.01 makes any noise in the targets 100 times larger.

**Where the factor comes from.** Write the eigendecomposition $$X^\top X = \sum_j s_j u_j u_j^\top$$ ([[Eigenvalues and Eigenvectors]]): the eigenvectors $$u_j$$ are directions of length 1 that are perpendicular to each other, and the eigenvalue $$s_j \ge 0$$ measures how much the data vary along $$u_j$$. To invert a symmetric matrix, keep its eigenvectors and replace each eigenvalue by one over it. The matrix $$X^\top X + \lambda I$$ has the same eigenvectors and eigenvalues $$s_j + \lambda$$. So the ridge and the ordinary least squares (OLS) solutions are

$$
\hat w_{\text{ridge}} = \sum_j \frac{u_j^\top X^\top y}{s_j + \lambda}\, u_j, \qquad \hat w_{\text{OLS}} = \sum_j \frac{u_j^\top X^\top y}{s_j}\, u_j .
$$

Divide one by the other: along direction $$u_j$$, ridge multiplies the least-squares coefficient by

$$
\frac{s_j}{s_j + \lambda} .
$$

If $$s_j$$ is much larger than $$\lambda$$ ($$s_j \gg \lambda$$), this factor is close to 1 and the direction is almost untouched. If $$s_j$$ is much smaller than $$\lambda$$ ($$s_j \ll \lambda$$), it is close to 0. This resembles a method called [[Principal Component Analysis]], which keeps only the few directions along which the data vary the most and drops the others. Ridge does not drop them but shrinks them.

### Two nearly identical features, by hand

Take two features that are almost copies of each other, for example the same room temperature read from two thermometers. The entries of $$X^\top X$$ are dot products between the columns of features, and those of $$X^\top y$$ are dot products of each feature with the targets. Suppose the features are scaled so that each has dot product 1 with itself. Near-copies then also have a dot product close to 1 with each other, here 0.99:

$$
X^\top X = \begin{pmatrix} 1 & 0.99 \\ 0.99 & 1 \end{pmatrix}, \qquad X^\top y = \begin{pmatrix} 1 \\ 0.98 \end{pmatrix}.
$$

The eigenvectors are $$u_1 = (1, 1)/\sqrt 2$$ with $$s_1 = 1.99$$ (the shared direction) and $$u_2 = (1, -1)/\sqrt 2$$ with $$s_2 = 0.01$$ (the difference between the features, which the data barely determine). The projections of $$X^\top y$$ are $$u_1^\top X^\top y = 1.98/\sqrt 2 = 1.400$$ and $$u_2^\top X^\top y = 0.02/\sqrt 2 = 0.0141$$.

- **Least squares** ($$\lambda = 0$$): coefficients $$1.400 / 1.99 = 0.704$$ along $$u_1$$ and $$0.0141 / 0.01 = 1.414$$ along $$u_2$$. Add the two directions back together: $$w = 0.704\,u_1 + 1.414\,u_2$$, whose entries are $$(0.704 + 1.414)/\sqrt 2 = 1.497$$ and $$(0.704 - 1.414)/\sqrt 2 = -0.503$$ (computed before rounding). The two features differ by only 0.02 in $$X^\top y$$, yet their weights came out as 1.5 and −0.5.
- **Ridge, $$\lambda = 0.1$$**: the factors $$s/(s + \lambda)$$ are $$1.99 / 2.09 = 0.95$$ and $$0.01 / 0.11 = 0.09$$. Multiplied by them, the coefficients become $$0.670$$ and $$0.129$$, so $$w = (0.565, 0.383)$$.
- **Ridge, $$\lambda = 1$$**: the factors are $$1.99 / 2.99 = 0.67$$ and $$0.01 / 1.01 = 0.01$$, so $$w = (0.341, 0.321)$$. The weights are almost equal, and both are smaller.

As $$\lambda$$ grows, ridge first removes the difference direction, which the data barely determine, and then slowly shrinks the shared one. The two near-copies end up with almost the same weight. That makes sense, because they carry almost the same information.

## The Bayesian view of penalties

A penalty can also be read as a belief about the weights that we hold before seeing the data, called a **prior**. Two assumptions go in:

- **The data.** Each target $$y_i$$ is the prediction $$w^\top x_i$$ plus bell-shaped noise with standard deviation $$\sigma$$, written $$y_i \sim \mathcal{N}(w^\top x_i, \sigma^2)$$.
- **The prior.** Each weight is probably small: it follows a bell curve around 0 with standard deviation $$\tau$$, written $$w_j \sim \mathcal{N}(0, \tau^2)$$.

[[MAP Estimation]] picks the weights that are most probable given both. That means making $$\log p(y \mid X, w) + \log p(w)$$ as large as possible, or its negative as small as possible. With this **Gaussian prior** the negative is

$$
-\log p(y \mid X, w) - \log p(w) = \frac{1}{2\sigma^2} \sum_i (y_i - w^\top x_i)^2 + \frac{1}{2\tau^2} \sum_j w_j^2 + \text{const}.
$$

Multiply everything by $$2\sigma^2$$, which does not move the minimum. The first term becomes the sum of squared errors and the second becomes $$\frac{\sigma^2}{\tau^2} \sum_j w_j^2$$. This is ridge with $$\lambda = \sigma^2 / \tau^2$$. So the penalty is strong when we firmly believe in small weights (small $$\tau$$) or when the data are noisy and deserve less trust (large $$\sigma$$).

With a **Laplace prior** $$p(w_j) \propto \exp(-\lvert w_j \rvert / b)$$, where $$b > 0$$ sets the width (it is not the constant $$b$$ from above) and $$\propto$$ means "proportional to", the log-prior is $$-\sum_j \lvert w_j \rvert / b$$ plus a constant. Its negative is an L1 penalty, which gives the lasso. Compared with the bell curve, the Laplace density has a sharp peak at zero and gives more probability to large values. It says "most weights are close to zero, a few can be large". The prior itself never makes a weight exactly zero. The lasso's exact zeros come from taking the single most probable $$w$$, as the next section shows.

## Why L1 gives exactly zero weights

**The one-dimensional case shows the mechanism.** Suppose the loss alone would give a weight the value $$z$$. Model the loss as half the squared distance to $$z$$, $$\tfrac12 (w - z)^2$$, and add a penalty that pulls the weight toward 0: $$\tfrac{\lambda}{2} w^2$$ for L2 or $$\lambda \lvert w \rvert$$ for L1. (The halves only make the derivatives shorter.) With $$\lambda = 1$$ the best weights are:

| $$z$$ | Weight with L2 | Weight with L1 |
|---|---|---|
| 3 | 1.5 | 2 |
| 0.6 | 0.3 | 0 |

L2 divides $$z$$ by $$1 + \lambda = 2$$. L1 subtracts $$\lambda = 1$$ and stops at 0, so 0.6 becomes 0 and not −0.4. Here is where the two rules come from.

**L2.** Set the derivative to zero:

$$
\min_w \tfrac12 (w - z)^2 + \tfrac{\lambda}{2} w^2 \quad\Rightarrow\quad w - z + \lambda w = 0 \quad\Rightarrow\quad w = \frac{z}{1 + \lambda}.
$$

The weight shrinks by a constant factor but is never exactly zero unless $$z$$ is.

**L1.** Minimize $$\tfrac12 (w - z)^2 + \lambda \lvert w \rvert$$. The penalty $$\lvert w \rvert$$ has a sharp corner at 0, where it has no derivative, so there are three cases:

1. For $$w > 0$$ the derivative is $$w - z + \lambda$$, which is zero at $$w = z - \lambda$$. This is positive only if $$z > \lambda$$.
2. For $$w < 0$$, by symmetry, $$w = z + \lambda$$. This is negative only if $$z < -\lambda$$.
3. Otherwise, when $$\lvert z \rvert \le \lambda$$, neither side has a minimum of its own, so the minimum sits at the corner, $$w = 0$$.

Together they give the **soft-thresholding** rule: make $$z$$ smaller by $$\lambda$$ without letting it cross zero, and keep its sign ($$\operatorname{sign}(z)$$ is +1 or −1):

$$
w = \operatorname{sign}(z)\, \max(\lvert z \rvert - \lambda, 0).
$$

The reason for the difference is in the penalty's slope: the L2 penalty's pull, $$\lambda w$$, fades as $$w$$ approaches zero, while the L1 pull stays $$\lambda$$ all the way down, enough to hold a weak weight at exactly zero.

**The geometry shows it in several dimensions.** Adding a penalty has the same effect as setting a limit: minimize the loss, but only among weights with $$\Omega(w) \le t$$. Each $$\lambda$$ corresponds to some limit $$t$$ ([[Lagrange Multipliers]]). With two weights, the allowed region is a diamond for L1 and a disc for L2. Both are called balls. A **contour** is a curve on which the loss has the same value everywhere. Start at the lowest loss and let the contours grow: the first point where one touches the allowed region is the solution.

<figure class="nb-fig">
<svg viewBox="0 0 580 250" width="580" role="img" aria-label="L1 diamond and L2 circle constraint regions touching elliptical loss contours; the L1 solution lands on a corner where w2 = 0">
<line class="ax" x1="15" y1="125" x2="275" y2="125"/>
<line class="ax" x1="90" y1="215" x2="90" y2="35"/>
<text class="ts" x="268" y="140">w₁</text><text class="ts" x="96" y="42">w₂</text>
<path class="fm" d="M148.0,125.0 L90.0,67.0 L32.0,125.0 L90.0,183.0 Z"/><path class="c1 thick" d="M148.0,125.0 L90.0,67.0 L32.0,125.0 L90.0,183.0 Z"/>
<path class="c2 thick" d="M278.3,109.9 L276.2,100.6 L272.3,91.3 L266.8,82.3 L259.8,73.7 L251.4,65.9 L242.0,58.9 L231.6,53.0 L220.7,48.3 L209.3,44.9 L197.9,42.9 L186.7,42.4 L176.0,43.3 L166.0,45.7 L157.0,49.4 L149.1,54.5 L142.7,60.7 L137.9,67.9 L134.7,75.9 L133.3,84.6 L133.7,93.7 L135.8,103.0 L139.7,112.3 L145.2,121.3 L152.2,129.9 L160.6,137.7 L170.0,144.7 L180.4,150.6 L191.3,155.3 L202.7,158.7 L214.1,160.7 L225.3,161.2 L236.0,160.3 L246.0,157.9 L255.0,154.2 L262.9,149.1 L269.3,142.9 L274.1,135.7 L277.3,127.7 L278.7,119.0 Z"/>
<path class="c2" d="M254.5,107.2 L253.1,101.0 L250.5,94.7 L246.8,88.7 L242.1,83.0 L236.5,77.7 L230.1,73.0 L223.2,69.1 L215.8,65.9 L208.2,63.6 L200.6,62.3 L193.1,61.9 L185.9,62.6 L179.1,64.2 L173.1,66.7 L167.9,70.0 L163.6,74.2 L160.3,79.0 L158.2,84.4 L157.2,90.3 L157.5,96.4 L158.9,102.6 L161.5,108.9 L165.2,114.9 L169.9,120.6 L175.5,125.9 L181.9,130.6 L188.8,134.5 L196.2,137.7 L203.8,140.0 L211.4,141.3 L218.9,141.7 L226.1,141.0 L232.9,139.4 L238.9,136.9 L244.1,133.6 L248.4,129.4 L251.7,124.6 L253.8,119.2 L254.8,113.3 Z"/>
<path class="c2" d="M231.1,104.6 L230.3,101.4 L229.0,98.2 L227.1,95.0 L224.6,92.1 L221.7,89.4 L218.5,86.9 L214.9,84.9 L211.1,83.3 L207.2,82.1 L203.2,81.4 L199.3,81.2 L195.6,81.5 L192.1,82.4 L189.0,83.7 L186.3,85.4 L184.1,87.6 L182.4,90.0 L181.3,92.8 L180.8,95.8 L180.9,99.0 L181.7,102.2 L183.0,105.4 L184.9,108.6 L187.4,111.5 L190.3,114.2 L193.5,116.7 L197.1,118.7 L200.9,120.3 L204.8,121.5 L208.8,122.2 L212.7,122.4 L216.4,122.1 L219.9,121.2 L223.0,119.9 L225.7,118.2 L227.9,116.0 L229.6,113.6 L230.7,110.8 L231.2,107.8 Z"/>
<circle class="f2" cx="206.0" cy="101.8" r="3.5"/><text class="ts tc" x="206.0" y="117.8">ŵ (no penalty)</text>
<circle class="f3" cx="148.0" cy="125.0" r="5"/>
<text class="tb" x="20" y="22">L1: ‖w‖₁ ≤ 1</text>
<line class="ax" x1="305" y1="125" x2="565" y2="125"/>
<line class="ax" x1="380" y1="215" x2="380" y2="35"/>
<text class="ts" x="558" y="140">w₁</text><text class="ts" x="386" y="42">w₂</text>
<path class="fm" d="M438.0,125.0 L437.5,117.4 L436.0,110.0 L433.6,102.8 L430.2,96.0 L426.0,89.7 L421.0,84.0 L415.3,79.0 L409.0,74.8 L402.2,71.4 L395.0,69.0 L387.6,67.5 L380.0,67.0 L372.4,67.5 L365.0,69.0 L357.8,71.4 L351.0,74.8 L344.7,79.0 L339.0,84.0 L334.0,89.7 L329.8,96.0 L326.4,102.8 L324.0,110.0 L322.5,117.4 L322.0,125.0 L322.5,132.6 L324.0,140.0 L326.4,147.2 L329.8,154.0 L334.0,160.3 L339.0,166.0 L344.7,171.0 L351.0,175.2 L357.8,178.6 L365.0,181.0 L372.4,182.5 L380.0,183.0 L387.6,182.5 L395.0,181.0 L402.2,178.6 L409.0,175.2 L415.3,171.0 L421.0,166.0 L426.0,160.3 L430.2,154.0 L433.6,147.2 L436.0,140.0 L437.5,132.6 Z"/><path class="c1 thick" d="M438.0,125.0 L437.5,117.4 L436.0,110.0 L433.6,102.8 L430.2,96.0 L426.0,89.7 L421.0,84.0 L415.3,79.0 L409.0,74.8 L402.2,71.4 L395.0,69.0 L387.6,67.5 L380.0,67.0 L372.4,67.5 L365.0,69.0 L357.8,71.4 L351.0,74.8 L344.7,79.0 L339.0,84.0 L334.0,89.7 L329.8,96.0 L326.4,102.8 L324.0,110.0 L322.5,117.4 L322.0,125.0 L322.5,132.6 L324.0,140.0 L326.4,147.2 L329.8,154.0 L334.0,160.3 L339.0,166.0 L344.7,171.0 L351.0,175.2 L357.8,178.6 L365.0,181.0 L372.4,182.5 L380.0,183.0 L387.6,182.5 L395.0,181.0 L402.2,178.6 L409.0,175.2 L415.3,171.0 L421.0,166.0 L426.0,160.3 L430.2,154.0 L433.6,147.2 L436.0,140.0 L437.5,132.6 Z"/>
<path class="c2 thick" d="M560.2,109.0 L558.3,100.7 L554.8,92.5 L550.0,84.5 L543.7,76.9 L536.3,69.9 L527.9,63.7 L518.8,58.5 L509.0,54.3 L499.0,51.3 L488.8,49.5 L478.9,49.1 L469.3,49.9 L460.5,52.0 L452.5,55.3 L445.5,59.8 L439.8,65.3 L435.5,71.7 L432.7,78.8 L431.5,86.5 L431.8,94.6 L433.7,102.9 L437.2,111.1 L442.0,119.1 L448.3,126.7 L455.7,133.7 L464.1,139.9 L473.2,145.1 L483.0,149.3 L493.0,152.3 L503.2,154.1 L513.1,154.5 L522.7,153.7 L531.5,151.6 L539.5,148.3 L546.5,143.8 L552.2,138.3 L556.5,131.9 L559.3,124.8 L560.5,117.1 Z"/>
<path class="c2" d="M539.1,106.6 L537.8,101.1 L535.5,95.5 L532.2,90.2 L528.0,85.1 L523.1,80.4 L517.4,76.3 L511.3,72.7 L504.7,69.9 L498.0,67.9 L491.2,66.7 L484.5,66.4 L478.1,67.0 L472.2,68.4 L466.8,70.6 L462.1,73.6 L458.3,77.3 L455.4,81.6 L453.6,86.4 L452.7,91.6 L452.9,97.0 L454.2,102.5 L456.5,108.1 L459.8,113.4 L464.0,118.5 L468.9,123.2 L474.6,127.3 L480.7,130.9 L487.3,133.7 L494.0,135.7 L500.8,136.9 L507.5,137.2 L513.9,136.6 L519.8,135.2 L525.2,133.0 L529.9,130.0 L533.7,126.3 L536.6,122.0 L538.4,117.2 L539.3,112.0 Z"/>
<path class="c2" d="M518.2,104.3 L517.6,101.4 L516.4,98.6 L514.7,95.8 L512.5,93.2 L510.0,90.8 L507.1,88.6 L503.9,86.8 L500.5,85.4 L497.0,84.3 L493.5,83.7 L490.1,83.5 L486.8,83.8 L483.7,84.5 L480.9,85.7 L478.5,87.2 L476.5,89.2 L475.1,91.4 L474.1,93.8 L473.6,96.5 L473.8,99.3 L474.4,102.2 L475.6,105.0 L477.3,107.8 L479.5,110.4 L482.0,112.8 L484.9,115.0 L488.1,116.8 L491.5,118.2 L495.0,119.3 L498.5,119.9 L501.9,120.1 L505.2,119.8 L508.3,119.1 L511.1,117.9 L513.5,116.4 L515.5,114.4 L516.9,112.2 L517.9,109.8 L518.4,107.1 Z"/>
<circle class="f2" cx="496.0" cy="101.8" r="3.5"/><text class="ts tc" x="496.0" y="117.8">ŵ (no penalty)</text>
<circle class="f3" cx="434.4" cy="104.9" r="5"/>
<text class="tb" x="310" y="22">L2: ‖w‖₂ ≤ 1</text>
<text class="ts" x="96" y="240">solution (1, 0): w₂ = 0 exactly</text>
<text class="ts" x="386" y="240">solution (0.94, 0.35)</text>
</svg>
<figcaption>Figure 2. The same quadratic loss (orange contours, unpenalized minimum ŵ = (2, 0.4)) constrained to an L1 ball (left) and an L2 ball (right) of radius 1. The constrained solution (green) is where the contours first touch the ball. The diamond's corners stick out toward the contours, so the L1 solution lands on the corner (1, 0) with w₂ exactly zero; the circle has no corners, and the L2 solution (0.94, 0.35) keeps both weights.</figcaption>
</figure>

With $$d$$ weights the L1 ball has $$2d$$ corners, all on the coordinate axes, where every weight but one is zero. On its edges, too, many weights are zero. These corners and edges stick out, so the growing contours usually touch one of them first. That is why the lasso performs **feature selection**: it returns a model that uses only some of the features. This is useful when there are many features and you believe that few of them matter. It has a price. When two features carry nearly the same information, the lasso tends to keep one and drop the other, and small changes in the data can decide which, while ridge would share the weight. The **elastic net** uses both penalties, $$\lambda_1 \lVert w \rVert_1 + \lambda_2 \lVert w \rVert_2^2$$: it still sets weights to zero, but tends to keep similar features together.

## Choosing λ

$$\lambda$$ is a **hyperparameter**, a setting you choose yourself instead of letting training find it. The training loss cannot be used to choose it, because without a penalty the training loss is always lowest. So train one model for each candidate $$\lambda$$ and keep the one with the lowest error on validation data, examples not used for training ([[Train, Validation and Test Sets]]). The best value can be 0.0001 in one problem and 10 in another, so try values that grow by a factor of ten, for example $$10^{-6}, 10^{-5}, \dots, 10^{2}$$, and then try a few more near the best one. Figure 1 shows what to expect: as $$\lambda$$ grows, the held-out error first falls, because the curve stops swinging, and then rises, because the curve becomes too flat to follow the wave.

The same works for models that predict a class. Figure 3 shows a small neural network that separates red from green points. Its **decision boundary** is the line where its answer changes from one class to the other. The size of the network stays the same and only $$\lambda$$ changes. With a weak penalty the boundary draws small islands around single points, and with a strong one it is smooth and ignores them. So you can limit a model without making it smaller. This is usually the better way, because $$\lambda$$ can be adjusted in fine steps, while a network that is too small cannot learn a complicated pattern even when the data support it.

<figure class="nb-fig">
<img src="/assets/img/notebook/regularization-decision-regions-lambda.png" alt="Three panels of the same two-class data set of red and green points, each showing the decision regions of a neural network with 20 hidden neurons. With lambda = 0.001 the regions have thin fingers and islands around individual points; with lambda = 0.01 the boundary is a single curved line; with lambda = 0.1 it is almost straight." width="640" loading="lazy">
<figcaption>Figure 3. Decision regions of the same network (one hidden layer of 20 neurons) trained on the same 2-D data with an L2 penalty of strength λ = 0.001, 0.01 and 0.1. Capacity is unchanged; only the penalty grows, and the boundary goes from fitting individual points to a smooth curve.
<span class="nb-credit">Source: Andrej Karpathy, <a href="https://cs231n.github.io/neural-networks-1/">CS231n: Neural Networks Part 1</a>, "Setting number of layers and their sizes". MIT.</span></figcaption>
</figure>

Two practical points. First, standardize the features: subtract the mean of each one and divide by its standard deviation. The penalty treats all weights alike, but the size of a weight depends on the unit. A length of 2 m is 2000 mm, so in millimetres its weight is 1000 times smaller, and it would hardly be penalized. Second, the right $$\lambda$$ depends on the number of examples $$n$$. When the loss is an average, as in the first formula of this note, the best $$\lambda$$ for L2 shrinks roughly like $$1/n$$: with more data the average loss is a more reliable guide, and the prior belief in small weights should count less. (For the lasso with few useful features it shrinks more slowly, roughly like $$1/\sqrt{n}$$.) When the loss is a sum, as in the ridge formula, the best value stays near the $$\sigma^2/\tau^2$$ of the Bayesian view, because the sum itself grows with every new example. Libraries use both forms (in scikit-learn, `Ridge` sums and `Lasso` averages), so check which one you have before copying a value.

## Regularization without a penalty term

In deep learning, the training of neural networks with many layers, much of the regularization comes from how you train, not from a term in the loss.

**Weight decay.** Training moves the weights in small steps against the gradient, and the learning rate $$\eta$$ sets the size of a step ([[Gradient Descent]]). One such step on $$\hat{R}(w) + \frac{\lambda}{2} \lVert w \rVert^2$$ is

$$
w \leftarrow w - \eta \big(\nabla \hat{R}(w) + \lambda w\big) = (1 - \eta\lambda)\, w - \eta \nabla \hat{R}(w),
$$

so every step first shrinks ("decays") the weights by a factor $$1 - \eta\lambda$$. With $$\eta = 0.1$$ and $$\lambda = 0.01$$ the factor is 0.999: each step takes 0.1% off every weight. For this plain kind of step, the L2 penalty and weight decay are the same thing.

For [[Momentum and Adam|Adam]], another common training method, they are not. Adam divides each weight's step by the typical size of that weight's past gradients. An L2 term in the loss adds $$\lambda w$$ to the gradient, so it is divided too, and weights with large gradients get much less decay than intended. **AdamW** separates the two: it applies the decay $$-\eta \lambda w$$ directly, without dividing it. AdamW, often with $$\lambda$$ around 0.1, is a common default for training [[Transformer|Transformers]], the type of network behind large language models.

**Early stopping.** Measure the validation loss regularly during training, save the model each time (a checkpoint), and keep the one where it was lowest. This works much like ridge. Training starts from small weights, and the directions in which the data barely vary (small $$s_j$$) have small gradients, so their weights grow last. Stopping early leaves them near zero. For a loss that is quadratic in the weights the two are approximately equivalent, with $$\lambda$$ roughly $$1/(\eta t)$$ after $$t$$ steps: more training acts like a weaker penalty (Deep Learning book, section 7.8). The number of steps is then a hyperparameter like $$\lambda$$.

**Data augmentation.** Train on altered copies of the examples: for images, random crops, mirror images, shifted colours or a little noise. The label stays the same, because a mirrored cat is still a cat. This tells the model which changes should not matter, and it sees many more different images than were collected. For image models it is often the most effective way to regularize. [[Contrastive Learning]], which learns from images without labels, is built on it.

**Other sources.** Label smoothing ([[Softmax]]) asks a classifier to predict, say, 0.9 for the correct class instead of 1. A probability of exactly 1 would need an infinitely large score, so this keeps the scores from growing without limit. [[Stochastic Gradient Descent]] computes each step from a small random part of the data, which makes the steps noisy. This noise is believed to lead training to flatter solutions, where small changes of the weights hardly change the loss, and these may do better on new data. The layout of the network and its [[Initialization and Normalization|normalization layers]] also influence which functions it learns easily. The last method, dropout, needs a section of its own.

## Dropout

### The rule

A neural network is built from many small **units**, arranged in layers. Each unit computes a number, its **activation**, and passes it on to the next layer ([[Neural Networks]]). During training, the activation $$a_i$$ of each unit is multiplied by a random number $$m_i$$ that is either 0 or 1. It is 0 with probability $$p$$, the **dropout rate**, and then the unit is switched off for this example. It is 1 with probability $$1 - p$$, and then the activation passes through. This is written $$m_i \sim \mathrm{Bernoulli}(1 - p)$$, and all the $$m_i$$ together are called the **mask**. A fresh mask is drawn for every example and every step. When the trained network is used (at test time), all units are on.

<figure class="nb-fig">
<svg viewBox="0 0 560 230" width="560" role="img" aria-label="The same network with two different random dropout masks: crossed-out units and their connections are removed">
<line class="cm thin" x1="40" y1="61" x2="115" y2="43"/>
<line class="cm thin" x1="40" y1="61" x2="115" y2="115"/>
<line class="cm thin" x1="40" y1="61" x2="115" y2="187"/>
<line class="cm thin" x1="40" y1="97" x2="115" y2="43"/>
<line class="cm thin" x1="40" y1="97" x2="115" y2="115"/>
<line class="cm thin" x1="40" y1="97" x2="115" y2="187"/>
<line class="cm thin" x1="40" y1="133" x2="115" y2="43"/>
<line class="cm thin" x1="40" y1="133" x2="115" y2="115"/>
<line class="cm thin" x1="40" y1="133" x2="115" y2="187"/>
<line class="cm thin" x1="40" y1="169" x2="115" y2="43"/>
<line class="cm thin" x1="40" y1="169" x2="115" y2="115"/>
<line class="cm thin" x1="40" y1="169" x2="115" y2="187"/>
<line class="cm thin" x1="115" y1="43" x2="190" y2="79"/>
<line class="cm thin" x1="115" y1="43" x2="190" y2="151"/>
<line class="cm thin" x1="115" y1="115" x2="190" y2="79"/>
<line class="cm thin" x1="115" y1="115" x2="190" y2="151"/>
<line class="cm thin" x1="115" y1="187" x2="190" y2="79"/>
<line class="cm thin" x1="115" y1="187" x2="190" y2="151"/>
<line class="cm thin" x1="190" y1="79" x2="265" y2="97"/>
<line class="cm thin" x1="190" y1="79" x2="265" y2="133"/>
<line class="cm thin" x1="190" y1="151" x2="265" y2="97"/>
<line class="cm thin" x1="190" y1="151" x2="265" y2="133"/>
<circle class="f3" cx="40" cy="61" r="10"/>
<circle class="f3" cx="40" cy="97" r="10"/>
<circle class="f3" cx="40" cy="133" r="10"/>
<circle class="f3" cx="40" cy="169" r="10"/>
<circle class="f1" cx="115" cy="43" r="10"/>
<circle class="fb" cx="115" cy="79" r="10"/><circle class="cm dash" cx="115" cy="79" r="10"/>
<path class="c2 thick" d="M109,73 L121,85 M109,85 L121,73"/>
<circle class="f1" cx="115" cy="115" r="10"/>
<circle class="fb" cx="115" cy="151" r="10"/><circle class="cm dash" cx="115" cy="151" r="10"/>
<path class="c2 thick" d="M109,145 L121,157 M109,157 L121,145"/>
<circle class="f1" cx="115" cy="187" r="10"/>
<circle class="fb" cx="190" cy="43" r="10"/><circle class="cm dash" cx="190" cy="43" r="10"/>
<path class="c2 thick" d="M184,37 L196,49 M184,49 L196,37"/>
<circle class="f1" cx="190" cy="79" r="10"/>
<circle class="fb" cx="190" cy="115" r="10"/><circle class="cm dash" cx="190" cy="115" r="10"/>
<path class="c2 thick" d="M184,109 L196,121 M184,121 L196,109"/>
<circle class="f1" cx="190" cy="151" r="10"/>
<circle class="fb" cx="190" cy="187" r="10"/><circle class="cm dash" cx="190" cy="187" r="10"/>
<path class="c2 thick" d="M184,181 L196,193 M184,193 L196,181"/>
<circle class="f3" cx="265" cy="97" r="10"/>
<circle class="f3" cx="265" cy="133" r="10"/>
<text class="tb tc" x="152" y="22">one example, step 1: mask 1</text>
<line class="cm thin" x1="320" y1="61" x2="395" y2="79"/>
<line class="cm thin" x1="320" y1="61" x2="395" y2="151"/>
<line class="cm thin" x1="320" y1="97" x2="395" y2="79"/>
<line class="cm thin" x1="320" y1="97" x2="395" y2="151"/>
<line class="cm thin" x1="320" y1="133" x2="395" y2="79"/>
<line class="cm thin" x1="320" y1="133" x2="395" y2="151"/>
<line class="cm thin" x1="320" y1="169" x2="395" y2="79"/>
<line class="cm thin" x1="320" y1="169" x2="395" y2="151"/>
<line class="cm thin" x1="395" y1="79" x2="470" y2="43"/>
<line class="cm thin" x1="395" y1="79" x2="470" y2="115"/>
<line class="cm thin" x1="395" y1="79" x2="470" y2="151"/>
<line class="cm thin" x1="395" y1="79" x2="470" y2="187"/>
<line class="cm thin" x1="395" y1="151" x2="470" y2="43"/>
<line class="cm thin" x1="395" y1="151" x2="470" y2="115"/>
<line class="cm thin" x1="395" y1="151" x2="470" y2="151"/>
<line class="cm thin" x1="395" y1="151" x2="470" y2="187"/>
<line class="cm thin" x1="470" y1="43" x2="545" y2="97"/>
<line class="cm thin" x1="470" y1="43" x2="545" y2="133"/>
<line class="cm thin" x1="470" y1="115" x2="545" y2="97"/>
<line class="cm thin" x1="470" y1="115" x2="545" y2="133"/>
<line class="cm thin" x1="470" y1="151" x2="545" y2="97"/>
<line class="cm thin" x1="470" y1="151" x2="545" y2="133"/>
<line class="cm thin" x1="470" y1="187" x2="545" y2="97"/>
<line class="cm thin" x1="470" y1="187" x2="545" y2="133"/>
<circle class="f3" cx="320" cy="61" r="10"/>
<circle class="f3" cx="320" cy="97" r="10"/>
<circle class="f3" cx="320" cy="133" r="10"/>
<circle class="f3" cx="320" cy="169" r="10"/>
<circle class="fb" cx="395" cy="43" r="10"/><circle class="cm dash" cx="395" cy="43" r="10"/>
<path class="c2 thick" d="M389,37 L401,49 M389,49 L401,37"/>
<circle class="f1" cx="395" cy="79" r="10"/>
<circle class="fb" cx="395" cy="115" r="10"/><circle class="cm dash" cx="395" cy="115" r="10"/>
<path class="c2 thick" d="M389,109 L401,121 M389,121 L401,109"/>
<circle class="f1" cx="395" cy="151" r="10"/>
<circle class="fb" cx="395" cy="187" r="10"/><circle class="cm dash" cx="395" cy="187" r="10"/>
<path class="c2 thick" d="M389,181 L401,193 M389,193 L401,181"/>
<circle class="f1" cx="470" cy="43" r="10"/>
<circle class="fb" cx="470" cy="79" r="10"/><circle class="cm dash" cx="470" cy="79" r="10"/>
<path class="c2 thick" d="M464,73 L476,85 M464,85 L476,73"/>
<circle class="f1" cx="470" cy="115" r="10"/>
<circle class="f1" cx="470" cy="151" r="10"/>
<circle class="f1" cx="470" cy="187" r="10"/>
<circle class="f3" cx="545" cy="97" r="10"/>
<circle class="f3" cx="545" cy="133" r="10"/>
<text class="tb tc" x="432" y="22">the same example, step 2: mask 2</text>
<text class="ts tc" x="280" y="220">each hidden unit is dropped with probability p = 0.5; a fresh mask every step</text>
</svg>
<figcaption>Figure 4. The same network with two random dropout masks, for one training example in two steps. Dropped units (crossed out) and all their connections vanish for that example, so each mask trains a different thinned subnetwork that shares weights with all the others.</figcaption>
</figure>

### Inverted dropout keeps the expectation

If training sees each unit only a fraction $$1 - p$$ of the time, the next layer gets inputs that are on average smaller during training than at test time. **Inverted dropout**, the version built into the common software libraries such as PyTorch, fixes this during training by dividing the kept activations by $$1 - p$$:

$$
\tilde a_i = \frac{m_i}{1 - p}\, a_i .
$$

Its [[Expectation]] over the mask, using $$\mathbb{E}[m_i] = 1 - p$$:

$$
\mathbb{E}[\tilde a_i] = \frac{\mathbb{E}[m_i]}{1 - p}\, a_i = \frac{1 - p}{1 - p}\, a_i = a_i .
$$

So the expected training activation equals the test-time activation, and nothing needs to be corrected when the network is used: switch dropout off (in PyTorch, `model.eval()`) and run it as is. If you forget to switch it off, random units keep dropping out, so the same input gives a different answer each time and accuracy falls.

**By hand.** Take a layer of four units with activations $$a = (2, 4, 6, 8)$$ and $$p = 0.5$$, so kept activations are multiplied by $$1 / 0.5 = 2$$. If the mask is $$(1, 0, 1, 0)$$, the next layer receives $$\tilde a = (2 \cdot 2,\ 0,\ 2 \cdot 6,\ 0) = (4, 0, 12, 0)$$. Over all $$2^4 = 16$$ equally likely masks, each entry is $$2 a_i$$ in half of them and $$0$$ in the other half, so its average is $$a_i$$: $$(2, 4, 6, 8)$$ again. Only the average is unchanged; single values jump around. The variance of a Bernoulli variable that is 1 with probability $$1 - p$$ is $$p(1 - p)$$, so the variance of each entry is

$$
\operatorname{Var}[\tilde a_i] = a_i^2\, \frac{\operatorname{Var}[m_i]}{(1 - p)^2} = a_i^2\, \frac{p(1-p)}{(1-p)^2} = a_i^2\, \frac{p}{1 - p},
$$

which is $$a_i^2$$ at $$p = 0.5$$: a standard deviation as large as the activation itself.

### Why dropout regularizes

**An ensemble of thinned networks.** An ensemble is a group of models whose predictions are averaged. A network with $$n$$ units that can be dropped has $$2^n$$ subnetworks, one per mask, because each unit is either on or off. They all share the same weights, and each training example trains one of them. At test time, the full network gives approximately the average prediction of all $$2^n$$ subnetworks. For a single linear layer this is exact; when nonlinear functions follow, it is an approximation. Averaging many models lowers the variance ([[Overfitting and Generalization]]), and dropout gets this while training only one network.

**No co-adaptation.** Co-adaptation means that units only work together, for example one unit that corrects the mistakes of one specific other unit. With dropout the partner is often missing, so each unit has to compute something useful on its own. Several units then tend to learn similar things, and the network does not depend on any single one.

**For a linear model it is an L2 penalty.** Dropping inputs at random makes the prediction jump. Dropping an input with weight 5 changes it five times as much as dropping the same input with weight 1, so large weights give noisy predictions and a larger average error. Training to lower the average error therefore keeps the weights small, as ridge does.

<details class="nb-more" markdown="1">
<summary markdown="span">The calculation for linear regression</summary>

Take linear regression with dropout on the inputs: prediction $$\hat y = \sum_j w_j x_j \tilde m_j$$ with $$\tilde m_j = m_j / (1 - p)$$, so $$\mathbb{E}[\tilde m_j] = 1$$ and $$\operatorname{Var}[\tilde m_j] = p / (1 - p)$$. The expected squared error for one example splits into squared bias and variance (as in [[Expectation and Variance]]):

$$
\mathbb{E}\big[(y - \hat y)^2\big] = \big(y - \mathbb{E}[\hat y]\big)^2 + \operatorname{Var}[\hat y]
$$

$$
= \Big(y - \sum_j w_j x_j\Big)^2 + \sum_j w_j^2 x_j^2\, \frac{p}{1 - p},
$$

using independent masks so the variances add. Summed over the data, dropout minimizes the ordinary squared loss plus $$\frac{p}{1 - p} \sum_j w_j^2 \sum_i x_{ij}^2$$: a ridge penalty in which each weight is penalized in proportion to how large its feature is. At $$p = 0.5$$ the factor $$p/(1-p)$$ is 1; at $$p = 0.1$$ it is 0.11.

</details>

### Dropout in practice

- **Where.** In plain networks whose layers connect every unit to every unit of the next layer (MLPs), dropout goes after the hidden layers, the ones between input and output, with $$p$$ around 0.1 to 0.5 (0.5 was the original default for large layers). It is rarely used on the inputs, and then with small $$p$$. Networks for images ([[CNN]]) use it less, because data augmentation and [[Initialization and Normalization|batch normalization]], which rescales the activations of each small group of examples, already regularize them.
- **In the [[Transformer]].** This network, used for text, is a stack of blocks, each made of smaller steps called sub-layers. The original version used $$p = 0.1$$ on the output of every sub-layer and on the [[Embeddings]], the vectors that represent the input words. Implementations commonly also apply it to the [[Attention]] weights, the numbers that say how much each word looks at each other word.
- **In large language models.** Many of them are trained with no dropout at all. Their first, long training (pretraining) uses so much text that the model sees each passage about once. It can hardly memorize what it does not see again, so there is little overfitting to prevent, and dropout would only slow the learning down. Dropout is used again when such a model is then trained further on a small dataset for a special task (fine-tuning), where the same examples are seen many times.
- **Uncertainty.** Keep dropout on at test time and run the same input through the network several times. Each run uses another mask, so the predictions differ. This is called "Monte Carlo dropout". If they differ a lot, the network is less sure, so their spread is sometimes used as a rough measure of uncertainty.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">In the one-dimensional problem with $$\lambda = 0.5$$, the unpenalized values are $$z = 2, -0.3, -1$$. What weights do the L1 rule and the L2 rule $$w = z/(1 + \lambda)$$ give?</summary>

L1 (soft-thresholding) subtracts 0.5 from the size of $$z$$, stops at zero and keeps the sign. The sizes $$2, 0.3, 1$$ become $$1.5, 0, 0.5$$, so the weights are $$1.5, 0, -0.5$$. L2 divides each value by $$1 + 0.5 = 1.5$$: $$1.33, -0.2, -0.67$$. Only L1 sets the weight with the smallest $$z$$ exactly to zero.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does ridge regression give stable weights when two features are nearly copies of each other, where least squares gives huge opposite-sign weights?</summary>

Along each eigendirection of $$X^\top X$$, ridge multiplies the least-squares coefficient by $$s_j/(s_j + \lambda)$$. The difference between two near-copies is a direction with tiny $$s_j$$, where least squares divides noise by almost zero; ridge shrinks that direction nearly to zero and leaves the well-determined shared direction almost untouched (see [What ridge does, direction by direction](#what-ridge-does-direction-by-direction)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Someone picks $$\lambda$$ by trying a grid of values and keeping the one with the lowest training loss. What will they get?</summary>

Always the smallest $$\lambda$$ on the grid. A larger $$\lambda$$ makes the model care less about fitting the training data, so the training loss can only stay equal or get worse as $$\lambda$$ grows. $$\lambda$$ must be chosen on validation data, which was not used for training.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A network uses inverted dropout with $$p = 0.2$$. Should you multiply the activations by 0.8 at test time?</summary>

No. During training the kept units were already divided by $$1 - p = 0.8$$ (an activation of 4 becomes 5 when kept), so the expected training activation equals the plain one. At test time just switch dropout off (`model.eval()` in PyTorch); scaling again would shrink every activation (see [Inverted dropout keeps the expectation](#inverted-dropout-keeps-the-expectation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train a Transformer with Adam and add $$\tfrac{\lambda}{2}\lVert w \rVert^2$$ to the loss. Why is this not the same as weight decay, and what is the usual fix?</summary>

The L2 gradient $$\lambda w$$ goes through Adam's per-parameter scaling, so weights with large gradients receive much less decay than intended. AdamW applies the decay $$-\eta\lambda w$$ (with $$\eta$$ the learning rate) directly to the weights, without that scaling. It is the common default for Transformers.

</details>

## Learn more

- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 6 "Linear Model Selection and Regularization" (ridge and lasso).
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 7 "Regularization for Deep Learning" (section 7.12 on dropout and the ensemble view).
- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): the chapter on regularization and model selection.
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 2", the regularization section on (inverted) dropout.
- [Dive into Deep Learning](https://d2l.ai/): the Multilayer Perceptrons chapter, section on dropout, with code.
