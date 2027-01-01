---
title: Regularization
updated: 2027-01-01
order: 4
tags: [foundations, regularization]
aliases: [Dropout]
---

> **Why it matters.** Regularization is any change that makes a model generalize better without simply getting more data, most often a penalty that keeps the weights small. It is the main lever against overfitting, from ridge regression to weight decay in LLM training, and dropout is its best-known form in neural networks.

**Builds on:** [[Overfitting and Generalization]] · [[Loss Functions]] · [[Dot Product and Norms]] · [[MAP Estimation]] · [[Expectation and Variance]]<br>**Leads to:** [[Linear Regression]] · [[Neural Networks]] · [[Momentum and Adam]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

## A penalty on complexity

A degree-9 polynomial through ten noisy points has huge coefficients that cancel each other to pass through every point (Figure 1 below, with λ = 0). Nothing in the training loss says "prefer a calmer curve", so we add a term that does. The **penalized objective** is

$$
J(\theta) = \hat{R}(\theta) + \lambda\, \Omega(\theta),
$$

where $$\hat{R}(\theta)$$ is the training loss (the average loss over the $$n$$ training examples, see [[Loss Functions]]), $$\Omega(\theta) \ge 0$$ measures how complex the parameters are, and $$\lambda \ge 0$$ sets the exchange rate between fitting the data and staying simple. $$\lambda = 0$$ is plain empirical risk minimization; $$\lambda \to \infty$$ forces $$\Omega(\theta) \to 0$$ whatever the data say.

The two standard penalties use the [[Dot Product and Norms|norms]] of the weight vector $$w$$:

- **L2** (ridge regression, "weight decay"): $$\Omega(w) = \lVert w \rVert_2^2 = \sum_j w_j^2$$.
- **L1** (the lasso): $$\Omega(w) = \lVert w \rVert_1 = \sum_j \lvert w_j \rvert$$.

The bias $$b$$ is usually not penalized: shifting all predictions by a constant does not make the function more wiggly. In neural networks, biases and normalization gains are typically excluded from weight decay for the same reason.

In terms of [[Overfitting and Generalization|bias and variance]], a penalty lowers the variance a lot and raises the bias a little: the fitted model no longer chases every noisy point, at the cost of being pulled slightly toward zero.

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"degree":9,"test":true,"ridge":true,"lambda":0}'></div>
<figcaption>Figure 1. Try it: a degree-9 polynomial through ten noisy points of sin(2πx) passes through every one of them and misses the held-out points badly. Raise the ridge penalty λ: at λ ≈ 0.0001 the wiggles vanish and the held-out error drops about eightfold; keep raising it and the curve flattens toward a constant (underfitting). The best λ is the one with the lowest held-out error, which is exactly what a validation set is for.</figcaption>
</figure>

## Ridge regression in closed form

Take [[Linear Regression]], which predicts each target as a weighted sum of the features. Put the features of the $$n$$ examples in the rows of a matrix $$X \in \mathbb{R}^{n \times d}$$ (the design matrix) and the targets in $$y \in \mathbb{R}^n$$. The predictions are then $$Xw$$, and the ridge objective is

$$
J(w) = \lVert y - Xw \rVert_2^2 + \lambda \lVert w \rVert_2^2 .
$$

Set its gradient to zero, one step per line:

$$
\nabla_w J = -2 X^\top (y - Xw) + 2 \lambda w = 0
$$

$$
X^\top X w + \lambda w = X^\top y
$$

$$
\hat w_{\text{ridge}} = (X^\top X + \lambda I)^{-1} X^\top y .
$$

Compare ordinary least squares, $$(X^\top X)^{-1} X^\top y$$. The only change is $$\lambda$$ added to the diagonal. That has a second benefit: $$X^\top X$$ is singular when features are collinear or when $$d > n$$, but $$X^\top X + \lambda I$$ is always invertible for $$\lambda > 0$$, because its eigenvalues are those of $$X^\top X$$ (all $$\ge 0$$) plus $$\lambda$$.

### What ridge does, direction by direction

Ridge does not shrink every direction in weight space by the same amount. Call $$s$$ how much the data vary along a direction. Ridge multiplies the least-squares coefficient in that direction by $$s/(s + \lambda)$$. With $$\lambda = 1$$:

| $$s$$ | Factor $$s/(s + 1)$$ | Effect |
|---|---|---|
| 100 | 0.99 | almost untouched |
| 1 | 0.5 | halved |
| 0.01 | 0.0099 | almost zero |

So ridge shrinks most where the data vary least. That is where the least-squares estimate is unreliable: it divides by $$s$$, and dividing by a tiny $$s$$ blows up the noise.

**Where the factor comes from.** Write the eigendecomposition $$X^\top X = \sum_j s_j u_j u_j^\top$$ ([[Eigenvalues and Eigenvectors]]): orthonormal directions $$u_j$$ in weight space, with $$s_j \ge 0$$ measuring how much the data vary along $$u_j$$. The matrix $$X^\top X + \lambda I$$ has the same eigenvectors and eigenvalues $$s_j + \lambda$$, so

$$
\hat w_{\text{ridge}} = \sum_j \frac{u_j^\top X^\top y}{s_j + \lambda}\, u_j, \qquad \hat w_{\text{OLS}} = \sum_j \frac{u_j^\top X^\top y}{s_j}\, u_j .
$$

Divide one by the other: along direction $$u_j$$, ridge multiplies the least-squares coefficient by

$$
\frac{s_j}{s_j + \lambda} .
$$

Directions with $$s_j \gg \lambda$$ are almost untouched, and directions with $$s_j \ll \lambda$$ are shrunk almost to zero. Ridge is a soft version of "keep only the top principal components", the directions along which the data vary the most ([[Principal Component Analysis]]).

### Two nearly identical features, by hand

Take two features that are almost copies of each other, with

$$
X^\top X = \begin{pmatrix} 1 & 0.99 \\ 0.99 & 1 \end{pmatrix}, \qquad X^\top y = \begin{pmatrix} 1 \\ 0.98 \end{pmatrix}.
$$

The eigenvectors are $$u_1 = (1, 1)/\sqrt 2$$ with $$s_1 = 1.99$$ (the shared direction) and $$u_2 = (1, -1)/\sqrt 2$$ with $$s_2 = 0.01$$ (the difference between the features, which the data barely determine). The projections of $$X^\top y$$ are $$u_1^\top X^\top y = 1.98/\sqrt 2 = 1.400$$ and $$u_2^\top X^\top y = 0.02/\sqrt 2 = 0.0141$$.

- **Least squares** ($$\lambda = 0$$): coefficients $$1.400 / 1.99 = 0.704$$ along $$u_1$$ and $$0.0141 / 0.01 = 1.414$$ along $$u_2$$, so $$w = (1.497, -0.503)$$. A tiny difference between the features in $$X^\top y$$ became large opposite-sign weights.
- **Ridge, $$\lambda = 0.1$$**: shrink factors $$1.99 / 2.09 = 0.95$$ and $$0.01 / 0.11 = 0.09$$; coefficients $$0.670$$ and $$0.129$$, so $$w = (0.565, 0.383)$$.
- **Ridge, $$\lambda = 1$$**: $$w = (0.341, 0.321)$$: almost equal weights, overall smaller.

As $$\lambda$$ grows, ridge first kills the unstable difference direction, then slowly shrinks the shared one. Two near-copies of a feature end up sharing the credit, which is usually the sensible answer.

## The Bayesian view of penalties

[[MAP Estimation]] gives the penalty a meaning. Take a Gaussian likelihood $$y_i \sim \mathcal{N}(w^\top x_i, \sigma^2)$$ and a prior on the weights. MAP maximizes $$\log p(y \mid X, w) + \log p(w)$$, or equivalently minimizes the negative.

With a **Gaussian prior** $$w_j \sim \mathcal{N}(0, \tau^2)$$:

$$
-\log p(y \mid X, w) - \log p(w) = \frac{1}{2\sigma^2} \sum_i (y_i - w^\top x_i)^2 + \frac{1}{2\tau^2} \sum_j w_j^2 + \text{const}.
$$

Multiply by $$2\sigma^2$$: this is ridge with $$\lambda = \sigma^2 / \tau^2$$. A tight prior (small $$\tau$$) or noisy data (large $$\sigma$$) means a strong penalty.

With a **Laplace prior** $$p(w_j) \propto \exp(-\lvert w_j \rvert / b)$$, the log-prior is $$-\sum_j \lvert w_j \rvert / b$$, which gives the lasso. The Laplace density has a sharp peak at zero and heavier tails than the Gaussian: it says "most weights are close to zero, a few can be large". The prior itself never makes a weight exactly zero. The lasso's exact zeros come from taking the single most probable $$w$$, as the next section shows.

## Why L1 gives exactly zero weights

**The one-dimensional case shows the mechanism.** Suppose the loss alone would give a weight the value $$z$$. Model the loss as a squared distance to $$z$$ and add a penalty that pulls the weight toward 0. With $$\lambda = 1$$ the best weights are:

| $$z$$ | Weight with L2 | Weight with L1 |
|---|---|---|
| 3 | 1.5 | 2 |
| 0.6 | 0.3 | 0 |

L2 divides $$z$$ by 2. L1 subtracts 1 and stops at 0.

**L2.** Set the derivative to zero:

$$
\min_w \tfrac12 (w - z)^2 + \tfrac{\lambda}{2} w^2 \quad\Rightarrow\quad w - z + \lambda w = 0 \quad\Rightarrow\quad w = \frac{z}{1 + \lambda}.
$$

The weight shrinks by a constant factor but is never exactly zero unless $$z$$ is.

**L1.** Minimize $$\tfrac12 (w - z)^2 + \lambda \lvert w \rvert$$. The penalty has a kink at 0, so there are three cases:

1. For $$w > 0$$ the derivative is $$w - z + \lambda$$, which is zero at $$w = z - \lambda$$. This is positive only if $$z > \lambda$$.
2. For $$w < 0$$, by symmetry, $$w = z + \lambda$$. This is negative only if $$z < -\lambda$$.
3. Otherwise, when $$\lvert z \rvert \le \lambda$$, the minimum sits at the kink, $$w = 0$$.

Together they give the **soft-thresholding** rule:

$$
w = \operatorname{sign}(z)\, \max(\lvert z \rvert - \lambda, 0).
$$

The reason for the difference is in the penalty's slope: the L2 penalty's pull, $$\lambda w$$, fades as $$w$$ approaches zero, while the L1 pull stays $$\lambda$$ all the way down, enough to hold a weak weight at exactly zero.

**The geometry shows it in several dimensions.** Penalized minimization is equivalent to minimizing the loss inside a ball $$\Omega(w) \le t$$ (each $$\lambda$$ corresponds to some radius $$t$$, by [[Lagrange Multipliers]]). The solution is where the smallest loss contour first touches the ball.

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

In $$d$$ dimensions the L1 ball has $$2d$$ corners, all on the coordinate axes, and edges and faces where many coordinates are zero. A generic ellipse is much more likely to touch one of those than the interior of a face. That is why the lasso performs **feature selection**: it returns a model that uses only some of the features, which is useful when $$d$$ is large and you believe few features matter. The price: when features are correlated, the lasso tends to pick one of them somewhat arbitrarily, where ridge would share the weight. The **elastic net**, $$\lambda_1 \lVert w \rVert_1 + \lambda_2 \lVert w \rVert_2^2$$, combines both behaviours.

## Choosing λ

$$\lambda$$ is a hyperparameter, so it is chosen on held-out data ([[Train, Validation and Test Sets]]), never on the training loss (which always prefers $$\lambda = 0$$). Search on a logarithmic grid, for example $$10^{-6}, 10^{-5}, \dots, 10^{2}$$, because the useful range spans orders of magnitude; then refine near the best value. Figure 1 shows the pattern: validation error falls as $$\lambda$$ tames the wiggles, bottoms out, then rises as the model underfits.

The same knob works for classifiers. Figure 3 keeps a network's size fixed and changes only $$\lambda$$: a weak penalty lets the decision boundary carve out small islands around single points, and a strong one leaves a smooth boundary that ignores them. This is why it is usually better to pick a large enough model and regularize it than to shrink the model.

<figure class="nb-fig">
<img src="/assets/img/notebook/regularization-decision-regions-lambda.png" alt="Three panels of the same two-class data set of red and green points, each showing the decision regions of a neural network with 20 hidden neurons. With lambda = 0.001 the regions have thin fingers and islands around individual points; with lambda = 0.01 the boundary is a single curved line; with lambda = 0.1 it is almost straight." width="640" loading="lazy">
<figcaption>Figure 3. Decision regions of the same network (one hidden layer of 20 neurons) trained on the same 2-D data with an L2 penalty of strength λ = 0.001, 0.01 and 0.1. Capacity is unchanged; only the penalty grows, and the boundary goes from fitting individual points to a smooth curve.
<span class="nb-credit">Source: Andrej Karpathy, <a href="https://cs231n.github.io/neural-networks-1/">CS231n: Neural Networks Part 1</a>, "Setting number of layers and their sizes". MIT.</span></figcaption>
</figure>

Two practical points. Standardize the features first: the penalty treats all weights alike, so a feature measured in millimetres (large values, small weight) would be penalized less than the same feature in metres. And the right $$\lambda$$ depends on $$n$$. When the loss is an average, as in the first formula of this note, the best $$\lambda$$ for L2 shrinks roughly like $$1/n$$: with more data the loss carries more information. (For the lasso with few useful features it shrinks more slowly, roughly like $$1/\sqrt{n}$$.) In the summed ridge objective the best value stays near $$\sigma^2/\tau^2$$, and the data term grows instead. Libraries use both forms (in scikit-learn, `Ridge` sums and `Lasso` averages), so check which one you have before copying a value.

## Regularization without a penalty term

In deep learning, much of the regularization is implicit: it comes from how you train rather than a term in the loss.

**Weight decay.** Training moves the weights in small steps against the gradient, and the learning rate $$\eta$$ sets the size of a step ([[Gradient Descent]]). One such step on $$\hat{R}(w) + \frac{\lambda}{2} \lVert w \rVert^2$$ is

$$
w \leftarrow w - \eta \big(\nabla \hat{R}(w) + \lambda w\big) = (1 - \eta\lambda)\, w - \eta \nabla \hat{R}(w),
$$

so every step first shrinks ("decays") the weights by a factor $$1 - \eta\lambda$$. For plain gradient steps (SGD), L2 penalty and weight decay are the same thing.

For adaptive optimizers such as [[Momentum and Adam|Adam]] they are not. Adam divides each weight's step by the typical size of that weight's past gradients. An L2 term in the loss is divided by this scale too, so weights with large gradients get much less decay than intended. **AdamW** decouples the two and applies the decay $$-\eta \lambda w$$ directly, outside the adaptive update. AdamW, often with a weight decay around 0.1, is a common default for training [[Transformer|Transformers]], including large language models.

**Early stopping.** Train while watching the validation loss and keep the checkpoint where it was lowest. Starting from small weights, gradient descent fits the directions where the data barely vary (small $$s_j$$) last, so stopping early leaves them near zero, like ridge. For a quadratic loss the two are approximately equivalent, with $$\lambda$$ roughly $$1/(\eta t)$$ after $$t$$ steps (Deep Learning book, section 7.8). The number of epochs is a hyperparameter like any other.

**Data augmentation.** Train on random crops, flips, colour jitter, or noise added to inputs. This encodes known invariances ("a flipped cat is still a cat") and enlarges the effective dataset. It is often the most effective regularizer in vision, and it is central to [[Contrastive Learning]].

**Label smoothing** ([[Softmax]]) stops the logits from growing without bound, and the noise of [[Stochastic Gradient Descent]] itself is believed to bias training toward flatter, better-generalizing solutions. [[Initialization and Normalization|Normalization layers]] and the architecture also shape which functions are easy to learn. The last big implicit regularizer is dropout.

## Dropout

### The rule

A neural network is built from many small **units**. Each one computes a number, its **activation**, and passes it on to the next layer ([[Neural Networks]]). During training, each unit's activation $$a_i$$ is multiplied by an independent random mask $$m_i \sim \mathrm{Bernoulli}(1 - p)$$: with probability $$p$$ (the **dropout rate**) the unit outputs zero for this example, otherwise it passes through. A fresh mask is drawn for every example and every step. At test time all units are used.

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

If training sees each unit only a fraction $$1 - p$$ of the time, the next layer gets inputs that are on average smaller during training than at test time. **Inverted dropout**, the version every framework implements, fixes this during training by scaling the kept units:

$$
\tilde a_i = \frac{m_i}{1 - p}\, a_i .
$$

Its [[Expectation]] over the mask, using $$\mathbb{E}[m_i] = 1 - p$$:

$$
\mathbb{E}[\tilde a_i] = \frac{\mathbb{E}[m_i]}{1 - p}\, a_i = \frac{1 - p}{1 - p}\, a_i = a_i .
$$

So the expected training activation equals the test-time activation, and inference needs no correction: switch dropout off (in PyTorch, `model.eval()`) and run the network as is. Forgetting to switch it off is a classic bug: predictions become random and accuracy drops.

**By hand.** Activations $$a = (2, 4, 6, 8)$$, $$p = 0.5$$, so kept units are scaled by $$1 / 0.5 = 2$$. The mask $$(1, 0, 1, 0)$$ gives $$\tilde a = (4, 0, 12, 0)$$. Over all $$2^4 = 16$$ equally likely masks, each entry is $$2 a_i$$ in half of them and $$0$$ in the other half, so its average is $$a_i$$: $$(2, 4, 6, 8)$$ again. The noise is substantial: the variance of each entry is

$$
\operatorname{Var}[\tilde a_i] = a_i^2\, \frac{\operatorname{Var}[m_i]}{(1 - p)^2} = a_i^2\, \frac{p(1-p)}{(1-p)^2} = a_i^2\, \frac{p}{1 - p},
$$

which is $$a_i^2$$ at $$p = 0.5$$: a standard deviation as large as the activation itself.

### Why dropout regularizes

**An ensemble of thinned networks.** A network with $$n$$ droppable units has $$2^n$$ subnetworks, one per mask, all sharing the same weights. In each training step, every example in the mini-batch trains one of them. At test time, using all units with the expectation-preserving scaling approximates averaging the predictions of all $$2^n$$ subnetworks: exactly for a linear layer, approximately after nonlinearities. Averaging many models cuts variance ([[Overfitting and Generalization]]), and dropout gets an exponentially large ensemble for the price of one network.

**No co-adaptation.** A unit cannot rely on a specific other unit being present, so it cannot learn a fragile feature that only works in combination with a few partners. Each unit must be useful in many contexts, which tends to give more robust, redundant features.

**For a linear model it is an L2 penalty.** Dropping inputs at random makes the prediction noisy, and the noise is larger when the weights are larger. Training to keep the average error low therefore keeps the weights small, just as ridge does.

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

- **Where.** In MLPs, after hidden layers, with $$p$$ around 0.1 to 0.5 (0.5 was the original default for large fully connected layers). Rarely on inputs, and then with small $$p$$. Convolutional networks use it less, since [[Initialization and Normalization|batch normalization]] and augmentation already regularize them.
- **In the [[Transformer]].** The original Transformer used $$p = 0.1$$ on the output of every sub-layer (before it is added to the residual stream) and on the embeddings; implementations commonly also apply it to the [[Attention]] weights.
- **In large-scale pretraining.** Many large language models are pretrained with no dropout at all. With a corpus so large that each token is seen about once, there is little to overfit, and dropout's noise only slows learning. Dropout comes back when fine-tuning on small datasets, where overfitting returns.
- **Uncertainty.** Keeping dropout on at test time and averaging several stochastic forward passes ("Monte Carlo dropout") gives a cheap spread of predictions, sometimes used as a rough uncertainty estimate.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">In the one-dimensional problem with $$\lambda = 0.5$$, the unpenalized values are $$z = 2, -0.3, -1$$. What weights do the L1 rule and the L2 rule $$w = z/(1 + \lambda)$$ give?</summary>

L1 (soft-thresholding) subtracts 0.5 from $$\lvert z \rvert$$ and clips at zero: $$1.5, 0, -0.5$$. L2 divides by 1.5: $$1.33, -0.2, -0.67$$. Only L1 sets the weak weight exactly to zero.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does ridge regression give stable weights when two features are nearly copies of each other, where least squares gives huge opposite-sign weights?</summary>

Along each eigendirection of $$X^\top X$$, ridge multiplies the least-squares coefficient by $$s_j/(s_j + \lambda)$$. The difference between two near-copies is a direction with tiny $$s_j$$, where least squares divides noise by almost zero; ridge shrinks that direction nearly to zero and leaves the well-determined shared direction almost untouched (see [What ridge does, direction by direction](#what-ridge-does-direction-by-direction)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Someone picks $$\lambda$$ by trying a grid of values and keeping the one with the lowest training loss. What will they get?</summary>

Always the smallest $$\lambda$$ on the grid. The penalty only constrains the fit, so the training loss can only get worse as $$\lambda$$ grows. $$\lambda$$ is a hyperparameter and must be chosen on validation data, on a logarithmic grid.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A network uses inverted dropout with $$p = 0.2$$. Should you multiply the activations by 0.8 at test time?</summary>

No. During training the kept units were already divided by $$1 - p = 0.8$$ (an activation of 4 becomes 5 when kept), so the expected training activation equals the plain one. At test time just switch dropout off (`model.eval()` in PyTorch); scaling again would shrink every activation (see [Inverted dropout keeps the expectation](#inverted-dropout-keeps-the-expectation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train a Transformer with Adam and add $$\tfrac{\lambda}{2}\lVert w \rVert^2$$ to the loss. Why is this not the same as weight decay, and what is the usual fix?</summary>

The L2 gradient $$\lambda w$$ goes through Adam's per-parameter scaling, so weights with large gradients receive much less decay than intended. AdamW decouples the two and applies $$-\eta\lambda w$$ directly, outside the adaptive update; it is the common default for Transformers.

</details>

## Learn more

- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 6 "Linear Model Selection and Regularization" (ridge and lasso).
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 7 "Regularization for Deep Learning" (section 7.12 on dropout and the ensemble view).
- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): the chapter on regularization and model selection.
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 2", the regularization section on (inverted) dropout.
- [Dive into Deep Learning](https://d2l.ai/): the Multilayer Perceptrons chapter, section on dropout, with code.
