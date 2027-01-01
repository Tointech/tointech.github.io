---
title: Support Vector Machines
updated: 2027-01-01
order: 5
tags: [supervised, classification]
aliases: [SVM]
---

> **Why it matters.** Among all lines that separate two classes, the SVM picks the one with the widest margin, which tends to generalize well; with the kernel trick it draws non-linear boundaries while still solving a convex problem. It was the state of the art before deep learning and is still the cleanest example of margins, duality and kernels.

**Builds on:** [[Logistic Regression]] · [[Dot Product and Norms]] · [[Loss Functions]] · [[Euclidean Distance]] · [[Lagrange Multipliers]]<br>**Leads to:** [[Convexity]] · [[Neural Networks]] · [[Gaussian Processes]]
{: .nb-path}

## Which separating line?

When two classes can be separated by a line, infinitely many lines do it. [[Logistic Regression]] picks one by maximum likelihood; the perceptron stops at whichever it finds first. The **support vector machine** asks a geometric question instead: which line stays as far as possible from the nearest training points on both sides? A line that just grazes a training point will misclassify a test point that lands slightly beyond it; a line with a wide empty corridor around it tolerates more noise. That corridor is the **margin**, and the SVM maximizes it.

Labels are $$y_i \in \{-1, +1\}$$, and the classifier is $$\hat y = \operatorname{sign}(w^\top x + b)$$ for a weight vector $$w$$ and bias $$b$$.

## The hard-margin SVM

### Distance to the hyperplane

The decision boundary is the hyperplane $$w^\top x + b = 0$$, and $$w$$ is perpendicular to it (for two points $$x, x'$$ on it, $$w^\top (x - x') = 0$$). To find the distance from a point $$x_i$$ to the boundary, walk from $$x_i$$ along the unit normal $$w / \lVert w \rVert$$ until you hit the plane: $$x_i - \gamma\, w / \lVert w \rVert$$ must satisfy the plane's equation,

$$
w^\top \Big(x_i - \gamma \frac{w}{\lVert w \rVert}\Big) + b = 0 \quad\Rightarrow\quad w^\top x_i + b - \gamma \lVert w \rVert = 0 \quad\Rightarrow\quad \gamma = \frac{w^\top x_i + b}{\lVert w \rVert} .
$$

Multiplying by the label gives a quantity that is positive exactly when $$x_i$$ is on the correct side:

$$
\gamma_i = \frac{y_i\,(w^\top x_i + b)}{\lVert w \rVert} ,
$$

the **geometric margin** of point $$i$$. The margin of the classifier is the smallest one, $$\min_i \gamma_i$$.

### Fixing the scale

The margin formula divides by $$\lVert w \rVert$$, and the same line can be written with many different $$w$$. For example, $$w = (1, 1)$$, $$b = -5$$ and $$w = (2, 2)$$, $$b = -10$$ describe the same line. At the point $$(3, 3)$$ the first gives $$w^\top x + b = 1$$ and the second gives 2. Only the distance is the same: $$1/\sqrt2 = 2/\sqrt8 = 0.707$$.

Since $$(w, b)$$ and $$(c\,w, c\,b)$$ describe the same hyperplane for any $$c > 0$$, we may choose the scale that makes the formulas simplest:

1. Choose it so that the closest points satisfy $$y_i (w^\top x_i + b) = 1$$. No other point has a smaller value, so $$y_i (w^\top x_i + b) \ge 1$$ for all points.
2. The distance from the closest points to the boundary, the margin, is now $$1 / \lVert w \rVert$$ on each side. The corridor between the two **margin hyperplanes** $$w^\top x + b = \pm 1$$ is $$2 / \lVert w \rVert$$ wide.
3. The widest corridor is the one with the smallest $$\lVert w \rVert$$. Minimizing $$\lVert w \rVert^2$$ gives the same answer and is easier, because it is smooth and convex.

This turns the geometric question into an optimization problem:

$$
\min_{w, b}\ \tfrac12 \lVert w \rVert^2 \quad \text{subject to} \quad y_i\,(w^\top x_i + b) \ge 1, \quad i = 1, \dots, n .
$$

This is a quadratic program: a convex quadratic objective with linear constraints, so it has one global optimum and reliable solvers ([[Convexity]]). The training points whose constraint is tight, $$y_i (w^\top x_i + b) = 1$$, lie on the margin hyperplanes and are the **support vectors**.

<figure class="nb-fig">
<svg viewBox="0 0 600 290" width="600" role="img" aria-label="Left: a maximum-margin separating line with its two margin lines and three circled support vectors. Right: zero-one, hinge and logistic losses as functions of the margin">
<line class="ax" x1="40" y1="250" x2="268" y2="250"/><line class="ax" x1="40" y1="250" x2="40" y2="22"/>
<line class="c3 thick" x1="40.0" y1="60.0" x2="230.0" y2="250.0"/>
<line class="cm dash" x1="40.0" y1="98.0" x2="192.0" y2="250.0"/>
<line class="cm dash" x1="40.0" y1="22.0" x2="268.0" y2="250.0"/>
<circle class="f1" cx="78.0" cy="136.0" r="4.5"/>
<circle class="f1" cx="154.0" cy="212.0" r="4.5"/>
<circle class="f1" cx="40.0" cy="212.0" r="4.5"/>
<circle class="f1" cx="78.0" cy="212.0" r="4.5"/>
<circle class="f1" cx="40.0" cy="155.0" r="4.5"/>
<circle class="f1" cx="116.0" cy="231.0" r="4.5"/>
<rect class="f2" x="149.5" y="131.5" width="9" height="9"/>
<rect class="f2" x="187.5" y="131.5" width="9" height="9"/>
<rect class="f2" x="149.5" y="74.5" width="9" height="9"/>
<rect class="f2" x="225.5" y="169.5" width="9" height="9"/>
<rect class="f2" x="206.5" y="74.5" width="9" height="9"/>
<circle class="ax" cx="78.0" cy="136.0" r="10"/>
<circle class="ax" cx="154.0" cy="212.0" r="10"/>
<circle class="ax" cx="154.0" cy="136.0" r="10"/>
<line class="ax" x1="117.9" y1="172.1" x2="152.1" y2="137.9"/>
<text class="ts" x="114" y="188" text-anchor="end">2/‖w‖ = 1.41</text>
<text class="ts tc" x="198" y="213" transform="rotate(45 198 218)">wᵀx + b = 0</text>
<text class="ts" x="76" y="41">circled: support vectors</text>
<text class="ts" x="256" y="266">x₁</text><text class="ts" x="24" y="26">x₂</text>
<line class="ax" x1="340" y1="250" x2="580" y2="250"/><line class="ax" x1="412" y1="250" x2="412" y2="52"/>
<path class="c1 thick" d="M340.0,112.5 L460.0,250.0 L580.0,250.0"/>
<path class="c2 thick" d="M340.0,115.0 L344.8,121.4 L349.6,127.7 L354.4,133.9 L359.2,139.9 L364.0,145.8 L368.8,151.5 L373.6,157.1 L378.4,162.5 L383.2,167.7 L388.0,172.7 L392.8,177.6 L397.6,182.2 L402.4,186.7 L407.2,190.9 L412.0,195.0 L416.8,198.9 L421.6,202.5 L426.4,206.0 L431.2,209.3 L436.0,212.4 L440.8,215.3 L445.6,218.0 L450.4,220.6 L455.2,222.9 L460.0,225.1 L464.8,227.2 L469.6,229.1 L474.4,230.9 L479.2,232.5 L484.0,234.0 L488.8,235.4 L493.6,236.7 L498.4,237.9 L503.2,238.9 L508.0,239.9 L512.8,240.8 L517.6,241.7 L522.4,242.4 L527.2,243.1 L532.0,243.7 L536.8,244.3 L541.6,244.8 L546.4,245.3 L551.2,245.7 L556.0,246.1 L560.8,246.5 L565.6,246.8 L570.4,247.1 L575.2,247.4 L580.0,247.6"/>
<path class="cm thick dash" d="M340.0,195.0 L412.0,195.0 L412.0,250.0 L580.0,250.0"/>
<text class="ts tc" x="364" y="265">−1</text>
<text class="ts tc" x="412" y="265">0</text>
<text class="ts tc" x="460" y="265">1</text>
<text class="ts tc" x="508" y="265">2</text>
<text class="ts tc" x="556" y="265">3</text>
<text class="ts" x="334" y="199" text-anchor="end">1</text>
<text class="ts" x="334" y="144" text-anchor="end">2</text>
<text class="ts tc" x="460" y="282">margin m = y·f(x)</text>
<text class="ts" x="458" y="129">hinge max(0, 1 − m)</text>
<text class="ts" x="458" y="146">logistic log₂(1 + e⁻ᵐ)</text>
<text class="ts" x="458" y="162">0–1 loss (dashed)</text>
<line class="c1 thick" x1="438" y1="126" x2="453" y2="126"/>
<line class="c2 thick" x1="438" y1="143" x2="453" y2="143"/>
</svg>
<figcaption>Figure 1. Left: the maximum-margin line x₁ + x₂ = 5 (green) for the blue (−1) and orange (+1) points, with the margin lines x₁ + x₂ = 4 and 6 (dashed). Only the three circled support vectors touch the margin; moving any other point (without crossing a dashed line) does not change the solution. Right: losses as a function of the margin m = y·f(x). The hinge loss (blue) is exactly zero once m ≥ 1; the logistic loss (orange, in bits so it equals 1 at m = 0) is never zero. Both are convex upper bounds on the 0–1 loss (dashed).</figcaption>
</figure>

### Margin and support vectors by hand

Figure 1 uses the 11 points listed below, with the solution $$w = (1, 1)$$, $$b = -5$$. Check it. The functional margin of a point is $$y_i (x_{i1} + x_{i2} - 5)$$:

- negatives $$(1, 3)$$ and $$(3, 1)$$: $$-1 \times (4 - 5) = 1$$; positive $$(3, 3)$$: $$+1 \times (6 - 5) = 1$$. Tight: these are the support vectors.
- the other negatives, $$(0, 1), (1, 1), (0, 2.5), (2, 0.5)$$: margins $$4, 3, 2.5, 2.5$$;
- the other positives, $$(4, 3), (3, 4.5), (5, 2), (4.5, 4.5)$$: margins $$2, 2.5, 2, 4$$.

Every constraint holds, three with equality. $$\lVert w \rVert = \sqrt 2$$, so the corridor is $$2/\sqrt 2 = 1.41$$ wide: the distance between the lines $$x_1 + x_2 = 4$$ and $$x_1 + x_2 = 6$$. That this $$w$$ is the optimum, not just feasible, is confirmed by the dual below.

## The soft margin and the hinge loss

Real data are rarely separable, and even when they are, one outlier can force a terrible narrow margin. The **soft-margin** SVM lets point $$i$$ violate its constraint by a **slack** $$\xi_i \ge 0$$, at a price:

$$
\min_{w, b, \xi}\ \tfrac12 \lVert w \rVert^2 + C \sum_{i=1}^n \xi_i \quad \text{subject to} \quad y_i\,(w^\top x_i + b) \ge 1 - \xi_i, \quad \xi_i \ge 0 .
$$

$$0 < \xi_i \le 1$$ means inside the corridor but still on the right side; $$\xi_i > 1$$ means misclassified. $$C > 0$$ sets the price of violations: large $$C$$ approaches the hard margin, small $$C$$ accepts many violations for a wider margin.

At the optimum each slack is as small as its constraints allow, $$\xi_i = \max\big(0,\ 1 - y_i (w^\top x_i + b)\big)$$. Substituting this and dividing by $$Cn$$ gives an unconstrained problem:

$$
\min_{w, b}\ \frac{1}{n} \sum_{i=1}^n \max\big(0,\ 1 - y_i\, f(x_i)\big) + \lambda \lVert w \rVert^2, \qquad f(x) = w^\top x + b, \quad \lambda = \frac{1}{2Cn} .
$$

So the SVM is a linear model trained with the **hinge loss** and an L2 penalty ([[Regularization]]). It could be trained with [[Stochastic Gradient Descent|SGD]] like anything else (using a subgradient at the kink).

**Compared with logistic regression.** Logistic regression minimizes $$\log(1 + e^{-y f(x)})$$ plus the same penalty. Both losses depend only on the margin $$m = y f(x)$$, which is negative for a wrong answer and large for a confident right one (Figure 1, right, with the logistic loss in bits):

| Margin $$m$$ | Hinge loss | Logistic loss (bits) |
| --- | --- | --- |
| −2 (wrong) | 3 | 3.07 |
| 0.5 (right, inside the corridor) | 0.5 | 0.68 |
| 1 (on the margin) | 0 | 0.45 |
| 3 (right, far outside) | 0 | 0.07 |

For wrong answers the two are similar: both grow roughly linearly, and both are convex upper bounds on the 0–1 loss (the logistic loss when measured in bits).

They differ for right answers. The hinge loss is *exactly* zero once a point is beyond the margin, so those points contribute nothing to the gradient or to the solution. The logistic loss never reaches zero, so it keeps pulling on every point, a little. This is why an SVM depends on only some of the training points, and also why it gives no probabilities, while logistic regression does.

Figure 2 shows what $$C$$ does on real, overlapping data, and (looking ahead to [the kernel trick](#the-kernel-trick)) what the same machinery does with a Gaussian kernel.

<figure class="nb-fig">
<img src="/assets/img/notebook/support-vector-machines-penguins.png" alt="Three panels of penguins plotted by bill length (x, mm) and bill depth (y, mm), with the decision boundary f = 0 as a solid line, the margin lines f = ±1 dashed, and support vectors circled in black. a: Adelie (orange) against Chinstrap (blue) with a linear SVM at C = 0.03; a wide corridor holds 84 circled support vectors, many of them inside the margin. b: the same data at C = 100; a narrow corridor and only 12 circled support vectors near the boundary. c: Chinstrap (blue) against Adelie and Gentoo together (orange) with an RBF kernel; the solid boundary is a closed curve around the Chinstrap cluster in the upper right, and the 53 circled support vectors lie on the dashed margin lines or between them, a few at the outer edges of the other clusters, far from the solid boundary." loading="lazy">
<figcaption>Figure 2. Soft-margin SVMs on real penguins; support vectors are circled. (a) Violations are cheap (C = 0.03): a wide corridor with 84 support vectors. (b) Violations are expensive (C = 100): the corridor shrinks and 12 support vectors remain. Both classify held-out penguins equally well, so C is a knob to tune, not a quality dial. (c) A species that no straight line can separate: an RBF kernel wraps a closed boundary around it. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## The dual problem

### Deriving it

The hard-margin problem can be rewritten in a second form, called the **dual problem**. It has the same solution, and it shows two things that the first form hides: which training points decide the boundary, and that the data are needed only through dot products. The second one makes the kernel trick possible.

The rewriting uses [[Lagrange Multipliers]]. Give each training point a multiplier $$\alpha_i \ge 0$$, the price of violating its constraint. Minimizing over $$w$$ and $$b$$ then gives $$w = \sum_i \alpha_i y_i x_i$$: the weight vector is a weighted sum of the training points. So it is enough to find the multipliers, by solving

$$
\max_{\alpha}\ \sum_i \alpha_i - \tfrac12 \sum_{i,j} \alpha_i \alpha_j\, y_i y_j\, x_i^\top x_j \quad \text{subject to} \quad \alpha_i \ge 0, \quad \sum_i \alpha_i y_i = 0 .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">The derivation</summary>

Introduce one multiplier $$\alpha_i \ge 0$$ per constraint, written as $$1 - y_i (w^\top x_i + b) \le 0$$:

$$
\mathcal{L}(w, b, \alpha) = \tfrac12 \lVert w \rVert^2 - \sum_i \alpha_i \big( y_i\,(w^\top x_i + b) - 1 \big) .
$$

Minimize over $$w$$ and $$b$$ by setting the gradients to zero:

$$
\nabla_w \mathcal{L} = w - \sum_i \alpha_i y_i x_i = 0 \quad\Rightarrow\quad w = \sum_i \alpha_i y_i x_i ,
$$

$$
\frac{\partial \mathcal{L}}{\partial b} = -\sum_i \alpha_i y_i = 0 .
$$

Substitute $$w$$ back. The first term becomes $$\tfrac12 \sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^\top x_j$$, the term with $$w$$ in the sum becomes $$-\sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^\top x_j$$, the term with $$b$$ vanishes because $$\sum_i \alpha_i y_i = 0$$, and $$\sum_i \alpha_i$$ remains. What is left is the dual problem above.

</details>

For the soft margin the only change is the box $$0 \le \alpha_i \le C$$. The problem is convex and satisfies the usual regularity conditions, so the primal and dual optima are equal (strong duality).

### What the dual says

**Support vectors.** At the solution, every training point satisfies

$$
\alpha_i \big(y_i (w^\top x_i + b) - 1\big) = 0 .
$$

This is complementary slackness, one of the optimality (KKT) conditions in [[Lagrange Multipliers]]. A product is zero only if one of its factors is zero, so there are two cases:

- The point is strictly outside the margin. The bracket is positive, so $$\alpha_i = 0$$. In Figure 1, the point $$(4, 3)$$ has margin 2, so its bracket is $$2 - 1 = 1$$ and its multiplier must be 0.
- The point is on the margin. The bracket is 0, so $$\alpha_i$$ may be positive. With a soft margin, points inside the corridor or misclassified can have $$\alpha_i > 0$$ too.

Since $$w = \sum_i \alpha_i y_i x_i$$, points with $$\alpha_i = 0$$ add nothing to $$w$$. The solution is a combination of the support vectors alone; delete every other training point and refit, and nothing changes.

**Checking Figure 1.** The support vectors are $$(3, 3)$$ with $$y = +1$$, and $$(1, 3)$$, $$(3, 1)$$ with $$y = -1$$. Try $$\alpha = (1, 0.5, 0.5)$$ in that order. The constraint holds: $$1 - 0.5 - 0.5 = 0$$. And

$$
w = 1 \cdot (3, 3) - 0.5 \cdot (1, 3) - 0.5 \cdot (3, 1) = (3 - 0.5 - 1.5,\ 3 - 1.5 - 0.5) = (1, 1) .
$$

The dual objective is $$\sum_i \alpha_i - \tfrac12 \lVert w \rVert^2 = 2 - 1 = 1$$, equal to the primal objective $$\tfrac12 \lVert w \rVert^2 = 1$$. A feasible primal and a feasible dual with the same value are both optimal, so $$w = (1, 1)$$, $$b = -5$$ is the maximum-margin solution.

**Only dot products.** The data enter the dual only through the dot products $$x_i^\top x_j$$, and the prediction for a new point is

$$
f(x) = w^\top x + b = \sum_i \alpha_i y_i\, x_i^\top x + b ,
$$

again only dot products, now between the query and the support vectors. That observation is the door to the kernel trick.

## The kernel trick

A linear boundary is often not enough. The classic fix is a feature map $$\phi(x)$$ into a richer space, followed by a linear classifier there. For 2D inputs, $$\phi(x) = (x_1^2, \sqrt 2\, x_1 x_2, x_2^2)$$ turns circles and ellipses centred at the origin into planes. But the dual only needs dot products, and for this map

$$
\phi(x)^\top \phi(z) = x_1^2 z_1^2 + 2 x_1 x_2 z_1 z_2 + x_2^2 z_2^2 = (x_1 z_1 + x_2 z_2)^2 = (x^\top z)^2 .
$$

Check with $$x = (1, 2)$$, $$z = (3, 1)$$: $$x^\top z = 5$$, so $$(x^\top z)^2 = 25$$; and $$\phi(x) = (1, 2\sqrt 2, 4)$$, $$\phi(z) = (9, 3\sqrt 2, 1)$$, whose dot product is $$9 + 12 + 4 = 25$$.

So we never need $$\phi$$ itself: replace every $$x_i^\top x_j$$ in the dual and in $$f(x)$$ by a **kernel** $$K(x_i, x_j) = \phi(x_i)^\top \phi(x_j)$$. This saves a lot of work. With 100 input features there are 5,050 different products $$x_i x_j$$, so $$\phi(x)$$ has 5,050 entries, but $$(x^\top z)^2$$ needs one dot product of length 100 and one squaring.

Two kernels are used most often. The polynomial kernel $$(x^\top z + c)^p$$ corresponds to all monomials up to degree $$p$$, a feature space whose dimension grows combinatorially, still at the cost of one dot product. The **RBF** (Gaussian) kernel

$$
K(x, z) = \exp\big(-\gamma \lVert x - z \rVert^2\big)
$$

corresponds to an infinite-dimensional feature space. With it, $$f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$$ is a weighted sum of Gaussian bumps centred on the support vectors: a smooth, flexible boundary. $$\gamma$$ sets the bump width (large $$\gamma$$: narrow bumps, wiggly boundary, high variance), and together with $$C$$ it is tuned by cross-validation ([[Train, Validation and Test Sets]]).

Which functions are valid kernels? Exactly those for which every Gram matrix $$[K(x_i, x_j)]_{ij}$$ is symmetric positive semidefinite (Mercer's condition). That guarantees a feature space exists and that the dual stays a convex problem.

The trick is not specific to SVMs. Any algorithm that touches data only through dot products can be kernelized: ridge regression, PCA, k-means. Gaussian processes are built on the same objects.

## Strengths, costs and where SVMs stand

The SVM optimization is convex, so there are no local minima and no initialization to worry about, and margin maximization works well with few examples and many features. The margin is a Euclidean distance, so a feature with a large numerical range dominates it, as in [[k-Nearest Neighbors]]: standardize the features first, as in Figure 2. Text classification with bag-of-words features was a long-time stronghold, and with a good kernel SVMs were the leading method on many benchmarks in the 2000s.

The cost is the kernel matrix: $$n^2$$ entries to store and, for standard solvers, between roughly $$n^2$$ and $$n^3$$ operations to train. At $$n = 100{,}000$$ the Gram matrix alone has $$10^{10}$$ entries. And the kernel is fixed by hand before training, while [[Neural Networks]] learn their feature map $$\phi$$ from the data and train with SGD in time linear in $$n$$. On large datasets of images, audio and text, learned features won. A neural network's last layer is still a linear classifier on learned features, and some are even trained with a hinge loss; the margin idea survives inside metric learning and [[Contrastive Learning]], whose losses ask that matching pairs score higher than non-matching ones by some margin.

For more than two classes, the usual approaches combine binary SVMs. **One-vs-rest** trains one classifier per class against all others and predicts the class with the largest $$f(x)$$. **One-vs-one** trains a classifier for every pair of classes (45 for ten classes), each on a smaller dataset, and lets them vote; scikit-learn's `SVC` works this way.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A linear SVM has $$w = (2, 0)$$ and $$b = -4$$. How wide is its margin corridor, and what hinge loss do the points $$(3, 1)$$ with $$y = +1$$, $$(2.25, 0)$$ with $$y = +1$$ and $$(2.2, 3)$$ with $$y = -1$$ incur?</summary>

The corridor is $$2/\lVert w \rVert = 1$$ wide, between $$x_1 = 1.5$$ and $$x_1 = 2.5$$. The scores $$f = 2x_1 - 4$$ are $$2, 0.5, 0.4$$, so the margins $$y f$$ are $$2, 0.5, -0.4$$ and the hinge losses $$\max(0, 1 - yf)$$ are $$0$$, $$0.5$$ (inside the corridor) and $$1.4$$ (misclassified).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does deleting every training point that is not a support vector and refitting give exactly the same SVM?</summary>

Complementary slackness gives $$\alpha_i = 0$$ for every point strictly outside the margin, and $$w = \sum_i \alpha_i y_i x_i$$ involves only points with $$\alpha_i > 0$$. In loss terms, the hinge loss of those points is exactly zero, so they exert no pull on the solution (see [What the dual says](#what-the-dual-says)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"A larger $$C$$ is always better, because fewer training points violate the margin." Is that right?</summary>

No. $$C$$ trades margin width against violations, which is a bias-variance knob: large $$C$$ chases individual points with a narrow corridor, small $$C$$ accepts violations for a wider one. In Figure 2, $$C = 0.03$$ and $$C = 100$$ give the same 96% held-out accuracy; tune $$C$$ by cross-validation.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Class $$+1$$ lies inside the circle $$x_1^2 + x_2^2 = 1$$ and class $$-1$$ outside it. A linear SVM fails. Why does the kernel $$K(x, z) = (x^\top z)^2$$ work?</summary>

It equals $$\phi(x)^\top \phi(z)$$ with $$\phi(x) = (x_1^2, \sqrt2\, x_1 x_2, x_2^2)$$. In that feature space the circle $$x_1^2 + x_2^2 = 1$$ is a plane, linear in the new coordinates, so a linear separator there is a circle in the original space, and the dual only ever needs $$K$$, never $$\phi$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">How much memory does the full kernel matrix take for $$n = 200{,}000$$ training points in float64?</summary>

$$n^2 = 4 \times 10^{10}$$ entries of 8 bytes, about 320 GB. That is why kernel SVMs struggle beyond about $$10^5$$ examples, while linear models and neural networks trained with SGD scale linearly in $$n$$.

</details>

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): the chapters on kernel methods and support vector machines.
- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 12 "Classification with Support Vector Machines".
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 9 "Support Vector Machines".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Soft-margin SVMs on Palmer penguins, features standardized before fitting.

(a) Adelie (−1) vs Chinstrap (+1), 219 penguins, linear kernel with a cheap price on violations, C = 0.03: the corridor between f = −1 and f = +1 (dashed) is 1.68 standard deviations wide and 84 points touch or enter it; every one of them is a support vector (circled).

(b) The same data with C = 100: violations are expensive, the corridor shrinks to 0.29 s.d. and only 12 support vectors remain. The boundary tilts, but both settings classify held-out penguins equally well (96% by 10-fold cross-validation); C is a bias-variance knob to tune, not a quality dial.

(c) Chinstrap vs the other two species (342 penguins), which no straight line separates: an RBF kernel with γ = 1 wraps a closed boundary around the Chinstrap cluster, using 53 support vectors, and reaches 95% held-out accuracy against 88% for a linear SVM.

</div>
