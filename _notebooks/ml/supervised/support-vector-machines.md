---
title: Support Vector Machines
updated: 2027-01-02
order: 5
tags: [supervised, classification]
aliases: [SVM]
---

> **Why it matters.** Many lines can separate two groups of points. A support vector machine (SVM) picks the one that keeps the widest empty strip, the margin, between the groups, because such a line is less likely to be wrong on new points close to it. With a technique called the kernel trick it can also draw curved boundaries. Training has no false minima to get stuck in, because the problem is convex. Before deep learning, SVMs were among the most accurate classifiers on many tasks, and their ideas are still used elsewhere.

**Builds on:** [[Logistic Regression]] · [[Dot Product and Norms]] · [[Loss Functions]] · [[Euclidean Distance]] · [[Lagrange Multipliers]]<br>**Leads to:** [[Convexity]] · [[Neural Networks]] · [[Gaussian Processes]]
{: .nb-path}

## Which separating line?

When two classes can be separated by a line, infinitely many lines do it, because a line that touches no point can always be shifted or turned a little. [[Logistic Regression]] chooses by probability: it takes the line that makes the observed labels most likely. The perceptron, an early algorithm that corrects its line after every mistake, stops at the first line without mistakes. The **support vector machine** asks a geometric question instead: which line stays as far as possible from the nearest training points on both sides?

Why is that a good idea? If the line passes very close to a training point, a new point that is almost the same can already fall on the wrong side. If there is a wide empty corridor around the line, a new point can differ more from the training points and still be classified correctly. The distance from the line to the nearest training point is the **margin**, and the SVM makes it as large as possible.

As in logistic regression, the model computes a score $$w^\top x + b$$, where $$w$$ holds one weight per feature and the number $$b$$ (the bias) shifts the line. The two labels are now written $$y_i = -1$$ and $$y_i = +1$$ instead of 0 and 1, which makes the formulas shorter. The prediction $$\hat y$$ is the sign of the score: $$+1$$ if it is positive, $$-1$$ if it is negative.

## The hard-margin SVM

### Distance to the hyperplane

To make the margin large, we first need a formula for the distance from a point to the boundary. The boundary is where the score is zero, $$w^\top x + b = 0$$. With two features this is a line, with more it is called a **hyperplane**.

The vector $$w$$ is perpendicular to the boundary. Take two points $$x$$ and $$x'$$ on it. Both satisfy the equation, and subtracting one from the other gives $$w^\top (x - x') = 0$$: the direction from one to the other has dot product 0 with $$w$$.

So the shortest way from a point $$x_i$$ to the boundary goes along $$w$$. Dividing $$w$$ by its length $$\lVert w \rVert$$ gives an arrow of length 1 in that direction. Walk a distance $$\gamma$$ (gamma) against it, from $$x_i$$ to the point $$x_i - \gamma\, w / \lVert w \rVert$$. We have reached the boundary when this point satisfies the boundary's equation. Put it in and solve for $$\gamma$$, using $$w^\top w = \lVert w \rVert^2$$:

$$
w^\top \Big(x_i - \gamma \frac{w}{\lVert w \rVert}\Big) + b = 0 \quad\Rightarrow\quad w^\top x_i + b - \gamma \lVert w \rVert = 0 \quad\Rightarrow\quad \gamma = \frac{w^\top x_i + b}{\lVert w \rVert} .
$$

For example, with $$w = (1, 1)$$ and $$b = -5$$ the point $$(3, 3)$$ has the score $$3 + 3 - 5 = 1$$, and its distance to the line is $$1/\sqrt2 = 0.707$$. For a point on the negative side the score, and so $$\gamma$$, is negative. Multiplying by the label $$y_i$$ gives a quantity that is positive exactly when $$x_i$$ is on the correct side:

$$
\gamma_i = \frac{y_i\,(w^\top x_i + b)}{\lVert w \rVert} .
$$

This is the **geometric margin** of point $$i$$. The margin of the classifier is the smallest of these over all training points, $$\min_i \gamma_i$$.

### Fixing the scale

The margin formula divides by $$\lVert w \rVert$$, and the same line can be written with many different $$w$$. For example, $$w = (1, 1)$$, $$b = -5$$ and $$w = (2, 2)$$, $$b = -10$$ describe the same line. At the point $$(3, 3)$$ the first gives $$w^\top x + b = 1$$ and the second gives 2. Only the distance is the same. The lengths of the two vectors are $$\sqrt{1 + 1} = \sqrt2$$ and $$\sqrt{4 + 4} = \sqrt8$$, and $$1/\sqrt2 = 2/\sqrt8 = 0.707$$.

Since $$(w, b)$$ and $$(c\,w, c\,b)$$ describe the same hyperplane for any $$c > 0$$, we may choose the scale that makes the formulas simplest:

1. Choose it so that the closest points satisfy $$y_i (w^\top x_i + b) = 1$$. No other point has a smaller value, so $$y_i (w^\top x_i + b) \ge 1$$ for all points.
2. Put this 1 into the top of the distance formula: the closest points are at distance $$1 / \lVert w \rVert$$ from the boundary. They lie on the two **margin hyperplanes** $$w^\top x + b = +1$$ and $$w^\top x + b = -1$$, one on each side. The corridor between these is $$2 / \lVert w \rVert$$ wide.
3. The widest corridor is the one with the smallest $$\lVert w \rVert$$. The smallest length also has the smallest square, so we can minimize $$\lVert w \rVert^2$$ instead. That is a plain sum of squares, without a square root, and easier to differentiate. A factor $$\tfrac12$$ in front cancels the 2 that appears in the derivative.

This turns the geometric question into an optimization problem. Find the $$w$$ and $$b$$ with the smallest $$\lVert w \rVert^2$$ among those that satisfy the condition from step 1 for all $$n$$ points ("subject to" introduces the conditions):

$$
\min_{w, b}\ \tfrac12 \lVert w \rVert^2 \quad \text{subject to} \quad y_i\,(w^\top x_i + b) \ge 1, \quad i = 1, \dots, n .
$$

The quantity to minimize is quadratic in $$w$$ and bowl-shaped (convex), and the conditions are linear in $$w$$ and $$b$$. Such a problem is called a **quadratic program**. It has no false minima, and standard software solves it reliably ([[Convexity]]).

This version is called the **hard-margin** SVM, because no point may enter the corridor. The training points that lie exactly on a margin hyperplane, with $$y_i (w^\top x_i + b) = 1$$, are called the **support vectors**. They hold the corridor in place: it cannot get wider without one of them falling inside.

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
<figcaption>Figure 1. Left: the maximum-margin line x₁ + x₂ = 5 (green) for the blue (−1) and orange (+1) points, with the margin lines x₁ + x₂ = 4 and 6 (dashed). Only the three circled support vectors touch the margin; moving any other point (without crossing a dashed line) does not change the solution. Right, for the section on the soft margin below: three losses for one point, as a function of m = y·f(x), the label times the score f(x) = wᵀx + b. The 0–1 loss (dashed) is 1 for a wrong answer and 0 for a right one. The hinge loss (blue) is exactly zero once m ≥ 1. The logistic loss (orange, computed with log base 2, in bits, so that it equals 1 at m = 0) is never zero. Both curves lie on or above the 0–1 loss everywhere.</figcaption>
</figure>

### Margin and support vectors by hand

Figure 1 uses the 11 points listed below, with the solution $$w = (1, 1)$$, $$b = -5$$. Check that every point satisfies its condition. The score of a point is its two coordinates added, minus 5. The score times the label, $$y_i (w^\top x_i + b)$$, is called the **functional margin** and must be at least 1:

- The negative points $$(1, 3)$$ and $$(3, 1)$$ have score $$4 - 5 = -1$$, and $$-1 \times (-1) = 1$$. The positive point $$(3, 3)$$ has score $$6 - 5 = 1$$, and $$+1 \times 1 = 1$$. All three have exactly 1, so these are the support vectors.
- The other negatives, $$(0, 1), (1, 1), (0, 2.5), (2, 0.5)$$, have functional margins $$4, 3, 2.5, 2.5$$. For $$(0, 1)$$ that is $$-1 \times (1 - 5) = 4$$.
- The other positives, $$(4, 3), (3, 4.5), (5, 2), (4.5, 4.5)$$, have $$2, 2.5, 2, 4$$.

The length of $$w$$ is $$\lVert w \rVert = \sqrt{1^2 + 1^2} = \sqrt 2$$, so the corridor is $$2/\sqrt 2 = 1.41$$ wide. This is the distance between the two dashed lines, $$x_1 + x_2 = 4$$ and $$x_1 + x_2 = 6$$. So far we know only that this $$w$$ is allowed. That no other allowed $$w$$ gives a wider corridor is shown in the section on the dual problem below.

## The soft margin and the hinge loss

Real classes often overlap, and then no line separates them and the hard-margin problem has no solution. Even when a line exists, one unusual point close to the other class can force a very narrow corridor. The **soft-margin** SVM therefore allows violations but charges for them. Point $$i$$ may fall short of the required 1 by an amount $$\xi_i \ge 0$$ (xi), called its **slack**. The sum of all slacks, times a constant $$C$$, is added to the quantity to minimize:

$$
\min_{w, b, \xi}\ \tfrac12 \lVert w \rVert^2 + C \sum_{i=1}^n \xi_i \quad \text{subject to} \quad y_i\,(w^\top x_i + b) \ge 1 - \xi_i, \quad \xi_i \ge 0 .
$$

A point with $$\xi_i = 0$$ obeys the original rule. With $$0 < \xi_i < 1$$ it is inside the corridor but still on the right side of the boundary. With $$\xi_i > 1$$ it is on the wrong side. The number $$C > 0$$, which we choose, sets the price of violations. With a very large $$C$$ almost no violation is accepted, as in the hard-margin SVM. With a small $$C$$ many violations are accepted in exchange for a wider corridor.

Since slack costs something, each slack at the best solution is as small as the conditions allow. A point with functional margin 1 or more needs none. One with functional margin 0.4 needs $$1 - 0.4 = 0.6$$. In one formula, $$\xi_i = \max\big(0,\ 1 - y_i (w^\top x_i + b)\big)$$. Put this into the problem and divide everything by $$Cn$$, which does not change which $$w$$ is best. The conditions disappear, and what remains is a loss averaged over the points plus a penalty. Here $$f(x)$$ is short for the score, and $$\lambda$$ (lambda) for the factor in front of the penalty:

$$
\min_{w, b}\ \frac{1}{n} \sum_{i=1}^n \max\big(0,\ 1 - y_i\, f(x_i)\big) + \lambda \lVert w \rVert^2, \qquad f(x) = w^\top x + b, \quad \lambda = \frac{1}{2Cn} .
$$

The loss $$\max(0, 1 - y f(x))$$ is called the **hinge loss**, because its graph is two straight pieces joined at a bend, like a hinge (Figure 1, right). The term $$\lambda \lVert w \rVert^2$$ is the L2 penalty of [[Regularization]], which keeps the weights small. So an SVM is a weighted sum trained with the hinge loss and an L2 penalty. It can be trained with small gradient steps ([[Stochastic Gradient Descent]]). At the bend, where the slope jumps from −1 to 0, one may use any value between the two (a subgradient).

**Compared with logistic regression.** With labels ±1, the cross-entropy loss of logistic regression can be written as $$\log(1 + e^{-y f(x)})$$, and the same penalty is often added to it. Both losses depend only on the functional margin $$m = y f(x)$$. It is negative for a wrong answer and large for a right answer far from the boundary. The table compares them, with the logistic loss in bits ($$\log_2$$) as in Figure 1. For $$m = -2$$ the hinge loss is $$1 - (-2) = 3$$, and the logistic loss is $$\log_2(1 + e^{2}) = \log_2 8.39 = 3.07$$:

| Margin $$m$$ | Hinge loss | Logistic loss (bits) |
| --- | --- | --- |
| −2 (wrong) | 3 | 3.07 |
| 0.5 (right, inside the corridor) | 0.5 | 0.68 |
| 1 (on the margin) | 0 | 0.45 |
| 3 (right, far outside) | 0 | 0.07 |

For wrong answers the two are similar: both grow nearly in a straight line as the point moves farther to the wrong side.

They differ for right answers. The hinge loss is *exactly* zero once a point is outside the corridor on its own side. Its gradient is then zero too, so such a point has no influence on the solution, and an SVM depends on only some of the training points. The logistic loss is never zero, so every point keeps a small influence. Logistic regression also gives a probability, because its loss was derived from one. The hinge loss was not, and the score of an SVM is not a probability.

Figure 2 shows the effect of $$C$$ on real, overlapping data. Its third panel uses a curved boundary, which [the kernel trick](#the-kernel-trick) below explains.

<figure class="nb-fig">
<img src="/assets/img/notebook/support-vector-machines-penguins.png" alt="Three panels of penguins plotted by bill length (x, mm) and bill depth (y, mm), with the decision boundary f = 0 as a solid line, the margin lines f = ±1 dashed, and support vectors circled in black. a: Adelie (orange) against Chinstrap (blue) with a linear SVM at C = 0.03; a wide corridor holds 84 circled support vectors, many of them inside the margin. b: the same data at C = 100; a narrow corridor and only 12 circled support vectors near the boundary. c: Chinstrap (blue) against Adelie and Gentoo together (orange) with an RBF kernel; the solid boundary is a closed curve around the Chinstrap cluster in the upper right, and the 53 circled support vectors lie on the dashed margin lines or between them, a few at the outer edges of the other clusters, far from the solid boundary." loading="lazy">
<figcaption>Figure 2. Soft-margin SVMs on real penguins; support vectors are circled. (a) Violations are cheap (C = 0.03): a wide corridor with 84 support vectors. (b) Violations are expensive (C = 100): the corridor shrinks and 12 support vectors remain. Both classify penguins not used for training equally well (96% correct), so a higher C is not automatically better. (c) A species that no straight line can separate from the other two: with an RBF kernel (explained below) the boundary is a closed curve around it. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## The dual problem

### Deriving it

The hard-margin problem can be rewritten in a second form, called the **dual problem**. It has the same solution, and it shows two things that the first form hides: which training points decide the boundary, and that the data are needed only through dot products between pairs of points. The second one makes curved boundaries possible, as the next section shows.

The rewriting uses [[Lagrange Multipliers]], a way to handle minimization under conditions. Give each training point a number $$\alpha_i \ge 0$$ (alpha), its multiplier. It measures how hard the point's condition pushes on the solution, and it is 0 if the condition does not matter. Minimizing over $$w$$ and $$b$$ then gives $$w = \sum_i \alpha_i y_i x_i$$: the weight vector is a weighted sum of the training points. So it is enough to find the multipliers. They solve the following problem, where the sum over $$i, j$$ runs over all pairs of training points:

$$
\max_{\alpha}\ \sum_i \alpha_i - \tfrac12 \sum_{i,j} \alpha_i \alpha_j\, y_i y_j\, x_i^\top x_j \quad \text{subject to} \quad \alpha_i \ge 0, \quad \sum_i \alpha_i y_i = 0 .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">The derivation</summary>

Write each condition as $$1 - y_i (w^\top x_i + b) \le 0$$, multiply it by its $$\alpha_i \ge 0$$, and add all of these to the quantity to minimize. The result is called the Lagrangian $$\mathcal{L}$$:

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

Substitute $$w$$ back. Since $$\lVert w \rVert^2 = w^\top w$$ is the product of two such sums, the first term becomes $$\tfrac12 \sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^\top x_j$$, the term with $$w$$ in the sum becomes $$-\sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^\top x_j$$, the term with $$b$$ vanishes because $$\sum_i \alpha_i y_i = 0$$, and $$\sum_i \alpha_i$$ remains. What is left is the dual problem above.

</details>

For the soft margin the only change is an upper limit, $$0 \le \alpha_i \le C$$: no single point can push harder than $$C$$. The first form is called the **primal** problem. For the SVM, the smallest value of the primal and the largest value of the dual are equal, which is called **strong duality**. It holds because the problem is convex and its conditions are linear.

### What the dual says

**Support vectors.** At the solution, every training point satisfies

$$
\alpha_i \big(y_i (w^\top x_i + b) - 1\big) = 0 .
$$

This rule is called complementary slackness. It is one of the conditions that every best solution under constraints must satisfy (the KKT conditions in [[Lagrange Multipliers]]). A product is zero only if one of its factors is zero, so there are two cases:

- The point is outside the corridor. Its functional margin is above 1, so the bracket is positive and $$\alpha_i$$ must be 0. In Figure 1, the point $$(4, 3)$$ has functional margin 2, so its bracket is $$2 - 1 = 1$$ and its multiplier is 0.
- The point is exactly on the edge of the corridor. The bracket is 0, so $$\alpha_i$$ may be positive. With a soft margin, points inside the corridor or on the wrong side also have $$\alpha_i > 0$$, and they count as support vectors too.

Since $$w = \sum_i \alpha_i y_i x_i$$, points with $$\alpha_i = 0$$ add nothing to $$w$$. The solution is built from the support vectors alone. Delete all the other training points, train again, and the boundary stays the same.

**Checking Figure 1.** Now we can show that $$w = (1, 1)$$ is the best solution there. The support vectors are $$(3, 3)$$ with $$y = +1$$, and $$(1, 3)$$ and $$(3, 1)$$ with $$y = -1$$. A solver gives them the multipliers 1, 0.5 and 0.5, and all other points 0. The condition $$\sum_i \alpha_i y_i = 0$$ holds: $$1 - 0.5 - 0.5 = 0$$. The weight vector is

$$
w = 1 \cdot (3, 3) - 0.5 \cdot (1, 3) - 0.5 \cdot (3, 1) = (3 - 0.5 - 1.5,\ 3 - 1.5 - 0.5) = (1, 1) .
$$

The double sum in the dual is $$\lVert w \rVert^2 = 2$$, so the dual has the value $$\sum_i \alpha_i - \tfrac12 \lVert w \rVert^2 = 2 - 1 = 1$$. The primal has the value $$\tfrac12 \lVert w \rVert^2 = 1$$, the same number. A dual value can never be above a primal value, as long as both satisfy their conditions. So no allowed $$w$$ can give a primal value below 1, and $$w = (1, 1)$$, $$b = -5$$ has the widest corridor possible.

**Only dot products.** The data enter the dual only through the dot products $$x_i^\top x_j$$, and the prediction for a new point is

$$
f(x) = w^\top x + b = \sum_i \alpha_i y_i\, x_i^\top x + b ,
$$

where $$x$$ is the new point. Again only dot products appear, now between the new point and the support vectors.

## The kernel trick

Suppose one class lies inside a circle and the other outside it. No straight line separates them. The usual remedy is to compute new features from the old ones and to draw a straight boundary in the space of the new features. The function that computes them is called a **feature map** $$\phi(x)$$ (phi). Take for example $$\phi(x) = (x_1^2, \sqrt 2\, x_1 x_2, x_2^2)$$, which turns 2 features into 3. The circle $$x_1^2 + x_2^2 = 1$$ becomes "first new feature plus third new feature equals 1". This is the equation of a flat plane in the new space, so an ordinary SVM can find it there.

Computing many new features can be expensive. But the dual needs only dot products, and the dot product of two mapped points $$\phi(x)$$ and $$\phi(z)$$ has a short formula. Multiply matching entries and add:

$$
\phi(x)^\top \phi(z) = x_1^2 z_1^2 + 2 x_1 x_2 z_1 z_2 + x_2^2 z_2^2 = (x_1 z_1 + x_2 z_2)^2 = (x^\top z)^2 .
$$

Check with $$x = (1, 2)$$ and $$z = (3, 1)$$. The short way: $$x^\top z = 1 \cdot 3 + 2 \cdot 1 = 5$$, so $$(x^\top z)^2 = 25$$. The long way: $$\phi(x) = (1, 2\sqrt 2, 4)$$, $$\phi(z) = (9, 3\sqrt 2, 1)$$, whose dot product is $$9 + 12 + 4 = 25$$.

So we never need to compute $$\phi$$ itself. A function that gives the dot product of two mapped points directly, $$K(x_i, x_j) = \phi(x_i)^\top \phi(x_j)$$, is called a **kernel**. Replacing every $$x_i^\top x_j$$ in the dual and in $$f(x)$$ by $$K(x_i, x_j)$$ is the **kernel trick**. It saves a lot of work. With 100 input features there are $$100 \cdot 101 / 2 = 5{,}050$$ different products of two features (a feature may be multiplied by itself), so $$\phi(x)$$ has 5,050 entries. But $$(x^\top z)^2$$ needs one dot product of length 100 and one squaring.

Two kernels are used most often. The **polynomial kernel** $$(x^\top z + c)^p$$, with constants $$c > 0$$ and $$p$$, corresponds to new features that are all products of up to $$p$$ of the old ones. Their number grows very fast with $$p$$, but the kernel still costs one dot product and one power. The **RBF kernel** (radial basis function, also called the Gaussian kernel)

$$
K(x, z) = \exp\big(-\gamma \lVert x - z \rVert^2\big)
$$

measures how close two points are. It is 1 when they are equal and falls toward 0 as they move apart. It corresponds to infinitely many new features, which nobody could write down, but the kernel itself is easy to compute. With it, the score $$f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$$ adds up one bump per support vector: a hill around each positive one and a dip around each negative one. The boundary is the curve where hills and dips, together with $$b$$, cancel to 0.

Here $$\gamma$$ is a setting we choose, not the distance $$\gamma$$ from before. It sets how fast a bump falls off. A large $$\gamma$$ gives narrow bumps and a boundary that bends around single points, which risks overfitting. A small $$\gamma$$ gives wide bumps and a smoother boundary. Choose $$\gamma$$ and $$C$$ together, by comparing several pairs with cross-validation ([[Train, Validation and Test Sets]]).

Not every function $$K$$ is a kernel. Compute $$K$$ for all pairs of some points and write the values in a table, entry $$(i, j)$$ for the pair $$x_i, x_j$$. This is called the **Gram matrix**. $$K$$ is a valid kernel exactly when this matrix is always symmetric and **positive semidefinite**, whichever points we take. Positive semidefinite means that it has no negative eigenvalues, as must be the case for a table of real dot products. This is known as Mercer's condition. It guarantees that a feature map $$\phi$$ exists and that the dual has no false optima.

The trick also works for other methods that use the data only through dot products, such as ridge regression, principal component analysis ([[Principal Component Analysis|PCA]]) and [[k-Means Clustering|k-means]]. [[Gaussian Processes]] use kernels too, to say how similar the outputs at two inputs should be.

## Strengths, costs and where SVMs stand

The SVM problem is convex, so the result does not depend on where the search starts. The method also copes with few examples and many features. Text is the classic case: each document is described by how often each word of the vocabulary occurs in it (a **bag of words**), which gives thousands of features per document. SVMs were a standard choice for sorting such documents, and with a suitable kernel they led many benchmarks in the 2000s. One thing to watch: the margin is a Euclidean distance, so a feature with a large numerical range dominates it, as in [[k-Nearest Neighbors]]. Standardize the features first, as was done for Figure 2.

The weak point is the number of examples $$n$$. The kernel matrix has one entry per pair of examples, $$n^2$$ in total, and standard solvers need roughly between $$n^2$$ and $$n^3$$ operations. With $$n = 100{,}000$$ the matrix has $$10^{10}$$ entries. Also, the kernel must be chosen before training. [[Neural Networks]] instead learn their features $$\phi$$ from the data, and one pass over the training data costs an amount of work proportional to $$n$$. On large collections of images, audio and text they became more accurate than SVMs.

The ideas live on. The last layer of a neural network classifier is still a linear classifier, working on learned features. And some networks are trained with a loss that contains a margin. [[Contrastive Learning]], for example, trains a network so that two views of the same image get a higher similarity score than two different images. Some of its losses ask for a difference of at least a fixed amount.

An SVM separates two classes. For more, several are combined. **One-vs-rest** trains one SVM per class, which separates that class from all others, and predicts the class with the highest score $$f(x)$$. **One-vs-one** trains one SVM for every pair of classes, which makes $$10 \cdot 9 / 2 = 45$$ for ten classes. Each is trained only on the examples of its two classes, and then they vote. The class `SVC` of the Python library scikit-learn works this way.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A linear SVM has $$w = (2, 0)$$ and $$b = -4$$. How wide is its margin corridor, and what hinge loss do the points $$(3, 1)$$ with $$y = +1$$, $$(2.25, 0)$$ with $$y = +1$$ and $$(2.2, 3)$$ with $$y = -1$$ incur?</summary>

The length of $$w$$ is 2, so the corridor is $$2/\lVert w \rVert = 2/2 = 1$$ wide. Its edges are where the score $$f = 2x_1 - 4$$ is −1 and +1, which is at $$x_1 = 1.5$$ and $$x_1 = 2.5$$. The scores of the three points are $$2, 0.5, 0.4$$. Times the labels, the functional margins $$y f$$ are $$2, 0.5, -0.4$$. The hinge losses $$\max(0, 1 - yf)$$ are $$0$$ (outside the corridor on the right side), $$0.5$$ (inside the corridor) and $$1.4$$ (on the wrong side).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does deleting every training point that is not a support vector and refitting give exactly the same SVM?</summary>

At the solution, every point outside the corridor has the multiplier $$\alpha_i = 0$$ (complementary slackness). The weight vector $$w = \sum_i \alpha_i y_i x_i$$ is therefore a sum over the support vectors only, and removing the other points removes only zeros. The hinge loss says the same: for those points it is exactly zero, also when $$w$$ and $$b$$ change a little, so they have no influence on the solution (see [What the dual says](#what-the-dual-says)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"A larger $$C$$ is always better, because fewer training points violate the margin." Is that right?</summary>

No. What counts is the error on new points, not the number of violations in the training set. A large $$C$$ makes the corridor narrow and lets a few training points near the boundary decide where it goes (high variance). A small $$C$$ accepts more violations and gives a wider corridor, and if it is too small the boundary can ignore the data too much (high bias). In Figure 2, $$C = 0.03$$ and $$C = 100$$ both classify 96% of the penguins not used for training correctly. Choose $$C$$ by cross-validation.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Class $$+1$$ lies inside the circle $$x_1^2 + x_2^2 = 1$$ and class $$-1$$ outside it. A linear SVM fails. Why does the kernel $$K(x, z) = (x^\top z)^2$$ work?</summary>

It equals $$\phi(x)^\top \phi(z)$$ with the new features $$\phi(x) = (x_1^2, \sqrt2\, x_1 x_2, x_2^2)$$. In the new features the circle $$x_1^2 + x_2^2 = 1$$ reads "first entry plus third entry equals 1", which is a flat plane. So a linear SVM in the new space can separate the classes, and its boundary, seen in the original two features, is the circle. The dual needs only the values $$K(x_i, x_j)$$, so $$\phi$$ is never computed.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">How much memory does the full kernel matrix take for $$n = 200{,}000$$ training points in float64?</summary>

There is one entry per pair of points, $$n^2 = 4 \times 10^{10}$$ in total. A float64 number takes 8 bytes, so this is $$3.2 \times 10^{11}$$ bytes, or 320 GB, more than the memory of most computers. That is why kernel SVMs become impractical beyond about $$10^5$$ examples. Linear models and neural networks trained with SGD need no such matrix, and one pass over the data costs work proportional to $$n$$.

</details>

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): the chapters on kernel methods and support vector machines.
- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 12 "Classification with Support Vector Machines".
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 9 "Support Vector Machines".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Soft-margin SVMs on Palmer penguins, features standardized before fitting.

(a) Adelie (−1) vs Chinstrap (+1), 219 penguins, linear kernel with a cheap price on violations, C = 0.03: the corridor between f = −1 and f = +1 (dashed) is 1.68 standard deviations wide and 84 points touch or enter it; every one of them is a support vector (circled).

(b) The same data with C = 100: violations are expensive, the corridor shrinks to 0.29 s.d. and only 12 support vectors remain. The boundary tilts, but both settings classify held-out penguins equally well (96% by 10-fold cross-validation: split the data into 10 parts and predict each with a model trained on the other nine). C has to be tuned; a higher value is not automatically better.

(c) Chinstrap vs the other two species (342 penguins), which no straight line separates: an RBF kernel with γ = 1 wraps a closed boundary around the Chinstrap cluster, using 53 support vectors, and reaches 95% held-out accuracy against 88% for a linear SVM.

</div>
