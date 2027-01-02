---
title: Logistic Regression
updated: 2027-01-02
order: 2
tags: [supervised, classification]
aliases: [Sigmoid]
---

> **Why it matters.** Most yes/no questions in ML (spam or not, click or not, the next token is "the" or not) need a *probability*, not just a label. Logistic regression is the simplest common model that outputs one. It computes a weighted sum of the inputs, as [[Linear Regression]] does, and turns it into a number between 0 and 1 with an S-shaped function, the sigmoid. It is trained with the cross-entropy loss, which punishes a low probability for the true answer. A single neuron of a neural network can do exactly this calculation.

**Builds on:** [[Dot Product and Norms]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]] · [[Loss Functions]] · [[Linear Regression]]<br>**Leads to:** [[Softmax]] · [[Neural Networks]] · [[Support Vector Machines]] · [[Gradient Descent]]
{: .nb-path}

## From a score to a probability

Call the two possible answers class 1 (for example spam) and class 0 (not spam). Compute a score for the input as in [[Linear Regression]]: multiply each feature by a weight and add. We want a score far above 0 to mean "almost surely class 1", and a score far below 0 "almost surely class 0". A score can be any real number, but a probability must lie between 0 and 1. So pass the score through an S-shaped function, the **sigmoid**, written $$\sigma$$ (sigma). It turns the score 2 into 0.88, the score 0 into 0.5 and the score −2 into 0.12.

**Model.** Let $$x$$ be the input, with a constant $$x_0 = 1$$ in front as before, $$\theta$$ the weights, and $$y$$ the true label, which is 0 or 1. The score is $$z$$, and $$p$$ is the predicted probability that $$y = 1$$ for this input, written $$P(y = 1 \mid x)$$:

$$
z = \theta^\top x, \qquad p = P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}.
$$

Here $$e \approx 2.718$$ is the base of the natural logarithm, and $$\log$$ always means that logarithm in this note. For a very negative $$z$$, $$e^{-z}$$ is huge and $$p$$ is near 0. For a very positive $$z$$, $$e^{-z}$$ is near 0 and $$p$$ is near 1. Three facts are useful later:

- $$\sigma(0) = 0.5$$: a score of 0 means the model cannot decide.
- $$\sigma(-z) = 1 - \sigma(z)$$: the scores 2 and −2 give 0.88 and $$1 - 0.88 = 0.12$$.
- The slope of the sigmoid is $$\sigma'(z) = \sigma(z)(1 - \sigma(z))$$, derived below.

**What the score means.** The **odds** compare a probability with its opposite: $$p = 0.8$$ gives odds $$0.8 / 0.2 = 4$$, "4 to 1". Solving $$p = \sigma(z)$$ for $$z$$ gives $$z = \log\frac{p}{1 - p}$$, the logarithm of the odds, or **log-odds**. So the score is the log-odds of class 1, and the model assumes that this quantity is a weighted sum of the features.

**Decision rule.** Predict 1 when $$p \ge 0.5$$, which is the same as $$z = \theta^\top x \ge 0$$. The inputs with score exactly 0 form the **decision boundary** between the two classes. With two features the equation $$\theta_0 + \theta_1 x_1 + \theta_2 x_2 = 0$$ describes a straight line. With three it is a plane, and with more it is called a hyperplane.

The threshold 0.5 is a choice. If one class is rare, or one kind of mistake costs more than the other, another threshold can serve you better. Compare several on validation data, examples that were not used for training.

<figure class="nb-fig">
<svg viewBox="0 0 600 252" width="600" role="img" aria-label="Sigmoid curve with threshold at z = 0, and a linear decision boundary separating two classes in 2D">
<rect class="fm" x="155" y="40" width="115" height="170"/>
<line class="ax" x1="40" y1="210" x2="270" y2="210"/>
<line class="ax" x1="40" y1="210" x2="40" y2="40"/>
<line class="grid" x1="40" y1="125" x2="270" y2="125"/>
<line class="grid" x1="40" y1="40" x2="270" y2="40"/>
<text class="ts" x="34" y="214" text-anchor="end">0</text>
<text class="ts" x="34" y="129" text-anchor="end">0.5</text>
<text class="ts" x="34" y="44" text-anchor="end">1</text>
<text class="ts tc" x="40" y="224">−6</text>
<text class="ts tc" x="97.5" y="224">−3</text>
<text class="ts tc" x="155" y="224">0</text>
<text class="ts tc" x="212.5" y="224">3</text>
<text class="ts tc" x="270" y="224">6</text>
<path class="c1 thick" d="M40,209.6 L42.4,209.5 L44.8,209.5 L47.2,209.4 L49.6,209.3 L52,209.2 L54.4,209.1 L56.8,209 L59.2,208.9 L61.6,208.7 L64,208.5 L66.4,208.3 L68.8,208.1 L71.1,207.9 L73.5,207.6 L75.9,207.3 L78.3,206.9 L80.7,206.5 L83.1,206.1 L85.5,205.6 L87.9,205 L90.3,204.4 L92.7,203.7 L95.1,202.8 L97.5,201.9 L99.9,200.9 L102.3,199.8 L104.7,198.5 L107.1,197.1 L109.5,195.5 L111.9,193.8 L114.3,191.9 L116.7,189.7 L119.1,187.4 L121.5,184.8 L123.9,182 L126.2,179 L128.6,175.7 L131,172.1 L133.4,168.3 L135.8,164.3 L138.2,160 L140.6,155.5 L143,150.7 L145.4,145.8 L147.8,140.8 L150.2,135.6 L152.6,130.3 L155,125 L157.4,119.7 L159.8,114.4 L162.2,109.2 L164.6,104.2 L167,99.3 L169.4,94.5 L171.8,90 L174.2,85.7 L176.6,81.7 L179,77.9 L181.4,74.3 L183.8,71 L186.1,68 L188.5,65.2 L190.9,62.6 L193.3,60.3 L195.7,58.1 L198.1,56.2 L200.5,54.5 L202.9,52.9 L205.3,51.5 L207.7,50.2 L210.1,49.1 L212.5,48.1 L214.9,47.2 L217.3,46.3 L219.7,45.6 L222.1,45 L224.5,44.4 L226.9,43.9 L229.3,43.5 L231.7,43.1 L234.1,42.7 L236.5,42.4 L238.9,42.1 L241.2,41.9 L243.6,41.7 L246,41.5 L248.4,41.3 L250.8,41.1 L253.2,41 L255.6,40.9 L258,40.8 L260.4,40.7 L262.8,40.6 L265.2,40.5 L267.6,40.5 L270,40.4"/>
<line class="c2 dash" x1="155" y1="210" x2="155" y2="40"/>
<line class="cm dash" x1="40" y1="125" x2="270" y2="125"/>
<circle class="f2" cx="145.4" cy="145.8" r="4"/>
<text class="ts" x="139.4" y="149.8" text-anchor="end">σ(−0.5) = 0.38</text>
<text class="ts tc" x="97.5" y="104">predict 0</text>
<text class="ts tc" x="218" y="104">predict 1</text>
<text class="t tc" x="155" y="242">z = θᵀx</text>
<text class="tb tc" x="155" y="20">σ(z) = 1 / (1 + e⁻ᶻ)</text>
<line class="ax" x1="345" y1="210" x2="573" y2="210"/>
<line class="ax" x1="345" y1="210" x2="345" y2="35.2"/>
<text class="ts tc" x="383" y="224">1</text>
<text class="ts tc" x="421" y="224">2</text>
<text class="ts tc" x="459" y="224">3</text>
<text class="ts tc" x="497" y="224">4</text>
<text class="ts tc" x="535" y="224">5</text>
<text class="ts tc" x="335" y="176">1</text>
<text class="ts tc" x="335" y="138">2</text>
<text class="ts tc" x="335" y="100">3</text>
<text class="ts tc" x="335" y="62">4</text>
<line class="cm dash" x1="345" y1="179.5" x2="375.5" y2="210"/>
<line class="c2 thick" x1="345" y1="96" x2="459" y2="210"/>
<line class="cm dash" x1="371.5" y1="39" x2="542.5" y2="210"/>
<circle class="f1" cx="440" cy="134" r="4.5"/>
<circle class="f1" cx="466.6" cy="156.8" r="4.5"/>
<circle class="f1" cx="405.8" cy="92.2" r="4.5"/>
<circle class="f1" cx="474.2" cy="99.8" r="4.5"/>
<circle class="f1" cx="428.6" cy="69.4" r="4.5"/>
<circle class="f1" cx="504.6" cy="172" r="4.5"/>
<circle class="f1" cx="519.8" cy="118.8" r="4.5"/>
<circle class="f1" cx="459" cy="58" r="4.5"/>
<rect class="f2" x="360" y="168" width="8" height="8"/>
<rect class="f2" x="382.8" y="187" width="8" height="8"/>
<rect class="f2" x="401.8" y="171.8" width="8" height="8"/>
<rect class="f2" x="367.6" y="130" width="8" height="8"/>
<rect class="f2" x="352.4" y="190.8" width="8" height="8"/>
<rect class="f2" x="420.8" y="190.8" width="8" height="8"/>
<rect class="f2" x="356.2" y="92" width="8" height="8"/>
<rect class="f2" x="439.8" y="171.8" width="8" height="8"/>
<circle class="fb" cx="383" cy="153" r="6"/>
<circle class="c1 thick" cx="383" cy="153" r="5"/>
<text class="ts tc" x="386" y="170">(1, 1.5)</text>
<text class="ts" x="462" y="205.4">p = 0.5</text>
<text class="ts" x="545.6" y="205.4">p = 0.9</text>
<text class="ts" x="377.7" y="205.4">0.1</text>
<rect class="f2" x="345" y="234" width="8" height="8"/>
<text class="ts" x="357" y="242">class 0</text>
<circle class="f1" cx="530" cy="238" r="4.5"/>
<text class="ts" x="538" y="242">class 1</text>
<text class="tb tc" x="450" y="20">Boundary θᵀx = 0 in input space</text>
<text class="t tc" x="450" y="242">x₁</text>
<text class="t tc" x="335" y="40">x₂</text>
</svg>
<figcaption>Figure 1. Left: the sigmoid squashes the score z = θᵀx into a probability; predicting 1 when σ(z) ≥ 0.5 is the same as z ≥ 0 (shaded). Right: an example with two features and weights θ = (−3, 1, 1). The score is z = −3 + x₁ + x₂, so the boundary z = 0 is the line x₁ + x₂ = 3 (orange). The dashed lines are where p = 0.1 and p = 0.9. The ringed point (1, 1.5) is a class 1 example on the wrong side of the line; it is worked by hand below.</figcaption>
</figure>

## Where the sigmoid comes from

Many functions have an S shape. Why this one? It appears by itself when you compute the probability of a class with [[Bayes' Theorem]], which turns "how often does this word occur in spam?" into "how likely is a message with this word to be spam?".

Take 1,000 messages, 400 of them spam and 600 normal. A certain word appears in 20% of the spam messages and in 2% of the normal ones. So $$0.20 \cdot 400 = 80$$ spam messages and $$0.02 \cdot 600 = 12$$ normal ones contain it, and a message with this word is spam with probability $$80 / (80 + 12) = 0.87$$. The odds are 80 to 12, and their log is $$\log(80/12) = 1.90$$. Put this number into the sigmoid: $$\sigma(1.90) = 0.87$$, the same probability.

This works for any two-class problem. The count 80 came from "how common the class is" times "how likely the input is in that class". In general, write $$\pi_1$$ and $$\pi_0$$ for how common the two classes are (here 0.4 and 0.6; these are called the **priors**, and $$\pi$$ is only a name, not 3.14). Write $$p(x \mid 1)$$ and $$p(x \mid 0)$$ for how likely the input $$x$$ is within class 1 and class 0 (here 0.20 and 0.02). Then

$$
P(y = 1 \mid x) = \frac{p(x \mid 1)\,\pi_1}{p(x \mid 1)\,\pi_1 + p(x \mid 0)\,\pi_0} = \frac{1}{1 + e^{-a(x)}}, \qquad a(x) = \log\frac{p(x \mid 1)\,\pi_1}{p(x \mid 0)\,\pi_0}.
$$

To get the second form, divide the top and the bottom of the fraction by the top. The bottom becomes 1 plus the class-0 product over the class-1 product, and that ratio is $$e^{-a(x)}$$. So the true probability of class 1, given the input, is *always* the sigmoid of the log-odds $$a(x)$$.

Logistic regression makes one assumption: that $$a(x)$$ is a weighted sum of the features plus a constant. Here is a case where that holds exactly. Let $$x$$ be one number that follows a [[Gaussian Distribution]] with variance 1 in both classes, with mean 2 in class 1 and mean 0 in class 0. Let both classes be equally common, so $$\pi_1$$ and $$\pi_0$$ cancel. The density with mean $$\mu$$ is a constant times $$e^{-(x - \mu)^2/2}$$. The constant is the same for both and cancels too, and the log of the ratio of the two exponentials is the difference of the exponents:

$$
a(x) = -\tfrac12 (x - 2)^2 + \tfrac12 x^2 = 2x - 2 .
$$

The $$x^2$$ terms cancel, and what is left, $$2x - 2$$, is a weight 2 times the feature plus a constant −2. At $$x = 1$$, halfway between the two means, it is 0 and the probability is 0.5. The same cancellation happens with several features when both classes are Gaussian with the same covariance matrix, that is, when the two clouds of points have the same shape and differ only in position.

## Cross-entropy from the Bernoulli likelihood

To train the model we need a loss. Treat the label $$y$$ as the result of a coin flip that gives 1 with probability $$p$$ (a Bernoulli variable). The probability of the label we actually observed is $$p$$ if $$y = 1$$ and $$1 - p$$ if $$y = 0$$. Both cases fit in one formula, $$P(y \mid x) = p^{y}(1 - p)^{1 - y}$$, because a power of 0 gives 1. [[Maximum Likelihood Estimation]] chooses the weights that make this probability as high as possible. Taking the log and a minus sign turns it into a loss $$\ell$$ to make small, called the binary [[Cross-Entropy and KL Divergence|cross-entropy]] or log-loss:

$$
\ell(\theta) = -\big[y \log p + (1 - y)\log(1 - p)\big].
$$

One of the two terms is always 0, and the loss is minus the log of the probability given to the true label. If that probability is 0.99, the loss is $$-\log 0.99 = 0.01$$. If it is 0.01, the loss is $$-\log 0.01 = 4.61$$, and it grows without limit as the probability goes to 0. [[Loss Functions]] compares this loss with squared error.

## The gradient, step by step

To lower the loss by [[Gradient Descent]] (small steps downhill), we need its gradient with respect to the weights $$\theta$$. For one example, the weights change the score, the score changes the probability, and the probability changes the loss: $$\theta \to z \to p \to \ell$$. The [[Chain Rule]] multiplies the three rates of change:

$$
\frac{\partial \ell}{\partial \theta} = \frac{\partial \ell}{\partial p} \cdot \frac{dp}{dz} \cdot \frac{\partial z}{\partial \theta}.
$$

**Loss with respect to the probability.** The derivative of $$\log p$$ is $$1/p$$, and that of $$\log(1 - p)$$ is $$-1/(1 - p)$$. Put the two terms over a common denominator:

$$
\frac{\partial \ell}{\partial p} = -\frac{y}{p} + \frac{1 - y}{1 - p} = \frac{-y(1 - p) + (1 - y)p}{p(1 - p)} = \frac{p - y}{p(1 - p)}.
$$

**Probability with respect to the score.** Write $$\sigma(z) = (1 + e^{-z})^{-1}$$ and differentiate:

$$
\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2} = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z)\,\big(1 - \sigma(z)\big) = p(1 - p).
$$

The second factor is $$1 - \sigma(z)$$ because the two fractions $$\frac{1}{1 + e^{-z}}$$ and $$\frac{e^{-z}}{1 + e^{-z}}$$ add up to 1.

**Score with respect to the weights.** $$z = \theta^\top x$$, so $$\partial z / \partial \theta = x$$.

Multiply the three factors. The $$p(1 - p)$$ cancels:

$$
\nabla_\theta \ell = \frac{p - y}{p(1 - p)} \cdot p(1 - p) \cdot x = (p - y)\, x.
$$

This is "error times input", the same form as in linear regression, where each example contributed (prediction − target) times $$x$$. For $$n$$ examples, write the inputs as the rows of a matrix $$X$$ and collect the $$n$$ predicted probabilities and the $$n$$ labels in two vectors, also called $$p$$ and $$y$$. The gradient of the mean loss is then $$\frac{1}{n} X^\top (p - y)$$.

**A quicker check.** Substitute $$p = \sigma(z)$$ into the loss. It simplifies to $$\ell = \log(1 + e^{z}) - yz$$, and its derivative in $$z$$ is $$\sigma(z) - y$$ directly.

This form, which starts from the score $$z$$, is also the one to use in code. A computer stores a limited number of digits, so for an extreme score $$p$$ or $$1 - p$$ can be rounded to exactly 0, and the log of 0 is minus infinity. Libraries therefore offer one function that takes the score directly. It is often called "BCE with logits": BCE is short for binary cross-entropy, and a **logit** is another name for the score $$z$$. For a large $$z$$, such as 1000, $$e^{z}$$ would also be too big to store. So the function computes the same value as $$\max(z, 0) - yz + \log(1 + e^{-\lvert z \rvert})$$, where the exponent is never positive; see [[Numerical Stability]].

**Why the cancellation matters.** The sigmoid is flat at both ends: its slope $$p(1 - p)$$ is tiny when $$p$$ is near 0 or 1. Suppose we had used the squared error $$(p - y)^2$$ on the probability instead. Its gradient in $$z$$ is $$2(p - y)\,p(1 - p)$$, which keeps that small factor. Take a wrong prediction made with great confidence: $$p = 0.01$$ when the truth is $$y = 1$$. Squared error gives $$2 \cdot (-0.99) \cdot 0.01 \cdot 0.99 = -0.0196$$, so the score hardly moves. Cross-entropy gives $$p - y = -0.99$$, fifty times larger. The log in the cross-entropy exactly cancels the flat slope of the sigmoid, so the model makes its biggest corrections where it is most confidently wrong ([[Loss Functions]]).

## One gradient step by hand

Use the model of Figure 1 (right), with weights $$\theta = (\theta_0, \theta_1, \theta_2) = (-3, 1, 1)$$ and the boundary $$x_1 + x_2 = 3$$. Take the ringed point, the example with features $$x_1 = 1$$ and $$x_2 = 1.5$$ and true label $$y = 1$$.

1. Score: $$z = -3 + 1 \cdot 1 + 1 \cdot 1.5 = -0.5$$.
2. Probability: $$p = \sigma(-0.5) = 1/(1 + e^{0.5}) = 1/2.6487 = 0.378$$. This is below 0.5, so the model predicts class 0: a mistake.
3. Loss: the true label is 1, so the loss is $$-\log p = -\log 0.378 = 0.974$$.
4. Gradient: the error is $$p - y = 0.378 - 1 = -0.622$$. The input with its constant 1 in front is $$(1, 1, 1.5)$$, so the gradient is $$-0.622 \times (1, 1, 1.5) = (-0.622, -0.622, -0.934)$$.
5. One step against the gradient. The step size $$\eta$$ (eta), called the learning rate, is our choice; take $$\eta = 0.5$$. The new weights are $$\theta - \eta \nabla_\theta \ell = (-3 + 0.311,\ 1 + 0.311,\ 1 + 0.467) = (-2.689, 1.311, 1.467)$$.

Now compute the same point again. The score is $$z = -2.689 + 1.311 \times 1 + 1.467 \times 1.5 = 0.823$$ and $$p = \sigma(0.823) = 0.695$$. This is above 0.5, so the point is classified correctly, and its loss dropped from 0.974 to $$-\log 0.695 = 0.364$$. The boundary has moved past the point, toward the class 0 points.

<figure class="nb-fig">
<div class="nb-widget" data-widget="logistic" data-config='{"dim":2,"w":[1,1],"b":-3}'></div>
<figcaption>Figure 2. Try it: the sliders start at θ = (−3, 1, 1) from the step by hand above; the point (1, 1.5) is one of the ringed, misclassified points (as in Figure 1, class 1 is the blue circles). The slider b is θ₀, and the other two are θ₁ and θ₂. Shift b and the boundary slides; turn the weights and it rotates. Multiply all three by the same factor and the line stays put while the dashed p = 0.1 and p = 0.9 lines close in: the model becomes more confident, which lowers the loss on correct points and raises it on wrong ones. Press Fit to run gradient descent on the mean cross-entropy of all the points, 50 steps per click.</figcaption>
</figure>

## Convex, so gradient descent finds the optimum

Does repeating this step lead to the best weights, or can it get stuck somewhere worse? That depends on how the loss curves. The curvature is given by the [[Hessian]] $$H$$, the matrix of second derivatives. Differentiate the gradient $$(\sigma(\theta^\top x) - y)\,x$$ once more. Only $$\sigma$$ depends on $$\theta$$, and its derivative is $$p(1 - p)$$ times $$x$$. So each example contributes the matrix $$x x^\top$$ (the products of all pairs of features) times $$p(1 - p)$$. Here $$x_i$$ and $$p_i$$ belong to example $$i$$, and $$S$$ is the diagonal matrix with the numbers $$p_i(1 - p_i)$$ on its diagonal:

$$
H = \frac{1}{n} \sum_{i=1}^n p_i (1 - p_i)\, x_i x_i^\top = \frac{1}{n} X^\top S X, \qquad S = \operatorname{diag}\big(p_i(1 - p_i)\big).
$$

The curvature along a direction $$v$$ is $$v^\top H v = \frac{1}{n}\sum_i p_i(1 - p_i)(x_i^\top v)^2 \ge 0$$, because every factor in the sum is zero or positive. So the loss never curves down in any direction. It is [[Convexity|convex]] in $$\theta$$, which means that every minimum is the lowest point overall.

Unlike linear regression, there is no formula for the best weights. Setting the gradient $$X^\top(p - y)$$ to zero gives equations in which $$\theta$$ sits inside the sigmoid, and they cannot be solved by matrix algebra. But [[Gradient Descent]], which repeats the small step worked by hand above, approaches the lowest loss if the step size is small enough.

One exception: if a line separates the two classes of the training set perfectly, no best $$\theta$$ exists. Multiply such a $$\theta$$ by 10. The boundary $$\theta^\top x = 0$$ stays in place, but every score becomes 10 times larger, so every prediction, all of them correct, becomes more confident and the loss falls. This never ends: the loss keeps falling toward 0 while the length $$\lVert \theta \rVert$$ of the weight vector grows without bound. [[Regularization]], which adds a penalty on large weights to the loss, makes the minimum finite again.

Two practical points about the solvers, which later notes explain in full:

- **How large a step is safe.** A step that is too long jumps over the valley and can raise the loss. The more the loss curves, the shorter the step must be. The factor $$p(1 - p)$$ is largest at $$p = 0.5$$, where it is $$\tfrac14$$, so the curvature is never larger than that of the matrix $$\frac{1}{4n} X^\top X$$, which does not depend on $$\theta$$. Its largest eigenvalue is its curvature in the steepest direction. Any learning rate below 2 divided by this eigenvalue is safe; [[Gradient Descent]] shows why.
- **Newton's method.** Some classical solvers use the curvature itself to choose the step: they replace the learning rate by the inverse of the Hessian, $$\theta \leftarrow \theta - H^{-1}\nabla$$, where $$\nabla$$ is the gradient. They take long steps where the loss is flat and short ones where it curves strongly. Each such step amounts to a least-squares problem in which example $$i$$ has weight $$p_i(1 - p_i)$$. These weights change after every step, so the method is also called iteratively reweighted least squares.

Figure 3 shows three things on real data: the probabilities the model outputs, whether they match what really happens, and how the weights grow when the classes are separable.

<figure class="nb-fig">
<img src="/assets/img/notebook/logistic-regression-penguins.png" alt="Three panels. a: 333 penguins plotted by body mass (x, kg) and bill depth (y, mm), females orange and males blue, in two clusters (Adelie and Chinstrap upper left, Gentoo lower right); a solid diagonal line with negative slope marks p = 0.5 and two parallel dashed lines mark p = 0.1 and p = 0.9, separating the sexes in both clusters. b: reliability diagram; held-out predicted probability on x against the fraction of penguins that are actually male on y, ten bins with error bars lying close to the diagonal, with 110 and 112 penguins in the two extreme bins and 7 to 23 in the middle ones. c: L2 norm of the weights against gradient-descent step on a log axis from 1 to 100000, for a separable problem; without a penalty (red) the norm keeps rising to about 23, with an L2 penalty (blue) it levels off near 3.2 after about 100 steps." loading="lazy">
<figcaption>Figure 3. Logistic regression on real penguins. (a) Male (class 1) or female, from body mass and bill depth: the boundary is a straight line, and between the dashed lines p is between 0.1 and 0.9, so the model is unsure. (b) Can the probabilities be trusted? Each point groups penguins with a similar predicted p that were not used for training, and shows how many of them are male. Among penguins given p ≈ 0.75, about 76% are male, so the points follow the diagonal. (c) Two species that a line separates perfectly: without a penalty the length of the weight vector (the norm) keeps growing. With a small L2 penalty, which adds a multiple of its square to the loss, it settles at a finite value. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## One neuron, many descendants

- [[Softmax]] extends the sigmoid from 2 classes to any number $$K$$ of classes. With two classes it gives the sigmoid of the difference between the two scores.
- [[Neural Networks]]: a single neuron with a sigmoid is logistic regression. A network for a yes/no question ends in such a neuron, but its inputs are features computed by the earlier layers and learned from data.
- [[Support Vector Machines]] use the same kind of straight boundary but another loss, the hinge loss. It is exactly 0 for every example that lies on the right side and far enough from the boundary.
- [[Language Models]] and [[Attention]] also compute scores first and then turn them into positive numbers that sum to 1.
- Click prediction and medical risk scores still often use logistic regression, because its weights can be read directly: raising a feature by 1 adds its weight to the log-odds.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A one-feature model has $$\theta = (\theta_0, \theta_1) = (-1, 2)$$. For the example $$x = 1$$ with label $$y = 0$$, compute $$p$$, the loss and the gradient.</summary>

The score is $$z = -1 + 2 \cdot 1 = 1$$, so $$p = \sigma(1) = 0.731$$. The true label is 0, and the model gives it the probability $$1 - 0.731 = 0.269$$, so the loss is $$-\log 0.269 = 1.31$$. The input with its constant 1 in front is $$(1, 1)$$, and the gradient is $$(p - y)\,x = 0.731 \times (1, 1) = (0.731, 0.731)$$. A gradient step goes against the gradient, so it lowers both weights, and $$p$$ moves toward 0 as it should.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In a fitted model the weight of one feature is $$0.7$$. What happens to the predicted odds $$p/(1 - p)$$ when that feature increases by 1 and the others stay fixed?</summary>

The score $$z = \theta^\top x$$ is the log of the odds, and it rises by 0.7. Adding 0.7 to a log multiplies the number itself by $$e^{0.7} \approx 2.0$$, so the odds double. How much the probability changes depends on where you start, because the sigmoid is flat at both ends. From a score of 0 it rises from 0.50 to $$\sigma(0.7) = 0.67$$; from a score of 4 only from 0.98 to 0.99.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On a training set where the two classes are perfectly separable, plain gradient descent on the log-loss never seems to converge. Why?</summary>

No best $$\theta$$ exists. Once a line separates the classes, multiplying $$\theta$$ by a number above 1 keeps the boundary where it is but moves every score further from 0. All predictions are correct and become more confident, so the loss keeps falling toward 0 while the length of $$\theta$$ grows forever. An L2 penalty, which charges for large weights, stops this at a finite $$\theta$$ (Figure 3c).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Can gradient descent on the logistic loss get stuck in a bad local minimum?</summary>

No. The curvature along any direction $$v$$ is $$\frac{1}{n}\sum_i p_i(1 - p_i)(x_i^\top v)^2$$, a sum of terms that are zero or positive. A loss that never curves down is convex, and every minimum of a convex function is the lowest point overall (see [Convex, so gradient descent finds the optimum](#convex-so-gradient-descent-finds-the-optimum)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A logistic model flags fraudulent transactions; missing a fraud costs far more than checking an honest one. Should it flag when $$p \ge 0.5$$?</summary>

Not necessarily. The 0.5 threshold minimizes the number of errors, which is the right goal only when both mistakes cost the same. Write $$c_{\text{FN}}$$ for the cost of a missed fraud and $$c_{\text{FP}}$$ for the cost of checking an honest transaction. Here $$p$$ is the predicted probability of fraud, and FN and FP stand for false negative (a fraud called honest) and false positive (an honest one called fraud). Letting a transaction pass costs $$p\, c_{\text{FN}}$$ on average, and flagging it costs $$(1 - p)\, c_{\text{FP}}$$. Flagging is cheaper when $$(1 - p)\, c_{\text{FP}} < p\, c_{\text{FN}}$$, which gives $$p > c_{\text{FP}}/(c_{\text{FP}} + c_{\text{FN}})$$. If a missed fraud costs 19 times as much as a needless check, the threshold is $$1/(1 + 19) = 1/20 = 0.05$$ (see [[Data Quality#Threshold moving|threshold moving]]). This needs calibrated probabilities: among transactions given $$p = 0.05$$, about 5% must really be fraud. Without them, try several thresholds on validation data and keep the one with the lowest total cost.

</details>

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): "Classification and logistic regression" (sigmoid, likelihood, gradient ascent, Newton's method).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 4 "Classification", section 4.3 "Logistic Regression".
- [Probabilistic Machine Learning](https://probml.github.io/pml-book/) (Murphy, book 1): the logistic regression chapter (binary case, MLE, regularization).
- [CS229 supervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning): sigmoid and logistic regression in a few lines.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Figure 3: all the numbers.** Logistic regression on 333 Palmer penguins, fitted by gradient descent on the mean log-loss. The features are standardized: subtract the mean, divide by the standard deviation.

(a) Predicting sex (male = 1) from body mass and bill depth across all three species: the boundary p = 0.5 is a straight line, and the band between p = 0.1 and p = 0.9 is where the model is unsure; 89% of the penguins are on the correct side.

(b) Calibration, that is, whether events given probability p really happen with frequency p. The probabilities come from 10-fold cross-validation: the data are split into 10 parts, and each part is predicted by a model trained on the other nine. The error bars show ±1 standard error, the typical random error of a percentage computed from that many penguins. The results: among penguins given p ≈ 0.75, about 76% are male; the bins follow the diagonal, the small middle bins (7 to 23 penguins) scattering about as much as their size allows, and the average gap is 0.03; the model's probabilities can be read as frequencies, which is what the log-loss rewards.

(c) Adelie vs Gentoo from bill length and depth, a perfectly separable pair (n = 274). Without a penalty, gradient descent never stops: after 100,000 steps the weight norm is 23.5 and still climbing while the loss is down to 0.0004. An L2 penalty λ = 0.01 gives a finite optimum with norm 3.2.

</div>
