---
title: Logistic Regression
updated: 2027-01-01
order: 2
tags: [supervised, classification]
aliases: [Sigmoid]
---

> **Why it matters.** Most yes/no questions in ML (spam or not, click or not, the next token is "the" or not) need a *probability*, not just a label. Logistic regression is the simplest model that outputs one: a linear score squashed by the sigmoid, trained with cross-entropy. It is also exactly one neuron of a neural network.

**Builds on:** [[Dot Product and Norms]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]] · [[Loss Functions]] · [[Linear Regression]]<br>**Leads to:** [[Softmax]] · [[Neural Networks]] · [[Support Vector Machines]] · [[Gradient Descent]]
{: .nb-path}

## From a score to a probability

Compute a score as in [[Linear Regression]]: large positive means "surely class 1", large negative "surely class 0". A score can be any real number, but a probability must lie in $$[0, 1]$$, so pass it through an S-shaped squashing function, the **sigmoid**. The set of inputs where the score is exactly 0 (probability 0.5) is a straight line (a hyperplane): the **decision boundary**.

**Model.** For input $$x$$ (with $$x_0 = 1$$ for the bias) and label $$y \in \{0, 1\}$$,

$$
z = \theta^\top x, \qquad p = P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}.
$$

Useful facts about the sigmoid: $$\sigma(0) = 0.5$$, $$\sigma(-z) = 1 - \sigma(z)$$, and $$\sigma'(z) = \sigma(z)(1 - \sigma(z))$$. Its inverse is the log-odds, $$z = \log\frac{p}{1 - p}$$, so the model says "the log-odds are linear in $$x$$".

**Decision rule.** Predict 1 when $$p \ge 0.5$$, which is the same as $$\theta^\top x \ge 0$$. The boundary $$\theta^\top x = 0$$ is linear in $$x$$. The 0.5 threshold is a choice, though: with imbalanced classes or unequal costs of the two errors, pick the threshold on validation data.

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
<figcaption>Figure 1. Left: the sigmoid squashes the score z = θᵀx into a probability; predicting 1 when σ(z) ≥ 0.5 is the same as z ≥ 0 (shaded). Right: with θ = (−3, 1, 1) the boundary z = 0 is the line x₁ + x₂ = 3 (orange); dashed lines are where p = 0.1 and p = 0.9. The ringed point (1, 1.5) is worked by hand below.</figcaption>
</figure>

## Where the sigmoid comes from

Why this particular S-shaped function? It appears by itself when you compute the probability of a class with [[Bayes' Theorem]].

Take 1,000 messages, 400 of them spam. A certain word appears in 20% of the spam messages and in 2% of the others. So 80 spam messages and 12 normal ones contain it, and a message with this word is spam with probability $$80 / (80 + 12) = 0.87$$. The odds are 80 to 12, and their log is $$\log(80/12) = 1.90$$. Put this number into the sigmoid: $$\sigma(1.90) = 0.87$$, the same probability.

This works for any two-class problem. Replace the counts by the two products "how common the class is" times "how likely $$x$$ is in that class":

$$
P(y = 1 \mid x) = \frac{p(x \mid 1)\,\pi_1}{p(x \mid 1)\,\pi_1 + p(x \mid 0)\,\pi_0} = \frac{1}{1 + e^{-a(x)}}, \qquad a(x) = \log\frac{p(x \mid 1)\,\pi_1}{p(x \mid 0)\,\pi_0},
$$

where $$\pi_k$$ are the class priors (divide top and bottom by the numerator to see it). So the true posterior is *always* the sigmoid of the log-odds $$a(x)$$.

Logistic regression makes one assumption: that $$a(x)$$ is linear in $$x$$. Here is a case where that holds exactly. Let $$x$$ be one number, distributed as $$\mathcal{N}(2, 1)$$ in class 1 and $$\mathcal{N}(0, 1)$$ in class 0, with equal priors. Then

$$
a(x) = -\tfrac12 (x - 2)^2 + \tfrac12 x^2 = 2x - 2 .
$$

The $$x^2$$ terms cancel and a straight line is left. The same happens in any dimension when both classes are Gaussian with a shared covariance.

## Cross-entropy from the Bernoulli likelihood

Treat $$y$$ as a Bernoulli variable with parameter $$p$$: $$P(y \mid x) = p^{y}(1 - p)^{1 - y}$$, which is $$p$$ when $$y = 1$$ and $$1 - p$$ when $$y = 0$$. Its negative log-likelihood ([[Maximum Likelihood Estimation]]) is the binary [[Cross-Entropy and KL Divergence|cross-entropy]]:

$$
\ell(\theta) = -\big[y \log p + (1 - y)\log(1 - p)\big].
$$

It is near 0 when the model gives the true label a probability near 1, and grows without limit as that probability goes to 0 ([[Loss Functions]] compares it with squared error).

## The gradient, step by step

Take one example and follow the [[Chain Rule]] through $$\theta \to z \to p \to \ell$$:

$$
\frac{\partial \ell}{\partial \theta} = \frac{\partial \ell}{\partial p} \cdot \frac{dp}{dz} \cdot \frac{\partial z}{\partial \theta}.
$$

**Loss with respect to the probability.** Differentiate the two log terms and put them over a common denominator:

$$
\frac{\partial \ell}{\partial p} = -\frac{y}{p} + \frac{1 - y}{1 - p} = \frac{-y(1 - p) + (1 - y)p}{p(1 - p)} = \frac{p - y}{p(1 - p)}.
$$

**Probability with respect to the score.** Write $$\sigma(z) = (1 + e^{-z})^{-1}$$ and differentiate:

$$
\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2} = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z)\,\big(1 - \sigma(z)\big) = p(1 - p).
$$

**Score with respect to the weights.** $$z = \theta^\top x$$, so $$\partial z / \partial \theta = x$$.

Multiply the three factors. The $$p(1 - p)$$ cancels:

$$
\nabla_\theta \ell = \frac{p - y}{p(1 - p)} \cdot p(1 - p) \cdot x = (p - y)\, x.
$$

This is "error times input", the same form as linear regression's gradient. Over $$n$$ examples the mean loss has gradient $$\frac{1}{n} X^\top (p - y)$$, with $$p$$ and $$y$$ now vectors.

**A quicker check.** Substitute $$p = \sigma(z)$$ into the loss. It simplifies to $$\ell = \log(1 + e^{z}) - yz$$, and its derivative in $$z$$ is $$\sigma(z) - y$$ directly.

This form is also the one to use in code, because it never takes the log of a $$p$$ or $$1 - p$$ that has been rounded to 0. Libraries offer it as a fused function, often called "BCE with logits". They compute it as $$\max(z, 0) - yz + \log(1 + e^{-\lvert z \rvert})$$, so that $$e^{z}$$ cannot overflow either; see [[Numerical Stability]].

**Why the cancellation matters.** The sigmoid is flat at both ends: $$p(1 - p)$$ is tiny when $$p$$ is near 0 or 1. Had we used squared error $$(p - y)^2$$ on the probability, the gradient in $$z$$ would be $$2(p - y)\,p(1 - p)$$ and keep that small factor. For a confidently wrong prediction, $$p = 0.01$$ with $$y = 1$$, that gives $$-0.0196$$, while cross-entropy gives $$p - y = -0.99$$, fifty times larger. The log in the cross-entropy exactly undoes the flatness of the sigmoid, so the model learns fastest from the mistakes it is most sure of ([[Loss Functions]]).

## One gradient step by hand

Let $$\theta = (\theta_0, \theta_1, \theta_2) = (-3, 1, 1)$$, so the boundary is $$x_1 + x_2 = 3$$ (Figure 1, right). Take the example $$x = (1, 1.5)$$ with true label $$y = 1$$.

1. Score: $$z = -3 + 1 \cdot 1 + 1 \cdot 1.5 = -0.5$$.
2. Probability: $$p = \sigma(-0.5) = 1/(1 + e^{0.5}) = 1/2.6487 = 0.378$$. The model predicts class 0: a mistake.
3. Loss: $$-\log 0.378 = 0.974$$.
4. Gradient (with $$x_0 = 1$$): $$(p - y)\,x = -0.622 \times (1, 1, 1.5) = (-0.622, -0.622, -0.934)$$.
5. One gradient step with learning rate $$\eta = 0.5$$: $$\theta \leftarrow \theta - \eta \nabla = (-2.689, 1.311, 1.467)$$.

Now $$z = -2.689 + 1.311 + 1.5 \times 1.467 = 0.823$$ and $$p = \sigma(0.823) = 0.695$$: the point is classified correctly and the loss dropped to $$0.364$$. The boundary moved toward the class-0 points, and this one is now on the class-1 side.

<figure class="nb-fig">
<div class="nb-widget" data-widget="logistic" data-config='{"dim":2,"w":[1,1],"b":-3}'></div>
<figcaption>Figure 2. Try it: the sliders start at θ = (−3, 1, 1) from the step by hand above; the point (1, 1.5) is one of the ringed, misclassified points (as in Figure 1, class 1 is the blue circles). Shift b and the boundary slides; turn the weights and it rotates. Multiply all three by the same factor and the line stays put while the dashed p = 0.1 and p = 0.9 lines close in: the model becomes more confident, which lowers the loss on correct points and raises it on wrong ones. Press Fit to run gradient descent on the mean log-loss, 50 steps per click.</figcaption>
</figure>

## Convex, so gradient descent finds the optimum

Differentiate the gradient $$(\sigma(\theta^\top x) - y)\,x$$ once more: only $$\sigma$$ depends on $$\theta$$, so each example contributes $$p(1 - p)\, x x^\top$$ to the [[Hessian]]:

$$
H = \frac{1}{n} \sum_{i=1}^n p_i (1 - p_i)\, x_i x_i^\top = \frac{1}{n} X^\top S X, \qquad S = \operatorname{diag}\big(p_i(1 - p_i)\big).
$$

For any direction $$v$$, $$v^\top H v = \frac{1}{n}\sum_i p_i(1 - p_i)(x_i^\top v)^2 \ge 0$$, because every factor in the sum is zero or positive. So the loss never curves down in any direction: it is [[Convexity|convex]] in $$\theta$$, and there are no bad local minima.

There is no closed-form solution, because setting $$X^\top(p - y) = 0$$ gives equations that are nonlinear in $$\theta$$. But [[Gradient Descent]], which repeats the small step worked by hand above, reaches the global minimum.

One exception: if the classes are perfectly separable, there is no finite minimum. Scaling $$\theta$$ up keeps the boundary in place but makes every prediction more confident, so the loss keeps falling as $$\lVert \theta \rVert \to \infty$$ and the weights grow without bound. [[Regularization]] restores a finite optimum.

Two practical points about the solvers, which later notes explain in full:

- **How large a step is safe.** Since $$p(1 - p) \le \tfrac14$$, the curvature is never larger than that of the fixed quadratic with Hessian $$\frac{1}{4n} X^\top X$$. A learning rate below $$2$$ divided by that matrix's largest eigenvalue is therefore safe (see [[Gradient Descent]]).
- **Newton's method.** Classical solvers use the curvature to choose the step, $$\theta \leftarrow \theta - H^{-1}\nabla$$. Each Newton step solves a weighted least-squares problem with weights $$S$$, which is why it is also called iteratively reweighted least squares.

Figure 3 runs all of this on real data: the probabilities the model outputs, whether they can be trusted as probabilities, and what happens when the classes are separable.

<figure class="nb-fig">
<img src="/assets/img/notebook/logistic-regression-penguins.png" alt="Three panels. a: 333 penguins plotted by body mass (x, kg) and bill depth (y, mm), females orange and males blue, in two clusters (Adelie and Chinstrap upper left, Gentoo lower right); a solid diagonal line with negative slope marks p = 0.5 and two parallel dashed lines mark p = 0.1 and p = 0.9, separating the sexes in both clusters. b: reliability diagram; held-out predicted probability on x against the fraction of penguins that are actually male on y, ten bins with error bars lying close to the diagonal, with 110 and 112 penguins in the two extreme bins and 7 to 23 in the middle ones. c: L2 norm of the weights against gradient-descent step on a log axis from 1 to 100000, for a separable problem; without a penalty (red) the norm keeps rising to about 23, with an L2 penalty (blue) it levels off near 3.2 after about 100 steps." loading="lazy">
<figcaption>Figure 3. Logistic regression on real penguins. (a) Male or female, from body mass and bill depth: the boundary is a straight line, and the model is unsure in the band around it. (b) Can the probabilities be trusted? Among penguins given p ≈ 0.75, about 76% are male, so the points follow the diagonal. (c) Two species that a line separates perfectly: without a penalty the weights grow forever, while a small L2 penalty gives a finite answer. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## One neuron, many descendants

- [[Softmax]] generalizes the sigmoid to $$K$$ classes; with two classes, softmax is the sigmoid of the difference of the two scores.
- [[Neural Networks]]: a single neuron with a sigmoid is logistic regression; a network is logistic regression on learned features.
- [[Support Vector Machines]] use the same linear boundary but a hinge loss that cares only about the margin.
- [[Language Models]] and [[Attention]] rely on the same "score, then normalize to probabilities" pattern.
- Binary classifiers everywhere (click prediction, medical risk scores) are still often logistic regression, because the weights are easy to interpret as log-odds.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A one-feature model has $$\theta = (\theta_0, \theta_1) = (-1, 2)$$. For the example $$x = 1$$ with label $$y = 0$$, compute $$p$$, the loss and the gradient.</summary>

$$z = -1 + 2 = 1$$, so $$p = \sigma(1) = 0.731$$. The loss is $$-\log(1 - 0.731) = -\log 0.269 = 1.31$$. With $$x_0 = 1$$ the gradient is $$(p - y)\,x = 0.731 \times (1, 1) = (0.731, 0.731)$$, so a gradient step lowers both weights.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In a fitted model the weight of one feature is $$0.7$$. What happens to the predicted odds $$p/(1 - p)$$ when that feature increases by 1 and the others stay fixed?</summary>

The log-odds $$z = \theta^\top x$$ rise by 0.7, so the odds are multiplied by $$e^{0.7} \approx 2.0$$. The probability itself changes by an amount that depends on where you start, because the sigmoid is flat at both ends.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On a training set where the two classes are perfectly separable, plain gradient descent on the log-loss never seems to converge. Why?</summary>

There is no finite minimum. Scaling $$\theta$$ up keeps the boundary where it is but makes every prediction more confident, so the loss keeps falling toward 0 as $$\lVert \theta \rVert \to \infty$$. An L2 penalty restores a finite optimum (Figure 3c).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Can gradient descent on the logistic loss get stuck in a bad local minimum?</summary>

No. The Hessian is $$\frac1n X^\top S X$$ with non-negative weights $$p_i(1 - p_i)$$, so $$v^\top H v \ge 0$$ in every direction and the loss is convex: every minimum is global (see [Convex, so gradient descent finds the optimum](#convex-so-gradient-descent-finds-the-optimum)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A logistic model flags fraudulent transactions; missing a fraud costs far more than checking an honest one. Should it flag when $$p \ge 0.5$$?</summary>

Not necessarily. The 0.5 threshold minimizes the number of errors, which is the right goal only when both mistakes cost the same. Write $$c_{\text{FN}}$$ for the cost of a missed fraud and $$c_{\text{FP}}$$ for the cost of checking an honest transaction. Letting a transaction pass costs $$p\, c_{\text{FN}}$$ on average and flagging it costs $$(1 - p)\, c_{\text{FP}}$$, so flag when $$p > c_{\text{FP}}/(c_{\text{FP}} + c_{\text{FN}})$$. If a missed fraud costs 19 times as much as a needless check, the threshold is $$1/20 = 0.05$$ (see [[Data Quality#Threshold moving|threshold moving]]). This needs calibrated probabilities; without them, choose the threshold on validation data according to the costs.

</details>

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): "Classification and logistic regression" (sigmoid, likelihood, gradient ascent, Newton's method).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 4 "Classification", section 4.3 "Logistic Regression".
- [Probabilistic Machine Learning](https://probml.github.io/pml-book/) (Murphy, book 1): the logistic regression chapter (binary case, MLE, regularization).
- [CS229 supervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning): sigmoid and logistic regression in a few lines.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Figure 3: all the numbers.** Logistic regression on 333 Palmer penguins, fitted by gradient descent on the mean log-loss with standardized features.

(a) Predicting sex (male = 1) from body mass and bill depth across all three species: the boundary p = 0.5 is a straight line, and the band between p = 0.1 and p = 0.9 is where the model is unsure; 89% of the penguins are on the correct side.

(b) Calibration of held-out probabilities from 10-fold cross-validation (error bars: ±1 standard error): among penguins given p ≈ 0.75, about 76% are male; the bins follow the diagonal, the small middle bins (7 to 23 penguins) scattering about as much as their size allows, and the average gap is 0.03; the model's probabilities can be read as frequencies, which is what the log-loss rewards.

(c) Adelie vs Gentoo from bill length and depth, a perfectly separable pair (n = 274). Without a penalty, gradient descent never stops: after 100,000 steps the weight norm is 23.5 and still climbing while the loss is down to 0.0004. An L2 penalty λ = 0.01 gives a finite optimum with norm 3.2.

</div>
