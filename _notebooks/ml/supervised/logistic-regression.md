---
title: Logistic Regression
status: leaf
updated: 2026-12-05
order: 2
tags: [supervised, classification]
aliases: [Sigmoid]
---
> **Why it matters.** Most yes/no questions in ML (spam or not, click or not, the next token is "the" or not) need a *probability*, not just a label. Logistic regression is the simplest model that outputs one: a linear score squashed by the sigmoid, trained with cross-entropy. It is also exactly one neuron of a neural network.

**Builds on:** [[Dot Product and Norms]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]] · [[Loss Functions]] · [[Linear Regression]]<br>**Leads to:** [[Softmax]] · [[Neural Networks]] · [[Support Vector Machines]] · [[Gradient Descent]]
{: .nb-path}

## Intuition

Compute a score as in [[Linear Regression]]: large positive means "surely class 1", large negative "surely class 0". A score can be any real number, but a probability must lie in $$[0, 1]$$, so pass it through an S-shaped squashing function, the **sigmoid**. The set of inputs where the score is exactly 0 (probability 0.5) is a straight line (a hyperplane): the **decision boundary**.

## The idea

**Model.** For input $$x$$ (with $$x_0 = 1$$ for the bias) and label $$y \in \{0, 1\}$$,

$$
z = \theta^\top x, \qquad p = P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}.
$$

Useful facts about the sigmoid: $$\sigma(0) = 0.5$$, $$\sigma(-z) = 1 - \sigma(z)$$, and $$\sigma'(z) = \sigma(z)(1 - \sigma(z))$$. Its inverse is the log-odds, $$z = \log\frac{p}{1 - p}$$, so the model says "the log-odds are linear in $$x$$".

**Decision rule.** Predict 1 when $$p \ge 0.5$$, which is the same as $$\theta^\top x \ge 0$$. The boundary $$\theta^\top x = 0$$ is linear in $$x$$.

**Loss.** Treat $$y$$ as a Bernoulli variable with parameter $$p$$; the negative log-likelihood ([[Maximum Likelihood Estimation]]) is the binary [[Cross-Entropy and KL Divergence|cross-entropy]]:

$$
\ell(\theta) = -\big[y \log p + (1 - y)\log(1 - p)\big].
$$

**Gradient.** Thanks to $$\sigma' = \sigma(1-\sigma)$$, everything cancels to

$$
\nabla_\theta \ell = (p - y)\, x,
$$

"error times input", the same form as linear regression's gradient. There is no closed-form solution, but the loss is convex in $$\theta$$, so [[Gradient Descent]] finds the global minimum.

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
<text class="ts" x="47.7" y="54">predict 0</text>
<text class="ts" x="166.5" y="54">predict 1</text>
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
<text class="ts" x="374" y="157" text-anchor="end">(1, 1.5)</text>
<text class="ts" x="462" y="205.4">p = 0.5</text>
<text class="ts" x="545.6" y="205.4">p = 0.9</text>
<text class="ts" x="377.7" y="205.4">0.1</text>
<rect class="f2" x="345" y="234" width="8" height="8"/>
<text class="ts" x="357" y="242">class 0</text>
<circle class="f1" cx="530" cy="238" r="4.5"/>
<text class="ts" x="538" y="242">class 1</text>
<text class="tb tc" x="450" y="20">Boundary θᵀx = 0 in input space</text>
<text class="t tc" x="450" y="242">x₁</text>
</svg>
<figcaption>Figure 1. Left: the sigmoid squashes the score z = θᵀx into a probability; predicting 1 when σ(z) ≥ 0.5 is the same as z ≥ 0 (shaded). Right: with θ = (−3, 1, 1) the boundary z = 0 is the line x₁ + x₂ = 3 (orange); dashed lines are where p = 0.1 and p = 0.9. The ringed point (1, 1.5) is the worked example.</figcaption>
</figure>

## Worked example

Let $$\theta = (\theta_0, \theta_1, \theta_2) = (-3, 1, 1)$$, so the boundary is $$x_1 + x_2 = 3$$ (Figure 1, right). Take the example $$x = (1, 1.5)$$ with true label $$y = 1$$.

1. Score: $$z = -3 + 1 \cdot 1 + 1 \cdot 1.5 = -0.5$$.
2. Probability: $$p = \sigma(-0.5) = 1/(1 + e^{0.5}) = 1/2.6487 = 0.378$$. The model predicts class 0: a mistake.
3. Loss: $$-\log 0.378 = 0.974$$.
4. Gradient (with $$x_0 = 1$$): $$(p - y)\,x = -0.622 \times (1, 1, 1.5) = (-0.622, -0.622, -0.934)$$.
5. One gradient step with learning rate $$\eta = 0.5$$: $$\theta \leftarrow \theta - \eta \nabla = (-2.689, 1.311, 1.467)$$.

Now $$z = -2.689 + 1.311 + 1.5 \times 1.467 = 0.823$$ and $$p = \sigma(0.823) = 0.695$$: the point is classified correctly and the loss dropped to $$0.364$$. The boundary moved toward the class-0 points, just enough to include this one.

<figure class="nb-fig">
<div class="nb-widget" data-widget="logistic" data-config='{"dim":2,"w":[1,1],"b":-3}'></div>
<figcaption>Figure 2. Try it: the sliders start at θ = (−3, 1, 1) from the worked example; the point (1, 1.5) is one of the ringed, misclassified points. Shift b and the boundary slides; turn the weights and it rotates. Multiply all three by the same factor and the line stays put while the dashed p = 0.1 and p = 0.9 lines close in: the model becomes more confident, which lowers the loss on correct points and raises it on wrong ones. Press Fit to run gradient descent on the mean log-loss, 50 steps per click.</figcaption>
</figure>

## Where it shows up

- [[Softmax]] generalizes the sigmoid to $$K$$ classes; with two classes, softmax is the sigmoid of the difference of the two scores.
- [[Neural Networks]]: a single neuron with a sigmoid is logistic regression; a network is logistic regression on learned features.
- [[Support Vector Machines]] use the same linear boundary but a hinge loss that cares only about the margin.
- [[Language Models]] and [[Attention]] rely on the same "score, then normalize to probabilities" pattern.
- Binary classifiers everywhere (click prediction, medical risk scores) are still often logistic regression, because the weights are easy to interpret as log-odds.

## Pitfalls

- If the classes are perfectly separable, the weights grow without bound (the loss keeps falling as $$\lVert \theta \rVert \to \infty$$); add [[Regularization]].
- Computing $$\log \sigma(z)$$ naively underflows for very negative $$z$$; libraries use a fused "BCE with logits" that works directly on $$z$$.
- The 0.5 threshold is a choice: with imbalanced classes or unequal costs, pick the threshold on validation data.

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/): "Classification and logistic regression" (sigmoid, likelihood, gradient ascent, Newton's method).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 4 "Classification", section 4.3 "Logistic Regression".
- [Probabilistic Machine Learning](https://probml.github.io/pml-book/) (Murphy, book 1): the logistic regression chapter (binary case, MLE, regularization).
- [CS229 supervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning): sigmoid and logistic regression in a few lines.
