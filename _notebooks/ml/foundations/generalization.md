---
title: Overfitting and Generalization
status: leaf
updated: 2026-12-05
order: 3
tags: [foundations]
aliases: [Overfitting, Bias-Variance Tradeoff]
---
> **Why it matters.** Training error is easy to drive to zero; error on new data is what we care about, and the two can move in opposite directions. Understanding why (bias, variance, capacity) tells you when to make a model bigger, when to regularize, and why you must keep a validation set.

**Builds on:** [[What Is Machine Learning]] · [[Loss Functions]] · [[Expectation and Variance]]<br>**Leads to:** [[Regularization]] · [[Train, Validation and Test Sets]] · [[Decision Trees and Ensembles]] · [[Neural Networks]]
{: .nb-path}

## Intuition

A student who memorises past exam answers word for word scores 100% on those papers and fails a fresh exam: that is **overfitting**. A student who learned only "the answer is usually C" does badly on both: **underfitting**. Generalization is the middle ground: learn the pattern, not the noise.

Two forces decide where a model lands:

- **Bias**: the error from the model being too simple to express the truth (a line cannot draw a wave).
- **Variance**: the error from the model being so flexible that it changes a lot when the training set changes (it fits each dataset's noise).

## The idea

**Generalization gap.** With true risk $$R(\theta)$$ (expected loss on new data) and training error $$\hat{R}(\theta)$$,

$$
\text{gap} = R(\hat\theta) - \hat{R}(\hat\theta).
$$

Since $$\hat\theta$$ was chosen to make $$\hat{R}$$ small, $$\hat{R}(\hat\theta)$$ is an optimistic estimate; the gap grows with model **capacity** and shrinks with more data.

**Bias-variance decomposition** (squared loss). Let $$y = f(x) + \varepsilon$$ with noise variance $$\sigma^2$$, and let $$\hat f_{\mathcal{D}}$$ be the model trained on a random dataset $$\mathcal{D}$$. At a fixed input $$x$$, averaging over datasets and noise,

$$
\mathbb{E}\big[(y - \hat f_{\mathcal{D}}(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat f_{\mathcal{D}}(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\big[\hat f_{\mathcal{D}}(x)\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}.
$$

Bigger models lower bias and raise variance; the noise term is a floor no model can beat.

<figure class="nb-fig">
<svg viewBox="0 0 600 220" width="600" role="img" aria-label="Polynomial fits of degree 1, 3 and 9 to the same ten noisy points">
<rect class="fm" x="2" y="16" width="194" height="160" rx="4"/>
<path class="cm dash" d="M8,96 L12.6,89.4 L17.1,82.9 L21.7,76.8 L26.2,71.1 L30.8,66.1 L35.3,61.8 L39.9,58.3 L44.4,55.8 L49,54.2 L53.5,53.7 L58.1,54.2 L62.6,55.8 L67.2,58.3 L71.7,61.8 L76.2,66.1 L80.8,71.1 L85.4,76.8 L89.9,82.9 L94.5,89.4 L99,96 L103.5,102.6 L108.1,109.1 L112.7,115.2 L117.2,120.9 L121.8,125.9 L126.3,130.2 L130.9,133.7 L135.4,136.2 L140,137.8 L144.5,138.3 L149.1,137.8 L153.6,136.2 L158.2,133.7 L162.7,130.2 L167.2,125.9 L171.8,120.9 L176.3,115.2 L180.9,109.1 L185.5,102.6 L190,96"/>
<path class="c1 thick" d="M8,73.1 L190,115.9"/>
<circle class="f2" cx="8" cy="103.2" r="3.5"/>
<circle class="f2" cx="28.2" cy="64.6" r="3.5"/>
<circle class="f2" cx="48.4" cy="58.4" r="3.5"/>
<circle class="f2" cx="68.7" cy="70.9" r="3.5"/>
<circle class="f2" cx="88.9" cy="74" r="3.5"/>
<circle class="f2" cx="109.1" cy="114.1" r="3.5"/>
<circle class="f2" cx="129.3" cy="132.1" r="3.5"/>
<circle class="f2" cx="149.6" cy="130" r="3.5"/>
<circle class="f2" cx="169.8" cy="96.4" r="3.5"/>
<circle class="f2" cx="190" cy="101.1" r="3.5"/>
<text class="t tc" x="99" y="194">degree 1: underfit</text>
<text class="ts tc" x="99" y="210">train MSE 0.251 · test MSE 0.33</text>
<rect class="fm" x="200" y="16" width="194" height="160" rx="4"/>
<path class="cm dash" d="M206,96 L210.6,89.4 L215.1,82.9 L219.7,76.8 L224.2,71.1 L228.8,66.1 L233.3,61.8 L237.8,58.3 L242.4,55.8 L246.9,54.2 L251.5,53.7 L256.1,54.2 L260.6,55.8 L265.1,58.3 L269.7,61.8 L274.2,66.1 L278.8,71.1 L283.4,76.8 L287.9,82.9 L292.4,89.4 L297,96 L301.6,102.6 L306.1,109.1 L310.6,115.2 L315.2,120.9 L319.8,125.9 L324.3,130.2 L328.9,133.7 L333.4,136.2 L338,137.8 L342.5,138.3 L347.1,137.8 L351.6,136.2 L356.1,133.7 L360.7,130.2 L365.2,125.9 L369.8,120.9 L374.4,115.2 L378.9,109.1 L383.5,102.6 L388,96"/>
<path class="c1 thick" d="M206,99.5 L210.6,90.3 L215.1,82.6 L219.7,76.1 L224.2,70.9 L228.8,66.8 L233.3,63.8 L237.8,61.8 L242.4,60.7 L246.9,60.5 L251.5,61.1 L256.1,62.4 L260.6,64.4 L265.1,66.9 L269.7,69.9 L274.2,73.4 L278.8,77.2 L283.4,81.3 L287.9,85.6 L292.4,90 L297,94.6 L301.6,99.1 L306.1,103.6 L310.6,107.9 L315.2,112 L319.8,115.8 L324.3,119.2 L328.9,122.2 L333.4,124.7 L338,126.6 L342.5,127.9 L347.1,128.5 L351.6,128.3 L356.1,127.2 L360.7,125.1 L365.2,122.1 L369.8,118 L374.4,112.7 L378.9,106.2 L383.5,98.4 L388,89.3"/>
<circle class="f2" cx="206" cy="103.2" r="3.5"/>
<circle class="f2" cx="226.2" cy="64.6" r="3.5"/>
<circle class="f2" cx="246.4" cy="58.4" r="3.5"/>
<circle class="f2" cx="266.7" cy="70.9" r="3.5"/>
<circle class="f2" cx="286.9" cy="74" r="3.5"/>
<circle class="f2" cx="307.1" cy="114.1" r="3.5"/>
<circle class="f2" cx="327.3" cy="132.1" r="3.5"/>
<circle class="f2" cx="347.6" cy="130" r="3.5"/>
<circle class="f2" cx="367.8" cy="96.4" r="3.5"/>
<circle class="f2" cx="388" cy="101.1" r="3.5"/>
<text class="t tc" x="297" y="194">degree 3: good fit</text>
<text class="ts tc" x="297" y="210">train MSE 0.059 · test MSE 0.09</text>
<rect class="fm" x="398" y="16" width="194" height="160" rx="4"/>
<path class="cm dash" d="M404,96 L408.6,89.4 L413.1,82.9 L417.6,76.8 L422.2,71.1 L426.8,66.1 L431.3,61.8 L435.9,58.3 L440.4,55.8 L444.9,54.2 L449.5,53.7 L454.1,54.2 L458.6,55.8 L463.1,58.3 L467.7,61.8 L472.2,66.1 L476.8,71.1 L481.4,76.8 L485.9,82.9 L490.4,89.4 L495,96 L499.6,102.6 L504.1,109.1 L508.6,115.2 L513.2,120.9 L517.8,125.9 L522.3,130.2 L526.9,133.7 L531.4,136.2 L536,137.8 L540.5,138.3 L545,137.8 L549.6,136.2 L554.1,133.7 L558.7,130.2 L563.2,125.9 L567.8,120.9 L572.4,115.2 L576.9,109.1 L581.5,102.6 L586,96"/>
<path class="c1 thick" d="M404,103.2 L404.1,104.5 L404.2,108.5 L404.5,114.6 L404.9,122.4 L405.4,131.1 L406,139.7 L406.8,147.5 L407.6,153.5 L408.6,157.3 L409.6,158.1 L410.8,155.8 L412,150.4 L413.4,142.1 L414.9,131.4 L416.5,118.9 L418.1,105.5 L419.9,91.8 L421.8,78.9 L423.7,67.3 L425.8,57.7 L427.9,50.5 L430.1,45.9 L432.4,43.9 L434.7,44.1 L437.2,46.4 L439.7,50 L442.3,54.5 L444.9,59.3 L447.7,63.7 L450.4,67.5 L453.3,70.2 L456.1,71.8 L459.1,72.3 L462,71.9 L465.1,70.8 L468.1,69.5 L471.2,68.3 L474.3,67.8 L477.4,68.2 L480.6,69.8 L483.8,72.7 L487,77 L490.2,82.4 L493.4,88.8 L496.6,95.8 L499.8,102.9 L503,109.9 L506.2,116.2 L509.4,121.6 L512.6,126 L515.7,129.1 L518.8,131.1 L521.9,132 L524.9,132.2 L528,131.7 L530.9,131.1 L533.9,130.4 L536.7,129.9 L539.6,129.7 L542.3,129.7 L545.1,130 L547.7,130.1 L550.3,129.9 L552.8,129 L555.3,127 L557.6,123.6 L559.9,118.7 L562.1,112 L564.2,103.6 L566.3,93.8 L568.2,83 L570.1,71.6 L571.9,60.3 L573.5,49.8 L575.1,40.8 L576.6,33.8 L578,29.3 L579.2,27.7 L580.4,29.1 L581.4,33.3 L582.4,40.1 L583.2,48.8 L584,58.8 L584.6,69.3 L585.1,79.4 L585.5,88.3 L585.8,95.2 L585.9,99.6 L586,101.1"/>
<circle class="f2" cx="404" cy="103.2" r="3.5"/>
<circle class="f2" cx="424.2" cy="64.6" r="3.5"/>
<circle class="f2" cx="444.4" cy="58.4" r="3.5"/>
<circle class="f2" cx="464.7" cy="70.9" r="3.5"/>
<circle class="f2" cx="484.9" cy="74" r="3.5"/>
<circle class="f2" cx="505.1" cy="114.1" r="3.5"/>
<circle class="f2" cx="525.3" cy="132.1" r="3.5"/>
<circle class="f2" cx="545.6" cy="130" r="3.5"/>
<circle class="f2" cx="565.8" cy="96.4" r="3.5"/>
<circle class="f2" cx="586" cy="101.1" r="3.5"/>
<text class="t tc" x="495" y="194">degree 9: overfit</text>
<text class="ts tc" x="495" y="210">train MSE 0.000 · test MSE 0.45</text>
</svg>
<figcaption>Figure 1. Ten noisy samples of sin(2πx) (orange; dashed grey = the true function) fitted by least-squares polynomials. Degree 1 cannot follow the wave (high bias); degree 9 passes through every point and wiggles between them (high variance). Train error only goes down with degree; test error on fresh data does not.</figcaption>
</figure>

Figure 1 fits polynomials to one dataset. Figure 2 repeats the experiment on 4000 datasets and averages: train error falls steadily, test error traces a **U**.

<figure class="nb-fig">
<svg viewBox="0 0 600 252" width="600" role="img" aria-label="Average train and test error against polynomial degree: train falls, test is U-shaped">
<rect class="fm" x="60" y="30" width="105.6" height="180"/>
<rect class="fm" x="376.7" y="30" width="63.3" height="180"/>
<line class="ax" x1="60" y1="210" x2="440" y2="210"/>
<line class="ax" x1="60" y1="210" x2="60" y2="30"/>
<text class="ts tc" x="60" y="225">0</text>
<text class="ts tc" x="102.2" y="225">1</text>
<text class="ts tc" x="144.4" y="225">2</text>
<text class="ts tc" x="186.7" y="225">3</text>
<text class="ts tc" x="228.9" y="225">4</text>
<text class="ts tc" x="271.1" y="225">5</text>
<text class="ts tc" x="313.3" y="225">6</text>
<text class="ts tc" x="355.6" y="225">7</text>
<text class="ts tc" x="397.8" y="225">8</text>
<text class="ts tc" x="440" y="225">9</text>
<line class="grid" x1="60" y1="180" x2="440" y2="180"/>
<text class="ts" x="34" y="184">0.1</text>
<line class="grid" x1="60" y1="150" x2="440" y2="150"/>
<text class="ts" x="34" y="154">0.2</text>
<line class="grid" x1="60" y1="120" x2="440" y2="120"/>
<text class="ts" x="34" y="124">0.3</text>
<line class="grid" x1="60" y1="90" x2="440" y2="90"/>
<text class="ts" x="34" y="94">0.4</text>
<line class="grid" x1="60" y1="60" x2="440" y2="60"/>
<text class="ts" x="34" y="64">0.5</text>
<line class="grid" x1="60" y1="30" x2="440" y2="30"/>
<text class="ts" x="34" y="34">0.6</text>
<line class="cm dash" x1="60" y1="191.2" x2="440" y2="191.2"/>
<text class="ts" x="446" y="189.2">noise σ² = 0.0625</text>
<path class="c2 thick" d="M60,57.7 L102.2,116 L144.4,117.4 L186.7,196.8 L228.9,198.6 L271.1,202.5 L313.3,204.4 L355.6,206.2 L397.8,208.1 L440,210"/>
<path class="c1 thick" d="M60,39.5 L102.2,121.1 L144.4,119.6 L186.7,183.1 L228.9,181.5 L271.1,181.5 L313.3,178.8 L355.6,174.5 L397.8,163.3 L440,67.6"/>
<circle class="f2" cx="60" cy="57.7" r="3"/>
<circle class="f1" cx="60" cy="39.5" r="3"/>
<circle class="f2" cx="102.2" cy="116" r="3"/>
<circle class="f1" cx="102.2" cy="121.1" r="3"/>
<circle class="f2" cx="144.4" cy="117.4" r="3"/>
<circle class="f1" cx="144.4" cy="119.6" r="3"/>
<circle class="f2" cx="186.7" cy="196.8" r="3"/>
<circle class="f1" cx="186.7" cy="183.1" r="3"/>
<circle class="f2" cx="228.9" cy="198.6" r="3"/>
<circle class="f1" cx="228.9" cy="181.5" r="3"/>
<circle class="f2" cx="271.1" cy="202.5" r="3"/>
<circle class="f1" cx="271.1" cy="181.5" r="3"/>
<circle class="f2" cx="313.3" cy="204.4" r="3"/>
<circle class="f1" cx="313.3" cy="178.8" r="3"/>
<circle class="f2" cx="355.6" cy="206.2" r="3"/>
<circle class="f1" cx="355.6" cy="174.5" r="3"/>
<circle class="f2" cx="397.8" cy="208.1" r="3"/>
<circle class="f1" cx="397.8" cy="163.3" r="3"/>
<circle class="f2" cx="440" cy="210" r="3"/>
<circle class="f1" cx="440" cy="67.6" r="3"/>
<text class="t" x="446" y="71.6">test / validation</text>
<text class="t" x="446" y="220">train</text>
<circle class="fb" cx="186.7" cy="183.1" r="7"/>
<circle class="c1" cx="186.7" cy="183.1" r="7"/>
<circle class="f1" cx="186.7" cy="183.1" r="3"/>
<text class="ts" x="196.7" y="171.1">best: degree 3</text>
<text class="ts tc" x="112.8" y="46">underfit</text>
<text class="ts tc" x="408.3" y="46">overfit</text>
<text class="t tc" x="250" y="244">polynomial degree (model capacity)</text>
<text class="t tc" x="16" y="120.0" transform="rotate(-90 16 120.0)">mean squared error</text>
</svg>
<figcaption>Figure 2. Average over 4000 noisy datasets like the one in Figure 1. Train error (orange) falls to 0 as capacity grows; test error (blue) falls, flattens near the noise floor, then rises: the U-shape. Validation error estimates the blue curve, so we pick the degree at its minimum.</figcaption>
</figure>

**How to fight overfitting:** more data; a smaller or simpler model; [[Regularization]] (weight penalties, dropout, early stopping); averaging many models ([[Decision Trees and Ensembles|ensembles]] cut variance). Always choose among them with a validation set ([[Train, Validation and Test Sets]]), never with the test set.

## Worked example

Bias and variance by hand. The true value at some input is $$f(x) = 3$$ and the noise variance is $$\sigma^2 = 0.25$$. Train the same model on four different datasets; it predicts $$2, 4, 3, 5$$ at that input.

- Mean prediction: $$(2 + 4 + 3 + 5)/4 = 3.5$$, so $$\text{bias}^2 = (3.5 - 3)^2 = 0.25$$.
- Variance: deviations $$-1.5, 0.5, -0.5, 1.5$$, so $$\operatorname{Var} = (2.25 + 0.25 + 0.25 + 2.25)/4 = 1.25$$.
- Expected test error: $$0.25 + 1.25 + 0.25 = 1.75$$.

Check directly: squared distances to the truth are $$1, 1, 0, 4$$, mean $$1.5$$, plus noise $$0.25$$ gives $$1.75$$. Here variance dominates, so averaging several such models (bagging) or regularizing would help more than a bigger model.

In Figure 1 the numbers tell the same story: train MSE $$0.251 \to 0.059 \to 0.000$$ as degree goes $$1 \to 3 \to 9$$, while test MSE goes $$0.33 \to 0.09 \to 0.45$$.

## Where it shows up

- [[Regularization]] trades a little bias for a big cut in variance.
- [[Train, Validation and Test Sets]] and cross-validation estimate the U-curve's blue line so you can pick capacity.
- [[k-Nearest Neighbors]]: small $$k$$ is high variance, large $$k$$ high bias.
- [[Decision Trees and Ensembles]]: deep trees overfit; random forests average them to cut variance.
- [[Neural Networks]] are hugely overparameterized yet often generalize, sometimes with "double descent", a second fall in test error past the interpolation point.

## Pitfalls

- Tuning hyperparameters on the test set makes the test score optimistic too: it has become training data.
- A U-curve is the classical picture, not a law; very large models trained with SGD can show double descent.
- Low training error with high test error is overfitting; high error on *both* is underfitting, and more regularization will make it worse.

## Learn more

- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 2, section 2.2 "Assessing Model Accuracy" (including the bias-variance trade-off).
- [CS229 main lecture notes](https://cs229.stanford.edu/): the chapter on generalization (bias-variance tradeoff and double descent).
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 5, section 5.2 "Capacity, Overfitting and Underfitting" and 5.4 on bias and variance.
- [CS229 machine learning tips and tricks cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-machine-learning-tips-and-tricks): underfitting vs overfitting at a glance.
