---
title: What Is Machine Learning
status: leaf
updated: 2026-12-05
order: 1
tags: [foundations]
aliases: [Supervised Learning]
---
> **Why it matters.** Some functions are too messy to write by hand: "is this email spam?", "what is this house worth?", "which word comes next?". Machine learning writes them for us by fitting a flexible function to examples. Every later note in this part is a choice of *model*, *loss* or *optimizer* inside the loop described here.

**Builds on:** [[Vectors]] · [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[Partial Derivatives and Gradients]]<br>**Leads to:** [[Loss Functions]] · [[Overfitting and Generalization]] · [[Linear Regression]] · [[Gradient Descent]]
{: .nb-path}

## Data, a model and a learning rule

Think of a student preparing for an exam with a pile of solved past problems. They do not memorise the answers; they adjust their way of thinking until it reproduces the answers, and then hope it also works on *new* problems. Machine learning is the same, with three ingredients:

1. **Data**: examples, usually pairs (input, answer).
2. **A model**: a family of functions with adjustable knobs (parameters).
3. **A learning rule**: a way to turn the knobs so the model's answers match the data, measured by a **loss**.

The real goal is the last part of the analogy: doing well on problems you have *not* seen. That is called **generalization**.

## Learning as risk minimisation

**Supervised learning.** We get a training set of $$n$$ labelled pairs

$$
\mathcal{D} = \{(x_1, y_1), \dots, (x_n, y_n)\}, \qquad x_i \in \mathbb{R}^d,
$$

drawn from an unknown distribution $$p(x, y)$$. Each $$x_i$$ is a feature [[Vectors|vector]]; $$y_i$$ is a number (**regression**) or a class (**classification**). A model $$h_\theta$$ with parameters $$\theta$$ makes a prediction $$\hat{y} = h_\theta(x)$$, and a [[Loss Functions|loss]] $$\ell(\hat{y}, y) \ge 0$$ says how bad it is.

What we would *like* to minimise is the **risk**, the expected loss on fresh data:

$$
R(\theta) = \mathbb{E}_{(x, y) \sim p}\big[\ell(h_\theta(x), y)\big].
$$

We cannot compute it (we do not know $$p$$), so we minimise its sample average, the **empirical risk**:

$$
\hat{R}(\theta) = \frac{1}{n} \sum_{i=1}^{n} \ell\big(h_\theta(x_i), y_i\big).
$$

This recipe is **empirical risk minimisation (ERM)**. Training = solving $$\min_\theta \hat{R}(\theta)$$, usually with [[Gradient Descent]]; the gap between $$\hat{R}$$ and $$R$$ is the subject of [[Overfitting and Generalization]]. ERM also quietly assumes that training and test data come from the same $$p(x, y)$$: if the world shifts (new users, a new camera), the guarantees go with it.

<figure class="nb-fig">
<svg viewBox="0 0 600 225" width="600" role="img" aria-label="Supervised learning pipeline: data, model, loss, update loop, then inference">
<rect class="fm" x="20" y="40" width="120" height="56" rx="8"/>
<text class="tb tc" x="80" y="63">Data</text>
<text class="ts tc" x="80" y="83">(xᵢ, yᵢ)</text>
<rect class="fm" x="160" y="40" width="120" height="56" rx="8"/>
<text class="tb tc" x="220" y="63">Model h_θ</text>
<text class="ts tc" x="220" y="83">ŷ = h_θ(x)</text>
<rect class="fm" x="300" y="40" width="120" height="56" rx="8"/>
<text class="tb tc" x="360" y="63">Loss</text>
<text class="ts tc" x="360" y="83">L(ŷ, y)</text>
<rect class="fm" x="440" y="40" width="120" height="56" rx="8"/>
<text class="tb tc" x="500" y="63">Update θ</text>
<text class="ts tc" x="500" y="83">θ ← θ − η∇L</text>
<line class="ax" x1="140" y1="68" x2="160" y2="68"/>
<path class="ax" d="M152,72 L160,68 L152,64"/>
<line class="ax" x1="280" y1="68" x2="300" y2="68"/>
<path class="ax" d="M292,72 L300,68 L292,64"/>
<line class="ax" x1="420" y1="68" x2="440" y2="68"/>
<path class="ax" d="M432,72 L440,68 L432,64"/>
<path class="c1 dash" d="M500,96 L500,130 L220,130 L220,104"/>
<polygon class="f1" points="220,97 216,106 224,106"/>
<text class="ts tc" x="360" y="146">repeat until the loss stops falling (training)</text>
<rect class="fm" x="160" y="170" width="120" height="40" rx="8"/>
<text class="tb tc" x="220" y="195">trained h_θ</text>
<line class="c2" x1="70" y1="190" x2="152" y2="190"/>
<polygon class="f2" points="160,190 152,194 152,186"/>
<text class="t" x="20" y="194">new x</text>
<line class="c2" x1="280" y1="190" x2="362" y2="190"/>
<polygon class="f2" points="370,190 362,194 362,186"/>
<text class="t" x="378" y="194">prediction ŷ</text>
<text class="ts tc" x="560" y="194">(inference)</text>
<text class="ts tc" x="300" y="22">Supervised learning: fit θ on labelled pairs, then predict on new inputs</text>
</svg>
<figcaption>Figure 1. The supervised-learning loop. Training repeats model → loss → update over labelled pairs (blue dashed loop); afterwards the frozen model maps a new input to a prediction (orange).</figcaption>
</figure>

The same template covers far more than tables of numbers: a [[Language Models|language model]] is supervised learning on text, with $$x$$ = the context so far and $$y$$ = the next token.

## Why the average is a good stand-in

Fix a parameter $$\theta$$ *before* looking at the data. Then the $$n$$ losses $$\ell(h_\theta(x_i), y_i)$$ are independent draws of one random variable whose mean is $$R(\theta)$$. Their average therefore has ([[Expectation and Variance]])

$$
\mathbb{E}\big[\hat{R}(\theta)\big] = R(\theta), \qquad \operatorname{Var}\big[\hat{R}(\theta)\big] = \frac{\operatorname{Var}[\ell]}{n}.
$$

The empirical risk is an unbiased estimate of the risk, and its error shrinks like $$1/\sqrt{n}$$: with $$n = 10{,}000$$ examples its standard deviation is 1% of the loss's own spread. This is the law of large numbers, and it is the whole justification for ERM.

There is a catch. Training does not use a fixed $$\theta$$: it *searches* for the one with the smallest $$\hat{R}$$ on these very examples, so it also exploits their noise. The trained model's training error is therefore too optimistic, and how much depends on how flexible the model is. That is the subject of [[Overfitting and Generalization]].

## Fitting a price line by hand

Predict a flat's price $$y$$ (in 100k €) from its size $$x$$ (in 100 m²) with a line $$h_\theta(x) = \theta_0 + \theta_1 x$$ and squared loss. Training data: $$(1, 2), (2, 4), (3, 5)$$.

Try $$\theta = (0, 2)$$: predictions $$2, 4, 6$$, errors $$0, 0, 1$$, so

$$
\hat{R} = \tfrac{1}{3}(0^2 + 0^2 + 1^2) = 0.333.
$$

Try $$\theta = (0.5, 1.5)$$: predictions $$2, 3.5, 5$$, errors $$0, -0.5, 0$$, so $$\hat{R} = \tfrac{1}{3}(0.25) = 0.083$$. Better.

The best line (solved exactly in [[Linear Regression]]) is $$\theta = (0.667, 1.5)$$ with $$\hat{R} = 0.056$$. Learning is just this search, done automatically, in millions of dimensions. Whether $$\theta$$ also predicts a fourth flat well is the generalization question.

## Three sources of error

Let $$R^\ast$$ be the lowest risk any function could reach (the noise sets a floor). The model we actually ship, $$\tilde\theta$$, falls short of it for three separate reasons. Write $$\theta_{\mathcal{H}}$$ for the best parameter in our model family (lowest true risk) and $$\hat\theta$$ for the exact minimizer of the empirical risk. Adding and subtracting gives an exact identity:

$$
R(\tilde\theta) - R^\ast = \underbrace{R(\theta_{\mathcal{H}}) - R^\ast}_{\text{approximation}} + \underbrace{R(\hat\theta) - R(\theta_{\mathcal{H}})}_{\text{estimation}} + \underbrace{R(\tilde\theta) - R(\hat\theta)}_{\text{optimization}}.
$$

- **Approximation error**: the family cannot express the truth (a line cannot draw a wave). Fix: a bigger or better model.
- **Estimation error**: finite data make $$\hat{R}$$ differ from $$R$$, so the ERM winner is not the true winner. Fix: more data or [[Regularization]].
- **Optimization error**: the optimizer stopped before reaching $$\hat\theta$$ (or, for non-convex models, found another point). Fix: better optimization or more steps.

Most practical decisions trade one term against another: a bigger model cuts approximation error but raises estimation error, and a fixed compute budget splits between model size (approximation) and training steps (optimization).

## Beyond labels

In **unsupervised learning** there are no labels: we look for structure in $$x$$ alone, such as clusters ([[k-Means Clustering]]) or directions of variation ([[Principal Component Analysis]]). In **reinforcement learning** an agent acts and only gets a reward signal ([[Markov Decision Processes]]).

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/): the opening of Part I (supervised learning setup, hypotheses, the housing example).
- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 8 "When Models Meet Data": data, models, empirical risk minimisation.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 5 "Machine Learning Basics", section 5.1 (learning algorithms: task, performance, experience).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 2 "Statistical Learning": prediction vs inference, supervised vs unsupervised.
