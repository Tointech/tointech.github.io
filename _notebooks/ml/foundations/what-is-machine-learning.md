---
title: What Is Machine Learning
updated: 2027-01-01
order: 1
tags: [foundations]
aliases: [Supervised Learning]
---

> **Why it matters.** Some functions are too messy to write by hand: "is this email spam?", "what is this house worth?", "which word comes next?". Machine learning writes them for us by fitting a flexible function to examples. Every later note in this part is a choice of *model*, *loss* or *optimizer* inside the loop described here.

**Builds on:** [[Vectors]] · [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[Partial Derivatives and Gradients]]<br>**Leads to:** [[Loss Functions]] · [[Overfitting and Generalization]] · [[Linear Regression]] · [[Gradient Descent]]
{: .nb-path}

## Data, a model and a learning rule

Think of a student preparing for an exam with a pile of solved past problems. They do not memorize the answers; they adjust their way of thinking until it reproduces the answers, and then hope it also works on *new* problems. Machine learning is the same, with three ingredients:

1. **Data**: examples, usually pairs (input, answer).
2. **A model**: a family of functions with adjustable knobs (parameters).
3. **A learning rule**: a way to turn the knobs so the model's answers match the data, measured by a **loss**.

The real goal is the last part of the analogy: doing well on problems you have *not* seen. That is called **generalization**.

## Learning as risk minimization

**Supervised learning.** We get a training set of $$n$$ labelled pairs

$$
\mathcal{D} = \{(x_1, y_1), \dots, (x_n, y_n)\}, \qquad x_i \in \mathbb{R}^d,
$$

drawn from an unknown distribution $$p(x, y)$$. Each $$x_i$$ is a feature [[Vectors|vector]]; $$y_i$$ is a number (**regression**) or a class (**classification**). A model $$h_\theta$$ with parameters $$\theta$$ makes a prediction $$\hat{y} = h_\theta(x)$$, and a [[Loss Functions|loss]] $$\ell(\hat{y}, y) \ge 0$$ says how bad it is.

What we would *like* to minimize is the **risk**, the expected loss on fresh data:

$$
R(\theta) = \mathbb{E}_{(x, y) \sim p}\big[\ell(h_\theta(x), y)\big].
$$

We cannot compute it (we do not know $$p$$), so we minimize its sample average, the **empirical risk**:

$$
\hat{R}(\theta) = \frac{1}{n} \sum_{i=1}^{n} \ell\big(h_\theta(x_i), y_i\big).
$$

This recipe is **empirical risk minimization (ERM)**. Training = solving $$\min_\theta \hat{R}(\theta)$$, usually with [[Gradient Descent]]; the gap between $$\hat{R}$$ and $$R$$ is the subject of [[Overfitting and Generalization]].

ERM also assumes that training and test data come from the same $$p(x, y)$$: if the world shifts (new users, a new camera), the guarantees go with it. In one benchmark, a model that recognizes animals in camera-trap photos scored a macro F1 (a score from 0 to 100 that counts every class equally, see [[Evaluation Metrics]]) of 47.0 at the cameras it was trained on and 31.0 at new ones (Koh et al., 2021). [[Distribution Shift]] covers what to do about it.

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

There is a catch. Training does not use a fixed $$\theta$$: it *searches* for the one with the smallest $$\hat{R}$$ on these very examples, so it also exploits their noise. The trained model's training error is therefore too optimistic.

A thought experiment shows how strong this is. Give 1,024 people ten coin flips to predict. Each one guesses at random, so each is right about half the time and gets all ten right with probability $$1/2^{10} = 1/1024$$. Yet the chance that *at least one* of them scores 10 out of 10 is $$1 - (1 - 1/1024)^{1024} \approx 63\%$$. Pick the winner and their record looks perfect, but on the next flip they are at 50% again. No single score was biased; choosing the best score was. Training does the same with millions of candidate functions instead of 1,024 people, and so does a researcher who tries many models and reports the best one.

How large the optimism is depends on how flexible the model is. That is the subject of [[Overfitting and Generalization]].

Figure 2 shows both halves of this argument on real data. It treats the 342 Palmer penguins as the whole population $$p(x, y)$$, draws training samples from it with replacement, and fits a line predicting body mass from flipper length.

<figure class="nb-fig">
<img src="/assets/img/notebook/what-is-machine-learning-erm.png" alt="Three panels. a: the empirical risk of a fixed line on samples of size 5 to 1000; its mean stays on the true risk of 0.155 square kilograms at every sample size while the band between the 10th and 90th percentiles narrows. b: for lines fitted by least squares to each sample, the average training error rises toward 0.155 from below and the average true risk falls toward it from above as the sample grows. c: intercepts and slopes of 300 lines fitted on 10 penguins each, scattered widely around the best line, and of 300 lines fitted on 100 penguins each, clustered tightly around it, on top of circular contours of the true risk." loading="lazy">
<figcaption>Figure 2. Empirical risk against true risk, with 342 penguins as the whole population. (a) A fixed line: its average score on random samples equals the true risk at every n, and only the spread shrinks. (b) A line trained on each sample: its training error looks too good, its true risk is worse than the best line's, and the two meet only as n grows. (c) Lines trained on 10 birds land far from the best line (cross), lines trained on 100 birds land near it. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Fitting a price line by hand

Predict a flat's price $$y$$ (in 100k €) from its size $$x$$ (in 100 m²) with a line $$h_\theta(x) = \theta_0 + \theta_1 x$$ and squared loss. Training data: $$(1, 2), (2, 4), (3, 5)$$.

Try $$\theta = (0, 2)$$: predictions $$2, 4, 6$$, errors $$0, 0, 1$$, so

$$
\hat{R} = \tfrac{1}{3}(0^2 + 0^2 + 1^2) = 0.333.
$$

Try $$\theta = (0.5, 1.5)$$: predictions $$2, 3.5, 5$$, errors $$0, -0.5, 0$$, so $$\hat{R} = \tfrac{1}{3}(0.25) = 0.083$$. Better.

The best line (solved exactly in [[Linear Regression]]) is $$\theta = (0.667, 1.5)$$ with $$\hat{R} = 0.056$$. Learning is just this search, done automatically, in millions of dimensions. Whether $$\theta$$ also predicts a fourth flat well is the generalization question.

## Three sources of error

Suppose the model we ship has risk 0.12, while the best possible function would have risk 0.05 (the noise sets this floor). Where does the other 0.07 come from? Compare four models:

| Model | Symbol | Risk in this example |
|---|---|---|
| the best function of any kind | risk $$R^\ast$$ | 0.05 |
| the best one in our model family | $$\theta_{\mathcal{H}}$$ | 0.08 |
| the exact minimizer of the empirical risk | $$\hat\theta$$ | 0.11 |
| the model we ship | $$\tilde\theta$$ | 0.12 |

Each step down the table adds one error: $$0.03 + 0.03 + 0.01 = 0.07$$. The three steps have names, and they always add up exactly:

$$
R(\tilde\theta) - R^\ast = \underbrace{R(\theta_{\mathcal{H}}) - R^\ast}_{\text{approximation}} + \underbrace{R(\hat\theta) - R(\theta_{\mathcal{H}})}_{\text{estimation}} + \underbrace{R(\tilde\theta) - R(\hat\theta)}_{\text{optimization}}.
$$

- **Approximation error**: the family cannot express the truth (a line cannot draw a wave). Fix: a bigger or better model.
- **Estimation error**: finite data make $$\hat{R}$$ differ from $$R$$, so the ERM winner is not the true winner. Fix: more data or [[Regularization]].
- **Optimization error**: the optimizer stopped before reaching $$\hat\theta$$ (or, for non-convex models, found another point). Fix: better optimization or more steps.

Most practical decisions trade one term against another: a bigger model cuts approximation error but raises estimation error, and a fixed compute budget splits between model size (approximation) and training steps (optimization).

## Why every learner needs assumptions

Data alone never determine the answer on new inputs. Suppose you have seen $$1, 2, 3$$ mapped to $$2, 4, 6$$. The rule "double it" fits, but so does "double it, except that 4 maps to 100". Nothing in the data rejects the second rule; you reject it because you expect simple rules.

Such a built-in preference is called an **inductive bias**, and every method has one. A line assumes that equal steps in $$x$$ have equal effects. [[k-Nearest Neighbors]] assumes that nearby inputs have similar answers. A [[CNN]] assumes that a pattern means the same thing wherever it appears in an image.

The **no-free-lunch theorem** (Wolpert, 1996) makes the point precise. If every possible way of labelling the inputs were equally likely, then the training labels would say nothing about the unseen ones, and all learners would have the same average accuracy there: for two classes, 50%. Learning works because the real world is not like that: it has regularities, and a good method's bias matches them. So the theorem does not say that all methods are equally good on real problems; Goldblum et al. (2024) argue that real data mostly have simple structure, and that neural networks share this preference. The practical lesson is to ask what a model assumes and whether your problem looks like that. With little data the assumptions do most of the work; with a lot of data a flexible model can learn more of the structure itself.

## Beyond labels

In **unsupervised learning** there are no labels: we look for structure in $$x$$ alone, such as clusters ([[k-Means Clustering]]) or directions of variation ([[Principal Component Analysis]]). In **self-supervised learning** the labels come from the input itself, such as the next token of a text or a hidden patch of an image; most large models are pretrained this way ([[Self-Supervised Learning]]). In **reinforcement learning** an agent acts and only gets a reward signal ([[Markov Decision Processes]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">With squared loss, compute the empirical risk of the line $$h_\theta(x) = 1 + 1.5x$$ on the training pairs $$(0, 1), (1, 2), (2, 5)$$.</summary>

Predictions $$1, 2.5, 4$$; errors $$0, 0.5, -1$$; so $$\hat R = \tfrac13(0 + 0.25 + 1) = 0.417$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">We cannot compute the risk $$R(\theta)$$. Why is it reasonable to minimize the empirical risk instead?</summary>

For a fixed $$\theta$$ the training losses are independent draws whose mean is $$R(\theta)$$, so $$\hat R(\theta)$$ is an unbiased estimate of it with variance $$\operatorname{Var}[\ell]/n$$. With enough data the average is close to the expectation everywhere we look, so its minimizer should be close to a good model (see [Why the average is a good stand-in](#why-the-average-is-a-good-stand-in)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"The empirical risk is unbiased, so the training error of the trained model is an unbiased estimate of its true risk." What is wrong with this?</summary>

Unbiasedness holds only for a $$\theta$$ fixed before seeing the data. Training searches for the $$\theta$$ with the smallest $$\hat R$$ on these very examples and exploits their noise, so the trained model's training error is too optimistic (0.124 against a true 0.195 at $$n = 10$$ in Figure 2b).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">How many times more data do you need to halve the standard deviation of $$\hat R(\theta)$$ for a fixed $$\theta$$?</summary>

Four times. The variance is $$\operatorname{Var}[\ell]/n$$, so the standard deviation scales like $$1/\sqrt{n}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A linear model trained on a million examples has training and validation errors that are almost equal and both high, and its training loss stopped falling long ago. Which of the three error terms dominates, and what should you change?</summary>

Approximation error. Estimation error is small (train and validation agree, and data are plentiful) and optimization has converged, so the model family itself cannot express the target. Use a more flexible model or better features (see [Three sources of error](#three-sources-of-error)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You try 200 models on the same 50 validation examples and report the best score. No model was trained on those examples. Why is the score still too optimistic?</summary>

Each model's score is unbiased on its own, but part of it is luck, and picking the maximum of 200 scores favours the lucky ones, like the winner of the coin-flip contest. Measure the chosen model once more on examples that played no part in the choice ([[Train, Validation and Test Sets]]).

</details>

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): the opening of Part I (supervised learning setup, hypotheses, the housing example).
- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 8 "When Models Meet Data": data, models, empirical risk minimization.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 5 "Machine Learning Basics", section 5.1 (learning algorithms: task, performance, experience).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 2 "Statistical Learning": prediction vs inference, supervised vs unsupervised.
- [Goldblum et al., The No Free Lunch Theorem, Kolmogorov Complexity, and the Role of Inductive Biases in Machine Learning](https://arxiv.org/abs/2304.05366): what the theorem does and does not say about real problems.
- [Koh et al., WILDS](https://arxiv.org/abs/2012.07421): how much models lose under real distribution shifts, from wildlife cameras to satellite images.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Empirical risk against risk, with all 342 Palmer penguins as the population and squared loss on body mass (kg) predicted from flipper length.

(a) A fixed line, the best one for the population, scored on 3,000 random samples of each size n. The average of R̂(θ) equals the risk R(θ) = 0.155 kg² at every n, even n = 5: unbiased. Its spread shrinks like 1/√n: the middle 80% of samples runs from 0.075 to 0.246 at n = 10 and from 0.146 to 0.164 at n = 1,000.

(b) A line trained by least squares on each sample. Its training error is too optimistic (0.124 on average at n = 10) and its true risk is worse than the best line's (0.195 at n = 10). Both reach 0.155 only as n grows.

(c) Where the trained lines land: 300 fits on 10 birds scatter widely around the best line in the family, 300 fits on 100 birds cluster near it. The distance from the cross is the estimation error of the decomposition above.

</div>
