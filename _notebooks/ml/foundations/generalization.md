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
<div class="nb-widget" data-widget="regression" data-config='{"degree":3,"test":true}'></div>
<figcaption>Figure 1. Ten noisy samples of sin(2πx) (orange) fitted by a least-squares polynomial (blue); the hollow green circles are 30 fresh points from the same source. Try it: at degree 1 the line cannot follow the wave (high bias); degree 3 fits well; degree 9 passes through every training point and wiggles between them, so its held-out error jumps. The right panel tracks both errors against degree: train error only ever goes down. At degree 9, drag one point a little and watch how much the whole curve changes: that sensitivity is variance.</figcaption>
</figure>

Figure 1 fits polynomials to one dataset. Figure 2 repeats the experiment on many datasets and measures the terms of the decomposition directly: bias² falls with the degree, variance rises, and the expected test error, their sum plus the noise floor, traces a **U**.

<figure class="nb-fig">
<div class="nb-widget" data-widget="bias-variance" data-config='{"degree":3,"n":10,"noise":0.25}'></div>
<figcaption>Figure 2. Thirty datasets of ten points with the same inputs and fresh noise, each fitted with the chosen degree (thin blue), their average fit (orange) and the truth (green, dashed). Try it: at degree 1 the fits agree with each other but all miss the wave (bias); at degree 9 they are right on average but scatter wildly (variance). The right panel measures bias², variance and their sum plus σ², the expected test error, against degree: the U has its minimum around degree 3. Give each dataset more points and the variance curve drops, so a higher degree becomes affordable.</figcaption>
</figure>

**How to fight overfitting:** more data; a smaller or simpler model; [[Regularization]] (weight penalties, dropout, early stopping); averaging many models ([[Decision Trees and Ensembles|ensembles]] cut variance). Always choose among them with a validation set ([[Train, Validation and Test Sets]]), never with the test set. And check which side of the U you are on: high error on *both* training and validation data is underfitting, and more regularization will only make it worse.

## Worked example

Bias and variance by hand. The true value at some input is $$f(x) = 3$$ and the noise variance is $$\sigma^2 = 0.25$$. Train the same model on four different datasets; it predicts $$2, 4, 3, 5$$ at that input.

- Mean prediction: $$(2 + 4 + 3 + 5)/4 = 3.5$$, so $$\text{bias}^2 = (3.5 - 3)^2 = 0.25$$.
- Variance: deviations $$-1.5, 0.5, -0.5, 1.5$$, so $$\operatorname{Var} = (2.25 + 0.25 + 0.25 + 2.25)/4 = 1.25$$.
- Expected test error: $$0.25 + 1.25 + 0.25 = 1.75$$.

Check directly: squared distances to the truth are $$1, 1, 0, 4$$, mean $$1.5$$, plus noise $$0.25$$ gives $$1.75$$. Here variance dominates, so averaging several such models (bagging) or regularizing would help more than a bigger model.

Figure 1 tells the same story: as the degree goes $$1 \to 3 \to 9$$, train MSE goes $$0.250 \to 0.059 \to 0.000$$ while the held-out MSE goes $$0.27 \to 0.07 \to 0.51$$.

## Where it shows up

- [[k-Nearest Neighbors]]: the number of neighbours is a capacity knob; small $$k$$ is high variance, large $$k$$ high bias.
- [[Decision Trees and Ensembles]]: deep trees overfit; random forests average many of them to cut variance.
- [[Neural Networks]] are hugely overparameterized yet often generalize, sometimes with "double descent", a second fall in test error past the point where the model can interpolate the training data. The U-curve is the classical picture, not a law.

## Learn more

- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 2, section 2.2 "Assessing Model Accuracy" (including the bias-variance trade-off).
- [CS229 main lecture notes](https://cs229.stanford.edu/): the chapter on generalization (bias-variance tradeoff and double descent).
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 5, section 5.2 "Capacity, Overfitting and Underfitting" and 5.4 on bias and variance.
- [CS229 machine learning tips and tricks cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-machine-learning-tips-and-tricks): underfitting vs overfitting at a glance.
