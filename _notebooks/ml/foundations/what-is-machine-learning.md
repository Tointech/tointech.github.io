---
title: What Is Machine Learning
updated: 2027-01-02
order: 1
tags: [foundations]
aliases: [Supervised Learning]
---

> **Why it matters.** Some functions are too messy to write by hand: "is this email spam?", "what is this house worth?", "which word comes next?". Machine learning writes them for us by fitting a flexible function to examples. The later notes in this part fill in three choices: the *model* (which kind of function to fit), the *loss* (how to score its mistakes) and the *optimizer* (how to reduce that score).

**Builds on:** [[Vectors]] · [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[Partial Derivatives and Gradients]]<br>**Leads to:** [[Loss Functions]] · [[Overfitting and Generalization]] · [[Linear Regression]] · [[Gradient Descent]]
{: .nb-path}

## Data, a model and a learning rule

Think of a student preparing for an exam with a pile of solved past problems. They do not memorize the answers; they adjust their way of thinking until it reproduces the answers, and then hope it also works on *new* problems. Machine learning has the same three ingredients. Take predicting the price of a flat from its size:

1. **Data**: examples, usually pairs (input, answer). Here each pair is the size of a flat and the price it sold for. These are the solved problems.
2. **A model**: a family of functions with adjustable numbers, called **parameters**. Here it could be "price = a fixed amount + a rate × size". The fixed amount and the rate are the two parameters, and every choice of them gives a different function. This is the student's way of thinking.
3. **A learning rule**: a way to change the parameters so that the model's answers get closer to the answers in the data. How far off they are is measured by one number, the **loss**: the smaller, the better the match.

The real goal is the last part of the analogy: doing well on problems you have *not* seen. That is called **generalization**.

## Learning as risk minimization

**Supervised learning.** We get a training set of $$n$$ labelled pairs

$$
\mathcal{D} = \{(x_1, y_1), \dots, (x_n, y_n)\}, \qquad x_i \in \mathbb{R}^d .
$$

Read it with the flats as the example:

- $$(x_i, y_i)$$ is the $$i$$-th pair: the input $$x_i$$ describes flat number $$i$$, and the **label** $$y_i$$ is its price. $$\mathcal{D}$$ is the name of the whole set.
- $$x_i \in \mathbb{R}^d$$ says that the input is a [[Vectors|vector]] of $$d$$ numbers, called **features**. With only the size, $$d = 1$$. With size, floor and age of the building, $$d = 3$$.
- The label can be a number, as here, which makes the task a **regression**. Or it can be one of a few classes, such as spam or not spam, which makes it a **classification**.

We assume that every pair is drawn independently from the same distribution $$p(x, y)$$. It says how likely each combination of input and label is, for example how common flats of 60 m² at 150,000 € are. Nobody knows this distribution; we only have the $$n$$ pairs drawn from it.

The model is written $$h_\theta$$, where $$\theta$$ (theta) stands for all its parameters together. For an input $$x$$ it makes a prediction $$\hat{y} = h_\theta(x)$$; the hat means "predicted", as opposed to the true $$y$$. The [[Loss Functions|loss]] $$\ell(\hat{y}, y) \ge 0$$ says how bad that one prediction is. A common choice is the **squared loss** $$(\hat y - y)^2$$: predict 2 when the truth is 5, and the loss is $$(2 - 5)^2 = 9$$.

What we would *like* to minimize is the **risk**, the expected loss on fresh data:

$$
R(\theta) = \mathbb{E}_{(x, y) \sim p}\big[\ell(h_\theta(x), y)\big].
$$

The symbol $$\mathbb{E}_{(x, y) \sim p}$$ means the average over pairs drawn from $$p$$. So $$R(\theta)$$ is the loss we would get on average if we kept testing the model on new flats forever. We cannot compute it, because we do not know $$p$$. Instead we average the loss over the $$n$$ examples we do have. This is the **empirical risk** ("empirical" means measured on data):

$$
\hat{R}(\theta) = \frac{1}{n} \sum_{i=1}^{n} \ell\big(h_\theta(x_i), y_i\big).
$$

Training means looking for the parameters $$\theta$$ that make $$\hat{R}(\theta)$$ as small as possible, written $$\min_\theta \hat{R}(\theta)$$. This recipe is called **empirical risk minimization (ERM)**. The search is usually done with [[Gradient Descent]], which improves $$\theta$$ in many small steps. A small $$\hat{R}$$ does not guarantee a small $$R$$; the gap between the two is the subject of [[Overfitting and Generalization]].

ERM also assumes that the data the model meets later come from the same $$p(x, y)$$ as the training data. If they come from somewhere else (new users, a new camera), the average over the training examples no longer tells us about the loss there. In one benchmark, a model that recognizes animals in camera-trap photos (taken by cameras in the wild that fire when something moves) scored a macro F1 (a score from 0 to 100 that counts every class equally, see [[Evaluation Metrics]]) of 47.0 at the cameras it was trained on and 31.0 at new ones (Koh et al., 2021). [[Distribution Shift]] covers what to do about it.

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
<figcaption>Figure 1. The supervised-learning loop. Training repeats model → loss → update over labelled pairs (blue dashed loop). L is the loss. The update θ ← θ − η∇L replaces θ by a value a small step η against the gradient ∇L, the direction in which the loss falls fastest. Afterwards θ no longer changes, and the model maps a new input to a prediction (orange). This second stage is called inference.</figcaption>
</figure>

The same template covers far more than tables of numbers: a [[Language Models|language model]], the kind of model behind chatbots, learns to continue text. Its input $$x$$ is the text so far, and its label $$y$$ is the next **token**, a word or a piece of a word.

## Why the average is a good stand-in

Choose the parameters $$\theta$$ *before* looking at the data, and keep them fixed. The $$n$$ pairs are independent draws from $$p$$, so the $$n$$ losses $$\ell(h_\theta(x_i), y_i)$$ are independent draws of one random variable. Its mean is $$R(\theta)$$, because that is how the risk was defined. For an average of $$n$$ independent draws, [[Expectation and Variance]] showed that the mean stays the same and the variance is divided by $$n$$:

$$
\mathbb{E}\big[\hat{R}(\theta)\big] = R(\theta), \qquad \operatorname{Var}\big[\hat{R}(\theta)\big] = \frac{\operatorname{Var}[\ell]}{n}.
$$

Here $$\operatorname{Var}[\ell]$$ is the variance of the loss on a single example. The first equation says that the empirical risk is an **unbiased** estimate of the risk: it is sometimes too high and sometimes too low, but right on average. The second says how far off it typically is. The standard deviation is the square root of the variance, so it shrinks like $$1/\sqrt{n}$$. With $$n = 10{,}000$$ examples, $$1/\sqrt{10{,}000} = 1/100$$, so the standard deviation of $$\hat{R}$$ is 1% of the standard deviation of a single loss. That averages settle on the mean as $$n$$ grows is the **law of large numbers**, and it is the reason why ERM makes sense.

There is a catch. Training does not use a fixed $$\theta$$: it *searches* for the one with the smallest $$\hat{R}$$ on these very examples, so it also fits their noise, meaning the accidents of this particular sample (one flat that happened to sell cheaply, for example). Those accidents will not repeat in new data. The trained model's **training error**, its $$\hat{R}$$ on the examples it was trained on, is therefore too optimistic: it is lower than the risk, on average.

A thought experiment shows how strong this is. Give 1,024 people ten coin flips to predict. Each one guesses at random, so each is right about half the time and gets all ten right with probability $$1/2^{10} = 1/1024$$. Now ask how likely it is that *at least one* of them scores 10 out of 10. One person fails to do so with probability $$1 - 1/1024$$, all 1,024 people fail with probability $$(1 - 1/1024)^{1024} \approx 0.37$$, so at least one succeeds with probability $$1 - 0.37 = 0.63$$, or 63%. Pick the winner and their record looks perfect, but on the next flip they are at 50% again. No single score was biased; choosing the best score was. Training does the same with millions of candidate functions instead of 1,024 people, and so does a researcher who tries many models and reports the best one.

How large the optimism is depends on how flexible the model is, that is, how many different functions it can choose from. [[Overfitting and Generalization]] explains this.

Figure 2 shows both cases on real data: a line fixed in advance, whose average score is right, and a line trained on the sample, whose score is too optimistic. The data are 342 Palmer penguins, and each line predicts a bird's body mass from the length of its flipper. To know the true risk, the figure pretends that these 342 birds are the whole population $$p(x, y)$$, so the risk of a line is its average loss over all 342. Training samples are drawn from them at random with replacement, which means the same bird can be drawn more than once.

<figure class="nb-fig">
<img src="/assets/img/notebook/what-is-machine-learning-erm.png" alt="Three panels. a: the empirical risk of a fixed line on samples of size 5 to 1000; its mean stays on the true risk of 0.155 square kilograms at every sample size while the band between the 10th and 90th percentiles narrows. b: for lines fitted by least squares to each sample, the average training error rises toward 0.155 from below and the average true risk falls toward it from above as the sample grows. c: intercepts and slopes of 300 lines fitted on 10 penguins each, scattered widely around the best line, and of 300 lines fitted on 100 penguins each, clustered tightly around it, on top of circular contours of the true risk." loading="lazy">
<figcaption>Figure 2. Empirical risk against true risk, with 342 penguins as the whole population. (a) A fixed line: its average score on random samples equals the true risk at every n, and only the spread shrinks. (b) A line trained on each sample: its training error looks too good, its true risk is worse than the best line's, and the two meet only as n grows. (c) Lines trained on 10 birds land far from the best line (cross), lines trained on 100 birds land near it. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Fitting a price line by hand

Predict a flat's price $$y$$ (in 100k €) from its size $$x$$ (in 100 m²) with a line $$h_\theta(x) = \theta_0 + \theta_1 x$$ and squared loss. The two parameters are the price at size zero, $$\theta_0$$, and the extra price per 100 m², $$\theta_1$$. We write them together as $$\theta = (\theta_0, \theta_1)$$. The training data are three flats, $$(1, 2), (2, 4), (3, 5)$$. The first pair, for example, is a flat of 100 m² that cost 200,000 €.

Try $$\theta = (0, 2)$$, the line $$0 + 2x$$. For the sizes 1, 2 and 3 it predicts $$2, 4, 6$$. The true prices are $$2, 4, 5$$, so the errors (prediction minus truth) are $$0, 0, 1$$. Square them and average:

$$
\hat{R} = \tfrac{1}{3}(0^2 + 0^2 + 1^2) = 0.333.
$$

Try $$\theta = (0.5, 1.5)$$, the line $$0.5 + 1.5x$$. It predicts $$2, 3.5, 5$$, so the errors are $$0, -0.5, 0$$ and $$\hat{R} = \tfrac{1}{3}(0^2 + 0.5^2 + 0^2) = \tfrac{1}{3}(0.25) = 0.083$$. This is lower than 0.333, so the second line fits the three flats better.

The best line (solved exactly in [[Linear Regression]]) is $$\theta = (0.667, 1.5)$$ with $$\hat{R} = 0.056$$: it predicts $$2.167, 3.667, 5.167$$, and the squared errors $$0.028, 0.111, 0.028$$ average to 0.056. A learning algorithm does this search automatically, and it also works when the model has millions of parameters instead of two. Whether $$\theta$$ also predicts a fourth flat well is the generalization question.

## Three sources of error

Here is an example with made-up numbers. The model we finally use has risk 0.12. Even the best possible function would have risk 0.05, because the labels contain noise: two flats with the same description can sell for different prices, and no function of the description can predict both exactly. Where does the other $$0.12 - 0.05 = 0.07$$ come from? Compare four models. $$\mathcal{H}$$ is the name of our model family, for example all straight lines.

| Model | Symbol | Risk in this example |
|---|---|---|
| the best function of any kind | risk $$R^\ast$$ | 0.05 |
| the one in our model family with the lowest true risk | $$\theta_{\mathcal{H}}$$ | 0.08 |
| the one in our family with the lowest empirical risk | $$\hat\theta$$ | 0.11 |
| the one the training run actually reached, which we use | $$\tilde\theta$$ | 0.12 |

Each step down the table adds one error: $$0.08 - 0.05 = 0.03$$, then $$0.11 - 0.08 = 0.03$$, then $$0.12 - 0.11 = 0.01$$, and together $$0.03 + 0.03 + 0.01 = 0.07$$. The three steps have names. They always add up exactly, because each step starts where the one before ended:

$$
R(\tilde\theta) - R^\ast = \underbrace{R(\theta_{\mathcal{H}}) - R^\ast}_{\text{approximation}} + \underbrace{R(\hat\theta) - R(\theta_{\mathcal{H}})}_{\text{estimation}} + \underbrace{R(\tilde\theta) - R(\hat\theta)}_{\text{optimization}}.
$$

- **Approximation error**: the family cannot express the truth (a line cannot draw a wave). Fix: a more flexible model, or one that suits the problem better.
- **Estimation error**: finite data make $$\hat{R}$$ differ from $$R$$, so the parameters that look best on the training set are not the ones with the lowest true risk. Fix: more data, or [[Regularization]], which means adding a preference for simpler functions.
- **Optimization error**: the optimizer stopped before reaching $$\hat\theta$$ (or, when the loss has several valleys, as in neural networks, ended in a different one). Fix: more steps or a better optimizer.

Reducing one error often increases another. A bigger model can express more functions, which cuts approximation error, but it also has more ways to fit the noise in the same data, which raises estimation error. And with a fixed amount of computing time, a bigger model gets fewer training steps, so optimization error grows.

## Why every learner needs assumptions

Data alone never determine the answer on new inputs. Suppose you have seen $$1, 2, 3$$ mapped to $$2, 4, 6$$. The rule "double it" fits, but so does "double it, except that 4 maps to 100". Nothing in the data rejects the second rule; you reject it because you expect simple rules.

Such a built-in preference is called an **inductive bias**, and every method has one. A line assumes that equal steps in $$x$$ have equal effects. [[k-Nearest Neighbors]], which answers a new question by looking at the most similar training examples, assumes that nearby inputs have similar answers. A [[CNN]] (convolutional neural network), a model for images, assumes that a pattern means the same thing wherever it appears in the image.

The **no-free-lunch theorem** (Wolpert, 1996) makes the point precise. If every possible way of labelling the inputs were equally likely, then the training labels would say nothing about the unseen ones, and all learning methods would have the same average **accuracy** (share of correct answers) on those unseen inputs. With two classes that is 50%, no better than a coin flip. Learning works because the real world is not like that: it has regularities, and a good method's bias matches them. So the theorem does not say that all methods are equally good on real problems; Goldblum et al. (2024) argue that real data mostly have simple structure, and that neural networks share this preference. In practice, ask what a model assumes and whether your problem looks like that. This matters most when you have little data, because then many different rules fit the examples and the assumption decides between them. With more data, more of the wrong rules are ruled out by the examples themselves.

## Beyond labels

In **unsupervised learning** there are no labels: we look for structure in $$x$$ alone, such as clusters, groups of similar points ([[k-Means Clustering]]), or the directions in which the data vary most ([[Principal Component Analysis]]). In **self-supervised learning** the labels come from the input itself, such as the next token of a text or a hidden patch of an image; so no person has to write them. Most large models are first trained this way, which is called pretraining ([[Self-Supervised Learning]]). In **reinforcement learning** a program, called an agent, chooses actions, for example moves in a game. Nobody tells it the right move; it only receives a number, the reward, that says how well things went ([[Markov Decision Processes]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">With squared loss, compute the empirical risk of the line $$h_\theta(x) = 1 + 1.5x$$ on the training pairs $$(0, 1), (1, 2), (2, 5)$$.</summary>

At $$x = 0, 1, 2$$ the line predicts $$1, 2.5, 4$$. The labels are $$1, 2, 5$$, so the errors are $$0, 0.5, -1$$ and $$\hat R = \tfrac13(0 + 0.25 + 1) = 0.417$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">We cannot compute the risk $$R(\theta)$$. Why is it reasonable to minimize the empirical risk instead?</summary>

For a fixed $$\theta$$ the training losses are independent draws whose mean is $$R(\theta)$$, so $$\hat R(\theta)$$ is an unbiased estimate of it with variance $$\operatorname{Var}[\ell]/n$$. If there is enough data for $$\hat R(\theta)$$ to be close to $$R(\theta)$$ for every $$\theta$$ in the family, then the $$\theta$$ with the smallest $$\hat R$$ also has a risk close to the smallest possible in the family (see [Why the average is a good stand-in](#why-the-average-is-a-good-stand-in)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"The empirical risk is unbiased, so the training error of the trained model is an unbiased estimate of its true risk." What is wrong with this?</summary>

Unbiasedness holds only for a $$\theta$$ fixed before seeing the data. Training searches for the $$\theta$$ with the smallest $$\hat R$$ on these very examples and exploits their noise, so the trained model's training error is too optimistic. In Figure 2b, lines trained on $$n = 10$$ penguins have a training error of 0.124 on average, but a true risk of 0.195.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">How many times more data do you need to halve the standard deviation of $$\hat R(\theta)$$ for a fixed $$\theta$$?</summary>

Four times. The variance is $$\operatorname{Var}[\ell]/n$$, so the standard deviation scales like $$1/\sqrt{n}$$, and $$1/\sqrt{4n}$$ is half of $$1/\sqrt{n}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A linear model is trained on a million examples. Its training error and its error on separate examples kept out of training (the validation error) are almost equal and both high, and its training loss stopped falling long ago. Which of the three error terms dominates, and what should you change?</summary>

Approximation error. Estimation error is small (train and validation agree, and data are plentiful) and optimization has converged, so the model family itself cannot express the target. Use a more flexible model or better features (see [Three sources of error](#three-sources-of-error)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You try 200 models on the same 50 validation examples (examples kept out of training) and report the best score. No model was trained on those examples. Why is the score still too optimistic?</summary>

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
