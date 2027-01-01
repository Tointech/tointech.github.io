---
title: Overfitting and Generalization
updated: 2027-01-01
order: 3
tags: [foundations]
aliases: [Overfitting, Bias-Variance Tradeoff]
---

> **Why it matters.** Training error is easy to drive to zero; error on new data is what we care about, and the two can move in opposite directions. Understanding why (bias, variance, capacity) tells you when to make a model bigger, when to regularize, and why you must keep a validation set.

**Builds on:** [[What Is Machine Learning]] · [[Loss Functions]] · [[Expectation and Variance]]<br>**Leads to:** [[Regularization]] · [[Train, Validation and Test Sets]] · [[Decision Trees and Ensembles]] · [[Neural Networks]]
{: .nb-path}

## Memorizing versus learning

A student who memorizes past exam answers word for word scores 100% on those papers and fails a fresh exam: that is **overfitting**. A student who learned only "the answer is usually C" does badly on both: **underfitting**. Generalization is the middle ground: learn the pattern, not the noise.

Where a model ends up depends on two things:

- **Bias**: the error from the model being too simple to express the truth (a line cannot draw a wave).
- **Variance**: the error from the model being so flexible that it changes a lot when the training set changes (it fits each dataset's noise).

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"degree":3,"test":true}'></div>
<figcaption>Figure 1. Ten noisy samples of sin(2πx) (orange) fitted by a least-squares polynomial (blue); the hollow green circles are 30 fresh points from the same source. Try it: at degree 1 the line cannot follow the wave (high bias); degree 3 fits well; degree 9 passes through every training point and wiggles between them, so its held-out error jumps. The right panel tracks both errors against degree: train error only ever goes down. At degree 9, drag one point a little and watch how much the whole curve changes: that sensitivity is variance.</figcaption>
</figure>

In numbers: as the degree goes $$1 \to 3 \to 9$$, train MSE goes $$0.250 \to 0.059 \to 0.000$$ while the held-out MSE goes $$0.27 \to 0.07 \to 0.51$$.

## The generalization gap

Write $$R(\theta)$$ for the true risk (expected loss on new data) and $$\hat{R}(\theta)$$ for the training error, the average loss on the $$n$$ training examples ([[What Is Machine Learning]]). Training returns $$\hat\theta$$, and the quantity we worry about is

$$
\text{gap} = R(\hat\theta) - \hat{R}(\hat\theta).
$$

**Why training error is optimistic.** For a *fixed* $$\theta$$, chosen before looking at the data, $$\hat{R}(\theta)$$ is an average of $$n$$ independent losses, so its expectation is exactly $$R(\theta)$$: an honest estimate. The trouble is that $$\hat\theta$$ is not fixed. It was picked *because* it scores well on these particular points, including their noise.

To see the effect, compare $$\hat\theta$$ with $$\theta^\ast$$, the best parameter for the true risk. $$\theta^\ast$$ does not depend on the training data.

1. On the training data, $$\hat\theta$$ scores at least as well as $$\theta^\ast$$, because training picked the lowest training error: $$\hat{R}(\hat\theta) \le \hat{R}(\theta^\ast)$$.
2. $$\theta^\ast$$ is fixed, so on average its training error is honest: $$\mathbb{E}\big[\hat{R}(\theta^\ast)\big] = R(\theta^\ast)$$.
3. On new data, nothing beats $$\theta^\ast$$: $$R(\theta^\ast) \le R(\hat\theta)$$.

Average over training sets and put the three together:

$$
\mathbb{E}\big[\hat{R}(\hat\theta)\big] \le R(\theta^\ast) \le \mathbb{E}\big[R(\hat\theta)\big] .
$$

So on average, training error ≤ the best achievable risk ≤ test error. The training error is biased low, and the only honest estimate of $$R(\hat\theta)$$ comes from data the model never saw ([[Train, Validation and Test Sets]]).

**How big is the gap?** Least squares gives an exact answer. Fit a linear model with $$d$$ parameters to $$n$$ points whose true function is linear, with noise variance $$\sigma^2$$, and measure the error on fresh noise at the same inputs. Then, on average,

$$
\text{train MSE} = \sigma^2\Big(1 - \frac{d}{n}\Big), \qquad \text{test MSE} = \sigma^2\Big(1 + \frac{d}{n}\Big), \qquad \text{gap} = \frac{2\sigma^2 d}{n}.
$$

The gap grows with the number of parameters (capacity) and shrinks with the amount of data, exactly the two levers in the intuition. With $$n = 20$$, $$d = 5$$ and $$\sigma^2 = 1$$: train 0.75, test 1.25. With $$d = n$$ the model interpolates: training error 0, test error $$2\sigma^2$$.

## The bias-variance decomposition

The gap says *that* test error exceeds training error. The decomposition says *where* test error comes from.

Imagine training the same model on many different training sets and looking at its predictions for one input. They can go wrong in two ways:

- **Bias**: the *average* of the predictions misses the true value. No single training set is to blame; the model itself is off.
- **Variance**: the predictions scatter, because each training set gives a different model. You never see this with one dataset, which is why it is easy to underestimate.

The **noise** in the test target itself is a third part, and no model can remove it. [Bias and variance by hand](#bias-and-variance-by-hand) computes all three for four predictions.

With squared loss the three parts add up exactly. Let $$y = f(x) + \varepsilon$$, where $$f$$ is the true function and the noise $$\varepsilon$$ has mean 0 and variance $$\sigma^2$$. Let $$\hat f_{\mathcal{D}}$$ be the model trained on a random dataset $$\mathcal{D}$$. The claim, at a fixed input $$x$$ and averaging over datasets and test noise:

$$
\mathbb{E}\big[(y - \hat f_{\mathcal{D}}(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat f_{\mathcal{D}}(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\big[\hat f_{\mathcal{D}}(x)\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}.
$$

The proof splits the error twice: first it separates the noise, then it compares the model with its own average over training sets. Both times the cross term averages to zero, so only the squares remain.

<details class="nb-more" markdown="1">
<summary markdown="span">Derivation, in two steps</summary>

Shorten $$f = f(x)$$, $$\hat f = \hat f_{\mathcal{D}}(x)$$ and $$\bar f = \mathbb{E}_{\mathcal{D}}[\hat f]$$, the average prediction over training sets. The test noise $$\varepsilon$$ is independent of the training set.

Step 1, split off the noise. Substitute $$y = f + \varepsilon$$ and expand the square:

$$
\mathbb{E}\big[(f + \varepsilon - \hat f)^2\big] = \mathbb{E}\big[(f - \hat f)^2\big] + 2\,\mathbb{E}\big[\varepsilon\,(f - \hat f)\big] + \mathbb{E}[\varepsilon^2].
$$

The middle term is $$2\,\mathbb{E}[\varepsilon]\,\mathbb{E}[f - \hat f] = 0$$ (independence, then $$\mathbb{E}[\varepsilon] = 0$$). The last term is $$\sigma^2$$.

Step 2, split the model error around the average prediction. Add and subtract $$\bar f$$:

$$
\mathbb{E}\big[(f - \hat f)^2\big] = \mathbb{E}\Big[\big((f - \bar f) + (\bar f - \hat f)\big)^2\Big]
$$

$$
= (f - \bar f)^2 + 2\,(f - \bar f)\,\mathbb{E}[\bar f - \hat f] + \mathbb{E}\big[(\bar f - \hat f)^2\big].
$$

$$f - \bar f$$ is a constant, and $$\mathbb{E}[\bar f - \hat f] = \bar f - \bar f = 0$$, so the cross term vanishes. What is left is $$(f - \bar f)^2$$, the bias squared, plus $$\mathbb{E}[(\hat f - \bar f)^2]$$, the variance. Averaging over $$x$$ as well gives the decomposition of the expected test MSE.

</details>

**What follows from it.** Bigger models lower bias and raise variance; the noise term is a floor no model can beat. The decomposition also shows why averaging helps: the mean of $$M$$ independently trained models keeps the bias and divides the variance by up to $$M$$ (less when the models are correlated).

Figure 1 fits polynomials to one dataset. Figure 2 repeats the experiment on many datasets and measures the terms of the decomposition directly: bias² falls with the degree, variance rises, and the expected test error, their sum plus the noise floor, traces a **U**.

<figure class="nb-fig">
<div class="nb-widget" data-widget="bias-variance" data-config='{"degree":3,"n":10,"noise":0.25}'></div>
<figcaption>Figure 2. Thirty datasets of ten points with the same inputs and fresh noise, each fitted with the chosen degree (thin blue), their average fit (orange) and the truth (green, dashed). Try it: at degree 1 the fits agree with each other but all miss the wave (bias); at degree 9 they are right on average but scatter wildly (variance). The right panel measures bias², variance and their sum plus σ², the expected test error, against degree: the U has its minimum around degree 3. Give each dataset more points and the variance curve drops, so a higher degree becomes affordable.</figcaption>
</figure>

## Bias and variance by hand

The true value at some input is $$f(x) = 3$$ and the noise variance is $$\sigma^2 = 0.25$$. Train the same model on four different datasets; it predicts $$2, 4, 3, 5$$ at that input.

- Mean prediction: $$(2 + 4 + 3 + 5)/4 = 3.5$$, so $$\text{bias}^2 = (3.5 - 3)^2 = 0.25$$.
- Variance: deviations $$-1.5, 0.5, -0.5, 1.5$$, so $$\operatorname{Var} = (2.25 + 0.25 + 0.25 + 2.25)/4 = 1.25$$.
- Expected test error: $$0.25 + 1.25 + 0.25 = 1.75$$.

Check directly: squared distances to the truth are $$1, 1, 0, 4$$, mean $$1.5$$, plus noise $$0.25$$ gives $$1.75$$. Here variance dominates, so averaging several such models (bagging) or regularizing would help more than a bigger model.

## How to fight overfitting

More data; a smaller or simpler model; [[Regularization]] (weight penalties, dropout, early stopping); averaging many models ([[Decision Trees and Ensembles|ensembles]] cut variance). Always choose among them with a validation set ([[Train, Validation and Test Sets]]), never with the test set. And check which side of the U you are on: high error on *both* training and validation data is underfitting, and more regularization will only make it worse.

The same knobs appear under other names:

- [[k-Nearest Neighbors]]: the number of neighbours is a capacity knob; small $$k$$ is high variance, large $$k$$ high bias.
- [[Decision Trees and Ensembles]]: deep trees overfit; random forests average many of them to cut variance.

## Beyond the U-curve

The U-curve is the classical picture, not a law. [[Neural Networks]] often have far more parameters than training examples, and yet they often generalize. Sometimes the test error even falls a second time as the model grows, once the model is large enough to fit the training data exactly. This is called **double descent**.

Linear regression with $$d$$ parameters and $$n$$ examples already shows the mechanism:

1. Past $$d = n$$ there are infinitely many parameter vectors that fit the training data exactly.
2. Gradient descent started from zero converges to the one with the smallest norm, that is, the one with the smallest weights overall.
3. As $$d$$ grows further, this smallest-norm solution can become smoother, and its test error can fall again.

So it matters which of the many solutions the optimizer picks. This tendency is called its **implicit bias**, and it is one proposed reason why large networks generalize better than parameter counts suggest.

Figure 3 measures the three pictures of this note on real data: the U-curve, its bias-variance decomposition, and double descent.

<figure class="nb-fig">
<img src="/assets/img/notebook/generalization-real-data.png" alt="Three panels. a: training and held-out mean squared error of regression trees predicting penguin body mass, against tree depth from 1 to 12; training error falls to zero while held-out error is lowest at depth 3 and then rises. b: for the same task, the expected test error of one tree, the error of the average of 200 trees, and the variance across training sets, against depth; the variance rises from 0.04 to 0.12 while the averaged model's error falls and then stays flat near 0.11. c: test classification error of minimum-norm least squares on random features of 150 digit images against the number of features on a log axis; the error falls to 0.16, rises to a sharp peak of 0.82 at 150 features, and falls again to 0.066 at 4,000 features." loading="lazy">
<figcaption>Figure 3. Generalization measured on real data. (a) Regression trees on penguins: training error falls with every level, held-out error is lowest at depth 3 and then climbs. (b) The two parts of that curve: bias falls first, variance rises later, and their sum (black) is the U. (c) Double descent on digit images: the error peaks where the model first fits the training data exactly (p = n = 150), then falls far below the bottom of the U. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0; Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI, CC BY 4.0, as bundled with scikit-learn. Figure drawn for this notebook.</span></figcaption>
</figure>

## Why networks that can memorize noise still generalize

**The experiment.** Zhang et al. (2017) replaced every training label of CIFAR-10 with a random class and trained the same networks with the same settings.

| Network (CIFAR-10, no augmentation or weight decay) | Parameters | Train accuracy | Test accuracy |
|---|---|---|---|
| Small Inception, true labels | 1,649,402 | 100% | 85.75% |
| Small Inception, random labels | 1,649,402 | 100% | 9.78% |
| MLP, one layer of 512, true labels | 1,209,866 | 100% | 50.51% |
| MLP, one layer of 512, random labels | 1,209,866 | 99.34% | 10.61% |

The networks memorized pure noise. So the same architecture and the same optimizer can end with a tiny gap or the largest possible one, and capacity alone cannot tell the two cases apart.

**Why the classical bounds say nothing here.** Classical theory limits how far the true error can lie above the training error. It does this by counting how many functions training could have chosen. Suppose the model must be one of $$M$$ functions listed before seeing the data, and the loss lies between 0 and 1. With probability at least $$1 - \delta$$, for whichever one training picks,

$$
R(\hat\theta) \le \hat{R}(\hat\theta) + \sqrt{\frac{\ln M + \ln(1/\delta)}{2n}} .
$$

More candidates mean more chances that one looks good by luck, so the square root grows with $$M$$. More data make luck less likely, so it shrinks with $$n$$. With $$M = 1{,}000$$ functions, $$n = 10{,}000$$ examples and $$\delta = 0.05$$ it is about 0.022: with 95% probability, the true error is at most about 2 percentage points above the training error.

Now put in the Inception above: 1,649,402 parameters of 32 bits give $$M = 2^{52{,}780{,}864}$$, and with $$n = 50{,}000$$ the square root is about 19. A bound of 19 on an error rate that cannot exceed 1 is **vacuous**: true but useless.

Refined measures of capacity hit the same wall. **VC dimension** is the largest number of points a model class can label in every possible way; **Rademacher complexity** is how well the class can fit random labels, and the experiment shows it is close to its maximum.

**What is missing: a preference.** These measures ask what a model *can* represent, not what training *tends to* return. A network can express wild functions, but among the many that fit the data, training usually finds a fairly simple one. Wilson (2025) calls this a **soft inductive bias**: keep every function available, and prefer the simple ones.

This view also gives bounds that work: replace $$\ln M$$ by the length of a compressed description of the trained network. A network that learned real structure compresses well; one that memorized noise does not. In this way Lotfi et al. (2022) guaranteed, with 95% confidence, an error of at most 58.2% on CIFAR-10, where guessing gives 90%. Their network was a small convolutional one with about 64,000 parameters, still more than its 50,000 training images. Spending 80% of the training set on choosing the preference first tightens the bound to 16.6%, but the authors warn that such a bound mostly shows how good that first step already was.

The same idea explains **benign overfitting**: a model may fit even its noisy points exactly and still predict well, if it absorbs the noise in ways that barely affect other inputs. This is not guaranteed: at the peak in Figure 3c, fitting the training data exactly ruins the model.

Where the preference comes from is still debated. The optimizer is one candidate, as in the minimum-norm example above. Another is **flat minima**, solutions whose loss barely changes when the weights are nudged. The evidence is mixed: Dinh et al. (2017) showed that rescaling the weights of a ReLU network can make a minimum arbitrarily sharp without changing its function, and Andriushchenko et al. (2023) found that sharpness does not correlate well with generalization in modern settings.

**Training time matters too.** Nakkiran et al. (2020) saw double descent over *epochs*: with noisy labels, the test error of a large network can fall, rise as the network starts to fit the noise, and fall again. **Grokking** is a more extreme delay. In Power et al. (2022), a small network learning division modulo 97 fitted its training half within about 1,000 steps, but validation accuracy became near perfect only after almost a million. Nanda et al. (2023) looked inside similar small networks trained with weight decay: the general rule forms gradually, and weight decay then removes the memorized solution. Weight decay is not required, though: the run above used none. Grokking is clearest on small artificial tasks, so it is no reason to train every model a thousand times longer. In practice: size and training error do not tell you whether a network generalizes; held-out data does.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">At some input the true value is $$f(x) = 3$$ and the noise variance is $$\sigma^2 = 0.5$$. Four training sets give predictions $$4, 4, 5, 3$$ there. Compute bias², variance and the expected test error.</summary>

The mean prediction is $$4$$, so $$\text{bias}^2 = (4 - 3)^2 = 1$$. The deviations are $$0, 0, 1, -1$$, so the variance is $$2/4 = 0.5$$. Expected test error $$= 1 + 0.5 + 0.5 = 2$$; directly, the squared errors $$1, 1, 4, 0$$ average to $$1.5$$, plus the noise $$0.5$$. Bias dominates here, so a more flexible model would help more than averaging.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is the training error of a fitted model an optimistic estimate of its error on new data?</summary>

The parameters $$\hat\theta$$ were chosen because they score well on these particular points, noise included. For a parameter fixed in advance the training error would be unbiased, but $$\hat R(\hat\theta) \le \hat R(\theta^\ast)$$, and on average that sits at or below $$R(\theta^\ast) \le R(\hat\theta)$$ (see [The generalization gap](#the-generalization-gap)). Only data the model never saw gives an honest estimate.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model has high error on both the training and the validation set. A colleague suggests stronger weight decay. Is that a good idea?</summary>

No. High error on both sets means underfitting (high bias), and regularization limits capacity further, so it will make things worse. Use a more flexible model or better features; regularize when training error is low but validation error is high.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bagging averages many deep trees, each trained on a different resample of the data. Which term of the bias-variance decomposition does it reduce, and why would it do little for depth-1 stumps?</summary>

It reduces variance: the average of many fits keeps their common bias and cancels part of their scatter. Deep trees are low bias and high variance, so they gain a lot (Figure 3b halves their error). Stumps are high bias and low variance, and averaging leaves the bias untouched.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You fit a correct linear model with $$d = 10$$ parameters by least squares. Roughly how many training points do you need for the expected test MSE to be within 10% of the noise level $$\sigma^2$$?</summary>

Test MSE is $$\sigma^2(1 + d/n)$$, so you need $$d/n \le 0.1$$, that is $$n \ge 100$$. At that size the training MSE is $$0.9\,\sigma^2$$ and the gap $$2\sigma^2 d/n = 0.2\,\sigma^2$$.

</details>

## Learn more

- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 2, section 2.2 "Assessing Model Accuracy" (including the bias-variance trade-off).
- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): the chapter on generalization (bias-variance tradeoff, double descent and sample complexity bounds).
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 5, section 5.2 "Capacity, Overfitting and Underfitting" and 5.4 on bias and variance.
- [CS229 machine learning tips and tricks cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-machine-learning-tips-and-tricks): underfitting vs overfitting at a glance.
- [Zhang et al., Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530): the random-label experiment.
- [Wilson, Deep Learning is Not So Mysterious or Different](https://arxiv.org/abs/2503.02113): a readable 2025 argument that soft inductive biases explain benign overfitting and double descent, with simple linear examples.
- [Nakkiran et al., Deep Double Descent](https://arxiv.org/abs/1912.02292): double descent in model size, training time and data size.
- [Power et al., Grokking](https://arxiv.org/abs/2201.02177) and [Nanda et al., Progress measures for grokking](https://arxiv.org/abs/2301.05217): the delay, and what happens inside the network during it.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Figure 3: all the numbers.** Generalization measured on real data.

(a) Regression trees predicting a penguin's body mass from its bill length, bill depth and flipper length, averaged over 50 random half-and-half splits of 333 birds. Training MSE falls with every level and reaches 0.001 kg² at depth 12; held-out MSE is lowest at depth 3 (0.161) and climbs back to 0.232.

(b) The decomposition, measured. A fixed test set of 111 birds; 200 training sets of 111 drawn from the other 222. The variance of the trees' predictions across training sets grows from 0.041 at depth 1 to 0.118 at depth 12. The average of the 200 trees has almost no variance left, so its error estimates bias² + noise: it drops from 0.193 to about 0.11 and stays there. The black curve, one tree's test MSE, is the sum of the two, and its U comes from bias falling first and variance rising later. Averaging deep trees halves their error (0.228 to 0.110), the idea behind bagging and random forests.

(c) Double descent. Minimum-norm least squares on p random ReLU features of 150 digit images, tested on the other 1,647 (mean over 10 random feature sets). The classical U bottoms out at 0.16 near p = 80 and peaks at 0.82 at p = n = 150, where the training data are first fitted exactly. Past that point the error falls again, to 0.066 at p = 4,000, far below the bottom of the U.

</div>
