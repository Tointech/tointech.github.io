---
title: Overfitting and Generalization
updated: 2027-01-02
order: 3
tags: [foundations]
aliases: [Overfitting, Bias-Variance Tradeoff]
---

> **Why it matters.** It is easy to make a model that gets its training examples right. What we want is a low error on new data, and the two can move in opposite directions: the training error falls while the error on new data rises. This note explains why. It tells you when to make a model bigger, when to hold it back, and why you must keep some examples aside to check it.

**Builds on:** [[What Is Machine Learning]] · [[Loss Functions]] · [[Expectation and Variance]]<br>**Leads to:** [[Regularization]] · [[Train, Validation and Test Sets]] · [[Decision Trees and Ensembles]] · [[Neural Networks]]
{: .nb-path}

## Memorizing versus learning

A student who memorizes past exam answers word for word scores 100% on those papers and fails a fresh exam: that is **overfitting**. A student who learned only "the answer is usually C" does badly on both: **underfitting**. What we want lies between the two: a model that learns the pattern that will show up again in new data, but not the **noise**, the accidents that belong only to these examples.

Where a model ends up depends on two things:

- **Bias**: the error from the model being too simple to express the truth (a line cannot draw a wave).
- **Variance**: the error from the model being so flexible that it changes a lot when the training set changes (it fits each dataset's noise).

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"degree":3,"test":true}'></div>
<figcaption>Figure 1. The orange points are ten samples of the wave sin(2πx), each moved up or down by random noise. The blue curve is the polynomial that fits them with the smallest squared error. Its degree is the highest power of x it may use: degree 1 is a straight line a + bx, degree 3 adds x² and x³. The hollow green circles are 30 fresh points from the same noisy wave, held out from the fit. Try it: at degree 1 the line cannot follow the wave (high bias); degree 3 follows it closely; degree 9 passes through every training point and wiggles between them, so its held-out error jumps. The right panel tracks both errors against degree: train error only ever goes down. At degree 9, drag one point a little and watch how much the whole curve changes: that sensitivity is variance.</figcaption>
</figure>

Here are the errors in the figure as numbers. MSE is the mean squared error, the squared distance between prediction and target averaged over the points. As the degree goes $$1 \to 3 \to 9$$, the MSE on the ten training points falls $$0.250 \to 0.059 \to 0.000$$. The MSE on the 30 held-out points first falls and then rises, $$0.27 \to 0.07 \to 0.51$$. At degree 9 the curve has ten coefficients for ten points, which is enough to hit every point exactly.

## The generalization gap

Let $$\theta$$ stand for the parameters of a model, the numbers that training adjusts. Write $$R(\theta)$$ for its true risk, the expected loss on new data, and $$\hat{R}(\theta)$$ for its training error, the average loss on the $$n$$ training examples ([[What Is Machine Learning]]). Training returns the parameters with the lowest training error; call them $$\hat\theta$$. The **generalization gap** is how much worse this trained model does on new data than on its training data:

$$
\text{gap} = R(\hat\theta) - \hat{R}(\hat\theta).
$$

**Why training error is optimistic.** For a *fixed* $$\theta$$, chosen before looking at the data, $$\hat{R}(\theta)$$ is an average of $$n$$ independent losses, so its expectation is exactly $$R(\theta)$$. Call such an estimate honest: it is sometimes too high and sometimes too low, but right on average. The trouble is that $$\hat\theta$$ is not fixed. It was picked *because* it scores well on these particular points, including their noise.

To see the effect, compare $$\hat\theta$$ with $$\theta^\ast$$, the best parameter for the true risk. $$\theta^\ast$$ does not depend on the training data.

1. On the training data, $$\hat\theta$$ scores at least as well as $$\theta^\ast$$, because training picked the lowest training error: $$\hat{R}(\hat\theta) \le \hat{R}(\theta^\ast)$$.
2. $$\theta^\ast$$ is fixed, so on average its training error is honest: $$\mathbb{E}\big[\hat{R}(\theta^\ast)\big] = R(\theta^\ast)$$.
3. On new data, nothing beats $$\theta^\ast$$: $$R(\theta^\ast) \le R(\hat\theta)$$.

Average over training sets and put the three together:

$$
\mathbb{E}\big[\hat{R}(\hat\theta)\big] \le R(\theta^\ast) \le \mathbb{E}\big[R(\hat\theta)\big] .
$$

In words: on average, the training error of the trained model is at most the best achievable risk, and its true risk is at least that. So the training error is too low on average, and the only honest estimate of $$R(\hat\theta)$$ comes from data the model never saw ([[Train, Validation and Test Sets]]).

**How big is the gap?** For a linear model fitted by least squares (smallest squared error), there is an exact answer. The model has $$d$$ parameters and is trained on $$n$$ points, with $$d \le n$$. Each target is the output of some true linear function plus random noise with variance $$\sigma^2$$. For the test, take the same $$n$$ inputs but draw new noise for the targets. Then, on average,

$$
\text{train MSE} = \sigma^2\Big(1 - \frac{d}{n}\Big), \qquad \text{test MSE} = \sigma^2\Big(1 + \frac{d}{n}\Big), \qquad \text{gap} = \frac{2\sigma^2 d}{n}.
$$

The fraction $$d/n$$ decides everything. More parameters make the gap larger, and more data make it smaller. With $$n = 20$$ points, $$d = 5$$ parameters and $$\sigma^2 = 1$$, $$d/n = 0.25$$, so the training MSE is $$1 - 0.25 = 0.75$$, the test MSE is $$1 + 0.25 = 1.25$$ and the gap is 0.5. With $$d = n$$ the model passes through every training point: its training error is 0 and its test error is $$2\sigma^2$$. How many different functions a model can fit is called its **capacity**. Here it is measured by the number of parameters.

## The bias-variance decomposition

The gap says *that* test error exceeds training error. The decomposition says *where* test error comes from.

Imagine training the same model on many different training sets and looking at its predictions for one input. They can go wrong in two ways:

- **Bias**: the *average* of the predictions misses the true value. No single training set is to blame; the model itself is off.
- **Variance**: the predictions scatter, because each training set gives a different model. With only one dataset you train only one model, so you never see this scatter.

The **noise** in the test target itself is a third part, and no model can remove it. [Bias and variance by hand](#bias-and-variance-by-hand) computes all three for four predictions.

With squared loss the three parts add up exactly. Let $$y = f(x) + \varepsilon$$, where $$f$$ is the true function and the noise $$\varepsilon$$ has mean 0 and variance $$\sigma^2$$. Let $$\hat f_{\mathcal{D}}$$ be the model trained on a random dataset $$\mathcal{D}$$. Fix one input $$x$$ and average the squared error over many training sets and many draws of the test noise. The result is the sum of three terms: how far the average prediction is from the truth, squared; how much the predictions scatter; and the noise:

$$
\mathbb{E}\big[(y - \hat f_{\mathcal{D}}(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat f_{\mathcal{D}}(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\big[\hat f_{\mathcal{D}}(x)\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}.
$$

The proof splits the error twice: first it separates the noise, then it compares the model with its own average over training sets. Expanding $$(a + b)^2 = a^2 + 2ab + b^2$$ each time gives a middle term $$2ab$$, the cross term. Both times it averages to zero, so only the squares remain.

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

**What follows from it.** A bigger model can come closer to the true function, so it usually has lower bias. It also follows the noise of its training set more closely, so it usually has higher variance. No model can have an expected error below the noise term. The decomposition also shows why averaging helps. Train $$M$$ models on independent datasets and average their predictions. The average prediction stays where it was, so the bias does not change, but the variance is divided by $$M$$. If the models tend to make the same errors, because they share training data, for example, the variance falls by less.

Figure 1 fits polynomials to one dataset. Figure 2 repeats the experiment on many datasets and measures the terms of the decomposition directly: bias² falls with the degree, variance rises, and the expected test error, their sum plus the noise floor, traces a **U**.

<figure class="nb-fig">
<div class="nb-widget" data-widget="bias-variance" data-config='{"degree":3,"n":10,"noise":0.25}'></div>
<figcaption>Figure 2. Thirty datasets of ten points, drawn from the same wave as in Figure 1. The inputs x are the same each time, only the noise (variance σ²) is new. Each dataset is fitted with the chosen degree (thin blue), their average fit (orange) and the truth (green, dashed). Try it: at degree 1 the fits agree with each other but all miss the wave (bias); at degree 9 they are right on average but scatter wildly (variance). The right panel measures bias², variance and their sum plus σ², the expected test error, against degree: the U has its minimum around degree 3. Give each dataset more points and the variance curve drops, so a higher degree can be used before the error starts to rise.</figcaption>
</figure>

## Bias and variance by hand

The true value at some input is $$f(x) = 3$$ and the noise variance is $$\sigma^2 = 0.25$$. Train the same model on four different datasets; it predicts $$2, 4, 3, 5$$ at that input.

- Mean prediction: $$(2 + 4 + 3 + 5)/4 = 3.5$$, so $$\text{bias}^2 = (3.5 - 3)^2 = 0.25$$.
- Variance: the predictions deviate from this mean by $$-1.5, 0.5, -0.5, 1.5$$. Square and average: $$\operatorname{Var} = (2.25 + 0.25 + 0.25 + 2.25)/4 = 1.25$$.
- Expected test error: bias² plus variance plus noise, $$0.25 + 1.25 + 0.25 = 1.75$$.

Check it directly. The predictions $$2, 4, 3, 5$$ miss the true value 3 by $$-1, 1, 0, 2$$. The squares $$1, 1, 0, 4$$ average to $$1.5$$, and adding the noise $$0.25$$ gives $$1.75$$ again. The variance, 1.25, is the largest of the three parts. So averaging several such models, or holding the model back with [[Regularization]], would help more than a bigger model, which mainly lowers bias.

## How to fight overfitting

There are four main ways:

- **Use more data.** The noise of single examples then averages out.
- **Use a smaller or simpler model**, which has less room to follow the noise.
- **Use [[Regularization]]**, which keeps the model but limits it. Examples are a penalty for large weights, dropout (switching off random parts of a network during training) and early stopping (ending the training before the model starts to fit the noise).
- **Average many models.** This is called an ensemble ([[Decision Trees and Ensembles]]) and lowers the variance.

To choose among them, compare the results on a **validation set**, examples kept out of training for this purpose. Keep a second set, the **test set**, untouched for the final measurement ([[Train, Validation and Test Sets]]). First check which problem you have. A high error on *both* the training and the validation data means underfitting, the left side of the U in Figure 2, and more regularization will only make it worse.

Many models have one setting that controls their capacity, as the degree does for polynomials:

- [[k-Nearest Neighbors]] predicts the average of the $$k$$ most similar training examples. With $$k = 1$$ it copies one example, noise included, so its variance is high. With a very large $$k$$ it averages over examples that are not similar at all, so its bias is high.
- [[Decision Trees and Ensembles]]: a decision tree asks a series of yes/no questions. A deep tree asks so many that it can single out every training example, and it overfits. A random forest averages many such trees to lower the variance.

## Beyond the U-curve

The U-curve is common, but the error does not always follow it. [[Neural Networks]], flexible models that stack many simple units in layers, often have far more parameters than training examples, and yet they often do well on new data. Sometimes the test error even falls a second time as the model grows, once the model is large enough to fit the training data exactly. This is called **double descent**.

Linear regression with $$d$$ parameters and $$n$$ examples already shows the mechanism:

1. When $$d$$ is larger than $$n$$, there are more unknowns than equations. Infinitely many parameter vectors then fit the training data exactly. For example, one point leaves infinitely many straight lines through it.
2. Gradient descent, the usual training method, changes the parameters in small steps. Started from zero, it ends at the exact fit with the smallest norm, that is, the shortest parameter vector.
3. As $$d$$ grows further, there are more exact fits to choose from, so the shortest one can get even shorter. Small weights tend to mean a function without extreme swings between the training points, and the test error can fall again.

So it matters which of the many solutions the training method ends at. Its tendency to end at a certain kind of solution is called its **implicit bias**, and it is one proposed reason why large networks do better on new data than one would expect from their number of parameters.

Figure 3 measures the three pictures of this note on real data: the U-curve, its bias-variance decomposition, and double descent.

<figure class="nb-fig">
<img src="/assets/img/notebook/generalization-real-data.png" alt="Three panels. a: training and held-out mean squared error of regression trees predicting penguin body mass, against tree depth from 1 to 12; training error falls to zero while held-out error is lowest at depth 3 and then rises. b: for the same task, the expected test error of one tree, the error of the average of 200 trees, and the variance across training sets, against depth; the variance rises from 0.04 to 0.12 while the averaged model's error falls and then stays flat near 0.11. c: test classification error of minimum-norm least squares on random features of 150 digit images against the number of features on a log axis; the error falls to 0.16, rises to a sharp peak of 0.82 at 150 features, and falls again to 0.066 at 4,000 features." loading="lazy">
<figcaption>Figure 3. Generalization measured on real data. (a) Regression trees, decision trees that predict a number, guess the body mass of penguins. The depth is how many questions in a row the tree may ask. Training error falls with every level, held-out error is lowest at depth 3 and then climbs. (b) The two parts of that curve: bias falls first, variance rises later, and their sum (black) is the U. (c) Double descent for a linear model with p parameters that recognizes digits, trained on n = 150 images: the error peaks where the model first fits the training data exactly (p = 150), then falls far below the bottom of the U. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0; Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI, CC BY 4.0, as bundled with scikit-learn. Figure drawn for this notebook.</span></figcaption>
</figure>

## Why networks that can memorize noise still generalize

**The experiment.** CIFAR-10 is a set of small colour photos in 10 classes such as cat, truck and ship, with 50,000 training images. Zhang et al. (2017) replaced every training label by a random class, so that there was nothing left to learn, and trained the same networks with the same settings. In the table, Inception is a network made for images, and the MLP (multilayer perceptron) is a plain one with a single layer of 512 units. "No augmentation or weight decay" means that they did not add altered copies of the images and did not penalize large weights.

| Network (CIFAR-10, no augmentation or weight decay) | Parameters | Train accuracy | Test accuracy |
|---|---|---|---|
| Small Inception, true labels | 1,649,402 | 100% | 85.75% |
| Small Inception, random labels | 1,649,402 | 100% | 9.78% |
| MLP, one layer of 512, true labels | 1,209,866 | 100% | 50.51% |
| MLP, one layer of 512, random labels | 1,209,866 | 99.34% | 10.61% |

With random labels the networks still got 99% to 100% of the training images "right", so they memorized pure noise. On the test images they were right about 10% of the time, which is what guessing among 10 classes gives. Compare the two Inception rows: the same network with the same training method ends with a gap of 14 percentage points in one case and 90 in the other. Its capacity is the same in both, so capacity alone cannot explain the difference.

**Why the classical bounds say nothing here.** Classical theory limits how far the true error can lie above the training error. It does this by counting how many functions training could have chosen. Suppose the model must be one of $$M$$ functions listed before seeing the data, and the loss lies between 0 and 1. With probability at least $$1 - \delta$$, for whichever one training picks,

$$
R(\hat\theta) \le \hat{R}(\hat\theta) + \sqrt{\frac{\ln M + \ln(1/\delta)}{2n}} .
$$

More candidates mean more chances that one looks good by luck, so the square root grows with $$M$$. More data make luck less likely, so it shrinks with $$n$$. Here $$\delta$$ is the chance we accept of being wrong. With $$M = 1{,}000$$ functions, $$n = 10{,}000$$ examples and $$\delta = 0.05$$ it is $$\sqrt{(6.91 + 3.00)/20{,}000} \approx 0.022$$: with 95% probability, the true error is at most about 2 percentage points above the training error.

Now put in the Inception above: each of its 1,649,402 parameters is stored in 32 bits, so the whole network is $$1{,}649{,}402 \cdot 32 = 52{,}780{,}864$$ bits. Each bit is 0 or 1, so there are $$M = 2^{52{,}780{,}864}$$ possible networks. With $$n = 50{,}000$$ training images the square root is about 19. A bound of 19 on an error rate that cannot exceed 1 is **vacuous**: true but useless.

Two better-known measures of capacity do not help here either. The **VC dimension** is the largest number of points for which a family of models can produce every possible labelling. The **Rademacher complexity** is how well the family can fit random labels. The experiment showed that these networks fit random labels almost perfectly, so this measure is close to its maximum, and its bound is again useless.

**What is missing: a preference.** These measures ask what a model *can* represent, not what training *tends to* return. A network can express wild functions, but among the many that fit the data, training usually finds a fairly simple one. Wilson (2025) calls this a **soft inductive bias**: keep every function available, and prefer the simple ones.

This view also gives bounds that say something. Above, $$\ln M$$ grew with the number of bits needed to write down any network at all. Replace it by the number of bits needed to write down the network that training really found, after compressing it like a zip file. A network that learned a simple pattern can be compressed to few bits; one that memorized random labels cannot, because random labels have no shorter description. In this way Lotfi et al. (2022) guaranteed, with 95% confidence, an error of at most 58.2% on CIFAR-10, where guessing gives 90%. Their network was a small convolutional one, the usual kind for images ([[CNN]]), with about 64,000 parameters, still more than its 50,000 training images. They also tried training on 80% of the images first and then counting only the bits needed to describe the change from that starting point. This lowers the guaranteed error to 16.6%, but the authors warn that such a bound mostly shows how good the starting point already was.

The same idea explains **benign overfitting**: a model may fit even its noisy points exactly and still predict well, if it absorbs the noise in ways that barely affect other inputs. This is not guaranteed: at the peak in Figure 3c the model also fits the training data exactly, and it gets 82% of the test images wrong.

Where the preference comes from is still debated. The optimizer is one candidate, as in the minimum-norm example above. Another is **flat minima**, solutions whose loss barely changes when the weights are nudged. The evidence is mixed: Dinh et al. (2017) showed that in a common type of network (with the ReLU function, see [[Activation Functions]]) you can double the weights of one layer and halve those of the next without changing any prediction, yet the loss then reacts more strongly to small changes of the weights. So the same function can sit in a flat or a sharp minimum. Andriushchenko et al. (2023) measured sharpness, the opposite of flatness, on large modern networks and found that it does not reliably tell which of them do better on new data.

**Training time matters too.** Nakkiran et al. (2020) saw double descent over *epochs*, that is, over passes through the training data: with some labels wrong, the test error of a large network can fall, rise as the network starts to fit the noise, and fall again. **Grokking** is a more extreme delay. In Power et al. (2022), a small network learned to divide numbers modulo 97 (arithmetic in which the count starts again at 0 after 96). It saw half of all possible questions in training and was tested on the other half, the validation set. It fitted its training half within about 1,000 steps, but validation accuracy became near perfect only after almost a million. Nanda et al. (2023) looked inside similar small networks trained with weight decay, a constant pull of all weights toward zero. The weights that compute the general rule form gradually, and weight decay then removes the ones that had stored single answers. Weight decay is not required, though: the run of Power et al. above used none. Grokking is clearest on small artificial tasks, so it is no reason to train every model a thousand times longer. In practice, neither the size of a network nor its training error tells you whether it will do well on new data. To find out, test it on data held out from training.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">At some input the true value is $$f(x) = 3$$ and the noise variance is $$\sigma^2 = 0.5$$. Four training sets give predictions $$4, 4, 5, 3$$ there. Compute bias², variance and the expected test error.</summary>

The mean prediction is $$(4 + 4 + 5 + 3)/4 = 4$$, so $$\text{bias}^2 = (4 - 3)^2 = 1$$. The predictions deviate from 4 by $$0, 0, 1, -1$$, so the variance is $$(0 + 0 + 1 + 1)/4 = 0.5$$. The expected test error is bias² + variance + noise $$= 1 + 0.5 + 0.5 = 2$$. Check: the squared distances to the true value 3 are $$1, 1, 4, 0$$, their average is $$1.5$$, and the noise adds $$0.5$$. The bias is the largest part here, so a more flexible model would help more than averaging.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is the training error of a fitted model an optimistic estimate of its error on new data?</summary>

The parameters $$\hat\theta$$ were chosen because they score well on these particular points, noise included. For a parameter fixed in advance the training error would be unbiased, but $$\hat\theta$$ was picked afterwards. Let $$\theta^\ast$$ be the parameter with the lowest true risk. Then $$\hat R(\hat\theta) \le \hat R(\theta^\ast)$$, because training picked the lowest training error, and on average $$\hat R(\theta^\ast)$$ equals $$R(\theta^\ast)$$, which is at most $$R(\hat\theta)$$ (see [The generalization gap](#the-generalization-gap)). Only data the model never saw gives an honest estimate.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model has high error on both the training and the validation set. A colleague suggests stronger weight decay, a penalty that keeps the weights small. Is that a good idea?</summary>

No. High error on both sets means underfitting (high bias), and regularization limits capacity further, so it will make things worse. Use a more flexible model or better features; regularize when training error is low but validation error is high.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bagging averages many deep trees, each trained on a different random sample drawn from the same training data. Which term of the bias-variance decomposition does it reduce, and why would it do little for stumps, trees that ask only one question?</summary>

It reduces variance: the average of many fits keeps their common bias and cancels part of their scatter. Deep trees are low bias and high variance, so they gain a lot: in Figure 3b, averaging 200 deep trees cuts the error from 0.228 to 0.110. Stumps are high bias and low variance, and averaging leaves the bias untouched.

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

(c) Double descent. Each of 150 digit images is turned into p new numbers by random, untrained formulas (random ReLU features). A linear model on these numbers is fitted by least squares, and when several exact fits exist, the one with the smallest norm is taken. It is tested on the other 1,647 (mean over 10 random feature sets). The classical U bottoms out at 0.16 near p = 80 and peaks at 0.82 at p = n = 150, where the training data are first fitted exactly. Past that point the error falls again, to 0.066 at p = 4,000, far below the bottom of the U.

</div>
