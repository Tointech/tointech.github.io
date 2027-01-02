---
title: Train, Validation and Test Sets
updated: 2027-01-02
order: 5
tags: [foundations, evaluation]
aliases: [Cross-Validation]
---

> **Why it matters.** A model usually does better on the examples it was trained on than on new ones, so its training error is too optimistic. To find out how good it really is, we test it on examples kept out of training. We also use kept-out examples to choose between models, and these must be different ones, because a choice made on a set of examples makes the score on that set too optimistic as well.

**Builds on:** [[Overfitting and Generalization]] · [[Regularization]]<br>**Leads to:** [[Evaluation Metrics]] · [[k-Nearest Neighbors]] · [[Decision Trees and Ensembles]] · [[Stochastic Gradient Descent]] · [[Data Quality]] · [[Distribution Shift]] · [[Hyperparameter Tuning]] · [[Experiments and Statistics]]
{: .nb-path}

## Three questions, three datasets

Building a model involves three different questions, and each needs its own data.

1. **What are the parameters?** These are the numbers inside the model, written $$\theta$$, such as the weights of a linear model. Training finds them by minimizing the loss on the **training set**.
2. **Which model?** Training does not choose everything. You also have to set the degree of a polynomial, the strength $$\lambda$$ of the penalty in [[Regularization]], the number $$k$$ of neighbours in [[k-Nearest Neighbors]], or how long to train. Every such setting is called a **hyperparameter**. You train one model per candidate setting and compare them by their error on a second set of examples, the **validation set** (also called a development or dev set).
3. **How good is the final model?** You report its error on a **test set** that played no part in any decision.

Why not reuse data? [[Overfitting and Generalization]] showed that the training error is too low on average, because the parameters were chosen to fit those very points. The same happens when you choose hyperparameters on the validation set. If you try 50 settings and keep the one with the best validation score, that score is too optimistic as well: the winner won partly by luck on those particular validation points. So the validation score is fine for *ranking* candidates but not for *reporting*. The test set, used once at the very end, is the only one of the three whose score is right on average for new data, neither too high nor too low (an **unbiased** estimate).

This holds only while the test set plays no part in your decisions. Each time you look at its score and then change something, you have used it for a choice, and its score becomes a little too optimistic too.

## How big the winner's curse is

The score of the winner is too good because it was picked for being good. This effect is called the **winner's curse**. Here is how large it can be. Suppose you compare 20 settings that are in truth equally good: each gives a model that gets 80% of new examples right (its **accuracy** is $$p = 0.80$$). You measure each one on $$n = 500$$ validation examples. Each example is either right (1) or wrong (0), like a coin that lands on "right" 80% of the time, and the measured accuracy is the average of these 500 results. By [[Expectation and Variance]], its standard deviation is

$$
\sqrt{\frac{p(1 - p)}{n}} = \sqrt{\frac{0.8 \times 0.2}{500}} = 0.018 .
$$

The best of 20 independent draws from a normal distribution lies on average about $$1.87$$ standard deviations above the mean. So the winner shows a validation accuracy of about $$0.80 + 1.87 \times 0.018 \approx 0.833$$. That looks 3 percentage points better than the others, but on new data it is no better than any of them. (Real candidates are scored on the same validation examples. An unusually hard example lowers all their scores at once, so they differ less by luck, and the effect is smaller than for independent draws. Figure 2b measures it.)

The general statement is about errors, where the winner is the lowest. Let $$m$$ run over the candidate models, and let $$\widehat{\text{err}}_{\text{val}}(m)$$ be the measured validation error of model $$m$$. Then

$$
\mathbb{E}\Big[\min_{m} \widehat{\text{err}}_{\text{val}}(m)\Big] \le \min_m \mathbb{E}\big[\widehat{\text{err}}_{\text{val}}(m)\big] .
$$

In words: the lowest of several noisy measurements is, on average, below the true error of the best model. The gap grows with the number of candidates and shrinks with the size of the validation set.

## How big the test set must be

The same formula tells you how many test examples you need. The standard deviation of a measured average is also called its **standard error**. For a classifier with true accuracy 0.9 measured on $$n$$ test examples it is $$\sqrt{0.9 \times 0.1 / n}$$. In about 95% of cases the measured value lies within 1.96 standard errors of the true one (the 95% interval):

- $$n = 1{,}000$$: the standard error is $$0.0095$$, so the interval is about $$\pm 1.96 \times 0.0095 = \pm 0.019$$, or 1.9 percentage points.
- $$n = 10{,}000$$: the standard error is $$0.003$$, so the interval is about $$\pm 0.6$$ points.

So suppose two models are measured on two different samples of a thousand examples each, and one is a single point ahead. That difference is smaller than the error of either measurement, so it may be pure luck. If both are measured on the *same* test set, smaller differences can be detected. The examples that both get right, or both get wrong, say nothing about which model is better. Only the examples where exactly one of them is right count, and **McNemar's test** checks whether one model wins clearly more of these than the other ([[Experiments and Statistics#McNemars test|McNemar's test]]). Even then, an improvement of half a point on a small benchmark, which papers sometimes report as progress, is often within the range of luck: with 1,000 examples it is a difference of 5 answers.

## Typical splits

With many examples (tens of thousands or more), a single random split is enough, because each part is then large enough to give a precise score. A common default is 80/10/10 (train/validation/test) or 70/15/15. The proportions matter less than the absolute sizes: the validation and test sets need enough examples for the standard errors above to be small, and everything else goes to training. With a million examples, 1% each for validation and test (10,000 examples) gives the interval of $$\pm 0.6$$ points from above, and the other 98% can go to training. Splits like this are usual in deep learning, where datasets are large.

With little data, a fixed split has two problems. The examples held out are missing from training, and the score is imprecise. On a validation set of 20 examples, a single answer changes the accuracy by 5 points, so which 20 you happened to hold out can decide which model wins. Cross-validation, the next section, reduces both problems by using every example for training and for validation in turn. It costs more computing time.

## k-fold cross-validation

Split the data that is not the test set into $$k$$ equal **folds**. Run $$k$$ times: in run $$j$$, train on all folds except fold $$j$$ and compute the validation error $$E_j$$ on fold $$j$$. The cross-validation score is the average

$$
\mathrm{CV}_{(k)} = \frac{1}{k} \sum_{j=1}^{k} E_j .
$$

Every example is used for validation exactly once and for training $$k - 1$$ times.

<figure class="nb-fig">
<svg viewBox="0 0 560 230" width="560" role="img" aria-label="Five-fold cross-validation: five runs, each holding out a different fifth of the training data, plus a separate test set">
<text class="tb" x="96" y="20">training + validation data (split into 5 folds)</text>
<text class="tb tc" x="512" y="20">test</text>
<text class="t" x="10" y="51">run 1</text>
<rect class="f2" x="96" y="34" width="70" height="24" fill-opacity="0.85"/>
<rect class="f1" x="170" y="34" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="244" y="34" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="318" y="34" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="392" y="34" width="70" height="24" fill-opacity="0.35"/>
<text class="ts" x="131" y="50" text-anchor="middle">val</text>
<text class="t" x="10" y="83">run 2</text>
<rect class="f1" x="96" y="66" width="70" height="24" fill-opacity="0.35"/>
<rect class="f2" x="170" y="66" width="70" height="24" fill-opacity="0.85"/>
<rect class="f1" x="244" y="66" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="318" y="66" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="392" y="66" width="70" height="24" fill-opacity="0.35"/>
<text class="ts" x="205" y="82" text-anchor="middle">val</text>
<text class="t" x="10" y="115">run 3</text>
<rect class="f1" x="96" y="98" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="170" y="98" width="70" height="24" fill-opacity="0.35"/>
<rect class="f2" x="244" y="98" width="70" height="24" fill-opacity="0.85"/>
<rect class="f1" x="318" y="98" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="392" y="98" width="70" height="24" fill-opacity="0.35"/>
<text class="ts" x="279" y="114" text-anchor="middle">val</text>
<text class="t" x="10" y="147">run 4</text>
<rect class="f1" x="96" y="130" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="170" y="130" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="244" y="130" width="70" height="24" fill-opacity="0.35"/>
<rect class="f2" x="318" y="130" width="70" height="24" fill-opacity="0.85"/>
<rect class="f1" x="392" y="130" width="70" height="24" fill-opacity="0.35"/>
<text class="ts" x="353" y="146" text-anchor="middle">val</text>
<text class="t" x="10" y="179">run 5</text>
<rect class="f1" x="96" y="162" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="170" y="162" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="244" y="162" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="318" y="162" width="70" height="24" fill-opacity="0.35"/>
<rect class="f2" x="392" y="162" width="70" height="24" fill-opacity="0.85"/>
<text class="ts" x="427" y="178" text-anchor="middle">val</text>
<rect class="f3" x="484" y="34" width="56" height="152" fill-opacity="0.6"/>
<text class="ts tc" x="512" y="114">touch</text>
<text class="ts tc" x="512" y="128">once</text>
<rect class="f1" x="96" y="204" width="14" height="12" fill-opacity="0.35"/><text class="ts" x="115" y="214">fit θ</text>
<rect class="f2" x="170" y="204" width="14" height="12" fill-opacity="0.85"/><text class="ts" x="189" y="214">score this fold</text>
<text class="ts" x="300" y="214">CV score = mean of the 5 fold scores</text>
</svg>
<figcaption>Figure 1. Five-fold cross-validation. Each run trains on four folds (blue) and scores the fifth (orange); the CV score averages the five scores. The test set (green) sits outside the loop and is used once, after every choice has been made.</figcaption>
</figure>

Once CV has chosen the hyperparameters, you **refit on all the non-test data** with those settings. The $$k$$ models trained inside the loop are thrown away. They were needed only to compute the scores.

**Choosing k.** Two things change with $$k$$: how much data each fold's model is trained on, and how many models you have to train.

- **Small $$k$$.** Each fold's model is trained on a fraction $$(k-1)/k$$ of the data, for example 80% at $$k = 5$$. With less data it is usually slightly worse than the final model, which is trained on all of it. The CV error is therefore a little too high, and the more so the smaller $$k$$ is.
- **$$k = n$$.** This is **leave-one-out** cross-validation (LOOCV). It trains on all $$n$$ points but one each time, so its models are almost as good as the final one and the error is almost right on average. But you have to train $$n$$ models.
- **$$k = 5$$ or $$k = 10$$** is the usual compromise: 80% or 90% of the data for each model, and only 5 or 10 models to train.

It is often said that the LOOCV score also varies a lot from one dataset to the next. The argument is that its $$n$$ models are trained on almost the same data, so they make similar errors, and averaging similar errors removes little noise. That can happen when the model is unstable, meaning that removing one example changes it a lot. It is not a general rule: for least squares, LOOCV is no noisier than 5-fold CV (Zhang and Yang, 2015). For the degree-3 polynomials of the section on [choosing the degree](#choosing-the-polynomial-degree-by-5-fold-cv), over 3,000 simulated datasets, the score has a standard deviation of about 0.024 with LOOCV and 0.031 with 5-fold CV.

**An error bar for the score.** The standard deviation of the $$k$$ fold scores, divided by $$\sqrt{k}$$, is the standard error of their average. It is only approximate, because the models of different folds share training data. The **one-standard-error rule** uses it: among all models whose CV error is within one standard error of the lowest, pick the simplest. Differences that small may be luck, and a simpler model is less likely to overfit.

**Stratified** k-fold keeps the class proportions the same in every fold, which matters when one class is rare: suppose 2% of the patients in a dataset are ill, and a fold has 50 patients. On average that is one ill patient per fold, and a randomly drawn fold has none at all with probability $$0.98^{50} \approx 0.36$$. Such a fold cannot tell you whether the model recognizes the illness.

### Leave-one-out for free in linear regression

LOOCV normally costs $$n$$ fits. For least squares one fit is enough, because the error on a left-out point can be computed from the fit that included it.

Take the simplest model, which always predicts the mean, and three targets: 1, 2 and 6.

1. The mean of all three is 3, so the residual of the last point is $$6 - 3 = 3$$.
2. This residual is too small, because the point pulled the mean toward itself. It is one of three points, so its share of the pull is $$1/3$$.
3. Leave the point out. The mean of 1 and 2 is 1.5, and the error is $$6 - 1.5 = 4.5$$.
4. Dividing the first residual by one minus the pull gives the same number without a new fit: $$3 / (1 - 1/3) = 4.5$$.

The same works for every least-squares fit. The pull of point $$i$$ on its own prediction is called its **leverage**, $$h_{ii}$$. It is the $$i$$-th diagonal entry of the **hat matrix** $$H = X (X^\top X)^{-1} X^\top$$, which turns the targets into the predictions, $$\hat y = H y$$ (the rows of $$X$$ are the examples). The leave-one-out score is then the average of the corrected squared residuals, where $$y_i$$ is the target of point $$i$$ and $$\hat y_i$$ its prediction by the fit on all points:

$$
\mathrm{CV}_{(n)} = \frac{1}{n} \sum_{i=1}^{n} \left( \frac{y_i - \hat y_i}{1 - h_{ii}} \right)^2 .
$$

In the example, every $$h_{ii}$$ is $$1/3$$. A point far from the others, such as the first or last point under a high-degree polynomial, pulls its own prediction much more, and its leverage is close to 1. With $$h_{ii} = 0.9$$ the residual is multiplied by $$1/(1 - 0.9) = 10$$. That is why high-degree fits often have poor LOOCV scores. The shortcut is also exact for ridge regression with a fixed penalty $$\lambda$$, with $$H = X (X^\top X + \lambda I)^{-1} X^\top$$. But it does not hold for every method whose predictions can be written as $$H y$$.

## Choosing the polynomial degree by 5-fold CV

Here cross-validation makes a real choice. As in [[Overfitting and Generalization]], the data are noisy points on a wave. Each input $$x$$ is a random number between 0 and 1, and its target is $$y = \sin(2\pi x) + \varepsilon$$, where the noise $$\varepsilon$$ has standard deviation 0.25. We measure errors with the MSE, the mean squared error. Even the true wave has an MSE of $$0.25^2 = 0.0625$$, the variance of the noise, so no model can do better on average. Draw $$n = 30$$ training points and fit polynomials of degree 1 to 9 by least squares. For each degree, compute three errors: the training MSE, the 5-fold CV MSE, and the true test MSE of the model refit on all 30 points, which we can compute here only because we know the true function. The table comes from one such dataset (drawn with numpy, random seed 4; degrees 7 and 8 are left out):

| degree | train MSE | 5-fold CV MSE | true test MSE |
|---|---|---|---|
| 1 | 0.201 | 0.222 | 0.274 |
| 2 | 0.150 | 0.179 | 0.344 |
| 3 | 0.048 | **0.079** | **0.069** |
| 4 | 0.046 | 0.110 | 0.074 |
| 5 | 0.037 | 0.091 | 0.089 |
| 6 | 0.036 | 0.133 | 0.073 |
| 9 | 0.033 | 0.194 | 2.158 |

Read it column by column:

- **Training MSE** falls with every extra degree. It must, because a polynomial of degree 4 whose $$x^4$$ coefficient is 0 is a polynomial of degree 3, so a higher degree can always do at least as well on the training points. Choosing by this column would give degree 9.
- **CV MSE** first falls and later rises. It is lowest at degree 3, and so is the true test MSE, so CV picks the right model here.
- **CV values are bumpy.** From degree 4 to 6 they go up, down and up again: 0.110, 0.091, 0.133. Each fold has only 6 points, so its score is noisy. To reduce this, repeat CV with several random ways of forming the folds and average the results.
- **CV is not a test estimate for the winner.** It happens to be close here (0.079 vs 0.069), but it was selected as the minimum of nine noisy numbers, so on average it is optimistic. To report a number, use a test set.

The fitted degree-9 polynomial has a training MSE of 0.033, about a third lower than that of degree 3, and a true test MSE of 2.16, thirty times worse. Almost all of that error comes from the left edge: the smallest training input is 0.08, and below it the polynomial shoots up to 11.8 at $$x = 0$$. The CV MSE of degree 9 is only 0.194, because it can test the model only at the 30 points we have, and none of them lies between 0 and 0.08.

## Data leakage

A held-out score can be trusted only if the validation and test examples are really **new**: they come from the same source as the inputs the model will meet later, and no information about them was used in training. When such information does get into training, we call it **leakage**. The score is then too good, and the model does worse when it is really used. There are five common forms:

**Preprocessing fitted on all the data.** Many models are trained on prepared features. You may standardize them (subtract the mean, divide by the standard deviation), keep only the 100 features most correlated with the label, or compress them with [[Principal Component Analysis|PCA]]. Each of these steps computes something from data. If you compute it on the full dataset before splitting, the validation examples have influenced the model. Selecting features is the worst case. With 10,000 random features and 50 examples, some features match the labels by chance. If you select them on all the data, they match by chance in the validation folds too, and CV reports a high accuracy although there is nothing to learn. The fix: put every step that computes something from data *inside* the CV loop, and compute it on the training folds only. Software calls such a chain of steps a pipeline.

**Features that know the answer.** A column that is filled in after the outcome, or because of it, gives the label away: the number of payment reminders when predicting who will pay late, or the date an account was closed when predicting who will leave. No split catches this, because the column is just as informative in the test set. Ask of every feature: at the moment of prediction, would it already exist with this value?

**Duplicates and near-duplicates.** The same image saved twice, the same sentence in two documents, or a test question that appears on the web: if one copy lands in training and the other in test, the test measures memorization. You can also make the copies yourself: repeating the examples of a rare class (oversampling) or adding altered copies of the data (augmentation) *before* the split puts versions of one example on both sides, so split first. [[Language Models]] are trained on huge amounts of text from the web, which can contain the very questions they are later tested on. This is called **benchmark contamination**. To avoid it, search the training text for the test questions and remove the matches.

**Time.** If the data has a time order (prices, user behaviour, sensor logs), a random split lets the model train on the future and predict the past. Split by time instead: train on everything before a cut-off, validate on the period after. Cross-validation becomes a **rolling origin**: train on months 1 to 6, validate on 7; train on 1 to 7, validate on 8; and so on.

**Groups.** Many datasets have several samples per source: many reviews by one user, many utterances by one speaker, many frames from one video, several scans per patient. A random split puts samples from the same source on both sides, and the model can score well by recognizing the source (a user's writing style, a speaker's voice and microphone, a patient's anatomy) instead of learning the task. Split by **group**: every patient, user or source goes entirely into one set. If the model will be deployed at new sites or on new devices, hold out whole sites or devices. Groups change the error bars too. If a test set has 5,000 spoken sentences from 50 speakers, a model that struggles with one accent fails on all 100 sentences of that speaker together. These are not 5,000 independent examples, so the formula in [How big the test set must be](#how-big-the-test-set-must-be) gives an interval that is too narrow. A method that treats each speaker as one unit, the [[Experiments and Statistics#Resampling groups|cluster bootstrap]], gives a better one.

For every project, ask: *when the model is used, what will be new to it?* It may be a later time, new users or a new site. Split the data so that exactly those things are new in the test set.

Figure 2 measures three of the effects above: the noise of a held-out score, the winner's curse, and leakage through feature selection.

<figure class="nb-fig">
<img src="/assets/img/notebook/train-validation-test-holdout.png" alt="Three panels. a: standard deviation of one digit classifier's measured accuracy against the number of held-out examples, from 25 to 800 on a log axis; the measured points fall from 0.067 to 0.008 and follow the binomial formula with a finite-pool correction. b: winner's optimism, the validation accuracy of the selected model minus its accuracy on the remaining digits, against the number of candidate models from 1 to 40; with 100 validation examples it grows to 5.5 points, with 400 it levels off near 1.5 points. c: histograms of 5-fold cross-validation accuracy on 200 datasets of pure noise; with feature selection inside the loop the accuracies centre on 0.51, with selection on all the data every dataset scores 1.00." loading="lazy">
<figcaption>Figure 2. Three effects, measured. Panels a and b use classifiers that recognize handwritten digits. (a) How noisy a held-out score is: its standard deviation shrinks like 1/√n, as the formula says (dashed). (b) The winner's curse: the winner's validation accuracy minus its accuracy on other digits. It grows with the number of candidates, up to 5.5 points for 40 candidates and 100 validation digits. (c) Leakage: the labels here are random, so the right accuracy is about 0.5. Choosing the features on all the data gives a perfect score of 1.00, choosing them inside each fold gives 0.51. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, as bundled with scikit-learn; panel c is simulated. Figure drawn for this notebook.</span></figcaption>
</figure>

## Nested cross-validation and model selection at scale

When data is too scarce to set aside a test set, one round of CV is not enough. It can choose the hyperparameters, but the winning score is then too optimistic to report ([How big the winner's curse is](#how-big-the-winners-curse-is)). **Nested CV** uses two loops, one inside the other:

1. The outer k-fold loop holds out one fold as the test fold.
2. An inner CV over the remaining folds chooses the hyperparameters.
3. The chosen model is scored on the outer fold, which played no part in the choice.
4. Repeat for every outer fold and average the scores.

The outer folds may choose different hyperparameters, so the outer average does not describe one particular model. It tells you how well the whole *procedure* "choose by CV, then train" does on new data, without the winner's curse, and that is a number you can report. The price is many fits: 5 outer folds, 5 inner folds and 10 settings already need $$5 \times 5 \times 10 = 250$$ fits in the inner loops.

In deep learning, CV is rarely used because a single training run can take days. The practice is a single fixed validation set, used to choose hyperparameters and to decide when to stop training ([[Regularization|early stopping]]), and a test set used as rarely as possible. The test set is often a **benchmark**, a public dataset on which many groups compare their models. Then a new problem appears: if everybody keeps the ideas that score well on the same test set for years, the published scores can become too good, which is the winner's curse for a whole research community. Recht et al. (2019) checked this for two well-known image benchmarks, CIFAR-10 and ImageNet, by collecting new test images in the same way. Accuracy fell by 3 to 15 points on CIFAR-10 and by 11 to 14 on ImageNet. But the models that were better on the old test set were also better on the new one. The authors therefore blame slightly harder images, not the repeated use of the old test set. To be safe, use new test sets from time to time, or benchmarks that keep their test answers secret.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A classifier scores 0.80 accuracy on 400 test examples. What is the standard error, and is a second model at 0.82 on the same test set convincingly better?</summary>

$$\sqrt{0.8 \times 0.2 / 400} = \sqrt{0.0004} = 0.02$$, so a 95% interval is about $$\pm 0.04$$, or 4 points. A 2-point gap is well inside that noise, so the two accuracies alone do not settle it. But both models saw the same 400 examples, so look at the ones where only one of them is right: the second model is ahead by $$0.02 \times 400 = 8$$. If the two were equally good, each of these examples would go to either model like a fair coin flip. Suppose the second model won 24 and lost 16. For 40 fair flips the lead has a standard deviation of $$\sqrt{40} = 6.3$$, so a lead of 8 is only $$8/6.3 = 1.26$$ standard deviations and can easily be luck. Suppose instead it won 8 and lost none. Eight equal flips in a row, in favour of either model, have probability $$2 \times 0.5^8 = 0.008$$, so this is hard to explain by luck ([[Experiments and Statistics#McNemars test|McNemar's test]]).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You tried 50 hyperparameter settings and kept the one with the best validation score. Why can you not report that validation score as the model's expected performance?</summary>

The winner was chosen partly because it got lucky on those particular validation points, so its score is biased in its favour: with 50 noisy scores, the best one is usually a good setting that was also lucky (see [How big the winner's curse is](#how-big-the-winners-curse-is)). Report the score on a test set that played no part in the choice.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Before running 5-fold cross-validation, someone standardizes all features and keeps the 100 most correlated with the label, using the whole dataset. What goes wrong?</summary>

The validation folds have already shaped the model, which is leakage. Feature selection is the worst case: on pure noise it can push the CV accuracy to 1.00 (Figure 2c). Every step that learns from data must be fitted on the training folds only, inside the loop.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A speech model is trained on 2,000 clips from 40 speakers and will be used by people it has never heard. How should you split the data?</summary>

By speaker: all clips of a speaker go into one set (group k-fold for cross-validation). A random split puts the same voices on both sides, so the model can score well by recognizing speakers and microphones, which will not help with new users.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">5-fold cross-validation has picked the best hyperparameters. Which model do you deploy?</summary>

None of the five fold models. Refit with the chosen settings on all the non-test data; the fold models were needed only for scoring, and each was trained on just 80% of the data.

</details>

## Learn more

- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 5 "Resampling Methods" (validation set, LOOCV, k-fold).
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 5, section 5.3 "Hyperparameters and Validation Sets".
- [CS229 machine learning tips and tricks cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-machine-learning-tips-and-tricks): model selection and cross-validation.
- Kapoor and Narayanan (2023), [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048): eight types of leakage found in published studies from many fields, and a sheet to fill in that helps to rule them out.
- Zhang and Yang (2015), [Cross-validation for selecting a model selection procedure](https://doi.org/10.1016/j.jeconom.2015.02.006): section 7 corrects common misconceptions about CV, including the variance of leave-one-out.
- Recht et al. (2019), [Do ImageNet Classifiers Generalize to ImageNet?](https://arxiv.org/abs/1902.10811): new test sets for CIFAR-10 and ImageNet, and what they say about years of reuse.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Held-out data at work. Panels a and b use 40 real classifiers of handwritten digits. Each is a [[Logistic Regression]], a simple linear classifier, that sees only 20 randomly chosen pixels of each image (the scikit-learn digits). Each is trained on the same 500 images and scored on the other 1,297, where their accuracies range from 0.711 to 0.862.

(a) How noisy a held-out score is. Draw n of the 1,297 digits at random, 4,000 times, and measure the best model's accuracy on each draw. Its standard deviation follows √(p(1 − p)/n): 0.033 at n = 100, against 0.0345 from the formula. There are only 1,297 digits to draw from, so for large n the draws share many digits and agree more than the formula says (the dashed line is the formula without a correction for this).

(b) The winner's curse, measured. Split the 1,297 digits into a validation set and the rest, pick the candidate with the best validation accuracy, and compare that accuracy with the winner's accuracy on the rest. With 100 validation digits the winner overstates itself by 1.6 points when chosen from 2 candidates, 4.0 from 10 and 5.5 from 40. With 400 validation digits the optimism stays below 1.6 points.

(c) Leakage (simulated). 200 datasets of 50 samples with random labels and 10,000 Gaussian noise features. Keep the 100 features most correlated with the label and run 5-fold CV of logistic regression. Selecting the features on all the data gives a CV accuracy of 1.00 on every one of these datasets of pure noise; selecting inside each training fold gives the honest answer, a mean of 0.51.

</div>
