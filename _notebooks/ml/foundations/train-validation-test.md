---
title: Train, Validation and Test Sets
status: leaf
updated: 2026-12-06
order: 5
tags: [foundations, evaluation]
aliases: [Cross-Validation]
---
> **Why it matters.** Training error is optimistic, so we need held-out data to estimate how a model will do on new inputs, and a second held-out set to choose hyperparameters without fooling ourselves.

**Builds on:** [[Overfitting and Generalization]] · [[Regularization]]<br>**Leads to:** [[Evaluation Metrics]] · [[k-Nearest Neighbors]] · [[Decision Trees and Ensembles]] · [[Stochastic Gradient Descent]] · [[Data Quality]] · [[Distribution Shift]] · [[Hyperparameter Tuning]] · [[Experiments and Statistics]]
{: .nb-path}

## Three questions, three datasets

Building a model involves three different questions, and each needs its own data.

1. **What are the parameters?** Gradient descent or a closed form sets the weights $$\theta$$ by minimizing the loss on the **training set**.
2. **Which model?** Every choice the training loop does not make for you is a **hyperparameter**: the polynomial degree, the penalty $$\lambda$$ in [[Regularization]], the depth of a tree, the $$k$$ in [[k-Nearest Neighbors]], the learning rate, the number of epochs, even the architecture. You compare candidates by their error on a **validation set** (also called a development or dev set).
3. **How good is the final model?** You report its error on a **test set** that played no part in any decision.

Why not reuse data? [[Overfitting and Generalization]] showed that the training error of $$\hat\theta$$ is biased low, because $$\hat\theta$$ was chosen to fit those very points. The same argument applies one level up. If you try 50 hyperparameter settings and keep the one with the best validation score, that score is biased low too: the winner won partly by luck on those particular validation points. So the validation score is fine for *ranking* candidates but not for *reporting*. The test set, used once at the very end, is the only number that is an unbiased estimate of performance on new data.

A useful rule: every time you look at a dataset's score and then change something, that dataset becomes a little more like training data.

## How big the winner's curse is

Suppose 20 hyperparameter settings all have the same true accuracy, 0.80, and you evaluate each on 500 validation examples. Each validation accuracy is an average of 500 Bernoulli outcomes, so its standard deviation is

$$
\sqrt{\frac{p(1 - p)}{n}} = \sqrt{\frac{0.8 \times 0.2}{500}} = 0.018 .
$$

The best of 20 independent draws from a normal distribution lies on average about $$1.87$$ standard deviations above the mean. So the winner shows a validation accuracy of about $$0.80 + 1.87 \times 0.018 \approx 0.833$$, a 3-point improvement that does not exist. In terms of expectations, the same inequality as for training error holds:

$$
\mathbb{E}\Big[\min_{m} \widehat{\text{err}}_{\text{val}}(m)\Big] \le \min_m \mathbb{E}\big[\widehat{\text{err}}_{\text{val}}(m)\big] .
$$

The minimum of noisy estimates is on average below the minimum of their means. The gap grows with the number of candidates and shrinks with the size of the validation set.

## How big the test set must be

The same formula sizes the test set. A classifier with true accuracy 0.9 measured on $$n$$ test examples has standard error $$\sqrt{0.9 \times 0.1 / n}$$:

- $$n = 1{,}000$$: standard error $$0.0095$$, so a 95% interval of about $$\pm 1.9$$ points;
- $$n = 10{,}000$$: standard error $$0.003$$, about $$\pm 0.6$$ points.

So with a thousand test examples, two models that differ by one point of accuracy are not distinguishable. Papers that claim half-point gains on small benchmarks are often inside the noise.

## Typical splits

With plenty of data, a single random split is enough. A common default is 80/10/10 (train/validation/test) or 70/15/15. The proportions matter less than the absolute sizes: the validation and test sets need enough examples for the standard errors above to be small, and everything else goes to training. With a million examples, 1% each for validation and test (10,000 examples) is plenty, and 98% for training is usual in deep learning, where training is expensive and data is abundant.

With little data, a fixed split wastes data and is noisy: a validation set of 20 points gives a very rough score, and which 20 points you happened to hold out can change the decision. That is when cross-validation earns its cost.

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

Once CV has chosen the hyperparameters, you **refit on all the non-test data** with those settings. The $$k$$ models trained inside the loop were only instruments for scoring.

**Choosing k.** Each fold's model is trained on a fraction $$(k-1)/k$$ of the data, so it is slightly worse than the final model; CV is therefore a little pessimistic, more so for small $$k$$. At the other extreme, **leave-one-out** cross-validation (LOOCV, $$k = n$$) trains on $$n - 1$$ points each time and is almost unbiased, but costs $$n$$ fits and its $$n$$ training sets are nearly identical, so the errors are highly correlated and the average has high variance. $$k = 5$$ or $$k = 10$$ is the usual compromise. The standard deviation of the $$k$$ fold scores, divided by $$\sqrt{k}$$, gives a rough error bar (rough because the folds share training data). The **one-standard-error rule** uses it: among all models whose CV score is within one standard error of the best, pick the simplest.

**Stratified** k-fold keeps the class proportions the same in every fold, which matters when one class is rare: with 2% positives and 50 examples per fold, an unstratified fold may contain no positives at all.

### Leave-one-out for free in linear regression

For least squares (and any method whose predictions are a linear function $$\hat y = H y$$ of the targets, such as ridge regression), LOOCV needs only one fit. The diagonal entries $$h_{ii}$$ of the **hat matrix** $$H = X (X^\top X)^{-1} X^\top$$ measure how strongly point $$i$$ pulls the fit toward itself (its *leverage*). Then

$$
\mathrm{CV}_{(n)} = \frac{1}{n} \sum_{i=1}^{n} \left( \frac{y_i - \hat y_i}{1 - h_{ii}} \right)^2 .
$$

The full-data residual $$y_i - \hat y_i$$ is too small because point $$i$$ helped fit itself; dividing by $$1 - h_{ii}$$ inflates it to exactly the residual you would get had point $$i$$ been left out. A point with leverage close to 1 (far from the others, such as an endpoint for a high-degree polynomial) gets its residual inflated a lot, which is why high-degree fits have terrible LOOCV scores.

## Choosing the polynomial degree by 5-fold CV

Take the setting of [[Overfitting and Generalization]]: inputs $$x$$ uniform on $$[0, 1]$$, targets $$y = \sin(2\pi x) + \varepsilon$$ with noise standard deviation 0.25 (so the best possible MSE is $$0.25^2 = 0.0625$$). Draw $$n = 30$$ training points and fit polynomials of degree 1 to 9 by least squares. For each degree, compute the training MSE, the 5-fold CV MSE, and (because we know the true function) the true test MSE of the model refit on all 30 points. The following table comes from one such dataset (numpy, seed 4):

| degree | train MSE | 5-fold CV MSE | true test MSE |
|---|---|---|---|
| 1 | 0.201 | 0.222 | 0.274 |
| 2 | 0.150 | 0.179 | 0.344 |
| 3 | 0.048 | **0.079** | **0.069** |
| 4 | 0.046 | 0.110 | 0.074 |
| 5 | 0.037 | 0.091 | 0.089 |
| 6 | 0.036 | 0.133 | 0.073 |
| 9 | 0.033 | 0.194 | 2.193 |

Read it column by column:

- **Training MSE** falls with every extra degree, as it must, since each model contains the previous one. It would choose degree 9.
- **CV MSE** traces the U-curve and is lowest at degree 3, the true test optimum. It picks the right model.
- **CV values are bumpy.** Degrees 4, 5 and 6 go 0.110, 0.091, 0.133, not monotonically. With 6 points per fold, each fold's score is noisy. Repeating CV with several random fold assignments and averaging smooths this.
- **CV is not a test estimate for the winner.** It happens to be close here (0.079 vs 0.069), but it was selected as the minimum of nine noisy numbers, so on average it is optimistic. To report a number, use a test set.

The fitted degree-9 polynomial has a training MSE of 0.033, half that of degree 3, and a true test MSE of 2.19, thirty times worse: it shoots off between and beyond the training points.

## Leakage: when the held-out data is not really held out

The guarantees above rest on one assumption: validation and test examples are **new**, drawn the way future inputs will be, and nothing about them influenced training. **Leakage** is any violation of that, and it produces scores that are too good and collapse in deployment. Four common forms:

**Preprocessing fitted on all the data.** Standardizing features with a mean and standard deviation computed over the full dataset, selecting the 100 features most correlated with the label, or fitting a [[Principal Component Analysis|PCA]] before splitting, all let validation data shape the model. Feature selection is the worst case: with 10,000 random features and 50 samples, some features correlate with the label by chance, and selecting them on all the data gives a high CV accuracy on pure noise. The fix: every step that learns anything from data goes *inside* the CV loop and is fitted on the training folds only (a "pipeline").

**Duplicates and near-duplicates.** The same image saved twice, the same sentence in two documents, or a test question that appears on the web: if one copy lands in training and the other in test, the test measures memorization. For [[Language Models]] trained on web-scale text, this is **benchmark contamination**, and deduplicating evaluation sets against the training corpus is part of honest evaluation.

**Time.** If the data has a time order (prices, user behaviour, sensor logs), a random split lets the model train on the future and predict the past. Split by time instead: train on everything before a cut-off, validate on the period after. Cross-validation becomes a **rolling origin**: train on months 1 to 6, validate on 7; train on 1 to 7, validate on 8; and so on.

**Groups.** Many datasets have several samples per source: many reviews by one user, many utterances by one speaker, many frames from one video, several scans per patient. A random split puts samples from the same source on both sides, and the model can score well by recognizing the source (a user's writing style, a speaker's voice and microphone, a patient's anatomy) instead of learning the task. Split by **group**: every patient, user or source goes entirely into one set. If the model will be deployed at new sites or on new devices, hold out whole sites or devices.

The common question to ask: *at deployment, what will be genuinely new?* New time periods, new users, new sites. The split should make exactly those things new.

Figure 2 measures three of the effects above: the noise of a held-out score, the winner's curse, and leakage through feature selection.

<figure class="nb-fig">
<img src="/assets/img/notebook/train-validation-test-holdout.png" alt="Three panels. a: standard deviation of one digit classifier's measured accuracy against the number of held-out examples, from 25 to 800 on a log axis; the measured points fall from 0.067 to 0.008 and follow the binomial formula with a finite-pool correction. b: winner's optimism, the validation accuracy of the selected model minus its accuracy on the remaining digits, against the number of candidate models from 1 to 40; with 100 validation examples it grows to 5.5 points, with 400 it levels off near 1.5 points. c: histograms of 5-fold cross-validation accuracy on 200 datasets of pure noise; with feature selection inside the loop the accuracies centre on 0.51, with selection on all the data every dataset scores 1.00." loading="lazy">
<figcaption>Figure 2. Held-out data at work. Panels a and b use 40 real classifiers: logistic regressions on 40 random sets of 20 pixels of the scikit-learn digits, each trained on the same 500 images and scored on the other 1,297, where their accuracies range from 0.711 to 0.862. (a) How noisy a held-out score is. Draw n of the 1,297 digits at random, 4,000 times, and measure the best model's accuracy on each draw. Its standard deviation follows √(p(1 − p)/n): 0.033 at n = 100, against 0.0345 from the formula. At large n the draws overlap within the finite pool, which makes them agree more (dashed: the formula without that correction). (b) The winner's curse, measured. Split the 1,297 digits into a validation set and the rest, pick the candidate with the best validation accuracy, and compare that accuracy with the winner's accuracy on the rest. With 100 validation digits the winner overstates itself by 1.6 points when chosen from 2 candidates, 4.0 from 10 and 5.5 from 40. With 400 validation digits the optimism stays below 1.6 points. (c) Leakage (simulated). 200 datasets of 50 samples with random labels and 10,000 Gaussian noise features. Keep the 100 features most correlated with the label and run 5-fold CV of logistic regression. Selecting the features on all the data gives a CV accuracy of 1.00 on every one of these datasets of pure noise; selecting inside each training fold gives the honest answer, a mean of 0.51.
<span class="nb-credit">Data: Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, as bundled with scikit-learn; panel c is simulated. Figure drawn for this notebook.</span></figcaption>
</figure>

## Nested cross-validation and model selection at scale

When data is too scarce to set aside a test set, **nested CV** gives an honest estimate of the whole procedure "tune by CV, then fit": an outer k-fold loop holds out a fold as the test fold; inside, an inner CV over the remaining folds chooses the hyperparameters; the chosen model is scored on the outer fold. The outer average estimates how well *the procedure* generalizes, which is what you can report.

In deep learning, CV is rarely used because a single training run can take days. The practice is a single fixed validation set, used for early stopping (the epoch with the lowest validation loss is a hyperparameter too) and for hyperparameter search, and a test set or public benchmark touched as little as possible. Shared benchmarks have their own slow leak: when a whole research community tunes on the same test set for years, the reported numbers drift up partly through selection, the winner's curse at community scale. Fresh test sets, held-out leaderboards and the [[Evaluation Metrics|metrics]] you choose all help.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A classifier scores 0.80 accuracy on 400 test examples. What is the standard error, and is a second model at 0.82 on the same test set convincingly better?</summary>

$$\sqrt{0.8 \times 0.2 / 400} = \sqrt{0.0004} = 0.02$$, so a 95% interval is about $$\pm 0.04$$, or 4 points. A 2-point gap is well inside that noise; you would need a much larger test set to tell the two apart.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You tried 50 hyperparameter settings and kept the one with the best validation score. Why can you not report that validation score as the model's expected performance?</summary>

The winner was chosen partly because it got lucky on those particular validation points, so its score is biased upward: the minimum of noisy estimates is on average below the minimum of their means (see [How big the winner's curse is](#how-big-the-winners-curse-is)). Report the score on a test set that played no part in the choice.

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

None of the five fold models. Refit with the chosen settings on all the non-test data; the fold models were only instruments for scoring, each trained on 80% of the data.

</details>

## Learn more

- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 5 "Resampling Methods" (validation set, LOOCV, k-fold).
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 5, section 5.3 "Hyperparameters and Validation Sets".
- [CS229 machine learning tips and tricks cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-machine-learning-tips-and-tricks): model selection and cross-validation.
