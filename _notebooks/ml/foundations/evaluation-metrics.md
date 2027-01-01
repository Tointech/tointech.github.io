---
title: Evaluation Metrics
updated: 2027-01-01
order: 6
tags: [foundations, evaluation]
aliases: [Precision and Recall, ROC, AUC]
---

> **Why it matters.** The loss you train on is rarely the number you care about. A cancer screen that is 99% accurate can still miss every patient when only 1% are sick; precision, recall and the ROC curve say what a model actually gets right, and picking the wrong metric is one of the most common ways to fool yourself.

**Builds on:** [[Train, Validation and Test Sets]] · [[Overfitting and Generalization]] · [[Loss Functions]] · [[Bayes' Theorem]]<br>**Leads to:** [[Logistic Regression]] · [[Decision Trees and Ensembles]] · [[Language Models]] · [[Multiple Instance Learning]] · [[Data Quality]] · [[Calibration and Uncertainty]] · [[Experiments and Statistics]] · [[Evaluating LLMs]] · [[Object Detection]]
{: .nb-path}

## When 99% accuracy means nothing

A screening test is run on 1,000 patients, of whom 10 are sick. A model that answers "healthy" for everyone is right 990 times: **accuracy** 0.99. It never finds a single sick patient. Accuracy, the fraction of correct predictions, counts every example equally, so when one class makes up 99% of the data it mostly measures how well you predict that class. Fraud detection, disease screening, defect detection and information retrieval all look like this.

The fix is to count the two kinds of mistakes separately, and to ask which one you care about. Missing a cancer (a false negative) and sending a healthy patient for a biopsy (a false positive) have very different costs. A single number cannot know which matters more; you have to tell it.

Suppose the model gives every patient a score between 0 and 1, and we raise the alarm above some threshold. How low must the threshold go to catch all 10 sick patients, and how many healthy people get a false alarm on the way?

<figure class="nb-fig">
<div class="nb-widget" data-widget="threshold" data-config='{}'></div>
<figcaption>1,000 simulated patients, 10 of them sick, placed by the score the model gives them. Everybody to the right of the orange line gets an alarm. Below: how both percentages change with the threshold. Press ▶, or drag the slider.</figcaption>
</figure>

What to notice:

- With no alarms at all, 99% of the answers are correct and nobody is helped.
- At 0.5 there are 30 alarms: 8 sick people are found, 2 are missed, and 22 healthy people are alarmed.
- To catch the last sick person the threshold has to drop to 0.21, and by then 211 healthy people have a false alarm.
- The green number (how many of the sick are caught) can only rise as the threshold falls. The blue number (how many alarms are right) mostly falls. No threshold is best at both, so somebody has to choose.

## The confusion matrix

For a binary classifier, call the class of interest "positive" (sick, fraud, relevant). Every prediction falls into one of four cells:

| | predicted positive | predicted negative |
|---|---|---|
| **actually positive** | true positive (TP) | false negative (FN) |
| **actually negative** | false positive (FP) | true negative (TN) |

Every metric for binary classification is a ratio of these four counts. The most used:

- **Precision** $$= \mathrm{TP} / (\mathrm{TP} + \mathrm{FP})$$: of the cases the model flagged, the fraction that are really positive. "When it raises an alarm, how often is it right?"
- **Recall** $$= \mathrm{TP} / (\mathrm{TP} + \mathrm{FN})$$, also called sensitivity or **true-positive rate** (TPR): of the real positives, the fraction it caught.
- **Specificity** $$= \mathrm{TN} / (\mathrm{TN} + \mathrm{FP})$$: of the real negatives, the fraction it cleared. One minus specificity is the **false-positive rate** (FPR), $$\mathrm{FP} / (\mathrm{FP} + \mathrm{TN})$$.
- **Accuracy** $$= (\mathrm{TP} + \mathrm{TN}) / N$$.

Precision and recall share the numerator TP but have different denominators: precision divides by the predicted positives (a column), recall by the actual positives (a row).

## Screening 1,000 patients by hand

Back to the 1,000 patients with 10 sick. A model flags 30 patients, and 8 of them are among the 10 sick. Fill in the matrix: $$\mathrm{TP} = 8$$; the other 22 flagged are healthy, so $$\mathrm{FP} = 22$$; 2 sick patients were missed, $$\mathrm{FN} = 2$$; and $$\mathrm{TN} = 1000 - 8 - 22 - 2 = 968$$.

- Precision $$= 8 / 30 = 0.267$$: only about one alarm in four is real.
- Recall $$= 8 / 10 = 0.80$$: it catches four of every five sick patients.
- FPR $$= 22 / 990 = 0.022$$: it bothers about 2% of healthy patients.
- Accuracy $$= (8 + 968) / 1000 = 0.976$$, *lower* than the 0.99 of "always healthy", although this model is far more useful.

### Precision depends on how rare positives are

Recall and FPR are rates within one true class, so they do not depend on how common the class is. Precision mixes the two classes, so it does.

Take the same model to a higher-risk population, where 100 of 1,000 people are sick instead of 10. Its recall is still 0.80 and its FPR still 0.022:

| | 10 sick in 1,000 | 100 sick in 1,000 |
|---|---|---|
| sick people flagged | $$0.8 \times 10 = 8$$ | $$0.8 \times 100 = 80$$ |
| healthy people flagged | $$0.022 \times 990 \approx 22$$ | $$0.022 \times 900 \approx 20$$ |
| precision | $$8/30 = 0.267$$ | $$80/100 = 0.80$$ |

Nothing about the model changed; the population did. So a precision number is meaningless without the share of positives it was measured at, called the **prevalence**. A validation set with artificially balanced classes reports a far better precision than deployment will see.

[[Bayes' Theorem]] gives the same calculation as a formula, with prevalence $$\pi = P(\text{positive})$$:

$$
\text{precision} = P(\text{positive} \mid \text{flagged}) = \frac{\mathrm{TPR}\cdot \pi}{\mathrm{TPR} \cdot \pi + \mathrm{FPR} \cdot (1 - \pi)} .
$$

With $$\mathrm{TPR} = 0.8$$ and $$\mathrm{FPR} = 0.022$$, this is $$0.008 / (0.008 + 0.022) = 0.267$$ at $$\pi = 0.01$$ and $$0.08 / (0.08 + 0.02) = 0.80$$ at $$\pi = 0.1$$, as in the table.

The calculation assumes that each class looks the same in both populations and only the mix changes (this is *label shift*, see [[Distribution Shift]]). If the new population also has harder positives or different negatives, TPR and FPR change too and must be measured again.

### Each rate has its own sample size

The screen covered 1,000 people, but its recall rests on only the 10 who are sick. With so few, 8 out of 10 is a rough estimate: the true recall could reasonably be anywhere from 0.49 to 0.94 (a 95% interval).

<details class="nb-more" markdown="1">
<summary markdown="span">How the intervals are computed (Wilson interval)</summary>

The screen covered 1,000 cases, but its recall rests on only the 10 positives and its precision on the 30 alarms. A rate $$\hat p$$ measured on $$n$$ independent cases has standard error $$\sqrt{\hat p (1 - \hat p) / n}$$, where $$n$$ is the denominator of that rate, not the size of the test set. With counts this small, the usual "plus or minus 1.96 standard errors" breaks down: for the recall it gives 0.55 to 1.05, and a recall cannot exceed 1. The **Wilson interval** stays between 0 and 1 and holds up for small counts. With $$z = 1.96$$ for 95%, its two ends are

$$
\frac{1}{1 + z^2/n} \left( \hat p + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat p (1 - \hat p)}{n} + \frac{z^2}{4n^2}}\, \right) .
$$

| | counts | value | 95% interval |
|---|---|---|---|
| recall | 8 of 10 | 0.80 | 0.49 to 0.94 |
| precision | 8 of 30 | 0.27 | 0.14 to 0.44 |
| FPR | 22 of 990 | 0.022 | 0.015 to 0.033 |
| accuracy | 976 of 1,000 | 0.976 | 0.965 to 0.984 |

</details>

The accuracy is known to about one point, the recall only to within a factor of two. Testing 1,000 more negatives would not help the recall; only more positives narrow it. So plan a test set by counting positives: it takes about 100 of them to know a recall near 0.8 to within 8 points.

These formulas hold for a fraction of independent cases. F1, AUC and AP are not of that form, so use the bootstrap for them ([[Experiments and Statistics#The bootstrap|Experiments and Statistics]]). And if the test set has several samples per source, such as many frames from one video, the cases are not independent and all of these intervals are too narrow: resample whole sources instead.

## F1 and the threshold

Most classifiers output a score, such as a probability $$\hat p(x)$$ from [[Logistic Regression]], and predict positive when the score is at least a **threshold** $$t$$. The default $$t = 0.5$$ is arbitrary. Lowering $$t$$ flags more cases: recall goes up (fewer misses) and precision usually goes down (more false alarms). Raising $$t$$ does the opposite. Choosing $$t$$ is a decision about costs (worked out in [[Data Quality#Threshold moving|Data Quality]]), and it should be made on validation data, not test data ([[Train, Validation and Test Sets]]).

When one number is needed, the **F1 score** is the harmonic mean of precision $$P$$ and recall $$R$$:

$$
F_1 = \frac{2}{1/P + 1/R} = \frac{2PR}{P + R} .
$$

Why harmonic rather than arithmetic? The harmonic mean is dominated by the smaller value. A classifier that flags everyone has $$R = 1$$ and $$P = \pi$$; with $$\pi = 0.01$$ the arithmetic mean is 0.505, which looks decent, while $$F_1 = 0.0198$$, which is honest. For the screening model, $$F_1 = 2 \times 0.267 \times 0.8 / 1.067 = 0.40$$. The general $$F_\beta = (1 + \beta^2) P R / (\beta^2 P + R)$$ weights recall $$\beta$$ times as much as precision; for screening, where misses are expensive, $$F_2$$ is common ($$0.57$$ here). F1 ignores TN entirely, which is what you want when negatives are the uninteresting majority.

## The ROC curve and AUC

A threshold-free view: sweep $$t$$ from $$+\infty$$ (flag nothing) to $$-\infty$$ (flag everything) and plot, for each threshold, the true-positive rate against the false-positive rate. That is the **ROC curve** (receiver operating characteristic, a name from radar engineering). It starts at $$(0, 0)$$, ends at $$(1, 1)$$, and a better classifier bows toward the top-left corner $$(0, 1)$$: all positives caught, no false alarms.

Take ten examples, four positive and six negative, with model scores

- positives: 0.9, 0.8, 0.55, 0.4;
- negatives: 0.7, 0.5, 0.35, 0.3, 0.2, 0.1.

Sort all ten by score and lower the threshold one example at a time. Each positive passed moves the curve up by $$1/4$$; each negative moves it right by $$1/6$$. The order P, P, N, P, N, P, N, N, N, N draws the staircase in Figure 1. At $$t = 0.5$$ (flag the five scores $$\ge 0.5$$), three positives and two negatives are flagged: TPR $$= 3/4$$, FPR $$= 2/6$$, precision $$3/5$$.

<figure class="nb-fig">
<svg viewBox="0 0 460 300" width="460" role="img" aria-label="ROC curve of ten scored examples: a staircase from (0,0) to (1,1) with area 0.875, above the diagonal of random guessing">
<rect class="fm" x="60" y="30" width="220" height="220" fill-opacity="0"/>
<line class="grid" x1="115" y1="250" x2="115" y2="30"/><line class="grid" x1="60" y1="195" x2="280" y2="195"/>
<line class="grid" x1="170" y1="250" x2="170" y2="30"/><line class="grid" x1="60" y1="140" x2="280" y2="140"/>
<line class="grid" x1="225" y1="250" x2="225" y2="30"/><line class="grid" x1="60" y1="85" x2="280" y2="85"/>
<line class="grid" x1="280" y1="250" x2="280" y2="30"/><line class="grid" x1="60" y1="30" x2="280" y2="30"/>
<path class="f1" fill-opacity="0.15" d="M60.0,250.0 L60.0,195.0 L60.0,140.0 L96.7,140.0 L96.7,85.0 L133.3,85.0 L133.3,30.0 L170.0,30.0 L206.7,30.0 L243.3,30.0 L280.0,30.0 L280.0,250.0 Z"/>
<line class="ax" x1="60" y1="250" x2="280" y2="250"/><line class="ax" x1="60" y1="250" x2="60" y2="30"/>
<line class="cm dash" x1="60" y1="250" x2="280" y2="30"/>
<path class="c1 thick" d="M60.0,250.0 L60.0,195.0 L60.0,140.0 L96.7,140.0 L96.7,85.0 L133.3,85.0 L133.3,30.0 L170.0,30.0 L206.7,30.0 L243.3,30.0 L280.0,30.0"/>
<circle class="f1" cx="60.0" cy="250.0" r="3.5"/>
<circle class="f1" cx="60.0" cy="195.0" r="3.5"/>
<text class="ts" x="66.0" y="208.0">t = 0.9</text>
<circle class="f1" cx="60.0" cy="140.0" r="3.5"/>
<text class="ts" x="66.0" y="153.0">t = 0.8</text>
<circle class="f1" cx="96.7" cy="140.0" r="3.5"/>
<text class="ts" x="102.7" y="153.0">t = 0.7</text>
<circle class="f1" cx="96.7" cy="85.0" r="3.5"/>
<text class="ts" x="102.7" y="98.0">t = 0.55</text>
<circle class="f1" cx="133.3" cy="85.0" r="3.5"/>
<text class="ts" x="147" y="98.0">t = 0.5</text>
<circle class="f1" cx="133.3" cy="30.0" r="3.5"/>
<text class="ts" x="139.3" y="43.0">t = 0.4</text>
<circle class="f1" cx="170.0" cy="30.0" r="3.5"/>
<circle class="f1" cx="206.7" cy="30.0" r="3.5"/>
<circle class="f1" cx="243.3" cy="30.0" r="3.5"/>
<circle class="f1" cx="280.0" cy="30.0" r="3.5"/>
<text class="ts tc" x="60" y="266">0</text><text class="ts" x="38" y="254">0</text>
<text class="ts tc" x="170" y="266">0.5</text><text class="ts" x="38" y="144">0.5</text>
<text class="ts tc" x="280" y="266">1</text><text class="ts" x="38" y="34">1</text>
<text class="t tc" x="170" y="286">false-positive rate (FPR)</text>
<text class="t tc" transform="rotate(-90 24 140)" x="24" y="140">true-positive rate (recall)</text>
<text class="ts" x="181" y="184">random: AUC 0.5</text>
<text class="tb" x="152" y="114">AUC = 21/24 = 0.875</text>
</svg>
<figcaption>Figure 1. ROC curve of the ten scored examples. Each point is one threshold t (flag scores ≥ t); a positive moves the curve up, a negative moves it right. The shaded area is the AUC, 0.875. The dashed diagonal is a classifier that scores at random (AUC 0.5).</figcaption>
</figure>

### AUC is a ranking probability

The **area under the ROC curve** (AUC) has a clean meaning:

$$
\mathrm{AUC} = P\big(S^{+} > S^{-}\big),
$$

the probability that a randomly chosen positive gets a higher score than a randomly chosen negative ($$S^{+}$$ and $$S^{-}$$ are their scores; ties count one half).

Here is the reason in one sentence: every time the falling threshold passes a negative, the curve moves one step to the right, and its height at that moment is the share of positives that scored higher than that negative.

<details class="nb-more" markdown="1">
<summary markdown="span">Why the area equals this probability</summary>

At threshold $$t$$, $$\mathrm{TPR}(t) = P(S^{+} > t)$$ and $$\mathrm{FPR}(t) = P(S^{-} > t)$$. Let $$f^{-}$$ be the density of negative scores. As $$t$$ decreases by $$dt$$, FPR grows by $$f^{-}(t)\, dt$$, so

$$
\mathrm{AUC} = \int \mathrm{TPR}\; d\,\mathrm{FPR} = \int_{-\infty}^{\infty} P(S^{+} > t)\, f^{-}(t)\, dt .
$$

The integrand is "the negative's score is $$t$$, and the positive beats it". Integrating over $$t$$ averages over the negative's score:

$$
\mathrm{AUC} = \mathbb{E}_{S^{-}}\big[P(S^{+} > S^{-} \mid S^{-})\big] = P(S^{+} > S^{-}) .
$$

</details>

**Check by counting pairs.** There are $$4 \times 6 = 24$$ positive-negative pairs. The positive 0.9 beats all 6 negatives, 0.8 beats 6, 0.55 beats 5 (all but 0.7), 0.4 beats 4. Total $$21$$, so $$\mathrm{AUC} = 21/24 = 0.875$$: exactly the shaded area in Figure 1.

So AUC measures **ranking** quality only. Any strictly increasing transformation of the scores leaves it unchanged, so it says nothing about whether the probabilities are right, and nothing about which threshold to use. A random scorer gets 0.5; a perfect ranker gets 1; below 0.5 means the scores are upside down.

### The precision-recall curve for rare positives

ROC curves are insensitive to class balance, because TPR and FPR are each computed within one class. That is a strength for comparing models across datasets, but the plot can hide how many alarms are false when positives are rare. With 990 negatives, an FPR of 0.022 looks small on the ROC plot, yet those 22 false alarms outnumber the 8 true hits almost three to one. The **precision-recall curve** (precision against recall as $$t$$ sweeps) shows this directly, because precision feels the prevalence. Its area, **average precision** (AP), is the standard summary in retrieval and object detection. A random scorer has AP equal to the prevalence $$\pi$$, not 0.5, so AP values must be read against that baseline.

**ROC AUC or AP?** Both score the same ranking. On one test set, if one model's curve lies above another's everywhere in ROC space, it also does in precision-recall space, and the reverse (Davis and Goadrich, 2006). When the curves cross, the two numbers can disagree, because they weigh mistakes differently.

Take ten examples, two of them positive, so there are $$2 \times 8 = 16$$ positive-negative pairs. Two models rank the examples from highest to lowest score. AP is the mean of the precision at each positive:

| Model | Ranks of the positives | Pairs won | AUC | AP |
|---|---|---|---|---|
| A | 1st and 6th | 12 of 16 | $$0.75$$ | $$(1/1 + 2/6)/2 = 0.67$$ |
| B | 3rd and 4th | 12 of 16 | $$0.75$$ | $$(1/3 + 2/4)/2 = 0.42$$ |

AUC counts every misordered pair the same, so the models tie. AP usually punishes a mistake more the closer it is to the top of the list (McDermott et al., 2024), so it prefers A, which has a positive in first place.

So rare positives alone are not a reason to prefer AP; the use of the scores is:

- If only the top of the list will be acted on, as in search, report AP.
- If the whole ranking matters, or the test sets have different prevalence, report AUC.

## Are the probabilities right? Calibration

A model is **calibrated** if, among all cases where it predicts probability 0.8, about 80% are positive. Calibration matters whenever the probability itself is used: deciding whom to treat, combining models, or abstaining when unsure. AUC cannot see it, since it only uses the ranking.

To check, bin the predictions by predicted probability (0 to 0.1, 0.1 to 0.2, ...), and in each bin compare the average predicted probability with the observed fraction of positives. Plotting one against the other gives a **reliability diagram**; a calibrated model lies on the diagonal.

The **expected calibration error** (ECE) turns the diagram into one number: the average gap, weighted by bin size. Suppose 100 predictions fall into two bins:

- 60 predictions average 0.9, and 80% of them are positive: a gap of 0.1.
- 40 predictions average 0.3, and 35% of them are positive: a gap of 0.05.

The ECE is $$0.6 \times 0.1 + 0.4 \times 0.05 = 0.08$$. In general,

$$
\mathrm{ECE} = \sum_{b} \frac{n_b}{N} \big\lvert \mathrm{acc}_b - \mathrm{conf}_b \big\rvert ,
$$

where bin $$b$$ holds $$n_b$$ of the $$N$$ predictions, $$\mathrm{conf}_b$$ is their mean predicted probability and $$\mathrm{acc}_b$$ the fraction of them that are really positive. (With more than two classes, the usual version bins by the probability of the predicted class, and $$\mathrm{acc}_b$$ is then the accuracy in the bin: see [[Calibration and Uncertainty]].)

Modern deep classifiers are often **overconfident**: training with cross-entropy keeps pushing the logits apart (see [[Softmax]]). A cheap fix is **temperature scaling**: divide all logits by a single scalar $$T > 1$$ fitted to minimize the log loss on the validation set. It changes the confidences but not which class is predicted, and in the binary case the AUC stays the same too.

Two metrics reward both ranking and calibration, because they are minimized in expectation by the true probabilities (they are *proper scoring rules*): the **log loss** (the cross-entropy of [[Loss Functions]]) and the **Brier score**, the mean squared error between predicted probability and the 0/1 label.

Figure 2 puts the last three sections together on a real task: deciding whether a handwritten digit is an 8.

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluation-metrics-digits.png" alt="Three panels. a: ROC curves of logistic regression (AUC 0.977) and a random forest (AUC 0.996) for detecting the digit 8 among 899 test digits, both hugging the top-left corner, with the threshold 0.5 of logistic regression marked at a true-positive rate of 0.71. b: precision-recall curves of logistic regression at the test prevalence of 9.7% (average precision 0.84) and recomputed for a prevalence of 1% (average precision 0.49); at threshold 0.5 the precision drops from 0.84 to 0.33. c: reliability diagram; logistic regression follows the diagonal (ECE 0.011), while the random forest lies above it, with every digit it gives a probability between about 0.5 and 0.9 actually an 8 (ECE 0.062)." loading="lazy">
<figcaption>Figure 2. Two classifiers answer "is this digit an 8?" on 899 test digits. (a) The random forest ranks better than logistic regression. (b) If 8s were only 1% of the digits, the ROC curve would stay the same, but precision would drop a lot (lighter curve). (c) The better ranker gives the less honest probabilities. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, as bundled with scikit-learn. Figure drawn for this notebook.</span></figcaption>
</figure>

## More than two classes

With $$K$$ classes the confusion matrix is $$K \times K$$, and precision and recall are computed per class (that class against the rest). Two ways to average them:

- **Macro**-averaging takes the plain mean over classes, so a rare class counts as much as a common one.
- **Micro**-averaging pools all the TP, FP, FN counts first; for single-label classification micro-averaged precision, recall and F1 all equal accuracy.

When classes are imbalanced and the rare ones matter, report macro scores. For large label spaces (ImageNet's 1,000 classes), **top-5 accuracy** counts a prediction as correct if the true class is among the five highest scores.

## Regression and language models

For real-valued predictions with errors $$e_i = y_i - \hat y_i$$:

- **MSE** $$= \frac{1}{N} \sum_i e_i^2$$ and its square root **RMSE**, which has the units of $$y$$. Squaring makes large errors dominate.
- **MAE** $$= \frac{1}{N} \sum_i \lvert e_i \rvert$$, more robust to outliers. The constant that minimizes MSE is the mean of $$y$$; the one that minimizes MAE is the median.
- $$R^2 = 1 - \mathrm{MSE} / \operatorname{Var}(y)$$: the fraction of the variance explained, relative to always predicting the mean. It is negative when the model does worse than that.

Errors $$(1, -1, 2, -10)$$ give MSE $$= (1 + 1 + 4 + 100)/4 = 26.5$$, RMSE $$= 5.15$$ and MAE $$= 3.5$$: the single error of 10 contributes 100 of the 106 squared units.

[[Language Models]] are scored by **perplexity**, the exponential of the average per-token cross-entropy on held-out text:

$$
\mathrm{PPL} = \exp\Big( -\frac{1}{T} \sum_{t=1}^{T} \log p(x_t \mid x_{<t}) \Big).
$$

A model that is uniform over a vocabulary of $$V$$ tokens has perplexity $$V$$, so perplexity reads as an "effective number of choices" per token; an average loss of 2.0 nats gives $$e^{2} = 7.39$$. Perplexities are only comparable with the same [[Tokenization|tokenizer]], since the number of tokens $$T$$ for the same text changes with it. For deployed language models, task benchmarks and human or model-graded preferences carry most of the weight.

## Choosing a metric

The metric should come from the decision the model supports, and it should be fixed before looking at test results. A few rules of thumb follow from the sections above. With balanced classes and equal error costs, accuracy is fine. With rare positives, report precision and recall at the operating threshold and show the PR curve; add AP if only the top of the list is used, and ROC AUC if the whole ranking matters or the prevalence differs. When probabilities feed decisions, report calibration and log loss as well. And whatever the metric, report its uncertainty: as [[Train, Validation and Test Sets]] shows, an accuracy measured on 1,000 examples carries a 95% interval of about $$\pm 2$$ points, and rates measured on a rare class carry a much wider one ([Each rate has its own sample size](#each-rate-has-its-own-sample-size)). To compare two models, put the interval on the *difference*: in Figure 2, a paired bootstrap over the 899 digits puts the forest's AUC lead of 0.019 between 0.010 and 0.030, so its better ranking is not luck.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Of 200 emails, 40 are spam. A filter flags 25 emails, 20 of which are spam. Compute its precision, recall and F1.</summary>

$$\mathrm{TP} = 20$$, $$\mathrm{FP} = 5$$, $$\mathrm{FN} = 20$$. Precision $$= 20/25 = 0.8$$, recall $$= 20/40 = 0.5$$, and $$F_1 = 2 \times 0.8 \times 0.5 / 1.3 = 0.62$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is F1 the harmonic mean of precision and recall rather than their ordinary average?</summary>

The harmonic mean is dominated by the smaller of the two, so a model cannot score well by being excellent on one and useless on the other. Flagging everyone at prevalence 0.01 gives $$R = 1$$ and $$P = 0.01$$: the plain average is 0.505, while $$F_1 = 0.0198$$ (see [F1 and the threshold](#f1-and-the-threshold)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A classifier has a test AUC of 0.99. Does that mean its predicted probabilities can be taken at face value?</summary>

No. AUC only depends on how the scores rank positives against negatives; any strictly increasing transformation of the scores leaves it unchanged. In Figure 2 the random forest has the better AUC but the worse calibration. Check a reliability diagram or the ECE (see [Calibration](#are-the-probabilities-right-calibration)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On a balanced validation set (half positives) a detector has recall 0.9 and false-positive rate 0.1, so precision 0.9. What precision should you expect in deployment, where only 1% of cases are positive?</summary>

Recall and FPR do not depend on prevalence, so plug them into the formula with $$\pi = 0.01$$:

$$
\text{precision} = \frac{0.9 \times 0.01}{0.9 \times 0.01 + 0.1 \times 0.99} = \frac{0.009}{0.108} \approx 0.083 .
$$

Only about one alarm in twelve will be real, although the model has not changed.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Positives score 0.8 and 0.4; negatives score 0.6, 0.3 and 0.1. Compute the AUC without drawing the curve.</summary>

Count positive-negative pairs in which the positive scores higher. There are $$2 \times 3 = 6$$ pairs; 0.8 beats all three negatives and 0.4 beats two, so $$\mathrm{AUC} = 5/6 \approx 0.83$$.

</details>

## Learn more

- [CS229 cheatsheets (Amidi)](https://stanford.edu/~shervine/teaching/cs-229/): the "Machine learning tips and tricks" sheet (confusion matrix, ROC, AUC, metrics).
- [An Introduction to Statistical Learning](https://www.statlearning.com/): ch. 4 (Classification), the discussion of error types, thresholds and the ROC curve.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, the decision theory chapter (ROC and precision–recall curves).
- Davis and Goadrich (2006), [The Relationship Between Precision-Recall and ROC Curves](https://doi.org/10.1145/1143844.1143874): when the two curves agree and when their areas do not.
- McDermott et al. (2024), [A Closer Look at AUROC and AUPRC under Class Imbalance](https://arxiv.org/abs/2401.06091): how the two areas weigh mistakes, and why AP is not automatically the better choice when positives are rare.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Three views of two classifiers that answer "is this digit an 8?", trained on half of the 1,797 scikit-learn digits and tested on the other 899, of which 87 are 8s. (a) ROC curves. The random forest ranks better than logistic regression (AUC 0.996 against 0.977). At t = 0.5 logistic regression flags 74 digits: TP = 62, FP = 12, FN = 25, TN = 800, so recall 0.71 at an FPR of 0.015.

(b) Precision-recall curves for logistic regression. At the test prevalence of 9.7% its precision at t = 0.5 is 0.84 and its AP 0.84. The lighter curve takes the same TPR and FPR at every threshold and applies the prevalence formula above for a deployment where only 1% of digits are 8s. The ROC curve would not move, but precision at t = 0.5 falls to 0.33 and AP to 0.49. The dotted lines are the AP of a random scorer, which equals the prevalence.

(c) Reliability diagrams. Logistic regression is close to calibrated (ECE 0.011). The forest is underconfident: of the digits it gives a probability between 0.5 and 0.9, every one is an 8 (ECE 0.062). The model with the better AUC is the worse calibrated one, and the AUC cannot show it. The Brier score, which rewards ranking as well as calibration, still prefers the forest (0.026 against 0.031, lower is better).

</div>
