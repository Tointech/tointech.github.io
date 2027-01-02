---
title: Evaluation Metrics
updated: 2027-01-02
order: 6
tags: [foundations, evaluation]
aliases: [Precision and Recall, ROC, AUC]
---

> **Why it matters.** To judge a model we need a number that fits its purpose, and the share of correct answers is often the wrong one. Suppose a cancer screen tells everybody that they are healthy. If 1% of the people are sick, 99% of its answers are correct, and it misses every patient. This note explains numbers that show such failures: how many of the alarms are right (precision), how many of the sick are found (recall), how well the model ranks people by risk, and whether its probabilities can be believed.

**Builds on:** [[Train, Validation and Test Sets]] · [[Overfitting and Generalization]] · [[Loss Functions]] · [[Bayes' Theorem]]<br>**Leads to:** [[Logistic Regression]] · [[Decision Trees and Ensembles]] · [[Language Models]] · [[Multiple Instance Learning]] · [[Data Quality]] · [[Calibration and Uncertainty]] · [[Experiments and Statistics]] · [[Evaluating LLMs]] · [[Object Detection]]
{: .nb-path}

## When 99% accuracy means nothing

A screening test is run on 1,000 patients, of whom 10 are sick. A model that answers "healthy" for everyone is right 990 times: **accuracy** 0.99. It never finds a single sick patient. Accuracy, the fraction of correct predictions, counts every example equally, so when one class makes up 99% of the data it mostly measures how well you predict that class. The same happens whenever the cases we look for are rare: fraud among card payments, faulty parts in a factory, or the few documents that answer a search.

The fix is to count the two kinds of mistakes separately, and to ask which one you care about. Missing a cancer (a false negative) and sending a healthy patient for a biopsy (a false positive) have very different costs. Accuracy treats both as one mistake, so it cannot tell you which of them a model makes.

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

Take a binary classifier, one that chooses between two classes. The class we are looking for is called "positive" (sick, fraud, relevant) and the other one "negative". Positive does not mean good here; it means "found", as in a positive medical test. Every prediction falls into one of four cells:

| | predicted positive | predicted negative |
|---|---|---|
| **actually positive** | true positive (TP) | false negative (FN) |
| **actually negative** | false positive (FP) | true negative (TN) |

The first word says whether the prediction was right, the second what was predicted. The basic metrics are ratios of these four counts. "Flagged" means predicted positive:

- **Precision** $$= \mathrm{TP} / (\mathrm{TP} + \mathrm{FP})$$: of the cases the model flagged, the fraction that are really positive. "When it raises an alarm, how often is it right?"
- **Recall** $$= \mathrm{TP} / (\mathrm{TP} + \mathrm{FN})$$, also called sensitivity or **true-positive rate** (TPR): of the real positives, the fraction it caught.
- **Specificity** $$= \mathrm{TN} / (\mathrm{TN} + \mathrm{FP})$$: of the real negatives, the fraction it correctly did not flag. One minus specificity is the **false-positive rate** (FPR), $$\mathrm{FP} / (\mathrm{FP} + \mathrm{TN})$$.
- **Accuracy** $$= (\mathrm{TP} + \mathrm{TN}) / N$$, where $$N$$ is the number of all cases: the fraction of all answers that are right.

Precision and recall share the numerator TP but have different denominators: precision divides by the predicted positives (a column), recall by the actual positives (a row).

## Screening 1,000 patients by hand

Back to the 1,000 patients with 10 sick, and the threshold of 0.5 in the figure. The model flags 30 patients, and 8 of them are among the 10 sick. Fill in the matrix: $$\mathrm{TP} = 8$$; the other 22 flagged are healthy, so $$\mathrm{FP} = 22$$; 2 sick patients were missed, $$\mathrm{FN} = 2$$; and $$\mathrm{TN} = 1000 - 8 - 22 - 2 = 968$$.

- Precision $$= 8 / 30 = 0.267$$: only about one alarm in four is real.
- Recall $$= 8 / 10 = 0.80$$: it catches four of every five sick patients.
- FPR $$= 22 / 990 = 0.022$$: it bothers about 2% of healthy patients.
- Accuracy $$= (8 + 968) / 1000 = 0.976$$, *lower* than the 0.99 of "always healthy", although this model finds 8 sick patients and the other one finds none.

### Precision depends on how rare positives are

Recall is computed from the sick people only, and FPR from the healthy people only. So neither depends on how many sick people there are compared with healthy ones. Precision is computed from everyone who was flagged, a mix of both groups, so it does.

Take the same model to a higher-risk population, where 100 of 1,000 people are sick instead of 10. Its recall is still 0.80 and its FPR still 0.022:

| | 10 sick in 1,000 | 100 sick in 1,000 |
|---|---|---|
| sick people flagged | $$0.8 \times 10 = 8$$ | $$0.8 \times 100 = 80$$ |
| healthy people flagged | $$0.022 \times 990 \approx 22$$ | $$0.022 \times 900 \approx 20$$ |
| precision | $$8/30 = 0.267$$ | $$80/100 = 0.80$$ |

Nothing about the model changed; the population did. The share of positives in a population is called the **prevalence**, here 1% and 10%. Always report it together with a precision, because the same model can have a precision of 0.267 or 0.80. Be careful with a validation set in which someone has made the two classes equally large: its precision will be much better than the one you get in real use, where positives are rare.

[[Bayes' Theorem]] gives the same calculation as a formula, with prevalence $$\pi = P(\text{positive})$$:

$$
\text{precision} = P(\text{positive} \mid \text{flagged}) = \frac{\mathrm{TPR}\cdot \pi}{\mathrm{TPR} \cdot \pi + \mathrm{FPR} \cdot (1 - \pi)} .
$$

With $$\mathrm{TPR} = 0.8$$ and $$\mathrm{FPR} = 0.022$$, this is $$0.008 / (0.008 + 0.022) = 0.267$$ at $$\pi = 0.01$$ and $$0.08 / (0.08 + 0.02) = 0.80$$ at $$\pi = 0.1$$, as in the table.

The calculation assumes that each class looks the same in both populations and only the mix changes (this is *label shift*, see [[Distribution Shift]]). If the new population also has harder positives or different negatives, TPR and FPR change too and must be measured again.

### Each rate has its own sample size

The screen covered 1,000 people, but its recall rests on only the 10 who are sick. With so few, 8 out of 10 is a rough estimate: if the model were tested on many more sick people, its recall could turn out anywhere from 0.49 to 0.94 (the 95% interval; the box below shows how it is computed).

<details class="nb-more" markdown="1">
<summary markdown="span">How the intervals are computed (Wilson interval)</summary>

The screen covered 1,000 cases, but its recall rests on only the 10 positives and its precision on the 30 alarms. A rate $$\hat p$$ measured on $$n$$ independent cases has standard error $$\sqrt{\hat p (1 - \hat p) / n}$$, where $$n$$ is the denominator of that rate, not the size of the test set. With counts this small, the usual "plus or minus 1.96 standard errors" breaks down: for the recall it gives $$0.8 \pm 1.96 \sqrt{0.8 \times 0.2 / 10} = 0.8 \pm 0.25$$, so 0.55 to 1.05, and a recall cannot exceed 1. The **Wilson interval** stays between 0 and 1 and holds up for small counts. With $$z = 1.96$$ for 95%, its two ends are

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

The accuracy rests on all 1,000 cases and is known to within about one percentage point. The recall is known so poorly that the top of its interval is almost twice the bottom. Testing 1,000 more healthy people would not help the recall; only more sick people would. So plan a test set by counting positives. With 100 of them, a recall of 0.8 has a standard error of $$\sqrt{0.8 \times 0.2 / 100} = 0.04$$, so it is known to within about 8 points ($$1.96 \times 0.04$$).

These formulas hold for a simple fraction of independent cases. The metrics of the next sections (F1, AUC, AP) are not simple fractions. For them, use the **bootstrap**: draw many random test sets of the same size from your own test set, with replacement, and see how much the metric varies ([[Experiments and Statistics#The bootstrap|Experiments and Statistics]]). And if the test set has several samples per source, such as many frames from one video, the cases are not independent and all of these intervals are too narrow: then draw whole videos at random, not single frames.

## F1 and the threshold

Most classifiers output a score, such as a probability $$\hat p(x)$$ from [[Logistic Regression]], and predict positive when the score is at least a **threshold** $$t$$. Software usually sets $$t = 0.5$$, but nothing makes this the right value for your problem. Lowering $$t$$ flags more cases: recall goes up (fewer misses) and precision usually goes down (more false alarms). Raising $$t$$ does the opposite. Choosing $$t$$ is a decision about costs (worked out in [[Data Quality#Threshold moving|Data Quality]]), and it should be made on validation data, not test data ([[Train, Validation and Test Sets]]).

When one number is needed, the **F1 score** combines precision $$P$$ and recall $$R$$. It is their harmonic mean: take one over each, average, and take one over the result:

$$
F_1 = \frac{2}{1/P + 1/R} = \frac{2PR}{P + R} .
$$

Why not the ordinary average? Because one excellent value could then hide a terrible one. Take a classifier that flags everyone in a population where 1% are sick. It finds all the sick, so $$R = 1$$, but only 1% of its alarms are right, so $$P = 0.01$$. The ordinary average is $$(1 + 0.01)/2 = 0.505$$, which looks acceptable. The harmonic mean stays close to the smaller value: $$F_1 = 2 \times 0.01 \times 1 / 1.01 = 0.0198$$. For the screening model, with $$P = 0.267$$ and $$R = 0.8$$, $$F_1 = 2 \times 0.267 \times 0.8 / 1.067 = 0.40$$.

If missing a case is worse than a false alarm, use $$F_\beta = (1 + \beta^2) P R / (\beta^2 P + R)$$, which treats recall as $$\beta$$ times as important as precision. For screening, $$\beta = 2$$ is common: $$F_2 = 5 \times 0.267 \times 0.8 / (4 \times 0.267 + 0.8) = 0.57$$. Neither score uses TN, the healthy people who were left alone. That suits problems with rare positives, where TN is huge for any sensible model and would hide the differences.

## The ROC curve and AUC

Precision, recall and F1 describe one threshold. To judge the scores as a whole, look at all thresholds at once. Start with a threshold so high that nothing is flagged and lower it until everything is flagged. For each threshold, draw a point with the false-positive rate on the horizontal axis and the true-positive rate (recall) on the vertical axis. That is the **ROC curve** (receiver operating characteristic, a name from radar engineering). It starts at $$(0, 0)$$, ends at $$(1, 1)$$, and a better classifier bows toward the top-left corner $$(0, 1)$$: all positives caught, no false alarms.

Take ten examples, four positive and six negative, with model scores

- positives: 0.9, 0.8, 0.55, 0.4;
- negatives: 0.7, 0.5, 0.35, 0.3, 0.2, 0.1.

Sort all ten by score and lower the threshold one example at a time. Each positive that is passed moves the curve up by $$1/4$$, because it is one of four, and each negative moves it right by $$1/6$$, because it is one of six. From the highest score to the lowest, the order is P, P, N, P, N, P, N, N, N, N (P for positive, N for negative). This draws the staircase in Figure 1. At $$t = 0.5$$ (flag the five scores $$\ge 0.5$$), three positives and two negatives are flagged: TPR $$= 3/4$$, FPR $$= 2/6$$, precision $$3/5$$.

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

The **area under the ROC curve** (AUC) can be read as a probability:

$$
\mathrm{AUC} = P\big(S^{+} > S^{-}\big),
$$

the probability that a randomly chosen positive gets a higher score than a randomly chosen negative ($$S^{+}$$ and $$S^{-}$$ are their scores; ties count one half).

Here is the reason. Every time the falling threshold passes a negative, the curve moves one step to the right. Its height at that moment is the share of positives that scored higher than that negative. All steps have the same width, so the area under the curve is the average of these heights: the share of positives that beat a negative, averaged over all negatives.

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

**Check by counting pairs.** There are $$4 \times 6 = 24$$ positive-negative pairs. Count the pairs in which the positive has the higher score. The positive with score 0.9 beats all 6 negatives, 0.8 beats all 6, 0.55 beats 5 (all but 0.7), and 0.4 beats 4 (all but 0.7 and 0.5). The total is $$6 + 6 + 5 + 4 = 21$$, so $$\mathrm{AUC} = 21/24 = 0.875$$: exactly the shaded area in Figure 1.

So AUC measures **ranking** quality only. If you halve every score, the order stays the same and so does the AUC, although a probability of 0.9 has become 0.45. So AUC says nothing about whether the probabilities are right, and nothing about which threshold to use. Random scores give 0.5 on average, and a perfect ranking gives 1. Below 0.5 the negatives tend to score higher than the positives, so reversing the order would be better.

### The precision-recall curve for rare positives

The ROC curve does not depend on how rare the positives are, because TPR and FPR are each computed within one class. That is useful for comparing results on datasets with different prevalence. But it can hide how many alarms are false when positives are rare. In the screening example, an FPR of 0.022 looks small on the ROC plot, yet it means 22 false alarms against only 8 true ones. The **precision-recall curve** shows this. It is drawn in the same way, with one point per threshold, but with recall on the horizontal and precision on the vertical axis. The area under it is summarized by the **average precision** (AP), the average of the precision values at each positive (computed below). AP is the usual summary for search engines and for finding objects in images. Random scores have an AP about equal to the prevalence $$\pi$$, not 0.5. So an AP of 0.3 is poor if half of the cases are positive, and far better than chance if 1% are.

**ROC AUC or AP?** Both score the same ranking. On one test set, if one model's ROC curve is above another's everywhere, its precision-recall curve is above the other's too, and the reverse (Davis and Goadrich, 2006). When the curves cross, the two numbers can disagree, because they weigh mistakes differently.

Take ten examples, two of them positive, so there are $$2 \times 8 = 16$$ positive-negative pairs. Two models rank the examples from highest to lowest score. To get the AP, go down the list and stop at each positive. The precision there is the share of positives among the examples seen so far, and AP is the mean of these precisions. Model A has its positives in places 1 and 6. At place 1 the precision is 1 of 1, at place 6 it is 2 of 6. For the AUC, its first positive beats all 8 negatives, and the one in place 6 beats the 4 below it, so it wins $$8 + 4 = 12$$ pairs. In model B each positive has two negatives above it, so it wins $$6 + 6 = 12$$:

| Model | Ranks of the positives | Pairs won | AUC | AP |
|---|---|---|---|---|
| A | 1st and 6th | 12 of 16 | $$0.75$$ | $$(1/1 + 2/6)/2 = 0.67$$ |
| B | 3rd and 4th | 12 of 16 | $$0.75$$ | $$(1/3 + 2/4)/2 = 0.42$$ |

AUC counts every misordered pair the same, so the models tie. AP usually punishes a mistake more the closer it is to the top of the list (McDermott et al., 2024), so it prefers A, which has a positive in first place.

So rare positives alone are not a reason to prefer AP. What decides is how the scores will be used:

- If only the top of the list will be acted on, as in search, report AP.
- If the whole ranking matters, or the test sets have different prevalence, report AUC.

## Are the probabilities right? Calibration

A model is **calibrated** if, among all cases where it predicts probability 0.8, about 80% are positive. This matters whenever the probability itself is used, for example when a doctor treats only patients whose risk is above 20%, or when a system passes a case to a person because its own answer is too unsure. AUC cannot show whether a model is calibrated, since it only uses the order of the scores.

To check, sort the predictions into groups (bins) by predicted probability: 0 to 0.1, 0.1 to 0.2, and so on. In each bin compare the average predicted probability with the observed fraction of positives. Plotting one against the other gives a **reliability diagram**; a calibrated model lies on the diagonal.

The **expected calibration error** (ECE) turns the diagram into one number: the average gap, weighted by bin size. Suppose 100 predictions fall into two bins:

- 60 predictions average 0.9, and 80% of them are positive: a gap of 0.1.
- 40 predictions average 0.3, and 35% of them are positive: a gap of 0.05.

The first bin holds 60% of the predictions and the second 40%, so the ECE is $$0.6 \times 0.1 + 0.4 \times 0.05 = 0.08$$. In general,

$$
\mathrm{ECE} = \sum_{b} \frac{n_b}{N} \big\lvert \mathrm{acc}_b - \mathrm{conf}_b \big\rvert ,
$$

where bin $$b$$ holds $$n_b$$ of the $$N$$ predictions, $$\mathrm{conf}_b$$ is their mean predicted probability and $$\mathrm{acc}_b$$ the fraction of them that are really positive. (With more than two classes, the usual version bins by the probability of the predicted class, and $$\mathrm{acc}_b$$ is then the accuracy in the bin: see [[Calibration and Uncertainty]].)

Large neural networks that classify are often **overconfident**: they say 95% and are right less often than that. They are trained with cross-entropy, which still falls a little when a correct answer is given with even more confidence, so training keeps pushing the probabilities toward 0 and 1 ([[Softmax]]). A simple repair is **temperature scaling**. The network computes a raw score, a logit, for each class before turning the scores into probabilities. Divide all logits by one number $$T > 1$$, and the probabilities move closer together. With two classes, a logit of 3 means a probability of 0.95; divided by $$T = 2$$ it is 1.5, which means 0.82. Choose the $$T$$ that gives the lowest log loss (defined below) on the validation set. The order of the classes stays the same, so the predicted class does not change, and with two classes the AUC does not change either.

Two metrics depend on both the order of the scores and the calibration. The **log loss** is the cross-entropy of [[Loss Functions]]. The **Brier score** is the mean squared error between the predicted probability and the label, 0 or 1: predicting 0.8 for a case that turns out positive costs $$(0.8 - 1)^2 = 0.04$$. Both are smallest, on average, when the model predicts the true probabilities. Metrics with this property are called *proper scoring rules*.

Figure 2 puts the last three sections together on a real task: deciding whether a handwritten digit is an 8.

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluation-metrics-digits.png" alt="Three panels. a: ROC curves of logistic regression (AUC 0.977) and a random forest (AUC 0.996) for detecting the digit 8 among 899 test digits, both hugging the top-left corner, with the threshold 0.5 of logistic regression marked at a true-positive rate of 0.71. b: precision-recall curves of logistic regression at the test prevalence of 9.7% (average precision 0.84) and recomputed for a prevalence of 1% (average precision 0.49); at threshold 0.5 the precision drops from 0.84 to 0.33. c: reliability diagram; logistic regression follows the diagonal (ECE 0.011), while the random forest lies above it, with every digit it gives a probability between about 0.5 and 0.9 actually an 8 (ECE 0.062)." loading="lazy">
<figcaption>Figure 2. Two classifiers answer "is this digit an 8?" on 899 test digits: [[Logistic Regression]], a linear model, and a random forest, an average of many decision trees ([[Decision Trees and Ensembles]]). (a) The random forest ranks better: AUC 0.996 against 0.977. (b) For logistic regression: if 8s were only 1% of the digits, the ROC curve would stay the same, but the precision at threshold 0.5 would drop from 0.84 to 0.33 (lighter curve). (c) The forest ranks better, but its probabilities are further from the observed frequencies: ECE 0.062 against 0.011. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, as bundled with scikit-learn. Figure drawn for this notebook.</span></figcaption>
</figure>

## More than two classes

With $$K$$ classes the confusion matrix is $$K \times K$$, and precision and recall are computed per class (that class against the rest). Two ways to average them:

- **Macro**-averaging takes the plain mean over classes, so a rare class counts as much as a common one. With recall 0.9 on a class of 90 examples and 0.5 on a class of 10, the macro recall is $$(0.9 + 0.5)/2 = 0.7$$.
- **Micro**-averaging first adds up the TP, FP and FN counts of all classes. In the example, $$81 + 5 = 86$$ of 100 examples are found, so the micro recall is 0.86. If every example has exactly one label, each mistake is a false negative for one class and a false positive for another. Micro-averaged precision, recall and F1 are then all equal to the accuracy.

When some classes are rare and you care about them, report macro scores. With very many classes, such as the 1,000 of the image dataset ImageNet, **top-5 accuracy** counts a prediction as correct if the true class is among the five highest scores.

## Regression and language models

When the model predicts a number, compare the prediction $$\hat y_i$$ with the true value $$y_i$$ for each of the $$N$$ examples. The error is $$e_i = y_i - \hat y_i$$:

- **MSE** (mean squared error) $$= \frac{1}{N} \sum_i e_i^2$$. Its square root, the **RMSE**, has the unit of $$y$$, for example euros instead of euros squared. Because of the squares, a few large errors can make up most of it.
- **MAE** (mean absolute error) $$= \frac{1}{N} \sum_i \lvert e_i \rvert$$. Here an error counts in proportion to its size, so single extreme values matter less.
- $$R^2 = 1 - \mathrm{MSE} / \operatorname{Var}(y)$$ compares the model with one that always predicts the mean of $$y$$, whose MSE is the variance $$\operatorname{Var}(y)$$. $$R^2 = 1$$ means no errors, and $$R^2 = 0.8$$ means that the MSE is 80% lower than that of the mean. It is 0 for the mean itself and negative for anything worse.

For example, the four errors $$(1, -1, 2, -10)$$ give MSE $$= (1 + 1 + 4 + 100)/4 = 26.5$$, RMSE $$= \sqrt{26.5} = 5.15$$ and MAE $$= (1 + 1 + 2 + 10)/4 = 3.5$$. The single error of 10 contributes 100 of the 106 in the MSE, but only 10 of the 14 in the MAE.

[[Language Models]] read a text and predict its next **token**, a word or a piece of a word. Take a text of $$T$$ tokens that was not used for training. For each token $$x_t$$, look up the probability $$p(x_t \mid x_{<t})$$ that the model gave it after reading the tokens before it, $$x_{<t}$$. The average of $$-\log p$$ is the model's loss per token, and $$e$$ to the power of this loss is the **perplexity**:

$$
\mathrm{PPL} = \exp\Big( -\frac{1}{T} \sum_{t=1}^{T} \log p(x_t \mid x_{<t}) \Big).
$$

Suppose a model knew nothing and gave every one of $$V$$ possible tokens the same probability $$1/V$$. Its loss would be $$\log V$$ and its perplexity $$V$$. So a perplexity can be read as the number of tokens the model is still choosing between. An average loss of 2.0 gives $$e^{2} = 7.39$$: the model is as unsure as if it chose evenly among about 7 tokens. Compare perplexities only between models that cut text into tokens in the same way (the same [[Tokenization|tokenizer]]), because the average is taken per token. Perplexity does not tell you whether a chatbot gives useful answers. For that, people use sets of test tasks and let humans or other models judge the answers ([[Evaluating LLMs]]).

## Choosing a metric

Choose the metric from what the model will be used for, and fix it before you look at the test results. Otherwise you may pick, without meaning to, the metric that happens to look best. The sections above give these rules:

- **Both classes are common and both mistakes cost the same:** accuracy is enough.
- **Positives are rare:** report precision and recall at the threshold you will use, and show the precision-recall curve. Add AP if only the top of the list is used. Add the ROC AUC if the whole ranking matters or the prevalence differs between test sets.
- **The probabilities themselves are used:** also report the calibration and the log loss.

Whatever the metric, report how uncertain it is. As [[Train, Validation and Test Sets]] shows, an accuracy measured on 1,000 examples has a 95% interval of about $$\pm 2$$ points, and a rate measured on a rare class has a much wider one ([Each rate has its own sample size](#each-rate-has-its-own-sample-size)). To compare two models, compute the interval of the *difference* between them. In Figure 2 the forest's AUC is ahead by $$0.996 - 0.977 = 0.019$$. Draw the 899 test digits again many times with replacement, and compute the lead of the forest each time on the same digits for both models (a paired bootstrap). In 95% of the cases the lead is between 0.010 and 0.030. This range does not contain 0, so the better ranking is hard to explain by luck.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Of 200 emails, 40 are spam. A filter flags 25 emails, 20 of which are spam. Compute its precision, recall and F1.</summary>

Of the 25 flagged emails 20 are spam, so $$\mathrm{TP} = 20$$ and $$\mathrm{FP} = 25 - 20 = 5$$. Of the 40 spam emails 20 were missed, so $$\mathrm{FN} = 40 - 20 = 20$$. Precision $$= 20/25 = 0.8$$, recall $$= 20/40 = 0.5$$, and $$F_1 = 2 \times 0.8 \times 0.5 / 1.3 = 0.62$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is F1 the harmonic mean of precision and recall rather than their ordinary average?</summary>

The harmonic mean stays close to the smaller of the two, so a model cannot score well by being excellent on one and useless on the other. Flagging everyone at prevalence 0.01 gives $$R = 1$$ and $$P = 0.01$$: the plain average is 0.505, while $$F_1 = 0.0198$$ (see [F1 and the threshold](#f1-and-the-threshold)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A classifier has a test AUC of 0.99. Does that mean its predicted probabilities can be taken at face value?</summary>

No. AUC only depends on how the scores rank positives against negatives; halving all scores would leave it at 0.99 and make every probability wrong. In Figure 2 the random forest has the better AUC but the worse calibration. Check a reliability diagram or the ECE (see [Calibration](#are-the-probabilities-right-calibration)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On a balanced validation set (half positives) a detector has recall 0.9 and false-positive rate 0.1, so precision 0.9. What precision should you expect in deployment, where only 1% of cases are positive?</summary>

Recall and FPR do not depend on prevalence, so recall stays 0.9 and the FPR stays 0.1. Put them into the formula with prevalence $$\pi = 0.01$$:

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

**Figure 2: all the numbers.** Three views of two classifiers that answer "is this digit an 8?", trained on half of the 1,797 scikit-learn digits and tested on the other 899, of which 87 are 8s. (a) ROC curves. The random forest ranks better than logistic regression (AUC 0.996 against 0.977). At t = 0.5 logistic regression flags 74 digits: TP = 62, FP = 12, FN = 25, TN = 800, so recall is 62/87 = 0.71 and the FPR is 12/812 = 0.015.

(b) Precision-recall curves for logistic regression. At the test prevalence of 9.7% its precision at t = 0.5 is 0.84 and its AP 0.84. The lighter curve takes the same TPR and FPR at every threshold and applies the prevalence formula above for a deployment where only 1% of digits are 8s. The ROC curve would not move, but precision at t = 0.5 falls to 0.33 and AP to 0.49. The dotted lines are the AP of a random scorer, which equals the prevalence.

(c) Reliability diagrams. Logistic regression is close to calibrated (ECE 0.011). The forest is underconfident, which means that its probabilities are too cautious: of the digits it gives a probability between 0.5 and 0.9, every one is an 8 (ECE 0.062). The model with the better AUC is the worse calibrated one, and the AUC cannot show it. The Brier score, which rewards ranking as well as calibration, still prefers the forest (0.026 against 0.031, lower is better).

</div>
