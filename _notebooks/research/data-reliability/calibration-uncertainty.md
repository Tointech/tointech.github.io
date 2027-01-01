---
title: Calibration and Uncertainty
updated: 2027-01-01
order: 4
tags: [data-reliability, uncertainty]
aliases: [Calibration, Uncertainty Estimation, Temperature Scaling, Conformal Prediction]
---

> **Why it matters.** A fraud detector that says "92% fraud" is only useful if, among all transactions where it says 92%, about 92% really are fraud, and if it can say "I don't know" on inputs unlike anything it has seen. Modern networks are accurate but often overconfident, and their confidence is worst exactly where they are wrong: on unusual or shifted inputs. This note is about measuring that, fixing it cheaply, separating the kinds of uncertainty, turning scores into guarantees, and doing the same for text that a model generates.

**Builds on:** [[Evaluation Metrics]] · [[Softmax]] · [[Cross-Entropy and KL Divergence]] · [[Mutual Information]] · [[Data Quality]] · [[Distribution Shift]]<br>**Leads to:** [[Interpretability]] · [[Active Learning]] · [[Gaussian Processes]]
{: .nb-path}

## What calibrated means

A classifier outputs a probability vector $$\hat p(x)$$ over $$K$$ classes. Its prediction is $$\hat y = \arg\max_k \hat p_k(x)$$ and its **confidence** is $$\hat c = \max_k \hat p_k(x)$$. The model is (top-label) **calibrated** if, for every confidence level $$c$$,

$$
P\big(Y = \hat y \mid \hat c = c\big) = c .
$$

In words: of all the cases where it says 80%, 80% are right. Calibration is separate from accuracy. A model that predicts the class frequencies for every input is perfectly calibrated and useless; a perfect ranker can be badly calibrated. [[Evaluation Metrics]] introduced the reliability diagram and the expected calibration error briefly; here we look at them closely, then at how to fix calibration and what to do beyond it.

A second notion, **classwise** calibration, asks the same for every class probability $$\hat p_k$$, not only the top one. Neither implies the other: Kull et al. (2019) show a CIFAR-10 network that, after temperature scaling (below), is nearly calibrated for its top label and still systematically off for single classes. Classwise calibration matters when the full vector is used, for example to compute the expected cost of a decision or to combine models.

## Reliability diagrams and ECE

Calibration is a statement about a conditional probability, so measuring it needs grouping. Sort the $$N$$ test predictions into $$B$$ bins by confidence (typically 10 or 15 equal-width bins). In bin $$b$$ with $$n_b$$ predictions, compute the mean confidence $$\mathrm{conf}_b$$ and the accuracy $$\mathrm{acc}_b$$. A **reliability diagram** plots accuracy against confidence; a calibrated model sits on the diagonal. The **expected calibration error** is the weighted average gap,

$$
\mathrm{ECE} = \sum_{b=1}^{B} \frac{n_b}{N}\, \big\lvert \mathrm{acc}_b - \mathrm{conf}_b \big\rvert .
$$

### ECE of a hundred predictions by hand

Say 100 test predictions fall into three non-empty bins:

| bin | count | mean confidence | accuracy | gap |
|---|---|---|---|---|
| 0.6–0.7 | 20 | 0.65 | 0.55 | 0.10 |
| 0.8–0.9 | 30 | 0.85 | 0.70 | 0.15 |
| 0.9–1.0 | 50 | 0.97 | 0.88 | 0.09 |

Then

$$
\mathrm{ECE} = 0.2 \cdot 0.10 + 0.3 \cdot 0.15 + 0.5 \cdot 0.09 = 0.02 + 0.045 + 0.045 = 0.11 .
$$

The average confidence is $$0.87$$ and the accuracy $$0.76$$; their difference is also $$0.11$$, because every bin errs in the same direction. When some bins are over- and some underconfident, ECE is larger than the overall gap, since the absolute value stops them from cancelling.

<figure class="nb-fig">
<svg viewBox="0 0 580 290" width="580" role="img" aria-label="Reliability diagram of an overconfident model whose logits are twice too large, before and after temperature scaling">
<line class="grid" x1="60" y1="206.0" x2="330" y2="206.0"/>
<line class="grid" x1="60" y1="162.0" x2="330" y2="162.0"/>
<line class="grid" x1="60" y1="118.0" x2="330" y2="118.0"/>
<line class="grid" x1="60" y1="74.0" x2="330" y2="74.0"/>
<line class="grid" x1="60" y1="30.0" x2="330" y2="30.0"/>
<line class="ax" x1="60" y1="250" x2="330" y2="250"/>
<line class="ax" x1="60" y1="250" x2="60" y2="30"/>
<text class="ts tc" x="60.0" y="266">0</text>
<text class="ts" x="54" y="254.0" text-anchor="end">0</text>
<text class="ts tc" x="114.0" y="266">0.2</text>
<text class="ts" x="54" y="210.0" text-anchor="end">0.2</text>
<text class="ts tc" x="168.0" y="266">0.4</text>
<text class="ts" x="54" y="166.0" text-anchor="end">0.4</text>
<text class="ts tc" x="222.0" y="266">0.6</text>
<text class="ts" x="54" y="122.0" text-anchor="end">0.6</text>
<text class="ts tc" x="276.0" y="266">0.8</text>
<text class="ts" x="54" y="78.0" text-anchor="end">0.8</text>
<text class="ts tc" x="330.0" y="266">1</text>
<text class="ts" x="54" y="34.0" text-anchor="end">1</text>
<text class="t tc" x="195.0" y="284">predicted probability</text>
<text class="t" x="8" y="18">observed frequency</text>
<rect class="f1" fill-opacity="0.35" x="61.0" y="208.9" width="25.0" height="41.1"/>
<rect class="f1" fill-opacity="0.35" x="88.0" y="184.9" width="25.0" height="65.1"/>
<rect class="f1" fill-opacity="0.35" x="115.0" y="169.5" width="25.0" height="80.5"/>
<rect class="f1" fill-opacity="0.35" x="142.0" y="156.9" width="25.0" height="93.1"/>
<rect class="f1" fill-opacity="0.35" x="169.0" y="145.5" width="25.0" height="104.5"/>
<rect class="f1" fill-opacity="0.35" x="196.0" y="134.5" width="25.0" height="115.5"/>
<rect class="f1" fill-opacity="0.35" x="223.0" y="123.1" width="25.0" height="126.9"/>
<rect class="f1" fill-opacity="0.35" x="250.0" y="110.5" width="25.0" height="139.5"/>
<rect class="f1" fill-opacity="0.35" x="277.0" y="95.1" width="25.0" height="154.9"/>
<rect class="f1" fill-opacity="0.35" x="304.0" y="71.1" width="25.0" height="178.9"/>
<line class="cm thick dash" x1="60" y1="250" x2="330" y2="30"/>
<path class="c2 thick" d="M61.4,235.4 L64.0,225.8 L66.8,219.6 L69.5,214.8 L72.2,210.8 L74.8,207.2 L77.5,204.1 L80.2,201.2 L83.0,198.6 L85.7,196.2 L88.3,193.9 L91.0,191.7 L93.8,189.7 L96.5,187.7 L99.2,185.8 L101.8,184.0 L104.6,182.3 L107.2,180.6 L110.0,179.0 L112.7,177.4 L115.3,175.9 L118.0,174.4 L120.8,173.0 L123.5,171.5 L126.2,170.2 L128.8,168.8 L131.6,167.5 L134.2,166.1 L136.9,164.9 L139.6,163.6 L142.3,162.3 L145.1,161.1 L147.8,159.9 L150.4,158.7 L153.2,157.5 L155.9,156.3 L158.6,155.1 L161.2,154.0 L163.9,152.8 L166.7,151.7 L169.4,150.5 L172.1,149.4 L174.8,148.3 L177.4,147.2 L180.2,146.1 L182.9,145.0 L185.6,143.9 L188.2,142.8 L190.9,141.7 L193.7,140.6 L196.3,139.4 L199.1,138.3 L201.8,137.2 L204.5,136.1 L207.2,135.0 L209.9,133.9 L212.6,132.8 L215.3,131.7 L217.9,130.6 L220.7,129.5 L223.3,128.3 L226.1,127.2 L228.8,126.0 L231.4,124.9 L234.2,123.7 L236.8,122.5 L239.6,121.3 L242.2,120.1 L245.0,118.9 L247.7,117.7 L250.4,116.4 L253.0,115.1 L255.8,113.9 L258.4,112.5 L261.1,111.2 L263.9,109.8 L266.6,108.5 L269.2,107.0 L272.0,105.6 L274.6,104.1 L277.4,102.6 L280.1,101.0 L282.8,99.4 L285.5,97.7 L288.1,96.0 L290.9,94.2 L293.6,92.3 L296.2,90.3 L298.9,88.3 L301.6,86.1 L304.4,83.8 L307.1,81.4 L309.8,78.8 L312.5,75.9 L315.1,72.8 L317.9,69.2 L320.6,65.2 L323.2,60.4 L325.9,54.2 L328.6,44.6"/>
<line class="c2 thick" x1="350" y1="70" x2="374" y2="70"/>
<text class="t" x="380" y="74">before (T = 1)</text>
<line class="cm thick dash" x1="350" y1="96" x2="374" y2="96"/>
<text class="t" x="380" y="100">after T = 2 (diagonal)</text>
<rect class="f1" fill-opacity="0.35" x="350" y="114" width="24" height="12"/>
<text class="t" x="380" y="124">bin accuracy</text>
<text class="ts" x="350" y="160">says 0.95, right 0.81</text>
<text class="ts" x="350" y="176">says 0.05, right 0.19</text>
</svg>
<figcaption>Figure 1. A binary model whose logits are twice as large as they should be. When it says 0.95 it is right 81% of the time, when it says 0.05 the event still happens 19% of the time: the S-shaped curve below the diagonal at the top and above it at the bottom is the signature of overconfidence. Dividing the logits by T = 2 puts it exactly on the diagonal.</figcaption>
</figure>

### Reading ECE with care

ECE is an estimate, and a biased one. With few samples per bin, $$\lvert \mathrm{acc}_b - \mathrm{conf}_b \rvert$$ is positive even for a perfectly calibrated model, because sampling noise in $$\mathrm{acc}_b$$ never averages to zero inside an absolute value. Its value also depends on the number and placement of bins, and equal-mass bins (each holding the same number of predictions) often give a different number from equal-width ones. ECE ignores everything but the top label. So report the reliability diagram itself, a bin count, and a proper scoring rule alongside it: the **negative log-likelihood** or the **Brier score**, which are minimized in expectation by the true probabilities and so reward calibration and sharpness together ([[Evaluation Metrics]]). And compare ECE only between models evaluated on the same test set with the same binning.

## Why modern networks are overconfident

Guo et al. (2017) showed that deep networks of the ResNet era were much worse calibrated than older, smaller networks of lower accuracy, almost always in the overconfident direction. The mechanism follows from the cross-entropy loss. Once a training example is classified correctly, its loss $$-\log \hat p_y$$ can still be lowered by making $$\hat p_y$$ closer to 1, which by the [[Softmax]] means growing the gap between the logits. Nothing stops this except regularization, so with enough capacity and long training the network drives training NLL toward zero by inflating its logits. Validation accuracy may keep improving while validation NLL gets worse: the model ranks better but states its rankings with too much certainty. Guo et al. observed that more depth and width, batch normalization and less weight decay all made calibration worse.

Figure 2 shows the effect in their data.

<figure class="nb-fig">
<img src="/assets/img/notebook/calibration-uncertainty-reliability-diagrams.png" alt="Four panels for LeNet (1998, left column) and ResNet (2016, right column) on CIFAR-100. Top row: histograms of confidence; LeNet's are spread out, with average confidence and accuracy both near 0.5, while ResNet's pile up near 1.0, with average confidence near 0.9 and accuracy near 0.7. Bottom row: reliability diagrams; LeNet's blue bars sit close to the diagonal, while ResNet's bars sit well below it, with large pink gap regions. LeNet's test error is 44.9, ResNet's 30.6." width="520" loading="lazy">
<figcaption>Figure 2. An older and a modern network on CIFAR-100. Top: confidence histograms, with average confidence and accuracy marked; for LeNet they nearly coincide, while ResNet-110 is about 20 points more confident than it is accurate. Bottom: reliability diagrams (accuracy per confidence bin, as in Figure 1); the pink gaps show the ResNet's bars below the diagonal in almost every bin. The ResNet has the lower test error (30.6% against 44.9%) and the worse calibration.
<span class="nb-credit">Source: Guo, Pleiss, Sun and Weinberger (2017), <a href="https://arxiv.org/abs/1706.04599">On Calibration of Modern Neural Networks</a>, Fig. 1.</span></figcaption>
</figure>

Two common training choices push the other way. **Label smoothing** trains toward $$1 - \epsilon$$ instead of 1, so the loss stops rewarding larger logits beyond a point, which usually reduces overconfidence (and can overshoot into underconfidence). **Focal loss** ([[Data Quality]]) down-weights confident examples and has a similar effect. Neither replaces measuring calibration on held-out data.

Overconfidence is a common pattern, not a law. Minderer et al. (2021) compared newer ImageNet classifiers and found that some of the most accurate families, Vision Transformers and MLP-Mixers, were also among the best calibrated. Model size and the amount of pretraining did not fully explain the difference, which points to the architecture itself. So measure the model you use instead of assuming that its calibration is bad, or good.

## Temperature scaling

### The method

An overconfident network has logits that are too large, as the last section showed. The simplest repair is to shrink them all by the same factor.

The model in Figure 1 is an example: its logits are twice as large as they should be. For a logit of 3 it says $$\sigma(3) = 0.953$$. Divide the logit by 2 and it says $$\sigma(1.5) = 0.818$$, which is the right probability. The prediction is the same; only the confidence has changed.

**In general**, keep the trained network fixed and divide all its logits $$z$$ by one number $$T > 0$$, the temperature, before the softmax:

$$
\hat p_k(x; T) = \frac{e^{z_k / T}}{\sum_j e^{z_j / T}} .
$$

With $$T > 1$$ the distribution flattens and confidence drops; with $$T < 1$$ it sharpens. To choose $$T$$, try values on a held-out calibration set (the validation set is the usual choice) and keep the one with the lowest NLL.

**What stays the same.** Dividing by a positive constant preserves the order of the logits, so the predicted class and the accuracy are unchanged. For a binary model, so is the AUC.

**What can change.** With three or more classes, the order *between* examples can change. The logits $$(3, 2.5, -5)$$ and $$(3, 1.5, 1.5)$$ give top probabilities $$0.62$$ and $$0.69$$ at $$T = 1$$, but $$0.56$$ and $$0.51$$ at $$T = 2$$, so the more confident example is now the other one.

Temperature scaling has only one parameter and, in Guo et al.'s comparison, it was as good as or better than richer methods on most datasets.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["cat","dog","fox","rabbit"],"logits":[4.0,1.5,0.5,-1.0],"temperature":1}'></div>
<figcaption>Try it: with T = 1 these logits give the top class 0.89. Raise the temperature to 2 and it drops to about 0.65 while the ranking of the four classes stays the same; that is all temperature scaling does.</figcaption>
</figure>

### Why fitting T is easy

There is only one number to find, and the loss has a single valley. As a function of $$\beta = 1/T$$ the NLL is convex, because its second derivative is a variance and so never negative. A one-dimensional search (Newton steps, or L-BFGS) finds the global optimum in a few iterations.

<details class="nb-more" markdown="1">
<summary markdown="span">The two derivatives</summary>

Write $$\beta = 1 / T$$. For one example with true class $$y$$, the NLL as a function of $$\beta$$ is

$$
\ell(\beta) = -\beta z_y + \log \sum_j e^{\beta z_j} .
$$

Differentiate. The derivative of the log-sum-exp is a softmax-weighted average:

$$
\ell'(\beta) = -z_y + \sum_j \hat p_j\, z_j = \mathbb{E}_{\hat p}[z] - z_y ,
$$

and differentiating once more gives the variance of the logits under the model's distribution,

$$
\ell''(\beta) = \sum_j \hat p_j z_j^2 - \Big(\sum_j \hat p_j z_j\Big)^2 = \mathrm{Var}_{\hat p}(z) \ \ge 0 .
$$

</details>

Setting the derivative of the summed NLL to zero gives the optimality condition

$$
\sum_{i} z_{i, y_i} = \sum_{i} \mathbb{E}_{\hat p_i}\big[z_i\big] :
$$

at the best temperature, the logit of the true class equals on average the logit the model *expects* under its own distribution. An overconfident model puts its expectation on the top logit even when the true class is another one, so $$\mathbb{E}_{\hat p}[z]$$ is too large and the optimum moves to larger $$T$$.

### Other recalibration methods

- **Platt scaling** (binary) fits $$\sigma(a z + b)$$, a [[Logistic Regression]] on the logit; temperature scaling is the $$b = 0$$ multiclass special case. **Vector scaling** gives each class its own scale and bias; **matrix scaling** multiplies the logits by a full matrix and adds a bias. With $$K$$ classes they have $$2K$$ and $$K^2 + K$$ parameters, so they overfit small calibration sets, matrix scaling most of all.
- **Histogram binning** replaces each bin's confidence by its observed accuracy; **isotonic regression** fits the best monotone step function. Both are non-parametric and need more calibration data.

All of them are fit on one distribution. Under [[Distribution Shift]] calibration degrades, often more than accuracy: Ovadia et al. (2019) found that a model calibrated in-distribution becomes increasingly overconfident as the test data shifts further. A model recalibrated on data from one source (one site, device or time period) is not calibrated on another; recalibrate per deployment site when you have even a few hundred labelled cases there.

## Two kinds of uncertainty

Calibration asks whether the confidence numbers are honest on average. A different question is *why* the model is uncertain on a particular input. Two sources are worth separating.

- **Aleatoric uncertainty** is noise in the data itself: a borderline case that experts disagree on, a blurry photo. More training data does not remove it.
- **Epistemic uncertainty** is the model's ignorance: the input is unlike anything in training (a new camera, a rare subclass), so many settings of the parameters fit the training data equally well and disagree here. More data of this kind reduces it.

The distinction matters for what to do: aleatoric cases may need a second expert, epistemic ones need more data or should be flagged as out of distribution.

### The entropy decomposition

One way to tell the two kinds apart is to train several copies of the model, called an ensemble, and see whether they agree. Here are three copies and their probabilities for the positive class on two inputs:

| | member 1 | member 2 | member 3 | average |
|---|---|---|---|---|
| input A | 0.5 | 0.5 | 0.5 | 0.5 |
| input B | 0.99 | 0.01 | 0.5 | 0.5 |

The averages are equal, so a single model that reports 0.5 could not tell A from B. But the situations differ. On A, every member says "this is a coin flip". On B, the members contradict each other. [[Entropy]] puts numbers on this:

1. **Total uncertainty** is the entropy of the average. It is $$\ln 2 = 0.693$$ nats for both inputs.
2. **Aleatoric part:** take the entropy of each member on its own, then average. On A this is $$0.693$$. On B the members have $$0.056$$, $$0.056$$ and $$0.693$$, which average to $$0.268$$.
3. **Epistemic part:** what is left over, which comes from the disagreement. On A it is $$0$$. On B it is $$0.693 - 0.268 = 0.425$$, most of the total.

**In general**, suppose we have a distribution over parameters $$\theta$$ (a Bayesian posterior, or approximately the members of an ensemble). The predictive distribution averages the members, $$\bar p(y \mid x) = \mathbb{E}_\theta\, p(y \mid x, \theta)$$. What is left over in step 3 is, by definition, the [[Mutual Information|mutual information]] between the label and the parameters,

$$
I(y; \theta \mid x) = H\big[\bar p(y \mid x)\big] - \mathbb{E}_\theta\, H\big[p(y \mid x, \theta)\big],
$$

so

$$
\underbrace{H\big[\bar p(y \mid x)\big]}_{\text{total}} = \underbrace{\mathbb{E}_\theta\, H\big[p(y \mid x, \theta)\big]}_{\text{aleatoric}} + \underbrace{I(y; \theta \mid x)}_{\text{epistemic}} .
$$

The epistemic term is zero when all members predict the same distribution.

### Ensembles and MC dropout

**Deep ensembles** (Lakshminarayanan et al., 2017) train $$M$$ copies of the network from different random initializations (and data order) and average their softmax outputs. Different seeds land in different minima that agree on the training data and disagree away from it. Five members are a common choice; ensembles consistently improve accuracy, NLL and calibration, and in the shift benchmark of Ovadia et al. they were the most robust method. The cost is $$M$$ times the training and inference compute.

**MC dropout** (Gal and Ghahramani, 2016) keeps [[Regularization|dropout]] switched on at test time and runs $$M$$ stochastic forward passes, treating each dropout mask as a sample of $$\theta$$; it can be interpreted as approximate Bayesian inference. It needs only one trained model, but the members are highly correlated, so its uncertainty estimates are usually weaker than a real ensemble's.

Both produce the member predictions needed for the decomposition above. Cheaper single-model scores, such as the maximum softmax probability or the entropy of $$\hat p$$, are good baselines for flagging errors but cannot separate the two kinds.

Figure 3 shows what the disagreement between members looks like on a regression problem, where epistemic uncertainty is easy to see: inside the training range the members agree, outside it they fan out.

<figure class="nb-fig">
<img src="/assets/img/notebook/calibration-uncertainty-mc-dropout-extrapolation.png" alt="Two stacked line plots of a normalized time series, x from about -1.7 to 3.7, with a vertical dashed blue line at x of about 1.7 marking the end of the training data. In both, the red observed series and the blue model prediction oscillate together to the left of the line. Top (a): to the right, a single network's prediction continues as a flat line with no uncertainty band, up to a point x-star marked by a dashed red line. Bottom (b): to the right, the predictive mean rises slowly while shaded blue bands widen steadily, reaching from about -20 to 20 at the right edge." width="640" loading="lazy">
<figcaption>Figure 3. A network fitted to atmospheric CO<sub>2</sub> measurements (normalized), with training data only left of the dashed blue line. (a) Standard dropout used deterministically gives one confident prediction everywhere, including at a point x* far from the data. (b) MC dropout averages many stochastic passes: shades of blue mark the mean plus or minus up to two standard deviations, and the band grows with the distance from the training data. That growth is epistemic uncertainty; the mean itself is no better than in (a).
<span class="nb-credit">Source: Gal and Ghahramani (2016), <a href="https://arxiv.org/abs/1506.02142">Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning</a>, Fig. 2 (panels a and c, stacked).</span></figcaption>
</figure>

## Conformal prediction

Calibration is an average property and uncertainty scores have no guarantee. **Conformal prediction** turns any model's scores into a *set* of labels that contains the true label with a probability you choose. It assumes only that calibration and test examples are exchangeable: shuffling them would change nothing, as when all are drawn independently from the same source.

<figure class="nb-fig">
<img src="/assets/img/notebook/calibration-uncertainty-conformal-sets.jpg" alt="Three photographs labelled fox squirrel, with the prediction set printed under each. Left, a clear side view: the set is just fox squirrel, 0.99. Middle, a squirrel on a tree next to a bucket: fox squirrel 0.82, gray fox, bucket and rain barrel. Right, an animal on gravel with its face cut off by the left edge: marmot 0.30, fox squirrel 0.22, mink, weasel, beaver and polecat." width="640" loading="lazy">
<figcaption>Figure 4. Conformal prediction sets from an ImageNet classifier for three increasingly hard pictures labelled fox squirrel; each label is shown with its softmax score. On the easy image the set is a single label; on the hardest it grows to six, and the labelled class is still inside. The size of the set is the model's uncertainty, stated in labels. The strip under the third photo reads "nd-Squirrel (Alaska)", so it is probably a ground squirrel, which is not among the 1000 classes of this ImageNet task: the guarantee is about the label in the data, right or wrong.
<span class="nb-credit">Source: Angelopoulos and Bates (2021), <a href="https://arxiv.org/abs/2107.07511">A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification</a>, Fig. 1.</span></figcaption>
</figure>

### Split conformal, step by step

The idea is to measure, on examples with known labels, how wrong the model usually is, and then to keep every label that would not be unusually wrong.

**A small example.** We want sets that contain the true label 80% of the time, and we have 9 labelled images the model has not trained on.

1. Score each image by one minus the probability that the model gave to the true label. A high score means that the model was badly wrong. Sorted (invented numbers): 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.55, 0.70, 0.90.
2. Take the 8th smallest score, 0.70, as the limit. The general rule below says why the 8th.
3. A new image gets cat 0.55, fox 0.35 and dog 0.10. As true labels they would score 0.45, 0.65 and 0.90.
4. Keep the labels that score at most 0.70. The set is {cat, fox}.

**In general**, fix a miscoverage level $$\alpha$$, the share of sets that may miss the true label, say $$0.1$$ for 90% coverage.

1. Take a held-out calibration set of $$n$$ labelled examples the model has not trained on.
2. Compute a **nonconformity score** for each, large when the model disagrees with the true label; the simplest is $$s_i = 1 - \hat p_{y_i}(x_i)$$.
3. Let $$k = \lceil (n + 1)(1 - \alpha) \rceil$$ and let $$\hat q$$ be the $$k$$-th smallest of $$s_1, \dots, s_n$$ (if $$k > n$$, set $$\hat q = \infty$$).
4. For a new input, output every label whose score is at most $$\hat q$$:

$$
C(x) = \big\{ y : 1 - \hat p_y(x) \le \hat q \big\} .
$$

In the small example $$n = 9$$ and $$\alpha = 0.2$$, so $$k = \lceil 10 \cdot 0.8 \rceil = 8$$. With $$n = 1000$$ and $$\alpha = 0.1$$, $$k = \lceil 1001 \cdot 0.9 \rceil = 901$$: $$\hat q$$ is the 901st smallest calibration score.

### Why the coverage holds

Go back to the nine scores, and add the score of the new image at its true label. That makes ten scores. The new image is not special, so its score is equally likely to take any of the ten places in the order. The true label is in the set when the new score is no larger than the 8th of the nine old ones, that is, when it takes one of the first 8 places. The chance is $$8/10 = 80\%$$.

**In general**, let $$s_{n+1}$$ be the score of the test example at its true label. The true label is in $$C(x_{n+1})$$ exactly when $$s_{n+1} \le \hat q$$. If the $$n + 1$$ examples are exchangeable (for instance i.i.d.), so are their scores, because the model is fixed and was trained on other data. Assume no ties. Then:

- the rank of $$s_{n+1}$$ among all $$n + 1$$ scores is uniform on $$\{1, \dots, n + 1\}$$;
- $$s_{n+1} \le \hat q$$, the $$k$$-th smallest calibration score, exactly when $$s_{n+1}$$ ranks at most $$k$$ among all $$n + 1$$;
- so

$$
P\big(y_{n+1} \in C(x_{n+1})\big) = \frac{k}{n + 1} \ge \frac{(n + 1)(1 - \alpha)}{n + 1} = 1 - \alpha .
$$

Ties only make the event more likely, so the lower bound holds in general. Without ties the coverage is also at most $$1 - \alpha + 1/(n + 1)$$, which is $$0.901$$ for $$n = 1000$$: the method is not conservative. Note the last clause of step 3: with $$n = 9$$ and $$\alpha = 0.05$$, $$k = 10 > n$$ and the only valid set is every label, because nine calibration points cannot certify 95%.

Nothing here assumed the model is good or calibrated. A bad model gives valid but large sets; a good one gives small sets. Set size is therefore a useful uncertainty signal per input: an image whose 90% set is {cat} is easy, one whose set is {cat, fox, dog} needs a human look.

### What the guarantee does not say

The guarantee is **marginal**: averaged over random inputs and over the draw of the calibration set. It does not promise 90% coverage for each subgroup, each site or each hard input; coverage can be 99% on easy cases and 60% on a rare subclass. Calibrating separately within groups (one $$\hat q$$ per class or per site) restores coverage within each group at the cost of more calibration data. Scores matter too: the simple score above tends to give small sets for easy inputs and to undercover hard ones; **adaptive prediction sets** use the cumulative probability mass of the sorted classes and give sets that adapt better to input difficulty. Most importantly, exchangeability fails under [[Distribution Shift]]: a $$\hat q$$ calibrated on one site carries no guarantee at another. Recalibrating with even a modest labelled sample from the new site restores it, and weighted versions exist for known covariate shift.

## Selective prediction

In high-stakes use (medical screening, content moderation, loan decisions) the most practical form of uncertainty is a decision rule: answer when confident, otherwise **defer** to a human. Given a confidence score $$g(x)$$ (max softmax, ensemble agreement, conformal set size) and a threshold $$\tau$$, the model predicts when $$g(x) \ge \tau$$ and abstains otherwise. Two numbers describe the result:

- **coverage**, the fraction of inputs the model answers;
- **selective risk**, the error rate on the inputs it answers.

Sweeping $$\tau$$ traces a **risk-coverage curve**; its area (AURC) summarizes how well the confidence score ranks errors last. Example: a model with 90% accuracy overall whose 20% least confident cases are only 60% accurate. Abstaining on those 20% leaves 80% of cases with accuracy

$$
\frac{0.90 - 0.2 \cdot 0.60}{0.8} = \frac{0.78}{0.8} = 0.975 .
$$

The model handles four out of five cases with an error rate of 2.5%, and a human expert sees the fifth. Whether that is acceptable is a decision for the application; the job of the evaluation is to report the whole curve, pick $$\tau$$ on validation data, and verify the selective risk on the test set and, ideally, at an external site, since the confidence ranking can also degrade under shift.

## Uncertainty for generated text

So far the output was a class or a number. A language model, or a [[Vision-Language Models|vision-language model]], answers in free text, and there the obvious confidence is misleading. The product of the token probabilities is the probability of *these exact words*: it shrinks with every extra token, and it is split among all the ways of saying the same thing. What you want to know is how sure the model is of the *meaning*.

**Sample and compare meanings.** Ask the same question about ten times at [[Temperature|temperature]] 1 and group the answers by meaning: two answers belong together if each one implies the other, which a second language model can judge. The [[Entropy|entropy]] of the group frequencies is the **semantic entropy** (Kuhn et al., 2023; Farquhar et al., 2024). The papers weight the answers by their probabilities; plain counts work about as well.

<figure class="nb-fig">
<svg viewBox="0 0 580 172" width="580" role="img" aria-label="Ten sampled answers to one question. Grouped by wording there are four groups of 4, 2, 2 and 2 answers; grouped by meaning there are two, Canberra with 8 answers and Sydney with 2">
<text class="tb" x="8" y="18">by wording</text>
<text class="tb" x="352" y="18">by meaning</text>
<text class="t" x="170" y="50" text-anchor="end">“Canberra”</text>
<rect class="f1" fill-opacity="0.75" x="178" y="37" width="64" height="18"/>
<text class="t" x="248" y="50">4</text>
<text class="t" x="170" y="78" text-anchor="end">“It is Canberra”</text>
<rect class="f1" fill-opacity="0.75" x="178" y="65" width="32" height="18"/>
<text class="t" x="216" y="78">2</text>
<text class="t" x="170" y="106" text-anchor="end">“The capital is Canberra”</text>
<rect class="f1" fill-opacity="0.75" x="178" y="93" width="32" height="18"/>
<text class="t" x="216" y="106">2</text>
<text class="t" x="170" y="134" text-anchor="end">“Sydney”</text>
<rect class="f2" fill-opacity="0.75" x="178" y="121" width="32" height="18"/>
<text class="t" x="216" y="134">2</text>
<path class="cm" d="M264,46 C308,46 300,74 344,74"/>
<path class="cm" d="M264,74 L344,74"/>
<path class="cm" d="M264,102 C308,102 300,74 344,74"/>
<path class="cm" d="M264,130 L344,130"/>
<text class="t" x="412" y="78" text-anchor="end">Canberra</text>
<rect class="f1" fill-opacity="0.75" x="420" y="65" width="128" height="18"/>
<text class="t" x="554" y="78">8</text>
<text class="t" x="412" y="134" text-anchor="end">Sydney</text>
<rect class="f2" fill-opacity="0.75" x="420" y="121" width="32" height="18"/>
<text class="t" x="458" y="134">2</text>
<text class="ts" x="178" y="162">entropy 1.33 nats</text>
<text class="ts" x="420" y="162">entropy 0.50 nats</text>
</svg>
<figcaption>Figure 5. Ten sampled answers to "What is the capital of Australia?" (made up for this example). Three of the four wordings say the same thing, so grouping by meaning lowers the entropy from 1.33 to 0.50 nats: the model is much surer than its changing wording suggests.</figcaption>
</figure>

By hand: the four wordings in Figure 5 have entropy $$-(0.4 \ln 0.4 + 3 \cdot 0.2 \ln 0.2) = 1.33$$ nats, the two meanings $$-(0.8 \ln 0.8 + 0.2 \ln 0.2) = 0.50$$ nats. Ask instead for the birthday of a person the model knows nothing about, and ten samples may give ten different dates: $$\ln 10 = 2.30$$ nats, the most that ten samples can show. Averaged over 30 combinations of model and task, semantic entropy separated wrong answers from right ones with an AUC of 0.79, against 0.69 for the entropy without the grouping (Farquhar et al., 2024).

It measures consistency, not truth. A model that has learned a common misconception repeats it ten times and gets entropy 0, and a question with many right answers ("name a prime number") can get a high entropy without any ignorance. For a vision-language model, vary the input as well: blur the image a little, rephrase the question, and take the entropy over all the answers (Zhang et al., 2024). Try a blank image too. If the model gives the same answer just as confidently, that confidence comes from the text alone ([[Vision-Language Models#Hallucination and answering without looking|answering without looking]]).

**Ask the model.** This is cheaper. Let the model answer, ask it whether that answer is true, and read the probability of "True" (Kadavath et al., 2022). Or let it state a confidence in words or percent, called **verbalized confidence**. For chat models this is often better calibrated than the model's own probabilities (Tian et al., 2023), but nothing forces a stated 95% to mean 95%: Xiong et al. (2024) found that the stated values lie mostly between 80% and 100% and are overconfident. So treat it like any other score: draw the reliability diagram on questions with known answers, then recalibrate. Do this with the model you deploy, not with its base version. For the model's probabilities of the answer letters, the GPT-4 technical report (2023, Fig. 8) gives an ECE of 0.007 after pretraining and 0.074 after post-training, on a subset of MMLU.

**Reward "I don't know".** Each of these scores can serve as $$g(x)$$ in the abstention rule above (for the entropy, take its negative). Whether a model abstains by itself depends on how it is graded. If a wrong answer and "I don't know" both score 0, guessing never loses points, and a leaderboard that shows only accuracy rewards it (Kalai et al., 2025). Their remedy: 1 point for a right answer, 0 for "I don't know" and $$-t/(1-t)$$ for a wrong one. A model that is right with probability $$p$$ then gains by answering exactly when it is more than $$t$$ sure:

$$
p - (1 - p)\,\frac{t}{1 - t} > 0 \iff p > t .
$$

With $$t = 0.8$$ a wrong answer costs 4 points. For the same reason, report coverage and selective risk when you compare models. On the SimpleQA questions, OpenAI (2025) reported 24% right, 75% wrong and 1% abstained for o4-mini, and 22%, 26% and 52% for gpt-5-thinking-mini. By accuracy the first is slightly better, but its selective risk is $$75/99 = 0.76$$ against $$26/48 = 0.54$$.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Temperature scaling on your validation set returns $$T = 1.8$$. What happens to the test accuracy, and what does the value tell you about the model?</summary>

Accuracy stays exactly the same: dividing all logits by a positive constant keeps their order, so every prediction is unchanged (for a binary model, so is the AUC). Only the confidences move. A fitted $$T > 1$$ flattens the softmax, which means the model was overconfident before (see [Temperature scaling](#temperature-scaling)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You run split conformal prediction with $$n = 500$$ calibration examples and $$\alpha = 0.1$$. Which calibration score becomes the threshold $$\hat q$$?</summary>

$$k = \lceil (n + 1)(1 - \alpha) \rceil = \lceil 501 \cdot 0.9 \rceil = \lceil 450.9 \rceil = 451$$, so $$\hat q$$ is the 451st smallest of the 500 nonconformity scores. Any label whose score is at most $$\hat q$$ goes into the prediction set.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model calibrated with temperature scaling on validation data from one source (one site, camera or time period) has a low ECE there, but at a new deployment site it makes many confident mistakes. What is the likely cause, and what do you do first?</summary>

[[Distribution Shift]]: the temperature (and any conformal $$\hat q$$) was fitted on one distribution, and calibration usually degrades under shift, often more than accuracy. Collect a few hundred labelled cases from the new site, check the reliability diagram there, and refit $$T$$ on them.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your test set has 200 examples and you compute ECE with 15 bins for a model you believe is well calibrated. Why can the result still be noticeably above zero?</summary>

With only a dozen or so predictions per bin, the bin accuracy is noisy, and the absolute value $$\lvert \mathrm{acc}_b - \mathrm{conf}_b \rvert$$ turns that noise into a positive gap that never averages out. ECE is biased upward on small samples, so report the reliability diagram and NLL or the Brier score as well ([Reading ECE with care](#reading-ece-with-care)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a large network trained with cross-entropy tend to become overconfident even while its validation accuracy keeps improving?</summary>

Once an example is classified correctly, its loss $$-\log \hat p_y$$ can still be lowered by pushing $$\hat p_y$$ toward 1, which means growing the logit gaps. With enough capacity and training the network inflates its logits: its ranking improves, but the probabilities it states become too extreme, and validation NLL gets worse.

</details>

## Learn more

- Guo, Pleiss, Sun and Weinberger, [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599): overconfidence in deep networks, reliability diagrams, ECE and temperature scaling.
- Minderer et al., [Revisiting the Calibration of Modern Neural Networks](https://arxiv.org/abs/2106.07998): newer architectures can be both more accurate and better calibrated.
- Angelopoulos and Bates, [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511): split conformal, adaptive sets, conditional coverage, with code.
- Lakshminarayanan, Pritzel and Blundell, [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474).
- Gal and Ghahramani, [Dropout as a Bayesian Approximation](https://arxiv.org/abs/1506.02142): MC dropout.
- Ovadia et al., [Can You Trust Your Model's Uncertainty?](https://arxiv.org/abs/1906.02530): how calibration and uncertainty methods hold up under dataset shift.
- Farquhar, Kossen, Kuhn and Gal, [Detecting hallucinations in large language models using semantic entropy](https://www.nature.com/articles/s41586-024-07421-0); for images, Zhang, Zhang and Zheng, [VL-Uncertainty](https://arxiv.org/abs/2411.11919).
- Kadavath et al., [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221), and Xiong et al., [Can LLMs Express Their Uncertainty?](https://arxiv.org/abs/2306.13063): asking the model, and how far to trust its answer.
- Kalai, Nachum, Vempala and Zhang, [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664): how grading rewards guessing. The SimpleQA numbers above are from [OpenAI's summary](https://openai.com/index/why-language-models-hallucinate/). Kirichenko et al., [AbstentionBench](https://arxiv.org/abs/2506.09038), test models on questions that should not be answered: larger models are hardly better at it, and reasoning training makes it worse.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 2, the chapters on predictive uncertainty and Bayesian neural networks.
