---
title: Weak Supervision
updated: 2027-01-01
order: 5
tags: [limited-labels, weak-supervision]
aliases: [Weakly Supervised Learning, Weak Labels, Programmatic Labeling, Snorkel, Noisy Labels, Positive-Unlabeled Learning]
---
> **Why it matters.** Clean, complete, fine-grained labels are the exception. Real projects have labels that are missing for most examples, coarser than the prediction we want (a tag for a whole photo, a rating for a whole review), or simply wrong some of the time; sometimes there are no labels at all, only rules of thumb, a knowledge base or one class of examples. Weak supervision is the toolbox for training on such signals, and it is how many production datasets, and the web-scale data behind models like [[CLIP]], are actually labelled.

**Builds on:** [[Semi-Supervised Learning]] · [[Bayes' Theorem]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Convolutional Neural Networks]]<br>**Leads to:** [[Multiple Instance Learning]] · [[Data Quality]] · [[Calibration and Uncertainty]]
{: .nb-path}

## Three ways a label can be weak
Zhou (2018) sorts weak supervision into three kinds, by how the available labels fall short of the ideal of one correct, fine-grained label per example:

- **Incomplete**: only a small subset of the examples is labelled. A thousand of a million product photos carry a category.
- **Inexact**: the label is coarser than the prediction we want. A photo is tagged "dog" but we want a pixel mask of the dog; a video is flagged for an event that fills five seconds of it; a review has a star rating but we want to know which sentence is negative.
- **Inaccurate**: labels exist but some are wrong. Crowdworkers guess, labels are scraped from hashtags, or a regular expression mislabels what it matches.

Real datasets mix all three, and each kind has its own tools. Incomplete supervision is mostly the subject of [[Semi-Supervised Learning]] and active learning; this note covers it briefly and spends most of its time on inexact and inaccurate labels, on programmatic labelling (which produces inaccurate labels on purpose, at scale) and on the special case where only positive examples are labelled.

## Incomplete labels
When most examples are unlabelled, two strategies apply. Use the unlabelled examples directly, through self-supervised pretraining, consistency regularization or pseudo-labelling ([[Self-Supervised Learning]], [[Semi-Supervised Learning]]). Or spend the labelling budget better: **active learning** lets the model choose which examples to send to an annotator next, typically the ones it is most uncertain about, such as those whose predicted class probabilities have the highest entropy, so that each new label moves the decision boundary as much as possible. Active learning has its own pitfalls (uncertain examples are often outliers or ambiguous, and batches of them are redundant), covered in [[Active Learning]].

## Inexact labels
The typical inexact problem is **localization from tags**: we have image-level labels ("this photo contains a bicycle") and want boxes or pixel masks. The same pattern appears in video (a clip-level label, frame-level prediction wanted), audio (a recording tagged "dog bark", the bark's time stamps wanted) and text (a document label, the responsible sentence wanted). Treating the coarse example as a **bag** of parts with one label is the formal framework, [[Multiple Instance Learning]], which covers the pooling operators and the "at least one positive instance" assumption in detail.

### Class activation maps
For images there is a simple trick that turns an ordinary classifier into a localizer. Take a [[Convolutional Neural Networks|CNN]] whose last convolutional layer produces $$K$$ feature maps $$A_k(u)$$, where $$u$$ runs over the spatial positions $$U$$, followed by global average pooling and a linear layer. The score for class $$c$$ is

$$
s_c = \sum_{k=1}^{K} w_{ck} \cdot \frac{1}{\lvert U \rvert} \sum_{u \in U} A_k(u) .
$$

Both sums are finite, so swap them:

$$
s_c = \frac{1}{\lvert U \rvert} \sum_{u \in U} \underbrace{\sum_{k=1}^{K} w_{ck} A_k(u)}_{M_c(u)} .
$$

The class score is the spatial average of a map $$M_c(u)$$, the **class activation map** (CAM, Zhou et al. 2016). Each position contributes $$M_c(u) / \lvert U \rvert$$ to the score, so positions where $$M_c$$ is large are where the evidence for class $$c$$ is. Upsample $$M_c$$ to the image size, threshold it, and you have a rough mask or box, learned from image tags alone. In MIL terms the image is a bag of positions and global average pooling is mean pooling.

CAMs have a well-known bias: a classifier needs only the **most discriminative** part of an object (a dog's face, a bicycle's wheels), so the map covers that part and misses the rest. Weakly supervised segmentation methods therefore refine CAMs: erase the top region and retrain so the network must find more evidence, combine maps over scales, propagate the seeds to object boundaries using pixel similarity, and then train an ordinary segmentation network on the resulting pseudo-masks. Cheap annotations between tags and masks, such as one click per object, a bounding box or a scribble, close much of the remaining gap at a small fraction of the cost of full masks.

## Programmatic labelling
Instead of labelling examples one by one, write down the rules an expert would use and let them label everything. Each rule is a **labelling function** (LF): a small program that looks at an example and votes for a class, or **abstains** when it does not apply. For detecting spam comments under videos:

- LF₁: the comment contains "check out my channel" or a link → spam;
- LF₂: the comment is shorter than five words → not spam;
- LF₃: an off-the-shelf sentiment model says the comment is positive → not spam.

Other common LFs are regular expressions, lookups in a knowledge base, heuristics on metadata (author, time, source), and the predictions of existing models or of an LLM prompted with the task. Each LF is cheap to write, covers only some examples, and is wrong some of the time; LFs overlap and conflict. Applying $$m$$ LFs to $$n$$ unlabelled examples gives a **label matrix** $$\Lambda \in \{-1, 0, +1\}^{n \times m}$$ (for binary tasks, with 0 for abstain). The question is how to turn $$\Lambda$$ into training labels. This is **data programming** (Ratner et al. 2016), implemented in the Snorkel system.

<figure class="nb-fig">
<svg viewBox="0 0 640 230" width="640" role="img" aria-label="Programmatic labelling: labelling functions vote on unlabelled examples, a label model combines the votes into probabilistic labels, and an end model is trained on them">
<rect class="fm" x="10" y="80" width="80" height="60"/><text class="t tc" x="50" y="105">unlabelled</text><text class="t tc" x="50" y="122">data</text>
<line class="ax" x1="90" y1="110" x2="118" y2="55"/>
<rect class="c1" x="120" y="40" width="112" height="30"/><text class="ts tc" x="176" y="59">LF₁: keyword</text>
<line class="ax" x1="232" y1="55" x2="246" y2="55"/>
<line class="ax" x1="90" y1="110" x2="118" y2="110"/>
<rect class="c1" x="120" y="95" width="112" height="30"/><text class="ts tc" x="176" y="114">LF₂: heuristic</text>
<line class="ax" x1="232" y1="110" x2="246" y2="110"/>
<line class="ax" x1="90" y1="110" x2="118" y2="165"/>
<rect class="c1" x="120" y="150" width="112" height="30"/><text class="ts tc" x="176" y="169">LF₃: other model</text>
<line class="ax" x1="232" y1="165" x2="246" y2="165"/>
<line class="ax" x1="246" y1="55" x2="246" y2="165"/><line class="ax" x1="246" y1="110" x2="264" y2="110"/><polygon class="f1" points="268,110 260,106 260,114"/>
<text class="ts tc" x="323.0" y="30">label matrix Λ</text>
<text class="ts tc" x="289.0" y="48">LF₁</text>
<text class="ts tc" x="323.0" y="48">LF₂</text>
<text class="ts tc" x="357.0" y="48">LF₃</text>
<rect class="f1" fill-opacity="0.35" x="272" y="54" width="34" height="28"/><text class="ts tc" x="289.0" y="72">+1</text>
<rect class="fm" fill-opacity="0.35" x="306" y="54" width="34" height="28"/><text class="ts tc" x="323.0" y="72">0</text>
<rect class="f1" fill-opacity="0.35" x="340" y="54" width="34" height="28"/><text class="ts tc" x="357.0" y="72">+1</text>
<rect class="f2" fill-opacity="0.35" x="272" y="82" width="34" height="28"/><text class="ts tc" x="289.0" y="100">−1</text>
<rect class="f2" fill-opacity="0.35" x="306" y="82" width="34" height="28"/><text class="ts tc" x="323.0" y="100">−1</text>
<rect class="fm" fill-opacity="0.35" x="340" y="82" width="34" height="28"/><text class="ts tc" x="357.0" y="100">0</text>
<rect class="f1" fill-opacity="0.35" x="272" y="110" width="34" height="28"/><text class="ts tc" x="289.0" y="128">+1</text>
<rect class="f2" fill-opacity="0.35" x="306" y="110" width="34" height="28"/><text class="ts tc" x="323.0" y="128">−1</text>
<rect class="f2" fill-opacity="0.35" x="340" y="110" width="34" height="28"/><text class="ts tc" x="357.0" y="128">−1</text>
<rect class="fm" fill-opacity="0.35" x="272" y="138" width="34" height="28"/><text class="ts tc" x="289.0" y="156">0</text>
<rect class="f1" fill-opacity="0.35" x="306" y="138" width="34" height="28"/><text class="ts tc" x="323.0" y="156">+1</text>
<rect class="f1" fill-opacity="0.35" x="340" y="138" width="34" height="28"/><text class="ts tc" x="357.0" y="156">+1</text>
<text class="ts tc" x="323.0" y="182">one row per example</text>
<line class="ax" x1="376" y1="110" x2="396" y2="110"/><polygon class="f1" points="400,110 392,106 392,114"/>
<rect class="c3 thick" x="402" y="82" width="104" height="56"/><text class="t tc" x="454" y="104">label model</text><text class="ts tc" x="454" y="122">fits LF accuracies</text>
<line class="ax" x1="506" y1="110" x2="520" y2="110"/><polygon class="f1" points="524,110 516,106 516,114"/>
<rect class="c2 thick" x="526" y="82" width="108" height="56"/><text class="t tc" x="580" y="104">end model</text><text class="ts tc" x="580" y="122">fit to soft labels</text>
<text class="ts" x="402" y="166">votes: +1, −1, or 0 = abstain.</text><text class="ts" x="402" y="182">No ground-truth labels are used.</text><text class="ts" x="402" y="198">The end model sees the raw input,</text><text class="ts" x="402" y="214">so it generalizes beyond the LFs.</text>
</svg>
<figcaption>Figure 1. The programmatic labelling pipeline. Labelling functions vote on each unlabelled example (or abstain), giving the label matrix Λ. A label model estimates how accurate each LF is from their agreements and disagreements, without ground truth, and outputs a probabilistic label per example. A discriminative end model is then trained on those soft labels.</figcaption>
</figure>

### The label model
The simplest combination is a **majority vote** over the non-abstaining LFs. It treats every LF as equally reliable, which they rarely are. Snorkel instead fits a generative model of how the votes arise. The simplest version assumes:

- a class prior $$\pi = P(y = +1)$$, with $$y \in \{-1, +1\}$$;
- each LF $$j$$ votes with a probability that does not depend on $$y$$, and when it votes it is correct with probability $$a_j$$, its **accuracy**;
- given the true label, the LFs vote independently (conditional independence; Snorkel can also model known correlations between LFs).

Then [[Bayes' Theorem]] gives the posterior of the true label. Each non-abstaining vote multiplies the likelihood by $$a_j$$ if it equals $$y$$ and by $$1 - a_j$$ otherwise, and abstentions cancel because their probability is the same for both classes:

$$
P(y \mid \lambda) \propto P(y) \prod_{j:\, \lambda_j \ne 0} a_j^{\mathbb{1}[\lambda_j = y]} (1 - a_j)^{\mathbb{1}[\lambda_j \ne y]} .
$$

Take the ratio of the two classes. For one vote $$\lambda_j = +1$$ the factor is $$a_j / (1 - a_j)$$; for $$\lambda_j = -1$$ it is the inverse. Both cases are $$\big(a_j / (1 - a_j)\big)^{\lambda_j}$$, so

$$
\log \frac{P(y = +1 \mid \lambda)}{P(y = -1 \mid \lambda)} = \log \frac{\pi}{1 - \pi} + \sum_{j:\, \lambda_j \ne 0} \lambda_j \log \frac{a_j}{1 - a_j} .
$$

This is a **weighted vote**: each LF's vote counts with weight $$w_j = \log\big(a_j / (1 - a_j)\big)$$, its log-odds of being right, and the posterior is the [[Logistic Regression|sigmoid]] of the total. An LF at 50% accuracy gets weight 0; a 95% LF gets weight $$\log 19 = 2.94$$; a 99% LF gets $$\log 99 = 4.60$$. Majority vote is the special case where all accuracies are equal and the classes are balanced.

### Majority vote and weighted vote on one comment
Take the three spam LFs with accuracies $$a_1 = 0.95$$, $$a_2 = 0.6$$, $$a_3 = 0.6$$, and balanced classes ($$\pi = 0.5$$, so the prior term is 0). The comment "check out my channel" triggers all three: LF₁ votes spam ($$+1$$, it names a channel), LF₂ votes not spam ($$-1$$, it has four words), LF₃ votes not spam ($$-1$$, its tone is positive).

**Majority vote:** two against one, not spam.

**Weighted vote:** the weights are $$w_1 = \log(0.95/0.05) = \log 19 = 2.944$$ and $$w_2 = w_3 = \log(0.6/0.4) = \log 1.5 = 0.405$$. The log-odds of spam are

$$
2.944 \cdot (+1) + 0.405 \cdot (-1) + 0.405 \cdot (-1) = 2.134 ,
$$

$$
P(\text{spam} \mid \lambda) = \frac{1}{1 + e^{-2.134}} = 0.894 .
$$

The same number directly from the likelihoods: $$\frac{0.95 \cdot 0.4 \cdot 0.4}{0.95 \cdot 0.4 \cdot 0.4 + 0.05 \cdot 0.6 \cdot 0.6} = \frac{0.152}{0.152 + 0.018} = 0.894$$. One reliable LF outweighs two weak ones, and the label is a probability rather than a hard vote (calibrated only if the estimated accuracies and the independence assumption hold; correlated LFs make it overconfident); if all three had voted spam, it would be 0.977.

### Learning the accuracies without labels
The accuracies were given above, but in practice nobody knows them, because there is no ground truth. They can still be estimated from how often the LFs **agree with each other**.

**What agreement reveals.** Take the three spam LFs, with true accuracies 0.95, 0.6 and 0.6, and look only at examples where all of them vote. Two LFs agree when both are right or both are wrong:

- LF₁ and LF₂ agree with probability $$0.95 \cdot 0.6 + 0.05 \cdot 0.4 = 0.59$$.
- LF₁ and LF₃ agree equally often, 0.59.
- LF₂ and LF₃ agree with probability $$0.6 \cdot 0.6 + 0.4 \cdot 0.4 = 0.52$$.

LF₁ agrees with the others more often than they agree with each other. That is a sign that LF₁ is the most accurate, and we saw it without a single true label.

**From agreement to accuracy.** Votes are $$+1$$ or $$-1$$, so the product $$\lambda_i \lambda_j$$ is $$+1$$ when two LFs agree and $$-1$$ when they disagree. Its average is the agreement rate minus the disagreement rate: $$0.59 - 0.41 = 0.18$$ for LF₁ and LF₂, the same for LF₁ and LF₃, and $$0.52 - 0.48 = 0.04$$ for LF₂ and LF₃.

To connect these averages to the accuracies, write each vote as $$\lambda_j = y\, s_j$$, where $$s_j = +1$$ if the LF is right (probability $$a_j$$) and $$-1$$ if it is wrong. The average of $$s_j$$ is $$\mu_j = 2a_j - 1$$. Since $$y^2 = 1$$ and the LFs err independently,

$$
\mathbb{E}[\lambda_i \lambda_j] = \mathbb{E}[y^2 s_i s_j] = \mathbb{E}[s_i]\, \mathbb{E}[s_j] = \mu_i \mu_j .
$$

The left side can be counted from the votes. Three LFs give three such averages and three unknowns $$\mu_1, \mu_2, \mu_3$$, so we can solve for each:

$$
\mu_1 = \sqrt{\frac{\mathbb{E}[\lambda_1 \lambda_2]\; \mathbb{E}[\lambda_1 \lambda_3]}{\mathbb{E}[\lambda_2 \lambda_3]}} .
$$

The positive root assumes that LFs are better than random. For the spam LFs, $$\mu_1 = \sqrt{0.18 \cdot 0.18 / 0.04} = \sqrt{0.81} = 0.9$$, so $$a_1 = (1 + 0.9)/2 = 0.95$$, the correct accuracy.

**In Snorkel.** Snorkel fits the generative model by choosing the accuracies that make the observed votes $$\Lambda$$ most likely, or with a matrix-completion method based on the same averages. Closed-form estimates from three LFs, like the one above, are a fast alternative.

**When it fails.** The estimates need enough LFs, enough overlap, and LFs that are not all copies of one heuristic. Two correlated LFs look like independent confirmations and get double-counted, which is why modelling dependencies matters.

Whether the label model is worth fitting depends on how many LFs vote on each example (Figure 2). With very few LFs most examples get one vote or none, so there is nothing to weigh; with very many, the majority is almost always right anyway. The gain from learned weights is largest in between.

<figure class="nb-fig">
<img src="/assets/img/notebook/weak-supervision-label-density.svg" alt="Line plot of modelling advantage, from 0 to 0.2, against the number of labelling functions on a log axis from 1 to 1000. Two vertical lines split the axis into low density (choose MV) below about 6 LFs, mid density (choose GM) from about 6 to 150, and high density (choose MV) above. The learned generative model's advantage (red) rises from 0 to a peak of about 0.08 near 25 to 40 LFs and falls back to 0 by about 250. The optimal model (green) and the optimizer's upper bound (orange) have the same hump shape, higher; a low-density bound (blue) rises steeply on the left." width="520" loading="lazy">
<figcaption>Figure 2. How much label accuracy a learned label model gains over majority vote (the "modelling advantage"), against the number of labelling functions, on synthetic data where the LFs are 75% accurate on average and each votes on 10% of the examples. The learned model (red) helps only in the middle regime; with few LFs (left) or many (right) majority vote is as good. The other curves are the gain of the optimal weights (green) and bounds used by Snorkel to decide whether to fit the model at all.
<span class="nb-credit">Source: Ratner et al. (2017), <a href="https://arxiv.org/abs/1711.10160">Snorkel: Rapid Training Data Creation with Weak Supervision</a>, Fig. 4.</span></figcaption>
</figure>

### Why train an end model on the soft labels
Once every example has a probabilistic label $$\tilde p_i = P(y \mid \Lambda_i)$$, train an ordinary network on the raw inputs with the expected cross-entropy, a **noise-aware loss**:

$$
\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \sum_{c} \tilde p_{i,c} \log p_\theta(c \mid x_i) ,
$$

which is [[Cross-Entropy and KL Divergence|cross-entropy]] with a soft target, so uncertain examples pull less. Examples where every LF abstains are dropped. Why not just use the label model as the classifier? Because it only sees the LF votes. The end model sees the whole input, so it generalizes to examples no LF covers, and it learns features correlated with the label that no LF encodes. In practice the end model often outperforms the label model that trained it. The workflow then becomes software engineering: write LFs, look at their coverage, overlaps and conflicts on unlabelled data, measure on a small hand-labelled development set, add or fix LFs, retrain.

### Distant supervision
**Distant supervision** labels data by aligning it with an existing resource. The classic case is relation extraction (Mintz et al. 2009): a knowledge base states that (Paris, capital of, France). Every sentence that mentions both Paris and France is labelled as expressing "capital of". Many do not ("she flew from Paris to Lyon, France"), so the labels are noisy, and the fix is again multiple instance learning: treat all sentences that mention the pair as a bag and assume only that **at least one** expresses the relation. The same idea labels images from their hashtags or alt text, and audio from the title of the video it came from. At web scale these weak signals are enough to pretrain strong models: Mahajan et al. (2018) pretrained on billions of public photos with hashtags as labels, and [[CLIP]] treats the alt text of 400 million web images as weak supervision for an image–text contrastive loss.

## Inaccurate labels
[[Data Quality]] covers where label noise comes from, the kinds of noise (symmetric, class-conditional, instance-dependent), what symmetric noise does to the learned probabilities and to test-set measurements, and the practical first steps (find suspicious labels with out-of-fold predictions, relabel). This section covers the methods that train through noise rather than cleaning it first.

### The noise transition matrix
Suppose the labels of class 0 are wrong 20% of the time and those of class 1 are wrong 30% of the time. Does a model trained on them still pick the right class?

**Count the labels.** Take 1,000 inputs that all look alike, where 450 are truly class 0 and 550 are truly class 1. The best prediction for them is class 1. Now add the noise:

- Of the 450 in class 0, 80% keep their label: 360 are labelled 0, and 90 are labelled 1.
- Of the 550 in class 1, 30% are flipped: 165 are labelled 0, and 385 are labelled 1.

In total 525 are labelled 0 and 475 are labelled 1. A model that learns from these labels predicts class 0. The noise has moved the decision boundary.

**As a matrix.** Assume the noise depends on the true class but not on the input. A label of class $$i$$ is turned into class $$j$$ with probability

$$
T_{ij} = P(\tilde y = j \mid y = i) , \qquad T = \begin{pmatrix} 0.8 & 0.2 \\ 0.3 & 0.7 \end{pmatrix} \text{ in the example.}
$$

Each row belongs to one true class and sums to 1. With $$C$$ classes, $$T$$ is a $$C \times C$$ matrix. Write $$p(x)$$ for the column of true class probabilities $$P(y = i \mid x)$$, and $$\tilde p(x)$$ for the probabilities of the noisy labels. The count above adds up, for each label $$j$$, what comes from every true class:

$$
P(\tilde y = j \mid x) = \sum_{i} P(\tilde y = j \mid y = i)\, P(y = i \mid x)
$$

$$
= \sum_{i} T_{ij}\, p_i(x) , \qquad \text{so} \qquad \tilde p(x) = T^\top p(x) .
$$

With $$p = (0.45, 0.55)$$ this gives the same numbers as the count:

$$
\tilde p = T^\top p = (0.8 \cdot 0.45 + 0.3 \cdot 0.55,\; 0.2 \cdot 0.45 + 0.7 \cdot 0.55) = (0.525, 0.475) .
$$

So a model trained with cross-entropy on noisy labels learns $$\tilde p(x)$$, not $$p(x)$$. Noise that differs between classes can move the decision boundary, as here. Symmetric noise, the same for every class, does not ([[Data Quality]] shows why).

### Forward correction
If $$T$$ is known, put it into the model (Patrini et al. 2017). Let the network output $$\hat p_\theta(x) = \mathrm{softmax}(f_\theta(x))$$, interpreted as the **clean** posterior, and train on the noisy labels with

$$
\ell_{\rightarrow}(x, \tilde y) = -\log \big(T^\top \hat p_\theta(x)\big)_{\tilde y} .
$$

The model's noisy-label prediction is $$T^\top \hat p_\theta(x)$$. Cross-entropy is minimized, in expectation over $$\tilde y$$, when the predicted distribution equals the true one ([[Cross-Entropy and KL Divergence|Gibbs' inequality]]):

$$
T^\top \hat p_\theta(x) = \tilde p(x) = T^\top p(x) .
$$

If $$T$$ is invertible, multiply both sides by $$(T^\top)^{-1}$$:

$$
\hat p_\theta(x) = p(x) .
$$

So the softmax output recovers the clean posterior even though only noisy labels were seen. In the example, the model would output $$(0.45, 0.55)$$ and predict class 1. At test time use $$\hat p_\theta$$ directly, without $$T$$.

The alternative **backward correction** reweights the loss vector instead: with $$\boldsymbol{\ell}(x)$$ the vector of losses for each possible label, use $$(T^{-1} \boldsymbol{\ell}(x))_{\tilde y}$$. It is unbiased, because its expectation over the noisy label given the true class $$y$$ is $$\sum_j T_{yj} (T^{-1} \boldsymbol{\ell})_j = (T T^{-1} \boldsymbol{\ell})_y = \ell_y$$, but $$T^{-1}$$ has negative entries, so individual losses can be negative and the variance is high; forward correction usually trains better.

**Estimating $$T$$.** With a small clean subset, count how its true labels map to noisy labels. Without one, use **anchor points**: an input $$x$$ that surely belongs to class $$i$$ has $$p(x) = e_i$$, so $$\tilde p(x) = T^\top e_i$$ is row $$i$$ of $$T$$. Train a model on the noisy labels, take for each class the example with the highest predicted probability of that class as its anchor, and read off the row. The weakness of the whole approach is the assumption that noise does not depend on $$x$$; real noise concentrates on hard, ambiguous inputs.

### Robust losses
Another route needs no matrix $$T$$. It changes the loss so that wrong labels do less damage.

**Why cross-entropy is sensitive.** Suppose a photo of a cat is wrongly labelled "dog", and a good model gives "dog" a probability of only 0.01. Cross-entropy charges $$-\log 0.01 = 4.61$$, against $$0.69$$ for a label with probability 0.5. The more certain the model is that the label is wrong, the larger the loss, and there is no upper limit. A few wrong labels can therefore dominate the gradient.

**A bounded loss.** The mean absolute error (MAE) adds up the differences between the one-hot label and the softmax output, $$\lVert e_k - \hat p \rVert_1 = 2(1 - \hat p_k)$$. It is never more than 2. It also has a useful property. For three classes and $$\hat p = (0.7, 0.2, 0.1)$$, the losses for the three possible labels are 0.6, 1.6 and 1.8, which sum to 4. Any other $$\hat p$$ gives the same sum. A loss whose sum over all labels is a constant, $$\sum_{k=1}^{C} \ell(f(x), k) = A$$, is called **symmetric**. For MAE, $$A = 2(C - 1)$$. Cross-entropy is not symmetric.

**Why a symmetric loss ignores symmetric noise.** Let the label be kept with probability $$1 - \eta$$ and flipped to each of the other $$C - 1$$ classes with probability $$\eta / (C - 1)$$. The expected loss for true class $$y$$ is

$$
\mathbb{E}_{\tilde y}\, \ell(f, \tilde y) = (1 - \eta)\, \ell(f, y) + \frac{\eta}{C - 1} \sum_{k \ne y} \ell(f, k) .
$$

The losses for all labels sum to $$A$$, so those for the wrong labels sum to $$A - \ell(f, y)$$:

$$
= (1 - \eta)\, \ell(f, y) + \frac{\eta}{C - 1} \big(A - \ell(f, y)\big)
$$

$$
= \Big(1 - \frac{\eta C}{C - 1}\Big)\, \ell(f, y) + \frac{\eta A}{C - 1} .
$$

This is the clean loss times a number, plus a constant. The number is positive whenever $$\eta < (C - 1)/C$$, so the model that is best on clean labels is also best on noisy ones (Ghosh et al. 2017).

**A compromise.** MAE has the opposite problem: it learns slowly and underfits on hard datasets. The **generalized cross-entropy** (Zhang and Sabuncu 2018) lies between the two:

$$
\ell_q(\hat p, y) = \frac{1 - \hat p_y^{\,q}}{q}, \qquad 0 < q \le 1 .
$$

As $$q \to 0$$ it tends to $$-\log \hat p_y$$ (cross-entropy); at $$q = 1$$ it is $$1 - \hat p_y$$ (MAE up to a factor 2). Its gradient is $$-\hat p_y^{\,q-1} \nabla \hat p_y = \hat p_y^{\,q} \cdot \big(-\nabla \log \hat p_y\big)$$, which is the cross-entropy gradient multiplied by $$\hat p_y^{\,q}$$. With $$q = 0.7$$, a label to which the model gives probability 0.9 keeps $$0.9^{0.7} = 0.93$$ of its gradient, and one with probability 0.01 keeps only $$0.01^{0.7} = 0.04$$. The likely mislabelled examples are turned down.

### Early learning, memorization and small-loss selection
Deep networks can fit any labelling, even random labels (Zhang et al. 2017), so with enough training they memorize the wrong labels too. But they do not learn everything at once. Arpit et al. (2017) showed that networks first fit the simple patterns shared by many examples and only later memorize individual exceptions. With noisy labels this produces a characteristic curve: accuracy on a clean test set rises during an **early-learning** phase, peaks, and then falls as the network starts fitting the wrong labels. Three practical consequences:

- **Early stopping** on a clean (or cleaner) validation set catches the peak.
- **Small-loss selection.** During early learning, mislabelled examples have high loss, because the model predicts the true class and disagrees with the label. Training only on the fraction of each batch with the smallest loss filters most of them. **Co-teaching** (Han et al. 2018) trains two networks; each selects its small-loss examples for the **other** network to train on, so the two do not reinforce their own selection errors, and the kept fraction is lowered gradually from 100% to $$1 - \hat\eta$$ for an estimated noise rate $$\hat\eta$$.
- **Keep the examples, drop the labels.** DivideMix (Li et al. 2020) fits a two-component Gaussian mixture to the per-example losses to split clean from noisy examples, then treats the noisy ones as **unlabelled** and trains with a semi-supervised method ([[Semi-Supervised Learning]]): inaccurate labels become incomplete ones. Early-learning regularization pulls predictions toward their own running average from early training to resist memorization.

## Positive-unlabelled learning
Sometimes only one class is ever labelled. A user bookmarks pages they like but never marks the ones they dislike; a database lists known fraud cases but the rest of the transactions are not verified to be clean; an ecological survey records where a species was seen, not where it is absent. We have a set of labelled positives and a large unlabelled set that contains both positives and negatives. Treating all unlabelled examples as negatives biases the classifier: hidden positives are trained as negatives, so the model underestimates the positive class everywhere.

### The unbiased PU risk
To train a classifier we need two averages: the loss on positives when the target is "positive", and the loss on negatives when the target is "negative". We have no labelled negatives, so the second average cannot be measured directly. It can be computed by subtraction.

**With numbers.** Take 1,000 unverified transactions, and suppose we know that 10% of them, 100, are fraud. Score all 1,000 as if they were negatives, and say their average loss is 0.38, a total of 380. The known fraud cases tell us what a fraud case costs when it is treated as a negative: say 2.0 on average. The 100 hidden frauds then account for about $$100 \cdot 2.0 = 200$$ of the total. The remaining 180 belongs to the 900 true negatives, 0.2 each. We have measured the loss on the negatives without knowing which ones they are.

**In symbols.** Let $$\pi = P(y = +1)$$ be the share of positives, assumed known or estimated (0.1 in the example). Write $$\mathbb{E}_P$$, $$\mathbb{E}_N$$ and $$\mathbb{E}_U$$ for averages over the positives, the negatives and the unlabelled data. The risk we would minimize with full labels is

$$
R(f) = \pi\, \mathbb{E}_P\big[\ell(f(x), +1)\big] + (1 - \pi)\, \mathbb{E}_N\big[\ell(f(x), -1)\big] .
$$

The unlabelled data are a mixture of the two classes, so for any function $$g$$:

$$
\mathbb{E}_U[g(x)] = \pi\, \mathbb{E}_P[g(x)] + (1 - \pi)\, \mathbb{E}_N[g(x)]
$$

$$
(1 - \pi)\, \mathbb{E}_N[g(x)] = \mathbb{E}_U[g(x)] - \pi\, \mathbb{E}_P[g(x)] .
$$

This is the subtraction from the example: $$0.38 - 0.1 \cdot 2.0 = 0.18 = 0.9 \cdot 0.2$$. Apply it with $$g(x) = \ell(f(x), -1)$$ and substitute:

$$
R(f) = \pi\, \mathbb{E}_P\big[\ell(f(x), +1)\big] + \mathbb{E}_U\big[\ell(f(x), -1)\big] - \pi\, \mathbb{E}_P\big[\ell(f(x), -1)\big] .
$$

Every term can now be estimated: the first and last from the labelled positives, the middle one from the unlabelled data. This is the **unbiased PU risk** (du Plessis, Niu and Sugiyama).

It requires that the labelled positives are a random sample of all positives, the **SCAR** assumption (selected completely at random). If only the easiest positives get labelled, they do not tell us what the hidden ones cost, and the correction is wrong.

### The nnPU estimator
With a flexible model the unbiased estimator overfits in a recognizable way. The combination $$\mathbb{E}_U[\ell(f, -1)] - \pi\, \mathbb{E}_P[\ell(f, -1)]$$ estimates $$(1 - \pi)\, \mathbb{E}_N[\ell(f, -1)]$$, which can never be negative. On a finite sample, a network can make it negative by assigning very high positive scores to the training positives: their loss for label $$-1$$ grows, the subtracted term grows faster than the unlabelled term, and the estimated risk drops below zero while the classifier gets worse. **nnPU** (Kiryo et al. 2017) clamps it:

$$
\hat R_{\text{nn}}(f) = \pi\, \hat{\mathbb{E}}_P\big[\ell(f, +1)\big] + \max\Big(0,\; \hat{\mathbb{E}}_U\big[\ell(f, -1)\big] - \pi\, \hat{\mathbb{E}}_P\big[\ell(f, -1)\big]\Big) ,
$$

and when the bracket goes negative on a mini-batch it takes a gradient step that pushes it back up rather than further down. This makes PU learning work with deep networks.

A simpler classical alternative (Elkan and Noto 2008) trains a classifier $$g(x) \approx P(s = 1 \mid x)$$ to separate labelled from unlabelled examples, where $$s = 1$$ means "labelled". Under SCAR, a positive is labelled with a constant probability $$c = P(s = 1 \mid y = +1)$$ regardless of $$x$$, and negatives are never labelled, so $$P(s = 1 \mid x) = c\, P(y = +1 \mid x)$$. Hence $$P(y = +1 \mid x) = g(x) / c$$, and $$c$$ is estimated as the average of $$g$$ on held-out labelled positives.

## Partial labels
In **partial-label** learning each example comes with a set of candidate labels, exactly one of which is correct. A photo from a news article lists three names in its caption, and the face belongs to one of them; an annotator unsure between two dog breeds ticks both. The natural loss maximizes the probability of the set, $$-\log \sum_{c \in S_i} p_\theta(c \mid x_i)$$ for candidate set $$S_i$$: the model can put its mass on any candidate, and across many examples the consistent candidate wins, because a wrong name appears with this face only by chance. Progressive methods then reweight the candidates by the model's current predictions, a form of self-training.

## Choosing a strategy
A practical order of questions, for a new task with weak labels:

1. **Is there a good pretrained model?** A strong self-supervised or web-trained backbone reduces how many and how clean labels must be; start with a linear probe or fine-tuning on whatever clean labels exist ([[Transfer Learning]]).
2. **Get a small clean set first.** A few hundred carefully labelled examples, kept for validation and testing, are needed by every method here: to estimate LF accuracies or the transition matrix, to pick the early-stopping point, and to know whether anything works. Noisy validation labels hide the very problems you are fighting ([[Data Quality]]).
3. **Match the method to the weakness.** Many unlabelled examples: semi-supervised learning or active learning. Coarse labels: multiple instance learning, CAM-style localization. Expert knowledge but no labels: labelling functions and a label model. Labels with noise: noise-robust training (small-loss selection, GCE, forward correction with an estimated $$T$$), and fix the worst labels by hand. Only positives: PU learning with an estimate of the prior.
4. **Check the assumptions.** Conditional independence of LFs, class-conditional rather than instance-dependent noise, SCAR for PU, the cluster assumption for semi-supervised learning: each method is exact under its assumption and can fail quietly without it.
5. **Report the cost.** The number of hand labels used anywhere (including for tuning) is part of the result.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Three conditionally independent labelling functions with accuracies 0.9, 0.8 and 0.9 vote spam, spam and not spam on a comment, with balanced classes. What is $$P(\text{spam})$$ under the label model?</summary>

The weights are $$\ln(0.9/0.1) = \ln 9 = 2.197$$ and $$\ln(0.8/0.2) = \ln 4 = 1.386$$, so the log-odds of spam are $$2.197 + 1.386 - 2.197 = 1.386$$ and $$P = 1/(1 + e^{-1.386}) = 1/(1 + 0.25) = 0.8$$. From the likelihoods directly: $$0.9 \cdot 0.8 \cdot 0.1 = 0.072$$ against $$0.1 \cdot 0.2 \cdot 0.9 = 0.018$$, and $$0.072/0.090 = 0.8$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With the noise transition matrix $$T = \begin{pmatrix} 0.9 & 0.1 \\ 0.4 & 0.6 \end{pmatrix}$$ and clean posterior $$p = (0.4, 0.6)$$, what does a model trained on the noisy labels predict?</summary>

It learns the noisy posterior

$$
\tilde p = T^\top p = (0.9 \cdot 0.4 + 0.4 \cdot 0.6,\; 0.1 \cdot 0.4 + 0.6 \cdot 0.6) = (0.6, 0.4) ,
$$

so it predicts class 0 although class 1 is more likely. Forward correction trains through $$T^\top$$ so that the softmax output recovers $$p$$ (see [The noise transition matrix](#the-noise-transition-matrix)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Once the label model gives every example a probabilistic label, why train a separate end model instead of using the label model as the classifier?</summary>

The label model sees only the votes of the labelling functions, so it can say nothing about examples where every function abstains. The end model sees the whole input: it generalizes to examples no function covers and picks up features correlated with the label that no function encodes, which is why it often beats the label model that trained it (see [Why train an end model on the soft labels](#why-train-an-end-model-on-the-soft-labels)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You have known fraud cases and a large set of unverified transactions. What goes wrong if you train a classifier with the unverified transactions as negatives?</summary>

Some unverified transactions are fraud, so hidden positives are trained as negatives and the model underestimates the probability of fraud everywhere. The unbiased PU risk corrects this with the class prior $$\pi$$, by subtracting the share of the unlabelled loss that comes from hidden positives; it assumes the labelled positives are a random sample of all positives (see [The unbiased PU risk](#the-unbiased-pu-risk)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On web-scraped labels with about 30% noise, accuracy on a clean validation set peaks after a few epochs and then falls. What is happening, and what can you do?</summary>

The network first learns the patterns shared by many examples and later memorizes individual labels, including the wrong ones. Stop early at the validation peak, or keep training only on the small-loss part of each batch (co-teaching), or treat the high-loss examples as unlabelled and use a semi-supervised method (see [Early learning, memorization and small-loss selection](#early-learning-memorization-and-small-loss-selection)).

</details>

## Learn more
- [Ratner et al., Snorkel: Rapid Training Data Creation with Weak Supervision](https://arxiv.org/abs/1711.10160): the label model, the end model and user studies of the labelling-function workflow.
- Zhou, "A Brief Introduction to Weakly Supervised Learning" (National Science Review, 2018): the incomplete / inexact / inaccurate taxonomy, with the classical methods for each.
- Patrini et al., "Making Deep Neural Networks Robust to Label Noise: a Loss Correction Approach" (CVPR 2017): forward and backward correction and anchor-point estimation of the transition matrix.
- Han et al., "Co-teaching" (NeurIPS 2018) and Zhang and Sabuncu, "Generalized Cross Entropy Loss" (NeurIPS 2018): small-loss selection and the robust loss above.
- Kiryo et al., "Positive-Unlabeled Learning with Non-Negative Risk Estimator" (NeurIPS 2017): the unbiased PU risk and the nnPU fix.
- Zhou et al., "Learning Deep Features for Discriminative Localization" (CVPR 2016): class activation maps.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): Book 1, the chapter on learning with fewer labelled examples (including weak supervision).
