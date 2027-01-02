---
title: Weak Supervision
updated: 2027-01-02
order: 5
tags: [limited-labels, weak-supervision]
aliases: [Weakly Supervised Learning, Weak Labels, Programmatic Labeling, Snorkel, Noisy Labels, Positive-Unlabeled Learning]
---
> **Why it matters.** Few projects have a correct and detailed label for every example. Often most labels are missing. Or they describe less than we want to predict, such as one tag for a whole photo or one rating for a whole review. Or some of them are wrong. Sometimes there are no labels at all, only rules of thumb, a database of known facts, or examples of a single class. Weak supervision is the name for the methods that train on such signals. Many datasets used in real products are labelled this way, and so are the image–text pairs from the web behind models like [[CLIP]].

**Builds on:** [[Semi-Supervised Learning]] · [[Bayes' Theorem]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Convolutional Neural Networks]]<br>**Leads to:** [[Multiple Instance Learning]] · [[Data Quality]] · [[Calibration and Uncertainty]]
{: .nb-path}

## Three ways a label can be weak
Zhou (2018) sorts weak supervision into three kinds, by how the available labels fall short of the ideal of one correct, fine-grained label per example:

- **Incomplete**: only a small subset of the examples is labelled. A thousand of a million product photos carry a category.
- **Inexact**: the label is coarser than the prediction we want. A photo is tagged "dog" but we want a mask of the dog, which marks every pixel that belongs to it; a video is flagged for an event that fills five seconds of it; a review has a star rating but we want to know which sentence is negative.
- **Inaccurate**: labels exist but some are wrong. Paid online workers guess, labels are taken from the hashtags of a photo, or a rule that searches for a text pattern labels a sentence wrongly.

Real datasets mix all three, and each kind has its own tools. Incomplete supervision is mostly the subject of [[Semi-Supervised Learning]] and active learning; this note covers it briefly and spends most of its time on inexact and inaccurate labels, on programmatic labelling (where simple programs label very many examples, and we accept that some labels are wrong), and on the special case where only positive examples are labelled.

## Incomplete labels
When most examples are unlabelled, two strategies apply. The first is to train on the unlabelled examples too. We can pretrain on them without labels ([[Self-Supervised Learning]]), or train on the model's own confident predictions or ask for the same prediction on two versions of one input ([[Semi-Supervised Learning]]). The second is to choose better which examples to label. In [[Active Learning]], the model picks them, usually the ones it is most uncertain about.

## Inexact labels
The typical inexact problem is **localization from tags**: we have image-level labels ("this photo contains a bicycle") and want boxes or pixel masks. The same pattern appears in video (a clip-level label, frame-level prediction wanted), audio (a recording tagged "dog bark", the bark's time stamps wanted) and text (a document label, the responsible sentence wanted). In all these cases, one example is a **bag** of parts (regions, frames or sentences), and only the bag has a label. Often we know that at least one part is positive, but not which one. The next note, [[Multiple Instance Learning]], is about this setting.

### Class activation maps
For images, an ordinary classifier can also show where the object is. Take a [[Convolutional Neural Networks|CNN]] whose last convolutional layer produces $$K$$ feature maps. Each map is a small grid, and $$A_k(u)$$ is the value of map $$k$$ at position $$u$$. Let $$U$$ be the set of all positions and $$\lvert U \rvert$$ their number. After the last convolution, the network averages each map over all positions (global average pooling) and multiplies the average of map $$k$$ by a weight $$w_{ck}$$, which says how much this map counts for class $$c$$. The sum is the score of class $$c$$:

$$
s_c = \sum_{k=1}^{K} w_{ck} \cdot \frac{1}{\lvert U \rvert} \sum_{u \in U} A_k(u) .
$$

We may add the same numbers in any order, so we can first sum over the maps at each position, and then average over the positions:

$$
s_c = \frac{1}{\lvert U \rvert} \sum_{u \in U} \underbrace{\sum_{k=1}^{K} w_{ck} A_k(u)}_{M_c(u)} .
$$

So the class score is the average of one new map $$M_c(u)$$, the **class activation map** (CAM, Zhou et al. 2016).

Take a small example with two maps and four positions: $$A_1 = (0, 0, 0, 4)$$ and $$A_2 = (2, 0, 2, 0)$$, with the weights 1 and −0.5 for the class "dog". Both maps have the average 1, so the score is 1 − 0.5 = 0.5. The class activation map is $$A_1 - 0.5 A_2 = (-1, 0, -1, 4)$$, and its average is 2/4 = 0.5, the same score. The map also shows that the score comes from the fourth position, so the dog is probably there.

To get a mask, enlarge $$M_c$$ to the size of the image and keep the pixels where it is above a chosen threshold. The mask is rough, but it was learned from image tags alone.

These masks are often too small. To recognize a dog, the face may be enough, so the map marks the face and misses the body. There are several ways to improve the masks:

- erase the marked region from the image and train again, so that the network must find other parts of the dog;
- compute the maps for several sizes of the image and combine them;
- let the marked region grow into neighbouring pixels that look similar, up to the edge of the object.

The improved masks then serve as labels for an ordinary segmentation network, which decides for every pixel what it shows. If some hand labelling is possible, one click per object, a box or a rough line drawn over the object takes far less time than a full mask, and the results come much closer to training on full masks.

## Programmatic labelling
Instead of labelling examples one by one, write down the rules an expert would use and let them label everything. Each rule is a **labelling function** (LF): a small program that looks at an example and votes for a class, or **abstains** when it does not apply. For detecting spam comments under videos:

- LF₁: the comment contains "check out my channel" or a link → spam;
- LF₂: the comment is shorter than five words → not spam;
- LF₃: an off-the-shelf sentiment model says the comment is positive → not spam.

Other common LFs search for a text pattern, look something up in a database, use the author, time or source of an example, or ask an existing model or a language model. Each LF is cheap to write, covers only some examples, and is wrong some of the time; LFs overlap and conflict. Applying $$m$$ LFs to $$n$$ unlabelled examples gives a **label matrix** $$\Lambda \in \{-1, 0, +1\}^{n \times m}$$. It has one row per example and one column per LF, and for a task with two classes each entry is +1 (spam), −1 (not spam) or 0 (abstain). The question is how to turn these votes into one training label per example. This approach is called **data programming** (Ratner et al. 2016), and Snorkel is the software its authors built for it.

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
<figcaption>Figure 1. The programmatic labelling pipeline. Labelling functions vote on each unlabelled example (or abstain), giving the label matrix Λ. A label model estimates how accurate each LF is from their agreements and disagreements, without the true labels, and gives each example a probability instead of a fixed label. The end model, an ordinary classifier that sees the example itself, is then trained on these probabilities (soft labels).</figcaption>
</figure>

### The label model
The simplest way to combine the votes is a **majority vote**: take the class with the most votes and ignore the LFs that abstain. But then a rule that is right 95% of the time counts as much as one that is right 60% of the time. Snorkel gives the LFs different weights. To find the weights, it describes with probabilities how the votes come about. The simplest version assumes:

- the true label $$y$$ is $$+1$$ or $$-1$$, and a share $$\pi = P(y = +1)$$ of all examples is positive;
- each LF $$j$$ votes with a probability that does not depend on $$y$$, and when it votes it is correct with probability $$a_j$$, its **accuracy**;
- for a given true label, the LFs make their mistakes independently: that one LF is wrong does not make another more likely to be wrong. (Snorkel can also handle LFs that are known to depend on each other.)

Write $$\lambda_j$$ for the vote of LF $$j$$ on one example and $$\lambda$$ for all its votes. [[Bayes' Theorem]] gives the probability of each true label once we have seen the votes. Start from $$P(y)$$. Each vote that equals $$y$$ multiplies it by $$a_j$$, and each vote against $$y$$ multiplies it by $$1 - a_j$$. Abstentions can be left out, because they are equally likely for both classes. In the formula, $$\mathbb{1}[\cdot]$$ is 1 if the statement is true and 0 otherwise, so exactly one of the two factors counts for each vote:

$$
P(y \mid \lambda) \propto P(y) \prod_{j:\, \lambda_j \ne 0} a_j^{\mathbb{1}[\lambda_j = y]} (1 - a_j)^{\mathbb{1}[\lambda_j \ne y]} .
$$

The sign $$\propto$$ means that we still have to divide by a number so that the two probabilities add up to 1. That number disappears when we divide the formula for $$y = +1$$ by the one for $$y = -1$$. For one vote $$\lambda_j = +1$$ the factor is $$a_j / (1 - a_j)$$; for $$\lambda_j = -1$$ it is the inverse. Both cases are $$\big(a_j / (1 - a_j)\big)^{\lambda_j}$$. Taking logarithms turns the product into a sum:

$$
\log \frac{P(y = +1 \mid \lambda)}{P(y = -1 \mid \lambda)} = \log \frac{\pi}{1 - \pi} + \sum_{j:\, \lambda_j \ne 0} \lambda_j \log \frac{a_j}{1 - a_j} .
$$

This is a **weighted vote**: the vote of LF $$j$$ counts with weight $$w_j = \log\big(a_j / (1 - a_j)\big)$$, the log-odds that it is right. The left side is the log-odds of class $$+1$$, and the [[Logistic Regression|sigmoid]] turns it back into a probability. An LF at 50% accuracy gets weight 0; a 95% LF gets weight $$\log 19 = 2.94$$; a 99% LF gets $$\log 99 = 4.60$$. If all accuracies are equal (and above 50%) and both classes are equally common, all weights are equal, and the result is the majority vote again.

### Majority vote and weighted vote on one comment
Take the three spam LFs with accuracies $$a_1 = 0.95$$, $$a_2 = 0.6$$, $$a_3 = 0.6$$, and equally common classes ($$\pi = 0.5$$, so the term $$\log \frac{\pi}{1 - \pi} = \log 1$$ is 0). The comment "check out my channel" triggers all three: LF₁ votes spam ($$+1$$, it names a channel), LF₂ votes not spam ($$-1$$, it has four words), LF₃ votes not spam ($$-1$$, its tone is positive).

**Majority vote:** two against one, not spam.

**Weighted vote:** the weights are $$w_1 = \log(0.95/0.05) = \log 19 = 2.944$$ and $$w_2 = w_3 = \log(0.6/0.4) = \log 1.5 = 0.405$$. The log-odds of spam are

$$
2.944 \cdot (+1) + 0.405 \cdot (-1) + 0.405 \cdot (-1) = 2.134 ,
$$

$$
P(\text{spam} \mid \lambda) = \frac{1}{1 + e^{-2.134}} = 0.894 .
$$

Bayes' theorem gives the same number directly. If the comment is spam, LF₁ is right (0.95) and the other two are wrong (0.4 each); if it is not spam, LF₁ is wrong (0.05) and the other two are right (0.6 each): $$\frac{0.95 \cdot 0.4 \cdot 0.4}{0.95 \cdot 0.4 \cdot 0.4 + 0.05 \cdot 0.6 \cdot 0.6} = \frac{0.152}{0.152 + 0.018} = 0.894$$. The vote of the one reliable LF counts more than the two weak ones together. If all three had voted spam, the probability would be 0.342/(0.342 + 0.008) = 0.977, with 0.95 · 0.6 · 0.6 = 0.342 and 0.05 · 0.4 · 0.4 = 0.008. These probabilities can only be trusted if the accuracies are right and the LFs really make independent mistakes. If two LFs tend to be wrong together, the result is too confident.

### Learning the accuracies without labels
The accuracies were given above, but in practice nobody knows them, because the true labels are missing. They can still be estimated from how often the LFs **agree with each other**.

**What agreement reveals.** Take the three spam LFs, with true accuracies 0.95, 0.6 and 0.6, and look only at examples where all of them vote. Two LFs agree when both are right or both are wrong:

- LF₁ and LF₂ agree with probability $$0.95 \cdot 0.6 + 0.05 \cdot 0.4 = 0.59$$.
- LF₁ and LF₃ agree equally often, 0.59.
- LF₂ and LF₃ agree with probability $$0.6 \cdot 0.6 + 0.4 \cdot 0.4 = 0.52$$.

LF₁ agrees with the others more often than they agree with each other. That is a sign that LF₁ is the most accurate, and we saw it without a single true label.

**From agreement to accuracy.** Votes are $$+1$$ or $$-1$$, so the product $$\lambda_i \lambda_j$$ is $$+1$$ when two LFs agree and $$-1$$ when they disagree. Its average is the agreement rate minus the disagreement rate: $$0.59 - 0.41 = 0.18$$ for LF₁ and LF₂, the same for LF₁ and LF₃, and $$0.52 - 0.48 = 0.04$$ for LF₂ and LF₃.

To connect these averages to the accuracies, write each vote as $$\lambda_j = y\, s_j$$, where $$s_j = +1$$ if the LF is right (probability $$a_j$$) and $$-1$$ if it is wrong. The average of $$s_j$$ is $$\mu_j = a_j - (1 - a_j) = 2a_j - 1$$. In the product of two votes, $$y$$ appears twice, and $$y^2 = 1$$ for both classes. And because the LFs make independent mistakes, the average of the product is the product of the averages:

$$
\mathbb{E}[\lambda_i \lambda_j] = \mathbb{E}[y^2 s_i s_j] = \mathbb{E}[s_i]\, \mathbb{E}[s_j] = \mu_i \mu_j .
$$

The left side can be counted from the votes. Three LFs give three such averages, $$\mu_1 \mu_2$$, $$\mu_1 \mu_3$$ and $$\mu_2 \mu_3$$. Multiply the first two and divide by the third: $$\mu_2$$ and $$\mu_3$$ cancel, and $$\mu_1^2$$ remains. So

$$
\mu_1 = \sqrt{\frac{\mathbb{E}[\lambda_1 \lambda_2]\; \mathbb{E}[\lambda_1 \lambda_3]}{\mathbb{E}[\lambda_2 \lambda_3]}} .
$$

We take the positive root because we assume that the LFs are right more often than wrong. For the spam LFs, $$\mu_1 = \sqrt{0.18 \cdot 0.18 / 0.04} = \sqrt{0.81} = 0.9$$, so $$a_1 = (1 + 0.9)/2 = 0.95$$, the correct accuracy.

**In Snorkel.** With more LFs there are many such averages, and in real data they never fit together exactly. Snorkel therefore searches for the accuracies that fit best, for example those that make the observed votes $$\Lambda$$ most likely. Applying the formula above to groups of three LFs is a faster alternative.

**When it fails.** At least three LFs are needed, and they must often vote on the same examples, because otherwise there is no agreement to count. They must also not be copies of one rule. Two nearly equal rules agree almost always, so both look very accurate, and their single opinion is counted twice.

Is the label model worth the effort, compared with a majority vote? That depends on how many LFs vote on each example (Figure 2). With very few LFs, most examples get one vote or none, so there is nothing to weigh. With very many, the majority is almost always right anyway. Learned weights help most in between.

<figure class="nb-fig">
<img src="/assets/img/notebook/weak-supervision-label-density.svg" alt="Line plot of modelling advantage, from 0 to 0.2, against the number of labelling functions on a log axis from 1 to 1000. Two vertical lines split the axis into low density (choose MV) below about 6 LFs, mid density (choose GM) from about 6 to 150, and high density (choose MV) above. The learned generative model's advantage (red) rises from 0 to a peak of about 0.08 near 25 to 40 LFs and falls back to 0 by about 250. The optimal model (green) and the optimizer's upper bound (orange) have the same hump shape, higher; a low-density bound (blue) rises steeply on the left." width="520" loading="lazy">
<figcaption>Figure 2. How much label accuracy a learned label model gains over majority vote (the "modelling advantage"), against the number of labelling functions, on synthetic data where the LFs are 75% accurate on average and each votes on 10% of the examples. The learned model (GM in the figure, red) helps only in the middle, with a peak near 25 to 40 LFs, which means about 2.5 to 4 votes per example. With few LFs (left) or many (right), majority vote (MV) is as good. The green curve is the gain with the best possible weights. The orange and blue curves are upper limits on this gain; Snorkel uses such limits to decide whether to fit the model at all.
<span class="nb-credit">Source: Ratner et al. (2017), <a href="https://arxiv.org/abs/1711.10160">Snorkel: Rapid Training Data Creation with Weak Supervision</a>, Fig. 4.</span></figcaption>
</figure>

### Why train an end model on the soft labels
The label model gives each example $$x_i$$ a probability for each class, $$\tilde p_i = P(y \mid \Lambda_i)$$, where $$\Lambda_i$$ is its row of votes. Now train an ordinary network on the examples themselves. Write $$\tilde p_{i,c}$$ for the probability of class $$c$$ from the label model and $$p_\theta(c \mid x_i)$$ for the one from the network. The loss is the cross-entropy between the two, called a **noise-aware loss**:

$$
\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \sum_{c} \tilde p_{i,c} \log p_\theta(c \mid x_i) .
$$

This is the usual [[Cross-Entropy and KL Divergence|cross-entropy]], with probabilities in place of a one-hot label. The comment above has the target 0.894 for spam and 0.106 for not spam, so it pulls the network strongly toward spam. A comment with the target 0.5 for both pulls it toward neither. Examples on which every LF abstains are left out.

Why not use the label model itself as the classifier? It only sees the votes, so it can say nothing about a comment on which no LF votes. The network reads the whole comment. It can learn, for example, that words like "subscribe" often appear next to "check out my channel", and then recognize spam that contains only "subscribe". In practice the network is often more accurate than the label model that trained it.

People then improve the LFs step by step. They check how many examples each LF votes on and where the LFs contradict each other, measure the accuracy on a small set labelled by hand, add or correct LFs, and train again.

### Distant supervision
**Distant supervision** gets labels from an existing collection of facts. The classic case is relation extraction, where a model reads a sentence and says how two names in it are related (Mintz et al. 2009). A knowledge base, a database of facts, states that (Paris, capital of, France). Every sentence that mentions both Paris and France is labelled as expressing "capital of". Many do not ("she flew from Paris to Lyon, France"), so many labels are wrong. Multiple instance learning helps here too: treat all sentences that mention the pair as one bag, and assume only that **at least one** of them expresses the relation.

Images can be labelled in a similar way from their hashtags, or from the text that stands with them on a web page, and audio from the title of its video. With enough data, such weak labels can train strong models. Mahajan et al. (2018) pretrained on billions of public photos with hashtags as labels. [[CLIP]] used 400 million images from the web with their texts, and learned to match each image with its own text.

## Inaccurate labels
Wrong labels are also called **label noise**. There are three kinds. The noise is *symmetric* if every label is equally likely to be wrong and every wrong class is equally likely. It is *class-conditional* if it depends on the true class: for example, wolves are labelled "dog" more often than cats are. It is *instance-dependent* if it also depends on the example: a blurry photo is mislabelled more often than a sharp one. [[Data Quality]] explains how to find wrong labels and correct them. This section is about training a good model although some labels stay wrong.

### The noise transition matrix
Suppose the labels of class 0 are wrong 20% of the time and those of class 1 are wrong 30% of the time. Does a model trained on them still pick the right class?

**Count the labels.** Take 1,000 inputs that all look alike, where 450 are truly class 0 and 550 are truly class 1. The best prediction for them is class 1. Now add the noise:

- Of the 450 in class 0, 80% keep their label: 360 are labelled 0, and 90 are labelled 1.
- Of the 550 in class 1, 30% are flipped: 165 are labelled 0, and 385 are labelled 1.

In total 525 are labelled 0 and 475 are labelled 1. A model that learns from these labels predicts class 0. The noise has moved the decision boundary.

**As a matrix.** Assume the noise depends on the true class but not on the input. Write $$y$$ for the true class and $$\tilde y$$ for the given, possibly wrong label. An example of class $$i$$ gets the label $$j$$ with probability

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

The transpose is needed because the sum runs over the rows of $$T$$, one for each true class. With $$p = (0.45, 0.55)$$ this gives the same numbers as the count:

$$
\tilde p = T^\top p = (0.8 \cdot 0.45 + 0.3 \cdot 0.55,\; 0.2 \cdot 0.45 + 0.7 \cdot 0.55) = (0.525, 0.475) .
$$

So a model trained with cross-entropy on noisy labels learns $$\tilde p(x)$$, not $$p(x)$$. Noise that differs between classes can move the decision boundary, as here. Symmetric noise, the same for every class, does not, as long as the right label stays more common than each wrong one ([[Data Quality]] shows why).

### Forward correction
If $$T$$ is known, we can use it during training (Patrini et al. 2017). The network computes class scores $$f_\theta(x)$$ and probabilities $$\hat p_\theta(x) = \mathrm{softmax}(f_\theta(x))$$. We want these to be the probabilities of the **true** classes. Multiplying them by $$T^\top$$ gives the probabilities of the noisy labels, and these are compared with the noisy label $$\tilde y$$ that we have:

$$
\ell_{\rightarrow}(x, \tilde y) = -\log \big(T^\top \hat p_\theta(x)\big)_{\tilde y} .
$$

The index $$\tilde y$$ means: take the entry of this vector that belongs to the noisy label. This is ordinary cross-entropy for the noisy labels. Averaged over many examples, cross-entropy is smallest when the predicted probabilities equal the true ones ([[Cross-Entropy and KL Divergence|Gibbs' inequality]]), here those of the noisy labels:

$$
T^\top \hat p_\theta(x) = \tilde p(x) = T^\top p(x) .
$$

If $$T$$ is invertible, multiply both sides by $$(T^\top)^{-1}$$:

$$
\hat p_\theta(x) = p(x) .
$$

So the softmax output gives the probabilities of the true classes, although the network has only seen noisy labels. This holds for a flexible enough network and enough data. In the example, the model would output $$(0.45, 0.55)$$ and predict class 1. To classify new inputs, use $$\hat p_\theta$$ directly, without $$T$$.

The alternative, **backward correction**, changes the losses and not the probabilities. Let $$\boldsymbol{\ell} = (\ell_0, \ell_1)$$ be the losses the model would get for label 0 and for label 1. For a noisy label $$\tilde y$$, use the entry $$\tilde y$$ of $$T^{-1} \boldsymbol{\ell}$$. In the example, $$T^{-1}$$ has the rows (1.4, −0.4) and (−0.6, 1.6). So label 0 costs $$1.4\,\ell_0 - 0.4\,\ell_1$$, and label 1 costs $$-0.6\,\ell_0 + 1.6\,\ell_1$$. An input of class 0 gets label 0 in 80% of cases and label 1 in 20%, so its average cost is

$$
0.8\,(1.4\,\ell_0 - 0.4\,\ell_1) + 0.2\,(-0.6\,\ell_0 + 1.6\,\ell_1) = \ell_0 ,
$$

the loss for the true label. In general, the average for true class $$y$$ is $$\sum_j T_{yj} (T^{-1} \boldsymbol{\ell})_j = (T T^{-1} \boldsymbol{\ell})_y = \ell_y$$. But because of the negative numbers in $$T^{-1}$$, the loss of a single example can be negative, and it changes a lot from one example to the next. Forward correction usually trains better.

**Estimating $$T$$.** If some examples have both a noisy and a checked label, count: of the examples that are truly class 0, which share is labelled 1, and so on. Without checked labels, use **anchor points**, inputs that surely belong to one class. For an input that is surely class 0, $$p(x) = (1, 0)$$, so $$\tilde p(x) = (0.8, 0.2)$$, which is the first row of $$T$$. To find such inputs, train a model on the noisy labels and take, for each class, the example with the highest predicted probability of that class. The predicted probabilities of this example are then the row.

The weak point of both corrections is the assumption that the noise does not depend on the input. In real data, hard and unclear examples are mislabelled more often.

### Robust losses
Another route needs no matrix $$T$$. It changes the loss so that wrong labels do less damage.

**Why cross-entropy is sensitive.** Suppose a photo of a cat is wrongly labelled "dog", and a good model gives "dog" a probability of only 0.01. Cross-entropy charges $$-\log 0.01 = 4.61$$, against $$0.69$$ for a label with probability 0.5. The more certain the model is that the label is wrong, the larger the loss, and there is no upper limit. A few wrong labels can therefore influence the training more than many correct ones.

**A bounded loss.** The mean absolute error (MAE) adds up the absolute differences between the one-hot label and the softmax output. Take three classes and $$\hat p = (0.7, 0.2, 0.1)$$. If the label is class 1, the one-hot vector is $$(1, 0, 0)$$ and the loss is 0.3 + 0.2 + 0.1 = 0.6. This is twice the missing probability 0.3, because what class 1 lacks is what the other classes have together. In general, for label $$k$$ with one-hot vector $$e_k$$, the loss is $$\lVert e_k - \hat p \rVert_1 = 2(1 - \hat p_k)$$, so it is never more than 2.

It also has a useful property. The losses for the three possible labels are 0.6, 1.6 and 1.8, which sum to 4. Any other $$\hat p$$ gives the same sum. A loss whose sum over all labels is a constant, $$\sum_{k=1}^{C} \ell(f(x), k) = A$$, is called **symmetric**. For MAE with $$C$$ classes, $$A = 2(C - 1)$$, which is 4 for three classes. Cross-entropy is not symmetric.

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

This is the clean loss times a number, plus a constant. The number is positive whenever $$\eta < (C - 1)/C$$, for ten classes whenever fewer than 90% of the labels are wrong. Then the model with the smallest loss on the clean labels also has the smallest loss on the noisy ones (Ghosh et al. 2017).

**A compromise.** MAE has the opposite problem. Examples with a low probability for their label hardly change the model, also when the label is correct and the example is only difficult. So on hard datasets it learns slowly and does not even fit the training data well. The **generalized cross-entropy** (GCE, Zhang and Sabuncu 2018) lies between the two. A number $$q$$ sets how close it is to each:

$$
\ell_q(\hat p, y) = \frac{1 - \hat p_y^{\,q}}{q}, \qquad 0 < q \le 1 .
$$

As $$q \to 0$$ it tends to $$-\log \hat p_y$$ (cross-entropy); at $$q = 1$$ it is $$1 - \hat p_y$$ (MAE up to a factor 2). Its gradient is $$-\hat p_y^{\,q-1} \nabla \hat p_y = \hat p_y^{\,q} \cdot \big(-\nabla \log \hat p_y\big)$$, which is the cross-entropy gradient multiplied by $$\hat p_y^{\,q}$$. With $$q = 0.7$$, a label to which the model gives probability 0.9 keeps $$0.9^{0.7} = 0.93$$ of its gradient, and one with probability 0.01 keeps only $$0.01^{0.7} = 0.04$$. An example whose label the model finds very unlikely, as with many wrong labels, then has little influence.

### Early learning, memorization and small-loss selection
Deep networks can fit any labelling, even random labels (Zhang et al. 2017), so with enough training they memorize the wrong labels too. But they do not learn everything at once. Arpit et al. (2017) showed that networks first learn simple patterns that many examples share, and only later memorize single examples that do not follow them. With noisy labels, the accuracy on a test set with correct labels therefore first rises (the **early-learning** phase), reaches a peak, and then falls as the network starts to memorize the wrong labels. This can be used in three ways:

- **Early stopping.** Measure the accuracy during training on a validation set whose labels have been checked, and keep the model from the peak.
- **Small-loss selection.** During early learning, mislabelled examples have high loss, because the model predicts the true class and disagrees with the label. So in each batch, train only on the examples with the smallest loss. This leaves out most of the wrong labels. But if a network chooses its own training examples, a wrong choice makes it more certain of the same mistake. **Co-teaching** (Han et al. 2018) therefore trains two networks, and each chooses the small-loss examples for the **other** one. At first all examples are used. Then the share is lowered step by step to $$1 - \hat\eta$$, where $$\hat\eta$$ is the estimated share of wrong labels: with 30% wrong labels, 70% of each batch are kept.
- **Keep the examples, drop the labels.** DivideMix (Li et al. 2020) looks at the losses of all examples. They form two groups, small losses for mostly correct labels and large losses for mostly wrong ones. It describes each group by a Gaussian (a Gaussian mixture) to decide which group an example belongs to. Then it throws away the labels of the large-loss group, treats these examples as **unlabelled**, and trains with a semi-supervised method ([[Semi-Supervised Learning]]).

A related method, early-learning regularization, keeps a running average of the predictions for each example. It adds a term to the loss that holds new predictions close to this average. So the network finds it harder to switch later to a wrong label.

## Positive-unlabelled learning
Sometimes only one class is ever labelled. A user bookmarks pages they like but never marks the ones they dislike; a database lists known fraud cases but the rest of the transactions are not verified to be clean; an ecological survey records where a species was seen, not where it is absent. We have a set of labelled positives and a large unlabelled set that contains both positives and negatives. This is called positive-unlabelled (PU) learning. If we simply treat all unlabelled examples as negatives, the hidden positives among them are trained as negatives, and the model gives probabilities of the positive class that are too low.

### The unbiased PU risk
To train a classifier we need two averages: the loss on positives when the target is "positive", and the loss on negatives when the target is "negative". We have no labelled negatives, so the second average cannot be measured directly. It can be computed by subtraction.

**With numbers.** Take 1,000 unverified transactions, and suppose we know that 10% of them, 100, are fraud. Score all 1,000 as if they were negatives, and say their average loss is 0.38, a total of 380. The known fraud cases tell us what a fraud case costs when it is treated as a negative: say 2.0 on average. The 100 hidden frauds then account for about $$100 \cdot 2.0 = 200$$ of the total. The remaining 180 belongs to the 900 true negatives, 0.2 each. We have measured the loss on the negatives without knowing which ones they are.

**In symbols.** Let $$\pi = P(y = +1)$$ be the share of positives, assumed known or estimated (0.1 in the example). Write $$\mathbb{E}_P$$, $$\mathbb{E}_N$$ and $$\mathbb{E}_U$$ for averages over the positives, the negatives and the unlabelled data. Let $$f(x)$$ be the score the model gives to $$x$$, and $$\ell(f(x), +1)$$ and $$\ell(f(x), -1)$$ its loss when the target is positive or negative. The **risk** is the average loss over all data. With full labels it would be

$$
R(f) = \pi\, \mathbb{E}_P\big[\ell(f(x), +1)\big] + (1 - \pi)\, \mathbb{E}_N\big[\ell(f(x), -1)\big] .
$$

The unlabelled data contain a share $$\pi$$ of positives and a share $$1 - \pi$$ of negatives. So for any function $$g$$, the average over them is the sum of the two parts, and we can solve for the negative part:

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

Every term can now be estimated: the first and last from the labelled positives, the middle one from the unlabelled data. This is the **unbiased PU risk** (du Plessis, Niu and Sugiyama). It is called unbiased because, averaged over many samples of data, the estimate equals the risk with full labels.

It requires that the labelled positives are a random sample of all positives, the **SCAR** assumption (selected completely at random). If only the easiest positives get labelled, they do not tell us what the hidden ones cost, and the correction is wrong.

### The nnPU estimator
With a deep network, the subtraction can go wrong. The difference $$\mathbb{E}_U[\ell(f, -1)] - \pi\, \mathbb{E}_P[\ell(f, -1)]$$ stands for the loss on the negatives, which can never be below zero. In the example it was 0.38 − 0.1 · 2.0 = 0.18. But a network can memorize the labelled positives and give them very high scores. Then their loss for the label $$-1$$ grows, say from 2.0 to 5.0, while the unlabelled average hardly changes, because these examples are not in it. The difference becomes 0.38 − 0.1 · 5.0 = −0.12. The estimated risk falls, so training continues in this direction, although the classifier gets worse. **nnPU** (non-negative PU, Kiryo et al. 2017) replaces a negative difference by 0. A hat on $$\mathbb{E}$$ marks an average over the data we have:

$$
\hat R_{\text{nn}}(f) = \pi\, \hat{\mathbb{E}}_P\big[\ell(f, +1)\big] + \max\Big(0,\; \hat{\mathbb{E}}_U\big[\ell(f, -1)\big] - \pi\, \hat{\mathbb{E}}_P\big[\ell(f, -1)\big]\Big) .
$$

If the difference is negative on a mini-batch, nnPU also takes a training step that raises it again. With this change, deep networks can be trained on PU data.

An older and simpler method (Elkan and Noto 2008) first trains a classifier to tell labelled from unlabelled examples. Write $$s = 1$$ for "labelled", so its output is $$g(x) \approx P(s = 1 \mid x)$$. Under SCAR, a positive is labelled with a constant probability $$c = P(s = 1 \mid y = +1)$$ regardless of $$x$$, and negatives are never labelled, so $$P(s = 1 \mid x) = c\, P(y = +1 \mid x)$$. Hence $$P(y = +1 \mid x) = g(x) / c$$. For example, if one positive in five is labelled, $$c = 0.2$$, and an input with $$g(x) = 0.15$$ is positive with probability 0.15/0.2 = 0.75. To estimate $$c$$, average $$g$$ over labelled positives that were not used for training: they are all positive, so $$g$$ should be about $$c$$ on them.

## Partial labels
In **partial-label** learning each example comes with a set of candidate labels, exactly one of which is correct. A photo from a news article lists three names in its caption, and the face belongs to one of them; an annotator unsure between two dog breeds ticks both. We can add up the probabilities of all candidates and ask that this sum be high. With the set of candidates $$S_i$$, the loss is $$-\log \sum_{c \in S_i} p_\theta(c \mid x_i)$$. If the model gives the three names 0.5, 0.2 and 0.1, the sum is 0.8 and the loss is −log 0.8 = 0.22. The loss does not say which of the three is right. The model finds out from many photos: the right name appears with this face again and again, the other names only now and then. Some methods go further and give each candidate a weight, the model's current probability for it. This is a form of self-training.

## Choosing a strategy
A practical order of questions, for a new task with weak labels:

1. **Is there a good pretrained model?** With a backbone pretrained on much data, fewer labels are needed. Start by training a linear classifier on its features, or by fine-tuning it, on the correct labels you have ([[Transfer Learning]]).
2. **Get a small clean set first.** A few hundred carefully labelled examples, kept for validation and testing, are needed by every method here: to check the LFs or estimate the transition matrix, to choose when to stop training, and to see whether the method works at all. If the validation labels are wrong too, you cannot see these things ([[Data Quality]]).
3. **Match the method to the weakness.** Many unlabelled examples: semi-supervised learning or active learning. Coarse labels: multiple instance learning, CAM-style localization. Expert knowledge but no labels: labelling functions and a label model. Labels with noise: noise-robust training (small-loss selection, GCE, forward correction with an estimated $$T$$), and fix the worst labels by hand. Only positives: PU learning with an estimate of the share of positives $$\pi$$.
4. **Check the assumptions.** The label model assumes that the LFs make independent mistakes. Forward correction assumes that the noise depends only on the class. PU learning assumes that the labelled positives are a random sample (SCAR). Semi-supervised learning assumes that points of one cluster share a class. If the assumption is wrong, the method still gives an answer, without any warning, but the answer can be bad.
5. **Report the cost.** The number of hand labels used anywhere (including for tuning) is part of the result.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Three conditionally independent labelling functions with accuracies 0.9, 0.8 and 0.9 vote spam, spam and not spam on a comment, with balanced classes. What is $$P(\text{spam})$$ under the label model?</summary>

The weights are $$\ln(0.9/0.1) = \ln 9 = 2.197$$ and $$\ln(0.8/0.2) = \ln 4 = 1.386$$, so the log-odds of spam are $$2.197 + 1.386 - 2.197 = 1.386$$ and $$P = 1/(1 + e^{-1.386}) = 1/(1 + 0.25) = 0.8$$. From the likelihoods directly: $$0.9 \cdot 0.8 \cdot 0.1 = 0.072$$ against $$0.1 \cdot 0.2 \cdot 0.9 = 0.018$$, and $$0.072/0.090 = 0.8$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With the noise transition matrix $$T = \begin{pmatrix} 0.9 & 0.1 \\ 0.4 & 0.6 \end{pmatrix}$$ and the true class probabilities $$p = (0.4, 0.6)$$, what does a model trained on the noisy labels predict?</summary>

It learns the probabilities of the noisy labels

$$
\tilde p = T^\top p = (0.9 \cdot 0.4 + 0.4 \cdot 0.6,\; 0.1 \cdot 0.4 + 0.6 \cdot 0.6) = (0.6, 0.4) ,
$$

so it predicts class 0 although class 1 is more likely. Forward correction trains through $$T^\top$$ so that the softmax output becomes the clean probabilities $$p$$ again (see [The noise transition matrix](#the-noise-transition-matrix)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Once the label model gives every example a probabilistic label, why train a separate end model instead of using the label model as the classifier?</summary>

The label model sees only the votes of the labelling functions, so it can say nothing about examples where every function abstains. The end model sees the whole input. It can classify examples on which no function votes, and it can use signs that no function looks at, such as other words that often appear in spam. So it is often more accurate than the label model that trained it (see [Why train an end model on the soft labels](#why-train-an-end-model-on-the-soft-labels)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You have known fraud cases and a large set of unverified transactions. What goes wrong if you train a classifier with the unverified transactions as negatives?</summary>

Some unverified transactions are fraud, so these hidden positives are trained as negatives, and the model gives probabilities of fraud that are too low. The unbiased PU risk corrects this with the share of fraud $$\pi$$, which must be known or estimated, by subtracting the share of the unlabelled loss that comes from hidden positives; it assumes the labelled positives are a random sample of all positives (see [The unbiased PU risk](#the-unbiased-pu-risk)).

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
