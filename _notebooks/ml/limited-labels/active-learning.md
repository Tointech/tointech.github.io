---
title: Active Learning
updated: 2027-01-02
order: 4
tags: [limited-labels, data]
aliases: [Uncertainty Sampling, Query Strategies, Pool-Based Active Learning]
---
> **Why it matters.** Unlabelled data is cheap and labels are not: an expert annotator might label a few hundred examples a day. Active learning lets the model choose which examples to label next, so that the budget goes to examples the model is unsure about, or to kinds of data it has not seen yet, and not to examples it already gets right. Done well, it reaches the same accuracy with fewer labels. Done carelessly, it is no better than choosing at random, and the labelled examples no longer look like the real data.

**Builds on:** [[Entropy]] · [[Mutual Information]] · [[Calibration and Uncertainty]] · [[k-Means Clustering]] · [[Transfer Learning]] · [[Experiments and Statistics]] · [[Semi-Supervised Learning]]<br>**Leads to:** [[Weak Supervision]] · [[Data Quality]] · [[Distribution Shift]]
{: .nb-path}

## Choosing which examples to label
You have a million unlabelled support tickets, photos or audio clips, and money to label 2,000 of them. Drawing 2,000 at random is the default. But most random draws are easy, common cases that the model learns from the first few hundred; the rare classes and the confusing borderline cases, where extra labels help most, are a small fraction of the draws. If one ticket in 200 reports a security problem, 2,000 random tickets contain only about 10 of them. **Active learning** replaces the random draw with a *query strategy*: the current model looks at the unlabelled data and asks for the labels it expects to learn the most from.

There are three classic settings. In **pool-based** active learning, the one used almost everywhere in practice and in this note, a large pool of unlabelled examples is available and the learner picks from it. In **stream-based** selection, examples arrive one at a time and the learner decides on the spot whether to ask for a label (useful when data cannot be stored). In **membership query synthesis**, the learner makes up new inputs itself and asks for their labels. This is rarely used with images or text, because a made-up image often shows nothing a person could name.

## The pool-based loop
Notation: a labelled set $$\mathcal{L}$$ (initially a small *seed* set), an unlabelled pool $$\mathcal{U}$$, a batch size $$b$$ (how many labels we ask for at once), and a total label budget. For example, with a budget of 2,000 labels, a seed set of 200 and $$b = 300$$, there are 6 rounds. Each round:

1. Train the model on $$\mathcal{L}$$.
2. Compute a score $$a(x)$$ for every $$x \in \mathcal{U}$$, which says how useful its label would be. The rule that gives this score is called the *acquisition function*.
3. Select a batch $$\mathcal{B}$$ of $$b$$ examples with high scores (or examples that have high scores and also differ from each other).
4. Ask annotators for their labels, then move them: $$\mathcal{L} \leftarrow \mathcal{L} \cup \mathcal{B}$$, $$\mathcal{U} \leftarrow \mathcal{U} \setminus \mathcal{B}$$. In words: add the batch to the labelled set and take it out of the pool.

<figure class="nb-fig">
<svg viewBox="0 0 600 250" width="600" role="img" aria-label="The pool-based active learning loop: train on the labelled set, score the unlabelled pool, select a batch, have it labelled, repeat">
<rect class="fm" x="30" y="30" width="220" height="60"/>
<text class="tb tc" x="140" y="54">Labelled set L</text>
<text class="ts tc" x="140" y="74">starts with a small seed set</text>
<rect class="fm" x="350" y="30" width="220" height="60"/>
<text class="tb tc" x="460" y="54">Train model on L</text>
<text class="ts tc" x="460" y="74">same model and recipe every round</text>
<rect class="fm" x="350" y="150" width="220" height="60"/>
<text class="tb tc" x="460" y="174">Score the pool U</text>
<text class="ts tc" x="460" y="194">uncertainty, disagreement, diversity</text>
<rect class="fm" x="30" y="150" width="220" height="60"/>
<text class="tb tc" x="140" y="174">Query b labels</text>
<text class="ts tc" x="140" y="194">annotator labels the chosen batch</text>
<line class="c1 thick" x1="250" y1="60" x2="340" y2="60"/><polygon class="f1" points="350,60 338,54 338,66"/>
<line class="c1 thick" x1="460" y1="90" x2="460" y2="140"/><polygon class="f1" points="460,150 454,138 466,138"/>
<line class="c1 thick" x1="350" y1="180" x2="260" y2="180"/><polygon class="f1" points="250,180 262,174 262,186"/>
<line class="c1 thick" x1="140" y1="150" x2="140" y2="100"/><polygon class="f1" points="140,90 134,102 146,102"/>
<text class="ts tc" x="300" y="48">fit</text>
<text class="ts" x="468" y="124">predict on U</text>
<text class="ts tc" x="300" y="198">pick top b</text>
<text class="ts" x="20" y="124">L ← L ∪ B</text>
<text class="ts" x="20" y="138">U ← U \ B</text>
<text class="t tc" x="300" y="116">one round</text>
<text class="ts tc" x="300" y="236">repeat until the label budget is spent, then evaluate on a fixed, randomly drawn test set</text>
</svg>
<figcaption>Figure 1. Pool-based active learning. Each round retrains on everything labelled so far, scores the whole unlabelled pool, and sends the chosen batch to annotators. The test set stays random, so the accuracy measured on it is a fair estimate of the accuracy on new data.</figcaption>
</figure>

Active learning methods differ in steps 2 and 3: how they score an example, and how they put a batch together from the scores. The loop also costs computing time. In every round the model must be run once on each example of the pool, a million times for a pool of a million, and then it must be trained again. To save time, people use few rounds with large batches.

## Uncertainty sampling
The simplest idea: ask about the examples the current model is least sure of. For a classifier with predicted distribution $$p(y \mid x)$$ over $$C$$ classes, sort the probabilities from largest to smallest and call them $$p_{(1)} \ge p_{(2)} \ge \dots$$. So $$p_{(1)}$$ is the probability of the most likely class and $$p_{(2)}$$ that of the second most likely. There are three standard scores, for least confidence (LC), margin and entropy. Each is larger for more uncertain examples:

$$
a_{\text{LC}}(x) = 1 - p_{(1)}, \qquad a_{\text{margin}}(x) = -\big(p_{(1)} - p_{(2)}\big), \qquad a_{\text{ent}}(x) = -\sum_{c=1}^{C} p(c \mid x) \log p(c \mid x) .
$$

- **Least confidence** looks only at the top class.
- **Margin** looks at the top two: a small gap between the two best classes means the example lies near a decision boundary between them. The minus sign makes the score larger when the gap is smaller.
- **Entropy** ([[Entropy]]) looks at the whole distribution: it is largest when probability is spread over many classes. Its maximum is $$\log C$$, reached when all $$C$$ classes have the same probability.

With two classes, all three put the examples in the same order. If one class has probability $$p$$, the other has $$1 - p$$, and each score only depends on how far $$p$$ is from 0.5: the closer, the higher the score. With three or more classes the orders can differ.

### Four predictions by hand
A 3-class model predicts on four pool examples. Entropies are in bits (maximum $$\log_2 3 \approx 1.585$$):

| example | $$p(y \mid x)$$ | least confidence | margin $$p_{(1)} - p_{(2)}$$ | entropy (bits) |
|---|---|---|---|---|
| $$x_1$$ | (0.90, 0.05, 0.05) | 0.10 | 0.85 | 0.569 |
| $$x_2$$ | (0.48, 0.47, 0.05) | 0.52 | 0.01 | 1.236 |
| $$x_3$$ | (0.40, 0.30, 0.30) | 0.60 | 0.10 | 1.571 |
| $$x_4$$ | (0.60, 0.20, 0.20) | 0.40 | 0.40 | 1.371 |

The margin column shows the gap itself, so there the smallest number means the most uncertain example. Check the row of $$x_3$$, with probabilities 0.40, 0.30 and 0.30. Least confidence is 1 − 0.40 = 0.60, the margin is 0.40 − 0.30 = 0.10, and the entropy is

$$
-\big(0.4 \log_2 0.4 + 2 \times 0.3 \log_2 0.3\big) = 0.529 + 2 \times 0.521 = 1.571 .
$$

The rankings, most uncertain first:

- least confidence: $$x_3, x_2, x_4, x_1$$;
- margin: $$x_2, x_3, x_4, x_1$$;
- entropy: $$x_3, x_4, x_2, x_1$$.

All three put $$x_1$$ last, because the model gives one class 90%. They disagree about $$x_2$$. There, two classes are almost tied at 0.48 and 0.47, and the third has only 0.05. Margin puts $$x_2$$ first, because its label would show on which side of the boundary between these two classes it lies. Entropy puts it third, below $$x_4$$. In $$x_4$$ the top class is clearly ahead, 0.60 against 0.20, but all three classes still have some probability, and this raises the entropy. With many classes the effect is stronger: many small probabilities add up to a high entropy, even when the model has a clear favourite. In such cases margin is often the better choice.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["class 1","class 2","class 3"],"logits":[-0.734,-0.755,-2.996],"temperature":1}'></div>
<figcaption>Try it: the logits (the scores before softmax) are those of x₂, so the bars show (0.48, 0.47, 0.05) and entropy 1.24 bits. Raise class 3 toward the others: the entropy climbs toward its maximum of 1.58 bits, while the gap between the top two barely changes. Then lower the temperature, the number that divides the logits. The model becomes more confident and every uncertainty score drops, although its ranking of the classes is the same. So the scores depend on how well the confidence of the model is calibrated.</figcaption>
</figure>

### What uncertainty scores cannot tell apart
These scores are computed from the model's probabilities, so they are only as good as those probabilities. Three problems are common.

- **Calibration.** A model is calibrated when its confidence can be taken literally: of the answers it gives with 80% confidence, about 80% are right ([[Calibration and Uncertainty]]). Deep networks are often overconfident. This does no harm if all examples are overconfident in the same way, because active learning only needs the right *order*. But a network can also be very confident, and wrong, on an input unlike anything it was trained on. Such an example gets a low uncertainty score and is not chosen, although its label would be useful.
- **Noise versus ignorance.** The probabilities of an example can be nearly equal because it is genuinely ambiguous (a blurry photo, a ticket that fits two categories, a label annotators disagree on) or because the model has seen nothing like it. A label for the first kind teaches little, and the pool may hold so many of them that they use up the budget. The probabilities of a single model look the same in both cases. The next section compares several models to tell them apart.
- **Outliers.** The model is often uncertain about junk inputs, such as corrupted files or off-topic text. They look like nothing the model will meet in use, so their labels are wasted.

## Disagreement between models

### Query by committee
Train a committee of $$M$$ models on $$\mathcal{L}$$ and ask for the labels of the examples on which they disagree. There are three usual ways to get different models from the same data:

- train several times with different random seeds;
- train each model on a bootstrap sample, which is drawn from $$\mathcal{L}$$ with replacement, so some examples appear twice and others not at all;
- train one network with dropout and keep dropout on when predicting, so each run switches off other units and acts as a slightly different model (**MC-dropout**).

Each member votes for its most likely class. With $$V(c)$$ the number of votes for class $$c$$, the share of votes is $$V(c)/M$$, and the **vote entropy** (VE) is the entropy of these shares:

$$
a_{\text{VE}}(x) = -\sum_{c} \frac{V(c)}{M} \log \frac{V(c)}{M} .
$$

With $$M = 5$$ and three classes, votes (5, 0, 0) give 0 bits, (3, 2, 0) give 0.971 bits and (2, 2, 1) give 1.522 bits. For (3, 2, 0) the shares are 0.6 and 0.4, and −0.6 log₂ 0.6 − 0.4 log₂ 0.4 = 0.442 + 0.529 = 0.971. All members fit the labelled data, so where they disagree, these data do not yet decide the answer, and a new label can.

### BALD
A model can give 50% for two different reasons: the example is ambiguous, or the model has not learned enough. Only in the second case does a label help. Several models together can tell the two apart.

**Three binary examples, three models each.** The numbers are the probability that each model gives to the positive class:

| example | the three models | average | entropy of the average (bits) | average of the three entropies (bits) | difference |
|---|---|---|---|---|---|
| $$A$$ | 0.5, 0.5, 0.5 | 0.5 | 1.000 | 1.000 | 0 |
| $$B$$ | 0.95, 0.05, 0.5 | 0.5 | 1.000 | 0.524 | 0.476 |
| $$C$$ | 0.9, 0.9, 0.9 | 0.9 | 0.469 | 0.469 | 0 |

Take the row of $$B$$. The average of 0.95, 0.05 and 0.5 is 0.5, and a probability of 0.5 has an entropy of 1 bit. On their own, the three models have entropies of 0.286, 0.286 and 1 bit, with average 0.524. The difference is 1 − 0.524 = 0.476.

- $$A$$: every model says "coin flip". The example itself is ambiguous, and more labels will not change that. This kind of uncertainty is called **aleatoric**.
- $$B$$: two of the models are confident, but in opposite directions. At least one of them is wrong, and a label would show which. Uncertainty that more data can remove is called **epistemic**.
- $$C$$: the models agree and are fairly confident.

If we only took the entropy of the average, $$A$$ and $$B$$ would get the same score, 1 bit. The last column separates them. That column is the score of Bayesian active learning by disagreement (BALD; Houlsby et al., 2011): the total uncertainty minus the average uncertainty that each model has on its own. Take $$M$$ models with parameters $$\theta_1, \dots, \theta_M$$. They can be trained separately, or come from $$M$$ runs of MC-dropout, as in Gal, Islam and Ghahramani (2017). Writing $$H$$ for entropy, the score is

$$
\hat a_{\text{BALD}}(x) = H\Big[\frac{1}{M} \sum_{m=1}^{M} p(y \mid x, \theta_m)\Big] - \frac{1}{M} \sum_{m=1}^{M} H\big[p(y \mid x, \theta_m)\big] .
$$

**Where the score comes from.** This part uses [[Mutual Information]], which measures how much knowing one quantity lowers our uncertainty about another. We do not know the best parameters $$\theta$$ for sure. The labelled data make some values more likely than others, and $$p(\theta \mid \mathcal{L})$$ is the distribution that says how likely each one is. A useful label is one that tells us a lot about $$\theta$$. The expected drop in uncertainty about $$\theta$$ when we observe the label $$y$$ of $$x$$ is the mutual information between $$y$$ and $$\theta$$:

$$
a_{\text{BALD}}(x) = I(y; \theta \mid x, \mathcal{L}) = H[\theta \mid \mathcal{L}] - \mathbb{E}_{y \sim p(y \mid x, \mathcal{L})}\, H[\theta \mid x, y, \mathcal{L}] .
$$

The first entropy is the uncertainty about $$\theta$$ now. The second is the uncertainty left after seeing $$y$$, averaged over the labels that are possible for $$x$$. Entropies over millions of parameters cannot be computed in practice. But mutual information is symmetric: what $$y$$ tells us about $$\theta$$ equals what $$\theta$$ tells us about $$y$$. So the same quantity can be computed from the labels, which have only $$C$$ values:

$$
\begin{aligned}
I(y; \theta \mid x, \mathcal{L}) &= H[y \mid x, \mathcal{L}] - H[y \mid x, \theta, \mathcal{L}] \\
&= H\big[\bar p(y \mid x)\big] - \mathbb{E}_{\theta \sim p(\theta \mid \mathcal{L})}\, H\big[p(y \mid x, \theta)\big] .
\end{aligned}
$$

Here $$\bar p(y \mid x) = \mathbb{E}_{\theta}\, p(y \mid x, \theta)$$ is the averaged prediction, the average over all likely $$\theta$$. The second line leaves $$\mathcal{L}$$ out of the last term, because once we know $$\theta$$, the labelled data tell us nothing more about the label of $$x$$. Replacing the expectations by averages over $$M$$ models gives the score above. [[Calibration and Uncertainty]] uses the same split of total uncertainty into an aleatoric and an epistemic part.

Figure 2 compares five ways of choosing on a real problem, MNIST (photos of handwritten digits), with a small convolutional network and MC-dropout. The network starts with 20 labelled images and gets 10 more per round. Two of the names in the figure are new. **Variation ratios** (Var Ratios) is the share of MC-dropout runs that do not vote for the most common class. **Mean STD** is the standard deviation of the predicted probabilities over the runs, averaged over the classes.

<figure class="nb-fig">
<img src="/assets/img/notebook/active-learning-bald-mnist.svg" alt="Test accuracy in percent, 80 to 100, against the number of acquired images, 0 to 1000, for five acquisition functions. BALD, Var Ratios and Max Entropy rise fastest, reaching about 94% by 300 images and about 97.5% by 1000. Mean STD and Random overlap below them, reaching about 93% at 500 images and about 95% at 1000." width="520" loading="lazy">
<figcaption>Figure 2. MNIST test accuracy (vertical axis, %) against the number of images acquired from the pool (horizontal axis) for five acquisition functions, all but Random computed from MC-dropout samples. BALD, variation ratios and max entropy reach 90% accuracy with about half to two thirds of the labels that random sampling needs, and 95% with less than half; mean STD is hardly better than random. For the first 40 images or so the curves coincide: the model is still too weak to choose well (the cold start, below). The gap is widest between about 50 and 300 images.
<span class="nb-credit">Source: Gal, Islam &amp; Ghahramani (2017), <a href="https://arxiv.org/abs/1703.02910">Deep Bayesian Active Learning with Image Data</a>, Fig. 1.</span></figcaption>
</figure>

### Expected model change
Another family asks how much the model would *change* if it learned the label. In one training step the parameters move along the gradient of the loss, so a longer gradient means a bigger change. We do not know the label yet. So **expected gradient length** (EGL) computes the length of the gradient for every possible label $$c$$ and averages these lengths, using the model's own probabilities $$p(c \mid x)$$ as weights:

$$
a_{\text{EGL}}(x) = \sum_{c=1}^{C} p(c \mid x)\, \big\lVert \nabla_\theta \ell(x, c; \theta) \big\rVert .
$$

Here $$\ell(x, c; \theta)$$ is the loss of the model with parameters $$\theta$$ if the label of $$x$$ were $$c$$, and $$\nabla_\theta$$ is its gradient. The score needs $$C$$ gradients for every example in the pool, which takes long for a deep network. BADGE, explained below, also uses gradients, but only those of the last layer.

## Diversity and representativeness

### Top-b queries are redundant
Scores are computed one example at a time, but labels are bought in batches of hundreds. Taking the top $$b$$ scores often returns near-duplicates: fifty slightly different photos of the same confusing object, all uncertain for the same reason. After learning the label of one of them, the model would probably get the other 49 right as well. So the examples of a batch should be uncertain *and* different from each other. (BatchBALD, Kirsch et al. 2019, extends BALD in this way. It asks how much all labels of a batch *together* tell us about the parameters, so a near-copy adds almost nothing to the score.)

It also matters how many other examples are similar to the chosen one. If many pool examples lie close to it, its label helps with all of them. The label of an isolated outlier helps with that one example only.

### Core-set selection
Sener and Savarese (2018) cast batch selection as covering the pool: choose the batch so that every pool point has a labelled point close to it. Distances between raw images say little, so "close" is measured between embeddings $$z(x)$$. These are the features that the current model computes in its second-to-last layer, just before the class scores.

**On a line.** The pool is $$\{1, 2, 10, 11, 20\}$$, the point $$\mathcal{L} = \{0\}$$ is already labelled, and we may label $$b = 3$$ more. Each time, pick the point that is farthest from everything labelled or chosen so far:

1. So far only 0 is labelled. The distances of the five points to it are 1, 2, 10, 11, 20. Pick 20.
2. Now measure to the nearest of 0 and 20. For the points 1, 2, 10, 11 this gives 1, 2, 10, 9: the point 11 is now closer to 20 than to 0. Pick 10.
3. For the points 1, 2, 11 they are now 1, 2, 1. Pick 2.

The batch $$\{20, 10, 2\}$$ covers the line: no point is now more than 1 away from a chosen one. If the model were most uncertain at 10 and 11, uncertainty sampling would have spent two of the three labels on these neighbours.

**In general** we look for

$$
\min_{\mathcal{B} : \lvert \mathcal{B} \rvert = b} \; \max_{x \in \mathcal{U} \cup \mathcal{L}} \; \min_{x' \in \mathcal{L} \cup \mathcal{B}} \lVert z(x) - z(x') \rVert .
$$

Read it from right to left: take the distance from each point to its nearest labelled point, find the point where this is largest, and choose the batch that makes this largest distance as small as possible. This is the $$k$$-center problem. Finding the exact best batch is NP-hard: no fast method is known, so for a large pool it would take far too long. The picking rule from the example is fast, and it has a guarantee. The largest distance it leaves is never more than twice the best possible one.

<figure class="nb-fig">
<img src="/assets/img/notebook/active-learning-core-set-cover.png" alt="Diagram: about twenty red dots scattered in the plane and four blue dots, each blue dot at the centre of a large black circle of the same radius delta s, drawn as an arrow. The four overlapping circles together contain every red dot." width="420" loading="lazy">
<figcaption>Figure 3. What core-set selection aims for. Blue points are labelled, red points are the rest of the pool. Every red point lies within distance δ<sub>s</sub> of some blue point. Sener and Savarese show that the average loss on the whole pool is then close to the average loss on the labelled points. The difference is at most a constant times δ<sub>s</sub>, plus a term that gets smaller as the pool grows. So a batch that makes δ<sub>s</sub> small is a good batch, and finding it is the k-center problem above.
<span class="nb-credit">Source: Sener &amp; Savarese (2018), <a href="https://arxiv.org/abs/1708.00489">Active Learning for Convolutional Neural Networks: A Core-Set Approach</a>, Fig. 1.</span></figcaption>
</figure>

Core-set does not look at uncertainty at all, so it also spends labels on examples the model already gets right. It depends on the embedding: similar examples must really lie close together. In very high dimensions this is harder, because the distances between points become nearly equal. And for a large pool, computing all these distances takes long.

### BADGE
Core-set ignores uncertainty, and uncertainty scores ignore diversity. BADGE (Ash et al., 2020) combines both by giving each example one vector: long when the model is uncertain, and pointing in different directions for different kinds of examples. The gradient of the last layer is such a vector.

1. **Guess the label.** We do not know the true label yet, so use the model's own prediction $$\hat y = \arg\max_c p(c \mid x)$$.
2. **Compute the gradient it would give.** The last layer is a matrix $$W$$ that turns the features $$z$$ into class scores. With cross-entropy loss, its gradient for a label $$c$$ is

   $$
   \nabla_W \ell(x, c) = \big(p(\cdot \mid x) - e_c\big)\, z^\top ,
   $$

   where $$p(\cdot \mid x)$$ is the vector of all predicted probabilities and $$e_c$$ is the one-hot vector for $$c$$, with a 1 at position $$c$$ and 0 elsewhere. The bracket is predicted minus true probabilities, the gradient known from [[Softmax]]. Use $$c = \hat y$$ and write the entries of this matrix one after another as one long vector.
3. **Look at its length.** It is $$\lVert p - e_{\hat y} \rVert \, \lVert z \rVert$$. For the confident $$x_1$$ above, $$p = (0.90, 0.05, 0.05)$$ and $$e_{\hat y} = (1, 0, 0)$$, so $$p - e_{\hat y} = (-0.10, 0.05, 0.05)$$, with length $$0.12$$. For the uncertain $$x_3$$, $$p = (0.40, 0.30, 0.30)$$, and the difference is $$(-0.6, 0.3, 0.3)$$, with length $$0.73$$.
4. **Pick vectors that are far apart.** BADGE uses k-means++ seeding ([[k-Means Clustering]]): each new point is drawn with probability proportional to its squared distance from the nearest point already chosen.

A long vector tends to be far from the others, and so does a vector with an unusual direction. So this one rule favours uncertain examples and different examples, and there is no extra hyperparameter that sets how much each counts.

### The cold start
In the first rounds there is no useful model to score with. This is called the **cold start**. A classifier trained on 20 random labels is often wrong about where it is uncertain, and uncertainty sampling can then keep asking about one small part of the data. There are two common ways to start. One is a random seed set. The other uses features from a [[Transfer Learning|pretrained]] or [[Self-Supervised Learning|self-supervised]] model: cluster the pool with these features and label the example nearest each cluster centre. With very small budgets, such typical examples help more than uncertain ones (Hacohen et al., 2022). Uncertainty becomes useful later, when the model is already fairly accurate.

## Evaluating active learning honestly

### Random sampling is a strong baseline
To know whether active learning helps, compare it with labelling the same number of random examples. This is hard to beat. Random examples look like the real data, they are different from each other, and choosing them needs no computation.

Many reported gains of active learning shrink or vanish when the random baseline is trained with the same care: with data augmentation, a good pretrained backbone, a semi-supervised loss on the pool, and hyperparameters tuned again (Munjal et al., 2022; Lüth et al., 2023). The gains are also larger with small batches and many rounds, while real projects often use large batches. Active learning can still work, but each claim needs the comparison below.

### The protocol
- **Label budget curves.** Plot test accuracy (or the metric that matters) against the number of labels, for each strategy, from the seed set to the full budget. A single point at one budget hides whether a method helps early and hurts late. To sum up a curve in one number, report how many labels it needs to reach a chosen accuracy, or the area under the curve, which is large when the accuracy rises early.
- **Same everything else.** Use the same model, training recipe, hyperparameter search, seed set and per-round budget for every strategy, including random. Some people start the training again from the same initial weights in every round, others continue from the last round. Either is possible, but all strategies must do the same.
- **Repeated seeds.** The seed set and the training randomness both vary the result, and the strategies often differ by only one or two percentage points. Run each strategy several times and report the mean and its standard error. If possible, give all strategies the same seed sets and compare them on each seed set separately, because this removes the differences that come from the seed set ([[Experiments and Statistics]]).
- **An honest test set.** Evaluate on a fixed, randomly sampled, labelled test set that never enters the loop, and do not tune hyperparameters on extra labels that a real project with this budget would not have.

### Sampling bias
After a few rounds, the labelled set $$\mathcal{L}$$ no longer looks like the real data, because the model has chosen it. It has many examples near the decision boundary and few easy ones, and the classes appear in the wrong proportions. This has four consequences:

- Do not measure accuracy, calibration or how common each class is on $$\mathcal{L}$$. The accuracy, for example, would usually come out too low, because $$\mathcal{L}$$ holds so many hard examples. Use a separate random validation set for model selection and [[Calibration and Uncertainty|calibration]].
- Some errors may never be found. If the early model is wrong but confident about one kind of input, uncertainty sampling never asks about it. To guard against this, choose a part of each batch at random.
- If examples are chosen with known probabilities, the training loss can be corrected. Say a hard example is chosen with probability 0.5 and an easy one with probability 0.01. Then each chosen easy example stands for about 100 easy ones in the pool, and each hard one for 2, so we multiply their losses by 100 and 2. In general, an example chosen with probability $$q(x)$$ gets the weight $$1/q(x)$$, and on average the training loss is then the same as on the whole pool. This is the importance weighting of [[Distribution Shift]], and importance-weighted active learning (Beygelzimer, Dasgupta and Langford, 2009) builds on it.
- The labelled set fits the model that chose it. If you later train a different architecture on it, it may be no better than a random set, or worse (Lowell et al., 2019).

## Combining with semi- and self-supervised learning
Active learning ignores most of the pool: only the queried examples are ever used for training. The other methods in this chapter use the rest.

- **Self-supervised pretraining** on the whole pool gives a backbone before any label exists. Its embeddings can be used for the clustering at the cold start and for core-set selection, and a model built on it is more accurate with few labels ([[Self-Supervised Learning]]).
- **Semi-supervised learning** trains on the unlabelled pool with pseudo-labels (the model's own confident predictions) or consistency losses (two versions of one input must get the same prediction; [[Semi-Supervised Learning]]). The two methods go well together: the model labels the examples it is confident about itself, and humans label the ones it is unsure about.
- **Transfer learning** makes the retraining in each round cheap, if only the last layer on top of a frozen pretrained backbone is trained ([[Transfer Learning]]).
- **Weak supervision** produces labels for many examples at once, for instance with simple hand-written rules, but some of these labels are wrong. Active learning can decide where a human label is worth the cost ([[Weak Supervision]]).

## Active learning in practice
In a real project, the way people label also matters.

- **Batch size and rounds** are set by the annotation workflow: annotators work through queues of hundreds or thousands, and retraining takes hours. So most projects use few rounds with large, diverse batches.
- **Cost varies per example.** A long document costs more to label than a short one, and uncertain examples are often slower and less consistent to label. One can divide the score by the expected cost. An example with score 0.6 that takes 3 minutes then counts 0.2 per minute, and one with score 0.4 that takes 1 minute counts 0.4, so the second is the better choice.
- **Label quality.** The examples a model is unsure about are often the ones people disagree on too. Plan to have hard cases labelled by several people, and check how often they agree ([[Data Quality]]).
- **Model-in-the-loop labelling.** Showing annotators the model's prediction to correct is faster than labelling from scratch. But people then tend to accept the model's answer, even when it is wrong.
- **Stopping.** Stop when the budget is spent, or when the accuracy on a randomly drawn validation set no longer rises from round to round.

The same ideas appear in the data pipelines of large language models. Three examples:

- **Human preferences.** In [[RLHF and DPO|RLHF]], people read two answers to the same prompt and say which one is better, and a reward model learns to predict their choices. These judgements are expensive. One can train several reward models and ask people only about the pairs on which the models disagree, which is query by committee.
- **Choosing training texts.** From a large collection of texts, one can pick those for fine-tuning on which the model is most uncertain or has the highest loss. The scores are the same, although nobody is asked for a label.
- **A language model as annotator.** A strong language model labels all examples, and people check only those where it is unsure, or where several runs give different answers. This is uncertainty sampling, with the language model as the model.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A 3-class model predicts $$(0.50, 0.25, 0.25)$$ for one pool example and $$(0.50, 0.45, 0.05)$$ for another. Which does each of least confidence, margin and entropy prefer?</summary>

Least confidence gives both $$1 - 0.50 = 0.50$$: a tie. Margin prefers the second, whose top-two gap is 0.05 against 0.25. Entropy prefers the first: $$0.5 \cdot 1 + 2 \cdot 0.25 \cdot 2 = 1.5$$ bits, against about 1.23 bits for the second (see [Four predictions by hand](#four-predictions-by-hand)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Every member of an ensemble predicts 0.5 on a binary example. Why does BALD give it a score of zero, although its predictive entropy is the maximum?</summary>

BALD measures only the part of the uncertainty that comes from disagreement between the models: the total entropy (1 bit) minus the average entropy of the members (also 1 bit). Here all models agree the example is a coin flip, so it is noise that no number of labels removes. Had the members predicted $$(1.0, 0.0, 0.5)$$, the average would still be 0.5 and the total 1 bit. But the entropies of the members would be 0, 0 and 1 bit, with average 1/3, so BALD would be $$1 - 1/3 = 0.667$$ bits. Here a label helps, because it shows that one of the two certain members is wrong.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You send the 500 highest-entropy pool examples to annotators and find that many are near-copies of the same confusing image. What should you change?</summary>

Choose examples that are uncertain and also different from each other. You can use BADGE, or cluster the examples with high scores and take a few from each cluster, or pick among them the ones that are farthest apart in an embedding space, as in core-set selection. After one label from a group of near-copies, the model usually gets the others right too (see [Top-b queries are redundant](#top-b-queries-are-redundant)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After active learning has spent the budget, a colleague estimates the final accuracy by cross-validation on the labelled set. What is wrong with that?</summary>

The labelled set is not a random sample of the real data, because the model chose it. It has too many hard cases near the boundary, and the classes appear in the wrong proportions. So accuracy measured on it does not estimate accuracy on real data. Use a fixed, randomly drawn test set that never entered the loop (see [Sampling bias](#sampling-bias)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A new project has a large unlabelled pool and no labels at all. How should you choose the first batch to label?</summary>

Not by uncertainty: a model trained on a handful of labels gives unreliable scores. Take a random seed set, or embed the pool with a pretrained or self-supervised model, cluster it, and label the example nearest each cluster centre, so that the first labels are typical and cover the data (see [The cold start](#the-cold-start)).

</details>

## Learn more
- Burr Settles, "Active Learning Literature Survey": the classic survey of settings and query strategies (uncertainty, query by committee, expected model change, density weighting).
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2022-02-20-active-learning/): the post "Learning with not Enough Data Part 2: Active Learning" covers deep active learning methods including BALD, core-set and BADGE.
- [Houlsby et al., Bayesian Active Learning for Classification and Preference Learning](https://arxiv.org/abs/1112.5745): the BALD objective and its derivation in output space.
- [Gal, Islam and Ghahramani, Deep Bayesian Active Learning with Image Data](https://arxiv.org/abs/1703.02910): BALD and other scores with MC dropout for deep networks.
- [Sener and Savarese, Active Learning for Convolutional Neural Networks: A Core-Set Approach](https://arxiv.org/abs/1708.00489): k-center greedy selection and its analysis.
- Ash et al., "Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds" (BADGE), and Kirsch, van Amersfoort and Gal, "BatchBALD".
