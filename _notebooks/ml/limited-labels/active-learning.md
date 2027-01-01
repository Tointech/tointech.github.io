---
title: Active Learning
updated: 2027-01-01
order: 4
tags: [limited-labels, data]
aliases: [Uncertainty Sampling, Query Strategies, Pool-Based Active Learning]
---
> **Why it matters.** Unlabelled data is cheap and labels are not: an expert annotator might label a few hundred examples a day. Active learning lets the model choose which examples to label next, spending the budget where the model is uncertain or the data is unexplored instead of on examples it already handles. Done well it reaches a target accuracy with fewer labels; done carelessly it is no better than random sampling and leaves a biased dataset behind.

**Builds on:** [[Entropy]] · [[Mutual Information]] · [[Calibration and Uncertainty]] · [[k-Means Clustering]] · [[Transfer Learning]] · [[Experiments and Statistics]] · [[Semi-Supervised Learning]]<br>**Leads to:** [[Weak Supervision]] · [[Data Quality]] · [[Distribution Shift]]
{: .nb-path}

## Choosing which examples to label
You have a million unlabelled support tickets, photos or audio clips, and money to label 2,000 of them. Drawing 2,000 at random is the default. But most random draws are easy, common cases that the model learns from the first few hundred; the rare classes and the confusing borderline cases, where extra labels help most, are a small fraction of the draws. **Active learning** replaces the random draw with a *query strategy*: the current model looks at the unlabelled data and asks for the labels it expects to learn the most from.

There are three classic settings. In **pool-based** active learning, the one used almost everywhere in practice and in this note, a large pool of unlabelled examples is available and the learner picks from it. In **stream-based** selection, examples arrive one at a time and the learner decides on the spot whether to ask for a label (useful when data cannot be stored). In **membership query synthesis**, the learner invents inputs and asks for their labels; it is rarely used with images or text, because synthesized inputs are often meaningless to a human annotator.

## The pool-based loop
Notation: a labelled set $$\mathcal{L}$$ (initially a small *seed* set), an unlabelled pool $$\mathcal{U}$$, a batch size $$b$$, and a total label budget. Each round:

1. Train the model on $$\mathcal{L}$$.
2. Compute a score $$a(x)$$ (the *acquisition function*) for every $$x \in \mathcal{U}$$.
3. Select a batch $$\mathcal{B}$$ of $$b$$ examples with high scores (or a high-scoring, diverse set).
4. Ask annotators for their labels, then move them: $$\mathcal{L} \leftarrow \mathcal{L} \cup \mathcal{B}$$, $$\mathcal{U} \leftarrow \mathcal{U} \setminus \mathcal{B}$$.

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
<figcaption>Figure 1. Pool-based active learning. Each round retrains on everything labelled so far, scores the whole unlabelled pool, and sends the chosen batch to annotators. The test set stays random so the final numbers are unbiased.</figcaption>
</figure>

Everything interesting is in step 3: the score, and how a batch is assembled from it. The cost is also there: scoring a pool of a million examples means a million forward passes per round, and retraining each round is the other main cost. Both push practitioners toward large batches and few rounds.

## Uncertainty sampling
The simplest idea: ask about the examples the current model is least sure of. For a classifier with predicted distribution $$p(y \mid x)$$ over $$C$$ classes, sort the probabilities as $$p_{(1)} \ge p_{(2)} \ge \dots$$. Three standard scores, each larger for more uncertain examples:

$$
a_{\text{LC}}(x) = 1 - p_{(1)}, \qquad a_{\text{margin}}(x) = -\big(p_{(1)} - p_{(2)}\big), \qquad a_{\text{ent}}(x) = -\sum_{c=1}^{C} p(c \mid x) \log p(c \mid x) .
$$

- **Least confidence** looks only at the top class.
- **Margin** looks at the top two: a small gap between the two best classes means the example lies near a decision boundary between them.
- **Entropy** ([[Entropy]]) looks at the whole distribution: it is largest when probability is spread over many classes. Its maximum is $$\log C$$, reached at the uniform distribution.

For two classes all three rank examples identically (each is a monotone function of $$\lvert p - 0.5 \rvert$$). With more classes they disagree.

### Four predictions by hand
A 3-class model predicts on four pool examples. Entropies are in bits (maximum $$\log_2 3 \approx 1.585$$):

| example | $$p(y \mid x)$$ | least confidence | margin $$p_{(1)} - p_{(2)}$$ | entropy (bits) |
|---|---|---|---|---|
| $$x_1$$ | (0.90, 0.05, 0.05) | 0.10 | 0.85 | 0.569 |
| $$x_2$$ | (0.48, 0.47, 0.05) | 0.52 | 0.01 | 1.236 |
| $$x_3$$ | (0.40, 0.30, 0.30) | 0.60 | 0.10 | 1.571 |
| $$x_4$$ | (0.60, 0.20, 0.20) | 0.40 | 0.40 | 1.371 |

Check one entropy: for $$x_3$$,

$$
-\big(0.4 \log_2 0.4 + 2 \times 0.3 \log_2 0.3\big) = 0.529 + 2 \times 0.521 = 1.571 .
$$

The rankings, most informative first:

- least confidence: $$x_3, x_2, x_4, x_1$$;
- margin: $$x_2, x_3, x_4, x_1$$;
- entropy: $$x_3, x_4, x_2, x_1$$.

All agree that $$x_1$$ is the least useful. They disagree about $$x_2$$, a near tie between two classes with the third ruled out. Margin puts it first: its label settles exactly the boundary the model is unsure about. Entropy puts it third, below $$x_4$$, because $$x_4$$ spreads some mass over all three classes. With many classes, margin often works better than entropy for this reason: entropy rewards diffuse uncertainty over classes that are not really in contention.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["class 1","class 2","class 3"],"logits":[-0.734,-0.755,-2.996],"temperature":1}'></div>
<figcaption>Try it: the logits are those of x₂, so the bars show (0.48, 0.47, 0.05) and entropy 1.24 bits. Raise class 3 toward the others and the entropy climbs toward its 1.58-bit maximum while the margin between the top two barely changes. Lower the temperature: the model becomes more confident and every uncertainty score drops, which is why uncertainty sampling depends on calibration.</figcaption>
</figure>

### What uncertainty scores cannot tell apart
Uncertainty sampling inherits every weakness of the model's probabilities.

- **Calibration.** A model is calibrated when its confidence can be taken literally: of the answers it gives with 80% confidence, about 80% are right ([[Calibration and Uncertainty]]). Deep networks are often overconfident, so their scores rank examples imperfectly. Ranking only needs the *order* to be right, which is more forgiving than calibration itself, but overconfidence on unfamiliar inputs hides exactly the examples active learning wants.
- **Noise versus ignorance.** An example can have a near-uniform prediction because it is genuinely ambiguous (a blurry photo, a ticket that fits two categories, a label annotators disagree on) or because the model has seen nothing like it. Labelling the first kind teaches little and can be repeated forever: there are always more ambiguous examples. A single softmax cannot separate the two; the next section can.
- **Outliers.** Junk inputs (corrupted files, off-topic text) are often uncertain and unrepresentative, so labelling them is wasted budget.

## Disagreement between models

### Query by committee
Train a committee of $$M$$ models on $$\mathcal{L}$$ (different seeds, bootstrap resamples of $$\mathcal{L}$$, or MC-dropout samples) and query where they disagree. With $$V(c)$$ the number of members that vote for class $$c$$, the **vote entropy** is

$$
a_{\text{VE}}(x) = -\sum_{c} \frac{V(c)}{M} \log \frac{V(c)}{M} .
$$

With $$M = 5$$ and three classes, votes (5, 0, 0) give 0 bits, (3, 2, 0) give 0.971 bits and (2, 2, 1) give 1.522 bits. Disagreement measures how much the plausible models differ, which is what more labels can resolve.

### BALD
A model can give 50% for two different reasons: the example is ambiguous, or the model has not learned enough. Only in the second case does a label help. Several models together can tell the two apart.

**Three binary examples, three models each.** The numbers are the probability that each model gives to the positive class:

| example | the three models | average | entropy of the average (bits) | average of the three entropies (bits) | difference |
|---|---|---|---|---|---|
| $$A$$ | 0.5, 0.5, 0.5 | 0.5 | 1.000 | 1.000 | 0 |
| $$B$$ | 0.95, 0.05, 0.5 | 0.5 | 1.000 | 0.524 | 0.476 |
| $$C$$ | 0.9, 0.9, 0.9 | 0.9 | 0.469 | 0.469 | 0 |

- $$A$$: every model says "coin flip". The example itself is ambiguous, and more labels will not change that. This kind of uncertainty is called **aleatoric**.
- $$B$$: two of the models are confident, but in opposite directions. At least one of them is wrong, and a label would show which. Uncertainty that more data can remove is called **epistemic**.
- $$C$$: the models agree and are fairly confident.

Entropy sampling looks only at the average, so it scores $$A$$ and $$B$$ equally. The last column separates them. That column is the score of Bayesian active learning by disagreement (BALD; Houlsby et al., 2011): the total uncertainty minus the uncertainty each model has on its own. With $$M$$ models $$\theta_1, \dots, \theta_M$$ (ensemble members or MC-dropout passes, Gal, Islam and Ghahramani 2017),

$$
\hat a_{\text{BALD}}(x) = H\Big[\frac{1}{M} \sum_{m=1}^{M} p(y \mid x, \theta_m)\Big] - \frac{1}{M} \sum_{m=1}^{M} H\big[p(y \mid x, \theta_m)\big] .
$$

**Where the score comes from.** This part uses [[Mutual Information]]. Treat the model's parameters $$\theta$$ as uncertain: after seeing the labelled data, they follow a distribution $$p(\theta \mid \mathcal{L})$$. A useful label is one that tells us a lot about $$\theta$$. The expected drop in uncertainty about $$\theta$$ when we observe the label $$y$$ of $$x$$ is the mutual information between $$y$$ and $$\theta$$:

$$
a_{\text{BALD}}(x) = I(y; \theta \mid x, \mathcal{L}) = H[\theta \mid \mathcal{L}] - \mathbb{E}_{y \sim p(y \mid x, \mathcal{L})}\, H[\theta \mid x, y, \mathcal{L}] .
$$

Entropies over millions of parameters cannot be computed. But mutual information is symmetric: what $$y$$ tells us about $$\theta$$ equals what $$\theta$$ tells us about $$y$$. So the same quantity can be computed from the labels, which have only $$C$$ values:

$$
\begin{aligned}
I(y; \theta \mid x, \mathcal{L}) &= H[y \mid x, \mathcal{L}] - H[y \mid x, \theta, \mathcal{L}] \\
&= H\big[\bar p(y \mid x)\big] - \mathbb{E}_{\theta \sim p(\theta \mid \mathcal{L})}\, H\big[p(y \mid x, \theta)\big] .
\end{aligned}
$$

Here $$\bar p(y \mid x) = \mathbb{E}_{\theta}\, p(y \mid x, \theta)$$ is the averaged prediction, and the second line uses that, given $$\theta$$, the label depends only on $$x$$. Replacing the expectations by averages over $$M$$ models gives the score above. [[Calibration and Uncertainty]] uses the same split of total uncertainty into an aleatoric and an epistemic part.

Figure 2 shows how these scores compare on a real problem: MNIST digits with a small convolutional network and MC-dropout, starting from 20 labelled images and acquiring 10 more per round.

<figure class="nb-fig">
<img src="/assets/img/notebook/active-learning-bald-mnist.svg" alt="Test accuracy in percent, 80 to 100, against the number of acquired images, 0 to 1000, for five acquisition functions. BALD, Var Ratios and Max Entropy rise fastest, reaching about 94% by 300 images and about 97.5% by 1000. Mean STD and Random overlap below them, reaching about 93% at 500 images and about 95% at 1000." width="520" loading="lazy">
<figcaption>Figure 2. MNIST test accuracy (vertical axis, %) against the number of images acquired from the pool (horizontal axis) for five acquisition functions, all but Random computed from MC-dropout samples. BALD, variation ratios and max entropy reach 90% accuracy with about half to two thirds of the labels that random sampling needs, and 95% with less than half; mean standard deviation is hardly better than random. For the first 40 images or so the curves coincide: the model is still too weak to choose well (the cold start, below). The gap is widest between about 50 and 300 images.
<span class="nb-credit">Source: Gal, Islam &amp; Ghahramani (2017), <a href="https://arxiv.org/abs/1703.02910">Deep Bayesian Active Learning with Image Data</a>, Fig. 1.</span></figcaption>
</figure>

### Expected model change
Another family asks how much the model would *change* if it learned the label. **Expected gradient length** scores an example by the norm of the training gradient it would produce, averaged over the labels the model thinks likely:

$$
a_{\text{EGL}}(x) = \sum_{c=1}^{C} p(c \mid x)\, \big\lVert \nabla_\theta \ell(x, c; \theta) \big\rVert .
$$

It favours examples that would move the parameters most. It needs $$C$$ gradient computations per pool example, which is expensive for deep networks; BADGE (below) keeps the idea but uses only the last layer.

## Diversity and representativeness

### Top-b queries are redundant
Scores are computed one example at a time, but labels are bought in batches of hundreds. Taking the top $$b$$ scores often returns near-duplicates: fifty slightly different photos of the same confusing object, all uncertain for the same reason. Labelling one would have resolved the rest. The fix is to select a batch that is jointly informative: uncertain *and* spread out over the data. (BatchBALD, Kirsch et al. 2019, does this within the Bayesian framework by scoring the mutual information between the parameters and the whole batch of labels.)

Representativeness matters too. An example in a dense region of the pool stands for many others; an isolated outlier stands for itself.

### Core-set selection
Sener and Savarese (2018) cast batch selection as covering the pool: choose the batch so that every pool point has a labelled point close to it. "Close" is measured between embeddings $$z = g(x)$$, taken from the current model's penultimate layer.

**On a line.** The pool is $$\{1, 2, 10, 11, 20\}$$, the point $$\mathcal{L} = \{0\}$$ is already labelled, and we may label $$b = 3$$ more. Each time, pick the point that is farthest from everything labelled or chosen so far:

1. The distances to the nearest chosen point are 1, 2, 10, 11, 20. Pick 20.
2. For the points 1, 2, 10, 11 they are now 1, 2, 10, 9. Pick 10.
3. For the points 1, 2, 11 they are now 1, 2, 1. Pick 2.

The batch $$\{20, 10, 2\}$$ covers the line: no point is now more than 1 away from a chosen one. An uncertainty score that happened to peak around 10 and 11 would have spent two labels on one region.

**In general** we look for

$$
\min_{\mathcal{B} : \lvert \mathcal{B} \rvert = b} \; \max_{x \in \mathcal{U} \cup \mathcal{L}} \; \min_{x' \in \mathcal{L} \cup \mathcal{B}} \lVert z(x) - z(x') \rVert .
$$

Read it from right to left: take the distance from each point to its nearest labelled point, find the point where this is largest, and choose the batch that makes this largest distance as small as possible. This is the $$k$$-center problem. Finding the exact best batch is NP-hard, which means too slow for large pools, but the picking rule from the example never leaves a largest distance more than twice the best possible one.

<figure class="nb-fig">
<img src="/assets/img/notebook/active-learning-core-set-cover.png" alt="Diagram: about twenty red dots scattered in the plane and four blue dots, each blue dot at the centre of a large black circle of the same radius delta s, drawn as an arrow. The four overlapping circles together contain every red dot." width="420" loading="lazy">
<figcaption>Figure 3. The covering picture behind core-set selection. Blue points are the labelled set, red points the rest of the pool; every red point lies within distance δ<sub>s</sub> of some blue point. Sener and Savarese show that the average loss on the whole pool then differs from the loss on the labelled points by at most O(δ<sub>s</sub>) plus a term that shrinks with pool size, so choosing the batch to make δ<sub>s</sub> small is the k-center problem above.
<span class="nb-credit">Source: Sener &amp; Savarese (2018), <a href="https://arxiv.org/abs/1708.00489">Active Learning for Convolutional Neural Networks: A Core-Set Approach</a>, Fig. 1.</span></figcaption>
</figure>

Core-set uses no uncertainty at all. It works best with good embeddings and moderate dimension, and the pairwise distances get expensive for very large pools.

### BADGE
Core-set ignores uncertainty, and uncertainty scores ignore diversity. BADGE (Ash et al., 2020) combines both by giving each example one vector: long when the model is uncertain, and pointing in different directions for different kinds of examples. The gradient of the last layer is such a vector.

1. **Guess the label.** We do not know the true label yet, so use the model's own prediction $$\hat y = \arg\max_c p(c \mid x)$$.
2. **Compute the gradient it would give.** For a linear head $$W$$ on features $$z$$ with cross-entropy loss, the gradient for a label $$c$$ is

   $$
   \nabla_W \ell(x, c) = \big(p(\cdot \mid x) - e_c\big)\, z^\top ,
   $$

   where $$e_c$$ is the one-hot vector for $$c$$ (the [[Softmax]] gradient). Use $$c = \hat y$$ and flatten the result into one long vector.
3. **Look at its length.** It is $$\lVert p - e_{\hat y} \rVert \, \lVert z \rVert$$. For the confident $$x_1$$ above, $$p - e_{\hat y} = (-0.10, 0.05, 0.05)$$, with length $$0.12$$. For the uncertain $$x_3$$ it is $$(-0.6, 0.3, 0.3)$$, with length $$0.73$$.
4. **Pick vectors that are far apart.** BADGE uses k-means++ seeding ([[k-Means Clustering]]): each new point is drawn with probability proportional to its squared distance from the nearest point already chosen.

Long vectors (uncertain) and different directions (diverse) are both favoured, without a tuning knob between them.

### The cold start
In round one there is no useful model to score with: a classifier trained on 20 random labels gives unreliable uncertainties, and uncertainty sampling can then fixate on one region. Common starts are a random seed set, or a diversity-only selection in a pretrained embedding space: cluster the pool with features from a [[Transfer Learning|pretrained]] or [[Self-Supervised Learning|self-supervised]] model and label the example nearest each cluster centre. With very small budgets, typical, representative examples help more than uncertain ones (Hacohen et al., 2022); uncertainty becomes useful only once the model is decent.

## Evaluating active learning honestly

### Random sampling is a strong baseline
Random sampling is unbiased, automatically diverse, matches the test distribution, and costs nothing to compute. Many reported active learning gains shrink or vanish when the baseline is trained as well as the method: with data augmentation, a good pretrained backbone, semi-supervised use of the pool, and retuned hyperparameters (Munjal et al., 2022; Lüth et al., 2023). Gains are also larger with small batches and many rounds than in the large-batch regime practice often forces. None of this means active learning does not work; it means a claim needs the comparison below.

### The protocol
- **Label budget curves.** Plot test accuracy (or the metric that matters) against the number of labels, for each strategy, from the seed set to the full budget. A single point at one budget hides whether a method helps early and hurts late. The area under the curve, or the labels needed to reach a target accuracy, are good summaries.
- **Same everything else.** The same model, training recipe, hyperparameter search, seed set and per-round budget for every strategy, including random. Retrain from the same starting point each round rather than continuing training, unless every strategy does so.
- **Repeated seeds.** The seed set and the training randomness both vary the result, and differences between strategies are often a point or two. Run several seeds per strategy and report mean and standard error, ideally paired by seed set ([[Experiments and Statistics]]).
- **An honest test set.** Evaluate on a fixed, randomly sampled, labelled test set that never enters the loop, and do not tune hyperparameters on labels the method would not have had in a real deployment.

### Sampling bias
After a few rounds, $$\mathcal{L}$$ is drawn from a distribution chosen by the model: heavy on boundary cases, light on easy ones, with skewed class proportions. Consequences:

- Accuracy, calibration and class priors estimated on $$\mathcal{L}$$ are biased. Use a separate random validation set for model selection and [[Calibration and Uncertainty|calibration]].
- The learned model can be biased too: a region the early model was confidently wrong about is never queried, so the error is never discovered. Mixing a fraction of random queries into each batch protects against this.
- If example $$x$$ was queried with probability $$q(x)$$, weighting its loss by $$1/q(x)$$ makes the training loss unbiased for the pool distribution (the importance-weighting identity from [[Distribution Shift]]); importance-weighted active learning (Beygelzimer, Dasgupta and Langford, 2009) builds on this.
- The labelled set is tuned to the model that chose it. A dataset collected with one architecture is not guaranteed to be a good training set for the next one (Lowell et al., 2019).

## Combining with semi- and self-supervised learning
Active learning ignores most of the pool: only the queried examples are ever used for training. The other methods in this chapter use the rest.

- **Self-supervised pretraining** gives the embedding space for the cold start, for core-set and clustering, and a strong backbone, which also makes the uncertainty estimates better ([[Self-Supervised Learning]]).
- **Semi-supervised learning** trains on the unlabelled pool with pseudo-labels or consistency losses ([[Semi-Supervised Learning]]). The two are complementary: the model labels the examples it is confident about itself, and humans label the ones it is unsure about.
- **Transfer learning** makes each round's retraining cheap if only a head or a light fine-tune is trained in the loop ([[Transfer Learning]]).
- **Weak supervision** produces noisy labels for many examples at once; active learning can decide where a human label is worth the cost ([[Weak Supervision]]).

## Active learning in practice
In real annotation projects the theory meets logistics.

- **Batch size and rounds** are set by the annotation workflow: annotators work through queues of hundreds or thousands, and retraining takes hours. Few rounds with large, diverse batches is the common regime.
- **Cost varies per example.** A long document costs more to label than a short one, and uncertain examples are often slower and less consistent to label. Dividing the score by the expected cost changes what is worth asking.
- **Label quality.** Uncertain examples are the ones annotators disagree on. Budget for multiple annotations on hard cases and check agreement ([[Data Quality]]).
- **Model-in-the-loop labelling.** Showing annotators the model's prediction to correct is faster than labelling from scratch, but anchors them toward the model's answer.
- **Stopping.** Stop when the budget is spent, or when the random validation curve flattens across rounds.

The same ideas appear in the data pipelines of large language models. Human preference data for [[RLHF and DPO|RLHF]] is expensive, and choosing which prompts and response pairs to send to annotators, for example where an ensemble of reward models disagrees, is an active learning problem. Selecting fine-tuning examples by model uncertainty or loss from a large unlabelled corpus borrows the same scores, although no label is requested. And when a strong model is used as an automatic annotator, a common pattern is to route only its low-confidence or disagreed-upon cases to humans: uncertainty sampling with the LLM as the model.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A 3-class model predicts $$(0.50, 0.25, 0.25)$$ for one pool example and $$(0.50, 0.45, 0.05)$$ for another. Which does each of least confidence, margin and entropy prefer?</summary>

Least confidence gives both $$1 - 0.50 = 0.50$$: a tie. Margin prefers the second, whose top-two gap is 0.05 against 0.25. Entropy prefers the first: $$0.5 \cdot 1 + 2 \cdot 0.25 \cdot 2 = 1.5$$ bits, against about 1.23 bits for the second (see [Four predictions by hand](#four-predictions-by-hand)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Every member of an ensemble predicts 0.5 on a binary example. Why does BALD give it a score of zero, although its predictive entropy is the maximum?</summary>

BALD measures only the part of the uncertainty that comes from disagreement between plausible models: the total entropy (1 bit) minus the average entropy of the members (also 1 bit). Here all models agree the example is a coin flip, so it is noise that no number of labels removes. Had the members predicted $$(1.0, 0.0, 0.5)$$, the total would still be 1 bit, but BALD would be $$1 - 1/3 = 0.667$$ bits, because a label would rule some models out.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You send the 500 highest-entropy pool examples to annotators and find that many are near-copies of the same confusing image. What should you change?</summary>

Select the batch jointly instead of taking the top 500 scores one by one: combine uncertainty with diversity, for example with BADGE, a core-set (k-center greedy) selection in an embedding space, or by clustering the high-scoring examples and taking a few per cluster. One label of a near-duplicate group usually resolves the rest (see [Top-b queries are redundant](#top-b-queries-are-redundant)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After active learning has spent the budget, a colleague estimates the final accuracy by cross-validation on the labelled set. What is wrong with that?</summary>

The labelled set was chosen by the model and is not i.i.d.: it is heavy on hard boundary cases and has skewed class proportions, so accuracy measured on it does not estimate accuracy on real data. Use a fixed, randomly drawn test set that never entered the loop (see [Sampling bias](#sampling-bias)).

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
