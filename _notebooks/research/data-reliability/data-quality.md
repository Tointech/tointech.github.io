---
title: Data Quality
updated: 2027-01-01
order: 1
tags: [data-reliability, data]
aliases: [Data Cleaning, Label Noise, Deduplication, Class Imbalance]
---
> **Why it matters.** A model can only be as good as the data it learns from and is judged on. Duplicates inflate test scores, wrong labels cap the accuracy you can measure, a leaked feature makes a useless model look excellent, and a rare class can be ignored by a model with 99% accuracy. Most of the time spent on a real project, in computer vision as much as in language modelling, goes into finding and fixing these problems, and the fixes usually beat a better architecture.

**Builds on:** [[Train, Validation and Test Sets]] · [[Evaluation Metrics]] · [[Loss Functions]] · [[Bayes' Theorem]] · [[Experiments and Statistics]]<br>**Leads to:** [[Distribution Shift]] · [[Calibration and Uncertainty]] · [[Interpretability]]
{: .nb-path}

## What can be wrong with a dataset

A dataset is a sample of examples $$(x_i, y_i)$$ that is supposed to stand in for the inputs the model will see later. Four things break that promise, and this note takes them in turn:

1. **Repeated examples.** The same item appears several times, possibly on both sides of a split.
2. **Wrong labels.** $$y_i$$ is not the true label of $$x_i$$.
3. **Leakage and shortcuts.** Something in $$x_i$$ reveals the label for a reason that will not hold at deployment.
4. **Skewed classes.** One class is so rare that the loss and the metric barely see it.

A fifth problem, the training data coming from a different distribution than deployment, is large enough to have its own note: [[Distribution Shift]].

Before any of the fixes below, look at the data. Open fifty random examples per class, fifty with the highest training loss, and fifty where two models disagree. Count what you see. This takes an hour and finds problems no statistic will flag: thumbnails instead of full-resolution images, images that are all background, captions in the wrong language, labels shifted by one row. [[Debugging Training]] starts from the same habit.

## Duplicates and near-duplicates

Duplicates do two kinds of harm. Inside the training set they waste compute and overweight whatever is repeated: a language model trained on a corpus where one boilerplate page appears ten thousand times will memorize it. Across the split they inflate the test score, because the model is tested on what it has already seen ([[Train, Validation and Test Sets]] calls this leakage). Deduplicating web text has been reported to reduce verbatim memorization and to save training steps without hurting quality (Lee et al., 2021). Figure 1 shows the memorization effect.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-quality-duplicates-memorization.png" alt="Horizontal bar chart. Rows are prompt sources: train dup, train unique, valid in train, valid unique. For each, three bars give the fraction of language-model continuations that match the true continuation, for models trained on the original data, on NearDup-deduplicated data and on ExactSubstr-deduplicated data. For train dup the original model reaches about 0.40 against about 0.08 for both deduplicated models; for valid in train about 0.25 against about 0.06. For the unique prompts all bars are near 0.01." width="520" loading="lazy">
<figcaption>Figure 1. How often a language model reproduces its training text. Each prompt is the first 32 tokens of a document; a continuation counts as a match if its edit similarity to the document's real continuation is above 0.8. For documents that have near-duplicates in the training set (train dup, and validation documents with a copy in train), the model trained on the original C4 corpus reproduces about 40% and 25% of them; models trained on deduplicated versions reproduce about 8% and 6%. Unique documents are almost never reproduced.
<span class="nb-credit">Source: Lee et al. (2021), <a href="https://arxiv.org/abs/2107.06499">Deduplicating Training Data Makes Language Models Better</a>, Fig. 3.</span></figcaption>
</figure>

### Exact duplicates

For exact duplicates, normalize each item (lower-case, collapse whitespace, strip markup; for images, decode and resize), compute a cryptographic hash such as SHA-256 of the bytes, and keep one item per hash. With a hash table this is linear in the dataset size. The normalization step decides what "the same" means: two copies of a PNG with different metadata have different file hashes but identical pixels.

### Near-duplicates

Most duplicates are not exact: the same news story with a different footer, the same document scanned twice, a crop of a photo. Finding them in text takes three steps.

**Measure the overlap.** Represent a document as its set $$A$$ of **shingles** (all word $$n$$-grams, say $$n = 5$$) and measure overlap by the **Jaccard similarity**, the shared shingles as a fraction of all the shingles that occur in either document:

$$
J(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert}.
$$

For example, two documents with 100 shingles each that share 80 of them contain 120 different shingles together, so $$J = 80/120 = 0.67$$.

The problem is the number of pairs: $$10^9$$ documents give $$5 \times 10^{17}$$ of them. Comparing full sets that often is hopeless, so each document needs a short summary that is quick to compare.

**Keep one shingle per document.** Put all possible shingles in a random order, and for each document keep only the one that comes first. In practice a random hash function $$h$$ gives the order, and the document keeps its smallest hash value, $$m(A) = \min_{a \in A} h(a)$$. This is a **MinHash**.

How often do two documents keep the same shingle? Look at the 120 shingles of the example. Each of them is equally likely to come first. If the first one is among the 80 shared shingles, both documents keep it, and they agree. If it is among the other 40, only one document has it, and they disagree. So they agree with probability $$80/120$$, which is exactly $$J$$:

$$
P\big(m(A) = m(B)\big) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert} = J(A, B).
$$

**Repeat it.** One MinHash only says yes or no. With $$k$$ independent hash functions, each document gets $$k$$ values, called its **signature**. The fraction of the $$k$$ values that agree is an unbiased estimate of $$J$$ with standard deviation $$\sqrt{J(1 - J)/k}$$, so $$k = 100$$ gives an error of about $$\pm 0.05$$.

### Finding candidate pairs with banding

Signatures make each comparison cheap, but there are still too many pairs. **Locality-sensitive hashing** avoids comparing most of them. It compares two documents only if some part of their signatures is identical, and a hash table finds identical parts without going through the pairs.

Take signatures of 100 values and cut them into 20 **bands** of 5 values each. Hash each band into a bucket. Two documents become a **candidate pair** if they land in the same bucket for at least one band. How likely is that for a pair with similarity 0.8?

1. One value agrees with probability 0.8.
2. All 5 values of a band agree with probability $$0.8^5 = 0.328$$.
3. So a band fails to match with probability $$1 - 0.328 = 0.672$$.
4. All 20 bands fail with probability $$0.672^{20} = 0.0004$$.
5. So the pair is caught with probability $$0.9996$$.

For a pair with similarity 0.3, the same steps give only $$0.047$$. Similar pairs are almost always compared, and dissimilar pairs rarely.

**In general**, with $$b$$ bands of $$r$$ values each ($$k = br$$), a pair with Jaccard similarity $$s$$ becomes a candidate with probability

$$
P(\text{candidate}) = 1 - (1 - s^r)^b.
$$

Drawn against $$s$$, this is an S-curve (Figure 2). Its steepest part lies near $$s \approx (1/b)^{1/r}$$, here $$0.55$$, so $$b$$ and $$r$$ set the threshold. Candidates are then checked exactly and clustered, and one member of each cluster is kept.

<figure class="nb-fig">
<svg viewBox="0 0 480 280" width="480" role="img" aria-label="Probability that two documents become a candidate pair versus their Jaccard similarity, for one MinHash and for 20 bands of 5 rows">
<line class="grid" x1="60.0" y1="187.5" x2="450.0" y2="187.5"/>
<line class="grid" x1="60.0" y1="135.0" x2="450.0" y2="135.0"/>
<line class="grid" x1="60.0" y1="82.5" x2="450.0" y2="82.5"/>
<line class="grid" x1="60.0" y1="30.0" x2="450.0" y2="30.0"/>
<line class="ax" x1="60" y1="240" x2="450" y2="240"/>
<line class="ax" x1="60" y1="240" x2="60" y2="30"/>
<text class="ts tc" x="60.0" y="256">0</text>
<text class="ts" x="54" y="244.0" text-anchor="end">0</text>
<text class="ts tc" x="157.5" y="256">0.25</text>
<text class="ts" x="54" y="191.5" text-anchor="end">0.25</text>
<text class="ts tc" x="255.0" y="256">0.5</text>
<text class="ts" x="54" y="139.0" text-anchor="end">0.5</text>
<text class="ts tc" x="352.5" y="256">0.75</text>
<text class="ts" x="54" y="86.5" text-anchor="end">0.75</text>
<text class="ts tc" x="450.0" y="256">1</text>
<text class="ts" x="54" y="34.0" text-anchor="end">1</text>
<text class="t tc" x="255.0" y="274">Jaccard similarity s</text>
<text class="t" x="12" y="20">P(candidate pair)</text>
<path class="cm thick dash" d="M60.0,240.0 L63.9,237.9 L67.8,235.8 L71.7,233.7 L75.6,231.6 L79.5,229.5 L83.4,227.4 L87.3,225.3 L91.2,223.2 L95.1,221.1 L99.0,219.0 L102.9,216.9 L106.8,214.8 L110.7,212.7 L114.6,210.6 L118.5,208.5 L122.4,206.4 L126.3,204.3 L130.2,202.2 L134.1,200.1 L138.0,198.0 L141.9,195.9 L145.8,193.8 L149.7,191.7 L153.6,189.6 L157.5,187.5 L161.4,185.4 L165.3,183.3 L169.2,181.2 L173.1,179.1 L177.0,177.0 L180.9,174.9 L184.8,172.8 L188.7,170.7 L192.6,168.6 L196.5,166.5 L200.4,164.4 L204.3,162.3 L208.2,160.2 L212.1,158.1 L216.0,156.0 L219.9,153.9 L223.8,151.8 L227.7,149.7 L231.6,147.6 L235.5,145.5 L239.4,143.4 L243.3,141.3 L247.2,139.2 L251.1,137.1 L255.0,135.0 L258.9,132.9 L262.8,130.8 L266.7,128.7 L270.6,126.6 L274.5,124.5 L278.4,122.4 L282.3,120.3 L286.2,118.2 L290.1,116.1 L294.0,114.0 L297.9,111.9 L301.8,109.8 L305.7,107.7 L309.6,105.6 L313.5,103.5 L317.4,101.4 L321.3,99.3 L325.2,97.2 L329.1,95.1 L333.0,93.0 L336.9,90.9 L340.8,88.8 L344.7,86.7 L348.6,84.6 L352.5,82.5 L356.4,80.4 L360.3,78.3 L364.2,76.2 L368.1,74.1 L372.0,72.0 L375.9,69.9 L379.8,67.8 L383.7,65.7 L387.6,63.6 L391.5,61.5 L395.4,59.4 L399.3,57.3 L403.2,55.2 L407.1,53.1 L411.0,51.0 L414.9,48.9 L418.8,46.8 L422.7,44.7 L426.6,42.6 L430.5,40.5 L434.4,38.4 L438.3,36.3 L442.2,34.2 L446.1,32.1 L450.0,30.0"/>
<path class="c1 thick" d="M60.0,240.0 L63.9,240.0 L67.8,240.0 L71.7,240.0 L75.6,240.0 L79.5,240.0 L83.4,240.0 L87.3,240.0 L91.2,240.0 L95.1,240.0 L99.0,240.0 L102.9,239.9 L106.8,239.9 L110.7,239.8 L114.6,239.8 L118.5,239.7 L122.4,239.6 L126.3,239.4 L130.2,239.2 L134.1,239.0 L138.0,238.7 L141.9,238.3 L145.8,237.8 L149.7,237.3 L153.6,236.7 L157.5,235.9 L161.4,235.1 L165.3,234.1 L169.2,232.9 L173.1,231.6 L177.0,230.0 L180.9,228.3 L184.8,226.3 L188.7,224.2 L192.6,221.7 L196.5,219.0 L200.4,216.0 L204.3,212.7 L208.2,209.1 L212.1,205.2 L216.0,200.9 L219.9,196.3 L223.8,191.4 L227.7,186.2 L231.6,180.6 L235.5,174.7 L239.4,168.5 L243.3,162.0 L247.2,155.3 L251.1,148.4 L255.0,141.3 L258.9,134.1 L262.8,126.7 L266.7,119.4 L270.6,112.0 L274.5,104.8 L278.4,97.6 L282.3,90.7 L286.2,84.0 L290.1,77.6 L294.0,71.6 L297.9,66.0 L301.8,60.7 L305.7,56.0 L309.6,51.7 L313.5,47.8 L317.4,44.5 L321.3,41.5 L325.2,39.1 L329.1,37.0 L333.0,35.3 L336.9,33.9 L340.8,32.8 L344.7,32.0 L348.6,31.4 L352.5,30.9 L356.4,30.6 L360.3,30.4 L364.2,30.2 L368.1,30.1 L372.0,30.1 L375.9,30.0 L379.8,30.0 L383.7,30.0 L387.6,30.0 L391.5,30.0 L395.4,30.0 L399.3,30.0 L403.2,30.0 L407.1,30.0 L411.0,30.0 L414.9,30.0 L418.8,30.0 L422.7,30.0 L426.6,30.0 L430.5,30.0 L434.4,30.0 L438.3,30.0 L442.2,30.0 L446.1,30.0 L450.0,30.0"/>
<line class="c2 dash" x1="274.2" y1="240" x2="274.2" y2="30"/>
<text class="ts" x="279.2" y="44">threshold ≈ 0.55</text>
<text class="t" x="305.8" y="139.2">one MinHash: P = s</text>
<text class="t" x="83.4" y="59.4">b = 20 bands × r = 5</text>
<circle class="f1" cx="372.0" cy="30.1" r="4"/>
<circle class="f1" cx="177.0" cy="230.0" r="4"/>
<text class="ts" x="185.0" y="238.1">0.047</text>
<text class="ts" x="378.0" y="46.0">0.9996</text>
</svg>
<figcaption>Figure 2. A single MinHash agrees with probability equal to the Jaccard similarity (dashed). Banding 100 hashes into 20 bands of 5 turns that line into a steep S-curve: pairs above about 0.7 are almost always compared, pairs below 0.3 almost never.</figcaption>
</figure>

### Images and embeddings

For images, **perceptual hashes** (hash a tiny, blurred, grey version of the image) catch re-encodings and resizes. For crops, rotations and colour changes, use [[Embeddings]] from a pretrained encoder and flag pairs whose [[Cosine Similarity]] exceeds a threshold, with an approximate nearest-neighbour index to avoid the quadratic cost. In some collections near-duplicates are built into the data: many frames come from one video, a user uploads bursts of nearly identical photos, a patient has several scans, and a very large image cut into tiles yields thousands of related pieces. Here the fix is not to delete but to **group**: all material from one source (video, user, patient) belongs to one split ([[Multiple Instance Learning]] makes the same point for the tiles of one large image).

## Wrong labels

### Where label noise comes from

Labels are produced by people or pipelines, and both err: annotators get tired, crowdworkers guess, labels are mined from reports with regular expressions, or the task is genuinely ambiguous. On many tasks experts disagree (grading a tumour, judging whether a sarcastic review is positive, deciding whether a post is toxic), so "the label" is one annotator's reading of a borderline case. It helps to name the kind of noise:

- **symmetric** noise flips a label to any other class with equal probability;
- **class-conditional** noise depends on the true class (benign often called malignant, rarely the reverse);
- **instance-dependent** noise depends on the input (hard, borderline cases are mislabelled more often). This is the most realistic kind and the hardest to correct.

### What noise does to the learned probabilities

Take binary labels, and flip each one with probability $$\varepsilon = 0.1$$, whatever the input is. Consider 100 examples that look alike, of which 90 have the true label 1.

- Of the 90 true 1s, 81 keep their label and 9 become 0.
- Of the 10 true 0s, 1 becomes 1.

So 82 of the 100 now carry the label 1. A model that learns these labels perfectly says 0.82 where the right answer is 0.9.

**In general**, let $$p(x) = P(y = 1 \mid x)$$ be the probability under the clean labels and $$\tilde p(x)$$ the one under the noisy labels. A noisy label is 1 either because the true label is 1 and was kept, or because the true label is 0 and was flipped:

$$
\tilde p(x) = (1 - \varepsilon)\, p(x) + \varepsilon\, \big(1 - p(x)\big)
$$

$$
= \varepsilon + (1 - 2\varepsilon)\, p(x).
$$

With $$\varepsilon = 0.1$$ this gives:

| clean $$p$$ | 0.1 | 0.5 | 0.6 | 0.9 |
|---|---|---|---|---|
| noisy $$\tilde p$$ | 0.18 | 0.5 | 0.58 | 0.82 |

**The decisions stay right.** For any $$\varepsilon < 0.5$$, values above 0.5 stay above it and values below stay below. So a model that learns the noisy probabilities perfectly still makes the right decisions: symmetric noise does not move the Bayes decision boundary.

**The probabilities do not.** They are squeezed into $$[\varepsilon, 1 - \varepsilon]$$, which matters for [[Calibration and Uncertainty|calibration]].

**Real models also memorize.** All this assumes a model that learns the noisy probabilities exactly. With a finite training set the noise adds variance, and a flexible network will **memorize** the wrong labels. Deep networks can fit even completely random labels (Zhang et al., 2017). But they learn the simple patterns that many examples share first (Arpit et al., 2017), so noisy examples are learned late in training, after the clean ones. That is why early stopping on a clean validation set is a cheap defence, and why examples with persistently high loss are good candidates for relabelling.

Figure 3 shows the memorization experiment.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-quality-random-labels.png" alt="Three line plots for CIFAR-10. Left: average training loss against thousand steps for true labels, shuffled pixels, random pixels, Gaussian inputs and random labels; every curve reaches zero, true labels by about 5 thousand steps and random labels last, by about 15 thousand. Middle: time to overfit against label corruption from 0 to 1 for Inception, AlexNet and an MLP; it rises with corruption, for Inception from 1 to about 3.6. Right: test error against label corruption; it starts between 0.13 and 0.5 at zero corruption, depending on the model, and rises to 0.9, the chance level marked by a red dashed line." width="680" loading="lazy">
<figcaption>Figure 3. Networks fit noise. (a) Training loss on CIFAR-10 reaches zero even with random labels or random pixels; it only takes longer. (b) The time to fit the training set grows with the fraction of corrupted labels, by up to about 3.6 times. (c) Test error grows steadily with the corruption, up to chance level (red dashed line) when every label is random. Wrong labels are memorized, not averaged out.
<span class="nb-credit">Source: Zhang, Bengio, Hardt, Recht and Vinyals (2017), <a href="https://arxiv.org/abs/1611.03530">Understanding Deep Learning Requires Rethinking Generalization</a>, Fig. 1.</span></figcaption>
</figure>

### Noisy test labels cap what you can measure

Noise in the test set is worse, because it corrupts the measurement itself. With binary labels flipped at rate $$\varepsilon$$, a model with true accuracy $$a$$ is scored correct when it is right and the label was kept, or wrong and the label was flipped:

$$
a_{\text{measured}} = a (1 - \varepsilon) + (1 - a)\, \varepsilon.
$$

With $$\varepsilon = 0.05$$: a perfect model scores $$0.95$$; a model with true accuracy $$0.95$$ scores $$0.95 \cdot 0.95 + 0.05 \cdot 0.05 = 0.905$$; one with $$0.97$$ scores $$0.923$$. The true gap of 2 points shrinks to $$2(1 - 2\varepsilon) = 1.8$$ points, so a real improvement looks smaller and is harder to separate from seed noise ([[Experiments and Statistics]]). Instance-dependent noise can even reverse a ranking: a model that agrees with the annotator's systematic mistakes is rewarded for them. This happens in practice: Northcutt, Athalye and Mueller (2021) estimated that on average at least 3.3% of the test labels are wrong in ten popular benchmarks, and at least 6% in the ImageNet validation set. On just the images whose label they corrected, switching from the original to the corrected labels drops the best of 34 ImageNet models to 29th place and lifts the last one, ResNet-18, to first. Over the whole test set the ranking hardly changes, because such images are few. For a benchmark that matters, have the test set labelled by several experts and adjudicated, and report agreement between annotators as the ceiling.

### Finding and handling noisy labels

Three practical tools, in order of cost:

- **Look at the disagreements.** Train with cross-validation, collect each example's out-of-fold predicted probability, and review the examples where the model confidently disagrees with the label. *Confident learning* (Northcutt et al.) formalizes this: estimate the joint distribution of noisy and true labels from out-of-fold probabilities and rank suspected errors. Reviewing the top few hundred often finds real errors in public benchmarks.
- **Soften the targets.** Label smoothing (train toward $$1 - \epsilon$$ on the given class and spread $$\epsilon$$ over the rest) and bounded losses keep a few wrong labels from dominating the gradient; plain cross-entropy grows without bound as the predicted probability of a wrong label goes to 0 ([[Loss Functions]]).
- **Collect better labels.** Multiple annotators per example with a majority vote or a probabilistic model of annotator reliability; for ambiguous cases, keep the soft label (the vote fractions) as the target.

## Leakage and shortcuts

[[Train, Validation and Test Sets]] covers leakage through preprocessing, duplicates, time and groups. A related problem survives even a correct split: a **shortcut**, a feature that predicts the label in the collected data for a reason unrelated to the task. Examples are a hospital's X-ray machine when one hospital contributed most of the positive cases, a copyright watermark that appears on many photos of one class, a ruler that appears mostly in photos of suspicious skin lesions, or the file path containing the class name. A model trained and tested on the same biased collection scores well and fails as soon as the correlation breaks.

Shortcuts are found by asking what else predicts the label. Train a small model to predict the label from metadata only (source, device, date, image size); if it does much better than chance, the main model can exploit the same signal. Stratify the test metric by those variables: an AUC of 0.95 that is 0.99 at the source with many positives and 0.70 elsewhere is a shortcut, not a classifier. [[Interpretability]] tools such as heatmaps are most useful exactly here, as detectors of where the model looks. And the strongest test is external: data from a source that did not contribute to training ([[Distribution Shift]]).

## Class imbalance

With 1% positives, predicting "negative" always gives 99% accuracy, and the cross-entropy loss is dominated by the 99% easy negatives. Imbalance is a problem of the **loss**, the **decision threshold** and the **metric**, and each has its own fix.

### Reweighting and resampling

Take 1,000 payments of which 10 are fraud. In the average loss, the 990 normal payments carry 99% of the weight, so the model learns mostly from them. Two simple fixes do the same thing on average: multiply the loss of each fraud case by 99 (**weighting**), or show each fraud case 99 times (**oversampling**). Either way, the 10 fraud cases now count as much as the 990 normal ones.

**In general**, let $$\pi_c$$ be the frequency of class $$c$$ and $$w_c$$ the weight on its loss. The expected loss is then

$$
\mathbb{E}_{(x, y)}\big[w_y\, \ell(x, y)\big] = \sum_c \pi_c\, w_c\, \mathbb{E}\big[\ell(x, c) \mid y = c\big].
$$

The right-hand side is the loss under a training distribution whose class proportions are $$\pi_c w_c$$ (after normalizing). With $$w_c \propto 1/\pi_c$$, every class contributes equally.

The options differ in their side effects:

- **Oversampling** repeats rare examples, at the risk of overfitting them.
- **Undersampling** drops common examples, which wastes data.
- **Weighting** keeps every example but makes gradients noisier.

**The effect can fade.** Once a large network classifies every training example correctly, the weights no longer change the minimizer much, so the effect of weighting fades as training continues (Byrd and Lipton, 2019). Oversampling should fade in the same way, since repeating an example is the same as weighting its loss. Early stopping and weight decay keep part of the effect. Undersampling the common class keeps it, because the network then sees different data.

### What rebalancing does to the probabilities

A model trained on rebalanced data learns the wrong class frequencies, so its probabilities need correcting before use.

Say a spam filter was trained on half spam and half normal mail, and it outputs $$0.7$$ for an email. In the real mailbox only 10% of messages are spam. What is the real probability?

1. From the training data to the mailbox, spam goes from 50% to 10%, so multiply its probability by $$0.1/0.5 = 0.2$$. That gives $$0.7 \cdot 0.2 = 0.14$$.
2. Normal mail goes from 50% to 90%, so multiply by $$0.9/0.5 = 1.8$$. That gives $$0.3 \cdot 1.8 = 0.54$$.
3. The two numbers must add up to 1 again, so divide by their sum:

$$
\frac{0.14}{0.14 + 0.54} = 0.21.
$$

The same score means a 21% chance, not 70%, provided that the 0.7 was calibrated for the balanced data.

**In general.** By [[Bayes' Theorem]], $$p(y \mid x) \propto p(x \mid y)\, \pi(y)$$, where $$\pi(y)$$ is the class frequency, or prior. What the emails of each class look like, $$p(x \mid y)$$, is the same in both places; only the prior changes. So a model trained under prior $$\pi_{\text{train}}$$ can be corrected to the deployment prior $$\pi_{\text{test}}$$ by

$$
p_{\text{test}}(y \mid x) \propto p_{\text{train}}(y \mid x)\, \frac{\pi_{\text{test}}(y)}{\pi_{\text{train}}(y)}.
$$

In logits this is just adding $$\log \pi_{\text{test}}(y) - \log \pi_{\text{train}}(y)$$ to each class score (the idea behind **logit adjustment**).

### Threshold moving

For a binary decision, the threshold should come from the costs, not from 0.5. If a false negative costs $$c_{\text{FN}}$$ and a false positive $$c_{\text{FP}}$$, predicting positive for an input with calibrated probability $$p$$ has expected cost $$(1 - p)\, c_{\text{FP}}$$, and predicting negative costs $$p\, c_{\text{FN}}$$. Predict positive when

$$
(1 - p)\, c_{\text{FP}} < p\, c_{\text{FN}} \iff p > \frac{c_{\text{FP}}}{c_{\text{FP}} + c_{\text{FN}}}.
$$

If missing a cancer is 10 times worse than a false alarm, the threshold is $$1/11 \approx 0.09$$. This only works if the probabilities are calibrated for the deployment prevalence, which ties imbalance to [[Calibration and Uncertainty]]. In practice the threshold is often chosen on validation data to hit a required sensitivity, such as 95% recall, and then fixed before testing.

### Focal loss

**Focal loss** (Lin et al., 2017) scales the cross-entropy of each example by how badly it is already handled. With $$p_t$$ the predicted probability of the true class,

$$
\mathrm{FL}(p_t) = -(1 - p_t)^{\gamma} \log p_t .
$$

With $$\gamma = 2$$, an easy example at $$p_t = 0.9$$ has its loss multiplied by $$0.01$$, a hard one at $$p_t = 0.1$$ by $$0.81$$. The flood of easy negatives (background in object detection, legitimate transactions in fraud detection) stops dominating the gradient, without discarding any data. It also changes the learned probabilities, so recalibrate afterwards.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-quality-focal-loss.png" alt="Line plot of loss against the probability of the ground-truth class, from 0 to 1, for gamma equal to 0, 0.5, 1, 2 and 5. All curves start high near probability 0 and fall to 0 at probability 1; larger gamma curves lie lower and reach nearly zero sooner. A brace marks probabilities from 0.6 to 1 as well-classified examples." width="480" loading="lazy">
<figcaption>Figure 4. Focal loss against the predicted probability of the true class. γ = 0 is the ordinary cross-entropy. As γ grows, the loss on well-classified examples (p<sub>t</sub> above about 0.6) is pushed toward zero, while hard examples near p<sub>t</sub> = 0 keep most of their loss.
<span class="nb-credit">Source: Lin, Goyal, Girshick, He and Dollár (2017), <a href="https://arxiv.org/abs/1708.02002">Focal Loss for Dense Object Detection</a>, Fig. 1.</span></figcaption>
</figure>

### Evaluate with metrics that see the rare class

Never rebalance the test set: it must reflect deployment prevalence, because precision depends on it ([[Evaluation Metrics]]). Report per-class recall, balanced accuracy or macro-F1, the precision-recall curve, and confidence intervals that reflect how few positives there are: with 30 positive test examples, a measured recall of 0.9 carries a 95% interval of about $$\pm 0.11$$ (normal approximation, $$1.96 \sqrt{0.9 \cdot 0.1 / 30}$$).

## Writing the data down

Every one of these problems is easier to catch when the dataset is documented. **Datasheets for datasets** (Gebru et al.) propose a standard set of questions: why the data was collected, by whom, from which population, how it was labelled and by how many annotators, what was removed, known biases and intended uses. **Model cards** (Mitchell et al.) do the same for a trained model, including results broken down by subgroup and site. In practice, a short data card per dataset version should record: the source of every split and the unit it was split by (user or patient, not individual image), the deduplication method and threshold, the label source and any inter-annotator agreement, class counts per split and per site, and a hash of the file list so that "the test set" means the same thing six months later. Version the data like code; most irreproducible results trace back to a silently changed dataset.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Binary test labels are flipped at random with rate $$\varepsilon = 0.1$$. What accuracy will you measure for a model whose true accuracy is $$0.92$$?</summary>

$$a_{\text{measured}} = a(1 - \varepsilon) + (1 - a)\,\varepsilon$$ $$= 0.92 \cdot 0.9 + 0.08 \cdot 0.1$$ $$= 0.828 + 0.008 = 0.836$$. Even a perfect model would score only $$0.9$$, and gaps between models shrink by the factor $$1 - 2\varepsilon = 0.8$$ ([Noisy test labels cap what you can measure](#noisy-test-labels-cap-what-you-can-measure)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A classifier trained on 1% positives reports 99% accuracy on a test set with the same prevalence. What does that number tell you?</summary>

Almost nothing: always predicting "negative" scores exactly 99%. Look at per-class recall, balanced accuracy or macro-F1 and the precision-recall curve instead, on a test set that keeps the real prevalence.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your photo classifier scores far above published results on your random test split, and then does much worse on images collected later from new users. What do you check first?</summary>

Leakage across the split. Look for exact and near-duplicates between train and test, and check whether the same user, video or other source appears on both sides; such material must be grouped into one split. Then stratify the score by source and try a metadata-only model, to rule out a shortcut ([Leakage and shortcuts](#leakage-and-shortcuts)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A missed positive costs four times as much as a false alarm, and your probabilities are calibrated for the deployment prevalence. Above which probability should you predict positive?</summary>

Predict positive when $$p > c_{\text{FP}} / (c_{\text{FP}} + c_{\text{FN}}) = 1/(1 + 4) = 0.2$$, not 0.5 ([Threshold moving](#threshold-moving)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is early stopping on a clean validation set a cheap defence against wrong training labels?</summary>

A network fits the clean, consistent examples first and memorizes the wrong labels only later, because they contradict the rest of the data. Stopping when the clean validation loss stops improving catches the model before most of that memorization, and the examples whose loss stays high are good candidates for relabelling.

</details>

## Learn more

- Lee et al., [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499): exact and MinHash deduplication at web scale and its effect on memorization.
- Northcutt, Jiang and Chuang, [Confident Learning: Estimating Uncertainty in Dataset Labels](https://arxiv.org/abs/1911.00068): finding label errors from out-of-fold predictions. Northcutt, Athalye and Mueller, [Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks](https://arxiv.org/abs/2103.14749), apply it to ten popular test sets.
- Zhang et al., [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530): networks fit random labels. Arpit et al., [A Closer Look at Memorization in Deep Networks](https://arxiv.org/abs/1706.05394): they learn simple patterns first.
- Lin et al., [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002): the focal loss and the class-imbalance problem in detection.
- Gebru et al., [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) and Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993).
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the data lectures (filtering and deduplication of pretraining corpora).
