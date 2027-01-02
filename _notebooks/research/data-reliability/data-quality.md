---
title: Data Quality
updated: 2027-01-02
order: 1
tags: [data-reliability, data]
aliases: [Data Cleaning, Label Noise, Deduplication, Class Imbalance]
---
> **Why it matters.** A model can only be as good as the data it learns from and is judged on. If an example is in both the training set and the test set, the test score comes out too high. If some test labels are wrong, even a perfect model cannot reach 100% accuracy. A **leaked** feature, one that gives the answer away by accident, makes a useless model look excellent. And if only 1% of the examples are positive, a model that never finds a single one still has 99% accuracy. Most of the time spent on a real project, in computer vision as much as in language modelling, goes into finding and fixing these problems, and fixing them usually improves the result more than switching to a better architecture.

**Builds on:** [[Train, Validation and Test Sets]] · [[Evaluation Metrics]] · [[Loss Functions]] · [[Bayes' Theorem]] · [[Experiments and Statistics]]<br>**Leads to:** [[Distribution Shift]] · [[Calibration and Uncertainty]] · [[Interpretability]]
{: .nb-path}

## What can be wrong with a dataset

A dataset is a list of examples $$(x_i, y_i)$$. Here $$x_i$$ is the input of example number $$i$$, such as a photo, and $$y_i$$ is its label, such as "cat". The examples are supposed to represent the inputs the model will see later. Four things can go wrong, and this note takes them in turn:

1. **Repeated examples.** The same item appears several times, possibly in both the training set and the test set.
2. **Wrong labels.** $$y_i$$ is not the true label of $$x_i$$.
3. **Leakage and shortcuts.** Something in $$x_i$$ reveals the label for a reason that will not hold at **deployment**, when the model is in real use. An example is a watermark that only the photos of one class have.
4. **Skewed classes.** One class is so rare that mistakes on it hardly change the loss or the accuracy.

A fifth problem, the training data coming from a different distribution than deployment, is large enough to have its own note: [[Distribution Shift]].

Before any of the fixes below, look at the data. Open fifty random examples per class, fifty with the highest training loss, and fifty on which two different models give different answers. Count what you see. This takes about an hour and finds problems that averages and class counts do not show: thumbnails instead of full-resolution images, images that are all background, captions in the wrong language, or labels shifted by one row, so that every image carries the label of its neighbour. [[Debugging Training]] also begins by looking at the data.

## Duplicates and near-duplicates

Duplicates do two kinds of harm. Inside the training set they waste compute, and a text that appears ten thousand times counts ten thousand times in the loss. If one standard page, such as a cookie notice, is repeated that often, a language model will learn it by heart. If a copy of a training example is in the test set, the test score is too high, because the model is tested on something it has already seen ([[Train, Validation and Test Sets]] calls this leakage). Lee et al. (2021) removed the duplicates from web text, which is called **deduplication**. Their models copied the training text word for word much less often. They also needed fewer training steps and predicted new text as well as before. Figure 1 shows the effect on memorization.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-quality-duplicates-memorization.png" alt="Horizontal bar chart. Rows are prompt sources: train dup, train unique, valid in train, valid unique. For each, three bars give the fraction of language-model continuations that match the true continuation, for models trained on the original data, on NearDup-deduplicated data and on ExactSubstr-deduplicated data. For train dup the original model reaches about 0.40 against about 0.08 for both deduplicated models; for valid in train about 0.25 against about 0.06. For the unique prompts all bars are near 0.01." width="520" loading="lazy">
<figcaption>Figure 1. How often a language model reproduces its training text. The model gets the first 32 tokens (words or pieces of words) of a document and continues the text. The continuation counts as a match if its edit similarity to the real one is above 0.8. Edit similarity is 1 for identical texts and falls with every token that has to be inserted, deleted or changed. One model was trained on the original C4, a large collection of web pages. For the other two, duplicates were removed first, either whole documents that are nearly the same (NearDup) or long passages that are repeated exactly (ExactSubstr). For training documents with a near-duplicate in the training set (train dup), the original model reproduces about 40%, and for validation documents with a copy in the training set (valid in train) about 25%. The models trained on deduplicated data reproduce about 8% and 6%. Documents without a near-duplicate (unique) are almost never reproduced.
<span class="nb-credit">Source: Lee et al. (2021), <a href="https://arxiv.org/abs/2107.06499">Deduplicating Training Data Makes Language Models Better</a>, Fig. 3.</span></figcaption>
</figure>

### Exact duplicates

Exact duplicates are found in three steps. First normalize each item, so that unimportant differences disappear: for text, make everything lower-case, turn runs of spaces into one space and remove formatting tags; for images, decode the file into pixels and resize. Then compute a **hash** of the result, such as SHA-256. This is a short code computed from the bytes. The same bytes always give the same code, and different bytes practically never do. Finally keep one item per code. Each code is looked up once in a table of the codes seen so far, so twice as much data takes only about twice as long.

The normalization step decides what counts as "the same". Two copies of a PNG image with identical pixels but a different date stored in the file have different hashes if you hash the files, and the same hash if you hash the decoded pixels.

### Near-duplicates

Most duplicates are not exact: the same news story with a different footer, the same document scanned twice, a crop of a photo. Finding them in text takes three steps.

**Measure the overlap.** Cut a document into all its runs of $$n$$ consecutive words, say $$n = 5$$. These overlapping pieces are called **shingles**: words 1 to 5 are the first, words 2 to 6 the second, and so on. Let $$A$$ be the set of shingles of one document and $$B$$ that of another. Their overlap is measured by the **Jaccard similarity** $$J$$, the number of shared shingles divided by the number of different shingles in the two documents together:

$$
J(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert}.
$$

Here $$A \cap B$$ is the set of shingles that are in both documents, $$A \cup B$$ the set of those in at least one of them, and the bars count the members of a set. Suppose two documents have 100 shingles each and share 80 of them. Together they have $$100 + 100 - 80 = 120$$ different shingles, because the shared ones must be counted only once. So $$J = 80/120 = 0.67$$.

The problem is the number of pairs. With $$10^9$$ documents, each can be paired with about $$10^9$$ others, and every pair is then counted twice, so there are $$10^9 \cdot 10^9 / 2 = 5 \times 10^{17}$$ pairs. Comparing full sets of shingles that many times would take far too long. Each document first needs a short summary that is quick to compare.

**Keep one shingle per document.** Put all possible shingles in a random order, and for each document keep only the one that comes first. In practice nobody writes down this order. A randomly chosen hash function $$h$$ turns each shingle $$a$$ into a number $$h(a)$$ that looks random, and sorting by this number gives the order. The shingle that comes first is the one with the smallest number, so the document keeps $$m(A) = \min_{a \in A} h(a)$$, the smallest value of $$h(a)$$ over all its shingles $$a$$. This number is its **MinHash**.

How often do two documents keep the same shingle? Take the two documents above, with 120 different shingles of which 80 are shared. The order is random, so each of the 120 is equally likely to come before all the others. If the first one is among the 80 shared shingles, both documents keep it, and they agree. If it is among the other 40, only one document has it, and they disagree. So they agree with probability $$80/120$$, which is exactly $$J$$. Written with $$P$$ for probability:

$$
P\big(m(A) = m(B)\big) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert} = J(A, B).
$$

**Repeat it.** One MinHash only says yes or no. With $$k$$ independent hash functions, each document gets $$k$$ values, called its **signature**. The fraction of the $$k$$ values that agree estimates $$J$$. If 67 of 100 values agree, the estimate is 0.67. The estimate is right on average, and its typical error, the standard deviation, is $$\sqrt{J(1 - J)/k}$$. For $$J = 0.67$$ and $$k = 100$$ this is $$\sqrt{0.67 \cdot 0.33 / 100} = 0.047$$, so about $$\pm 0.05$$.

### Finding candidate pairs with banding

Signatures make each comparison cheap, but there are still too many pairs. **Locality-sensitive hashing** avoids comparing most of them. It compares two documents only if some part of their signatures is identical. Identical parts can be found without going through the pairs: sort the documents into buckets by that part, and only look inside each bucket.

Take signatures of 100 values and cut them into 20 **bands** of 5 values each. For each band, put all documents that have the same 5 values there into the same bucket. Two documents become a **candidate pair**, a pair worth comparing, if they share a bucket for at least one band. How likely is that for two documents whose Jaccard similarity is 0.8?

1. One value agrees with probability 0.8, because a MinHash agrees with probability equal to the Jaccard similarity.
2. All 5 values of a band agree with probability $$0.8^5 = 0.328$$.
3. So a band fails to match with probability $$1 - 0.328 = 0.672$$.
4. All 20 bands fail with probability $$0.672^{20} = 0.0004$$.
5. So at least one band matches, and the pair is found, with probability $$1 - 0.0004 = 0.9996$$.

For a pair with similarity 0.3, the same steps give $$1 - (1 - 0.3^5)^{20} = 1 - 0.9976^{20}$$, which is only $$0.047$$. So similar pairs are almost always compared, and dissimilar pairs rarely.

**In general**, with $$b$$ bands of $$r$$ values each ($$k = br$$), a pair with Jaccard similarity $$s$$ becomes a candidate with probability

$$
P(\text{candidate}) = 1 - (1 - s^r)^b.
$$

Drawn against $$s$$, this is a curve shaped like an S (Figure 2). It climbs most steeply near $$s \approx (1/b)^{1/r}$$. With 20 bands of 5 values this is $$(1/20)^{1/5} = 0.55$$. This similarity acts as a threshold: pairs well above it are compared, pairs well below it are skipped. You move it by choosing $$b$$ and $$r$$. The candidate pairs are then checked by computing their real Jaccard similarity. Documents linked by confirmed pairs form a group, and one document of each group is kept.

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
<figcaption>Figure 2. A single MinHash agrees with probability equal to the Jaccard similarity (dashed). Banding 100 hashes into 20 bands of 5 turns that line into a steep S-curve: pairs with a similarity above 0.7 are compared in more than 97% of cases, pairs below 0.3 in fewer than 5%.</figcaption>
</figure>

### Images and embeddings

With SHA-256, one changed pixel gives a completely different code. A **perceptual hash** is computed from a tiny, blurred, grey version of the image instead, so a copy that was saved again or resized gets the same or nearly the same code. Crops, rotations and colour changes alter even the tiny version. For these, use [[Embeddings]]: a network that was already trained on many images turns each image into a vector, and similar images get similar vectors. Flag the pairs whose [[Cosine Similarity]] is above a threshold you choose (it is 1 when two vectors point in the same direction). To avoid comparing all pairs here too, use an approximate nearest-neighbour index, a data structure that quickly finds most of the closest vectors.

In some collections near-duplicates are a natural part of the data: many frames come from one video, a user uploads bursts of nearly identical photos, a patient has several scans, and a very large image cut into small squares (tiles) gives thousands of related pieces. Here the fix is not to delete but to **group**: everything from one source (video, user, patient) goes into the same split, so either all of it into the training set or all of it into the test set ([[Multiple Instance Learning]] makes the same point for the tiles of one large image).

## Wrong labels

### Where label noise comes from

Labels are produced by people or by programs, and both make mistakes. Annotators, the people who label the data, get tired, and some guess. A program that looks for the word "pneumonia" in medical reports also finds "no sign of pneumonia". And sometimes the task itself is ambiguous. On many tasks experts disagree (grading a tumour, judging whether a sarcastic review is positive, deciding whether a post is toxic), so "the label" is then only one annotator's opinion of an unclear case. Wrong labels are called **label noise**. What it does to a model depends on its kind:

- **symmetric** noise flips a label to any other class with equal probability, as when someone hits the wrong key;
- **class-conditional** noise depends on the true class (for example, harmless tumours are often labelled as cancer, but cancers rarely as harmless);
- **instance-dependent** noise depends on the input (a blurred 7 is mislabelled more often than a clear one). This is the most realistic kind, and the hardest to correct, because the error rate is different for every input.

### What noise does to the learned probabilities

Take labels that are either 0 or 1, and flip each one with probability $$\varepsilon = 0.1$$, whatever the input is. The Greek letter $$\varepsilon$$ (epsilon) is the **noise rate**. Consider 100 examples that look alike, of which 90 have the true label 1.

- Of the 90 true 1s, 10% flip on average: 9 become 0, and 81 keep their label.
- Of the 10 true 0s, 10% flip as well: one of them becomes a 1.

So $$81 + 1 = 82$$ of the 100 now carry the label 1. A model that learns these labels perfectly gives such an example the probability 0.82 of being a 1, where the right answer is $$90/100 = 0.9$$.

**In general**, let $$p(x) = P(y = 1 \mid x)$$ be the probability that the true label is 1 for an input that looks like $$x$$ (0.9 above), and $$\tilde p(x)$$ the probability that the noisy label is 1 (0.82 above). A noisy label is 1 either because the true label is 1 and was kept, which has probability $$1 - \varepsilon$$, or because the true label is 0 and was flipped, which has probability $$\varepsilon$$:

$$
\tilde p(x) = (1 - \varepsilon)\, p(x) + \varepsilon\, \big(1 - p(x)\big)
$$

$$
= \varepsilon + (1 - 2\varepsilon)\, p(x).
$$

With $$\varepsilon = 0.1$$ this is $$\tilde p = 0.1 + 0.8\,p$$. For $$p = 0.9$$ it gives $$0.1 + 0.72 = 0.82$$ again, and for some other values:

| clean $$p$$ | 0.1 | 0.5 | 0.6 | 0.9 |
|---|---|---|---|---|
| noisy $$\tilde p$$ | 0.18 | 0.5 | 0.58 | 0.82 |

**The decisions stay right.** Suppose the model answers 1 when its probability is above 0.5. In the table 0.5 stays at 0.5, 0.6 and 0.9 stay above it, and 0.1 stays below. This is true for any $$\varepsilon < 0.5$$. So a model that learns the noisy probabilities perfectly still makes the right decisions. In technical terms, symmetric noise does not move the **Bayes decision boundary**, the place where the best possible classifier switches from one answer to the other.

**The probabilities do not.** They are squeezed into the range from $$\varepsilon$$ to $$1 - \varepsilon$$, here 0.1 to 0.9, so the model can never be as sure as it should be. This matters when you use the probabilities themselves and need an event given 0.9 to happen 90% of the time ([[Calibration and Uncertainty|calibration]]).

**Real models also memorize.** All this assumes a model that learns the noisy probabilities exactly. A real training set is limited, so the result depends on which labels happened to be flipped. And a network with many parameters will **memorize** the wrong labels one by one. Deep networks can fit even completely random labels (Zhang et al., 2017). But they learn the simple patterns that many examples share first (Arpit et al., 2017), and a wrong label does not fit these patterns. So the wrongly labelled examples are learned late in training, after the clean ones. That is why early stopping is a cheap defence: you end training when the loss on a validation set with clean labels stops falling. It is also why examples whose loss stays high are the first ones to check for a wrong label.

Figure 3 shows the experiment with random labels.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-quality-random-labels.png" alt="Three line plots for CIFAR-10. Left: average training loss against thousand steps for true labels, shuffled pixels, random pixels, Gaussian inputs and random labels; every curve reaches zero, true labels by about 5 thousand steps and random labels last, by about 15 thousand. Middle: time to overfit against label corruption from 0 to 1 for Inception, AlexNet and an MLP; it rises with corruption, for Inception from 1 to about 3.6. Right: test error against label corruption; it starts between 0.13 and 0.5 at zero corruption, depending on the model, and rises to 0.9, the chance level marked by a red dashed line." width="680" loading="lazy">
<figcaption>Figure 3. Networks fit noise. CIFAR-10 is a set of small photos in ten classes. (a) The training loss reaches zero even when every label is replaced by a random one, or every image by random pixels; it only takes longer. (b) The more labels are replaced, the longer it takes to fit the training set, up to about 3.6 times as long as with the true labels. (c) The test error grows with the share of replaced labels. When all labels are random it reaches 0.9 (red dashed line), the error of guessing one of ten classes. So the networks memorize the wrong labels and get worse on new images.
<span class="nb-credit">Source: Zhang, Bengio, Hardt, Recht and Vinyals (2017), <a href="https://arxiv.org/abs/1611.03530">Understanding Deep Learning Requires Rethinking Generalization</a>, Fig. 1.</span></figcaption>
</figure>

### Noisy test labels cap what you can measure

Noise in the test set is worse, because it corrupts the measurement itself. With binary labels flipped at rate $$\varepsilon$$, a model with true accuracy $$a$$ is scored correct in two cases: it is right and the label was kept (the first term below), or it is wrong and the label was flipped, so that the two mistakes agree (the second term):

$$
a_{\text{measured}} = a (1 - \varepsilon) + (1 - a)\, \varepsilon.
$$

With $$\varepsilon = 0.05$$: a perfect model scores $$0.95$$; a model with true accuracy $$0.95$$ scores $$0.95 \cdot 0.95 + 0.05 \cdot 0.05 = 0.905$$; one with $$0.97$$ scores $$0.97 \cdot 0.95 + 0.03 \cdot 0.05 = 0.923$$. The true gap of 2 percentage points shrinks to $$2(1 - 2\varepsilon) = 2 \cdot 0.9 = 1.8$$ points. So a real improvement looks smaller, and it is harder to tell from the differences you get by only changing the random seed ([[Experiments and Statistics]]). Instance-dependent noise can even reverse a ranking. If the annotators keep making the same mistake, a model that makes it too is scored as correct, and a model that gets it right is scored as wrong. This happens in practice: Northcutt, Athalye and Mueller (2021) estimated that on average at least 3.3% of the test labels are wrong in ten popular benchmarks, and at least 6% in the ImageNet validation set. On just the images whose label they corrected, switching from the original to the corrected labels drops the best of 34 ImageNet models to 29th place and lifts the last one, ResNet-18 (a small network with 18 layers), to first. Over the whole test set the ranking hardly changes, because such images are few. For a benchmark that matters, have several experts label the test set and discuss the cases where they disagree until one label is fixed. Also report how often the experts agree: a score above that level means little, because the experts themselves do not agree on what is correct.

### Finding and handling noisy labels

Three practical tools, from the cheapest to the most expensive:

- **Look at the disagreements.** Split the data into parts, say five, and predict each part with a model trained on the other four (cross-validation). These predictions are called **out-of-fold**: no example was seen by the model that predicts it, so its label cannot have been memorized. Then review the examples where the model is confident and disagrees with the label. *Confident learning* (Northcutt et al.) turns this into a method. From the out-of-fold probabilities it estimates how often each true class was given each label, and it ranks the examples by how likely their label is wrong. Reviewing the top few hundred often finds real errors in public benchmarks.
- **Soften the targets.** Plain cross-entropy is $$-\log p$$, where $$p$$ is the predicted probability of the given label. If that label is wrong, a good model gives it a small $$p$$, and the loss becomes large: 4.6 at $$p = 0.01$$, 9.2 at $$p = 0.0001$$, with no upper limit ([[Loss Functions]]). A few wrong labels can then dominate the gradient. **Label smoothing** asks for less certainty. It trains toward $$1 - \epsilon$$ on the given class and spreads $$\epsilon$$ over the rest, where $$\epsilon$$ is a small number you choose, such as 0.1 (not the noise rate from above). **Bounded losses** have a largest possible value, so no single example can count for more than that.
- **Collect better labels.** Let several annotators label each example and take the majority vote, or use a statistical model that gives more weight to annotators who are usually right. For ambiguous cases, train on the share of votes instead: if 3 of 5 annotators say "toxic", the target is 0.6. This is called a **soft label**.

## Leakage and shortcuts

[[Train, Validation and Test Sets]] covers leakage through preprocessing, duplicates, time and groups. A related problem survives even a correct split: a **shortcut**, a feature that predicts the label in the collected data for a reason unrelated to the task. Examples are a hospital's X-ray machine when one hospital contributed most of the positive cases, a copyright watermark that appears on many photos of one class, a ruler that appears mostly in photos of suspicious skin lesions, or the file path containing the class name. A model trained and tested on the same biased collection scores well. It fails as soon as the connection is gone, for example when a healthy patient is scanned on the machine that used to mean "positive".

Shortcuts are found by asking what else predicts the label. Train a small model to predict the label from **metadata** only, the facts about a file rather than its content (source, device, date, image size). If it does much better than chance, the main model can use the same signal. Also compute the test metric separately for each source or device. Take the AUC, the probability that a random positive gets a higher score than a random negative (0.5 is guessing, 1 is perfect). If it is 0.95 overall, but 0.99 at the source with many positives and 0.70 elsewhere, the model probably relies on a shortcut. [[Interpretability]] tools help here too: a heatmap over the image shows which regions influenced the prediction, such as the ruler instead of the skin. The strongest test is external, on data from a source that did not contribute to training ([[Distribution Shift]]).

## Class imbalance

The examples of the class you are looking for, such as fraud, are called positives, all others negatives. If 1% are positive, always predicting "negative" gives 99% accuracy. The cross-entropy loss is an average over all examples, so it too consists mostly of negatives, and most of these are easy to recognize. Imbalance affects three things: the **loss**, the **decision threshold** (the probability above which you predict "positive") and the **metric**. Each has its own fix.

### Reweighting and resampling

Take 1,000 payments of which 10 are fraud. In the average loss, the 990 normal payments carry 99% of the weight, so the model learns mostly from them. Two simple fixes do the same thing on average: multiply the loss of each fraud case by $$990/10 = 99$$ (**weighting**), or show each fraud case 99 times (**oversampling**). Either way, the 10 fraud cases now count as much as $$10 \cdot 99 = 990$$ cases, the same as the normal ones.

**In general**, let $$\pi_c$$ be the share of class $$c$$ in the data (0.01 for fraud, 0.99 for normal) and $$w_c$$ the weight on its loss (99 and 1). Write $$\ell(x, y)$$ for the loss on one example and $$\mathbb{E}$$ for the average over the data. The average weighted loss can be computed class by class:

$$
\mathbb{E}_{(x, y)}\big[w_y\, \ell(x, y)\big] = \sum_c \pi_c\, w_c\, \mathbb{E}\big[\ell(x, c) \mid y = c\big].
$$

The last factor is the average loss of class $$c$$ alone. It is multiplied by $$\pi_c w_c$$, which is $$0.01 \cdot 99 = 0.99$$ for fraud and $$0.99 \cdot 1 = 0.99$$ for normal payments. So, up to a constant factor, this is the plain loss on data in which both classes are equally common. To give every class the same influence in general, choose $$w_c$$ proportional to $$1/\pi_c$$: a class that is 10 times rarer gets a weight 10 times larger.

The options differ in their side effects:

- **Oversampling** shows the same few rare examples again and again, so the model may memorize them.
- **Undersampling** drops common examples, which wastes data.
- **Weighting** keeps every example but makes gradients noisier, because one rare example with a large weight changes the gradient of its whole batch.

**The effect can fade.** Once a large network classifies every training example correctly, the weights no longer change much about the solution that training ends up with, so the effect of weighting fades as training continues (Byrd and Lipton, 2019). Oversampling should fade in the same way, since repeating an example is the same as weighting its loss. Early stopping and weight decay keep part of the effect. Undersampling the common class keeps it, because the network then sees different data.

### What rebalancing does to the probabilities

A model trained on rebalanced data learns the wrong class frequencies, so its probabilities need correcting before use.

Say a spam filter was trained on half spam and half normal mail, and it outputs $$0.7$$ for an email. In the real mailbox only 10% of messages are spam. What is the real probability?

1. From the training data to the mailbox, spam goes from 50% to 10%, so multiply its probability by $$0.1/0.5 = 0.2$$. That gives $$0.7 \cdot 0.2 = 0.14$$.
2. Normal mail goes from 50% to 90%, so multiply by $$0.9/0.5 = 1.8$$. Its probability was $$1 - 0.7 = 0.3$$, so that gives $$0.3 \cdot 1.8 = 0.54$$.
3. The two numbers must add up to 1 again, so divide by their sum:

$$
\frac{0.14}{0.14 + 0.54} = 0.21.
$$

The same score means a 21% chance, not 70%, provided that the 0.7 was right for the balanced data, meaning that there 70% of the emails with this score really were spam.

**In general.** By [[Bayes' Theorem]], $$p(y \mid x) \propto p(x \mid y)\, \pi(y)$$, where $$\pi(y)$$ is the share of class $$y$$, also called its **prior**, and $$\propto$$ means "proportional to": the values still have to be divided by their sum. What the emails of each class look like, $$p(x \mid y)$$, is the same in both places; only the prior changes. So a model trained with the prior $$\pi_{\text{train}}$$ (0.5 for spam) can be corrected to the prior at deployment $$\pi_{\text{test}}$$ (0.1 for spam) by

$$
p_{\text{test}}(y \mid x) \propto p_{\text{train}}(y \mid x)\, \frac{\pi_{\text{test}}(y)}{\pi_{\text{train}}(y)}.
$$

The same correction can be made on the **logits**, the class scores before the softmax. The softmax applies the exponential to them, so multiplying a probability by a factor means adding the logarithm of that factor to the logit. Here you add $$\log \pi_{\text{test}}(y) - \log \pi_{\text{train}}(y)$$ to each class score, which for spam is $$\log 0.1 - \log 0.5 = -1.61$$. This is the idea behind **logit adjustment**.

### Threshold moving

For a binary decision, the threshold should come from the costs, not from 0.5. Let a missed positive (false negative) cost $$c_{\text{FN}}$$ and a false alarm (false positive) $$c_{\text{FP}}$$, and let $$p$$ be the probability that the input is positive. If you predict positive, you are wrong with probability $$1 - p$$, so the cost is $$(1 - p)\, c_{\text{FP}}$$ on average. If you predict negative, you are wrong with probability $$p$$, and the average cost is $$p\, c_{\text{FN}}$$. Predict positive when that is cheaper:

$$
(1 - p)\, c_{\text{FP}} < p\, c_{\text{FN}} \iff p > \frac{c_{\text{FP}}}{c_{\text{FP}} + c_{\text{FN}}}.
$$

If missing a cancer is 10 times worse than a false alarm, set $$c_{\text{FP}} = 1$$ and $$c_{\text{FN}} = 10$$, and the threshold is $$1/(1 + 10) = 1/11 \approx 0.09$$. This only works if the probabilities can be trusted at the **prevalence** of real use, the share of positives there ([[Calibration and Uncertainty]]). In practice the threshold is often chosen on validation data to reach a required recall, such as finding 95% of the real positives (in medicine, recall is called **sensitivity**). It is then fixed before testing.

### Focal loss

**Focal loss** (Lin et al., 2017) scales the cross-entropy of each example by how badly it is already handled. Let $$p_t$$ be the predicted probability of the true class, so that $$-\log p_t$$ is the cross-entropy, and let $$\gamma \ge 0$$ (gamma) be a number you choose:

$$
\mathrm{FL}(p_t) = -(1 - p_t)^{\gamma} \log p_t .
$$

With $$\gamma = 2$$, an easy example at $$p_t = 0.9$$ has its loss multiplied by $$(1 - 0.9)^2 = 0.01$$, a hard one at $$p_t = 0.1$$ by $$(1 - 0.1)^2 = 0.81$$. So the many easy negatives (background in object detection, legitimate transactions in fraud detection) no longer dominate the gradient, and no data has to be thrown away. Focal loss also changes the learned probabilities, so correct them afterwards on validation data if you need them ([[Calibration and Uncertainty]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/data-quality-focal-loss.png" alt="Line plot of loss against the probability of the ground-truth class, from 0 to 1, for gamma equal to 0, 0.5, 1, 2 and 5. All curves start high near probability 0 and fall to 0 at probability 1; larger gamma curves lie lower and reach nearly zero sooner. A brace marks probabilities from 0.6 to 1 as well-classified examples." width="480" loading="lazy">
<figcaption>Figure 4. Focal loss against the predicted probability of the true class. γ = 0 is the ordinary cross-entropy. As γ grows, the loss on well-classified examples (p<sub>t</sub> above about 0.6) is pushed toward zero, while hard examples near p<sub>t</sub> = 0 keep most of their loss.
<span class="nb-credit">Source: Lin, Goyal, Girshick, He and Dollár (2017), <a href="https://arxiv.org/abs/1708.02002">Focal Loss for Dense Object Detection</a>, Fig. 1.</span></figcaption>
</figure>

### Evaluate with metrics that see the rare class

Never rebalance the test set. It must have the same share of positives as real use, because **precision**, the share of alarms that are right, depends on it: the more negatives there are, the more false alarms the same model raises ([[Evaluation Metrics]]). Report these:

- the recall of each class, the share of its examples that the model finds;
- balanced accuracy (the average of these recalls) or macro-F1 (the average of the F1 scores of the classes), in which a rare class counts as much as a common one;
- the precision-recall curve, which shows both values at every threshold;
- confidence intervals. With 30 positive test examples, a measured recall of 0.9 has a 95% interval of about $$\pm 1.96 \sqrt{0.9 \cdot 0.1 / 30} = \pm 0.11$$ (1.96 standard errors, normal approximation).

## Writing the data down

Every one of these problems is easier to catch when the dataset is documented. **Datasheets for datasets** (Gebru et al.) propose a standard set of questions: why the data was collected, by whom, from which population, how it was labelled and by how many annotators, what was removed, known biases and intended uses. **Model cards** (Mitchell et al.) do the same for a trained model, including results for each subgroup (such as age groups) and each site (each place the data came from). In practice, a short data card per dataset version should record: the source of every split and the unit it was split by (user or patient, not individual image), the deduplication method and threshold, the label source and any inter-annotator agreement, class counts per split and per site, and a hash of the file list. If the hash is the same six months later, "the test set" still means the same files. Version the data like code: if a file changes and nobody notes it, later results cannot be compared with earlier ones, and nobody can see why.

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

Leakage across the split. Look for exact and near-duplicates between train and test, and check whether the same user, video or other source appears on both sides; such material must be grouped into one split. Then compute the score separately for each source, and try to predict the label from metadata alone (device, date, image size), to rule out a shortcut ([Leakage and shortcuts](#leakage-and-shortcuts)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A missed positive costs four times as much as a false alarm, and your probabilities are calibrated for the deployment prevalence. Above which probability should you predict positive?</summary>

Set the cost of a false alarm to $$c_{\text{FP}} = 1$$ and that of a missed positive to $$c_{\text{FN}} = 4$$. Predict positive when $$p > c_{\text{FP}} / (c_{\text{FP}} + c_{\text{FN}}) = 1/(1 + 4) = 0.2$$, not 0.5 ([Threshold moving](#threshold-moving)).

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
