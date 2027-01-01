---
title: k-Nearest Neighbors
updated: 2027-01-01
order: 4
tags: [supervised, geometry]
aliases: [kNN]
parents: [Distance Measures]
---
> **Why it matters.** kNN is the simplest learner there is: no training, just "predict what your closest examples say". It is a strong baseline, the core of retrieval over [[Embeddings]], and a clean illustration of the bias-variance trade-off through a single knob $$k$$.

**Builds on:** [[Distance Measures]] · [[Euclidean Distance]] · [[Cosine Similarity]] · [[Overfitting and Generalization]]<br>**Leads to:** [[k-Means Clustering]] · [[Embeddings]]
{: .nb-path}

## Predict what your neighbours say

To guess the price of a flat, look at the flats most like it (same district, similar size) and take their average price. To guess whether an email is spam, find the most similar emails you have already labelled and go with the majority. That is the whole **k-nearest-neighbours** rule:

1. Given a query $$x$$, compute its distance to every training point $$x_1, \dots, x_n$$.
2. Keep the $$k$$ closest; call this set $$N_k(x)$$.
3. Classification: predict the majority label in $$N_k(x)$$. Regression: predict the average of their targets,

$$
\hat f(x) = \frac{1}{k} \sum_{i \in N_k(x)} y_i .
$$

There is no training phase: the "model" is the training set itself, which is why kNN is called a **non-parametric**, **instance-based** or **lazy** method. All the work happens at query time. The class fractions in the neighbourhood also give a probability estimate, $$\hat p(c \mid x) = \frac{1}{k} \sum_{i \in N_k(x)} [y_i = c]$$, where $$[\cdot]$$ is 1 when the condition holds: kNN is a local estimate of the conditional distribution, and the vote picks its most likely class.

## Classifying one point by hand

Query $$q = (2, 2)$$, five labelled points, Euclidean distance ([[Euclidean Distance]]):

| point | label | distance to $$q$$ |
|---|---|---|
| (2, 3) | orange | $$1$$ |
| (1, 1) | blue | $$\sqrt 2 = 1.414$$ |
| (3, 1) | blue | $$\sqrt 2 = 1.414$$ |
| (4, 3) | orange | $$\sqrt 5 = 2.236$$ |
| (2, 5) | orange | $$3$$ |

- $$k = 1$$: the nearest point is orange, so predict **orange**.
- $$k = 3$$: one orange, two blue: predict **blue**.
- $$k = 5$$: three orange, two blue: predict **orange**.

The answer flips twice as $$k$$ grows, which is the first lesson: $$k$$ is not a detail. A common refinement weights each vote by $$1/d$$, so closer neighbours count more. With $$k = 5$$: orange gets $$1 + 1/2.236 + 1/3 = 1.78$$ and blue $$2 / 1.414 = 1.41$$, still orange; with $$k = 3$$, orange gets $$1$$ against blue's $$1.41$$, still blue. Weighting also breaks ties, which plain voting with an even $$k$$ (or more than two classes) can produce.

## k is a capacity knob

With $$k = 1$$, every training point is its own nearest neighbour, so the training error is zero whatever the data (unless identical inputs carry different labels). The decision boundary follows every noisy point and draws small islands around mislabelled ones: high variance. With $$k = n$$, every query gets the same answer, the overall majority class: maximal bias. In between, larger $$k$$ averages over a wider neighbourhood and gives smoother boundaries. A useful rule of thumb: the fit behaves as if it had about $$n/k$$ parameters (one per "neighbourhood"), so increasing $$k$$ lowers capacity.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"k":5,"metric":"euclidean","regions":true,"layout":"blobs"}'></div>
<figcaption>Figure 1. Try it: click anywhere to classify that point by a vote of its k nearest neighbours (lines). With k = 1 the coloured decision regions are jagged islands around single points (high variance); slide k up to 15 and they become smooth (higher bias). Change the distance measure and the regions change shape too.</figcaption>
</figure>

### The bias-variance trade-off in one formula

kNN regression makes the trade-off of [[Overfitting and Generalization]] explicit. Let $$y_i = f(x_i) + \varepsilon_i$$ with independent noise of variance $$\sigma^2$$, and treat the training inputs as fixed. The prediction at $$x$$ averages $$k$$ noisy targets, so

$$
\operatorname{Var}[\hat f(x)] = \frac{1}{k^2} \sum_{i \in N_k(x)} \operatorname{Var}[\varepsilon_i] = \frac{1}{k^2} \cdot k \sigma^2 = \frac{\sigma^2}{k},
$$

$$
\text{bias}(x) = \mathbb{E}[\hat f(x)] - f(x) = \frac{1}{k} \sum_{i \in N_k(x)} f(x_i) - f(x) .
$$

The variance falls as $$1/k$$. The bias grows with $$k$$ because the $$k$$-th neighbour is farther away, so the average includes values of $$f$$ from places where it differs from $$f(x)$$. With $$k = 1$$ the variance is $$\sigma^2$$, as large as the noise itself. The best $$k$$ balances the two, and like every capacity setting it is chosen on validation data, typically by cross-validation over a grid such as $$k \in \{1, 3, 5, 11, 21, 51\}$$ ([[Train, Validation and Test Sets|Cross-Validation]]). Odd values avoid ties in two-class problems.

### How good can it get?

First, the limit that no classifier can beat. Suppose that at some input $$x$$, 90% of cases are blue and 10% are orange. The best possible classifier always answers blue here, and it is still wrong 10% of the time. This unavoidable error is called the **Bayes error**.

Now take 1-NN with a very large training set. The nearest neighbour is almost at $$x$$, so its label is like a fresh random draw from the same mix: blue 90% of the time, orange 10%. 1-NN copies that label, and it is wrong when the copied label and the true label differ. That happens with probability $$0.9 \times 0.1 + 0.1 \times 0.9 = 0.18$$, a little less than twice 10%.

This holds in general. A classic result of Cover and Hart (1967) says that, as the training set grows, the 1-NN error rate ends up at most **twice** the Bayes error.

Using more neighbours closes the remaining gap. If $$k$$ grows with $$n$$ while $$k/n \to 0$$, the neighbourhood both shrinks (bias goes to 0) and holds more points (variance goes to 0), so kNN converges to the Bayes-optimal classifier.

kNN needs almost no assumptions for this. But these guarantees are about unlimited data; how much data they need depends on the dimension, which is a problem in high dimensions.

## The distance is the model

kNN has no weights to learn; everything it knows about similarity is in the distance function. So the choice of [[Distance Measures|distance]] and of feature representation is the modelling decision.

**Scale the features.** With raw features, the one with the largest numerical range dominates the Euclidean distance. Income in dollars (differences of thousands) drowns out age in years (differences of tens), so "nearest" means "similar income", whatever else differs. Standardize each feature to mean 0 and variance 1 first, using statistics computed on the training data only. Trees do not care about scale; kNN cares about nothing else.

**Pick the geometry.** Euclidean distance compares positions; [[Cosine Similarity|cosine distance]] compares only directions and ignores length, which is usually right for text and for learned [[Embeddings]] (a long document and a short one on the same topic should be neighbours). Changing the metric in Figure 1 changes the regions.

**Irrelevant features hurt.** Every feature contributes to the distance whether or not it predicts the label. Add 20 pure-noise features and the true signal is a small part of each distance, so the neighbours become nearly random. Feature selection, or learning a representation in which distance means something, is what makes kNN work in practice.

Figure 2 shows what raw pixels give you. Each CIFAR-10 image is placed so that images close on the page are close in L2 distance between their pixel values. The neighbourhoods follow overall colour and background (blue skies, green grass, dark scenes), not the object class, so a pixel-space kNN classifier mostly votes on background.

<figure class="nb-fig">
<img src="/assets/img/notebook/k-nearest-neighbors-cifar10-pixel-tsne.jpg" alt="Several hundred small CIFAR-10 thumbnails (cars, trucks, ships, planes, horses, dogs, cats, birds, frogs) arranged in a two-dimensional cloud on a black background. Images with similar colours sit together: bright and sky-blue images in one area, green outdoor scenes in another, dark images in another, with different object classes mixed within each area." width="640" loading="lazy">
<figcaption>Figure 2. CIFAR-10 images embedded in two dimensions with t-SNE so that nearby images are close in L2 pixel distance. Look within any small patch: it mixes cars, animals and planes that share a colour scheme or background, which is exactly what a kNN classifier on raw pixels would treat as "similar".
<span class="nb-credit">Source: Andrej Karpathy, <a href="https://cs231n.github.io/classification/">CS231n: Image Classification</a>, "k-Nearest Neighbor Classifier". MIT.</span></figcaption>
</figure>

### The curse of dimensionality

In high dimensions, neighbourhoods stop being local. Take points spread uniformly in a square with side 1, and ask how big a smaller square must be to hold 1% of them. It needs 1% of the area, so its side is 0.1, because $$0.1 \times 0.1 = 0.01$$. A query's neighbours then lie within a tenth of the range of each feature.

In a cube the side must be 0.22, because $$0.22^3 \approx 0.01$$. In $$d$$ dimensions, holding a fraction $$r$$ of the data takes a side of $$r^{1/d}$$. For $$r = 0.01$$:

| Dimensions $$d$$ | Side needed to hold 1% of the data |
| --- | --- |
| 2 | 0.10 |
| 3 | 0.22 |
| 10 | 0.63 |
| 100 | 0.95 |

In 100 dimensions, the "neighbourhood" of the 1% nearest points spans most of the range of every feature, so the bias term above is no longer small.

Distances also **concentrate**: they become nearly equal. With 1,000 uniform points and a random query, the ratio of the farthest to the nearest distance is about 70 in $$d = 2$$, 3.7 in $$d = 10$$, 1.4 in $$d = 100$$ and 1.1 in $$d = 1000$$ (the median over many simulated draws). When the nearest point is barely nearer than the farthest, "nearest" carries little information.

The reason is averaging. The squared distance adds up $$d$$ independent terms, one per feature. Its mean grows like $$d$$, but its spread grows only like $$\sqrt d$$, because large and small terms partly cancel. For two random points in the unit cube, the spread of the squared distance is 37% of its mean in $$d = 10$$, 12% in $$d = 100$$ and 4% in $$d = 1000$$.

Real data escape the curse when they lie near a low-dimensional structure. Images have millions of pixels but natural images occupy a tiny, structured part of that space. This is why kNN on raw pixels is weak (the CS231n notes show it on CIFAR-10) while kNN on the [[Embeddings]] of a good network is strong: the network maps inputs to a space where distance tracks meaning.

## Cost and approximate search

Training costs nothing; prediction costs a lot. Brute force computes $$n$$ distances in $$d$$ dimensions, $$O(nd)$$ per query, and must store all $$n$$ points. A million 768-dimensional embeddings in float32 take $$10^6 \times 768 \times 4$$ bytes $$\approx 3.1$$ GB, and one query takes 768 million multiply-adds. Fine for one query on a GPU, too slow for thousands of queries per second.

Exact speedups exist for low dimensions: **k-d trees** and ball trees prune whole regions that cannot contain a closer point, giving roughly logarithmic query time for $$d$$ up to about 10 to 20; beyond that the pruning fails (the curse again) and they degrade to brute force. For high-dimensional vectors, practice uses **approximate nearest-neighbour** (ANN) search, which returns most of the true neighbours much faster:

- **Inverted file (IVF)**: cluster the database with [[k-Means Clustering|k-means]]; at query time, search only the points in the few clusters whose centres are nearest to the query.
- **Product quantization**: compress each vector into a short code by quantizing chunks of it against small codebooks (k-means again), so distances can be approximated from table lookups and the whole database fits in memory.
- **Graph indexes (HNSW)**: link each point to some of its neighbours, and answer a query by greedily walking the graph toward it.

Libraries such as FAISS implement these; vector databases are built on them. This is how [[Retrieval-Augmented Generation]] finds the passages most similar to a question among millions: a kNN query with cosine similarity over embeddings. The trade-off is measured as **recall@k**, the fraction of the true $$k$$ nearest neighbours the index returns, against queries per second.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Training pairs $$(x, y)$$ are $$(1, 2), (4, 6), (6, 8), (7, 9), (10, 20)$$. What does kNN regression predict at $$x = 4.6$$ with $$k = 1$$ and with $$k = 3$$?</summary>

Distances are $$3.6, 0.6, 1.4, 2.4, 5.4$$. With $$k = 1$$ the nearest point is $$x = 4$$, so predict $$6$$. With $$k = 3$$ the neighbours are $$x = 4, 6, 7$$, so predict $$(6 + 8 + 9)/3 = 7.67$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">1-NN has zero training error on almost any dataset. Why does that tell you nothing about how well it will do on new points?</summary>

Every training point is its own nearest neighbour, so 1-NN simply looks up the stored label: zero training error is guaranteed, not earned. It also copies every noisy or mislabelled point, which is high variance, so its error must be measured on held-out data (see [k is a capacity knob](#k-is-a-capacity-knob)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With noise variance $$\sigma^2 = 4$$, how large must $$k$$ be for the variance of the kNN regression prediction to be at most 0.25, and what do you pay for it?</summary>

The variance is $$\sigma^2/k$$, so $$4/k \le 0.25$$ gives $$k \ge 16$$. The price is bias: the 16th neighbour is farther away, so the average includes values of $$f$$ from places where it differs from $$f(x)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Adding more features can only help kNN, since it gives the distance more information." Is this right?</summary>

No. Every feature adds to the distance whether or not it predicts the label, so irrelevant features drown the useful ones and make the neighbours nearly random. In high dimensions distances also concentrate, so the nearest point is barely nearer than the farthest (see [The curse of dimensionality](#the-curse-of-dimensionality)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You want exact nearest-neighbour search over 10 million 512-dimensional float32 embeddings. How much memory do the vectors take, and why do vector databases not search them by brute force?</summary>

$$10^7 \times 512 \times 4$$ bytes $$\approx 20.5$$ GB, and each query costs about 5 billion multiply-adds. Approximate search (IVF clusters, product quantization codes, HNSW graphs) returns most of the true neighbours for a small fraction of that work and memory.

</details>

## Learn more

- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): nearest neighbour and kNN classifiers, with validation for choosing $$k$$.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 2, section 2.2.3 (the classification setting, K-nearest neighbors).
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), ch. 13 "Prototype Methods and Nearest-Neighbors".
