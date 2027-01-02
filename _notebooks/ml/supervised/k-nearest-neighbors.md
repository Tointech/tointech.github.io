---
title: k-Nearest Neighbors
updated: 2027-01-02
order: 4
tags: [supervised, geometry]
aliases: [kNN]
parents: [Distance Measures]
---
> **Why it matters.** k-nearest neighbours (kNN) needs no training at all. To predict for a new case, it looks up the $$k$$ most similar cases it has stored and copies their answer. It is a good first method to compare a complicated model with. The same search for the closest items finds relevant documents or similar images in large collections, where each item is stored as a vector ([[Embeddings]]). And its one setting, $$k$$, shows clearly how a model can follow the data too closely or not closely enough.

**Builds on:** [[Distance Measures]] · [[Euclidean Distance]] · [[Cosine Similarity]] · [[Overfitting and Generalization]]<br>**Leads to:** [[k-Means Clustering]] · [[Embeddings]]
{: .nb-path}

## Predict what your neighbours say

To guess the price of a flat, look at the flats most like it (same district, similar size) and take their average price. To guess whether an email is spam, find the most similar emails you have already labelled and go with the majority. That is the whole **k-nearest-neighbours** rule:

1. Describe every case by a list of numbers, its features, so that each case is a point. Take the new case $$x$$, called the **query**, and compute its distance to each of the $$n$$ stored training points $$x_1, \dots, x_n$$.
2. Keep the $$k$$ closest ones. Call this set $$N_k(x)$$, the neighbourhood of $$x$$.
3. To predict a class (classification), take the label that occurs most often in $$N_k(x)$$. To predict a number (regression), take the average of the neighbours' known values $$y_i$$, where $$i$$ runs over the $$k$$ neighbours. The prediction is written $$\hat f(x)$$:

$$
\hat f(x) = \frac{1}{k} \sum_{i \in N_k(x)} y_i .
$$

There is no training phase: the "model" is the training set itself. This is why kNN has three names in books: **instance-based** (it keeps the examples), **lazy** (all work waits until a query arrives) and **non-parametric** (there is no fixed list of weights to learn).

The vote also gives a probability. If 4 of 5 neighbours are spam, estimate the probability of spam as $$4/5 = 0.8$$. In general, the estimate for class $$c$$ is the fraction of neighbours with that label, $$\hat p(c \mid x) = \frac{1}{k} \sum_{i \in N_k(x)} [y_i = c]$$, where the bracket is 1 if $$y_i = c$$ and 0 if not. The majority vote picks the class with the highest estimate.

## Classifying one point by hand

Classify the query $$q = (2, 2)$$ with five labelled points. Use the straight-line ([[Euclidean Distance|Euclidean]]) distance: for the point $$(4, 3)$$ the differences are 2 and 1, so the distance is $$\sqrt{2^2 + 1^2} = \sqrt 5$$.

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

The answer changes twice as $$k$$ grows, so the choice of $$k$$ matters.

A common refinement lets closer neighbours count more: each vote counts as 1 divided by its distance to the query. With $$k = 5$$, the three orange points give $$1/1 + 1/2.236 + 1/3 = 1.78$$ and the two blue ones $$1/1.414 + 1/1.414 = 1.41$$, so the answer is still orange. With $$k = 3$$, orange has only the point at distance 1 and gets 1, against 1.41 for blue, so it is still blue. Weighting also settles most ties. In a plain vote, a tie is possible when $$k$$ is even, such as 2 against 2, or when there are more than two classes.

## k is a capacity knob

The **capacity** of a model is how complicated a pattern it can follow ([[Overfitting and Generalization]]). In kNN, $$k$$ sets it.

- **With $$k = 1$$ the capacity is highest.** Classify a training point itself: its nearest neighbour is that same point, at distance 0. So there are no errors on the training set (unless identical inputs carry different labels). But a single wrongly labelled point gives wrong answers to all queries near it, and another training sample would give a quite different map. This is **high variance**.
- **With $$k = n$$ it is lowest.** Every query gets the same $$n$$ neighbours and so the same answer, the most common class overall. The prediction ignores the input completely. This is **high bias**.

Between these extremes, a larger $$k$$ averages over a wider neighbourhood, and the border between the classes becomes smoother. A rule of thumb is that kNN behaves as if it had about $$n/k$$ parameters. If 100 points were split into separate groups of $$k = 5$$, there would be 20 groups, each with one average to estimate. With $$k = 20$$ there would be only 5.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"k":5,"metric":"euclidean","regions":true,"layout":"blobs"}'></div>
<figcaption>Figure 1. Try it: click anywhere to classify that point by a vote of its k nearest neighbours (lines). With k = 1 the coloured decision regions are jagged islands around single points (high variance); slide k up to 15 and they become smooth (higher bias). Change the way distance is measured and the regions change shape too.</figcaption>
</figure>

### The bias-variance trade-off in one formula

For kNN regression the two kinds of error can be written down. Suppose there is a true function $$f$$, and each training value is the true one plus a random error, $$y_i = f(x_i) + \varepsilon_i$$. The errors $$\varepsilon_i$$ (the noise) are independent, with mean 0 and variance $$\sigma^2$$. Imagine measuring the values $$y_i$$ again and again at the same inputs $$x_i$$, and making the kNN prediction $$\hat f(x)$$ each time.

The **variance** says how much the prediction jumps from one repetition to the next. The **bias** says how far its average, written $$\mathbb{E}[\hat f(x)]$$, is from the truth $$f(x)$$. The prediction is $$\frac{1}{k}$$ times a sum of $$k$$ values. A factor $$\frac1k$$ multiplies the variance by $$\frac{1}{k^2}$$, and the variances of independent errors add up. In the average, the errors $$\varepsilon_i$$ disappear because their mean is 0:

$$
\operatorname{Var}[\hat f(x)] = \frac{1}{k^2} \sum_{i \in N_k(x)} \operatorname{Var}[\varepsilon_i] = \frac{1}{k^2} \cdot k \sigma^2 = \frac{\sigma^2}{k},
$$

$$
\text{bias}(x) = \mathbb{E}[\hat f(x)] - f(x) = \frac{1}{k} \sum_{i \in N_k(x)} f(x_i) - f(x) .
$$

With $$k = 1$$ the variance is $$\sigma^2$$, as large as the noise itself. With $$k = 10$$ it is ten times smaller. The bias usually grows with $$k$$, because the extra neighbours are farther away and the average then includes values of $$f$$ from places where it differs from $$f(x)$$.

The best $$k$$ balances the two. We cannot compute it from these formulas, because we know neither $$f$$ nor $$\sigma$$. Instead, try several values, for example 1, 3, 5, 11, 21 and 51, and keep the one with the smallest error on examples not used as neighbours. [[Train, Validation and Test Sets|Cross-validation]] does this by setting aside a different part of the data in turn. Odd values of $$k$$ avoid ties when there are two classes.

### How good can it get?

First, the limit that no classifier can beat. Suppose that at some input $$x$$, 90% of cases are blue and 10% are orange. The best possible classifier always answers blue here, and it is still wrong 10% of the time. This unavoidable error is called the **Bayes error**.

Now take 1-NN (kNN with $$k = 1$$) with a very large training set. The nearest neighbour is almost at $$x$$, so its label is blue 90% of the time and orange 10% of the time, just like the label of the query itself. 1-NN copies the neighbour's label, and it is wrong when the two labels differ. Either the neighbour is blue and the query orange, with probability $$0.9 \times 0.1 = 0.09$$, or the other way round, again 0.09. Together that is 0.18, a little less than twice the unavoidable 0.10.

Something similar holds for any mix. A classic result of Cover and Hart (1967) says that, as the training set grows, the 1-NN error rate ends up at most **twice** the Bayes error.

Using more neighbours closes the remaining gap. Let $$k$$ grow with the number of training points $$n$$, but more slowly, for example $$k = \sqrt n$$: 10 neighbours out of 100 points, 1,000 out of a million. The average then runs over more and more points, so the variance goes to 0. At the same time the neighbours are a smaller and smaller share of all points ($$k/n$$ goes to 0), so they lie ever closer to $$x$$ and the bias goes to 0 too. The error rate of kNN then approaches the Bayes error.

This holds for almost any kind of data. But it is a statement about unlimited data. How much data is needed in practice depends strongly on the number of features, as the section on the curse of dimensionality shows.

## The distance is the model

kNN has no weights to learn. Which cases count as "similar" is decided only by the features you give it and by the [[Distance Measures|distance]] you choose. These are the choices that decide how well it predicts.

**Scale the features.** With raw numbers, the feature with the largest range decides almost alone. Compare two people who differ by 1,000 dollars in income and by 40 years in age. Their distance is $$\sqrt{1000^2 + 40^2} = 1000.8$$, so the 40 years hardly count, and "nearest" means "similar income". To avoid this, standardize each feature first: subtract its mean and divide by its standard deviation, so that every feature has mean 0 and variance 1. Compute the mean and the standard deviation on the training data only, because the test data must stay unseen.

**Pick the distance.** Euclidean distance compares positions. [[Cosine Similarity|Cosine distance]] compares only the directions of two vectors and ignores their lengths. It usually suits text. If a document is described by its word counts, a long and a short document on the same topic have vectors of very different lengths but similar directions, and they should be neighbours. It is also the usual choice for [[Embeddings]], vectors that a neural network computes for words, texts or images.

**Irrelevant features hurt.** Every feature adds to the distance, whether or not it has anything to do with the label. Suppose one standardized feature predicts the label, and you add 20 standardized features that are pure noise. On average each of the 21 contributes the same to the squared distance, so the useful one accounts for only $$1/21$$, about 5%. The neighbours are then chosen almost at random. So use only features that are related to the label, or let a model compute features in which cases with the same label lie close together.

Figure 2 shows what happens when the features are the raw pixel values of an image. The images come from CIFAR-10, a dataset of small photos in ten classes. They are placed so that images close together on the page have a small L2 (Euclidean) distance between their pixel values. Neighbours share their overall colour and background (blue sky, green grass, dark scenes), but often not the object shown. So a kNN classifier on raw pixels mostly votes on the background.

<figure class="nb-fig">
<img src="/assets/img/notebook/k-nearest-neighbors-cifar10-pixel-tsne.jpg" alt="Several hundred small CIFAR-10 thumbnails (cars, trucks, ships, planes, horses, dogs, cats, birds, frogs) arranged in a two-dimensional cloud on a black background. Images with similar colours sit together: bright and sky-blue images in one area, green outdoor scenes in another, dark images in another, with different object classes mixed within each area." width="640" loading="lazy">
<figcaption>Figure 2. CIFAR-10 images arranged on a page with t-SNE, a method that places points in two dimensions so that close neighbours stay close, here by L2 pixel distance. Look within any small patch: it mixes cars, animals and planes that share a colour scheme or background, which is exactly what a kNN classifier on raw pixels would treat as "similar".
<span class="nb-credit">Source: Andrej Karpathy, <a href="https://cs231n.github.io/classification/">CS231n: Image Classification</a>, "k-Nearest Neighbor Classifier". MIT.</span></figcaption>
</figure>

### The curse of dimensionality

The number of features is also called the number of **dimensions**, $$d$$. When $$d$$ is large, even the nearest points are far away. Start with $$d = 2$$: points spread evenly over a square with side 1. How big must a smaller square be to hold 1% of them? It needs 1% of the area, so its side is 0.1, because $$0.1 \times 0.1 = 0.01$$. The neighbours inside it then differ from each other by at most a tenth of the range of each feature.

In a cube ($$d = 3$$) the side must be 0.22, because $$0.22^3 \approx 0.01$$. In $$d$$ dimensions the volume is the side multiplied by itself $$d$$ times. So to hold a fraction $$r$$ of the data, the side must be the $$d$$-th root of $$r$$, written $$r^{1/d}$$. For 1%, $$r = 0.01$$:

| Dimensions $$d$$ | Side needed to hold 1% of the data |
| --- | --- |
| 2 | 0.10 |
| 3 | 0.22 |
| 10 | 0.63 |
| 100 | 0.95 |

In 100 dimensions, a box with 1% of the points covers 95% of the range of every feature. The "neighbours" in it can be very different from the query, so the average over them has a large bias.

Distances also **concentrate**: they become nearly equal. Spread 1,000 points evenly at random, pick a random query, and divide its largest distance to a point by its smallest. This ratio is about 70 in $$d = 2$$, 3.7 in $$d = 10$$, 1.4 in $$d = 100$$ and 1.1 in $$d = 1000$$ (the median over many simulated draws). At 1.1, the farthest point is only 10% farther away than the nearest one. Being "nearest" then says almost nothing about being similar.

The reason is averaging. The squared distance adds up $$d$$ independent terms, one per feature. Its mean grows in proportion to $$d$$. Its typical deviation from the mean (the standard deviation) grows only in proportion to $$\sqrt d$$, because large and small terms partly cancel. So relative to the mean, the deviation shrinks as $$d$$ grows. For two random points in a cube of side 1, it is 37% of the mean in $$d = 10$$, 12% in $$d = 100$$ and 4% in $$d = 1000$$.

These numbers are for points that fill the whole space evenly. Real data do not. A photo can have millions of pixels, but almost every random choice of pixel values looks like noise, not like a photo, so real photos fill only a tiny part of the space. A neural network can describe such an image by a much shorter vector, its [[Embeddings|embedding]], in which images with similar content lie close together. This is why kNN does poorly on raw pixels (the CS231n notes show it on CIFAR-10) and much better on the embeddings of a well-trained network.

## Cost and approximate search

Training costs nothing, but every prediction is expensive. The direct way, called brute force, computes the distance to all $$n$$ points. Each distance takes about $$d$$ multiplications and additions, so a query costs about $$n \cdot d$$ of them, and all $$n$$ points must be stored. Take a million embeddings with 768 numbers each. In float32 every number takes 4 bytes, which makes $$10^6 \times 768 \times 4$$ bytes $$\approx 3.1$$ GB. One query takes $$10^6 \times 768$$, or 768 million, multiply-adds. A GPU does that quickly for a single query, but a service with thousands of queries per second needs thousands of times as much.

**When $$d$$ is small**, the search can skip most points and still be exact. A **k-d tree** or a ball tree divides the space into nested regions in advance. If a whole region is farther away than the best point found so far, nothing inside it needs to be checked. Up to about 10 to 20 dimensions the query time then grows only like the logarithm of $$n$$: doubling the data adds about one more step. In higher dimensions all distances are similar, so hardly any region can be skipped, and the search is no faster than brute force.

**When $$d$$ is large**, one uses **approximate nearest-neighbour** (ANN) search. It finds most of the true neighbours, not always all, in a small part of the time. Three common ways:

- **Inverted file (IVF)**: first divide the stored points into groups of nearby points with [[k-Means Clustering|k-means]], a method that finds such groups and their centres. For a query, search only the few groups whose centres are closest to it.
- **Product quantization**: store a rough version of each vector. Cut it into short chunks, and replace each chunk by the number of the most similar entry in a small list of typical chunks (a codebook). For example, cut 768 numbers into 96 chunks of 8 and use lists of 256 entries. Each entry number fits in 1 byte, so a vector takes 96 bytes instead of $$768 \times 4 = 3072$$, 32 times less. Distances are then estimated from precomputed tables.
- **Graph indexes**, such as HNSW (hierarchical navigable small world): link each point to some of its neighbours. For a query, start at some point and keep moving to whichever linked point is closest to the query.

The library FAISS offers all three, and vector databases, which store embeddings and search them, rely on methods like these. This is how [[Retrieval-Augmented Generation]] finds the passages most similar to a question among millions, to give them to a language model: it is a kNN query over embeddings, often with cosine similarity. How good an approximate search is, is measured by **recall@k**: the fraction of the true $$k$$ nearest neighbours that it returns. If it finds 9 of the true 10, recall@10 is 0.9. Searching more groups or more links raises the recall but allows fewer queries per second.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Training pairs $$(x, y)$$ are $$(1, 2), (4, 6), (6, 8), (7, 9), (10, 20)$$. What does kNN regression predict at $$x = 4.6$$ with $$k = 1$$ and with $$k = 3$$?</summary>

The distances from $$4.6$$ to the inputs $$1, 4, 6, 7, 10$$ are $$3.6, 0.6, 1.4, 2.4, 5.4$$. With $$k = 1$$ the nearest input is $$x = 4$$, so predict its value $$y = 6$$. With $$k = 3$$ the three nearest are $$x = 4, 6, 7$$ with values $$6, 8, 9$$, so predict their average $$(6 + 8 + 9)/3 = 7.67$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">1-NN has zero training error on almost any dataset. Why does that tell you nothing about how well it will do on new points?</summary>

Every training point is its own nearest neighbour, so for a training point 1-NN looks up the label it has stored. It would get zero training error even if all labels were random. On new points it copies the label of a single neighbour, including any wrong label, so its error there can be high. That error must be measured on data that are not among the stored points (see [k is a capacity knob](#k-is-a-capacity-knob)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With noise variance $$\sigma^2 = 4$$, how large must $$k$$ be for the variance of the kNN regression prediction to be at most 0.25, and what do you pay for it?</summary>

The variance is $$\sigma^2/k$$, so $$4/k \le 0.25$$ gives $$k \ge 16$$. The price is usually more bias: the 16th neighbour is farther from the query $$x$$ than the first, so the average includes values of the true function $$f$$ from places where it differs from $$f(x)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Adding more features can only help kNN, since it gives the distance more information." Is this right?</summary>

No. Every feature adds to the distance whether or not it predicts the label, so irrelevant features drown the useful ones and make the neighbours nearly random. In high dimensions distances also concentrate, so the nearest point is barely nearer than the farthest (see [The curse of dimensionality](#the-curse-of-dimensionality)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You want exact nearest-neighbour search over 10 million 512-dimensional float32 embeddings. How much memory do the vectors take, and why do vector databases not search them by brute force?</summary>

Each float32 number takes 4 bytes, so the vectors take $$10^7 \times 512 \times 4$$ bytes $$\approx 20.5$$ GB. A brute-force query computes 10 million distances with 512 multiply-adds each, about 5 billion in total. Approximate search returns most of the true neighbours for a small fraction of that work: IVF searches only a few groups, and HNSW follows links instead of checking every point. Product quantization saves memory too, because it stores short codes instead of the full vectors.

</details>

## Learn more

- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): nearest neighbour and kNN classifiers, with validation for choosing $$k$$.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 2, section 2.2.3 (the classification setting, K-nearest neighbors).
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), ch. 13 "Prototype Methods and Nearest-Neighbors".
