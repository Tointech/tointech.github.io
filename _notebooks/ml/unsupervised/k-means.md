---
title: k-Means Clustering
updated: 2026-12-27
order: 1
tags: [unsupervised, clustering]
aliases: [k-Means]
parents: [Distance Measures]
---

> **Why it matters.** k-means is the go-to way to group unlabelled points: pick $$k$$ centres, assign each point to its nearest centre, move each centre to the mean of its points, repeat. It is also the basis of vector quantization (codebooks for compression and tokenizing images or audio).

**Builds on:** [[Distance Measures]] · [[Euclidean Distance]] · [[Expectation and Variance]] · [[What Is Machine Learning]]<br>**Leads to:** [[Gaussian Mixture Models and EM]] · [[Principal Component Analysis]]
{: .nb-path}

## Grouping points without labels

You have the coordinates of 10,000 customers' purchases, or the embeddings of a million images, and no labels. A first question is: do the points fall into groups? **k-means** answers with $$k$$ groups, each summarized by a single **centre**, its mean. Every point belongs to the group whose centre is nearest.

Write the data as $$x_1, \dots, x_n \in \mathbb{R}^d$$, the centres as $$\mu_1, \dots, \mu_k$$, and the assignment of point $$i$$ as $$c(i) \in \{1, \dots, k\}$$. k-means minimizes the total squared [[Euclidean Distance]] from each point to its centre:

$$
J(c, \mu) = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2 .
$$

$$J$$ is also called the within-cluster sum of squares or **distortion**. Read it as a compression cost: if every point is replaced by its centre, $$J$$ is the total squared error of that reconstruction. This view returns below, in vector quantization and in the comparison with [[Principal Component Analysis]].

## Lloyd's algorithm

Minimizing $$J$$ over assignments and centres jointly is hard: finding the global optimum is NP-hard in general. But minimizing over one while the other is fixed is easy, so alternate. **Lloyd's algorithm**:

1. **Initialize** $$k$$ centres (for example $$k$$ random data points).
2. **Assignment step**: give each point to its nearest centre, $$c(i) = \arg\min_j \lVert x_i - \mu_j \rVert^2$$.
3. **Update step**: move each centre to the mean of its points, $$\mu_j = \frac{1}{n_j} \sum_{i : c(i) = j} x_i$$, where $$n_j$$ is the number of points assigned to $$j$$. If no point chose $$j$$, this mean does not exist; the usual fix, also in scikit-learn, is to move that centre onto the point farthest from its own centre.
4. Repeat 2 and 3 until the assignments stop changing.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kmeans" data-config='{"k":4,"seed":1}'></div>
<figcaption>Figure 1. Try it: press Step to run one assign-then-update iteration of Lloyd's algorithm and watch the centres move (dashed trails) while the objective J never goes up; Run iterates until the assignments stop changing. Then press New random init a few times: some starts put two centres in one blob and converge to a clearly worse J, a local optimum. k-means++ initialization makes such starts rarer.</figcaption>
</figure>

The assignment step splits space into **Voronoi cells**: the cell of centre $$j$$ is the set of points closer to $$\mu_j$$ than to any other centre. The boundary between two cells is the hyperplane halfway between their centres and perpendicular to the segment joining them, so k-means clusters are always convex polytopes.

### Why each step can only lower J

**Assignment step.** With the centres fixed, $$J$$ is a sum of independent terms, one per point, and each term is minimized by choosing the nearest centre. No term increases, so neither does $$J$$.

**Update step.** With the assignments fixed, each centre matters only to its own cluster, and the point with the smallest total squared distance to the members of a cluster is their mean. So moving the centre there cannot increase $$J$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Proof that the mean is the best centre</summary>

With the assignments fixed, $$J$$ splits into one sum per cluster, and each cluster's centre affects only its own sum. For a cluster with points $$x_1, \dots, x_m$$ and mean $$\bar x$$, add and subtract $$\bar x$$:

$$
\sum_{i=1}^m \lVert x_i - \mu \rVert^2 = \sum_{i=1}^m \lVert (x_i - \bar x) + (\bar x - \mu) \rVert^2
$$

$$
= \sum_{i=1}^m \lVert x_i - \bar x \rVert^2 + 2 (\bar x - \mu)^\top \sum_{i=1}^m (x_i - \bar x) + m \lVert \bar x - \mu \rVert^2
$$

$$
= \sum_{i=1}^m \lVert x_i - \bar x \rVert^2 + m \lVert \bar x - \mu \rVert^2 ,
$$

because the deviations from the mean sum to zero. The first term does not depend on $$\mu$$ and the second is minimized, at zero, by $$\mu = \bar x$$. So the mean is the best centre, and moving there cannot increase $$J$$. (This is the same identity behind "the mean minimizes squared error" in [[Expectation and Variance]]. With absolute distances the best centre would be the median instead, which gives k-medians.)

</details>

**Convergence.** $$J$$ never increases, and there are only finitely many ways to assign $$n$$ points to $$k$$ clusters. Once an assignment repeats, the algorithm has stopped. So Lloyd's algorithm always terminates, usually in a few dozen iterations. But what it reaches is a **local optimum**: no single step can improve it, yet a different start might reach a much better $$J$$ (Figure 1).

Each iteration costs $$O(nkd)$$: the distance from every point to every centre. For very large datasets, **mini-batch k-means** updates the centres from small random batches, in the spirit of [[Stochastic Gradient Descent]].

## One iteration on six points

Six points on a line, $$x = (1, 2, 4, 7, 8, 10)$$, $$k = 2$$, with initial centres $$\mu = (1, 4)$$.

**Assign.** Point 2 is 1 from $$\mu_1$$ and 2 from $$\mu_2$$, so it joins cluster 1. Point 4 is at $$\mu_2$$. Points 7, 8, 10 are all closer to 4 than to 1. Clusters: $$\{1, 2\}$$ and $$\{4, 7, 8, 10\}$$. The objective with the old centres is $$0 + 1 + 0 + 9 + 16 + 36 = 62$$.

**Update.** $$\mu_1 = (1 + 2)/2 = 1.5$$ and $$\mu_2 = (4 + 7 + 8 + 10)/4 = 7.25$$. Now $$J = 0.25 + 0.25 + 10.5625 + 0.0625 + 0.5625 + 7.5625 = 19.25$$.

**Second iteration.** Point 4 is now 2.5 from $$\mu_1$$ and 3.25 from $$\mu_2$$, so it switches to cluster 1: $$\{1, 2, 4\}$$ and $$\{7, 8, 10\}$$. With the old centres $$J = 14.94$$; after the update, $$\mu = (2.33, 8.33)$$ and $$J = 9.33$$. A third assignment step changes nothing, so the algorithm stops. The sequence $$62 \to 19.25 \to 14.94 \to 9.33$$ falls at every half-step, as the proof promised.

## Initialization: k-means++

Because the result depends on the start, how you start matters. Picking $$k$$ random data points often puts two centres in one true cluster and none in another; Lloyd's algorithm cannot fix that, since a centre only moves to the mean of points already near it.

**k-means++** spreads the initial centres out:

1. Choose the first centre uniformly at random among the data points.
2. For every point, compute $$D(x)$$, the distance to the nearest centre chosen so far.
3. Choose the next centre at random, with probability proportional to $$D(x)^2$$.
4. Repeat until there are $$k$$ centres, then run Lloyd's algorithm.

Points far from all current centres, likely in an uncovered cluster, are much more likely to be chosen. Arthur and Vassilvitskii (2007) proved that this initialization alone gives an expected $$J$$ within a factor $$O(\log k)$$ of the optimum. In practice one also runs several initializations and keeps the one with the lowest final $$J$$.

## Choosing k

$$J$$ cannot choose $$k$$ by itself: more centres always fit better, and $$k = n$$ gives $$J = 0$$. Common heuristics:

- **Elbow plot.** Plot the best $$J$$ against $$k$$. It drops steeply while new centres split real clusters, then flattens when they only split clusters in half. The bend ("elbow") is a candidate $$k$$. Often there is no clear elbow, which is itself a sign that the data are not made of well-separated round clusters.
- **Silhouette.** For point $$i$$, let $$a(i)$$ be its mean distance to the other points of its own cluster and $$b(i)$$ its mean distance to the points of the nearest other cluster. Its silhouette is
  $$s(i) = \frac{b(i) - a(i)}{\max\big(a(i), b(i)\big)} \in [-1, 1]$$,
  near 1 when the point sits well inside its cluster and negative when it would fit better elsewhere. Pick the $$k$$ with the highest average silhouette.
- **The use.** Often $$k$$ is set by what the clusters are for: 16 colours for a palette, a codebook size that fits a memory budget, segments a marketing team can act on.

Figure 2 runs k-means, the elbow plot, the silhouette and both initializations on real measurements, where the "true" groups are known but never shown to the algorithm.

<figure class="nb-fig">
<img src="/assets/img/notebook/k-means-penguins.png" alt="Three panels on 342 Palmer penguins clustered by four standardized measurements. a: the penguins plotted by bill length (x) and bill depth (y), coloured by k-means cluster (orange, pink, green) with marker shapes for the true species (circle Adelie, triangle Chinstrap, square Gentoo) and black crosses at the three cluster centres; the green cluster is exactly the Gentoo squares, the orange cluster is mostly Adelie circles, and the pink cluster holds the Chinstrap triangles plus a group of Adelie circles with longer bills. b: distortion J (blue, left axis) falling from 1368 at k = 1 to 566 at k = 2, 379 at k = 3 and 149 at k = 10, with the mean silhouette (red, right axis) highest at k = 2 (0.53) and falling to 0.28 at k = 10. c: cumulative distributions of the final J from 300 single runs at k = 8; k-means++ starts (blue) all finish below 200, random starts (red) spread up to about 275 with long flat steps." loading="lazy">
<figcaption>Figure 2. k-means on 342 penguins; the species labels are used only for the colours. (a) With k = 3 the clusters nearly match the three species: 92% of the penguins are in the cluster of their own species. (b) Choosing k: the elbow curve flattens without a sharp bend, and the silhouette prefers 2 clusters, not the 3 real species. (c) How the start matters at k = 8: k-means++ ends near the best result more often than random starts, and its worst run is much better. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## What k-means assumes

Minimizing squared Euclidean distance to a single centre builds in assumptions:

- **Round clusters of similar size.** Cells are split at the halfway hyperplane between centres, regardless of how spread out each cluster is. An elongated cluster gets cut in two, and a big diffuse cluster next to a small dense one loses points to it. Two interleaved crescents ("two moons") cannot be separated by any Voronoi partition into two cells.
- **Scale.** Like [[k-Nearest Neighbors]], k-means is only as good as its distance. A feature measured in large units dominates; standardize first, or use a representation where Euclidean distance means something (for embeddings, normalizing to unit length first makes squared distance a function of [[Cosine Similarity]]).
- **Outliers.** The mean is pulled by distant points, so a single outlier can capture a centre for itself.
- **Hard assignments.** A point halfway between two centres is assigned fully to one, with no record of the doubt.

[[Gaussian Mixture Models and EM|Gaussian mixtures]] relax all of these except the one about outliers: each cluster gets its own covariance (elongated, different sizes, any units) and each point a probability of belonging to each cluster. k-means turns out to be the limit of that model when all covariances are equal, spherical and shrink to zero.

## Vector quantization: k-means as compression

Replacing each point by the index of its nearest centre is **vector quantization**: the centres form a **codebook**, and a $$d$$-dimensional vector is stored as one integer of $$\log_2 k$$ bits. $$J$$ is exactly the squared reconstruction error, so k-means is the codebook that minimizes it (locally). An image with millions of colours can be redrawn with a palette of $$k = 16$$ colours found by k-means on its pixels, at 4 bits per pixel.

The same idea runs through modern systems:

- **Approximate nearest-neighbour search** uses k-means twice: to partition a vector database into cells searched selectively, and, in product quantization, to compress each vector chunk by chunk ([[k-Nearest Neighbors]]).
- **Discrete tokens for images and audio.** VQ-VAEs and neural audio codecs map continuous encoder outputs to the nearest entry of a learned codebook, turning signals into token sequences that a [[Language Models|language model]] can model ([[Autoencoders and VAEs]]).
- **Weight quantization** of neural networks can use k-means to choose the levels, a non-uniform alternative to the evenly spaced grids of [[Quantization]].

k-means and [[Principal Component Analysis|PCA]] are two answers to the same question: how to approximate each point with fewer numbers while keeping the squared error small. k-means reconstructs a point by one of $$k$$ prototypes; PCA reconstructs it by its projection onto a low-dimensional subspace.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Run Lloyd's algorithm on $$x = (0, 1, 5, 6, 7)$$ with $$k = 2$$ and initial centres $$\mu = (0, 1)$$. Where does it stop, and with what $$J$$?</summary>

First assignment: $$\{0\}$$ and $$\{1, 5, 6, 7\}$$, so the centres move to $$0$$ and $$19/4 = 4.75$$. Now 1 is closer to 0, giving $$\{0, 1\}$$ and $$\{5, 6, 7\}$$, with centres $$0.5$$ and $$6$$. The next assignment changes nothing, so it stops with $$J = 0.25 + 0.25 + 1 + 0 + 1 = 2.5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is Lloyd's algorithm guaranteed to stop, and why is the result not guaranteed to be the best clustering?</summary>

Neither step can increase $$J$$: each point takes its nearest centre, and the mean is the best centre for a fixed cluster. There are finitely many assignments, so the algorithm must stop. But it only reaches a point that no single step can improve, a local optimum; a different start can end at a much lower $$J$$, which is why k-means++ and several restarts are used (see [Why each step can only lower J](#why-each-step-can-only-lower-j)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Someone picks $$k$$ by running k-means for $$k = 2, \dots, 20$$ and keeping the $$k$$ with the smallest $$J$$. What will happen?</summary>

They will pick $$k = 20$$. More centres can always fit at least as well, and $$k = n$$ gives $$J = 0$$. Use the elbow of the $$J$$ curve, the average silhouette, or what the clusters are for.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The data form two long, thin, parallel clusters lying side by side, close together. Why might k-means with $$k = 2$$ cut across them instead of separating them, and what would work better?</summary>

k-means splits space at the hyperplane halfway between the two centres and judges a split only by squared distance to the centres. Cutting each long cluster crosswise into two halves can give a smaller $$J$$ than following the true groups, since each half is shorter. A Gaussian mixture with full covariances can model elongated clusters (see [What k-means assumes](#what-k-means-assumes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You store one million 128-dimensional float32 vectors by vector quantization with a codebook of $$k = 256$$ centres. How many bits does each vector take, and what is the compression factor?</summary>

Each vector becomes one index of $$\log_2 256 = 8$$ bits, against $$128 \times 32 = 4{,}096$$ bits before: a factor of 512. The codebook adds only $$256 \times 128 \times 4$$ bytes, about 131 kB, once. The price is the reconstruction error $$J$$.

</details>

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): the chapter on clustering and the k-means algorithm.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 12 "Unsupervised Learning", the section on K-means clustering.
- [CS229 unsupervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-unsupervised-learning): k-means and its objective in a few lines.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** k-means on 342 Palmer penguins, using bill length, bill depth, flipper length and body mass, each standardized; species labels are used only to colour the plot.

(a) The best of 50 k-means++ runs with k = 3, drawn in two of the four dimensions. One cluster is exactly the 123 Gentoo; the other two split Adelie and Chinstrap with some mixing (24 Adelie join the Chinstrap cluster), so 92% of penguins sit in the cluster named after their species.

(b) The elbow plot: J drops from 1368 (k = 1) to 566 (k = 2) and 379 (k = 3), then flattens without a sharp elbow. The mean silhouette prefers k = 2 (0.53, Gentoo against the rest) over the three real species (0.45): the heuristics find the most separated structure, not necessarily the one you care about.

(c) Initialization at k = 8, one Lloyd run per start: with k-means++ the worst of 300 runs ends at J = 199 and 41% end within 1% of the best J found (171.0); with random data points as starts the worst ends at 275 and only 20% come within 1%.

</div>
