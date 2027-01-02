---
title: k-Means Clustering
updated: 2027-01-02
order: 1
tags: [unsupervised, clustering]
aliases: [k-Means]
parents: [Distance Measures]
---

> **Why it matters.** k-means is a common way to group points that have no labels. Pick $$k$$ centres, assign each point to its nearest centre, move each centre to the mean of its points, and repeat. The same method is used for compression: store for each point only the number of its nearest centre. This is called vector quantization, and it is also a way to turn images or sound into a short list of symbols.

**Builds on:** [[Distance Measures]] · [[Euclidean Distance]] · [[Expectation and Variance]] · [[What Is Machine Learning]]<br>**Leads to:** [[Gaussian Mixture Models and EM]] · [[Principal Component Analysis]]
{: .nb-path}

## Grouping points without labels

A shop knows two numbers about each of 10,000 customers: how often they buy and how much they spend. Each customer is then a point in the plane. There are no labels that say what type of customer each one is. A first question is: do the points fall into groups? **k-means** divides them into $$k$$ groups, where you choose $$k$$, and summarizes each group by a single **centre**, the mean of its points. Every point belongs to the group whose centre is nearest.

Write the $$n$$ data points as $$x_1, \dots, x_n \in \mathbb{R}^d$$, so each point is a list of $$d$$ numbers (for the customers, $$n = 10{,}000$$ and $$d = 2$$). The centres are $$\mu_1, \dots, \mu_k$$. The group of point $$i$$ is $$c(i) \in \{1, \dots, k\}$$: $$c(5) = 2$$ says that point 5 belongs to centre 2, so its centre is $$\mu_{c(5)} = \mu_2$$. k-means minimizes the total squared [[Euclidean Distance]] from each point to its centre:

$$
J(c, \mu) = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2 .
$$

The groups are also called **clusters**, and $$J$$ is called the within-cluster sum of squares or **distortion**. It also tells how much is lost by summarizing: if we forget the points and keep only the centre of each, $$J$$ is the total squared error of this replacement. We use this view again below, in the section on vector quantization.

## Lloyd's algorithm

We have to find both the assignments and the centres. Finding the best combination of the two is hard: the problem is NP-hard, which means that no method is known that solves every case quickly. But each half is easy when the other is fixed. If the centres are known, give each point to the nearest one. If the groups are known, take the mean of each. So do the two in turn. This is **Lloyd's algorithm**:

1. **Initialize** $$k$$ centres (for example $$k$$ random data points).
2. **Assignment step**: give each point to its nearest centre, $$c(i) = \arg\min_j \lVert x_i - \mu_j \rVert^2$$ ("the $$j$$ for which this distance is smallest").
3. **Update step**: move each centre to the mean of its points, $$\mu_j = \frac{1}{n_j} \sum_{i : c(i) = j} x_i$$, where $$n_j$$ is the number of points assigned to $$j$$. If no point chose $$j$$, this mean does not exist; the usual fix, also in the Python library scikit-learn, is to move that centre onto the point farthest from its own centre.
4. Repeat 2 and 3 until the assignments stop changing.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kmeans" data-config='{"k":4,"seed":1}'></div>
<figcaption>Figure 1. Try it: press Step to run one assign-then-update iteration of Lloyd's algorithm and watch the centres move (dashed trails) while the objective J never goes up; Run iterates until the assignments stop changing. Then press New random init a few times: some starts put two centres in one group of points and stop at a clearly larger J. Such a result is called a local optimum. The k-means++ initialization explained below makes such starts rarer.</figcaption>
</figure>

The assignment step splits space into **Voronoi cells**: the cell of centre $$j$$ is the set of points closer to $$\mu_j$$ than to any other centre. The boundary between two cells lies halfway between their centres, perpendicular to the segment that joins them. In the plane it is a straight line, in $$d$$ dimensions a flat hyperplane. So each cell has only flat sides and is convex: the straight segment between two points of a cell never leaves it. A cluster found by k-means can therefore not be ring-shaped or curved like a crescent.

### Why each step can only lower J

**Assignment step.** With the centres fixed, $$J$$ is a sum with one term per point, the squared distance to its centre. A point's choice changes only its own term, and the nearest centre makes that term smallest. No term increases, so neither does $$J$$.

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

**Convergence.** As long as something still changes, $$J$$ gets strictly smaller (a point that is equally far from two centres stays where it is). So the algorithm can never come back to an assignment it had before. There are only finitely many ways to assign $$n$$ points to $$k$$ clusters, so it must stop, usually after a few dozen iterations. What it reaches is a **local optimum**: neither step can improve it, yet a different start might reach a much smaller $$J$$ (Figure 1).

The cost of one iteration grows like $$nkd$$, written $$O(nkd)$$: there are $$n \times k$$ distances from a point to a centre, and each one sums over $$d$$ coordinates. For very large datasets there is **mini-batch k-means**. It moves the centres after looking at a small random sample (a batch) instead of all points. [[Stochastic Gradient Descent]] uses the same idea to train models.

## One iteration on six points

Six points on a line, $$x = (1, 2, 4, 7, 8, 10)$$, $$k = 2$$, with initial centres $$\mu = (1, 4)$$.

**Assign.** Point 2 is 1 from $$\mu_1$$ and 2 from $$\mu_2$$, so it joins cluster 1. Point 4 is at $$\mu_2$$. Points 7, 8, 10 are all closer to 4 than to 1. Clusters: $$\{1, 2\}$$ and $$\{4, 7, 8, 10\}$$. The squared distances to the centres 1 and 4, in the order of the points, add up to $$J = 0 + 1 + 0 + 9 + 16 + 36 = 62$$.

**Update.** $$\mu_1 = (1 + 2)/2 = 1.5$$ and $$\mu_2 = (4 + 7 + 8 + 10)/4 = 7.25$$. With these new centres $$J = 0.25 + 0.25 + 10.5625 + 0.0625 + 0.5625 + 7.5625 = 19.25$$.

**Second iteration.** Point 4 is now 2.5 from $$\mu_1$$ and 3.25 from $$\mu_2$$, so it switches to cluster 1: $$\{1, 2, 4\}$$ and $$\{7, 8, 10\}$$. Its term falls from $$3.25^2 = 10.5625$$ to $$2.5^2 = 6.25$$, so $$J = 19.25 - 10.5625 + 6.25 = 14.94$$. Then the centres move to $$\mu_1 = (1 + 2 + 4)/3 = 2.33$$ and $$\mu_2 = (7 + 8 + 10)/3 = 8.33$$. Each cluster now contributes $$1.78 + 0.11 + 2.78 = 4.67$$, so $$J = 9.33$$. A third assignment step changes nothing, so the algorithm stops. The values $$62 \to 19.25 \to 14.94 \to 9.33$$ fall at every step, as the argument above says they must.

## Initialization with k-means++

The result depends on the start. If we pick $$k$$ random data points as centres, two of them can land in one true cluster and none in another. Lloyd's algorithm often cannot repair that: a centre only moves to the mean of the points nearest to it, so if the clusters are far apart it stays in the cluster where it began.

**k-means++** spreads the initial centres out:

1. Choose the first centre uniformly at random among the data points.
2. For every point, compute $$D(x)$$, the distance to the nearest centre chosen so far.
3. Choose the next centre at random, with probability proportional to $$D(x)^2$$.
4. Repeat until there are $$k$$ centres, then run Lloyd's algorithm.

Take the six points $$(1, 2, 4, 7, 8, 10)$$ again, and let the first centre be 1. The values of $$D(x)^2$$ are $$0, 1, 9, 36, 49, 81$$, with sum 176. So 10 is chosen next with probability $$81/176 = 0.46$$, and 2, the neighbour of the first centre, with probability $$1/176 = 0.006$$. Points far from every centre are probably in a cluster that has no centre yet, and they are the ones likely to be chosen. Arthur and Vassilvitskii (2007) proved a guarantee for this start, even before Lloyd's algorithm runs: averaged over the random choices, $$J$$ is at most a factor of order $$\log k$$, written $$O(\log k)$$, above the best possible value. In practice one also runs several initializations and keeps the one with the lowest final $$J$$.

## Choosing k

We cannot pick the $$k$$ with the smallest $$J$$. One more centre can only bring points closer to a centre, and with $$k = n$$ every point is its own centre, so $$J = 0$$. There is no exact rule for $$k$$, but three ways are common:

- **Elbow plot.** Plot the best $$J$$ against $$k$$. It drops steeply while new centres split real clusters, then flattens when they only split clusters in half. The bend ("elbow") is a candidate $$k$$. Often there is no clear elbow, which is itself a sign that the data are not made of well-separated round clusters.
- **Silhouette.** For point $$i$$, let $$a(i)$$ be its mean distance to the other points of its own cluster and $$b(i)$$ its mean distance to the points of the nearest other cluster. Its silhouette is
  $$s(i) = \frac{b(i) - a(i)}{\max\big(a(i), b(i)\big)} \in [-1, 1]$$,
  near 1 when the point is much closer to its own cluster than to the next one, and negative when it is closer to the other one. In the six-point example, the point 4 in $$\{1, 2, 4\}$$ has $$a = (3 + 2)/2 = 2.5$$ and, to $$\{7, 8, 10\}$$, $$b = (3 + 4 + 6)/3 = 4.33$$, so $$s = (4.33 - 2.5)/4.33 = 0.42$$. Pick the $$k$$ with the highest average silhouette over all points.
- **The use.** Often $$k$$ is set by what the clusters are for: 16 colours for a palette, or five types of customers because a shop can prepare five different offers.

Figure 2 shows all of this on real data: four body measurements of 342 penguins. Each measurement is standardized (subtract its mean, divide by its standard deviation), so that grams do not count more than millimetres. The penguins belong to three species, which we know but do not show to the algorithm.

<figure class="nb-fig">
<img src="/assets/img/notebook/k-means-penguins.png" alt="Three panels on 342 Palmer penguins clustered by four standardized measurements. a: the penguins plotted by bill length (x) and bill depth (y), coloured by k-means cluster (orange, pink, green) with marker shapes for the true species (circle Adelie, triangle Chinstrap, square Gentoo) and black crosses at the three cluster centres; the green cluster is exactly the Gentoo squares, the orange cluster is mostly Adelie circles, and the pink cluster holds the Chinstrap triangles plus a group of Adelie circles with longer bills. b: distortion J (blue, left axis) falling from 1368 at k = 1 to 566 at k = 2, 379 at k = 3 and 149 at k = 10, with the mean silhouette (red, right axis) highest at k = 2 (0.53) and falling to 0.28 at k = 10. c: cumulative distributions of the final J from 300 single runs at k = 8; k-means++ starts (blue) all finish below 200, random starts (red) spread up to about 275 with long flat steps." loading="lazy">
<figcaption>Figure 2. k-means on 342 penguins; the species labels are used only for the colours. (a) With k = 3 the clusters nearly match the three species: name each cluster after the species most common in it, and 92% of the penguins are in the cluster of their own species. (b) Choosing k: the elbow curve flattens without a sharp bend, and the silhouette prefers 2 clusters, not the 3 real species. (c) How the start matters at k = 8: 41% of the k-means++ runs end within 1% of the best J found, against 20% of the random starts, and the worst J is 199 against 275. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## What k-means assumes

Minimizing squared Euclidean distance to a single centre builds in assumptions:

- **Round clusters of similar size.** The boundary lies halfway between two centres, however widely each cluster is spread. So when a wide cluster lies next to a narrow one, points at its edge are past the halfway line and go to the narrow one. A long cluster can be cut in two, because the points at its ends are far from a single centre. Two crescents that reach into each other ("two moons") cannot be separated at all, since with two centres the boundary is one straight line.
- **Scale.** Like [[k-Nearest Neighbors]], k-means is only as good as its distance. A feature with large numbers dominates: income in euros, which differs by thousands between people, hides age, which differs by tens. So standardize first. If the points are embeddings, the vectors with which a neural network represents words or images, one often scales each to length 1 first. The squared distance is then $$2 - 2\cos\theta$$, so nearest means highest [[Cosine Similarity]].
- **Outliers.** The mean is pulled by distant points, so a single outlier (a point far from all others) can draw a centre away from its group, or even keep a centre for itself alone.
- **Hard assignments.** A point halfway between two centres is assigned fully to one, with no record of the doubt.

[[Gaussian Mixture Models and EM|Gaussian mixtures]] relax all of these except the one about outliers: each cluster gets its own covariance (elongated, different sizes, any units) and each point a probability of belonging to each cluster. k-means is a limiting case of that model: give all clusters the same round shape and let their width shrink toward zero, and every point belongs to its nearest centre with probability 1.

## Vector quantization

Replacing each point by the index of its nearest centre is **vector quantization**: the centres form a **codebook**, and a $$d$$-dimensional vector is stored as one integer from 1 to $$k$$. That takes $$\log_2 k$$ bits, because $$b$$ bits can tell $$2^b$$ cases apart. To read a vector back, look up its centre in the codebook. The error of this is exactly $$J$$, so k-means looks for the codebook with the smallest error (and finds a local optimum). For example, the colour of a pixel is a point with three coordinates (red, green, blue), usually 8 bits each, so 24 bits. Run k-means with $$k = 16$$ on all pixels and redraw the image with only the 16 centre colours: now each pixel takes $$\log_2 16 = 4$$ bits.

The same idea is used in several other places. The details belong to later notes:

- **Approximate nearest-neighbour search** uses k-means twice: first to divide the stored vectors into cells, so that only the few cells near the query are searched, and then, in product quantization, to cut each vector into pieces and store each piece as the number of its nearest centre ([[k-Nearest Neighbors]]).
- **Discrete tokens for images and audio.** In a VQ-VAE, a neural network (the encoder) turns an image into a list of vectors, and each vector is replaced by the nearest entry of a learned codebook. Neural audio codecs do the same with sound. The image or sound is then a sequence of integers (tokens), and a [[Language Models|language model]] can learn to continue it as it continues a text ([[Autoencoders and VAEs]]).
- **Weight quantization** of neural networks stores each weight with few bits, so only a few different values (levels) are possible. k-means can choose these levels where the weights are dense, while the methods in [[Quantization]] mostly use evenly spaced levels.

k-means and [[Principal Component Analysis|PCA]] are two answers to the same question: how to approximate each point with fewer numbers while keeping the squared error small. k-means replaces a point by one of $$k$$ centres, so it keeps one integer. PCA, the next note, replaces it by the nearest point on a line, a plane or a higher-dimensional flat space through the data, so it keeps a few coordinates.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Run Lloyd's algorithm on $$x = (0, 1, 5, 6, 7)$$ with $$k = 2$$ and initial centres $$\mu = (0, 1)$$. Where does it stop, and with what $$J$$?</summary>

First assignment: $$\{0\}$$ and $$\{1, 5, 6, 7\}$$, so the centres move to $$0$$ and $$(1 + 5 + 6 + 7)/4 = 4.75$$. Now 1 is closer to 0 (distance 1) than to 4.75 (distance 3.75), giving $$\{0, 1\}$$ and $$\{5, 6, 7\}$$, with centres $$0.5$$ and $$6$$. The next assignment changes nothing, so it stops with $$J = 0.25 + 0.25 + 1 + 0 + 1 = 2.5$$.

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

k-means splits space at the hyperplane halfway between the two centres and judges a split only by squared distance to the centres. Cutting each long cluster crosswise into two halves can give a smaller $$J$$ than following the true groups, since each half is shorter. For example, let both clusters be 10 long and lie 1 apart, with points spread evenly. With the true groups, the mean squared distance to the centre is $$10^2/12 = 8.33$$ (the variance of a uniform spread of length 10). Cut crosswise, each group is 5 long and contains both lines, each 0.5 from the centre, which gives $$5^2/12 + 0.5^2 = 2.33$$. A Gaussian mixture with full covariances can model elongated clusters (see [What k-means assumes](#what-k-means-assumes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You store one million 128-dimensional float32 vectors by vector quantization with a codebook of $$k = 256$$ centres. How many bits does each vector take, and what is the compression factor?</summary>

A float32 number takes 32 bits (4 bytes). Each vector becomes one index of $$\log_2 256 = 8$$ bits, against $$128 \times 32 = 4{,}096$$ bits before: a factor of $$4{,}096/8 = 512$$. The codebook adds only $$256 \times 128 \times 4$$ bytes, about 131 kB, once. The price is the reconstruction error $$J$$.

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
