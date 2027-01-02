---
title: Distance Measures
updated: 2027-01-02
order: 3
tags: [foundations, geometry]
---

> **Why it matters.** Many methods in ML have to decide which points are "close". Nearest-neighbour search looks for the stored points most similar to a new one. Clustering puts close points into the same group. A search engine turns texts into vectors and returns the ones closest to the query. The answer depends on the distance you pick, so the same data can have different nearest neighbours, clusters and search results under different measures.

**Builds on:** [[Vectors]] · [[Dot Product and Norms]] · [[Gaussian Distribution]]<br>**Leads to:** [[Cosine Similarity]] · [[Euclidean Distance]] · [[k-Nearest Neighbors]] · [[k-Means Clustering]]
{: .nb-path}

This note gives an overview of the measures. Two of them, [[Cosine Similarity]] and [[Euclidean Distance]], have their own notes, which come next.

## Closeness depends on what you measure

Ask "how far is the café?" and you can get three kinds of answers. On foot through a street grid you add up the blocks (**Manhattan** distance). As the crow flies you measure the straight line (**Euclidean** distance). And someone may say "it's in the same direction as the station" (**cosine**), which says nothing about how far it is. None is wrong; each measures something different.

In ML, a point is a vector of **features**, the numbers that describe one example, such as the size and age of a house. If the sizes of these numbers matter, use the length of the difference between the two vectors. If only the direction of the vectors matters, as for texts of different lengths, use the angle.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/distance-measures.svg" alt="" width="120" height="84">
<div markdown="1">

**One kilometre from home.** Mark every point that is exactly one kilometre from your home. If you can fly, you get a circle. What shape do you get if you may only walk along the streets of a square grid?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="lp-ball" data-config='{"v":[3,4]}'></div>
<figcaption>Press Play. The orange curve holds all points as far from the centre as the tip of v = (3, 4). The number p selects the distance. With street distance (p = 1) the curve is a diamond and v is 3 + 4 = 7 away. With a straight ruler (p = 2) it is a circle and v is √(3² + 4²) = 5 away. When only the longest leg counts (p = ∞) it is a square and v is 4 away.</figcaption>
</figure>

What to notice:

- **The point never moves.** Only the ruler changes, and the "distance" goes from 7 to 5 to 4.
- **Each ruler has its own circle:** a diamond, a circle, a square.
- **So "nearest" can change too.** Compare (3, 4) with the point (0, 5.5). By streets, (0, 5.5) is nearer to the centre: 5.5 against 7. With a straight ruler, (3, 4) is nearer: 5 against 5.5.

## What makes a distance a metric

Not every score is a distance. A distance must be zero only between a point and itself, the same in both directions, and never shorter by a detour. A measure with these properties is called a **metric**. In symbols, let $$d(x, y)$$ be the distance between the points $$x$$ and $$y$$.

For all points $$x, y, z$$:

1. $$d(x, y) \ge 0$$, and $$d(x, y) = 0$$ exactly when $$x = y$$;
2. symmetry, $$d(x, y) = d(y, x)$$;
3. the triangle inequality, $$d(x, z) \le d(x, y) + d(y, z)$$: going from $$x$$ to $$z$$ by way of $$y$$ is never shorter than going directly.

A **similarity** $$s(x, y)$$ goes the other way: larger means closer. Most distances on vectors are a [[Dot Product and Norms|norm]] of the difference, $$d(x, y) = \lVert x - y \rVert$$. The distances in the figure above belong to one family, the **Minkowski distances**. Take the difference in each of the $$d$$ entries without its sign, raise it to the power $$p$$, add up, and take the $$p$$-th root:

$$
\lVert x - y \rVert_p = \Big(\sum_{i=1}^d \lvert x_i - y_i \rvert^p\Big)^{1/p}, \qquad p = 1 \text{ (Manhattan)},\ 2 \text{ (Euclidean)},\ \infty \text{ (max)}.
$$

For $$p = 1$$ this adds up the differences, and for $$p = 2$$ it is Pythagoras. The larger $$p$$ is, the more the largest difference dominates the sum, and in the limit $$p = \infty$$ only the largest difference is left.

## A catalogue of measures

In the table, $$x_i$$ and $$y_i$$ are the $$i$$-th entries of $$x$$ and $$y$$, and $$x^\top y$$ is their dot product. The Mahalanobis row uses $$\Sigma$$ (capital sigma), explained [further below](#how-the-measures-relate).

| Measure | Formula | Metric? | Use it when |
|---|---|---|---|
| [[Euclidean Distance]] (L2) | $$\sqrt{\sum_i (x_i - y_i)^2}$$ | yes | all features have a similar scale, and straight-line distance makes sense; used in [[k-Means Clustering]] and [[k-Nearest Neighbors]] |
| Manhattan (L1) | $$\sum_i \lvert x_i - y_i \rvert$$ | yes | one large difference in a single entry should not dominate, because differences are not squared; movement on a grid |
| Chebyshev (L∞) | $$\max_i \lvert x_i - y_i \rvert$$ | yes | only the largest difference matters, for example when no measurement of a part may be off by more than a given tolerance |
| [[Cosine Similarity]] | $$\frac{x^\top y}{\lVert x \rVert \lVert y \rVert}$$ | no (a similarity; $$1 - \cos$$ is not a metric) | the direction carries the meaning and the length does not: texts, [[Embeddings]] |
| Dot product | $$x^\top y$$ | no | length should count, for example when a recommender system gives popular items longer vectors; also the scores in [[Attention]] |
| Mahalanobis | $$\sqrt{(x - y)^\top \Sigma^{-1} (x - y)}$$ | yes (if the data vary in every direction, so that $$\Sigma^{-1}$$ exists) | features have different scales or are correlated (tend to rise and fall together); finding unusual points in data that follow a [[Gaussian Distribution]] |
| Hamming | number of positions where $$x_i \ne y_i$$ | yes | lists of 0s and 1s, or strings of equal length: "cat" and "car" have distance 1 |

## Three distances between two points

Take $$x = (1, 2)$$ and $$y = (4, 6)$$, so the difference is $$(3, 4)$$ (Figure 1, right).

- Euclidean: $$\sqrt{3^2 + 4^2} = 5$$.
- Manhattan: $$3 + 4 = 7$$.
- Chebyshev: $$\max(3, 4) = 4$$.
- Cosine: the dot product is $$x^\top y = 1 \cdot 4 + 2 \cdot 6 = 16$$, and the lengths are $$\lVert x \rVert = \sqrt{1 + 4} = \sqrt{5}$$ and $$\lVert y \rVert = \sqrt{16 + 36} = \sqrt{52}$$. So $$\cos = 16 / (\sqrt{5}\sqrt{52}) = 16 / \sqrt{260} \approx 0.992$$. The largest possible value is 1, so the two vectors point in nearly the same direction, even though the points are 5 units apart.

For every vector $$v$$ we have $$\lVert v \rVert_\infty \le \lVert v \rVert_2 \le \lVert v \rVert_1$$. Here $$v$$ is the difference $$(3, 4)$$, and the three values are $$4 \le 5 \le 7$$.

<figure class="nb-fig">
<svg viewBox="0 0 600 262" width="600" role="img" aria-label="Unit balls of the L1, L2 and L-infinity norms, and the three distances between two points">
<line class="ax" x1="25" y1="150" x2="275" y2="150"/>
<line class="ax" x1="150" y1="268" x2="150" y2="32"/>
<rect class="c3 thick" x="60" y="60" width="180" height="180"/>
<circle class="c1 thick" cx="150" cy="150" r="90"/>
<path class="c2 thick" d="M240,150 L150,60 L60,150 L150,240 Z"/>
<text class="ts" x="243" y="164">1</text>
<text class="ts" x="154" y="56">1</text>
<text class="tb" x="170" y="122">L1</text>
<text class="tb" x="206" y="76">L2</text>
<text class="tb" x="246" y="64">L∞</text>
<text class="tb tc" x="150" y="22">Points at distance 1 from the origin</text>
<line class="grid" x1="355" y1="236" x2="355" y2="40"/>
<line class="grid" x1="383" y1="236" x2="383" y2="40"/>
<line class="grid" x1="411" y1="236" x2="411" y2="40"/>
<line class="grid" x1="439" y1="236" x2="439" y2="40"/>
<line class="grid" x1="467" y1="236" x2="467" y2="40"/>
<line class="grid" x1="495" y1="236" x2="495" y2="40"/>
<line class="grid" x1="523" y1="236" x2="523" y2="40"/>
<line class="grid" x1="355" y1="236" x2="523" y2="236"/>
<line class="grid" x1="355" y1="208" x2="523" y2="208"/>
<line class="grid" x1="355" y1="180" x2="523" y2="180"/>
<line class="grid" x1="355" y1="152" x2="523" y2="152"/>
<line class="grid" x1="355" y1="124" x2="523" y2="124"/>
<line class="grid" x1="355" y1="96" x2="523" y2="96"/>
<line class="grid" x1="355" y1="68" x2="523" y2="68"/>
<line class="grid" x1="355" y1="40" x2="523" y2="40"/>
<line class="ax" x1="355" y1="236" x2="531.4" y2="236"/>
<line class="ax" x1="355" y1="236" x2="355" y2="31.6"/>
<text class="ts tc" x="383" y="250">1</text>
<text class="ts tc" x="411" y="250">2</text>
<text class="ts tc" x="439" y="250">3</text>
<text class="ts tc" x="467" y="250">4</text>
<text class="ts tc" x="495" y="250">5</text>
<text class="ts tc" x="523" y="250">6</text>
<text class="ts tc" x="345" y="212">1</text>
<text class="ts tc" x="345" y="184">2</text>
<text class="ts tc" x="345" y="156">3</text>
<text class="ts tc" x="345" y="128">4</text>
<text class="ts tc" x="345" y="100">5</text>
<text class="ts tc" x="345" y="72">6</text>
<text class="ts tc" x="345" y="44">7</text>
<path class="c2 thick dash" d="M383,180 L467,180 L467,68"/>
<line class="c3 thick" x1="467" y1="180" x2="467" y2="68"/>
<line class="c1 thick" x1="383" y1="180" x2="467" y2="68"/>
<circle class="f1" cx="383" cy="180" r="4.5"/>
<circle class="f1" cx="467" cy="68" r="4.5"/>
<text class="t" x="369" y="202">x = (1, 2)</text>
<text class="t" x="437" y="58">y = (4, 6)</text>
<text class="ts tc" x="425" y="174">Δ₁ = 3</text>
<text class="ts" x="471.2" y="128">Δ₂ = 4</text>
<text class="t" x="483.8" y="163.2">L2 = 5</text>
<text class="t" x="483.8" y="179.2">L1 = 3 + 4 = 7</text>
<text class="t" x="483.8" y="195.2">L∞ = max = 4</text>
<text class="tb tc" x="450" y="22">Three distances between x and y</text>
</svg>
<figcaption>Figure 1. Left: all points at distance 1 from the origin, for three norms: a diamond for L1, a circle for L2, a square for L∞. Right: from x to y the straight line (blue) has L2 length 5, the city-block path (orange, dashed) has L1 length 7, and L∞ keeps only the longest leg (green), 4.</figcaption>
</figure>

## How the measures relate

**Euclidean distance and cosine.** For two vectors $$u$$ and $$v$$ of length 1, one can be computed from the other:

$$
\lVert u - v \rVert^2 = 2 - 2\cos(u, v),
$$

because $$\lVert u - v \rVert^2 = \lVert u \rVert^2 + \lVert v \rVert^2 - 2\,u^\top v$$, both squared lengths are 1, and the dot product of unit vectors is the cosine ([[Dot Product and Norms]]). A larger cosine gives a smaller distance. So if you first scale all vectors to length 1, Euclidean distance and cosine rank the neighbours in the same order.

**Mahalanobis distance** is Euclidean distance after the data has been rescaled. Start with features that are not correlated, which means that a high value of one says nothing about whether the other is high. Then each difference is divided by the standard deviation of that feature, its typical distance from the average. Suppose heights have a standard deviation of 10 cm and incomes one of 5 k€ (thousand euros), and two people differ by 20 cm and 1 k€. Those differences are $$20 / 10 = 2$$ and $$1 / 5 = 0.2$$ standard deviations, so the Mahalanobis distance is $$\sqrt{2^2 + 0.2^2} \approx 2.01$$.

If the features are correlated, as height and weight are, the cloud of data points is long and tilted. Mahalanobis distance then also removes the correlation, so that the cloud becomes round before you measure. This step is called **whitening**. Its recipe is stored in the **covariance matrix** $$\Sigma$$, a table that lists how much each feature varies and how much each pair of features varies together. Whitening multiplies the data by $$\Sigma^{-1/2}$$, which undoes this variation; what it means to multiply by a matrix is the topic of [[Matrices]]. If every feature already has standard deviation 1 and none are correlated, $$\Sigma$$ is the identity matrix $$I$$, there is nothing to rescale, and Mahalanobis is the plain Euclidean distance.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"k":3,"metric":"euclidean","query":[-0.25,0]}'></div>
<figcaption>Figure 2. The same data, the same query, three answers. Each coloured point belongs to one of three classes: orange, green or blue. The class of the query point is guessed by a vote of its k = 3 nearest points. With Euclidean distance the three nearest (inside the dashed circle) vote orange, 2 to 1. Switch to Manhattan: the circle becomes a diamond, the neighbours change and the vote goes green. Switch to cosine: only the direction from the origin counts, so the three nearest are the blue points whose directions are closest to the query's, however far out they lie. Drag the query around, and turn on the decision regions, which colour every place in the plane by the class it would get.</figcaption>
</figure>

## The effect of scale and dimension

Two cautions apply to nearly all of these measures.

**Scale.** A norm of the difference adds up all features, so a feature with large numbers decides the result. Incomes of 30,000 and 31,000 differ by 1,000, ages of 20 and 60 only by 40. Bring the features to a comparable scale first, usually by **standardizing**: subtract the average of each feature and divide by its standard deviation ([[Euclidean Distance]] has an example). Mahalanobis distance does this rescaling itself.

**Dimension.** For random points with very many entries, all distances become similar, so being the "nearest" point means less. Real data suffer less when their features depend on each other, because then the points vary in far fewer directions than they have entries. [[Euclidean Distance]] shows this with numbers.

Figure 3 shows the effect of scale, and how much the measures disagree, on two small real datasets.

<figure class="nb-fig">
<img src="/assets/img/notebook/distance-measures-wine-penguins.png" alt="Three panels. a: grouped bars of 5-nearest-neighbour accuracy on the wine data for L1, L2, L-infinity and cosine distance; on raw units the accuracies are 76, 70, 69 and 84 percent, after standardizing 97, 97, 92 and 96 percent. b: scatter of standardized flipper length against body mass for Gentoo penguins, an elongated cloud tilted upward; grey dashed circles mark Euclidean distance 1, 2 and 3 from the centre, orange tilted ellipses mark Mahalanobis distance 1, 2 and 3; a black ring marks the point farthest by Euclidean distance, at the tip of the cloud's long axis, and an orange square marks a different point farthest by Mahalanobis distance, off to the side of the cloud. c: a 4 by 4 table of how often two distances pick the same nearest wine: L1 and L-infinity agree for 37 percent of wines, L2 and cosine for 77 percent." loading="lazy">
<figcaption>Figure 3. Distances on real data. (a) Guessing the type of 178 wines from their 5 nearest neighbours: standardizing each feature raises the share of correct guesses from 69–84% to 92–97%, while the choice among the four distances matters much less after that. (b) Which penguin is unusual? Euclidean distance picks the biggest one; Mahalanobis distance picks one that is heavy for its flipper length. (c) How often two distances pick the same nearest wine: from 37% to 77% of the time. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data: (a, c) Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn); (b) Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Distances inside ML methods

- [[k-Nearest Neighbors]] predicts from the closest training points, as in Figure 2; changing the distance changes the neighbours.
- [[k-Means Clustering]] divides points into groups. Each group has a centre, and each point joins the centre with the smallest squared Euclidean distance.
- [[Embeddings]], vectors that stand for the meaning of words, sentences or images, are usually compared with [[Cosine Similarity]], for example to find texts on the same topic.
- [[Attention]] compares a query vector with key vectors by a dot product, divided by $$\sqrt{d}$$ as explained in [[Dot Product and Norms]].
- [[Support Vector Machines]], a method for separating classes, can use the similarity $$\exp(-\gamma \lVert x - y \rVert^2)$$, called the RBF kernel. Here $$\exp(z)$$ means $$e^z$$, with $$e \approx 2.718$$. The similarity is 1 when $$x = y$$ and falls toward 0 as the Euclidean distance grows; the positive number $$\gamma$$ sets how fast.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For $$x = (1, 0, 5)$$ and $$y = (3, 3, 4)$$, compute the Manhattan, Euclidean and Chebyshev distances.</summary>

The difference is $$(-2, -3, 1)$$. Manhattan: $$2 + 3 + 1 = 6$$. Euclidean: $$\sqrt{4 + 9 + 1} = \sqrt{14} \approx 3.74$$. Chebyshev: $$\max(2, 3, 1) = 3$$. The order is the same as for every vector: $$L_\infty \le L_2 \le L_1$$, here $$3 \le 3.74 \le 6$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Is the cosine distance $$1 - \cos(x, y)$$ a metric? Test it on $$x = (1, 0)$$, $$y = (1, 1)/\sqrt2$$ and $$z = (0, 1)$$.</summary>

No. The three vectors have length 1, so their cosines are their dot products: 0 for $$x$$ and $$z$$, and $$1/\sqrt2 \approx 0.707$$ for the other two pairs. So $$d(x, z) = 1 - 0 = 1$$, but $$d(x, y) = d(y, z) = 1 - 0.707 = 0.293$$. The detour by way of $$y$$ costs $$0.293 + 0.293 = 0.586 < 1$$, which breaks the triangle inequality. The angle itself, $$\arccos(\cos(x, y))$$, is a metric between directions. Here the direct way and the detour are equal: $$90° = 45° + 45°$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two features have variances 4 and 1 and are uncorrelated, so $$\Sigma = \mathrm{diag}(4, 1)$$, the table with 4 and 1 on its diagonal and zeros elsewhere. For $$x - y = (2, 1)$$, compare the Euclidean and Mahalanobis distances.</summary>

Euclidean: $$\sqrt{4 + 1} = \sqrt5 \approx 2.24$$. For Mahalanobis, the standard deviations are the square roots of the variances, $$\sqrt4 = 2$$ and $$\sqrt1 = 1$$. The differences 2 and 1 are therefore 1 and 1 standard deviations, which gives $$\sqrt{2^2/4 + 1^2/1} = \sqrt2 \approx 1.41$$. The gap of 2 in the first feature counts only as 1, because that feature varies more.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An adversarial attack changes an image slightly to make a model misclassify it. Suppose pixel values lie between 0 and 1, and the attack may change every pixel, but none by more than $$8/255$$. Which distance describes this budget, and why?</summary>

Chebyshev ($$L_\infty$$). Write $$x$$ for the image, $$x'$$ for the changed image and $$\epsilon = 8/255$$ for the limit. Chebyshev distance keeps only the largest difference, so "no pixel moves by more than $$\epsilon$$" is exactly $$\lVert x' - x \rVert_\infty \le \epsilon$$. Every pixel may then change by the full $$\epsilon$$ at once. With $$L_1$$ or $$L_2$$ and the same $$\epsilon$$ this would not be allowed, because these norms add up the changes of all pixels.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On the wine data, switching from L2 to cosine distance on raw features raised the accuracy of a vote of the 5 nearest neighbours from 70% to 84%, but standardizing raised all four distances above 90%. What is the lesson?</summary>

The scale of the features matters more than the choice among these distances. In raw units one feature, the amount of the amino acid proline, is in the hundreds while most of the others are much smaller, so it decides every norm of the difference. Standardize first, then choose the measure (see [The effect of scale and dimension](#the-effect-of-scale-and-dimension)).

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 3 "Analytic Geometry": norms, inner products, lengths and distances, angles.
- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): L1 vs L2 distance for nearest-neighbour classifiers, with pictures.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 12 "Unsupervised Learning": the discussion of dissimilarity measures in clustering (Euclidean vs correlation-based).

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Figure 3: all the numbers.** Distances on real data. (a) Classifying 178 wines by the 3 grape varieties (cultivars) they were made from, using a vote of the 5 nearest other wines (each wine is left out in turn and guessed from the rest). In raw units one measurement, proline (in the hundreds), swamps the other twelve, and accuracy is between 69% and 84%. After standardizing each feature, accuracy rises to 92–97%. Scale matters more than the choice among these four distances.

(b) Flipper length and body mass of 123 Gentoo penguins are correlated: the correlation is 0.70, on a scale where 0 means no linear relation and 1 a perfect one. Euclidean distance draws circles around the centre and ranks the big penguin at the tip of the cloud (230 mm, 6.05 kg) as the most unusual. Mahalanobis distance draws ellipses that follow the cloud: by that measure the same bird is only the 13th most unusual, because long flippers and a high mass go together. The most unusual is a heavy bird with average flippers (221 mm, 6.3 kg), unusual for its combination of values rather than its size.

(c) Even after standardizing, the distances often disagree about which wine is nearest. L2 and cosine pick the same wine 77% of the time, L1 and L∞ only 37%.

</div>
