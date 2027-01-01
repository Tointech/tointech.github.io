---
title: Distance Measures
updated: 2027-01-01
order: 3
tags: [foundations, geometry]
---

> **Why it matters.** Nearest-neighbour search, clustering, retrieval with embeddings and contrastive learning all need to decide which points are "close". The answer depends on the distance you pick, so the same data can have different nearest neighbours, clusters and search results under different measures.

**Builds on:** [[Vectors]] · [[Dot Product and Norms]] · [[Gaussian Distribution]]<br>**Leads to:** [[Cosine Similarity]] · [[Euclidean Distance]] · [[k-Nearest Neighbors]] · [[k-Means Clustering]]
{: .nb-path}

This is an index note: the notes that use a distance measure are listed below it.

## Closeness depends on what you measure

Ask "how far is the café?" and you get different answers on foot through a street grid (Manhattan), as the crow flies (Euclidean) or "it's the same direction as the station" (cosine). None is wrong; each measures a different notion of closeness. In ML the right one depends on what the features mean: magnitudes (use a norm of the difference), or only directions (use an angle).

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/distance-measures.svg" alt="" width="120" height="84">
<div markdown="1">

**One kilometre from home.** Mark every point that is exactly one kilometre from your home. If you can fly, you get a circle. What shape do you get if you may only walk along the streets of a square grid?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="lp-ball" data-config='{"v":[3,4]}'></div>
<figcaption>Press Play. The orange curve holds all points as far from the centre as the tip of v = (3, 4). With street distance (p = 1) it is a diamond and v is 7 away. With a straight ruler (p = 2) it is a circle and v is 5 away. When only the longest leg counts (p = ∞) it is a square and v is 4 away.</figcaption>
</figure>

What to notice:

- **The point never moves.** Only the ruler changes, and the "distance" goes from 7 to 5 to 4.
- **Each ruler has its own circle:** a diamond, a circle, a square.
- **So "nearest" can change too.** Two points can swap places when you change the ruler.

## What makes a distance a metric

Not every score is a distance. A distance must be zero only between a point and itself, the same in both directions, and never shorter by a detour.

A **distance** (metric) $$d(x, y)$$ must satisfy, for all $$x, y, z$$:

1. $$d(x, y) \ge 0$$, and $$d(x, y) = 0$$ exactly when $$x = y$$;
2. symmetry, $$d(x, y) = d(y, x)$$;
3. the triangle inequality, $$d(x, z) \le d(x, y) + d(y, z)$$.

A **similarity** $$s(x, y)$$ goes the other way: larger means closer. Most distances on vectors come from a [[Dot Product and Norms|norm]] of the difference, $$d(x, y) = \lVert x - y \rVert$$; the Minkowski family is

$$
\lVert x - y \rVert_p = \Big(\sum_{i=1}^d \lvert x_i - y_i \rvert^p\Big)^{1/p}, \qquad p = 1 \text{ (Manhattan)},\ 2 \text{ (Euclidean)},\ \infty \text{ (max)}.
$$

## A catalogue of measures

| Measure | Formula | Metric? | Use it when |
|---|---|---|---|
| [[Euclidean Distance]] (L2) | $$\sqrt{\sum_i (x_i - y_i)^2}$$ | yes | features are comparable and standardized; geometry matters (k-means, kNN) |
| Manhattan (L1) | $$\sum_i \lvert x_i - y_i \rvert$$ | yes | you want robustness to one large coordinate difference; sparse or grid-like data |
| Chebyshev (L∞) | $$\max_i \lvert x_i - y_i \rvert$$ | yes | only the worst coordinate matters (tolerances, adversarial perturbations) |
| [[Cosine Similarity]] | $$\frac{x^\top y}{\lVert x \rVert \lVert y \rVert}$$ | no (a similarity; $$1 - \cos$$ is not a metric) | length is noise and direction is meaning: text, embeddings |
| Dot product | $$x^\top y$$ | no | length should count (popularity, confidence); attention scores, recommender systems |
| Mahalanobis | $$\sqrt{(x - y)^\top \Sigma^{-1} (x - y)}$$ | yes ($$\Sigma$$ positive definite) | features are correlated or on different scales; outlier detection under a [[Gaussian Distribution]] |
| Hamming | number of positions where $$x_i \ne y_i$$ | yes | binary codes, strings of equal length, hashes |

## Three distances between two points

Take $$x = (1, 2)$$ and $$y = (4, 6)$$, so the difference is $$(3, 4)$$ (Figure 1, right).

- Euclidean: $$\sqrt{3^2 + 4^2} = 5$$.
- Manhattan: $$3 + 4 = 7$$.
- Chebyshev: $$\max(3, 4) = 4$$.
- Cosine: $$x^\top y = 4 + 12 = 16$$, $$\lVert x \rVert = \sqrt{5}$$, $$\lVert y \rVert = \sqrt{52}$$, so $$\cos = 16 / \sqrt{260} = 0.992$$: nearly the same direction, even though the points are 5 units apart.

In general $$\lVert v \rVert_\infty \le \lVert v \rVert_2 \le \lVert v \rVert_1$$, here $$4 \le 5 \le 7$$.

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
<figcaption>Figure 1. Left: the "unit circle" depends on the norm: a diamond for L1, a circle for L2, a square for L∞. Right: from x to y the straight line (blue) has L2 length 5, the city-block path (orange, dashed) has L1 length 7, and L∞ keeps only the longest leg (green), 4.</figcaption>
</figure>

## How the measures relate

For unit-length vectors, squared Euclidean distance and cosine similarity carry the same information,

$$
\lVert u - v \rVert^2 = 2 - 2\cos(u, v),
$$

so normalizing embeddings and then using L2 gives the same neighbour ranking as cosine.

Mahalanobis distance is Euclidean distance after the data has been rescaled. Start with features that are not correlated. Then it divides each difference by the standard deviation of that feature. Suppose heights vary by about 10 cm and incomes by about 5 k€, and two people differ by 20 cm and 1 k€. Those differences are 2 and 0.2 standard deviations, so the distance is $$\sqrt{2^2 + 0.2^2} \approx 2.01$$.

If the features are correlated, it also removes the correlation, so that the data cloud becomes round before you measure. This step is called **whitening**, and it multiplies the data by $$\Sigma^{-1/2}$$, where $$\Sigma$$ is the covariance matrix. When $$\Sigma = I$$ there is nothing to rescale, and Mahalanobis is the plain Euclidean distance.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"k":3,"metric":"euclidean","query":[-0.25,0]}'></div>
<figcaption>Figure 2. The same data, the same query, three answers. With k = 3 the Euclidean neighbours (inside the dashed circle) vote orange, 2 to 1; switch the distance to Manhattan and the ball becomes a diamond, the neighbours change and the vote goes green; switch to cosine and only the direction from the origin counts, so the three nearest are the blue points whose directions are closest to the query's, however far out they lie. Drag the query around, and turn on the decision regions to see each measure carve up the plane differently.</figcaption>
</figure>

## The effect of scale and dimension

Two cautions apply to nearly all of them. Features must be on comparable scales before any norm of the difference means something (standardize first; see [[Euclidean Distance]]). Mahalanobis distance is the exception: its $$\Sigma^{-1}$$ does the rescaling. And in very high dimensions all distances between random points become similar, so "nearest" carries less information; real data suffer less when they really vary in only a few directions.

Figure 3 puts numbers on the first caution and on the catalogue above, using two small real datasets.

<figure class="nb-fig">
<img src="/assets/img/notebook/distance-measures-wine-penguins.png" alt="Three panels. a: grouped bars of 5-nearest-neighbour accuracy on the wine data for L1, L2, L-infinity and cosine distance; on raw units the accuracies are 76, 70, 69 and 84 percent, after standardizing 97, 97, 92 and 96 percent. b: scatter of standardized flipper length against body mass for Gentoo penguins, an elongated cloud tilted upward; grey dashed circles mark Euclidean distance 1, 2 and 3 from the centre, orange tilted ellipses mark Mahalanobis distance 1, 2 and 3; a black ring marks the point farthest by Euclidean distance, at the tip of the cloud's long axis, and an orange square marks a different point farthest by Mahalanobis distance, off to the side of the cloud. c: a 4 by 4 table of how often two distances pick the same nearest wine: L1 and L-infinity agree for 37 percent of wines, L2 and cosine for 77 percent." loading="lazy">
<figcaption>Figure 3. Distances on real data. (a) Telling 178 wines apart: rescaling each feature helps far more than the choice among these four distances. (b) Which penguin is unusual? Euclidean distance picks the big one; Mahalanobis distance picks one with an unusual combination of values. (c) The distances often disagree about the nearest wine. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data: (a, c) Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn); (b) Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Distances inside ML methods

- [[k-Nearest Neighbors]] predicts from the closest training points; changing the distance changes the neighbours.
- [[k-Means Clustering]] assigns points to the nearest centroid under squared Euclidean distance.
- [[Embeddings]] are compared with [[Cosine Similarity]] for retrieval and semantic search.
- [[Attention]] scores queries against keys with a (scaled) dot product.
- [[Support Vector Machines]] with an RBF kernel use $$\exp(-\gamma \lVert x - y \rVert^2)$$, a similarity built from Euclidean distance.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For $$x = (1, 0, 5)$$ and $$y = (3, 3, 4)$$, compute the Manhattan, Euclidean and Chebyshev distances.</summary>

The difference is $$(-2, -3, 1)$$. Manhattan: $$2 + 3 + 1 = 6$$. Euclidean: $$\sqrt{4 + 9 + 1} = \sqrt{14} \approx 3.74$$. Chebyshev: $$\max(2, 3, 1) = 3$$. As always, $$L_\infty \le L_2 \le L_1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Is the cosine distance $$1 - \cos(x, y)$$ a metric? Test it on $$x = (1, 0)$$, $$y = (1, 1)/\sqrt2$$ and $$z = (0, 1)$$.</summary>

No. $$d(x, z) = 1 - 0 = 1$$, but $$d(x, y) = d(y, z) = 1 - 0.707 = 0.293$$, and $$0.293 + 0.293 = 0.586 < 1$$: the triangle inequality fails. The angle $$\arccos(\cos(x, y))$$ is a metric ($$90° = 45° + 45°$$ here).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two features have variances 4 and 1 and are uncorrelated, so $$\Sigma = \mathrm{diag}(4, 1)$$. For $$x - y = (2, 1)$$, compare the Euclidean and Mahalanobis distances.</summary>

Euclidean: $$\sqrt{4 + 1} = \sqrt5 \approx 2.24$$. Mahalanobis: $$\sqrt{2^2/4 + 1^2/1} = \sqrt2 \approx 1.41$$. Each difference is measured in standard deviations of its own feature, so the gap of 2 in the high-variance feature counts only as 1.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An adversarial attack on images may change every pixel, but none by more than $$8/255$$. Which distance describes this budget, and why?</summary>

Chebyshev ($$L_\infty$$): it keeps only the largest coordinate difference, so "no pixel moves by more than $$\epsilon$$" is exactly $$\lVert x' - x \rVert_\infty \le \epsilon$$. Under this budget every pixel may change by the full $$\epsilon$$ at once, which an $$L_2$$ or $$L_1$$ budget of the same $$\epsilon$$ would not allow.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On the wine data, switching from L2 to cosine distance on raw features raised 5-NN accuracy from 70% to 84%, but standardizing raised all four distances above 90%. What is the lesson?</summary>

The scale of the features matters more than the choice among these distances: in raw units one large-valued feature (proline) dominates every norm of the difference. Standardize first, then choose the measure (see [The effect of scale and dimension](#the-effect-of-scale-and-dimension)).

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 3 "Analytic Geometry": norms, inner products, lengths and distances, angles.
- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): L1 vs L2 distance for nearest-neighbour classifiers, with pictures.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 12 "Unsupervised Learning": the discussion of dissimilarity measures in clustering (Euclidean vs correlation-based).

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Figure 3: all the numbers.** Distances on real data. (a) Classifying 178 wines into their 3 cultivars by a vote of the 5 nearest other wines (each wine left out in turn). In raw units one measurement, proline (in the hundreds), swamps the other twelve, and every distance does poorly. After standardizing each feature, accuracy rises to 92–97%. Scale matters more than the choice among these four distances.

(b) Flipper length and body mass of 123 Gentoo penguins are correlated (0.70). Euclidean distance draws circles around the centre and ranks the big penguin at the tip of the cloud (230 mm, 6.05 kg) as the most unusual. Mahalanobis distance draws ellipses that follow the cloud: by that measure the same bird is only 13th, and the most unusual is a heavy bird with average flippers (221 mm, 6.3 kg), unusual for its combination of values rather than its size.

(c) Even after standardizing, the distances often disagree about which wine is nearest. L2 and cosine pick the same wine 77% of the time, L1 and L∞ only 37%.

</div>
