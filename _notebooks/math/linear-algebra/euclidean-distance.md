---
title: Euclidean Distance
updated: 2027-01-01
order: 2
tags: [foundations, geometry]
parents: [Distance Measures]
---

> **Why it matters.** Euclidean distance is the distance you would measure with a ruler, and many ML methods use it. Least squares minimizes it, k-means and k-nearest neighbours are built on it, and Gaussian densities and RBF kernels are functions of it. Knowing its two weak spots, feature scale and high dimension, saves a lot of debugging.

**Builds on:** [[Vectors]] · [[Dot Product and Norms]] · [[Distance Measures]] · [[Cosine Similarity]]<br>**Leads to:** [[k-Nearest Neighbors]] · [[k-Means Clustering]] · [[Principal Component Analysis]] · [[Support Vector Machines]]
{: .nb-path}

## Pythagoras in d dimensions

It is the length of the straight line between two points, Pythagoras' theorem applied once per coordinate: walk the difference along each axis, square the legs, add them up, take the square root. Every coordinate counts equally, and big differences count more than small ones because they are squared.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/euclidean-distance.svg" alt="" width="120" height="84">
<div markdown="1">

**Across town.** To get from one corner to another you walk 3 blocks across and 4 blocks up. How long is the straight line between them: 7, 5, or something else?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[1,1],"b":[4,5],"show":"distance","play":"legs"}'></div>
<figcaption>Press Play. From the tip of a = (1, 1) to the tip of b = (4, 5): 3 across, 4 up, then the straight line (green), 5 long. Drag the tips to try other pairs.</figcaption>
</figure>

What to notice:

- **The straight line is shorter than the walk.** 5, not 3 + 4 = 7.
- **Squares add up, lengths do not.** 3² + 4² = 9 + 16 = 25 = 5².
- **More dimensions, more legs.** With 100 coordinates there are 100 legs, and the rule stays the same.

For $$x, y \in \mathbb{R}^d$$,

$$
d(x, y) = \lVert x - y \rVert_2 = \sqrt{\sum_{i=1}^{d} (x_i - y_i)^2}.
$$

It is a true metric (non-negative, symmetric, triangle inequality) and it is the L2 [[Dot Product and Norms|norm]] of the difference vector.

<figure class="nb-fig">
<svg viewBox="0 0 600 268" width="600" role="img" aria-label="Left: Euclidean distance as the hypotenuse of a right triangle. Right: relative contrast between nearest and farthest neighbour shrinks with dimension">
<line class="grid" x1="50" y1="240" x2="50" y2="45"/>
<line class="grid" x1="80" y1="240" x2="80" y2="45"/>
<line class="grid" x1="110" y1="240" x2="110" y2="45"/>
<line class="grid" x1="140" y1="240" x2="140" y2="45"/>
<line class="grid" x1="170" y1="240" x2="170" y2="45"/>
<line class="grid" x1="200" y1="240" x2="200" y2="45"/>
<line class="grid" x1="230" y1="240" x2="230" y2="45"/>
<line class="grid" x1="50" y1="240" x2="230" y2="240"/>
<line class="grid" x1="50" y1="210" x2="230" y2="210"/>
<line class="grid" x1="50" y1="180" x2="230" y2="180"/>
<line class="grid" x1="50" y1="150" x2="230" y2="150"/>
<line class="grid" x1="50" y1="120" x2="230" y2="120"/>
<line class="grid" x1="50" y1="90" x2="230" y2="90"/>
<line class="grid" x1="50" y1="60" x2="230" y2="60"/>
<line class="ax" x1="50" y1="240" x2="239" y2="240"/>
<line class="ax" x1="50" y1="240" x2="50" y2="39"/>
<text class="ts tc" x="80" y="254">1</text>
<text class="ts tc" x="110" y="254">2</text>
<text class="ts tc" x="140" y="254">3</text>
<text class="ts tc" x="170" y="254">4</text>
<text class="ts tc" x="200" y="254">5</text>
<text class="ts tc" x="230" y="254">6</text>
<text class="ts tc" x="40" y="214">1</text>
<text class="ts tc" x="40" y="184">2</text>
<text class="ts tc" x="40" y="154">3</text>
<text class="ts tc" x="40" y="124">4</text>
<text class="ts tc" x="40" y="94">5</text>
<text class="ts tc" x="40" y="64">6</text>
<path class="fm" d="M80,180 L170,180 L170,60 Z"/>
<line class="c2 thick" x1="80" y1="180" x2="170" y2="180"/>
<line class="c3 thick" x1="170" y1="180" x2="170" y2="60"/>
<line class="c1 thick" x1="80" y1="180" x2="170" y2="60"/>
<path class="ax" d="M160,180 L160,170 L170,170"/>
<circle class="f1" cx="80" cy="180" r="4.5"/>
<circle class="f1" cx="170" cy="60" r="4.5"/>
<text class="t" x="58" y="198">x = (1, 2)</text>
<text class="t" x="178" y="54">y = (4, 6)</text>
<text class="t tc" x="128" y="174">3</text>
<text class="t" x="178" y="124">4</text>
<text class="t tc" x="113" y="108">√(3² + 4²) = 5</text>
<text class="tb tc" x="150" y="20">Pythagoras in 2D</text>
<line class="grid" x1="360" y1="230" x2="580" y2="230"/>
<text class="ts" x="354" y="234" text-anchor="end">0.1</text>
<line class="grid" x1="360" y1="182.5" x2="580" y2="182.5"/>
<text class="ts" x="354" y="186.5" text-anchor="end">1</text>
<line class="grid" x1="360" y1="135" x2="580" y2="135"/>
<text class="ts" x="354" y="139" text-anchor="end">10</text>
<line class="grid" x1="360" y1="87.5" x2="580" y2="87.5"/>
<text class="ts" x="354" y="91.5" text-anchor="end">100</text>
<line class="grid" x1="360" y1="40" x2="580" y2="40"/>
<text class="ts" x="354" y="44" text-anchor="end">1000</text>
<line class="ax" x1="360" y1="230" x2="580" y2="230"/>
<line class="ax" x1="360" y1="230" x2="360" y2="40"/>
<text class="ts tc" x="360" y="244">2</text>
<text class="ts tc" x="417" y="244">10</text>
<text class="ts tc" x="498.5" y="244">100</text>
<text class="ts tc" x="580" y="244">1000</text>
<path class="c1 thick" d="M360,86.7 L374.4,116.8 L392.4,140.5 L417,160.8 L441.5,175.3 L473.9,190.4 L498.5,199.3 L523,208.2 L555.5,218.6 L580,226.3"/>
<circle class="f1" cx="360" cy="86.7" r="3"/>
<circle class="f1" cx="374.4" cy="116.8" r="3"/>
<circle class="f1" cx="392.4" cy="140.5" r="3"/>
<circle class="f1" cx="417" cy="160.8" r="3"/>
<circle class="f1" cx="441.5" cy="175.3" r="3"/>
<circle class="f1" cx="473.9" cy="190.4" r="3"/>
<circle class="f1" cx="498.5" cy="199.3" r="3"/>
<circle class="f1" cx="523" cy="208.2" r="3"/>
<circle class="f1" cx="555.5" cy="218.6" r="3"/>
<circle class="f1" cx="580" cy="226.3" r="3"/>
<text class="t tc" x="470" y="262">dimension d (log scale)</text>
<text class="tb tc" x="470" y="20">(farthest − nearest) / nearest</text>
</svg>
<figcaption>Figure 1. Left: in 2D the Euclidean distance is the hypotenuse, √(3² + 4²) = 5; in d dimensions you just add more squared legs. Right: for 1000 uniform random points in the unit cube, the gap between the farthest and the nearest point (relative to the nearest, averaged over random query points) falls from about 100 in 2D to about 0.12 in 1000D, so "nearest" means less and less.</figcaption>
</figure>

For example, $$x = (1, 2)$$ and $$y = (4, 6)$$ have differences $$3$$ and $$4$$, so $$d = \sqrt{9 + 16} = 5$$.

## Links to the dot product and cosine

Expanding the square writes a distance in terms of lengths and one dot product:

$$
\lVert x - y \rVert^2 = \lVert x \rVert^2 + \lVert y \rVert^2 - 2\, x^\top y,
$$

Check it on the example above: $$\lVert x \rVert^2 = 5$$, $$\lVert y \rVert^2 = 52$$, $$x^\top y = 16$$, so $$5 + 52 - 32 = 25 = 5^2$$.

This is useful in two ways.

- **Speed.** To find the distances between all pairs of points, a library needs all the dot products $$x^\top y$$. With the points stored as rows of $$X$$, one matrix product $$XX^\top$$ contains all of them.
- **Link to cosine.** For unit vectors both squared lengths are 1 and the dot product is the cosine, so $$\lVert x - y \rVert^2 = 2 - 2\cos(x, y)$$. A larger cosine means a smaller distance, so both give the same nearest neighbours ([[Cosine Similarity]]).

## Squared or not squared

The **squared** distance is usually what is minimized (it is smooth and its gradient is simply $$2(x - y)$$); the square root does not change which point is nearest. Keep the two apart, though: k-means minimizes squared distances, and $$d^2$$ is not a metric (it breaks the triangle inequality).

## Features with different units

**Metres or centimetres.** Can you change who is "closest" to you just by writing heights in metres instead of centimetres?

Each coordinate enters in its own units, so a feature measured in large numbers dominates. Fix: standardize each feature, $$x_i \leftarrow (x_i - \mu_i)/\sigma_i$$, before computing distances. (Mahalanobis distance goes further and also undoes correlations.)

Three people as (height, income in k€): A = (170 cm, 50), B = (190 cm, 51), C = (171 cm, 60). Who is closest to A?

- Height in centimetres: $$d(A, B) = \sqrt{20^2 + 1^2} = 20.02$$, $$d(A, C) = \sqrt{1^2 + 10^2} = 10.05$$. Answer: C.
- Height in metres, (1.70, 50) etc.: $$d(A, B) = \sqrt{0.2^2 + 1^2} = 1.02$$, $$d(A, C) = \sqrt{0.01^2 + 10^2} = 10.00$$. Answer: B.

Nothing about the people changed, only the units. Standardizing removes this arbitrariness.

## Distances in high dimensions

For random data in high dimensions, the nearest and farthest neighbours end up at almost the same distance (Figure 1, right).

The reason is that a squared distance is a sum with one term per coordinate. With few coordinates, a pair of points can be lucky in all of them and land very close. With many coordinates, large and small terms balance out, and every pair gets nearly the same total. For two uniform random points in the unit cube, the squared distance is about

- $$0.33 \pm 0.28$$ in 2 dimensions: the spread is 84% of the average;
- $$167 \pm 6$$ in 1000 dimensions: the spread is only 4% of the average.

(The number after ± is the standard deviation.) When all distances are nearly equal, being "nearest" says little, so nearest-neighbour methods on raw high-dimensional inputs become unreliable. Learned low-dimensional representations ([[Principal Component Analysis]], [[Embeddings]]) help.

Real data are usually less extreme, because their coordinates depend on each other. For the 1797 digit images of [[Vectors]], 64 pixels each, the relative gap, defined as in Figure 1, is about 3.1 (each image in turn as the query, median); for 1797 uniform random points in 64 dimensions it is about 0.6. And for 98.8% of the images the nearest other image is the same digit. What counts is how many directions the data really vary in, not how many coordinates they have.

Raw pixels show a second problem: the distance between two inputs need not track what we mean by similar. Figure 2 shows an image and three edits of it that are all at the same Euclidean distance from the original, treating each image as one long vector of pixel values.

<figure class="nb-fig">
<img src="/assets/img/notebook/euclidean-distance-same-l2-distance.jpg" alt="Four versions of a computer-rendered portrait of a woman, labelled original, shifted, messed up and darkened. The shifted copy is moved by a few pixels, the messed-up copy has black rectangles over both eyes and the mouth, and the darkened copy is uniformly darker." width="680" loading="lazy">
<figcaption>Figure 2. An image (left) and three altered copies: shifted by a few pixels, with eyes and mouth blacked out, and uniformly darkened. All three are the same L2 pixel distance from the original, although a person would call the shifted and darkened copies nearly identical to it and the blacked-out one clearly different. Distances between raw inputs measure pixel overlap, not content.
<span class="nb-credit">Source: Andrej Karpathy, <a href="https://cs231n.github.io/classification/">CS231n: Image Classification</a>, Stanford. MIT licence.</span></figcaption>
</figure>

## Euclidean distance inside ML

Many methods minimize or compare squared Euclidean distances, often without saying so.

- [[Linear Regression]]: least squares minimizes the squared Euclidean length of the residual vector $$\lVert y - X\theta \rVert^2$$.
- [[Principal Component Analysis]] finds the subspace that minimizes squared Euclidean reconstruction error.
- [[Support Vector Machines]] with an RBF kernel use $$\exp(-\gamma \lVert x - y \rVert^2)$$; the margin is a Euclidean distance too.
- [[Gaussian Mixture Models and EM]]: an isotropic Gaussian density depends on $$x$$ only through $$\lVert x - \mu \rVert^2$$.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Compute the Euclidean distance between $$x = (1, 2, 2)$$ and $$y = (4, 6, 2)$$.</summary>

The difference is $$(3, 4, 0)$$, so $$d = \sqrt{9 + 16 + 0} = 5$$. The third coordinate agrees and adds nothing.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">k-nearest neighbours only needs to rank distances. Does it matter whether you use $$d$$ or $$d^2$$?</summary>

No. Squaring is increasing for non-negative numbers, so it keeps the order of the distances and the same neighbours come out. Using $$d^2$$ saves a square root per comparison. It does matter when distances are added up or weighted, as in k-means' objective or an RBF kernel (see [Squared or not squared](#squared-or-not-squared)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two features: income in dollars (range about 100,000) and age in years (range about 60). Which one decides who is nearest, and what is the fix?</summary>

Income. A gap of a few thousand dollars outweighs any possible gap in age, because each coordinate enters in its own units. Standardize each feature, $$x_i \leftarrow (x_i - \mu_i)/\sigma_i$$, before computing distances.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">For unit vectors $$\lVert x \rVert = \lVert y \rVert = 1$$, write $$\lVert x - y \rVert^2$$ using the cosine similarity.</summary>

$$\lVert x - y \rVert^2 = \lVert x \rVert^2 + \lVert y \rVert^2 - 2\,x \cdot y = 2 - 2\cos\theta$$. On normalized embeddings, ranking by Euclidean distance and ranking by [[Cosine Similarity]] give the same order.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is nearest-neighbour search on raw pixels a poor way to find similar images?</summary>

Mainly because pixel distance measures pixel overlap, not content: a shifted copy of an image can be as far away as one with the eyes blacked out (Figure 2). High dimension adds a second problem: the more independent directions the images vary in, the closer together the nearest and farthest distances get. Small, centred images such as the digits in [[Vectors]] are a case where raw pixels still work. In general, compare learned [[Embeddings]] instead.

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 3 "Analytic Geometry": norms and "Lengths and Distances".
- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): nearest-neighbour classification with L1 and L2 distances, and why pixel distances are a poor notion of similarity.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 2, the K-nearest neighbors discussion, and ch. 12 on scaling variables before clustering.
