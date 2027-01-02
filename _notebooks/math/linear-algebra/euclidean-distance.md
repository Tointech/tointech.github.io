---
title: Euclidean Distance
updated: 2027-01-02
order: 2
tags: [foundations, geometry]
parents: [Distance Measures]
---

> **Why it matters.** Euclidean distance is the distance you would measure with a ruler, and many ML methods use it. [[Linear Regression]] makes its predictions as close as possible to the true values in this distance, and [[k-Nearest Neighbors]] and [[k-Means Clustering]] use it to decide which points are close. It can mislead in two cases: when the features have different units, and when the vectors have very many entries. This note shows both.

**Builds on:** [[Vectors]] · [[Dot Product and Norms]] · [[Distance Measures]] · [[Cosine Similarity]]<br>**Leads to:** [[k-Nearest Neighbors]] · [[k-Means Clustering]] · [[Principal Component Analysis]] · [[Support Vector Machines]]
{: .nb-path}

## Pythagoras in d dimensions

Euclidean distance is the length of the straight line between two points. To compute it, take the difference between the points along each axis, square the differences, add them up, and take the square root. Every entry of the vectors is treated in the same way. Big differences count more than small ones because they are squared: a difference of 10 adds 100 to the sum, a difference of 1 adds only 1.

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

- **The straight line is shorter than the walk.** It is 5 long, the walk is 3 + 4 = 7.
- **Squares add up, lengths do not.** 3² + 4² = 9 + 16 = 25 = 5².
- **More dimensions, more legs.** With 100 entries there are 100 differences to square and add, and the rule stays the same.

For two vectors $$x$$ and $$y$$ with $$d$$ entries each, where $$x_i$$ and $$y_i$$ are their $$i$$-th entries,

$$
d(x, y) = \lVert x - y \rVert_2 = \sqrt{\sum_{i=1}^{d} (x_i - y_i)^2}.
$$

Here $$d(x, y)$$ is the distance, while $$d$$ alone is the number of entries. The formula is the L2 [[Dot Product and Norms|norm]], the ordinary length, of the difference $$x - y$$. It is a metric in the sense of [[Distance Measures]]: it is never negative and is zero only for equal points, it is the same in both directions, and a detour is never shorter.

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
<figcaption>Figure 1. Left: in 2D the Euclidean distance is the long side of a right triangle, √(3² + 4²) = 5; in d dimensions you add more squared differences. Right: take 1000 points whose coordinates are random numbers between 0 and 1. From a random query point, measure the distance to the nearest and to the farthest of them. The curve shows the gap between the two, divided by the nearest distance and averaged over many queries. In 2D it is about 100: the farthest point is about 100 times as far away as the nearest. In 1000D it is about 0.12: the farthest is only 12% farther away than the nearest. Both axes are logarithmic, so each step on the vertical axis is a factor of 10.</figcaption>
</figure>

For the two points on the left of Figure 1, $$x = (1, 2)$$ and $$y = (4, 6)$$, the differences are $$4 - 1 = 3$$ and $$6 - 2 = 4$$, so the distance is $$\sqrt{9 + 16} = 5$$.

## Links to the dot product and cosine

The squared distance can be written with the two lengths and one dot product ([[Dot Product and Norms]] derives this):

$$
\lVert x - y \rVert^2 = \lVert x \rVert^2 + \lVert y \rVert^2 - 2\, x^\top y .
$$

Check it with $$x = (1, 2)$$ and $$y = (4, 6)$$. We have $$\lVert x \rVert^2 = 1 + 4 = 5$$, $$\lVert y \rVert^2 = 16 + 36 = 52$$ and $$x^\top y = 1 \cdot 4 + 2 \cdot 6 = 16$$. So the squared distance is $$5 + 52 - 2 \cdot 16 = 25 = 5^2$$, as before.

This is useful in two ways.

- **Speed.** To find the distances between all pairs of points, a program needs the lengths and all the dot products $$x^\top y$$. Write the points as the rows of a table $$X$$. Then one matrix product, $$XX^\top$$, computes all these dot products at once ([[Matrices]]), and computers are very fast at matrix products.
- **Link to cosine.** If both vectors have length 1, both squared lengths are 1 and the dot product is the cosine of the angle, so $$\lVert x - y \rVert^2 = 1 + 1 - 2\cos(x, y) = 2 - 2\cos(x, y)$$. A larger cosine means a smaller distance, so both give the same nearest neighbours ([[Cosine Similarity]]).

## Squared or not squared

Many methods leave out the square root and work with the **squared** distance. Two facts make this convenient. First, the square root does not change which point is nearest: if $$25 < 36$$, then also $$5 < 6$$. Second, the squared distance has a simple derivative. With one entry, the derivative of $$(x - y)^2$$ with respect to $$x$$ is $$2(x - y)$$. With many entries, collecting the derivatives for all entries gives the vector $$2(x - y)$$, called the gradient ([[Partial Derivatives and Gradients]]).

The two are not interchangeable, though. The squared distance is not a metric, because it breaks the triangle inequality. Take the points 0, 1 and 2 on a line. The squared distance from 0 to 2 is 4, but going by way of 1 gives only $$1 + 1 = 2$$. And adding up squared distances, as [[k-Means Clustering]] does, gives far points more influence than adding up distances.

## Features with different units

**Metres or centimetres.** Can you change who is "closest" to you just by writing heights in metres instead of centimetres?

Yes. Take three people described by height and income in k€ (thousand euros): A = (170 cm, 50), B = (190 cm, 51), C = (171 cm, 60). Who is closest to A?

The difference between A and B is 20 cm and 1 k€. Between A and C it is 1 cm and 10 k€.

- Height in centimetres: $$d(A, B) = \sqrt{20^2 + 1^2} = 20.02$$, $$d(A, C) = \sqrt{1^2 + 10^2} = 10.05$$. C is closest.
- Height in metres, so that A = (1.70, 50) and the differences in height are 0.2 and 0.01: $$d(A, B) = \sqrt{0.2^2 + 1^2} = 1.02$$, $$d(A, C) = \sqrt{0.01^2 + 10^2} = 10.00$$. B is closest.

The people are the same; only the unit changed. In centimetres the height differences are large numbers and decide the result, in metres the incomes do.

The usual fix is to **standardize** each feature before computing distances. Subtract the average of the feature and divide by its standard deviation, which measures how far the values typically lie from the average:

$$
x_i \leftarrow \frac{x_i - \mu_i}{\sigma_i} .
$$

Here $$\mu_i$$ (mu) is the average of feature $$i$$, $$\sigma_i$$ (sigma) is its standard deviation, and the arrow means "replace by". In metres, both the difference and the standard deviation are 100 times smaller than in centimetres, so their ratio, and with it the distance, no longer depends on the unit. Mahalanobis distance ([[Distance Measures]]) also takes into account that features such as height and weight rise and fall together.

## Distances in high dimensions

For random points with many entries, the nearest and the farthest neighbour end up at almost the same distance, as Figure 1 shows on the right.

The reason is that a squared distance is a sum with one term per entry. With 2 entries, both terms can happen to be small, and the points land very close. With 1000 entries it almost never happens that nearly all terms are small. Large and small terms balance out, and every pair gets nearly the same total. Take two points whose entries are random numbers between 0 and 1. Their squared distance is on average

- $$0.33$$ in 2 dimensions, with a standard deviation of $$0.28$$, which is 84% of the average;
- $$167$$ in 1000 dimensions, with a standard deviation of $$6$$, which is only 4% of the average.

When all distances are nearly equal, a small disturbance of the data can change which point is nearest. Methods that rely on nearest neighbours then become unreliable. One remedy is to first describe each input by fewer, more informative numbers. [[Principal Component Analysis]] and [[Embeddings]] do this.

Real data are usually less extreme, because their entries depend on each other. In an image, for example, neighbouring pixels tend to have similar values. Take the 1797 images of handwritten digits from [[Vectors]], each a vector of 64 pixel values, and compute the gap of Figure 1, (farthest − nearest) / nearest, with each image in turn as the query. The middle value (median) is about 3.1, so the farthest image is about 4 times as far away as the nearest. For 1797 random points with 64 entries between 0 and 1 the gap is only about 0.6. The neighbours are also meaningful: for 98.8% of the images the nearest other image shows the same digit. What counts is how many directions the data really vary in, not how many entries the vectors have.

Raw pixels have a second problem: two images can be close or far in pixel values without looking similar or different to us. Figure 2 shows an image and three changed copies. If each image is treated as one long vector of pixel values, all three copies are at the same Euclidean distance from the original.

<figure class="nb-fig">
<img src="/assets/img/notebook/euclidean-distance-same-l2-distance.jpg" alt="Four versions of a computer-rendered portrait of a woman, labelled original, shifted, messed up and darkened. The shifted copy is moved by a few pixels, the messed-up copy has black rectangles over both eyes and the mouth, and the darkened copy is uniformly darker." width="680" loading="lazy">
<figcaption>Figure 2. An image (left) and three altered copies: shifted by a few pixels, with eyes and mouth blacked out, and uniformly darkened. All three have the same Euclidean (L2) distance from the original, although a person would call the shifted and darkened copies nearly identical to it and the blacked-out one clearly different. The distance compares the pixels at each position; it does not know what the image shows.
<span class="nb-credit">Source: Andrej Karpathy, <a href="https://cs231n.github.io/classification/">CS231n: Image Classification</a>, Stanford. MIT licence.</span></figcaption>
</figure>

## Euclidean distance inside ML

Many methods minimize or compare squared Euclidean distances, even when their description does not mention a distance. Each has its own note later in the book.

- [[Linear Regression]] predicts numbers, such as house prices. Put all the true values into one vector $$y$$ and all the predictions into another, $$X\theta$$, where $$X$$ holds the data and $$\theta$$ the weights. Training finds the weights with the smallest squared distance $$\lVert y - X\theta \rVert^2$$. This is called **least squares**.
- [[Principal Component Analysis]] describes each point by a few numbers and then rebuilds the point from them. It picks the description for which the squared distances between the original and the rebuilt points add up to the least.
- [[Support Vector Machines]] separate two classes with a boundary that stays as far as possible, in Euclidean distance, from the nearest points of both. They can also use the similarity $$\exp(-\gamma \lVert x - y \rVert^2)$$, which falls from 1 toward 0 as the distance grows; the positive number $$\gamma$$ sets how fast.
- [[Gaussian Mixture Models and EM]] uses bell-shaped distributions. If such a bell has the same width in every direction, its height at a point $$x$$ depends only on the squared distance $$\lVert x - \mu \rVert^2$$ to its centre $$\mu$$.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Compute the Euclidean distance between $$x = (1, 2, 2)$$ and $$y = (4, 6, 2)$$.</summary>

The difference is $$(3, 4, 0)$$, so $$d = \sqrt{9 + 16 + 0} = 5$$. The third entries are equal, so they add nothing.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">To find the k nearest neighbours of a point, you only need to rank distances. Does it matter whether you use the distance $$d$$ or its square $$d^2$$?</summary>

No. For non-negative numbers, a larger number has a larger square, so the order of the distances stays the same and the same neighbours come out. Using $$d^2$$ also saves computing a square root for each comparison. It does matter when distances are added up, as in k-means, because squaring gives the large ones more influence (see [Squared or not squared](#squared-or-not-squared)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two features: income in dollars (range about 100,000) and age in years (range about 60). Which one decides who is nearest, and what is the fix?</summary>

Income. A gap of 5,000 dollars adds $$5{,}000^2 = 25{,}000{,}000$$ to the squared distance, while the largest possible gap in age adds only $$60^2 = 3{,}600$$. Standardize each feature before computing distances: subtract its average and divide by its standard deviation, $$x_i \leftarrow (x_i - \mu_i)/\sigma_i$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">For unit vectors $$\lVert x \rVert = \lVert y \rVert = 1$$, write $$\lVert x - y \rVert^2$$ using the cosine similarity.</summary>

$$\lVert x - y \rVert^2 = \lVert x \rVert^2 + \lVert y \rVert^2 - 2\,x^\top y = 1 + 1 - 2\cos\theta = 2 - 2\cos\theta$$, where $$\theta$$ is the angle between them. So for vectors of length 1, ranking by Euclidean distance and ranking by [[Cosine Similarity]] give the same order.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is nearest-neighbour search on raw pixels a poor way to find similar images?</summary>

Mainly because the distance compares pixels position by position and does not know what the image shows: a slightly shifted copy can be as far away as one with the eyes blacked out (Figure 2). The many entries add a second problem: the more independent directions the images vary in, the closer together the nearest and farthest distances get. Small, centred images such as the digits in [[Vectors]] are a case where raw pixels still work. In general, compare [[Embeddings]] instead, vectors that a model has learned so that images with similar content lie close together.

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 3 "Analytic Geometry": norms and "Lengths and Distances".
- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): nearest-neighbour classification with L1 and L2 distances, and why pixel distances are a poor notion of similarity.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 2, the K-nearest neighbors discussion, and ch. 12 on scaling variables before clustering.
