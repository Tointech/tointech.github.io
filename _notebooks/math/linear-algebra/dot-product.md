---
title: Dot Product and Norms
updated: 2026-12-27
order: 2
tags: [linear-algebra]
aliases: [Dot Product, Norm, Norms]
---

> **Why it matters.** The dot product is how a model asks "how much do these two vectors agree?" It is the score inside every neuron, every similarity search and every attention head. Norms answer the companion question "how big is this vector?" — needed for distances, regularization and gradient clipping.

**Builds on:** [[Vectors]]<br>**Leads to:** [[Matrices]] · [[Cosine Similarity]] · [[Euclidean Distance]] · [[Attention]]
{: .nb-path}

## An alignment score

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/dot-product.svg" alt="" width="120" height="84">
<div markdown="1">

**One arrow turns.** Two arrows start at the same point. You keep their lengths and turn one of them. In which position do they "agree" the most? When do they not agree at all?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[3,1],"b":[1,2],"show":"dot","projection":true,"play":"turn"}'></div>
<figcaption>Press Play and watch the number a·b while b turns. At the start, a = (3, 1) and b = (1, 2) give a·b = 5 at a 45° angle. The green arrow is the shadow of b on the line of a: (1.5, 0.5), of length a·b / ‖a‖ ≈ 1.58.</figcaption>
</figure>

What to notice:

- **Same direction: the largest value.** Here that is ‖a‖‖b‖ ≈ 7.07.
- **Right angle: exactly zero.** Press “b ⟂ a” to see it. The shadow has shrunk to a point.
- **Past 90°: negative.** The shadow points backwards.

Multiply two vectors entry by entry and add up the results. If the two vectors point the same way, the big entries line up and the sum is large and positive. If they are perpendicular, the products cancel to zero. If they point in opposite directions, the sum is negative.

So the dot product is an **alignment score** that also grows with the lengths of the vectors. Divide the lengths out and you get the pure angle — that is [[Cosine Similarity]].

## Two formulas for one number

For $$\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$$:

$$
\mathbf{a} \cdot \mathbf{b} = \mathbf{a}^\top \mathbf{b} = \sum_{i=1}^{n} a_i b_i = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta ,
$$

where $$\theta$$ is the angle between the arrows. The first form is how you compute it; the second is what it means.

- $$\mathbf{a} \cdot \mathbf{b} > 0$$: angle below 90°. $$= 0$$: **orthogonal**. $$< 0$$: angle above 90°.
- $$\mathbf{a} \cdot \mathbf{a} = \lVert \mathbf{a} \rVert^2$$, so length is a dot product in disguise.

Take $$\mathbf{a} = (3, 1)$$ and $$\mathbf{b} = (1, 2)$$ (the widget's starting point above): $$\mathbf{a} \cdot \mathbf{b} = 3 \cdot 1 + 1 \cdot 2 = 5$$, and $$\cos\theta = 5 / (\sqrt{10}\sqrt{5}) = 5/\sqrt{50} \approx 0.707$$, so $$\theta = 45°$$. And $$(3, 1) \cdot (-1, 3) = -3 + 3 = 0$$, so $$(-1, 3)$$ is perpendicular to $$\mathbf{a}$$.

### Why the sum of products measures the angle

Draw the triangle made by the two arrows and the line between their tips. You can compute the length of that third side in two ways: with the angle (a school formula) or with the coordinates. Both must give the same number, and that forces $$\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert \cos\theta$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Why it works: the law of cosines</summary>

It is not obvious that "multiply entries and add" has anything to do with angles. The link is the **law of cosines**, the school-geometry version of Pythagoras for any triangle. Put $$\mathbf{a}$$ and $$\mathbf{b}$$ tail to tail. The third side of the triangle is $$\mathbf{a} - \mathbf{b}$$, and the law of cosines says

$$
\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2\,\lVert \mathbf{a} \rVert\, \lVert \mathbf{b} \rVert \cos\theta .
$$

(For $$\theta = 90°$$ the last term vanishes and this is Pythagoras.) Now expand the same left side with algebra instead of geometry. A squared length is a vector dotted with itself, and the dot product distributes like ordinary multiplication:

$$
\lVert \mathbf{a} - \mathbf{b} \rVert^2 = (\mathbf{a} - \mathbf{b}) \cdot (\mathbf{a} - \mathbf{b})
$$

$$
= \mathbf{a} \cdot \mathbf{a} - 2\, \mathbf{a} \cdot \mathbf{b} + \mathbf{b} \cdot \mathbf{b}
$$

$$
= \lVert \mathbf{a} \rVert^2 - 2\, \mathbf{a} \cdot \mathbf{b} + \lVert \mathbf{b} \rVert^2 .
$$

The two right sides are equal. Cancel $$\lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2$$ from both and divide by $$-2$$:

$$
\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert\, \lVert \mathbf{b} \rVert \cos\theta .
$$

So the cheap coordinate formula secretly computes lengths times the cosine of the angle. Check with $$\mathbf{a} = (3, 1)$$, $$\mathbf{b} = (1, 2)$$: $$\mathbf{a} - \mathbf{b} = (2, -1)$$ has squared length 5, and $$10 + 5 - 2\sqrt{10}\sqrt{5}\cos 45° = 15 - 10 = 5$$. ✓

</details>

### Angles in 768 dimensions: Cauchy–Schwarz

In 2-D and 3-D the angle exists before the formula. In $$\mathbb{R}^{768}$$ nobody can draw it, so we turn the formula around and *define* the angle by $$\cos\theta = \mathbf{a} \cdot \mathbf{b} / (\lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert)$$. That only makes sense if the ratio always lies in $$[-1, 1]$$, which is the **Cauchy–Schwarz inequality**:

$$
\lvert \mathbf{a} \cdot \mathbf{b} \rvert \le \lVert \mathbf{a} \rVert\, \lVert \mathbf{b} \rVert .
$$

You saw this in the figure: however you turn b, the dot product never passes ‖a‖‖b‖. It gets there only when the two arrows lie on one line.

<details class="nb-more" markdown="1">
<summary markdown="span">The proof, and when the two sides are equal</summary>

The proof is one observation. For any number $$t$$, a squared length cannot be negative:

$$
0 \le \lVert \mathbf{a} - t\,\mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 - 2t\, (\mathbf{a} \cdot \mathbf{b}) + t^2 \lVert \mathbf{b} \rVert^2 .
$$

The right side is a parabola in $$t$$ that never dips below zero, so it has at most one real root, and its discriminant is $$\le 0$$: $$4(\mathbf{a} \cdot \mathbf{b})^2 - 4\lVert \mathbf{a} \rVert^2 \lVert \mathbf{b} \rVert^2 \le 0$$. That is the inequality. Equality needs $$\mathbf{a} = t\,\mathbf{b}$$ for some $$t$$. So for fixed lengths the dot product is largest when the two vectors point the same way ($$t > 0$$) and most negative when they point in opposite directions ($$t < 0$$). This one fact is why the gradient is the direction of steepest ascent ([[Partial Derivatives and Gradients]]) and why [[Cosine Similarity]] is bounded by 1.

</details>

## Projection

How much of $$\mathbf{b}$$ points along $$\mathbf{a}$$? Drop a perpendicular from the tip of $$\mathbf{b}$$ onto the line through $$\mathbf{a}$$. The "shadow" has length $$\lVert \mathbf{b} \rVert \cos\theta$$ (adjacent side of a right triangle), and replacing $$\cos\theta$$ by the dot-product formula gives

$$
\text{shadow length} = \lVert \mathbf{b} \rVert \cos\theta = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert}, \qquad
\text{projection vector } \mathbf{p} = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert^2}\, \mathbf{a} .
$$

The vector form is the length times the unit vector $$\mathbf{a} / \lVert \mathbf{a} \rVert$$. For our pair: length $$5/\sqrt{10} \approx 1.58$$; as a vector, $$(5/10)\,\mathbf{a} = (1.5, 0.5)$$.

What is left over, $$\mathbf{b} - \mathbf{p}$$, is perpendicular to $$\mathbf{a}$$: $$\mathbf{a} \cdot (\mathbf{b} - \mathbf{p}) = \mathbf{a} \cdot \mathbf{b} - \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert^2} \lVert \mathbf{a} \rVert^2 = 0$$. Here $$\mathbf{b} - \mathbf{p} = (-0.5, 1.5)$$, a multiple of the perpendicular $$(-1, 3)$$ found above (the dashed drop line in the widget). So every vector splits into "the part along $$\mathbf{a}$$" plus "the part orthogonal to $$\mathbf{a}$$" — the move behind least squares ([[Linear Regression]] projects the targets onto the span of the features) and [[PCA]] (project the data onto a few directions).

## Norms: three ways to measure size

A **norm** $$\lVert \mathbf{x} \rVert$$ measures size. The three you meet in ML are

$$
\lVert \mathbf{x} \rVert_1 = \sum_i \lvert x_i \rvert, \qquad
\lVert \mathbf{x} \rVert_2 = \sqrt{\textstyle\sum_i x_i^2}, \qquad
\lVert \mathbf{x} \rVert_\infty = \max_i \lvert x_i \rvert .
$$

Plain $$\lVert \mathbf{x} \rVert$$ means L2. For $$\mathbf{a} = (3, 1)$$: $$\lVert \mathbf{a} \rVert_1 = 4$$, $$\lVert \mathbf{a} \rVert_2 \approx 3.16$$, $$\lVert \mathbf{a} \rVert_\infty = 3$$ (always $$\ge$$ in this order).

<figure class="nb-fig">
<div class="nb-widget" data-widget="lp-ball" data-config='{"v":[3,1]}'></div>
<figcaption>Press Play. The arrow v = (3, 1) stays put while the ruler changes: its size is 4 in L1 (p = 1), 3.16 in L2 (p = 2) and 3 in L∞. The orange curve shows all points of that same size: a diamond, a circle, a square.</figcaption>
</figure>

<figure class="nb-fig">
<svg viewBox="0 0 530 240" width="530" role="img" aria-label="Unit balls of the L1, L2 and L-infinity norms">
<line class="ax" x1="8" y1="120" x2="232" y2="120"/>
<line class="ax" x1="120" y1="232" x2="120" y2="8"/>
<path class="c3" d="M200,40 L40,40 L40,200 L200,200 Z"/>
<path class="c1 thick" d="M200,120 L199.7,113 L198.8,106.1 L197.3,99.3 L195.2,92.6 L192.5,86.2 L189.3,80 L185.5,74.1 L181.3,68.6 L176.6,63.4 L171.4,58.7 L165.9,54.5 L160,50.7 L153.8,47.5 L147.4,44.8 L140.7,42.7 L133.9,41.2 L127,40.3 L120,40 L113,40.3 L106.1,41.2 L99.3,42.7 L92.6,44.8 L86.2,47.5 L80,50.7 L74.1,54.5 L68.6,58.7 L63.4,63.4 L58.7,68.6 L54.5,74.1 L50.7,80 L47.5,86.2 L44.8,92.6 L42.7,99.3 L41.2,106.1 L40.3,113 L40,120 L40.3,127 L41.2,133.9 L42.7,140.7 L44.8,147.4 L47.5,153.8 L50.7,160 L54.5,165.9 L58.7,171.4 L63.4,176.6 L68.6,181.3 L74.1,185.5 L80,189.3 L86.2,192.5 L92.6,195.2 L99.3,197.3 L106.1,198.8 L113,199.7 L120,200 L127,199.7 L133.9,198.8 L140.7,197.3 L147.4,195.2 L153.8,192.5 L160,189.3 L165.9,185.5 L171.4,181.3 L176.6,176.6 L181.3,171.4 L185.5,165.9 L189.3,160 L192.5,153.8 L195.2,147.4 L197.3,140.7 L198.8,133.9 L199.7,127 L200,120"/>
<path class="c2" d="M200,120 L120,40 L40,120 L120,200 Z"/>
<text class="ts" x="204" y="134">1</text>
<line class="c2" x1="250" y1="70" x2="274" y2="70"/>
<text class="t" x="282" y="74">L1: ‖x‖₁ = |x₁| + |x₂| = 1</text>
<line class="c1 thick" x1="250" y1="100" x2="274" y2="100"/>
<text class="t" x="282" y="104">L2: ‖x‖₂ = √(x₁² + x₂²) = 1</text>
<line class="c3" x1="250" y1="130" x2="274" y2="130"/>
<text class="t" x="282" y="134">L∞: max(|x₁|, |x₂|) = 1</text>
<text class="ts" x="250" y="170">Each curve is a “unit circle”</text>
<text class="ts" x="250" y="186">for a different way to measure length.</text>
</svg>
<figcaption>Figure 1. All points with norm 1 under three norms. L1 has corners on the axes — that is why an L1 penalty pushes weights to exactly zero (sparsity).</figcaption>
</figure>

### Why L1 gives sparse weights

Both penalties pull every weight toward 0. The L2 pull fades as the weight gets small, so the weight shrinks but almost never reaches 0. The L1 pull stays equally strong all the way down, so weak weights land exactly on 0.

<details class="nb-more" markdown="1">
<summary markdown="span">The full argument</summary>

[[Regularization]] adds an L2 ($$\lVert \mathbf{w} \rVert_2^2$$, weight decay) or L1 ($$\lVert \mathbf{w} \rVert_1$$, sparsity) penalty to the loss. A penalty pulls every weight toward 0, and the two norms pull differently. The L2 penalty $$\lambda \lVert \mathbf{w} \rVert_2^2$$ has derivative $$2\lambda w_i$$ in coordinate $$i$$: the pull fades as $$w_i$$ gets small, so weights shrink but almost never reach exactly 0. The L1 penalty $$\lambda \lVert \mathbf{w} \rVert_1$$ has derivative $$\lambda \cdot \mathrm{sign}(w_i)$$: a constant pull no matter how small $$w_i$$ is, so a weight whose loss gradient is weaker than $$\lambda$$ is driven all the way to 0 and stays there. In the picture: the loss contours usually first touch the L1 diamond at a corner, where some coordinates are exactly zero; the round L2 ball has no corners to catch them. Figure 2a–b shows the difference on a real regression.

</details>

## Distance and similarity from dot products

The distance between two points is the norm of their difference, $$\lVert \mathbf{a} - \mathbf{b} \rVert$$ ([[Euclidean Distance]]). It expands into dot products: $$\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 - 2\,\mathbf{a}\cdot\mathbf{b} + \lVert \mathbf{b} \rVert^2 = 10 - 10 + 5 = 5$$ for our pair, matching $$\mathbf{a} - \mathbf{b} = (2, -1)$$ directly. When all vectors are normalized to length 1, this is $$2 - 2\,\mathbf{a}\cdot\mathbf{b}$$, which is how nearest-neighbour search on normalized embeddings reduces to a dot product.

The dot product is not a similarity by itself: a long vector has large dot products with everything. Normalize first if you only care about direction; that is [[Cosine Similarity]], the standard similarity for [[Embeddings]].

[[Matrices|Matrix multiplication]] is a whole table of dot products: entry $$(i, j)$$ is row $$i$$ dotted with column $$j$$.

## Why attention divides by √d

**4 entries or 1,024.** Take two random vectors with 4 entries each, then two with 1,024 entries each. The entries are equally large. Whose dot product is typically bigger, and by how much?

The long ones, but only 16 times bigger, not 256 times. Positive and negative terms partly cancel, so the typical size grows like $$\sqrt{d}$$: about 2 for 4 entries and 32 for 1,024. Attention divides by $$\sqrt{d}$$ to undo exactly this growth.

<details class="nb-more" markdown="1">
<summary markdown="span">The calculation</summary>

[[Attention]] scores every query against every key with a dot product $$\mathbf{q} \cdot \mathbf{k} / \sqrt{d}$$. Dot products grow with dimension. If $$\mathbf{q}$$ and $$\mathbf{k}$$ have $$d$$ independent entries with mean 0 and variance 1, then $$\mathbf{q} \cdot \mathbf{k} = \sum_i q_i k_i$$ has variance $$d$$, i.e. a typical size of $$\sqrt{d}$$. Why: each product $$q_i k_i$$ has mean 0 and variance $$\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1 \cdot 1 = 1$$, and the variances of $$d$$ independent terms add up to $$d$$. Dividing by $$\sqrt{d}$$ brings the scores back to variance 1. (Equivalently: two random *unit* vectors in high dimension are almost orthogonal, with cosine about $$1/\sqrt{d}$$.)

</details>

Figure 2c checks this by simulation. Figure 2a–b shows the two penalty paths from [Why L1 gives sparse weights](#why-l1-gives-sparse-weights).

<figure class="nb-fig">
<img src="/assets/img/notebook/dot-product-penalties-and-scaling.png" alt="Three panels. a: the 12 weights of a linear regression on wine data against the strength of an L2 penalty on a log axis; the curves glide smoothly toward zero and come close to it only at the far right. b: the same weights against the strength of an L1 penalty; curves hit zero one by one and stay there, with counts of non-zero weights 11, 11, 6, 2 and 0 written along the bottom; colour intensity and proline survive longest. c: log–log plot of the standard deviation of the dot product of two random vectors against their dimension from 2 to 2048; the raw dot product lies on the √d line, the dot product divided by √d stays flat at 1." loading="lazy">
<figcaption>Figure 2. Norms and dot products at work. (a) With an L2 penalty the weights shrink smoothly, but none reaches zero. (b) With an L1 penalty they reach exactly zero one after another. (c) The spread of random dot products grows like √d; dividing by √d keeps it at 1.
<span class="nb-credit">Data (a, b): Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn). Figure drawn for this notebook (c: simulation).</span></figcaption>
</figure>

<details class="nb-more" markdown="1">
<summary markdown="span">Figure 2 in detail: all the measurements</summary>

Norms and dot products at work. (a) Predicting the alcohol content of 178 wines from 12 standardized measurements, with the penalty (λ/2)‖w‖₂² added to half the mean squared error. As λ grows the weights shrink smoothly toward zero. A few small ones first grow or change sign; what always falls is the length ‖w‖. Even at λ = 1000 none is exactly zero (the smallest is 6·10⁻⁵). The four coloured weights are the largest without a penalty: colour intensity 0.38, proline 0.32, malic acid 0.15 and alkalinity of ash −0.13 (% alcohol per standard deviation).

(b) The same data with the penalty λ‖w‖₁. Weights reach exactly zero one after another, and from λ ≈ 0.1 only colour intensity and proline are left.

(c) For q and k with d independent standard normal entries (simulated, 20,000 pairs per d), the spread of q·k grows exactly like √d, from 1.4 at d = 2 to 45 at d = 2048. Dividing by √d keeps it within 1% of 1 in every dimension, the scaling used in attention.

</details>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Project $$\mathbf{b} = (2, 1)$$ onto $$\mathbf{a} = (4, 3)$$, and check that what is left over is perpendicular to $$\mathbf{a}$$.</summary>

$$\mathbf{a} \cdot \mathbf{b} = 8 + 3 = 11$$ and $$\lVert \mathbf{a} \rVert^2 = 25$$, so $$\mathbf{p} = \tfrac{11}{25}(4, 3) = (1.76, 1.32)$$, with shadow length $$11/5 = 2.2$$. The rest is $$\mathbf{b} - \mathbf{p} = (0.24, -0.32)$$, and $$\mathbf{a} \cdot (0.24, -0.32) = 0.96 - 0.96 = 0$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two vectors have lengths $$\lVert \mathbf{a} \rVert = 2$$ and $$\lVert \mathbf{b} \rVert = 3$$. Can $$\mathbf{a} \cdot \mathbf{b} = 7$$?</summary>

No. By Cauchy–Schwarz, $$\lvert \mathbf{a} \cdot \mathbf{b} \rvert \le \lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert = 6$$, reached only when the vectors are parallel. Any value in $$[-6, 6]$$ is possible, depending on the angle.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A search engine ranks documents by their raw dot product with the query $$\mathbf{q} = (1, 0)$$. Document A is $$(1, 0)$$ and document B is $$(3, 3)$$. Which ranks first, and is that what you want?</summary>

B, with $$\mathbf{q} \cdot B = 3$$ against $$\mathbf{q} \cdot A = 1$$, although A points exactly along the query (cosine 1 against 0.71 for B). The dot product grows with length, so long vectors score high against everything. If only direction should count, normalize first and use [[Cosine Similarity]].

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does an L1 penalty set some weights exactly to zero while an L2 penalty only shrinks them?</summary>

The L2 penalty's pull on a weight, $$2\lambda w_i$$, fades as the weight gets small, so it never quite reaches 0. The L1 penalty pulls with constant strength $$\lambda$$ however small the weight is, so any weight whose loss gradient is weaker than $$\lambda$$ is pushed all the way to 0. Geometrically, loss contours tend to touch the L1 diamond at a corner (see [Why L1 gives sparse weights](#why-l1-gives-sparse-weights)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Attention heads use $$d = 64$$, with query and key entries of mean 0 and variance 1. How large are the raw scores $$\mathbf{q} \cdot \mathbf{k}$$, and what goes wrong without dividing by $$\sqrt{d}$$?</summary>

The score has variance $$d = 64$$, so a typical size of $$\sqrt{64} = 8$$. Scores spread over tens of units make the softmax nearly one-hot, so attention locks onto one key and its gradients become tiny. Dividing by $$\sqrt{d} = 8$$ brings the variance back to 1.

</details>

## Learn more

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 9, "Dot products and duality".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 3 (Analytic Geometry) — norms, inner products, lengths, angles and orthogonal projections.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, section 2.5 (Norms).
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): the "Linear algebra and calculus refresher".
