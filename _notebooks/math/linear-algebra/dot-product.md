---
title: Dot Product and Norms
status: leaf
updated: 2026-12-05
order: 2
tags: [linear-algebra]
aliases: [Dot Product, Norm, Norms]
---
> **Why it matters.** The dot product is how a model asks "how much do these two vectors agree?" It is the score inside every neuron, every similarity search and every attention head. Norms answer the companion question "how big is this vector?" — needed for distances, regularization and gradient clipping.

**Builds on:** [[Vectors]]<br>**Leads to:** [[Matrices]] · [[Cosine Similarity]] · [[Euclidean Distance]] · [[Attention]]
{: .nb-path}

## Intuition
Multiply two vectors entry by entry and add up the results. If the two vectors point the same way, the big entries line up and the sum is large and positive. If they are perpendicular, the products cancel to zero. If they point in opposite directions, the sum is negative.

So the dot product is an **alignment score** that also grows with the lengths of the vectors. Divide the lengths out and you get the pure angle — that is [[Cosine Similarity]].

## The idea
For $$\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$$:

$$
\mathbf{a} \cdot \mathbf{b} = \mathbf{a}^\top \mathbf{b} = \sum_{i=1}^{n} a_i b_i = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta ,
$$

where $$\theta$$ is the angle between the arrows. The first form is how you compute it; the second is what it means.

- $$\mathbf{a} \cdot \mathbf{b} > 0$$: angle below 90°. $$= 0$$: **orthogonal**. $$< 0$$: angle above 90°.
- $$\mathbf{a} \cdot \mathbf{a} = \lVert \mathbf{a} \rVert^2$$, so length is a dot product in disguise.
- **Projection.** The length of the shadow of $$\mathbf{b}$$ on the direction of $$\mathbf{a}$$ is $$\mathbf{a} \cdot \mathbf{b} / \lVert \mathbf{a} \rVert$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[3,1],"b":[1,2],"show":"dot","projection":true}'></div>
<figcaption>Try it: a = (3, 1) and b = (1, 2) give a·b = 5 at a 45° angle; the green arrow is the projection of b on a, (1.5, 0.5), of length a·b / ‖a‖ ≈ 1.58. Press “b ⟂ a” and the dot product drops to 0; drag b past 90° and it turns negative, with the shadow pointing backwards.</figcaption>
</figure>

A **norm** $$\lVert \mathbf{x} \rVert$$ measures size. The three you meet in ML are

$$
\lVert \mathbf{x} \rVert_1 = \sum_i \lvert x_i \rvert, \qquad
\lVert \mathbf{x} \rVert_2 = \sqrt{\textstyle\sum_i x_i^2}, \qquad
\lVert \mathbf{x} \rVert_\infty = \max_i \lvert x_i \rvert .
$$

Plain $$\lVert \mathbf{x} \rVert$$ means L2. The distance between two points is the norm of their difference, $$\lVert \mathbf{a} - \mathbf{b} \rVert$$.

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

## Worked example
Take $$\mathbf{a} = (3, 1)$$ and $$\mathbf{b} = (1, 2)$$ (the widget's starting point).

1. Dot product and angle: $$\mathbf{a} \cdot \mathbf{b} = 3 \cdot 1 + 1 \cdot 2 = 5$$, and $$\cos\theta = 5 / (\sqrt{10}\sqrt{5}) = 5/\sqrt{50} \approx 0.707$$, so $$\theta = 45°$$.
2. Projection of $$\mathbf{b}$$ on $$\mathbf{a}$$: length $$5/\sqrt{10} \approx 1.58$$; as a vector, $$(5/10)\,\mathbf{a} = (1.5, 0.5)$$.
3. Norms of $$\mathbf{a}$$: $$\lVert \mathbf{a} \rVert_1 = 4$$, $$\lVert \mathbf{a} \rVert_2 \approx 3.16$$, $$\lVert \mathbf{a} \rVert_\infty = 3$$ (always $$\ge$$ in this order).
4. Distance through dot products: $$\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 - 2\,\mathbf{a}\cdot\mathbf{b} + \lVert \mathbf{b} \rVert^2 = 10 - 10 + 5 = 5$$, matching $$\mathbf{a} - \mathbf{b} = (2, -1)$$ directly.
5. Orthogonality check: $$(3, 1) \cdot (-1, 3) = -3 + 3 = 0$$, so $$(-1, 3)$$ is perpendicular to $$\mathbf{a}$$ (the direction of the dashed drop line in the widget).

## Where it shows up
- [[Cosine Similarity]] is the dot product of two vectors divided by their lengths — the standard similarity for [[Embeddings]].
- [[Euclidean Distance]] is the L2 norm of a difference, and it expands into dot products as in step 4 — which is how nearest-neighbour search on normalized embeddings reduces to a dot product.
- [[Attention]] scores every query against every key with a dot product $$\mathbf{q} \cdot \mathbf{k} / \sqrt{d}$$.
- [[Matrices|Matrix multiplication]] is a table of dot products: entry $$(i, j)$$ is row $$i$$ dotted with column $$j$$.
- [[Regularization]] adds an L2 ($$\lVert \mathbf{w} \rVert_2^2$$, weight decay) or L1 ($$\lVert \mathbf{w} \rVert_1$$, sparsity) penalty to the loss.

## Pitfalls
- **The dot product is not a similarity by itself.** A long vector has large dot products with everything. Normalize first if you only care about direction.
- **Dot products grow with dimension.** If $$\mathbf{q}$$ and $$\mathbf{k}$$ have $$d$$ independent entries with mean 0 and variance 1, then $$\mathbf{q} \cdot \mathbf{k}$$ has variance $$d$$, i.e. a typical size of $$\sqrt{d}$$. This is why attention divides by $$\sqrt{d}$$. (Equivalently: two random *unit* vectors in high dimension are almost orthogonal, with cosine about $$1/\sqrt{d}$$.)

## Learn more
- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 9, "Dot products and duality".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 3 (Analytic Geometry) — norms, inner products, lengths, angles and orthogonal projections.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, section 2.5 (Norms).
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): the "Linear algebra and calculus refresher".
