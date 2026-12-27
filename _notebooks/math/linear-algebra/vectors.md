---
title: Vectors
updated: 2026-12-27
order: 1
tags: [linear-algebra]
---

> **Why it matters.** Every input a model sees, every parameter it learns and every hidden state it computes is stored as a list of numbers — a vector. An image, a sentence, a user profile: before any learning happens, it becomes a vector, and "similar things" become "nearby vectors".

**Builds on:** nothing — start here<br>**Leads to:** [[Dot Product and Norms]] · [[Matrices]] · [[Embeddings]]
{: .nb-path}

## Two pictures: an arrow and a list of features

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/vectors.svg" alt="" width="120" height="84">
<div markdown="1">

**Two walks.** You walk 3 steps east and 1 step north. Then you walk 1 step east and 2 steps north. If you had done the second walk first, would you end up somewhere else?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[3,1],"b":[1,2],"show":"sum","play":"walk"}'></div>
<figcaption>Press Play. The green dot walks along a = (3, 1) and then along a copy of b = (1, 2). It arrives at a + b = (4, 3). Then drag the arrow tips and try other walks.</figcaption>
</figure>

What to notice:

- **The order does not matter.** Along a then b, or along b then a: the dashed lines meet at the same point.
- **The numbers simply add.** 3 + 1 = 4 steps east, 1 + 2 = 3 steps north.
- **A detour is never shorter.** ‖a + b‖ never exceeds ‖a‖ + ‖b‖. The two are equal only when the arrows point the same way.

There are two pictures of a vector, and ML uses both all the time.

- **An arrow.** A vector in the plane is an arrow from the origin to a point. It has a direction and a length. Adding vectors means walking along one arrow and then the other.
- **A list of features.** A house can be described by (floor area 120 m², 3 bedrooms, 15 years old). That is a vector with 3 entries. Nobody draws a 768-dimensional arrow, but the arithmetic is exactly the same as in 2-D.

<details class="nb-more" markdown="1">
<summary markdown="span">Does this still work in 768 dimensions?</summary>

The magic of linear algebra is that intuition built on 2-D arrows keeps working in 768 dimensions: lengths, angles and projections follow the same formulas. What changes is what is typical. Two random directions in 768 dimensions are almost perpendicular ([[Dot Product and Norms]]), and random points are all about equally far apart ([[Euclidean Distance]]).

</details>

## Writing a vector down

A vector with $$n$$ real entries is written

$$
\mathbf{x} = (x_1, x_2, \dots, x_n) \in \mathbb{R}^n .
$$

$$n$$ is the **dimension**, $$x_i$$ is the $$i$$-th **component**. In ML code a vector is a 1-D array; by convention in math it is a **column**, and $$\mathbf{x}^\top$$ (transpose) is the same numbers as a row.

<details class="nb-more" markdown="1">
<summary markdown="span">A warning for code: arrays, columns and rows</summary>

**Shape bugs.** A length-3 array, a 3×1 column and a 1×3 row are different objects in NumPy/PyTorch; broadcasting can silently turn a bug into a 3×3 matrix.

</details>

## Adding and scaling

Two operations define everything:

- **Addition**, component by component: $$\mathbf{a} + \mathbf{b} = (a_1 + b_1, \dots, a_n + b_n)$$. Geometrically: head to tail.
- **Scalar multiplication**: $$c\,\mathbf{a} = (c a_1, \dots, c a_n)$$. Stretches the arrow by $$c$$ (and flips it if $$c < 0$$).

With $$\mathbf{a} = (3, 1)$$ and $$\mathbf{b} = (1, 2)$$, as in the widget: $$\mathbf{a} + \mathbf{b} = (4, 3)$$, $$2\mathbf{a} = (6, 2)$$, and $$2\mathbf{a} - \mathbf{b} = (6 - 1,\ 2 - 2) = (5, 0)$$.

**Points vs. directions.** The same numbers can mean a location (a data point) or a displacement (a gradient step). Adding two locations rarely makes sense; adding a step to a location does.

## Linear combinations: what a neuron computes

Combining both gives a **linear combination** $$c_1 \mathbf{a} + c_2 \mathbf{b}$$ — the single most common operation in ML (a neuron computes one, a weighted average is one, a gradient step is one).

A mini "model": with weights $$\mathbf{w} = (0.5, -1)$$, the linear combination $$0.5 \cdot 3 + (-1) \cdot 1 = 0.5$$ is what one neuron would compute on input $$\mathbf{a}$$ (before its activation).

The same operations work unchanged on vectors far too long to draw. Figure 1 treats small images of handwritten digits as vectors with 64 entries each.

<figure class="nb-fig">
<img src="/assets/img/notebook/vectors-digits.png" alt="Three panels. a: a small 8 by 8 pixel image of a handwritten 3, and below it a bar chart of the same 64 pixel values in reading order, each between 0 and 16, in groups of eight separated by grey lines. b: top two rows, the average image of each digit class 0 to 9, each a blurry but recognisable digit, labelled with the number of images averaged (174 to 183); bottom row, five mixtures: the 3 from panel a, halfway between it and the average 3, the average 3, halfway between the average 3 and the average 8, and the average 8. c: histogram of the distances from the 3 in panel a to every other image; the other 3s (blue) sit at smaller distances, mostly 20 to 40, than the other digits (grey), mostly 40 to 60." loading="lazy">
<figcaption>Figure 1. A digit image is a list of 64 numbers. (a) Reading the pixels row by row gives the vector. (b) Averages and mixtures of images are images again. (c) Similar things are nearby vectors: the other 3s lie closer to this 3 than other digits do.
<span class="nb-credit">Data: Optical Recognition of Handwritten Digits (Alpaydin and Kaynak), UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn). Figure drawn for this notebook.</span></figcaption>
</figure>

<details class="nb-more" markdown="1">
<summary markdown="span">Figure 1 in detail: all the measurements</summary>

Vectors with 64 entries: the 1797 handwritten digits bundled with scikit-learn, 8 × 8 grey-level images. (a) An image is a list of numbers: read the pixels row by row and the 3 becomes x ∈ ℝ⁶⁴, with length ‖x‖ = 54.3.

(b) Adding and scaling work entry by entry, so averages and mixtures of images are again images. Each class mean mₖ = (1/n)(x₁ + … + xₙ) is a linear combination with all weights 1/n. The bottom row moves along straight lines in ℝ⁶⁴: from x to the average 3, then to the average 8.

(c) Similar things become nearby vectors. The other 3s are closer to x (median distance 32.9) than the other digits are (median 47.4), and for 98.8% of all images the nearest other image is the same digit.

</details>

## Length and the triangle inequality

The **length** (Euclidean norm) comes from Pythagoras:

$$
\lVert \mathbf{x} \rVert = \sqrt{x_1^2 + x_2^2 + \dots + x_n^2}.
$$

Lengths: $$\lVert \mathbf{a} \rVert = \sqrt{9 + 1} = \sqrt{10} \approx 3.16$$ and $$\lVert \mathbf{a} + \mathbf{b} \rVert = \sqrt{16 + 9} = 5$$, which is less than $$\lVert \mathbf{a} \rVert + \lVert \mathbf{b} \rVert = 3.16 + 2.24 = 5.40$$: the **triangle inequality** — a detour is never shorter.

## Vectors in the rest of the book

- [[Embeddings]] turn words, tokens and items into vectors so that meaning becomes geometry.
- [[Dot Product and Norms]] measure how aligned two vectors are and how long they are; [[Euclidean Distance]] and [[Cosine Similarity]] build on them.
- [[Linear Regression]] stores the input features and the weights as vectors and predicts with a linear combination.
- [[Gradient Descent]] updates the parameter vector by adding a scaled vector: $$\boldsymbol{\theta} - \eta\, \nabla L$$.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For $$\mathbf{a} = (2, -1, 2)$$ and $$\mathbf{b} = (1, 0, 3)$$, compute $$3\mathbf{a} - 2\mathbf{b}$$ and its length.</summary>

$$3\mathbf{a} = (6, -3, 6)$$ and $$2\mathbf{b} = (2, 0, 6)$$, so $$3\mathbf{a} - 2\mathbf{b} = (4, -3, 0)$$. Its length is $$\sqrt{16 + 9 + 0} = 5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A neuron has weights $$\mathbf{w} = (2, -1, 0.5)$$ and receives the input $$\mathbf{x} = (1, 4, 6)$$. What linear combination does it compute before its activation?</summary>

$$2 \cdot 1 + (-1) \cdot 4 + 0.5 \cdot 6 = 2 - 4 + 3 = 1$$: each input entry is scaled by its weight and the results are added (see [Linear combinations: what a neuron computes](#linear-combinations-what-a-neuron-computes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two vectors have lengths 3 and 4. What values can $$\lVert \mathbf{a} + \mathbf{b} \rVert$$ take?</summary>

Anything from 1 to 7. The triangle inequality caps it at $$3 + 4 = 7$$, reached when the arrows point the same way; it is smallest, $$4 - 3 = 1$$, when they point in opposite directions. Perpendicular arrows give $$\sqrt{9 + 16} = 5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In NumPy, `a` has shape `(3,)` and `b` has shape `(3, 1)`. You write `a - b` expecting the difference of two vectors. What do you get?</summary>

A $$3 \times 3$$ matrix, without any error: broadcasting pairs every entry of `b` with every entry of `a`. A length-3 array, a column and a row are different objects in code, so check shapes (or reshape both to the same shape) before combining vectors.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A $$28 \times 28$$ grayscale image is stored as a vector. What is its dimension, and what is the average of 100 such vectors?</summary>

It has $$28 \cdot 28 = 784$$ entries. The average, $$\tfrac{1}{100}(\mathbf{x}_1 + \dots + \mathbf{x}_{100})$$, is a linear combination with all weights $$\tfrac1{100}$$, computed pixel by pixel, so it is again a $$28 \times 28$$ image, as the class means in Figure 1 show.

</details>

## Learn more

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 1 "Vectors, what even are they?" and chapter 2 "Linear combinations, span, and basis vectors".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 2 (Linear Algebra), section 2.4 on vector spaces.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, section 2.1 (scalars, vectors, matrices and tensors).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chapter 1, "Vectors and Matrices" ("Introduction to Vectors" in the 5th edition).
