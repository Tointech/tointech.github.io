---
title: Vectors
status: leaf
updated: 2026-12-05
order: 1
tags: [linear-algebra]
---
> **Why it matters.** Every input a model sees, every parameter it learns and every hidden state it computes is stored as a list of numbers — a vector. An image, a sentence, a user profile: before any learning happens, it becomes a vector, and "similar things" become "nearby vectors".

**Builds on:** nothing — start here<br>**Leads to:** [[Dot Product and Norms]] · [[Matrices]] · [[Embeddings]]
{: .nb-path}

## Intuition
There are two pictures of a vector, and ML uses both all the time.

- **An arrow.** A vector in the plane is an arrow from the origin to a point. It has a direction and a length. Adding vectors means walking along one arrow and then the other.
- **A list of features.** A house can be described by (floor area 120 m², 3 bedrooms, 15 years old). That is a vector with 3 entries. Nobody draws a 768-dimensional arrow, but the arithmetic is exactly the same as in 2-D.

The magic of linear algebra is that intuition built on 2-D arrows keeps working in 768 dimensions.

## The idea
A vector with $$n$$ real entries is written

$$
\mathbf{x} = (x_1, x_2, \dots, x_n) \in \mathbb{R}^n .
$$

$$n$$ is the **dimension**, $$x_i$$ is the $$i$$-th **component**. In ML code a vector is a 1-D array; by convention in math it is a **column**, and $$\mathbf{x}^\top$$ (transpose) is the same numbers as a row.

Two operations define everything:

- **Addition**, component by component: $$\mathbf{a} + \mathbf{b} = (a_1 + b_1, \dots, a_n + b_n)$$. Geometrically: head to tail.
- **Scalar multiplication**: $$c\,\mathbf{a} = (c a_1, \dots, c a_n)$$. Stretches the arrow by $$c$$ (and flips it if $$c < 0$$).

Combining both gives a **linear combination** $$c_1 \mathbf{a} + c_2 \mathbf{b}$$ — the single most common operation in ML (a neuron computes one, a weighted average is one, a gradient step is one).

The **length** (Euclidean norm) comes from Pythagoras:

$$
\lVert \mathbf{x} \rVert = \sqrt{x_1^2 + x_2^2 + \dots + x_n^2}.
$$

<figure class="nb-fig">
<svg viewBox="0 0 470 250" width="470" role="img" aria-label="Vectors a=(3,1) and b=(1,2) added head to tail to give (4,3)">
<line class="grid" x1="50" y1="225" x2="50" y2="35"/>
<line class="grid" x1="100" y1="225" x2="100" y2="35"/>
<line class="grid" x1="150" y1="225" x2="150" y2="35"/>
<line class="grid" x1="200" y1="225" x2="200" y2="35"/>
<line class="grid" x1="250" y1="225" x2="250" y2="35"/>
<line class="grid" x1="300" y1="225" x2="300" y2="35"/>
<line class="grid" x1="50" y1="225" x2="310" y2="225"/>
<line class="grid" x1="50" y1="175" x2="310" y2="175"/>
<line class="grid" x1="50" y1="125" x2="310" y2="125"/>
<line class="grid" x1="50" y1="75" x2="310" y2="75"/>
<line class="ax" x1="50" y1="225" x2="310" y2="225"/>
<line class="ax" x1="50" y1="225" x2="50" y2="35"/>
<text class="ts tc" x="100" y="241">1</text>
<text class="ts tc" x="150" y="241">2</text>
<text class="ts tc" x="200" y="241">3</text>
<text class="ts tc" x="250" y="241">4</text>
<text class="ts tc" x="300" y="241">5</text>
<text class="ts tc" x="38" y="179">1</text>
<text class="ts tc" x="38" y="129">2</text>
<text class="ts tc" x="38" y="79">3</text>
<line class="c2 dash" x1="200" y1="175" x2="250" y2="75"/>
<line class="c1 dash" x1="100" y1="125" x2="250" y2="75"/>
<line class="c3 thick" x1="50" y1="225" x2="242.8" y2="80.4"/>
<polygon class="f3" points="250,75 245.2,83.6 240.4,77.2"/>
<line class="c1 thick" x1="50" y1="225" x2="191.5" y2="177.8"/>
<polygon class="f1" points="200,175 192.7,181.7 190.2,174"/>
<line class="c2 thick" x1="50" y1="225" x2="96" y2="133"/>
<polygon class="f2" points="100,125 99.6,134.9 92.4,131.2"/>
<text class="f1" x="208" y="191" font-size="13" text-anchor="start">a = (3, 1)</text>
<text class="f2" x="94" y="117" font-size="13" text-anchor="end">b = (1, 2)</text>
<text class="f3" x="258" y="71" font-size="13" text-anchor="start">a + b = (4, 3)</text>
<text class="tb" x="330" y="120">Head to tail:</text>
<text class="t" x="330" y="140">walk a, then b,</text>
<text class="t" x="330" y="158">or b, then a —</text>
<text class="t" x="330" y="176">same end point.</text>
<text class="ts" x="330" y="200">‖a‖ = √10 ≈ 3.16</text>
</svg>
<figcaption>Figure 1. Adding a = (3, 1) and b = (1, 2): walk along a, then along b (dashed), and you land at a + b = (4, 3). The other order gives the same point, so the two dashed paths form a parallelogram.</figcaption>
</figure>

## Worked example
Take $$\mathbf{a} = (3, 1)$$ and $$\mathbf{b} = (1, 2)$$.

1. Sum: $$\mathbf{a} + \mathbf{b} = (3 + 1,\ 1 + 2) = (4, 3)$$.
2. Scaling: $$2\mathbf{a} = (6, 2)$$, and $$2\mathbf{a} - \mathbf{b} = (6 - 1,\ 2 - 2) = (5, 0)$$.
3. Lengths: $$\lVert \mathbf{a} \rVert = \sqrt{9 + 1} = \sqrt{10} \approx 3.16$$ and $$\lVert \mathbf{a} + \mathbf{b} \rVert = \sqrt{16 + 9} = 5$$.
4. Notice $$\lVert \mathbf{a} + \mathbf{b} \rVert = 5 \le \lVert \mathbf{a} \rVert + \lVert \mathbf{b} \rVert = 3.16 + 2.24 = 5.40$$: the **triangle inequality** — a detour is never shorter.
5. A mini "model": with weights $$\mathbf{w} = (0.5, -1)$$, the linear combination $$0.5 \cdot 3 + (-1) \cdot 1 = 0.5$$ is what one neuron would compute on input $$\mathbf{a}$$ (before its activation).

## Where it shows up
- [[Embeddings]] turn words, tokens and items into vectors so that meaning becomes geometry.
- [[Dot Product and Norms]] measure how aligned two vectors are and how long they are; [[Euclidean Distance]] and [[Cosine Similarity]] build on them.
- [[Linear Regression]] stores the input features and the weights as vectors and predicts with a linear combination.
- [[Gradient Descent]] updates the parameter vector by adding a scaled vector: $$\boldsymbol{\theta} - \eta\, \nabla L$$.
- [[Matrices]] are what you get when you stack vectors; they transform one vector into another.

## Pitfalls
- **Shape bugs.** A length-3 array, a 3×1 column and a 1×3 row are different objects in NumPy/PyTorch; broadcasting can silently turn a bug into a 3×3 matrix.
- **Points vs. directions.** The same numbers can mean a location (a data point) or a displacement (a gradient step). Adding two locations rarely makes sense; adding a step to a location does.

## Learn more
- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 1 "Vectors, what even are they?" and chapter 2 "Linear combinations, span, and basis vectors".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 2 (Linear Algebra), section 2.4 on vector spaces.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, section 2.1 (scalars, vectors, matrices and tensors).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chapter 1, "Introduction to Vectors".
