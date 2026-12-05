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

## Two pictures: an arrow and a list of features
There are two pictures of a vector, and ML uses both all the time.

- **An arrow.** A vector in the plane is an arrow from the origin to a point. It has a direction and a length. Adding vectors means walking along one arrow and then the other.
- **A list of features.** A house can be described by (floor area 120 m², 3 bedrooms, 15 years old). That is a vector with 3 entries. Nobody draws a 768-dimensional arrow, but the arithmetic is exactly the same as in 2-D.

The magic of linear algebra is that intuition built on 2-D arrows keeps working in 768 dimensions.

## Writing a vector down
A vector with $$n$$ real entries is written

$$
\mathbf{x} = (x_1, x_2, \dots, x_n) \in \mathbb{R}^n .
$$

$$n$$ is the **dimension**, $$x_i$$ is the $$i$$-th **component**. In ML code a vector is a 1-D array; by convention in math it is a **column**, and $$\mathbf{x}^\top$$ (transpose) is the same numbers as a row.

**Shape bugs.** A length-3 array, a 3×1 column and a 1×3 row are different objects in NumPy/PyTorch; broadcasting can silently turn a bug into a 3×3 matrix.

## Adding and scaling
Two operations define everything:

- **Addition**, component by component: $$\mathbf{a} + \mathbf{b} = (a_1 + b_1, \dots, a_n + b_n)$$. Geometrically: head to tail.
- **Scalar multiplication**: $$c\,\mathbf{a} = (c a_1, \dots, c a_n)$$. Stretches the arrow by $$c$$ (and flips it if $$c < 0$$).

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[3,1],"b":[1,2],"show":"sum"}'></div>
<figcaption>Try it: a = (3, 1) and b = (1, 2) add head to tail to (4, 3), and either order lands on the same point (the dashed parallelogram). Drag the tips: ‖a + b‖ never exceeds ‖a‖ + ‖b‖, and the two are equal only when the arrows point the same way.</figcaption>
</figure>

With $$\mathbf{a} = (3, 1)$$ and $$\mathbf{b} = (1, 2)$$, as in the widget: $$\mathbf{a} + \mathbf{b} = (4, 3)$$, $$2\mathbf{a} = (6, 2)$$, and $$2\mathbf{a} - \mathbf{b} = (6 - 1,\ 2 - 2) = (5, 0)$$.

**Points vs. directions.** The same numbers can mean a location (a data point) or a displacement (a gradient step). Adding two locations rarely makes sense; adding a step to a location does.

## Linear combinations: what a neuron computes
Combining both gives a **linear combination** $$c_1 \mathbf{a} + c_2 \mathbf{b}$$ — the single most common operation in ML (a neuron computes one, a weighted average is one, a gradient step is one).

A mini "model": with weights $$\mathbf{w} = (0.5, -1)$$, the linear combination $$0.5 \cdot 3 + (-1) \cdot 1 = 0.5$$ is what one neuron would compute on input $$\mathbf{a}$$ (before its activation).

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

## Learn more
- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 1 "Vectors, what even are they?" and chapter 2 "Linear combinations, span, and basis vectors".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 2 (Linear Algebra), section 2.4 on vector spaces.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, section 2.1 (scalars, vectors, matrices and tensors).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chapter 1, "Introduction to Vectors".
