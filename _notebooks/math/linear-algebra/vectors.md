---
title: Vectors
updated: 2027-01-02
order: 1
tags: [linear-algebra]
---

> **Why it matters.** Every input a model sees, every number it learns and every result it computes along the way is stored in vectors. A vector is a list of numbers. Images, sentences and user profiles are all turned into vectors before any learning happens. Similar things usually end up as vectors that are close to each other.

**Builds on:** nothing — start here<br>**Leads to:** [[Dot Product and Norms]] · [[Matrices]] · [[Embeddings]]
{: .nb-path}

## What is a vector?

You can think of a vector as an arrow or as a list of numbers. Both views are common in ML.

- **An arrow.** A vector in the plane is an arrow from the origin to a point. It has a direction and a length. Adding vectors means walking along one arrow and then the other.
- **A list of features.** A house can be described by (floor area 120 m², 3 bedrooms, 15 years old). That is a vector with 3 numbers, called its **entries**. Vectors in ML are often much longer. The language model BERT, for example, describes each piece of text, about one word, by 768 numbers. Nobody can draw an arrow with 768 entries, but we add and scale such vectors in the same way as short ones.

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
- **A detour is never shorter.** The straight arrow from the start to the end is never longer than the two walks together. It is equally long only when both walks go in the same direction.

Arrows in the plane have 2 entries, so we say they have 2 **dimensions**. Most of what you learn from them still holds for vectors with 768 dimensions, because the formulas for lengths and angles are the same. Some things do look different there. For example, two arrows that point in random directions are almost always nearly perpendicular ([[Dot Product and Norms]]), and random points are all about equally far apart ([[Euclidean Distance]]).

## Writing a vector down

A vector with $$n$$ real entries is written

$$
\mathbf{x} = (x_1, x_2, \dots, x_n) \in \mathbb{R}^n .
$$

Read it piece by piece, with the walk $$(3, 1)$$ as the example:

- $$\mathbf{x}$$, in bold, is the name of the whole vector.
- $$x_1$$ is its first entry, here 3, and $$x_2$$ its second, here 1. Entries are also called **components**.
- $$n$$ is the number of entries, here 2. It is the dimension of the vector.
- $$\mathbb{R}$$ stands for the real numbers, the ordinary numbers such as 3, −1 or 0.5. So $$\in \mathbb{R}^n$$ means "is a list of $$n$$ real numbers".

The entries can be written below each other or next to each other. In math a vector is normally a **column**, and the same numbers as a row are written $$\mathbf{x}^\top$$, called the **transpose**:

$$
\mathbf{x} = \begin{bmatrix} 3 \\ 1 \end{bmatrix}, \qquad \mathbf{x}^\top = \begin{bmatrix} 3 & 1 \end{bmatrix} .
$$

This only starts to matter when vectors are multiplied with [[Matrices]].

**In code.** NumPy and PyTorch tell three cases apart by their **shape**: a plain list of 2 numbers has shape `(2,)`, a column `(2, 1)` and a row `(1, 2)`. Mixing them gives wrong results without an error. Suppose you want $$(3, 1) - (1, 2) = (2, -1)$$, but the second vector is stored as a column. NumPy then subtracts every entry of the second from every entry of the first, and you get four numbers instead of two:

$$
\begin{bmatrix} 3 - 1 & 1 - 1 \\ 3 - 2 & 1 - 2 \end{bmatrix} = \begin{bmatrix} 2 & 0 \\ 1 & -1 \end{bmatrix} .
$$

This automatic stretching of shapes is called **broadcasting**. It is useful when you want it, so check the shapes when a result looks odd.

## Adding and scaling

In ML, two basic operations on vectors are used most of the time. Take the two walks from the figure again, $$\mathbf{a} = (3, 1)$$ and $$\mathbf{b} = (1, 2)$$.

**Addition.** Add the first entries, then the second entries:

$$
\mathbf{a} + \mathbf{b} = (3 + 1,\ 1 + 2) = (4, 3) .
$$

As arrows, this means to put the start of $$\mathbf{b}$$ at the tip of $$\mathbf{a}$$. Only vectors with the same number of entries can be added.

**Multiplying by a number.** Multiply every entry by it:

$$
2\mathbf{a} = (2 \cdot 3,\ 2 \cdot 1) = (6, 2) .
$$

The arrow keeps its direction and becomes twice as long. A negative number also turns it around: $$-1 \cdot \mathbf{a} = (-3, -1)$$ points the opposite way. The number is called a **scalar**, because it scales the arrow.

**Both together.** To compute $$2\mathbf{a} - \mathbf{b}$$, first double $$\mathbf{a}$$, then subtract $$\mathbf{b}$$ entry by entry: $$(6, 2) - (1, 2) = (5, 0)$$.

For vectors with $$n$$ entries and a number $$c$$ the rules are the same:

$$
\mathbf{a} + \mathbf{b} = (a_1 + b_1, \dots, a_n + b_n), \qquad c\,\mathbf{a} = (c\,a_1, \dots, c\,a_n) .
$$

**Points and steps.** The same numbers can mean two things. $$(3, 1)$$ can be a place, "3 east and 1 north of the station", or a step, "go 3 east and 1 north from where you are". Adding a step to a place gives a new place. Adding two places, such as the positions of two houses, usually means nothing.

## Linear combinations

If you multiply some vectors by numbers and then add the results, you get a **linear combination**. You have just computed one: $$2\mathbf{a} - \mathbf{b}$$ multiplies $$\mathbf{a}$$ by 2 and $$\mathbf{b}$$ by −1. In general it looks like $$c_1 \mathbf{a} + c_2 \mathbf{b}$$, where $$c_1$$ and $$c_2$$ are any two numbers.

An average is also a linear combination. The average of the two walks is $$0.5\,\mathbf{a} + 0.5\,\mathbf{b} = (1.5, 0.5) + (0.5, 1) = (2, 1.5)$$.

**A neuron** does the same kind of calculation. A neuron is the basic unit of a [[Neural Networks|neural network]]. It receives a list of numbers, multiplies each one by its own number, called a **weight**, and adds the results. Suppose it receives $$\mathbf{a} = (3, 1)$$ and its weights are $$\mathbf{w} = (0.5, -1)$$:

| Input | Weight | Input times weight |
| --- | --- | --- |
| 3 | 0.5 | 1.5 |
| 1 | −1 | −1 |
| | **Sum** | **0.5** |

The weights say how much each input counts, and in which direction. Here the first input pushes the sum up and the second pulls it down. Afterwards the neuron usually passes the sum through one more function, explained in [[Activation Functions]].

The same operations work unchanged on vectors far too long to draw. Figure 1 treats small images of handwritten digits as vectors with 64 entries each.

<figure class="nb-fig">
<img src="/assets/img/notebook/vectors-digits.png" alt="Three panels. a: a small 8 by 8 pixel image of a handwritten 3, and below it a bar chart of the same 64 pixel values in reading order, each between 0 and 16, in groups of eight separated by grey lines. b: top two rows, the average image of each digit class 0 to 9, each a blurry but recognizable digit, labelled with the number of images averaged (174 to 183); bottom row, five mixtures: the 3 from panel a, halfway between it and the average 3, the average 3, halfway between the average 3 and the average 8, and the average 8. c: histogram of the distances from the 3 in panel a to every other image; the other 3s (blue) sit at smaller distances, mostly 20 to 40, than the other digits (grey), mostly 40 to 60." loading="lazy">
<figcaption>Figure 1. A digit image is a list of 64 numbers. (a) Reading the pixels row by row gives the vector. (b) Averages and mixtures of images are images again. (c) Similar things are nearby vectors: the other 3s lie closer to this 3 than other digits do. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: Optical Recognition of Handwritten Digits (Alpaydin and Kaynak), UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn). Figure drawn for this notebook.</span></figcaption>
</figure>

## Length and the triangle inequality

How long is the arrow $$\mathbf{a} = (3, 1)$$? Walking 3 steps east and 1 step north makes the two short sides of a right triangle, and the arrow is its long side. Pythagoras gives the length:

$$
\lVert \mathbf{a} \rVert = \sqrt{3^2 + 1^2} = \sqrt{10} \approx 3.16 .
$$

The double bars mean "the length of". The length is also called the **Euclidean norm**. With $$n$$ entries, square all of them, add, and take the square root:

$$
\lVert \mathbf{x} \rVert = \sqrt{x_1^2 + x_2^2 + \dots + x_n^2}.
$$

Now the detour from the figure can be checked with numbers:

- The first walk has length $$\lVert \mathbf{a} \rVert \approx 3.16$$.
- The second walk, $$\mathbf{b} = (1, 2)$$, has length $$\sqrt{1^2 + 2^2} = \sqrt{5} \approx 2.24$$.
- Together that is $$3.16 + 2.24 = 5.40$$ steps.
- The straight way, $$\mathbf{a} + \mathbf{b} = (4, 3)$$, has length $$\sqrt{4^2 + 3^2} = \sqrt{25} = 5$$, which is shorter.

This holds for any two vectors and is called the **triangle inequality**:

$$
\lVert \mathbf{a} + \mathbf{b} \rVert \le \lVert \mathbf{a} \rVert + \lVert \mathbf{b} \rVert .
$$

## Vectors in the rest of the book

- [[Embeddings]] turn words, tokens and items into vectors, so that items with similar meanings get vectors that are close together.
- [[Dot Product and Norms]] measure how aligned two vectors are and how long they are; [[Euclidean Distance]] and [[Cosine Similarity]] build on them.
- [[Linear Regression]] stores the input features and the weights as vectors and predicts with a linear combination.
- [[Gradient Descent]] trains a model. It keeps all the numbers the model learns in one long vector, and improves them by adding a small scaled vector again and again.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For $$\mathbf{a} = (2, -1, 2)$$ and $$\mathbf{b} = (1, 0, 3)$$, compute $$3\mathbf{a} - 2\mathbf{b}$$ and its length.</summary>

$$3\mathbf{a} = (6, -3, 6)$$ and $$2\mathbf{b} = (2, 0, 6)$$, so $$3\mathbf{a} - 2\mathbf{b} = (4, -3, 0)$$. Its length is $$\sqrt{16 + 9 + 0} = 5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A neuron has weights $$\mathbf{w} = (2, -1, 0.5)$$ and receives the input $$\mathbf{x} = (1, 4, 6)$$. What linear combination does it compute before its activation?</summary>

$$2 \cdot 1 + (-1) \cdot 4 + 0.5 \cdot 6 = 2 - 4 + 3 = 1$$: each input entry is scaled by its weight and the results are added (see [Linear combinations](#linear-combinations)).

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

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** Vectors with 64 entries: the 1797 handwritten digits bundled with scikit-learn, 8 × 8 grey-level images. (a) An image is a list of numbers: read the pixels row by row and the 3 becomes x ∈ ℝ⁶⁴, with length ‖x‖ = 54.3.

(b) Adding and scaling work entry by entry, so averages and mixtures of images are again images. Each class mean mₖ = (1/n)(x₁ + … + xₙ) is a linear combination with all weights 1/n. The bottom row moves along straight lines in ℝ⁶⁴: from x to the average 3, then to the average 8.

(c) Similar things become nearby vectors. The other 3s are closer to x (median distance 32.9) than the other digits are (median 47.4), and for 98.8% of all images the nearest other image is the same digit.

</div>
