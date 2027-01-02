---
title: Dot Product and Norms
updated: 2027-01-02
order: 2
tags: [linear-algebra]
aliases: [Dot Product, Norm, Norms]
---

> **Why it matters.** The dot product turns two vectors into one number that says how much they point the same way. A neuron computes it from its inputs and weights, a search engine uses it to compare a query with documents, and [[Attention]] uses it to decide which words matter to each other. A norm measures how long a vector is. Lengths are needed to compute distances, to keep the weights of a model small, and to limit the size of a training step.

**Builds on:** [[Vectors]]<br>**Leads to:** [[Matrices]] · [[Cosine Similarity]] · [[Euclidean Distance]] · [[Attention]]
{: .nb-path}

## An alignment score

Take the two walks from [[Vectors]], a = (3, 1) and b = (1, 2). Multiply them entry by entry and add up the results: 3 · 1 + 1 · 2 = 5. This number is the **dot product**, written a·b. Its sign tells you how the two arrows lie:

- **Positive**, as here: the angle between them is less than 90°.
- **Zero**: they are perpendicular. For (3, 1) and (−1, 3) the products are −3 and 3, and they cancel.
- **Negative**: the angle is more than 90°. For (3, 1) and (−1, −2) the sum is −3 − 2 = −5.

So the dot product is an **alignment score**. It also grows with the lengths of the vectors: doubling a to (6, 2) doubles the score to 10, although the angle is unchanged. If you divide the dot product by both lengths, this effect disappears and only the angle counts. The result is called [[Cosine Similarity]].

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/dot-product.svg" alt="" width="120" height="84">
<div markdown="1">

**One arrow turns.** Keep the lengths of two arrows and turn one of them all the way round. How does the dot product change on the way, and at which angle does it switch sign?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[3,1],"b":[1,2],"show":"dot","projection":true,"play":"turn"}'></div>
<figcaption>Press Play and watch the number a·b while b turns. At the start, a = (3, 1) and b = (1, 2) give a·b = 5 at a 45° angle. The green arrow is the shadow that b casts on the line of a when light falls at a right angle to that line. It is (1.5, 0.5), with length about 1.58. The section on projection below computes it.</figcaption>
</figure>

What to notice:

- **Same direction: the largest value.** It is the product of the two lengths, ‖a‖‖b‖ = √10 · √5 ≈ 7.07.
- **Right angle: exactly zero.** Press “b ⟂ a” (b perpendicular to a) to see it. The shadow has shrunk to a point.
- **Past 90°: negative.** The shadow points backwards.

## Two formulas for one number

For two vectors $$\mathbf{a}$$ and $$\mathbf{b}$$ with $$n$$ entries each:

$$
\mathbf{a} \cdot \mathbf{b} = \mathbf{a}^\top \mathbf{b} = \sum_{i=1}^{n} a_i b_i = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta ,
$$

where $$\theta$$ (theta) is the angle between the arrows. The sign $$\sum_{i=1}^{n}$$ means "add up for $$i = 1, 2, \dots, n$$", so the sum is $$a_1 b_1 + a_2 b_2 + \dots + a_n b_n$$. This is how you compute the dot product. The last form, length times length times cosine, says what the number means. The form $$\mathbf{a}^\top \mathbf{b}$$, a row times a column, is another way to write the same sum; [[Matrices]] explains it.

- The lengths are never negative, so the sign comes from $$\cos\theta$$. It is positive for angles below 90°, zero at 90° and negative above 90°. Two vectors with $$\mathbf{a} \cdot \mathbf{b} = 0$$ are called **orthogonal**, another word for perpendicular.
- The dot product of a vector with itself is its squared length: $$\mathbf{a} \cdot \mathbf{a} = a_1^2 + \dots + a_n^2 = \lVert \mathbf{a} \rVert^2$$.

Now compute the angle between $$\mathbf{a} = (3, 1)$$ and $$\mathbf{b} = (1, 2)$$, the starting point of the figure. The dot product is $$\mathbf{a} \cdot \mathbf{b} = 3 \cdot 1 + 1 \cdot 2 = 5$$. The lengths are $$\lVert \mathbf{a} \rVert = \sqrt{3^2 + 1^2} = \sqrt{10}$$ and $$\lVert \mathbf{b} \rVert = \sqrt{1^2 + 2^2} = \sqrt{5}$$. Dividing the dot product by both lengths gives $$\cos\theta = 5 / (\sqrt{10}\sqrt{5}) = 5/\sqrt{50} \approx 0.707$$, and the angle with this cosine is $$\theta = 45°$$.

### Why the sum of products measures the angle

Draw the triangle made by the two arrows and the line between their tips. You can compute the length of that third side in two ways: with the angle, using the law of cosines from school, or with the coordinates. Both must give the same number, and that is only possible if $$\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert \cos\theta$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Why it works: the law of cosines</summary>

It is not obvious that "multiply entries and add" has anything to do with angles. The link is the **law of cosines**, the school-geometry version of Pythagoras for any triangle. Put $$\mathbf{a}$$ and $$\mathbf{b}$$ tail to tail. The third side of the triangle is $$\mathbf{a} - \mathbf{b}$$, because this is the step that leads from the tip of $$\mathbf{b}$$ to the tip of $$\mathbf{a}$$. The law of cosines says

$$
\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2\,\lVert \mathbf{a} \rVert\, \lVert \mathbf{b} \rVert \cos\theta .
$$

(For $$\theta = 90°$$ the cosine is 0, the last term vanishes and this is Pythagoras.) Now expand the same left side with algebra instead of geometry. A squared length is a vector dotted with itself. Brackets can be multiplied out as with ordinary numbers, and $$\mathbf{a} \cdot \mathbf{b} = \mathbf{b} \cdot \mathbf{a}$$, so the two middle terms are equal:

$$
\lVert \mathbf{a} - \mathbf{b} \rVert^2 = (\mathbf{a} - \mathbf{b}) \cdot (\mathbf{a} - \mathbf{b})
$$

$$
= \mathbf{a} \cdot \mathbf{a} - 2\, \mathbf{a} \cdot \mathbf{b} + \mathbf{b} \cdot \mathbf{b}
$$

$$
= \lVert \mathbf{a} \rVert^2 - 2\, \mathbf{a} \cdot \mathbf{b} + \lVert \mathbf{b} \rVert^2 .
$$

Both results equal $$\lVert \mathbf{a} - \mathbf{b} \rVert^2$$, so they equal each other. Cancel $$\lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2$$ from both and divide by $$-2$$:

$$
\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert\, \lVert \mathbf{b} \rVert \cos\theta .
$$

So multiplying entries and adding gives the two lengths times the cosine of the angle. Check with $$\mathbf{a} = (3, 1)$$ and $$\mathbf{b} = (1, 2)$$. By coordinates, $$\mathbf{a} - \mathbf{b} = (2, -1)$$ has squared length $$2^2 + (-1)^2 = 5$$. By the law of cosines, with squared lengths 10 and 5 and an angle of 45°, it is $$10 + 5 - 2\sqrt{10}\sqrt{5}\cos 45° = 15 - 10 = 5$$, the same. ✓

</details>

### Angles in 768 dimensions

In 2 or 3 dimensions you can draw the angle and measure it. In $$\mathbb{R}^{768}$$, the vectors with 768 entries, nobody can draw it, so we use the formula to *define* the angle: $$\theta$$ is the angle with $$\cos\theta = \mathbf{a} \cdot \mathbf{b} / (\lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert)$$. A cosine always lies between −1 and 1, so this only works if the fraction on the right does too. It does, because the dot product, with its sign dropped, is never larger than the product of the lengths. This is the **Cauchy–Schwarz inequality**, where $$\lvert \cdot \rvert$$ is the absolute value, the number without its sign:

$$
\lvert \mathbf{a} \cdot \mathbf{b} \rvert \le \lVert \mathbf{a} \rVert\, \lVert \mathbf{b} \rVert .
$$

You saw this in the figure: however you turn b, the dot product never passes ‖a‖‖b‖. It reaches ‖a‖‖b‖ when the arrows point the same way, and −‖a‖‖b‖ when they point in opposite directions.

<details class="nb-more" markdown="1">
<summary markdown="span">The proof, and when the two sides are equal</summary>

The idea is to use that a squared length cannot be negative. Assume $$\mathbf{b}$$ is not the zero vector (for a zero vector both sides are 0). For any number $$t$$:

$$
0 \le \lVert \mathbf{a} - t\,\mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 - 2t\, (\mathbf{a} \cdot \mathbf{b}) + t^2 \lVert \mathbf{b} \rVert^2 .
$$

Read the right side as a function of $$t$$. It is a parabola that opens upward and never goes below zero, so it touches zero at most once. From the school formula for quadratic equations, this means that the part under the square root, the discriminant, is at most 0: $$4(\mathbf{a} \cdot \mathbf{b})^2 - 4\lVert \mathbf{a} \rVert^2 \lVert \mathbf{b} \rVert^2 \le 0$$. Move the second term to the other side, divide by 4 and take square roots, and you have the inequality.

The two sides are equal only if the parabola touches zero, which means $$\mathbf{a} = t\,\mathbf{b}$$ for some $$t$$. So for fixed lengths the dot product is largest when the two vectors point the same way ($$t > 0$$) and most negative when they point in opposite directions ($$t < 0$$). Two later notes use this. [[Partial Derivatives and Gradients]] uses it to find the direction in which a function rises fastest, and it is the reason why [[Cosine Similarity]] never exceeds 1.

</details>

## Projection

How much of $$\mathbf{b}$$ points along $$\mathbf{a}$$? Drop a perpendicular from the tip of $$\mathbf{b}$$ onto the line through $$\mathbf{a}$$. This makes a right triangle. Its long side is $$\mathbf{b}$$, and the side next to the angle $$\theta$$ is the "shadow", so the shadow has length $$\lVert \mathbf{b} \rVert \cos\theta$$. Replacing $$\cos\theta$$ by $$\mathbf{a} \cdot \mathbf{b} / (\lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert)$$ cancels $$\lVert \mathbf{b} \rVert$$:

$$
\text{shadow length} = \lVert \mathbf{b} \rVert \cos\theta = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert}, \qquad
\text{projection vector } \mathbf{p} = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert^2}\, \mathbf{a} .
$$

The vector $$\mathbf{p}$$ is called the **projection** of $$\mathbf{b}$$ onto $$\mathbf{a}$$. It is the shadow length times $$\mathbf{a} / \lVert \mathbf{a} \rVert$$, which points like $$\mathbf{a}$$ but has length 1. A vector of length 1 is called a **unit vector**. If the angle is above 90°, the shadow length comes out negative and the shadow points against $$\mathbf{a}$$.

For $$\mathbf{a} = (3, 1)$$ and $$\mathbf{b} = (1, 2)$$ we had $$\mathbf{a} \cdot \mathbf{b} = 5$$ and $$\lVert \mathbf{a} \rVert = \sqrt{10}$$. So the shadow has length $$5/\sqrt{10} \approx 1.58$$, and as a vector it is $$(5/10)\,\mathbf{a} = (1.5, 0.5)$$.

What is left over is $$\mathbf{b} - \mathbf{p} = (1, 2) - (1.5, 0.5) = (-0.5, 1.5)$$, the dashed line in the figure. It is perpendicular to $$\mathbf{a}$$: $$3 \cdot (-0.5) + 1 \cdot 1.5 = 0$$. This is true for any two vectors: $$\mathbf{a} \cdot (\mathbf{b} - \mathbf{p}) = \mathbf{a} \cdot \mathbf{b} - \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert^2} \lVert \mathbf{a} \rVert^2 = 0$$. So every vector splits into a part along $$\mathbf{a}$$ plus a part orthogonal to $$\mathbf{a}$$.

Two methods later in the book are projections. [[Linear Regression]] projects the values it should predict onto all the predictions it is able to make, which gives the closest possible prediction. [[PCA]] projects data with many entries onto a few directions, to describe it with fewer numbers.

## Three common norms

A **norm** is a rule that gives every vector a length. So far we used one rule, Pythagoras. Two other rules are also common in ML. A small number or symbol after the bars says which rule is meant:

$$
\lVert \mathbf{x} \rVert_1 = \sum_i \lvert x_i \rvert, \qquad
\lVert \mathbf{x} \rVert_2 = \sqrt{\textstyle\sum_i x_i^2}, \qquad
\lVert \mathbf{x} \rVert_\infty = \max_i \lvert x_i \rvert .
$$

- The **L1 norm** $$\lVert \mathbf{x} \rVert_1$$ adds up the absolute values of the entries.
- The **L2 norm** $$\lVert \mathbf{x} \rVert_2$$ is the Euclidean norm from before. Bars without a number, $$\lVert \mathbf{x} \rVert$$, mean L2.
- The **L∞ norm** $$\lVert \mathbf{x} \rVert_\infty$$ ("L infinity") is the largest absolute value.

For $$\mathbf{a} = (3, 1)$$ they give $$\lVert \mathbf{a} \rVert_1 = 3 + 1 = 4$$, $$\lVert \mathbf{a} \rVert_2 = \sqrt{10} \approx 3.16$$ and $$\lVert \mathbf{a} \rVert_\infty = 3$$. For every vector, L1 is at least as large as L2, and L2 at least as large as L∞.

<figure class="nb-fig">
<div class="nb-widget" data-widget="lp-ball" data-config='{"v":[3,1]}'></div>
<figcaption>Press Play. The arrow v = (3, 1) stays put while the ruler changes: its size is 4 in L1 (p = 1), 3.16 in L2 (p = 2) and 3 in L∞. The number p names the norm, and the play button moves it from 1 upward. The orange curve shows all points of the same size as v: a diamond, a circle, a square.</figcaption>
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
<figcaption>Figure 1. All points with norm 1 under three norms. The L1 diamond has corners on the axes, where one of the two coordinates is exactly 0. The next section uses these corners.</figcaption>
</figure>

### Why L1 gives sparse weights

Training a model means choosing its weights so that its error, called the **loss**, becomes small. Often a **penalty** on the size of the weights is added to the loss, so that the weights stay small ([[Regularization]] explains why this is useful). Let $$\mathbf{w}$$ be the vector of all weights. The penalty can use the squared L2 norm, $$\lambda \lVert \mathbf{w} \rVert_2^2$$ (also called weight decay), or the L1 norm, $$\lambda \lVert \mathbf{w} \rVert_1$$. Here $$\lambda$$ (lambda) is a number you choose that sets how strong the penalty is. Both penalties pull every weight toward 0, but only L1 makes many weights exactly 0. A weight vector with many zeros is called **sparse**.

The difference is how hard each penalty pulls when a weight is already small. The pull on a weight $$w_i$$ is how fast the penalty changes when that weight changes, which is the size of its derivative. The L2 penalty contains $$\lambda w_i^2$$, with a derivative of size $$2\lambda \lvert w_i \rvert$$. The L1 penalty contains $$\lambda \lvert w_i \rvert$$, a straight line on each side of 0, with slope of size $$\lambda$$. With $$\lambda = 0.1$$:

| weight | L2 pull | L1 pull |
|---|---|---|
| 1 | 0.2 | 0.1 |
| 0.1 | 0.02 | 0.1 |
| 0.01 | 0.002 | 0.1 |

- **L2:** the pull fades together with the weight. Weights shrink but almost never reach exactly 0.
- **L1:** the pull stays the same however small the weight is. The loss itself may pull the weight away from 0. If that pull is weaker than $$\lambda$$, the penalty wins, and the weight goes all the way to 0 and stays there.

Figure 1 shows the same thing as a picture. Suppose the weights must stay inside the L1 diamond. Start at the weights with the smallest loss, outside the diamond, and draw the curve of all weights with a slightly larger loss. Let the curve grow until it first touches the diamond: the touching point has the smallest loss allowed. The corners stick out, so the curve often touches a corner first, and there one coordinate is exactly 0. The L2 circle has no corners, so the touching point usually has no zero coordinate. Figure 2a–b shows the difference on real data.

## Distance and similarity from dot products

The distance between two points is the norm of their difference, $$\lVert \mathbf{a} - \mathbf{b} \rVert$$ ([[Euclidean Distance]]). Its square can be written with dot products: $$\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 - 2\,\mathbf{a}\cdot\mathbf{b} + \lVert \mathbf{b} \rVert^2$$. For $$\mathbf{a} = (3, 1)$$ and $$\mathbf{b} = (1, 2)$$ this is $$10 - 2 \cdot 5 + 5 = 5$$. The direct way gives the same: $$\mathbf{a} - \mathbf{b} = (2, -1)$$ has squared length $$4 + 1 = 5$$.

Dividing a vector by its length gives it length 1. This is called **normalizing**. If $$\mathbf{a}$$ and $$\mathbf{b}$$ both have length 1, the squared distance is $$1 - 2\,\mathbf{a}\cdot\mathbf{b} + 1 = 2 - 2\,\mathbf{a}\cdot\mathbf{b}$$. The larger the dot product, the smaller the distance. So to find the nearest vector among normalized ones, it is enough to find the largest dot product.

Without normalizing, the dot product is not a pure measure of similarity. Making a vector 10 times longer makes all its dot products 10 times larger, although its direction is the same. If only direction should count, normalize first. The dot product is then the [[Cosine Similarity]], a common way to compare [[Embeddings]], the vectors that stand for words or items.

[[Matrices|Matrix multiplication]] also consists of dot products. A matrix is a table of numbers, and each entry of a product of two matrices is the dot product of a row of the first with a column of the second.

## Why attention divides by √d

[[Attention]] is the part of a language model that lets each word collect information from other words. The word that is looking has a **query** vector $$\mathbf{q}$$, and every word it can look at has a **key** vector $$\mathbf{k}$$. The query is compared with each key by a dot product, called a score. A function called [[Softmax|softmax]] then turns the scores into weights that add up to 1, and a higher score gets a larger weight. Softmax computes $$e^{\text{score}}$$ for each score, with $$e \approx 2.718$$, and divides each result by the sum of all of them.

**The problem: large scores.** What matters to softmax is the gap between scores. Here are three keys, first with the scores 1, 0 and −1, and then with the same scores multiplied by 8. In the first row, for example, $$e^1 \approx 2.718$$, $$e^0 = 1$$ and $$e^{-1} \approx 0.368$$ add up to 4.086, and the first weight is $$2.718 / 4.086 \approx 0.67$$.

| Scores | Weights after softmax |
| --- | --- |
| 1, 0, −1 | 0.67, 0.24, 0.09 |
| 8, 0, −8 | 0.9997, 0.0003, 0.0000001 |

In the first row, all three keys have some influence. In the second, the first key gets 99.97% of the weight. The model then ignores the other keys. It also learns very slowly, because training works by making small changes and following those that reduce the loss, and here small changes in the scores barely change the weights.

**Why long vectors give large scores.** Let $$d$$ be the number of entries of $$\mathbf{q}$$, which is the same for $$\mathbf{k}$$. Suppose every entry is $$+1$$ or $$-1$$, chosen by a coin flip. Each product $$q_i k_i$$ is then also $$+1$$ or $$-1$$, and the dot product adds up $$d$$ of them.

This is like taking $$d$$ steps, each one randomly left or right. Some steps cancel, so you do not end up $$d$$ steps away. But they rarely cancel completely, so you do drift from the start. The typical distance is $$\sqrt{d}$$; the reason is given at the end of this section. The largest possible score is $$d$$, when all products are $$+1$$:

| Entries $$d$$ | Largest possible score | Typical size of the score, $$\sqrt{d}$$ |
| --- | --- | --- |
| 4 | 4 | 2 |
| 64 | 64 | 8 |
| 1,024 | 1,024 | 32 |

So vectors with more entries give larger scores even when the vectors are random and have nothing in common.

**The fix.** Divide each score by its typical size:

$$
\text{score} = \frac{\mathbf{q} \cdot \mathbf{k}}{\sqrt{d}} .
$$

The typical size is now 1, whether $$d$$ is 4 or 1,024, and softmax no longer gives almost all the weight to one key just because the vectors have many entries.

**Where $$\sqrt{d}$$ comes from.** This part uses three ideas from [[Expectation and Variance]]. The **mean** is the average value of a random number. The **variance** is the average squared distance from the mean. Two numbers are **independent** if knowing one tells you nothing about the other. Assume that all entries of $$\mathbf{q}$$ and $$\mathbf{k}$$ are independent, with mean 0 and variance 1. The coin flips are an example: $$+1$$ and $$-1$$ average to 0, and each has squared distance 1 from 0.

1. Each product $$q_i k_i$$ has mean 0 and variance $$1 \cdot 1 = 1$$, because for independent numbers with mean 0 the variances multiply.
2. The dot product adds $$d$$ independent products. Variances of independent numbers add up, so its variance is $$1 + 1 + \dots + 1 = d$$.
3. The typical size is the standard deviation, which is the square root of the variance: $$\sqrt{d}$$.

Figure 2c checks this by simulation, with random vectors of up to 2048 entries. Figure 2a–b belongs to the section [Why L1 gives sparse weights](#why-l1-gives-sparse-weights) and shows the weights of one model as each penalty gets stronger.

<figure class="nb-fig">
<img src="/assets/img/notebook/dot-product-penalties-and-scaling.png" alt="Three panels. a: the 12 weights of a linear regression on wine data against the strength of an L2 penalty on a log axis; the curves glide smoothly toward zero and come close to it only at the far right. b: the same weights against the strength of an L1 penalty; curves hit zero one by one and stay there, with counts of non-zero weights 11, 11, 6, 2 and 0 written along the bottom; colour intensity and proline survive longest. c: log–log plot of the standard deviation of the dot product of two random vectors against their dimension from 2 to 2048; the raw dot product lies on the √d line, the dot product divided by √d stays flat at 1." loading="lazy">
<figcaption>Figure 2. Norms and dot products at work. (a) The 12 weights of a model that predicts the alcohol content of wine. As the L2 penalty gets stronger, to the right, the weights shrink smoothly, but none reaches zero. (b) With an L1 penalty they reach exactly zero one after another. (c) The typical size (standard deviation) of the dot product of random vectors grows like √d; dividing by √d keeps it at 1. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data (a, b): Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn). Figure drawn for this notebook (c: simulation).</span></figcaption>
</figure>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Project $$\mathbf{b} = (2, 1)$$ onto $$\mathbf{a} = (4, 3)$$, and check that what is left over is perpendicular to $$\mathbf{a}$$.</summary>

$$\mathbf{a} \cdot \mathbf{b} = 4 \cdot 2 + 3 \cdot 1 = 11$$ and $$\lVert \mathbf{a} \rVert^2 = 4^2 + 3^2 = 25$$, so $$\mathbf{p} = \tfrac{11}{25}(4, 3) = (1.76, 1.32)$$. The shadow length is $$\mathbf{a} \cdot \mathbf{b} / \lVert \mathbf{a} \rVert = 11/5 = 2.2$$. The rest is $$\mathbf{b} - \mathbf{p} = (0.24, -0.32)$$, and $$\mathbf{a} \cdot (0.24, -0.32) = 0.96 - 0.96 = 0$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two vectors have lengths $$\lVert \mathbf{a} \rVert = 2$$ and $$\lVert \mathbf{b} \rVert = 3$$. Can $$\mathbf{a} \cdot \mathbf{b} = 7$$?</summary>

No. By Cauchy–Schwarz, $$\lvert \mathbf{a} \cdot \mathbf{b} \rvert \le \lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert = 2 \cdot 3 = 6$$. The value 6 is reached when the vectors point the same way, and −6 when they point in opposite directions. Every value from −6 to 6 is possible, depending on the angle.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A search engine ranks documents by their raw dot product with the query $$\mathbf{q} = (1, 0)$$. Document A is $$(1, 0)$$ and document B is $$(3, 3)$$. Which ranks first, and is that what you want?</summary>

B ranks first: $$\mathbf{q} \cdot B = 1 \cdot 3 + 0 \cdot 3 = 3$$ against $$\mathbf{q} \cdot A = 1$$. But A points exactly along the query, with cosine 1. B is 45° away from it, with cosine $$3 / (1 \cdot \sqrt{18}) \approx 0.71$$. B wins only because it is longer. If only direction should count, normalize first and use [[Cosine Similarity]].

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does an L1 penalty set some weights exactly to zero while an L2 penalty only shrinks them?</summary>

The L2 penalty pulls on a weight with strength $$2\lambda \lvert w_i \rvert$$. This pull fades as the weight gets small, so the weight almost never reaches exactly 0. The L1 penalty pulls with constant strength $$\lambda$$ however small the weight is. So if the loss pulls a weight away from 0 with less than $$\lambda$$, the weight goes all the way to 0. In the picture of Figure 1, the curves of equal loss often touch the L1 diamond at a corner (see [Why L1 gives sparse weights](#why-l1-gives-sparse-weights)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An attention computation uses query and key vectors with $$d = 64$$ entries, all independent with mean 0 and variance 1. How large are the raw scores $$\mathbf{q} \cdot \mathbf{k}$$, and what goes wrong without dividing by $$\sqrt{d}$$?</summary>

The score has variance $$d = 64$$, so a typical size of $$\sqrt{64} = 8$$. With scores this large, softmax gives almost all the weight to one key. Small changes in the scores then barely change the weights, so the model learns slowly. Dividing by $$\sqrt{d} = 8$$ brings the typical size back to 1.

</details>

## Learn more

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chapter 9, "Dot products and duality".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 3 (Analytic Geometry) — norms, inner products, lengths, angles and orthogonal projections.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 2, section 2.5 (Norms).
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): the "Linear algebra and calculus refresher".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Norms and dot products at work. (a) Predicting the alcohol content of 178 wines from 12 other measurements. Each measurement is standardized: its average is subtracted and the result is divided by its standard deviation, so that all have the same scale. The penalty (λ/2)‖w‖₂² is added to half the mean squared error, the average squared difference between predicted and true alcohol content. As λ grows the weights shrink smoothly toward zero. A few small ones first grow or change sign; what always falls is the length ‖w‖. Even at λ = 1000 none is exactly zero (the smallest is 6·10⁻⁵). The four coloured weights are the largest without a penalty: colour intensity 0.38, proline 0.32, malic acid 0.15 and alkalinity of ash −0.13 (% alcohol per standard deviation).

(b) The same data with the penalty λ‖w‖₁. Weights reach exactly zero one after another, and from λ ≈ 0.1 only colour intensity and proline are left.

(c) In this simulation, q and k have d independent entries, drawn from a standard normal distribution, a bell curve with mean 0 and variance 1. With 20,000 pairs for each d, the standard deviation of q·k grows like √d, from 1.4 at d = 2 to 45 at d = 2048. Dividing by √d keeps it within 1% of 1 in every dimension, the scaling used in attention.

</div>
