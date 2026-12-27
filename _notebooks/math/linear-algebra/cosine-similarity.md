---
title: Cosine Similarity
updated: 2026-12-27
order: 1
tags: [foundations, geometry]
parents: [Distance Measures]
---

> **Why it matters.** When vectors encode *meaning* (documents, sentence embeddings, image features), their direction carries the signal and their length is mostly noise (document length, word frequency). Cosine similarity compares directions only, which is why it is the default score for semantic search, retrieval and contrastive learning.

**Builds on:** [[Vectors]] · [[Dot Product and Norms]] · [[Distance Measures]]<br>**Leads to:** [[Euclidean Distance]] · [[Embeddings]] · [[Attention]] · [[k-Nearest Neighbors]] · [[Contrastive Learning]] · [[Retrieval-Augmented Generation]]
{: .nb-path}

## Direction, not length

Two arrows from the origin are "similar" if they point the same way, however long they are. A one-page article about cats and a ten-page article about cats have word-count vectors of very different lengths but nearly the same direction; cosine calls them near-identical, while Euclidean distance calls them far apart.

The score is the cosine of the angle between the arrows: $$1$$ for the same direction, $$0$$ for perpendicular (unrelated), $$-1$$ for opposite.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/cosine-similarity.svg" alt="" width="120" height="84">
<div markdown="1">

**A stretched arrow.** Take two arrows and stretch one of them to more than twice its length. Watch two numbers, the cosine of the angle and the distance between the tips. Which one moves?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[3,1],"b":[1,1.5],"show":"cosine","difference":true,"play":"stretch"}'></div>
<figcaption>Press Play: b = (1, 1.5) grows to 2.5 times its length, then shrinks. Watch two numbers: cos θ stays at 0.789, while the distance ‖a − b‖ (green) keeps changing.</figcaption>
</figure>

What to notice:

- **The angle ignores length.** Stretching b does not turn it, so cos θ does not move.
- **The distance does not ignore it.** The tips drift apart although the direction is the same.
- **Drag b to turn it.** Only then does cos θ change: toward 1 when the arrows line up, 0 at a right angle, −1 when they are opposite.

## The cosine of the angle

For non-zero $$x, y \in \mathbb{R}^d$$,

$$
\cos(x, y) = \frac{x^\top y}{\lVert x \rVert_2 \, \lVert y \rVert_2} = \frac{\sum_i x_i y_i}{\sqrt{\sum_i x_i^2}\,\sqrt{\sum_i y_i^2}} \in [-1, 1].
$$

It comes straight from the geometric form of the dot product, $$x^\top y = \lVert x \rVert \lVert y \rVert \cos\theta$$ ([[Dot Product and Norms]]). Equivalently, normalize both vectors to unit length, $$\hat{x} = x / \lVert x \rVert$$, and take the dot product: $$\cos(x, y) = \hat{x}^\top \hat{y}$$.

<figure class="nb-fig">
<svg viewBox="0 0 580 256" width="580" role="img" aria-label="Vectors a, b and c: b points the same way as a but is longer; c is close to a but points elsewhere">
<line class="ax" x1="40" y1="236" x2="380" y2="236"/>
<line class="ax" x1="50" y1="246" x2="50" y2="36"/>
<line class="c1 thick" x1="50" y1="236" x2="154" y2="184"/>
<polygon class="f1" points="162,180 156,188 151.9,180"/>
<line class="c2 thick" x1="50" y1="236" x2="322.3" y2="72.6"/>
<polygon class="f2" points="330,68 324.6,76.5 320,68.8"/>
<line class="c3 thick" x1="50" y1="236" x2="102" y2="132"/>
<polygon class="f3" points="106,124 106,134.1 98,130"/>
<text class="t" x="168" y="194">a = (2, 1)</text>
<text class="t" x="306" y="58">b = (5, 3)</text>
<text class="t" x="76" y="114">c = (1, 2)</text>
<path class="c2 thick" d="M184.2,168.9 L183.9,168.4 L183.6,167.8 L183.3,167.3 L183.1,166.8 L182.8,166.2 L182.5,165.7 L182.2,165.2 L181.9,164.6 L181.6,164.1 L181.3,163.6 L181.1,163 L180.8,162.5 L180.5,162 L180.2,161.4 L179.9,160.9 L179.5,160.4 L179.2,159.9 L178.9,159.3 L178.6,158.8"/>
<text class="ts" x="174" y="148" text-anchor="end">4.4°</text>
<path class="c3 thick" d="M103.7,209.2 L102.7,207.4 L101.7,205.6 L100.7,203.9 L99.5,202.2 L98.4,200.5 L97.1,198.9 L95.9,197.3 L94.5,195.8 L93.1,194.3 L91.7,192.9 L90.2,191.5 L88.7,190.1 L87.1,188.9 L85.5,187.6 L83.8,186.5 L82.1,185.3 L80.4,184.3 L78.6,183.3 L76.8,182.3"/>
<text class="ts" x="97.8" y="192.2">36.9°</text>
<line class="cm dash" x1="162" y1="180" x2="330" y2="68"/>
<line class="cm dash" x1="162" y1="180" x2="106" y2="124"/>
<text class="tb" x="400" y="40">compared with a</text>
<text class="t" x="400" y="66">b: cos = 0.997</text>
<text class="t" x="400" y="82">    ‖a − b‖ = 3.61</text>
<text class="t" x="400" y="112">c: cos = 0.800</text>
<text class="t" x="400" y="128">    ‖a − c‖ = 1.41</text>
<text class="ts" x="400" y="160">Cosine: b is nearer.</text>
<text class="ts" x="400" y="176">Euclidean: c is nearer.</text>
</svg>
<figcaption>Figure 1. Cosine similarity looks only at the angle: b is almost parallel to a (4.4°), so cos ≈ 1, even though its tip is far away. Euclidean distance looks at the tips (dashed): c is closer, although it points 36.9° away.</figcaption>
</figure>

## A short note, a long paper and a cat note

**Three texts.** A short note about learning, a long paper on the same topic, and a short note about cats. Which one is "closest" to the first note if you compare word counts?

Word counts over the vocabulary (*learning*, *model*, *cat*):

- A, a short note: $$(1, 1, 0)$$;
- B, a long paper on the same topic: $$(10, 10, 1)$$;
- C, a note about cats: $$(0, 1, 1)$$.

A vs B: $$A^\top B = 10 + 10 + 0 = 20$$, $$\lVert A \rVert = \sqrt{2} = 1.414$$, $$\lVert B \rVert = \sqrt{201} = 14.18$$, so

$$
\cos(A, B) = \frac{20}{\sqrt{2}\,\sqrt{201}} = 0.998.
$$

A vs C: $$A^\top C = 1$$, $$\lVert C \rVert = \sqrt{2}$$, so $$\cos(A, C) = 1/2 = 0.5$$.

Euclidean distance says the opposite: $$\lVert A - B \rVert = \sqrt{81 + 81 + 1} = 12.77$$ but $$\lVert A - C \rVert = \sqrt{1 + 0 + 1} = 1.41$$. Cosine puts the long paper next to the note (right topic); Euclidean puts the cat note next to it (similar length).

The same thing happens with real text (Figure 2). Cut the lines of nine Shakespeare characters, from nine plays, into excerpts of random length. Turn every excerpt into a word-count vector and ask which excerpt is nearest to which.

<figure class="nb-fig">
<img src="/assets/img/notebook/cosine-similarity-shakespeare.png" alt="Three panels. a: log–log scatter of each excerpt's length against the length of its nearest neighbour; orange Euclidean neighbours lie below the diagonal, many at the minimum length of 20 words, while blue cosine neighbours lie mostly at the top, 400 to 600 words, whatever the query's length. b: for one 174-word Romeo excerpt, the cosine similarity to every other excerpt against that excerpt's length; similarity rises with length; the Euclidean nearest (orange ring) is a 45-word excerpt by another character with cosine 0.41, the cosine nearest (blue ring) is a 481-word Romeo excerpt with cosine 0.56. c: bars of how often the nearest neighbour comes from the same character: 29% for Euclidean distance on raw counts, 43% for cosine, 43% for Euclidean distance on unit-length vectors, against a dashed chance line at 12%." loading="lazy">
<figcaption>Figure 2. Real text: 229 excerpts from nine Shakespeare characters. (a) The Euclidean nearest neighbour is usually just a shorter excerpt. (b) One query from Romeo: the Euclidean neighbour is another character, the cosine neighbour is Romeo again. (c) Cosine finds the same character more often, 43% against 29%.
<span class="nb-credit">Data: Shakespeare's plays (public domain), as compiled in Karpathy's tiny-shakespeare (char-rnn, MIT licence). Figure drawn for this notebook.</span></figcaption>
</figure>

<details class="nb-more" markdown="1">
<summary markdown="span">Figure 2 in detail: all the measurements</summary>

Word-count vectors of 229 excerpts (20 to 600 words of consecutive lines, 5,878 distinct words) from nine Shakespeare characters in nine plays. (a) Euclidean distance mostly measures length. For 93% of excerpts the Euclidean nearest neighbour is shorter than the excerpt itself (median 58 words against 121), often one of the shortest of all, because a short count vector sits close to the origin and so close to everything. The cosine neighbour ignores the query's length.

(b) One query, the first 174 words of Romeo. Its Euclidean nearest is a 45-word excerpt by another character, only 59th by cosine; its cosine nearest is 481 words of Romeo. Cosine is not entirely blind to length either: on raw counts, longer excerpts share more common words with anything, so the cosine neighbour is longer than the query 91% of the time.

(c) Measured by whether the nearest excerpt comes from the same character, cosine gets 43% against 29% for Euclidean distance (chance: 12%). Euclidean distance between unit-length vectors picks exactly the same neighbours as cosine, as ‖x̂ − ŷ‖² = 2 − 2 cos(x, y) requires.

</details>

## Scale invariance and the link to Euclidean distance

Key properties:

- **Scale invariant**: $$\cos(a x, b y) = \cos(x, y)$$ for any $$a, b > 0$$.
- **Link to Euclidean distance**: for unit vectors, $$\lVert \hat{x} - \hat{y} \rVert^2 = 2 - 2\cos(x, y)$$. So after normalization, ranking by cosine and ranking by [[Euclidean Distance]] give the same neighbours.
- **Cosine distance** $$1 - \cos(x, y)$$ is handy but is *not* a true metric (it can break the triangle inequality); the angle $$\arccos(\cos(x, y))$$ is.
- With non-negative features (counts, TF-IDF) the value lies in $$[0, 1]$$.

Check the link on the example: $$2 - 2(0.5) = 1$$, and indeed $$\hat{A} - \hat{C} = (0.707, 0, -0.707)$$ has squared length $$1$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Two cautions when you use it</summary>

Two practical cautions follow from the formula. Cosine is undefined for a zero vector; add a small $$\epsilon$$ to the denominator in code. And if magnitude carries information (ratings, intensities), cosine throws it away; consider the raw dot product or Euclidean distance.

</details>

## Where cosine is used: retrieval, attention, contrastive learning

Whenever a vector stands for a meaning, cosine is the usual first choice: search, recommendation, attention, matching images to text.

<details class="nb-more" markdown="1">
<summary markdown="span">Six places where cosine appears</summary>

- [[Embeddings]]: nearest-neighbour search over word, sentence and image embeddings usually ranks by cosine.
- [[Attention]] scores a query against keys with a dot product; with normalized queries and keys it is exactly cosine (times a temperature).
- [[k-Nearest Neighbors]] on text or embeddings often uses cosine instead of Euclidean distance.
- [[Contrastive Learning]] (e.g. [[CLIP]]'s image-text training) pushes cosine similarity up for matching pairs and down for the rest.
- [[Retrieval-Augmented Generation]] ranks document chunks by cosine similarity to the question's embedding before handing the best ones to the language model.
- Weight vectors in [[Neural Networks]] are sometimes compared with cosine to see whether two units learned the same feature.

Embeddings that all share a large common component look similar to each other; subtract the mean first ("centering") to make cosine more discriminative.

</details>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Compute $$\cos(x, y)$$ for $$x = (3, 4)$$ and $$y = (4, 3)$$, and then for $$x$$ and $$-2x$$.</summary>

$$x^\top y = 12 + 12 = 24$$ and both norms are 5, so $$\cos(x, y) = 24/25 = 0.96$$. For $$-2x$$ the dot product is $$-2 \lVert x \rVert^2 = -50$$ and the norms are 5 and 10, so the cosine is $$-1$$: scale invariance holds only for positive factors.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does cosine put a ten-page article and a one-page note on the same topic close together, while Euclidean distance puts them far apart?</summary>

Their word-count vectors point in nearly the same direction but have very different lengths. Cosine compares only directions, $$\cos(ax, y) = \cos(x, y)$$ for $$a > 0$$, so it ignores length. Euclidean distance compares the tips of the arrows, and the long document's tip is far from the short one's.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two unit-length embeddings have cosine similarity 0.8. What is the Euclidean distance between them?</summary>

$$\lVert \hat{x} - \hat{y} \rVert^2 = 2 - 2 \cdot 0.8 = 0.4$$, so the distance is $$\sqrt{0.4} \approx 0.63$$. Because this is a decreasing function of the cosine, both measures rank neighbours the same way on normalized vectors (see [Scale invariance and the link to Euclidean distance](#scale-invariance-and-the-link-to-euclidean-distance)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two users rated the same three films $$(1, 1, 1)$$ and $$(5, 5, 5)$$ on a 1–5 scale. What does cosine similarity say about them, and is that right?</summary>

Cosine is 1, "identical taste", yet one user disliked every film and the other loved them all. Here the magnitude is the information, and cosine throws it away. Subtract the middle of the scale, 3, first: the vectors become $$(-2, -2, -2)$$ and $$(2, 2, 2)$$, and their cosine is $$-1$$. Or use a measure that keeps magnitude, such as Euclidean distance. (Subtracting each user's own mean, a common step in recommender systems, would not help here: both vectors become zero and the cosine is undefined.)

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In an embedding model, almost every pair of sentences has cosine similarity above 0.9, so search results look arbitrary. What is a likely cause and a simple fix?</summary>

The embeddings share a large common component, so they all point roughly the same way and the cosines are dominated by it. Subtract the mean embedding (centering) before computing cosines; the differences between sentences then decide the angle.

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 3 "Analytic Geometry", the section "Angles and Orthogonality".
- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): the chapter on dot products and duality, for the geometric picture.
- [CS224n](https://web.stanford.edu/class/cs224n/): the word-vector lectures, where word similarity and analogies are measured with cosine.
