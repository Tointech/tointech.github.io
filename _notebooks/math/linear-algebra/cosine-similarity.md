---
title: Cosine Similarity
updated: 2027-01-02
order: 1
tags: [foundations, geometry]
parents: [Distance Measures]
---

> **Why it matters.** Texts, images and products are often turned into vectors so that their *meaning* can be compared. In such vectors the direction usually says what something is about, while the length depends on less interesting things, such as how long a text is. Cosine similarity compares only the directions. It is a common score for finding texts by meaning instead of by exact words, and for training models that place similar things close together.

**Builds on:** [[Vectors]] · [[Dot Product and Norms]] · [[Distance Measures]]<br>**Leads to:** [[Euclidean Distance]] · [[Embeddings]] · [[Attention]] · [[k-Nearest Neighbors]] · [[Contrastive Learning]] · [[Retrieval-Augmented Generation]]
{: .nb-path}

## Comparing directions

Two arrows from the origin are "similar" if they point the same way, however long they are. Texts are an example. Count how often each word occurs in a text and put the counts into a vector, one entry per word. A ten-page article about cats uses the same words as a one-page article about cats, only about ten times as often. So its vector points in nearly the same direction but is about ten times as long. Cosine similarity calls the two nearly identical. Euclidean distance calls them far apart, because their tips are.

The score is the cosine of the angle between the arrows. It is $$1$$ when they point in the same direction, $$0$$ when they are perpendicular and $$-1$$ when they point in opposite directions. Two texts that share no word, for example, have cosine $$0$$.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/cosine-similarity.svg" alt="" width="120" height="84">
<div markdown="1">

**A stretched arrow.** Take two arrows and stretch one of them to more than twice its length. Watch two numbers, the cosine of the angle and the distance between the tips. Which one moves?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[3,1],"b":[1,1.5],"show":"cosine","difference":true,"play":"stretch"}'></div>
<figcaption>Press Play: b = (1, 1.5) grows to 2.5 times its length, then shrinks, while a = (3, 1) stays as it is. Watch two numbers: cos θ, the cosine of the angle θ between the arrows, stays at 0.789, while the distance ‖a − b‖ between the tips (green) keeps changing.</figcaption>
</figure>

What to notice:

- **The angle ignores length.** Stretching b does not turn it, so cos θ does not move.
- **The distance does not ignore it.** The tips drift apart although the direction is the same.
- **Drag b to turn it.** Only then does cos θ change: toward 1 when the arrows line up, 0 at a right angle, −1 when they are opposite.

## The cosine of the angle

For two vectors $$x$$ and $$y$$ with $$d$$ entries, neither of them the zero vector,

$$
\cos(x, y) = \frac{x^\top y}{\lVert x \rVert_2 \, \lVert y \rVert_2} = \frac{\sum_i x_i y_i}{\sqrt{\sum_i x_i^2}\,\sqrt{\sum_i y_i^2}} \in [-1, 1].
$$

This is the formula $$x^\top y = \lVert x \rVert \lVert y \rVert \cos\theta$$ from [[Dot Product and Norms]], divided by the two lengths. The top is the dot product and the bottom is the product of the lengths. For the arrows in the figure, $$(3, 1)$$ and $$(1, 1.5)$$, the dot product is $$3 \cdot 1 + 1 \cdot 1.5 = 4.5$$ and the lengths are $$\sqrt{10}$$ and $$\sqrt{3.25}$$, so the cosine is $$4.5 / \sqrt{32.5} \approx 0.789$$.

There is a second way to compute it. First divide each vector by its length, so that it has length 1. The result is written with a hat: $$\hat{x} = x / \lVert x \rVert$$. Then take the dot product: $$\cos(x, y) = \hat{x}^\top \hat{y}$$.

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
<figcaption>Figure 1. Cosine similarity looks only at the angle. For a = (2, 1) and b = (5, 3) the dot product is 13 and the lengths are √5 and √34, so the cosine is 13/√170 ≈ 0.997, an angle of only 4.4°, even though the tip of b is far away. For a and c = (1, 2) it is 4/5 = 0.8, an angle of 36.9°. Euclidean distance looks at the tips (dashed lines), and there c is closer.</figcaption>
</figure>

## A short note, a long paper and a cat note

**Three texts.** A short note about learning, a long paper on the same topic, and a short note about cats. Which one is "closest" to the first note if you compare word counts?

Suppose we count only three words, *learning*, *model* and *cat*, in this order:

- A, the short note, has $$(1, 1, 0)$$: "learning" once, "model" once, "cat" never;
- B, the long paper on the same topic, has $$(10, 10, 1)$$;
- C, the note about cats, has $$(0, 1, 1)$$.

**A and B.** The dot product is $$A^\top B = 1 \cdot 10 + 1 \cdot 10 + 0 \cdot 1 = 20$$. The lengths are $$\lVert A \rVert = \sqrt{1 + 1 + 0} = \sqrt{2}$$ and $$\lVert B \rVert = \sqrt{100 + 100 + 1} = \sqrt{201}$$, so

$$
\cos(A, B) = \frac{20}{\sqrt{2}\,\sqrt{201}} = 0.998.
$$

**A and C.** The dot product is $$A^\top C = 1 \cdot 0 + 1 \cdot 1 + 0 \cdot 1 = 1$$, and both lengths are $$\sqrt{2}$$, so $$\cos(A, C) = 1/(\sqrt{2}\sqrt{2}) = 0.5$$.

Euclidean distance says the opposite. The difference $$A - B$$ is $$(-9, -9, -1)$$, with length $$\sqrt{81 + 81 + 1} = 12.77$$. The difference $$A - C$$ is $$(1, 0, -1)$$, with length $$\sqrt{1 + 0 + 1} = 1.41$$. So by cosine the long paper is closest to the short note, because they share a topic. By Euclidean distance the cat note is closest, because it is also short.

The same thing happens with real text (Figure 2). The lines of nine Shakespeare characters, from nine plays, are cut into 229 excerpts of 20 to 600 words. Every excerpt becomes a word-count vector with one entry for each of the 5,878 different words. Then we ask for each excerpt which other excerpt is nearest to it.

<figure class="nb-fig">
<img src="/assets/img/notebook/cosine-similarity-shakespeare.png" alt="Three panels. a: log–log scatter of each excerpt's length against the length of its nearest neighbour; orange Euclidean neighbours lie below the diagonal, many at the minimum length of 20 words, while blue cosine neighbours lie mostly at the top, 400 to 600 words, whatever the query's length. b: for one 174-word Romeo excerpt, the cosine similarity to every other excerpt against that excerpt's length; similarity rises with length; the Euclidean nearest (orange ring) is a 45-word excerpt by another character with cosine 0.41, the cosine nearest (blue ring) is a 481-word Romeo excerpt with cosine 0.56. c: bars of how often the nearest neighbour comes from the same character: 29% for Euclidean distance on raw counts, 43% for cosine, 43% for Euclidean distance on unit-length vectors, against a dashed chance line at 12%." loading="lazy">
<figcaption>Figure 2. Real text: 229 excerpts from nine Shakespeare characters. (a) Each dot is one excerpt; its length is on the horizontal axis and the length of its nearest neighbour on the vertical one. The Euclidean nearest neighbour is shorter than the excerpt itself in 93% of cases. (b) One query from Romeo: the Euclidean neighbour is another character, the cosine neighbour is Romeo again. (c) How often the nearest neighbour is the same character: 43% with cosine, 29% with Euclidean distance, and 12% if the neighbour were picked at random. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Shakespeare's plays (public domain), as compiled in Karpathy's tiny-shakespeare (char-rnn, MIT licence). Figure drawn for this notebook.</span></figcaption>
</figure>

## Scale invariance and the link to Euclidean distance

Four properties are useful to know:

- **Length does not matter**: $$\cos(a x, b y) = \cos(x, y)$$ for any two positive numbers $$a$$ and $$b$$. They multiply both the dot product and the lengths, and cancel. This is called **scale invariance**.
- **Link to Euclidean distance**: for the vectors scaled to length 1, $$\lVert \hat{x} - \hat{y} \rVert^2 = 2 - 2\cos(x, y)$$ ([[Dot Product and Norms]]). A larger cosine means a smaller distance. So after scaling to length 1, cosine and [[Euclidean Distance]] give the same nearest neighbours.
- **Cosine distance** $$1 - \cos(x, y)$$ turns the similarity into a number that is 0 for equal directions and grows as they differ. But it is *not* a true metric ([[Distance Measures]]), because a detour can come out shorter than the direct way. Take three arrows at 0°, 45° and 90°. The direct distance from the first to the last is $$1 - \cos 90° = 1$$, but going through the middle one takes two steps of 45° and costs only $$2(1 - \cos 45°) \approx 2 \cdot 0.293 \approx 0.59$$. The angle itself, $$\arccos(\cos(x, y))$$, is a true metric between directions.
- **No negative entries, no negative cosine**: if all entries are zero or positive, as with word counts, the dot product cannot be negative, so the value lies between 0 and 1.

Check the link to Euclidean distance on the notes A and C, which had cosine 0.5. The formula gives $$2 - 2(0.5) = 1$$. Directly: dividing by the length $$\sqrt{2}$$ gives $$\hat{A} = (0.707, 0.707, 0)$$ and $$\hat{C} = (0, 0.707, 0.707)$$. Their difference $$(0.707, 0, -0.707)$$ has squared length $$0.5 + 0 + 0.5 = 1$$.

Two cautions follow from the formula. A zero vector has length 0, and dividing by 0 is not possible, so its cosine is undefined. Code usually adds a tiny number, for example $$10^{-8}$$, to the denominator to avoid an error. And if the length carries information, cosine throws it away. Star ratings are an example: a user who gives only 1s and a user who gives only 5s have cosine 1. In such cases use the plain dot product or Euclidean distance.

## Where cosine similarity is used

Cosine is a common first choice whenever a vector stands for a meaning. Each of these uses has its own note later in the book.

- [[Embeddings]] are vectors that a model learns for words, sentences or images. To find similar items, they are usually ranked by cosine.
- [[Attention]] compares a query vector with key vectors by a dot product. If queries and keys are first scaled to length 1, this dot product is the cosine. It is then multiplied by a number, because scores between −1 and 1 would give too even weights.
- [[k-Nearest Neighbors]] predicts from the most similar known examples. For texts and embeddings, "most similar" often means the largest cosine.
- [[Contrastive Learning]] trains a model on pairs that belong together. [[CLIP]], for example, uses images and their captions: training raises the cosine for matching pairs and lowers it for all others.
- [[Retrieval-Augmented Generation]] lets a language model answer from documents. The documents are cut into pieces, the pieces are ranked by the cosine between their embedding and the question's embedding, and the best ones are given to the model.
- In [[Neural Networks]], the weight vectors of two neurons can be compared with cosine, to see whether both respond to the same pattern.

**When all vectors share a large part.** Take $$x = (10, 1)$$ and $$y = (10, -1)$$. Their cosine is $$(100 - 1) / (\sqrt{101}\sqrt{101}) = 99/101 \approx 0.98$$, although their second entries are opposite. The large first entry, which both share, hides the difference. Subtract the average of the two, $$(10, 0)$$, and the vectors become $$(0, 1)$$ and $$(0, -1)$$, with cosine −1. Embeddings can have such a shared part too. Subtracting the average of all vectors first is called **centering**.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Compute $$\cos(x, y)$$ for $$x = (3, 4)$$ and $$y = (4, 3)$$, and then for $$x$$ and $$-2x$$.</summary>

The dot product is $$x^\top y = 12 + 12 = 24$$, and both lengths are $$\sqrt{9 + 16} = 5$$, so $$\cos(x, y) = 24/25 = 0.96$$. For $$-2x = (-6, -8)$$ the dot product with $$x$$ is $$-18 - 32 = -50$$ and the lengths are 5 and 10, so the cosine is $$-50/50 = -1$$. Multiplying by a positive number leaves the cosine unchanged, but a negative number turns the arrow around.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does cosine put a ten-page article and a one-page note on the same topic close together, while Euclidean distance puts them far apart?</summary>

The long article uses the same words about ten times as often, so the two word-count vectors point in nearly the same direction but have very different lengths. Cosine ignores the length: $$\cos(ax, y) = \cos(x, y)$$ for $$a > 0$$. Euclidean distance compares the tips of the arrows, and the long article's tip is far from the short one's.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two unit-length embeddings have cosine similarity 0.8. What is the Euclidean distance between them?</summary>

$$\lVert \hat{x} - \hat{y} \rVert^2 = 2 - 2 \cdot 0.8 = 0.4$$, so the distance is $$\sqrt{0.4} \approx 0.63$$. In this formula a larger cosine always gives a smaller distance, so for vectors of length 1 both measures rank neighbours the same way (see [Scale invariance and the link to Euclidean distance](#scale-invariance-and-the-link-to-euclidean-distance)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two users rated the same three films $$(1, 1, 1)$$ and $$(5, 5, 5)$$ on a 1–5 scale. What does cosine similarity say about them, and is that right?</summary>

Cosine is 1, "identical taste", yet one user disliked every film and the other loved them all. The two vectors point in the same direction, and the difference is only in their lengths, which cosine ignores. Subtract the middle of the scale, 3, first: the vectors become $$(-2, -2, -2)$$ and $$(2, 2, 2)$$, and their cosine is $$-1$$. Or use a measure that keeps the lengths, such as Euclidean distance. (Subtracting each user's own average, a common step in recommender systems, would not help here: both vectors become zero and the cosine is undefined.)

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In an embedding model, almost every pair of sentences has cosine similarity above 0.9, so search results look arbitrary. What is a likely cause and a simple fix?</summary>

A likely cause is that all the embeddings share a large common part, so they all point roughly the same way, like $$(10, 1)$$ and $$(10, -1)$$ above. Subtract the average embedding (centering) before computing cosines. What is left are the differences between the sentences, and these then decide the angle.

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 3 "Analytic Geometry", the section "Angles and Orthogonality".
- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): the chapter on dot products and duality, for the geometric picture.
- [CS224n](https://web.stanford.edu/class/cs224n/): the word-vector lectures, where word similarity and analogies are measured with cosine.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Word-count vectors of 229 excerpts (20 to 600 words of consecutive lines, 5,878 distinct words) from nine Shakespeare characters in nine plays. (a) Euclidean distance mostly measures length. For 93% of excerpts the Euclidean nearest neighbour is shorter than the excerpt itself: the median length is 58 words for the neighbours and 121 for the excerpts. Often it is one of the shortest of all. A short excerpt has small counts, so its vector lies close to the origin, while the tips of two long vectors are usually far apart. The length of the cosine neighbour hardly depends on the length of the query.

(b) One query, the first 174 words of Romeo. Its Euclidean nearest is a 45-word excerpt by another character, only 59th by cosine; its cosine nearest is 481 words of Romeo. Cosine is not entirely blind to length either: longer excerpts contain more of the common words, so they share more words with any other excerpt, and the cosine neighbour is longer than the query 91% of the time.

(c) Measured by whether the nearest excerpt comes from the same character, cosine gets 43% against 29% for Euclidean distance (chance: 12%). Euclidean distance between unit-length vectors picks exactly the same neighbours as cosine, as ‖x̂ − ŷ‖² = 2 − 2 cos(x, y) requires.

</div>
