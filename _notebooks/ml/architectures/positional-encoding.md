---
title: Positional Encoding
updated: 2027-01-02
order: 5
tags: [deep-learning, nlp]
---

> **Why it matters.** [[Attention]] treats its input as a *set*: shuffle the tokens and the outputs are shuffled the same way, nothing else changes. So without extra help, "dog bites man" and "man bites dog" look identical to it. A positional encoding makes the order visible. The original method adds a vector to each token embedding that is different for every position. Most current language models instead turn the query and key vectors by an angle that depends on the position.

**Builds on:** [[Vectors]] · [[Dot Product]] · [[Embeddings]] · [[Attention]]<br>**Leads to:** [[Transformer]] · [[Language Models]] · [[Long Context]]
{: .nb-path}

## A barcode for every position

We want to give each position its own vector, like a barcode, that the network can read. Writing the position itself (1, 2, 3, ..., 4000) into one coordinate of the token's vector is a bad idea. The entries of an embedding are usually small, often below 1, so a 4000 next to them would dominate every dot product.

The **sinusoidal encoding** of the original Transformer uses many clock hands that turn at different speeds instead. With each position, every hand turns a little further. The fastest hand goes round once in about 6 positions, the next is a bit slower, and the slowest takes tens of thousands of positions for one turn. The position of a hand is written down as two numbers, the sine and the cosine of its angle.

This has three advantages. All hands together tell the positions apart, just as hours, minutes and seconds together tell you the time of day. Every number stays between −1 and 1. And nearby positions get similar numbers, because no hand turns far in one step compared with a full turn.

## The sinusoidal encoding

Let $$d$$ be the number of entries of a token vector, an even number. The encoding $$PE(pos)$$ of position $$pos = 0, 1, 2, \dots$$ also has $$d$$ entries. They form $$d/2$$ pairs, one for each clock hand, numbered $$i = 0, 1, \dots, d/2 - 1$$. Entry $$2i$$ is the sine and entry $$2i + 1$$ the cosine of the angle of hand $$i$$:

$$
\begin{aligned}
PE(pos, 2i) &= \sin(\omega_i \, pos), \\
PE(pos, 2i+1) &= \cos(\omega_i \, pos),
\end{aligned}
\qquad \omega_i = \frac{1}{10000^{2i/d}} .
$$

- $$\omega_i$$, the **frequency**, is the angle in radians by which hand $$i$$ turns per position. A full turn is $$2\pi$$ radians, so it takes $$2\pi / \omega_i$$ positions, called the **wavelength**.
- The fastest hand has $$\omega_0 = 1$$ and a wavelength of $$2\pi \approx 6.3$$ positions. The slowest has $$i = d/2 - 1$$ and a wavelength of $$2\pi \cdot 10000^{(d-2)/d}$$, which comes close to $$2\pi \cdot 10000 \approx 63{,}000$$ positions when $$d$$ is large. From one hand to the next, the wavelength is multiplied by the same factor, $$10000^{2/d}$$.
- The encoding is **added** to the token embedding: the input to the first layer at position $$pos$$ is $$x_{pos} = E[\text{token}] + PE(pos)$$, where $$E[\text{token}]$$ is the token's row in the embedding table. Adding does not hopelessly mix the two: in a space with hundreds of dimensions, token vectors and position vectors can lie in nearly perpendicular directions, so a learned matrix can still read one without the other.
- The order of the entries varies. Some code alternates sine and cosine, as here. Other code puts all sines first and then all cosines. Both contain the same numbers, but weights trained with one order do not work with the other.

<figure class="nb-fig">
<div class="nb-widget" data-widget="positional" data-config='{"d":32,"n":50}'></div>
<figcaption>Try it: each row is the encoding of one position, with d = 32 numbers (blue positive, orange negative). The fast hands are on the left, where the colours change from row to row. The slow hands are on the right, where they barely change. Hover a row: the curve on the right is its dot product with every other position. It peaks at the row itself, at d/2 = 16, because each of the d/2 pairs contributes sin² + cos² = 1. The shape is the same wherever you hover, because the dot product depends only on the distance.</figcaption>
</figure>

The same formula is used outside language too. [[Diffusion Models]] create an image by removing noise in many numbered steps, and they tell the network the number of the current step with these sines and cosines.

## Relative positions are rotations

Order often matters as a distance: "the word just before this one", "the word 3 tokens back". It helps if the encoding treats such a distance in the same way everywhere in the text.

The clock hands do this. A hand with frequency $$\omega = 0.5$$ turns by 0.5 radians per position. From position 2 to position 5 its angle goes from $$0.5 \cdot 2 = 1$$ to $$0.5 \cdot 5 = 2.5$$. From position 10 to position 13 it goes from 5 to 6.5. Both times it turns by 1.5: three steps always mean the same turn.

In general, moving $$k$$ steps ahead turns a hand by the angle $$\omega k$$, whatever the starting position $$pos$$. Written for one pair of coordinates, this is a rotation matrix that does not contain $$pos$$. It follows from the addition formulas $$\sin(a + b) = \sin a \cos b + \cos a \sin b$$ and $$\cos(a + b) = \cos a \cos b - \sin a \sin b$$, with $$a = \omega \, pos$$ and $$b = \omega k$$:

$$
\begin{pmatrix} \sin(\omega (pos+k)) \\ \cos(\omega (pos+k)) \end{pmatrix} = \begin{pmatrix} \cos \omega k & \sin \omega k \\ -\sin \omega k & \cos \omega k \end{pmatrix} \begin{pmatrix} \sin(\omega \, pos) \\ \cos(\omega \, pos) \end{pmatrix} .
$$

Two useful facts follow:

- **The dot product between two encodings depends only on their distance:** $$PE(p)^\top PE(p+k) = \sum_i \cos(\omega_i k)$$. Each pair contributes $$\sin a \sin b + \cos a \cos b$$, which is $$\cos(b - a)$$, the cosine of the angle the hand has turned between the two positions. The sum is largest at $$k = 0$$, where every cosine is 1.
- **"Look 3 tokens back" is easy to express.** In [[Attention]], the query matrix $$W_Q$$ only has to contain one fixed rotation, by $$-3$$ steps. It turns $$PE(p)$$ into $$PE(p-3)$$. If $$W_K$$ passes the encodings on unchanged, this query matches the key at position $$p - 3$$ best, by the first fact. The same matrix works at every $$p$$.

## The sinusoids for d = 4, by hand

Take $$d = 4$$, so there are two frequencies: $$\omega_0 = 1$$ and $$\omega_1 = 1/10000^{2/4} = 1/100$$. The encoding is $$PE(pos) = \big(\sin pos,\ \cos pos,\ \sin(pos/100),\ \cos(pos/100)\big)$$.

| position | $$\sin pos$$ | $$\cos pos$$ | $$\sin(pos/100)$$ | $$\cos(pos/100)$$ |
|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 1.0000 |
| 2 | 0.9093 | −0.4161 | 0.0200 | 0.9998 |

**Unique and bounded.** Each row is different, every entry is in $$[-1, 1]$$, and every vector has length $$\sqrt{2}$$, because each of the two pairs contributes $$\sin^2 + \cos^2 = 1$$ to the sum of squares.

**Distance only.** Neighbouring positions have the same dot product wherever they are:

- $$PE(0)^\top PE(1) = 0 \cdot 0.8415 + 1 \cdot 0.5403 + 0 \cdot 0.0100 + 1 \cdot 1.0000 = 1.5403$$.
- $$PE(1)^\top PE(2)$$ $$= 0.8415 \cdot 0.9093 + 0.5403 \cdot (-0.4161)$$ $$+\, 0.0100 \cdot 0.0200 + 1.0000 \cdot 0.9998$$ $$= 0.7652 - 0.2248 + 0.0002 + 0.9998$$ $$= 1.5403$$.

The formula $$\sum_i \cos(\omega_i k)$$ gives the same: with $$k = 1$$ and the two frequencies 1 and 0.01 it is $$\cos(1) + \cos(0.01) = 0.5403 + 0.99995 = 1.5403$$.

**Rotation.** The first pair of position 1 is $$(0.8415, 0.5403)$$. Going one step further turns it by $$\omega_0 \cdot 1 = 1$$ radian. The rotation matrix above gives

- first entry: $$\cos 1 \cdot 0.8415 + \sin 1 \cdot 0.5403 = 0.4546 + 0.4546 \approx 0.9093$$,
- second entry: $$-\sin 1 \cdot 0.8415 + \cos 1 \cdot 0.5403 = -0.7081 + 0.2919 \approx -0.4161$$.

This is the first pair of position 2 in the table. (The sums differ in the last digit because the terms are rounded.)

## Learned absolute positions

GPT-2 and BERT, two Transformer language models from 2019 and 2018, instead *learn* one vector per position. They have a second [[Embedding]] table with one row per position, and the row is added to the token embedding just like the sinusoidal vector. This has one clear limit. GPT-2 was trained on texts of up to 1,024 tokens, so its table has 1,024 rows. A 1,025th token has no row, so the model cannot be run on longer texts.

What does such a table learn? Figure 1 looks at the table of GPT-2 small, the smallest GPT-2 model, and compares it with the sinusoidal encoding.

<figure class="nb-fig">
<img src="/assets/img/notebook/positional-encoding-gpt2.png" alt="Three panels. a: 1024 by 1024 heat map of cosine similarity between GPT-2's learned position vectors, red for positive and blue for negative; a broad red band runs along the diagonal and is flanked by alternating blue and red bands that curve towards the corners, with similarities down to about −0.9. b: the same heat map for the sinusoidal encoding with d = 768; a thin dark red diagonal on a pale red background that fades slowly away from it, all similarities between 0.16 and 1. c: the first three principal components of GPT-2's position table plotted against position; the first two are smooth oscillations of a little under three periods over the 1024 positions, a quarter period apart like a sine and a cosine, and the third is a slow, almost monotone decline." loading="lazy">
<figcaption>Figure 1. What GPT-2 small learned, against the sinusoidal formula. (a) [[Cosine Similarity]] between every pair of learned position vectors: near neighbours are almost identical, then the similarity falls, turns negative and rises again, like a wave. (b) The same map for the sinusoidal encoding: sharp near the diagonal, pale elsewhere. (c) The 768 numbers per position vary almost only along three directions, found with [[PCA]]: these explain 90% of the differences between rows. The first two are waves a quarter period apart, just like a sine and a cosine. So training found a code with a clock hand by itself. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: GPT-2 small position embeddings (Radford et al. 2019; openai-community/gpt2, MIT licence). Figure drawn for this notebook (computed).</span></figcaption>
</figure>

**What adding does to the score.** Adding mixes content and position in the attention scores. Let $$x_m$$ be the embedding of the token at position $$m$$ and $$p_m$$ its position vector, learned or sinusoidal. Attention sees only the sum $$x_m + p_m$$. The score of query $$m$$ and key $$n$$ is the product of the two sums with the matrix $$M = W_Q W_K^\top$$ in between ([[Attention]]; we leave out the division by $$\sqrt{d_k}$$). Multiplied out, it has four terms:

$$
\begin{aligned}
(x_m + p_m)^\top M (x_n + p_n) &= x_m^\top M x_n + x_m^\top M p_n \\
&\quad + p_m^\top M x_n + p_m^\top M p_n , \\
M &= W_Q W_K^\top .
\end{aligned}
$$

The first term compares content with content, which is what we want. The next two compare content with an absolute position, such as "this word" with "slot 57". The last compares two positions. We would like it to depend only on the distance $$n - m$$, so that "3 tokens back" means the same everywhere. That holds for special matrices $$M$$, for example when $$M$$ leaves the sinusoidal vectors unchanged, but not for most.

So the network can learn to use distances, but nothing forces it to. The position vector is also added only once, before the first layer. Every later layer has to read it from a vector to which the layers before it have already added their own outputs ([[Residual Connections]]).

## Rotary position embedding (RoPE)

Most of today's large language models (LLMs), for example Meta's Llama models and most open models since, use **RoPE**, short for rotary position embedding. It adds nothing to the input. Instead, inside *every* attention layer, it rotates each query and key. A vector at position $$m$$ is turned by the angle $$m \, \omega_i$$ in its $$i$$-th pair of coordinates, with the same frequencies $$\omega_i$$ as the sinusoidal encoding.

**Why rotating works.** We want the score of a query and a key to depend on their content and on the distance between them, and not on where in the text the pair sits. The dot product of two 2-D vectors depends only on their lengths and on the angle between them. Take one pair of coordinates with $$\omega = 1$$, so a vector turns by 1 radian per position. Rotate the query by 3 because it sits at position 3, and the key by 1 because it sits at position 1. The angle between them has changed by 2, the distance between the two positions. Now move the same pair to positions 7 and 5. Both vectors turn by 4 more, so the angle between them stays the same, and so does the score. Figure 2 below draws this example.

**The same argument as a formula.** Split $$q$$ and $$k$$ into $$d/2$$ coordinate pairs. Here $$d$$ is the size of one head's query, called $$d_k$$ in [[Attention]], not the model width, and the $$\omega_i$$ are computed with this $$d$$. Let $$R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}$$ rotate a 2-D vector by angle $$\theta$$. For pair $$i$$, the query at position $$m$$ and the key at position $$n$$ become

$$
\tilde q_m = R(m\,\omega_i)\, q, \qquad \tilde k_n = R(n\,\omega_i)\, k .
$$

Two facts about rotations are needed. Transposing a rotation matrix turns the other way, $$R(a)^\top = R(-a)$$. And two rotations after each other add their angles, $$R(a) R(b) = R(a + b)$$. The dot product is then

$$
\tilde q_m^\top \tilde k_n = q^\top R(m\omega_i)^\top R(n\omega_i)\, k
$$

$$
= q^\top R(-m\omega_i)\, R(n\omega_i)\, k
$$

$$
= q^\top R\big((n - m)\,\omega_i\big)\, k .
$$

The absolute positions have cancelled: the score depends on the content ($$q$$, $$k$$) and on the offset $$n - m$$ only. The full score is the sum of this over the $$d/2$$ pairs.

<figure class="nb-fig">
<svg viewBox="0 0 560 290" width="560" role="img" aria-label="RoPE rotates a query and a key by angles proportional to their positions; for positions 3 and 1 and for positions 7 and 5 the angle between them is the same">
<circle class="cm thin dash" cx="140" cy="145" r="94.9"/>
<line class="grid" x1="30" y1="145" x2="250" y2="145"/><line class="grid" x1="140" y1="35" x2="140" y2="255"/>
<line class="c1 thick" x1="140" y1="145" x2="107.0" y2="192.8"/><polygon class="f1" points="101.8,200.2 103.7,190.5 110.2,195.0"/><text class="t tc" x="93.9" y="215.7">q rotated by 3</text>
<line class="c2 thick" x1="140" y1="145" x2="161.2" y2="61.8"/><polygon class="f2" points="163.4,53.1 165.0,62.8 157.3,60.8"/><text class="t tc" x="166.8" y="43.5">k rotated by 1</text>
<text class="tb tc" x="140" y="16">query at 3, key at 1</text>
<text class="ts tc" x="140" y="282">angle between them 159.6°, score q·k = −6.627</text>
<circle class="cm thin dash" cx="420" cy="145" r="94.9"/>
<line class="grid" x1="310" y1="145" x2="530" y2="145"/><line class="grid" x1="420" y1="35" x2="420" y2="255"/>
<line class="c1 thick" x1="420" y1="145" x2="405.5" y2="88.8"/><polygon class="f1" points="403.2,80.1 409.3,87.8 401.6,89.8"/><text class="t tc" x="399.7" y="70.5">q rotated by 7</text>
<line class="c2 thick" x1="420" y1="145" x2="469.1" y2="215.4"/><polygon class="f2" points="474.3,222.8 465.9,217.7 472.4,213.1"/><text class="t tc" x="482.3" y="238.3">k rotated by 5</text>
<text class="tb tc" x="420" y="16">query at 7, key at 5</text>
<text class="ts tc" x="420" y="282">angle between them 159.6°, score q·k = −6.627</text>
</svg>
<figcaption>Figure 2. RoPE on one coordinate pair with ω = 1, for q = (1, 2) and k = (3, 1). Each vector is rotated by its position (in radians). Shifting both positions by 4 turns the whole picture but keeps the angle between q and k, so the attention score is the same: it depends only on the offset 3 − 1 = 7 − 5 = 2.</figcaption>
</figure>

The RoFormer paper, which introduced RoPE, draws the same idea for a whole vector (Figure 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/positional-encoding-rope.png" alt="Diagram from the RoFormer paper. Top, inside a dashed box labelled d=2: a query or key pair (x1, x2) with constant angle theta 1 and position m is rotated by the angle m theta 1 on a 2-D plot, giving the position-encoded pair (x'1, x'2). Bottom: six query or key vectors at positions 1 to 6, each split into coloured pairs with angles theta 1 to theta d/2, become position-encoded vectors whose colours shade differently for each position." width="640" loading="lazy">
<figcaption>Figure 3. RoPE as drawn in the RoFormer paper. Top (d = 2): a query or key pair (x₁, x₂) at position m is rotated by the angle mθ₁. Bottom: a d-dimensional query or key is split into d/2 pairs, each with its own frequency θ₁ … θ_{d/2} (ω_i in this note), and every pair is rotated by an angle proportional to the token's position, 1 to 6 here; the shading shows the rotation changing with position.
<span class="nb-credit">Source: Su et al. (2021), <a href="https://arxiv.org/abs/2104.09864">RoFormer: Enhanced Transformer with Rotary Position Embedding</a>, Fig. 1. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**Check the numbers** of Figure 2, with $$\omega = 1$$, $$q = (1, 2)$$ and $$k = (3, 1)$$.

- **Positions 3 and 1.** The query is turned by 3 radians: $$\tilde q = (\cos 3 \cdot 1 - \sin 3 \cdot 2,\ \sin 3 \cdot 1 + \cos 3 \cdot 2) = (-1.272, -1.839)$$. In the same way, turning $$k$$ by 1 radian gives $$\tilde k = (0.779, 3.065)$$. The score is $$(-1.272) \cdot 0.779 + (-1.839) \cdot 3.065 = -6.627$$.
- **Positions 7 and 5.** Now $$\tilde q = (-0.560, 2.165)$$ and $$\tilde k = (1.810, -2.593)$$. The score is $$(-0.560) \cdot 1.810 + 2.165 \cdot (-2.593) = -6.627$$ again.
- **With the formula.** In both cases $$n - m = -2$$. Turning $$k$$ by −2 radians gives $$R(-2)\,k = (-0.339, -3.144)$$, and $$q^\top R(-2)\,k = 1 \cdot (-0.339) + 2 \cdot (-3.144) = -6.627$$.

(The products are computed with unrounded values.)

This design has several advantages:

- **Scores depend on distance.** "Look 3 tokens back" means the same thing at position 10 and at position 10,000, in every layer.
- **Content is untouched.** Rotations preserve lengths, and the values $$v$$ are not rotated, so what a token sends is not mixed with where it sits.
- **Many scales at once.** Fast pairs (large $$\omega_i$$) turn a lot per step, so their score changes clearly when a token is one place further away. Slow pairs barely turn over thousands of tokens, so in them a query can match a key by content alone, even far back in the text.
- **No parameters**, and each new coordinate needs only two multiplications, one with a cosine and one with a sine.
- **Not only for sequences.** When attention works on an image, the tokens are small square pieces of it, called patches. Some coordinate pairs can turn with the patch's row and the others with its column, so attention sees both distances. Many newer image models do this ([[Vision Transformer]]), and some vision-language models add a third index for time ([[Vision-Language Models#Positions on a grid|Positions on a grid]]).

## Long contexts

The text a language model can look back at is called its **context**. Can a model that was trained on short contexts be used on longer ones? That depends largely on its positional encoding.

With RoPE, a model only learns the angles it sees during training. The fast pairs have gone round many times within the trained length, so they have seen every angle. The slowest pairs have not finished one turn. Beyond the trained length they reach angles the model has never seen, and quality drops. Two methods change the angles to avoid this:

- *Position interpolation* divides all positions by a factor. To use a model trained on 4,096 tokens with 8,192, divide by 2, and the last token is again at position 4,096. The model is then trained a little further to get used to the smaller steps.
- Others raise the base 10000 in $$\omega_i = 1/10000^{2i/d}$$. This slows the slow pairs the most and leaves the fastest pair unchanged, because $$\omega_0 = 1$$ for every base. Llama 3 uses a base of 500,000.

*ALiBi* (attention with linear biases) uses no position vectors and no rotations. It subtracts from every attention score a penalty proportional to the distance $$\lvert i - j \rvert$$ between the query at position $$i$$ and the key at position $$j$$, so far tokens count less. Each head has its own factor.

In the table, "absolute" means that the encoding says where a token is in the text, and "relative" that the scores depend only on the distance between two tokens.

| scheme | where position enters | absolute or relative | used by |
|---|---|---|---|
| sinusoidal | added to the input once | absolute (distances can be computed from it) | original Transformer |
| learned table | added to the input once | absolute, fixed maximum length | GPT-2, BERT |
| RoPE | rotates q and k in every layer | relative | Llama family, most open LLMs |
| ALiBi | penalty on every attention score | relative | BLOOM (an open multilingual LLM) |

**No encoding at all.** A language model can do without any of these. Its causal mask lets each token see only itself and earlier tokens, and this already carries some order: token 1 sees one token, token 2 sees two tokens, and so on. In the first layer, a token still cannot tell in which order the tokens *before* it came, because their values go into its average as a set. The next layer can. By then each of those tokens has itself averaged over a different number of tokens, so their vectors contain traces of their positions. Large enough language models trained with no positional encoding (*NoPE*) come close to models that have one ([Haviv et al., 2022](https://arxiv.org/abs/2203.16634)). Several recent models do this in part. Some skip RoPE in the few layers that attend to the whole context, where no angle can then go out of range; others rotate only some of the coordinate pairs (*partial RoPE*).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For the sinusoidal encoding with $$d = 8$$, what are the four frequencies $$\omega_i$$, and what is the wavelength of the slowest one?</summary>

$$\omega_i = 10000^{-2i/8} = 10000^{-i/4}$$, so $$\omega = 1,\ 0.1,\ 0.01,\ 0.001$$ for $$i = 0, 1, 2, 3$$. The slowest pair turns by 0.001 radians per position, so a full turn takes $$2\pi / 0.001 \approx 6{,}283$$ positions.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With RoPE on one coordinate pair, $$\omega = \pi/2$$ and $$q = k = (1, 0)$$, what is the score $$\tilde q_m^\top \tilde k_n$$ for offsets $$n - m = 0, 1, 2$$?</summary>

The score is $$q^\top R\big((n - m)\,\omega\big)\, k = \cos\big((n - m)\,\pi/2\big)$$, because $$q$$ and $$k$$ have length 1 and the angle between them is $$(n - m)\,\omega$$. For the three offsets the angle is $$0$$, $$\pi/2$$ and $$\pi$$, so the score is $$1$$, $$0$$ and $$-1$$. It depends only on the offset, not on where $$m$$ and $$n$$ sit.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An implementation of RoPE rotates the queries, the keys and the values. What is wrong?</summary>

RoPE rotates only queries and keys, because only their dot product needs the position, and the rotations cancel to the relative offset there. Rotating the values would mix each token's absolute position into the content it sends, which no cancellation removes.

</details>

## Learn more

- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): the section "Representing the order of the sequence using positional encoding", with a heatmap of the full encoding.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): the `PositionalEncoding` module and its plot.
- [Dive into Deep Learning](https://d2l.ai/): the Positional Information section of the Attention chapter: sinusoids as rotations, RoPE, ALiBi and no encoding, compared on contexts longer than the training length, with code.
- [Sebastian Raschka, Understanding Positional Embeddings in Modern LLMs](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings): from learned tables to RoPE step by step with PyTorch code, then which variants recent models use.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): you implement RoPE yourself in the first assignment's Transformer.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** The learned position table of GPT-2 small (1024 positions × 768 dimensions), taken from the released weights, against the sinusoidal encoding of the same size.

(a) Cosine similarity between every pair of learned position vectors. Nearby positions are almost identical (mean similarity 0.997 at distance 1) and the similarity falls off smoothly with distance, then turns negative (−0.48 on average at distance 300) and positive again: a wave in the distance, like the cosine that one sine–cosine pair gives.

(b) The sinusoidal encoding: sharp at distance 1 (0.973), then a pale, always positive background that fades slowly (the lowest value is 0.16), because the slowest quarter of the coordinate pairs turn by less than one radian over the 1024 positions.

(c) Although each vector has 768 coordinates, three directions carry 90% of the table's variation. The first two are smooth waves a quarter period apart, a sine–cosine pair of the kind the formula builds in by hand, at a frequency suited to the 1024-token context; the third varies slowly across the whole range. So training arrived at a similar code although nobody built it in.

</div>
