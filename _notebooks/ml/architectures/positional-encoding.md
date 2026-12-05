---
title: Positional Encoding
status: leaf
updated: 2026-12-05
order: 5
tags: [deep-learning, nlp]
---
> **Why it matters.** [[Attention]] treats its input as a *set*: shuffle the tokens and the outputs are shuffled the same way, nothing else changes. So without extra help, "dog bites man" and "man bites dog" look identical to a Transformer. A positional encoding adds a position-dependent vector to each token embedding so that order becomes visible.

**Builds on:** [[Vectors]] · [[Dot Product]] · [[Embeddings]] · [[Attention]]<br>**Leads to:** [[Transformer]] · [[Language Models]]
{: .nb-path}

## Intuition
We want to stamp each position with a unique "barcode" vector that the network can read. Simply writing the index (1, 2, 3, ..., 4000) into one coordinate is a bad idea: the numbers grow without bound and dwarf the embedding.

The sinusoidal encoding uses many **clock hands turning at different speeds** instead. The fastest hand goes round every ~6 positions, the next a bit slower, and the slowest takes tens of thousands of positions per turn. Reading all hands together pins down the position uniquely, every reading stays between −1 and 1, and nearby positions get similar readings. It is the smooth version of a binary counter, in which the lowest bit flips every step and higher bits flip ever more slowly.

## The idea
For position $$pos = 0, 1, 2, \dots$$ and model width $$d$$ (even), coordinates come in sine–cosine pairs $$i = 0, 1, \dots, d/2 - 1$$:

$$
PE(pos, 2i) = \sin(\omega_i \, pos), \qquad PE(pos, 2i+1) = \cos(\omega_i \, pos), \qquad \omega_i = \frac{1}{10000^{2i/d}} .
$$

- $$\omega_0 = 1$$ is the fastest frequency (wavelength $$2\pi \approx 6.3$$ positions); the slowest has wavelength $$2\pi \cdot 10000^{(d-2)/d}$$, approaching $$2\pi \cdot 10000 \approx 63{,}000$$ positions for large $$d$$. The wavelengths form a geometric sequence in between.
- The encoding is **added** to the token embedding: the input to the first layer at position $$pos$$ is $$x_{pos} = E[\text{token}] + PE(pos)$$. In high dimensions the two signals can share the same vector without getting in each other's way much.
- Layout: some code interleaves sin and cos (as here), other code puts all sines first and all cosines second. The two are equivalent up to a permutation of coordinates, but weights trained with one do not work with the other.

**Relative positions are linear.** For each pair of coordinates, moving $$k$$ steps ahead is a fixed rotation, independent of $$pos$$:

$$
\begin{pmatrix} \sin(\omega (pos+k)) \\ \cos(\omega (pos+k)) \end{pmatrix} = \begin{pmatrix} \cos \omega k & \sin \omega k \\ -\sin \omega k & \cos \omega k \end{pmatrix} \begin{pmatrix} \sin(\omega \, pos) \\ \cos(\omega \, pos) \end{pmatrix} .
$$

As a consequence, the dot product between two encodings depends only on their distance: $$PE(p)^\top PE(p+k) = \sum_i \cos(\omega_i k)$$. Since attention scores are dot products, this makes "look 3 tokens back" easy to express.

**Other choices.** GPT-2 and BERT instead *learn* one vector per position (a second [[Embedding]] table), which works well but cannot go beyond the trained length. Most modern LLMs use **rotary embeddings (RoPE)**, which apply exactly the rotation above to the queries and keys inside each attention layer instead of adding anything to the input, so that $$q_i^\top k_j$$ depends on $$i - j$$ directly.

<figure class="nb-fig">
<div class="nb-widget" data-widget="positional" data-config='{"d":32,"n":50}'></div>
<figcaption>Try it: each row is the encoding of one position (d coordinates, blue positive, orange negative). Low dimensions on the left oscillate fast, high dimensions on the right barely change. Hover a row: the curve on the right is its dot product with every other position, peaking at d/2 at itself and keeping the same shape wherever you hover, because it depends only on the distance.</figcaption>
</figure>

## Worked example
Take $$d = 4$$, so there are two frequencies: $$\omega_0 = 1$$ and $$\omega_1 = 1/10000^{2/4} = 1/100$$. The encoding is $$PE(pos) = \big(\sin pos,\ \cos pos,\ \sin(pos/100),\ \cos(pos/100)\big)$$.

| position | $$\sin pos$$ | $$\cos pos$$ | $$\sin(pos/100)$$ | $$\cos(pos/100)$$ |
|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 1.0000 |
| 2 | 0.9093 | −0.4161 | 0.0200 | 0.9998 |

**Unique and bounded.** Each row is different, every entry is in $$[-1, 1]$$, and every vector has norm $$\sqrt{2}$$ (one $$\sin^2 + \cos^2 = 1$$ per pair).

**Distance only.** Neighbouring positions have the same dot product wherever they are:

- $$PE(0)^\top PE(1) = 0 + 0.5403 + 0 + 1.0000 = 1.5403$$
- $$PE(1)^\top PE(2) = 0.8415 \cdot 0.9093 + 0.5403 \cdot (-0.4161) + 0.0100 \cdot 0.0200 + 1.0000 \cdot 0.9998 = 0.7652 - 0.2248 + 0.0002 + 0.9998 = 1.5403$$

Both equal $$\cos(1) + \cos(0.01) = 0.5403 + 0.99995 = 1.5403$$, as the formula above predicts.

**Rotation.** Rotating the first pair of position 1 by $$\omega_0 \cdot 1 = 1$$ radian: $$\cos 1 \cdot 0.8415 + \sin 1 \cdot 0.5403 = 0.4546 + 0.4546 = 0.9093$$ and $$-\sin 1 \cdot 0.8415 + \cos 1 \cdot 0.5403 = -0.7081 + 0.2919 = -0.4161$$: exactly the first pair of position 2.

## Where it shows up
- [[Language Models]] need order to predict the next token; how well the position scheme extrapolates decides whether a model can be run on contexts longer than it was trained on.
- Diffusion models encode the noise *timestep* with the same sinusoidal formula before feeding it to the network ([[Diffusion Models]]).

## Learn more
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): the section "Representing the order of the sequence using positional encoding", with a heatmap of the full encoding.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): the `PositionalEncoding` module and its plot.
- [Dive into Deep Learning](https://d2l.ai/): the self-attention and positional encoding section in the Attention Mechanisms and Transformers chapter, including the relative-position derivation.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): you implement RoPE yourself in the first assignment's Transformer.
