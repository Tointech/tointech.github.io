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

**Relative positions are linear.** For each pair of coordinates, moving $$k$$ steps ahead is a fixed rotation, independent of $$pos$$:

$$
\begin{pmatrix} \sin(\omega (pos+k)) \\ \cos(\omega (pos+k)) \end{pmatrix} = \begin{pmatrix} \cos \omega k & \sin \omega k \\ -\sin \omega k & \cos \omega k \end{pmatrix} \begin{pmatrix} \sin(\omega \, pos) \\ \cos(\omega \, pos) \end{pmatrix} .
$$

As a consequence, the dot product between two encodings depends only on their distance: $$PE(p)^\top PE(p+k) = \sum_i \cos(\omega_i k)$$. Since attention scores are dot products, this makes "look 3 tokens back" easy to express.

**Other choices.** GPT-2 and BERT instead *learn* one vector per position (a second [[Embedding]] table), which works well but cannot go beyond the trained length. Most modern LLMs use **rotary embeddings (RoPE)**, which apply exactly the rotation above to the queries and keys inside each attention layer instead of adding anything to the input, so that $$q_i^\top k_j$$ depends on $$i - j$$ directly.

<figure class="nb-fig">
<svg viewBox="0 0 600 290" width="600" role="img" aria-label="Sinusoidal positional encoding: four embedding dimensions plotted against position, each a sine wave of lower frequency">
<line class="grid" x1="110" y1="49.0" x2="580" y2="49.0"/>
<path class="c1 thick" d="M110.0,49.0 L113.9,41.8 L117.8,35.4 L121.8,30.5 L125.7,27.6 L129.6,27.1 L133.5,29.0 L137.4,33.1 L141.3,38.9 L145.2,45.9 L149.2,53.2 L153.1,60.0 L157.0,65.7 L160.9,69.5 L164.8,71.0 L168.8,70.1 L172.7,66.9 L176.6,61.7 L180.5,55.2 L184.4,47.9 L188.3,40.8 L192.2,34.5 L196.2,29.9 L200.1,27.3 L204.0,27.2 L207.9,29.4 L211.8,33.8 L215.8,39.9 L219.7,47.0 L223.6,54.3 L227.5,61.0 L231.4,66.4 L235.3,69.9 L239.2,71.0 L243.2,69.8 L247.1,66.3 L251.0,60.8 L254.9,54.1 L258.8,46.8 L262.8,39.7 L266.7,33.7 L270.6,29.4 L274.5,27.2 L278.4,27.4 L282.3,30.0 L286.2,34.7 L290.2,40.9 L294.1,48.1 L298.0,55.3 L301.9,61.9 L305.8,67.0 L309.8,70.2 L313.7,71.0 L317.6,69.4 L321.5,65.6 L325.4,59.9 L329.3,53.0 L333.2,45.7 L337.2,38.7 L341.1,32.9 L345.0,28.9 L348.9,27.0 L352.8,27.6 L356.8,30.6 L360.7,35.5 L364.6,42.0 L368.5,49.2 L372.4,56.4 L376.3,62.8 L380.2,67.7 L384.2,70.5 L388.1,70.9 L392.0,69.0 L395.9,64.8 L399.8,58.9 L403.8,51.9 L407.7,44.6 L411.6,37.8 L415.5,32.2 L419.4,28.5 L423.3,27.0 L427.2,27.9 L431.2,31.2 L435.1,36.4 L439.0,43.0 L442.9,50.3 L446.8,57.4 L450.8,63.6 L454.7,68.2 L458.6,70.7 L462.5,70.8 L466.4,68.5 L470.3,64.0 L474.2,57.9 L478.2,50.8 L482.1,43.5 L486.0,36.8 L489.9,31.5 L493.8,28.1 L497.8,27.0 L501.7,28.3 L505.6,31.9 L509.5,37.3 L513.4,44.1 L517.3,51.4 L521.2,58.4 L525.2,64.4 L529.1,68.7 L533.0,70.9 L536.9,70.6 L540.8,67.9 L544.8,63.2 L548.7,56.9 L552.6,49.7 L556.5,42.5 L560.4,35.9 L564.3,30.9 L568.2,27.8 L572.2,27.0 L576.1,28.7 L580.0,32.6"/>
<circle class="f1" cx="192.2" cy="34.5" r="3.5"/>
<text class="ts" x="198.2" y="29.5">0.66</text>
<text class="t" x="8" y="47.0">dim 0</text><text class="ts" x="8" y="62.0">period 6</text>
<line class="grid" x1="110" y1="107.0" x2="580" y2="107.0"/>
<path class="c2 thick" d="M110.0,107.0 L121.8,100.1 L133.5,94.0 L145.2,89.1 L157.0,86.0 L168.8,85.0 L180.5,86.1 L192.2,89.4 L204.0,94.3 L215.8,100.6 L227.5,107.5 L239.2,114.3 L251.0,120.4 L262.8,125.2 L274.5,128.1 L286.2,129.0 L298.0,127.7 L309.8,124.4 L321.5,119.3 L333.2,113.0 L345.0,106.1 L356.8,99.3 L368.5,93.2 L380.2,88.6 L392.0,85.7 L403.8,85.0 L415.5,86.4 L427.2,89.9 L439.0,95.1 L450.8,101.5 L462.5,108.4 L474.2,115.1 L486.0,121.1 L497.8,125.7 L509.5,128.4 L521.2,129.0 L533.0,127.4 L544.8,123.8 L556.5,118.5 L568.2,112.1 L580.0,105.2"/>
<circle class="f2" cx="192.2" cy="89.4" r="3.5"/>
<text class="ts" x="198.2" y="84.4">0.80</text>
<text class="t" x="8" y="105.0">dim 2</text><text class="ts" x="8" y="120.0">period 20</text>
<line class="grid" x1="110" y1="165.0" x2="580" y2="165.0"/>
<path class="c3 thick" d="M110.0,165.0 L133.5,160.6 L157.0,156.4 L180.5,152.6 L204.0,149.2 L227.5,146.5 L251.0,144.5 L274.5,143.3 L298.0,143.0 L321.5,143.5 L345.0,145.0 L368.5,147.2 L392.0,150.1 L415.5,153.6 L439.0,157.6 L462.5,161.9 L486.0,166.3 L509.5,170.6 L533.0,174.8 L556.5,178.5 L580.0,181.7"/>
<circle class="f3" cx="192.2" cy="150.8" r="3.5"/>
<text class="ts" x="198.2" y="145.8">0.64</text>
<text class="t" x="8" y="163.0">dim 4</text><text class="ts" x="8" y="178.0">period 63</text>
<line class="grid" x1="110" y1="223.0" x2="580" y2="223.0"/>
<path class="c1 thick" d="M110.0,223.0 L157.0,220.2 L204.0,217.5 L251.0,214.8 L298.0,212.3 L345.0,210.0 L392.0,207.8 L439.0,205.9 L486.0,204.3 L533.0,203.0 L580.0,202.0"/>
<circle class="f1" cx="192.2" cy="218.2" r="3.5"/>
<text class="ts" x="198.2" y="213.2">0.22</text>
<text class="t" x="8" y="221.0">dim 6</text><text class="ts" x="8" y="236.0">period 199</text>
<line class="cm dash" x1="192.2" y1="20" x2="192.2" y2="256"/>
<line class="ax" x1="110" y1="256" x2="580" y2="256"/>
<line class="ax" x1="110.0" y1="256" x2="110.0" y2="260"/><text class="ts tc" x="110.0" y="273">0</text>
<line class="ax" x1="227.5" y1="256" x2="227.5" y2="260"/><text class="ts tc" x="227.5" y="273">10</text>
<line class="ax" x1="345.0" y1="256" x2="345.0" y2="260"/><text class="ts tc" x="345.0" y="273">20</text>
<line class="ax" x1="462.5" y1="256" x2="462.5" y2="260"/><text class="ts tc" x="462.5" y="273">30</text>
<line class="ax" x1="580.0" y1="256" x2="580.0" y2="260"/><text class="ts tc" x="580.0" y="273">40</text>
<text class="ts" x="540" y="286">position</text>
</svg>
<figcaption>Figure 1. Four of the 16 coordinates of a sinusoidal encoding (d = 16), plotted against position: the sine of each pair i = 0…3. Low dimensions oscillate fast, high dimensions slowly. The dashed line reads off the encoding of position 7 (sin entries 0.66, 0.80, 0.64, 0.22; the matching cos entries are 0.75, −0.60, 0.76, 0.98).</figcaption>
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
- The [[Transformer]] adds positional encodings to the token [[Embeddings]] once, before the first block (or applies RoPE inside every attention layer).
- [[Language Models]] need order to predict the next token; how well the position scheme extrapolates decides whether a model can be run on contexts longer than it was trained on.
- Diffusion models encode the noise *timestep* with the same sinusoidal formula before feeding it to the network ([[Diffusion Models]]).

## Pitfalls
- **Assuming attention knows order.** Without any positional signal, a Transformer is a bag-of-tokens model.
- **Mixing up the pair layout.** Some code interleaves sin and cos (as above), other code puts all sines first and all cosines second; the two are equivalent up to a permutation of coordinates, but weights trained with one do not work with the other.

## Learn more
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): the section "Representing the order of the sequence using positional encoding", with a heatmap of the full encoding.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): the `PositionalEncoding` module and its plot.
- [Dive into Deep Learning](https://d2l.ai/): the self-attention and positional encoding section in the Attention Mechanisms and Transformers chapter, including the relative-position derivation.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): you implement RoPE yourself in the first assignment's Transformer.
