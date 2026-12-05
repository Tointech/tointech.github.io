---
title: Vision Transformer
status: leaf
updated: 2026-12-05
order: 1
tags: [vision, transformers]
aliases: [ViT]
---
> **Why it matters.** For a decade, vision meant [[Convolutional Neural Networks|CNNs]]. The Vision Transformer showed that you can cut an image into patches, treat each patch as a word, and feed the sequence to an almost unmodified [[Transformer]]. With enough data it matches or beats CNNs, and because images now look like token sequences, the same machinery powers [[CLIP]], [[Vision-Language Models]] and the pathology foundation models used in [[Multiple Instance Learning]].

**Builds on:** [[Transformer]] · [[Attention]] · [[Embeddings]] · [[Positional Encoding]] · [[Convolutional Neural Networks]] · [[Matrices]]<br>**Leads to:** [[Contrastive Learning]] · [[CLIP]] · [[Vision-Language Models]] · [[Multiple Instance Learning]] · [[FLOPs and Memory of a Transformer]]
{: .nb-path}

## Intuition
A Transformer eats a sequence of vectors. A sentence is easy: one vector per token. An image is a grid of pixels, and one token per pixel would be far too many: a 224×224 image has 50,176 pixels, and attention cost grows with the square of the sequence length.

The ViT trick is to **tile** the image like a mosaic. Cut it into 16×16 squares, flatten each square into one long vector, and map that vector linearly to the model width. A 224×224 image becomes a "sentence" of (224/16)² = 196 "visual words". Add a learned position vector to each so the model knows where the patch came from, prepend one extra learnable token ([CLS]) whose final state summarises the image, and run a standard Transformer encoder. That is the whole model.

## The idea
**Patchify.** An image $$x \in \mathbb{R}^{H \times W \times C}$$ is split into $$N$$ non-overlapping patches of size $$P \times P$$, each flattened to $$x_p^i \in \mathbb{R}^{P^2 C}$$:

$$
N = \frac{H W}{P^2}, \qquad \text{e.g. } \frac{224 \cdot 224}{16^2} = 14^2 = 196 \text{ patches, each of length } 16 \cdot 16 \cdot 3 = 768 .
$$

**Embed.** One shared matrix $$E \in \mathbb{R}^{(P^2 C) \times D}$$ maps every patch to a $$D$$-dimensional token. A learnable vector $$x_{\text{cls}}$$ is prepended and learnable position embeddings $$E_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$$ are added:

$$
z_0 = \big[\, x_{\text{cls}};\ x_p^1 E;\ x_p^2 E;\ \dots;\ x_p^N E \,\big] + E_{\text{pos}} .
$$

The patch projection is exactly a convolution with kernel size $$P$$ and stride $$P$$, which is how it is implemented in practice.

**Encode.** $$L$$ pre-norm Transformer blocks (multi-head self-attention, then an MLP, each with a residual connection and layer norm):

$$
z'_\ell = \mathrm{MSA}(\mathrm{LN}(z_{\ell-1})) + z_{\ell-1}, \qquad z_\ell = \mathrm{MLP}(\mathrm{LN}(z'_\ell)) + z'_\ell, \qquad \ell = 1, \dots, L .
$$

**Classify.** The final state of the [CLS] token, $$y = \mathrm{LN}(z_L^0)$$, goes through a small head (a linear layer at fine-tuning time) to give class logits for a [[Softmax]]. Averaging all patch tokens instead of using [CLS] works about as well.

**Sizes.** ViT-B/16 means "Base model, 16×16 patches": $$L = 12$$, $$D = 768$$, 12 heads, about 86M parameters. ViT-L/16 has $$L = 24$$, $$D = 1024$$, about 307M. The "/14" variants (ViT-L/14 in [[CLIP]]) use 14×14 patches, so 224 pixels give 16² = 256 tokens.

**Cost versus inductive bias.** Self-attention over $$N$$ tokens costs $$O(N^2 D)$$ per layer, and $$N$$ scales as $$1/P^2$$, so **halving the patch size multiplies the attention cost by 16**. A CNN, in contrast, builds in two strong assumptions (*inductive biases*): **locality** (a filter sees only a small neighbourhood) and **translation equivariance** (the same filter everywhere). ViT has almost none: every patch can attend to every other one from layer 1, and the 2D layout is only hinted at by the learned position embeddings. That flexibility is why ViTs need more data. In the original paper, trained on ImageNet alone (1.3M images) they trailed comparable ResNets; pre-trained on hundreds of millions of images they overtook them. Later work closed much of the small-data gap with strong augmentation and regularisation, or with self-supervised pre-training ([[Contrastive Learning]]).

<figure class="nb-fig">
<svg viewBox="0 0 620 230" width="620" role="img" aria-label="ViT pipeline: image cut into 9 patches, each projected to a token, CLS token prepended, position embeddings added, Transformer encoder, head on the CLS output">
<rect class="fm" x="20" y="50" width="90" height="90"/>
<path class="cm" d="M20,50 H110 V140 H20 Z M50,50 V140 M80,50 V140 M20,80 H110 M20,110 H110"/>
<text class="ts tc" x="35" y="69">1</text><text class="ts tc" x="65" y="69">2</text><text class="ts tc" x="95" y="69">3</text>
<text class="ts tc" x="35" y="99">4</text><text class="ts tc" x="65" y="99">5</text><text class="ts tc" x="95" y="99">6</text>
<text class="ts tc" x="35" y="129">7</text><text class="ts tc" x="65" y="129">8</text><text class="ts tc" x="95" y="129">9</text>
<text class="ts tc" x="65" y="160">image, P×P patches</text>
<line class="ax" x1="118" y1="95" x2="150" y2="95"/><path class="ax" d="M143,91 L150,95 L143,99"/>
<text class="ts" x="160" y="40">flatten + linear projection E (shared)</text>
<rect class="f2" x="160" y="78" width="24" height="34"/><text class="ts tc" x="172" y="70">cls</text>
<rect class="fm" x="188" y="78" width="248" height="34"/>
<path class="cm" d="M188,78 H436 V112 H188 Z M216,78 V112 M244,78 V112 M272,78 V112 M300,78 V112 M328,78 V112 M356,78 V112 M384,78 V112 M412,78 V112"/>
<text class="ts tc" x="200" y="99">1</text><text class="ts tc" x="228" y="99">2</text><text class="ts tc" x="256" y="99">3</text><text class="ts tc" x="284" y="99">4</text><text class="ts tc" x="312" y="99">5</text><text class="ts tc" x="340" y="99">6</text><text class="ts tc" x="368" y="99">7</text><text class="ts tc" x="396" y="99">8</text><text class="ts tc" x="424" y="99">9</text>
<text class="t tc" x="298" y="131">+</text>
<rect class="f3" x="160" y="138" width="276" height="12" fill-opacity="0.45"/>
<text class="ts tc" x="298" y="168">+ learned position embeddings (one per slot)</text>
<text class="ts tc" x="298" y="186">sequence of N + 1 tokens, each of width D</text>
<line class="ax" x1="442" y1="95" x2="470" y2="95"/><path class="ax" d="M463,91 L470,95 L463,99"/>
<rect class="fm" x="476" y="50" width="130" height="90"/>
<rect class="cm" x="476" y="50" width="130" height="90"/>
<text class="t tc" x="541" y="86">Transformer</text>
<text class="t tc" x="541" y="104">encoder × L</text>
<text class="ts tc" x="541" y="124">attention + MLP</text>
<line class="ax" x1="541" y1="140" x2="541" y2="168"/><path class="ax" d="M537,161 L541,168 L545,161"/>
<rect class="cm" x="476" y="172" width="130" height="40"/>
<text class="ts tc" x="541" y="189">head on [CLS] output</text>
<text class="ts tc" x="541" y="204">→ class logits</text>
</svg>
<figcaption>Figure 1. The whole ViT. Each patch becomes one token through the same linear map E; a learnable [CLS] token (orange) is prepended; position embeddings (green) are added; a standard Transformer encoder mixes all tokens; the [CLS] output is classified.</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="patches" data-config='{"image":224,"patch":16,"options":[8,14,16,32]}'></div>
<figcaption>Try it: drop the patch size from 16 to 8. The token count goes from 196 to 784 (4×) and the attention cost by 16×. Then raise the image size to see why high-resolution inputs are expensive.</figcaption>
</figure>

## Worked example
**A toy patchify.** A 4×4 grayscale image with pixel values 1 to 16 (row by row) and $$P = 2$$ gives $$N = 16/4 = 4$$ patches, read in raster order:

$$
\begin{pmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \\ 13 & 14 & 15 & 16 \end{pmatrix} \;\to\; x_p^1 = (1, 2, 5, 6),\ x_p^2 = (3, 4, 7, 8),\ x_p^3 = (9, 10, 13, 14),\ x_p^4 = (11, 12, 15, 16) .
$$

Take $$D = 2$$ and a projection whose first column averages the patch and whose second measures "right minus left":

$$
E = \begin{pmatrix} 0.25 & -0.5 \\ 0.25 & 0.5 \\ 0.25 & -0.5 \\ 0.25 & 0.5 \end{pmatrix}, \qquad x_p^1 E = (0.25 \cdot 14,\ 0.5 \cdot (2 - 1 + 6 - 5)) = (3.5,\ 1.0) .
$$

The four tokens are $$(3.5, 1)$$, $$(5.5, 1)$$, $$(11.5, 1)$$, $$(13.5, 1)$$: brightness differs, the horizontal gradient is the same everywhere. A real $$E$$ is learned and its columns end up looking like edge and colour filters, just like a CNN's first layer.

**Real sizes (ViT-B/16 at 224×224).**

1. Tokens: $$(224/16)^2 = 196$$ patches, plus [CLS] = 197.
2. Each patch has $$16 \cdot 16 \cdot 3 = 768$$ numbers; $$E$$ maps 768 → 768, so it has $$768 \cdot 768 + 768 = 590{,}592$$ parameters (with bias).
3. Position embeddings: $$197 \cdot 768 = 151{,}296$$ parameters.
4. Attention scores per head per layer: $$197^2 \approx 38{,}800$$ entries.
5. Patch size 8 instead: $$28^2 = 784$$ tokens, $$(784/196)^2 = 16$$ times the attention cost. Patch size 32: 49 tokens, 1/16 of the cost.
6. Fine-tuning at 384×384 with $$P = 16$$: $$24^2 = 576$$ tokens, about $$8.6\times$$ the attention cost of 224. The 14×14 grid of learned position embeddings no longer fits a 24×24 grid, so it is resized by 2D interpolation.

## Where it shows up
- [[CLIP]] uses a ViT (e.g. ViT-B/32, ViT-L/14) as its image tower; the [CLS] (or pooled) output is the image embedding.
- [[Vision-Language Models]] keep *all* patch outputs, project them, and feed them to a language model as "visual tokens"; the token count above is their context budget.
- [[Contrastive Learning]] and other self-supervised methods pre-train ViTs without labels; pathology foundation models are ViTs pre-trained this way on millions of tissue tiles.
- [[Multiple Instance Learning]] runs a ViT on each 224×224 tile of a whole-slide image and aggregates the tile embeddings, because the full slide would be millions of tokens.
- [[FLOPs and Memory of a Transformer]] and [[FlashAttention]] apply unchanged: a ViT is just a Transformer with a short, fixed-length sequence.

## Pitfalls
- **Patch size is a compute knob, not a detail.** ViT-B/16 and ViT-B/8 have nearly the same parameters but 16× different attention cost.
- **Changing resolution without interpolating position embeddings** silently breaks a pre-trained model (or crashes it on a shape mismatch).
- **Training from scratch on a small dataset.** Without CNN priors a ViT overfits; start from a pre-trained checkpoint, or use a CNN.
- **Preprocessing mismatch.** Each checkpoint expects its own resize, crop and normalisation; feeding raw [0, 255] pixels or the wrong mean/std degrades features quietly.

## Learn more
- [Dosovitskiy et al., An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929): Figure 1 and Section 3.1 for the model and equations; the experiments on pre-training data size for the inductive-bias story.
- [Dive into Deep Learning](https://d2l.ai/): the "Transformers for Vision" section implements patch embedding and a ViT from scratch.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): ch. 12 (Transformers), the part on Transformers for images.
- [CS231n](https://cs231n.github.io/): the course lectures on attention and Transformers for vision; the CNN notes are the baseline to compare against.
