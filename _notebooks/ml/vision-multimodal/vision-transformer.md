---
title: Vision Transformer
updated: 2027-01-01
order: 1
tags: [vision, transformers]
aliases: [ViT]
---
> **Why it matters.** For a decade, vision meant [[Convolutional Neural Networks|CNNs]]. The Vision Transformer showed that you can cut an image into patches, treat each patch as a word, and feed the sequence to an almost unmodified [[Transformer]]. With enough data it matches or beats CNNs, and because images now look like token sequences, the same machinery powers [[CLIP]], [[Vision-Language Models]] and the patch encoders used in [[Multiple Instance Learning]].

**Builds on:** [[Transformer]] · [[Attention]] · [[Embeddings]] · [[Positional Encoding]] · [[Convolutional Neural Networks]] · [[Matrices]]<br>**Leads to:** [[Contrastive Learning]] · [[CLIP]] · [[Vision-Language Models]] · [[Multiple Instance Learning]] · [[FLOPs and Memory of a Transformer]] · [[Transfer Learning]] · [[Object Detection]] · [[Image Segmentation]]
{: .nb-path}

## An image as a sentence of patches
A Transformer eats a sequence of vectors. A sentence is easy: one vector per token. An image is a grid of pixels, and one token per pixel would be far too many: a 224×224 image has 50,176 pixels, and attention cost grows with the square of the sequence length.

The ViT trick is to **tile** the image like a mosaic. Cut it into 16×16 squares, flatten each square into one long vector, and map that vector linearly to the model width. A 224×224 image becomes a "sentence" of (224/16)² = 196 "visual words". Add a learned position vector to each so the model knows where the patch came from, prepend one extra learnable token ([CLS]) whose final state summarizes the image, and run a standard Transformer encoder. These are all the parts of the model.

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

## Patchify and embed
An image $$x \in \mathbb{R}^{H \times W \times C}$$ is split into $$N$$ non-overlapping patches of size $$P \times P$$, each flattened to $$x_p^i \in \mathbb{R}^{P^2 C}$$:

$$
N = \frac{H W}{P^2}, \qquad \text{e.g. } \frac{224 \cdot 224}{16^2} = 14^2 = 196 \text{ patches, each of length } 16 \cdot 16 \cdot 3 = 768 .
$$

One shared matrix $$E \in \mathbb{R}^{(P^2 C) \times D}$$ maps every patch to a $$D$$-dimensional token. A learnable vector $$x_{\text{cls}}$$ is prepended and learnable position embeddings $$E_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$$ are added:

$$
z_0 = \big[\, x_{\text{cls}};\ x_p^1 E;\ x_p^2 E;\ \dots;\ x_p^N E \,\big] + E_{\text{pos}} .
$$

**Patchifying a 4×4 image by hand.** A 4×4 grayscale image with pixel values 1 to 16 (row by row) and $$P = 2$$ gives $$N = 16/4 = 4$$ patches, read in raster order:

$$
\begin{pmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \\ 13 & 14 & 15 & 16 \end{pmatrix} \;\to\; x_p^1 = (1, 2, 5, 6),\ x_p^2 = (3, 4, 7, 8),\ x_p^3 = (9, 10, 13, 14),\ x_p^4 = (11, 12, 15, 16) .
$$

Take $$D = 2$$ and a projection whose first column averages the patch and whose second measures "right minus left":

$$
E = \begin{pmatrix} 0.25 & -0.5 \\ 0.25 & 0.5 \\ 0.25 & -0.5 \\ 0.25 & 0.5 \end{pmatrix}, \qquad x_p^1 E = (0.25 \cdot 14,\ 0.5 \cdot (2 - 1 + 6 - 5)) = (3.5,\ 1.0) .
$$

The four tokens are $$(3.5, 1)$$, $$(5.5, 1)$$, $$(11.5, 1)$$, $$(13.5, 1)$$: brightness differs, the horizontal gradient is the same everywhere. A real $$E$$ is learned and its columns end up looking like edge and colour filters, just like a CNN's first layer.

## The patch embedding is a strided convolution
Flatten-then-multiply is exactly what a convolution with kernel size $$P$$ and **stride** $$P$$ computes, and that is how it is implemented in practice. Take a convolution with $$C$$ input channels and $$D$$ output channels (filters), each filter of size $$P \times P \times C$$:

- At one position, each filter takes a dot product with the $$P \times P \times C$$ window under it: $$P^2 C$$ multiply-adds, one output number. With $$D$$ filters that is $$D$$ numbers, the same as $$x_p^i E$$ when column $$j$$ of $$E$$ is filter $$j$$ unrolled into a vector.
- With stride $$P$$ the filter jumps a whole patch each time, so the windows tile the image without overlap: exactly the $$N$$ patches.
- The output is an $$(H/P) \times (W/P) \times D$$ grid; reading it row by row gives the $$N$$ tokens.

So the parameter count is the same either way, $$P^2 C D$$ plus $$D$$ biases. A ViT is therefore a "CNN" with a single convolution layer whose stride equals its kernel; everything after it is attention. Note what this layer does *not* do: it never looks across a patch border, so any interaction between neighbouring patches has to be learned by attention.

## A standard Transformer encoder
$$L$$ pre-norm Transformer blocks (multi-head self-attention, then an MLP, each with a residual connection and layer norm):

$$
z'_\ell = \mathrm{MSA}(\mathrm{LN}(z_{\ell-1})) + z_{\ell-1}, \qquad z_\ell = \mathrm{MLP}(\mathrm{LN}(z'_\ell)) + z'_\ell, \qquad \ell = 1, \dots, L .
$$

## CLS token or mean pooling
The encoder outputs $$N + 1$$ vectors, but a classifier needs one. Two ways to get it:

- **[CLS] token** (borrowed from BERT). The extra token carries no image content of its own. In every layer it attends to all patches, so it can act as a learned "summary slot". Its final state, $$y = \mathrm{LN}(z_L^0)$$, goes through a small head (a linear layer at fine-tuning time) to give class logits for a [[Softmax]].
- **Mean pooling** (global average pooling, as at the end of a ResNet). Drop [CLS] and average the $$N$$ patch outputs: $$y = \mathrm{LN}\big(\tfrac{1}{N} \sum_{i=1}^{N} z_L^i\big)$$. Every patch contributes equally, and no extra token is needed.

The ViT paper found the two about equally good once the learning rate is tuned for each. A third option, attention pooling, learns one query vector that attends over the patch outputs, a weighted mean with learned weights. For tasks that need *where* as well as *what* (segmentation, detection, [[Vision-Language Models]]), no pooling is done: all patch outputs are kept.

## Model sizes and token counts
ViT-B/16 means "Base model, 16×16 patches": $$L = 12$$, $$D = 768$$, 12 heads, about 86M parameters. ViT-L/16 has $$L = 24$$, $$D = 1024$$, about 307M. The "/14" variants (ViT-L/14 in [[CLIP]]) use 14×14 patches, so 224 pixels give 16² = 256 tokens.

Concretely, for ViT-B/16 at 224×224:

1. Tokens: $$(224/16)^2 = 196$$ patches, plus [CLS] = 197.
2. Each patch has $$16 \cdot 16 \cdot 3 = 768$$ numbers; $$E$$ maps 768 → 768, so it has $$768 \cdot 768 + 768 = 590{,}592$$ parameters (with bias).
3. Position embeddings: $$197 \cdot 768 = 151{,}296$$ parameters.
4. Attention scores per head per layer: $$197^2 \approx 38{,}800$$ entries.
5. Patch size 8 instead: $$28^2 = 784$$ tokens, $$(784/196)^2 = 16$$ times the attention cost. Patch size 32: 49 tokens, 1/16 of the cost.

## How patch size sets the cost
Patches half as wide give a finer view of the image. What do they cost? Take ViT-B on a 224-pixel image and go from 16-pixel to 8-pixel patches:

- **Tokens.** The grid grows from 14×14 to 28×28, so there are 4 times as many patches: 784 instead of 196.
- **Attention** compares every token with every other one. With 4 times as many tokens there are $$4^2 = 16$$ times as many pairs, so **halving the patch size multiplies the attention cost by 16**.
- **Projections and MLPs** treat each token on its own, so their cost grows only 4 times.
- **Parameters** barely change, because the same weights are applied to every token.

In symbols, with $$N$$ tokens of width $$D$$, attention costs $$O(N^2 D)$$ per layer and the rest costs $$O(N D^2)$$. The number of tokens $$N$$ grows as $$1/P^2$$ when the patch size $$P$$ shrinks.

**The whole model costs about 4.5 times as much**, not 16, because attention is the smaller part at these sizes. In multiply-adds (one multiplication and one addition), a layer spends $$2 N^2 D$$ on the two attention products and $$12 N D^2$$ on the projections and the MLP. For the 12 layers, in billions of multiply-adds:

| model | attention products | projections and MLP | total |
|---|---|---|---|
| ViT-B/16 | 0.7 | 16.7 | 17.4 |
| ViT-B/8 | 11.4 | 66.7 | 78.0 |

Attention takes 4% of the total at patch size 16 and 15% at patch size 8. It overtakes the rest only at $$N = 6D$$, or 4,608 tokens for $$D = 768$$. [[FLOPs and Memory of a Transformer]] does this count step by step.

So patch size, not parameter count, is the main compute knob of a ViT.

<figure class="nb-fig">
<div class="nb-widget" data-widget="patches" data-config='{"image":224,"patch":16,"options":[8,14,16,32]}'></div>
<figcaption>Try it: drop the patch size from 16 to 8. The token count goes from 196 to 784 (4×) and the attention cost by 16×. Then raise the image size to see why high-resolution inputs are expensive.</figcaption>
</figure>

## Changing resolution after pre-training
Models are often pre-trained at 224×224 and fine-tuned at a higher resolution with the same patch size. At 384×384 with $$P = 16$$: $$24^2 = 576$$ tokens, about $$8.6\times$$ the attention cost of 224. The 14×14 grid of learned position embeddings no longer fits a 24×24 grid, so it is resized by 2D interpolation.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-transformer-position-embedding-similarity.png" alt="A 7 by 7 grid of small heat maps titled Position embedding similarity, indexed by input patch row (1 to 7) and column (1 to 7). Each small map shows the cosine similarity, from −1 (dark blue) to 1 (yellow), between one patch's position embedding and those of all patches; it is brightest at the patch's own location and along its row and column." width="380" loading="lazy">
<figcaption>Figure 2. What the learned position embeddings of a ViT-L/32 contain: tile (r, c) shows the cosine similarity between the embedding of the patch at row r, column c and the embeddings of all 49 patches. Nearby patches, and patches in the same row or column, get similar embeddings, so the table has learned the 2-D grid from data; this smooth structure is what makes resizing it by interpolation work.
<span class="nb-credit">Source: Dosovitskiy et al. (2020), <a href="https://arxiv.org/abs/2010.11929">An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale</a>, Fig. 7 (centre).</span></figcaption>
</figure>

Skipping this step silently breaks a pre-trained model (or crashes it on a shape mismatch).

The same care applies to preprocessing: each checkpoint expects its own resize, crop and normalization; feeding raw [0, 255] pixels or the wrong mean/std degrades features quietly.

Many newer ViTs need no resizing of position embeddings, because they drop the learned table and use rotary embeddings (RoPE, see [[Positional Encoding]]) in two dimensions. In every attention layer, half of the coordinate pairs of each query and key are rotated by an angle set by the patch's row, the other half by one set by its column. The angles are computed, not looked up, so any grid size works. DINOv3 (2025) is built this way.

## Why ViTs need more data
A CNN filter that learns to detect an edge in the top-left corner detects it everywhere, because the same weights slide over the whole image. One example teaches every location. A ViT gets no such help. It has to discover from examples that nearby pixels matter more than distant ones, and that a cat in the corner is still a cat.

Assumptions that an architecture builds in before it sees any data are called *inductive biases*. A CNN has two strong ones:

- **Locality**: a filter sees only a small neighbourhood.
- **Translation equivariance**: the same filter is used everywhere, so when an object moves, its features move with it.

A ViT has almost none. Every patch can attend to every other one from layer 1, and the 2D layout is only hinted at by the learned position embeddings. It can therefore represent more functions than a CNN, including many wrong ones, and it needs more data to pin down the right one. In the terms of the [[Bias-Variance Tradeoff]], it has lower bias but higher variance.

With enough data it does learn these properties by itself, as the paper shows. The learned position embeddings end up encoding rows and columns (nearby patches get similar embeddings). In early layers some heads attend only locally, like a convolution, while others already attend across the whole image.

In the original paper, trained on ImageNet alone (1.3M images) they trailed comparable ResNets; pre-trained on hundreds of millions of images they overtook them. Later work closed much of the small-data gap with strong augmentation and regularization, or with self-supervised pre-training ([[Contrastive Learning]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-transformer-data-scaling.svg" alt="Scatter plot of ImageNet top-1 accuracy (70 to 90 percent) against pre-training dataset: ImageNet, ImageNet-21k and JFT-300M. A grey band shows the range of BiT ResNets, from about 77 to 81 on ImageNet up to about 79 to 88 on JFT-300M. ViT models of five sizes are circles: on ImageNet most lie below the band, on ImageNet-21k the largest reach its top, and on JFT-300M ViT-H/14 lies above it at about 88." width="480" loading="lazy">
<figcaption>Figure 3. ImageNet accuracy after pre-training on datasets of increasing size (ImageNet, 1.3M images; ImageNet-21k, 14M; JFT-300M, 300M) and fine-tuning on ImageNet; the grey band spans the BiT ResNets. Pre-trained on ImageNet alone, the large ViTs fall below the ResNets; with ImageNet-21k they catch up; with JFT-300M the largest ViT comes out on top.
<span class="nb-credit">Source: Dosovitskiy et al. (2020), <a href="https://arxiv.org/abs/2010.11929">An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale</a>, Fig. 3.</span></figcaption>
</figure>

The practical rule: on a small dataset, do not train a ViT from scratch. Without CNN priors it overfits; start from a pre-trained checkpoint, or use a CNN.

## The ViT as a backbone for later chapters
- [[CLIP]] uses a ViT (e.g. ViT-B/32, ViT-L/14) as its image tower; the [CLS] (or pooled) output is the image embedding.
- [[Vision-Language Models]] keep *all* patch outputs, project them, and feed them to a language model as "visual tokens"; the token count above is their context budget.
- [[Contrastive Learning]] and other self-supervised methods pre-train ViTs without labels; domain foundation models (for satellite, medical and other imagery) are often ViTs pre-trained this way on millions of unlabelled images.
- [[Multiple Instance Learning]] can run a ViT on each 224×224 tile of a gigapixel image and aggregate the tile embeddings, because the full image would be millions of tokens.
- [[FLOPs and Memory of a Transformer]] and [[FlashAttention]] apply unchanged: a ViT is just a Transformer with a short, fixed-length sequence.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A ViT takes 32×32 RGB images with patch size $$P = 8$$ and width $$D = 256$$. How many tokens enter the encoder, and how many parameters does the patch projection $$E$$ have (with bias)?</summary>

$$N = (32/8)^2 = 16$$ patches, plus [CLS], gives 17 tokens. Each patch has $$8 \cdot 8 \cdot 3 = 192$$ numbers, so $$E$$ has $$192 \cdot 256 + 256 = 49{,}408$$ parameters.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a ViT trained from scratch on ImageNet alone trail a comparable ResNet, while it overtakes it after pre-training on hundreds of millions of images?</summary>

A CNN has locality and translation equivariance built in, so one example of an edge teaches every location. A ViT has almost no such inductive bias: it must learn from data that nearby patches matter more and that position does not change what an object is. Its larger hypothesis class has lower bias but higher variance, which only pays off with enough data (see [Why ViTs need more data](#why-vits-need-more-data)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Going from 16×16 to 8×8 patches doubles the resolution of the token grid. Does it double the attention cost?</summary>

No. The token count grows by $$2^2 = 4$$ (196 to 784 at 224 pixels), and attention cost grows with the square of the token count, so it rises $$4^2 = 16$$ times. The MLPs and projections, linear in $$N$$, grow only 4 times, and since they still dominate at these sizes, a whole ViT-B costs about 4.5 times as much.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You fine-tune a ViT-B/16 pre-trained at 224×224 on images of 448×448. What changes, and what must you do to the model?</summary>

The grid grows from 14×14 to 28×28, so there are 784 patch tokens instead of 196 and attention costs $$(784/196)^2 = 16$$ times as much. The learned position embeddings cover only a 14×14 grid, so resize them to 28×28 by 2D interpolation; skipping this breaks the model or fails on a shape mismatch (see [Changing resolution after pre-training](#changing-resolution-after-pre-training)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A team has 5,000 labelled images and plans to train a ViT-B/16 from scratch. What would you advise?</summary>

Not to. With so little data and no CNN priors, the ViT will overfit. Start from a pre-trained checkpoint (supervised or self-supervised) and fine-tune it, or use a CNN; see [[Transfer Learning]].

</details>

## Learn more
- [Dosovitskiy et al., An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929): Figure 1 and Section 3.1 for the model and equations; the experiments on pre-training data size for the inductive-bias story.
- [Dive into Deep Learning](https://d2l.ai/): the "Vision Transformer (ViT)" section of the Transformers chapter implements patch embedding and a ViT from scratch.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): ch. 12 (Transformers), the part on Transformers for images.
- [CS231n](https://cs231n.github.io/): the course lectures on attention and Transformers for vision; the CNN notes are the baseline to compare against.
