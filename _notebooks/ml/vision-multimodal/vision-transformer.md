---
title: Vision Transformer
updated: 2027-01-02
order: 1
tags: [vision, transformers]
aliases: [ViT]
---
> **Why it matters.** For most of the 2010s, image models were [[Convolutional Neural Networks|CNNs]], networks that slide small learned filters over the image. The Vision Transformer (ViT, 2020) showed that you can cut an image into small squares, called patches, treat each patch as a word, and feed the sequence to an almost unmodified [[Transformer]]. After pre-training on tens to hundreds of millions of images it matches or beats CNNs. Images and text can now go through the same kind of network, so models that combine the two, such as [[CLIP]] and [[Vision-Language Models]], use a ViT for the image side. So do many methods that cut very large images into pieces, as in [[Multiple Instance Learning]].

**Builds on:** [[Transformer]] · [[Attention]] · [[Embeddings]] · [[Positional Encoding]] · [[Convolutional Neural Networks]] · [[Matrices]]<br>**Leads to:** [[Contrastive Learning]] · [[CLIP]] · [[Vision-Language Models]] · [[Multiple Instance Learning]] · [[FLOPs and Memory of a Transformer]] · [[Transfer Learning]] · [[Object Detection]] · [[Image Segmentation]]
{: .nb-path}

## An image as a sentence of patches
A Transformer takes a sequence of vectors as input. Text is cut into tokens, which are words or pieces of words, and each token becomes one vector. An image is a grid of pixels. Making every pixel a token would give a very long sequence: an image of 224×224 pixels, a common input size, has 224 · 224 = 50,176 pixels. Attention compares every token with every token, so it would compute 50,176², about 2.5 billion, scores per head in every layer.

ViT makes the sequence short by using squares of pixels as tokens. It works in five steps:

1. Cut the image into squares of 16×16 pixels, the **patches**. A 224-pixel side holds 224/16 = 14 of them, so the image becomes a "sentence" of 14 · 14 = 196 patches.
2. Write the pixel values of each patch one after the other as one long vector (this is called **flattening**), and multiply it by a learned matrix. The result is a vector with as many entries as the Transformer expects per token, the model's **width**.
3. Put one extra token in front of the sequence. It is called [CLS], short for "classification", and starts as a vector of learned numbers that is the same for every image. Its output will stand for the whole image.
4. Add a learned position vector to each token. Attention by itself ignores the order of the tokens, so without this step the model would not know where a patch came from.
5. Run a standard Transformer encoder, in which every token can attend to every other one.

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
<figcaption>Figure 1. The whole ViT, drawn with only 9 patches. Each patch is multiplied by the same learned matrix E and becomes one token. A learned [CLS] token (orange) is put in front, and the learned position vectors (green), also called position embeddings, are added. A standard Transformer encoder with L layers mixes the information of all tokens. A last small layer, the head, turns the [CLS] output into one score per class.</figcaption>
</figure>

## Patchify and embed
An image $$x \in \mathbb{R}^{H \times W \times C}$$ is a grid of numbers with height $$H$$, width $$W$$ and $$C$$ **channels**. A colour image has $$C = 3$$ channels, the red, green and blue value of each pixel. The image is split into $$N$$ patches of $$P \times P$$ pixels that do not overlap. Patch number $$i$$, flattened, is written $$x_p^i \in \mathbb{R}^{P^2 C}$$ (the $$p$$ stands for "patch", and $$i$$ is a number in the list, not a power). It has $$P^2$$ pixels with $$C$$ values each. For a 224×224 colour image and $$P = 16$$:

$$
N = \frac{H W}{P^2}, \qquad \text{e.g. } \frac{224 \cdot 224}{16^2} = 14^2 = 196 \text{ patches, each of length } 16 \cdot 16 \cdot 3 = 768 .
$$

Let $$D$$ be the width of the model. One learned matrix $$E \in \mathbb{R}^{(P^2 C) \times D}$$, the same for all patches, turns each patch into a token with $$D$$ entries. Here patches are written as rows, so the token is the row $$x_p^i E$$. The learned [CLS] vector $$x_{\text{cls}}$$ goes in front, which makes $$N + 1$$ tokens, and the matrix $$E_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$$ adds one learned position embedding to each:

$$
z_0 = \big[\, x_{\text{cls}};\ x_p^1 E;\ x_p^2 E;\ \dots;\ x_p^N E \,\big] + E_{\text{pos}} .
$$

The semicolons mean "stacked below each other". So $$z_0$$ is a table with $$N + 1$$ rows, one per token, and $$D$$ columns. It is the input to layer 1 of the encoder.

**Patchifying a 4×4 image by hand.** Take a tiny grayscale image, so $$C = 1$$, with 4×4 pixels whose values are 1 to 16, row by row. With $$P = 2$$ each patch has 4 pixels, which gives $$N = 16/4 = 4$$ patches. They are numbered like words on a page, left to right and then down, and the pixels inside each patch are read in the same order:

$$
\begin{pmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \\ 13 & 14 & 15 & 16 \end{pmatrix} \;\to\; x_p^1 = (1, 2, 5, 6),\ x_p^2 = (3, 4, 7, 8),\ x_p^3 = (9, 10, 13, 14),\ x_p^4 = (11, 12, 15, 16) .
$$

Now turn each patch into a token with $$D = 2$$ entries. In a trained model $$E$$ is learned; here we choose it by hand so that the result can be read. The first column of $$E$$ computes the average of the four pixels. The second computes "right minus left": in each of the two pixel rows of the patch, the right pixel minus the left one, and then the average of the two differences. For the first patch, $$x_p^1 = (1, 2, 5, 6)$$:

$$
E = \begin{pmatrix} 0.25 & -0.5 \\ 0.25 & 0.5 \\ 0.25 & -0.5 \\ 0.25 & 0.5 \end{pmatrix}, \qquad x_p^1 E = (0.25 \cdot (1 + 2 + 5 + 6),\ 0.5 \cdot (2 - 1 + 6 - 5)) = (3.5,\ 1.0) .
$$

The same calculation for the other patches gives the averages $$22/4 = 5.5$$, $$46/4 = 11.5$$ and $$54/4 = 13.5$$. The second entry is always 1, because in this image every pixel is 1 larger than its left neighbour. The four tokens are therefore $$(3.5, 1)$$, $$(5.5, 1)$$, $$(11.5, 1)$$ and $$(13.5, 1)$$. The first entry tells how bright the patch is, the second how fast the brightness rises from left to right.

In a real ViT, the learned columns of $$E$$ end up similar to the filters in a CNN's first layer: many respond to edges or to particular colours.

## The patch embedding is a strided convolution
In code, the patch embedding is usually written as a convolution. A convolution slides small filters over the image. Its **kernel size** is the side length of a filter, and its **stride** is how many pixels the filter moves between two positions. With kernel size $$P$$ and stride $$P$$, a convolution computes exactly the tokens from the last section. To see why, take $$D$$ filters, each of size $$P \times P \times C$$:

- At one position, a filter multiplies the $$P^2 C$$ numbers under it by its own $$P^2 C$$ weights and adds up the results. That is a dot product, and it gives one number. $$D$$ filters give $$D$$ numbers. These are the entries of the token $$x_p^i E$$, if column $$j$$ of $$E$$ holds the weights of filter $$j$$.
- With stride $$P$$ the filter moves a whole patch each time, so its positions cover the image without overlap. They are exactly the $$N$$ patches.
- The output is a grid with $$H/P$$ rows and $$W/P$$ columns, with $$D$$ numbers in each cell. Reading the cells row by row gives the $$N$$ tokens.

Both versions have the same number of parameters: $$P^2 C D$$ weights, plus one bias (an added constant) for each of the $$D$$ outputs. So a ViT contains one convolution layer, and everything after it is a Transformer. This layer never looks across the border of a patch. Anything that involves two neighbouring patches, such as an edge that runs from one into the other, has to be found later by attention.

## A standard Transformer encoder
The tokens $$z_0$$ now pass through $$L$$ Transformer blocks. Block number $$\ell$$ takes the tokens $$z_{\ell-1}$$ from the block before it and has two steps. First, multi-head self-attention (MSA) lets the tokens exchange information. Then an MLP, a small network of two linear layers with an activation in between, processes each token on its own. Both steps first rescale their input with [[Layer Normalization|layer norm]] (LN), which is why the block is called **pre-norm**, and both add their result to what came in (a residual connection):

$$
z'_\ell = \mathrm{MSA}(\mathrm{LN}(z_{\ell-1})) + z_{\ell-1}, \qquad z_\ell = \mathrm{MLP}(\mathrm{LN}(z'_\ell)) + z'_\ell, \qquad \ell = 1, \dots, L .
$$

## CLS token or mean pooling
The encoder outputs $$N + 1$$ vectors, one per token, but a classifier needs one vector for the whole image. Write $$z_L^0$$ for the output of the last block at the [CLS] token and $$z_L^i$$ for its output at patch $$i$$. There are two common ways to get the image vector $$y$$:

- **[CLS] token.** The idea comes from the language model BERT. The [CLS] token starts without any information about the image. In every layer it attends to all patches and collects what it needs from them, so its output can serve as a summary: $$y = \mathrm{LN}(z_L^0)$$. A linear layer, the **head**, then turns $$y$$ into one score (logit) per class, and a [[Softmax]] turns the scores into probabilities.
- **Mean pooling.** Leave out [CLS] and average the $$N$$ patch outputs: $$y = \mathrm{LN}\big(\tfrac{1}{N} \sum_{i=1}^{N} z_L^i\big)$$. Every patch counts equally, and no extra token is needed. ResNets, a widely used family of CNNs, end with the same kind of average.

The ViT paper found that the two reach about the same accuracy, but each needs its own learning rate. A third option is **attention pooling**: a learned query vector attends to the patch outputs, so patches that match it count more in the average. Some tasks need to know *where* something is as well as *what* it is, for example [[Object Detection]], which draws a box around each object, or [[Image Segmentation]], which labels every pixel. They use all patch outputs without pooling, and so do most [[Vision-Language Models]].

## Model sizes and token counts
The name of a ViT gives its size and its patch size. ViT-B/16 is the "Base" model with 16×16 patches. It has $$L = 12$$ layers, width $$D = 768$$, 12 attention heads and about 86 million parameters. ViT-L/16, the "Large" model, has $$L = 24$$, $$D = 1024$$ and about 307 million parameters. ViT-L/14, used in [[CLIP]], has 14×14 patches, so a 224-pixel side holds 224/14 = 16 patches and the image gives 16² = 256 patch tokens.

Here are the counts for ViT-B/16 on a 224×224 colour image:

1. **Tokens:** $$(224/16)^2 = 196$$ patches, plus [CLS], make 197.
2. **Patch projection:** each patch has $$16 \cdot 16 \cdot 3 = 768$$ numbers, and $$E$$ turns them into a token of width $$D = 768$$. (That the two numbers are equal is a coincidence of these sizes.) So $$E$$ has $$768 \cdot 768 = 589{,}824$$ weights and 768 biases, together $$590{,}592$$ parameters.
3. **Position embeddings:** one vector of 768 numbers for each of the 197 tokens, $$197 \cdot 768 = 151{,}296$$ parameters.
4. **Attention scores:** each head compares every token with every token in each layer, which makes $$197^2 \approx 38{,}800$$ scores.
5. **Other patch sizes:** 8×8 patches give $$28^2 = 784$$ patch tokens, 4 times as many, and $$(784/196)^2 = 16$$ times as many attention scores. With 32×32 patches there are $$7^2 = 49$$ patch tokens and 1/16 as many scores.

## How patch size sets the cost
Patches half as wide give a finer view of the image. What do they cost? Take ViT-B on a 224-pixel image and go from 16-pixel to 8-pixel patches:

- **Tokens.** The grid grows from 14×14 to 28×28, so there are 4 times as many patches: 784 instead of 196.
- **Attention** compares every token with every other one. With 4 times as many tokens there are $$4^2 = 16$$ times as many pairs, so **halving the patch size multiplies the attention cost by 16**.
- **Projections and MLPs** treat each token on its own, so their cost grows only 4 times. The projections are the matrices in the attention layer that turn each token into its query, key and value, and the one that produces the layer's output.
- **Parameters** barely change, because the same weights are applied to every token. Only $$E$$ gets smaller and the table of position embeddings gets longer.

**The whole model costs about 4.5 times as much**, not 16, because attention is the smaller part at these sizes. To see this, count multiply-adds (one multiplication and one addition) for one layer with $$N$$ tokens of width $$D$$:

- **Attention: $$2 N^2 D$$.** There are two products. Scoring every query against every key takes $$N^2$$ dot products. Averaging the values with these scores takes as much again. Over all heads together, each of the two costs $$N^2 D$$.
- **Projections: $$4 N D^2$$.** The query, key, value and output matrices each have $$D^2$$ weights, used once per token.
- **MLP: $$8 N D^2$$.** In a ViT it widens each token from $$D$$ to $$4D$$ entries and back, with two matrices of $$4 D^2$$ weights each.

The last two together make $$12 N D^2$$. For ViT-B, $$D = 768$$ and there are 12 layers. With $$N = 197$$ tokens (196 patches and [CLS]), attention costs $$12 \cdot 2 \cdot 197^2 \cdot 768 \approx 0.7$$ billion multiply-adds, and the rest costs $$12 \cdot 12 \cdot 197 \cdot 768^2 \approx 16.7$$ billion. The second row of the table uses $$N = 785$$. All numbers are in billions:

| model | attention products | projections and MLP | total |
|---|---|---|---|
| ViT-B/16 | 0.7 | 16.7 | 17.4 |
| ViT-B/8 | 11.4 | 66.7 | 78.0 |

Attention takes 4% of the total at patch size 16 and 15% at patch size 8. The two parts are equal when $$2 N^2 D = 12 N D^2$$, that is, when $$N = 6D$$. For $$D = 768$$ this is 4,608 tokens, and attention costs more only beyond that. [[FLOPs and Memory of a Transformer]] does this count step by step.

ViT-B/16 and ViT-B/8 have almost the same number of parameters, yet one costs 4.5 times as much as the other. So when you judge how expensive a ViT is to run, look at the patch size and the image size as well as the parameter count.

<figure class="nb-fig">
<div class="nb-widget" data-widget="patches" data-config='{"image":224,"patch":16,"options":[8,14,16,32]}'></div>
<figcaption>Try it: drop the patch size from 16 to 8. The token count goes from 196 to 784 (4×) and the attention cost by 16×. Then raise the image size: doubling the side of the image has the same effect on the token count as halving the patch size.</figcaption>
</figure>

## Changing resolution after pre-training
A ViT is often pre-trained (trained first on a large general dataset) at 224×224 and then fine-tuned (trained further on the task at hand) on larger images, for example 384×384, which show more detail. The patch size stays the same, so the number of patches grows. With $$P = 16$$ there are $$(384/16)^2 = 24^2 = 576$$ patches instead of 196, and attention costs $$(576/196)^2 \approx 8.6$$ times as much.

There is one problem. The model has learned position embeddings for a 14×14 grid of patches, and now it needs them for a 24×24 grid. The usual solution is **interpolation**: lay the 14×14 grid over the larger one and compute each new embedding as a weighted average of the old embeddings around that place. It is the same operation that enlarges a photo.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-transformer-position-embedding-similarity.png" alt="A 7 by 7 grid of small heat maps titled Position embedding similarity, indexed by input patch row (1 to 7) and column (1 to 7). Each small map shows the cosine similarity, from −1 (dark blue) to 1 (yellow), between one patch's position embedding and those of all patches; it is brightest at the patch's own location and along its row and column." width="380" loading="lazy">
<figcaption>Figure 2. What the learned position embeddings of a ViT-L/32 contain. With 32-pixel patches the image has a 7×7 grid of 49 patches, and the figure has one small map for each. The map at row r, column c compares the position embedding of that patch with those of all 49 patches by cosine similarity (1, yellow, means the same direction). Nearby patches, and patches in the same row or column, have similar embeddings. Nobody told the model about rows and columns; it learned them from the images. Interpolation works because neighbouring embeddings are similar, so their average is a sensible embedding for a place between them.
<span class="nb-credit">Source: Dosovitskiy et al. (2020), <a href="https://arxiv.org/abs/2010.11929">An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale</a>, Fig. 7 (centre).</span></figcaption>
</figure>

If you forget this step, loading the saved weights usually stops with an error, because a table with 197 rows does not fit a model that needs 577. Some loading code instead skips weights that do not fit. The position embeddings then stay random, and the model gets worse without any error message.

**Preprocessing** can also fail without an error. A saved model (a checkpoint) expects images prepared exactly as in its training: resized and cropped to the same size, and normalized, which means that a fixed mean is subtracted from each pixel value and the result is divided by a fixed standard deviation. If you feed it raw pixel values from 0 to 255, or use the mean and standard deviation of another model, it still produces an output, but a worse one.

Many newer ViTs need no resizing of position embeddings, because they have no learned table. They use rotary embeddings (RoPE, see [[Positional Encoding]]), which encode a position by rotating pairs of entries in each query and key by an angle that depends on the position. In the image version, half of the pairs are rotated by an angle that depends on the patch's row, the other half by one that depends on its column. These angles come from a formula, so they exist for a grid of any size. DINOv3, a family of image encoders from 2025, is built this way.

## Why ViTs need more data
A CNN filter that learns to detect an edge in the top-left corner detects it everywhere, because the same weights slide over the whole image. One example teaches every location. A ViT gets no such help. It has to discover from examples that nearby pixels matter more than distant ones, and that a cat in the corner is still a cat.

Assumptions that an architecture builds in before it sees any data are called *inductive biases*. A CNN has two strong ones:

- **Locality**: a filter sees only a small neighbourhood.
- **Translation equivariance**: the same filter is used everywhere, so when an object moves, its features move with it.

A ViT has almost none. Every patch can attend to every other one from layer 1, and the 2D layout is only hinted at by the learned position embeddings. It can therefore learn many more relations between input and output than a CNN can. Many of them fit the training images and are still wrong on new ones, and only more data rules them out. In the terms of the [[Bias-Variance Tradeoff]], a ViT has lower bias (it can fit more patterns) but higher variance (what it learns depends more on which training images it happened to see).

With enough data a ViT learns something close to these properties by itself. The ViT paper shows two signs of it. The learned position embeddings encode rows and columns (Figure 2). And in the first layers some attention heads look mostly at nearby patches, as a convolution does, while others already look across the whole image.

How much data is enough? The paper first trained on ImageNet alone, a dataset of 1.3 million photos in 1,000 classes. Without strong regularization, the ViTs ended a few percentage points of accuracy below ResNets of comparable size. After pre-training on 300 million images they came out ahead (Figure 3). Later work made ViTs much better on small datasets in two ways. One is strong augmentation (training on randomly cropped, recoloured and mixed versions of each image) together with other regularization. The other is pre-training without labels, for example with [[Contrastive Learning]].

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-transformer-data-scaling.svg" alt="Scatter plot of ImageNet top-1 accuracy (70 to 90 percent) against pre-training dataset: ImageNet, ImageNet-21k and JFT-300M. A grey band shows the range of BiT ResNets, from about 77 to 81 on ImageNet up to about 79 to 88 on JFT-300M. ViT models of five sizes are circles: on ImageNet most lie below the band, on ImageNet-21k the largest reach its top, and on JFT-300M ViT-H/14 lies above it at about 88." width="480" loading="lazy">
<figcaption>Figure 3. Accuracy on ImageNet after pre-training on three datasets and fine-tuning on ImageNet. From left to right the datasets grow: ImageNet with 1.3 million images, ImageNet-21k with 14 million, and JFT-300M, a dataset inside Google, with 300 million. Each circle is a ViT. The grey band covers the results of BiT ("Big Transfer"), a family of ResNets pre-trained on the same datasets. With ImageNet alone, the large ViTs fall below the ResNets. With ImageNet-21k they catch up. With JFT-300M the largest ViT is best.
<span class="nb-credit">Source: Dosovitskiy et al. (2020), <a href="https://arxiv.org/abs/2010.11929">An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale</a>, Fig. 3.</span></figcaption>
</figure>

In practice, if you have thousands or tens of thousands of labelled images, do not train a ViT from scratch, that is, from random weights. It has no built-in assumptions to guide it, so it tends to overfit: it learns the training images by heart and does badly on new ones. Start from a pre-trained checkpoint and fine-tune it, or use a CNN.

## The ViT as a backbone for later chapters
A **backbone** is a network that turns the input into useful vectors, on which other parts of a system are built.

- [[CLIP]] trains one network for images and one for text so that a picture and its caption get similar vectors. The image network is often a ViT, such as ViT-B/32 or ViT-L/14, and the [CLS] output, multiplied by one more learned matrix, is the image's vector.
- [[Vision-Language Models]] feed *all* patch outputs of a ViT to a language model, as if they were words. Each patch then takes up one place in the language model's limited input, so the token counts above matter there too.
- [[Contrastive Learning]] and other self-supervised methods pre-train ViTs without labels. Models for one kind of image, such as satellite or medical images, are often ViTs pre-trained this way on millions of unlabelled images.
- [[Multiple Instance Learning]] deals with images that are too large for one ViT. An image with a billion pixels would give about 4 million patches of 16×16. Such an image is cut into tiles of, for example, 224×224 pixels. A ViT turns each tile into one vector, and a second model combines the vectors.
- [[FLOPs and Memory of a Transformer]] counts the cost of a Transformer in general, and [[FlashAttention]] is a faster way to compute attention on a GPU. Both apply to a ViT without changes, because after the patch embedding it is a standard Transformer.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A ViT takes 32×32 RGB images with patch size $$P = 8$$ and width $$D = 256$$. How many tokens enter the encoder, and how many parameters does the patch projection $$E$$ have (with bias)?</summary>

$$N = (32/8)^2 = 16$$ patches, plus [CLS], gives 17 tokens. Each patch has $$8 \cdot 8 \cdot 3 = 192$$ numbers (an RGB image has 3 channels: red, green and blue), and $$E$$ turns them into 256. So $$E$$ has $$192 \cdot 256$$ weights and 256 biases, together $$192 \cdot 256 + 256 = 49{,}408$$ parameters.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a ViT trained from scratch on ImageNet alone trail a comparable ResNet, while it overtakes it after pre-training on hundreds of millions of images?</summary>

A CNN has locality and translation equivariance built in, so one example of an edge teaches every location. A ViT has almost no such inductive bias: it must learn from data that nearby patches matter more and that position does not change what an object is. It can fit more patterns than a CNN, including wrong ones, and only a large dataset rules the wrong ones out (see [Why ViTs need more data](#why-vits-need-more-data)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Going from 16×16 to 8×8 patches doubles the resolution of the token grid. Does it double the attention cost?</summary>

No. The token count grows by $$2^2 = 4$$ (196 to 784 at 224 pixels), and attention cost grows with the square of the token count, so it rises $$4^2 = 16$$ times. The MLPs and projections handle each token on its own, so their cost grows only 4 times. They make up most of the cost at these sizes (96% at patch size 16), so a whole ViT-B costs about 4.5 times as much.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You fine-tune a ViT-B/16 pre-trained at 224×224 on images of 448×448. What changes, and what must you do to the model?</summary>

With 16-pixel patches the grid grows from 14×14 to 28×28, because 448/16 = 28. So there are 784 patch tokens instead of 196, and attention costs $$(784/196)^2 = 16$$ times as much. The learned position embeddings cover only a 14×14 grid, so resize them to 28×28 by interpolation. Without this, loading the weights fails, or the position embeddings stay random (see [Changing resolution after pre-training](#changing-resolution-after-pre-training)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A team has 5,000 labelled images and plans to train a ViT-B/16 from scratch. What would you advise?</summary>

Not to do it. Even ImageNet with 1.3 million images was too small for the ViT to match a ResNet in the original paper, and 5,000 is 260 times fewer. The ViT will very likely overfit. Start from a checkpoint pre-trained on a large dataset, with or without labels, and fine-tune it on the 5,000 images, or use a CNN. [[Transfer Learning]] explains how.

</details>

## Learn more
- [Dosovitskiy et al., An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929): Figure 1 and Section 3.1 for the model and equations; the experiments on pre-training data size show how much data a ViT needs to overtake a CNN.
- [Dive into Deep Learning](https://d2l.ai/): the "Vision Transformer (ViT)" section of the Transformers chapter implements patch embedding and a ViT from scratch.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): ch. 12 (Transformers), the part on Transformers for images.
- [CS231n](https://cs231n.github.io/): the course lectures on attention and Transformers for vision; the CNN notes are the baseline to compare against.
