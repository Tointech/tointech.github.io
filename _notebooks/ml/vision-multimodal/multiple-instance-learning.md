---
title: Multiple Instance Learning
status: leaf
updated: 2026-12-06
order: 5
tags: [pathology, weak-supervision]
aliases: [MIL, Whole-Slide Images, Computational Pathology]
---
> **Why it matters.** A whole-slide image is a gigapixel scan of a tissue section, far too large for any network to see at once, and its label (tumour or not, subtype, outcome) belongs to the whole slide, not to any pixel. Multiple instance learning treats the slide as a *bag* of thousands of tile *instances* with one bag label, and learns which tiles matter: the standard way to train slide-level models in computational pathology without pixel annotations.

**Builds on:** [[Attention]] · [[Vision Transformer]] · [[Contrastive Learning]] · [[CLIP]] · [[Vision-Language Models]] · [[Evaluation Metrics]] · [[Train, Validation and Test Sets]]<br>**Leads to:** [[AI Systems]] · [[Distribution Shift]] · [[Interpretability]]
{: .nb-path}

## One label for a gigapixel image
A pathologist's report says "invasive carcinoma, present" for a slide. Somewhere on that slide there may be a tumour region a few millimetres across, surrounded by healthy tissue, fat and empty glass. The label is true of the *slide*; it says nothing about which part of it is tumour. Drawing pixel-level outlines for thousands of slides would take expert pathologists years, but the slide-level labels already exist in every hospital's records.

The image is also far too large for a network. Scanned at 40× magnification, about 0.25 µm per pixel, a 25 mm × 25 mm tissue area is $$100{,}000 \times 100{,}000 = 10^{10}$$ pixels, 30 GB as raw RGB. A [[Vision Transformer]] that handles a 224×224 image as 196 tokens would face millions of tokens. **Multiple instance learning** (MIL) answers both problems at once: cut the slide into tiles, treat it as a *bag* of tile *instances* with a single bag label, and learn a model that predicts the bag label and, along the way, discovers which instances matter.

## Bags and instances
In MIL a training example is a bag $$X = \{x_1, \dots, x_K\}$$ of instances with one label $$Y$$. Each instance has its own label $$y_k$$, but it is never observed. The number of instances $$K$$ varies from bag to bag, and the instances have no order.

The **standard MIL assumption** (from drug-activity prediction, where MIL began) links the two for binary labels:

$$
Y = \begin{cases} 1 & \text{if } \exists\, k : y_k = 1 \\ 0 & \text{otherwise} \end{cases} \qquad\text{i.e.}\qquad Y = \max_k y_k .
$$

A slide is positive if at least one tile shows tumour; a negative slide has only negative tiles. This fits detection tasks such as finding metastases in a lymph node. Many slide-level questions do not fit it: tumour grade or subtype depends on the mixture of patterns, prognosis on the tumour and its surroundings together, and some biomarkers on the fraction of positive cells. Those need pooling that can weigh evidence from many tiles, not just find one, which is one reason learned pooling replaced fixed rules.

## From slide to bag
The standard pipeline has four stages, and the expensive one runs only once.

1. **Tissue detection and tiling.** Threshold a low-resolution thumbnail (for instance on saturation) to find tissue, then cut the tissue area into non-overlapping tiles, typically 224×224 or 256×256 pixels at 20× or 40×. The 25 mm × 25 mm example gives $$(100{,}000/256)^2 \approx 152{,}600$$ tiles at 40×; if 30% of it is tissue, about 46,000 tiles remain.
2. **Feature extraction with a frozen encoder.** Each tile goes through a pretrained image encoder that outputs an embedding $$h_k \in \mathbb{R}^d$$. Early work used an ImageNet [[CNN|CNN]] such as a truncated ResNet-50; current practice uses pathology foundation models, mostly [[Vision Transformer|ViTs]] trained with [[Self-Supervised Learning|self-supervised learning]] on millions of unlabelled tiles (UNI, Virchow and Prov-GigaPath are examples), or image–text models trained on pathology images with captions in the style of [[CLIP]] (CONCH is one).
3. **Caching.** The features are computed once and stored. At $$d = 1024$$ in fp16, 46,000 tiles take $$46{,}000 \cdot 1024 \cdot 2 \approx 94$$ MB per slide instead of tens of gigabytes of pixels.
4. **Aggregation and classification.** A small trainable network pools the bag of embeddings into a slide vector $$z$$ and predicts the label.

Why freeze the encoder? Cost. A ViT-L has about 300 million parameters, so one forward pass on a 197-token tile costs roughly $$2 \cdot 3 \times 10^8 \cdot 197 \approx 1.2 \times 10^{11}$$ FLOPs, and a 46,000-tile slide about $$5 \times 10^{15}$$. Doing that once per slide is fine; doing it, and backpropagating through it, every epoch for thousands of slides is not, and the activations of 46,000 tiles would not fit in GPU memory anyway. Freezing turns a gigapixel problem into a small one: training the aggregator on cached features is fast on a single GPU, with one bag per batch. The price is that the features are not tuned for the task, which is why the quality of the pretrained encoder matters so much.

<figure class="nb-fig">
<svg viewBox="0 0 640 262" width="640" role="img" aria-label="Whole-slide image split into tiles, encoded by a frozen encoder, pooled by attention into a slide vector for classification, with attention weights drawn as a heatmap over the slide">
<text class="tb" x="15" y="22">slide → tiles (bag)</text>
<text class="ts" x="15" y="38">K tissue tiles, one label</text>
<path class="fm" d="M43,70h13v13h-13zM57,70h13v13h-13zM71,70h13v13h-13zM85,70h13v13h-13zM99,70h13v13h-13zM113,70h13v13h-13zM29,84h13v13h-13zM43,84h13v13h-13zM57,84h13v13h-13zM71,84h13v13h-13zM85,84h13v13h-13zM99,84h13v13h-13zM113,84h13v13h-13zM127,84h13v13h-13zM15,98h13v13h-13zM29,98h13v13h-13zM43,98h13v13h-13zM57,98h13v13h-13zM71,98h13v13h-13zM85,98h13v13h-13zM99,98h13v13h-13zM113,98h13v13h-13zM127,98h13v13h-13zM141,98h13v13h-13zM15,112h13v13h-13zM29,112h13v13h-13zM43,112h13v13h-13zM57,112h13v13h-13zM71,112h13v13h-13zM85,112h13v13h-13zM99,112h13v13h-13zM113,112h13v13h-13zM127,112h13v13h-13zM141,112h13v13h-13zM29,126h13v13h-13zM43,126h13v13h-13zM57,126h13v13h-13zM71,126h13v13h-13zM85,126h13v13h-13zM99,126h13v13h-13zM113,126h13v13h-13zM127,126h13v13h-13zM43,140h13v13h-13zM57,140h13v13h-13zM71,140h13v13h-13zM85,140h13v13h-13zM99,140h13v13h-13zM113,140h13v13h-13z"/>
<rect class="fb" x="176" y="88" width="80" height="52" rx="6"/><rect class="c1" x="176" y="88" width="80" height="52" rx="6"/>
<text class="tb tc" x="216" y="110">tile encoder</text>
<text class="ts tc" x="216" y="126">frozen, run once</text>
<line class="ax" x1="157" y1="114" x2="174" y2="114"/>
<polygon class="f1" points="174,114 166,118 166,110"/>
<rect class="f1" x="278" y="60" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="74" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="88" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="102" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="116" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="130" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="144" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="158" width="40" height="9" fill-opacity="0.45"/>
<text class="ts tc" x="298" y="192">h₁ … h_K</text>
<text class="ts tc" x="298" y="206">cached features</text>
<line class="ax" x1="256" y1="114" x2="274" y2="114"/>
<polygon class="f1" points="274,114 266,118 266,110"/>
<rect class="fb" x="338" y="88" width="96" height="52" rx="6"/><rect class="c2" x="338" y="88" width="96" height="52" rx="6"/>
<text class="tb tc" x="386" y="110">attention</text>
<text class="ts tc" x="386" y="126">softmax over tiles</text>
<line class="ax" x1="320" y1="114" x2="336" y2="114"/>
<polygon class="f1" points="336,114 328,118 328,110"/>
<rect class="fb" x="458" y="26" width="74" height="44" rx="6"/><rect class="c3" x="458" y="26" width="74" height="44" rx="6"/>
<text class="tb tc" x="495" y="44">z = Σ aₖhₖ</text>
<text class="ts tc" x="495" y="60">slide vector</text>
<rect class="fb" x="556" y="26" width="78" height="44" rx="6"/><rect class="c3" x="556" y="26" width="78" height="44" rx="6"/>
<text class="tb tc" x="595" y="44">classifier</text>
<text class="ts tc" x="595" y="60">P(slide +)</text>
<path class="ax" d="M386,88 Q386,48 456,48"/>
<polygon class="f1" points="456,48 448,52 448,44"/>
<line class="ax" x1="532" y1="48" x2="554" y2="48"/>
<polygon class="f1" points="554,48 546,52 546,44"/>
<path class="f2" fill-opacity="0.16" d="M514,136h13v13h-13zM528,136h13v13h-13zM542,136h13v13h-13zM556,136h13v13h-13zM570,136h13v13h-13zM584,136h13v13h-13zM500,150h13v13h-13zM514,150h13v13h-13zM528,150h13v13h-13zM542,150h13v13h-13zM598,150h13v13h-13zM486,164h13v13h-13zM500,164h13v13h-13zM514,164h13v13h-13zM528,164h13v13h-13zM542,164h13v13h-13zM598,164h13v13h-13zM612,164h13v13h-13zM486,178h13v13h-13zM500,178h13v13h-13zM514,178h13v13h-13zM528,178h13v13h-13zM542,178h13v13h-13zM556,178h13v13h-13zM584,178h13v13h-13zM598,178h13v13h-13zM612,178h13v13h-13zM500,192h13v13h-13zM514,192h13v13h-13zM528,192h13v13h-13zM542,192h13v13h-13zM556,192h13v13h-13zM570,192h13v13h-13zM584,192h13v13h-13zM598,192h13v13h-13zM514,206h13v13h-13zM528,206h13v13h-13zM542,206h13v13h-13zM556,206h13v13h-13zM570,206h13v13h-13zM584,206h13v13h-13z"/>
<path class="f2" fill-opacity="0.31" d="M556,150h13v13h-13zM556,164h13v13h-13zM570,178h13v13h-13z"/>
<path class="f2" fill-opacity="0.46" d="M584,150h13v13h-13zM584,164h13v13h-13z"/>
<path class="f2" fill-opacity="0.77" d="M570,150h13v13h-13z"/>
<path class="f2" fill-opacity="0.92" d="M570,164h13v13h-13z"/>
<line class="ax" x1="434" y1="128" x2="482" y2="150"/>
<polygon class="f1" points="482,150 473.1,150.3 476.4,143"/>
<text class="ts" x="486" y="250">weights aₖ drawn on the slide</text>
</svg>
<figcaption>Figure 1. Attention-based MIL on a whole-slide image. Tissue tiles form the bag; a frozen encoder turns each tile into a feature vector once; an attention module scores every tile, pools the features into one slide vector z with softmax weights, and a classifier predicts the slide label. The same weights, painted back onto the tile grid, show where the model looked (here a made-up hot spot).</figcaption>
</figure>

## Pooling must ignore order
Tiles have no natural order: reading the slide left to right or top to bottom should give the same prediction. So the slide-level function must be **permutation invariant**: $$S(x_1, \dots, x_K) = S(x_{\sigma(1)}, \dots, x_{\sigma(K)})$$ for every permutation $$\sigma$$. A classical result on functions of sets (used by Ilse et al. to frame MIL) says that such functions can be written, under mild conditions, as

$$
S(X) = g\Big( \sum_{k=1}^{K} f(x_k) \Big) ,
$$

with $$f$$ applied to every instance, a symmetric pooling (sum, or similarly mean or max), and $$g$$ applied to the pooled result. The MIL network is exactly this shape: $$f$$ is the encoder (plus perhaps a small trainable layer), $$g$$ the classifier, and the design question is the pooling in the middle.

There are two places to pool. **Instance-level** MIL classifies every tile and pools the tile scores. **Embedding-level** MIL pools the embeddings into $$z$$ and classifies $$z$$. With a linear classifier the two coincide for weighted averages, since $$c^\top \sum_k a_k h_k = \sum_k a_k\, (c^\top h_k)$$; with a nonlinear classifier the embedding route is more flexible.

## Max and mean pooling, and a tumour in five tiles
Take a bag of five tiles whose (instance-level) tumour scores are $$s = (0.1, 0.1, 0.1, 0.1, 0.9)$$: four normal tiles, one tumour tile.

- **Max pooling** gives $$0.9$$: positive, matching the standard assumption. But the gradient of a max flows only through the arg-max tile. Each step trains on one tile per slide, and early in training, when scores are random, that tile is often the wrong one.
- **Mean pooling** gives $$(0.4 + 0.9)/5 = 0.26$$. Every tile receives gradient, but a small lesion is diluted. In a realistic bag of 1,000 tiles with one tumour tile, the mean is $$(999 \cdot 0.1 + 0.9)/1000 = 0.1008$$, almost the same as an all-normal slide's 0.1.

Neither fixed rule is right for every task. The fix is to *learn* the weights.

## Attention-based MIL
Attention-based MIL (ABMIL, Ilse, Tomczak and Welling, 2018) pools with a learned weighted average. Each tile embedding gets a scalar score from a small network, the scores go through a [[Softmax]] over the tiles of the bag, and the result weights the average:

$$
e_k = w^\top \tanh(V h_k), \qquad a_k = \frac{\exp(e_k)}{\sum_{j=1}^{K} \exp(e_j)}, \qquad z = \sum_{k=1}^{K} a_k h_k .
$$

Here $$h_k \in \mathbb{R}^d$$ is the tile embedding (often after a trainable linear layer that reduces $$d$$), $$V \in \mathbb{R}^{L \times d}$$ projects it to a hidden size $$L$$ (such as 128), and $$w \in \mathbb{R}^L$$ reads out the score. The weights are positive and sum to 1, so $$z$$ is a convex combination of tile embeddings, and a classifier on $$z$$ gives the bag probability $$\hat Y = \sigma(c^\top z + b)$$, trained with binary [[Cross-Entropy|cross-entropy]] on slide labels. This is the [[Attention|attention]] of Transformers reduced to a single learned query $$w$$, with keys $$\tanh(V h_k)$$ and values $$h_k$$.

The pooling is permutation invariant (a sum over tiles, with weights that depend only on each tile's own content) and it interpolates between the fixed rules: equal scores give the mean, one score far above the rest approaches the max.

**Back to the five tiles.** Suppose the scorer has learned $$e = (0, 0, 0, 0, 3)$$. Then $$a_5 = e^3/(4 + e^3) = 20.09/24.09 = 0.834$$ and each normal tile gets 0.042. With a linear head, the pooled tumour score is $$0.834 \cdot 0.9 + 0.166 \cdot 0.1 = 0.767$$: close to the max, while still using every tile.

**The same tumour in 1,000 tiles.** With the same score of 3 against 999 zeros, $$a = 20.09 / (999 + 20.09) = 0.020$$, and the pooled score is only $$0.116$$. Softmax normalization dilutes too, unless the score gap grows with the bag: for the tumour tile to take half the weight it needs $$e^{e_{\text{tumour}}} = 999$$, i.e. a gap of $$\ln 999 \approx 6.9$$. Score gaps must scale like $$\log K$$, which the network can learn, but this is why bag size and the fraction of informative tiles matter in practice.

### How the attention scores learn
Which tiles gain weight during training? Differentiate $$z$$ with respect to one score $$e_k$$. Using the softmax derivative $$\partial a_j / \partial e_k = a_j (\delta_{jk} - a_k)$$:

$$
\frac{\partial z}{\partial e_k} = \sum_j a_j (\delta_{jk} - a_k)\, h_j = a_k h_k - a_k \sum_j a_j h_j = a_k\, (h_k - z) .
$$

Raising tile $$k$$'s score moves $$z$$ toward $$h_k$$. If the loss would improve by moving $$z$$ in that direction, for instance toward tumour features on a positive slide, the gradient raises $$e_k$$. Tiles that differ from the current summary in a useful direction gain weight; tiles that look like the average get little signal. Unlike max pooling, every tile gets some gradient, in proportion to its current weight.

### The gated variant
Ilse et al. noted that $$\tanh$$ is nearly linear for small inputs, which can limit how complex a scoring function the single layer learns. The **gated** version multiplies elementwise by a sigmoid gate with its own weights $$U \in \mathbb{R}^{L \times d}$$:

$$
e_k = w^\top \big( \tanh(V h_k) \odot \operatorname{sigm}(U h_k) \big) .
$$

The gate lets each hidden unit switch itself on or off depending on the tile, and the product of the two branches is a richer nonlinearity at almost no cost. Gated attention is the default in many later pathology models.

### Attention weights as a heatmap
Each $$a_k$$ belongs to a tile with a known position, so painting the weights back onto the slide gives a heatmap of where the model looked, as in figure 1. On positive slides in detection tasks the hot spots often coincide with tumour, which makes ABMIL a weakly supervised localizer: it learned something about tile-level labels from slide-level labels only. Two cautions. High attention means "this tile influenced the pooled vector", not "this tile is positive": a model can attend to normal tissue that helps it decide a slide is *negative*, or to artefacts that correlate with the label. And attention is not a calibrated explanation; check heatmaps against annotations on a held-out set before reading meaning into them.

## Beyond independent tiles
ABMIL scores each tile on its own: it cannot represent "tumour cells next to immune cells" or the spatial arrangement of tissue. Later aggregators add interactions:

- **CLAM** (Lu et al., 2021) keeps attention pooling, uses one attention branch per class, and adds an instance-level clustering loss that pushes the most- and least-attended tiles toward pseudo-labels, giving the tile features more direct supervision.
- **Transformer aggregators** such as TransMIL run [[Transformer]] layers over the tile embeddings, so tiles can attend to each other before pooling. With tens of thousands of tiles, full self-attention is expensive (quadratic in $$K$$), so these models use efficient attention approximations, region-level grouping, or hierarchies (tiles to regions to slide).
- **Slide-level foundation models** pretrain the aggregator itself on many unlabelled slides, producing a general-purpose slide embedding.

## Uses and evaluation
Because labels come from routine diagnosis and records, weak supervision scales to thousands of slides without pixel annotation. MIL models are used for detection and subtyping, grading, predicting molecular biomarkers from H&E morphology, and survival prediction (with a survival loss on $$z$$ instead of cross-entropy). The slide embedding $$z$$ can also be handed to a language model as a few tokens, which is how slide-level [[Vision-Language Models|vision-language models]] for report generation and question answering are built.

Evaluation needs care:

- **Metrics.** Slide-level tasks are often imbalanced, so report AUC and balanced accuracy ([[Evaluation Metrics]]) rather than accuracy alone, with confidence intervals; test sets of a few hundred slides give wide ones.
- **Split by patient.** A patient often has several slides (and every slide has thousands of tiles). Split train, validation and test **by patient**, never by tile or slide, otherwise near-duplicate tissue of the same patient lands on both sides and performance is inflated ([[Train, Validation and Test Sets]]). Cross-validation folds must respect the same rule.
- **Site and scanner effects.** Stain intensity, scanner model and tissue preparation differ between hospitals, and a model can learn them as shortcuts when label rates differ by site. Test on an external cohort from another institution, not only on a random split of the training cohort.

## Learn more
- [Ilse, Tomczak and Welling, Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712): the MIL formulation, permutation-invariant pooling, and the attention and gated-attention operators.
- [Chen et al., SimCLR](https://arxiv.org/abs/2002.05709): the kind of self-supervised recipe used to pre-train tile encoders on unlabelled slides.
- [Dive into Deep Learning](https://d2l.ai/): the attention-pooling sections of the Attention Mechanisms and Transformers chapter, for attention as a learned weighted average.
