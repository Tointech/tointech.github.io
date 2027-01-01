---
title: Multiple Instance Learning
updated: 2027-01-01
order: 6
tags: [weak-supervision, vision]
aliases: [MIL, Whole-Slide Images]
---
> **Why it matters.** Many labels describe a collection, not its parts: a molecule is active if one of its shapes binds, a photo is tagged "contains a bird" without saying where, a surveillance video is flagged for an event that fills a few seconds, a gigapixel medical scan carries one diagnosis. Multiple instance learning treats such an example as a *bag* of *instances* with one bag label, and learns which instances matter. It is the standard way to train on coarse labels when labelling every part is too expensive, and the usual one when the input is too large to process whole.

**Builds on:** [[Attention]] · [[Vision Transformer]] · [[Contrastive Learning]] · [[CLIP]] · [[Vision-Language Models]] · [[Self-Supervised Learning]] · [[Weak Supervision]] · [[Evaluation Metrics]] · [[Train, Validation and Test Sets]]<br>**Leads to:** [[Systems]] · [[Distribution Shift]] · [[Interpretability]]
{: .nb-path}

## One label for many parts
Supervised learning usually assumes one label per input. Often the label we can get is coarser than the input we want to learn from:

- **Drug activity.** MIL began here (Dietterich, Lathrop and Lozano-Pérez, 1997). A molecule is flexible and takes many 3D shapes (conformations). It is active, for example it smells musky, if at least one of its shapes binds to the target, but the lab only measures the molecule, never the individual shape.
- **Images with weak labels.** A photo tagged "bird" or "beach" says nothing about which region shows the bird. Treating the image as a bag of regions or patches lets a model learn to classify, and even to localize objects, from image-level tags alone.
- **Video.** An anomaly or an action often fills a few seconds of a long clip, while the label belongs to the whole clip. The clip is a bag of short segments.
- **Text.** A review is a bag of sentences, and its rating may hinge on one of them. In relation extraction with distant supervision, all sentences that mention the same pair of entities form a bag, and at least one of them is assumed to express the relation.
- **Medical images.** A CT scan is a bag of slices, and a whole-slide image of a tissue section, a gigapixel scan far too large for any network to see at once, is a bag of thousands of small tiles. The diagnosis belongs to the whole scan.

In each case labelling the parts would be expensive or impossible, while the coarse labels already exist. **Multiple instance learning** (MIL) learns from them directly: it predicts the bag label and, along the way, discovers which instances carry the evidence. When the bag is a huge image, MIL also solves a second problem: it lets a network process the input one piece at a time.

## Bags and instances
In MIL a training example is a bag $$X = \{x_1, \dots, x_K\}$$ of instances with one label $$Y$$. Each instance has its own label $$y_k$$, but it is never observed. The number of instances $$K$$ varies from bag to bag, and the instances have no order.

The **standard MIL assumption** (from drug-activity prediction) links the two for binary labels:

$$
Y = \begin{cases} 1 & \text{if } \exists\, k : y_k = 1 \\ 0 & \text{otherwise} \end{cases} \qquad\text{i.e.}\qquad Y = \max_k y_k .
$$

A molecule is active if at least one conformation binds; a photo contains a bird if at least one patch shows a bird; a negative bag has only negative instances. This fits detection tasks. Many bag-level questions do not fit it: the scene category of a photo depends on the mix of its regions, the rating of a review on many sentences together, the grade of a tumour on the mixture of tissue patterns. Those need pooling that can weigh evidence from many instances, not just find one, which is one reason learned pooling replaced fixed rules.

## Pooling must ignore order
Instances have no natural order: reading the patches of an image left to right or top to bottom should give the same prediction. So the bag-level function must be **permutation invariant**: $$S(x_1, \dots, x_K) = S(x_{\sigma(1)}, \dots, x_{\sigma(K)})$$ for every permutation $$\sigma$$. A result on functions of sets (Zaheer et al., 2017, "Deep Sets"; Ilse et al. use it to frame MIL) says that such functions can be written, under mild conditions, as

$$
S(X) = g\Big( \sum_{k=1}^{K} f(x_k) \Big) ,
$$

with $$f$$ applied to every instance, a symmetric pooling (sum, or similarly mean or max), and $$g$$ applied to the pooled result. The MIL network is exactly this shape: $$f$$ is the instance encoder (plus perhaps a small trainable layer), $$g$$ the classifier, and the design question is the pooling in the middle.

There are two places to pool. **Instance-level** MIL classifies every instance and pools the instance scores. **Embedding-level** MIL pools the embeddings $$h_k = f(x_k)$$ into a bag vector $$z$$ and classifies $$z$$. With a linear classifier the two coincide for weighted averages, since $$c^\top \sum_k a_k h_k = \sum_k a_k\, (c^\top h_k)$$; with a nonlinear classifier the embedding route is more flexible.

Figure 1 puts the two routes next to the attention pooling of the next section.

<figure class="nb-fig">
<img src="/assets/img/notebook/multiple-instance-learning-pooling-architectures.png" alt="Three rows of network diagrams, each starting from a stack of instance images passed through CNN and fully connected layers to one feature vector per instance. (a) A further FCN gives one score per instance (red squares), and an MIL pooling arrow turns them into a single bag output. (b) An MIL pooling arrow turns the instance vectors into one bag vector (blue bar), which an FCN maps to the bag output. (c) A small network computes weights a1, a2 to aK from the instance vectors; the weighted vectors are summed into the bag vector, which an FCN maps to the output." width="640" loading="lazy">
<figcaption>Figure 1. Three ways to build a deep MIL network. (a) Instance-level: classify each instance, then pool the instance scores. (b) Embedding-level: pool the instance embeddings into a bag vector, then classify it. (c) Attention-based: embedding-level pooling with weights a<sub>k</sub> computed by a small network from each embedding, so the pool is a learned weighted average.
<span class="nb-credit">Source: Ilse, Tomczak &amp; Welling (2018), <a href="https://arxiv.org/abs/1802.04712">Attention-based Deep Multiple Instance Learning</a>, Fig. 6.</span></figcaption>
</figure>

## Max and mean pooling, and one positive in five instances
Take a bag of five image patches whose (instance-level) scores for "bird" are $$s = (0.1, 0.1, 0.1, 0.1, 0.9)$$: four background patches, one bird patch.

- **Max pooling** gives $$0.9$$: positive, matching the standard assumption. But the gradient of a max flows only through the arg-max instance. Each step trains on one instance per bag, and early in training, when scores are random, that instance is often the wrong one.
- **Mean pooling** gives $$(0.4 + 0.9)/5 = 0.26$$. Every instance receives gradient, but a small object is diluted. In a realistic bag of 1,000 patches with one positive patch, the mean is $$(999 \cdot 0.1 + 0.9)/1000 = 0.1008$$, almost the same as an all-negative bag's 0.1.

Neither fixed rule is right for every task. The fix is to *learn* the weights.

## Attention-based MIL
Attention-based MIL (ABMIL, Ilse, Tomczak and Welling, 2018) pools with a weighted average whose weights are learned. It takes three steps:

1. **Score each instance.** A small network turns the embedding $$h_k$$ of instance $$k$$ into one number $$e_k$$. A higher score means the instance matters more for the bag.
2. **Turn the scores into weights.** A [[Softmax]] over all instances of the bag gives weights $$a_k$$ that are positive and sum to 1.
3. **Average.** The bag vector $$z$$ is the average of the embeddings with these weights.

$$
e_k = w^\top \tanh(V h_k), \qquad a_k = \frac{\exp(e_k)}{\sum_{j=1}^{K} \exp(e_j)}, \qquad z = \sum_{k=1}^{K} a_k h_k .
$$

In the scoring network, $$V \in \mathbb{R}^{L \times d}$$ maps the embedding $$h_k \in \mathbb{R}^d$$ to $$L$$ hidden units (such as 128), and $$w \in \mathbb{R}^L$$ combines them into the score. Often a trainable linear layer first reduces $$d$$. A classifier on $$z$$ gives the bag probability $$\hat Y = \sigma(c^\top z + b)$$. Everything is trained with binary [[Cross-Entropy|cross-entropy]] on bag labels, so $$V$$ and $$w$$ learn which instances matter without any instance label.

This is the [[Attention|attention]] of Transformers reduced to a single learned query $$w$$, with keys $$\tanh(V h_k)$$ and values $$h_k$$.

The pooling is permutation invariant: it is a sum over instances, and each score depends only on that instance's own content. It also lies between the two fixed rules. Equal scores give the mean; one score far above the rest approaches the max.

**Back to the five patches.** Suppose the scorer has learned $$e = (0, 0, 0, 0, 3)$$. Then $$a_5 = e^3/(4 + e^3) = 20.09/24.09 = 0.834$$ and each background patch gets 0.042. With a linear head, the pooled score is $$0.834 \cdot 0.9 + 0.166 \cdot 0.1 = 0.767$$: close to the max, while still using every instance.

**The same positive in 1,000 patches.** With the same score of 3 against 999 zeros, $$a = 20.09 / (999 + 20.09) = 0.020$$, and the pooled score is only $$0.116$$. Softmax normalization dilutes too, unless the score gap grows with the bag: for the positive patch to take half the weight it needs $$e^{e_{\text{pos}}} = 999$$, i.e. a gap of $$\ln 999 \approx 6.9$$. Score gaps must scale like $$\log K$$, which the network can learn, but this is why bag size and the fraction of informative instances matter in practice.

### How the attention scores learn
Only the bag has a label, so how does the model find out which instances deserve weight?

**Back to the five patches at the start of training.** All scores are equal, so every patch has weight 0.2 and the pooled score is the mean, 0.26. The bag is positive, so the loss falls if the pooled score rises. What happens if we raise one patch's score a little?

- Raise the bird patch, at 0.9. It is above the current 0.26, so giving it more weight pulls the pooled score up. Per unit of its score, the pooled score changes by $$0.2 \cdot (0.9 - 0.26) = +0.128$$.
- Raise a background patch, at 0.1. It is below 0.26, so the pooled score goes down, by $$0.2 \cdot (0.1 - 0.26) = -0.032$$.

The gradient therefore raises the score of the bird patch and lowers the others, although nobody told the model which patch shows the bird.

**In general**, differentiate $$z$$ with respect to one score $$e_k$$. Using the softmax derivative $$\partial a_j / \partial e_k = a_j (\delta_{jk} - a_k)$$, where $$\delta_{jk}$$ is 1 if $$j = k$$ and 0 otherwise:

$$
\frac{\partial z}{\partial e_k} = \sum_j a_j (\delta_{jk} - a_k)\, h_j = a_k h_k - a_k \sum_j a_j h_j = a_k\, (h_k - z) .
$$

Raising instance $$k$$'s score moves $$z$$ toward $$h_k$$. Instances that differ from the current average in a useful direction gain weight; instances that look like the average get little signal. Unlike max pooling, every instance gets some gradient, in proportion to its current weight.

### The gated variant
Ilse et al. noted that $$\tanh$$ is nearly linear for small inputs, which can limit how complex a scoring function the single layer learns. The **gated** version multiplies elementwise by a sigmoid gate with its own weights $$U \in \mathbb{R}^{L \times d}$$:

$$
e_k = w^\top \big( \tanh(V h_k) \odot \operatorname{sigm}(U h_k) \big) .
$$

The gate lets each hidden unit switch itself on or off depending on the instance, and the product of the two branches is a richer nonlinearity at almost no cost. Gated attention is the default in many later MIL models.

### Attention weights as a heatmap
When instances have positions (patches of an image, segments of a video, sentences of a document), painting each weight $$a_k$$ back at its instance's position gives a heatmap of where the model looked, as in Figure 3 below. Figure 2 shows the weights on a toy bag with no positions at all. On positive bags in detection tasks the hot spots often coincide with the object, which makes ABMIL a weakly supervised localizer: it learned something about instance labels from bag labels only. Two cautions. High attention means "this instance influenced the pooled vector", not "this instance is positive": a model can attend to background that helps it decide a bag is *negative*, or to artefacts that correlate with the label. And attention is not a calibrated explanation; check heatmaps against annotations on a held-out set before reading meaning into them ([[Interpretability]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/multiple-instance-learning-mnist-bag-attention.png" alt="A bag of 13 MNIST digit images in two rows: 1, 9, 6, 5, 4, 9, 5 and 7, 9, 2, 0, 5, 9, each with its attention weight printed below. The four images of the digit 9 are outlined in red and have weights between 0.23 and 0.28; every other digit has a weight below 0.0001." width="520" loading="lazy">
<figcaption>Figure 2. Attention weights a<sub>k</sub> for a bag of MNIST digits whose label is positive if it contains a 9. The model was trained with bag labels only, yet it puts almost all of the weight on the four 9s (red boxes), roughly a quarter each, and next to none on the other digits.
<span class="nb-credit">Source: Ilse, Tomczak &amp; Welling (2018), <a href="https://arxiv.org/abs/1802.04712">Attention-based Deep Multiple Instance Learning</a>, Fig. 4.</span></figcaption>
</figure>

## Beyond independent instances
ABMIL scores each instance on its own: it cannot represent relations such as "a ball next to a player's foot" or the spatial or temporal arrangement of the parts. Later aggregators, several of them first developed for whole-slide images, add interactions:

- **CLAM** (Lu et al., 2021) keeps attention pooling, uses one attention branch per class, and adds an instance-level clustering loss that pushes the most- and least-attended instances toward pseudo-labels, giving the instance features more direct supervision.
- **Transformer aggregators** such as TransMIL run [[Transformer]] layers over the instance embeddings, so instances can attend to each other before pooling. With tens of thousands of instances, full self-attention is expensive (quadratic in $$K$$), so these models use efficient attention approximations, region-level grouping, or hierarchies (patches to regions to the whole image).

## Application to whole-slide images
The best-known modern use of MIL is classifying whole-slide images (WSIs) in computational pathology. It shows every part of the method at full scale, so it is worth walking through.

### One label for a gigapixel image
A pathology report says "invasive carcinoma, present" for a slide. Somewhere on that slide there may be a tumour region a few millimetres across, surrounded by healthy tissue, fat and empty glass. The label is true of the *slide*; it says nothing about which part of it is tumour. Drawing pixel-level outlines for thousands of slides would take experts years, but the slide-level labels already exist in routine records.

The image is also far too large for a network. Scanned at 40× magnification, about 0.25 µm per pixel, a 25 mm × 25 mm tissue area is $$100{,}000 \times 100{,}000 = 10^{10}$$ pixels, 30 GB as raw RGB. A [[Vision Transformer]] that handles a 224×224 image as 196 tokens would face millions of tokens. MIL answers both problems at once: cut the slide into tiles, treat it as a bag of tile instances with a single bag label, and learn which tiles matter. The standard assumption fits detection tasks such as finding metastases in a lymph node; grading, subtyping and outcome prediction need pooling that weighs many tiles.

### From slide to bag
The standard pipeline has four stages, and the expensive one runs only once.

1. **Tissue detection and tiling.** Threshold a low-resolution thumbnail (for instance on saturation) to find tissue, then cut the tissue area into non-overlapping tiles, typically 224×224 or 256×256 pixels at 20× or 40×. The 25 mm × 25 mm example gives $$(100{,}000/256)^2 \approx 152{,}600$$ tiles at 40×; if 30% of it is tissue, about 46,000 tiles remain.
2. **Feature extraction with a frozen encoder.** Each tile goes through a pretrained image encoder that outputs an embedding $$h_k \in \mathbb{R}^d$$. Early work used an ImageNet [[CNN|CNN]] such as a truncated ResNet-50; current practice uses domain foundation models, mostly [[Vision Transformer|ViTs]] trained with [[Self-Supervised Learning|self-supervised learning]] on 100 million unlabelled tiles or more (UNI, Virchow and Prov-GigaPath are examples), or image–text models trained on pathology images with captions in the style of [[CLIP]] (CONCH is one).
3. **Caching.** The features are computed once and stored. At $$d = 1024$$ in fp16, 46,000 tiles take $$46{,}000 \cdot 1024 \cdot 2 \approx 94$$ MB per slide instead of tens of gigabytes of pixels.
4. **Aggregation and classification.** A small trainable MIL network (ABMIL, CLAM or a Transformer aggregator) pools the bag of embeddings into a slide vector $$z$$ and predicts the label.

Why freeze the encoder? Cost. A ViT-L has about 300 million parameters, so one forward pass on a 197-token tile costs roughly $$2 \cdot 3 \times 10^8 \cdot 197 \approx 1.2 \times 10^{11}$$ FLOPs, and a 46,000-tile slide about $$5 \times 10^{15}$$. Doing that once per slide is fine; doing it, and backpropagating through it, every epoch for thousands of slides is not, and the activations of 46,000 tiles would not fit in GPU memory anyway. Freezing turns a gigapixel problem into a small one: training the aggregator on cached features is fast on a single GPU, with one bag per batch. The price is that the features are not tuned for the task, which is why the quality of the pretrained encoder matters so much. The same freeze-and-cache design applies to any MIL problem with large bags, such as long videos.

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
<figcaption>Figure 3. Attention-based MIL on a whole-slide image. Tissue tiles form the bag; a frozen encoder turns each tile into a feature vector once; an attention module scores every tile, pools the features into one slide vector z with softmax weights, and a classifier predicts the slide label. The same weights, painted back onto the tile grid, show where the model looked (here a made-up hot spot).</figcaption>
</figure>

### Uses and evaluation
Because labels come from routine diagnosis and records, weak supervision scales to thousands of slides without pixel annotation. Slide-level MIL models are used for detection and subtyping, grading, predicting molecular biomarkers from tissue morphology, and survival prediction (with a survival loss on $$z$$ instead of cross-entropy). **Slide-level foundation models** go one step further and pretrain the aggregator itself on many unlabelled slides, producing a general-purpose slide embedding. The slide embedding $$z$$ can also be handed to a language model as a few tokens, which is how slide-level [[Vision-Language Models|vision-language models]] for report generation and question answering are built.

Evaluation needs the same care as in any MIL problem, at larger scale:

- **Metrics.** Bag-level tasks are often imbalanced, so report AUC and balanced accuracy ([[Evaluation Metrics]]) rather than accuracy alone, with confidence intervals; test sets of a few hundred bags give wide ones.
- **Split by the source of the bags.** A patient often has several slides (and every slide has thousands of tiles), just as a user uploads many photos or a camera records many clips. Split train, validation and test by that source (here **by patient**), never by tile or slide, otherwise near-duplicate content from the same source lands on both sides and performance is inflated ([[Train, Validation and Test Sets]]). Cross-validation folds must respect the same rule.
- **Site and device effects.** Staining, scanner model and tissue preparation differ between laboratories, and a model can learn them as shortcuts when label rates differ by site ([[Distribution Shift]]). Test on an external set from another site, not only on a random split of the training data.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A bag has instance scores $$s = (0.2, 0.2, 0.8)$$ and attention logits $$e = (0, 0, \ln 4)$$. Compute the max-pooled, mean-pooled and attention-pooled scores (linear head).</summary>

Max gives $$0.8$$ and mean gives $$1.2/3 = 0.4$$. The softmax weights are proportional to $$(1, 1, 4)$$, so $$a = (1/6, 1/6, 2/3)$$, and the attention-pooled score is $$0.2/6 + 0.2/6 + 0.8 \cdot 2/3 = 0.067 + 0.533 = 0.6$$: between the mean and the max, closer to the max.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why must the bag-level function give the same output when the instances are shuffled, and why does attention pooling satisfy this?</summary>

The instances of a bag have no natural order: reading the patches of an image row by row or column by column must not change the prediction. Attention pooling is a sum $$\sum_k a_k h_k$$, and each score $$e_k$$ depends only on that instance's own embedding, so shuffling the instances shuffles the terms of the sum and nothing else (see [Pooling must ignore order](#pooling-must-ignore-order)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An ABMIL model puts high attention on a few instances of a bag. Can you conclude that those instances are positive?</summary>

No. High attention means the instance influenced the pooled vector, not that it is positive: the model may attend to background that helps it call a bag negative, or to artefacts that happen to correlate with the label. Check the weights against instance annotations on a held-out set before treating them as localization (see [Attention weights as a heatmap](#attention-weights-as-a-heatmap)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In a bag of 101 instances, 100 get attention score 0. What score must the one informative instance get to receive half of the weight, and how does that compare with a bag of 5?</summary>

It needs $$e^{e_{\text{pos}}} = 100$$, so $$e_{\text{pos}} = \ln 100 \approx 4.6$$. In a bag of 5 the same condition is $$e^{e_{\text{pos}}} = 4$$, a gap of only $$\ln 4 \approx 1.4$$. The required gap grows like $$\log K$$, which is why large bags with few informative instances are harder.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train MIL on video clips labelled for an event, with several clips from each camera. How should you split the data into train and test sets?</summary>

Split by camera, the source of the bags, not by clip or segment. Clips from the same camera share the background and lighting, so a random split puts near-duplicates on both sides and inflates the test score ([[Train, Validation and Test Sets]]). Cross-validation folds must follow the same grouping.

</details>

## Learn more
- Dietterich, Lathrop and Lozano-Pérez, "Solving the multiple instance problem with axis-parallel rectangles" (Artificial Intelligence, 1997): the original MIL formulation, on drug-activity prediction.
- [Ilse, Tomczak and Welling, Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712): the MIL formulation, permutation-invariant pooling, and the attention and gated-attention operators.
- [Chen et al., SimCLR](https://arxiv.org/abs/2002.05709): the kind of self-supervised recipe used to pre-train instance encoders, such as tile encoders for whole-slide images, on unlabelled data.
- [Dive into Deep Learning](https://d2l.ai/): section "Queries, Keys, and Values" of the Attention chapter, for attention as a learned weighted average.
