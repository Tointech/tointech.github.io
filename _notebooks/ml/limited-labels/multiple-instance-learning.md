---
title: Multiple Instance Learning
updated: 2027-01-02
order: 6
tags: [weak-supervision, vision]
aliases: [MIL, Whole-Slide Images]
---
> **Why it matters.** Many labels describe a collection, not its parts: a photo is tagged "contains a bird" without saying where, a surveillance video is flagged for an event that fills a few seconds, a medical scan with billions of pixels carries one diagnosis. Multiple instance learning treats such an example as a *bag* of *instances* with one label for the whole bag, and learns which instances matter. It is used when labelling every part would be too expensive, and when an input is too large for a network to process in one piece.

**Builds on:** [[Attention]] · [[Vision Transformer]] · [[Contrastive Learning]] · [[CLIP]] · [[Vision-Language Models]] · [[Self-Supervised Learning]] · [[Weak Supervision]] · [[Evaluation Metrics]] · [[Train, Validation and Test Sets]]<br>**Leads to:** [[Systems]] · [[Distribution Shift]] · [[Interpretability]]
{: .nb-path}

## One label for many parts
Supervised learning usually assumes one label per input. Often the label we can get is coarser than the input we want to learn from:

- **Drug activity.** MIL began here (Dietterich, Lathrop and Lozano-Pérez, 1997). A molecule is flexible and takes many 3D shapes (conformations). It is active, for example it smells of musk, if at least one of its shapes fits into the target, a protein in the body, like a key into a lock. But the lab can only measure whether the molecule is active, not which shape was responsible.
- **Images with weak labels.** A photo tagged "bird" or "beach" says nothing about which region shows the bird. Treating the image as a bag of regions or patches lets a model learn to classify, and even to localize objects, from image-level tags alone.
- **Video.** An anomaly or an action often fills a few seconds of a long clip, while the label belongs to the whole clip. The clip is a bag of short segments.
- **Text.** A review is a bag of sentences, and one of them may decide its rating. The previous note, [[Weak Supervision]], had another example: all sentences that mention both Paris and France form a bag, and we assume that at least one of them says that Paris is the capital of France.
- **Medical images.** A CT scan is a bag of slices, images through the body at different heights. A whole-slide image is a scan, through a microscope, of a thin piece of tissue on a glass slide. It has billions of pixels, far too many for a network to take in at once, so it becomes a bag of thousands of small square tiles. The diagnosis belongs to the whole scan.

In each case labelling the parts would be expensive or impossible, while the coarse labels already exist. **Multiple instance learning** (MIL) learns from them directly: it predicts the label of the bag, and in doing so it also learns which instances this label depends on. If the input is a huge image, there is a second advantage: the network can process it one piece at a time.

## Bags and instances
In MIL a training example is a bag $$X = \{x_1, \dots, x_K\}$$ of instances with one label $$Y$$. Each instance has its own label $$y_k$$, for example 1 if patch $$k$$ shows a bird and 0 if not, but nobody has written it down. The number of instances $$K$$ varies from bag to bag, and the instances have no order.

The **standard MIL assumption**, which comes from the drug problem, says how the two kinds of labels are linked when each is 0 or 1. The bag is positive if there is at least one positive instance (the sign $$\exists$$ means "there is"). This is the same as taking the largest instance label:

$$
Y = \begin{cases} 1 & \text{if } \exists\, k : y_k = 1 \\ 0 & \text{otherwise} \end{cases} \qquad\text{i.e.}\qquad Y = \max_k y_k .
$$

So a photo contains a bird if at least one patch shows a bird, and in a negative bag all instances are negative. This fits when the question is whether something is there at all. Other questions do not fit. Whether a photo shows a beach depends on several regions together, such as sand, water and sky, and the rating of a review can depend on many sentences. Then the model must combine many instances and not just find one. Combining the instances of a bag into one result is called **pooling**.

## Pooling must ignore order
Instances have no natural order: reading the patches of an image left to right or top to bottom should give the same prediction. Call the function that turns a bag into a prediction $$S$$. It must be **permutation invariant**: $$S(x_1, \dots, x_K) = S(x_{\sigma(1)}, \dots, x_{\sigma(K)})$$ for every permutation $$\sigma$$, that is, for every way to reorder the instances. A sum has this property, since 2 + 3 + 5 = 5 + 2 + 3. Zaheer et al. (2017, "Deep Sets") showed that under fairly weak conditions every such function can be written with a sum:

$$
S(X) = g\Big( \sum_{k=1}^{K} f(x_k) \Big) .
$$

First apply the same function $$f$$ to every instance, then add up the results, then apply another function $$g$$ to the sum. A MIL network has this form. Here $$f$$ is the encoder, a network that turns an instance into a vector, and $$g$$ is the classifier. In place of the sum one can use the mean or the maximum, which also ignore the order. MIL methods differ mainly in this middle step, the pooling.

We can pool at two places. **Instance-level** MIL first gives every instance a score and then pools the scores. **Embedding-level** MIL pools the vectors $$h_k = f(x_k)$$, the embeddings, into one vector $$z$$ for the bag, and then gives $$z$$ a score.

Sometimes both give the same result. Let the pooling be an average with weights $$a_k$$, and the score of a vector $$h$$ be $$c^\top h$$ with a weight vector $$c$$ (a linear classifier). Then it makes no difference whether we average first or score first: $$c^\top \sum_k a_k h_k = \sum_k a_k\, (c^\top h_k)$$. With a nonlinear classifier the results differ, and the embedding-level model can express more, because its classifier sees what the whole bag contains.

Figure 1 puts the two routes next to the attention pooling of the next section.

<figure class="nb-fig">
<img src="/assets/img/notebook/multiple-instance-learning-pooling-architectures.png" alt="Three rows of network diagrams, each starting from a stack of instance images passed through CNN and fully connected layers to one feature vector per instance. (a) A further FCN gives one score per instance (red squares), and an MIL pooling arrow turns them into a single bag output. (b) An MIL pooling arrow turns the instance vectors into one bag vector (blue bar), which an FCN maps to the bag output. (c) A small network computes weights a1, a2 to aK from the instance vectors; the weighted vectors are summed into the bag vector, which an FCN maps to the output." width="640" loading="lazy">
<figcaption>Figure 1. Three ways to build a deep MIL network. (a) Instance-level: classify each instance, then pool the instance scores. (b) Embedding-level: pool the instance embeddings into a bag vector, then classify it. (c) Attention-based: embedding-level pooling with weights a<sub>k</sub> computed by a small network from each embedding, so the pooling is a weighted average with learned weights. "FC" and "FCN" in the figure stand for fully connected layers.
<span class="nb-credit">Source: Ilse, Tomczak &amp; Welling (2018), <a href="https://arxiv.org/abs/1802.04712">Attention-based Deep Multiple Instance Learning</a>, Fig. 6.</span></figcaption>
</figure>

## Max and mean pooling, and one positive in five instances
Take a bag of five image patches and use instance-level pooling. The model has given each patch a score for "bird", $$s = (0.1, 0.1, 0.1, 0.1, 0.9)$$: four patches show background, one shows the bird.

- **Max pooling** takes the largest score, $$0.9$$, so the bag is positive, as the standard assumption says. But the result depends on this one patch only, so a training step learns only from this patch and ignores the other four. Early in training, when the scores are still random, the patch with the largest score is often not the bird.
- **Mean pooling** gives $$(0.4 + 0.9)/5 = 0.26$$. Now every patch takes part in training, but the one bird patch hardly counts among the others. In a bag of 1,000 patches with one bird, the mean is $$(999 \cdot 0.1 + 0.9)/1000 = 0.1008$$. A bag without any bird has 0.1, almost the same.

Both rules are weighted averages with fixed weights: max pooling gives one patch the weight 1 and the rest 0, and mean pooling gives all the same weight. The next method *learns* the weights.

## Attention-based MIL
Attention-based MIL (ABMIL, Ilse, Tomczak and Welling, 2018) pools with a weighted average whose weights are learned. It takes three steps:

1. **Score each instance.** A small network turns the embedding $$h_k$$ of instance $$k$$ into one number $$e_k$$. A higher score means the instance matters more for the bag.
2. **Turn the scores into weights.** A [[Softmax]] over all instances of the bag gives weights $$a_k$$ that are positive and sum to 1.
3. **Average.** The bag vector $$z$$ is the average of the embeddings with these weights.

$$
e_k = w^\top \tanh(V h_k), \qquad a_k = \frac{\exp(e_k)}{\sum_{j=1}^{K} \exp(e_j)}, \qquad z = \sum_{k=1}^{K} a_k h_k .
$$

The scoring network has two sets of learned weights. The matrix $$V \in \mathbb{R}^{L \times d}$$ turns the embedding $$h_k$$, which has $$d$$ numbers, into $$L$$ numbers (for example 128). The function $$\tanh$$ squeezes each of them into the range from −1 to 1. The vector $$w \in \mathbb{R}^L$$ then combines them into one score.

A classifier turns $$z$$ into the probability that the bag is positive, $$\hat Y = \sigma(c^\top z + b)$$. Here $$\sigma$$ is now the sigmoid, and $$c$$ and $$b$$ are learned. The whole model is trained with binary [[Cross-Entropy|cross-entropy]] between $$\hat Y$$ and the bag label $$Y$$. So $$V$$ and $$w$$ learn which instances matter, although no instance has a label.

This is closely related to the [[Attention|attention]] in a Transformer. There, every token has a query that is compared with the keys of all tokens. Here there is only one query, the learned vector $$w$$. The keys are $$\tanh(V h_k)$$, and the values that are averaged are the $$h_k$$.

The order of the instances does not matter, because $$z$$ is a sum and each $$e_k$$ is computed from instance $$k$$ alone. The result can also come close to both fixed rules. If all scores are equal, all weights are $$1/K$$, and $$z$$ is the mean. If one score is far above the rest, its weight is almost 1, and $$z$$ is almost that one instance, as with max pooling.

**Back to the five patches.** Suppose the scoring network gives $$e = (0, 0, 0, 0, 3)$$. The exponentials are 1, 1, 1, 1 and $$e^3 = 20.09$$, so $$a_5 = e^3/(4 + e^3) = 20.09/24.09 = 0.834$$, and each background patch gets 1/24.09 = 0.042, together 0.166. The patches have the "bird" scores 0.9 and 0.1 from before. With a linear classifier we may average these scores directly, and the pooled score is $$0.834 \cdot 0.9 + 0.166 \cdot 0.1 = 0.767$$: close to the max, while still using every instance.

**The same positive in 1,000 patches.** With the same score of 3 against 999 zeros, $$a = 20.09 / (999 + 20.09) = 0.020$$, and the pooled score is only 0.020 · 0.9 + 0.980 · 0.1 = $$0.116$$. So here too the one bird patch almost disappears among the many others. To get half of the weight, its score $$e_{\text{pos}}$$ must satisfy $$e^{e_{\text{pos}}} = 999$$, so it must be $$\ln 999 \approx 6.9$$ above the rest. In general the gap must grow like $$\log K$$. The network can learn such gaps, but large bags with very few important instances are harder to learn from.

### How the attention scores learn
Only the bag has a label, so how does the model find out which instances deserve weight?

**Back to the five patches at the start of training.** All scores are equal, so every patch has weight 0.2 and the pooled score is the mean, 0.26. The bag is positive, so the loss falls if the pooled score rises. What happens if we raise one patch's score a little?

- Raise the bird patch, at 0.9. It is above the current 0.26, so giving it more weight pulls the pooled score up. For a small change of its attention score, the pooled score changes by $$0.2 \cdot (0.9 - 0.26) = +0.128$$ times that change. The formula behind this follows below.
- Raise a background patch, at 0.1. It is below 0.26, so the pooled score goes down, by $$0.2 \cdot (0.1 - 0.26) = -0.032$$.

So a training step raises the attention score of the bird patch and lowers the others, although nobody told the model which patch shows the bird. This works because the "bird" scores already differ a little. They are learned at the same time, from many bags: patches like this one appear in positive bags and not in negative ones.

**In general**, differentiate $$z$$ with respect to one score $$e_k$$. Using the softmax derivative $$\partial a_j / \partial e_k = a_j (\delta_{jk} - a_k)$$, where $$\delta_{jk}$$ is 1 if $$j = k$$ and 0 otherwise:

$$
\frac{\partial z}{\partial e_k} = \sum_j a_j (\delta_{jk} - a_k)\, h_j = a_k h_k - a_k \sum_j a_j h_j = a_k\, (h_k - z) .
$$

So raising the score of instance $$k$$ moves $$z$$ toward $$h_k$$. If that lowers the loss, the instance gains weight; if it raises the loss, the instance loses weight. An instance that is almost equal to the average $$z$$ changes little either way. The factor $$a_k$$ shows one more thing. Unlike with max pooling, every instance takes part in the training, but one whose weight is already close to 0 learns only slowly.

### The gated variant
For small inputs, $$\tanh$$ is almost a straight line; for example, $$\tanh(0.1) = 0.0997$$. Ilse et al. noted that the scoring network can then learn only simple, nearly linear rules. Their **gated** version adds a second branch with its own weights $$U \in \mathbb{R}^{L \times d}$$. Its outputs go through a sigmoid (written sigm), so they lie between 0 and 1. The sign $$\odot$$ means that the two branches are multiplied number by number:

$$
e_k = w^\top \big( \tanh(V h_k) \odot \operatorname{sigm}(U h_k) \big) .
$$

The second branch works like a gate. Where it is near 0, the number from the first branch is switched off for this instance; where it is near 1, it passes. So the scoring network can learn more complicated rules, and the only extra cost is the one matrix $$U$$. Many later MIL models use gated attention.

### Attention weights as a heatmap
When instances have positions (patches of an image, segments of a video, sentences of a document), we can color each position by the weight $$a_k$$ of its instance. This gives a heatmap that shows which parts counted most, as in Figure 3 below. Figure 2 shows the weights for a simple bag without positions.

In a positive bag, the instances with the largest weights are often the ones that show the object. So the model can point to the object although it was trained only with labels for whole bags. But be careful when reading such a map. A large weight means that the instance had much influence on $$z$$, not that the instance is positive. The model may also use background that tells it a bag is *negative*, or a marking on the image that happens to appear together with the label. So first compare the heatmaps with parts marked by people, on examples that were not used for training ([[Interpretability]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/multiple-instance-learning-mnist-bag-attention.png" alt="A bag of 13 MNIST digit images in two rows: 1, 9, 6, 5, 4, 9, 5 and 7, 9, 2, 0, 5, 9, each with its attention weight printed below. The four images of the digit 9 are outlined in red and have weights between 0.23 and 0.28; every other digit has a weight below 0.0001." width="520" loading="lazy">
<figcaption>Figure 2. Attention weights a<sub>k</sub> for a bag of MNIST images (handwritten digits). A bag is positive if it contains a 9. The model was trained with bag labels only, yet it puts almost all of the weight on the four 9s (red boxes), roughly a quarter each, and next to none on the other digits.
<span class="nb-credit">Source: Ilse, Tomczak &amp; Welling (2018), <a href="https://arxiv.org/abs/1802.04712">Attention-based Deep Multiple Instance Learning</a>, Fig. 4.</span></figcaption>
</figure>

## Beyond independent instances
ABMIL scores each instance on its own. So it cannot use relations between instances, such as "a ball next to a player's foot", or which part of a video comes first. Two later methods, both first developed for whole-slide images, change how the scores are learned or let the instances interact:

- **CLAM** (Lu et al., 2021) keeps attention pooling, but has separate attention weights for each class. It also gives some instances labels of its own. The instances with the largest weights are labelled as examples of the class and those with the smallest weights as not belonging to it, and a small classifier learns to separate them. So the features of single instances are trained too, and not only $$z$$.
- **Transformer aggregators** such as TransMIL run [[Transformer]] layers over the instance embeddings, so each instance can take information from all others before pooling. Full attention compares every instance with every other one. For 46,000 instances that is 46,000² ≈ 2.1 billion comparisons per layer. So these models use faster approximate attention, or work in steps: first combine the patches of each region, then the regions of the whole image.

## Application to whole-slide images
A well-known use of MIL is the classification of whole-slide images (WSIs). Pathologists examine thin pieces of tissue under a microscope to find diseases such as cancer, and the glass slides are now often scanned. This example shows how MIL works when a bag has tens of thousands of instances.

### One label for a gigapixel image
The report for a slide says "invasive carcinoma, present", which means that a cancer growing into the tissue around it was found. Somewhere on that slide there may be a tumour region a few millimetres across, surrounded by healthy tissue, fat and empty glass. The label is true of the *slide*; it says nothing about which part of it is tumour. Experts would need years to outline the tumour exactly on thousands of slides. But the labels for whole slides already exist, because a report is written for every patient.

The image is also far too large for a network. Scanned at 40× magnification, about 0.25 µm per pixel, a 25 mm × 25 mm tissue area is 25,000 µm / 0.25 µm = 100,000 pixels wide and equally high. That is $$100{,}000 \times 100{,}000 = 10^{10}$$ pixels, or 30 GB with 3 bytes per pixel for red, green and blue. A [[Vision Transformer]] cuts an image into patches of 16×16 pixels, one token each. A 224×224 image gives 14 · 14 = 196 tokens, but this slide would give (100,000/16)² ≈ 39 million.

MIL solves both problems: cut the slide into tiles, treat it as a bag of tiles with one label, and learn which tiles matter. The standard assumption fits a question like "is there any tumour on this slide?", because one tumour tile is enough. It does not fit when the answer depends on the whole tissue, for example how aggressive a tumour is or which type it has. Then the pooling must combine many tiles.

### From slide to bag
The usual method has four steps. The slowest one, step 2, runs only once.

1. **Tissue detection and tiling.** Find the tissue on a small version of the slide. Stained tissue is colored and empty glass is nearly white, so a threshold on the color strength is often enough. Then cut the tissue area into non-overlapping tiles, typically 224×224 or 256×256 pixels at 20× or 40×. The 25 mm × 25 mm example gives $$(100{,}000/256)^2 \approx 152{,}600$$ tiles at 40×; if 30% of it is tissue, about 46,000 tiles remain.
2. **Feature extraction with a frozen encoder.** Each tile goes through a pretrained image encoder that outputs an embedding $$h_k \in \mathbb{R}^d$$. **Frozen** means that its weights are not trained any more. Early work used a [[CNN|CNN]] trained on ordinary photos (ImageNet), such as a ResNet-50 without its last layers. Today most people use models pretrained on tissue images. Many are [[Vision Transformer|ViTs]] trained with [[Self-Supervised Learning|self-supervised learning]] on 100 million unlabelled tiles or more, such as UNI, Virchow and Prov-GigaPath. Others, such as CONCH, learn from tissue images with captions, in the style of [[CLIP]].
3. **Caching.** The embeddings are computed once and saved. With $$d = 1024$$ numbers per tile and 2 bytes per number (the format fp16), 46,000 tiles take $$46{,}000 \cdot 1024 \cdot 2 \approx 94$$ million bytes, or 94 MB. The pixels of the whole slide were 30 GB.
4. **Aggregation and classification.** A small trainable MIL network (ABMIL, CLAM or a Transformer aggregator) pools the bag of embeddings into a slide vector $$z$$ and predicts the label.

Why is the encoder frozen? Because training it would take too much computation. Take a ViT-L, a large Vision Transformer with about 300 million parameters. A 224×224 tile gives 197 tokens, the 196 patches and one extra token for the whole tile. For each token, every parameter is used in about one multiplication and one addition. So one tile costs roughly $$2 \cdot 3 \times 10^8 \cdot 197 \approx 1.2 \times 10^{11}$$ operations, and a slide with 46,000 tiles about $$5 \times 10^{15}$$.

Doing this once per slide is possible. To train the encoder, we would have to do it in every epoch for thousands of slides, and compute the gradients as well. The intermediate results of 46,000 tiles, which the gradients need, would also not fit into the memory of a GPU.

With saved embeddings, only the small MIL network is trained. That is fast on a single GPU, usually with one bag per training step. The disadvantage is that the embeddings are not adapted to the task. If the encoder misses something important, the MIL network cannot bring it back. So the choice of the pretrained encoder matters a lot. The same method works for other large bags, such as long videos.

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
<figcaption>Figure 3. Attention-based MIL on a whole-slide image. Tissue tiles form the bag; a frozen encoder turns each tile into a feature vector once; an attention module scores every tile, pools the features into one slide vector z with softmax weights, and a classifier predicts the slide label. The same weights, drawn as colors on the tiles, show which tiles counted most (the dark spot here is made up).</figcaption>
</figure>

### Uses and evaluation
Since the labels come from existing reports, such models can be trained on thousands of slides without outlining anything. They are used to find tumours, to tell their type and how aggressive they are, to predict changes in the genes of the tumour from how the tissue looks, and to predict how long patients survive. For survival, the cross-entropy is replaced by a loss made for times until an event.

So far only the tile encoder was pretrained. **Slide-level foundation models** also pretrain the MIL network, on many unlabelled slides, so that $$z$$ is useful for many tasks. The vector $$z$$ can also be turned into a few tokens and given to a language model, which then writes a report or answers questions about the slide ([[Vision-Language Models]]).

Three things matter when measuring how good a MIL model is:

- **Metrics.** Often one class is much more common than the other. If 95% of the bags are negative, a model that always says "negative" has an accuracy of 95%. So also report the balanced accuracy, which averages the accuracies of the two classes (here 50%), and the AUC, the probability that a positive bag gets a higher score than a negative one ([[Evaluation Metrics]]). Add confidence intervals, because with only a few hundred test bags these numbers are uncertain.
- **Split by the source of the bags.** A patient often has several slides (and every slide has thousands of tiles), just as a user uploads many photos or a camera records many clips. Split train, validation and test by that source (here **by patient**), never by tile or slide, otherwise the test set contains images that are almost the same as training images, and the measured accuracy is too high ([[Train, Validation and Test Sets]]). The same holds for the folds of a cross-validation.
- **Site and device effects.** The colors of the stain, the scanner and the preparation of the tissue differ between laboratories. Suppose most positive slides come from one hospital. Then the model can learn to recognize the colors of that hospital and not the disease ([[Distribution Shift]]). Test on an external set from another site, not only on a random split of the training data.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A bag has instance scores $$s = (0.2, 0.2, 0.8)$$ and attention logits $$e = (0, 0, \ln 4)$$. Compute the max-pooled, mean-pooled and attention-pooled scores (linear head).</summary>

Max gives $$0.8$$ and mean gives $$1.2/3 = 0.4$$. For the attention weights, take the exponentials of $$e$$: $$e^0 = 1$$ twice and $$e^{\ln 4} = 4$$. Dividing by their sum 6 gives the weights, so $$a = (1/6, 1/6, 2/3)$$, and the attention-pooled score is $$0.2/6 + 0.2/6 + 0.8 \cdot 2/3 = 0.067 + 0.533 = 0.6$$: between the mean and the max, closer to the max.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why must the bag-level function give the same output when the instances are shuffled, and why does attention pooling satisfy this?</summary>

The instances of a bag have no natural order: reading the patches of an image row by row or column by column must not change the prediction. Attention pooling is a sum $$\sum_k a_k h_k$$, and each score $$e_k$$ depends only on that instance's own embedding, so shuffling the instances shuffles the terms of the sum and nothing else (see [Pooling must ignore order](#pooling-must-ignore-order)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An ABMIL model puts high attention on a few instances of a bag. Can you conclude that those instances are positive?</summary>

No. High attention means that the instance had much influence on the vector $$z$$, not that it is positive. The model may use background that tells it a bag is negative, or a marking that happens to appear together with the label. First compare the weights with instances that people have labelled, on bags not used for training (see [Attention weights as a heatmap](#attention-weights-as-a-heatmap)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In a bag of 101 instances, 100 get attention score 0. What score must the one informative instance get to receive half of the weight, and how does that compare with a bag of 5?</summary>

The 100 others have $$e^0 = 1$$ each, together 100. To get half of the weight, the informative instance needs as much as all of them together: $$e^{e_{\text{pos}}} = 100$$, so $$e_{\text{pos}} = \ln 100 \approx 4.6$$. In a bag of 5 the same condition is $$e^{e_{\text{pos}}} = 4$$, a gap of only $$\ln 4 \approx 1.4$$. The required gap grows like $$\log K$$, which is why large bags with few informative instances are harder.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train MIL on video clips labelled for an event, with several clips from each camera. How should you split the data into train and test sets?</summary>

Split by camera, the source of the bags, not by clip or segment. Clips from the same camera have the same background and light. After a random split, the test set would contain clips that look almost like training clips, and the test score would be too high ([[Train, Validation and Test Sets]]). Cross-validation folds must follow the same grouping.

</details>

## Learn more
- Dietterich, Lathrop and Lozano-Pérez, "Solving the multiple instance problem with axis-parallel rectangles" (Artificial Intelligence, 1997): the original MIL formulation, on drug-activity prediction.
- [Ilse, Tomczak and Welling, Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712): the MIL formulation, permutation-invariant pooling, and the attention and gated-attention operators.
- [Chen et al., SimCLR](https://arxiv.org/abs/2002.05709): the kind of self-supervised recipe used to pre-train instance encoders, such as tile encoders for whole-slide images, on unlabelled data.
- [Dive into Deep Learning](https://d2l.ai/): section "Queries, Keys, and Values" of the Attention chapter, for attention as a learned weighted average.
