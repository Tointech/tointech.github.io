---
title: Contrastive Learning
updated: 2027-01-01
order: 2
tags: [self-supervised, representation-learning]
aliases: [InfoNCE, SimCLR]
parents: [Loss Functions]
---
> **Why it matters.** Labels are expensive (an expert may need minutes per image), but unlabelled images are nearly free. Contrastive learning trains an encoder with no labels at all: make two views of the same image land close together in embedding space and views of different images land far apart. The loss behind it, InfoNCE, is just softmax cross-entropy over similarities, and the same loss trains [[CLIP]], dense retrievers and many self-supervised image encoders.

**Builds on:** [[Loss Functions]] · [[Cosine Similarity]] · [[Softmax]] · [[Cross-Entropy and KL Divergence]] · [[Embeddings]] · [[Mutual Information]] · [[Vision Transformer]]<br>**Leads to:** [[CLIP]] · [[Vision-Language Models]] · [[Self-Supervised Learning]] · [[Multiple Instance Learning]] · [[Retrieval-Augmented Generation]] · [[Collective Communication]]
{: .nb-path}

## Positives and negatives
Show someone two photos: a dog cropped tightly, and the same dog zoomed out with the colours shifted. They instantly say "same dog", because they ignore crop and colour and look at what matters. Contrastive learning turns this into a game for the network: in a batch of augmented images, **find the partner of each view among all the others**. To win, the encoder has to keep what survives augmentation (shape, texture, object identity) and discard what does not (exact crop, colour cast).

The partner is the **positive**; every other image in the batch is a **negative**. Pulling positives together alone would collapse everything to one point; the negatives are what keep the embedding space spread out.

## InfoNCE is softmax classification
An encoder $$f$$ (a ResNet or a [[ViT]]) gives a representation $$h = f(x)$$; a small MLP projection head $$g$$ gives $$z = g(h)$$, normalized to unit length. Similarity is cosine similarity, $$\mathrm{sim}(u, v) = u^\top v / (\lVert u \rVert \lVert v \rVert)$$.

**InfoNCE as classification.** Take an anchor $$q$$, its positive $$k^+$$ and $$K$$ negatives $$k_1, \dots, k_K$$. Turn similarities into logits with a **temperature** $$\tau$$, $$s_k = \mathrm{sim}(q, k)/\tau$$, and ask: "which of the $$K+1$$ candidates is the positive?" That is a $$(K+1)$$-way classification problem, so use [[Softmax]] plus [[Cross-Entropy]] with the positive as the correct class:

$$
\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\mathrm{sim}(q, k^+)/\tau)}{\exp(\mathrm{sim}(q, k^+)/\tau) + \sum_{i=1}^{K} \exp(\mathrm{sim}(q, k_i)/\tau)} .
$$

Its gradient is the familiar softmax one, "predicted minus true", divided by $$\tau$$:

$$
\frac{\partial \mathcal{L}}{\partial\, \mathrm{sim}(q, k)} = \frac{p_k - \mathbb{1}[k = k^+]}{\tau}, \qquad p_k = \mathrm{softmax}(s)_k .
$$

So each negative is pushed away in proportion to the probability it steals: **hard negatives** (similar but wrong) get most of the gradient.

## A three-image batch by hand
Three images (dog, cat, tiger), two views each. Rows are view 1, columns view 2; the diagonal holds the positives. Cosine similarities:

$$
S = \begin{pmatrix} 0.9 & 0.2 & 0.1 \\ 0.3 & 0.8 & 0.4 \\ 0.0 & 0.5 & 0.7 \end{pmatrix}, \qquad \tau = 0.5 \;\Rightarrow\; S/\tau = \begin{pmatrix} 1.8 & 0.4 & 0.2 \\ 0.6 & 1.6 & 0.8 \\ 0.0 & 1.0 & 1.4 \end{pmatrix} .
$$

(For simplicity the negatives are only the other images' view 2, as in [[CLIP]]; full SimCLR would also use the same-view negatives.)

1. **Exponentiate each row.** dog: $$(6.050, 1.492, 1.221)$$, sum 8.763. cat: $$(1.822, 4.953, 2.226)$$, sum 9.001. tiger: $$(1.000, 2.718, 4.055)$$, sum 7.774.
2. **Softmax.** dog: $$(0.690, 0.170, 0.139)$$; cat: $$(0.202, 0.550, 0.247)$$; tiger: $$(0.129, 0.350, 0.522)$$.
3. **Loss per row** $$= -\log p_{\text{positive}}$$: dog $$-\log 0.690 = 0.371$$, cat $$0.597$$, tiger $$0.651$$. Mean $$\mathcal{L} = 0.540$$, well below the chance value $$\log 3 = 1.099$$.
4. **Gradient for the cat row** with respect to its similarities, $$(p - e_{\text{cat}})/\tau = (0.405, -0.899, 0.495)$$: raise cat–cat, and push hardest against the tiger view (0.495), the most confusable negative.

## Temperature
Cosines lie between −1 and 1, and softmax needs larger gaps than that to be confident. Take the best possible case: the positive has cosine 1 and all 255 negatives have cosine 0. Without a temperature ($$\tau = 1$$) the positive gets

$$
p^+ = \frac{e^{1}}{e^{1} + 255 \cdot e^{0}} = 0.01 .
$$

The encoder has done everything right and the loss is still large. Dividing the cosines by $$\tau = 0.1$$ first turns the logits into 10 and 0, and the positive gets $$p^+ = 0.99$$.

**A small $$\tau$$ also decides who gets pushed.** It sharpens the softmax, so the gradient concentrates on the hardest negatives. In the worked example, the same $$S$$ with $$\tau = 0.1$$ gives row losses $$(0.001, 0.025, 0.128)$$, mean 0.051: only the tiger row, where the cat view scores 0.5, still contributes much. With $$\tau = 1$$ the mean is 0.776, and even the easy dog row keeps a loss of 0.666.

**Too small is bad too.** Training becomes unstable and pushes genuinely similar images too far apart. SimCLR found that values around 0.1 to 0.5 work well; [[CLIP]] learns $$\tau$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="contrastive" data-config='{"rows":["dog","cat","tiger"],"cols":["dog","cat","tiger"],"sim":[[0.9,0.2,0.1],[0.3,0.8,0.4],[0.0,0.5,0.7]],"temperature":0.5,"title_rows":"view 1","title_cols":"view 2"}'></div>
<figcaption>Try it: the worked example as a widget. Slide the temperature from 0.5 down to 0.1 and watch the dog and cat rows become near one-hot while the tiger row, with its hard negative, keeps most of the loss.</figcaption>
</figure>

## InfoNCE bounds mutual information
The name has two parts. **NCE** is noise-contrastive estimation, an older way to fit a model: train it to tell real data from noise samples. Here the negatives play the noise. **Info** stands for [[Mutual Information]], which measures how much knowing one view tells you about the other. A low loss guarantees that the two views share at least a certain amount of it.

Take an anchor with 255 negatives. An encoder that knows nothing gives all 256 candidates the same similarity, and its loss is $$\log 256 = 5.55$$. (With the natural logarithm the unit is called a nat.) Suppose training brings the loss down to 2.0. The encoder now finds the partner much better than by guessing, which is possible only if the two views carry common information. Van den Oord et al. showed how much there must be: at least the drop in the loss, here $$5.55 - 2.0 = 3.55$$ nats. In general, with $$K$$ negatives,

$$
I(q; k^+) \ge \log(K+1) - \mathcal{L}_{\text{InfoNCE}} .
$$

So minimizing the loss raises a lower bound on the mutual information between the two views. The loss cannot go below 0, so the bound can never exceed $$\log(K+1)$$; more negatives allow a higher bound.

## Why more negatives help
There are two reasons.

**The task is harder and teaches more.** Finding the partner among 256 candidates is easier than among 16,383, the number for SimCLR's batch of 8192 images ($$K = 2N - 2 = 16{,}382$$ negatives). The chance loss $$\log(K+1)$$, which is also the cap on the mutual-information bound, rises from 5.55 nats to 9.70 nats.

**Hard negatives are rare.** The gradient comes mostly from negatives that look like the anchor. Suppose 1 image in 1,000 is a real confuser for a given anchor. A batch with 255 negatives then contains 0.26 of them on average, so most anchors have none. A batch with 16,382 negatives contains about 16. A small batch is mostly easy negatives with near-zero gradient.

The price is memory: the encoder activations of the whole batch must be kept for the backward pass. This is why MoCo ([below](#methods-after-simclr)) keeps a queue of old embeddings instead.

<figure class="nb-fig">
<img src="/assets/img/notebook/contrastive-learning-batch-size.png" alt="Grouped bar chart of top-1 accuracy (50 to 70 percent) against training epochs from 100 to 1000, with six bars per group for batch sizes 256 to 8192. At 100 epochs accuracy rises from about 57.5 for batch 256 to about 64.8 for batch 8192; at 1000 epochs all batch sizes lie between about 67 and 69." width="560" loading="lazy">
<figcaption>Figure 1. Batch size in SimCLR: linear-evaluation top-1 accuracy on ImageNet (ResNet-50) for batch sizes 256 to 8192 and 100 to 1000 training epochs. Larger batches, with more negatives per anchor, help most when training is short (about 57.5% against 64.8% at 100 epochs); with longer training the gap narrows, since more epochs also show each image more negatives.
<span class="nb-credit">Source: Chen et al. (2020), <a href="https://arxiv.org/abs/2002.05709">A Simple Framework for Contrastive Learning of Visual Representations</a>, Fig. 9.</span></figcaption>
</figure>

A consequence: do not compare losses across batch sizes or temperatures. The chance level $$\log(K+1)$$ moves with $$K$$; compare linear-probe accuracy instead.

Large-batch training across GPUs must gather embeddings from every device so that each anchor sees all negatives ([[Collective Communication]]).

## The SimCLR recipe
**NT-Xent.** In SimCLR, a batch of $$N$$ images gives $$2N$$ augmented views. For a positive pair $$(i, j)$$ all other $$2N - 2$$ views are negatives:

$$
\ell_{i,j} = -\log \frac{\exp(\mathrm{sim}(z_i, z_j)/\tau)}{\sum_{k=1}^{2N} \mathbb{1}[k \ne i]\, \exp(\mathrm{sim}(z_i, z_k)/\tau)}, \qquad \mathcal{L} = \frac{1}{2N} \sum_{\text{pairs}} \big(\ell_{i,j} + \ell_{j,i}\big) .
$$

<figure class="nb-fig">
<svg viewBox="0 0 620 220" width="620" role="img" aria-label="SimCLR: one image, two random augmentations, shared encoder f and projection g, the two outputs are pulled together">
<rect class="fm" x="20" y="90" width="60" height="40"/><text class="t tc" x="50" y="115">x</text>
<line class="ax" x1="80" y1="100" x2="128" y2="55"/><path class="ax" d="M120,56 L128,55 L125,63"/>
<line class="ax" x1="80" y1="120" x2="128" y2="165"/><path class="ax" d="M125,157 L128,165 L120,164"/>
<text class="ts" x="76" y="70">t ~ T</text><text class="ts" x="76" y="160">t′ ~ T</text>
<rect class="cm" x="132" y="35" width="70" height="40"/><text class="t tc" x="167" y="60">view x̃ᵢ</text>
<rect class="cm" x="132" y="145" width="70" height="40"/><text class="t tc" x="167" y="170">view x̃ⱼ</text>
<line class="ax" x1="202" y1="55" x2="234" y2="55"/><path class="ax" d="M227,51 L234,55 L227,59"/>
<line class="ax" x1="202" y1="165" x2="234" y2="165"/><path class="ax" d="M227,161 L234,165 L227,169"/>
<rect class="fm" x="238" y="35" width="70" height="40"/><text class="t tc" x="273" y="60">f (enc.)</text>
<rect class="fm" x="238" y="145" width="70" height="40"/><text class="t tc" x="273" y="170">f (enc.)</text>
<text class="ts tc" x="273" y="113">shared weights</text>
<line class="ax" x1="308" y1="55" x2="350" y2="55"/><path class="ax" d="M343,51 L350,55 L343,59"/><text class="ts tc" x="328" y="48">hᵢ</text>
<line class="ax" x1="308" y1="165" x2="350" y2="165"/><path class="ax" d="M343,161 L350,165 L343,169"/><text class="ts tc" x="328" y="158">hⱼ</text>
<rect class="fm" x="354" y="35" width="70" height="40"/><text class="t tc" x="389" y="60">g (head)</text>
<rect class="fm" x="354" y="145" width="70" height="40"/><text class="t tc" x="389" y="170">g (head)</text>
<line class="ax" x1="424" y1="55" x2="456" y2="55"/><path class="ax" d="M449,51 L456,55 L449,59"/>
<line class="ax" x1="424" y1="165" x2="456" y2="165"/><path class="ax" d="M449,161 L456,165 L449,169"/>
<circle class="f1" cx="466" cy="55" r="6"/><text class="t" x="478" y="60">zᵢ</text>
<circle class="f1" cx="466" cy="165" r="6"/><text class="t" x="478" y="170">zⱼ</text>
<line class="c3 thick" x1="466" y1="66" x2="466" y2="154"/>
<path class="c3 thick" d="M461,74 L466,66 L471,74 M461,146 L466,154 L471,146"/>
<text class="ts" x="478" y="104">pull together</text><text class="ts" x="478" y="119">(positive pair)</text>
<text class="ts" x="20" y="210">Every other view in the batch is a negative: push zᵢ away from those 2N − 2 points.</text>
</svg>
<figcaption>Figure 2. The SimCLR recipe. Two random augmentations of the same image go through the same encoder f and projection head g; the loss pulls the two outputs together and pushes them away from all other views in the batch. After training, g is discarded and h = f(x) is the representation.</figcaption>
</figure>

**What makes SimCLR work.** (1) Strong augmentations: random resized crop with flip, colour jitter, random grayscale, Gaussian blur; *crop plus colour distortion* is the crucial pair, since without colour distortion the views can be matched by colour histogram alone. (2) The nonlinear projection head: the loss is applied to $$z$$, but $$h$$ (before the head) is the better representation for downstream tasks, so the head is thrown away. (3) Many negatives: batches of thousands of images (up to 8192 in the paper). Quality is measured with a **linear probe**: freeze $$f$$, train only a linear classifier on top.

<figure class="nb-fig">
<img src="/assets/img/notebook/contrastive-learning-augmentations.jpg" alt="Ten versions of one photo of a dog on grass: (a) original, (b) crop and resize, (c) crop, resize and flip, (d) colour dropped to grayscale, (e) colour jitter, (f) rotation, (g) cutout with a grey square, (h) Gaussian noise, (i) Gaussian blur, (j) Sobel edge filtering." width="640" loading="lazy">
<figcaption>Figure 3. The augmentation operators studied for SimCLR, applied to one image. Two random draws from such a family give the two views of a positive pair, which the encoder must map close together, so whatever the augmentations change (position, scale, colour) is what the representation learns to ignore. The final recipe uses only crop with flip and resize, colour distortion and blur.
<span class="nb-credit">Source: Chen et al. (2020), <a href="https://arxiv.org/abs/2002.05709">A Simple Framework for Contrastive Learning of Visual Representations</a>, Fig. 4. Original photo by Von.grzanka, CC BY.</span></figcaption>
</figure>

So do not use the projection output downstream: $$z$$ is tuned to be invariant to the augmentations and loses information; use $$h$$.

## Shortcuts and false negatives
- **False negatives.** Two different images of the same class (or two nearly identical frames of a video) are still treated as negatives and pushed apart; this is common in data where many samples look alike, such as video frames, satellite images or medical scans.
- **Shortcuts.** If a cheap cue identifies the partner (colour histogram, a camera watermark, batch-norm statistics leaking within a device), the network learns the cue instead of content. SimCLR uses colour distortion and batch norm synchronized across devices for this reason.

## Methods after SimCLR
Other families keep the idea but change the negatives. MoCo keeps a queue of past embeddings from a slowly updated encoder instead of a huge batch. BYOL and DINO drop negatives altogether: a student network learns to match the output of a teacher, which is a slowly moving average of the student itself. The slow teacher alone does not prevent collapse. BYOL also needs a small extra predictor on the student, and DINO centres and sharpens the teacher's output ([[Self-Supervised Learning]] shows why). DINOv2 (2023) and DINOv3 (2025), common choices today for a frozen image encoder, build on this last family.

<figure class="nb-fig">
<img src="/assets/img/notebook/contrastive-learning-moco.svg" alt="Diagram: x-query goes through an encoder to q; keys x0, x1, x2 and more go through a momentum encoder to k0, k1, k2 held in a queue; q and the keys meet in a similarity that feeds a contrastive loss." width="320" loading="lazy">
<figcaption>Figure 4. MoCo. The query (one view of an image) passes through the encoder being trained. The keys, its positive partner and many negatives, come from a momentum encoder, a slowly updated moving average of the query encoder that receives no gradient, and are kept in a queue spanning many past batches. The queue gives many negatives without a huge batch, and the slow encoder keeps the queued keys comparable.
<span class="nb-credit">Source: He et al. (2019), <a href="https://arxiv.org/abs/1911.05722">Momentum Contrast for Unsupervised Visual Representation Learning</a>, Fig. 1.</span></figcaption>
</figure>

## Contrastive encoders in later chapters
- [[CLIP]] is InfoNCE where the two "views" are an image and its caption, applied in both directions.
- [[Vision-Language Models]] usually start from a contrastively trained image encoder.
- [[Multiple Instance Learning]] needs an embedding for every instance; when the instances are patches of very large images, self-supervised encoders trained on millions of unlabelled patches from the same domain (contrastive or teacher–student) usually beat ImageNet features.
- [[Retrieval-Augmented Generation]] retrievers are trained the same way: a question and its relevant passage are the positive pair, the other passages in the batch are negatives.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">An anchor has cosine 0.8 with its positive and 0.4 and 0.0 with two negatives. With $$\tau = 0.5$$, what is its InfoNCE loss, and which negative is pushed harder?</summary>

The logits are $$(1.6, 0.8, 0.0)$$, with exponentials $$4.953 + 2.226 + 1.000 = 8.179$$. So $$p^+ = 0.606$$ and $$\mathcal{L} = -\log 0.606 = 0.50$$. The negatives get probabilities 0.272 and 0.122, so the 0.4 negative receives more than twice the push (gradient $$0.544$$ against $$0.245$$).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can't a contrastive method simply pull the two views of each image together and leave out the negatives?</summary>

Because the encoder could then map every image to the same point: all positive pairs would match perfectly and the representation would carry no information. The negatives in the denominator of InfoNCE are what keep different images apart and the embedding space spread out. Methods without negatives need other mechanisms to avoid this collapse: a slowly moving teacher together with a predictor on the student (BYOL), or with centring and sharpening of the teacher's output (DINO).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Run A, with 255 negatives per anchor, ends at loss 2.0; run B, with 16,382 negatives, ends at 3.0. Is A's encoder better?</summary>

You cannot tell from the losses. The chance level $$\log(K+1)$$ is 5.55 nats for A and 9.70 nats for B, so B is solving a harder task. Compare the encoders with a linear probe on a labelled task instead (see [Why more negatives help](#why-more-negatives-help)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After SimCLR training, which vector should you feed to a downstream classifier: the projection output $$z$$ or the encoder output $$h$$?</summary>

$$h = f(x)$$. The loss makes $$z$$ invariant to the augmentations, so it throws away information (such as colour or orientation) that a downstream task may need; the projection head $$g$$ is discarded after training.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train SimCLR with random crops as the only augmentation. What shortcut is the encoder likely to find?</summary>

Two crops of the same photo share its colour distribution, so the encoder can find the partner by comparing colour histograms instead of learning shapes and objects. This is why SimCLR pairs cropping with colour distortion (see [Shortcuts and false negatives](#shortcuts-and-false-negatives)).

</details>

## Learn more
- [Chen et al., A Simple Framework for Contrastive Learning (SimCLR)](https://arxiv.org/abs/2002.05709): Figure 2 and Section 2.1 for the framework and NT-Xent; the augmentation and projection-head ablations are the best part.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2021-05-31-contrastive/): the post "Contrastive Representation Learning" surveys the losses (triplet, NCE, InfoNCE) and methods (SimCLR, MoCo, BYOL, CLIP).
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): Book 1, the chapter on learning with fewer labelled examples (self-supervised and contrastive learning).
- [CS231n](https://cs231n.github.io/): the lecture on self-supervised learning (pretext tasks, contrastive methods).
