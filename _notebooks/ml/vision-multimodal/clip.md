---
title: CLIP
updated: 2027-01-01
order: 3
tags: [multimodal, vision]
aliases: [Contrastive Language-Image Pretraining, Zero-Shot Classification, SigLIP]
---
> **Why it matters.** A supervised classifier only knows the 1,000 classes it was trained on. CLIP learns from 400 million image–caption pairs scraped from the web, putting images and text into one shared embedding space. Afterwards you can classify into *any* set of classes by writing them as sentences, retrieve images with text queries, and reuse its image encoder as the eyes of [[Vision-Language Models]].

**Builds on:** [[Contrastive Learning]] · [[Vision Transformer]] · [[Transformer]] · [[Embeddings]] · [[Cosine Similarity]] · [[Softmax]] · [[Tokenization]]<br>**Leads to:** [[Vision-Language Models]] · [[Retrieval-Augmented Generation]] · [[Multiple Instance Learning]] · [[Transfer Learning]]
{: .nb-path}

## Learning from captions
Captions on the web are noisy but free labels: a photo posted with "my golden retriever catching a frisbee" says a lot about what is in it. Instead of predicting the caption word by word (slow to learn), CLIP plays a matching game. Take a batch of $$N$$ images and their $$N$$ captions, shuffle the captions, and ask the model to put them back: which caption belongs to which image? This is [[Contrastive Learning]] where the two "views" of a thing are a picture and a sentence.

<figure class="nb-fig">
<img src="/assets/img/notebook/clip-contrastive-efficiency.svg" alt="Line plot of zero-shot ImageNet accuracy (0 to 40 percent) against number of images processed (2M to 400M). The bag-of-words contrastive (CLIP) curve rises fastest to about 41 percent, bag-of-words prediction reaches about 27, and a Transformer language model about 16. Arrows mark a 3x efficiency gap between the lower two curves and a 4x gap between prediction and contrastive." width="480" loading="lazy">
<figcaption>Figure 1. Why matching beats generating. Zero-shot ImageNet accuracy against images seen, for three objectives on the same data: a Transformer that predicts the caption word by word (blue), a model that predicts the caption's bag of words (orange), and contrastive matching (green). Dropping word order makes learning 3× more data-efficient, and matching instead of predicting gains another 4×.
<span class="nb-credit">Source: Radford et al. (2021), <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, Fig. 2.</span></figcaption>
</figure>

## Two encoders, one space
An image encoder $$f_I$$ (a ResNet or a [[ViT]]) and a text encoder $$f_T$$ (a [[Transformer]]; its output at the end-of-text token summarizes the caption). Linear maps $$W_I, W_T$$ project both into a shared $$d$$-dimensional space, followed by L2 normalization:

$$
u_i = \frac{W_I f_I(x_i)}{\lVert W_I f_I(x_i) \rVert}, \qquad v_j = \frac{W_T f_T(t_j)}{\lVert W_T f_T(t_j) \rVert}, \qquad \ell_{ij} = \frac{u_i^\top v_j}{\tau} .
$$

$$u_i^\top v_j$$ is the [[Cosine Similarity]] of image $$i$$ and caption $$j$$; the $$N \times N$$ matrix of logits has the true pairs on its diagonal.

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="CLIP: N captions through a text encoder and N images through an image encoder give an N by N similarity matrix whose diagonal holds the true pairs">
<text class="t" x="20" y="34">N captions</text>
<line class="ax" x1="92" y1="30" x2="116" y2="30"/><path class="ax" d="M109,26 L116,30 L109,34"/>
<rect class="fm" x="120" y="12" width="140" height="36"/><text class="t tc" x="190" y="35">text encoder</text>
<path class="ax" d="M260,30 H405 V64"/><path class="ax" d="M401,57 L405,64 L409,57"/>
<text class="t" x="20" y="164">N images</text>
<line class="ax" x1="86" y1="160" x2="116" y2="160"/><path class="ax" d="M109,156 L116,160 L109,164"/>
<rect class="fm" x="120" y="142" width="140" height="36"/><text class="t tc" x="190" y="165">image encoder</text>
<line class="ax" x1="260" y1="160" x2="286" y2="160"/><path class="ax" d="M279,156 L286,160 L279,164"/>
<text class="t tc" x="355" y="80">T₁</text><text class="t tc" x="405" y="80">T₂</text><text class="t tc" x="455" y="80">T₃</text>
<text class="t tc" x="306" y="114">I₁</text><text class="t tc" x="306" y="164">I₂</text><text class="t tc" x="306" y="214">I₃</text>
<rect class="f3" x="330" y="88" width="50" height="50" fill-opacity="0.5"/><rect class="fm" x="380" y="88" width="50" height="50"/><rect class="fm" x="430" y="88" width="50" height="50"/>
<rect class="fm" x="330" y="138" width="50" height="50"/><rect class="f3" x="380" y="138" width="50" height="50" fill-opacity="0.5"/><rect class="fm" x="430" y="138" width="50" height="50"/>
<rect class="fm" x="330" y="188" width="50" height="50"/><rect class="fm" x="380" y="188" width="50" height="50"/><rect class="f3" x="430" y="188" width="50" height="50" fill-opacity="0.5"/>
<path class="cm" d="M330,88 H480 V238 H330 Z M380,88 V238 M430,88 V238 M330,138 H480 M330,188 H480"/>
<text class="ts tc" x="355" y="117">I₁·T₁</text><text class="ts tc" x="405" y="117">I₁·T₂</text><text class="ts tc" x="455" y="117">I₁·T₃</text>
<text class="ts tc" x="355" y="167">I₂·T₁</text><text class="ts tc" x="405" y="167">I₂·T₂</text><text class="ts tc" x="455" y="167">I₂·T₃</text>
<text class="ts tc" x="355" y="217">I₃·T₁</text><text class="ts tc" x="405" y="217">I₃·T₂</text><text class="ts tc" x="455" y="217">I₃·T₃</text>
<text class="ts" x="495" y="110">green = true pairs</text>
<text class="ts" x="495" y="140">rows: image → text</text>
<text class="ts" x="495" y="160">columns: text → image</text>
<text class="ts" x="495" y="190">loss = mean of both</text>
<text class="ts" x="495" y="205">cross-entropies</text>
</svg>
<figcaption>Figure 2. CLIP training. Both encoders map into one space; the N × N matrix of cosine similarities (divided by τ) is classified along rows and along columns, with the diagonal as the correct answer. Every off-diagonal cell is a negative.</figcaption>
</figure>

## Symmetric InfoNCE
Classify the right caption for each image (softmax over a row) *and* the right image for each caption (softmax over a column), and average:

$$
\mathcal{L} = \frac{1}{2N} \sum_{i=1}^{N} \left[ -\log \frac{e^{\ell_{ii}}}{\sum_{j} e^{\ell_{ij}}} \;-\; \log \frac{e^{\ell_{ii}}}{\sum_{j} e^{\ell_{ji}}} \right] .
$$

In code this is two cross-entropy calls on the same logit matrix with labels $$0, 1, \dots, N-1$$, once along rows and once along columns.

## The learned temperature
CLIP's cosines are small and close together. The dog photo in the example below has cosine 0.32 with its own caption and 0.18 and 0.12 with the two wrong ones. Put these straight into a softmax and the probabilities are 0.37, 0.32 and 0.30, almost a three-way tie. Divide by $$\tau = 0.05$$ first and the same cosines give 0.93, 0.06 and 0.02. The temperature decides how much a small difference in cosine counts.

CLIP does not fix this number by hand. $$\tau$$ is a trainable parameter, initialized at 0.07. The model stores its logarithm, so that $$\tau$$ always stays positive, and clips it so that $$1/\tau \le 100$$. Trained CLIP models sit at that limit, so their logits are cosines times 100.

## Three image–caption pairs by hand
Three images (dog, cat, tiger) and their captions ("a dog catching a frisbee", "a cat asleep on a sofa", "a tiger in tall grass"). Typical CLIP cosines are small, around 0.1 to 0.35. With $$\tau = 0.05$$ the logits are $$20 \times$$ the cosines:

$$
S = \begin{pmatrix} 0.32 & 0.18 & 0.12 \\ 0.20 & 0.30 & 0.15 \\ 0.10 & 0.24 & 0.28 \end{pmatrix} \;\Rightarrow\; \frac{S}{\tau} = \begin{pmatrix} 6.4 & 3.6 & 2.4 \\ 4.0 & 6.0 & 3.0 \\ 2.0 & 4.8 & 5.6 \end{pmatrix} .
$$

1. **Image → text (rows).** Row softmaxes put $$0.927$$, $$0.844$$, $$0.677$$ on the diagonal. Losses $$-\log p$$: $$0.076, 0.170, 0.390$$; mean $$0.212$$. The tiger image is hardest: the cat caption takes 0.304 of its probability.
2. **Text → image (columns).** Column 1: $$e^{6.4} = 601.8$$ out of $$601.8 + 54.6 + 7.4 = 663.8$$, so $$p = 0.907$$. The diagonal probabilities are $$0.907, 0.718, 0.897$$; losses $$0.098, 0.331, 0.109$$; mean $$0.179$$. Here the cat caption is hardest, because the tiger image also matches it.
3. **Symmetric loss:** $$(0.212 + 0.179)/2 = 0.196$$, against $$\log 3 = 1.099$$ at chance.

<figure class="nb-fig">
<div class="nb-widget" data-widget="contrastive" data-config='{"rows":["dog photo","cat photo","tiger photo","car photo"],"cols":["a dog catching a frisbee","a cat asleep on a sofa","a tiger in tall grass","a red car on a street"],"sim":[[0.32,0.18,0.12,0.08],[0.20,0.30,0.15,0.09],[0.10,0.24,0.28,0.07],[0.06,0.08,0.05,0.29]],"temperature":0.05,"title_rows":"images","title_cols":"captions"}'></div>
<figcaption>Try it: the worked example plus a car. Click the tiger row to see the cat caption compete. Lower the temperature to 0.01 (trained CLIP) and every row becomes near one-hot; raise it to 0.07 (CLIP at initialization) and the loss climbs toward chance.</figcaption>
</figure>

## Training at web scale
The original model used 400M pairs, a batch of 32,768 (so each image sees 32,767 negative captions), and a 63M-parameter text Transformer with a BPE vocabulary of about 49k tokens and a maximum of 76 tokens per caption (the released code has 77 positions, start and end tokens included). The best image encoder was a ViT-L/14 at 336 pixels.

The batch size is part of the method, not just an efficiency choice. The loss depends on the negatives: training with a batch of 256 instead of 32k gives a much easier, less informative task (the numbers are in [[Contrastive Learning]]). A different loss, [SigLIP](#siglip) below, gets by with smaller batches.

## Zero-shot classification
Once images and sentences share a space, a class name is just another sentence. To recognize a dog, embed "a photo of a dog", "a photo of a cat", ... and pick the caption closest to the image. No training images of those classes are needed: **zero-shot classification**.

Concretely, for classes $$c = 1, \dots, C$$ embed a prompt such as "a photo of a {class}." to get $$v_c$$; then

$$
p(y = c \mid x) = \frac{\exp(u^\top v_c / \tau)}{\sum_{c'=1}^{C} \exp(u^\top v_{c'} / \tau)} .
$$

This is exactly a linear [[Softmax]] classifier whose weight vectors are written by the text encoder. Averaging the embeddings of several templates ("a photo of a {class}.", "a blurry photo of a {class}.", ...) is called prompt ensembling and adds a few points of accuracy. Zero-shot CLIP ViT-L/14@336 reached 76.2% top-1 on ImageNet, matching a ResNet-50 trained on the 1.28M labelled ImageNet images, without using any of them.

<figure class="nb-fig">
<img src="/assets/img/notebook/clip-zero-shot-overview.png" alt="Three-part diagram. (1) Contrastive pre-training: a text encoder and an image encoder produce vectors T1 to TN and I1 to IN, forming an N by N grid of dot products with the diagonal highlighted. (2) Create dataset classifier from label text: class names such as plane, car, dog and bird are inserted into 'A photo of a {object}.' and embedded by the text encoder into T1 to TN. (3) Use for zero-shot prediction: an image of a dog is embedded into I1, compared with every T, and the highest score selects 'A photo of a dog.'" width="680" loading="lazy">
<figcaption>Figure 3. The method from training to prediction. (1) Contrastive pre-training, as in Figure 2. (2) At test time, each class name is put into a prompt and embedded by the text encoder; these embeddings are the classifier's weight vectors. (3) A new image is embedded once and assigned the class whose prompt embedding has the largest dot product with it.
<span class="nb-credit">Source: Radford et al. (2021), <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, Fig. 1.</span></figcaption>
</figure>

Prompts matter: "dog" versus "a photo of a dog." changes accuracy, and ambiguous class names (a "crane" bird or machine, a "boxer" dog or athlete) need context in the prompt.

**A zero-shot prediction by hand.** A new dog image has cosines $$(0.31, 0.26, 0.17)$$ with "a photo of a dog / cat / car". With the trained scale $$1/\tau = 100$$ the logits are $$(31, 26, 17)$$ and

$$
p = \frac{(1,\ e^{-5},\ e^{-14})}{1 + e^{-5} + e^{-14}} = (0.993,\ 0.007,\ 0.000) .
$$

A gap of only 0.05 in cosine becomes 99% confidence. At the initial $$\tau = 0.07$$ the same cosines give $$(0.615, 0.301, 0.083)$$: same ranking, very different calibration.

## SigLIP
In CLIP's loss, every pair depends on the whole batch: each softmax needs a full row or column of similarities. When the batch is spread over many GPUs, every GPU must first gather the embeddings of all the others. **SigLIP** (2023) avoids this by asking a separate yes/no question for each of the $$N^2$$ cells: "do this image and this caption belong together?"

**How one cell is scored.** Multiply the cosine by a learned scale $$t$$ (the $$1/\tau$$ of CLIP), add a learned bias $$b$$, and pass the result through a [[Sigmoid|sigmoid]] $$\sigma$$ to get the probability of "yes". Take the three-pair matrix $$S$$ above with $$t = 20$$ and $$b = -5$$. A pair then counts as a match when its cosine is above $$5/20 = 0.25$$.

- **The tiger image with its own caption** (correct answer: yes). The score is $$20 \cdot 0.28 - 5 = 0.6$$, the match probability $$\sigma(0.6) = 0.646$$, and the loss $$-\log 0.646 = 0.44$$.
- **The tiger image with the cat caption** (correct answer: no). The score is $$20 \cdot 0.24 - 5 = -0.2$$, the match probability $$0.450$$, and the loss $$-\log(1 - 0.450) = 0.60$$, the largest of the nine cells.

It is the same hard pair as before, but now its loss does not depend on the other captions.

**The full loss** adds up all cells. Since $$1 - \sigma(s) = \sigma(-s)$$, both cases fit in one formula with a sign $$z_{ij}$$ that is $$+1$$ for a true pair and $$-1$$ for a wrong one:

$$
\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{N} \log \sigma\big( z_{ij}\, (t\, u_i^\top v_j + b) \big), \qquad z_{ij} = \begin{cases} +1 & i = j \\ -1 & i \ne j \end{cases}
$$

Nearly all cells are negatives, so $$b$$ starts at $$-10$$: the model begins by answering "no" everywhere instead of spending its first steps learning to.

**What this changes in training.** Because the cells are independent, the matrix can be processed block by block with little memory, and smaller batches are enough: in the paper the sigmoid loss does best at a batch of 32k, while the softmax needs 98k and still does not beat it.

**What it changes at test time.** A softmax over prompts always sums to 1, even when no prompt fits. The sigmoid scores each prompt on its own and can reject them all.

SigLIP and SigLIP 2 (2025, which adds captioning and self-supervised losses) are the image encoders of many open [[Vision-Language Models]], among them PaliGemma, Gemma 3 and Qwen3-VL.

## Where CLIP falls short
- **Weak compositionality.** CLIP embeddings behave partly like a bag of concepts: counting, spatial relations ("left of") and negation are unreliable.
- **Domain shift.** Web captions rarely describe specialized images such as microscopy, X-rays or industrial inspection photos; generic CLIP zero-shot there is weak and prompts need the domain's vocabulary (or a domain-specific model).

The domain-shift weakness is about content that web captions do not cover. Shifts in *style* and context for familiar objects are a different matter: there zero-shot CLIP is far more robust than a supervised ImageNet model of the same ImageNet accuracy (Figure 4).

<figure class="nb-fig">
<img src="/assets/img/notebook/clip-robustness-bananas.jpg" alt="Table with six rows of banana images: ImageNet, ImageNetV2, ImageNet-R (cartoons, toys, paintings), ObjectNet (bananas in unusual places and poses), ImageNet Sketch (pencil drawings) and ImageNet-A (hard natural photos). The right columns give top-1 accuracy of an ImageNet ResNet-101 and of zero-shot CLIP: 76.2 and 76.2, 64.3 and 70.1, 37.7 and 88.9, 32.6 and 72.3, 25.2 and 60.2, 2.7 and 77.1." width="560" loading="lazy">
<figcaption>Figure 4. Shifts in style and context for everyday objects, where zero-shot CLIP is strong. A ResNet-101 trained on ImageNet and the best zero-shot CLIP model have the same ImageNet accuracy (top row), but on renditions, sketches, unusual poses and deliberately hard photos of the same classes the supervised model collapses while CLIP keeps most of its accuracy. Each row shows example bananas; the numbers are accuracies over the whole dataset.
<span class="nb-credit">Source: Radford et al. (2021), <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, Fig. 13 (right).</span></figcaption>
</figure>

For specialized domains the fix is to retrain. The same recipe has been applied to specialized data, for example medical images: CLIP-style models trained on radiographs paired with report text, or on microscopy images paired with captions from textbooks and papers. They give zero-shot classification and text-to-image search in domains where web CLIP knows little.

## CLIP as a building block
- [[Vision-Language Models]] such as LLaVA use CLIP's ViT as the image encoder and feed its patch features to a language model; many newer ones start from SigLIP instead.
- [[Retrieval-Augmented Generation]] over images: embed a text query, find the nearest image embeddings by [[Cosine Similarity]], and give them to the model.
- Text-to-image [[Diffusion Models]] need the prompt as vectors. The first Stable Diffusion versions took them from CLIP's text encoder, and Stable Diffusion 3 from two CLIP text encoders plus T5; newer models such as FLUX.2 and Qwen-Image use a vision–language model instead. CLIP similarity is also used to filter web image–text datasets.
- [[Multiple Instance Learning]]: for images too large to embed at once, a domain CLIP model can score each tile against class prompts, and the tile scores are aggregated into an image-level prediction.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">An image has cosines $$(0.30, 0.20, 0.10)$$ with the prompts for "cat", "dog" and "car". With $$1/\tau = 10$$, what are the zero-shot class probabilities?</summary>

The logits are $$(3, 2, 1)$$. Then $$e^3 = 20.09$$, $$e^2 = 7.39$$, $$e^1 = 2.72$$, which sum to $$30.19$$, so $$p = (0.665,\ 0.245,\ 0.090)$$ and the prediction is "cat".

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why did CLIP train with a batch of 32,768 rather than a few hundred pairs?</summary>

Every off-diagonal cell of the $$N \times N$$ matrix is a negative, so the batch size sets how many wrong captions each image must beat: 32,767 here. With a small batch the matching game is much easier and teaches less; the loss at chance, $$\log N$$, grows with $$N$$ (see [Training at web scale](#training-at-web-scale)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague lowers $$\tau$$ at test time hoping zero-shot CLIP will pick the right class more often. Will it?</summary>

No. Dividing every logit by the same positive $$\tau$$ keeps their order, so the top class never changes; only the confidence does. In this note's worked example the same cosines give 0.993 for "dog" at $$1/\tau = 100$$ and 0.615 at $$\tau = 0.07$$, with the same ranking.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You need to sort photos into "crane", "heron" and "stork" with no labelled examples. How do you build the classifier with CLIP, and what could go wrong?</summary>

Embed one or several prompts per class ("a photo of a {class}.", averaged over templates) with the text encoder; these vectors are the classifier's weights, and each photo goes to the class with the highest cosine. "Crane" is ambiguous (a bird or a machine), so give context in the prompt, such as "a photo of a crane, a type of bird."

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Can you rely on CLIP's similarity to tell "a dog to the left of a cat" from "a cat to the left of a dog"?</summary>

Not reliably. CLIP embeddings behave partly like a bag of concepts, and both captions contain the same concepts; spatial relations, counting and negation are known weak points (see [Where CLIP falls short](#where-clip-falls-short)).

</details>

## Learn more
- [Radford et al., Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020): Figure 1 for the method and zero-shot classifier, the NumPy-style pseudocode of the loss, and the sections on prompt engineering and robustness.
- Lilian Weng, Lil'Log: the posts [Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/) and [Generalized Visual Language Models](https://lilianweng.github.io/posts/2022-06-09-vlm/) place CLIP among related methods.
- [Chen et al., SimCLR](https://arxiv.org/abs/2002.05709): the image-only contrastive recipe CLIP's loss generalizes.
- [Zhai et al., Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343): the pairwise loss in eleven lines of pseudocode, and a study of how the batch size matters.
