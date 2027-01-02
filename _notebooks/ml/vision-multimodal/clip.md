---
title: CLIP
updated: 2027-01-02
order: 3
tags: [multimodal, vision]
aliases: [Contrastive Language-Image Pretraining, Zero-Shot Classification, SigLIP]
---
> **Why it matters.** An image classifier trained on a fixed list of classes, such as the 1,000 of ImageNet, can only ever answer with one of them. CLIP (Contrastive Language–Image Pre-training, 2021) learns instead from 400 million images with their captions, collected from the web. It turns every image and every text into a vector, and a picture and a text that fit together get similar vectors. You can then classify into *any* set of classes by writing the classes as sentences, and search for images with a text. The part that reads images is also reused in many [[Vision-Language Models]], language models that take images as input.

**Builds on:** [[Contrastive Learning]] · [[Vision Transformer]] · [[Transformer]] · [[Embeddings]] · [[Cosine Similarity]] · [[Softmax]] · [[Tokenization]]<br>**Leads to:** [[Vision-Language Models]] · [[Retrieval-Augmented Generation]] · [[Multiple Instance Learning]] · [[Transfer Learning]]
{: .nb-path}

## Learning from captions
Captions on the web can serve as free labels. A photo posted with "my golden retriever catching a frisbee" comes with a description of what is in it, although many other captions are vague or wrong.

One way to use them is to train a model to write the caption of each image word by word. This is hard, because one photo can be described in many ways and the model has to guess the exact words. CLIP sets an easier task, a matching game. Take a batch of $$N$$ images and their $$N$$ captions, shuffle the captions, and ask: which caption belongs to which image? This is [[Contrastive Learning]], which trains a network to find the partner of each item among many others. There the partners were two changed versions of one image. Here they are a picture and a sentence.

<figure class="nb-fig">
<img src="/assets/img/notebook/clip-contrastive-efficiency.svg" alt="Line plot of zero-shot ImageNet accuracy (0 to 40 percent) against number of images processed (2M to 400M). The bag-of-words contrastive (CLIP) curve rises fastest to about 41 percent, bag-of-words prediction reaches about 27, and a Transformer language model about 16. Arrows mark a 3x efficiency gap between the lower two curves and a 4x gap between prediction and contrastive." width="480" loading="lazy">
<figcaption>Figure 1. Why CLIP matches captions instead of writing them. The plot compares three training tasks on the same data. The blue model predicts the caption word by word. The orange model predicts only which words the caption contains, without their order (a "bag of words"). The green model matches images with captions. The vertical axis is the accuracy on ImageNet without any training on its labels ([zero-shot](#zero-shot-classification), explained below); the horizontal axis is the number of images processed in training. To reach the same accuracy, the orange model needs about a third of the images that the blue one needs, and the green model about a quarter of what the orange one needs.
<span class="nb-credit">Source: Radford et al. (2021), <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, Fig. 2.</span></figcaption>
</figure>

## Two encoders, one space
CLIP has two networks. The **image encoder** $$f_I$$ is a ResNet (a common CNN) or a [[ViT]], and turns image $$x_i$$ into one vector. The **text encoder** $$f_T$$ is a [[Transformer]]. It reads caption $$t_j$$, and its output at the last token, a special end-of-text token, is the vector for the whole caption. The two vectors can have different lengths and mean different things, so they cannot be compared yet. Two learned matrices, $$W_I$$ for images and $$W_T$$ for texts, turn both into vectors with the same number of entries, $$d$$. Each is then divided by its own length, so that all vectors have length 1:

$$
u_i = \frac{W_I f_I(x_i)}{\lVert W_I f_I(x_i) \rVert}, \qquad v_j = \frac{W_T f_T(t_j)}{\lVert W_T f_T(t_j) \rVert}, \qquad \ell_{ij} = \frac{u_i^\top v_j}{\tau} .
$$

Because both vectors have length 1, their dot product $$u_i^\top v_j$$ is the [[Cosine Similarity]] of image $$i$$ and caption $$j$$: close to 1 if they point in the same direction, 0 if they are perpendicular. Dividing it by the temperature $$\tau$$, a small positive number discussed [below](#the-learned-temperature), gives the score (logit) $$\ell_{ij}$$. The scores of all pairs form a table with $$N$$ rows for the images and $$N$$ columns for the captions. Caption $$i$$ belongs to image $$i$$, so the true pairs lie on the diagonal.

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
<figcaption>Figure 2. CLIP training with N = 3. I₁ to I₃ are the vectors of the images and T₁ to T₃ those of the captions (u and v in the formula). Each cell holds the similarity of one image and one caption. Each row is a classification problem, "which caption belongs to this image?", and so is each column, "which image belongs to this caption?". The correct answers are on the diagonal. Every other cell is a wrong pair, called a negative.</figcaption>
</figure>

## Symmetric InfoNCE
InfoNCE is the loss of contrastive learning: a softmax turns the scores of all candidates into probabilities, and the loss is minus the logarithm of the probability of the true partner. CLIP uses it in both directions. For each image it takes a softmax over its row to find the right caption, *and* for each caption a softmax over its column to find the right image. The loss is the average over all $$2N$$ of these problems:

$$
\mathcal{L} = \frac{1}{2N} \sum_{i=1}^{N} \left[ -\log \frac{e^{\ell_{ii}}}{\sum_{j} e^{\ell_{ij}}} \;-\; \log \frac{e^{\ell_{ii}}}{\sum_{j} e^{\ell_{ji}}} \right] .
$$

The first fraction belongs to image $$i$$: its denominator runs along row $$i$$. The second belongs to caption $$i$$: its denominator runs down column $$i$$. In code this is the usual cross-entropy function called twice on the same table, once on its rows and once on its columns. The correct class of row 0 is column 0, that of row 1 is column 1, and so on, so the labels are $$0, 1, \dots, N-1$$.

## The learned temperature
CLIP's cosines are small and close together. Suppose a dog photo has cosine 0.32 with its own caption and 0.18 and 0.12 with two wrong ones (the same made-up values are used in the example below). Put these straight into a softmax and the probabilities are 0.37, 0.32 and 0.30, almost a three-way tie. Divide the cosines by $$\tau = 0.05$$ first, and the scores become 6.4, 3.6 and 2.4 and the probabilities 0.93, 0.06 and 0.02. The temperature decides how much a small difference in cosine counts.

CLIP does not fix this number by hand. $$\tau$$ is a parameter that is trained together with the weights, and it starts at 0.07. The model stores its logarithm, because $$\tau = e^{\text{(stored number)}}$$ is then always positive. It also limits $$1/\tau$$ to at most 100, because larger values made training unstable. In the trained CLIP models $$1/\tau$$ has reached this limit, so $$\tau = 0.01$$ and a score is the cosine times 100.

## Three image–caption pairs by hand
Three images (dog, cat, tiger) and their captions ("a dog catching a frisbee", "a cat asleep on a sofa", "a tiger in tall grass"). The rows of the table $$S$$ are the images and the columns the captions, both in this order. The cosines in it are made up, but of the size CLIP typically gives, about 0.1 to 0.35. With $$\tau = 0.05$$, dividing by $$\tau$$ is the same as multiplying by 20:

$$
S = \begin{pmatrix} 0.32 & 0.18 & 0.12 \\ 0.20 & 0.30 & 0.15 \\ 0.10 & 0.24 & 0.28 \end{pmatrix} \;\Rightarrow\; \frac{S}{\tau} = \begin{pmatrix} 6.4 & 3.6 & 2.4 \\ 4.0 & 6.0 & 3.0 \\ 2.0 & 4.8 & 5.6 \end{pmatrix} .
$$

1. **Image → text (rows).** Row 1 is the dog image. Its softmax divides $$e^{6.4} = 601.8$$ by the sum over the row, $$601.8 + 36.6 + 11.0 = 649.4$$, so its own caption gets probability $$0.927$$. The same calculation for the cat and tiger images gives $$0.844$$ and $$0.677$$. The losses $$-\log p$$ are $$0.076, 0.170, 0.390$$, with mean $$0.212$$. The tiger image has the largest loss, because the cat caption takes 0.304 of its probability.
2. **Text → image (columns).** Column 1 is the dog caption. The dog image has $$e^{6.4} = 601.8$$ out of $$601.8 + 54.6 + 7.4 = 663.8$$, so $$p = 0.907$$. The three captions give their own images $$0.907, 0.718, 0.897$$. The losses are $$0.098, 0.331, 0.109$$, with mean $$0.179$$. Here the cat caption has the largest loss, because the tiger image also matches it: its cosine with that caption is 0.24, against 0.30 for the cat image.
3. **Symmetric loss:** $$(0.212 + 0.179)/2 = 0.196$$. A model that guesses gives each of the three candidates probability 1/3 and has loss $$\log 3 = 1.099$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="contrastive" data-config='{"rows":["dog photo","cat photo","tiger photo","car photo"],"cols":["a dog catching a frisbee","a cat asleep on a sofa","a tiger in tall grass","a red car on a street"],"sim":[[0.32,0.18,0.12,0.08],[0.20,0.30,0.15,0.09],[0.10,0.24,0.28,0.07],[0.06,0.08,0.05,0.29]],"temperature":0.05,"title_rows":"images","title_cols":"captions"}'></div>
<figcaption>Try it: the worked example plus a car. Click the tiger row to see the cat caption compete. Lower the temperature to 0.01 (trained CLIP), and each row puts nearly all its probability on one caption. Raise it to 0.07 (CLIP at the start of training), and the probabilities spread out and the loss rises.</figcaption>
</figure>

## Training at web scale
The original model was trained on 400 million image–caption pairs in batches of 32,768, so each image is compared with its own caption and 32,767 wrong ones. The text encoder is a Transformer with 63 million parameters. Its tokenizer uses byte-pair encoding (BPE, see [[Tokenization]]), which splits text into pieces from a list of about 49,000 tokens. A caption can have at most 76 tokens (the released code has 77 positions, start and end tokens included), and anything longer is cut off. The best image encoder was ViT-L/14, the "Large" ViT with 14×14 patches, on images of 336×336 pixels.

The batch size is part of the method. It sets how many wrong captions each image is compared with. With a batch of 256 there are only 255, few of them resemble the right caption, and the model can find the match without noticing details ([[Contrastive Learning]] works this out with numbers). A different loss, [SigLIP](#siglip) below, needs smaller batches.

## Zero-shot classification
CLIP can compare any image with any sentence, and a class can be written as a sentence. To decide whether a photo shows a dog or a cat, compute the vectors of "a photo of a dog" and "a photo of a cat" with the text encoder, and pick the sentence whose vector is most similar to that of the photo. You do not train on a single labelled example of these classes. This is why it is called **zero-shot classification**.

In general, there are $$C$$ classes, numbered $$c = 1, \dots, C$$. Put each class name into a sentence such as "a photo of a {class}.", called a **prompt**, and let $$v_c$$ be its vector from the text encoder. Let $$u$$ be the vector of the image $$x$$. The probability that the image belongs to class $$c$$ is the softmax over the scores of all classes:

$$
p(y = c \mid x) = \frac{\exp(u^\top v_c / \tau)}{\sum_{c'=1}^{C} \exp(u^\top v_{c'} / \tau)} .
$$

This has the same form as an ordinary linear classifier with [[Softmax]], which also scores each class by a dot product with a weight vector. There the weight vectors are learned from labelled images; here the text encoder computes them from the class names.

The best CLIP model, ViT-L/14 on 336-pixel images, reached 76.2% top-1 accuracy on ImageNet in this way (the class with the highest score was correct for 76.2% of the test images). A ResNet-50 trained on the 1.28 million labelled ImageNet images reaches about the same. CLIP used none of those labels.

<figure class="nb-fig">
<img src="/assets/img/notebook/clip-zero-shot-overview.png" alt="Three-part diagram. (1) Contrastive pre-training: a text encoder and an image encoder produce vectors T1 to TN and I1 to IN, forming an N by N grid of dot products with the diagonal highlighted. (2) Create dataset classifier from label text: class names such as plane, car, dog and bird are inserted into 'A photo of a {object}.' and embedded by the text encoder into T1 to TN. (3) Use for zero-shot prediction: an image of a dog is embedded into I1, compared with every T, and the highest score selects 'A photo of a dog.'" width="680" loading="lazy">
<figcaption>Figure 3. The method from training to prediction. (1) Training on matching pairs, as in Figure 2. (2) To build a classifier, each class name is put into a prompt, and the text encoder turns it into a vector. (3) The image encoder turns a new image into a vector, and the image gets the class whose prompt vector has the largest dot product with it.
<span class="nb-credit">Source: Radford et al. (2021), <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, Fig. 1.</span></figcaption>
</figure>

**The wording of the prompt changes the result.** Captions on the web are usually sentences, so a single word like "dog" is unusual input for the text encoder. Writing "a photo of a dog." instead of "dog", and likewise for all classes, raised the accuracy on ImageNet by 1.3 percentage points in the paper. Writing 80 different prompts per class ("a photo of a big {class}.", "a photo of a small {class}.", ...) and averaging their vectors added another 3.5 points. This is called prompt ensembling. Class names with two meanings need more context: a "crane" can be a bird or a machine, a "boxer" a dog or an athlete.

**A zero-shot prediction by hand.** Suppose a new dog image has cosines $$(0.31, 0.26, 0.17)$$ with "a photo of a dog", "a photo of a cat" and "a photo of a car". The trained model multiplies them by $$1/\tau = 100$$, so the scores are $$(31, 26, 17)$$. Softmax depends only on the differences between scores, so we may subtract 31 from each and use $$(0, -5, -14)$$:

$$
p = \frac{(1,\ e^{-5},\ e^{-14})}{1 + e^{-5} + e^{-14}} = (0.993,\ 0.007,\ 0.000) .
$$

The gap between dog and cat is only 0.05 in cosine, and the model is 99% sure of "dog". With $$\tau = 0.07$$, the value at the start of training, the same cosines would give $$(0.615, 0.301, 0.083)$$. The order of the classes is the same, but the probabilities are very different. So do not read the 99% as "right in 99 of 100 cases"; whether it is must be checked on labelled data.

## SigLIP
In CLIP's loss, every pair depends on the whole batch: each softmax needs a full row or column of similarities. When the batch is spread over many GPUs, every GPU must first gather the embeddings of all the others. **SigLIP** (2023) avoids this by asking a separate yes/no question for each of the $$N^2$$ cells: "do this image and this caption belong together?"

**How one cell is scored.** Multiply the cosine by a learned number $$t$$ (it plays the role of $$1/\tau$$ in CLIP), add a learned number $$b$$, the bias, and pass the result $$s$$ through the [[Sigmoid|sigmoid]] $$\sigma(s) = 1/(1 + e^{-s})$$, which turns any number into a probability between 0 and 1. This is the probability of "yes". Take the cosines $$S$$ of the three pairs above and, for the example, $$t = 20$$ and $$b = -5$$. The sigmoid is above one half when its input is positive, here when $$20 \cdot \text{cosine} > 5$$. So a pair counts as a match when its cosine is above $$5/20 = 0.25$$.

- **The tiger image with its own caption** (correct answer: yes). Their cosine is 0.28. The score is $$20 \cdot 0.28 - 5 = 0.6$$, the probability of "yes" $$\sigma(0.6) = 0.646$$, and the loss $$-\log 0.646 = 0.44$$.
- **The tiger image with the cat caption** (correct answer: no). Their cosine is 0.24. The score is $$20 \cdot 0.24 - 5 = -0.2$$ and the probability of "yes" is $$\sigma(-0.2) = 0.450$$. The correct answer "no" therefore has probability $$1 - 0.450$$, and the loss is $$-\log(1 - 0.450) = 0.60$$. This is the largest loss of the nine cells.

CLIP's loss also had trouble with the tiger image and the cat caption. The difference is that here the loss of this cell needs only its own cosine and none of the others.

**The full loss** adds up all $$N^2$$ cells and divides by $$N$$. A true pair with score $$s$$ has loss $$-\log \sigma(s)$$, a wrong pair $$-\log(1 - \sigma(s))$$. Since $$1 - \sigma(s) = \sigma(-s)$$, both cases fit in one formula with a sign $$z_{ij}$$ that is $$+1$$ for a true pair and $$-1$$ for a wrong one:

$$
\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{N} \log \sigma\big( z_{ij}\, (t\, u_i^\top v_j + b) \big), \qquad z_{ij} = \begin{cases} +1 & i = j \\ -1 & i \ne j \end{cases}
$$

Only $$N$$ of the $$N^2$$ cells are true pairs, so nearly all correct answers are "no". For this reason $$b$$ starts at $$-10$$. This makes nearly all scores clearly negative, so the model answers "no" almost everywhere from the start and does not have to spend its first steps learning to.

**What this changes in training.** No cell needs the others, so the table can be computed block by block, and no GPU has to hold all of it. Smaller batches are also enough. In the paper the sigmoid loss does best with a batch of about 32,000 pairs, while the softmax loss needs about 98,000 and still does not beat it.

**What it changes at test time.** A softmax over prompts always sums to 1, so one class gets a high probability even when no prompt fits the image. The sigmoid scores each prompt on its own and can give all of them a low probability.

SigLIP and its successor SigLIP 2 (2025, trained with additional tasks such as writing captions) are the image encoders of many [[Vision-Language Models]] whose weights are public, among them PaliGemma, Gemma 3 and Qwen3-VL.

## Where CLIP falls short
- **It recognizes things better than their relations.** The vector of a caption says which things are mentioned more reliably than how they are related. So CLIP often fails to count objects, to tell "a cup left of a plate" from "a plate left of a cup", or to understand "no" and "without". This weakness is called poor **compositionality**.
- **It knows little about images that are rare on the web.** Few web captions describe microscope images, X-rays or photos from factory inspection. Zero-shot CLIP is weak on them. Using the technical terms of the field in the prompts can help, and so can a model trained on that kind of image.

The second weakness is about *content* that web captions do not cover. A change of *style* is different. Zero-shot CLIP recognizes familiar objects in drawings, in odd places and in hard photos far better than a model trained on ImageNet labels, even if both have the same accuracy on ImageNet itself (Figure 4).

<figure class="nb-fig">
<img src="/assets/img/notebook/clip-robustness-bananas.jpg" alt="Table with six rows of banana images: ImageNet, ImageNetV2, ImageNet-R (cartoons, toys, paintings), ObjectNet (bananas in unusual places and poses), ImageNet Sketch (pencil drawings) and ImageNet-A (hard natural photos). The right columns give top-1 accuracy of an ImageNet ResNet-101 and of zero-shot CLIP: 76.2 and 76.2, 64.3 and 70.1, 37.7 and 88.9, 32.6 and 72.3, 25.2 and 60.2, 2.7 and 77.1." width="560" loading="lazy">
<figcaption>Figure 4. Everyday objects in other styles and settings. Each row is a test dataset, shown by some of its bananas; the numbers are accuracies over the whole dataset, first for a ResNet-101 trained on ImageNet, then for the best zero-shot CLIP model. On ImageNet both reach 76.2% (top row). On sketches the ResNet falls to 25.2% and CLIP to 60.2%. On ImageNet-A, photos chosen because ImageNet models get them wrong, the ResNet reaches 2.7% and CLIP 77.1%.
<span class="nb-credit">Source: Radford et al. (2021), <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, Fig. 13 (right).</span></figcaption>
</figure>

For specialized images one can train the same kind of model on other pairs. In medicine, for example, CLIP-style models have been trained on X-rays paired with the text of their reports, and on microscope images paired with captions from textbooks and papers. They make zero-shot classification and image search by text possible for images that a CLIP trained on the web knows little about.

## CLIP as a building block
- **Image input for language models.** [[Vision-Language Models]] such as LLaVA take CLIP's ViT as the image encoder and feed the vectors it computes for the patches to a language model. Many newer ones use SigLIP instead.
- **Searching images by text.** Turn a text query into a vector, and find the images whose vectors have the highest [[Cosine Similarity]] with it. In [[Retrieval-Augmented Generation]], the images found are then given to a language model as extra input for its answer.
- **Generating images from text.** [[Diffusion Models]] that draw a picture from a prompt need the prompt as vectors. The first versions of Stable Diffusion took them from CLIP's text encoder. Stable Diffusion 3 takes them from two CLIP text encoders and T5, a language model from Google. Newer models such as FLUX.2 and Qwen-Image use a vision–language model instead.
- **Cleaning training data.** In image–text datasets collected from the web, pairs whose CLIP similarity is low are often removed, because the text probably does not describe the image.
- **Very large images.** An image too large for one pass through the encoder can be cut into tiles. A CLIP model trained on that kind of image scores each tile against the class prompts, and the scores are combined into one prediction for the whole image, as in [[Multiple Instance Learning]].

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">An image has cosines $$(0.30, 0.20, 0.10)$$ with the prompts for "cat", "dog" and "car". With $$1/\tau = 10$$, what are the zero-shot class probabilities?</summary>

Multiply the cosines by 10 to get the scores $$(3, 2, 1)$$. Their exponentials are $$e^3 = 20.09$$, $$e^2 = 7.39$$ and $$e^1 = 2.72$$, which sum to about $$30.19$$. Divide each by the sum: $$p = (0.665,\ 0.245,\ 0.090)$$. The prediction is "cat".

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why did CLIP train with a batch of 32,768 rather than a few hundred pairs?</summary>

Every off-diagonal cell of the $$N \times N$$ matrix is a negative, so the batch size sets how many wrong captions each image must beat: 32,767 here. With a few hundred pairs, few of the wrong captions resemble the right one, so the model can win without learning fine differences. The loss of pure guessing shows how much harder the large batch is: $$\log N$$ is 5.55 for $$N = 256$$ and 10.40 for $$N = 32{,}768$$ (see [Training at web scale](#training-at-web-scale)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague lowers $$\tau$$ at test time hoping zero-shot CLIP will pick the right class more often. Will it?</summary>

No. Dividing every logit by the same positive $$\tau$$ keeps their order, so the top class never changes; only the confidence does. In the zero-shot example above, the cosines 0.31, 0.26 and 0.17 give "dog" a probability of 0.993 at $$\tau = 0.01$$ and 0.615 at $$\tau = 0.07$$, and "dog" comes first both times.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You need to sort photos into "crane", "heron" and "stork" with no labelled examples. How do you build the classifier with CLIP, and what could go wrong?</summary>

Write one or several prompts per class, such as "a photo of a {class}.", turn them into vectors with the text encoder, and average the vectors of each class. Turn each photo into a vector with the image encoder, and give it the class whose vector has the highest cosine with it. "Crane" is ambiguous (a bird or a machine), so give context in the prompt, such as "a photo of a crane, a type of bird."

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Can you rely on CLIP's similarity to tell "a dog to the left of a cat" from "a cat to the left of a dog"?</summary>

Not reliably. Both captions mention the same things, a dog, a cat and "left", and CLIP's vectors say more about which things are mentioned than about how they are related. So the two captions get very similar vectors. Counting and negation are weak points for the same reason (see [Where CLIP falls short](#where-clip-falls-short)).

</details>

## Learn more
- [Radford et al., Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020): Figure 1 for the method and zero-shot classifier, the NumPy-style pseudocode of the loss, and the sections on prompt engineering and robustness.
- Lilian Weng, Lil'Log: the posts [Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/) and [Generalized Visual Language Models](https://lilianweng.github.io/posts/2022-06-09-vlm/) place CLIP among related methods.
- [Chen et al., SimCLR](https://arxiv.org/abs/2002.05709): contrastive learning with images only, where both views come from the same image.
- [Zhai et al., Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343): the pairwise loss in eleven lines of pseudocode, and a study of how the batch size matters.
