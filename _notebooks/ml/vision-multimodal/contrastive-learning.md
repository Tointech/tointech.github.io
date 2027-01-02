---
title: Contrastive Learning
updated: 2027-01-02
order: 2
tags: [self-supervised, representation-learning]
aliases: [InfoNCE, SimCLR]
parents: [Loss Functions]
---
> **Why it matters.** Labels are expensive (an expert may need minutes per image), but unlabelled images are nearly free. Contrastive learning trains an encoder, a network that turns an image into a vector (its embedding), with no labels at all. Make two randomly changed versions of each image, called **views**. Then train the encoder so that the two views of the same image get similar vectors and views of different images get different ones. The loss that does this is called InfoNCE. It is the cross-entropy loss of a classifier, applied to similarities between vectors. The same loss trains [[CLIP]], which matches images with captions, and many of the encoders that search engines use to match a question with a text.

**Builds on:** [[Loss Functions]] · [[Cosine Similarity]] · [[Softmax]] · [[Cross-Entropy and KL Divergence]] · [[Embeddings]] · [[Mutual Information]] · [[Vision Transformer]]<br>**Leads to:** [[CLIP]] · [[Vision-Language Models]] · [[Self-Supervised Learning]] · [[Multiple Instance Learning]] · [[Retrieval-Augmented Generation]] · [[Collective Communication]]
{: .nb-path}

## Positives and negatives
Show someone two photos: a dog cropped tightly, and the same dog zoomed out with the colours shifted. They instantly say "same dog", because they ignore crop and colour and look at what matters. Contrastive learning turns this into a game for the network. Take a batch of images and make two views of each by **augmentation**, that is, by random changes such as cropping, flipping and shifting the colours. Mix all the views. The task is to **find the partner of each view among all the others**. To win, the encoder has to keep in its vector what both views share (shape, texture, what the object is) and leave out what differs between them (the exact crop, the tint of the colours).

The partner is the **positive**. The views of all other images in the batch are the **negatives**. Both are needed. If the training only pulled positives together, the encoder could give every image the same vector, and all pairs would match perfectly while the vectors said nothing. This failure is called **collapse**. Pushing the negatives away prevents it.

## InfoNCE is softmax classification
Two networks turn a view $$x$$ into a vector. The encoder $$f$$, for example a ResNet (a common CNN) or a [[ViT]], gives the vector $$h = f(x)$$. This is the representation we want to use later. During training a small extra network $$g$$, an MLP called the **projection head**, turns it into $$z = g(h)$$. The loss compares the vectors $$z$$. [The SimCLR recipe](#the-simclr-recipe) explains why it does not compare $$h$$ directly.

Two such vectors $$u$$ and $$v$$ are compared by cosine similarity, $$\mathrm{sim}(u, v) = u^\top v / (\lVert u \rVert \lVert v \rVert)$$: the dot product divided by the two lengths. It is 1 when they point in the same direction, 0 when they are perpendicular and −1 when they are opposite.

**InfoNCE as classification.** Pick one view and call its vector $$q$$, the **anchor** (or query). Its candidates are the vector $$k^+$$ of its positive and the vectors $$k_1, \dots, k_K$$ of $$K$$ negatives. We ask: "which of these $$K+1$$ candidates is the positive?" That is a classification problem with $$K+1$$ classes. For each candidate $$k$$, compute a score $$s_k = \mathrm{sim}(q, k)/\tau$$. The positive number $$\tau$$ (tau) is the **temperature**; it sets how much a difference in similarity counts, as shown [below](#temperature). [[Softmax]] turns the scores into probabilities, and [[Cross-Entropy]] is minus the logarithm of the probability given to the correct class, here the positive:

$$
\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\mathrm{sim}(q, k^+)/\tau)}{\exp(\mathrm{sim}(q, k^+)/\tau) + \sum_{i=1}^{K} \exp(\mathrm{sim}(q, k_i)/\tau)} .
$$

How does training change the similarities? The gradient of softmax with cross-entropy is "predicted probability minus true probability", and dividing the similarities by $$\tau$$ also divides the gradient by $$\tau$$:

$$
\frac{\partial \mathcal{L}}{\partial\, \mathrm{sim}(q, k)} = \frac{p_k - \mathbb{1}[k = k^+]}{\tau}, \qquad p_k = \mathrm{softmax}(s)_k .
$$

Here $$p_k$$ is the softmax probability of candidate $$k$$, and $$\mathbb{1}[k = k^+]$$ is 1 for the positive and 0 for every negative. Training moves against the gradient. For a negative the gradient is $$p_k/\tau$$, which is positive, so its similarity to the anchor goes down, and more strongly the larger its probability. For the positive it is $$(p_{k^+} - 1)/\tau$$, which is negative, so its similarity goes up. Negatives that look similar to the anchor get the highest probabilities and therefore the strongest push. They are called **hard negatives**.

## A three-image batch by hand
Take three images, a dog, a cat and a tiger, with two views each. Suppose the encoder gives the cosine similarities in the table $$S$$ below (the values are made up for the example). Rows are the three images in view 1, columns the same images in view 2, both in the order dog, cat, tiger. So 0.2 in the first row compares the dog's view 1 with the cat's view 2, and the diagonal holds the positives. With $$\tau = 0.5$$, dividing by $$\tau$$ doubles every entry:

$$
S = \begin{pmatrix} 0.9 & 0.2 & 0.1 \\ 0.3 & 0.8 & 0.4 \\ 0.0 & 0.5 & 0.7 \end{pmatrix}, \qquad \tau = 0.5 \;\Rightarrow\; S/\tau = \begin{pmatrix} 1.8 & 0.4 & 0.2 \\ 0.6 & 1.6 & 0.8 \\ 0.0 & 1.0 & 1.4 \end{pmatrix} .
$$

Each row is one classification problem: for the dog's view 1, which of the three columns is its partner? (For simplicity the negatives here are only the view 2 of the other images. The method SimCLR, described below, also uses their view 1.)

1. **Take the exponential of each entry of $$S/\tau$$ and add up each row.** For the dog, $$e^{1.8} = 6.050$$, $$e^{0.4} = 1.492$$ and $$e^{0.2} = 1.221$$. dog: $$(6.050, 1.492, 1.221)$$, sum 8.763. cat: $$(1.822, 4.953, 2.226)$$, sum 9.001. tiger: $$(1.000, 2.718, 4.055)$$, sum 7.774.
2. **Softmax: divide each entry by its row sum.** For the dog's positive this is $$6.050/8.763 = 0.690$$. dog: $$(0.690, 0.170, 0.139)$$; cat: $$(0.202, 0.550, 0.247)$$; tiger: $$(0.129, 0.350, 0.522)$$.
3. **Loss per row** $$= -\log p_{\text{positive}}$$: dog $$-\log 0.690 = 0.371$$, cat $$-\log 0.550 = 0.597$$, tiger $$-\log 0.522 = 0.651$$ (natural logarithm). The mean is $$\mathcal{L} = 0.540$$. An encoder that only guesses gives each of the three candidates probability 1/3 and has loss $$-\log \tfrac{1}{3} = \log 3 = 1.099$$, so the loss here is about half of that.
4. **Gradient for the cat row.** The predicted probabilities are $$(0.202, 0.550, 0.247)$$ and the true ones $$(0, 1, 0)$$. Subtract and divide by 0.5 to get $$(0.405, -0.899, 0.495)$$. The cat–cat similarity has a negative gradient, so it is raised. The tiger has the larger gradient of the two negatives, so it is pushed away harder than the dog: with cosine 0.4 against 0.3, it is the one more easily confused with the cat.

## Temperature
Cosines lie between −1 and 1, so two of them differ by at most 2. Softmax needs larger gaps to give one candidate a probability close to 1 when there are many candidates. Take a very good encoder and an anchor with 255 negatives: the positive has cosine 1, and all negatives have cosine 0. Without a temperature ($$\tau = 1$$) the positive gets

$$
p^+ = \frac{e^{1}}{e^{1} + 255 \cdot e^{0}} = 0.01 .
$$

The encoder has separated the partner perfectly from the rest, and the loss is still $$-\log 0.0105 = 4.55$$. Now divide the cosines by $$\tau = 0.1$$ first. The scores become 10 and 0, the positive gets $$e^{10}/(e^{10} + 255) = 0.99$$, and the loss falls to 0.01.

**A small $$\tau$$ also puts the push on the hardest negatives.** It enlarges the gaps between the scores, so the probability that does not go to the positive goes almost entirely to the most similar negative. Use the table $$S$$ of the worked example again, now with $$\tau = 0.1$$. The losses of the dog, cat and tiger rows become $$(0.001, 0.025, 0.128)$$, with mean 0.051. Most of what is left comes from the tiger row, where the cat view has cosine 0.5 against 0.7 for the positive. With $$\tau = 1$$ the mean is 0.776, and even the dog row keeps a loss of 0.666, although its positive has cosine 0.9 and its negatives only 0.2 and 0.1.

**Too small is bad too.** With a very small $$\tau$$ nearly all of the push goes to the few negatives most similar to the anchor, and those may really show the same kind of thing. SimCLR, the method described below, compared four values by the accuracy of a classifier trained on the resulting representation: 59.7% for $$\tau = 0.05$$, 64.4% for 0.1, 60.7% for 0.5 and 58.0% for 1. [[CLIP]] does not choose $$\tau$$ by hand but learns it during training.

<figure class="nb-fig">
<div class="nb-widget" data-widget="contrastive" data-config='{"rows":["dog","cat","tiger"],"cols":["dog","cat","tiger"],"sim":[[0.9,0.2,0.1],[0.3,0.8,0.4],[0.0,0.5,0.7]],"temperature":0.5,"title_rows":"view 1","title_cols":"view 2"}'></div>
<figcaption>Try it: the worked example as a widget. Slide the temperature from 0.5 down to 0.1 and watch the dog and cat rows put almost all their probability on the correct column, while the tiger row, where the cat is a hard negative, keeps most of the loss.</figcaption>
</figure>

## InfoNCE bounds mutual information
The name has two parts. **NCE** is noise-contrastive estimation, an older way to fit a model: train it to tell real data from random samples, the "noise". Here the negatives take the place of the noise. **Info** stands for [[Mutual Information]], which measures how much knowing one view tells you about the other. A low loss guarantees that the two views share at least a certain amount of it.

Take an anchor with 255 negatives. An encoder that knows nothing gives all 256 candidates the same similarity, so each gets probability 1/256 and the loss is $$\log 256 = 5.55$$. (With the natural logarithm the unit is called a nat.) Suppose training brings the loss down to 2.0. The encoder now gives the partner a typical probability of $$e^{-2.0} = 0.14$$ instead of $$1/256 = 0.004$$, which is possible only if the two views carry common information. Van den Oord et al., who introduced InfoNCE in 2018, showed how much there must be: at least the drop in the loss, here $$5.55 - 2.0 = 3.55$$ nats. In general, with $$K$$ negatives and $$I(q; k^+)$$ for the mutual information between the anchor and its positive,

$$
I(q; k^+) \ge \log(K+1) - \mathcal{L}_{\text{InfoNCE}} .
$$

The right side is a lower bound: the mutual information is at least this large. Training lowers the loss and so raises the bound. The loss cannot go below 0, so the bound can never exceed $$\log(K+1)$$. With 255 negatives it can show at most 5.55 nats, even if the views share more; more negatives raise this limit.

## Why more negatives help
There are two reasons.

**The task is harder and teaches more.** In the largest batch of SimCLR there are $$N = 8192$$ images, which give $$2N = 16{,}384$$ views. An anchor is compared with all views except itself, so it has 16,383 candidates: its one positive and $$K = 2N - 2 = 16{,}382$$ negatives. To tell its partner from that many others, the encoder has to notice finer details than with 256 candidates. The loss of pure guessing, $$\log(K+1)$$, rises from 5.55 nats to 9.70 nats, and with it the limit of the bound above.

**Hard negatives are rare.** The gradient comes mostly from negatives that look like the anchor. Suppose, for example, that 1 image in 1,000 is easily confused with a given anchor. Among 255 negatives there are then $$255/1000 \approx 0.26$$ of them on average, so most anchors have none. Among 16,382 negatives there are about 16. In a small batch most anchors therefore have only easy negatives. These get a probability near 0, so their gradient is near 0 too and they teach little.

The price is memory. To compute the gradients, the intermediate results of the encoder must be kept for every view in the batch. The method MoCo, described [below](#methods-after-simclr), avoids this by keeping old embeddings in a queue instead of using a huge batch.

<figure class="nb-fig">
<img src="/assets/img/notebook/contrastive-learning-batch-size.png" alt="Grouped bar chart of top-1 accuracy (50 to 70 percent) against training epochs from 100 to 1000, with six bars per group for batch sizes 256 to 8192. At 100 epochs accuracy rises from about 57.5 for batch 256 to about 64.8 for batch 8192; at 1000 epochs all batch sizes lie between about 67 and 69." width="560" loading="lazy">
<figcaption>Figure 1. Batch size in SimCLR, for a ResNet-50 trained on ImageNet (1.3 million photos in 1,000 classes) with batch sizes 256 to 8192 and for 100 to 1000 epochs. To measure the quality of the representation, the encoder is frozen and a linear classifier is trained on its output with labels. The height of a bar is that classifier's top-1 accuracy, the share of test images whose highest-scoring class is correct. After 100 epochs, batch 256 reaches about 57.5% and batch 8192 about 64.8%. With longer training the gap narrows, since in more epochs each image also meets more negatives.
<span class="nb-credit">Source: Chen et al. (2020), <a href="https://arxiv.org/abs/2002.05709">A Simple Framework for Contrastive Learning of Visual Representations</a>, Fig. 9.</span></figcaption>
</figure>

Because the loss of guessing, $$\log(K+1)$$, depends on the number of negatives, the losses of two runs with different batch sizes cannot be compared. The same holds for different temperatures, as the worked example showed. Compare the accuracy of a linear classifier on the frozen encoder instead, as in Figure 1. This test is called a **linear probe**.

A large batch is usually split over several GPUs, and each GPU computes the embeddings of its own images only. Before computing the loss, the GPUs therefore exchange their embeddings, so that each anchor is compared with the negatives on all of them. [[Collective Communication]] explains how.

## The SimCLR recipe
SimCLR (2020) is the simplest complete method built on this loss.

**NT-Xent** is its name for InfoNCE, short for "normalized temperature-scaled cross-entropy". A batch of $$N$$ images gives $$2N$$ views with vectors $$z_1, \dots, z_{2N}$$. If views $$i$$ and $$j$$ come from the same image, they are a positive pair, and the other $$2N - 2$$ views are the negatives. With view $$i$$ as the anchor the loss is $$\ell_{i,j}$$. In its denominator, $$\mathbb{1}[k \ne i]$$ is 0 for $$k = i$$ and 1 otherwise, so a view is not compared with itself. With view $$j$$ as the anchor the loss is $$\ell_{j,i}$$. Every view is the anchor once, so the total $$\mathcal{L}$$ is an average over $$2N$$ terms:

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
<figcaption>Figure 2. The SimCLR recipe. T is the collection of possible augmentations; t and t′ are two drawn from it at random. They turn the image x into the views x̃ᵢ and x̃ⱼ. Both views go through the same encoder f, which gives hᵢ and hⱼ, and the same projection head g, which gives zᵢ and zⱼ. The loss pulls zᵢ and zⱼ together and pushes them away from all other views in the batch. After training, g is thrown away and h = f(x) is the representation.</figcaption>
</figure>

The paper found three things that matter most:

1. **Strong augmentation.** SimCLR crops a random part of the image, resizes it and sometimes flips it, changes the colours at random or removes them, and blurs the result. The most important pair is *cropping plus colour distortion*. Two crops of one photo usually have almost the same mix of colours, so without colour distortion the encoder could find the partner by comparing colours only, without learning any shapes.
2. **The projection head.** The loss is applied to $$z$$, but $$h$$, the vector before the head, is the better representation: in the paper a linear probe on $$h$$ is more than 10 percentage points more accurate than one on $$z$$. The loss rewards $$z$$ for being the same under every augmentation, so $$z$$ loses information, for example about colour or orientation, that a later task may need. So use $$h$$ for other tasks, and throw the head away.
3. **Many negatives.** The batches have up to 8192 images.

<figure class="nb-fig">
<img src="/assets/img/notebook/contrastive-learning-augmentations.jpg" alt="Ten versions of one photo of a dog on grass: (a) original, (b) crop and resize, (c) crop, resize and flip, (d) colour dropped to grayscale, (e) colour jitter, (f) rotation, (g) cutout with a grey square, (h) Gaussian noise, (i) Gaussian blur, (j) Sobel edge filtering." width="640" loading="lazy">
<figcaption>Figure 3. The augmentations tested for SimCLR, applied to one image: cropping, flipping, colour changes, rotation, cutout (covering a square), noise, blur and a filter that keeps only edges. The two views of a positive pair are made by such random changes and must get similar vectors. Whatever the augmentations change, such as position, scale or colour, is therefore what the representation learns to ignore. The final recipe uses only cropping with resizing and flipping, colour distortion and blur.
<span class="nb-credit">Source: Chen et al. (2020), <a href="https://arxiv.org/abs/2002.05709">A Simple Framework for Contrastive Learning of Visual Representations</a>, Fig. 4. Original photo by Von.grzanka, CC BY.</span></figcaption>
</figure>

## Shortcuts and false negatives
- **False negatives.** Two different images of the same class (or two nearly identical frames of a video) are still treated as negatives and pushed apart; this is common in data where many samples look alike, such as video frames, satellite images or medical scans.
- **Shortcuts.** If something unrelated to the content gives the partner away, the network learns that instead. One example is the mix of colours, another a camera's watermark that appears in both crops. A less visible one comes from batch normalization, which rescales activations with the mean and standard deviation of the images on the same GPU. The two views of a pair are processed on the same GPU, so traces of these shared statistics can tell the network where the partner is. SimCLR therefore distorts the colours and computes the batch-norm statistics over all GPUs together.

## Methods after SimCLR
Later methods change where the negatives come from, or do without them.

**MoCo** keeps the embeddings of past batches in a queue and uses them as negatives, so it does not need a huge batch (Figure 4).

**BYOL and DINO** use no negatives at all. They have two networks with the same architecture. The **student** is trained to give the same output for one view as the **teacher** gives for the other. The teacher is not trained by gradients; its weights are a moving average of the student's past weights, so it changes slowly. Without negatives, something else has to prevent collapse, and the slow teacher alone is not enough. BYOL adds one more small network to the student, the predictor, which tries to predict the teacher's output. DINO changes the teacher's output in two ways: it subtracts the average output (centring), so that no single output can win for every image, and it uses a low softmax temperature (sharpening), so that the output does not become uniform. [[Self-Supervised Learning]] shows why this works. DINOv2 (2023) and DINOv3 (2025) continue the DINO approach. They are common choices today when a ready-made image encoder is used without further training.

<figure class="nb-fig">
<img src="/assets/img/notebook/contrastive-learning-moco.svg" alt="Diagram: x-query goes through an encoder to q; keys x0, x1, x2 and more go through a momentum encoder to k0, k1, k2 held in a queue; q and the keys meet in a similarity that feeds a contrastive loss." width="320" loading="lazy">
<figcaption>Figure 4. MoCo. The query, one view of an image, passes through the encoder that is being trained. The candidates it is compared with are called keys: its positive partner and many negatives. They come from a second encoder, the momentum encoder. It receives no gradient, and its weights are a slow moving average of the first encoder's weights. The keys stay in a queue that covers many past batches, which gives many negatives without a huge batch. Because the second encoder changes slowly, keys computed some batches ago can still be compared with new ones.
<span class="nb-credit">Source: He et al. (2019), <a href="https://arxiv.org/abs/1911.05722">Momentum Contrast for Unsupervised Visual Representation Learning</a>, Fig. 1.</span></figcaption>
</figure>

## Contrastive encoders in later chapters
- [[CLIP]] uses InfoNCE with an image and its caption as the two "views". It applies the loss twice: find the caption for each image, and find the image for each caption.
- [[Vision-Language Models]], language models that also take images as input, usually start from an image encoder trained in this way.
- [[Multiple Instance Learning]] classifies a whole set of items at once, for example all the pieces cut from one very large image, and needs an embedding for each piece. Encoders trained without labels on millions of pieces of the same kind of image, by contrastive or student–teacher methods, usually give better results there than encoders trained on the everyday photos of ImageNet.
- [[Retrieval-Augmented Generation]] lets a language model look up text before it answers. Many of its search encoders are trained with this loss: a question and a passage that answers it are the positive pair, and the other passages in the batch are the negatives.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">An anchor has cosine 0.8 with its positive and 0.4 and 0.0 with two negatives. With $$\tau = 0.5$$, what is its InfoNCE loss, and which negative is pushed harder?</summary>

Divide the cosines by 0.5 to get the scores $$(1.6, 0.8, 0.0)$$. Their exponentials add up to $$4.953 + 2.226 + 1.000 = 8.179$$. So $$p^+ = 4.953/8.179 = 0.606$$ and $$\mathcal{L} = -\log 0.606 = 0.50$$. The negatives get probabilities $$2.226/8.179 = 0.272$$ and $$1/8.179 = 0.122$$. Their gradients are these probabilities divided by $$\tau = 0.5$$, which is $$0.544$$ and $$0.245$$. So the negative with cosine 0.4 is pushed more than twice as hard.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can't a contrastive method simply pull the two views of each image together and leave out the negatives?</summary>

Because the encoder could then map every image to the same point: all positive pairs would match perfectly and the representation would carry no information. The negatives in the denominator of InfoNCE are what keep different images apart and the embedding space spread out. Methods without negatives need other mechanisms to avoid this collapse: a slowly changing teacher together with a small predictor network on the student (BYOL), or together with centring and sharpening of the teacher's output (DINO). [Methods after SimCLR](#methods-after-simclr) describes them.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Run A, with 255 negatives per anchor, ends at loss 2.0; run B, with 16,382 negatives, ends at 3.0. Is A's encoder better?</summary>

You cannot tell from the losses. The loss of pure guessing, $$\log(K+1)$$, is $$\log 256 = 5.55$$ for A and $$\log 16{,}383 = 9.70$$ for B, so B is solving a harder task. Compare the encoders with a linear probe instead: freeze each one, train a linear classifier on its output for some labelled task, and compare the accuracies (see [Why more negatives help](#why-more-negatives-help)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After SimCLR training, which vector should you feed to a downstream classifier: the projection output $$z$$ or the encoder output $$h$$?</summary>

The encoder output $$h = f(x)$$. The loss trains $$z$$ to stay the same when the image is cropped, flipped or recoloured. So $$z$$ loses information, such as colour or orientation, that the classifier may need. The projection head $$g$$, which produces $$z$$, is thrown away after training.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train SimCLR with random crops as the only augmentation. What shortcut is the encoder likely to find?</summary>

Two crops of the same photo usually have nearly the same mix of colours, so the encoder can find the partner by comparing colours instead of learning shapes and objects. This is why SimCLR pairs cropping with colour distortion (see [Shortcuts and false negatives](#shortcuts-and-false-negatives)).

</details>

## Learn more
- [Chen et al., A Simple Framework for Contrastive Learning (SimCLR)](https://arxiv.org/abs/2002.05709): Figure 2 and Section 2.1 for the framework and NT-Xent; the experiments that change one augmentation or the projection head at a time show what each part contributes.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2021-05-31-contrastive/): the post "Contrastive Representation Learning" surveys the losses (triplet, NCE, InfoNCE) and methods (SimCLR, MoCo, BYOL, CLIP).
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): Book 1, the chapter on learning with fewer labelled examples (self-supervised and contrastive learning).
- [CS231n](https://cs231n.github.io/): the lecture on self-supervised learning (pretext tasks, contrastive methods).
