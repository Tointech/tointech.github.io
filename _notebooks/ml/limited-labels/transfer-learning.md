---
title: Transfer Learning
updated: 2027-01-02
order: 1
tags: [limited-labels, transfer]
aliases: [Fine-Tuning Pretrained Models, Linear Probing, Feature Extraction, Domain Adaptation Basics, Pretrained Models]
---
> **Why it matters.** Almost no one trains a vision or language model from random weights for a task with a few thousand labels. They start from a **pretrained** network, one that was already trained on a large dataset, and adapt it. Either they keep its weights fixed (**freeze** it) and fit a small classifier on the features it computes, or they continue training some or all of its weights on the new task (**fine-tune** it). The result depends mostly on a few choices: what to freeze, which learning rates to use, and how to prepare the inputs in the same way as in pretraining. Wrong choices can destroy the features that made the pretrained network worth using.

**Builds on:** [[Overfitting and Generalization]] · [[Regularization]] · [[Initialization and Normalization]] · [[Vision Transformer]] · [[Contrastive Learning]] · [[Pretraining and Scaling Laws]] · [[Fine-Tuning and LoRA]]<br>**Leads to:** [[Self-Supervised Learning]] · [[Semi-Supervised Learning]] · [[Active Learning]] · [[Distribution Shift]] · [[Multiple Instance Learning]] · [[Object Detection]] · [[Image Segmentation]]
{: .nb-path}

## Reusing what another task learned
Suppose you need to sort 3,000 labelled product photos into 20 categories, or to classify customer messages by intent from 5,000 labelled examples. A common image model is ViT-B/16, a [[Vision Transformer]] of the "base" size that cuts the image into patches of 16×16 pixels. It has about 86 million parameters. Trained **from scratch**, that is, from random weights, on 3,000 images, it has almost 29,000 parameters per image. It would memorize the images and do poorly on new ones ([[Overfitting and Generalization]]). Yet the same network, pretrained on millions of generic images, already computes edges, textures, object parts and whole-object features. To tell shoes from lamps, the product task mostly needs a new *combination* of these features, not new features.

Reusing a network in this way is called **transfer learning**. It involves two tasks:

- The **source** task has plenty of data. It can be classification with labels, or a task that needs no human labels ([[Self-Supervised Learning|self-supervised learning]]): matching two views of the same image ([[Contrastive Learning|contrastive]] learning), predicting hidden parts of the input, or predicting the next token, as [[Language Models]] do.
- The **target** task is the one you care about. It has a small labelled set of $$n$$ examples, $$\{(x_i, y_i)\}_{i=1}^{n}$$, where $$x_i$$ is an input and $$y_i$$ its label.

The model has two parts. The **backbone** $$g_\phi$$, with parameters $$\phi$$, turns an input $$x$$ into a feature vector $$z = g_\phi(x)$$ with $$d$$ numbers ($$d = 768$$ for ViT-B/16). The **head** $$h_W(z) = W z + b$$ is one linear layer, with a weight matrix $$W$$ and a bias vector $$b$$. It gives one score (logit) per class, and [[Softmax]] turns the scores into probabilities. Training on the source task gives the backbone parameters $$\phi_0$$. The source head cannot be reused, because it scores the source classes and not your 20 categories. So the target task gets a new head, and the remaining question is what to do with $$\phi$$: keep it at $$\phi_0$$, or train it further.

## Why pretrained features transfer

### General early, specific late
The first layer of almost every image network trained on natural images learns similar filters: edges in various directions, blobs of colour, and small patches of parallel stripes (called Gabor patterns). They appear for very different datasets and losses, so they are *general*. The last layers must be *specific*, because their job is to separate exactly the classes of the source task.

Yosinski, Clune, Bengio and Lipson (2014) measured where the transition happens. ImageNet is a collection of labelled photos in 1,000 classes. They split the classes into two halves, A and B, and trained one convolutional network with 8 layers on each half. Then they built new networks for task B: the first $$n$$ layers were copied from the A network, and the layers above started from random weights and were trained on B. ($$n$$ counts layers here, not examples.) Their main findings:

- With the copied layers **frozen**, accuracy on B was nearly unchanged when only the first one or two layers were copied, and dropped as more layers were copied. So the features of deeper layers were more specific to A.
- Part of the drop for middle layers had another cause. The authors also copied the first $$n$$ layers of a network trained on B itself, froze them and retrained the rest on B. Nothing in these layers is specific to A, yet accuracy still dropped when the cut fell in the middle. Neighbouring layers had been trained together and depended on each other, and the new upper layers could not relearn their part while the lower ones stayed fixed. The authors call this **fragile co-adaptation**.
- Accuracy dropped more when A and B were less similar. For this test, one half held the classes of man-made objects and the other half the classes of natural ones.
- With the copied layers **fine-tuned** rather than frozen, the transferred networks were slightly *more* accurate on new images than networks trained on B alone (about 0.64 against 0.625 in Figure 1), even though B had plenty of data.

In short, early layers can be reused for many tasks, later ones are tied more and more to the source task, and in this experiment fine-tuning recovered everything that freezing had lost. At which layer the features become specific depends on the architecture, on the loss used in pretraining and on how different the two tasks are.

<figure class="nb-fig">
<img src="/assets/img/notebook/transfer-learning-yosinski-layers.svg" alt="Top-1 accuracy, 0.54 to 0.65, against the layer n at which the network is chopped and retrained, 0 to 7. A black horizontal line at about 0.625 marks the base network trained on B. The frozen self-transfer line (dark blue) dips to about 0.59 at n = 5 and recovers by n = 7, shaded as 'performance drops due to fragile co-adaptation'. The frozen transfer-from-A line (red) falls steadily to about 0.54 at n = 7, the extra drop shaded as 'performance drops due to representation specificity'. The fine-tuned self-transfer line (light blue) stays near the baseline ('fine-tuning recovers co-adapted interactions'), and the fine-tuned transfer line (light red) stays above it at about 0.64 ('transfer + fine-tuning improves generalization')." width="600" loading="lazy">
<figcaption>Figure 1. Yosinski et al.'s experiment: accuracy on task B when the first n layers are copied (from a network trained on B itself, blue, or on task A, which shares no classes with B, red) and the rest retrained. The black line is a network trained on B in the normal way. Dark lines keep the copied layers frozen, light lines fine-tune them. The blue dip in the middle layers is co-adaptation, the further red drop at deep layers is specificity, and fine-tuned transfer from A stays above the black line at every n.
<span class="nb-credit">Source: Yosinski et al. (2014), <a href="https://arxiv.org/abs/1411.1792">How transferable are features in deep neural networks?</a>, Fig. 2 (bottom).</span></figcaption>
</figure>

### What makes a backbone good to transfer
Features transfer well when the source data already contains the differences that matter in the target task. A network that never had to tell textures apart has little reason to compute texture features. This is why pretraining on a larger and more varied dataset usually gives higher target accuracy. Larger models usually do too. Kornblith, Shlens and Le (2019) compared 16 ImageNet classifiers on 12 target datasets and found that the more accurate a network is on ImageNet, the more accurate it is on the target datasets. The correlation (1 would be a perfect straight-line relation) was 0.99 with frozen features and 0.96 after fine-tuning. With frozen features this holds only when the networks are trained in the same way. Many common regularization techniques raise ImageNet accuracy a little but make the frozen features much less accurate on other datasets. Two kinds of pretraining do not use a fixed list of classes at all: self-supervised learning, and training on pairs of images and captions ([[CLIP]]). Their features are not shaped by one particular set of classes, so they are often better starting points when the target classes are very different from those of ImageNet.

## What to freeze and what to train
Figure 2 shows the common choices for a Transformer, which has an embedding layer (it turns the input into vectors), a stack of blocks (12 in ViT-B/16) and a head. "Early" blocks are the ones close to the input. Each option is explained below.

<figure class="nb-fig">
<svg viewBox="0 0 600 320" width="600" role="img" aria-label="Which parts of a pretrained network are trained or frozen under each transfer option">
<text class="ts tc" x="209" y="30">embedding</text>
<text class="ts tc" x="293" y="30">early blocks</text>
<text class="ts tc" x="377" y="30">middle blocks</text>
<text class="ts tc" x="461" y="30">late blocks</text>
<text class="ts tc" x="545" y="30">head</text>
<text class="t" x="10" y="61">Linear probe</text>
<rect class="fm" x="170" y="44" width="78" height="26"/>
<rect class="fm" x="254" y="44" width="78" height="26"/>
<rect class="fm" x="338" y="44" width="78" height="26"/>
<rect class="fm" x="422" y="44" width="78" height="26"/>
<rect class="f2" x="506" y="44" width="78" height="26" fill-opacity="0.75"/>
<text class="t" x="10" y="95">Partial fine-tune</text>
<rect class="fm" x="170" y="78" width="78" height="26"/>
<rect class="fm" x="254" y="78" width="78" height="26"/>
<rect class="f1" x="338" y="78" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="422" y="78" width="78" height="26" fill-opacity="0.75"/>
<rect class="f2" x="506" y="78" width="78" height="26" fill-opacity="0.75"/>
<text class="t" x="10" y="129">Full fine-tune</text>
<rect class="f1" x="170" y="112" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="254" y="112" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="338" y="112" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="422" y="112" width="78" height="26" fill-opacity="0.75"/>
<rect class="f2" x="506" y="112" width="78" height="26" fill-opacity="0.75"/>
<text class="t" x="10" y="163">Full FT + LLRD</text>
<rect class="f1" x="170" y="146" width="78" height="26" fill-opacity="0.2"/>
<rect class="f1" x="254" y="146" width="78" height="26" fill-opacity="0.4"/>
<rect class="f1" x="338" y="146" width="78" height="26" fill-opacity="0.55"/>
<rect class="f1" x="422" y="146" width="78" height="26" fill-opacity="0.75"/>
<rect class="f2" x="506" y="146" width="78" height="26" fill-opacity="0.75"/>
<text class="t" x="10" y="197">LP-FT, stage 1</text>
<rect class="fm" x="170" y="180" width="78" height="26"/>
<rect class="fm" x="254" y="180" width="78" height="26"/>
<rect class="fm" x="338" y="180" width="78" height="26"/>
<rect class="fm" x="422" y="180" width="78" height="26"/>
<rect class="f2" x="506" y="180" width="78" height="26" fill-opacity="0.75"/>
<text class="t" x="10" y="231">LP-FT, stage 2</text>
<rect class="f1" x="170" y="214" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="254" y="214" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="338" y="214" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="422" y="214" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="506" y="214" width="78" height="26" fill-opacity="0.75"/>
<text class="t" x="10" y="265">LoRA / adapters</text>
<rect class="fm" x="170" y="248" width="78" height="26"/>
<rect class="f3" x="232" y="253" width="10" height="16" fill-opacity="0.85"/>
<rect class="fm" x="254" y="248" width="78" height="26"/>
<rect class="f3" x="316" y="253" width="10" height="16" fill-opacity="0.85"/>
<rect class="fm" x="338" y="248" width="78" height="26"/>
<rect class="f3" x="400" y="253" width="10" height="16" fill-opacity="0.85"/>
<rect class="fm" x="422" y="248" width="78" height="26"/>
<rect class="f3" x="484" y="253" width="10" height="16" fill-opacity="0.85"/>
<rect class="f2" x="506" y="248" width="78" height="26" fill-opacity="0.75"/>
<rect class="fm" x="10" y="296" width="14" height="14"/>
<text class="ts" x="29" y="307">frozen</text>
<rect class="f1" x="84.2" y="296" width="14" height="14" fill-opacity="0.75"/>
<text class="ts" x="103.2" y="307">trained</text>
<rect class="f1" x="164.60000000000002" y="296" width="14" height="14" fill-opacity="0.3"/>
<text class="ts" x="183.60000000000002" y="307">trained, smaller LR</text>
<rect class="f2" x="319.40000000000003" y="296" width="14" height="14" fill-opacity="0.75"/>
<text class="ts" x="338.40000000000003" y="307">new head</text>
<rect class="f3" x="406.0" y="296" width="14" height="14" fill-opacity="0.85"/>
<text class="ts" x="425.0" y="307">small trainable adapter</text>
</svg>
<figcaption>Figure 2. Transfer options; the linear probe at the top is the cheapest. The head is always new for a new label set. FT is short for fine-tuning and LP for linear probing. LLRD is layer-wise learning-rate decay: earlier layers get smaller learning rates. LP-FT trains the head first with the backbone frozen, then fine-tunes everything starting from that head. LoRA and adapters add small trainable parts to a frozen backbone.</figcaption>
</figure>

### Feature extraction and linear probing
Keep the backbone at $$\phi = \phi_0$$, compute the features $$z_i = g_{\phi_0}(x_i)$$ once for every training example, and store them. Then fit a linear classifier on the stored features:

$$
\min_{W, b} \; \frac{1}{n} \sum_{i=1}^{n} -\log \mathrm{softmax}(W z_i + b)_{y_i} \;+\; \frac{\lambda}{2} \lVert W \rVert_F^2 .
$$

The first part is the average cross-entropy loss. $$\mathrm{softmax}(W z_i + b)_{y_i}$$ is the probability that the head gives to the correct class $$y_i$$, so the loss is small when this probability is close to 1. The second part is weight decay ([[Regularization]]): $$\lVert W \rVert_F^2$$ is the sum of the squares of all entries of $$W$$, and $$\lambda$$ sets how strongly large weights are punished.

This is [[Logistic Regression]] with several classes, on inputs that never change. The loss is convex, so there are no bad local minima to get stuck in, and the only setting that needs careful tuning on a validation set is $$\lambda$$. The classifier is called a **linear probe**, especially when it is used to *measure* how good the features are. Another common measure is a [[k-Nearest Neighbors]] classifier on the same features, which needs no training at all.

Linear probing cannot change the features. So its accuracy is limited when the target task depends on details that the pretrained features leave out. This can happen when the classes look very similar, such as two species of sparrow, or when the images are of a different kind, such as thermal images for a backbone trained on ordinary photos. Its strengths are that it rarely overfits, that it needs only one pass of each example through the backbone, and that one unchanged backbone can serve many tasks.

### Full fine-tuning
Start the backbone at $$\phi = \phi_0$$ and the head $$W$$ at random values (or at zero), and train everything on the target loss with a small learning rate. When you have a few thousand examples or more, and the target inputs differ clearly from the source inputs, full fine-tuning is usually the most accurate option. It costs more than a linear probe: every training step computes gradients for the whole network, and every task needs its own full copy of the weights.

### Partial fine-tuning
Freeze the first $$k$$ blocks and train the rest. This follows the general-to-specific picture: keep the general layers, adapt the specific ones. Fewer trained weights also mean less overfitting. And it saves memory: the frozen part needs no gradients and no optimizer state (the running averages that [[Adam]] keeps for each trained weight), and the intermediate results (activations) below the lowest trained layer need not be stored. With very little data, freeze more blocks. With more data, or target inputs that look very different from the source, freeze fewer. A softer version of the same idea is layer-wise learning-rate decay, described in the recipe below.

### LP-FT
LP-FT means "linear probing, then fine-tuning". It addresses a weakness of full fine-tuning, which starts with a good backbone but a random head. Kumar, Raghunathan, Jones, Ma and Liang (2022) observed that full fine-tuning tends to beat linear probing on test data of the same kind as the training data (**in distribution**). On test data of a different kind (**out of distribution**), such as sketches when the training images were photos, it can do *worse* than linear probing. The cause is that the backbone changes while the head is still bad, and it changes only for the kind of inputs seen in training.

**A tiny example.** The input has two numbers, $$x = (x_1, x_2)$$. The backbone computes one feature, $$b_1 x_1 + b_2 x_2$$, and the head multiplies it by $$v$$. The correct answer is always $$2(x_1 + x_2)$$. Pretraining found $$b_1 = b_2 = 1$$, so the features are already right and only the head $$v = 2$$ is missing. Now suppose every training input is $$(1, 0)$$, with answer 2, and a shifted test input is $$(0, 1)$$, also with answer 2. On the training input the feature is $$b_1 \cdot 1 + b_2 \cdot 0 = b_1$$, so the prediction is $$v\,b_1$$. Start the head at $$v = 0.5$$. The prediction is $$0.5 \cdot 1 = 0.5$$, which is too low. Now lower the squared error by gradient descent with very small steps until it is 0:

| Method | $$v$$ | $$b_1$$ | $$b_2$$ | prediction on $$(1, 0)$$ | prediction on $$(0, 1)$$ |
|---|---|---|---|---|---|
| linear probe (train $$v$$ only) | 2 | 1 | 1 | 2 | 2 |
| full fine-tuning (train all) | 1.29 | 1.55 | 1 | 2.00 | 1.29 |

Both methods fit the training input. Fine-tuning got there by raising $$v$$ and $$b_1$$ together until $$1.29 \cdot 1.55 \approx 2$$. It never changed $$b_2$$, because $$x_2$$ was always 0 in training, so $$b_2$$ had no effect on the error. On the shifted input $$(0, 1)$$ the feature is $$b_2 = 1$$, and the prediction is $$1.29 \cdot 1 = 1.29$$ instead of 2. The head fits the new $$b_1$$ and no longer fits the old $$b_2$$.

**The general case.** Now let the input $$x$$ have $$d$$ numbers and let the backbone compute $$k$$ features, each a weighted sum of them. In the example $$d = 2$$ and $$k = 1$$. Written as a matrix, the backbone is $$g_B(x) = Bx$$ with $$B \in \mathbb{R}^{k \times d}$$. The head $$v \in \mathbb{R}^{k}$$ has one weight per feature, so the prediction is $$f(x) = v^\top B x$$. With the squared loss $$L = \frac{1}{2}\sum_i (v^\top B x_i - y_i)^2$$, the gradient with respect to $$B$$ is

$$
\nabla_B L = \sum_{i=1}^{n} (v^\top B x_i - y_i)\, v\, x_i^\top .
$$

Each term is the error on one example (a number), times $$v$$, times the training input $$x_i^\top$$. So an update changes only what $$B$$ does to the training inputs and their linear combinations, a set called their span $$S$$ ([[Span, Basis and Rank]]). Take a direction $$u$$ that is perpendicular to all training inputs, so $$x_i^\top u = 0$$ for every $$i$$. Then every term of $$\nabla_B L \, u$$ is 0, and $$Bu$$ keeps its pretrained value. In the example $$S$$ is the direction $$(1, 0)$$, $$u$$ is $$(0, 1)$$, and $$Bu$$ is $$b_2$$. Training goes in the same three steps as there:

1. The head starts random, so the errors $$v^\top B x_i - y_i$$ are large. Large errors give large gradients, so $$B$$ changes a lot, but only in what it does to $$S$$.
2. The head and the features within $$S$$ adapt to each other until they fit the training data.
3. A shifted test input has a part outside $$S$$. That part goes through features that were never updated, and then through a head fitted to *changed* features. The features inside and outside $$S$$ no longer match: the pretrained features have been **distorted**.

**The fix.** If the head starts near its best value for the pretrained features, the errors start small and $$B$$ moves less. That is **LP-FT**: first train a linear probe with the backbone frozen, then fine-tune everything starting from that head, typically with a small learning rate. In the example the probe already gives $$v = 2$$, the error is 0, and fine-tuning changes nothing. So the shifted input still gets the correct answer 2.

In the experiments of Kumar et al., LP-FT beat both linear probing and full fine-tuning on average, in and out of distribution (Figure 3). The argument above is proved only for linear networks like this one. For deep networks the evidence is experimental. Since the extra linear probe costs little next to the fine-tuning itself, LP-FT is a reasonable default.

<figure class="nb-fig">
<img src="/assets/img/notebook/transfer-learning-lp-ft-accuracy.png" alt="Top: small network diagrams for pretraining, (a) fine-tuning with a randomly initialized head and backprop through all layers, (b) linear probing with frozen features and backprop stopped at the head, and (c) LP-FT, where the probe's head initializes a full fine-tune. Bottom: a table of average accuracies over 10 distribution shifts. In-distribution: fine-tuning 85.1%, linear probing 82.9%, LP-FT 85.7%. Out-of-distribution: fine-tuning 59.3%, linear probing 66.2%, LP-FT 68.9%." width="620" loading="lazy">
<figcaption>Figure 3. The three ways of training a new head on pretrained features, and their average accuracy over 10 benchmarks with a distribution shift. Fine-tuning from a random head wins in distribution (85.1% against 82.9%) but loses out of distribution (59.3% against 66.2%), as the distortion argument predicts; LP-FT, which starts fine-tuning from the trained probe, is best on both rows.
<span class="nb-credit">Source: Kumar et al. (2022), <a href="https://arxiv.org/abs/2202.10054">Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

### Parameter-efficient fine-tuning
A middle way keeps the pretrained weights frozen but adds a small number of trainable parameters to the network:

- **LoRA** adds to each chosen weight matrix the product of two thin matrices, and trains only those two.
- **Adapters** are small extra layers inserted between the frozen ones.
- **Prompt or prefix tokens** are extra vectors, learned in training, that are placed before the input.

These methods often come close to the accuracy of full fine-tuning while training a small fraction of the parameters, and only that small fraction has to be stored for each task. [[Fine-Tuning and LoRA]] gives the details, including why such thin matrices are enough and how much memory is saved.

## Linear probe versus full fine-tune of a ViT-B/16, in numbers
Take a ViT-B/16 (about 86M parameters, width $$d = 768$$, 12 blocks) and a target task with $$n = 10{,}000$$ images in 10 classes at 224×224 pixels. With patches of 16×16 pixels there are $$224/16 = 14$$ patches per side, so $$14 \times 14 = 196$$ patches. One extra token, called [CLS], collects information about the whole image. That makes $$T = 197$$ tokens ([[Vision Transformer]]).

**Forward cost per image.** A FLOP is one addition or multiplication of two numbers; a GFLOP is a billion of them. Multiplying a token by the weight matrices uses each parameter in one multiplication and one addition, so about 2 FLOPs per parameter per token. Attention also compares every token with every other one. Computing these $$T^2$$ scores takes about $$2d$$ FLOPs each, and adding up the values with the scores as weights takes about as much again, which gives $$4 T^2 d$$ per block ([[FLOPs and Memory of a Transformer]]). For 86M parameters, 197 tokens and 12 blocks:

$$
2 \times 86 \times 10^{6} \times 197 \approx 33.9 \text{ GFLOPs}, \qquad 12 \times 4 \times 197^2 \times 768 \approx 1.4 \text{ GFLOPs},
$$

about 35 GFLOPs per forward pass.

**Linear probe.** It needs one forward pass for each of the 10,000 images to compute the features: $$10^4 \times 35 \times 10^9 = 3.5 \times 10^{14}$$ FLOPs. The head has $$768 \times 10$$ weights and 10 biases, $$7{,}690$$ parameters in total. Training it on the stored features costs almost nothing next to that. Memory has to hold little more than the weights: 86M numbers in bf16, a number format with 2 bytes per number, take about 172 MB.

**Full fine-tuning for 20 epochs.** A training step costs about 3 forward passes (the backward pass is about twice the forward). An epoch is one pass over the 10,000 images. Total: $$10^4 \times 20 \times 3 \times 35 \times 10^9 = 2.1 \times 10^{16}$$ FLOPs, which is $$20 \times 3 = 60$$ times the linear probe. An A100, a data-centre GPU, can do at most about 312 trillion FLOPs per second in bf16. Assume it reaches 40% of that, about 125 trillion. Then fine-tuning takes $$2.1 \times 10^{16} / (1.25 \times 10^{14}) \approx 170$$ seconds, roughly 3 minutes, and computing the probe's features about 3 seconds. Memory differs a lot too. With [[Mixed-Precision Training]] and [[Adam]], weights, gradients and optimizer state take about 16 bytes per parameter, so 86M parameters need about 1.4 GB. The activations of every layer for every image in the batch come on top.

**Parameters per example.** Full fine-tuning trains $$86{,}000{,}000 / 10{,}000 = 8{,}600$$ parameters per training example; the probe trains $$7{,}690 / 10{,}000 \approx 0.77$$. This is why the probe rarely overfits and why fine-tuning on small data needs the care described next. The probe has one disadvantage here. Storing the features once means every image is always seen in the same form, so random crops, flips and other data augmentation cannot be used. Fine-tuning can use them.

At this scale both options are cheap; the comparison matters when the backbone has a billion parameters or more, when there are many tasks, or when you must try many candidate backbones.

## A recipe for fine-tuning

### Learning rates for the backbone
The pretrained weights are already good; a learning rate that suits training from scratch takes such large steps that it would quickly overwrite them. Typical fine-tuning learning rates are 10 to 100 times smaller than pretraining ones, and the new head often gets a larger rate than the backbone, since it starts from nothing.

**Layer-wise learning-rate decay** (LLRD) goes further and gives every block its own learning rate, smaller the closer the block is to the input. Call the learning rate of the top block $$\eta$$, number the $$L$$ blocks from the input, and pick a decay factor $$\gamma$$ between 0 and 1. Block $$l$$ is $$L - l$$ blocks below the top and gets

$$
\eta_l = \eta \, \gamma^{\,L - l}, \qquad 0 < \gamma < 1 ,
$$

so the rate is multiplied by $$\gamma$$ once for every block you go down. For a 12-block ViT with $$\gamma = 0.75$$ the middle block (6 below the top) gets $$0.75^6 \approx 0.18\,\eta$$ and the embedding (12 below) $$0.75^{12} \approx 0.03\,\eta$$; with $$\gamma = 0.65$$ these are $$0.075\,\eta$$ and $$0.006\,\eta$$. Values around 0.65 to 0.75 are common when fine-tuning self-supervised ViTs. LLRD is a gradual version of "freeze the early layers": the general layers near the input change little, the specific ones near the output change more. Tune $$\eta$$ and $$\gamma$$ on a validation split ([[Hyperparameter Tuning]]).

### Warmup
At the first step the head is random, so the errors and the gradients are large. In addition, [[Adam]] divides each step by a running estimate of the gradient's typical size, and at the start this estimate rests on very few steps and is unreliable. **Warmup** means raising the learning rate in a straight line from near 0 to its full value during the first few percent of training. The unreliable first updates are then too small to damage the backbone. LP-FT removes much of the same problem by starting from a trained head.

### BatchNorm with small batches
[[Batch Normalization]] layers shift and scale each feature using a mean and a variance. In training these come from the current batch. The layer also keeps running averages of them, which are used at test time. In a pretrained network the running averages come from pretraining, usually with large batches. Fine-tuning with a batch of 8 has two problems. A mean over 8 examples varies a lot from batch to batch, and the stored averages are gradually overwritten by these poor estimates. What to do:

- Put the BatchNorm layers in **eval mode** during fine-tuning. They then use the stored pretraining averages and leave them unchanged. The layer's own learned scale and shift can still be trained. This is the usual choice for small batches and when the target images resemble the source.
- Keep them in train mode only when batches are large enough (dozens of examples or more) and the means and variances of the target data really differ from the stored ones, so that new ones are worth estimating.
- Do not rely on gradient accumulation, which adds up the gradients of several small batches (micro-batches) before each weight update. It gives the gradient of a larger batch, but BatchNorm still computes its mean and variance from each micro-batch separately.

Layer normalization, used by Transformers, normalizes each example on its own and keeps no running averages, so it has neither problem.

### Inputs must look like pretraining inputs
The pretrained weights were fitted to inputs prepared in one particular way, so prepare the target inputs in that way too:

- **The same normalization.** Image models usually subtract a fixed mean from each colour channel and divide by a fixed standard deviation. A backbone trained on such values but given raw pixels between 0 and 1 receives numbers in a range it has never seen.
- **The same colour order.** Some libraries store red, green, blue (RGB), others blue, green, red (BGR). A mix-up gives no error, only worse features.
- **The same tokenizer** for text, because the model learned one vector per token number ([[Tokenization]]).
- **A similar resolution**, so that objects appear at about the size the filters expect.

Still, people often fine-tune at a higher resolution than in pretraining, because small details become visible and accuracy often rises. A CNN accepts any size. A ViT keeps its patch size, so the token grid changes: at 384×384 with 16-pixel patches it is $$24 \times 24 = 576$$ patches instead of $$14 \times 14 = 196$$. A ViT learns one position embedding, a vector that says "I am here", for each grid cell ([[Positional Encoding]]), and now there are more cells than embeddings. The solution is to treat the $$14 \times 14$$ grid of embeddings as a small image and enlarge it to $$24 \times 24$$, the way a photo is enlarged: each new value is computed from the old values around it (usually by bicubic interpolation). The [CLS] token has no place in the grid and keeps its embedding. The model then needs some fine-tuning at the new resolution. With [CLS] there are 577 tokens instead of 197, about $$577/197 \approx 2.9$$ times as many. The cost of comparing all pairs of tokens in attention grows with the square, $$2.9^2 \approx 8.6$$ times.

### Catastrophic forgetting and regularizing toward the pretrained weights
As fine-tuning moves the weights away from their pretrained values, the model can get worse at the source task and at inputs unlike the fine-tuning data. This is **catastrophic forgetting**. It does not matter if the model will only ever see inputs like the fine-tuning data. It does matter if the model must also handle others. Three cheap remedies:

- **Fewer, smaller steps**: lower learning rates, LLRD, early stopping, partial freezing and parameter-efficient methods all keep the weights closer to where they started.
- **L2-SP** (Li, Grandvalet and Davoine, 2018; SP stands for "starting point"): ordinary weight decay pulls the weights toward zero. Replace it, for the backbone, with a pull toward the pretrained weights $$\phi_0$$. The loss to minimize is then

$$
\mathcal{L}(\phi, W) = \mathcal{L}_{\text{task}}(\phi, W) + \frac{\alpha}{2} \lVert \phi - \phi_0 \rVert^2 + \frac{\beta}{2} \lVert W \rVert^2 .
$$

$$\mathcal{L}_{\text{task}}$$ is the usual loss on the target examples, and $$\alpha$$ and $$\beta$$ set the strength of the two penalties. The first penalty is 0 at $$\phi = \phi_0$$ and grows with the distance from it. Ordinary weight decay ([[Regularization]]) would shrink the pretrained weights even where the task gives no reason to change them. The new head has no pretrained value, so it keeps ordinary decay.
- **Weight interpolation**: average the pretrained and fine-tuned weights, $$\phi_\lambda = (1 - \lambda)\phi_0 + \lambda \phi_{\text{ft}}$$, and choose $$\lambda$$ on validation data. Here $$\lambda$$ is a mixing weight, not the weight-decay strength used earlier: $$\lambda = 0$$ gives the pretrained weights, $$\lambda = 1$$ the fine-tuned ones $$\phi_{\text{ft}}$$. Wortsman et al. (2022) call the method WiSE-FT. They tested it on models such as [[CLIP]], which can classify images before any fine-tuning. The averaged weights can be more accurate on shifted test data than the fine-tuned ones, with little loss on test data like the training data.

## How much data you need, and when not to transfer

### Learning curves
A **learning curve** shows the accuracy on the target task as the number of labelled examples grows. Compare three strategies: a linear probe, fine-tuning, and training from scratch. Which one wins depends on the amount of data. The ranges below are typical, not exact limits:

- With tens to hundreds of examples per class, the **linear probe** is hard to beat. Fine-tuning trains far too many parameters for so few examples and overfits. Training from scratch is worse still, because the features must be learned from the same few examples.
- With thousands per class, **full or partial fine-tuning** usually overtakes the probe. The gain is larger when the target inputs are very different from the source inputs, because then the frozen features fit less well.
- With very large target datasets, the gap between fine-tuning and **training from scratch** shrinks. He, Girshick and Dollár (2019) showed this for object detection, the task of finding every object in an image and drawing a box around it. They used COCO, a dataset of everyday photos with about 118,000 training images. Detectors trained from scratch matched detectors pretrained on ImageNet, under two conditions: enough training steps, and a normalization layer that works with small batches. Pretraining mainly made training faster. The match held even with 10,000 training images, but not with 3,500. There, training from scratch reached an AP of 9.3, against 16.0 with pretraining. AP, average precision, is the usual score for detectors; it goes from 0 to 100 and higher is better ([[Object Detection]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/transfer-learning-pretraining-vs-scratch.svg" alt="COCO bounding-box AP, 0 to 45, against training iterations, 0 to 5.4 times 10 to the 5, for Mask R-CNN with a ResNet-50 FPN and GroupNorm backbone, randomly initialized (purple) and ImageNet-pretrained (grey), under several learning-rate schedules. Each schedule shows a jump in AP where the learning rate drops. A vertical line near 1.8 times 10 to the 5 marks the typical fine-tuning schedule, where pretraining reaches about 40 AP and random init about 37. With longer schedules random init reaches about 41 AP, matching the pretrained model." width="480" loading="lazy">
<figcaption>Figure 4. Object-detection accuracy (AP, vertical axis) during training on the full COCO training set for a randomly initialized (purple) and an ImageNet-pretrained (grey) detector, under learning-rate schedules of increasing length; AP jumps where the learning rate is reduced. At the usual fine-tuning schedule (vertical line) pretraining is ahead, about 40 AP against 37; with about three times as many iterations, training from scratch catches up.
<span class="nb-credit">Source: He, Girshick &amp; Dollár (2019), <a href="https://arxiv.org/abs/1811.08883">Rethinking ImageNet Pre-training</a>, Fig. 1.</span></figcaption>
</figure>

So pretraining is most valuable exactly when labels are scarce, and least valuable when the target dataset is large and long training is affordable.

### When training from scratch wins
- The input is unlike anything in pretraining. Examples are spectrograms (images that show the frequencies in a sound over time), satellite images with infrared and other bands besides red, green and blue, or sensor readings over time. Even the "general" early features, such as edges and colour blobs, may then be of little use.
- The target dataset is large, so the data can teach the features directly.
- No pretrained backbone fits your constraints, for example because the model must be tiny to run on a microcontroller. Even then there is another way to use pretraining: [[Knowledge Distillation]] trains the small model to imitate the outputs of a large pretrained one.

### Negative transfer
Transfer can hurt: a pretrained model can end up worse than one trained from scratch on the same target data. This is called **negative transfer**. One cause is that source and target are so different that the pretrained weights are a worse starting point than random ones. Another is that the source data taught the model a misleading shortcut, which the target model inherits. For example, if the cows in the source photos almost always stand on grass, the model may have learned to recognize grass instead of cows. When the two kinds of data differ a lot, also train a model from scratch for comparison, and test on data like the data the model will meet in use.

## Choosing a pretrained model
- **In-domain or general.** A backbone pretrained on data from the target domain (remote-sensing images, scientific text, source code) usually beats a general one of the same size, because it has already learned to compute the features that matter for such data. A general backbone that is much larger or trained on much more data can still win. The only reliable answer is a comparison on your validation set.
- **Size.** Larger backbones usually transfer better and need fewer labels for the same accuracy, but cost more to fine-tune and to run afterwards. If the model in use must stay below a certain size or speed, compare only backbones that meet that limit, or fine-tune a large model and train a small one to imitate it (distillation).
- **Pretraining objective.** Supervised features are strongly tied to the source labels; self-supervised and image–text ([[CLIP]]) features are more general. Self-supervised backbones differ among themselves too. Those trained by filling in hidden image patches (masked image modelling) often reach high accuracy only after fine-tuning, while contrastive and image–text backbones usually do better with a linear probe. [[Self-Supervised Learning]] explains why.
- **Screening many candidates.** Linear probes (or kNN on frozen features) are a cheap way to rank candidate backbones, but the ranking under full fine-tuning can differ. Shortlist with probes, then fine-tune the top two or three. Repeat each run with several random seeds, because the difference between two backbones can be smaller than the difference between two runs of the same one ([[Experiments and Statistics]]).
- **Before you decide.** Check the input resolution and number of channels, the normalization constants, and whether the licence allows your use. Also check whether the pretraining data may contain your test examples. The model would then have seen them before, and the test score would be too high ([[Data Quality]]).

## Relation to domain adaptation and foundation models
Transfer learning assumes labelled target data. **Domain adaptation** is the related setting where the task stays the same but the input distribution changes, and the target domain has few or no labels: a model trained on photos from one camera must work on another, a sentiment model trained on product reviews must work on film reviews. Its methods include giving more weight to the source examples that look like target ones, making the features of both domains look alike, and adjusting the model while it is being used. They are covered in [[Distribution Shift]]. The two can be combined. Take a backbone pretrained on varied data, fine-tune it on labelled photos from the first camera, then adapt it with unlabelled photos from the second, often with the methods of [[Semi-Supervised Learning]].

Very large pretrained models that serve as the starting point for many tasks are often called **foundation models**. Some need no training on the target task at all, which is called **zero-shot** use. [[CLIP]], for example, turns each class name into a vector and picks the class whose vector is most similar to that of the image. A linear probe or fine-tuning on labelled target data usually improves on this. [[Language Models]] are adapted by writing instructions and examples into the input ([[In-Context Learning and Prompting]]), by parameter-efficient fine-tuning, or by full fine-tuning. In this order, both the cost and the possible change in behaviour increase. The advice is the same for all these models: start with the cheapest option that might work (zero-shot, then a linear probe), and try a more expensive one only if the validation accuracy is not good enough.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">With layer-wise learning-rate decay $$\gamma = 0.7$$ and top-block learning rate $$\eta$$, what rates do the blocks one, two and four below the top get?</summary>

The rate is multiplied by $$\gamma = 0.7$$ once for each block below the top, so one below the top gets $$0.7\,\eta$$, two below $$0.7^2 \eta = 0.49\,\eta$$, and four below $$0.7^4 \eta \approx 0.24\,\eta$$. Early, general layers move little; late, specific ones move more (see [Learning rates](#learning-rates-for-the-backbone)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can full fine-tuning from a randomly initialized head end up less robust to distribution shift than a linear probe, and what does LP-FT change?</summary>

A random head makes large errors at the start, so the backbone changes a lot, but only in the features that the training inputs use. Other features keep their pretrained values, while the head is fitted to the changed ones. A shifted input uses some of those other features, which no longer match the head, so its prediction is wrong. LP-FT trains the head first on frozen features, so fine-tuning starts with small errors and changes the features less (see [LP-FT](#lp-ft)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You fine-tune a ResNet with BatchNorm at batch size 8 and accumulate gradients over 8 steps to get an effective batch of 64. Does this fix the BatchNorm problem?</summary>

No. The weight update now uses the gradients of $$8 \times 8 = 64$$ examples, but each BatchNorm layer still computes its mean and variance from one small batch of 8 at a time. The usual fix is to keep BatchNorm in eval mode and use the stored pretrained statistics (see [BatchNorm with small batches](#batchnorm-with-small-batches)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A ViT-B/16 pretrained at 224 by 224 is fine-tuned at 448 by 448. How many tokens does it now process, and what must be done to its position embeddings?</summary>

The grid is $$448/16 = 28$$ patches per side, $$28^2 = 784$$ patches plus [CLS], 785 tokens instead of 197: about 4 times the tokens and $$4^2 = 16$$ times the cost of comparing all pairs in attention. The $$14 \times 14$$ grid of learned position embeddings is treated as a small image and enlarged to $$28 \times 28$$ by interpolation, the [CLS] embedding is kept, and the model is fine-tuned at the new resolution (see [Inputs must look like pretraining inputs](#inputs-must-look-like-pretraining-inputs)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You have about 30 labelled images per class and a strong pretrained backbone. Which strategy should you try first, and why?</summary>

A linear probe on frozen features. With tens of examples per class, fine-tuning millions of parameters overfits, while the probe trains only 769 numbers per class (768 weights and a bias for ViT-B/16) and rarely does. Try partial or full fine-tuning next, and keep it only if it gives a higher validation accuracy (see [Learning curves](#learning-curves)).

</details>

## Learn more
- [CS231n, Transfer Learning](https://cs231n.github.io/transfer-learning/): the short course note on feature extraction versus fine-tuning, and when to use which given dataset size and similarity.
- [Yosinski et al., How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792): the layer-by-layer transfer experiments on two halves of ImageNet.
- [Kumar et al., Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution](https://arxiv.org/abs/2202.10054): the feature-distortion argument and LP-FT.
- [He, Girshick and Dollár, Rethinking ImageNet Pre-training](https://arxiv.org/abs/1811.08883): when training from scratch catches up.
- [Dive into Deep Learning](https://d2l.ai/): the "Fine-Tuning" section of the Computer Vision chapter, with code.
- Li, Grandvalet and Davoine, "Explicit Inductive Bias for Transfer Learning with Convolutional Networks" (L2-SP), and Kornblith, Shlens and Le, "Do Better ImageNet Models Transfer Better?".
