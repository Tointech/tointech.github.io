---
title: Transfer Learning
updated: 2027-01-01
order: 1
tags: [limited-labels, transfer]
aliases: [Fine-Tuning Pretrained Models, Linear Probing, Feature Extraction, Domain Adaptation Basics, Pretrained Models]
---
> **Why it matters.** Almost no one trains a vision or language model from random weights for a task with a few thousand labels. They start from a network pretrained on a large dataset and adapt it: freeze it and fit a classifier on its features, or fine-tune some or all of its weights. Doing this well is mostly a matter of a few choices (what to freeze, which learning rates, how to keep the inputs consistent with pretraining), and doing it badly can cost more accuracy than any architecture change.

**Builds on:** [[Overfitting and Generalization]] · [[Regularization]] · [[Initialization and Normalization]] · [[Vision Transformer]] · [[Contrastive Learning]] · [[Pretraining and Scaling Laws]] · [[Fine-Tuning and LoRA]]<br>**Leads to:** [[Self-Supervised Learning]] · [[Semi-Supervised Learning]] · [[Active Learning]] · [[Distribution Shift]] · [[Multiple Instance Learning]] · [[Object Detection]] · [[Image Segmentation]]
{: .nb-path}

## Reusing what another task learned
Suppose you need to sort 3,000 labelled product photos into 20 categories, or to classify customer messages by intent from 5,000 labelled examples. A ViT-B/16 has about 86 million parameters. Trained from scratch on 3,000 images it would memorize them and generalize poorly ([[Overfitting and Generalization]]). Yet the same network, pretrained on millions of generic images, already computes edges, textures, object parts and whole-object features. The target task needs a new *combination* of these features, not new features.

**Transfer learning** formalizes this. A *source* task with plenty of data (supervised classification on a large dataset, [[Contrastive Learning|contrastive]] or masked-prediction [[Self-Supervised Learning|self-supervised learning]], next-token prediction for [[Language Models]]) produces parameters $$\phi_0$$. The *target* task has a small labelled set $$\{(x_i, y_i)\}_{i=1}^{n}$$. Write the model as a backbone $$g_\phi$$ that maps an input to a feature vector $$z = g_\phi(x) \in \mathbb{R}^{d}$$, followed by a head $$h_W(z) = W z + b$$ whose logits go to a [[Softmax]]. The source head is useless (its classes are wrong), so the target head is new. The question is what to do with $$\phi$$.

## Why pretrained features transfer

### General early, specific late
The first layer of almost every image network trained on natural images learns similar filters: oriented edges, colour blobs, Gabor-like patterns. They appear whatever the dataset and loss, so they are *general*. The last layers must be *specific*: they separate exactly the classes of the source task.

Yosinski, Clune, Bengio and Lipson (2014) measured where the transition happens. They split the ImageNet classes into two halves A and B, trained a convolutional network on each, then built networks for task B whose first $$n$$ layers were copied from the A network and the rest retrained. Their main findings, for that 8-layer network:

- With the copied layers **frozen**, performance on B was nearly unchanged when only the first one or two layers were copied, and dropped as more layers were copied: deeper features were more specific to A.
- Part of the drop for middle layers was not specificity but **fragile co-adaptation**: freezing the first $$n$$ layers of a network trained on B itself and retraining the rest also hurt when the cut fell in the middle, because neighbouring layers had been tuned to each other and the upper half could not relearn its side of the interface.
- Transfer degraded more when A and B were less similar (a split into man-made and natural object classes).
- With the copied layers **fine-tuned** rather than frozen, the transferred networks generalized slightly *better* than networks trained on B alone, even though B had plenty of data.

The picture to keep: early layers are broadly reusable, later ones increasingly tied to the source task, and fine-tuning recovers most of what freezing loses. The exact layer where specificity sets in depends on the architecture, the pretraining objective and how far apart the tasks are.

<figure class="nb-fig">
<img src="/assets/img/notebook/transfer-learning-yosinski-layers.svg" alt="Top-1 accuracy, 0.54 to 0.65, against the layer n at which the network is chopped and retrained, 0 to 7. A black horizontal line at about 0.625 marks the base network trained on B. The frozen self-transfer line (dark blue) dips to about 0.59 at n = 5 and recovers by n = 7, shaded as 'performance drops due to fragile co-adaptation'. The frozen transfer-from-A line (red) falls steadily to about 0.54 at n = 7, the extra drop shaded as 'performance drops due to representation specificity'. The fine-tuned self-transfer line (light blue) stays near the baseline ('fine-tuning recovers co-adapted interactions'), and the fine-tuned transfer line (light red) stays above it at about 0.64 ('transfer + fine-tuning improves generalization')." width="600" loading="lazy">
<figcaption>Figure 1. Yosinski et al.'s experiment: accuracy on task B when the first n layers are copied (from a network trained on B itself, blue, or on the disjoint task A, red) and the rest retrained. Dark lines keep the copied layers frozen, light lines fine-tune them. The blue dip in the middle layers is co-adaptation, the further red drop at deep layers is specificity, and fine-tuned transfer from A stays above the baseline at every n.
<span class="nb-credit">Source: Yosinski et al. (2014), <a href="https://arxiv.org/abs/1411.1792">How transferable are features in deep neural networks?</a>, Fig. 2 (bottom).</span></figcaption>
</figure>

### What makes a backbone good to transfer
Features transfer well when the source data covers the variation the target task needs. Models pretrained on more and more diverse data transfer better, and larger models usually do too. Kornblith, Shlens and Le (2019) compared 16 ImageNet classifiers on 12 target datasets and found that ImageNet accuracy predicts transfer accuracy closely, both with frozen features (correlation 0.99) and after fine-tuning (0.96). With frozen features the relation depends on the training recipe, though: many common regularizers raise ImageNet accuracy a little but make the features transfer much worse. Self-supervised and image–text pretraining ([[CLIP]]) avoid committing the features to a fixed label set, which often makes them better starting points when the target classes are far from the source classes.

## What to freeze and what to train
Figure 2 shows the common choices for a network with an embedding layer, a stack of blocks and a head.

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
<figcaption>Figure 2. Transfer options, from cheapest (top) to most flexible. The head is always new for a new label set. LLRD is layer-wise learning-rate decay: earlier layers get smaller learning rates. LP-FT trains the head first with the backbone frozen, then fine-tunes everything starting from that head.</figcaption>
</figure>

### Feature extraction and linear probing
Freeze $$\phi = \phi_0$$, compute $$z_i = g_{\phi_0}(x_i)$$ once for every training example, and fit a linear classifier on the cached features:

$$
\min_{W, b} \; \frac{1}{n} \sum_{i=1}^{n} -\log \mathrm{softmax}(W z_i + b)_{y_i} \;+\; \frac{\lambda}{2} \lVert W \rVert_F^2 .
$$

This is multinomial [[Logistic Regression]] on fixed inputs: convex, fast, with one hyperparameter $$\lambda$$ worth tuning on a validation split. When it is used to *measure* how good representations are, it is called a **linear probe**; a [[k-Nearest Neighbors]] classifier on the same features is a common alternative that needs no training at all. Linear probing cannot adapt the features, so it falls short when the target task depends on details the pretrained features discard (a fine-grained distinction between visually similar classes, a different imaging modality). Its strengths: little overfitting risk, minutes of compute, and the backbone stays intact.

### Full fine-tuning
Initialize $$\phi = \phi_0$$, initialize $$W$$ randomly (or at zero), and train everything on the target loss with a small learning rate. With a few thousand examples or more and a target domain not too close to the source, full fine-tuning is usually the most accurate option. It costs a full backward pass per step and a full copy of the weights per task.

### Partial fine-tuning
Freeze the first $$k$$ blocks and train the rest. This follows the general-to-specific picture: keep the general layers, adapt the specific ones. It saves memory (no gradients or optimizer state for the frozen part, and no stored activations below the lowest trained layer) and reduces overfitting. With very little data, freeze more; with more data or a distant target domain, freeze less. A softer version of the same idea is layer-wise learning-rate decay, described in the recipe below.

### LP-FT
Full fine-tuning starts with a good backbone and a random head. Kumar, Raghunathan, Jones, Ma and Liang (2022) observed that it tends to beat linear probing on the target distribution, but can do *worse* than linear probing on shifted test distributions. The cause is that the backbone changes while the head is still bad, and it changes only for the kind of inputs seen in training.

**A tiny example.** The input has two numbers, $$x = (x_1, x_2)$$. The backbone computes one feature, $$b_1 x_1 + b_2 x_2$$, and the head multiplies it by $$v$$. The correct answer is always $$2(x_1 + x_2)$$. Pretraining found $$b_1 = b_2 = 1$$, so the features are already right and only the head $$v = 2$$ is missing. Now suppose every training input is $$(1, 0)$$, with answer 2, and a shifted test input is $$(0, 1)$$, also with answer 2. Start the head at $$v = 0.5$$ and train with very small steps:

| Method | $$v$$ | $$b_1$$ | $$b_2$$ | prediction on $$(1, 0)$$ | prediction on $$(0, 1)$$ |
|---|---|---|---|---|---|
| linear probe (train $$v$$ only) | 2 | 1 | 1 | 2 | 2 |
| full fine-tuning (train all) | 1.29 | 1.55 | 1 | 2.00 | 1.29 |

Both methods fit the training input. Fine-tuning got there by changing $$v$$ and $$b_1$$ together. It never changed $$b_2$$, because $$x_2$$ was always 0 in training. The head now fits the new $$b_1$$ and no longer fits the old $$b_2$$, so the shifted input gets the wrong answer.

**The general case.** Take a linear backbone $$g_B(x) = Bx$$ with $$B \in \mathbb{R}^{k \times d}$$ and a head $$v \in \mathbb{R}^{k}$$. The prediction is $$f(x) = v^\top B x$$, trained with squared loss $$L = \frac{1}{2}\sum_i (v^\top B x_i - y_i)^2$$. The gradient with respect to $$B$$ is

$$
\nabla_B L = \sum_{i=1}^{n} (v^\top B x_i - y_i)\, v\, x_i^\top .
$$

Each term contains a training input $$x_i^\top$$. So an update changes what $$B$$ does to the training inputs and their combinations, a set of directions called their span $$S$$ ([[Span, Basis and Rank]]). For a direction $$u$$ orthogonal to $$S$$, $$\nabla_B L \, u = 0$$, and $$Bu$$ keeps its pretrained value, just as $$b_2$$ did. Training then goes as in the example:

1. The head starts random, so the errors $$v^\top B x_i - y_i$$ are large, and $$B$$ moves a lot, along $$S$$ only.
2. The head and the features within $$S$$ adapt to each other until they fit the training data.
3. A shifted test input has a part outside $$S$$. That part goes through features that were never updated, and then through a head fitted to *changed* features. The features inside and outside $$S$$ no longer match: the pretrained features have been **distorted**.

**The fix.** If the head starts near its best value for the pretrained features, the errors start small and $$B$$ moves less. That is **LP-FT**: first train a linear probe with the backbone frozen, then fine-tune everything starting from that head, typically with a small learning rate. In the example the probe already gives $$v = 2$$, the error is 0, and fine-tuning changes nothing.

In their experiments LP-FT beat both on average, in and out of distribution (Figure 3). The analysis is for linear networks; for deep networks it is a well-supported heuristic, and LP-FT is cheap enough to try by default.

<figure class="nb-fig">
<img src="/assets/img/notebook/transfer-learning-lp-ft-accuracy.png" alt="Top: small network diagrams for pretraining, (a) fine-tuning with a randomly initialized head and backprop through all layers, (b) linear probing with frozen features and backprop stopped at the head, and (c) LP-FT, where the probe's head initializes a full fine-tune. Bottom: a table of average accuracies over 10 distribution shifts. In-distribution: fine-tuning 85.1%, linear probing 82.9%, LP-FT 85.7%. Out-of-distribution: fine-tuning 59.3%, linear probing 66.2%, LP-FT 68.9%." width="620" loading="lazy">
<figcaption>Figure 3. The three ways of training a new head on pretrained features, and their average accuracy over 10 benchmarks with a distribution shift. Fine-tuning from a random head wins in distribution (85.1% against 82.9%) but loses out of distribution (59.3% against 66.2%), as the distortion argument predicts; LP-FT, which starts fine-tuning from the trained probe, is best on both rows.
<span class="nb-credit">Source: Kumar et al. (2022), <a href="https://arxiv.org/abs/2202.10054">Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

### Parameter-efficient fine-tuning
A middle ground freezes the backbone but adds a small number of trainable parameters inside it: low-rank updates (LoRA), adapters, prompt or prefix tokens. They reach accuracy close to full fine-tuning with a small fraction of the trainable parameters and one small file per task. The details, including why low rank suffices and the memory arithmetic, are in [[Fine-Tuning and LoRA]].

## Linear probe versus full fine-tune of a ViT-B/16, in numbers
Take a ViT-B/16 (about 86M parameters, width $$d = 768$$, 12 blocks) and a target task with $$n = 10{,}000$$ images in 10 classes at 224×224 pixels. The image becomes $$14 \times 14 = 196$$ patches plus a [CLS] token, so $$T = 197$$ tokens ([[Vision Transformer]]).

**Forward cost per image.** A FLOP is one addition or multiplication of two numbers; a GFLOP is a billion of them. Matrix multiplies cost about 2 FLOPs per parameter per token ([[FLOPs and Memory of a Transformer]]); attention scores and weighted sums add about $$4 T^2 d$$ per layer:

$$
2 \times 86 \times 10^{6} \times 197 \approx 33.9 \text{ GFLOPs}, \qquad 12 \times 4 \times 197^2 \times 768 \approx 1.4 \text{ GFLOPs},
$$

about 35 GFLOPs per forward pass.

**Linear probe.** One forward pass per image to cache features: $$10^4 \times 35 \times 10^9 \approx 3.5 \times 10^{14}$$ FLOPs. The head has $$768 \times 10 + 10 = 7{,}690$$ parameters, and training it on cached features is negligible. Only inference-mode weights need to be in memory (about 172 MB in bf16, a number format with 2 bytes per number).

**Full fine-tuning for 20 epochs.** A training step costs about 3 forward passes (the backward pass is about twice the forward). Total: $$10^4 \times 20 \times 3 \times 35 \times 10^9 \approx 2.1 \times 10^{16}$$ FLOPs, 60 times the linear probe. On one A100 (a data-centre GPU that can do at most about 312 trillion FLOPs per second in bf16) at an assumed 40% utilization this is roughly 3 minutes, against a few seconds of feature extraction. Memory is the bigger difference: with [[Mixed-Precision Training]] and [[Adam]] at about 16 bytes per parameter, 86M parameters need about 1.4 GB for weights, gradients and optimizer state, plus activations for every layer of every image in the batch.

**Parameters per example.** Full fine-tuning updates 8,600 parameters per training example; the probe fits fewer than one. This is why the probe rarely overfits and why fine-tuning on small data needs the care described next. (One catch: caching features rules out data augmentation, which fine-tuning can use.)

At this scale both options are cheap; the comparison matters when the backbone is 1B+ parameters, when there are many tasks, or when you must try many candidate backbones.

## A recipe for fine-tuning

### Learning rates for the backbone
The pretrained weights are already good; a learning rate that suits training from scratch would wreck them in the first few hundred steps. Typical fine-tuning learning rates are 10 to 100 times smaller than pretraining ones, and the new head often gets a larger rate than the backbone, since it starts from nothing.

**Layer-wise learning-rate decay** (LLRD) makes this graded. With $$L$$ blocks numbered from the input, block $$l$$ gets

$$
\eta_l = \eta \, \gamma^{\,L - l}, \qquad 0 < \gamma < 1 ,
$$

so the top block trains at $$\eta$$ and each block below at a factor $$\gamma$$ less. For a 12-block ViT with $$\gamma = 0.75$$ the middle block (6 below the top) gets $$0.75^6 \approx 0.18\,\eta$$ and the embedding (12 below) $$0.75^{12} \approx 0.03\,\eta$$; with $$\gamma = 0.65$$ these are $$0.075\,\eta$$ and $$0.006\,\eta$$. Values around 0.65 to 0.75 are common when fine-tuning self-supervised ViTs. LLRD is the continuous version of "freeze early layers": general layers move little, specific ones move more. Tune $$\eta$$ and $$\gamma$$ on a validation split ([[Hyperparameter Tuning]]).

### Warmup
At step 0 the head is random and its gradients are large and noisy; [[Adam]]'s second-moment estimate is also based on very few steps. A short linear warmup (a few percent of training) keeps these first updates from damaging the backbone. LP-FT removes much of the same problem by starting from a trained head.

### BatchNorm with small batches
[[Batch Normalization]] layers carry running means and variances estimated during pretraining with large batches. Fine-tuning with a batch of 8 has two problems: batch statistics from 8 examples are noisy, and the running averages get overwritten with estimates from a small, possibly unrepresentative set. Common fixes:

- Put the BatchNorm layers in **eval mode** during fine-tuning: use the stored pretrained statistics, optionally still training the affine scale and shift. This is the usual choice for small batches and when the target images resemble the source.
- Keep them in train mode only when batches are large enough (dozens of examples or more) and the target statistics really differ, so that new statistics are worth estimating.
- Accumulating gradients does not help: it enlarges the effective batch for the gradient, but BatchNorm still sees each micro-batch separately.

Layer normalization, used by Transformers, normalizes each example on its own and has no running statistics, so it has none of these issues.

### Inputs must look like pretraining inputs
The features are only valid for inputs processed exactly as in pretraining. Use the same per-channel normalization (an ImageNet-normalized backbone given unnormalized pixels in $$[0, 1]$$ receives inputs whose statistics it has never seen), the same colour order (RGB vs BGR), the same tokenizer for text ([[Tokenization]]), and a similar resolution.

Changing resolution is common anyway: fine-tuning at higher resolution often helps. A CNN accepts any size. A ViT keeps its patch size, so the token grid changes: at 384×384 with 16-pixel patches it is $$24 \times 24 = 576$$ patches instead of $$14 \times 14 = 196$$. Each learned position embedding belongs to one grid cell ([[Positional Encoding]]), so the $$14 \times 14$$ grid of embeddings is reshaped to an image and resized to $$24 \times 24$$ by 2D (usually bicubic) interpolation; the [CLS] embedding is kept as is. The model then needs some fine-tuning at the new resolution, at about $$577/197 \approx 2.9$$ times the token count and $$8.6$$ times the attention cost.

### Catastrophic forgetting and regularizing toward the pretrained weights
Fine-tuning on a narrow task can erase what made the backbone general: accuracy on the source task, and robustness to shifts, degrade as the weights drift. This is **catastrophic forgetting**. It matters when the model must keep working beyond the fine-tuning data. Three cheap remedies:

- **Fewer, smaller steps**: lower learning rates, LLRD, early stopping, partial freezing, parameter-efficient methods.
- **L2-SP** (Li, Grandvalet and Davoine, 2018): replace ordinary weight decay, which pulls weights toward zero, with a pull toward the starting point,

$$
\mathcal{L}(\phi, W) = \mathcal{L}_{\text{task}}(\phi, W) + \frac{\alpha}{2} \lVert \phi - \phi_0 \rVert^2 + \frac{\beta}{2} \lVert W \rVert^2 .
$$

Weight decay toward zero ([[Regularization]]) actively destroys pretrained information; the L2-SP term only resists moving away from it. The new head, which has no pretrained value, keeps ordinary decay.
- **Weight interpolation**: average the pretrained and fine-tuned weights, $$\phi_\lambda = (1 - \lambda)\phi_0 + \lambda \phi_{\text{ft}}$$, and choose $$\lambda$$ on validation data. Wortsman et al. (2022, WiSE-FT) showed that for zero-shot models such as CLIP this can improve robustness to shift with little loss on the target distribution.

## How much data you need, and when not to transfer

### Learning curves
Plot target accuracy against the number of labelled examples for three strategies (an illustrative picture, typical rather than universal):

- With tens to hundreds of examples per class, the **linear probe** is hard to beat. Fine-tuning has too many free parameters for the signal, and training from scratch fails.
- With thousands, **full or partial fine-tuning** usually overtakes the probe, by more when the target domain is far from the source.
- With very large target datasets, the gap between fine-tuning and **training from scratch** shrinks. He, Girshick and Dollár (2019) trained object detectors on COCO (about 118k images) from scratch and, given enough training iterations and normalization that works with small batches, matched ImageNet-pretrained models; pretraining mainly sped up convergence. The match held even with 10,000 training images, but it broke at 3,500, where training from scratch reached 9.3 AP against 16.0 with pretraining.

<figure class="nb-fig">
<img src="/assets/img/notebook/transfer-learning-pretraining-vs-scratch.svg" alt="COCO bounding-box AP, 0 to 45, against training iterations, 0 to 5.4 times 10 to the 5, for Mask R-CNN with a ResNet-50 FPN and GroupNorm backbone, randomly initialized (purple) and ImageNet-pretrained (grey), under several learning-rate schedules. Each schedule shows a jump in AP where the learning rate drops. A vertical line near 1.8 times 10 to the 5 marks the typical fine-tuning schedule, where pretraining reaches about 40 AP and random init about 37. With longer schedules random init reaches about 41 AP, matching the pretrained model." width="480" loading="lazy">
<figcaption>Figure 4. Object-detection accuracy on the full COCO training set for a randomly initialized (purple) and an ImageNet-pretrained (grey) detector, under learning-rate schedules of increasing length; AP jumps where the learning rate is reduced. At the usual fine-tuning schedule (vertical line) pretraining is clearly ahead; with about three times as many iterations, training from scratch catches up.
<span class="nb-credit">Source: He, Girshick &amp; Dollár (2019), <a href="https://arxiv.org/abs/1811.08883">Rethinking ImageNet Pre-training</a>, Fig. 1.</span></figcaption>
</figure>

So pretraining is most valuable exactly when labels are scarce, and least valuable when the target dataset is large and long training is affordable.

### When training from scratch wins
- The input is unlike anything in pretraining: spectrograms, multispectral satellite bands, sensor time series, very different resolutions. The early "general" features may not apply.
- The target dataset is large, so the data can teach the features directly.
- Architecture constraints rule out available backbones (a tiny model for a microcontroller, an unusual number of input channels). Even then, [[Knowledge Distillation]] from a large pretrained model can transfer its knowledge into a small one.

### Negative transfer
Transfer can hurt: a pretrained model can end up worse than one trained from scratch on the same target data. This happens when the source and target are dissimilar enough that the pretrained features point the optimization in an unhelpful direction, or when the source data carries a bias (a shortcut feature, a spurious correlation) that the target model inherits. Always compare against a from-scratch baseline when the domains differ a lot, and evaluate on data that reflects deployment.

## Choosing a pretrained model
- **In-domain or general.** A backbone pretrained on data from the target domain (remote-sensing images, scientific text, source code) usually beats a general one of the same size, because its features already encode the right variation. A general backbone that is much larger or trained on much more data can still win. The only reliable answer is a comparison on your validation set.
- **Size.** Larger backbones usually transfer better and need fewer labels for the same accuracy, but cost more to fine-tune and to serve. If the deployment budget is fixed, compare at that budget, or fine-tune a large model and distil it.
- **Pretraining objective.** Supervised features are strongly tied to the source labels; self-supervised and image–text ([[CLIP]]) features are more general. Masked-image-modelling features often need fine-tuning to shine, while contrastive and image–text features are usually stronger under a linear probe.
- **Screening many candidates.** Linear probes (or kNN on frozen features) are a cheap way to rank candidate backbones, but the ranking under full fine-tuning can differ. Shortlist with probes, then fine-tune the top two or three. Report the comparison with repeated seeds ([[Experiments and Statistics]]).
- **Practicalities.** Input resolution and channels, normalization constants, licence, and whether the pretraining data may overlap with your test set (a form of leakage; [[Data Quality]]).

## Relation to domain adaptation and foundation models
Transfer learning assumes labelled target data. **Domain adaptation** is the related setting where the task stays the same but the input distribution changes, and the target domain has few or no labels: a model trained on photos from one camera must work on another, a sentiment model trained on product reviews must work on film reviews. Its methods (importance weighting, aligning feature distributions, test-time adaptation) are covered in [[Distribution Shift]]. In practice the two combine: pretrain broadly, fine-tune on the labelled source domain, then adapt to the target domain with its unlabelled data, often using [[Semi-Supervised Learning]].

Very large pretrained models, often called **foundation models**, push transfer to its limit. [[CLIP]] classifies into new classes with no target training at all (zero-shot), by turning class names into classifier weights; a linear probe or fine-tune on top usually improves further. [[Language Models]] are adapted by prompting ([[In-Context Learning and Prompting]]), parameter-efficient fine-tuning, or full fine-tuning, in increasing order of cost and of how far the behaviour can move. The ladder is the same as in Figure 2: start with the cheapest option that might work (zero-shot, then a linear probe), and move down only when validation accuracy says so.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">With layer-wise learning-rate decay $$\gamma = 0.7$$ and top-block learning rate $$\eta$$, what rates do the blocks one, two and four below the top get?</summary>

Block $$l$$ gets $$\eta\,\gamma^{L-l}$$, so one below the top gets $$0.7\,\eta$$, two below $$0.7^2 \eta = 0.49\,\eta$$, and four below $$0.7^4 \eta \approx 0.24\,\eta$$. Early, general layers move little; late, specific ones move more (see [Learning rates](#learning-rates-for-the-backbone)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can full fine-tuning from a randomly initialized head end up less robust to distribution shift than a linear probe, and what does LP-FT change?</summary>

A random head makes the early residuals large, so the backbone moves a lot, but only along the directions spanned by the training inputs. Features outside that span keep their pretrained values while the head is fitted to the changed ones, so shifted inputs meet inconsistent features. LP-FT trains the head first on frozen features, so fine-tuning starts with small residuals and distorts the features less (see [LP-FT](#lp-ft)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You fine-tune a ResNet with BatchNorm at batch size 8 and accumulate gradients over 8 steps to get an effective batch of 64. Does this fix the BatchNorm problem?</summary>

No. Accumulation enlarges the batch for the gradient, but each BatchNorm layer still computes its statistics from each micro-batch of 8. The usual fix is to keep BatchNorm in eval mode and use the stored pretrained statistics (see [BatchNorm with small batches](#batchnorm-with-small-batches)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A ViT-B/16 pretrained at 224 by 224 is fine-tuned at 448 by 448. How many tokens does it now process, and what must be done to its position embeddings?</summary>

The grid is $$448/16 = 28$$ patches per side, $$28^2 = 784$$ patches plus [CLS], 785 tokens instead of 197: about 4 times the tokens and 16 times the attention cost. The $$14 \times 14$$ grid of learned position embeddings is reshaped to an image and interpolated to $$28 \times 28$$, the [CLS] embedding is kept, and the model is fine-tuned at the new resolution (see [Inputs must look like pretraining inputs](#inputs-must-look-like-pretraining-inputs)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You have about 30 labelled images per class and a strong pretrained backbone. Which strategy should you try first, and why?</summary>

A linear probe on frozen features. With tens of examples per class, fine-tuning millions of parameters overfits the little signal there is, while the probe fits only a few thousand weights and rarely overfits. Move to partial or full fine-tuning only if validation accuracy says the features need adapting (see [Learning curves](#learning-curves)).

</details>

## Learn more
- [CS231n, Transfer Learning](https://cs231n.github.io/transfer-learning/): the short course note on feature extraction versus fine-tuning, and when to use which given dataset size and similarity.
- [Yosinski et al., How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792): the layer-by-layer transfer experiments on two halves of ImageNet.
- [Kumar et al., Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution](https://arxiv.org/abs/2202.10054): the feature-distortion argument and LP-FT.
- [He, Girshick and Dollár, Rethinking ImageNet Pre-training](https://arxiv.org/abs/1811.08883): when training from scratch catches up.
- [Dive into Deep Learning](https://d2l.ai/): the "Fine-Tuning" section of the Computer Vision chapter, with code.
- Li, Grandvalet and Davoine, "Explicit Inductive Bias for Transfer Learning with Convolutional Networks" (L2-SP), and Kornblith, Shlens and Le, "Do Better ImageNet Models Transfer Better?".
