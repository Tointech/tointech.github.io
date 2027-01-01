---
title: Object Detection
updated: 2027-01-01
order: 5
tags: [vision, detection]
aliases: [Detection, Faster R-CNN, YOLO, DETR, Non-Maximum Suppression, NMS, mAP, Intersection over Union, IoU]
---
> **Why it matters.** A classifier says *what* is in a photo; a detector says what is there, *where*, and *how many*: every car, pedestrian and traffic light in a street scene, each with its own box. That turns vision into something a program can act on, from counting vehicles in satellite images to steering a car. Detection also introduces ideas that reappear across vision: anchors, intersection over union, non-maximum suppression, set prediction and mean average precision.

**Builds on:** [[Convolutional Neural Networks]] · [[Transfer Learning]] · [[Loss Functions]] · [[Evaluation Metrics]] · [[Transformer]] · [[Attention]]<br>**Leads to:** [[Image Segmentation]] · [[Vision-Language Models]] · [[Data Quality]]
{: .nb-path}

## What a detector outputs
An image classifier maps an image to one label. A detector maps an image to a **variable-length list** of detections, each a triple

$$
(\, b,\ c,\ s \,), \qquad b = (x_1, y_1, x_2, y_2), \quad c \in \{1, \dots, K\}, \quad s \in [0, 1] ,
$$

a box $$b$$ (here its top-left and bottom-right corners, in pixels), a class $$c$$ out of $$K$$, and a confidence score $$s$$. A photo of an empty road gives an empty list; a busy crossing gives fifty entries.

This is harder than classification in three ways: the number of outputs is not fixed, objects come at every scale (a car filling the frame, a pedestrian 20 pixels tall), and the output mixes classification (which class) with regression (four coordinates).

Boxes are written in several conventions: corners $$(x_1, y_1, x_2, y_2)$$, corner plus size $$(x, y, w, h)$$ as in the COCO annotation files, or centre plus size $$(c_x, c_y, w, h)$$, in pixels or normalized to $$[0, 1]$$. Mixing them up is the most common bug in detection code (see [Pitfalls](#pitfalls)).

## Intersection over union
To say whether a predicted box "hits" an object we need a measure of overlap between two boxes. The standard one is **intersection over union** (IoU, also called the Jaccard index): the area they share divided by the area they cover together.

$$
\mathrm{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|} .
$$

IoU is 1 for identical boxes and 0 for disjoint ones, and it does not depend on image size: a 10-pixel error matters a lot for a small box and little for a large one. For axis-aligned boxes the intersection is itself a box, with width $$\max(0, \min(x_2, x_2') - \max(x_1, x_1'))$$ and the same for height.

**By hand.** Take $$A = (0, 0, 4, 4)$$ and shift a copy right by half its width: $$B = (2, 0, 6, 4)$$. The intersection is $$2 \times 4 = 8$$, the union $$16 + 16 - 8 = 24$$, so $$\mathrm{IoU} = 8/24 = 0.33$$. A box that is off by half its width scores only one third, below the usual "hit" threshold of 0.5. IoU is a strict measure.

IoU is also used as a loss, $$1 - \mathrm{IoU}$$, but it gives no gradient when the boxes do not overlap. **Generalized IoU** fixes that by subtracting the fraction of the smallest enclosing box $$C$$ that neither box covers: $$\mathrm{GIoU} = \mathrm{IoU} - \lvert C \setminus (A \cup B) \rvert / \lvert C \rvert$$. For $$(0, 0, 2, 2)$$ and $$(3, 0, 5, 2)$$ the IoU is 0, $$C$$ is $$5 \times 2 = 10$$ and the union 8, so $$\mathrm{GIoU} = -0.2$$; moving the boxes closer raises it even before they touch.

<figure class="nb-fig">
<svg viewBox="0 0 640 260" width="640" role="img" aria-label="Panel a: two 4 by 4 boxes A and B overlapping by half their width, with the shared area shaded; IoU equals 8 over 24, 0.33. Panel b: non-maximum suppression; before, four car boxes A, B, C, D with scores, three of them nearly on top of each other; after, only A and C remain.">
<text class="tb" x="20" y="28">a</text><text class="t" x="36" y="28">IoU of two 4×4 boxes</text>
<rect class="f3" x="100" y="60" width="60" height="120" fill-opacity="0.35"/>
<rect class="c1 thick" x="40" y="60" width="120" height="120"/>
<rect class="c2 thick" x="100" y="60" width="120" height="120"/>
<text class="t tc" x="70" y="125">A</text><text class="t tc" x="190" y="125">B</text>
<text class="ts tc" x="130" y="125">A∩B</text>
<text class="ts" x="40" y="204">intersection = 2 × 4 = 8</text>
<text class="ts" x="40" y="220">union = 16 + 16 − 8 = 24</text>
<text class="t" x="40" y="240">IoU = 8 / 24 = 0.33</text>
<text class="tb" x="270" y="28">b</text><text class="t" x="286" y="28">Non-maximum suppression, threshold 0.5</text>
<text class="ts tc" x="356" y="56">before</text><text class="ts tc" x="546" y="56">after</text>
<line class="grid" x1="450" y1="48" x2="450" y2="240"/>
<rect class="c2 dash" x="288" y="70" width="68" height="60"/>
<rect class="c2" x="284" y="78" width="80" height="60"/>
<rect class="c3 thick" x="352" y="82" width="80" height="60"/>
<rect class="c1 thick" x="280" y="74" width="80" height="60"/>
<text class="ts" x="268" y="84">A</text><text class="ts" x="320" y="66">D</text><text class="ts" x="366" y="152">B</text><text class="ts tc" x="410" y="116">C</text>
<text class="ts" x="270" y="176">A 0.95  highest: keep</text>
<text class="ts" x="270" y="192">B 0.90  IoU with A 0.80: remove</text>
<text class="ts" x="270" y="208">C 0.80  IoU with A 0.05: keep</text>
<text class="ts" x="270" y="224">D 0.60  IoU with A 0.75: remove</text>
<rect class="c1 thick" x="470" y="74" width="80" height="60"/>
<rect class="c3 thick" x="542" y="82" width="80" height="60"/>
<text class="ts tc" x="510" y="108">A</text><text class="ts tc" x="595" y="116">C</text>
<text class="ts tc" x="546" y="176">two cars, one box each</text>
</svg>
<figcaption>Figure 1. (a) IoU of a box and a copy shifted by half its width: only 0.33. (b) Non-maximum suppression on four "car" detections. A has the top score and is kept; B and D overlap it with IoU above 0.5 and are removed; C belongs to the neighbouring car (IoU 0.05 with A) and survives. The worked numbers are in the section on NMS.</figcaption>
</figure>

## From classification to detection
The obvious detector is a classifier run on many windows: move a box of several sizes and shapes across the image, classify each crop as "car", "person", ..., or "background", and keep the confident ones. It works, but there are hundreds of thousands of windows per image. Every modern detector is a way of doing this search cheaply, and they fall into two families.

- **Two-stage** detectors first propose a few hundred to a few thousand candidate regions that probably contain *some* object, then classify and refine each one.
- **One-stage** detectors predict classes and boxes directly at every position of a feature map, in one pass.

Both start from a CNN (or [[Vision Transformer]]) **backbone** pre-trained on image classification, or more recently without labels ([[Self-Supervised Learning]]), and fine-tuned for detection; detection datasets are small compared to classification ones, so [[Transfer Learning]] is the default.

## Two-stage detectors
The R-CNN line shows the design converging in three steps.

1. **R-CNN** (2014) took about 2,000 region proposals from a classical algorithm (selective search), warped each crop to a fixed size, ran a CNN on every crop separately, and classified the features. Accurate for its time, but with one CNN pass per proposal it took tens of seconds per image.
2. **Fast R-CNN** (2015) ran the CNN *once* on the whole image and cut each proposal out of the shared feature map with **RoI pooling**, which max-pools any rectangle of the map into a fixed grid (7×7) so that a small head can classify it and regress a refined box. Now the classical proposal step was the bottleneck.
3. **Faster R-CNN** (2015) replaced it with a learned **region proposal network** (RPN) that shares the backbone's features. The whole detector is now one network, running at about 5 frames per second on a GPU with a VGG-16 backbone. The paper trained the two parts in alternation; current libraries train them together, by adding up their losses.

<figure class="nb-fig">
<img src="/assets/img/notebook/object-detection-faster-rcnn.png" alt="Diagram stacked from bottom to top: an input image of a road with cyclists, a box labelled conv layers, a black feature map, an arrow to a white sheet labelled proposals with three rectangles (the Region Proposal Network), and arrows from both the proposals and the feature map to a second black map labelled RoI pooling with the same rectangles, topped by an arrow labelled classifier." width="380" loading="lazy">
<figcaption>Figure 2. Faster R-CNN. Shared convolutional layers turn the image into feature maps; the region proposal network reads them and proposes boxes; RoI pooling cuts each proposal out of the same feature maps; a classifier labels each region and refines its box.
<span class="nb-credit">Source: Ren, He, Girshick and Sun (2015), <a href="https://arxiv.org/abs/1506.01497">Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks</a>, NeurIPS 2015, Fig. 2.</span></figcaption>
</figure>

### Anchors and the region proposal network
A network has a fixed number of outputs, but an image can hold any number of objects anywhere. **Anchors** solve this. They are reference boxes of fixed sizes and shapes, placed at every position of the feature map before the image is seen. Each anchor is a slot with a known position and shape, and the network answers two questions about it: does this slot hold an object, and how should the box be moved and resized to fit it?

**How many slots.** The RPN runs a small 3×3 convolution over the backbone's feature map. At every position it considers $$k$$ anchors centred there. In the paper these are 3 scales (box areas $$128^2$$, $$256^2$$, $$512^2$$ pixels) times 3 aspect ratios (1:1, 1:2, 2:1), so $$k = 9$$. For a 1000×600 image the stride-16 feature map, with one position every 16 pixels, is about 60×40. That gives roughly $$60 \cdot 40 \cdot 9 \approx 20{,}000$$ anchors. For each one the RPN outputs an objectness score ("object or background?") and four offsets.

**Which slots hold an object.** Training labels come from IoU with the ground-truth boxes, the boxes drawn by annotators:

- An anchor is **positive** if its IoU with some ground-truth box is above 0.7, or if it is the best anchor for that box.
- It is **negative** if its IoU with every box is below 0.3.
- It is ignored otherwise.

**What the offsets say.** Take an anchor with centre $$(100, 100)$$ and size $$128 \times 128$$, and a car with centre $$(110, 92)$$ and size $$160 \times 128$$. The box must move 10 pixels right and 8 pixels up, and grow 1.25 times wider. A shift of 10 pixels is large for a small anchor and small for a large one, so the shifts are divided by the anchor's size: $$10/128 = 0.078$$ and $$-8/128 = -0.0625$$. For the size, the network predicts the logarithm of the ratio: $$\log 1.25 = 0.223$$ for the width and $$\log 1 = 0$$ for the height.

In general, with anchor centre $$(x_a, y_a)$$ and size $$(w_a, h_a)$$, the targets for a ground-truth box $$(x, y, w, h)$$ (centre and size) are

$$
t_x = \frac{x - x_a}{w_a}, \qquad t_y = \frac{y - y_a}{h_a}, \qquad t_w = \log \frac{w}{w_a}, \qquad t_h = \log \frac{h}{h_a} .
$$

They are small numbers near zero, whatever the image scale, and such targets are easy for a regression head.

The RPN's proposals are pruned with non-maximum suppression (below) to about 300 at test time; the second stage then classifies each one into $$K$$ classes plus background and regresses a final box. Both stages use the same kind of loss, a classification term plus a box term counted only for foreground boxes:

$$
\mathcal{L} = \mathcal{L}_{\text{cls}}(p, c^\ast) + \lambda\, [c^\ast \ge 1]\, \mathcal{L}_{\text{box}}(t, t^\ast) ,
$$

with [[Cross-Entropy and KL Divergence|cross-entropy]] for $$\mathcal{L}_{\text{cls}}$$ and the **smooth L1** loss ($$0.5\,x^2$$ for $$\lvert x \rvert < 1$$, $$\lvert x \rvert - 0.5$$ otherwise) on each offset for $$\mathcal{L}_{\text{box}}$$: quadratic near zero, linear for large errors, so a few bad boxes do not dominate (see [[Loss Functions]]).

Objects of very different sizes are handled by a **feature pyramid network** (FPN): the backbone's coarse, semantic deep maps are upsampled and added to finer, earlier maps, and each object is detected at the level whose resolution suits it.

## One-stage detectors
A one-stage detector drops the proposal step and makes the RPN's dense prediction the final answer: at every feature-map position and anchor, predict $$K$$ class scores and four offsets.

- **YOLO** (2016, "You Only Look Once") divided the image into a 7×7 grid; each cell predicted 2 boxes with confidences and one distribution over the 20 PASCAL classes, a $$7 \times 7 \times 30$$ output tensor. It ran at 45 frames per second, far faster than Faster R-CNN, but localized less precisely and missed small objects in groups, since each cell held only a couple of boxes. Later versions added anchors, multi-scale features and many training tricks.
- **SSD** (2016) predicted from anchors ("default boxes") on several feature maps of decreasing resolution, so small objects are found on fine maps and large ones on coarse maps.

For a few years one-stage detectors were faster but less accurate. The reason, identified by the **RetinaNet** paper (2017), is class imbalance. A dense detector scores on the order of 100,000 anchors per image, and all but a handful are easy background. Each easy negative contributes a small loss, but together they swamp the gradient. The **focal loss** scales the cross-entropy by $$(1 - p_t)^\gamma$$, where $$p_t$$ is the probability given to the true class:

$$
\mathrm{FL}(p_t) = -\alpha_t\, (1 - p_t)^{\gamma} \log p_t, \qquad \gamma = 2,\ \alpha = 0.25 \text{ in the paper.}
$$

An easy background anchor with $$p_t = 0.99$$ has its loss multiplied by $$0.01^2 = 10^{-4}$$; a hard one at $$p_t = 0.5$$ only by $$0.25$$. With it, a one-stage detector matched the accuracy of two-stage ones. [[Data Quality]] discusses the focal loss as a general tool for imbalanced data.

### Anchors or no anchors
Anchors bring hyperparameters (scales, ratios, IoU thresholds) that must suit the dataset: anchors sized for cars will miss very thin or very small objects. **Anchor-free** detectors predict boxes from points instead. FCOS predicts, at each feature-map location inside an object, the distances $$(l, t, r, b)$$ to the box's four sides; CenterNet predicts a heatmap of object centres plus a width and height at each peak. Many recent one-stage detectors, including recent YOLO versions, are anchor-free.

## Non-maximum suppression
Dense detectors fire many times on the same object: neighbouring anchors all overlap the car, and all of them learn to say "car". **Non-maximum suppression** (NMS) removes these duplicates, separately for each class:

1. Sort the detections by score.
2. Take the highest-scoring box and keep it.
3. Delete every remaining box whose IoU with it exceeds a threshold (typically 0.5 to 0.7).
4. Repeat from step 2 with what is left.

**By hand.** Four "car" detections, in pixels: A $$(10, 10, 50, 40)$$ score 0.95; B $$(12, 12, 52, 42)$$ score 0.90; C $$(46, 14, 86, 44)$$ score 0.80; D $$(14, 8, 48, 38)$$ score 0.60, with threshold 0.5 (Figure 1b).

1. A has the top score: keep it. Its area is $$40 \times 30 = 1{,}200$$.
2. B against A: intersection $$38 \times 28 = 1{,}064$$, union $$1{,}200 + 1{,}200 - 1{,}064 = 1{,}336$$, IoU $$0.80$$. Remove.
3. C against A: intersection $$4 \times 26 = 104$$, union $$2{,}296$$, IoU $$0.05$$. Stays.
4. D against A: D has area $$34 \times 30 = 1{,}020$$; intersection $$34 \times 28 = 952$$, union $$1{,}200 + 1{,}020 - 952 = 1{,}268$$, IoU $$0.75$$. Remove.
5. Of the rest only C remains: keep it. Output: A and C, one box per car.

NMS is a hand-written rule, not learned, and its threshold is a trade-off. In a crowd, two real people who overlap with IoU 0.6 are merged into one detection at threshold 0.5; raise the threshold and duplicates survive on isolated objects. **Soft-NMS** lowers the scores of overlapping boxes instead of deleting them, which helps in crowded scenes.

## DETR
**DETR** (DEtection TRansformer, 2020) removes both anchors and NMS by treating detection as predicting a *set*. A CNN backbone produces a feature map; it is flattened into a sequence, given positional encodings, and passed through a [[Transformer]] encoder. A decoder then takes $$N = 100$$ learned vectors called **object queries**; through [[Attention]] to the image features and to each other, each query turns into one prediction: a class (including a special "no object" class $$\varnothing$$) and a box. Because the queries attend to each other, they learn to divide the objects among themselves, so two queries rarely predict the same object and no NMS is needed.

<figure class="nb-fig">
<img src="/assets/img/notebook/object-detection-detr.png" alt="Left to right: a backbone box where a CNN produces a set of image features that are added to a positional encoding; a transformer encoder that maps a row of feature tokens to another row; a transformer decoder that takes four coloured object queries and attends to the encoder output; four feed-forward networks as prediction heads, outputting class and box for two queries and no object for the other two; a photo of two seagulls on a rock with a red and a yellow box." width="680" loading="lazy">
<figcaption>Figure 3. DETR. The CNN's features plus positional encodings go through a transformer encoder; the decoder turns a fixed set of learned object queries into predictions, each either a class with a box or "no object". Here two of four queries find the two seagulls and the other two predict no object.
<span class="nb-credit">Source: Carion et al. (2020), <a href="https://arxiv.org/abs/2005.12872">End-to-End Object Detection with Transformers</a>, ECCV 2020, Fig. 2.</span></figcaption>
</figure>

**The training problem.** The 100 predictions come in no particular order, so which ground-truth box should each one be compared with? DETR decides this anew for every image, by pairing predictions with objects one to one. This is called **bipartite matching**.

**The cost of a pair.** For each prediction $$i$$ and ground-truth object $$j$$ DETR computes a matching cost. It is low when the prediction gives high probability to the object's class and its box is close (an L1 distance plus a GIoU term). Three predictions and two objects might give

$$
C = \begin{pmatrix} 0.1 & 0.3 \\ 0.2 & 0.9 \\ 0.8 & 0.7 \end{pmatrix} \quad (\text{rows: predictions } 1, 2, 3;\ \text{columns: objects } 1, 2).
$$

**Choosing the pairs.**

- *Greedy:* take the cheapest cell first, prediction 1 → object 1 (0.1). The best remaining choice for object 2 is prediction 3 (0.7). The total is 0.8.
- *Best overall:* prediction 2 → object 1 and prediction 1 → object 2. The total is $$0.2 + 0.3 = 0.5$$.

Greedy matching can lock in a cheap pair that blocks a better overall assignment. The **Hungarian algorithm** finds the assignment $$\hat\sigma$$ with the smallest total cost, without trying every one.

**The loss.** Predictions left unmatched, here prediction 3, are trained toward "no object". The matched pairs get an ordinary classification plus box loss. Since each object is matched to exactly one prediction, a second prediction of the same object is always unmatched. It is penalized until it learns to say "no object", and this is why DETR needs no NMS.

With a ResNet-50 backbone DETR matched a well-tuned Faster R-CNN on COCO (about 42 AP), with a much simpler pipeline, but it needed around 500 training epochs and was weaker on small objects. Successors such as Deformable DETR, which attends only to a few sampled points around each query, converge much faster, and DETR-style detectors are now among the most accurate. One-to-one matching has also moved into dense detectors: YOLOv10 (2024) and YOLO26 (2026) train a head that matches each object to a single prediction next to the usual head that matches it to many, so they can run without NMS, for slightly lower accuracy.

## Mean average precision
A detection counts as a **true positive** if its IoU with a ground-truth box of the same class reaches a threshold and that box has not already been claimed by a higher-scoring detection; otherwise it is a **false positive** (a duplicate of an already-found object is a false positive). Ground-truth boxes never matched are **false negatives**. There are no true negatives to count, so accuracy and ROC curves make no sense here; detection uses precision and recall ([[Evaluation Metrics]]).

A detector with a low score threshold finds more objects but also makes more mistakes. To judge it at all thresholds at once, take one class, sort all its detections over the test set by score, and walk down the list. After each detection, compute two numbers:

- **precision**: the fraction of detections so far that are correct;
- **recall**: the fraction of ground-truth objects found so far.

**By hand.** One class, 3 ground-truth objects, 5 detections sorted by score: TP, TP, FP, TP, FP.

| rank | score | match | precision | recall |
|---|---|---|---|---|
| 1 | 0.92 | TP | 1/1 = 1.00 | 1/3 = 0.33 |
| 2 | 0.85 | TP | 2/2 = 1.00 | 2/3 = 0.67 |
| 3 | 0.70 | FP | 2/3 = 0.67 | 0.67 |
| 4 | 0.55 | TP | 3/4 = 0.75 | 3/3 = 1.00 |
| 5 | 0.30 | FP | 3/5 = 0.60 | 1.00 |

Plotting precision against recall gives the precision–recall curve (Figure 4). It dips at the false positive of rank 3 and rises again at rank 4. To remove such dips, replace each precision by the highest precision reached at the same or a higher recall. This is called interpolation. Here the 0.67 at rank 3 becomes 0.75, so the interpolated precision is 1 up to recall 2/3 and 0.75 from there to 1.

The area under this interpolated curve is the class's **average precision** (AP). It has three steps of width 1/3:

$$
\mathrm{AP} = \tfrac{1}{3} \cdot 1 + \tfrac{1}{3} \cdot 1 + \tfrac{1}{3} \cdot 0.75 = 0.917 .
$$

Averaging the AP over all classes gives the **mean average precision**, mAP.

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="Precision-recall plot for the worked example. Raw points at recall 0.33, 0.67, 0.67, 1 and 1 with precision 1, 1, 0.67, 0.75 and 0.6 are joined by a thin zigzag line; the interpolated curve is a thick step at precision 1 up to recall 0.67 and 0.75 up to recall 1, with the area under it shaded and labelled AP = 0.917.">
<path class="f1" d="M60,30 H220 V75 H300 V210 H60 Z" fill-opacity="0.15"/>
<line class="grid" x1="60" y1="30" x2="300" y2="30"/><line class="grid" x1="60" y1="120" x2="300" y2="120"/>
<line class="grid" x1="140" y1="30" x2="140" y2="210"/><line class="grid" x1="220" y1="30" x2="220" y2="210"/><line class="grid" x1="300" y1="30" x2="300" y2="210"/>
<path class="ax" d="M60,26 V210 H304"/>
<text class="ts tc" x="60" y="226">0</text><text class="ts tc" x="140" y="226">1/3</text><text class="ts tc" x="220" y="226">2/3</text><text class="ts tc" x="300" y="226">1</text>
<text class="ts tc" x="180" y="244">recall</text>
<text class="ts" x="50" y="34" text-anchor="end">1</text><text class="ts" x="50" y="124" text-anchor="end">0.5</text><text class="ts" x="50" y="214" text-anchor="end">0</text>
<text class="ts" x="20" y="16">precision</text>
<path class="cm thin" d="M140,30 L220,30 L220,90 L300,75 L300,102"/>
<path class="c1 thick" d="M60,30 H220 V75 H300"/>
<circle class="f2" cx="140" cy="30" r="4"/><circle class="f2" cx="220" cy="30" r="4"/><circle class="f2" cx="220" cy="90" r="4"/><circle class="f2" cx="300" cy="75" r="4"/><circle class="f2" cx="300" cy="102" r="4"/>
<text class="t tc" x="160" y="150">AP = 0.917</text>
<text class="ts" x="230" y="104">rank 3</text>
<text class="ts" x="340" y="46">orange dots: precision and recall after each</text>
<text class="ts" x="340" y="61">detection, in score order (TP, TP, FP, TP, FP)</text>
<text class="ts" x="340" y="91">blue step: interpolated precision, the best</text>
<text class="ts" x="340" y="106">precision at this recall or higher</text>
<text class="ts" x="340" y="136">shaded area: average precision</text>
<text class="ts" x="340" y="151">= 1/3 · 1 + 1/3 · 1 + 1/3 · 0.75</text>
</svg>
<figcaption>Figure 4. The precision–recall curve of the worked example (computed). The false positive at rank 3 makes the raw curve dip; interpolation lifts the dip to 0.75, the precision reached later at full recall. AP is the area under the step curve.</figcaption>
</figure>

Two conventions dominate:

- **PASCAL VOC: AP@0.5.** One IoU threshold, 0.5 (the 2007 benchmark sampled the curve at 11 recall levels; later years use the full area). A box that is roughly in the right place counts.
- **COCO: AP@[.5:.95].** AP is computed at ten IoU thresholds, 0.50, 0.55, ..., 0.95, and averaged, then averaged over the 80 classes (COCO calls this simply "AP"). A box must be tight to score well at the high thresholds. COCO also reports AP50, AP75 and AP for small, medium and large objects (area below $$32^2$$ pixels, between $$32^2$$ and $$96^2$$, above $$96^2$$), with at most 100 detections per image.

The same detector can score 0.60 at AP@0.5 and 0.40 at COCO AP, so always say which one a number is. Comparing an AP@0.5 from one paper with a COCO AP from another is a common mistake.

## Open-vocabulary detection
Every detector so far knows a fixed list of $$K$$ classes; a new class means new labelled boxes and more training. An **open-vocabulary** detector takes the class names as text at run time instead. The weights of the $$K$$-way classifier are replaced by text embeddings of the names, so a box is scored by how well its feature matches each name: the zero-shot classifier of [[CLIP]], applied to boxes instead of whole images. OWL-ViT (2022) does this with an image–text model pre-trained contrastively, like CLIP. Grounding DINO (2023) feeds the text into a DETR-style detector (its DINO is a DETR variant, not the self-supervised method of the same name) and reaches 52.5 AP on COCO without any COCO training data.

These models help most when there are no labels yet: type the names, get boxes, and correct boxes instead of drawing them. They are strong mainly on common objects, though. On [Roboflow100-VL](https://arxiv.org/abs/2505.20612), 100 datasets full of unusual classes, Grounding DINO scores 16 mAP from the class names alone, while the smallest YOLO trained on each dataset's boxes reaches 55. Once the classes are fixed and labelled boxes exist, train on them.

## Pitfalls
- **Box format.** Corners or width-height, centre or corner, pixels or normalized, $$(x, y)$$ or $$(\text{row}, \text{col})$$: a mismatch gives near-zero mAP or, worse, a plausible-looking but wrong one. Draw a few predicted and ground-truth boxes on images before trusting any number.
- **Augmentations must move the boxes.** Flipping, cropping or resizing an image without applying the same transform to its boxes silently corrupts the labels; boxes cut by a crop must be clipped or dropped.
- **Small objects.** At stride 16 or 32 an object of 20 pixels covers one or two feature-map cells. Use higher input resolution, a feature pyramid, or tile large images (aerial and satellite images often need tiling, with NMS across tile borders).
- **Anchors that do not fit the data.** Default anchor sizes and ratios come from COCO; very thin objects (poles, text lines) or tiny ones (vehicles in satellite images) may match no anchor above the positive threshold and are never learned.
- **The NMS threshold** trades duplicates against merged neighbours; tune it on validation data for crowded scenes.
- **mAP is not a deployment setting.** mAP integrates over all score thresholds, using detections down to very low scores. A deployed system needs one score threshold, chosen on validation data for the precision or recall the application needs.
- **Annotation consistency.** Whether a half-hidden car gets a box, and how tight boxes are drawn, varies between annotators; at COCO's strict IoU thresholds this noise caps the achievable AP. [[Data Quality]] covers label noise in general.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Compute the IoU of $$A = (0, 0, 4, 4)$$ and $$B = (1, 1, 5, 5)$$. Does $$B$$ count as a hit at threshold 0.5?</summary>

The intersection is $$(1, 1, 4, 4)$$, area $$3 \times 3 = 9$$. The union is $$16 + 16 - 9 = 23$$, so $$\mathrm{IoU} = 9/23 = 0.39$$. Below 0.5, so it is not a hit, even though $$B$$ is shifted by only one unit in each direction.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the NMS example, what would change with an IoU threshold of 0.78 instead of 0.5?</summary>

B has IoU 0.80 with A, still above 0.78, so it is removed. D has IoU 0.75 with A, now below the threshold, so it survives; it is then compared with C (IoU 0.02) and kept. The output is A, C and D: the car on the left is detected twice, and the duplicate D becomes a false positive in mAP.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why did one-stage detectors trail two-stage ones until the focal loss, and what does the focal loss change?</summary>

A dense detector scores on the order of 100,000 anchors per image, almost all easy background. Their many small cross-entropy losses dominate the gradient, so training spends its effort on examples it already gets right. Two-stage detectors avoid this because the proposal stage removes most background first. The focal loss multiplies each term by $$(1 - p_t)^\gamma$$, shrinking the loss of well-classified examples (by $$10^{-4}$$ at $$p_t = 0.99$$ with $$\gamma = 2$$), so the hard examples drive learning.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">DETR uses no NMS. What in its training stops it from predicting the same object twice?</summary>

The one-to-one Hungarian matching. Each ground-truth object is matched to exactly one prediction; a second prediction of the same object is unmatched and is trained toward "no object", so duplicates are penalized directly. Self-attention among the object queries lets them coordinate which query takes which object.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A paper reports 0.62 mAP for detector X; another reports 0.45 AP on COCO for detector Y. Is X better?</summary>

You cannot tell. 0.62 may be AP@0.5 (PASCAL-style), while COCO AP averages over IoU thresholds from 0.5 to 0.95 and is always lower for the same detector. The datasets may also differ. Compare only numbers computed with the same metric, IoU thresholds and test set.

</details>

## Learn more
- [Ren et al., Faster R-CNN](https://arxiv.org/abs/1506.01497): the region proposal network, anchors and the box parametrisation used in this note.
- [Redmon et al., You Only Look Once](https://arxiv.org/abs/1506.02640): the first YOLO, a short and readable account of one-stage detection.
- [Lin et al., Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002): RetinaNet and the class-imbalance argument.
- [Carion et al., End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872): DETR, set prediction and Hungarian matching.
- [Liu et al., Grounding DINO](https://arxiv.org/abs/2303.05499): a DETR-style detector that takes class names or phrases as text.
- [COCO detection evaluation](https://cocodataset.org/#detection-eval): the official definition of AP, AP50, AP75 and the small/medium/large breakdown.
