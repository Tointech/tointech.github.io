---
title: Object Detection
updated: 2027-01-02
order: 5
tags: [vision, detection]
aliases: [Detection, Faster R-CNN, YOLO, DETR, Non-Maximum Suppression, NMS, mAP, Intersection over Union, IoU]
---
> **Why it matters.** A classifier says *what* is in a photo; a detector says what is there, *where*, and *how many*: every car, pedestrian and traffic light in a street scene, each with its own box. That turns vision into something a program can act on, from counting vehicles in satellite images to steering a car. This note explains how detectors find objects, how they avoid reporting the same object twice, and how their results are scored.

**Builds on:** [[Convolutional Neural Networks]] · [[Transfer Learning]] · [[Loss Functions]] · [[Evaluation Metrics]] · [[Transformer]] · [[Attention]]<br>**Leads to:** [[Image Segmentation]] · [[Vision-Language Models]] · [[Data Quality]]
{: .nb-path}

## What a detector outputs
An image classifier gives one label per image. A detector gives a **list** of detections, and the list can have any length. Each detection has three parts:

$$
(\, b,\ c,\ s \,), \qquad b = (x_1, y_1, x_2, y_2), \quad c \in \{1, \dots, K\}, \quad s \in [0, 1] .
$$

- $$b$$ is a box, here given by its top-left corner $$(x_1, y_1)$$ and its bottom-right corner $$(x_2, y_2)$$ in pixels. In images $$x$$ counts from the left and $$y$$ from the top, so $$y$$ grows downwards.
- $$c$$ is the class, one of $$K$$ possible ones, such as "car".
- $$s$$ is a score between 0 and 1 that says how confident the detector is.

For example, $$((10, 10, 50, 40),\ \text{car},\ 0.95)$$ reports a car in a box 40 pixels wide and 30 high. A photo of an empty road should give an empty list, and a busy crossing may give fifty entries.

This is harder than classification in three ways. The number of outputs is not known in advance. Objects come in every size, from a car that fills the photo to a pedestrian 20 pixels tall. And the detector has to do two kinds of prediction at once: choose a class, and predict four numbers for the box (regression).

There are several ways to write a box with four numbers: two corners $$(x_1, y_1, x_2, y_2)$$; the top-left corner plus width and height $$(x, y, w, h)$$, as in the label files of COCO, a widely used detection dataset with 80 classes of everyday objects; or the centre plus width and height $$(c_x, c_y, w, h)$$. The numbers can be pixels, or fractions of the image size between 0 and 1. Mixing these up is a very common bug in detection code (see [Pitfalls](#pitfalls)).

## Intersection over union
A predicted box almost never matches the true box of an object exactly. To say whether it is close enough, we need a measure of how much two boxes overlap. The standard one is **intersection over union** (IoU, also called the Jaccard index): the area they share, divided by the area they cover together. Below, $$A \cap B$$ is the shared part (the intersection), $$A \cup B$$ is everything covered by at least one of the boxes (the union), and the bars mean "area of". The union is the sum of the two areas minus the shared part, which would otherwise be counted twice:

$$
\mathrm{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|} .
$$

IoU is 1 for identical boxes and 0 for boxes that do not overlap. It judges an error relative to the size of the box. If a predicted box has the right size but is 10 pixels too far to the right, the IoU is $$10/30 = 0.33$$ for an object 20 pixels wide and $$190/210 = 0.90$$ for one 200 pixels wide.

**By hand.** Take $$A = (0, 0, 4, 4)$$, a square with side 4, and a copy shifted right by half its width, $$B = (2, 0, 6, 4)$$. The shared part is also a box. Its left edge is the larger of the two left edges, $$\max(0, 2) = 2$$, and its right edge the smaller of the two right edges, $$\min(4, 6) = 4$$, so it is 2 wide. In height both boxes run from 0 to 4, so it is 4 high. The intersection is $$2 \times 4 = 8$$ and the union $$16 + 16 - 8 = 24$$, so $$\mathrm{IoU} = 8/24 = 0.33$$. A predicted box is usually counted as a hit from an IoU of 0.5 on, so this one, off by half its width, is a miss.

In general, for boxes with corners $$(x_1, y_1, x_2, y_2)$$ and $$(x_1', y_1', x_2', y_2')$$, the shared part has width $$\max(0, \min(x_2, x_2') - \max(x_1, x_1'))$$. The outer maximum gives 0 when the boxes do not overlap. The height is computed in the same way from the $$y$$ values.

**As a loss.** A detector can also be trained to make $$1 - \mathrm{IoU}$$ small. But as long as two boxes do not overlap, the IoU stays 0 wherever they are, so the gradient is 0 and training does not learn in which direction to move the box. **Generalized IoU** (GIoU) fixes this. Draw the smallest box $$C$$ that contains both, and subtract the share of $$C$$ that neither box covers, written $$C \setminus (A \cup B)$$:

$$
\mathrm{GIoU} = \mathrm{IoU} - \frac{\lvert C \setminus (A \cup B) \rvert}{\lvert C \rvert} .
$$

Take the boxes $$(0, 0, 2, 2)$$ and $$(3, 0, 5, 2)$$, which have a gap of 1 between them. Their IoU is 0. The box $$C$$ runs from 0 to 5 and has area $$5 \times 2 = 10$$. The two boxes cover $$4 + 4 = 8$$ of it, so 2 is left over and $$\mathrm{GIoU} = 0 - 2/10 = -0.2$$. Moving the boxes closer makes $$C$$ smaller and raises the GIoU, even before they touch.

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
<figcaption>Figure 1. (a) IoU of a box and a copy shifted by half its width: only 0.33. (b) Non-maximum suppression, the step that removes double detections, on four "car" boxes with their scores. A has the highest score and is kept. B and D overlap it with an IoU above 0.5, so they are taken to be the same car and removed. C overlaps A very little (IoU 0.05). It belongs to the next car and is kept. The section on [non-maximum suppression](#non-maximum-suppression) computes these numbers.</figcaption>
</figure>

## From classification to detection
The obvious detector is a classifier run on many windows: move a box of several sizes and shapes across the image, classify each crop as "car", "person", ..., or "background", and keep the confident ones. It works, but there are hundreds of thousands of windows per image, and running a CNN on each is far too slow. Detectors do this search in cheaper ways.

Most run a CNN or a [[Vision Transformer]], called the **backbone**, once over the whole image. Its output is a **feature map**, a coarse grid with one vector per position that describes the part of the image around it. There are two families:

- **Two-stage** detectors first look for a few hundred to a few thousand regions that probably contain *some* object. Then they classify each region and correct its box.
- **One-stage** detectors predict classes and boxes directly at every position of the feature map, in one pass.

Drawing boxes takes much more work than giving one label per image, so detection datasets are smaller than classification datasets. The backbone is therefore usually pre-trained on image classification, or more recently without labels ([[Self-Supervised Learning]]), and then trained further for detection ([[Transfer Learning]]).

## Two-stage detectors
Three papers, each faster than the one before, led to the design that is still used.

1. **R-CNN** (2014) got about 2,000 candidate regions, called proposals, from an older algorithm that involves no neural network (selective search groups neighbouring pixels of similar colour and texture). It cut out each region, resized it to a fixed size, ran a CNN on it and classified the result. It ran the CNN 2,000 times per image, which took tens of seconds.
2. **Fast R-CNN** (2015) ran the CNN *once* on the whole image. For each proposal it cut the matching rectangle out of the feature map. These rectangles have different sizes, so **RoI pooling** (RoI for "region of interest") divides each into a 7×7 grid and keeps the maximum of every cell. A small network, the head, then gives the class and a corrected box. Now most of the time went into finding the proposals.
3. **Faster R-CNN** (2015) finds the proposals with a small neural network as well, the **region proposal network** (RPN), which reads the same feature map. The whole detector is now one network. With VGG-16, a CNN with 16 layers, as the backbone, it processed about 5 images per second on a GPU. The paper trained the two parts in turns; current libraries train them together by adding up their losses.

<figure class="nb-fig">
<img src="/assets/img/notebook/object-detection-faster-rcnn.png" alt="Diagram stacked from bottom to top: an input image of a road with cyclists, a box labelled conv layers, a black feature map, an arrow to a white sheet labelled proposals with three rectangles (the Region Proposal Network), and arrows from both the proposals and the feature map to a second black map labelled RoI pooling with the same rectangles, topped by an arrow labelled classifier." width="380" loading="lazy">
<figcaption>Figure 2. Faster R-CNN, from bottom to top. Convolutional layers turn the image into feature maps. The region proposal network reads them and proposes boxes. RoI pooling cuts each proposal out of the same feature maps. At the top, a classifier gives each region its class and corrects its box.
<span class="nb-credit">Source: Ren, He, Girshick and Sun (2015), <a href="https://arxiv.org/abs/1506.01497">Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks</a>, NeurIPS 2015, Fig. 2.</span></figcaption>
</figure>

### Anchors and the region proposal network
A network has a fixed number of outputs, but an image can hold any number of objects anywhere. **Anchors** solve this. They are reference boxes of fixed sizes and shapes, placed at every position of the feature map before the image is seen. Each anchor is a slot with a known position and shape, and the network answers two questions about it: does this slot hold an object, and how should the box be moved and resized to fit it?

**How many slots.** The RPN runs a small 3×3 convolution over the backbone's feature map. At every position it considers $$k$$ anchors centred there. In the paper these are 3 sizes (box areas of $$128^2$$, $$256^2$$ and $$512^2$$ pixels) times 3 shapes (width to height 1:1, 1:2 and 2:1), so $$k = 9$$. The feature map has one position for every 16 pixels of the image; this distance is called its **stride**. For an image of 1000×600 pixels the map has about 60×40 positions, because $$1000/16 \approx 62$$ and $$600/16 \approx 38$$. That gives roughly $$60 \cdot 40 \cdot 9 \approx 20{,}000$$ anchors. For each one the RPN outputs a score for "object or background?" and four numbers, the offsets, that say how to change the anchor into the object's box.

**Which slots hold an object.** Training labels come from IoU with the ground-truth boxes, the boxes drawn by annotators:

- An anchor is **positive** if its IoU with some ground-truth box is above 0.7, or if it is the best anchor for that box.
- It is **negative** if its IoU with every box is below 0.3.
- Otherwise it is not used in training, because it is unclear which answer would be right.

**What the offsets say.** Take an anchor with centre $$(100, 100)$$ and size $$128 \times 128$$, and a car with centre $$(110, 92)$$ and size $$160 \times 128$$. The box must move 10 pixels right and 8 pixels up (up is negative, because $$y$$ grows downwards), and become $$160/128 = 1.25$$ times as wide. A shift of 10 pixels is large for a small anchor and small for a large one, so the shifts are divided by the anchor's size: $$10/128 = 0.078$$ and $$-8/128 = -0.0625$$. For the size, the network predicts the natural logarithm of the ratio: $$\log 1.25 = 0.223$$ for the width and $$\log 1 = 0$$ for the height, which stays the same. With the logarithm, 0 means "no change", and any number the network predicts gives a positive width when the logarithm is undone with $$e^{t}$$.

In general, with anchor centre $$(x_a, y_a)$$ and size $$(w_a, h_a)$$, the targets for a ground-truth box $$(x, y, w, h)$$ (centre and size) are

$$
t_x = \frac{x - x_a}{w_a}, \qquad t_y = \frac{y - y_a}{h_a}, \qquad t_w = \log \frac{w}{w_a}, \qquad t_h = \log \frac{h}{h_a} .
$$

Because each shift and size is measured relative to the anchor, these numbers have about the same range for small and large objects, so the network can learn them together.

Many proposals cover the same object. At test time non-maximum suppression, [explained below](#non-maximum-suppression), reduces them to about 300. The second stage gives each one of $$K$$ classes or "background", and predicts four offsets again to correct the box. Both stages are trained with the same kind of loss, one part for the class and one for the box:

$$
\mathcal{L} = \mathcal{L}_{\text{cls}}(p, c^\ast) + \lambda\, [c^\ast \ge 1]\, \mathcal{L}_{\text{box}}(t, t^\ast) .
$$

Here $$p$$ holds the predicted class probabilities and $$c^\ast$$ is the true class, with 0 for background. $$t$$ are the four predicted offsets and $$t^\ast$$ the right ones. The bracket $$[c^\ast \ge 1]$$ is 1 if there is an object and 0 if not, because background has no box to compare with. The number $$\lambda$$ sets how much the box part counts.

$$\mathcal{L}_{\text{cls}}$$ is the [[Cross-Entropy and KL Divergence|cross-entropy]]. $$\mathcal{L}_{\text{box}}$$ is the **smooth L1** loss, added up over the four offsets. For an error $$x = t - t^\ast$$ it is $$0.5\,x^2$$ when $$\lvert x \rvert < 1$$ and $$\lvert x \rvert - 0.5$$ otherwise. An error of 10 therefore costs 9.5, while the squared version $$0.5\,x^2$$ would give 50, so a few very wrong boxes do not outweigh all the others (see [[Loss Functions]]).

One feature map does not suit all object sizes. The deep layers of the backbone know best *what* is in the image, but their maps are coarse, and a small object may fall between two positions. A **feature pyramid network** (FPN) combines both: it enlarges the deep, coarse maps and adds them to the finer maps of earlier layers. Small objects are then detected on the fine maps and large ones on the coarse maps.

## One-stage detectors
A one-stage detector has no separate step for proposals. It works like an RPN that gives the final answer at once: at every position of the feature map, and for every anchor there, it predicts $$K$$ class scores and four offsets.

- **YOLO** (2016, "You Only Look Once") divided the image into a 7×7 grid. Each cell predicted 2 boxes, with four coordinates and a confidence each, and the probabilities of 20 classes (those of PASCAL VOC, an older detection dataset). That makes $$2 \cdot 5 + 20 = 30$$ numbers per cell, an output of size $$7 \times 7 \times 30$$. YOLO processed 45 images per second against about 5 for Faster R-CNN. But its boxes were less precise, and it missed small objects that stand close together, such as birds in a flock, because each cell had only two boxes and one class. Later versions added anchors and used feature maps of several resolutions.
- **SSD** (2016, "Single Shot Detector") predicted from anchors on several feature maps, from fine to coarse. Small objects are found on the fine maps and large ones on the coarse maps.

For a few years one-stage detectors were faster but less accurate. The **RetinaNet** paper (2017) found the reason in an imbalance of the classes. Such a detector scores around 100,000 anchors per image, and nearly all of them are background that is easy to recognize. The loss of one is tiny, but there are very many. Suppose 100,000 background anchors each get the right answer with probability 0.99. Each has the cross-entropy $$-\log 0.99 \approx 0.01005$$, together about 1,005. Ten anchors on real objects that the detector gets badly wrong, with probability 0.1 for the right class, have $$-\log 0.1 \approx 2.3$$ each, together 23. So training is mostly about the background, which the detector already handles well.

The **focal loss** makes easy examples count less. Let $$p_t$$ be the probability that the detector gives to the right answer. The cross-entropy $$-\log p_t$$ is multiplied by $$(1 - p_t)^\gamma$$, which is close to 0 when $$p_t$$ is close to 1. The number $$\gamma$$ sets how strong this effect is, and $$\alpha_t$$ is a fixed weight, $$\alpha$$ for anchors on objects and $$1 - \alpha$$ for background:

$$
\mathrm{FL}(p_t) = -\alpha_t\, (1 - p_t)^{\gamma} \log p_t, \qquad \gamma = 2,\ \alpha = 0.25 \text{ in the paper.}
$$

With $$\gamma = 2$$, the easy background anchors ($$p_t = 0.99$$) have their loss multiplied by $$(1 - 0.99)^2 = 0.01^2 = 10^{-4}$$, so their total falls from 1,005 to 0.1. The ten hard ones ($$p_t = 0.1$$) are multiplied by $$0.9^2 = 0.81$$ and still add up to about 19. (The weight $$\alpha_t$$ is left out here.) With this loss, the one-stage RetinaNet was as accurate as the two-stage detectors of its time. [[Data Quality]] discusses the focal loss for imbalanced data in general.

### Anchors or no anchors
With anchors, someone has to choose their sizes, their shapes and the IoU thresholds, and these must suit the dataset. Anchors sized for cars will miss very thin or very small objects. **Anchor-free** detectors predict boxes from points instead. FCOS predicts, at each position of the feature map that lies inside an object, the distances $$(l, t, r, b)$$ from there to the left, top, right and bottom side of the box. CenterNet predicts for each position how likely it is to be the centre of an object. At the positions with the highest values it also predicts the width and height. Many recent one-stage detectors, including recent YOLO versions, are anchor-free.

## Non-maximum suppression
A detector that predicts at every position usually reports the same object many times. Several neighbouring anchors overlap the same car, and all of them were trained to say "car". **Non-maximum suppression** (NMS) removes these duplicates. For each class separately:

1. Sort the detections by score.
2. Take the highest-scoring box and keep it.
3. Delete every remaining box whose IoU with it exceeds a threshold (typically 0.5 to 0.7).
4. Repeat from step 2 with what is left.

**By hand.** Take the four "car" boxes of Figure 1b, given by their corners $$(x_1, y_1, x_2, y_2)$$ in pixels: A $$(10, 10, 50, 40)$$ with score 0.95; B $$(12, 12, 52, 42)$$ with score 0.90; C $$(46, 14, 86, 44)$$ with score 0.80; D $$(14, 8, 48, 38)$$ with score 0.60. The threshold is 0.5.

1. A has the highest score, so keep it. Its area is $$40 \times 30 = 1{,}200$$. B and C have the same area.
2. Compare B with A. They share the box from $$(12, 12)$$ to $$(50, 40)$$, with area $$38 \times 28 = 1{,}064$$. The union is $$1{,}200 + 1{,}200 - 1{,}064 = 1{,}336$$ and the IoU $$1{,}064/1{,}336 = 0.80$$. This is above 0.5, so remove B.
3. Compare C with A. They share $$4 \times 26 = 104$$. The union is $$1{,}200 + 1{,}200 - 104 = 2{,}296$$ and the IoU $$0.05$$, so C stays.
4. Compare D with A. D has area $$34 \times 30 = 1{,}020$$, and they share $$34 \times 28 = 952$$. The union is $$1{,}200 + 1{,}020 - 952 = 1{,}268$$ and the IoU $$0.75$$, so remove D.
5. Only C is left. It is now the highest-scoring box, so keep it. The result is A and C, one box per car.

The threshold is chosen by hand, and no value is right for every scene. In a crowd, two real people may overlap with an IoU of 0.6. With a threshold of 0.5, one of them is deleted as a duplicate. With a higher threshold both stay, but so do more real duplicates on other objects. **Soft-NMS** lowers the scores of overlapping boxes instead of deleting them, so a second person in a crowd can still be reported, with a lower score.

## DETR
**DETR** (DEtection TRansformer, 2020) needs neither anchors nor NMS. It always makes 100 predictions, and it is trained so that each object is predicted exactly once.

A CNN backbone gives a feature map. Its positions are lined up as a sequence of vectors, each with an encoding of its position added, and a [[Transformer]] encoder processes them. A decoder then takes $$N = 100$$ learned vectors called **object queries**. Through [[Attention]], each query reads the image features and also the other queries, and it ends up as one prediction: a box and a class, or the special class "no object", written $$\varnothing$$. Because the queries see each other, one query can leave an object to another that already has it.

<figure class="nb-fig">
<img src="/assets/img/notebook/object-detection-detr.png" alt="Left to right: a backbone box where a CNN produces a set of image features that are added to a positional encoding; a transformer encoder that maps a row of feature tokens to another row; a transformer decoder that takes four coloured object queries and attends to the encoder output; four feed-forward networks as prediction heads, outputting class and box for two queries and no object for the other two; a photo of two seagulls on a rock with a red and a yellow box." width="680" loading="lazy">
<figcaption>Figure 3. DETR, drawn with four object queries. The CNN's features, with positional encodings added, go through a transformer encoder. The decoder turns each learned object query into one prediction, either a class with a box or "no object". Here two of the queries find the two seagulls and the other two predict "no object".
<span class="nb-credit">Source: Carion et al. (2020), <a href="https://arxiv.org/abs/2005.12872">End-to-End Object Detection with Transformers</a>, ECCV 2020, Fig. 2.</span></figcaption>
</figure>

**The training problem.** The 100 predictions come in no particular order, so which ground-truth box should each one be compared with? DETR decides this anew for every image, by pairing predictions with objects one to one. This is called **bipartite matching**.

**The cost of a pair.** For each prediction $$i$$ and ground-truth object $$j$$ DETR computes a matching cost. It is low when the prediction gives a high probability to the object's class and its box is close to the object's box. Closeness is measured by the absolute differences of the four box numbers (the L1 distance) and by the GIoU from above. Here are made-up costs for three predictions and two objects:

$$
C = \begin{pmatrix} 0.1 & 0.3 \\ 0.2 & 0.9 \\ 0.8 & 0.7 \end{pmatrix} \quad (\text{rows: predictions } 1, 2, 3;\ \text{columns: objects } 1, 2).
$$

**Choosing the pairs.**

- *Greedy:* take the cheapest cell first, prediction 1 → object 1 (0.1). The best remaining choice for object 2 is prediction 3 (0.7). The total is 0.8.
- *Best overall:* prediction 2 → object 1 and prediction 1 → object 2. The total is $$0.2 + 0.3 = 0.5$$.

Taking the cheapest pair first can block a better solution overall. The **Hungarian algorithm** finds the pairs with the smallest total cost, without trying every possible combination.

**The loss.** Predictions left unmatched, here prediction 3, are trained toward "no object". The matched pairs get a loss for the class and one for the box, as in the detectors above. Since each object is matched to exactly one prediction, a second prediction of the same object is always unmatched. It is penalized until it learns to say "no object", and this is why DETR needs no NMS.

With a ResNet-50 backbone (a CNN with 50 layers), DETR was as good as a well-tuned Faster R-CNN on COCO. Both reached about 42 AP, a score from 0 to 100 explained in the [next section](#mean-average-precision). But DETR needed around 500 passes over the training data (epochs) and was weaker on small objects. In Deformable DETR, a successor, each query attends only to a few points of the image instead of all positions, and training takes far fewer epochs. DETR-style detectors are now among the most accurate. The one-to-one matching is also used in some one-stage detectors. YOLOv10 (2024) and YOLO26 (2026) have two output parts in training: the usual one, which matches several predictions to each object, and one that matches a single prediction to each object. Using only the second one, they can run without NMS, with slightly lower accuracy.

## Mean average precision
To score a detector, its detections are compared with the ground-truth boxes, the ones drawn by annotators:

- A detection is a **true positive** (TP) if its IoU with a ground-truth box of the same class reaches a threshold, for example 0.5, and no detection with a higher score has already been matched to that box.
- Otherwise it is a **false positive** (FP). This includes a second detection of the same object.
- A ground-truth box that no detection matches is a **false negative**.

A true negative would be a place without an object where the detector rightly reports nothing. There are countless such places, so they are not counted, and measures that need them, such as accuracy, cannot be used. Detection uses precision and recall instead ([[Evaluation Metrics]]).

In use, a detector reports only detections whose score is above some threshold. With a low threshold it finds more objects but also makes more mistakes. To judge it at all thresholds at once, take one class, sort all its detections in the test set by score, and go down the list. Each step is like lowering the threshold a little. After each detection, compute two numbers:

- **precision**: the fraction of detections so far that are correct;
- **recall**: the fraction of ground-truth objects found so far.

**By hand.** Suppose a class has 3 ground-truth objects in the test set and the detector made 5 detections. Sorted by score, they are TP, TP, FP, TP, FP. At rank 4, for example, 3 of the 4 detections so far are right (precision 3/4), and all 3 objects have been found (recall 3/3):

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
<figcaption>Figure 4. The precision–recall curve of the worked example. The false positive at rank 3 makes the raw curve dip to 0.67. Interpolation lifts the dip to 0.75, the precision reached at rank 4, where all objects have been found. AP is the area under the blue steps.</figcaption>
</figure>

The result depends on the IoU from which a detection counts as right. Two conventions are common, named after the datasets that introduced them:

- **PASCAL VOC: AP@0.5.** There is one IoU threshold, 0.5, so a box that is roughly in the right place counts. (The 2007 benchmark did not take the full area but averaged the precision at 11 recall levels, 0, 0.1, ..., 1. Later years use the full area.)
- **COCO: AP@[.5:.95].** AP is computed ten times, with the IoU thresholds 0.50, 0.55, ..., 0.95, and averaged, then averaged over the 80 classes. COCO calls this simply "AP". At the high thresholds only very precise boxes count. COCO also reports the results at the single thresholds 0.5 and 0.75 (AP50 and AP75), and separate values for small, medium and large objects (area below $$32^2$$ pixels, between $$32^2$$ and $$96^2$$, above $$96^2$$). At most 100 detections per image are considered.

For example, the same detector might score 0.60 at AP@0.5 and 0.40 at COCO AP, so always say which one a number is. The values are also written times 100, so 0.40 and 40 AP mean the same. Comparing an AP@0.5 from one paper with a COCO AP from another is a common mistake.

## Open-vocabulary detection
Every detector so far knows a fixed list of $$K$$ classes; a new class means new labelled boxes and more training. An **open-vocabulary** detector takes the class names as text at run time instead. A text encoder turns each name into a vector. The detector computes a vector for each box, and the box gets a score for each name by how similar the two vectors are. [[CLIP]] classifies whole images in this way; here the same idea is applied to single boxes. OWL-ViT (2022) starts from an image–text model trained like CLIP, to give matching images and texts similar vectors. Grounding DINO (2023) feeds the text into a DETR-style detector. (Its name refers to a DETR variant called DINO, not to the self-supervised method of the same name.) It reaches 52.5 AP on COCO without having been trained on COCO.

These models are most useful when there are no labels yet: you type the class names, get boxes, and correct them instead of drawing all of them yourself. But they are strong mainly on common objects. [Roboflow100-VL](https://arxiv.org/abs/2505.20612) is a collection of 100 datasets with many unusual classes. There Grounding DINO scores 16 mAP when it gets only the class names, while the smallest YOLO model, trained on the boxes of each dataset, reaches 55. So once the classes are fixed and labelled boxes exist, train a detector on them.

## Pitfalls
- **Box format.** Code can expect two corners or a corner plus width and height, the centre or a corner, pixels or fractions of the image, $$(x, y)$$ or $$(\text{row}, \text{col})$$. If two parts of a program disagree, the mAP is near zero or, worse, wrong but believable. Draw a few predicted and ground-truth boxes on their images before you trust any number.
- **Augmentations must move the boxes.** If an image is flipped, cropped or resized for training, its boxes must be changed in the same way. Otherwise the labels are wrong, and no error message appears. A box that is cut by a crop must be shortened to the visible part or left out.
- **Small objects.** In a feature map with one position every 16 or 32 pixels, an object of 20 pixels covers only one or two positions. Use larger input images or a feature pyramid, or cut large images into tiles. Aerial and satellite images often need tiles. An object on the border between two overlapping tiles is then found twice, so run NMS on the detections of all tiles together.
- **Anchors that do not fit the data.** The default sizes and shapes in most libraries were chosen for everyday photos such as those of COCO. Very thin objects (poles, lines of text) or tiny ones (vehicles in satellite images) may overlap every anchor too little to count as a good match, and the detector learns them poorly.
- **The NMS threshold.** Too high a value leaves duplicates, too low a value deletes real neighbours. Choose it on validation images that are as crowded as the ones you will use the detector on.
- **mAP does not choose a score threshold.** It sums up the results at all thresholds, including detections with very low scores. In use, a system needs one threshold. Choose it on validation data for the precision or recall you need.
- **Labels that differ between people.** One annotator draws a box around a half-hidden car and another does not, and some draw boxes tighter than others. At COCO's high IoU thresholds even a perfect detector then loses points. [[Data Quality]] covers errors in labels in general.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Compute the IoU of $$A = (0, 0, 4, 4)$$ and $$B = (1, 1, 5, 5)$$. Does $$B$$ count as a hit at threshold 0.5?</summary>

The boxes share the region from $$(1, 1)$$ to $$(4, 4)$$, with area $$3 \times 3 = 9$$. Each box has area $$4 \times 4 = 16$$, so the union is $$16 + 16 - 9 = 23$$ and $$\mathrm{IoU} = 9/23 = 0.39$$. This is below 0.5, so $$B$$ is not a hit, although it is shifted by only a quarter of its side in each direction.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the NMS example, what would change with an IoU threshold of 0.78 instead of 0.5?</summary>

B has IoU 0.80 with A, still above 0.78, so it is removed. D has IoU 0.75 with A, now below the threshold, so it survives; it is then compared with C, which it hardly overlaps (IoU 0.02), and is kept. The output is A, C and D: the car on the left is detected twice, and the duplicate D becomes a false positive in mAP.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why did one-stage detectors trail two-stage ones until the focal loss, and what does the focal loss change?</summary>

A one-stage detector scores around 100,000 anchors per image, and almost all are background that is easy to recognize. Each has a small cross-entropy loss, but together these are larger than the losses of the few objects, so training works mostly on examples the detector already gets right. In two-stage detectors the proposal stage has removed most of the background before the classifier runs. The focal loss multiplies each loss by $$(1 - p_t)^\gamma$$, where $$p_t$$ is the probability given to the right answer. With $$\gamma = 2$$ and $$p_t = 0.99$$ this factor is $$0.01^2 = 10^{-4}$$, so easy examples almost stop counting and the hard ones decide what is learned.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">DETR uses no NMS. What in its training stops it from predicting the same object twice?</summary>

The one-to-one matching. For each training image, the Hungarian algorithm matches every ground-truth object to exactly one prediction. A second prediction of the same object stays unmatched and is trained toward "no object", so duplicates are penalized directly. The object queries can avoid duplicates because they attend to each other and can take into account what the other queries predict.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A paper reports 0.62 mAP for detector X; another reports 0.45 AP on COCO for detector Y. Is X better?</summary>

You cannot tell. 0.62 may be AP@0.5 (PASCAL-style), while COCO AP averages over IoU thresholds from 0.5 to 0.95 and is always lower for the same detector. The datasets may also differ. Compare only numbers computed with the same metric, IoU thresholds and test set.

</details>

## Learn more
- [Ren et al., Faster R-CNN](https://arxiv.org/abs/1506.01497): the region proposal network, anchors and the four box offsets used in this note.
- [Redmon et al., You Only Look Once](https://arxiv.org/abs/1506.02640): the first YOLO, a short and readable account of one-stage detection.
- [Lin et al., Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002): RetinaNet and the class-imbalance argument.
- [Carion et al., End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872): DETR, set prediction and Hungarian matching.
- [Liu et al., Grounding DINO](https://arxiv.org/abs/2303.05499): a DETR-style detector that takes class names or phrases as text.
- [COCO detection evaluation](https://cocodataset.org/#detection-eval): the official definition of AP, AP50, AP75 and the small/medium/large breakdown.
