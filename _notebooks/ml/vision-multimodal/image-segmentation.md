---
title: Image Segmentation
updated: 2027-01-01
order: 6
tags: [vision, segmentation]
aliases: [Segmentation, Semantic Segmentation, Instance Segmentation, Panoptic Segmentation, U-Net, Mask R-CNN, Segment Anything, SAM, mIoU]
---
> **Why it matters.** A box around a road says little about where the road actually is. Segmentation labels every pixel: this pixel is road, that one is pavement, these belong to the second car. Self-driving cars need the drivable area, map makers need building outlines from satellite images, photo editors need to cut a person out of the background. The tools it introduced, encoder–decoder networks with skip connections, transposed convolutions and overlap metrics such as IoU and Dice, are used well beyond segmentation, for example in the U-Net denoisers of [[Diffusion Models]].

**Builds on:** [[Convolutional Neural Networks]] · [[Object Detection]] · [[Cross-Entropy and KL Divergence]] · [[Evaluation Metrics]] · [[Residual Connections]] · [[Transfer Learning]]<br>**Leads to:** [[Diffusion Models]] · [[Autoencoders and VAEs]] · [[Vision Transformer]] · [[Vision-Language Models]]
{: .nb-path}

## Three kinds of segmentation
Segmentation assigns labels to pixels instead of to whole images. Three versions of the task differ in what the label says.

- **Semantic segmentation** gives every pixel a class: road, sky, car, person. Two cars next to each other become one "car" region; the model does not say how many there are.
- **Instance segmentation** finds each countable object and gives it its own mask: car 1, car 2, person 1. Pixels that belong to no object (road, sky) get no label.
- **Panoptic segmentation** combines the two: every pixel gets a class, and pixels of countable **things** (cars, people) also get an instance id, while amorphous **stuff** (road, sky, grass) gets only a class.

<figure class="nb-fig">
<svg viewBox="0 0 640 220" width="640" role="img" aria-label="The same simple street scene labelled three ways. Semantic: sky, road, both cars in one colour, a person. Instance: only the two cars and the person, each in its own colour; sky and road unlabelled. Panoptic: sky and road labelled, and the two cars and the person each with their own id.">
<text class="tb" x="20" y="20">a</text><text class="t" x="34" y="20">semantic</text>
<text class="tb" x="230" y="20">b</text><text class="t" x="244" y="20">instance</text>
<text class="tb" x="440" y="20">c</text><text class="t" x="454" y="20">panoptic</text>
<rect class="f1" x="20" y="30" width="180" height="50" fill-opacity="0.25"/>
<rect class="fm" x="20" y="80" width="180" height="70"/>
<rect class="f2" x="40" y="95" width="60" height="35"/><rect class="f2" x="85" y="102" width="60" height="38"/>
<rect class="f3" x="165" y="80" width="12" height="55"/>
<rect class="cm thin" x="20" y="30" width="180" height="120"/>
<text class="ts tc" x="110" y="58">sky</text><text class="ts tc" x="60" y="146">road</text>
<text class="ts tc" x="92" y="124">car</text><text class="ts tc" x="171" y="76">person</text>
<rect class="f2" x="250" y="95" width="60" height="35"/><rect class="f1" x="295" y="102" width="60" height="38" fill-opacity="0.8"/>
<rect class="f3" x="375" y="80" width="12" height="55"/>
<rect class="cm thin" x="230" y="30" width="180" height="120"/>
<text class="ts tc" x="270" y="116">car 1</text><text class="ts tc" x="325" y="125">car 2</text><text class="ts tc" x="381" y="76">person 1</text>
<rect class="f1" x="440" y="30" width="180" height="50" fill-opacity="0.25"/>
<rect class="fm" x="440" y="80" width="180" height="70"/>
<rect class="f2" x="460" y="95" width="60" height="35"/><rect class="f2" x="505" y="102" width="60" height="38" fill-opacity="0.5"/>
<path class="cm" d="M505,102 V140 H565 V102 Z"/>
<rect class="f3" x="585" y="80" width="12" height="55"/>
<rect class="cm thin" x="440" y="30" width="180" height="120"/>
<text class="ts tc" x="530" y="58">sky</text><text class="ts tc" x="480" y="146">road</text>
<text class="ts tc" x="480" y="116">car 1</text><text class="ts tc" x="535" y="125">car 2</text><text class="ts tc" x="591" y="76">person 1</text>
<text class="ts tc" x="110" y="172">one class per pixel;</text><text class="ts tc" x="110" y="187">the two cars merge</text>
<text class="ts tc" x="320" y="172">one mask per object;</text><text class="ts tc" x="320" y="187">sky and road unlabelled</text>
<text class="ts tc" x="530" y="172">class for every pixel,</text><text class="ts tc" x="530" y="187">plus an id for each thing</text>
</svg>
<figcaption>Figure 1. One street scene, three tasks. (a) Semantic segmentation labels every pixel with a class, so the two overlapping cars become one "car" region. (b) Instance segmentation separates the cars but ignores the background. (c) Panoptic segmentation does both: stuff classes (sky, road) and things with ids.</figcaption>
</figure>

Semantic segmentation is the simplest to set up and is what the next sections build. Instance segmentation is usually built on a detector, so it comes after (see [Instance segmentation with Mask R-CNN](#instance-segmentation-with-mask-r-cnn)).

## Per-pixel classification with a fully convolutional network
Semantic segmentation is image classification done at every pixel. If an image classifier outputs $$K$$ class scores, a segmentation network outputs a $$K$$-channel map of the same height and width as the image, $$\hat Y \in \mathbb{R}^{H \times W \times K}$$, one [[Softmax]] per pixel. The predicted label map is the argmax over channels at each pixel.

A classification CNN cannot do this directly. It ends with dense layers that need a fixed input size and mix all positions together, so the output says "car" but not where. The **fully convolutional network** (FCN, 2015) showed how to get a map from such a classifier without changing its weights.

1. **Look at the first dense layer.** Its input is a feature map of size $$7 \times 7 \times C$$, and each of its units takes a weighted sum of all $$7 \cdot 7 \cdot C$$ numbers.
2. **See it as a filter.** A $$7 \times 7$$ convolution filter takes the same weighted sum of the $$7 \times 7$$ window under it. On a $$7 \times 7$$ map there is only one window, so the two give the same result.
3. **Use a larger image.** Now the feature map is larger than $$7 \times 7$$. The dense layer no longer fits, but the filter slides over the map and gives one result per position.
4. **Treat the later dense layers the same way.** They see only the outputs at one position, so they become $$1 \times 1$$ convolutions.

The network now accepts any image size and outputs a *grid* of class scores instead of one vector: a coarse segmentation. Pre-trained classification weights carry over unchanged, which is why [[Transfer Learning]] from ImageNet was immediately useful for segmentation.

The catch is resolution. A typical backbone downsamples by 32, so a $$512 \times 1024$$ street image gives a $$16 \times 32$$ score map, each cell covering $$32 \times 32$$ pixels. Upsampling it to full size gives blobs with no sharp edges and no thin objects. FCN improved this by adding score maps from earlier, finer layers (stride 16 and 8) before upsampling. That idea, combining coarse "what" with fine "where", is used in most segmentation architectures since.

## U-Net
Deep layers know *what* is in a region but have lost precise position; early layers know exact edges but not what they belong to. An **encoder–decoder** network uses both.

- The **encoder** is a classification-style CNN: convolutions and downsampling, halving resolution and growing channels at each stage, ending in a small, semantically rich map.
- The **decoder** mirrors it: upsampling stages that double resolution back to the input size.
- **Skip connections** carry each encoder stage's feature map across to the decoder stage of the same resolution, so the decoder can recover sharp boundaries that the bottleneck has blurred.

The **U-Net** (2015) is the standard form; it was designed for biomedical microscopy images, where training sets were tiny, and became the default architecture for segmentation in every field. Its skips **concatenate** encoder features with upsampled decoder features along the channel axis, followed by convolutions that learn how to combine them. This differs from the [[Residual Connections]] of a ResNet, which *add* a layer's input to its output to ease optimization; U-Net skips exist to bring back spatial detail.

<figure class="nb-fig">
<img src="/assets/img/notebook/image-segmentation-unet.png" alt="U-shaped network diagram. Blue bars are feature maps labelled with channel counts (1, 64, 128, 256, 512, 1024) and spatial sizes (572 by 572 down to 28 by 28). The left side goes down with red max-pool arrows, the right side goes up with green up-convolution arrows, and long grey copy-and-crop arrows join each left level to the right level at the same height. Legend: conv 3x3 ReLU, copy and crop, max pool 2x2, up-conv 2x2, conv 1x1." width="640" loading="lazy">
<figcaption>Figure 2. The U-Net. The contracting path (left) applies two 3×3 convolutions per stage and halves the resolution with 2×2 max pooling while doubling the channels; the expanding path (right) upsamples with 2×2 up-convolutions and concatenates the encoder map of the same resolution (grey arrows). The maps are cropped because the original uses unpadded convolutions; most implementations today pad, so input and output have the same size. A final 1×1 convolution gives a class score for every pixel.
<span class="nb-credit">Source: Ronneberger, Fischer and Brox (2015), <a href="https://arxiv.org/abs/1505.04597">U-Net: Convolutional Networks for Biomedical Image Segmentation</a>, MICCAI 2015, Fig. 1.</span></figcaption>
</figure>

With padded convolutions and four 2× downsamplings, a $$256 \times 256$$ input reaches a $$16 \times 16$$ bottleneck and is upsampled back through $$32, 64, 128$$ to $$256 \times 256$$. Input sizes must be divisible by $$2^4 = 16$$, or the skip maps and upsampled maps will not line up.

Modern segmentation models keep this shape with stronger parts: a ResNet or [[Vision Transformer]] encoder pre-trained on large datasets, and a light decoder. DeepLab-style models use a different route to resolution, described next.

## Upsampling and the transposed convolution
The decoder needs to make maps *larger*. There are two common choices.

**Interpolation then convolution.** Resize by nearest-neighbour or bilinear interpolation (no parameters), then apply a normal convolution to refine.

**Transposed convolution** (sometimes misleadingly called "deconvolution"). This is upsampling with learned weights. Each input value multiplies the whole kernel and "stamps" the result onto the output. The stamp moves $$s$$ output positions for every input position, and where stamps overlap, they add up.

**By hand.** Take a 1-D input $$x = (1, 2)$$, kernel $$w = (1, 2, 1)$$ and stride $$s = 2$$ (Figure 3).

1. The first input stamps $$1 \cdot w = (1, 2, 1)$$ at positions 0 to 2.
2. The second stamps $$2 \cdot w = (2, 4, 2)$$ two steps further, at positions 2 to 4.
3. Position 2 gets a value from both. Adding up gives

$$
y = (1,\ 2,\ 1 + 2,\ 4,\ 2) = (1,\ 2,\ 3,\ 4,\ 2) .
$$

Two inputs became five outputs. This is exactly the operation that [[Backpropagation]] performs to send gradients back through a strided convolution, run forwards ([[Convolutional Neural Networks]] derives it).

**The output size.** With $$n$$ inputs, the last stamp starts $$(n - 1)\, s$$ positions after the first and is $$k$$ long, where $$k$$ is the kernel size. Padding $$p$$ cuts $$p$$ positions off each end. So the output length along one axis is

$$
n_{\text{out}} = (n - 1)\, s - 2p + k .
$$

In the example, $$(2 - 1) \cdot 2 - 0 + 3 = 5$$. This is the inverse of the convolution formula $$n = \lfloor (n_{\text{out}} + 2p - k)/s \rfloor + 1$$. Two standard settings double the size:

- $$k = 2, s = 2, p = 0$$ gives $$(n - 1) \cdot 2 + 2 = 2n$$.
- $$k = 4, s = 2, p = 1$$ gives $$(n - 1) \cdot 2 - 2 + 4 = 2n$$.

For a $$16 \times 16$$ map, both give $$32 \times 32$$.

<figure class="nb-fig">
<svg viewBox="0 0 640 230" width="640" role="img" aria-label="Transposed convolution in one dimension. Input cells 1 and 2. The first stamps the kernel times 1, values 1, 2, 1, at output positions 0 to 2; the second stamps the kernel times 2, values 2, 4, 2, at positions 2 to 4. Their sum is 1, 2, 3, 4, 2; position 2 receives two contributions.">
<text class="t" x="20" y="30">input x</text>
<rect class="fm" x="40" y="44" width="40" height="34"/><rect class="fm" x="80" y="44" width="40" height="34"/>
<rect class="cm thin" x="40" y="44" width="80" height="34"/><line class="cm thin" x1="80" y1="44" x2="80" y2="78"/>
<text class="t tc" x="60" y="66">1</text><text class="t tc" x="100" y="66">2</text>
<text class="ts" x="20" y="196">kernel w = (1, 2, 1)</text>
<text class="ts" x="20" y="212">stride 2</text>
<path class="ax" d="M60,78 V86 Q60,111 200,111 H212"/><path class="ax" d="M205,107 L212,111 L205,115"/>
<path class="ax" d="M100,78 V96 Q100,151 200,151 H212"/><path class="ax" d="M205,147 L212,151 L205,155"/>
<text class="ts tc" x="250" y="40">0</text><text class="ts tc" x="290" y="40">1</text><text class="ts tc" x="330" y="40">2</text><text class="ts tc" x="370" y="40">3</text><text class="ts tc" x="410" y="40">4</text>
<text class="ts" x="220" y="56">output position</text>
<rect class="f1" x="230" y="94" width="120" height="34" fill-opacity="0.2"/>
<path class="c1 thin" d="M230,94 H350 V128 H230 Z M270,94 V128 M310,94 V128"/>
<text class="t tc" x="250" y="116">1</text><text class="t tc" x="290" y="116">2</text><text class="t tc" x="330" y="116">1</text>
<rect class="f2" x="310" y="134" width="120" height="34" fill-opacity="0.2"/>
<path class="c2 thin" d="M310,134 H430 V168 H310 Z M350,134 V168 M390,134 V168"/>
<text class="t tc" x="330" y="156">2</text><text class="t tc" x="370" y="156">4</text><text class="t tc" x="410" y="156">2</text>
<text class="ts" x="440" y="116">1 · w</text><text class="ts" x="440" y="156">2 · w</text>
<rect class="f3" x="310" y="184" width="40" height="34" fill-opacity="0.35"/>
<path class="cm" d="M230,184 H430 V218 H230 Z M270,184 V218 M310,184 V218 M350,184 V218 M390,184 V218"/>
<text class="tb tc" x="250" y="206">1</text><text class="tb tc" x="290" y="206">2</text><text class="tb tc" x="330" y="206">3</text><text class="tb tc" x="370" y="206">4</text><text class="tb tc" x="410" y="206">2</text>
<text class="ts" x="440" y="206">sum y</text>
<text class="ts" x="500" y="190">position 2 gets</text><text class="ts" x="500" y="205">two stamps, the</text><text class="ts" x="500" y="220">others one</text>
</svg>
<figcaption>Figure 3. A transposed convolution with kernel (1, 2, 1) and stride 2, computed by hand. Each input value scales the kernel and places it two output positions further than the previous one; overlapping stamps add. Because the kernel size (3) is not a multiple of the stride (2), position 2 gets two contributions and its neighbours one: the uneven overlap behind checkerboard artifacts.</figcaption>
</figure>

When $$k$$ is not a multiple of $$s$$, as here, some output positions receive more stamps than others. In 2-D this uneven overlap makes a regular grid pattern, the **checkerboard artifact** visible in many early generated images. Choosing $$k$$ divisible by $$s$$ (such as $$k = 4, s = 2$$, or $$k = s = 2$$) removes the uneven overlap, although the learned kernel can still produce a milder pattern; interpolation followed by a convolution is the safer choice.

## Dilated convolutions
Another way to keep resolution is to downsample less. Removing the last downsampling stages of a backbone keeps the map at stride 8 instead of 32, but then each 3×3 filter sees a smaller part of the image. A **dilated** (atrous) convolution restores the context by spreading the kernel's taps $$d$$ pixels apart. A kernel of size $$k$$ with dilation $$d$$ covers

$$
k_{\text{eff}} = k + (k - 1)(d - 1)
$$

pixels with only $$k$$ weights: a 3×3 kernel with $$d = 2$$ covers 5×5, with $$d = 4$$ covers 9×9. Stacking 3×3 layers with dilations 1, 2, 4 and stride 1 grows the receptive field as 3, 7, 15, exponentially, without losing any resolution. The DeepLab family of models is built on this, adding parallel branches with several dilation rates (atrous spatial pyramid pooling) to see context at several scales. The cost is memory: high-resolution feature maps in the deep layers are expensive.

## Instance segmentation with Mask R-CNN
Semantic segmentation cannot separate two touching cars, because both pixels say "car". Instance segmentation usually starts from an [[Object Detection|object detector]], which already separates objects into boxes, and segments inside each box. **Mask R-CNN** (2017) does exactly this. It is Faster R-CNN with a third head: for every region of interest, next to the class and box heads, a small fully convolutional network predicts a $$28 \times 28$$ mask, which is resized to the box and pasted into the image.

<figure class="nb-fig">
<img src="/assets/img/notebook/image-segmentation-mask-rcnn.png" alt="Pipeline diagram. A photo of children playing football with a box around one player feeds a large feature-map block; a grid-shaped region inside it is extracted by RoIAlign into a smaller block, which branches to a class and box output and through two conv layers to a mask; on the right the same photo shows each player and the ball covered by a differently coloured mask." width="640" loading="lazy">
<figcaption>Figure 4. Mask R-CNN. Each region proposal is sampled from the shared feature map with RoIAlign; one branch predicts the class and refines the box, as in Faster R-CNN, and a small convolutional branch predicts the object's mask. Output: one mask per detected object, the ball included.
<span class="nb-credit">Source: He, Gkioxari, Dollár and Girshick (2017), <a href="https://arxiv.org/abs/1703.06870">Mask R-CNN</a>, ICCV 2017, Fig. 1.</span></figcaption>
</figure>

Two details made it work.

- **RoIAlign.** RoI pooling rounds the region's coordinates to the feature-map grid, a misalignment of up to half a cell, which is 8 pixels at stride 16: harmless for a class label, ruinous for a mask. RoIAlign keeps the exact coordinates and reads features by bilinear interpolation.
- **Masks decoupled from classes.** The mask head predicts one binary mask per class with a per-pixel sigmoid, and the loss (binary cross-entropy) uses only the mask of the object's true class. The classes do not compete for pixels; the class head decides what the object is, the mask head only where it is.

Panoptic models combine a semantic branch for stuff with an instance branch for things, or, in more recent designs (Mask2Former, and DETR, which has a panoptic variant), predict one mask per learned query for things and stuff alike, matched to the ground truth as in [[Object Detection|DETR]].

## Losses and class imbalance
The standard loss is the [[Cross-Entropy and KL Divergence|cross-entropy]] at every pixel, averaged over the $$HW$$ pixels:

$$
\mathcal{L}_{\text{CE}} = -\frac{1}{HW} \sum_{i=1}^{HW} \log \hat p_{i, y_i} ,
$$

where $$\hat p_{i, y_i}$$ is the predicted probability of pixel $$i$$'s true class. Pixels with an **ignore** label (often 255, for unlabelled or ambiguous regions) are left out of the sum.

Every pixel counts equally, so large classes dominate. In a street scene, road, building and sky cover most pixels, while poles, traffic signs and bicycles cover a few percent; a model can lower the loss a lot by getting the road right and the poles wrong. Two common remedies:

- **Class weights**: multiply each pixel's loss by a weight $$w_{y_i}$$ that is larger for rare classes, for example proportional to the inverse of the class frequency (often softened, since raw inverse frequencies can be huge).
- **Dice loss**, which measures overlap directly. With predicted probabilities $$p_i$$ and binary targets $$g_i$$ for one class,

$$
\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum_i p_i g_i}{\sum_i p_i + \sum_i g_i} .
$$

It is a ratio, so a class covering 100 pixels and one covering 100,000 count equally once averaged over classes. A small constant is added to numerator and denominator in practice to avoid dividing by zero for empty masks.

**By hand.** Four pixels, two of which belong to the class: $$g = (1, 1, 0, 0)$$, predicted $$p = (0.9, 0.8, 0.2, 0.1)$$. Then $$\sum p_i g_i = 1.7$$, $$\sum p_i = 2.0$$, $$\sum g_i = 2$$, so the soft Dice is $$3.4 / 4 = 0.85$$ and the loss $$0.15$$.

Dice gradients are noisy when the class covers very few pixels, so many practitioners use cross-entropy plus Dice. The focal loss from [[Object Detection]] is a third option.

## Pixel accuracy, IoU and Dice
**Pixel accuracy**, the fraction of correctly labelled pixels, has the same flaw as accuracy for any imbalanced problem ([[Evaluation Metrics]]): the large classes decide it. The standard metric is the **IoU** of each class, the same intersection over union as for boxes but on pixel sets:

$$
\mathrm{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}, \qquad \mathrm{mIoU} = \frac{1}{K} \sum_{c=1}^{K} \mathrm{IoU}_c ,
$$

where $$TP_c$$ counts pixels correctly labelled $$c$$, $$FP_c$$ pixels wrongly labelled $$c$$ and $$FN_c$$ pixels of class $$c$$ labelled something else. The **mean IoU** (mIoU) averages over classes, so a small class counts as much as the road. The **Dice coefficient** (identical to the F1 score on pixels) is $$2\,TP / (2\,TP + FP + FN)$$; it relates to IoU by $$\mathrm{Dice} = 2\,\mathrm{IoU} / (1 + \mathrm{IoU})$$, so the two always rank models the same way on a single class, with Dice the larger number.

**By hand.** A $$10 \times 10$$ crop has 100 pixels: 96 background and 4 belonging to a thin pole.

1. Model A labels everything background. Pixel accuracy $$96/100 = 96\%$$. Pole IoU $$= 0$$. Background IoU $$= 96/100 = 0.96$$. mIoU $$= (0 + 0.96)/2 = 0.48$$.
2. Model B labels 6 pixels as pole, 3 of them correctly; it misses 1 pole pixel. Pole: $$TP = 3$$, $$FP = 3$$, $$FN = 1$$, IoU $$= 3/7 = 0.43$$, Dice $$= 6/10 = 0.60$$. Background: $$TP = 93$$, $$FP = 1$$, $$FN = 3$$, IoU $$= 93/97 = 0.96$$. mIoU $$= (0.43 + 0.96)/2 = 0.69$$. Pixel accuracy $$= (3 + 93)/100 = 96\%$$.

Pixel accuracy cannot tell the two models apart; mIoU shows that B found most of the pole and A none of it. Check the Dice relation: $$2 \cdot 0.429 / 1.429 = 0.60$$.

**When comparing numbers, check how IoU was averaged.** Benchmarks such as Cityscapes and PASCAL VOC accumulate $$TP$$, $$FP$$ and $$FN$$ for each class over the *whole* test set and compute IoU once. Averaging per-image IoUs gives a different number, and per-image IoU is undefined for a class absent from both the image and the prediction.

**Panoptic segmentation has its own metric**, because it must judge both how well segments are outlined and whether each object was found. **Panoptic quality** (PQ) first matches predicted and true segments whose IoU is above 0.5. Here $$TP$$, $$FP$$ and $$FN$$ count matched, extra and missed segments, not pixels:

$$
\mathrm{PQ} = \frac{\sum_{\text{TP}} \mathrm{IoU}}{\lvert TP \rvert + \tfrac{1}{2} \lvert FP \rvert + \tfrac{1}{2} \lvert FN \rvert} .
$$

Suppose a photo has 3 cars. The model matches two of them, with IoU 0.8 and 0.6, misses the third, and predicts one car that is not there. Then $$\mathrm{PQ} = 1.4 / (2 + 0.5 + 0.5) = 0.47$$. Looser outlines lower the top of the fraction; missed or invented objects raise the bottom.

## Segment Anything
Every model so far segments a fixed list of classes it was trained on. **Segment Anything** (SAM, 2023) instead segments whatever the user points at. It has three parts: a large [[Vision Transformer]] image encoder that runs once per image; a prompt encoder for points, boxes or a rough mask; and a light mask decoder that combines the two with [[Attention]] and outputs a mask in a fraction of a second, so a user can click interactively. A single click is ambiguous (a wheel, the car, or the car and its trailer?), so SAM outputs three candidate masks with a predicted IoU for each.

SAM was trained on SA-1B, 11 million images with 1.1 billion masks, mostly produced by the model itself in a loop of annotation and retraining. It segments objects of kinds it never saw labelled, in everyday photos, drone images or paintings, without fine-tuning. It is class-agnostic: it outputs masks, not names, so it was usually paired with something that supplies the prompts and the labels, such as an [[Object Detection#Open-vocabulary detection|open-vocabulary detector]] whose boxes become prompts. SAM 2 (2024) extends the same idea to video, tracking a prompted object across frames.

SAM 3 (2025) adds the missing part. Its prompt can be a concept: a short noun phrase such as "yellow school bus", or an example box. It returns a mask for every matching object in an image or a short video, and keeps each object's identity across frames. Inside, a DETR-style detector conditioned on the prompt finds the objects and a tracker with the architecture of SAM 2 follows them, so detector and segmenter are now one model. The phrases must be simple; a description that needs reasoning still has to go through a [[Vision-Language Models|vision-language model]] first.

## Pitfalls
- **Resizing label maps.** Resize masks with nearest-neighbour interpolation. Bilinear interpolation of class ids 3 and 7 produces 5, a class that is not there.
- **Paired augmentation.** Every geometric transform (flip, crop, rotation, scale) must be applied identically to the image and the mask; colour changes go to the image only.
- **Ignore labels and void pixels.** Make sure the loss and the metric skip them; counting "void" as a class inflates or deflates mIoU.
- **Output stride versus thin objects.** At stride 32 a 10-pixel-wide pole is below one cell. Use skips, a stride-8 design or higher input resolution if thin structures matter.
- **Large images.** Satellite and aerial images are far larger than GPU memory allows; tile them with overlap and stitch, keeping the centre of each tile's prediction, where the model saw full context.
- **Boundary noise.** Annotators disagree most at object edges, so a few points of mIoU may be label noise; boundary-focused metrics help when edges matter.
- **Label id mismatches.** Datasets number their classes differently, and some pre-trained checkpoints were trained on a different class list; map ids explicitly when fine-tuning or evaluating.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A transposed convolution with kernel 3, stride 2 and padding 1 is applied to a $$32 \times 32$$ map. What is the output size, and how could you get exactly $$64 \times 64$$?</summary>

$$n_{\text{out}} = (32 - 1) \cdot 2 - 2 + 3 = 63$$, so $$63 \times 63$$. Frameworks add an `output_padding` of 1 to reach 64; or use kernel 4, stride 2, padding 1, which gives $$(31) \cdot 2 - 2 + 4 = 64$$ and, with the kernel a multiple of the stride, avoids uneven overlap.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A road-scene model has 98% pixel accuracy but an mIoU of 0.45. How can both be true?</summary>

Pixel accuracy is dominated by the large classes (road, building, sky), which the model gets right. mIoU averages the IoU over classes, so small classes such as poles, signs and bicycles count as much as the road; if the model segments those badly, their low IoUs pull the mean down. The by-hand example in [Pixel accuracy, IoU and Dice](#pixel-accuracy-iou-and-dice) shows the same effect.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A class has IoU 0.5. What is its Dice coefficient? And with IoU 0.8?</summary>

$$\mathrm{Dice} = 2\,\mathrm{IoU}/(1 + \mathrm{IoU})$$: $$1/1.5 = 0.67$$ for IoU 0.5, and $$1.6/1.8 = 0.89$$ for IoU 0.8. Dice is always at least as large as IoU, and they agree only at 0 and 1.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why do U-Net skips concatenate encoder features instead of adding them, as a ResNet's residual connections do?</summary>

The two have different jobs. A residual connection adds a layer's input to its output to make deep networks easy to optimize; input and output have the same meaning. A U-Net skip brings fine spatial detail (edges, exact positions) from the encoder into a decoder whose features carry coarse semantic information. Concatenating keeps both sets of channels side by side and lets the next convolutions learn how to combine them.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You resize your training masks with bilinear interpolation to save memory. What goes wrong?</summary>

Masks hold class ids, not intensities. Interpolating between neighbouring ids creates values in between, so along every boundary between class 3 and class 7 some pixels become 5 (or a non-integer), a class that is not there. The model learns wrong labels at all edges. Use nearest-neighbour for masks.

</details>

## Learn more
- [Long, Shelhamer and Darrell, Fully Convolutional Networks for Semantic Segmentation](https://arxiv.org/abs/1411.4038): turning a classifier into a per-pixel predictor, with skips from finer layers.
- [Ronneberger, Fischer and Brox, U-Net](https://arxiv.org/abs/1505.04597): the encoder–decoder with concatenated skips.
- [He et al., Mask R-CNN](https://arxiv.org/abs/1703.06870): instance segmentation on top of Faster R-CNN, with RoIAlign.
- [Odena, Dumoulin and Olah, Deconvolution and Checkerboard Artifacts](https://distill.pub/2016/deconv-checkerboard/): an illustrated explanation of uneven overlap in transposed convolutions.
- [Kirillov et al., Segment Anything](https://arxiv.org/abs/2304.02643): promptable segmentation and the SA-1B dataset.
- [Carion et al., SAM 3: Segment Anything with Concepts](https://arxiv.org/abs/2511.16719): finding, segmenting and tracking every object that matches a phrase or an example.
