---
title: Image Segmentation
updated: 2027-01-02
order: 6
tags: [vision, segmentation]
aliases: [Segmentation, Semantic Segmentation, Instance Segmentation, Panoptic Segmentation, U-Net, Mask R-CNN, Segment Anything, SAM, mIoU]
---
> **Why it matters.** A box around a road says little about where the road actually is. Segmentation labels every pixel: this pixel is road, that one is pavement, these belong to the second car. Self-driving cars need the drivable area, map makers need building outlines from satellite images, photo editors need to cut a person out of the background. The networks built for this task are also used elsewhere. One of them, the U-Net, became the network inside many image generators ([[Diffusion Models]]).

**Builds on:** [[Convolutional Neural Networks]] · [[Object Detection]] · [[Cross-Entropy and KL Divergence]] · [[Evaluation Metrics]] · [[Residual Connections]] · [[Transfer Learning]]<br>**Leads to:** [[Diffusion Models]] · [[Autoencoders and VAEs]] · [[Vision Transformer]] · [[Vision-Language Models]]
{: .nb-path}

## Three kinds of segmentation
Segmentation assigns labels to pixels instead of to whole images. Three versions of the task differ in what the label says.

- **Semantic segmentation** gives every pixel a class: road, sky, car, person. Two cars next to each other become one "car" region; the model does not say how many there are.
- **Instance segmentation** finds each countable object and gives it its own **mask**, a map that says for every pixel whether it belongs to this object: car 1, car 2, person 1. Pixels that belong to no object (road, sky) get no label.
- **Panoptic segmentation** combines the two. Every pixel gets a class. Pixels of **things**, objects that can be counted (cars, people), also get a number that says which object they belong to. **Stuff**, such as road, sky and grass, cannot be counted and gets only a class.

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

The next sections build a network for semantic segmentation, the simplest of the three. Instance segmentation is usually built on an object detector and comes after that (see [Instance segmentation with Mask R-CNN](#instance-segmentation-with-mask-r-cnn)).

## Per-pixel classification with a fully convolutional network
Semantic segmentation is image classification done at every pixel. An image classifier outputs $$K$$ scores, one per class. For an image of $$H \times W$$ pixels, a segmentation network outputs $$K$$ scores at each pixel, written $$\hat Y \in \mathbb{R}^{H \times W \times K}$$. At each pixel a [[Softmax]] turns the scores into probabilities, and the pixel gets the class with the highest one.

A CNN built for classification cannot do this directly. It ends with dense layers, which need an input of a fixed size and mix all positions together, so the output says "car" but not where. The **fully convolutional network** (FCN, 2015) showed how to get a map from such a classifier without changing its weights.

1. **Look at the first dense layer.** Suppose its input is a feature map with $$7 \times 7$$ positions and $$C$$ channels. Each unit of the layer takes a weighted sum of all $$7 \cdot 7 \cdot C$$ numbers.
2. **See it as a filter.** A $$7 \times 7$$ convolution filter takes the same weighted sum of the $$7 \times 7$$ window under it. On a $$7 \times 7$$ map there is only one window, so the two give the same result.
3. **Use a larger image.** Now the feature map is larger than $$7 \times 7$$. The dense layer no longer fits, but the filter slides over the map and gives one result per position.
4. **Treat the later dense layers the same way.** They see only the outputs at one position, so they become $$1 \times 1$$ convolutions.

The network now accepts images of different sizes and outputs a *grid* of class scores instead of one vector, which is a coarse segmentation. Since the weights stay the same, a network already trained to classify the millions of labelled photos in ImageNet can be the starting point for segmentation ([[Transfer Learning]]).

The problem is that the grid is too coarse. In many CNNs the last feature map has one position for every 32 pixels in each direction (stride 32). A street image of $$512 \times 1024$$ pixels then gives only $$16 \times 32$$ positions, because $$512/32 = 16$$ and $$1024/32 = 32$$. Each position stands for a square of $$32 \times 32$$ pixels. When this grid is enlarged to the full image, edges are blurred and thin objects such as poles disappear. FCN improved this by also computing class scores from earlier, finer feature maps (stride 16 and 8) and adding them in while enlarging. Most later segmentation networks also combine the two: coarse maps that know what is in a region, and fine maps that know where its edges are.

## U-Net
Deep layers know *what* is in a region but no longer exactly where; early layers see exact edges but not what they belong to. An **encoder–decoder** network uses both.

- The **encoder** is a CNN like the ones used for classification. It works in stages. Each stage halves the height and width of the map and increases the number of channels. At the end is a small map, called the bottleneck, whose vectors describe what is in each region.
- The **decoder** goes the other way. Each of its stages doubles the height and width, until the map has the size of the input again.
- **Skip connections** copy the feature map of each encoder stage to the decoder stage of the same size. They give the decoder the exact edges, which are lost in the bottleneck.

The best-known network of this kind is the **U-Net** (2015). It was designed for microscope images in biology, where only a few labelled images were available (one of the paper's training sets has 30), and is now used for segmentation in many fields. Its skip connections **concatenate**: if the decoder map and the encoder map have 64 channels each, they are put together into one map with 128 channels, and the next convolutions learn how to combine them. The [[Residual Connections]] of a ResNet do something else. They *add* the input of a layer to its output, to make deep networks easier to train.

<figure class="nb-fig">
<img src="/assets/img/notebook/image-segmentation-unet.png" alt="U-shaped network diagram. Blue bars are feature maps labelled with channel counts (1, 64, 128, 256, 512, 1024) and spatial sizes (572 by 572 down to 28 by 28). The left side goes down with red max-pool arrows, the right side goes up with green up-convolution arrows, and long grey copy-and-crop arrows join each left level to the right level at the same height. Legend: conv 3x3 ReLU, copy and crop, max pool 2x2, up-conv 2x2, conv 1x1." width="640" loading="lazy">
<figcaption>Figure 2. The U-Net. The number above each bar is the number of channels. In the encoder (left), each stage applies two 3×3 convolutions, then 2×2 max pooling halves the height and width, and the next stage doubles the channels. In the decoder (right), 2×2 up-convolutions, explained in the next section, double the size, and the encoder map of the same stage is attached (grey arrows). The original has no padding, so every 3×3 convolution makes the map 2 pixels smaller in each direction, and the encoder maps must be cropped to fit. Most versions today use padding, so input and output have the same size. A final 1×1 convolution gives the class scores of every pixel.
<span class="nb-credit">Source: Ronneberger, Fischer and Brox (2015), <a href="https://arxiv.org/abs/1505.04597">U-Net: Convolutional Networks for Biomedical Image Segmentation</a>, MICCAI 2015, Fig. 1.</span></figcaption>
</figure>

The size is halved four times. With padding, an input of $$256 \times 256$$ becomes 128, 64, 32 and finally $$16 \times 16$$ at the bottleneck, and the decoder goes back through $$32, 64, 128$$ to $$256 \times 256$$. The height and width of the input must be divisible by $$2^4 = 16$$. Otherwise a size is rounded down on the way, and the decoder map no longer has the same size as the encoder map it should be joined with.

Many newer segmentation models keep this shape but use a pre-trained ResNet or [[Vision Transformer]] as the encoder, with a small decoder. Another family, DeepLab, avoids making the map so small in the first place (see [Dilated convolutions](#dilated-convolutions)).

## Upsampling and the transposed convolution
The decoder needs to make maps *larger*. There are two common choices.

**Interpolation then convolution.** First enlarge the map with a fixed rule. Nearest-neighbour interpolation gives each new position the value of the closest old one; bilinear interpolation takes a weighted average of the four closest. Neither has weights to learn. A normal convolution with learned weights then improves the result.

**Transposed convolution** (also called "up-convolution", or "deconvolution", which is misleading because it does not undo a convolution). This enlarges the map with learned weights. Each input value is multiplied by the whole kernel, and the result is placed on the output like a stamp. For the next input value the stamp moves $$s$$ output positions further; $$s$$ is the stride. Where stamps overlap, their values are added.

**By hand.** Take a 1-D input $$x = (1, 2)$$, kernel $$w = (1, 2, 1)$$ and stride $$s = 2$$ (Figure 3).

1. The first input stamps $$1 \cdot w = (1, 2, 1)$$ at positions 0 to 2.
2. The second stamps $$2 \cdot w = (2, 4, 2)$$ two steps further, at positions 2 to 4.
3. Position 2 gets a value from both. Adding up gives

$$
y = (1,\ 2,\ 1 + 2,\ 4,\ 2) = (1,\ 2,\ 3,\ 4,\ 2) .
$$

Two inputs became five outputs. [[Backpropagation]] does the same computation when it sends gradients back through a convolution with stride 2 ([[Convolutional Neural Networks]] derives it). Here it is used in the forward pass.

**The output size.** With $$n$$ inputs, the last stamp starts $$(n - 1)\, s$$ positions after the first and is $$k$$ long, where $$k$$ is the kernel size. Padding $$p$$ cuts $$p$$ positions off each end. So the output length along one axis is

$$
n_{\text{out}} = (n - 1)\, s - 2p + k .
$$

In the example, $$n = 2$$, $$s = 2$$, $$k = 3$$ and $$p = 0$$, so $$(2 - 1) \cdot 2 - 0 + 3 = 5$$. A normal convolution with the same $$k$$, $$s$$ and $$p$$ goes back from $$n_{\text{out}}$$ to $$n$$ positions, by the size formula $$n = \lfloor (n_{\text{out}} + 2p - k)/s \rfloor + 1$$; here $$\lfloor (5 - 3)/2 \rfloor + 1 = 2$$. Two common settings double the size exactly:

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
<figcaption>Figure 3. The example computed above: a transposed convolution with kernel (1, 2, 1) and stride 2. Each input value is multiplied by the kernel, and the second stamp is placed two output positions after the first. Where they overlap, the values are added. The kernel size (3) is not a multiple of the stride (2), so position 2 gets two stamps and the other positions one. This uneven overlap causes the checkerboard artifact described below.</figcaption>
</figure>

When $$k$$ is not a multiple of $$s$$, as here, some output positions receive more stamps than others. In an image this happens in both directions and can leave a regular pattern of lighter and darker squares, the **checkerboard artifact**, visible in many early generated images. If $$k$$ is divisible by $$s$$ (such as $$k = 4, s = 2$$, or $$k = s = 2$$), every position away from the border gets the same number of stamps. The pattern can still appear if the learned weights of the kernel are uneven, but it is weaker. Interpolation followed by a convolution avoids stamps altogether and is the safer choice.

## Dilated convolutions
Instead of enlarging a small map, one can avoid making it so small. If the last two halvings of a CNN are left out, its final map has stride 8 instead of 32. But then each 3×3 filter in the last layers sees a smaller part of the image, and the surroundings often help to tell what a pixel belongs to. A **dilated** (or atrous) convolution makes the filter see further without adding weights. It leaves gaps, so that neighbouring weights of the kernel are applied $$d$$ positions apart. With $$d = 1$$ it is a normal convolution. With $$d = 2$$, a row of 3 weights reads positions 0, 2 and 4 and so spans 5 positions. In general, a kernel of size $$k$$ has $$k - 1$$ steps between its weights, and each step adds $$d - 1$$ skipped positions, so along one axis it spans

$$
k_{\text{eff}} = k + (k - 1)(d - 1)
$$

positions. A 3×3 kernel with $$d = 2$$ covers 5×5, and with $$d = 4$$ it covers $$3 + 2 \cdot 3 = 9$$, so 9×9, still with only 9 weights.

Now stack three 3×3 layers with stride 1 and dilations 1, 2 and 4. Each layer widens the receptive field, the part of the input that one output depends on, by $$2d$$. It grows from 3 to $$3 + 4 = 7$$ and then to $$7 + 8 = 15$$, while the map keeps its size. Three normal layers would reach only 7. The DeepLab models are built on this. They also apply several dilated convolutions with different $$d$$ to the same map, to see small and large surroundings at once (atrous spatial pyramid pooling). The price is memory and computation: a map with stride 8 has $$4 \cdot 4 = 16$$ times as many positions as one with stride 32.

## Instance segmentation with Mask R-CNN
Semantic segmentation cannot separate two touching cars, because the pixels of both say "car". Instance segmentation usually starts from an [[Object Detection|object detector]], which already puts each object in its own box, and then decides which pixels inside the box belong to the object. **Mask R-CNN** (2017) does this. It is the detector Faster R-CNN, which proposes regions and then predicts a class and a box for each, with one more output. For each region, a small fully convolutional network also predicts a mask of $$28 \times 28$$ values. The mask is resized to the size of the box and placed at the position of the box in the image.

<figure class="nb-fig">
<img src="/assets/img/notebook/image-segmentation-mask-rcnn.png" alt="Pipeline diagram. A photo of children playing football with a box around one player feeds a large feature-map block; a grid-shaped region inside it is extracted by RoIAlign into a smaller block, which branches to a class and box output and through two conv layers to a mask; on the right the same photo shows each player and the ball covered by a differently coloured mask." width="640" loading="lazy">
<figcaption>Figure 4. Mask R-CNN. The features of each proposed region are read from the feature map with RoIAlign, explained below. One branch predicts the class and corrects the box, as in Faster R-CNN. A second, small convolutional branch predicts the object's mask. The result, on the right, is one mask per detected object, including the ball.
<span class="nb-credit">Source: He, Gkioxari, Dollár and Girshick (2017), <a href="https://arxiv.org/abs/1703.06870">Mask R-CNN</a>, ICCV 2017, Fig. 1.</span></figcaption>
</figure>

Two details are important for good masks.

- **RoIAlign.** Faster R-CNN cuts a region out of the feature map with RoI pooling, which rounds the edges of the region to whole positions of the map. This shifts an edge by up to half a position. With stride 16, that is 8 pixels in the image. The class of the object is still clear after such a shift, but a mask that is 8 pixels off is visibly wrong. RoIAlign does not round. Where it needs a value between positions, it computes one by bilinear interpolation.
- **Class and mask are predicted separately.** The mask branch predicts one mask for each class, with a sigmoid at each pixel ("object or not?"). In training, the loss, a binary cross-entropy, looks only at the mask of the object's true class. So the mask branch only has to say where the object is, and the class branch says what it is.

Some panoptic models combine a semantic branch for stuff with an instance branch for things. Newer ones, such as Mask2Former, work like [[Object Detection|DETR]], which turns each of a fixed number of learned vectors (queries) into one prediction. Here each query gives a class and a mask, and a mask can be a thing or stuff. DETR itself also has a panoptic version.

## Losses and class imbalance
The standard loss is the [[Cross-Entropy and KL Divergence|cross-entropy]] at every pixel, averaged over the $$HW$$ pixels of the image:

$$
\mathcal{L}_{\text{CE}} = -\frac{1}{HW} \sum_{i=1}^{HW} \log \hat p_{i, y_i} ,
$$

where $$y_i$$ is the true class of pixel $$i$$ and $$\hat p_{i, y_i}$$ the probability the network gives to it. Regions that nobody labelled, or where the class is unclear, get a special **ignore** label, often the number 255. They are left out of the sum and of the number of pixels.

Every pixel counts the same, so classes that cover many pixels decide most of the loss. In a street scene, road, buildings and sky cover most pixels, while poles, traffic signs and bicycles cover a few percent. A model that gets the road right and the poles wrong can still have a low loss. There are two common remedies:

- **Class weights.** Multiply the loss of each pixel by a weight $$w_{y_i}$$ that is larger for rare classes, for example 1 divided by the share of pixels that have this class. A class with 50% of the pixels then gets the weight $$1/0.5 = 2$$ and one with 1% gets $$1/0.01 = 100$$. Because such weights can become extreme, people often use a milder version, such as the square root.
- **Dice loss.** It measures directly how well the predicted region and the true one overlap. For one class, let $$p_i$$ be the predicted probability that pixel $$i$$ belongs to it, and let $$g_i$$ be 1 if it really does and 0 if not. Then

$$
\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum_i p_i g_i}{\sum_i p_i + \sum_i g_i} .
$$

The sum $$\sum_i p_i g_i$$ adds up the probabilities inside the true region. The fraction is 1, and the loss 0, when the prediction is perfect. The fraction does not depend on how many pixels the class has, so after averaging over the classes, a class with 100 pixels counts as much as one with 100,000. In practice a small constant is added above and below the fraction line, so that an image without this class does not lead to a division by zero.

**By hand.** Take four pixels, of which the first two belong to the class: $$g = (1, 1, 0, 0)$$. The network predicts $$p = (0.9, 0.8, 0.2, 0.1)$$. Then $$\sum p_i g_i = 0.9 + 0.8 = 1.7$$, $$\sum p_i = 2.0$$ and $$\sum g_i = 2$$. The fraction is $$2 \cdot 1.7 / (2.0 + 2) = 3.4 / 4 = 0.85$$ and the loss $$0.15$$.

When a class covers very few pixels, a single pixel changes the fraction a lot, so the gradient of the Dice loss jumps from one batch to the next. Many people therefore add the cross-entropy and the Dice loss together. The focal loss from [[Object Detection]], which gives less weight to pixels the network already gets right, is a third option.

## Pixel accuracy, IoU and Dice
**Pixel accuracy** is the share of pixels that got the right label. Like accuracy in any problem where some classes are much larger than others, it is decided by the large ones ([[Evaluation Metrics]]). The standard metric is the **IoU** (intersection over union) of each class. As for boxes, it divides the shared area by the area covered together, but here the two areas are the pixels predicted as the class and the pixels that really belong to it:

$$
\mathrm{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}, \qquad \mathrm{mIoU} = \frac{1}{K} \sum_{c=1}^{K} \mathrm{IoU}_c ,
$$

where $$TP_c$$ counts pixels correctly labelled $$c$$, $$FP_c$$ pixels wrongly labelled $$c$$ and $$FN_c$$ pixels of class $$c$$ labelled something else. The **mean IoU** (mIoU) is the average over the $$K$$ classes, so a small class counts as much as the road.

The **Dice coefficient** of a class is $$2\,TP / (2\,TP + FP + FN)$$. It is the F1 score computed on pixels, and it is the fraction in the Dice loss when all $$p_i$$ are 0 or 1. It can be computed from the IoU as $$\mathrm{Dice} = 2\,\mathrm{IoU} / (1 + \mathrm{IoU})$$. When the IoU rises, Dice rises too, so for a single class both put models in the same order. Dice is the larger number, except at 0 and 1, where they are equal.

**By hand.** A piece of an image with $$10 \times 10 = 100$$ pixels shows 96 pixels of background and 4 of a thin pole.

1. Model A labels everything as background. It gets 96 of 100 pixels right, a pixel accuracy of $$96/100 = 96\%$$. It finds no pole pixel, so the pole IoU is $$0$$. For the background, $$TP = 96$$, $$FP = 4$$ and $$FN = 0$$, so the IoU is $$96/100 = 0.96$$. The mIoU is $$(0 + 0.96)/2 = 0.48$$.
2. Model B labels 6 pixels as pole. 3 of them are right, 3 are wrong, and it misses 1 pixel of the pole. For the pole, $$TP = 3$$, $$FP = 3$$ and $$FN = 1$$, so the IoU is $$3/(3 + 3 + 1) = 3/7 = 0.43$$ and Dice is $$6/10 = 0.60$$. For the background, $$TP = 96 - 3 = 93$$, $$FP = 1$$ (the missed pole pixel) and $$FN = 3$$, so the IoU is $$93/97 = 0.96$$. The mIoU is $$(0.43 + 0.96)/2 = 0.69$$, and the pixel accuracy $$(3 + 93)/100 = 96\%$$.

Both models have the same pixel accuracy. The mIoU shows that B found most of the pole and A none of it. The formula that links Dice and IoU gives the same Dice for model B: $$2 \cdot 0.429 / 1.429 = 0.60$$.

**When comparing numbers, check how IoU was averaged.** Benchmarks such as Cityscapes (street scenes) and PASCAL VOC (everyday photos) add up $$TP$$, $$FP$$ and $$FN$$ of each class over the *whole* test set and compute the IoU once. Computing an IoU for each image and averaging these gives a different number. It also has a gap: if a class appears neither in an image nor in its prediction, its IoU there is $$0/0$$.

**Panoptic segmentation has its own metric**, because two things matter: whether each object was found, and how well its outline fits. **Panoptic quality** (PQ) works with segments, where a segment is all pixels of one object or of one kind of stuff. It first pairs predicted and true segments of the same class whose IoU is above 0.5. Here $$TP$$ counts the pairs, $$FP$$ the predicted segments without a partner and $$FN$$ the true segments without one:

$$
\mathrm{PQ} = \frac{\sum_{\text{TP}} \mathrm{IoU}}{\lvert TP \rvert + \tfrac{1}{2} \lvert FP \rvert + \tfrac{1}{2} \lvert FN \rvert} .
$$

The top adds up the IoUs of the pairs. In the bottom, an extra or a missed segment counts one half, as in the F1 score. Suppose a photo has 3 cars. The model finds two of them, with IoU 0.8 and 0.6, misses the third, and predicts one car that is not there. So there are 2 pairs, 1 extra segment and 1 missed one, and $$\mathrm{PQ} = (0.8 + 0.6) / (2 + 0.5 + 0.5) = 1.4/3 = 0.47$$. Less exact outlines make the top of the fraction smaller; missed or invented objects make the bottom larger. PQ is computed for each class and then averaged.

## Segment Anything
Every model so far segments a fixed list of classes it was trained on. **Segment Anything** (SAM, 2023) instead segments whatever the user points at. What the user gives it, such as a click, a box or a rough mask, is called the **prompt**. SAM has three parts:

- a large [[Vision Transformer]] that turns the image into features. This is the slow part, but it runs only once per image.
- a small prompt encoder that turns the prompt into vectors.
- a small mask decoder that combines the two with [[Attention]] and outputs a mask in a fraction of a second. A user can therefore click again and again on the same image and see the mask change.

A single click can mean several things: the wheel, the car, or the car and its trailer. So SAM outputs three masks, and for each one its own estimate of how well the mask fits (a predicted IoU).

SAM was trained on SA-1B, a dataset of 11 million images with 1.1 billion masks. People could not draw so many by hand. At first, annotators corrected masks that an early SAM suggested, and SAM was trained again on the result, several times. In the end the model made masks without help, and the published dataset contains only these. It can segment kinds of objects it was never trained on, in everyday photos, drone images or paintings, without fine-tuning. But it outputs only masks, not the names of the objects. To get names, it was usually combined with another model, such as an [[Object Detection#Open-vocabulary detection|open-vocabulary detector]], which finds boxes for class names given as text; the boxes then serve as prompts for SAM. SAM 2 (2024) also works on video: the user marks an object in one frame, and the model follows it through the others.

SAM 3 (2025) can also be asked by name. Its prompt can be a short noun phrase such as "yellow school bus", or a box around one example. It returns a mask for every matching object in an image or a short video, and in a video it keeps track of which object is which from frame to frame. Inside are a DETR-style detector, which gets the prompt and finds the objects, and a tracker built like SAM 2, which follows them. So a separate detector is no longer needed. The phrases must be simple. For a description that needs reasoning, such as "the person who is not holding an umbrella", a [[Vision-Language Models|vision-language model]] first has to work out what is meant.

## Pitfalls
- **Resizing label maps.** A label map stores the number of a class at each pixel. Resize it with nearest-neighbour interpolation, which only copies existing numbers. Bilinear interpolation averages: halfway between class 3 and class 7 it writes 5, a class that is not there.
- **Changing image and mask together.** If a training image is flipped, cropped, rotated or scaled, its mask must be changed in exactly the same way. Colour changes are applied to the image only.
- **Ignore labels.** Some datasets call them "void". Make sure that both the loss and the metric skip these pixels. If "void" is counted as a class, the mIoU is no longer comparable with published numbers.
- **Thin objects.** In a map with stride 32, a pole 10 pixels wide is narrower than one position. If thin objects matter, use skip connections, a network with stride 8, or larger input images.
- **Large images.** Satellite and aerial images are often too large to fit into GPU memory at once. Cut them into overlapping tiles, predict each tile, and put the results together. Where tiles overlap, keep the predictions from the middle of a tile, because near its edge the model does not see what lies beyond.
- **Unclear edges.** Annotators disagree most at the edges of objects, so a small difference in mIoU between two models may come from the labels. If exact edges matter, also use a metric that looks only at the pixels near them.
- **Different class numbers.** Class 3 in one dataset is not class 3 in another, and a pre-trained model may use yet another list. Before you train or evaluate, write down which number corresponds to which and convert them.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A transposed convolution with kernel 3, stride 2 and padding 1 is applied to a $$32 \times 32$$ map. What is the output size, and how could you get exactly $$64 \times 64$$?</summary>

With $$n = 32$$, $$s = 2$$, $$p = 1$$ and $$k = 3$$, the formula gives $$n_{\text{out}} = (32 - 1) \cdot 2 - 2 + 3 = 63$$, so $$63 \times 63$$. One way to reach 64 is a setting that deep learning libraries call `output_padding`: with the value 1 it makes the output one position longer. Another is to use kernel 4 with stride 2 and padding 1, which gives $$31 \cdot 2 - 2 + 4 = 64$$. This also avoids the uneven overlap, because 4 is a multiple of 2.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A road-scene model has 98% pixel accuracy but an mIoU of 0.45. How can both be true?</summary>

Most pixels belong to a few large classes (road, building, sky), and the model gets those right, so the pixel accuracy is high. mIoU averages the IoU over the classes, so small classes such as poles, signs and bicycles count as much as the road. If the model segments those badly, their low IoUs pull the mean down. The by-hand example in [Pixel accuracy, IoU and Dice](#pixel-accuracy-iou-and-dice) shows the same effect.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A class has IoU 0.5. What is its Dice coefficient? And with IoU 0.8?</summary>

$$\mathrm{Dice} = 2\,\mathrm{IoU}/(1 + \mathrm{IoU})$$: $$1/1.5 = 0.67$$ for IoU 0.5, and $$1.6/1.8 = 0.89$$ for IoU 0.8. Dice is always at least as large as IoU, and they agree only at 0 and 1.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why do U-Net skips concatenate encoder features instead of adding them, as a ResNet's residual connections do?</summary>

The two have different jobs. A residual connection adds a layer's input to its output to make deep networks easier to train; the layer only has to learn a change to its input. A U-Net skip joins two different kinds of information: the encoder map has the edges and exact positions, and the decoder map says what is in each region. Concatenating keeps both sets of channels, and the next convolutions learn how to combine them. Adding would mix them into one set by a fixed rule.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You resize your training masks with bilinear interpolation to save memory. What goes wrong?</summary>

The numbers in a mask are names of classes, not amounts like brightness, so an average of them has no meaning. Bilinear interpolation averages neighbouring values. Along a boundary between class 3 and class 7, some pixels therefore become 5, which is a different class, or a number such as 4.2, which is no class at all. The model learns wrong labels at the edges. Use nearest-neighbour interpolation for masks.

</details>

## Learn more
- [Long, Shelhamer and Darrell, Fully Convolutional Networks for Semantic Segmentation](https://arxiv.org/abs/1411.4038): turning a classifier into a per-pixel predictor, with skips from finer layers.
- [Ronneberger, Fischer and Brox, U-Net](https://arxiv.org/abs/1505.04597): the encoder–decoder with concatenated skips.
- [He et al., Mask R-CNN](https://arxiv.org/abs/1703.06870): instance segmentation on top of Faster R-CNN, with RoIAlign.
- [Odena, Dumoulin and Olah, Deconvolution and Checkerboard Artifacts](https://distill.pub/2016/deconv-checkerboard/): an illustrated explanation of uneven overlap in transposed convolutions.
- [Kirillov et al., Segment Anything](https://arxiv.org/abs/2304.02643): promptable segmentation and the SA-1B dataset.
- [Carion et al., SAM 3: Segment Anything with Concepts](https://arxiv.org/abs/2511.16719): finding, segmenting and tracking every object that matches a phrase or an example.
