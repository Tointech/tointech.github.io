---
title: Convolutional Neural Networks
updated: 2027-01-01
order: 1
tags: [deep-learning, vision]
aliases: [CNN]
---
> **Why it matters.** An image has hundreds of thousands of pixel values, and a fully connected layer on it would need hundreds of millions of weights. A convolutional layer slides one small filter across the image, sharing its weights across positions, which builds in two facts about images: nearby pixels belong together, and a cat is a cat wherever it appears. CNNs powered the deep learning breakthrough in vision in 2012 and remain the backbone of many image, video and [[Diffusion Models|diffusion]] models.

**Builds on:** [[Neural Networks]] · [[Backpropagation]] · [[Dot Product]] · [[Initialization and Normalization]] · [[Residual Connections]]<br>**Leads to:** [[Autoencoders and VAEs]] · [[Diffusion Models]] · [[Vision Transformer]] · [[Object Detection]] · [[Image Segmentation]] · [[Graph Neural Networks]]
{: .nb-path}

## What a dense layer gets wrong about images
A 224×224 RGB image has $$224 \cdot 224 \cdot 3 = 150{,}528$$ input values. A fully connected layer with just 1,000 hidden units on top of it needs $$150{,}528 \times 1{,}000 \approx 150$$ million weights, about six times as many as a whole ResNet-50. Worse, those weights ignore what we know about images:

- **Locality.** Edges, corners and textures are defined by a pixel and its neighbours. A unit detecting an edge at the top left has no use for a pixel at the bottom right, yet a dense layer gives it a weight for every pixel.
- **Translation.** An edge detector useful at one position is equally useful at every other. A dense layer must learn it separately for each position, from examples that happen to have edges there.

A convolutional layer builds both facts in: each output looks only at a small window (locality), and the same weights are used at every position (**weight sharing**). The result has far fewer parameters and learns from far fewer examples.

<figure class="nb-fig">
<img src="/assets/img/notebook/convolutional-networks-conv-vs-dense.png" alt="Two line plots of percent error against training step, 0 to 100,000. Left, a convolutional network with 2,050 parameters: training error falls slowly to near zero, test error levels off at about 14 percent. Right, a fully connected network with 59,065 parameters: training error reaches zero within about 20,000 steps, but test error stays flat at about 40 percent." width="640" loading="lazy">
<figcaption>Figure 1. Training and test error on MNIST-1D (1-D signals, 10 classes) for (a) a convolutional network with 2,050 parameters and (b) a fully connected network with the same numbers of hidden layers and hidden units, and 59,065 parameters. Both fit the training set perfectly, but the convolutional network ends near 14% test error and the dense one near 40%: with locality and weight sharing built in, the same data goes much further.
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 10.8 (corrected printing). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## The convolution operation
Take a single-channel image $$x$$ and a small $$k \times k$$ array of weights $$K$$, the **kernel** or **filter**. The output at position $$(i, j)$$ is

$$
y_{i,j} = \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} K_{u,v} \, x_{i+u,\, j+v} + b .
$$

In words: place the kernel on the $$k \times k$$ window whose top-left corner is $$(i, j)$$, multiply overlapping entries and add them up. That is a [[Dot Product]] between the flattened kernel and the flattened window, so each output pixel measures **how well that window matches the kernel's pattern**. Sliding the window over all positions produces an output image, called a **feature map**.

Strictly, this is *cross-correlation*: the mathematical convolution flips the kernel first ($$x_{i-u,\, j-v}$$). Since the kernel is learned, the flip makes no difference (the network would just learn the flipped kernel), and every deep learning library computes the unflipped version while calling it convolution.

### An edge detector by hand
**In 1-D.** The signal $$x = (0, 0, 0, 1, 1, 1)$$ steps from dark to bright. Slide the kernel $$K = (-1, 0, 1)$$ over it; output $$i$$ is $$x_{i+2} - x_i$$:

- $$i = 0$$: $$-0 + 0 + 0 = 0$$
- $$i = 1$$: $$-0 + 0 + 1 = 1$$
- $$i = 2$$: $$-0 + 0 + 1 = 1$$
- $$i = 3$$: $$-1 + 0 + 1 = 0$$

The output $$(0, 1, 1, 0)$$ is non-zero exactly where the signal changes: the kernel is a discrete derivative.

**In 2-D.** A 5×5 image whose columns are $$(0, 0, 1, 1, 1)$$ in every row has a vertical edge between columns 1 and 2 (counting from 0). Use the 3×3 kernel with every row equal to $$(-1, 0, 1)$$. At each position the output is the sum over three rows of (right column minus left column) of the window. For the window starting at column 0: $$3 \cdot (1 - 0) = 3$$; at column 1: $$3 \cdot (1 - 0) = 3$$; at column 2: $$3 \cdot (1 - 1) = 0$$. The output is a 3×3 map whose every row is $$(3, 3, 0)$$: large where the window straddles the edge, zero on the flat region. A horizontal edge would give 0 everywhere, so this filter is a **vertical-edge detector**. The first layer of a trained CNN learns many such oriented edge and colour detectors on its own.

<figure class="nb-fig">
<div class="nb-widget" data-widget="convolution" data-config='{"kernel":"edge-x","stride":1,"padding":0}'></div>
<figcaption>Try it: a 3×3 kernel slides over an 8×8 image; each output pixel is the dot product of the kernel with one window. The edge-x preset is the Sobel kernel, the hand example’s vertical-edge detector with its middle row weighted by 2. Press Play or hover the output, switch presets, click kernel cells to edit them, and change stride and padding to see the output size formula at work (8×8 with k = 3, no padding, stride 1 gives 6×6).</figcaption>
</figure>

### Channels in, channels out
Real inputs have several **channels** (3 for RGB; 64 or 256 for the feature maps inside a network). A kernel then spans all input channels, shape $$k \times k \times C_{\text{in}}$$, and sums over them as well:

$$
y_{o,i,j} = \sum_{c=1}^{C_{\text{in}}} \sum_{u,v} K_{o,c,u,v} \, x_{c,\, i+u,\, j+v} + b_o .
$$

A layer has $$C_{\text{out}}$$ such kernels, one per output channel, so its weight tensor has shape $$C_{\text{out}} \times C_{\text{in}} \times k \times k$$. Each output channel is one detector applied everywhere; the output is a stack of $$C_{\text{out}}$$ feature maps.

## Weight sharing
**Parameters.** A 3×3 convolution from $$C_{\text{in}}$$ to $$C_{\text{out}}$$ channels has

$$
9 \, C_{\text{in}} C_{\text{out}} + C_{\text{out}}
$$

parameters (weights plus one bias per output channel), **independent of the image size**. For 64 to 128 channels: $$9 \cdot 64 \cdot 128 + 128 = 73{,}856$$. The same layer works on a 32×32 or a 1024×1024 image.

**Translation equivariance.** What happens to the output when the object in the image moves? Take the 1-D edge detector from above. The signal $$(0, 0, 0, 1, 1, 1)$$ gave the output $$(0, 1, 1, 0)$$. Shift the signal one step to the right, $$(0, 0, 0, 0, 1, 1)$$, and the output becomes $$(0, 0, 1, 1)$$: the same response, one step to the right.

This holds for every kernel. Shift the input by $$(a, b)$$ pixels, $$x'_{i,j} = x_{i-a,\, j-b}$$. Then

$$
y'_{i,j} = \sum_{u,v} K_{u,v} \, x'_{i+u,\, j+v} = \sum_{u,v} K_{u,v} \, x_{i-a+u,\, j-b+v} = y_{i-a,\, j-b} .
$$

The output shifts by the same amount: a cat moved 10 pixels right produces the same feature maps, moved 10 pixels right. This is **equivariance** (the output transforms like the input), not invariance (the output unchanged). Invariance, which a classifier wants ("cat" regardless of position), comes later from pooling and from a global average at the end. Equivariance holds only up to the borders and only for shifts that are multiples of the stride; strided networks are therefore less shift-invariant than this ideal suggests.

<figure class="nb-fig">
<img src="/assets/img/notebook/convolutional-networks-alexnet-filters.jpg" alt="Grid of 96 small square image patches in six rows. The top three rows are mostly grey with black-and-white oriented stripes and edges at many angles and spacings; the bottom three rows hold coloured blobs, colour-contrast patterns and a few checkerboards." width="600" loading="lazy">
<figcaption>Figure 2. The 96 first-layer kernels of AlexNet after training on ImageNet, each 11×11×3 and shown as a small colour image. Each kernel is slid over the whole image, so it is one detector used at every position: most became detectors of oriented edges and stripes at different angles and frequencies, the rest detectors of colour blobs and colour contrasts. (The top and bottom halves were trained on two different GPUs, which ended up specializing differently.)
<span class="nb-credit">Source: Krizhevsky, Sutskever and Hinton (2012), <a href="https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html">ImageNet Classification with Deep Convolutional Neural Networks</a>, Fig. 3, via <a href="https://cs231n.github.io/convolutional-networks/">CS231n</a>.</span></figcaption>
</figure>

**Compute is not shared.** Weight sharing saves parameters, not arithmetic: the kernel is still applied at every position. A layer costs about

$$
2 \, k^2 \, C_{\text{in}} \, C_{\text{out}} \, H_{\text{out}} W_{\text{out}}
$$

FLOPs (one multiply and one add per weight per output position). A 3×3 convolution with 64 input and 64 output channels on a 56×56 map has only 36,864 weights but costs $$2 \cdot 9 \cdot 64 \cdot 64 \cdot 56 \cdot 56 \approx 231$$ million FLOPs. CNNs are compute-heavy and parameter-light, the opposite of large language models; this also makes them good at reaching peak throughput on GPUs ([[Arithmetic Intensity and the Roofline Model]]).

## Stride, padding and output size
Two settings control the output's size.

- **Padding** $$p$$ adds $$p$$ rows and columns of zeros around the border, so windows can be centred on edge pixels.
- **Stride** $$s$$ moves the window $$s$$ pixels at a time instead of 1, downsampling the output.

To count output positions along one axis of length $$n$$: the padded length is $$n + 2p$$. A window of size $$k$$ fits with its start at positions $$0, s, 2s, \dots$$ as long as the start is at most $$n + 2p - k$$. The number of such starts is

$$
n_{\text{out}} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1 .
$$

Examples:

- $$n = 8$$, $$k = 3$$, $$p = 0$$, $$s = 1$$: $$(8 - 3)/1 + 1 = 6$$ (the widget's default).
- **"Same" padding**, $$p = (k - 1)/2$$ with $$s = 1$$: $$n_{\text{out}} = n$$. For 3×3 kernels, $$p = 1$$.
- The ResNet stem, $$n = 224$$, $$k = 7$$, $$p = 3$$, $$s = 2$$: $$\lfloor 223 / 2 \rfloor + 1 = 112$$.

## Pooling and the receptive field
**Pooling** summarizes each small window by a fixed function, most often the maximum. A 2×2 max pool with stride 2 halves height and width and keeps the strongest response in each window. It has no parameters, and it makes the output insensitive to small shifts within a window: an edge detected one pixel to the left still wins the same max. Many modern CNNs replace pooling by strided convolutions, which downsample with learned weights, and end with **global average pooling** (one average per channel over the whole map) before the classifier.

The **receptive field** of a unit is the region of the input that can influence it. One 3×3 layer sees 3×3 pixels. A unit of a second 3×3 layer on top sees 3×3 units of the first. The middle one covers 3 pixels across, and its neighbours reach one pixel further on each side, so the receptive field is 5×5. Every further 3×3 layer adds another 2 pixels to the width.

**Downsampling makes it grow faster.** After a pooling layer with stride 2, neighbouring units are 2 input pixels apart. The next 3×3 layer still reaches one unit to each side, but that is now a distance of 2 pixels, so it adds 4 pixels instead of 2. After a second pooling layer the units are 4 pixels apart, and a 3×3 layer adds 8. Here is the count for a stack of seven layers:

| Layer | Spacing of its inputs, in pixels | Width it adds | Receptive field |
|---|---|---|---|
| 3×3 conv | 1 | 2 | 3 |
| 3×3 conv | 1 | 2 | 5 |
| 2×2 pool | 1 | 1 | 6 |
| 3×3 conv | 2 | 4 | 10 |
| 3×3 conv | 2 | 4 | 14 |
| 2×2 pool | 2 | 2 | 16 |
| 3×3 conv | 4 | 8 | 24 |

In general, a layer with kernel size $$k_\ell$$ adds $$k_\ell - 1$$ steps, and each step is as wide as the spacing of its inputs. That spacing is the product of the strides of all earlier layers. Write $$j_\ell$$ for the product of the strides of layers $$1, \dots, \ell$$, and the receptive field is

$$
r_\ell = r_{\ell-1} + (k_\ell - 1) \, j_{\ell-1}, \qquad r_0 = 1, \quad j_0 = 1 .
$$

Deep layers thus see large regions and can respond to whole objects, while early layers see edges. This edges → textures → parts → objects hierarchy is visible when one visualizes what units in trained CNNs respond to.

<figure class="nb-fig">
<img src="/assets/img/notebook/convolutional-networks-receptive-field.png" alt="Four diagrams of a 1-D network drawn as columns of circles: an input column of 11 units and hidden layers with several channels each. Gray wedges trace which inputs influence the highlighted units. (a) First hidden layer: 3 inputs. (b) Second hidden layer: 5 inputs. (c) Third hidden layer, with stride 2: 7 inputs. (d) Fourth hidden layer: the entire input." width="520" loading="lazy">
<figcaption>Figure 3. The receptive field growing in a 1-D network with kernel size 3 (each column of circles is one channel; grey shows what influences the highlighted units). (a) Units of the first hidden layer see 3 inputs, and (b) those of the second see 5. (c) A third layer with stride 2 widens it to 7. (d) The fourth layer's inputs are now spaced 2 apart, so its two steps add 2 each, 4 in total, and one unit covers the entire 11-element input, as the formula above predicts.
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 10.6. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**What the formula leaves out.** It gives the region that *can* influence a unit, not how much each pixel does. A pixel near the centre reaches the unit along many more paths through the layers than one at the border: three stacked 3-wide layers connect a unit to its 7 inputs along 1, 3, 6, 7, 6, 3 and 1 paths. The influence falls off roughly like a Gaussian, so the **effective receptive field** is only a fraction of the theoretical one (Luo et al., 2016), and a unit that must see a whole object needs a theoretical receptive field well above the object's size. Besides downsampling, the field can be widened by a **dilated** convolution, which spaces the kernel's weights $$d$$ pixels apart ([[Image Segmentation]]).

**Why stacks of 3×3.** Two 3×3 layers have a 5×5 receptive field, like one 5×5 layer, but with $$2 \cdot 9 = 18$$ instead of 25 weights per channel pair, and an extra nonlinearity in between. Three 3×3 layers match a 7×7 layer with 27 instead of 49. This observation (from VGG) is why the CNNs that followed, such as ResNet and U-Net, do almost all their spatial filtering with 3×3 kernels. Larger kernels came back with depthwise convolutions (below), where a $$k \times k$$ kernel costs only $$k^2$$ weights per channel: ConvNeXt uses 7×7.

## Backpropagation through a convolution
A convolution only multiplies and adds, so the rules of [[Backpropagation]] apply directly. Here is the smallest useful case: a 1-D input $$(x_0, x_1, x_2)$$ and a kernel $$(K_0, K_1)$$ give two outputs,

$$
y_0 = K_0 x_0 + K_1 x_1 , \qquad y_1 = K_0 x_1 + K_1 x_2 .
$$

Let $$x = (1, 2, 3)$$ and let the gradients arriving at the two outputs be 1 and 0.5.

- The weight $$K_0$$ is used in both outputs, so its two contributions add: $$1 \cdot x_0 + 0.5 \cdot x_1 = 1 + 1 = 2$$. In the same way $$K_1$$ gets $$1 \cdot x_1 + 0.5 \cdot x_2 = 2 + 1.5 = 3.5$$.
- The input $$x_1$$ is also used in both outputs, once with $$K_1$$ and once with $$K_0$$. Its gradient is $$1 \cdot K_1 + 0.5 \cdot K_0$$. The kernel weights appear here in reverse order.

The same two patterns hold in 2-D, where the convolution is still one linear map: a large sparse matrix with the kernel weights repeated along its diagonals.

- **Gradient with respect to the kernel.** Weight $$K_{u,v}$$ is used at every output position, so its gradient is a sum over positions: $$\partial L / \partial K_{u,v} = \sum_{i,j} (\partial L / \partial y_{i,j}) \, x_{i+u,\, j+v}$$. That is itself a correlation, of the input with the output gradient. Weight sharing means every position contributes to training the same detector.
- **Gradient with respect to the input.** Each input pixel feeds every output whose window covers it, so its gradient is a correlation of the output gradient with the *flipped* kernel: a "transposed convolution". The same operation, used in the forward direction with stride, is the **transposed convolution** layer that decoders use to upsample ([[Autoencoders and VAEs]], U-Nets).

## A short history in five architectures
The ideas above were mostly in place by the late 1990s; what changed later was data, GPUs and a few training tricks. The milestones:

| model | year | what it added |
|---|---|---|
| LeNet-5 | 1998 | conv, pool, conv, pool, dense layers; read handwritten digits on cheques; about 60k parameters |
| AlexNet | 2012 | the same idea at scale on two GPUs, with [[ReLU]], dropout and data augmentation; about 60M parameters |
| VGG | 2014 | only 3×3 convolutions, 16 to 19 layers; VGG-16 has about 138M parameters, mostly in its dense layers |
| ResNet | 2015 | [[Residual Connections]] and BatchNorm; 18 to 152 layers (ResNet-50: about 25.6M parameters) |
| U-Net | 2015 | an encoder–decoder with skip connections between equal resolutions, for per-pixel segmentation |

AlexNet's ImageNet result (15.3% top-5 error against 26.2% for the runner-up) is usually taken as the start of the deep learning era in vision. ResNet-50's parameter count, much smaller than VGG-16's, shows the trend: deeper, narrower networks with global average pooling instead of huge dense layers. The U-Net's encoder (Figure 4) downsamples to capture context, its decoder upsamples back to full resolution, and the skips carry fine detail across; the same shape became the standard denoiser of [[Diffusion Models]].

<figure class="nb-fig">
<img src="/assets/img/notebook/convolutional-networks-unet.png" alt="U-shaped network diagram. Blue bars are feature maps labelled with channel counts (1, 64, 128, 256, 512, 1024) and spatial sizes (572 by 572 down to 28 by 28). The left side goes down with red max-pool arrows, the right side goes up with green up-convolution arrows, and long grey copy-and-crop arrows join each left level to the right level at the same height. Legend: conv 3x3 ReLU, copy and crop, max pool 2x2, up-conv 2x2, conv 1x1." width="640" loading="lazy">
<figcaption>Figure 4. The U-Net. Each blue box is a feature map, with its channel count on top and its spatial size at the lower left. The contracting path (left) halves the resolution with 2×2 max pooling and doubles the channels; the expanding path (right) upsamples with 2×2 up-convolutions and concatenates the encoder map of the same resolution (grey arrows). That map is cropped because the original uses unpadded convolutions, which shrink each map by 2 pixels per 3×3 layer. A final 1×1 convolution gives a class score for every pixel.
<span class="nb-credit">Source: Ronneberger, Fischer and Brox (2015), <a href="https://arxiv.org/abs/1505.04597">U-Net: Convolutional Networks for Biomedical Image Segmentation</a>, Fig. 1.</span></figcaption>
</figure>

Two later building blocks are worth knowing. A **1×1 convolution** mixes channels at each pixel without looking at neighbours: it is a dense layer applied at every position, used to change the channel count cheaply (the ResNet bottleneck). A **depthwise separable** convolution splits a $$k \times k$$ convolution into a per-channel spatial filter followed by a 1×1 channel mixer, cutting cost by roughly a factor $$k^2$$ for many channels; mobile architectures are built from it.

## CNNs and the Vision Transformer
Locality and weight sharing are strong **inductive biases**: assumptions built into the architecture. They help most when data is limited, because the model does not have to learn from examples that the same edge detector applies everywhere. The [[Vision Transformer]] drops most of these assumptions: it cuts the image into patches (its patch embedding is itself a convolution with kernel size and stride equal to the patch size) and lets [[Attention]] relate any patch to any other from the first layer. Trained on enough data, ViTs match or beat CNNs, and they scale in the same way as language models. Modernized CNNs (for example ConvNeXt, which borrows larger kernels, LayerNorm and other Transformer design choices) remain competitive, and convolutions survive inside many hybrid models: U-Net denoisers, the encoders and decoders of [[Autoencoders and VAEs|image VAEs]], and the early layers of some vision backbones.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A 32×32 input goes through a 5×5 convolution with padding 2 and stride 2. What is the output's height and width?</summary>

$$n_{\text{out}} = \lfloor (32 + 4 - 5)/2 \rfloor + 1 = \lfloor 15.5 \rfloor + 1 = 16$$, so the output is 16×16.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Weight sharing makes convolutions cheap." Check this for a 3×3 convolution from 32 to 32 channels on a 28×28 map with same padding.</summary>

It has only $$9 \cdot 32 \cdot 32 = 9{,}216$$ weights, but each is used at all $$28 \cdot 28 = 784$$ positions, so the layer costs $$2 \cdot 9{,}216 \cdot 784 \approx 14.5$$ million FLOPs. Weight sharing saves parameters, not compute.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A CNN was trained on 224×224 images. Can you run it unchanged on 448×448 images?</summary>

The convolutional layers, yes: their parameters do not depend on the image size, and they simply produce larger feature maps. Whether the whole network works depends on the head. With global average pooling before the classifier it runs as is; a dense layer on the flattened feature map expects a fixed size and breaks.

</details>

## Learn more
- [CS231n course notes](https://cs231n.github.io/): "Convolutional Neural Networks: Architectures, Convolution / Pooling Layers".
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 9 (Convolutional Networks).
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): ch. 10 (Convolutional networks) and ch. 11 (Residual networks).
- Luo et al., [Understanding the Effective Receptive Field in Deep Convolutional Neural Networks](https://arxiv.org/abs/1701.04128): why a unit sees much less than the formula says.
