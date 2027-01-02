---
title: Convolutional Neural Networks
updated: 2027-01-02
order: 1
tags: [deep-learning, vision]
aliases: [CNN]
---
> **Why it matters.** An image has hundreds of thousands of pixel values, and a fully connected layer on it would need hundreds of millions of weights. A convolutional layer slides one small filter, a grid of for example 3×3 weights, across the image and uses the same weights at every position. This builds in two facts about images: nearby pixels belong together, and a cat is a cat wherever it appears. Convolutional neural networks (CNNs) powered the deep learning breakthrough in vision in 2012 and remain the backbone of many image, video and [[Diffusion Models|diffusion]] models.

**Builds on:** [[Neural Networks]] · [[Backpropagation]] · [[Dot Product]] · [[Initialization and Normalization]] · [[Residual Connections]]<br>**Leads to:** [[Autoencoders and VAEs]] · [[Diffusion Models]] · [[Vision Transformer]] · [[Object Detection]] · [[Image Segmentation]] · [[Graph Neural Networks]]
{: .nb-path}

## What a dense layer gets wrong about images
An RGB image stores three numbers per pixel: how much red, green and blue it contains. A 224×224 RGB image therefore has $$224 \cdot 224 \cdot 3 = 150{,}528$$ input values. In a **fully connected** layer, also called a **dense** layer, every unit has one weight for every input. With just 1,000 hidden units it needs $$150{,}528 \times 1{,}000 \approx 150$$ million weights. That is about six times as many as all the parameters of ResNet-50, a widely used 50-layer CNN with about 25.6 million. Worse, those weights ignore what we know about images:

- **Locality.** An edge is a place where the brightness changes sharply, such as the outline of a cup. Edges, corners and textures are defined by a pixel and its neighbours. A unit detecting an edge at the top left has no use for a pixel at the bottom right, yet a dense layer gives it a weight for every pixel.
- **Translation.** An edge detector useful at one position is equally useful at every other. A dense layer must learn it separately for each position, from examples that happen to have edges there.

A convolutional layer builds both facts in: each output looks only at a small window (locality), and the same weights are used at every position (**weight sharing**). A 3×3 filter on an RGB image has only $$3 \cdot 3 \cdot 3 = 27$$ weights. Because there is so much less to learn, the layer also needs fewer training examples. Figure 1 compares the two kinds of network on the same data.

<figure class="nb-fig">
<img src="/assets/img/notebook/convolutional-networks-conv-vs-dense.png" alt="Two line plots of percent error against training step, 0 to 100,000. Left, a convolutional network with 2,050 parameters: training error falls slowly to near zero, test error levels off at about 14 percent. Right, a fully connected network with 59,065 parameters: training error reaches zero within about 20,000 steps, but test error stays flat at about 40 percent." width="640" loading="lazy">
<figcaption>Figure 1. Training and test error on MNIST-1D (1-D signals, 10 classes) for (a) a convolutional network with 2,050 parameters and (b) a fully connected network with the same numbers of hidden layers and hidden units, and 59,065 parameters. Both fit the training set perfectly, but the convolutional network ends near 14% test error and the dense one near 40%: on examples not used in training, the dense network makes almost three times as many errors, although it learned from the same data. Locality and weight sharing make the difference.
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 10.8 (corrected printing). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## The convolution operation
Take a grey image $$x$$, which has one number per pixel: $$x_{i,j}$$ is the brightness in row $$i$$ and column $$j$$, both counted from 0. Take also a small array $$K$$ of weights with $$k$$ rows and $$k$$ columns, called the **kernel** or **filter**, and one bias $$b$$, a learned number that is added to every output. The output at position $$(i, j)$$ is

$$
y_{i,j} = \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} K_{u,v} \, x_{i+u,\, j+v} + b .
$$

In words: place the kernel on the $$k \times k$$ window whose top-left corner is $$(i, j)$$. The indices $$u$$ and $$v$$ run over the rows and columns of the kernel. Multiply overlapping entries, add them up and add the bias. If you write the kernel and the window each as one long list of $$k^2$$ numbers, this sum is their [[Dot Product]]. It is large when the window has large values where the kernel has large weights. So each output pixel measures **how well that window matches the kernel's pattern**. Sliding the window over all positions produces an output image, called a **feature map**.

Strictly, this is *cross-correlation*: the mathematical convolution first flips the kernel, that is, reverses the order of its rows and of its columns (in the formula, $$x_{i-u,\, j-v}$$ takes the place of $$x_{i+u,\, j+v}$$). Since the kernel is learned, the flip makes no difference (the network would just learn the flipped kernel), and every deep learning library computes the unflipped version while calling it convolution.

### An edge detector by hand
**In 1-D.** The signal $$x = (0, 0, 0, 1, 1, 1)$$ steps from dark to bright. Slide the kernel $$K = (-1, 0, 1)$$ over it, with bias 0. Output $$i$$ is $$-1 \cdot x_i + 0 \cdot x_{i+1} + 1 \cdot x_{i+2}$$, which is $$x_{i+2} - x_i$$. The kernel fits at four positions:

- $$i = 0$$, window $$(0, 0, 0)$$: $$-0 + 0 + 0 = 0$$
- $$i = 1$$, window $$(0, 0, 1)$$: $$-0 + 0 + 1 = 1$$
- $$i = 2$$, window $$(0, 1, 1)$$: $$-0 + 0 + 1 = 1$$
- $$i = 3$$, window $$(1, 1, 1)$$: $$-1 + 0 + 1 = 0$$

The output $$(0, 1, 1, 0)$$ is non-zero exactly where the window contains the change from 0 to 1. The kernel measures how much the signal changes over two steps, much like a derivative does for a smooth curve.

**In 2-D.** A 5×5 image whose columns are $$(0, 0, 1, 1, 1)$$ in every row has a vertical edge between columns 1 and 2 (counting from 0). Use the 3×3 kernel with every row equal to $$(-1, 0, 1)$$. At each position the output is the sum over three rows of (right column minus left column) of the window. A window that starts at column 0 has column 2 (value 1) on its right and column 0 (value 0) on its left, so it gives $$3 \cdot (1 - 0) = 3$$. Starting at column 1, it compares column 3 with column 1: $$3 \cdot (1 - 0) = 3$$. Starting at column 2, it compares column 4 with column 2: $$3 \cdot (1 - 1) = 0$$. The output is a 3×3 map whose every row is $$(3, 3, 0)$$: large where the window straddles the edge, zero on the flat region. At a horizontal edge the brightness changes from one row to the next, but within each row the left and right columns are equal, so the output is 0 everywhere. This filter is therefore a **vertical-edge detector**. In a CNN nobody chooses such kernels by hand. Training finds them, and Figure 2 below shows the edge and colour detectors that one network learned.

<figure class="nb-fig">
<div class="nb-widget" data-widget="convolution" data-config='{"kernel":"edge-x","stride":1,"padding":0}'></div>
<figcaption>Try it: a 3×3 kernel slides over an 8×8 image; each output pixel is the dot product of the kernel with one window. The edge-x preset is the Sobel kernel, the hand example’s vertical-edge detector with its middle row weighted by 2. Press Play or hover the output, switch presets, click kernel cells to edit them, and change the stride (how many pixels the window moves at a time) and the padding (a border of zeros) to see how the output size changes. An 8×8 image with a 3×3 kernel, no padding and stride 1 gives 6×6; the formula comes in a later section.</figcaption>
</figure>

### Channels in, channels out
Real inputs have several numbers at each position. Each of them belongs to one **channel**. An RGB image has 3 channels, and inside a network there are often 64 or 256, one for each feature map. Write $$C_{\text{in}}$$ for the number of input channels. A kernel then has separate $$k \times k$$ weights for every input channel, so its shape is $$k \times k \times C_{\text{in}}$$, and it sums over the channels as well:

$$
y_{o,i,j} = \sum_{c=1}^{C_{\text{in}}} \sum_{u,v} K_{o,c,u,v} \, x_{c,\, i+u,\, j+v} + b_o .
$$

Here $$c$$ numbers the input channels and $$o$$ the output channels, and $$b_o$$ is the bias of output channel $$o$$. A layer has $$C_{\text{out}}$$ such kernels, one per output channel, so its weights form an array (a tensor) of shape $$C_{\text{out}} \times C_{\text{in}} \times k \times k$$. Each output channel is one detector applied everywhere; the output is a stack of $$C_{\text{out}}$$ feature maps.

## Weight sharing
**Parameters.** A 3×3 convolution from $$C_{\text{in}}$$ to $$C_{\text{out}}$$ channels has

$$
9 \, C_{\text{in}} C_{\text{out}} + C_{\text{out}}
$$

parameters: $$3 \cdot 3 = 9$$ weights for every pair of an input and an output channel, plus one bias per output channel. The count is **independent of the image size**. From 64 to 128 channels it is $$9 \cdot 64 \cdot 128 + 128 = 73{,}856$$. The same layer works on a 32×32 or a 1024×1024 image.

**Translation equivariance.** What happens to the output when the object in the image moves? Take the 1-D edge detector from above, whose output is $$x_{i+2} - x_i$$. The signal $$(0, 0, 0, 1, 1, 1)$$ gave the output $$(0, 1, 1, 0)$$. Shift the signal one step to the right, $$(0, 0, 0, 0, 1, 1)$$, and the output becomes $$(0 - 0,\ 0 - 0,\ 1 - 0,\ 1 - 0) = (0, 0, 1, 1)$$. The two ones are still there, one step further to the right.

This holds for every kernel. Shift the image down by $$a$$ pixels and right by $$b$$ pixels, and call the shifted image $$x'$$. Its pixel at $$(i, j)$$ is the one that used to be at $$(i - a, j - b)$$, so $$x'_{i,j} = x_{i-a,\, j-b}$$. Put this into the convolution formula, without the bias because it is the same everywhere (the $$b$$ here is the shift, not the bias), and call the new output $$y'$$:

$$
y'_{i,j} = \sum_{u,v} K_{u,v} \, x'_{i+u,\, j+v} = \sum_{u,v} K_{u,v} \, x_{i-a+u,\, j-b+v} = y_{i-a,\, j-b} .
$$

The output shifts by the same amount: a cat moved 10 pixels right produces the same feature maps, moved 10 pixels right. This is **equivariance** (the output transforms like the input), not invariance (the output unchanged). Invariance, which a classifier wants ("cat" regardless of position), comes later, from steps that summarize a whole region by one number (pooling and the global average, explained below). Equivariance has two limits. At the border, some pixels leave the image and new ones enter, so the output there changes. And if the window moves $$s$$ pixels at a time (a stride of $$s$$, next section), only shifts by a multiple of $$s$$ pixels are passed on exactly. With $$s = 2$$, a shift by one pixel puts different pixels under the windows, and the output can change in other ways than by moving.

<figure class="nb-fig">
<img src="/assets/img/notebook/convolutional-networks-alexnet-filters.jpg" alt="Grid of 96 small square image patches in six rows. The top three rows are mostly grey with black-and-white oriented stripes and edges at many angles and spacings; the bottom three rows hold coloured blobs, colour-contrast patterns and a few checkerboards." width="600" loading="lazy">
<figcaption>Figure 2. The 96 first-layer kernels of AlexNet, the CNN behind the 2012 breakthrough, after training on ImageNet, a large collection of photos labelled with 1,000 classes. Each kernel has 11×11×3 weights. The 3 is for red, green and blue, so it can be shown as a small colour image. Each kernel is slid over the whole image, so it is one detector used at every position: most became detectors of edges and stripes at different angles, with the stripes closer together or further apart, the rest detectors of colour blobs and colour contrasts. (The top and bottom halves were trained on two different GPUs, which ended up specializing differently.)
<span class="nb-credit">Source: Krizhevsky, Sutskever and Hinton (2012), <a href="https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html">ImageNet Classification with Deep Convolutional Neural Networks</a>, Fig. 3, via <a href="https://cs231n.github.io/convolutional-networks/">CS231n</a>.</span></figcaption>
</figure>

**Compute is not shared.** Weight sharing saves parameters, not arithmetic: the kernel is still applied at every position. A layer costs about

$$
2 \, k^2 \, C_{\text{in}} \, C_{\text{out}} \, H_{\text{out}} W_{\text{out}}
$$

FLOPs (floating-point operations, single additions or multiplications), where $$H_{\text{out}}$$ and $$W_{\text{out}}$$ are the height and width of the output. The 2 counts one multiply and one add per weight and output position. A 3×3 convolution with 64 input and 64 output channels on a 56×56 map has only $$9 \cdot 64 \cdot 64 = 36{,}864$$ weights. Each is used at all $$56 \cdot 56 = 3{,}136$$ positions, so the layer costs $$2 \cdot 9 \cdot 64 \cdot 64 \cdot 56 \cdot 56 \approx 231$$ million FLOPs. In a fully connected layer, by contrast, each weight is used only once per input. Doing much arithmetic with few weights also suits a GPU. It can calculate faster than it can fetch numbers from memory, and here each fetched weight is used thousands of times, so the GPU can run close to its top speed ([[Arithmetic Intensity and the Roofline Model]]).

## Stride, padding and output size
Two settings control the output's size.

- **Padding** $$p$$ adds $$p$$ rows and columns of zeros around the border, so windows can be centred on edge pixels.
- **Stride** $$s$$ moves the window $$s$$ pixels at a time instead of 1. This makes the output smaller, which is called **downsampling**: with $$s = 2$$, height and width are about halved.

To count output positions along one axis of length $$n$$: the padded length is $$n + 2p$$. A window of size $$k$$ fits with its start at positions $$0, s, 2s, \dots$$ as long as the start is at most $$n + 2p - k$$. The number of such starts is

$$
n_{\text{out}} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1 .
$$

The brackets $$\lfloor \cdot \rfloor$$ mean "round down to a whole number". The fraction counts how many moves of length $$s$$ fit, and the $$+1$$ is the starting position itself.

Examples:

- $$n = 8$$, $$k = 3$$, $$p = 0$$, $$s = 1$$: $$(8 - 3)/1 + 1 = 6$$ (the widget's default).
- **"Same" padding**, $$p = (k - 1)/2$$ with $$s = 1$$, keeps the size: $$n_{\text{out}} = (n + k - 1 - k) + 1 = n$$. For 3×3 kernels, $$p = 1$$.
- The first layer of a ResNet, $$n = 224$$, $$k = 7$$, $$p = 3$$, $$s = 2$$: $$\lfloor (224 + 6 - 7)/2 \rfloor + 1 = \lfloor 111.5 \rfloor + 1 = 112$$.

## Pooling and the receptive field
**Pooling** summarizes each small window by a fixed function, most often the maximum. A 2×2 max pool with stride 2 halves height and width and keeps the strongest response in each window. It has no parameters, and small shifts inside a window do not change its output: if an edge is detected one pixel further left but still in the same window, the maximum is the same. Many modern CNNs downsample with strided convolutions instead of pooling, so the weights of this step are learned. They end with **global average pooling**, which replaces each channel's whole map by its average, one number per channel. The classifier, a last dense layer that gives one score per class, then works on these averages.

The **receptive field** of a unit, meaning one number in a feature map, is the region of the input that can influence it. One 3×3 layer sees 3×3 pixels. A unit of a second 3×3 layer on top sees 3×3 units of the first. The middle one covers 3 pixels across, and its neighbours reach one pixel further on each side, so the receptive field is 5×5. Every further 3×3 layer adds another 2 pixels to the width.

**Downsampling makes it grow faster.** After a pooling layer with stride 2, neighbouring units are 2 input pixels apart. The next 3×3 layer still reaches one unit to each side, but that is now a distance of 2 pixels, so it adds 4 pixels instead of 2. After a second pooling layer the units are 4 pixels apart, and a 3×3 layer adds 8. Here is the count for a stack of seven layers, starting from a single pixel. A kernel that is $$k$$ wide reaches over $$k - 1$$ gaps, so each layer adds $$k - 1$$ times the spacing in the second column:

| Layer | Spacing of its inputs, in pixels | Width it adds | Receptive field |
|---|---|---|---|
| 3×3 conv | 1 | 2 | 3 |
| 3×3 conv | 1 | 2 | 5 |
| 2×2 pool | 1 | 1 | 6 |
| 3×3 conv | 2 | 4 | 10 |
| 3×3 conv | 2 | 4 | 14 |
| 2×2 pool | 2 | 2 | 16 |
| 3×3 conv | 4 | 8 | 24 |

The spacing is the product of the strides of all earlier layers, for example $$2 \cdot 2 = 4$$ after the two pools. To write this as a formula, number the layers $$\ell = 1, 2, \dots$$ and let layer $$\ell$$ have kernel size $$k_\ell$$. Write $$r_\ell$$ for its receptive field and $$j_\ell$$ for the product of the strides of layers $$1, \dots, \ell$$. Then

$$
r_\ell = r_{\ell-1} + (k_\ell - 1) \, j_{\ell-1}, \qquad r_0 = 1, \quad j_0 = 1 .
$$

For the last row of the table this gives $$16 + (3 - 1) \cdot 4 = 24$$.

Deep layers thus see large regions and can respond to whole objects, while early layers see edges. This edges → textures → parts → objects hierarchy is visible when one visualizes what units in trained CNNs respond to.

<figure class="nb-fig">
<img src="/assets/img/notebook/convolutional-networks-receptive-field.png" alt="Four diagrams of a 1-D network drawn as columns of circles: an input column of 11 units and hidden layers with several channels each. Gray wedges trace which inputs influence the highlighted units. (a) First hidden layer: 3 inputs. (b) Second hidden layer: 5 inputs. (c) Third hidden layer, with stride 2: 7 inputs. (d) Fourth hidden layer: the entire input." width="520" loading="lazy">
<figcaption>Figure 3. The receptive field growing in a 1-D network with kernel size 3 (each column of circles is one channel; grey shows what influences the highlighted units). (a) Units of the first hidden layer see 3 inputs, and (b) those of the second see 5. (c) A third layer with stride 2 widens it to 7. (d) The fourth layer's inputs are now spaced 2 apart, so its two steps add 2 each, 4 in total, and one unit covers the entire 11-element input, as the formula above predicts.
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 10.6. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**What the formula leaves out.** It gives the region that *can* influence a unit, not how much each pixel does. A pixel near the centre reaches the unit along many more paths through the layers than one at the border. Count the paths in 1-D for layers with 3-wide kernels. One layer connects a unit to its 3 inputs along 1, 1 and 1 paths. With two layers, the 5 inputs are reached along 1, 2, 3, 2 and 1 paths, because each count is the sum of up to three neighbouring counts of the step before. With three layers, the 7 inputs are reached along 1, 3, 6, 7, 6, 3 and 1 paths. The influence falls off from the centre roughly like a bell curve (a Gaussian), so the **effective receptive field** is only a fraction of the theoretical one (Luo et al., 2016), and a unit that must see a whole object needs a theoretical receptive field well above the object's size. Besides downsampling, the field can be widened by a **dilated** convolution, which spaces the kernel's weights $$d$$ pixels apart ([[Image Segmentation]]). With $$d = 2$$, a kernel with 3 weights per row covers 5 pixels.

**Why stacks of 3×3.** Two 3×3 layers have a 5×5 receptive field, like one 5×5 layer, but with $$2 \cdot 9 = 18$$ instead of $$5 \cdot 5 = 25$$ weights for each pair of an input and an output channel. They also have one more activation function, between the two layers. Three 3×3 layers see as far as one 7×7 layer, with $$3 \cdot 9 = 27$$ instead of 49 weights. This observation comes from VGG, a CNN of 2014. It is why the CNNs that followed, such as ResNet and U-Net (both in the table below), combine neighbouring pixels almost only with 3×3 kernels. Larger kernels came back with depthwise convolutions, explained below. There each channel has just one $$k \times k$$ kernel of its own, so a large $$k$$ is affordable. ConvNeXt, a CNN of 2022, uses 7×7.

## Backpropagation through a convolution
A convolution only multiplies and adds, so the rules of [[Backpropagation]] apply directly. Here is the smallest useful case: a 1-D input $$(x_0, x_1, x_2)$$ and a kernel $$(K_0, K_1)$$ give two outputs,

$$
y_0 = K_0 x_0 + K_1 x_1 , \qquad y_1 = K_0 x_1 + K_1 x_2 .
$$

Let $$x = (1, 2, 3)$$ and let $$L$$ be the loss. Suppose the layers above have already sent back the gradients $$\partial L / \partial y_0 = 1$$ and $$\partial L / \partial y_1 = 0.5$$.

- The weight $$K_0$$ is used in both outputs, so its two contributions add: $$1 \cdot x_0 + 0.5 \cdot x_1 = 1 + 1 = 2$$. In the same way $$K_1$$ gets $$1 \cdot x_1 + 0.5 \cdot x_2 = 2 + 1.5 = 3.5$$.
- The input $$x_1$$ is also used in both outputs, once with $$K_1$$ and once with $$K_0$$. Its gradient is $$1 \cdot K_1 + 0.5 \cdot K_0$$. The kernel weights appear here in reverse order.

The same two patterns hold in 2-D, where the convolution is also multiplication by a matrix. For the small example, without a bias, the matrix is

$$
\begin{pmatrix} y_0 \\ y_1 \end{pmatrix} = \begin{pmatrix} K_0 & K_1 & 0 \\ 0 & K_0 & K_1 \end{pmatrix} \begin{pmatrix} x_0 \\ x_1 \\ x_2 \end{pmatrix} .
$$

The same weights repeat along the diagonals, and the other entries are 0. For an image the matrix is much larger, and almost all of its entries are 0.

- **Gradient with respect to the kernel.** Weight $$K_{u,v}$$ is used at every output position, so its gradient is a sum over positions: $$\partial L / \partial K_{u,v} = \sum_{i,j} (\partial L / \partial y_{i,j}) \, x_{i+u,\, j+v}$$. That is itself a correlation, of the input with the output gradient. Weight sharing means every position contributes to training the same detector.
- **Gradient with respect to the input.** Each input pixel feeds every output whose window covers it, so its gradient is a correlation of the output gradient with the *flipped* kernel: multiplication by the transpose of the matrix above. The same operation can be used as a layer in the forward direction, and is then called a **transposed convolution**. Each input value puts a copy of the kernel, multiplied by that value, into the output. The copies lie $$s$$ pixels apart and are added where they overlap. With $$s = 2$$ the output is about twice as high and wide as the input, which is called **upsampling**. Networks that have to produce an image use it to get back from a small map to full size ([[Autoencoders and VAEs]], U-Nets).

## A short history in five architectures
The ideas above were mostly in place by the late 1990s; what changed later was the amount of data, the speed of GPUs and a few training tricks. Three of these tricks appear in the table. Dropout switches off random units during training ([[Regularization]]). Data augmentation trains on altered copies of the images, for example mirrored ones. BatchNorm rescales the values inside the network to a standard range ([[Initialization and Normalization]]). The milestones, with "conv" for a convolutional layer and "pool" for pooling:

| model | year | what it added |
|---|---|---|
| LeNet-5 | 1998 | conv, pool, conv, pool, dense layers; read handwritten digits on cheques; about 60k parameters |
| AlexNet | 2012 | the same idea at scale on two GPUs, with [[ReLU]], dropout and data augmentation; about 60M parameters |
| VGG | 2014 | only 3×3 convolutions, 16 to 19 layers; VGG-16 has about 138M parameters, mostly in its dense layers |
| ResNet | 2015 | [[Residual Connections]] and BatchNorm; 18 to 152 layers (ResNet-50: about 25.6M parameters) |
| U-Net | 2015 | a part that shrinks the maps and a part that enlarges them again, with connections between maps of equal size; gives a class to every pixel (segmentation) |

AlexNet won the 2012 ImageNet competition with a top-5 error of 15.3%, against 26.2% for the second-best entry. Top-5 error counts an image as wrong when the true class is not among the model's five best guesses. This result is usually taken as the start of the deep learning era in vision. ResNet-50 has more than three times as many layers as VGG-16 but less than a fifth of its parameters, mainly because it uses global average pooling instead of huge dense layers.

The U-Net (Figure 4) has two halves. The first, the **encoder**, downsamples, so that each unit sees a larger part of the image. The second, the **decoder**, upsamples back to a full-size map. Downsampling loses fine detail, so skip connections copy the encoder's maps over to the decoder. The same shape became the standard network in [[Diffusion Models]], which generate images by removing noise step by step.

<figure class="nb-fig">
<img src="/assets/img/notebook/convolutional-networks-unet.png" alt="U-shaped network diagram. Blue bars are feature maps labelled with channel counts (1, 64, 128, 256, 512, 1024) and spatial sizes (572 by 572 down to 28 by 28). The left side goes down with red max-pool arrows, the right side goes up with green up-convolution arrows, and long grey copy-and-crop arrows join each left level to the right level at the same height. Legend: conv 3x3 ReLU, copy and crop, max pool 2x2, up-conv 2x2, conv 1x1." width="640" loading="lazy">
<figcaption>Figure 4. The U-Net. Each blue box is a feature map, with its channel count on top and its spatial size at the lower left. The contracting path (left) halves the resolution with 2×2 max pooling and doubles the channels; the expanding path (right) upsamples with 2×2 up-convolutions and stacks the encoder map of the same level onto its own as extra channels (grey arrows). That map is cropped first, because the original uses convolutions without padding, and each 3×3 layer then makes the map 2 pixels smaller in height and in width. A final 1×1 convolution gives a class score for every pixel.
<span class="nb-credit">Source: Ronneberger, Fischer and Brox (2015), <a href="https://arxiv.org/abs/1505.04597">U-Net: Convolutional Networks for Biomedical Image Segmentation</a>, Fig. 1.</span></figcaption>
</figure>

Two later building blocks are worth knowing. A **1×1 convolution** mixes channels at each pixel without looking at neighbours: it is a dense layer applied at every position, used to change the number of channels with one weight per channel pair. ResNet-50 uses it to go from 256 channels down to 64 before each 3×3 convolution and back up afterwards ([[Residual Connections]]).

A **depthwise separable** convolution replaces one $$k \times k$$ convolution by two cheaper steps. First, each channel is filtered by one $$k \times k$$ kernel of its own, without looking at the other channels. This step alone is called a **depthwise** convolution. Then a 1×1 convolution mixes the channels. Compare the weights for 3×3 kernels and 256 channels in and out. The ordinary convolution has $$9 \cdot 256 \cdot 256 = 589{,}824$$. The two steps have $$9 \cdot 256 + 256 \cdot 256 = 67{,}840$$, which is 8.7 times fewer. With more channels the ratio comes closer to $$k^2 = 9$$. Networks for phones are built from this block.

## CNNs and the Vision Transformer
Locality and weight sharing are strong **inductive biases**: assumptions built into the architecture. They help most when there are few training examples, because the model does not have to learn from examples that the same edge detector applies everywhere. The [[Vision Transformer]] drops most of these assumptions: it cuts the image into square patches and turns each patch into a vector. (This step is itself a convolution whose kernel size and stride both equal the patch size.) Then [[Attention]], a later note in this chapter, lets every patch take information from every other patch, already in the first layer.

Which one is better depends on the amount of data. In the original Vision Transformer (ViT) experiments, the large ViTs were worse than CNNs when they were first trained on ImageNet's 1.3 million images, about equal with 14 million, and the largest one was better with 300 million.

CNNs have also taken over ideas from Transformers. ConvNeXt uses larger kernels and LayerNorm, for example, and reaches similar accuracy. Convolutions are also used inside many models that contain attention: the U-Nets of diffusion models, the networks that compress and restore images in [[Autoencoders and VAEs|image VAEs]], and the first layers of some other vision models.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A 32×32 input goes through a 5×5 convolution with padding 2 and stride 2. What is the output's height and width?</summary>

With $$n = 32$$, $$k = 5$$, $$p = 2$$ and $$s = 2$$, $$n_{\text{out}} = \lfloor (32 + 2 \cdot 2 - 5)/2 \rfloor + 1 = \lfloor 15.5 \rfloor + 1 = 16$$, so the output is 16×16.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Weight sharing makes convolutions cheap." Check this for a 3×3 convolution from 32 to 32 channels on a 28×28 map with same padding.</summary>

It has only $$9 \cdot 32 \cdot 32 = 9{,}216$$ weights, but each is used at all $$28 \cdot 28 = 784$$ positions, so the layer costs $$2 \cdot 9{,}216 \cdot 784 \approx 14.5$$ million FLOPs. Weight sharing saves parameters, not compute.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A CNN was trained on 224×224 images. Can you run it unchanged on 448×448 images?</summary>

The convolutional layers, yes: their parameters do not depend on the image size, and they simply produce larger feature maps. Whether the whole network works depends on the layers after them. With global average pooling the classifier always gets one number per channel, whatever the map size, so the network runs as it is. A dense layer on the flattened feature map expects a fixed size and breaks.

</details>

## Learn more
- [CS231n course notes](https://cs231n.github.io/): "Convolutional Neural Networks: Architectures, Convolution / Pooling Layers".
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 9 (Convolutional Networks).
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): ch. 10 (Convolutional networks) and ch. 11 (Residual networks).
- Luo et al., [Understanding the Effective Receptive Field in Deep Convolutional Neural Networks](https://arxiv.org/abs/1701.04128): why a unit sees much less than the formula says.
