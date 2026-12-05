---
title: Convolutional Neural Networks
status: seed
updated: 2026-12-05
order: 1
tags: [deep-learning, vision]
aliases: [CNN]
---
> **Why it matters.** An image has millions of pixels, and a fully connected layer on it would need billions of weights. A convolutional layer slides one small filter across the image, sharing weights across positions, which builds in the fact that a cat is a cat wherever it appears. CNNs powered the deep learning breakthrough in vision and remain the backbone of many image and diffusion models.

**Builds on:** [[Neural Networks]] · [[Backpropagation]] · [[Dot Product]] · [[Initialization and Normalization]] · [[Residual Connections]]<br>**Leads to:** [[Autoencoders and VAEs]] · [[Diffusion Models]] · [[Vision Transformer]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The convolution (really cross-correlation) of an image with a $$k \times k$$ filter: each output pixel is a [[Dot Product]] between the filter and one image patch.
- Weight sharing and locality: parameter count of a 3×3 conv with $$C_{\text{in}}$$ inputs and $$C_{\text{out}}$$ outputs is $$9 C_{\text{in}} C_{\text{out}} + C_{\text{out}}$$, independent of image size.
- Stride, padding, output size $$\lfloor (n + 2p - k)/s \rfloor + 1$$; pooling; the growing receptive field.
- Architectures in one line each: LeNet, AlexNet, VGG, ResNet ([[Residual Connections]]), U-Net; and why the [[Vision Transformer]] could later replace convolutions.
- Worked example idea: a vertical-edge filter $$(-1, 0, 1)$$ applied to a 1-D or 5×5 image by hand.

<figure class="nb-fig">
<div class="nb-widget" data-widget="convolution" data-config='{"kernel":"edge-x","stride":1,"padding":0}'></div>
<figcaption>Try it: a 3×3 kernel slides over an 8×8 image; each output pixel is the dot product of the kernel with one window. Press Play or hover the output, switch presets, click kernel cells to edit them, and change stride and padding to see the output size formula at work.</figcaption>
</figure>

## Learn more
- [CS231n course notes](https://cs231n.github.io/): "Convolutional Neural Networks: Architectures, Convolution / Pooling Layers".
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 9 (Convolutional Networks).
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): ch. 10 (Convolutional networks) and ch. 11 (Residual networks).
