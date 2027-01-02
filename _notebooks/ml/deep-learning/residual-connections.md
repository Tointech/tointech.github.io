---
title: Residual Connections
updated: 2027-01-02
order: 5
tags: [deep-learning]
aliases: [ResNet, Skip Connections]
---
> **Why it matters.** Before 2015, a network with much more than 20 layers often made *more* mistakes than a shallower one, even on its own training data, because training did not find good weights for so many layers. A residual connection changes what a group of layers does: it computes a correction and adds it to its input, instead of replacing the input. With this change, networks with more than 100 layers could be trained. Most image networks since then and every [[Transformer]], the network behind today's language models, are built this way.

**Builds on:** [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]] · [[Initialization and Normalization]]<br>**Leads to:** [[CNN]] · [[Transformer]]
{: .nb-path}

## Deeper networks that train worse
By 2015, three tools against vanishing and exploding gradients were known: the [[ReLU]] activation, He initialization and batch normalization ([[Initialization and Normalization]]). With them, a convolutional network (a network for images) with 20 layers could be trained without problems. Then He, Zhang, Ren and Sun tried deeper ones on CIFAR-10, a dataset of small colour photos in 10 classes. A network with 56 layers ended with a **higher training error** than one with 20 layers: it classified more of its own training images wrongly (Figure 1).

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-degradation.png" alt="Two plots of percent error against training step from 0 to 60000 for plain convolutional networks of 20 and 56 layers. Left, test error; right, training error. In both, the 56-layer curve stays above the 20-layer curve throughout training, and both drop sharply at the same step when the learning rate is reduced." width="640" loading="lazy">
<figcaption>Figure 1. Plain convolutional networks (without residual connections) of 20 and 56 layers on CIFAR-10. (a) Test error, on new images. (b) Training error. The deeper network has the higher error on both.
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.2 (adapted there from He et al., 2016). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

Two explanations come to mind, and neither fits. It is not [[Overfitting]], because then the training error would be low and only the test error high. It is not vanishing gradients either: the networks used batch normalization, and the authors checked that the gradients had a normal size. They called the effect the **degradation problem**. The cause must be the training itself: it does not find good weights, although good weights exist.

**Good weights exist for the deeper network.** Take the trained network with 20 layers and add 36 layers, each of which passes its input on unchanged. Such a layer computes the **identity**, the function $$H(x) = x$$. The result is a network with 56 layers that gives the same outputs as the one with 20, so it has the same training error. The trained 56-layer network was worse than that. So gradient descent, starting from random weights, did not find even this simple solution. It seems to be hard for layers with ReLU to learn the identity. Every weight would need a specific value, and the ReLU between the layers would still replace every negative number by 0.

## The residual block
The solution is to give every group of layers (a **block**) the identity for free. Let $$H(x)$$ be the output that the block should produce for its input $$x$$. In a plain block, the layers must learn $$H(x)$$. In a residual block, they learn only the difference $$F(x) = H(x) - x$$, called the **residual**, and the input is added back at the end:

$$
y = x + F(x) .
$$

For example, if the input is $$x = (2, 5)$$ and the right output is $$(2.1, 4.8)$$, the layers only have to produce $$F(x) = (0.1, -0.2)$$.

$$F$$ stands for a few layers. In the original ResNet (the name of the residual network in that paper) these are a layer with weights, BatchNorm, ReLU, a second layer with weights and BatchNorm. The addition is done entry by entry, so $$F(x)$$ must have the same shape as $$x$$. The connection that carries $$x$$ around the layers is called the **skip connection** or shortcut. It has no weights and costs only one addition per entry.

<figure class="nb-fig">
<svg viewBox="0 0 560 320" width="560" role="img" aria-label="A plain two-layer block next to a residual block whose skip connection carries x around the two layers to an addition node">
<defs><marker id="res-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 Z"/></marker><marker id="res-arrow2" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f3" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<text class="tb tc" x="130" y="22">plain block</text>
<text class="t tc" x="130" y="300">x</text>
<line class="c1" x1="130" y1="286" x2="130" y2="262" marker-end="url(#res-arrow)"/>
<rect class="fm" x="65" y="232" width="130" height="30" rx="5"/><rect class="ax" x="65" y="232" width="130" height="30" rx="5"/>
<text class="t tc" x="130" y="252">weight layer</text>
<line class="c1" x1="130" y1="232" x2="130" y2="202" marker-end="url(#res-arrow)"/>
<rect class="fm" x="65" y="172" width="130" height="30" rx="5"/><rect class="ax" x="65" y="172" width="130" height="30" rx="5"/>
<text class="t tc" x="130" y="192">ReLU</text>
<line class="c1" x1="130" y1="172" x2="130" y2="142" marker-end="url(#res-arrow)"/>
<rect class="fm" x="65" y="112" width="130" height="30" rx="5"/><rect class="ax" x="65" y="112" width="130" height="30" rx="5"/>
<text class="t tc" x="130" y="132">weight layer</text>
<line class="c1" x1="130" y1="112" x2="130" y2="56" marker-end="url(#res-arrow)"/>
<rect class="fm" x="90" y="30" width="80" height="26" rx="5"/><rect class="ax" x="90" y="30" width="80" height="26" rx="5"/><text class="t tc" x="130" y="48">ReLU</text>
<text class="ts" x="178" y="47">y = H(x)</text>
<text class="tb tc" x="380" y="22">residual block</text>
<text class="t tc" x="380" y="300">x</text>
<line class="c1" x1="380" y1="286" x2="380" y2="262" marker-end="url(#res-arrow)"/>
<rect class="fm" x="315" y="232" width="130" height="30" rx="5"/><rect class="ax" x="315" y="232" width="130" height="30" rx="5"/>
<text class="t tc" x="380" y="252">weight layer</text>
<line class="c1" x1="380" y1="232" x2="380" y2="202" marker-end="url(#res-arrow)"/>
<rect class="fm" x="315" y="172" width="130" height="30" rx="5"/><rect class="ax" x="315" y="172" width="130" height="30" rx="5"/>
<text class="t tc" x="380" y="192">ReLU</text>
<line class="c1" x1="380" y1="172" x2="380" y2="142" marker-end="url(#res-arrow)"/>
<rect class="fm" x="315" y="112" width="130" height="30" rx="5"/><rect class="ax" x="315" y="112" width="130" height="30" rx="5"/>
<text class="t tc" x="380" y="132">weight layer</text>
<line class="c1" x1="380" y1="112" x2="380" y2="90" marker-end="url(#res-arrow)"/>
<circle class="fb" cx="380" cy="79" r="11"/><circle class="ax" cx="380" cy="79" r="11"/><text class="tb tc" x="380" y="84">+</text>
<path class="c3 thick" d="M380,270 H485 V79 H393" fill="none" marker-end="url(#res-arrow2)"/>
<text class="ts" x="490" y="175">identity</text><text class="ts" x="490" y="189">(skip)</text>
<text class="ts" x="282" y="175">F(x)</text>
<line class="c1" x1="380" y1="68" x2="380" y2="56" marker-end="url(#res-arrow)"/>
<rect class="fm" x="340" y="30" width="80" height="26" rx="5"/><rect class="ax" x="340" y="30" width="80" height="26" rx="5"/><text class="t tc" x="380" y="48">ReLU</text>
<text class="ts" x="428" y="47">y = ReLU(x + F(x))</text>
</svg>
<figcaption>Figure 2. Left, a plain block: its layers must learn the whole output H(x). Right, a residual block: its layers learn only the correction F(x). The green skip connection carries x unchanged around the layers, and x is added back at ⊕. (The BatchNorm layers are not drawn.)</figcaption>
</figure>

To pass its input on unchanged, a residual block needs $$F(x) = 0$$. That is easy: a block whose weights are close to 0 already does it. So extra layers no longer do harm. If they are not useful, their $$F(x)$$ can stay near 0, and the network behaves like a shallower one. If they are useful, each block adds its correction. In trained ResNets, the corrections $$F(x)$$ are indeed small on average compared with the values in plain networks.

With residual blocks, the 56-layer network reached a *lower* training error than the 20-layer one. In the same paper, the authors trained networks with up to 152 layers on ImageNet, a dataset of over a million photos in 1,000 classes. A group of these networks, with their predictions averaged (an ensemble), won the ImageNet classification challenge of 2015. A later paper trained a ResNet with 1,001 layers on CIFAR-10.

## Why gradients survive
The backward pass shows a second advantage. We need the Jacobian of the block, the matrix that says how much each output entry changes with each input entry. Since $$y = x + F(x)$$, it has two parts:

$$
\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x} .
$$

The identity matrix $$I$$ comes from the skip connection, because there every output entry changes exactly as much as its input entry. Let $$L$$ be the loss and $$\partial L / \partial y$$ the gradient that arrives at the output of the block, called the upstream gradient. By the [[Chain Rule]], the gradient for the input of the block is the upstream gradient multiplied by the transposed Jacobian:

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} + \Big( \frac{\partial F}{\partial x} \Big)^{\!\top} \frac{\partial L}{\partial y} .
$$

The first term is the upstream gradient itself, **unchanged**. If the layers in $$F$$ make their part of the gradient very small, only the second term becomes small. The first term still arrives.

The difference can also be seen in the loss. Figure 3 shows the training loss of a 56-layer network with and without skip connections. The network has far too many weights to plot them all, so the authors started at the trained weights, chose two random directions, and computed the loss after moving the weights by different amounts in these two directions. The height of the surface is the loss. With skip connections, the surface looks like a smooth bowl, and a step downhill leads towards the minimum. Without them it has many peaks and valleys, and downhill directions change after a short distance.

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-loss-surfaces.png" alt="Two 3-D loss surfaces coloured from blue (low) to red (high). Left, residual connections: a smooth, gently sloping surface with a single round funnel at the centre. Right, no residual connections: a chaotic surface of jagged peaks and ridges around a narrow central minimum." width="640" loading="lazy">
<figcaption>Figure 3. The loss of a 56-layer network when its trained weights are moved along two random directions: (a) with residual connections, (b) the same network without them.
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.13 (adapted there from Li et al., 2018). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

### Twenty layers by hand
Take a chain of 20 layers with one unit each, where every layer has the derivative $$0.5$$. This happens, for example, with a sigmoid at its steepest point (slope 0.25) and a weight of 2. [[Backpropagation]] multiplies the derivatives of all layers, so the gradient that reaches the input is

$$
0.5^{20} \approx 9.5 \times 10^{-7}
$$

of the gradient at the output, less than a millionth.

Now make each layer a residual block $$y = x + F(x)$$. The part $$F$$ is called the **branch** of the block. Let its derivative be $$F' = -0.1$$. The derivative of the whole block is $$1 + F' = 0.9$$, and the product over 20 blocks is

$$
0.9^{20} \approx 0.12 .
$$

So 12% of the gradient arrives, instead of a millionth. The layers themselves pass on even less than before (0.1 instead of 0.5 in size), but the skip connection adds a 1 in every block. With $$F' = 0$$, all of the gradient would arrive.

In general, a plain network with $$L$$ layers multiplies $$L$$ numbers that can have any size. A residual network multiplies $$L$$ numbers of the form $$1 + \delta$$, where $$\delta$$ is the derivative of the branch. Their product stays at a normal size as long as $$\delta$$ is not much larger than $$1/L$$. With $$L = 100$$ layers and $$\delta = 0.01$$, for example, it is $$1.01^{100} \approx 2.7$$.

### Many paths of different lengths
At every block there are two ways forward: over the skip connection or through the branch. We can list all possible routes through the network by multiplying out the Jacobians of the blocks. For two blocks,

$$
(I + J_2)(I + J_1) = I + J_1 + J_2 + J_2 J_1 ,
$$

where $$J_k$$ is the Jacobian of the branch of block $$k$$. The four terms are the four routes: skip both blocks ($$I$$), use only branch 1, use only branch 2, or use both. Three blocks give eight routes. Here $$x_0$$ is the input of the network and $$x_3$$ the output of the third block:

$$
\frac{\partial x_3}{\partial x_0} = (I + J_3)(I + J_2)(I + J_1)
$$

$$
= I + J_1 + J_2 + J_3 + J_2 J_1 + J_3 J_1 + J_3 J_2 + J_3 J_2 J_1 .
$$

Each block doubles the number of routes, so $$L$$ blocks give $$2^{L}$$ paths. Most of them use about half of the branches, just as most sequences of $$L$$ coin flips have about $$L/2$$ heads.

**Short paths carry most of the gradient.** The gradient is the sum over all paths, and each path is multiplied by one Jacobian for every branch it uses. Take 20 blocks with one unit each, whose branches all have slope 0.1. All paths together give $$1.1^{20} \approx 6.7$$. Where does it come from?

- The path that skips every block contributes 1.
- There are 20 paths through one branch. Each contributes 0.1, so together they contribute 2.
- There are 184,756 paths through ten branches. Each contributes only $$0.1^{10}$$, so together they contribute about 0.00002.

The paths with at most three branches contribute about 6.0 of the 6.7.

Veit et al. (2016) therefore describe a ResNet as a collection of many shallower networks that share their weights. An experiment supports this view. If you remove one block from the middle of a trained ResNet, its accuracy drops only slightly, because all the paths that skip this block still work. If you remove one layer from a plain network, its predictions become useless, because every path goes through this layer.

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-unravelled-paths.png" alt="Two diagrams. (a) A chain of four residual blocks f1 to f4, each with a skip arrow around it and a plus node after it, from input x to output y; one route is drawn dashed. (b) The same network expanded into a sum: the input x, the output of f1 alone (white), a small network f1 then f2 (orange), a network built from f1, f2 and f3 (grey), and a larger network ending in f4 (teal), all feeding one plus node that gives y. The dashed route from (a) appears again in (b)." width="560" loading="lazy">
<figcaption>Figure 4. (a) Four residual blocks in sequence. (b) The same network written as one sum: the output is the input plus the outputs of four smaller networks of growing depth (white, orange, grey, teal). Each of them takes the sum of the earlier ones as its input. Choosing the skip connection or the branch at each block gives 2⁴ = 16 paths from x to y; the dashed one, which uses f₁, f₂ and f₄ but skips f₃, is marked in both panels.
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.4. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## ResNet in practice
### Basic and bottleneck blocks
ResNets work on images. Inside the network, every position of the image holds a list of numbers, called **channels**. The weight layers are convolutions ([[CNN]]): a 3×3 convolution computes each output number from all channels at a position and its 8 neighbours, and a 1×1 convolution only from the channels at the position itself. To turn 256 channels into 256 new ones, a 3×3 convolution needs $$9 \cdot 256$$ weights for each output channel, so $$9 \cdot 256 \cdot 256$$ in total.

The **basic block** has two 3×3 convolutions with BatchNorm, a ReLU between them, and a last ReLU after the addition (the right side of Figure 2). The deeper ResNets, with 50, 101 and 152 layers, use a cheaper **bottleneck block**. A 1×1 convolution first reduces the number of channels, for example from 256 to 64. The 3×3 convolution then works with only 64 channels, and a second 1×1 convolution goes back to 256. Without the biases, the numbers of weights are:

$$
\text{basic, two 3×3 at 256 channels:} \quad 2 \cdot 9 \cdot 256^2 = 1{,}179{,}648 \text{ weights},
$$

$$
\text{bottleneck, 256→64→64→256:} \quad 256 \cdot 64 + 9 \cdot 64^2 + 64 \cdot 256 = 69{,}632 \text{ weights}.
$$

The bottleneck block needs about 17 times fewer weights ($$1{,}179{,}648 / 69{,}632 \approx 16.9$$), and the computation shrinks by the same factor. This makes networks with 50 and more layers affordable.

Figure 5 shows both blocks as drawn in the ResNet paper.

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-resnet-blocks.png" alt="Two residual block diagrams. Left: a 64-dimensional input passes through a 3x3, 64 convolution, a ReLU and a second 3x3, 64 convolution; a curved shortcut carries the input around both, the two are added, and a ReLU follows. Right: a 256-dimensional input passes through 1x1, 64, ReLU, 3x3, 64, ReLU, and 1x1, 256; a curved shortcut carries the input around them to the addition, followed by a ReLU." width="640" loading="lazy">
<figcaption>Figure 5. The two residual blocks of the original ResNet. Left: the basic block, two 3×3 convolutions on 64 channels, used in ResNet-18 and ResNet-34. Right: the bottleneck block of ResNet-50, 101 and 152, where the number of channels goes 256 → 64 → 64 → 256. The number in the name is the number of layers. In both, the input is added before the last ReLU. The BatchNorm after each convolution is not drawn.
<span class="nb-credit">Source: He, Zhang, Ren and Sun (2015), <a href="https://arxiv.org/abs/1512.03385">Deep Residual Learning for Image Recognition</a>, Fig. 5.</span></figcaption>
</figure>

### When shapes change
The addition $$x + F(x)$$ needs two things of the same shape. At a few places, a ResNet halves the height and the width of the image and doubles the number of channels. There $$F(x)$$ has another shape than $$x$$, so $$x$$ must be converted as well. ResNet uses a **projection shortcut** for this, $$y = W_s x + F(x)$$, where $$W_s$$ is a 1×1 convolution with learned weights. It has stride 2, which means that it uses only every second row and column. At all other blocks the skip connection stays the plain identity, because only then does the gradient pass through it unchanged.

### Where to put the ReLU and the normalization
In the original block the last ReLU comes *after* the addition. So in every block, the value that came over the skip connection also goes through a ReLU, which replaces its negative entries by 0 and blocks their gradient. The **pre-activation** ResNet (He et al., 2016) moves BatchNorm (BN) and ReLU to the start of the branch,

$$
y = x + F\big(\mathrm{ReLU}(\mathrm{BN}(x))\big) ,
$$

where $$F$$ now stands for the remaining layers. Nothing is left on the skip path except additions. The output $$x_L$$ of the last block is then exactly the output $$x_\ell$$ of any earlier block $$\ell$$ plus the outputs of all branches after it. So the gradient at $$x_L$$ reaches every block $$\ell$$ unchanged, plus the parts that come through the branches. Very deep networks become easier to train: on CIFAR-10, the test error of a 1,001-layer ResNet fell from 7.61% to 4.92%.

Transformers have the same two versions, with LayerNorm in the place of BatchNorm and ReLU. In **post-norm**, the original design, LayerNorm comes after the addition. In **pre-norm**, used in GPT-2 and most models since, it comes at the start of each branch. Pre-norm is easier to train for the same reason: nothing on the skip path changes the gradient. The [[Transformer]] note compares the two.

### The stream grows with depth
The vector that runs along the skip connections from block to block is called the **residual stream**. The free path has a disadvantage: every block adds something to the stream, and nothing makes it smaller again, so its entries grow with depth. We measure their size by their variance. How fast it grows depends on whether the branches contain a normalization layer.

**With normalization, the growth is slow.** A normalization layer at the start of the branch brings its input to a fixed scale, so the output of the branch has the same variance however large the stream is. Say this variance is 1. At the start of training, the branch outputs are roughly independent of the stream, so the variances add. A stream that starts with variance 1 has variance $$1 + 10 = 11$$ after 10 blocks. In general, with $$x_0$$ for the input, $$x_L$$ for the stream after $$L$$ blocks and $$F_k$$ for the output of branch $$k$$,

$$
\mathrm{Var}(x_L) \approx \mathrm{Var}(x_0) + \sum_{k=1}^{L} \mathrm{Var}\big(F_k\big) ,
$$

so every block adds the same amount.

**Without normalization, the growth is exponential.** Take a branch with He initialization that starts with a ReLU, like the pre-activation block above. He initialization is chosen so that a ReLU followed by a weight layer keeps the variance constant. So the output of the branch has about the same variance as the stream it reads. The first block reads variance 1 and adds 1, which makes 2. The second reads 2 and adds 2, which makes 4. Every block *doubles* the variance, and after 24 blocks it is $$2^{24} \approx 1.7 \times 10^7$$ times larger. (If the branch starts with a weight layer, no ReLU has removed half of the squares before it. Its output then has twice the variance it reads, and the growth is faster still.)

So deep residual networks usually have a normalization layer in each branch. Two methods are common against the slow growth that remains:

- **Start each branch at zero.** The last BatchNorm in a branch multiplies its output by a learned number $$\gamma$$. If $$\gamma$$ starts at 0, every branch adds 0 at first, and every block starts as the identity.
- **Make the branches smaller.** With $$N$$ branches in the network (two in each Transformer block), GPT-2 multiplies the starting weights of the last layer in each branch by $$1/\sqrt{N}$$. This divides the variance of each output by $$N$$. All $$N$$ branches together then add about as much as one branch did before, whatever the depth ([[Initialization and Normalization]]).

## The residual stream in Transformers
A Transformer reads a text as a sequence of tokens, pieces of about one word. Each token starts as a vector $$x_0$$, its **embedding**. The network then changes this vector with two kinds of branches: **attention**, which brings in information from the other tokens, and an MLP, which processes each token on its own. Each branch $$f_\ell$$ adds its output to the vector:

$$
x_\ell = x_{\ell-1} + f_\ell(x_{\ell-1}) , \qquad x_L = x_0 + \sum_{\ell=1}^{L} f_\ell(x_{\ell-1}) .
$$

Here $$L$$ is the number of branches. (To keep the formula short, the normalization inside $$f_\ell$$ is not written.) The second formula says that the final vector of a token is its embedding plus the sum of everything that all branches have added.

You can think of the **residual stream** as a notepad that is passed along. [[Attention]] reads it and writes down information from other tokens. An MLP reads it and writes down new features. No branch erases the notepad, so a late layer can still read what an early layer wrote. Much of the research on what happens inside language models (called interpretability) describes them in this way. It also helps to explain why you can often remove one layer from a trained model and lose only a little accuracy: the stream still carries what all the other layers wrote.

## Other kinds of skip connection
Some networks use skip connections in another way:

- **Put side by side instead of added (concatenation).** In DenseNet, each layer receives the outputs of the earlier layers next to each other, as extra channels. The U-Net is used to label every pixel of an image (segmentation) and to remove noise in many [[Diffusion Models]], which generate images. Its first half makes the image smaller step by step, and its second half makes it larger again. Skip connections bring the outputs of the first half to the layers of the same size in the second half. So fine details, which are lost in the small middle part, still reach the output.
- **Controlled by a gate.** Highway networks, from the same year as ResNet, compute $$y = T(x) \odot F(x) + (1 - T(x)) \odot x$$. Each entry of the learned gate $$T(x)$$ lies between 0 and 1, and $$\odot$$ multiplies entry by entry. Where the gate is 1, the output is $$F(x)$$, and where it is 0, the output is $$x$$. The [[RNN|LSTM]], a network that reads sequences step by step, uses a similar idea from one time step to the next. ResNet showed that the skip connection works without a gate, which is simpler.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A network with one unit per layer has 10 residual blocks, and every branch has the derivative $$F' = -0.2$$. What fraction of the gradient at the output reaches the input, and what would a plain chain of 10 layers with derivative $$0.2$$ each give?</summary>

The derivative of each residual block is $$1 + F' = 0.8$$, and $$0.8^{10} \approx 0.107$$, so about 11% arrives. In the plain chain the factors are 0.2, which gives $$0.2^{10} \approx 1.0 \times 10^{-7}$$, one ten-millionth.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Someone replaces every identity skip in a ResNet with a learned $$1 \times 1$$ convolution "for extra flexibility". What do they lose?</summary>

They lose the path on which the gradient passes unchanged. With an identity skip connection, the Jacobian of the block is $$I + \partial F / \partial x$$, and the $$I$$ passes the upstream gradient on as it is. With a learned convolution $$W_s$$ on the skip connection, the $$I$$ becomes $$W_s$$. The gradient is then multiplied by a weight matrix at every block, as in a plain network, and can vanish or explode again. Such convolutions should be used only where the shape changes.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A residual stream starts with variance 1, and each of 24 blocks adds an independent output of variance 1. What is the variance at the end, and how does GPT-2-style initialization change it?</summary>

The variances add: $$1 + 24 = 25$$. GPT-2 multiplies the output weights of each branch by $$1/\sqrt{N}$$, here with $$N = 24$$ branches. The variance of each branch becomes $$1/24$$, so together they add $$24 \cdot \tfrac{1}{24} = 1$$ and the stream ends at $$1 + 1 = 2$$. With any other number of blocks the result would also be 2.

</details>

## Learn more
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): ch. 11 (Residual networks), including why they help gradients and how they interact with normalization.
- [Dive into Deep Learning](https://d2l.ai/): the Modern Convolutional Neural Networks chapter, section on residual networks (ResNet), with code.
- [CS231n course notes](https://cs231n.github.io/): the CNN architectures section (ResNet).
