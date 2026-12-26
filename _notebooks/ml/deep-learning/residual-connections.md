---
title: Residual Connections
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 5
tags: [deep-learning]
aliases: [ResNet, Skip Connections]
---
> **Why it matters.** Before 2015, adding layers past about 20 made networks *worse*, even on their training data, because the optimizer could not find good weights for a deep stack. A residual connection lets each block add a correction to its input instead of replacing it, and suddenly networks with 100+ layers trained easily. Every modern CNN and every [[Transformer]] is built this way.

**Builds on:** [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]] · [[Initialization and Normalization]]<br>**Leads to:** [[CNN]] · [[Transformer]]
{: .nb-path}

## Deeper networks that train worse
By 2015 the recipe for deep networks seemed complete: [[ReLU]] activations, He initialization and batch normalization ([[Initialization and Normalization]]). With them, a 20-layer convolutional network trained fine. Yet He, Zhang, Ren and Sun observed something strange when they went deeper. On CIFAR-10, a plain 56-layer network ended with **higher training error** than a 20-layer one (Figure 1).

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-degradation.png" alt="Two plots of percent error against training step from 0 to 60000 for plain convolutional networks of 20 and 56 layers. Left, test error; right, training error. In both, the 56-layer curve stays above the 20-layer curve throughout training, and both drop sharply at the same step when the learning rate is reduced." width="640" loading="lazy">
<figcaption>Figure 1. Plain (non-residual) convolutional networks of 20 and 56 layers on CIFAR-10. (a) Test error. (b) Training error. The deeper network is worse on both, and the gap is already there on the training set, so the extra layers are not overfitting: the optimizer fails to use them.
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.2 (adapted there from He et al., 2016). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

That rules out the obvious explanations. It is not [[Overfitting]]: overfitting means low training error and high test error, and here the training error itself is worse. It is not vanishing gradients in the crude sense either: normalization kept the signals well-scaled. They called it the **degradation problem**, and it is an *optimization* failure, for a simple reason.

**A deeper network can always do at least as well, in principle.** Take the trained 20-layer network and add 36 layers that each compute the identity. The result is a 56-layer network with exactly the same function and the same training error. So a solution at least as good exists; the optimizer just does not find it. Apparently, getting a stack of ReLU layers to (approximately) compute the identity is hard: it needs weights that are precisely tuned, and gradient descent from a random start does not land there.

## The residual block
The fix is to make the identity the default. Instead of asking a block of layers to learn the desired mapping $$H(x)$$ directly, let it learn the **residual** $$F(x) = H(x) - x$$ and add the input back:

$$
y = x + F(x) .
$$

Here $$x$$ is the block's input, $$F$$ is a small stack of layers (in the original ResNet: weight layer, BatchNorm, ReLU, weight layer, BatchNorm), and the addition is elementwise, so $$F(x)$$ must have the same shape as $$x$$. The connection that carries $$x$$ around $$F$$ is the **skip** (or shortcut) connection; it adds no parameters and almost no compute.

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
<figcaption>Figure 2. A plain block must learn the whole mapping H(x). A residual block learns only the correction F(x); the green skip carries x unchanged around the two layers and adds it back at ⊕. If F’s weights are near zero, the block is (nearly) the identity, and the gradient from y reaches x along the skip without passing through any weight layer.</figcaption>
</figure>

Now "do nothing" means $$F(x) = 0$$, which is what a block with small weights already computes. The extra 36 layers of the thought experiment are free: if they are not useful they stay near zero, and the network behaves like the shallower one. If they are useful, each block learns a *correction* to what came before. Empirically, the learned residuals in trained ResNets are indeed small, so the reformulation matches what the network wants to do.

With residual blocks, the 56-layer network trains to *lower* error than the 20-layer one, as it should. The same paper trained networks of up to 152 layers on ImageNet, and an ensemble of them won the 2015 ImageNet classification challenge. A follow-up trained a 1,001-layer ResNet on CIFAR-10.

## Why gradients survive
The backward pass explains the effect more precisely. Differentiate the block:

$$
\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x} .
$$

The identity matrix $$I$$ comes from the skip. By the [[Chain Rule]] the gradient reaching the block's input is

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} + \Big( \frac{\partial F}{\partial x} \Big)^{\!\top} \frac{\partial L}{\partial y} .
$$

The first term delivers the upstream gradient **unchanged**, whatever $$F$$ does. However small or badly conditioned the Jacobian of $$F$$ is, the gradient still gets through.

The same difference is visible in the loss itself. Figure 3 plots the training loss of a 56-layer network along a random 2-D slice of weight space through the trained solution, with and without skip connections. With them the minimum sits in a smooth bowl that gradient descent can follow; without them the surface is a jagged landscape of ridges and pits.

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-loss-surfaces.png" alt="Two 3-D loss surfaces coloured from blue (low) to red (high). Left, residual connections: a smooth, gently sloping surface with a single round funnel at the centre. Right, no residual connections: a chaotic surface of jagged peaks and ridges around a narrow central minimum." width="640" loading="lazy">
<figcaption>Figure 3. The loss around the trained weights of a 56-layer network, along two random directions in weight space: (a) with residual connections, (b) the same architecture without them. The skips turn a rugged surface into a smooth basin, which is easier for gradient-based training to descend.
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.13 (adapted there from Li et al., 2018). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

### Twenty layers by hand
Take a scalar chain of 20 layers, each with local derivative $$0.5$$ (a saturating activation times a smallish weight, say). [[Backpropagation]] multiplies the local derivatives, so the gradient reaching the first layer is

$$
0.5^{20} \approx 9.5 \times 10^{-7}
$$

of the gradient at the top: the first layers get essentially nothing.

Now make each layer a residual block $$y = x + F(x)$$ whose branch has a small negative derivative, $$F' = -0.1$$. Each block's derivative is $$1 + F' = 0.9$$, and the product over 20 blocks is

$$
0.9^{20} \approx 0.12 .
$$

The branches are even weaker than the plain layers (slope 0.1 against 0.5 in size), yet 12% of the gradient survives instead of a millionth. With $$F' = 0$$ it would be exactly 1. The general lesson: in a plain network the per-layer factor is whatever the layer happens to be, and it gets raised to the power $$L$$; in a residual network the per-layer factor is $$1$$ plus a small number, and $$(1 + \delta)^L$$ stays moderate when $$\lvert \delta \rvert$$ is around $$1/L$$ or smaller.

### Many paths of different lengths
Unroll three blocks, $$x_3 = x_2 + F_3(x_2)$$ and so on, and multiply out the Jacobians:

$$
\frac{\partial x_3}{\partial x_0} = (I + J_3)(I + J_2)(I + J_1)
$$

$$
= I + J_1 + J_2 + J_3 + J_2 J_1 + J_3 J_1 + J_3 J_2 + J_3 J_2 J_1 .
$$

Each term is one path through the network: the skip at some blocks, the branch at others. With $$L$$ blocks there are $$2^{L}$$ paths, and their lengths follow a binomial distribution, mostly around $$L/2$$. The gradient is a sum over all of them, and the short paths, which pass through few Jacobians, carry most of it. One reading (Veit et al., 2016) is that a ResNet behaves like an ensemble of many shallower networks sharing weights. Consistent with this, deleting a single middle block of a trained ResNet hurts accuracy only slightly, while deleting one layer of a plain network destroys it.

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-unravelled-paths.png" alt="Two diagrams. (a) A chain of four residual blocks f1 to f4, each with a skip arrow around it and a plus node after it, from input x to output y; one route is drawn dashed. (b) The same network expanded into a sum: the input x, the output of f1 alone (white), a small network f1 then f2 (orange), a network built from f1, f2 and f3 (grey), and a larger network ending in f4 (teal), all feeding one plus node that gives y. The dashed route from (a) appears again in (b)." width="560" loading="lazy">
<figcaption>Figure 4. (a) Four residual blocks in sequence. (b) The same network with the additions multiplied out: the output is the input plus four sub-networks of growing depth (white, orange, grey, teal), and the teal one is itself built from the earlier ones. Counting every choice of skip or branch at each block gives 2⁴ = 16 paths from x to y; the dashed one, which uses f₁, f₂ and f₄ but skips f₃, is marked in both panels.
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.4. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## ResNet in practice
### Basic and bottleneck blocks
The **basic block** is two 3×3 convolutions with BatchNorm, a ReLU in between, and a final ReLU after the addition (the right side of Figure 2). Deeper ResNets (50, 101 and 152 layers) use a cheaper **bottleneck block**: a 1×1 convolution reduces the channels, a 3×3 convolution works in the reduced space, and another 1×1 convolution expands back. For 256 channels reduced to 64, ignoring biases:

$$
\text{basic, two 3×3 at 256 channels:} \quad 2 \cdot 9 \cdot 256^2 = 1{,}179{,}648 \text{ weights},
$$

$$
\text{bottleneck, 256→64→64→256:} \quad 256 \cdot 64 + 9 \cdot 64^2 + 64 \cdot 256 = 69{,}632 \text{ weights}.
$$

The bottleneck is about 17 times cheaper, which is what makes 50+ layers affordable ([[CNN]] counts convolution parameters).

Figure 5 shows both blocks as drawn in the ResNet paper.

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-resnet-blocks.png" alt="Two residual block diagrams. Left: a 64-dimensional input passes through a 3x3, 64 convolution, a ReLU and a second 3x3, 64 convolution; a curved shortcut carries the input around both, the two are added, and a ReLU follows. Right: a 256-dimensional input passes through 1x1, 64, ReLU, 3x3, 64, ReLU, and 1x1, 256; a curved shortcut carries the input around them to the addition, followed by a ReLU." width="640" loading="lazy">
<figcaption>Figure 5. The two residual blocks of the original ResNet. Left: the basic block, two 3×3 convolutions on 64 channels, used in ResNet-18 and ResNet-34. Right: the bottleneck block of ResNet-50, 101 and 152: a 1×1 convolution reduces 256 channels to 64, a 3×3 convolution works at 64, and a second 1×1 convolution restores 256. In both, the identity shortcut is added before the last ReLU. The BatchNorm after each convolution is not drawn.
<span class="nb-credit">Source: He, Zhang, Ren and Sun (2015), <a href="https://arxiv.org/abs/1512.03385">Deep Residual Learning for Image Recognition</a>, Fig. 5.</span></figcaption>
</figure>

### When shapes change
The addition $$x + F(x)$$ needs matching shapes. When a stage halves the spatial resolution and doubles the channels, the skip itself must change shape: ResNet uses a **projection shortcut**, a 1×1 convolution with stride 2, $$y = W_s x + F(x)$$. It is used only at those few transitions; everywhere else the skip stays a pure identity, because the identity is what guarantees the clean gradient path.

### Where to put the ReLU and the normalization
In the original block the final ReLU sits *after* the addition, so the skip path passes through a nonlinearity at every block. The **pre-activation** ResNet (He et al., 2016) moves BatchNorm and ReLU to the start of the branch,

$$
y = x + F\big(\mathrm{ReLU}(\mathrm{BN}(x))\big) ,
$$

so that nothing at all sits on the skip path. Then $$x_L = x_\ell + \sum_{k > \ell} F_k(\cdot)$$ exactly, and the gradient from the loss reaches every block through a pure identity. This makes very deep networks easier to optimize: on CIFAR-10 the test error of a 1,001-layer ResNet fell from 7.61% to 4.92%.

The same choice reappears in Transformers as **post-norm** (LayerNorm after the addition, the original design) versus **pre-norm** (LayerNorm at the start of each branch, GPT-2 and most models since); pre-norm is easier to train for the same reason. The [[Transformer]] note compares the two.

### The stream grows with depth
There is a price for the clean path. If the branch outputs are roughly independent of the stream, their variances add:

$$
\mathrm{Var}(x_L) \approx \mathrm{Var}(x_0) + \sum_{k=1}^{L} \mathrm{Var}\big(F_k\big) ,
$$

so the stream's variance grows linearly with the number of blocks. This needs a normalization layer somewhere in each branch, which makes the variance a branch writes independent of the variance it reads. Without one, a He-initialized branch that starts with a ReLU, like the pre-activation block above, writes about as much variance as it reads, so every block *doubles* the stream's variance: after 24 blocks it has grown by a factor of $$2^{24} \approx 1.7 \times 10^7$$. (A branch that starts with a weight layer writes twice what it reads, so the growth is faster still.)

Two remedies for the linear growth are standard. One is to start each branch near zero, by setting the last BatchNorm scale $$\gamma$$ of every residual branch to 0 (each block then starts as the exact identity). The other, used in GPT-2, scales the initial weights of each branch's output layer by $$1/\sqrt{N}$$ for $$N$$ residual branches (two per Transformer block), so the sum has variance independent of depth ([[Initialization and Normalization]]).

## The residual stream in Transformers
A Transformer applies the same idea to two kinds of sublayer, attention and MLP, each added to a running vector:

$$
x_\ell = x_{\ell-1} + f_\ell(x_{\ell-1}) , \qquad x_L = x_0 + \sum_{\ell=1}^{L} f_\ell(x_{\ell-1}) .
$$

The final representation of a token is its embedding plus the sum of everything every sublayer wrote. This **residual stream** view treats the vector as a shared communication channel: [[Attention]] heads read from it and write information moved from other tokens; MLPs read it and write transformed features. Because nothing overwrites the stream, a late layer can read what an early layer wrote. Much of the interpretability work on language models is phrased in these terms, and it explains why a layer can often be removed from a trained model with only a modest loss.

## Other kinds of skip connection
Not every skip is a residual addition:

- **Concatenation.** DenseNet feeds each layer the concatenation of all previous feature maps. The U-Net, used for segmentation and as the denoiser in many [[Diffusion Models]], concatenates encoder features onto the decoder at the same resolution, so fine spatial detail skips the bottleneck. These skips carry *information*; the gradient-path argument applies to them only loosely.
- **Gated skips.** Highway networks, from the same year as ResNet, use $$y = T(x) \odot F(x) + (1 - T(x)) \odot x$$ with a learned gate $$T$$. The [[RNN|LSTM]] cell state is the same idea along time: a mostly-additive update that lets information and gradients survive many steps. ResNet's contribution was to show that the *ungated* identity is enough, and simpler.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A scalar network has 10 residual blocks whose branches each have derivative $$F' = -0.2$$. What fraction of the top gradient reaches the input, and what would a plain chain of 10 layers with derivative $$0.2$$ each give?</summary>

Each residual block contributes $$1 + F' = 0.8$$, and $$0.8^{10} \approx 0.107$$, so about 11% survives. The plain chain gives $$0.2^{10} \approx 1.0 \times 10^{-7}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A plain 56-layer network ends with higher training error than a 20-layer one. Why is this not overfitting?</summary>

Overfitting means low training error and high test error; here the training error itself is worse. A 56-layer network could copy the 20-layer one and make its 36 extra layers compute the identity, so a solution at least as good exists. The optimizer fails to find it: this is the degradation problem, an optimization failure (see [Deeper networks that train worse](#deeper-networks-that-train-worse)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Someone replaces every identity skip in a ResNet with a learned $$1 \times 1$$ convolution "for extra flexibility". What do they lose?</summary>

The clean gradient path. With an identity skip the block's Jacobian is $$I + \partial F / \partial x$$, so the upstream gradient passes through unchanged; with a learned $$W_s$$ on every skip, the gradient is multiplied by a weight matrix at every block again. Projection shortcuts belong only where the shape changes.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A ResNet has 6 residual blocks. How many paths lead from input to output, and how many of them pass through exactly 3 branches?</summary>

Each block offers a choice of skip or branch, so there are $$2^6 = 64$$ paths. Those through exactly 3 branches number $$\binom{6}{3} = 20$$, the most common length (see [Many paths of different lengths](#many-paths-of-different-lengths)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A residual stream starts with variance 1, and each of 24 blocks adds an independent output of variance 1. What is the variance at the end, and how does GPT-2-style initialization change it?</summary>

The variances add: $$1 + 24 = 25$$. Scaling each branch's output weights by $$1/\sqrt{24}$$ cuts each branch's variance to $$1/24$$, so the stream ends near $$1 + 1 = 2$$, whatever the depth.

</details>

## Learn more
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): ch. 11 (Residual networks), including why they help gradients and how they interact with normalization.
- [Dive into Deep Learning](https://d2l.ai/): the Modern Convolutional Neural Networks chapter, section on residual networks (ResNet), with code.
- [CS231n course notes](https://cs231n.github.io/): the CNN architectures section (ResNet).
