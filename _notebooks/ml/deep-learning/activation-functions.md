---
title: Activation Functions
author: Claude (AI)
status: seed
updated: 2026-12-26
order: 2
tags: [deep-learning]
aliases: [ReLU]
---
> **Why it matters.** The nonlinearity between layers is what lets a [[Neural Networks|neural network]] be more than one big linear map, and its shape decides how well gradients flow through a deep stack during [[Backpropagation]]. The history of deep learning can be read through this one choice: sigmoids made deep networks hard to train, ReLU made them easy, and smooth or gated ReLUs (GELU, SwiGLU) are what today's [[Transformer|Transformers]] use.

**Builds on:** [[Neural Networks]] · [[Sigmoid]] · [[Derivatives]]<br>**Leads to:** [[Backpropagation]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

## Two jobs for one small function
A hidden layer computes $$h = \phi(W x + b)$$: a linear map followed by a scalar function $$\phi$$ applied to every coordinate. That $$\phi$$ is the **activation function**. It has two jobs, and they pull in different directions.

**Job 1: break linearity.** Without $$\phi$$, two layers collapse into one:

$$
W^{(2)} \big( W^{(1)} x \big) = \big( W^{(2)} W^{(1)} \big) x = W x .
$$

Stack a hundred linear layers and you still have one matrix (the full argument, with biases, is in [[Neural Networks]]). Almost any nonlinear $$\phi$$ fixes this: the universal approximation theorem holds for any non-polynomial activation. So expressiveness is cheap.

**Job 2: let gradients through.** In the backward pass, every layer multiplies the gradient by its local Jacobian $$\mathrm{diag}\big(\phi'(z)\big) W$$ ([[Backpropagation]]). The slopes $$\phi'(z)$$ appear once per layer, so over $$L$$ layers they appear $$L$$ times in a product. If they are typically below 1, the gradient shrinks geometrically; if some are exactly 0, the path is cut. This second job is the one that separates good activations from bad ones, and it is what the rest of this note is about.

## Sigmoid and tanh: smooth, bounded, saturating
The first neural networks used the [[Sigmoid|logistic sigmoid]], borrowed from [[Logistic Regression]] and from the picture of a neuron that is "off" or "firing":

$$
\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1), \qquad \tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}} = 2\sigma(2z) - 1 \in (-1, 1) .
$$

The two are the same curve, rescaled: tanh is a sigmoid stretched to $$(-1, 1)$$ and compressed in $$z$$ by a factor 2.

### The sigmoid's slope is at most 1/4
Differentiate $$\sigma(z) = (1 + e^{-z})^{-1}$$ with the chain rule:

$$
\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2}
$$

$$
= \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}}
$$

$$
= \sigma(z)\,\big(1 - \sigma(z)\big) .
$$

A product $$p(1 - p)$$ with $$p \in (0, 1)$$ is largest at $$p = 1/2$$, i.e. at $$z = 0$$, where it equals $$1/4$$. So **every sigmoid layer multiplies the gradient by at most 0.25**, and by far less once $$\lvert z \rvert$$ is large: $$\sigma'(5) \approx 0.0066$$. A unit whose input sits far out on a flat tail is **saturated**: changing its weights barely changes its output, so it barely learns.

For tanh, $$\tanh'(z) = 1 - \tanh^2(z)$$, which reaches 1 at $$z = 0$$. That is four times better than the sigmoid near the origin, but tanh saturates just the same on its tails.

### Why zero-centred outputs help
Sigmoid outputs are always positive. Consider a neuron in the next layer, $$z = w^\top h + b$$, whose inputs $$h$$ are all positive. Its weight gradient is $$\partial L / \partial w = (\partial L / \partial z)\, h$$: a scalar times a positive vector. So each training example pushes all its weights up together or all down together, and reaching a target that needs some weights up and others down takes a zig-zag path. (Averaging over a mini-batch mixes the two signs, which softens the problem.) Tanh outputs are centred on 0, which avoids this, and is the main reason tanh replaced the sigmoid in hidden layers (and why the [[RNN|recurrent networks]] of the 1990s and 2000s use tanh).

<figure class="nb-fig">
<div class="nb-widget" data-widget="activations" data-config='{"fns":["relu","leaky","sigmoid","tanh","gelu","silu"],"derivative":true}'></div>
<figcaption>Try it: pick a function (or click its name) to see f(x) on top and its slope f′(x) below; hover to move x. The sigmoid’s slope never exceeds 0.25 and tanh’s never exceeds 1; both fade to 0 on the tails (saturation). ReLU’s slope is exactly 1 for x &gt; 0 and exactly 0 for x &lt; 0 (a dead ReLU sits there forever). GELU and SiLU dip slightly below 0 before rising.</figcaption>
</figure>

## Ten sigmoid layers versus ten ReLU layers
Take the simplest possible deep network: a chain of scalar layers $$h_\ell = \phi(h_{\ell-1})$$ with all weights equal to 1, input $$h_0 = 0$$. By the [[Chain Rule]], the derivative of the output with respect to the input is the product of the local slopes:

$$
\frac{\partial h_{10}}{\partial h_0} = \prod_{\ell=1}^{10} \phi'(h_{\ell-1}) .
$$

**Sigmoid.** The first layer sees $$z = 0$$ and has slope $$0.25$$. Its output is $$0.5$$, so the second layer sees $$z = 0.5$$ and has slope $$\sigma(0.5)(1 - \sigma(0.5)) = 0.235$$. The values quickly settle at the fixed point $$z \approx 0.659$$, where the slope is $$0.2247$$. The product of the ten slopes is

$$
0.25 \times 0.235 \times 0.227 \times \cdots \times 0.2247 \approx 3.9 \times 10^{-7} .
$$

That is even below the crude bound $$0.25^{10} \approx 9.5 \times 10^{-7}$$. The first layer of this network receives less than a millionth of the gradient that the last layer receives. With the same learning rate for every layer, the first layers effectively do not train. This is the **vanishing gradient problem**, and it is why networks deeper than a handful of layers were so hard to train before about 2010.

**ReLU.** Start instead from $$h_0 = 1$$ (positive, so every unit is active). Each slope is exactly 1 and

$$
\frac{\partial h_{10}}{\partial h_0} = 1^{10} = 1 .
$$

The gradient arrives intact. In a real network the weights also enter the product, and keeping *their* contribution near 1 is the job of good initialization ([[Initialization and Normalization]]); but the activation no longer shrinks the gradient by itself.

## ReLU: slope one or zero
The **rectified linear unit** is

$$
\mathrm{ReLU}(z) = \max(0, z), \qquad \mathrm{ReLU}'(z) = \begin{cases} 1 & z > 0 \\ 0 & z < 0 \end{cases}
$$

(at exactly $$z = 0$$ the derivative is undefined; frameworks use 0, and it practically never matters). Its rise to the default, cemented by AlexNet in 2012 (see [[CNN]]), came from four properties:

- **No saturation for positive inputs.** Active units pass the gradient through unchanged, as in the example above.
- **Cheap.** One comparison, no exponential, in both the forward and the backward pass.
- **Sparse.** With inputs symmetric around 0, about half the units output exactly 0 on any given example. Each input activates a different subset of units.
- **Piecewise linear.** The whole network is piecewise linear in its input: each unit's hyperplane $$w_j^\top x + b_j = 0$$ cuts the input space, and the network is linear inside each region ([[Neural Networks]]).

The first property shows up directly in training speed. In the AlexNet paper, a small convolutional network with ReLUs reached 25% training error six times faster than the same network with tanh units (Figure 1).

<figure class="nb-fig">
<img src="/assets/img/notebook/activation-functions-relu-vs-tanh-convergence.jpg" alt="Training error rate from 0 to 0.75 against epochs from 0 to 40. A solid curve drops steeply and reaches 0.25 at about epoch 6; a dashed curve falls more slowly and reaches 0.25 at about epoch 36." width="400" loading="lazy">
<figcaption>Figure 1. Training error on CIFAR-10 for a four-layer convolutional network with ReLU units (solid) and with tanh units (dashed), each with its own best learning rate and no regularization. The ReLU network reaches 25% training error in about 6 epochs, the tanh network in about 36.
<span class="nb-credit">Source: Krizhevsky, Sutskever and Hinton (2012), <a href="https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html">ImageNet Classification with Deep Convolutional Neural Networks</a>, Fig. 1, via <a href="https://cs231n.github.io/neural-networks-1/">CS231n</a>.</span></figcaption>
</figure>

### Dead ReLUs
The flat side has a cost. If a unit's pre-activation $$z = w^\top x + b$$ is negative for *every* training input, its output is always 0 and so is its gradient, for every weight feeding it. Nothing can push it back: the unit is **dead**. The usual cause is one large update (a learning rate set too high, or a gradient spike) that moves $$b$$ far negative. A dead unit wastes capacity but does not break training; in a badly tuned network a sizeable fraction of units can die.

Fixes give the negative side a small slope so that the gradient never vanishes completely:

- **Leaky ReLU**: $$\max(\alpha z, z)$$ with a small fixed $$\alpha$$, typically $$0.01$$.
- **PReLU**: the same, with $$\alpha$$ learned per channel.
- **ELU**: $$z$$ for $$z > 0$$ and $$\alpha(e^{z} - 1)$$ for $$z \le 0$$, with outputs closer to zero-mean and, for the usual $$\alpha = 1$$, no kink at 0.

In practice, plain ReLU with sensible initialization and learning rate works well, and the leaky variants give modest gains at best.

## Smooth ReLUs: GELU and SiLU
Transformers mostly use smooth functions that look like ReLU for large $$\lvert z \rvert$$ but bend gently near 0.

**GELU** (Gaussian Error Linear Unit, used in BERT and GPT-2) multiplies the input by the standard normal CDF $$\Phi$$:

$$
\mathrm{GELU}(z) = z \, \Phi(z), \qquad \Phi(z) = P(Z \le z), \quad Z \sim \mathcal{N}(0, 1) .
$$

One way to read it: ReLU multiplies $$z$$ by a hard gate $$\mathbb{1}[z > 0]$$; GELU multiplies it by the *probability* that a standard [[Gaussian]] falls below $$z$$, a soft gate that opens gradually. Large positive inputs pass almost unchanged ($$\Phi(3) \approx 0.999$$), large negative ones are zeroed, and in between the output is a smooth blend: $$\mathrm{GELU}(1) = 0.841$$ and $$\mathrm{GELU}(-1) = -0.159$$. Because $$\Phi$$ needs the error function, GELU is often computed with the approximation $$0.5\,z\,\big(1 + \tanh\big(\sqrt{2/\pi}\,(z + 0.044715\, z^3)\big)\big)$$.

**SiLU**, also called **Swish**, uses the sigmoid as the soft gate:

$$
\mathrm{SiLU}(z) = z \, \sigma(z) .
$$

Since $$\Phi(z) \approx \sigma(1.702\, z)$$, GELU and SiLU are close relatives: $$\mathrm{SiLU}(1) = 0.731$$, slightly lower than GELU because its gate opens more slowly.

Both are **non-monotonic**: they dip below zero before rising. GELU's minimum is about $$-0.170$$ at $$z \approx -0.75$$; SiLU's is about $$-0.278$$ at $$z \approx -1.28$$. Their slopes are non-zero for moderately negative inputs, so units do not die, and they are smooth everywhere, which is believed to help optimization. The gains over ReLU are empirical and usually small. In the GELU paper (Hendrycks and Gimpel, 2016), the test error on CIFAR-100 was 20.74% with GELU and 21.77% with ReLU, and on CIFAR-10 7.89% against 8.16%. In the Transformer comparison below, neither GELU nor SiLU beat ReLU by the end of training.

## Gated linear units: SwiGLU
The modern Transformer MLP goes one step further and lets the network *learn* its gate. A **gated linear unit** computes two linear maps of the input and multiplies them elementwise:

$$
\mathrm{SwiGLU}(x) = W_2 \big( \mathrm{SiLU}(W_1 x) \odot W_3 x \big) .
$$

Here $$W_1 x$$ and $$W_3 x$$ are two projections to the hidden width, $$\odot$$ is elementwise product, and $$W_2$$ projects back. Compare with GELU, which gates $$z$$ by a fixed function of the same $$z$$: in SwiGLU the gate $$\mathrm{SiLU}(W_1 x)$$ and the gated signal $$W_3 x$$ are separate, learned features. So the unit is no longer an "activation function" in the strict sense; it is a small multiplicative layer. The product of two linear terms makes the MLP quadratic in its input near 0, a richer basic unit than a ramp.

Because SwiGLU has three matrices instead of two, the hidden width is cut to about $$\tfrac{2}{3} \cdot 4d = \tfrac{8}{3} d$$ to keep the parameter count of a standard $$4d$$ MLP; the [[Transformer]] note does this count.

### Does the gate really help?
Shazeer (2020) trained the same 12-layer encoder-decoder Transformer with different MLPs, shrinking the gated ones to 2/3 width so that every model had the same size and cost:

| MLP type, same parameters and compute | Gate | Held-out loss |
|---|---|---|
| ReLU | none | 1.677 |
| GELU | none | 1.679 |
| Swish (SiLU) | none | 1.683 |
| Bilinear | $$W_1 x$$, no nonlinearity | 1.648 |
| ReGLU | $$\mathrm{ReLU}(W_1 x)$$ | 1.645 |
| SwiGLU | $$\mathrm{SiLU}(W_1 x)$$ | 1.636 |
| GEGLU | $$\mathrm{GELU}(W_1 x)$$ | 1.633 |

Two things stand out. Swapping ReLU for a smooth function changed nothing useful, while every gated version in the table did better. And the bilinear version, a plain product of two linear maps, already gets most of the gain. So the benefit seems to come from the *multiplication*, not from the exact curve in the gate. The gains are small, about 0.04 in loss, but above the noise: in shorter runs repeated four times, the loss varied by 0.01 or less. An independent study by Narang et al. (2021) tested many proposed Transformer changes; few helped, but SwiGLU and GEGLU did, at no cost in speed.

Nobody has a settled explanation. A plausible one is that a product lets one feature switch another on or off directly, which a ReLU MLP must build from several units. Shazeer's paper offers no explanation at all and credits "divine benevolence".

### What current models use

| Model | MLP activation | Hidden width / $$d$$ |
|---|---|---|
| BERT-base (2018) | GELU | 4 |
| Llama 3.1 8B (2024) | SwiGLU | 3.5 |
| OLMo 2 7B (2024) | SwiGLU | 2.69 |
| Gemma 3 4B (2025) | GEGLU | 4 |
| Qwen3 8B (2025) | SwiGLU | 3 |

The activation is close to a settled choice: Stanford's CS336 (2026) calls gated units the consensus and notes that most models since 2023 use SwiGLU, with Gemma on GEGLU. The width is not settled; many models go above $$\tfrac83 d$$. A gate is not essential either: GPT-3 used plain GELU, and Nemotron-4 (2024) uses squared ReLU, $$\max(0, z)^2$$, without a gate.

ReLU keeps one advantage, exact zeros. In OPT, a ReLU language model, over 90% of the MLP activations are zero, and skipping them cuts the computation per token by 32% (Mirzadeh et al., 2023). SiLU and GELU outputs are small but almost never exactly 0, so nothing can be skipped. That matters when inference on a small device is the bottleneck.

**In practice:** for a new Transformer, use SwiGLU or GEGLU at $$\tfrac83 d$$. For a small CNN or MLP, start with ReLU; changing the activation is rarely the best use of your tuning time. When you fine-tune a pretrained model, keep the activation it was trained with.

## Output activations are a different question
Everything above concerns **hidden** layers, where the goal is gradient flow. The **output** activation is chosen by the shape of the target and the loss ([[Loss Functions]]), and it is paired with that loss so that the gradient stays simple:

| task | output activation | loss |
|---|---|---|
| regression | none (identity) | squared error |
| binary or multi-label | sigmoid per output | binary cross-entropy |
| one of $$K$$ classes | [[Softmax]] | cross-entropy |

In each case the gradient with respect to the last linear layer's output is "prediction minus target" (writing the squared error as $$\tfrac12 (\hat y - y)^2$$). For the sigmoid and the softmax, that is because the derivative of the log in the loss cancels the derivative of the output activation (derived in [[Logistic Regression]] and [[Softmax]]). That cancellation is also why a sigmoid is fine at the output even though it is a poor hidden activation: there the saturation is undone by the loss.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Compute the sigmoid's slope $$\sigma'(z)$$ at $$z = 0$$ and at $$z = \ln 3$$.</summary>

Use $$\sigma'(z) = \sigma(z)(1 - \sigma(z))$$. At $$z = 0$$, $$\sigma = 1/2$$ and the slope is $$1/4$$, its maximum. At $$z = \ln 3$$, $$e^{-z} = 1/3$$, so $$\sigma = 1/(1 + 1/3) = 3/4$$ and the slope is $$3/4 \cdot 1/4 = 3/16 \approx 0.19$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can a network of twenty linear layers with no activation function represent nothing more than a single linear layer?</summary>

A composition of linear maps is linear: $$W^{(2)} W^{(1)} x = W x$$ with $$W = W^{(2)} W^{(1)}$$, and with biases the result is still one affine map. Any non-polynomial $$\phi$$ between the layers breaks the collapse (see [Two jobs for one small function](#two-jobs-for-one-small-function)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sigmoids are a poor choice for hidden layers. Should you therefore also remove the sigmoid from the output of a binary classifier?</summary>

No. At the output the sigmoid is paired with binary cross-entropy, and the gradient with respect to the logit is simply $$p - y$$: the log in the loss cancels the sigmoid's flat tails. The saturation problem only bites when sigmoids are stacked in hidden layers (see [Output activations are a different question](#output-activations-are-a-different-question)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After a gradient spike, a third of the units in a ReLU layer output 0 on every training example. Why do they not recover on their own, and what would prevent this?</summary>

When $$z = w^\top x + b < 0$$ for every input, the unit's slope is 0 everywhere, so every weight feeding it gets zero gradient and nothing can move it back: the units are dead. A smaller learning rate (or gradient clipping) avoids the spike, and Leaky ReLU, ELU, GELU or SiLU keep a non-zero slope for negative inputs.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A Transformer with $$d = 768$$ has a ReLU MLP of hidden width $$4d$$. What hidden width keeps the parameter count the same if you switch to SwiGLU?</summary>

The ReLU MLP has two $$d \times 4d$$ matrices, $$8d^2$$ weights. SwiGLU has three $$d \times h$$ matrices, $$3dh$$ weights, so $$h = 8d/3 = 2048$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague says: "SwiGLU beats ReLU because SiLU is smooth." Which rows of the comparison table speak against this?</summary>

The ungated SiLU MLP (1.683) is no better than ReLU (1.677), so smoothness alone does not help there. ReGLU, whose gate has a kink, reaches 1.645, and the bilinear layer, with no nonlinearity in the gate, 1.648. What the better models share is the product of two learned projections (see [Does the gate really help?](#does-the-gate-really-help)).

</details>

## Learn more
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 1", section on commonly used activation functions.
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 6 (Deep Feedforward Networks), section on hidden units.
- [Dive into Deep Learning](https://d2l.ai/): Multilayer Perceptrons chapter, activation functions with plots of their derivatives.
- [Shazeer, GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202): five pages, the source of the comparison table.
- [Narang et al., Do Transformer Modifications Transfer Across Implementations and Applications?](https://arxiv.org/abs/2102.11972): an independent check of which architecture changes really help.
- [Stanford CS336](https://cs336.stanford.edu/), lecture 3 on architectures: what recent language models use, and the evidence for each choice.
- [Mirzadeh et al., ReLU Strikes Back](https://arxiv.org/abs/2310.04564): the case for ReLU when inference cost matters.
