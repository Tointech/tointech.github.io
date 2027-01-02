---
title: Activation Functions
updated: 2027-01-02
order: 2
tags: [deep-learning]
aliases: [ReLU]
---

> **Why it matters.** An activation function is the nonlinear function that follows each linear layer. Without it, a [[Neural Networks|neural network]] would be one big linear map. Its slope also decides how much of the gradient reaches the early layers of a deep network during training. With the sigmoid, an S-shaped function, very little arrives, so deep networks were hard to train. ReLU, which replaces negative numbers by 0, made this much easier. Today's [[Transformer|Transformers]], the networks behind large language models, use relatives of ReLU called GELU and SwiGLU.

**Builds on:** [[Neural Networks]] · [[Sigmoid]] · [[Derivatives]]<br>**Leads to:** [[Backpropagation]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

## Two jobs for one small function

A hidden layer with input $$x$$, weights $$W$$ and biases $$b$$ computes $$h = \phi(W x + b)$$. First comes a linear map, then a function $$\phi$$ that is applied to each of the resulting numbers separately. That $$\phi$$ is the **activation function**. It has two jobs. The first needs a function that is not a straight line, and the second needs a function whose slope stays close to 1, as a straight line's can.

**Job 1: break linearity.** Without $$\phi$$, two layers with weights $$W^{(1)}$$ and $$W^{(2)}$$ are the same as one layer with weights $$W = W^{(2)} W^{(1)}$$:

$$
W^{(2)} \big( W^{(1)} x \big) = \big( W^{(2)} W^{(1)} \big) x = W x .
$$

Stack a hundred linear layers and you still have one matrix (the full argument, with biases, is in [[Neural Networks]]). Almost any nonlinear $$\phi$$ fixes this. The universal approximation theorem says that a network with one wide enough hidden layer can come as close as you like to any continuous function, and it holds for every continuous $$\phi$$ that is not a polynomial (a sum of powers such as $$z^2 + 3z$$). So the first job does not help us choose between activation functions.

**Job 2: let gradients through.** To train a weight in an early layer, gradient descent must know how that weight affects the loss. The effect passes through every later layer, and by the [[Chain Rule]] each layer multiplies it by its own slope. Part of that slope comes from the weights. The other part is $$\phi'(z)$$, the slope of the activation function at the number $$z = w^\top x + b$$ that the unit (neuron) computed before applying $$\phi$$. Over $$L$$ layers, the activation slopes therefore appear $$L$$ times in a product:

- If each slope is 0.25, ten layers leave $$0.25^{10} \approx 0.000001$$ of the gradient, and the early layers hardly learn.
- If each slope is 1, the activation functions pass the gradient on unchanged.
- If a slope is exactly 0, no gradient passes through that unit.

So activation functions differ mainly in how well they do the second job, and most of this note is about that. The next note, [[Backpropagation]], works out the full product for layers with many units.

## Sigmoid and tanh

For a long time, neural networks used the [[Sigmoid|logistic sigmoid]] $$\sigma$$, the function that [[Logistic Regression]] uses to turn a number into a probability. It was also seen as a simple model of a brain cell, which is either "off" (near 0) or "firing" (near 1). A close relative is the hyperbolic tangent, written $$\tanh$$:

$$
\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1), \qquad \tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}} = 2\sigma(2z) - 1 \in (-1, 1) .
$$

Both are S-shaped curves, and the formula $$2\sigma(2z) - 1$$ shows how to get one from the other. Multiplying by 2 and subtracting 1 turns the range $$(0, 1)$$ into $$(-1, 1)$$, and the $$2z$$ makes the curve rise twice as fast from left to right.

<figure class="nb-fig">
<div class="nb-widget" data-widget="activations" data-config='{"fns":["relu","leaky","sigmoid","tanh","gelu","silu"],"derivative":true}'></div>
<figcaption>Try it: pick a function (or click its name) to see the function f(x) on top and its slope f′(x) below. Hover to move x. The sigmoid’s slope is never above 0.25 and tanh’s is never above 1, and both slopes go to 0 far to the left and to the right. ReLU’s slope is exactly 1 for x &gt; 0 and exactly 0 for x &lt; 0. Leaky ReLU, GELU and SiLU are explained later in this note. GELU and SiLU go slightly below 0 before they rise.</figcaption>
</figure>

### The sigmoid's slope is at most 1/4

Differentiate $$\sigma(z) = (1 + e^{-z})^{-1}$$ with the chain rule. The outer function $$u^{-1}$$ has derivative $$-u^{-2}$$ and the inner function $$u = 1 + e^{-z}$$ has derivative $$-e^{-z}$$, so the two minus signs cancel. Then split the fraction into two factors. The second factor is $$1 - \sigma(z)$$, because $$1 - \frac{1}{1 + e^{-z}} = \frac{e^{-z}}{1 + e^{-z}}$$:

$$
\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2}
$$

$$
= \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}}
$$

$$
= \sigma(z)\,\big(1 - \sigma(z)\big) .
$$

Write $$p = \sigma(z)$$, a number between 0 and 1. The product $$p(1 - p)$$ is largest at $$p = 1/2$$, where it equals $$1/4$$, and $$\sigma(z) = 1/2$$ happens at $$z = 0$$. So **every sigmoid layer multiplies the gradient by at most 0.25**, apart from the effect of the weights. Away from 0 the factor is much smaller. At $$z = 5$$, for example, $$\sigma(5) \approx 0.9933$$ and the slope is $$0.9933 \cdot 0.0067 \approx 0.0066$$. There the curve is almost flat, and the unit is called **saturated**: changing its weights a little hardly changes its output, so its gradient is close to 0 and it hardly learns.

For tanh the slope is $$\tanh'(z) = 1 - \tanh^2(z)$$. At $$z = 0$$ it is 1, four times the sigmoid's best value. But tanh also saturates: at $$z = 5$$ its slope is only about 0.0002.

### Why zero-centred outputs help

Sigmoid outputs are always positive. Take a neuron in the next layer, which computes $$z = w^\top h + b$$ from these positive numbers $$h$$. The gradient of the loss $$L$$ with respect to its weights $$w$$ is

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \, h ,
$$

because changing one weight changes $$z$$ by the input that this weight multiplies. The gradient is a single number times a positive vector, so all its entries have the same sign. With $$h = (0.5, 0.8)$$, for example, the gradient is $$(0.5, 0.8)$$ if $$\partial L / \partial z = 1$$ and $$(-0.5, -0.8)$$ if $$\partial L / \partial z = -1$$.

So each training example pushes all the neuron's weights up together or all down together. Suppose the best values need the first weight to go up and the second to go down. No single example can push that way. The weights can only get there by going up together, then down together by different amounts, in a zigzag. (Each training step averages the gradients of a mini-batch, a small group of examples. Some examples push up and some push down, so the average can have mixed signs, which makes the problem smaller.)

Tanh outputs can be positive or negative, so the gradient can have mixed signs even for one example. This is the main reason why tanh replaced the sigmoid in hidden layers. The [[RNN|recurrent networks]] of the 1990s and 2000s, which read a sequence one step at a time, use tanh as well.

## Ten sigmoid layers versus ten ReLU layers

Take the simplest possible deep network: ten layers with one unit each, where every weight is 1 and every bias is 0. Layer $$\ell$$ takes the number $$h_{\ell-1}$$ from the layer before and computes $$h_\ell = \phi(h_{\ell-1})$$. The input is $$h_0 = 0$$. By the [[Chain Rule]], the derivative of the output $$h_{10}$$ with respect to the input is the product of the ten slopes:

$$
\frac{\partial h_{10}}{\partial h_0} = \prod_{\ell=1}^{10} \phi'(h_{\ell-1}) .
$$

**Sigmoid.** The first layer sees $$z = 0$$ and has slope $$0.25$$. Its output is $$0.5$$, so the second layer sees $$z = 0.5$$ and has slope $$\sigma(0.5)(1 - \sigma(0.5)) = 0.6225 \cdot 0.3775 = 0.235$$. The third layer sees $$z = 0.6225$$ and has slope 0.227. After that the values hardly change: they settle near 0.659, because $$\sigma(0.659) \approx 0.659$$, and the slope there is $$0.2247$$. The product of the ten slopes is

$$
0.25 \times 0.235 \times 0.227 \times \cdots \times 0.2247 \approx 3.9 \times 10^{-7} .
$$

This is less than half of $$0.25^{10} \approx 9.5 \times 10^{-7}$$, the value we would get if every slope were at its maximum. The gradient that arrives at the input is less than a millionth of the gradient at the output. Every layer uses the same learning rate, so the weights of the first layers hardly move. This is the **vanishing gradient problem**. It is one reason why networks with more than a few layers were so hard to train before about 2010.

**ReLU.** Start instead from $$h_0 = 1$$. ReLU leaves positive numbers unchanged, so every layer outputs 1 again, and every slope is exactly 1:

$$
\frac{\partial h_{10}}{\partial h_0} = 1^{10} = 1 .
$$

The whole gradient arrives. In a real network the weights are also part of the product. Keeping *their* part near 1 is the job of a good choice of starting weights ([[Initialization and Normalization]]). But for units with positive input, the activation function itself no longer makes the gradient smaller.

## ReLU

The **rectified linear unit** is

$$
\mathrm{ReLU}(z) = \max(0, z), \qquad \mathrm{ReLU}'(z) = \begin{cases} 1 & z > 0 \\ 0 & z < 0 \end{cases}
$$

At exactly $$z = 0$$ the curve has a corner and no derivative. Libraries such as PyTorch use 0 there, and it hardly matters, because $$z$$ is almost never exactly 0. ReLU became the usual choice after 2012, when AlexNet, a deep network that used it, won a large image recognition contest by a wide margin (see [[CNN]]). It has four useful properties:

- **No saturation for positive inputs.** A unit with $$z > 0$$ is called **active**. It passes the gradient through unchanged, as in the example above.
- **Cheap.** It needs one comparison with 0. Sigmoid and tanh need an exponential function.
- **Sparse.** Sparse means that many values are exactly 0. If the values $$z$$ are spread evenly around 0, about half the units output 0 for any given example, and different examples switch on different units.
- **Piecewise linear.** Each unit is linear on both sides of its corner. So the whole network is one linear function inside each region of the input space, with other slopes in the next region ([[Neural Networks]]).

The AlexNet paper shows the effect on training speed. A small convolutional network (a network for images) with ReLUs reached 25% training error, that is, one wrong answer in four, six times faster than the same network with tanh units (Figure 1).

<figure class="nb-fig">
<img src="/assets/img/notebook/activation-functions-relu-vs-tanh-convergence.jpg" alt="Training error rate from 0 to 0.75 against epochs from 0 to 40. A solid curve drops steeply and reaches 0.25 at about epoch 6; a dashed curve falls more slowly and reaches 0.25 at about epoch 36." width="400" loading="lazy">
<figcaption>Figure 1. Training error on CIFAR-10, a dataset of small colour photos in 10 classes, for a four-layer convolutional network with ReLU units (solid) and with tanh units (dashed). Each network uses its own best learning rate and no regularization (no extra measures against overfitting). The ReLU network reaches 25% training error in about 6 epochs (passes over the training data), the tanh network in about 36.
<span class="nb-credit">Source: Krizhevsky, Sutskever and Hinton (2012), <a href="https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html">ImageNet Classification with Deep Convolutional Neural Networks</a>, Fig. 1, via <a href="https://cs231n.github.io/neural-networks-1/">CS231n</a>.</span></figcaption>
</figure>

### Dead ReLUs

The flat side also has a disadvantage. Suppose a unit's value before the ReLU, $$z = w^\top x + b$$, is negative for *every* training input. Then its output is always 0 and its slope is always 0, so the gradient for all its weights and its bias is 0. Gradient descent does not change them any more, and the unit stays at 0: it is **dead**.

The usual cause is one very large update, because the learning rate is too high or the gradient was suddenly very large. Such an update can move $$b$$ from, say, 0.1 to −50, and then no normal input makes $$z$$ positive again. The rest of the network still trains, but the dead units no longer contribute anything.

Several functions avoid this by giving the negative side a slope that is not 0:

- **Leaky ReLU**: $$\max(\alpha z, z)$$ with a small fixed number $$\alpha$$, typically $$0.01$$. For $$z = -3$$ it gives $$-0.03$$ instead of 0, and the slope there is 0.01.
- **PReLU**: the same formula, but $$\alpha$$ is learned during training like a weight.
- **ELU**: $$z$$ for $$z > 0$$ and $$\alpha(e^{z} - 1)$$ for $$z \le 0$$. For negative $$z$$ it goes smoothly down towards $$-\alpha$$, so the average output is closer to 0 than with ReLU. With the usual $$\alpha = 1$$ the slope is 1 on both sides of 0, so there is no corner.

In practice, plain ReLU is usually good enough when the starting weights and the learning rate are well chosen. The leaky versions improve results a little, or not at all.

## GELU and SiLU

Most Transformers use functions that look like ReLU far from 0, but have a smooth bend near 0 instead of a corner.

**GELU** (Gaussian Error Linear Unit) is used in the language models BERT and GPT-2. It multiplies the input $$z$$ by $$\Phi(z)$$, the probability that a random number $$Z$$ from the standard normal distribution (mean 0, variance 1) is at most $$z$$:

$$
\mathrm{GELU}(z) = z \, \Phi(z), \qquad \Phi(z) = P(Z \le z), \quad Z \sim \mathcal{N}(0, 1) .
$$

ReLU can be written in the same form: it multiplies $$z$$ by $$\mathbb{1}[z > 0]$$, which is 1 if $$z > 0$$ and 0 otherwise. Such a factor between 0 and 1 is called a **gate**, because it decides how much of $$z$$ gets through. ReLU's gate is either closed or open. GELU's gate $$\Phi(z)$$ comes from the [[Gaussian]] and opens gradually:

- At $$z = 3$$ the gate is $$\Phi(3) \approx 0.999$$, so the input passes almost unchanged.
- At $$z = 1$$ it is 0.841, so $$\mathrm{GELU}(1) = 1 \cdot 0.841 = 0.841$$.
- At $$z = -1$$ it is 0.159, so $$\mathrm{GELU}(-1) = -1 \cdot 0.159 = -0.159$$.
- For very negative $$z$$ the gate is almost 0, and so is the output.

There is no formula for $$\Phi$$ in terms of basic functions, so GELU is sometimes computed with the approximation $$0.5\,z\,\big(1 + \tanh\big(\sqrt{2/\pi}\,(z + 0.044715\, z^3)\big)\big)$$.

**SiLU** (Sigmoid Linear Unit), also called **Swish**, uses the sigmoid as the gate:

$$
\mathrm{SiLU}(z) = z \, \sigma(z) .
$$

The two gates have almost the same shape, because $$\Phi(z) \approx \sigma(1.702\, z)$$. The factor 1.702 means that GELU's gate opens faster. At $$z = 1$$, SiLU's gate is $$\sigma(1) = 0.731$$, so $$\mathrm{SiLU}(1) = 0.731$$, against 0.841 for GELU.

From left to right, both functions first fall slightly below 0 and then rise. GELU's lowest value is about $$-0.170$$ at $$z \approx -0.75$$, and SiLU's is about $$-0.278$$ at $$z \approx -1.28$$. Apart from that lowest point, their slopes are not exactly 0 for negative inputs, so a unit there still receives some gradient and can recover. They also have no corner, which many people believe makes training easier.

The improvement over ReLU is known only from experiments, and it is usually small. In the GELU paper (Hendrycks and Gimpel, 2016), the test error on CIFAR-100 (small photos in 100 classes) was 20.74% with GELU and 21.77% with ReLU. On CIFAR-10 it was 7.89% against 8.16%. In the Transformer comparison below, neither GELU nor SiLU was better than ReLU at the end of training.

## Gated linear units and SwiGLU

Every block of a Transformer contains a small MLP, a linear layer, an activation function and a second linear layer. Many recent Transformers let the network *learn* the gate in this MLP. A **gated linear unit** (GLU) computes two linear maps of the input $$x$$ and multiplies the results entry by entry. The version called SwiGLU applies SiLU (Swish) to one of them:

$$
\mathrm{SwiGLU}(x) = W_2 \big( \mathrm{SiLU}(W_1 x) \odot W_3 x \big) .
$$

Here $$W_1$$ and $$W_3$$ are two weight matrices that turn $$x$$ into two vectors of the hidden width, $$\odot$$ multiplies these two vectors entry by entry, and $$W_2$$ brings the result back to the length of $$x$$.

In GELU, the gate is a fixed function of $$z$$, the same number that it multiplies. In SwiGLU, the gate $$\mathrm{SiLU}(W_1 x)$$ and the signal $$W_3 x$$ come from different weights, so the network can learn what opens the gate separately from what passes through it. With two hidden units, for example, a gate of $$(0, 2)$$ and a signal of $$(5, 3)$$ give $$(0 \cdot 5,\ 2 \cdot 3) = (0, 6)$$: the first signal is switched off. This gate is not limited to values between 0 and 1. SwiGLU is therefore more than an activation function. It is a small layer that multiplies learned features, which a layer with ReLU cannot do directly.

SwiGLU needs three matrices, and an ordinary MLP needs two. Let $$d$$ be the length of $$x$$. An ordinary Transformer MLP has hidden width $$4d$$. To keep the same number of parameters with three matrices, the hidden width is reduced by the factor $$\tfrac23$$, to $$\tfrac{2}{3} \cdot 4d = \tfrac{8}{3} d \approx 2.67d$$. The [[Transformer]] note does this count.

### Does the gate really help?

Shazeer (2020) trained the same Transformer for text with different MLPs. It had 12 layers in the part that reads the input (the encoder) and in the part that writes the output (the decoder). The MLPs with a gate got 2/3 of the hidden width, so every model had the same size and cost. The table shows the loss on text that was not used for training (held-out text). Lower is better. Bilinear, ReGLU and GEGLU have the same formula as SwiGLU, with another function in the place of SiLU:

| MLP type, same parameters and compute | Gate | Held-out loss |
|---|---|---|
| ReLU | none | 1.677 |
| GELU | none | 1.679 |
| Swish (SiLU) | none | 1.683 |
| Bilinear | $$W_1 x$$, no nonlinearity | 1.648 |
| ReGLU | $$\mathrm{ReLU}(W_1 x)$$ | 1.645 |
| SwiGLU | $$\mathrm{SiLU}(W_1 x)$$ | 1.636 |
| GEGLU | $$\mathrm{GELU}(W_1 x)$$ | 1.633 |

The smooth functions GELU and SiLU did not lower the loss compared with ReLU, and every gated version did. The bilinear version, a product of two linear maps with no other function, already lowered it from 1.677 to 1.648. That is 0.029 of the 0.044 that the best version, GEGLU, achieved. So most of the benefit seems to come from the *multiplication*, not from the exact curve in the gate.

An improvement of about 0.04 is small, but it is larger than the random differences between runs: in shorter runs repeated four times, the loss varied by 0.01 or less. An independent study by Narang et al. (2021) tested many proposed changes to the Transformer. Few of them helped, but SwiGLU and GEGLU did, and they did not make the model slower.

There is no generally accepted explanation. One possible reason is that a product lets one feature switch another on or off directly, while an MLP with ReLU needs several units to do the same. Shazeer's paper gives no explanation and jokingly credits "divine benevolence".

### What current models use

The models in this table are language models. The last column is the hidden width of the MLP divided by $$d$$, so 4 means $$4d$$.

| Model | MLP activation | Hidden width / $$d$$ |
|---|---|---|
| BERT-base (2018) | GELU | 4 |
| Llama 3.1 8B (2024) | SwiGLU | 3.5 |
| OLMo 2 7B (2024) | SwiGLU | 2.69 |
| Gemma 3 4B (2025) | GEGLU | 4 |
| Qwen3 8B (2025) | SwiGLU | 3 |

Most recent models agree on a gate: Stanford's course CS336 (2026) calls gated units the consensus and notes that most models since 2023 use SwiGLU, while the Gemma models use GEGLU. They do not agree on the width, and many use more than $$\tfrac83 d$$. Good models without a gate also exist. GPT-3 used plain GELU, and Nemotron-4 (2024) uses the square of ReLU, $$\max(0, z)^2$$.

ReLU has one advantage that the smooth functions lack: many of its outputs are exactly 0. In OPT, a language model with ReLU, over 90% of the outputs of the activation function are 0. Multiplying by 0 can be skipped, which saves 32% of the computation for each token, a piece of text of about one word (Mirzadeh et al., 2023). For negative inputs, SiLU and GELU give small numbers that are almost never exactly 0, so nothing can be skipped. This matters when a trained model must run on a small device such as a phone.

**In practice:** for a new Transformer, use SwiGLU or GEGLU with hidden width $$\tfrac83 d$$. For a small CNN (a network for images) or MLP, start with ReLU. Other choices, such as the learning rate, usually change the result more than the activation function does. When you continue training a model that somebody else has trained (fine-tuning), keep its activation function, because its weights were learned for that function.

## Output activations are a different question

Everything above is about **hidden** layers, where the goal is to let gradients through. The function after the **last** layer is chosen for a different reason: the output must have the form that the task needs, for example a probability. Each choice goes together with a loss ([[Loss Functions]]):

| task | output activation | loss |
|---|---|---|
| predict a number (regression) | none | squared error |
| one yes/no question, or several independent ones | sigmoid for each output | binary cross-entropy |
| one of $$K$$ classes | [[Softmax]] | cross-entropy |

In all three cases, the gradient of the loss with respect to the number that the last linear layer computes is the prediction minus the target, $$\hat y - y$$. (For the squared error this holds when the loss is written as $$\tfrac12 (\hat y - y)^2$$.) For the sigmoid and the softmax, this comes from a cancellation: the loss contains a logarithm, and its derivative cancels the small slope of the output function (derived in [[Logistic Regression]] and [[Softmax]]).

This is why a sigmoid causes no trouble at the output, although it is a poor choice in hidden layers. Suppose the target is 1 and the network computes $$z = -5$$, so it predicts $$\sigma(-5) \approx 0.007$$. The sigmoid is saturated there, with slope 0.0066. But the gradient is $$0.007 - 1 = -0.993$$, which is large, so the network can correct its mistake.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Compute the sigmoid's slope $$\sigma'(z)$$ at $$z = 0$$ and at $$z = \ln 3$$.</summary>

Use $$\sigma'(z) = \sigma(z)(1 - \sigma(z))$$. At $$z = 0$$, $$\sigma = 1/2$$ and the slope is $$1/2 \cdot 1/2 = 1/4$$, its maximum. At $$z = \ln 3$$, $$e^{-z} = 1/3$$, so $$\sigma = 1/(1 + 1/3) = 3/4$$ and the slope is $$3/4 \cdot 1/4 = 3/16 \approx 0.19$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After one very large gradient step, a third of the units in a ReLU layer output 0 on every training example. Why do they not recover on their own, and what would prevent this?</summary>

The output is 0 when $$z = w^\top x + b$$ is negative. If that is so for every training example, the slope of the ReLU is 0 for every example. All weights of the unit then get gradient 0, so gradient descent never changes them: the units are dead. A smaller learning rate makes such a large step less likely, and so does gradient clipping (shortening the gradient when it is longer than a chosen limit). Leaky ReLU, ELU, GELU or SiLU would still give these units some gradient for negative $$z$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A Transformer whose vectors have length $$d = 768$$ has a ReLU MLP of hidden width $$4d$$. What hidden width keeps the parameter count the same if you switch to SwiGLU? (Ignore the biases.)</summary>

The ReLU MLP has one matrix from $$d$$ to $$4d$$ numbers and one back, each with $$4d^2$$ weights, so $$8d^2$$ together. Call the new hidden width $$m$$. SwiGLU has three matrices with $$d \cdot m$$ weights each, $$3dm$$ together. Setting $$3dm = 8d^2$$ gives $$m = 8d/3 = 8 \cdot 768 / 3 = 2048$$.

</details>

## Learn more

- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 1", section on commonly used activation functions.
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 6 (Deep Feedforward Networks), section on hidden units.
- [Dive into Deep Learning](https://d2l.ai/): Multilayer Perceptrons chapter, activation functions with plots of their derivatives.
- [Shazeer, GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202): five pages, the source of the comparison table.
- [Narang et al., Do Transformer Modifications Transfer Across Implementations and Applications?](https://arxiv.org/abs/2102.11972): an independent check of which architecture changes really help.
- [Stanford CS336](https://cs336.stanford.edu/), lecture 3 on architectures: what recent language models use, and the evidence for each choice.
- [Mirzadeh et al., ReLU Strikes Back](https://arxiv.org/abs/2310.04564): the case for ReLU when inference cost matters.
