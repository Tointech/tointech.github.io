---
title: Initialization and Normalization
updated: 2027-01-02
order: 4
tags: [deep-learning]
aliases: [Layer Normalization, Batch Normalization]
---
> **Why it matters.** In a deep network, every layer multiplies the numbers it receives by its weights. After many layers the numbers can become extremely large or extremely small, and then the network cannot be trained. Two tools prevent this. **Initialization** chooses the size of the random starting weights, so that the numbers have a good size before the first training step. **Normalization layers** (BatchNorm, LayerNorm, RMSNorm) rescale the numbers during the whole training. Most image networks with 50 or more layers use such layers, and so does every block of a [[Transformer]], the network behind today's language models.

**Builds on:** [[Expectation and Variance]] · [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]]<br>**Leads to:** [[Residual Connections]] · [[Dropout]] · [[CNN]] · [[Transformer]] · [[Debugging Training]]
{: .nb-path}

## Signals that explode or vanish with depth
Build a network with 10 layers of 512 units each and the ReLU activation. Draw every weight at random from a normal distribution with mean 0 and variance $$\sigma^2$$. As inputs, take random numbers with mean 0 and variance 1. Then look at the pre-activations, the numbers each layer computes before the ReLU. Figure 1 shows how they are distributed in layers 1, 5 and 10, for three values of $$\sigma^2$$. Each value is twice the one before.

<figure class="nb-fig">
<svg viewBox="0 0 600 330" width="600" role="img" aria-label="Histograms of pre-activations at layers 1, 5 and 10 of a 512-wide ReLU network for three initialization scales">
<text class="tb tc" x="185" y="28">layer 1</text>
<text class="tb tc" x="347" y="28">layer 5</text>
<text class="tb tc" x="509" y="28">layer 10</text>
<text class="t" x="4" y="71">σ² = 1/n</text>
<text class="ts" x="4" y="87">(too small)</text>
<line class="ax" x1="110" y1="110" x2="260" y2="110"/>
<path class="f1" fill-opacity="0.6" d="M110,110V110H116V110H122V110H129V109H135V109H141V107H148V104H154V100H160V94H166V88H172V83H179V79H185V80H191V83H198V88H204V94H210V100H216V104H222V107H229V109H235V109H241V110H248V110H254V110H260V110Z"/>
<text class="ts" x="258" y="50" text-anchor="end">std 1</text>
<line class="ax" x1="272" y1="110" x2="422" y2="110"/>
<path class="f1" fill-opacity="0.6" d="M272,110V110H278V110H284V110H291V110H297V110H303V110H310V110H316V110H322V110H328V109H334V89H341V40H347V40H353V92H360V109H366V110H372V110H378V110H384V110H391V110H397V110H403V110H410V110H416V110H422V110Z"/>
<text class="ts" x="420" y="50" text-anchor="end">std 0.25</text>
<line class="ax" x1="434" y1="110" x2="584" y2="110"/>
<path class="f1" fill-opacity="0.6" d="M434,110V110H440V110H446V110H453V110H459V110H465V110H472V110H478V110H484V110H490V110H496V110H503V40H509V40H515V110H522V110H528V110H534V110H540V110H546V110H553V110H559V110H565V110H572V110H578V110H584V110Z"/>
<text class="ts" x="582" y="50" text-anchor="end">std 0.034</text>
<text class="t" x="4" y="171">σ² = 2/n</text>
<text class="ts" x="4" y="187">(He)</text>
<line class="ax" x1="110" y1="210" x2="260" y2="210"/>
<path class="f3" fill-opacity="0.6" d="M110,210V209H116V209H122V208H129V207H135V205H141V203H148V201H154V198H160V194H166V192H172V189H179V188H185V188H191V189H198V192H204V194H210V198H216V200H222V203H229V205H235V207H241V208H248V209H254V209H260V210Z"/>
<text class="ts" x="258" y="150" text-anchor="end">std 1.4</text>
<line class="ax" x1="272" y1="210" x2="422" y2="210"/>
<path class="f3" fill-opacity="0.6" d="M272,210V209H278V209H284V208H291V207H297V206H303V204H310V202H316V199H322V196H328V193H334V190H341V188H347V188H353V189H360V191H366V194H372V197H378V200H384V203H391V205H397V206H403V208H410V209H416V209H422V210Z"/>
<text class="ts" x="420" y="150" text-anchor="end">std 1.5</text>
<line class="ax" x1="434" y1="210" x2="584" y2="210"/>
<path class="f3" fill-opacity="0.6" d="M434,210V210H440V209H446V209H453V207H459V205H465V203H472V200H478V198H484V195H490V192H496V190H503V187H509V187H515V188H522V191H528V194H534V198H540V201H546V204H553V206H559V207H565V208H572V209H578V209H584V210Z"/>
<text class="ts" x="582" y="150" text-anchor="end">std 1.4</text>
<text class="t" x="4" y="271">σ² = 4/n</text>
<text class="ts" x="4" y="287">(too large)</text>
<line class="ax" x1="110" y1="310" x2="260" y2="310"/>
<path class="f2" fill-opacity="0.6" d="M110,310V308H116V307H122V306H129V304H135V303H141V301H148V300H154V298H160V297H166V296H172V295H179V294H185V294H191V295H198V296H204V297H210V298H216V300H222V301H229V303H235V304H241V306H248V307H254V308H260V310Z"/>
<text class="ts" x="258" y="250" text-anchor="end">std 2</text>
<line class="ax" x1="272" y1="310" x2="422" y2="310"/>
<path class="f2" fill-opacity="0.6" d="M272,310V307H278V306H284V306H291V306H297V306H303V306H310V306H316V306H322V306H328V306H334V306H341V306H347V306H353V306H360V306H366V306H372V306H378V306H384V306H391V306H397V306H403V306H410V306H416V307H422V310Z"/>
<text class="ts" x="420" y="250" text-anchor="end">std 8</text>
<line class="ax" x1="434" y1="310" x2="584" y2="310"/>
<path class="f2" fill-opacity="0.6" d="M434,310V309H440V309H446V309H453V309H459V309H465V309H472V309H478V309H484V309H490V309H496V309H503V309H509V309H515V309H522V309H528V309H534V309H540V309H546V309H553V309H559V309H565V309H572V309H578V309H584V310Z"/>
<text class="ts" x="582" y="250" text-anchor="end">std 38</text>
<text class="ts tc" x="347.0" y="324">each panel: pre-activation value from −4 to 4 (same axis everywhere)</text>
</svg>
<figcaption>Figure 1. Pre-activations of a 512-wide, 10-layer ReLU network with Gaussian weights of variance σ², given at the left of each row (n = 512; one simulation, 2,000 inputs; every panel has the same horizontal axis, −4 to 4). "std" is the standard deviation, the typical distance from the mean 0. The tallest spike is cut off at the top. He initialization is σ² = 2/n.</figcaption>
</figure>

With $$\sigma^2 = 1/n$$, every layer halves the variance. In layer 10 all values lie close to 0, with a standard deviation of only 0.034. With $$\sigma^2 = 4/n$$, every layer doubles the variance. In layer 10 the standard deviation is about 38, and almost every value lies outside the range from −4 to 4 that the figure shows. Only with $$\sigma^2 = 2/n$$ does the distribution stay about the same in every layer.

The gradients have the same problem, because the backward pass multiplies by the same weight matrices (transposed). If the numbers in a network shrink towards 0, the gradients for its first layers do too, and these layers do not learn. If the numbers grow too large, the computer can no longer store them and writes "infinity" (inf) or "not a number" (NaN), and training stops working. The rest of this note explains how initialization and normalization prevent both.

Figure 2 shows the forward and the backward pass for a deeper network: 50 layers of 100 ReLU units. Each line belongs to one weight variance $$\sigma^2$$. In the forward pass (left), every layer multiplies the variance by the same factor. On a logarithmic axis, where equal steps mean equal factors, this gives a straight line. In the backward pass (right), the gradient starts at layer 50 and continues in the same direction. When it reaches the first layers, its typical size is too large or too small by a factor of more than $$10^{7}$$, except for $$\sigma^2 = 2/100 = 0.02$$, the He value.

<figure class="nb-fig">
<img src="/assets/img/notebook/normalization-variance-forward-backward.png" alt="Two plots on a log vertical axis from 10 to the minus 100 to 10 to the 100, horizontal axis layer 0 to 50. Left, forward pass: variance of the hidden units as straight arrows from layer 0 to 50 for weight variances 1.0, 0.1, 0.02, 0.01 and 0.001; larger variances rise, smaller ones fall, 0.02 stays flat. Right, backward pass: gradient variance as arrows running from layer 50 back to layer 0, each continuing the trend of its forward line, with 0.02 again flat." width="620" loading="lazy">
<figcaption>Figure 2. A 50-layer ReLU network with 100 units per layer and weights of variance σ² from 0.001 to 1.0 (log vertical axes). (a) Variance of the activations along the forward pass. (b) Variance of the gradients along the backward pass (solid arrows, from layer 50 back to layer 0; the dashed lines repeat the forward pass). Only σ² = 0.02 = 2/n, He initialization, keeps both flat. The axes say variance, but the values drawn are its square root, the standard deviation: with σ² = 1 each layer multiplies the variance by nσ²/2 = 50, which makes 50⁵⁰ ≈ 10⁸⁵ at layer 50, while the line ends near 10⁴².
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 7.7. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Variance bookkeeping for one layer
Why does every layer change the variance by the same factor? Take one linear layer $$z = W h$$ with $$n$$ inputs $$h_1, \dots, h_n$$. The weights $$W_{ij}$$ are drawn independently of each other and of the inputs, with mean 0 and variance $$\sigma_w^2$$ (the $$w$$ stands for weights). One output is a sum of $$n$$ terms:

$$
z_i = \sum_{j=1}^{n} W_{ij} h_j .
$$

We need two facts about the mean $$\mathbb{E}$$. The mean of a product of independent numbers is the product of their means. And the variance of a number with mean 0 is the mean of its square. Each term has mean $$\mathbb{E}[W_{ij}] \, \mathbb{E}[h_j] = 0$$, because the weight has mean 0. So its variance is

$$
\mathrm{Var}(W_{ij} h_j) = \mathbb{E}[W_{ij}^2 h_j^2] = \mathbb{E}[W_{ij}^2] \, \mathbb{E}[h_j^2] = \sigma_w^2 \, \mathbb{E}[h_j^2] .
$$

Each term has its own weight, drawn independently with mean 0, so the terms are uncorrelated and their variances add up ([[Expectation and Variance]]). There are $$n$$ equal terms:

$$
\mathrm{Var}(z_i) = n \, \sigma_w^2 \, \mathbb{E}[h_j^2] .
$$

So the variance of an output is the number of inputs $$n$$ (called the **fan-in**), times the variance of the weights, times the average square of the inputs. The inputs $$h$$ come from the layer before: $$h = \phi(z_{\text{prev}})$$, where $$z_{\text{prev}}$$ are the pre-activations of that layer. So the last factor depends on the activation function $$\phi$$:

- **tanh.** Near 0, $$\tanh(z) \approx z$$: for example, $$\tanh(0.1) \approx 0.0997$$. So $$h \approx z_{\text{prev}}$$ and $$\mathbb{E}[h^2] \approx \mathrm{Var}(z_{\text{prev}})$$. Each layer multiplies the variance by $$n \sigma_w^2$$.
- **ReLU.** Positive and negative values of $$z_{\text{prev}}$$ are equally likely, and ReLU replaces the negative ones by 0. Half of the sum of squares is lost: $$\mathbb{E}[h^2] = \tfrac12 \mathrm{Var}(z_{\text{prev}})$$. Each layer multiplies the variance by $$n \sigma_w^2 / 2$$.

Now compare with Figure 1, where the activation is ReLU. With $$\sigma_w^2 = 1/n$$ the variance is multiplied by $$1/2$$ in each layer, and the standard deviation by $$\sqrt{1/2} \approx 0.707$$. In layer 1 it is 1. Layer 10 comes nine layers later, so we expect $$0.707^9 \approx 0.044$$. The simulation gave 0.034, which is close for a single random network. With $$\sigma_w^2 = 4/n$$ the variance is multiplied by 2 and the standard deviation by $$\sqrt2 \approx 1.414$$. From 2 in layer 1 we expect $$2 \cdot 1.414^9 \approx 45$$, and the simulation gave 38.

## Xavier and He initialization
To keep the variance constant, the factor must be 1. For tanh, $$n \sigma_w^2 = 1$$ gives $$\sigma_w^2 = 1/n$$. For ReLU, $$n \sigma_w^2 / 2 = 1$$ gives $$\sigma_w^2 = 2/n$$. These are the two standard choices, named after the authors of the papers (Xavier Glorot and Kaiming He). We now write $$n_{\text{in}}$$ for the number of inputs:

$$
\text{Xavier/Glorot (tanh):} \quad \sigma_w^2 = \frac{1}{n_{\text{in}}}, \qquad \text{He/Kaiming (ReLU):} \quad \sigma_w^2 = \frac{2}{n_{\text{in}}} .
$$

These choices keep the numbers in the *forward* pass at the same size. The gradients in the **backward** pass give a second condition:

1. Let $$g = \partial L / \partial z$$ be the gradient that arrives at the outputs of the layer. The gradient for its inputs is $$W^\top g$$ ([[Backpropagation]]). Each entry of it is a sum over the $$n_{\text{out}}$$ outputs of the layer. In the forward pass, each entry of $$z$$ was a sum over the $$n_{\text{in}}$$ inputs.
2. So the same calculation with $$n_{\text{out}}$$ in the place of $$n_{\text{in}}$$ shows that each layer multiplies the variance of the gradient by $$n_{\text{out}} \sigma_w^2$$. For ReLU there is again a factor $$\tfrac12$$, because its slope is 0 for half of the units.
3. For tanh, the forward pass needs $$\sigma_w^2 = 1/n_{\text{in}}$$ and the backward pass needs $$\sigma_w^2 = 1/n_{\text{out}}$$. When the two numbers differ, one layer cannot satisfy both.

Take a tanh layer with 400 inputs and 100 outputs. The forward pass needs $$\sigma_w^2 = 1/400 = 0.0025$$ and the backward pass needs $$1/100 = 0.01$$. Glorot and Bengio proposed a value in between: put the average of the two numbers, $$(400 + 100)/2 = 250$$, in the place of $$n$$. This gives $$\sigma_w^2 = 1/250 = 0.004$$, or in general $$\sigma_w^2 = 2/(n_{\text{in}} + n_{\text{out}})$$. This is what "Xavier initialization" means in most libraries.

He et al. showed that for ReLU networks it is enough to satisfy one of the two conditions. Take $$\sigma_w^2 = 2/n_{\text{in}}$$. Each layer then multiplies the variance of the gradient by $$\tfrac12 n_{\text{out}} \sigma_w^2 = n_{\text{out}} / n_{\text{in}}$$, its number of outputs divided by its number of inputs. The outputs of one layer are the inputs of the next, so most of these numbers cancel. For two layers that go from 400 to 100 to 200 units, the product is $$\tfrac{100}{400} \cdot \tfrac{200}{100} = \tfrac{200}{400}$$. Only the last width divided by the first is left. This number does not grow or shrink with the number of layers, so the gradient neither explodes nor vanishes.

Three practical points:

- **The shape of the distribution does not matter**, only its variance. Instead of a normal distribution you can draw the weights uniformly from an interval $$[-a, a]$$. This has variance $$a^2/3$$, and setting $$a^2/3 = 2/n_{\text{in}}$$ gives $$a = \sqrt{6 / n_{\text{in}}}$$ (He-uniform).
- **Convolutions**, the layers used for images, compute each output from a small square of $$k \times k$$ pixels. At each pixel there are $$C_{\text{in}}$$ numbers, called channels (for example red, green and blue). So each output has $$k^2 C_{\text{in}}$$ inputs, and that is the fan-in ([[CNN]]).
- **The default of a library can be different.** PyTorch's `nn.Linear` draws its weights uniformly with $$a = 1/\sqrt{n_{\text{in}}}$$, so $$\sigma_w^2 = a^2/3 = 1/(3 n_{\text{in}})$$. Each ReLU layer then multiplies the variance by $$\tfrac12 n_{\text{in}} \sigma_w^2 = 1/6$$ instead of 1. With normalization layers this does no harm, because they rescale the numbers anyway. In a deep network without them, call `nn.init.kaiming_normal_(layer.weight)` yourself.

**Biases** usually start at 0. **Weights** must not all start at 0, or at any other common value. Every unit in a layer would then compute the same number and receive the same gradient. After every update they would still be equal, and 512 units would do the work of one. Random starting weights make the units different from each other.

### Initialization in Transformers
Large language models often draw all weights with one small standard deviation, whatever the number of inputs. GPT-2, for example, uses 0.02. This works because normalization layers rescale the numbers before each part of the network reads them. But the number of layers still has to be taken into account.

Transformers are [[Residual Connections|residual]] networks, the topic of the next note. In such a network, a group of layers (a **branch**) does not replace the vector it receives. It *adds* its output to it. So one vector runs through the whole network, called the **residual stream**, and every branch adds something to it. A Transformer block has two branches, called attention and MLP, so 12 blocks have 24 branches. If each branch adds an independent output with variance 1, the variance of the stream grows by 24.

GPT-2 corrects for this. With $$N$$ branches, it multiplies the weights of the last linear layer in each branch by $$1/\sqrt{N}$$ at the start. This divides the variance of each output by $$N$$. All $$N$$ branches together then add a variance of about $$N \cdot \tfrac1N = 1$$, whatever the depth.

For ResNets, the residual networks used for images, there is a related method. A normalization layer at the end of each branch multiplies the output by a learned number $$\gamma$$ (explained below), and $$\gamma$$ starts at 0. Every branch then adds 0 at first, so every block starts by passing its input on unchanged.

How the starting weights and the learning rate should change when a network gets *wider* is studied by a method called μP ([[Hyperparameter Tuning]]).

## Batch normalization
Initialization only sets the scale before the first step. Training then changes the weights, so the numbers that each layer receives become larger or smaller over time. **Batch normalization** (BatchNorm; Ioffe and Szegedy, 2015) brings them back to a fixed scale in every training step.

It works on one feature at a time, that is, on the output of one hidden unit. Let $$x_1, \dots, x_B$$ be the values of this feature for the $$B$$ examples in the mini-batch. (In a convolution a feature is one channel, and its values at all positions of the image are used together.) BatchNorm computes their mean $$\mu$$ and variance $$\sigma^2$$,

$$
\mu = \frac{1}{B} \sum_{b=1}^{B} x_b, \qquad \sigma^2 = \frac{1}{B} \sum_{b=1}^{B} (x_b - \mu)^2 ,
$$

then subtracts the mean and divides by the standard deviation, and finally multiplies by a number $$\gamma$$ and adds a number $$\beta$$:

$$
\hat{x}_b = \frac{x_b - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y_b = \gamma \, \hat{x}_b + \beta .
$$

The small number $$\epsilon$$ (about $$10^{-5}$$) avoids a division by 0 when all values are equal. The values $$\hat{x}_b$$ have mean 0 and variance 1. The numbers $$\gamma$$ and $$\beta$$ are learned, one pair for each feature, and the output $$y_b$$ has mean $$\beta$$ and standard deviation $$\gamma$$.

Why normalize first and then rescale again? Mean 0 and variance 1 are not always what the next layer needs. With $$\gamma$$ and $$\beta$$ the network can learn any other scale, and with $$\gamma = \sigma$$ and $$\beta = \mu$$ it even gets the original values back. So the layer does not limit what the network can compute. But the scale of the feature now depends only on these two numbers, and no longer on the weights of all the layers before it.

**By hand.** Suppose one feature has the values $$(2, 4, 6, 8)$$ for a batch of 4 examples.

1. The mean is $$\mu = 20/4 = 5$$.
2. The distances from the mean are $$(-3, -1, 1, 3)$$, so the variance is $$\sigma^2 = (9 + 1 + 1 + 9)/4 = 5$$ and $$\sigma = \sqrt5 \approx 2.236$$.
3. Dividing the distances by 2.236 gives $$\hat{x} = (-1.342, -0.447, 0.447, 1.342)$$.
4. Suppose the layer has learned $$\gamma = 2$$ and $$\beta = 1$$. The output $$2\hat{x} + 1$$ is $$(-1.683, 0.106, 1.894, 3.683)$$, with mean 1 and standard deviation 2.

### Training versus evaluation
When the trained network is used, there may be only one example, and its prediction should not depend on which other examples are processed with it. So BatchNorm needs a $$\mu$$ and a $$\sigma^2$$ that do not come from the current batch. During training it keeps a **running average** of both. In PyTorch, each step replaces the old average by 0.9 times the old average plus 0.1 times the value of the current batch. If the average is 5 and the new batch has mean 7, the new average is $$0.9 \cdot 5 + 0.1 \cdot 7 = 5.2$$. At evaluation these averages are used and no longer changed.

The layer therefore does two different things, and you must tell the model which one you want: `model.train()` or `model.eval()` in PyTorch. Forgetting `model.eval()` is a common mistake. The prediction for an example then changes with the other examples in the batch.

The dependence on the batch also causes other problems:

- **Small batches.** Large images fill the GPU memory, so a batch may hold only 2 to 8 of them. This is common when a network must find objects in an image or label every pixel (segmentation). A mean over so few images changes a lot from batch to batch, and accuracy drops.
- **Several GPUs.** Each GPU sees only its own part of the batch and computes its own mean, unless the GPUs exchange their values in every step.
- **Examples influence each other.** In some tasks the network can use this to cheat. In [[Contrastive Learning]], for example, it must find the matching partner of an example in the batch, and the shared mean can give the answer away.
- **Texts of different length.** It is not clear which positions of which texts should be averaged together.

### Why it helps
The authors wanted to reduce what they called "internal covariate shift": the inputs of each layer change during training, because the layers before it change. Later experiments raised doubts that this is the real reason. Another explanation that is often cited is that BatchNorm makes the loss change more evenly when the weights change, so larger steps are safe. There is no final answer, but one effect can be derived.

**The scale of the weights no longer matters.** Take a layer that computes $$W h$$ and is followed by BatchNorm, written $$\mathrm{BN}$$. If all weights are doubled, the values $$W h$$, their mean and their standard deviation all double. The division by the standard deviation then removes the 2 again. The same holds for any factor $$a > 0$$:

$$
\mathrm{BN}(a W h) = \frac{a W h - a \mu}{a \sigma} = \mathrm{BN}(W h)
$$

(ignoring $$\epsilon$$, and with $$\gamma$$ and $$\beta$$ unchanged). So think of all the weights in $$W$$ as one long arrow. Only its *direction* affects the output, and its length $$\lVert W \rVert$$ does not.

**What this does to a training step.** Gradient descent changes $$W$$ by the learning rate $$\eta$$ times the gradient.

1. Making $$W$$ longer or shorter does not change the loss. The gradient shows only changes that affect the loss, so it is perpendicular to $$W$$. A step turns the arrow.
2. Now let the arrow be twice as long. A sideways step of the same length turns it by only half the angle, so it changes the loss only half as much. This means that the gradient is half as large. In general it is proportional to $$1/\lVert W \rVert$$.
3. So with an arrow of double length, two things happen together: the step is half as long, because the gradient is halved, and a step of a given length turns the arrow half as far. Together the arrow turns only a quarter as far. In general, the *effective* step size is $$\eta / \lVert W \rVert^2$$.

Suppose the learning rate is too high. The sideways steps make the arrow longer, and a longer arrow turns less in each step. So the training slows itself down. This is one reason why networks with BatchNorm can be trained with high learning rates.

It also changes what weight decay does. Weight decay makes all weights a little smaller in each step, usually to keep the network simple ([[Regularization]]). Before a BatchNorm layer, smaller weights do not change the output at all. But they make $$\lVert W \rVert$$ smaller, and so they make the effective step size *larger*.

## Layer normalization
**Layer normalization** (LayerNorm; Ba, Kiros and Hinton, 2016) uses the same formula but averages over other numbers. BatchNorm takes one feature and averages over the examples in the batch. LayerNorm takes **one** example and averages over its $$d$$ features. In a Transformer, a text is split into **tokens**, pieces of about one word, and each token is a vector $$x$$ of $$d$$ numbers. Each of these vectors is normalized separately:

$$
\mu = \frac{1}{d} \sum_{i=1}^{d} x_i, \qquad \sigma^2 = \frac{1}{d} \sum_{i=1}^{d} (x_i - \mu)^2, \qquad \mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta ,
$$

where $$\gamma$$ and $$\beta$$ are learned vectors with $$d$$ entries each, and $$\odot$$ multiplies entry by entry. No other example is involved. So the computation is the same in training and evaluation, it works with a batch of size 1, and texts can have any length, because each token is handled on its own. This is why [[RNN|recurrent networks]] and the [[Transformer]], which work on sequences, use LayerNorm.

**By hand.** $$x = (1, 2, 3, 6)$$, with $$\gamma = 1$$, $$\beta = 0$$ and $$\epsilon \approx 0$$:

1. Mean: $$\mu = 12/4 = 3$$.
2. Deviations: $$(-2, -1, 0, 3)$$; squares $$(4, 1, 0, 9)$$; variance $$\sigma^2 = 14/4 = 3.5$$.
3. Standard deviation $$\sigma = \sqrt{3.5} = 1.871$$.
4. Output: $$(-2, -1, 0, 3)/1.871 = (-1.069, -0.535, 0, 1.604)$$.

For $$10x = (10, 20, 30, 60)$$ the mean, the deviations and $$\sigma$$ are all 10 times larger, and the output is the same. Adding 100 to every entry does not change the output either, because the mean also goes up by 100. LayerNorm keeps only how the entries lie relative to each other.

### RMSNorm
**RMSNorm** is a simpler version. It does not subtract the mean and has no $$\beta$$. It divides $$x$$ by its root mean square (RMS): square all entries, take the mean, and take the square root.

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} .
$$

For $$x = (1, 2, 3, 6)$$: the mean square is $$(1 + 4 + 9 + 36)/4 = 12.5$$ and the RMS is $$\sqrt{12.5} \approx 3.536$$. With $$\gamma = 1$$ the output is $$x/3.536 = (0.283, 0.566, 0.849, 1.697)$$. All entries are still positive, because no mean was subtracted. Only the scale is fixed. In practice, subtracting the mean brings little benefit, and without it each call needs one sum over the $$d$$ entries less. The Llama models and most current large language models (LLMs) use RMSNorm.

### Which axes each method uses
The methods differ mainly in which numbers are averaged together. For images, a layer outputs one number for each image in the batch, each channel and each position in the image. For texts, it is one number for each text in the batch, each token and each feature. A new method in the table is GroupNorm, which divides the channels of one image into groups and normalizes each group separately.

| method | averages over | depends on batch | typical use |
|---|---|---|---|
| BatchNorm | all images in the batch and all positions, for one channel | yes | image networks (CNNs) with large batches |
| LayerNorm | all features of one example (of one token) | no | Transformers, RNNs |
| GroupNorm | one group of channels and all positions, for one image | no | CNNs with small batches, networks that generate images |
| RMSNorm | all features of one token, without subtracting a mean | no | current LLMs |

Figure 3 draws these choices. Each cube holds all the numbers that a layer outputs, arranged by batch index, channel and position. The coloured cells are averaged together and give one mean and one variance.

<figure class="nb-fig">
<img src="/assets/img/notebook/normalization-batch-layer-group-norm.png" alt="Five cubes of grey cells with axes labelled position, channel and batch index, each with a different block shaded orange. BatchNorm: one channel across all batch members and positions. GhostNorm: one channel across part of the batch. LayerNorm: all channels and positions of one batch member. GroupNorm: a group of channels for one batch member. InstanceNorm: one channel of one batch member." width="640" loading="lazy">
<figcaption>Figure 3. Which entries share one mean and one variance. (a) BatchNorm: one channel, across the whole batch and all positions. (b) GhostNorm: the same, but over only a part of the batch. (c) LayerNorm: one example, across all channels and positions (a Transformer normalizes each position, that is each token, on its own, so there only the channels of one position are used together). (d) GroupNorm: one example, a group of channels. (e) InstanceNorm: one example, one channel. Only (a) and (b) mix different examples, which is why they behave differently at training and evaluation time.
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.14 (adapted there from Wu and He, 2018). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## The gradient through a normalization layer
Normalization also changes the backward pass. We saw above that two kinds of change to the input $$x$$ have no effect on the output of LayerNorm: adding the same number to every entry, and stretching all distances from the mean by the same factor. They do not change the loss, so the gradient should contain neither of them. The formula below shows that this is so.

Let $$\hat{x} = (x - \mu)/\sigma$$ be the normalized vector with $$d$$ entries, and let $$g = \partial L / \partial \hat{x}$$ be the gradient that arrives from the later layers. We want the gradient for $$x$$. Both $$\mu$$ and $$\sigma$$ depend on every entry of $$x$$, and the chain rule through both of them gives

$$
\frac{\partial L}{\partial x} = \frac{1}{\sigma} \Big( g - \mathrm{mean}(g) \, \mathbf{1} - \mathrm{mean}(g \odot \hat{x}) \, \hat{x} \Big) .
$$

Here $$\mathrm{mean}(\cdot)$$ is the average of the entries of a vector, $$\mathbf{1}$$ is the vector $$(1, 1, \dots, 1)$$ and $$\odot$$ multiplies entry by entry. Read it term by term:

- Subtracting $$\mathrm{mean}(g)$$ from every entry removes the part that would shift all entries of $$x$$ together.
- Subtracting the multiple of $$\hat{x}$$ removes the part that would stretch $$x$$ around its mean.
- The factor $$1/\sigma$$ is the slope of the division by $$\sigma$$. If the input is 10 times larger, $$\sigma$$ is too, and the gradient is 10 times smaller.

**By hand.** Take $$x = (1, 1, 3, 3)$$, so $$\mu = 2$$, $$\sigma = 1$$ and $$\hat{x} = (-1, -1, 1, 1)$$. Let the incoming gradient be $$g = (1, 0, 0, 3)$$.

1. $$\mathrm{mean}(g) = 4/4 = 1$$. Subtracting it leaves $$(0, -1, -1, 2)$$.
2. $$\mathrm{mean}(g \odot \hat{x}) = (-1 + 0 + 0 + 3)/4 = 0.5$$. Subtracting $$0.5 \, \hat{x} = (-0.5, -0.5, 0.5, 0.5)$$ leaves $$(0.5, -0.5, -1.5, 1.5)$$.
3. Dividing by $$\sigma = 1$$ changes nothing, so this is the gradient for $$x$$.

Its entries sum to 0, so it does not shift $$x$$, and its dot product with $$\hat{x}$$ is $$-0.5 + 0.5 - 1.5 + 1.5 = 0$$, so it does not stretch $$x$$. The factor $$1/\sigma$$ has a useful effect in a deep network. A layer with weights that are too large produces a large $$\sigma$$, and dividing by this $$\sigma$$ makes up for the large weights in the backward pass too.

## Where the normalization goes
In an image network, the usual order is convolution, BatchNorm, ReLU.

In a Transformer, the question is where to normalize relative to the residual stream, the vector to which each branch adds its output:

- **After the addition (post-norm).** The original Transformer normalizes the whole stream after each branch has been added.
- **Before the branch (pre-norm).** Most models since GPT-2 normalize only the copy that the branch reads. The stream itself is never rescaled, so numbers and gradients can pass through it unchanged, and deep networks train more reliably.
- **At the output of the branch.** Some recent models normalize the output of each branch before it is added, either in addition to pre-norm (Gemma 2 and 3) or instead of it (OLMo 2). The stream is not rescaled here either.

The next note, [[Residual Connections]], explains why an unchanged stream matters, and the [[Transformer]] note compares post-norm and pre-norm.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Apply LayerNorm (with $$\gamma = 1$$, $$\beta = 0$$, $$\epsilon \approx 0$$) and then RMSNorm (with $$\gamma = 1$$) to $$x = (1, 1, 3, 3)$$.</summary>

LayerNorm: the mean is $$8/4 = 2$$, the deviations are $$(-1, -1, 1, 1)$$ and the variance is $$4/4 = 1$$, so the output is $$(-1, -1, 1, 1)$$. RMSNorm: the mean square is $$(1 + 1 + 9 + 9)/4 = 5$$ and the RMS is $$\sqrt{5} \approx 2.236$$, so the output is $$x/2.236 = (0.447, 0.447, 1.342, 1.342)$$. RMSNorm does not subtract the mean, so all entries stay positive.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A $$3 \times 3$$ convolution with 64 input channels is followed by a ReLU. What weight standard deviation does He initialization give?</summary>

Each output reads a $$3 \times 3$$ square with 64 numbers at each pixel, so the fan-in is $$k^2 C_{\text{in}} = 9 \cdot 64 = 576$$. He initialization gives the variance $$\sigma_w^2 = 2/576 = 1/288$$, so the standard deviation is $$\sigma_w = \sqrt{1/288} \approx 0.059$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train a network that labels every pixel of large images (segmentation), and only 2 images fit in GPU memory per step. Which normalization would you choose, and why not BatchNorm?</summary>

GroupNorm (or LayerNorm), because it computes the mean and the variance within each image, so the batch size does not matter. BatchNorm would compute them from only two images. They would change a lot from batch to batch, and accuracy would drop (see [Which axes each method uses](#which-axes-each-method-uses)).

</details>

## Learn more
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 2: Setting up the Data and the Loss", sections on weight initialization and batch normalization.
- [Dive into Deep Learning](https://d2l.ai/): the sections "Numerical Stability and Initialization" and "Normalization Layers".
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): ch. 7 (Gradients and initialization) and ch. 11 (Residual networks, including batch normalization).
