---
title: Initialization and Normalization
updated: 2027-01-01
order: 4
tags: [deep-learning]
aliases: [Layer Normalization, Batch Normalization]
---
> **Why it matters.** A deep network trains only if signals and gradients keep a sensible scale as they pass through many layers. Careful weight initialization sets that scale at step 0; normalization layers (BatchNorm, LayerNorm, RMSNorm) keep it there during training. Together they are why a 50-layer CNN or a 100-layer [[Transformer]] trains at all, and a LayerNorm or RMSNorm sits in every Transformer block.

**Builds on:** [[Expectation and Variance]] · [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]]<br>**Leads to:** [[Residual Connections]] · [[Dropout]] · [[CNN]] · [[Transformer]] · [[Debugging Training]]
{: .nb-path}

## Signals that explode or vanish with depth
Build a ReLU network of width 512 and depth 10, fill the weights with zero-mean Gaussian noise, and feed it standard-normal inputs. Then look at the pre-activations of layers 1, 5 and 10. Figure 1 does this for three weight scales that differ only by a factor of 2 in variance.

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
<figcaption>Figure 1. Pre-activations of a 512-wide, 10-layer ReLU network with Gaussian weights of variance σ², given at the left of each row (n = 512; one simulation, 2,000 inputs; every panel has the same horizontal axis, −4 to 4). The tallest spike is clipped at the top. He initialization is σ² = 2/n.</figcaption>
</figure>

With the small scale, every layer halves the variance: by layer 10 all values sit in a spike at 0 (standard deviation 0.03). With the large scale, every layer doubles it: by layer 10 the standard deviation is about 38 and almost every value is off the chart. Only the middle scale keeps the distribution the same at every depth.

The gradients behave the same way, because the backward pass multiplies by the same weight matrices (transposed). A network whose activations vanish also has vanishing gradients in its early layers, and one whose activations explode produces infs and NaNs. Neither trains. The rest of this note is about the two tools that prevent this: choosing the weight scale at the start (**initialization**) and re-standardizing activations during training (**normalization**).

Figure 2 shows both passes for a deeper, narrower network (50 layers of 100 ReLU units, weight variance $$\sigma^2$$ fixed in advance). The forward variance changes by the same factor at every layer, so it moves in a straight line on a log scale. The backward pass then carries the trend on in the same direction: gradients reaching the first layers are tens of orders of magnitude off unless $$\sigma^2 = 2/100 = 0.02$$, the He value.

<figure class="nb-fig">
<img src="/assets/img/notebook/normalization-variance-forward-backward.png" alt="Two plots on a log vertical axis from 10 to the minus 100 to 10 to the 100, horizontal axis layer 0 to 50. Left, forward pass: variance of the hidden units as straight arrows from layer 0 to 50 for weight variances 1.0, 0.1, 0.02, 0.01 and 0.001; larger variances rise, smaller ones fall, 0.02 stays flat. Right, backward pass: gradient variance as arrows running from layer 50 back to layer 0, each continuing the trend of its forward line, with 0.02 again flat." width="620" loading="lazy">
<figcaption>Figure 2. A 50-layer ReLU network with 100 units per layer and weights of variance σ² from 0.001 to 1.0 (log vertical axes). (a) Variance of the activations along the forward pass. (b) Variance of the gradients along the backward pass (solid arrows, from layer 50 back to layer 0; the dashed lines repeat the forward pass). Only σ² = 0.02 = 2/n, He initialization, keeps both flat. The axes say variance, but the values drawn are its square root, the standard deviation: with σ² = 1 each layer multiplies the variance by nσ²/2 = 50, which makes 50⁵⁰ ≈ 10⁸⁵ at layer 50, while the line ends near 10⁴².
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 7.7. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Variance bookkeeping for one layer
Why does the variance change by a fixed factor per layer? Take one linear layer $$z = W h$$ with input $$h \in \mathbb{R}^{n}$$. Assume the weights $$W_{ij}$$ are independent, with mean 0 and variance $$\sigma_w^2$$, and independent of $$h$$. One output is a sum of $$n$$ terms:

$$
z_i = \sum_{j=1}^{n} W_{ij} h_j .
$$

Each term has mean $$\mathbb{E}[W_{ij}] \, \mathbb{E}[h_j] = 0$$. Its variance is

$$
\mathrm{Var}(W_{ij} h_j) = \mathbb{E}[W_{ij}^2 h_j^2] = \mathbb{E}[W_{ij}^2] \, \mathbb{E}[h_j^2] = \sigma_w^2 \, \mathbb{E}[h_j^2] .
$$

The terms are uncorrelated (each has its own zero-mean weight), so their variances add ([[Expectation and Variance]]):

$$
\mathrm{Var}(z_i) = n \, \sigma_w^2 \, \mathbb{E}[h_j^2] .
$$

This is the key line. The output variance is the fan-in $$n$$, times the weight variance, times the input's mean square. The activation decides the last factor:

- **tanh near 0** behaves like the identity, so $$\mathbb{E}[h^2] \approx \mathrm{Var}(z_{\text{prev}})$$ and the per-layer factor is $$n \sigma_w^2$$.
- **ReLU** zeroes the negative half of a symmetric input, keeping half of its second moment: $$\mathbb{E}[h^2] = \tfrac12 \mathrm{Var}(z_{\text{prev}})$$, and the factor is $$n \sigma_w^2 / 2$$.

After $$L$$ layers the variance is multiplied by the factor to the power $$L$$. For ReLU with $$\sigma_w^2 = 1/n$$ the factor is $$1/2$$, so the standard deviation shrinks by $$\sqrt{1/2} \approx 0.707$$ per layer, to about $$0.707^9 \approx 0.044$$ of its layer-1 value after nine more layers (the simulation in Figure 1 gives 0.034). With $$\sigma_w^2 = 4/n$$ the factor is 2 and the standard deviation grows by $$1.414$$ per layer.

## Xavier and He initialization
Setting the factor to exactly 1 gives the two standard schemes:

$$
\text{Xavier/Glorot (tanh):} \quad \sigma_w^2 = \frac{1}{n_{\text{in}}}, \qquad \text{He/Kaiming (ReLU):} \quad \sigma_w^2 = \frac{2}{n_{\text{in}}} .
$$

These choices keep the *forward* signal steady. The **backward** pass gives a second condition:

1. The gradient with respect to $$h$$ is $$W^\top g$$, where $$g = \partial L / \partial z$$ ([[Backpropagation]]). Each of its entries is a sum over the $$n_{\text{out}}$$ outputs, where each entry of $$z$$ was a sum over the $$n_{\text{in}}$$ inputs.
2. The same calculation therefore gives a factor $$n_{\text{out}} \sigma_w^2$$ per layer (times $$\tfrac12$$ for ReLU, whose slope is 0 half the time).
3. Forward stability wants $$\sigma_w^2 \propto 1/n_{\text{in}}$$, backward stability wants $$\sigma_w^2 \propto 1/n_{\text{out}}$$. When the two widths differ, one layer cannot satisfy both.

Take a tanh layer with 400 inputs and 100 outputs. The forward pass wants $$\sigma_w^2 = 1/400 = 0.0025$$ and the backward pass wants $$1/100 = 0.01$$. Glorot and Bengio compromised with the harmonic mean, $$\sigma_w^2 = 2/(n_{\text{in}} + n_{\text{out}})$$, here $$2/500 = 0.004$$. This is what "Xavier initialization" means in most libraries.

He et al. showed that for ReLU either condition alone is enough. With $$\sigma_w^2 = 2/n_{\text{in}}$$ each layer multiplies the gradient's variance by $$n_{\text{out}} / n_{\text{in}}$$, its output width over its input width. One layer's output width is the next layer's input width, so these ratios cancel in the product over the network. For two layers that go from width 400 to 100 to 200, the product is $$\tfrac{100}{400} \cdot \tfrac{200}{100} = \tfrac{200}{400}$$. Only the last width over the first is left: one constant, however many layers there are.

Three practical points:

- **Uniform or Gaussian does not matter**, only the variance. A uniform distribution on $$[-a, a]$$ has variance $$a^2/3$$, so He-uniform uses $$a = \sqrt{6 / n_{\text{in}}}$$.
- **For a convolution**, the fan-in is $$k^2 C_{\text{in}}$$, the number of weights each output reads ([[CNN]]).
- **Library defaults can differ.** PyTorch's `nn.Linear` draws its weights uniformly with $$a = 1/\sqrt{n_{\text{in}}}$$, so $$\sigma_w^2 = 1/(3 n_{\text{in}})$$ and each ReLU layer multiplies the variance by $$1/6$$ instead of 1. Normalization layers hide this; a deep network without them needs an explicit `nn.init.kaiming_normal_(layer.weight)`.

**Biases** start at 0. **Zero weights** do not work: every unit in a layer would compute the same function and receive the same gradient, so they would stay identical forever. Random initialization is what breaks this symmetry, and the scale is what makes it trainable.

### Initialization in Transformers
Large language models often use a small fixed standard deviation (GPT-2 uses 0.02) rather than a fan-in formula, and rely on normalization layers to fix the scale of what each sublayer reads. They also correct for depth.

In a [[Residual Connections|residual]] network (the next note), each branch of layers *adds* its output to a running vector, the stream, instead of replacing it. A Transformer block has two such branches, attention and MLP. With $$N$$ branches the stream is a sum of $$N$$ outputs, so at initialization its variance grows like $$N$$: 24 branches of variance 1 add a variance of about 24. GPT-2 therefore multiplies the weights of each branch's output projection by $$1/\sqrt{N}$$. Each branch then adds variance $$1/N$$, and all $$N$$ together add about 1, whatever the depth.

A related method for ResNets sets the last scale $$\gamma$$ of each residual branch to 0 ($$\gamma$$ belongs to batch normalization, below). Every branch then outputs 0 at first, so every block starts as the identity.

How the initial scale and the learning rate should change with the *width* is the subject of μP ([[Hyperparameter Tuning]]).

## Batch normalization
Initialization only controls step 0. As the weights change, the scale of every layer's input drifts, and each layer must keep adapting to a moving input distribution. **Batch normalization** (Ioffe and Szegedy, 2015) re-standardizes activations at every step.

For one feature (one hidden unit, or one channel of a convolution), take its values $$x_1, \dots, x_B$$ over the $$B$$ examples of the mini-batch (for a convolution, over all spatial positions too). Then

$$
\mu = \frac{1}{B} \sum_{b=1}^{B} x_b, \qquad \sigma^2 = \frac{1}{B} \sum_{b=1}^{B} (x_b - \mu)^2 ,
$$

$$
\hat{x}_b = \frac{x_b - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y_b = \gamma \, \hat{x}_b + \beta .
$$

Here $$\epsilon$$ (about $$10^{-5}$$) avoids division by zero, and $$\gamma$$, $$\beta$$ are learned per feature. They matter: forcing every feature to mean 0 and variance 1 would, for example, keep a following sigmoid in its linear middle. With $$\gamma = \sigma$$ and $$\beta = \mu$$ the layer can undo the normalization entirely, so it loses nothing in expressiveness; what changes is that the scale is now controlled by two parameters rather than by the joint effect of all earlier layers.

**By hand.** One feature takes values $$(2, 4, 6, 8)$$ over a batch of 4. Mean $$\mu = 5$$. Variance $$\sigma^2 = (9 + 1 + 1 + 9)/4 = 5$$, so $$\sigma = 2.236$$. Normalized: $$\hat{x} = (-1.342, -0.447, 0.447, 1.342)$$. With $$\gamma = 2$$, $$\beta = 1$$ the output is $$(-1.683, 0.106, 1.894, 3.683)$$: mean 1, standard deviation 2, as the layer chose.

### Training versus evaluation
At test time there may be a single example, and its prediction should not depend on what else is in the batch. So BatchNorm keeps **running averages** of $$\mu$$ and $$\sigma^2$$ during training (in PyTorch, $$\text{running} \leftarrow 0.9 \cdot \text{running} + 0.1 \cdot \text{batch}$$) and uses them, frozen, at evaluation. The layer therefore behaves differently in the two modes, and forgetting to switch a model to eval mode is a classic bug: predictions change with the batch.

The batch dependence causes other problems too. With small batches (2 to 8 images, common in detection, segmentation and high-resolution work) the batch statistics are noisy and accuracy drops. Each example's output depends on the other examples in its batch, which leaks information in some setups (contrastive learning, for one) and complicates multi-GPU training, where each device sees only part of the batch unless the statistics are synchronized. For sequences of varying length it is unclear what to average over.

### Why it helps
The original motivation was to reduce "internal covariate shift", the drift of each layer's input distribution. Later experiments questioned whether that is the real mechanism; a widely cited alternative is that BatchNorm makes the loss surface smoother, so larger learning rates are stable. One effect is easy to derive.

**The scale of the weights stops mattering.** Double the weights that feed a BatchNorm layer, and the values $$W h$$, their mean and their standard deviation all double. The division then removes the 2. The same holds for any factor $$a > 0$$:

$$
\mathrm{BN}(a W h) = \frac{a W h - a \mu}{a \sigma} = \mathrm{BN}(W h)
$$

(ignoring $$\epsilon$$). Only the *direction* of $$W$$ affects the output.

**What this does to a training step.**

1. Growing or shrinking $$W$$ leaves the loss unchanged, so the gradient has no part along $$W$$: it is orthogonal to $$W$$.
2. The gradient shrinks like $$1/\lVert W \rVert$$. When the weights are twice as long, the same small step turns them half as far, so it changes the loss half as much.
3. A step therefore has a length proportional to $$\eta / \lVert W \rVert$$, and it turns a vector of length $$\lVert W \rVert$$. The *effective* step size on the direction of $$W$$ is $$\eta / \lVert W \rVert^2$$.

If the weights double in length, the effective step is 4 times smaller: when weights grow, learning automatically slows. This is part of why BatchNorm networks tolerate high learning rates.

With BatchNorm, weight decay has an unusual effect. It does not regularize the function at all, because the scale of $$W$$ is irrelevant. It shrinks $$\lVert W \rVert$$ and thereby *raises* the effective learning rate.

## Layer normalization
**Layer normalization** (Ba, Kiros and Hinton, 2016) normalizes over the other axis: over the $$d$$ features of **one** example, instead of over the batch for one feature. For a token vector $$x \in \mathbb{R}^{d}$$,

$$
\mu = \frac{1}{d} \sum_{i=1}^{d} x_i, \qquad \sigma^2 = \frac{1}{d} \sum_{i=1}^{d} (x_i - \mu)^2, \qquad \mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta ,
$$

with $$\gamma, \beta \in \mathbb{R}^{d}$$ learned. Each example is normalized on its own, so the computation is the same in training and evaluation, works with batch size 1, and handles every position of a variable-length sequence independently. That is why it became the normalization of [[RNN|recurrent networks]] and of the [[Transformer]].

**By hand.** $$x = (1, 2, 3, 6)$$, with $$\gamma = 1$$, $$\beta = 0$$ and $$\epsilon \approx 0$$:

1. Mean: $$\mu = 12/4 = 3$$.
2. Deviations: $$(-2, -1, 0, 3)$$; squares $$(4, 1, 0, 9)$$; variance $$\sigma^2 = 14/4 = 3.5$$.
3. Standard deviation $$\sigma = \sqrt{3.5} = 1.871$$.
4. Output: $$(-2, -1, 0, 3)/1.871 = (-1.069, -0.535, 0, 1.604)$$.

Multiply $$x$$ by 10 and the output is identical: LayerNorm removes the vector's scale and offset and keeps only its *shape*.

### RMSNorm
**RMSNorm** skips the mean subtraction and the shift:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} .
$$

For $$x = (1, 2, 3, 6)$$: mean square $$(1 + 4 + 9 + 36)/4 = 12.5$$, RMS $$3.536$$, output $$(0.283, 0.566, 0.849, 1.697)$$. It keeps the mean (here positive) and fixes only the scale. Re-centring turns out to contribute little, and dropping it saves one reduction over $$d$$ per call. Llama and most current LLMs use RMSNorm.

### Which axes each method uses
The variants differ only in which axes the mean and variance are taken over. For activations of shape (batch $$B$$, channels $$C$$, height, width), or (batch, tokens, features) for sequences:

| method | statistics over | depends on batch | typical use |
|---|---|---|---|
| BatchNorm | batch (and spatial positions), per channel | yes | CNNs with large batches |
| LayerNorm | all features of one example (one token) | no | Transformers, RNNs |
| GroupNorm | groups of channels (and spatial), per example | no | CNNs with small batches, diffusion U-Nets |
| RMSNorm | features of one token, no mean | no | modern LLMs |

Figure 3 draws the same choices on an activation tensor with a batch axis, a channel axis and a position axis: the shaded cells are the ones averaged together to produce one mean and one variance.

<figure class="nb-fig">
<img src="/assets/img/notebook/normalization-batch-layer-group-norm.png" alt="Five cubes of grey cells with axes labelled position, channel and batch index, each with a different block shaded orange. BatchNorm: one channel across all batch members and positions. GhostNorm: one channel across part of the batch. LayerNorm: all channels and positions of one batch member. GroupNorm: a group of channels for one batch member. InstanceNorm: one channel of one batch member." width="640" loading="lazy">
<figcaption>Figure 3. Which entries share statistics. (a) BatchNorm: one channel, across the whole batch and all positions. (b) GhostNorm: the same, over a sub-batch. (c) LayerNorm: one example, across all channels and positions (a Transformer normalizes each position on its own, so there only the channels of one position share statistics). (d) GroupNorm: one example, a group of channels. (e) InstanceNorm: one example, one channel. Only (a) and (b) mix different examples, which is why they behave differently at training and evaluation time.
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.14 (adapted there from Wu and He, 2018). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## The gradient through a normalization layer
Normalization also changes the backward pass. Two kinds of change to the input $$x$$ have no effect on the normalized output: adding the same number to every coordinate, and stretching all deviations from the mean by the same factor. The gradient should therefore not ask for either of them, and the formula shows that it does not.

Let $$\hat{x} = (x - \mu)/\sigma$$ over $$d$$ coordinates and let $$g = \partial L / \partial \hat{x}$$ be the incoming gradient. Differentiating through $$\mu$$ and $$\sigma$$ (both depend on every $$x_i$$) gives

$$
\frac{\partial L}{\partial x} = \frac{1}{\sigma} \Big( g - \mathrm{mean}(g) \, \mathbf{1} - \mathrm{mean}(g \odot \hat{x}) \, \hat{x} \Big) .
$$

Read it term by term:

- Subtracting $$\mathrm{mean}(g)$$ removes the part that would shift all coordinates together.
- Subtracting the $$\hat{x}$$ term removes the part that would stretch $$x$$ around its mean.
- The factor $$1/\sigma$$ undoes the input's scale: a layer whose input is 10 times larger gets a 10 times smaller gradient.

**By hand.** Take $$x = (1, 1, 3, 3)$$, so $$\mu = 2$$, $$\sigma = 1$$ and $$\hat{x} = (-1, -1, 1, 1)$$. Let the incoming gradient be $$g = (1, 0, 0, 3)$$.

1. $$\mathrm{mean}(g) = 4/4 = 1$$. Subtracting it leaves $$(0, -1, -1, 2)$$.
2. $$\mathrm{mean}(g \odot \hat{x}) = (-1 + 0 + 0 + 3)/4 = 0.5$$. Subtracting $$0.5 \, \hat{x}$$ leaves $$(0.5, -0.5, -1.5, 1.5)$$.
3. Dividing by $$\sigma = 1$$ changes nothing, so this is the gradient for $$x$$.

Its entries sum to 0, so it does not shift $$x$$, and its dot product with $$\hat{x}$$ is $$-0.5 + 0.5 - 1.5 + 1.5 = 0$$, so it does not stretch $$x$$. Frameworks implement exactly this formula, and it is what keeps the gradient's scale steady as it passes back through many normalized layers.

## Where the normalization goes
In a CNN block the usual order is convolution, BatchNorm, ReLU. In a Transformer, the original design normalized *after* adding the residual (post-norm); most models since GPT-2 normalize the input of each sublayer instead (pre-norm), which keeps the residual path free of normalization and makes deep stacks stable. Some recent models also normalize each sublayer's output before it is added (Gemma 2 and 3), or normalize only that output (OLMo 2); the residual path stays free in these designs too. The difference only makes sense together with [[Residual Connections]], and the [[Transformer]] note compares the two.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Apply LayerNorm (with $$\gamma = 1$$, $$\beta = 0$$, $$\epsilon \approx 0$$) and then RMSNorm (with $$\gamma = 1$$) to $$x = (1, 1, 3, 3)$$.</summary>

LayerNorm: mean 2, deviations $$(-1, -1, 1, 1)$$, variance 1, so the output is $$(-1, -1, 1, 1)$$. RMSNorm: mean square $$(1 + 1 + 9 + 9)/4 = 5$$, RMS $$\sqrt{5} \approx 2.236$$, so the output is $$(0.447, 0.447, 1.342, 1.342)$$. RMSNorm keeps the positive mean and fixes only the scale.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A $$3 \times 3$$ convolution with 64 input channels is followed by a ReLU. What weight standard deviation does He initialization give?</summary>

The fan-in is $$k^2 C_{\text{in}} = 9 \cdot 64 = 576$$, so $$\sigma_w^2 = 2/576 = 1/288$$ and $$\sigma_w \approx 0.059$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train a segmentation network on large images and only 2 fit in GPU memory per step. Which normalization would you choose, and why not BatchNorm?</summary>

GroupNorm (or LayerNorm), which computes its statistics within each example. With two examples per batch, BatchNorm's mean and variance are very noisy estimates, and accuracy drops (see [Which axes each method uses](#which-axes-each-method-uses)).

</details>

## Learn more
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 2: Setting up the Data and the Loss", sections on weight initialization and batch normalization.
- [Dive into Deep Learning](https://d2l.ai/): the sections "Numerical Stability and Initialization" and "Normalization Layers".
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): ch. 7 (Gradients and initialization) and ch. 11 (Residual networks, including batch normalization).
