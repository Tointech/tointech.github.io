---
title: Neural Networks
updated: 2027-01-01
order: 1
tags: [deep-learning]
aliases: [MLP, Multilayer Perceptron]
---

> **Why it matters.** Linear models such as [[Logistic Regression]] can only draw straight decision boundaries on the features you hand them. A neural network stacks linear maps with simple nonlinearities in between, so it *learns its own features* from data. Networks of this kind, trained with [[Gradient Descent]], are used in image models, speech models and large language models.

**Builds on:** [[Matrices]] · [[Logistic Regression]] · [[Softmax]] · [[Loss Functions]] · [[Stochastic Gradient Descent]]<br>**Leads to:** [[Activation Functions]] · [[Backpropagation]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

## Neurons, layers and learned features

A single **neuron** is a tiny linear model: take a weighted sum of the inputs, add a bias, and pass the result through a nonlinearity (for example, set negatives to zero). It answers one simple question about the input, such as "is it brighter on the left than on the right?".

A **layer** is many neurons looking at the same input in parallel, each asking a different question. A **multilayer perceptron (MLP)** feeds the answers of one layer as the input of the next, so later layers ask questions about the answers to earlier questions. Nobody designs these questions: the weights are tuned by gradient descent to make the loss small, and useful features emerge.

## The multilayer perceptron

A two-layer MLP with input $$x \in \mathbb{R}^{d}$$, hidden width $$m$$ and $$k$$ outputs computes

$$
h = \phi\big(W^{(1)} x + b^{(1)}\big), \qquad \hat y = W^{(2)} h + b^{(2)} .
$$

- $$W^{(1)} \in \mathbb{R}^{m \times d}$$, $$b^{(1)} \in \mathbb{R}^{m}$$: first-layer weights and biases; row $$j$$ of $$W^{(1)}$$ holds the weights of hidden neuron $$j$$.
- $$\phi$$: an elementwise [[Activation Functions|activation function]], most often [[ReLU]] $$\phi(z) = \max(0, z)$$.
- $$h \in \mathbb{R}^{m}$$: the hidden representation (the learned features).
- $$W^{(2)} \in \mathbb{R}^{k \times m}$$, $$b^{(2)} \in \mathbb{R}^{k}$$: the output layer, which is just a linear model on top of $$h$$.

Deeper networks repeat the pattern $$h^{(\ell)} = \phi(W^{(\ell)} h^{(\ell-1)} + b^{(\ell)})$$. The last layer is chosen to fit the task: raw outputs for regression with squared loss, a sigmoid for binary classification, a [[Softmax]] with cross-entropy for $$k$$ classes. In code, a batch of inputs is stacked into a matrix $$X$$ (one row per example) and a layer is one matrix product, $$H = \phi(X W^{(1)\top} + b^{(1)})$$, which is why GPUs are so good at this.

## Solving XOR with one hidden layer

The XOR of two bits is 1 when exactly one of them is 1, and 0 otherwise. So the output must be 1 for the inputs (0, 1) and (1, 0), and 0 for (0, 0) and (1, 1).

**XOR cannot be done by a linear model.** Suppose a linear score $$s = w_1 x_1 + w_2 x_2 + b$$ could do it, answering 1 whenever $$s > \tfrac12$$.

1. The two inputs with XOR = 1 need $$w_1 + b > \tfrac12$$ and $$w_2 + b > \tfrac12$$. Adding the two gives $$w_1 + w_2 + 2b > 1$$.
2. The two inputs with XOR = 0 need $$b < \tfrac12$$ and $$w_1 + w_2 + b < \tfrac12$$. Adding the two gives $$w_1 + w_2 + 2b < 1$$.

The same number would have to be above 1 and below 1, so no such weights exist.

<figure class="nb-fig">
<svg viewBox="0 0 520 244" width="520" role="img" aria-label="A two-layer network with two inputs, two ReLU hidden units and one output, weights written on the edges, which computes XOR">
<line class="cm" x1="94.0" y1="70.0" x2="236.0" y2="70.0"/><polygon class="ax fm" points="236.0,70.0 228.0,74.0 228.0,66.0"/><rect class="fb" x="152.0" y="60.0" width="26" height="16"/><text class="t tc" x="165.0" y="73.0">1</text>
<line class="cm" x1="91.2" y1="81.2" x2="238.8" y2="158.8"/><polygon class="ax fm" points="238.8,158.8 229.8,158.6 233.5,151.6"/><rect class="fb" x="122.5" y="94.5" width="26" height="16"/><text class="t tc" x="135.5" y="107.5">1</text>
<line class="cm" x1="91.2" y1="158.8" x2="238.8" y2="81.2"/><polygon class="ax fm" points="238.8,81.2 233.5,88.4 229.8,81.4"/><rect class="fb" x="122.5" y="125.5" width="26" height="16"/><text class="t tc" x="135.5" y="138.5">1</text>
<line class="cm" x1="94.0" y1="170.0" x2="236.0" y2="170.0"/><polygon class="ax fm" points="236.0,170.0 228.0,174.0 228.0,166.0"/><rect class="fb" x="152.0" y="160.0" width="26" height="16"/><text class="t tc" x="165.0" y="173.0">1</text>
<line class="c1" x1="283.2" y1="76.1" x2="426.8" y2="113.9"/><polygon class="f1" points="426.8,113.9 418.0,115.7 420.1,108.0"/><rect class="fb" x="342.0" y="85.0" width="26" height="16"/><text class="t tc" x="355.0" y="98.0">1</text>
<line class="c2" x1="283.2" y1="163.9" x2="426.8" y2="126.1"/><polygon class="f2" points="426.8,126.1 420.1,132.0 418.0,124.3"/><rect class="fb" x="342.0" y="135.0" width="26" height="16"/><text class="t tc" x="355.0" y="148.0">−2</text>
<circle class="fm" cx="70" cy="70" r="24"/><circle class="ax" cx="70" cy="70" r="24"/><text class="t tc" x="70" y="75">x₁</text>
<circle class="fm" cx="70" cy="170" r="24"/><circle class="ax" cx="70" cy="170" r="24"/><text class="t tc" x="70" y="175">x₂</text>
<circle class="fm" cx="260" cy="70" r="24"/><circle class="ax" cx="260" cy="70" r="24"/><text class="t tc" x="260" y="75">h₁</text><text class="ts tc" x="260" y="110">ReLU, b=0</text>
<circle class="fm" cx="260" cy="170" r="24"/><circle class="ax" cx="260" cy="170" r="24"/><text class="t tc" x="260" y="175">h₂</text><text class="ts tc" x="260" y="210">ReLU, b=−1</text>
<circle class="fm" cx="450" cy="120" r="24"/><circle class="ax" cx="450" cy="120" r="24"/><text class="t tc" x="450" y="125">ŷ</text><text class="ts tc" x="450" y="160">linear</text>
<text class="ts tc" x="70" y="238">input layer</text><text class="ts tc" x="260" y="238">hidden layer: W⁽¹⁾, b⁽¹⁾</text><text class="ts tc" x="450" y="238">output: W⁽²⁾</text>
</svg>
<figcaption>Figure 1. A 2-2-1 network that computes XOR. Each hidden unit is a ReLU of a weighted sum; numbers on edges are weights. h₁ = ReLU(x₁ + x₂) counts the ones, h₂ = ReLU(x₁ + x₂ − 1) fires only when both inputs are 1, and ŷ = h₁ − 2h₂ subtracts that case away.</figcaption>
</figure>

**One hidden layer fixes it.** Use the weights in Figure 1:

$$
W^{(1)} = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}, \quad b^{(1)} = \begin{pmatrix} 0 \\ -1 \end{pmatrix}, \quad W^{(2)} = \begin{pmatrix} 1 & -2 \end{pmatrix}, \quad b^{(2)} = 0 .
$$

| input $$(x_1, x_2)$$ | $$W^{(1)} x + b^{(1)}$$ | $$h$$ after ReLU | $$\hat y = h_1 - 2 h_2$$ | XOR |
|---|---|---|---|---|
| (0, 0) | (0, −1) | (0, 0) | 0 | 0 |
| (0, 1) | (1, 0) | (1, 0) | 1 | 1 |
| (1, 0) | (1, 0) | (1, 0) | 1 | 1 |
| (1, 1) | (2, 1) | (2, 1) | 2 − 2 = 0 | 0 |

In the hidden space the four inputs map to only three points, $$(0,0)$$, $$(1,0)$$ and $$(2,1)$$, and the two XOR=1 inputs land on the same point. A straight line now separates the classes: that is what "learning features" means.

**Remove the ReLUs and it breaks again.** Without $$\phi$$ the two layers collapse to $$W = W^{(2)} W^{(1)} = (1 - 2,\ 1 - 2) = (-1, -1)$$ and $$b = W^{(2)} b^{(1)} = 1 \cdot 0 + (-2) \cdot (-1) = 2$$, so $$\hat y = 2 - x_1 - x_2$$. On the four inputs that gives 2, 1, 1, 0: a plane, and no threshold on a plane computes XOR. The ReLU is what lets $$h_2$$ stay at 0 for three inputs and switch on only for $$(1, 1)$$.

## Why the nonlinearity is essential

The XOR collapse is no accident. Remove $$\phi$$ from any network and two linear layers compute

$$
W^{(2)}\big(W^{(1)} x + b^{(1)}\big) + b^{(2)} = \underbrace{W^{(2)} W^{(1)}}_{W} \, x + \underbrace{W^{(2)} b^{(1)} + b^{(2)}}_{b} ,
$$

which is one linear layer with weights $$W$$ and bias $$b$$. By induction, any number of stacked linear layers is still one linear map. Without nonlinearity, extra depth does not help, and it can even hurt: $$W = W^{(2)} W^{(1)}$$ has rank at most the narrowest hidden width, so a thin middle layer only *restricts* the map.

With ReLU, each hidden unit splits the input space with a hyperplane ($$w_j^\top x + b_j = 0$$) and is linear on each side. The whole network is therefore **piecewise linear**: the hyperplanes cut the input space into regions, and inside each region the network is an ordinary linear function. Learning means placing the cuts and choosing the slopes.

Figure 2 builds such a function step by step for a scalar input and three hidden units.

<figure class="nb-fig">
<img src="/assets/img/notebook/neural-networks-relu-build-up.png" alt="Ten small plots of output against input x on the interval 0 to 2. Row one: three straight lines theta_10 + theta_11 x, theta_20 + theta_21 x and theta_30 + theta_31 x. Row two: the same lines after the ReLU, each flat at zero on one side of a kink. Row three: the clipped lines multiplied by weights phi_1, phi_2, phi_3. Bottom: their sum plus phi_0, a piecewise-linear curve with three kinks; one linear region between two kinks is shaded grey." width="560" loading="lazy">
<figcaption>Figure 2. A network with one input, three ReLU hidden units and one output, taken apart. (a–c) The three pre-activations are lines in x. (d–f) The ReLU sets each to zero where it is negative, so each hidden unit has one kink. (g–i) The output weights φ_k scale them. (j) The sum, plus a bias φ_0, is piecewise linear with three kinks and four linear regions; inside each region (one is shaded) the network is an ordinary linear function.
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 3.3. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Width versus depth

The *universal approximation theorem* says that one hidden layer with enough neurons can approximate any continuous function on a closed, bounded region as closely as you like. The theorem says nothing about how many neurons are needed or whether SGD will find the weights.

Depth matters because composition *multiplies* pieces while width only *adds* them.

**Width adds.** For a scalar input, each ReLU contributes one kink. A single hidden layer of $$m$$ ReLUs therefore has at most $$m$$ kinks, so at most $$m + 1$$ linear pieces.

**Depth multiplies.** Take the "tent" $$g(x) = 2\,\mathrm{ReLU}(x) - 4\,\mathrm{ReLU}(x - \tfrac12)$$, made of two ReLUs. It rises from 0 to 1 on $$[0, \tfrac12]$$ and falls back to 0 on $$[\tfrac12, 1]$$. Now feed its output into a second copy of $$g$$:

- While $$x$$ goes from 0 to $$\tfrac12$$, the first tent's output goes from 0 to 1, so the second copy draws one whole tent.
- While $$x$$ goes from $$\tfrac12$$ to 1, the first tent's output goes from 1 back to 0, so the second copy draws another whole tent.

For example, $$x = \tfrac14$$ and $$x = \tfrac34$$ both give $$g(x) = \tfrac12$$, and then $$g(\tfrac12) = 1$$: two peaks instead of one. Every further copy doubles the number of peaks again:

<figure class="nb-fig">
<svg viewBox="0 0 560 190" width="560" role="img" aria-label="The tent map g and its compositions g of g and g of g of g on the interval 0 to 1, with 2, 4 and 8 linear pieces">
<line class="ax" x1="30" y1="130" x2="180" y2="130"/><line class="ax" x1="30" y1="30" x2="30" y2="130"/>
<path class="c1 thick" d="M30.0,130.0 L105.0,30.0 L180.0,130.0"/>
<text class="ts" x="26" y="144">0</text><text class="ts" x="176" y="144">1</text><text class="ts" x="18" y="34">1</text>
<text class="t tc" x="105.0" y="164">g(x): 2 ReLUs, 2 pieces</text>
<line class="ax" x1="215" y1="130" x2="365" y2="130"/><line class="ax" x1="215" y1="30" x2="215" y2="130"/>
<path class="c1 thick" d="M215.0,130.0 L252.5,30.0 L290.0,130.0 L327.5,30.0 L365.0,130.0"/>
<text class="ts" x="211" y="144">0</text><text class="ts" x="361" y="144">1</text><text class="ts" x="203" y="34">1</text>
<text class="t tc" x="290.0" y="164">g(g(x)): 4 ReLUs, 4 pieces</text>
<line class="ax" x1="400" y1="130" x2="550" y2="130"/><line class="ax" x1="400" y1="30" x2="400" y2="130"/>
<path class="c1 thick" d="M400.0,130.0 L418.8,30.0 L437.5,130.0 L456.2,30.0 L475.0,130.0 L493.8,30.0 L512.5,130.0 L531.2,30.0 L550.0,130.0"/>
<text class="ts" x="396" y="144">0</text><text class="ts" x="546" y="144">1</text><text class="ts" x="388" y="34">1</text>
<text class="t tc" x="475.0" y="164">g(g(g(x))): 6 ReLUs, 8 pieces</text>
<text class="ts" x="30" y="18">each extra layer of 2 ReLUs doubles the number of linear pieces</text>
</svg>
<figcaption>Figure 3. Depth multiplies, width adds. The tent map g(x) = 2·ReLU(x) − 4·ReLU(x − ½) folds [0, 1] onto itself. Composing it k times costs only 2k ReLU units but gives 2ᵏ linear pieces; a single hidden layer needs at least 2ᵏ − 1 units for the same function, because each unit adds at most one kink.</figcaption>
</figure>

So $$k$$ layers of 2 units each make $$2^k$$ pieces, while one hidden layer needs at least $$2^k - 1$$ units for the same function. With $$k = 20$$ that is 40 units against about a million. Real data are not sawtooth functions, but the same idea applies: deeper networks build complex functions by reusing intermediate features (edges → textures → parts → objects in an image model), and in practice they reach the same accuracy with far fewer parameters than wide shallow ones.

The counting argument extends to general networks. Figure 4 plots how many linear regions a network can reach against its number of parameters, for depths K = 1 to 5. With one input the curves are the exact maximum: at 1,000 parameters it climbs from about 330 regions at K = 1 to about a million at K = 5. With 10 inputs they show what a known construction reaches; beyond one hidden layer the true maximum can be higher ([Serra et al., 2018](https://arxiv.org/abs/1711.02114)). At 20,000 parameters the construction climbs from about $$10^{26}$$ to about $$10^{47}$$: its second hidden layer adds little, and each one after it adds about seven orders of magnitude.

<figure class="nb-fig">
<img src="/assets/img/notebook/neural-networks-linear-regions-depth.png" alt="Two log-scale plots of the maximum number of linear regions against number of parameters, with one curve per depth K = 1 to 5. Left, input dimension 1, parameters up to 1000, regions up to 10 to the 6. Right, input dimension 10, parameters up to 20000, regions up to 10 to the 50. In both, deeper networks lie far above shallower ones, except that K = 1 and K = 2 almost coincide on the right." width="640" loading="lazy">
<figcaption>Figure 4. Number of linear regions that a ReLU network can reach against its number of parameters, for depths K = 1 (one hidden layer) to K = 5, with (a) a 1-D input and (b) a 10-D input. Note the logarithmic vertical axes: at equal parameter counts the deeper networks can represent far more pieces. The large dots are K = 5 networks with 471 parameters (161,051 regions) and 10,801 parameters (more than 10⁴⁰). This is what well-chosen weights reach, not what training reaches, but it is the general form of the tent-map argument.
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 4.7 (corrected printing). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Weight initialization

Before training, the weights are random. Their scale decides whether a signal survives the trip through many layers. Each layer multiplies the size of the signal by some factor, and the factors multiply together. Over 50 layers, a factor of 0.9 per layer leaves only 0.5% of the signal, and a factor of 1.1 makes it 117 times larger. To keep the signal steady, the factor should be 1.

The factor depends on the number of inputs per unit, $$n$$, and on the variance $$\sigma^2$$ of the random weights. With ReLU, each layer multiplies the variance of its signal $$z^{(\ell)}$$ (its typical squared size) as follows, derived in [[Initialization and Normalization]]:

$$
\mathrm{Var}\big(z^{(\ell)}\big) = \frac{n \sigma^2}{2} \, \mathrm{Var}\big(z^{(\ell-1)}\big) .
$$

After $$L$$ layers the factor is $$(n\sigma^2/2)^L$$, so anything other than 1 explodes or vanishes. With width $$n = 512$$ and 50 layers (checked by simulation):

- $$\sigma^2 = 1/n$$: factor ½ per layer; the signal's mean square falls to about $$10^{-15}$$.
- $$\sigma = 0.01$$ ("small random numbers"): factor 0.026 per layer; the output is numerically zero.
- $$\sigma = 1$$: factor 256 per layer; the values overflow float32.
- $$\sigma^2 = 2/n$$: factor exactly 1; the mean square stays near its starting value at every depth.

The last choice is **He (Kaiming) initialization**, the standard choice for ReLU networks.

**The same problem in the other direction.** To train the network, gradients travel from the output back to the first layer, and they are multiplied by a factor at every layer too ([[Backpropagation]] shows how). Going backwards, the number of outputs $$n_{\text{out}}$$ takes the place of the number of inputs, so gradients need $$n_{\text{out}} \sigma^2 / 2 = 1$$. *Glorot (Xavier)* initialization, $$\sigma^2 = 2/(n_{\text{in}} + n_{\text{out}})$$, is a compromise between the forward and the backward condition for tanh-like activations, which have no factor ½.

Good initialization only fixes the start of training. Two later notes add the rest: [[Initialization and Normalization|normalization layers]] keep activations well-scaled throughout, and [[Residual Connections|residual connections]] give the gradient a direct path back.

## Training it, and how big it gets

Pick a loss, then minimize it over all weights with [[SGD]]. The gradients with respect to every weight in every layer are computed by [[Backpropagation]]. One trap: most libraries' cross-entropy losses expect raw scores (logits) and apply the sigmoid or softmax internally, so do not add one yourself.

**Counting parameters.** An MLP for MNIST digits with 784 inputs, 128 hidden units and 10 outputs has $$784 \cdot 128 + 128 = 100{,}480$$ parameters in the first layer and $$128 \cdot 10 + 10 = 1{,}290$$ in the second: 101,770 in total. Almost all of them sit in the big first weight matrix.

**Watch one learn.** Hand-picked weights are fine for XOR; in practice gradient descent finds them. Below, a small network learns its own features for three toy datasets.

<figure class="nb-fig">
<div class="nb-widget" data-widget="neural-net" data-config='{"data":"circles","hidden":4,"activation":"tanh","lr":0.5}'></div>
<figcaption>Try it: a 2 → m → 1 network trained live by gradient descent on the cross-entropy loss. Press Train and watch the decision regions bend around the data. Then set m = 2 on the circles (it cannot enclose the centre), or go back to m = 4 and switch to ReLU (the boundary becomes piecewise linear). With ReLU, push the learning rate to its maximum, then press Reset and Train: the loss falls, jumps up after about 25 epochs and comes down again.</figcaption>
</figure>

The same building block reappears everywhere: [[CNN|convolutional networks]] and [[RNN|recurrent networks]] are MLPs with weights shared across space or time, and every [[Transformer]] block contains an MLP applied to each token separately, holding about two thirds of the block's parameters.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">How many parameters does an MLP with 20 inputs, one hidden layer of 64 units and 3 outputs have?</summary>

First layer: $$20 \cdot 64 + 64 = 1{,}344$$ (weights plus biases). Second layer: $$64 \cdot 3 + 3 = 195$$. Total: $$1{,}539$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A ReLU network has width $$n = 256$$ in every layer. What weight variance keeps the activations at a constant scale, and what happens over 50 layers if you use $$\sigma^2 = 1/n$$ instead?</summary>

He initialization, $$\sigma^2 = 2/n = 1/128$$, makes the per-layer factor $$n\sigma^2/2$$ exactly 1. With $$\sigma^2 = 1/n$$ the factor is $$1/2$$, so after 50 layers the variance has shrunk by $$2^{-50} \approx 10^{-15}$$ (see [Initialization](#weight-initialization)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A $$2 \to m \to 1$$ ReLU network must separate the points inside a circle from a ring around them. Why does $$m = 2$$ fail?</summary>

Along any straight line, a hidden unit's contribution to the output (its ReLU times its output weight) only rises or only falls; it never turns back. So each unit can block at most half of the directions leading out of the centre: the half in which it pushes the output towards the other class. Two units cannot block every direction, so there is always a way to walk out through the ring without changing class, and the region around the centre never closes. Three units can form a triangle around it, and more units round the boundary into a polygon.

</details>

## Learn more

- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 1: Setting up the Architecture" (neurons, layers, representational power).
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 6 (Deep Feedforward Networks); section 6.1 solves XOR with exactly the weights above.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): chapter 1, "But what is a neural network?".
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): ch. 3 (Shallow neural networks) and ch. 4 (Deep neural networks), with excellent figures of ReLU networks as piecewise-linear functions.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): build an MLP language model from scratch in the makemore lectures.
