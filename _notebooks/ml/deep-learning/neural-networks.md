---
title: Neural Networks
updated: 2027-01-02
order: 1
tags: [deep-learning]
aliases: [MLP, Multilayer Perceptron]
---

> **Why it matters.** Linear models such as [[Logistic Regression]] can only separate two classes with a straight boundary (a line, or a flat plane with more inputs), and only in terms of the **features** you hand them, the numbers that describe each input. A neural network stacks several linear maps and puts a simple nonlinear function after each one. This lets it compute new features from the inputs, and it *learns from data which features to compute*. Networks of this kind, trained with [[Gradient Descent]], are used in image models, speech models and large language models.

**Builds on:** [[Matrices]] · [[Logistic Regression]] · [[Softmax]] · [[Loss Functions]] · [[Stochastic Gradient Descent]]<br>**Leads to:** [[Activation Functions]] · [[Backpropagation]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

## Neurons, layers and learned features

A single **neuron** is a tiny linear model followed by one more step. It takes a weighted sum of the inputs, adds a constant called the **bias**, and passes the result through a nonlinear function, for example "replace negative numbers by 0". Take two inputs, the brightness of the left half and of the right half of an image, with weights 1 and −1 and bias 0. For brightnesses 0.9 and 0.2 the neuron gives $$1 \cdot 0.9 - 1 \cdot 0.2 + 0 = 0.7$$. For 0.2 and 0.9 the sum is −0.7, so it gives 0. This neuron answers the question "is the image brighter on the left than on the right, and by how much?".

A **layer** is many neurons that receive the same input, each with its own weights, so each answers a different question. A **multilayer perceptron (MLP)** feeds the outputs of one layer into the next. A neuron in the second layer can therefore combine earlier answers, such as "brighter on the left" and "brighter at the top", into "brighter in the top left corner". Nobody chooses these questions by hand. The weights start random, and [[Gradient Descent]] changes them step by step to make the loss (the number that measures the errors) small. The questions the neurons end up with are the learned features.

## The multilayer perceptron

Take a network with $$d$$ input numbers, one layer of $$m$$ neurons in the middle and $$k$$ output numbers. The middle layer is called **hidden**, because its values are neither given in the data nor part of the answer, and $$m$$ is its **width**. Such a network is called a two-layer MLP, because it has two layers of weights. It computes

$$
h = \phi\big(W^{(1)} x + b^{(1)}\big), \qquad \hat y = W^{(2)} h + b^{(2)} .
$$

- $$x \in \mathbb{R}^{d}$$: the input, a list of $$d$$ real numbers.
- $$W^{(1)} \in \mathbb{R}^{m \times d}$$, $$b^{(1)} \in \mathbb{R}^{m}$$: the weights of the first layer, a matrix with $$m$$ rows and $$d$$ columns, and its $$m$$ biases. Row $$j$$ of $$W^{(1)}$$ holds the weights of hidden neuron $$j$$. The number in brackets is the number of the layer, not a power.
- $$\phi$$: the nonlinear function, called the [[Activation Functions|activation function]]. It is applied to each of the $$m$$ numbers separately. A common choice is [[ReLU]], $$\phi(z) = \max(0, z)$$, which keeps positive numbers and replaces negative ones by 0.
- $$h \in \mathbb{R}^{m}$$: the outputs of the $$m$$ hidden neurons, which are the learned features.
- $$W^{(2)} \in \mathbb{R}^{k \times m}$$, $$b^{(2)} \in \mathbb{R}^{k}$$: the weights and biases of the output layer. It is a linear model whose input is $$h$$ instead of $$x$$.
- $$\hat y \in \mathbb{R}^{k}$$: the prediction. The hat separates it from the true answer $$y$$.

Deeper networks have more hidden layers. Layer number $$\ell$$ takes the output $$h^{(\ell-1)}$$ of the layer before it and computes $$h^{(\ell)} = \phi(W^{(\ell)} h^{(\ell-1)} + b^{(\ell)})$$, starting from the input $$h^{(0)} = x$$.

What happens to the final output depends on the task:

- To predict a number (regression), use the output as it is, with the squared loss.
- To decide between two classes, apply the sigmoid, which turns any number into a probability between 0 and 1.
- To choose one of $$k$$ classes, apply the [[Softmax]], which turns $$k$$ numbers into $$k$$ probabilities that add up to 1, and train with the cross-entropy loss.

In code, many examples are processed at once. They are stacked into a matrix $$X$$ with one row per example, and the hidden layer for all of them is one matrix product, $$H = \phi(X W^{(1)\top} + b^{(1)})$$. The weight matrix is transposed (the $$\top$$) because each example is now a row instead of a column. A matrix product consists of many independent multiplications and additions, and GPUs are built to do those in parallel, so they run such layers fast.

## Solving XOR with one hidden layer

The XOR of two bits is 1 when exactly one of them is 1, and 0 otherwise. So the output must be 1 for the inputs (0, 1) and (1, 0), and 0 for (0, 0) and (1, 1).

**XOR cannot be done by a linear model.** Suppose a linear score $$s = w_1 x_1 + w_2 x_2 + b$$ could do it, answering 1 whenever $$s > \tfrac12$$ and 0 whenever $$s < \tfrac12$$. (Any other threshold gives the same result, because it can be moved into $$b$$.) Put the four inputs into $$s$$:

1. The inputs (1, 0) and (0, 1) have XOR = 1, so they need $$w_1 + b > \tfrac12$$ and $$w_2 + b > \tfrac12$$. Adding the two gives $$w_1 + w_2 + 2b > 1$$.
2. The inputs (0, 0) and (1, 1) have XOR = 0, so they need $$b < \tfrac12$$ and $$w_1 + w_2 + b < \tfrac12$$. Adding the two gives $$w_1 + w_2 + 2b < 1$$.

The same number, $$w_1 + w_2 + 2b$$, would have to be above 1 and below 1, so no such weights exist.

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
<figcaption>Figure 1. A 2-2-1 network (2 inputs, 2 hidden neurons, 1 output) that computes XOR. Each hidden neuron, also called a unit, is a ReLU of a weighted sum. The numbers on the edges are the weights, and b is the bias. h₁ = ReLU(x₁ + x₂) counts how many inputs are 1. h₂ = ReLU(x₁ + x₂ − 1) is above 0 only when both inputs are 1. In that case h₁ = 2 and h₂ = 1, and ŷ = h₁ − 2h₂ brings the output back to 0.</figcaption>
</figure>

**One hidden layer fixes it.** Use the weights in Figure 1:

$$
W^{(1)} = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}, \quad b^{(1)} = \begin{pmatrix} 0 \\ -1 \end{pmatrix}, \quad W^{(2)} = \begin{pmatrix} 1 & -2 \end{pmatrix}, \quad b^{(2)} = 0 .
$$

Take the input (1, 1). The first neuron computes $$1 \cdot 1 + 1 \cdot 1 + 0 = 2$$ and the second $$1 \cdot 1 + 1 \cdot 1 - 1 = 1$$. Both are positive, so ReLU leaves them unchanged and $$h = (2, 1)$$. The output is $$1 \cdot 2 - 2 \cdot 1 = 0$$, which is correct. The table does the same for all four inputs:

| input $$(x_1, x_2)$$ | $$W^{(1)} x + b^{(1)}$$ | $$h$$ after ReLU | $$\hat y = h_1 - 2 h_2$$ | XOR |
|---|---|---|---|---|
| (0, 0) | (0, −1) | (0, 0) | 0 | 0 |
| (0, 1) | (1, 0) | (1, 0) | 1 | 1 |
| (1, 0) | (1, 0) | (1, 0) | 1 | 1 |
| (1, 1) | (2, 1) | (2, 1) | 2 − 2 = 0 | 0 |

Draw $$h = (h_1, h_2)$$ as a point in a new plane. The four inputs become only three points there, $$(0,0)$$, $$(1,0)$$ and $$(2,1)$$, because both inputs with XOR = 1 land on $$(1, 0)$$. A straight line can now separate the classes: on the line $$h_1 - 2h_2 = \tfrac12$$, the point $$(1, 0)$$ lies on one side (its value is 1) and the other two lie on the other side (their value is 0). The hidden layer has turned a problem that no linear model can solve into one that a linear model can. That is what useful features do.

**Remove the ReLUs and it breaks again.** Without $$\phi$$ the hidden values are $$h_1 = x_1 + x_2$$ and $$h_2 = x_1 + x_2 - 1$$ for every input. The output is then

$$
\hat y = h_1 - 2h_2 = (x_1 + x_2) - 2(x_1 + x_2 - 1) = 2 - x_1 - x_2 .
$$

On the inputs (0, 0), (0, 1), (1, 0), (1, 1) that gives 2, 1, 1, 0 instead of 0, 1, 1, 0. The output is a linear function of the input again, and we have just shown that no linear function computes XOR. The input that goes wrong is (0, 0). There $$h_2$$ is −1, and only the ReLU can replace it by 0.

## Why the nonlinearity is essential

The same thing happens in every network, not only in the XOR example. Without $$\phi$$, two layers compute

$$
W^{(2)}\big(W^{(1)} x + b^{(1)}\big) + b^{(2)} = \underbrace{W^{(2)} W^{(1)}}_{W} \, x + \underbrace{W^{(2)} b^{(1)} + b^{(2)}}_{b} ,
$$

which is one linear layer with weights $$W$$ and bias $$b$$. A third linear layer can be merged with this one in the same way, then a fourth, so any number of linear layers is still one linear layer. Extra layers without $$\phi$$ add nothing, and a narrow one even takes something away. If the input has 100 numbers and the hidden layer only 5 neurons, everything must pass through 5 numbers. The matrix $$W = W^{(2)} W^{(1)}$$ then has rank at most 5 (its outputs span at most 5 independent directions, see [[Span, Basis and Rank]]).

Now put the ReLU back. Hidden unit $$j$$ computes $$\mathrm{ReLU}(w_j^\top x + b_j)$$, where $$w_j$$ is its list of weights and $$b_j$$ its bias. It is 0 where $$w_j^\top x + b_j$$ is negative and a linear function where that number is positive. The border between the two parts, where $$w_j^\top x + b_j = 0$$, is a point for one input, a line for two inputs and a plane for three. The general word is **hyperplane**. In the XOR network, unit $$h_2$$ changes at the line $$x_1 + x_2 = 1$$.

The borders of all units together cut the input space into regions. Inside one region every unit is either 0 or linear, so the whole network is one linear function there, and the next region has another one. Such a function is called **piecewise linear**. Training moves the borders and changes the slopes inside the regions.

Figure 2 builds such a function step by step, for an input that is a single number $$x$$ and three hidden units. In the figure, $$\theta_{10}$$ is the bias of the first unit and $$\theta_{11}$$ its weight, and likewise for the other two. The weights and the bias of the output layer are called $$\phi_1, \phi_2, \phi_3$$ and $$\phi_0$$, so there $$\phi$$ is not the activation function.

<figure class="nb-fig">
<img src="/assets/img/notebook/neural-networks-relu-build-up.png" alt="Ten small plots of output against input x on the interval 0 to 2. Row one: three straight lines theta_10 + theta_11 x, theta_20 + theta_21 x and theta_30 + theta_31 x. Row two: the same lines after the ReLU, each flat at zero on one side of a kink. Row three: the clipped lines multiplied by weights phi_1, phi_2, phi_3. Bottom: their sum plus phi_0, a piecewise-linear curve with three kinks; one linear region between two kinks is shaded grey." width="560" loading="lazy">
<figcaption>Figure 2. A network with one input, three ReLU hidden units and one output, taken apart. (a–c) The three pre-activations (the weighted sums plus bias, before the ReLU) are straight lines in x. (d–f) The ReLU sets each to zero where it is negative, so each hidden unit has one kink, a point where the slope changes suddenly. (g–i) Each is multiplied by its output weight φ₁, φ₂ or φ₃. (j) The sum, plus a bias φ_0, is piecewise linear with three kinks and four linear regions; inside each region (one is shaded) the network is an ordinary linear function.
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 3.3. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Width versus depth

The *universal approximation theorem* says that one hidden layer with enough neurons can approximate any continuous function (one without jumps) on a closed, bounded region, such as all $$x$$ from 0 to 1, as closely as you like. The theorem says nothing about how many neurons are needed, or whether [[SGD]] (gradient descent on small random batches) will find the weights.

So why use several layers? One reason is that new neurons in the same layer only *add* linear pieces, while a new layer can *multiply* their number.

**Width adds.** Let the input be a single number. Each ReLU contributes one kink, and $$m$$ kinks cut a line into $$m + 1$$ pieces. A single hidden layer of $$m$$ ReLUs therefore gives at most $$m + 1$$ linear pieces.

**Depth multiplies.** Take the "tent" $$g(x) = 2\,\mathrm{ReLU}(x) - 4\,\mathrm{ReLU}(x - \tfrac12)$$, made of two ReLUs.

- For $$x$$ from 0 to $$\tfrac12$$, the second ReLU is 0, so $$g(x) = 2x$$ rises from 0 to 1.
- For $$x$$ from $$\tfrac12$$ to 1, both are on, so $$g(x) = 2x - 4(x - \tfrac12) = 2 - 2x$$ falls from 1 back to 0.

Now feed its output into a second copy of $$g$$:

- While $$x$$ goes from 0 to $$\tfrac12$$, the first tent's output goes from 0 to 1, so the second copy draws one whole tent.
- While $$x$$ goes from $$\tfrac12$$ to 1, the first tent's output goes from 1 back to 0, so the second copy draws another whole tent.

For example, $$g(\tfrac14) = 2 \cdot \tfrac14 = \tfrac12$$ and $$g(\tfrac34) = 2 - 2 \cdot \tfrac34 = \tfrac12$$. The second copy then gives $$g(\tfrac12) = 1$$ for both. So $$g(g(x))$$ reaches its top value 1 at two places instead of one. Every further copy doubles the number of peaks again:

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
<figcaption>Figure 3. The tent function g(x) = 2·ReLU(x) − 4·ReLU(x − ½) on the interval from 0 to 1, applied once, twice and three times. Applying it k times costs only 2k ReLU units but gives 2ᵏ linear pieces. Inside the interval these pieces meet in 2ᵏ − 1 kinks, so a single hidden layer needs at least 2ᵏ − 1 units for the same function, because each unit adds at most one kink.</figcaption>
</figure>

So $$k$$ layers of 2 units each make $$2^k$$ pieces, while one hidden layer needs at least $$2^k - 1$$ units for the same function. With $$k = 20$$ that is $$2 \cdot 20 = 40$$ units against $$2^{20} - 1 = 1{,}048{,}575$$, about a million. Nobody needs to learn such a zigzag function in practice, but the idea behind it is general: a later layer reuses what an earlier layer has already computed. In an image model, for example, early layers detect edges, later ones combine edges into textures, textures into parts such as an eye, and parts into objects. In practice, deep networks reach the same accuracy with far fewer parameters (weights and biases) than wide networks with one hidden layer.

The same counting can be done for other ReLU networks. Figure 4 plots how many linear regions a network can have against its number of parameters. Each curve is for a different number of hidden layers K, from 1 to 5.

- **One input (left).** The curves show the exact maximum. With K = 1, every hidden unit has 3 parameters: its weight, its bias and its output weight. So 1,000 parameters pay for 333 units plus the output bias, which give 334 regions. With the same 1,000 parameters and K = 5, the maximum is about a million.
- **Ten inputs (right).** The curves show what one known way of choosing the weights reaches. With more than one hidden layer, the true maximum can be higher ([Serra et al., 2018](https://arxiv.org/abs/1711.02114)). At 20,000 parameters the number of regions grows from about $$10^{26}$$ at K = 1 to about $$10^{47}$$ at K = 5. The second hidden layer adds little here, and each one after it multiplies the number by about $$10^7$$.

<figure class="nb-fig">
<img src="/assets/img/notebook/neural-networks-linear-regions-depth.png" alt="Two log-scale plots of the maximum number of linear regions against number of parameters, with one curve per depth K = 1 to 5. Left, input dimension 1, parameters up to 1000, regions up to 10 to the 6. Right, input dimension 10, parameters up to 20000, regions up to 10 to the 50. In both, deeper networks lie far above shallower ones, except that K = 1 and K = 2 almost coincide on the right." width="640" loading="lazy">
<figcaption>Figure 4. Number of linear regions that a ReLU network can reach against its number of parameters, for depths K = 1 (one hidden layer) to K = 5, with (a) a 1-D input and (b) a 10-D input. The vertical axes are logarithmic: each equal step upwards multiplies the number of regions by the same factor. The large dots are K = 5 networks with 471 parameters (161,051 regions) and 10,801 parameters (more than 10⁴⁰). These numbers are for specially chosen weights, as in the tent example. Training does not have to reach them.
<span class="nb-credit">Source: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 4.7 (corrected printing). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Weight initialization

Before training, the weights are random numbers. Their typical size matters, because the numbers computed in one layer (the **signal**) are multiplied by the weights of the next layer, again and again. On average, each layer makes the signal larger or smaller by some factor, and the factors of all layers multiply together. Over 50 layers, a factor of 0.9 per layer leaves only $$0.9^{50} \approx 0.005$$, or 0.5% of the signal. A factor of 1.1 makes it $$1.1^{50} \approx 117$$ times larger. To keep the signal steady, the factor should be 1.

The factor depends on two things: the number of inputs of each unit, $$n$$, and the variance $$\sigma^2$$ of the random weights (their mean is 0, and $$\sigma$$ is their typical size). Write $$z^{(\ell)}$$ for the numbers in layer $$\ell$$ before the ReLU. Their variance $$\mathrm{Var}(z^{(\ell)})$$ is the average of their squares, because their mean is 0. With ReLU, it changes from layer to layer as follows (derived in [[Initialization and Normalization]]):

$$
\mathrm{Var}\big(z^{(\ell)}\big) = \frac{n \sigma^2}{2} \, \mathrm{Var}\big(z^{(\ell-1)}\big) .
$$

The $$n$$ is there because each unit adds up $$n$$ terms, and the ½ because ReLU sets about half of the numbers to 0. After $$L$$ layers the variance has been multiplied by $$(n\sigma^2/2)^L$$. If $$n\sigma^2/2$$ is above 1, this grows without limit as layers are added (it **explodes**). If it is below 1, it shrinks towards 0 (it **vanishes**). Here are four choices for a network with $$n = 512$$ units in each of 50 layers (checked by simulation):

- $$\sigma^2 = 1/n$$: the factor is ½ per layer. The average square of the signal falls to about $$(\tfrac12)^{50} \approx 10^{-15}$$ of its starting value.
- $$\sigma = 0.01$$, which looks like a harmless small number: the factor is $$512 \cdot 0.0001 / 2 \approx 0.026$$ per layer. After 50 layers the average square is about $$10^{-80}$$ of its starting value, so the output is practically 0.
- $$\sigma = 1$$: the factor is $$512 \cdot 1 / 2 = 256$$ per layer. The values become too large for float32, the usual 32-bit number format, and are stored as infinity.
- $$\sigma^2 = 2/n$$: the factor is exactly 1. The average square stays near its starting value at every depth.

The last choice is called **He initialization** (or Kaiming initialization) and is the standard one for ReLU networks.

**The same problem in the other direction.** Training needs the gradient of the loss with respect to the weights of every layer. It is computed from the output back to the first layer, and it too is multiplied by a factor at every layer ([[Backpropagation]] shows how). Going backwards, the number of units a layer feeds into, $$n_{\text{out}}$$, takes the place of its number of inputs, $$n_{\text{in}}$$ (the $$n$$ above). So the gradient keeps its size when $$n_{\text{out}} \sigma^2 / 2 = 1$$.

For activations such as tanh, which are close to $$\phi(z) = z$$ near 0 and do not remove half of the numbers, the factor ½ is missing. The signal then needs $$\sigma^2 = 1/n_{\text{in}}$$ and the gradient needs $$\sigma^2 = 1/n_{\text{out}}$$. Both hold only when the two numbers are equal. *Glorot initialization* (or Xavier initialization) uses a value in between, $$\sigma^2 = 2/(n_{\text{in}} + n_{\text{out}})$$.

Initialization sets the scale only at the start, and training then changes the weights. Two later notes deal with this: [[Initialization and Normalization|normalization layers]] rescale the signal at every step of training, and [[Residual Connections|residual connections]] add a path on which the gradient can skip layers.

## Training it, and how big it gets

Pick a loss, then make it small by changing all the weights with [[SGD]]. The gradients it needs, one number for every weight in every layer, are computed by [[Backpropagation]].

In code there is one common mistake. The raw outputs of the last layer are called **logits**. Most libraries' cross-entropy losses expect these logits and apply the sigmoid or softmax themselves. If you also apply it in your network, it is applied twice and the loss is wrong, without an error message.

**Counting parameters.** MNIST is a dataset of small grey images of handwritten digits, $$28 \times 28 = 784$$ pixels each. An MLP for it can have 784 inputs, 128 hidden units and 10 outputs, one for each digit. Each hidden unit has 784 weights and one bias, so the network has $$784 \cdot 128 + 128 = 100{,}480$$ parameters in the first layer and $$128 \cdot 10 + 10 = 1{,}290$$ in the second: 101,770 in total. About 99% of them are in the first layer.

**Watch one learn.** For XOR we picked the weights by hand. In practice gradient descent finds them. Below, a small network learns to separate two classes of points in the plane, for three small made-up datasets.

<figure class="nb-fig">
<div class="nb-widget" data-widget="neural-net" data-config='{"data":"circles","hidden":4,"activation":"tanh","lr":0.5}'></div>
<figcaption>Try it: a 2 → m → 1 network (2 inputs, m hidden units, 1 output) trained live by gradient descent on the cross-entropy loss. Press Train and watch how the two coloured regions, where the network predicts one class or the other, bend around the data. Then set m = 2 on the circles: the network can no longer draw a closed border around the centre. Or go back to m = 4 and switch to ReLU: the border is now made of straight pieces. With ReLU, push the learning rate (the step size) to its maximum, then press Reset and Train: the loss falls, jumps up after about 25 epochs (passes over the data) and comes down again.</figcaption>
</figure>

Later notes use this building block again. In a [[CNN|convolutional network]], the neurons of a layer use the same weights at every position of an image. A [[RNN|recurrent network]] uses the same weights at every step of a sequence. A [[Transformer]], the network behind today's language models, is a stack of blocks. Each block contains an MLP that is applied to every token (a piece of text, about one word) separately, and this MLP holds about two thirds of the block's parameters.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">How many parameters does an MLP with 20 inputs, one hidden layer of 64 units and 3 outputs have?</summary>

First layer: $$20 \cdot 64 + 64 = 1{,}344$$ (weights plus biases). Second layer: $$64 \cdot 3 + 3 = 195$$. Total: $$1{,}539$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A ReLU network has width $$n = 256$$ in every layer. What weight variance $$\sigma^2$$ keeps the variance of the signal constant from layer to layer, and what happens over 50 layers if you use $$\sigma^2 = 1/n$$ instead?</summary>

He initialization, $$\sigma^2 = 2/n = 1/128$$, makes the per-layer factor $$n\sigma^2/2$$ exactly 1. With $$\sigma^2 = 1/n$$ the factor is $$1/2$$, so after 50 layers the variance has been multiplied by $$(1/2)^{50} \approx 10^{-15}$$ (see [Initialization](#weight-initialization)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A $$2 \to m \to 1$$ ReLU network must separate the points inside a circle from a ring around them. Why does $$m = 2$$ fail?</summary>

Start at the centre, where the network must answer "inside", and walk outwards in a straight line. To get the ring right, the answer must change to "outside" in every direction you can walk.

Along a straight line, the contribution of one hidden unit to the output (its ReLU times its output weight) either never falls or never rises, because a ReLU is flat on one side and has one fixed slope on the other. If it pushes the output towards "outside" when you walk in one direction, it cannot do so when you walk in the opposite direction. So each unit helps in at most half of all directions. Two halves always miss at least one direction: even if they are exactly opposite, neither contains the direction along the line between them. In a missed direction you walk out through the ring without a change of answer, so the region around the centre is never closed. Three units can close it with a triangle, and more units give a polygon with more sides, which is closer to a circle.

</details>

## Learn more

- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 1: Setting up the Architecture" (neurons, layers, representational power).
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 6 (Deep Feedforward Networks); section 6.1 solves XOR with exactly the weights above.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): chapter 1, "But what is a neural network?".
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): ch. 3 (Shallow neural networks) and ch. 4 (Deep neural networks), with excellent figures of ReLU networks as piecewise-linear functions.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): build a language model with an MLP from scratch, in the lectures on "makemore", a program that invents new names one letter at a time.
