---
title: Neural Networks
status: leaf
updated: 2026-12-05
order: 1
tags: [deep-learning]
aliases: [MLP, Multilayer Perceptron]
---
> **Why it matters.** Linear models such as [[Logistic Regression]] can only draw straight decision boundaries on the features you hand them. A neural network stacks linear maps with simple nonlinearities in between, so it *learns its own features* from data. This one idea, trained with [[Gradient Descent]], underlies image models, speech models and large language models.

**Builds on:** [[Matrices]] · [[Logistic Regression]] · [[Softmax]] · [[Loss Functions]] · [[Stochastic Gradient Descent]]<br>**Leads to:** [[Activation Functions]] · [[Backpropagation]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

## Intuition
A single **neuron** is a tiny linear model: take a weighted sum of the inputs, add a bias, and pass the result through a nonlinearity (for example, set negatives to zero). It answers one simple question about the input, such as "is it brighter on the left than on the right?".

A **layer** is many neurons looking at the same input in parallel, each asking a different question. A **multilayer perceptron (MLP)** feeds the answers of one layer as the input of the next, so later layers ask questions about the answers to earlier questions. Nobody designs these questions: the weights are tuned by gradient descent to make the loss small, and useful features emerge.

The nonlinearity is essential. Without it, two layers collapse into one: $$W^{(2)}(W^{(1)} x) = (W^{(2)} W^{(1)}) x$$ is still a single linear map, no matter how many layers you stack.

## The idea
A two-layer MLP with input $$x \in \mathbb{R}^{d}$$, hidden width $$m$$ and $$k$$ outputs computes

$$
h = \phi\big(W^{(1)} x + b^{(1)}\big), \qquad \hat y = W^{(2)} h + b^{(2)} .
$$

- $$W^{(1)} \in \mathbb{R}^{m \times d}$$, $$b^{(1)} \in \mathbb{R}^{m}$$: first-layer weights and biases; row $$j$$ of $$W^{(1)}$$ holds the weights of hidden neuron $$j$$.
- $$\phi$$: an elementwise [[Activation Functions|activation function]], most often [[ReLU]] $$\phi(z) = \max(0, z)$$.
- $$h \in \mathbb{R}^{m}$$: the hidden representation (the learned features).
- $$W^{(2)} \in \mathbb{R}^{k \times m}$$, $$b^{(2)} \in \mathbb{R}^{k}$$: the output layer, which is just a linear model on top of $$h$$.

Deeper networks repeat the pattern $$h^{(\ell)} = \phi(W^{(\ell)} h^{(\ell-1)} + b^{(\ell)})$$. The last layer is chosen to fit the task: raw outputs for regression with squared loss, a sigmoid for binary classification, a [[Softmax]] with cross-entropy for $$k$$ classes. In code, a batch of inputs is stacked into a matrix $$X$$ (one row per example) and a layer is one matrix product, $$H = \phi(X W^{(1)\top} + b^{(1)})$$, which is why GPUs are so good at this.

**How expressive is it?** The *universal approximation theorem* says that one hidden layer with enough neurons can approximate any continuous function on a bounded region as closely as you like. The theorem says nothing about how many neurons are needed or whether SGD will find the weights. In practice, *deeper* networks reach the same accuracy with far fewer neurons, because they can reuse intermediate features.

**Training.** Pick a loss, then minimise it over all weights with [[SGD]]. The gradients with respect to every weight in every layer are computed by [[Backpropagation]]. One trap: most libraries' cross-entropy losses expect raw scores (logits) and apply the sigmoid or softmax internally, so do not add one yourself.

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

## Worked example
**XOR cannot be done by a linear model.** Suppose a linear score $$s = w_1 x_1 + w_2 x_2 + b$$ separated XOR at threshold $$\tfrac12$$: we need $$s(1,0) > \tfrac12$$ and $$s(0,1) > \tfrac12$$, whose sum gives $$w_1 + w_2 + 2b > 1$$; and $$s(0,0) < \tfrac12$$ and $$s(1,1) < \tfrac12$$, whose sum gives $$w_1 + w_2 + 2b < 1$$. Contradiction.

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

**Counting parameters.** An MLP for MNIST digits with 784 inputs, 128 hidden units and 10 outputs has $$784 \cdot 128 + 128 = 100{,}480$$ parameters in the first layer and $$128 \cdot 10 + 10 = 1{,}290$$ in the second: 101,770 in total. Almost all of them sit in the big first weight matrix.

**Watch one learn.** Hand-picked weights are fine for XOR; in practice gradient descent finds them. Below, a small network learns its own features for three toy datasets.

<figure class="nb-fig">
<div class="nb-widget" data-widget="neural-net" data-config='{"data":"circles","hidden":4,"activation":"tanh","lr":0.5}'></div>
<figcaption>Try it: a 2 → m → 1 network trained live by gradient descent on the cross-entropy loss. Press Train and watch the decision regions bend around the data. Then set m = 2 on the circles (it cannot enclose the centre), switch to ReLU (the boundary becomes piecewise linear), or raise the learning rate until training gets unstable.</figcaption>
</figure>

## Where it shows up
- [[CNN|Convolutional networks]] and [[RNN|recurrent networks]] are MLPs with weights shared across space or time.
- Every [[Transformer]] block contains an MLP applied to each token separately, holding about two thirds of the block's parameters.

## Learn more
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 1: Setting up the Architecture" (neurons, layers, representational power).
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 6 (Deep Feedforward Networks); section 6.1 solves XOR with exactly the weights above.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): chapter 1, "But what is a neural network?".
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): ch. 3 (Shallow neural networks) and ch. 4 (Deep neural networks), with excellent figures of ReLU networks as piecewise-linear functions.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): build an MLP language model from scratch in the makemore lectures.
