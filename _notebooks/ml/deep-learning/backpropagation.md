---
title: Backpropagation
updated: 2027-01-02
order: 3
tags: [deep-learning, optimization]
---
> **Why it matters.** [[Gradient Descent]] needs the derivative of the loss with respect to *every* weight, and a modern network has millions to billions of them. Computing the loss from the input is called the **forward pass**. Backpropagation then computes all the derivatives in one **backward pass**, from the loss back to the input, which costs only about twice as much as the forward pass. It is the [[Chain Rule]], applied step by step. In PyTorch, the most used library for neural networks, it runs when you call `loss.backward()`.

**Builds on:** [[Chain Rule]] · [[Gradients]] · [[Jacobian]] · [[Neural Networks]] · [[Stochastic Gradient Descent]]<br>**Leads to:** [[Initialization and Normalization]] · [[Residual Connections]] · [[RNN]] · [[Transformer]] · [[PyTorch Essentials]]
{: .nb-path}

## Gradients flow backwards through a graph
A network computes its loss by a chain of simple operations: multiply, add, ReLU and so on. Draw each operation as a point (a **node**) and connect it by arrows to the operations that use its result. This drawing is called the **computation graph**. Inputs and weights enter at one end, and a single number, the loss, comes out at the other. The forward pass computes the value at every node and *stores* it.

The backward pass then answers one question for every value: "if this value went up a little, how much would the loss go up?". That is the derivative of the loss with respect to this value, and we call it the value's **gradient**. The backward pass starts at the loss. Its own gradient is 1, because when the loss goes up by 0.01, the loss goes up by 0.01. From there it follows the arrows backwards, and every node does the same three things:

1. It receives the gradient of its output. This is called the **upstream** gradient.
2. It multiplies it by its own **local** derivative, which says how much its output changes when its input changes.
3. It passes the result on to its inputs.

A node only needs the upstream gradient and its own stored values, and nothing about the rest of the network. So a library can build the backward pass of any network from a few small rules, one for each operation:

- **add** $$z = a + b$$: if $$a$$ or $$b$$ goes up by 0.01, $$z$$ goes up by 0.01. The local derivatives are 1, so both inputs get the upstream gradient unchanged.
- **multiply** $$z = a b$$: with $$a = 2$$ and $$b = 5$$, raising $$a$$ by 0.01 raises $$z$$ by 0.05. The local derivative for $$a$$ is $$b$$, and for $$b$$ it is $$a$$. So $$a$$ gets $$\text{upstream} \times b$$ and $$b$$ gets $$\text{upstream} \times a$$.
- **ReLU** $$z = \max(0, a)$$: for $$a > 0$$ the local derivative is 1, so the gradient passes unchanged. For $$a < 0$$ it is 0, so the input gets 0.
- **fan-out**: if one value is used by several nodes, it changes the loss through each of them, so the gradients that come back are *added*.

The last rule matters in code. PyTorch adds every new gradient to the one already stored (`+=`), so that a weight used in several places gets the sum. But it also keeps the gradients of the previous training step, so you must set them to zero with `optimizer.zero_grad()` in each step.

## Backprop on a tiny network by hand
Take the tiny network $$\hat y = w_2 \, \mathrm{ReLU}(w_1 x + b_1)$$ (the widget below shows the same graph). It has one input $$x$$, one hidden neuron with weight $$w_1$$ and bias $$b_1$$, and one output weight $$w_2$$. We choose the input $$x = 2$$ and the correct answer (the **target**) $$y = 2.5$$. The current weights are $$w_1 = 1.5$$ and $$w_2 = 0.5$$, and the bias is $$b_1 = 0$$. The loss $$L$$ is half the squared error.

**Forward pass** (store every value):

- $$z = w_1 x + b_1 = 1.5 \cdot 2 + 0 = 3$$.
- $$h = \mathrm{ReLU}(z) = 3$$.
- $$\hat y = w_2 h = 0.5 \cdot 3 = 1.5$$.
- $$L = \tfrac12 (\hat y - y)^2 = \tfrac12 (1.5 - 2.5)^2 = 0.5$$.

**Backward pass** (each gradient = upstream gradient × local derivative). We write $$\partial L / \partial w_2$$ for the gradient of $$w_2$$, and the same for the other values.

- **The loss.** The derivative of $$\tfrac12 (\hat y - y)^2$$ with respect to $$\hat y$$ is $$\hat y - y$$, so $$\partial L / \partial \hat y = 1.5 - 2.5 = -1$$.
- **The product $$w_2 h$$.** The upstream gradient is −1. By the multiply rule, $$\partial L / \partial w_2 = (-1) \cdot h = (-1) \cdot 3 = -3$$ and $$\partial L / \partial h = (-1) \cdot w_2 = (-1) \cdot 0.5 = -0.5$$.
- **The ReLU.** Its input $$z = 3$$ is positive, so the gradient passes unchanged: $$\partial L / \partial z = -0.5$$.
- **The sum $$w_1 x + b_1$$.** The add rule passes −0.5 to both terms, so $$\partial L / \partial b_1 = -0.5$$, and the product $$w_1 x$$ gets −0.5 too.
- **The product $$w_1 x$$.** By the multiply rule, $$\partial L / \partial w_1 = (-0.5) \cdot x = (-0.5) \cdot 2 = -1$$ and $$\partial L / \partial x = (-0.5) \cdot w_1 = (-0.5) \cdot 1.5 = -0.75$$.

**Check numerically.** We found $$\partial L / \partial w_1 = -1$$. So if $$w_1$$ goes up by 0.001, the loss should go down by about 0.001. Try it: with $$w_1 = 1.501$$ we get $$z = 1.501 \cdot 2 = 3.002$$, then $$\hat y = 0.5 \cdot 3.002 = 1.501$$ and $$L = \tfrac12 (1.501 - 2.5)^2 = \tfrac12 (-0.999)^2 = 0.4990005$$. Before, the loss was 0.5, so it changed by $$-0.0009995$$, which is very close to −0.001.

Whenever you write a backward pass yourself, run this check on a few weights. It is more exact to move the weight a small distance $$\epsilon$$ up and down and compare the two losses, $$(L(w + \epsilon) - L(w - \epsilon))/(2\epsilon)$$. This is called the **centred difference**, and the widget shows it for $$w_1$$.

**Use it.** Gradient descent subtracts the gradient times the learning rate $$\eta$$ from each weight. With $$\eta = 0.1$$:

- $$w_1 = 1.5 - 0.1 \cdot (-1) = 1.6$$
- $$b_1 = 0 - 0.1 \cdot (-0.5) = 0.05$$
- $$w_2 = 0.5 - 0.1 \cdot (-3) = 0.8$$

Now $$z = 1.6 \cdot 2 + 0.05 = 3.25$$ and $$\hat y = 0.8 \cdot 3.25 = 2.6$$, much closer to the target 2.5. The loss is $$L = \tfrac12 (2.6 - 2.5)^2 = 0.005$$, down from 0.5. Backpropagation only computed the gradients. How they are used to change the weights is decided by the optimizer, for example [[Gradient Descent]] or [[Adam]].

<figure class="nb-fig">
<div class="nb-widget" data-widget="backprop" data-config='{"x":2,"w1":1.5,"b1":0,"w2":0.5,"y":2.5,"backward":true}'></div>
<figcaption>Try it: the computation graph of ŷ = w₂·ReLU(w₁x + b₁) with loss L = ½(ŷ − y)². Green boxes are forward values (left to right), orange boxes are gradients ∂L/∂(·) from the backward pass (right to left); click an edge to see its orange number written as upstream gradient × local derivative. Drag b₁ down until w₁x + b₁ is negative. The ReLU then outputs 0, and the gradients of w₁ and b₁ become 0.</figcaption>
</figure>

## The chain rule on a graph
Here is the general rule behind the example. Let $$v$$ be any value in the graph, and let $$c_1, \dots, c_k$$ be the results of the $$k$$ nodes that use it. A change in $$v$$ changes each $$c_j$$, and each $$c_j$$ changes the loss. The chain rule for several variables adds up these effects:

$$
\frac{\partial L}{\partial v} = \sum_{j=1}^{k} \frac{\partial L}{\partial c_j} \, \frac{\partial c_j}{\partial v} .
$$

In each term, $$\partial L / \partial c_j$$ is the upstream gradient and $$\partial c_j / \partial v$$ is the local derivative. If $$v$$ is used by two nodes with upstream gradients 2 and 3 and local derivatives 4 and 1, its gradient is $$2 \cdot 4 + 3 \cdot 1 = 11$$.

To use the formula for $$v$$, all the $$\partial L / \partial c_j$$ must be known already. So backpropagation handles each node only after all the nodes that use its result. This order is called **reverse topological order**. Every node is handled once, so the backward pass takes an amount of work similar to the forward pass. For layers made of matrix products it is about twice as much, as we will count below.

## Vector–Jacobian products
In real networks, the operations work on whole vectors, for example the outputs of a layer. The rule stays the same: each input entry adds up one contribution from every output entry that depends on it. Here is a node with two input numbers and two output numbers:

$$
y_1 = x_1 + 2 x_2 , \qquad y_2 = 3 x_1 + 4 x_2 .
$$

Suppose the upstream gradient is $$\partial L / \partial y = (1, 0.5)$$: the loss has slope 1 in $$y_1$$ and slope 0.5 in $$y_2$$. The input $$x_1$$ appears in $$y_1$$ with slope 1 and in $$y_2$$ with slope 3. The input $$x_2$$ appears with slopes 2 and 4. So

$$
\frac{\partial L}{\partial x_1} = 1 \cdot 1 + 0.5 \cdot 3 = 2.5 , \qquad \frac{\partial L}{\partial x_2} = 1 \cdot 2 + 0.5 \cdot 4 = 4 .
$$

A matrix lets us write all these sums at once. In general, a node turns a vector $$x$$ of $$n$$ numbers into a vector $$y = f(x)$$ of $$m$$ numbers. The slopes form a matrix with $$m$$ rows and $$n$$ columns, called the [[Jacobian]] $$J$$. Its entry $$J_{ij} = \partial y_i / \partial x_j$$ says how much output $$i$$ changes with input $$j$$. In the example, its rows are $$(1, 2)$$ and $$(3, 4)$$. The chain rule for one input entry reads

$$
\frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial L}{\partial y_i} \, \frac{\partial y_i}{\partial x_j} .
$$

This multiplies column $$j$$ of $$J$$ with the upstream gradient. Column 1 in the example is $$(1, 3)$$, which gave $$1 \cdot 1 + 3 \cdot 0.5 = 2.5$$. The columns of $$J$$ are the rows of the transpose $$J^\top$$, so for all $$j$$ together we get

$$
\frac{\partial L}{\partial x} = J^\top \frac{\partial L}{\partial y} .
$$

This is called a **vector–Jacobian product** (VJP): the upstream gradient, a vector, is multiplied by the node's Jacobian. In a network of $$K$$ layers, let $$J_1, \dots, J_K$$ be the Jacobians of the layers and $$y_K$$ the output of the last one. Applying the rule layer by layer gives

$$
\frac{\partial L}{\partial x} = J_1^\top J_2^\top \cdots J_K^\top \, \frac{\partial L}{\partial y_K} .
$$

The result does not depend on the order in which we multiply, but the amount of work does. Backpropagation starts from the right, with the vector $$\partial L / \partial y_K$$. Every step is then a matrix times a *vector*, and the result is a vector again. Starting from the left would multiply Jacobian *matrices* with each other. If every layer has 1,000 units, a matrix times a vector takes $$1{,}000^2$$ = 1 million multiplications, and a matrix times a matrix takes $$1{,}000^3$$ = 1 billion.

In practice, **the Jacobian is hardly ever built** as a matrix. Each operation only needs a function that takes the upstream gradient and returns the VJP. Two examples:

- **ReLU** on a vector $$z$$ of 4,096 numbers. Each output depends only on the input at the same place, so $$J$$ would be a matrix with $$4{,}096^2 \approx 16.8$$ million entries that are all 0 except on the diagonal. The VJP needs only 4,096 multiplications: each entry of the upstream gradient is kept if $$z_i > 0$$ and set to 0 otherwise.
- **A linear map** $$y = W x$$. Its Jacobian is $$W$$ itself, so the VJP is $$W^\top \delta$$, where $$\delta$$ is the upstream gradient.

Libraries such as PyTorch contain such a backward function for every operation. The rules for add, multiply and ReLU in the [first section](#gradients-flow-backwards-through-a-graph) are the VJPs of very small nodes.

## Shapes in a dense layer
A **dense layer** (also called fully connected or linear) computes $$z = W h + b$$: every output uses every input. Let it have $$n$$ inputs $$h$$ and $$m$$ outputs $$z$$, so $$W$$ has $$m$$ rows and $$n$$ columns. Call the upstream gradient $$\delta = \partial L / \partial z$$, one number for each output. Output number $$i$$ is $$z_i = \sum_j W_{ij} h_j + b_i$$. The weight $$W_{ij}$$ appears only in $$z_i$$, where it is multiplied by $$h_j$$. The input $$h_j$$ appears in every output $$z_i$$, multiplied by $$W_{ij}$$. So by the multiply and the fan-out rules

$$
\frac{\partial L}{\partial W_{ij}} = \delta_i \, h_j , \qquad \frac{\partial L}{\partial h_j} = \sum_i \delta_i W_{ij} ,
$$

which in matrix form is

$$
\frac{\partial L}{\partial W} = \delta \, h^\top \ (m \times n), \qquad \frac{\partial L}{\partial b} = \delta \ (m), \qquad \frac{\partial L}{\partial h} = W^\top \delta \ (n) .
$$

The sizes are in brackets. The matrix $$\delta h^\top$$ is the **outer product** of the two vectors: every entry of $$\delta$$ times every entry of $$h$$. For a layer with two outputs, three inputs, $$\delta = (-1, 2)$$ and $$h = (3, 0, 1)$$ it is

$$
\delta \, h^\top = \begin{pmatrix} -1 \\ 2 \end{pmatrix} \begin{pmatrix} 3 & 0 & 1 \end{pmatrix} = \begin{pmatrix} -3 & 0 & -1 \\ 6 & 0 & 2 \end{pmatrix} .
$$

The middle column is 0 because the second input was 0: weights that were multiplied by 0 did not affect the loss. In general, a weight gets a large gradient only if its input $$h_j$$ was large *and* the loss is sensitive to its output (large $$\delta_i$$). A gradient always has the same shape as the thing it belongs to, here 2 × 3 like $$W$$, which is a good check when you write code. (The derivation is done entry by entry, with a figure, in [[Matrix Calculus]].)

Two more rules complete an MLP:

- **Activation function.** For $$h = \phi(z)$$, applied to each entry separately, each entry of the upstream gradient is multiplied by the slope at that entry: $$\partial L / \partial z = \partial L / \partial h \odot \phi'(z)$$, where $$\odot$$ means entry by entry.
- **The loss of a classifier.** The last layer outputs one raw score (logit) for each class, the softmax turns the scores into probabilities $$p$$, and the cross-entropy compares $$p$$ with the target $$y$$, which is 1 for the correct class and 0 for the others. Together their gradient is $$\partial L / \partial \text{logits} = p - y$$ (see [[Softmax]]). With $$p = (0.7, 0.2, 0.1)$$ and the second class correct, it is $$(0.7, -0.8, 0.1)$$. This vector is the first $$\delta$$ of the backward pass.

**Mini-batches.** In code, a layer processes a batch of $$B$$ examples at once. Their inputs are the rows of a matrix $$H$$ with $$B$$ rows and $$n$$ columns, and the layer computes $$Z = H W^\top + b$$. The upstream gradient is now also a matrix, $$\Delta = \partial L / \partial Z$$, with $$B$$ rows and $$m$$ columns. Its row $$r$$ holds the $$\delta$$ of example $$r$$, written $$\delta_r$$, and $$h_r$$ is the input of example $$r$$. Then

$$
\frac{\partial L}{\partial W} = \Delta^\top H = \sum_{r=1}^{B} \delta_r h_r^\top , \qquad \frac{\partial L}{\partial b} = \sum_{r=1}^{B} \delta_r , \qquad \frac{\partial L}{\partial H} = \Delta W .
$$

The gradient of $$W$$ is the sum of one outer product for each example, because every example uses the same $$W$$ (the fan-out rule again). The shapes fit: $$\Delta^\top H$$ is $$(m \times B)(B \times n) = m \times n$$, the shape of $$W$$, and $$\Delta W$$ is $$(B \times m)(m \times n) = B \times n$$, the shape of $$H$$.

**Why the backward pass costs twice the forward pass.** Count the FLOPs, the single additions and multiplications. The forward product $$H W^\top$$ has $$B \cdot m$$ entries, and each needs $$n$$ multiplications and about $$n$$ additions, so it costs about $$2Bnm$$ FLOPs. The backward pass needs two products of this size, $$\Delta^\top H$$ for the weights and $$\Delta W$$ for the input. It costs about $$4Bnm$$, twice as much. Forward and backward together are $$6Bnm$$, and the layer has $$nm$$ weights, so that is 6 FLOPs for each weight and each example. The note [[FLOPs and Memory of a Transformer]] uses this number to estimate the cost of training a language model.

## Why backwards, and what it costs in memory
The chain rule can also be applied in the other direction, from the inputs to the loss. One pass then starts at a single parameter (a weight or a bias) and computes how every later value, and finally the loss, changes with this one parameter. This is called *forward mode*. A network with a million parameters would need a million such passes. Going backwards (*reverse mode*) starts at the loss, which is a single number, and one pass gives the derivative with respect to every parameter. Figure 1 compares the two.

The disadvantage of going backwards is memory. The backward pass needs the values from the forward pass: the gradient of $$W$$, for example, is $$\delta h^\top$$ and needs $$h$$. So the outputs of all layers, called the **activations**, must be kept until the backward pass has used them. A method called *activation checkpointing* stores only some of them and computes the others again during the backward pass. It saves memory and costs extra computing time.

<figure class="nb-fig">
<img src="/assets/img/notebook/backpropagation-forward-vs-reverse-mode.png" alt="Two copies of the same computation graph with inputs a and b at the bottom, c and d in the middle and e at the top; edges carry local derivatives dc/da = 1, dc/db = 1, dd/db = 1, de/dc = 2, de/dd = 3. Top copy: nodes hold derivatives with respect to b: da/db = 0, db/db = 1, dc/db = 1, dd/db = 1, de/db = 5. Bottom copy: nodes hold derivatives of e: de/de = 1, de/dc = 2, de/dd = 3, de/da = 2, de/db = 5." width="460" loading="lazy">
<figcaption>Figure 1. Both modes on e = (a + b)(b + 1) at a = 2, b = 1, with c = a + b and d = b + 1; the boxes on the edges are the local derivatives. Since e = c · d with c = 3 and d = 2, they are ∂e/∂c = d = 2 and ∂e/∂d = c = 3. Top, forward mode: one pass upwards, starting at b, gives the derivative of every node with respect to b only, so ∂e/∂a needs a second pass. Bottom, reverse mode: one pass downwards, starting at e, gives both ∂e/∂a = 2 · 1 = 2 and ∂e/∂b = 2 · 1 + 3 · 1 = 5. The value b is used by c and by d, so its two contributions are added.
<span class="nb-credit">Source: Christopher Olah (2015), <a href="https://colah.github.io/posts/2015-08-Backprop/">Calculus on Computational Graphs: Backpropagation</a>, section "Computational Victories" (two figures stacked).</span></figcaption>
</figure>

In training, these stored activations usually take more memory than the weights, because every example in the batch has its own activations, while the weights are stored once (see [[FLOPs and Memory of a Transformer]]).

Gradients can also be very small numbers. The 16-bit number format fp16, which is used to save memory and time, rounds numbers below about $$3 \cdot 10^{-8}$$ to 0. [[Mixed-Precision Training]] therefore multiplies the loss by a large number first, which makes all gradients larger by the same factor, and divides by it again before the update.

## Vanishing and exploding gradients
On its way back, the gradient is multiplied by one Jacobian after another. Suppose each layer makes the length (the norm) of the gradient about $$\rho$$ times as long. After $$K$$ layers it is $$\rho^K$$ times as long, so even values close to 1 have a strong effect in a deep network. With 50 layers, $$0.9^{50} \approx 0.005$$: only 0.5% of the gradient reaches the first layer. It **vanishes**, and the first layers hardly learn. And $$1.1^{50} \approx 117$$: the gradient **explodes**, and the steps for the first layers become far too large.

What determines $$\rho$$? Take a network whose layers compute $$h^{(\ell)} = \phi(z^{(\ell)})$$ with $$z^{(\ell)} = W^{(\ell)} h^{(\ell-1)}$$, where $$\ell$$ is the number of the layer. The Jacobian of layer $$\ell$$ is

$$
J_\ell = \mathrm{diag}\big(\phi'(z^{(\ell)})\big) W^{(\ell)} ,
$$

where $$\mathrm{diag}(\cdot)$$ is a matrix with these slopes on the diagonal and 0 everywhere else. So $$\rho$$ depends on two things: the slopes of the activation function and the size of the weights. The slope of the sigmoid is at most $$\tfrac14$$. Over ten sigmoid layers, the slopes alone therefore leave at most $$(\tfrac14)^{10} \approx 10^{-6}$$, one millionth, of the gradient.

Three common remedies try to keep $$\rho$$ close to 1:

- [[ReLU]] has slope exactly 1 for positive inputs.
- He initialization chooses the size of the random starting weights so that the factor of each layer is 1 on average ([[Initialization and Normalization]], the next note).
- Normalization layers rescale the activations in every layer (same note).

[[Residual Connections]] use another idea. A residual layer computes a change $$f(x)$$ and adds its input to it, $$y = x + f(x)$$. Here $$x$$ is used twice, once directly and once inside $$f$$, so by the fan-out rule two gradients are added. With $$J_f$$ for the Jacobian of $$f$$:

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} + J_f^\top \frac{\partial L}{\partial y} .
$$

The first term is the upstream gradient itself. It reaches $$x$$ unchanged, even if $$J_f$$ is so small that the second term is almost 0.

A recurrent network, or [[RNN]], reads a sequence one step at a time and uses the same weights at every step. To train it, the steps are written one after the other as one long graph, like a network with one layer per step, and backpropagation runs through that graph. This is called *backpropagation through time*. The gradient is multiplied by the *same* weight matrix at every step. If the largest [[Eigenvalues|eigenvalue]] of this matrix has size 1.1, the gradient can grow about 1.1 times per step, and if it has size 0.9, it shrinks. So long sequences have the same problem as deep networks.

Against exploding gradients, RNNs and Transformers use **gradient clipping**. You choose a largest allowed length, for example 1. If the whole gradient, with the entries for all weights, is longer than that, it is shortened to this length and keeps its direction: a gradient of length 5 is divided by 5. The [[RNN]] note gives the formula, and [[Debugging Training]] shows how to use it.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For $$\hat y = w_2 \, \mathrm{ReLU}(w_1 x + b_1)$$ with $$L = \tfrac12 (\hat y - y)^2$$, take $$x = 1$$, $$y = 1$$, $$w_1 = 2$$, $$b_1 = 0$$, $$w_2 = 1$$. Compute $$\partial L / \partial w_2$$ and $$\partial L / \partial w_1$$.</summary>

Write $$z = w_1 x + b_1$$ and $$h = \mathrm{ReLU}(z)$$ as in the example above. Forward: $$z = 2 \cdot 1 + 0 = 2$$, $$h = 2$$, $$\hat y = 1 \cdot 2 = 2$$, $$L = \tfrac12 (2 - 1)^2 = 0.5$$. Backward: $$\partial L / \partial \hat y = 2 - 1 = 1$$, so $$\partial L / \partial w_2 = 1 \cdot h = 2$$ and $$\partial L / \partial h = 1 \cdot w_2 = 1$$. The ReLU is active ($$z > 0$$), so $$\partial L / \partial z = 1$$ and $$\partial L / \partial w_1 = 1 \cdot x = 1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A training loop in PyTorch calls `loss.backward()` and `optimizer.step()` every step but never calls `optimizer.zero_grad()`. What goes wrong?</summary>

PyTorch adds each new gradient to the stored one (`+=`), so each step's gradient is added to all the previous ones. The update then uses the sum of all past gradients, most of which were computed for weights that have changed since then. The steps point in outdated directions and often become much too large, so the loss can jump up and down or grow.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A value $$v = 2$$ feeds two nodes, $$c_1 = 3v$$ and $$c_2 = v^2$$. If $$\partial L / \partial c_1 = 1$$ and $$\partial L / \partial c_2 = 0.5$$, what is $$\partial L / \partial v$$?</summary>

The value $$v$$ is used twice, so the two gradients are added. The slope of $$3v$$ is 3, and the slope of $$v^2$$ is $$2v = 4$$:

$$
\frac{\partial L}{\partial v} = 1 \cdot 3 + 0.5 \cdot 4 = 3 + 2 = 5 .
$$

</details>

## Learn more
- [colah, Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/): why reverse mode beats forward mode, with clear graph pictures.
- [CS231n course notes](https://cs231n.github.io/): "Backpropagation, Intuitions" (the rules for add, multiply and max, and how to split a long formula into small steps).
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): lecture 1 builds micrograd, a tiny program that computes gradients automatically, from scratch; the "becoming a backprop ninja" lecture does it by hand for an MLP.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): the chapters "Backpropagation, intuitively" and "Backpropagation calculus".
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 6, section 6.5 (Back-Propagation and Other Differentiation Algorithms).
