---
title: Backpropagation
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 3
tags: [deep-learning, optimization]
---
> **Why it matters.** [[Gradient Descent]] needs the derivative of the loss with respect to *every* weight, and a modern network has millions to billions of them. Backpropagation computes all of these derivatives in one backward sweep that costs only about twice a forward pass. It is nothing more than the [[Chain Rule]] applied in a clever order, and it is what every deep learning framework does when you call `loss.backward()`.

**Builds on:** [[Chain Rule]] · [[Gradients]] · [[Jacobian]] · [[Neural Networks]] · [[Stochastic Gradient Descent]]<br>**Leads to:** [[Initialization and Normalization]] · [[Residual Connections]] · [[RNN]] · [[Transformer]] · [[PyTorch Essentials]]
{: .nb-path}

## Gradients flow backwards through a graph
Write the computation as a **graph**: inputs and weights flow through simple operations (multiply, add, ReLU, ...) to a single number, the loss. The forward pass computes and *stores* the value at every node.

The backward pass then answers, for every node, "if this value went up a little, how much would the loss go up?". It starts at the loss (whose gradient with respect to itself is 1) and walks the graph backwards. Each node receives a gradient from above (the **upstream** gradient), multiplies it by its own **local** derivative, and passes the result down to its inputs. No node needs to know anything about the rest of the network: this locality is what makes backprop simple and fast.

A few local rules cover most of what you will see:

- **add** $$z = a + b$$: passes the upstream gradient unchanged to both inputs;
- **multiply** $$z = a b$$: sends $$\text{upstream} \times b$$ to $$a$$ and $$\text{upstream} \times a$$ to $$b$$ (it swaps the inputs);
- **ReLU** $$z = \max(0, a)$$: passes the gradient through if $$a > 0$$, blocks it (sends 0) otherwise;
- **fan-out**: if a value feeds several nodes, the gradients coming back from them are *added*.

A weight or value used in several places (shared weights, the input of a residual block) therefore gets the *sum* of its gradients. In code, gradients are accumulated with `+=`, which is also why PyTorch needs `optimizer.zero_grad()` each step.

## Backprop on a tiny network by hand
Take the tiny network $$\hat y = w_2 \, \mathrm{ReLU}(w_1 x + b_1)$$ (the widget below shows the same graph) with input $$x = 2$$, target $$y = 2.5$$, weights $$w_1 = 1.5$$, $$w_2 = 0.5$$ and bias $$b_1 = 0$$.

**Forward pass** (store every value):

- $$z = w_1 x + b_1 = 1.5 \cdot 2 + 0 = 3$$.
- $$h = \mathrm{ReLU}(z) = 3$$.
- $$\hat y = w_2 h = 0.5 \cdot 3 = 1.5$$.
- $$L = \tfrac12 (\hat y - y)^2 = \tfrac12 (1.5 - 2.5)^2 = 0.5$$.

**Backward pass** (each line = upstream gradient × local derivative):

- $$\partial L / \partial \hat y = \hat y - y = -1$$.
- $$\partial L / \partial w_2 = (-1) \cdot h = -3$$ and $$\partial L / \partial h = (-1) \cdot w_2 = -0.5$$ (multiply node swaps its inputs)
- $$\partial L / \partial z = (-0.5) \cdot 1 = -0.5$$ (ReLU is active because $$z = 3 > 0$$), and $$\partial L / \partial b_1 = \partial L / \partial z = -0.5$$ (the add node passes it on unchanged)
- $$\partial L / \partial w_1 = (-0.5) \cdot x = -1$$ and $$\partial L / \partial x = (-0.5) \cdot w_1 = -0.75$$.

**Check numerically.** Nudge $$w_1$$ to $$1.501$$: then $$\hat y = 0.5 \cdot 3.002 = 1.501$$ and $$L = \tfrac12 (0.999)^2 = 0.4990005$$, a change of $$-0.0009995 \approx -1 \times 0.001$$. Matches. Whenever you write a backward pass by hand, run this check on a few weights, preferably with the centred difference $$(L(w + \epsilon) - L(w - \epsilon))/(2\epsilon)$$ (the widget reports it for $$w_1$$).

**Use it.** One gradient-descent step with $$\eta = 0.1$$ gives $$w_1 = 1.5 + 0.1 = 1.6$$, $$b_1 = 0 + 0.05 = 0.05$$ and $$w_2 = 0.5 + 0.3 = 0.8$$. Now $$z = 1.6 \cdot 2 + 0.05 = 3.25$$, $$\hat y = 0.8 \cdot 3.25 = 2.6$$ and $$L = \tfrac12 (0.1)^2 = 0.005$$, down from 0.5. Note the division of labour: backprop only computed the gradients; the update rule belongs to the optimizer ([[Gradient Descent]], [[Adam]]).

<figure class="nb-fig">
<div class="nb-widget" data-widget="backprop" data-config='{"x":2,"w1":1.5,"b1":0,"w2":0.5,"y":2.5,"backward":true}'></div>
<figcaption>Try it: the computation graph of ŷ = w₂·ReLU(w₁x + b₁) with loss L = ½(ŷ − y)². Green boxes are forward values (left to right), orange boxes are gradients ∂L/∂(·) from the backward pass (right to left); click an edge to see its orange number written as upstream gradient × local derivative. Drag b₁ negative until the ReLU switches off and watch the gradients of w₁ and b₁ drop to zero.</figcaption>
</figure>

## The chain rule on a graph
Let $$v$$ be any intermediate value and let $$c_1, \dots, c_k$$ be the nodes that use it. The multivariable chain rule gives

$$
\frac{\partial L}{\partial v} = \sum_{j=1}^{k} \frac{\partial L}{\partial c_j} \, \frac{\partial c_j}{\partial v} .
$$

Backprop evaluates this for every node, visiting nodes in **reverse topological order** (every node after all the nodes that use it), so that each $$\partial L / \partial c_j$$ is ready when needed. Every node is visited once, so the backward pass costs a small constant multiple of the forward pass (about 2× in FLOPs for matrix multiplies, as shown below).

## Vector–Jacobian products
Real nodes take and return vectors, so it pays to write the same rule with matrices. A node maps $$x \in \mathbb{R}^{n}$$ to $$y = f(x) \in \mathbb{R}^{m}$$. Its [[Jacobian]] $$J = \partial y / \partial x$$ is the $$m \times n$$ matrix with entries $$J_{ij} = \partial y_i / \partial x_j$$. For the scalar loss $$L$$, the chain rule for one input coordinate reads

$$
\frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial L}{\partial y_i} \, \frac{\partial y_i}{\partial x_j} ,
$$

and stacking all $$j$$ gives

$$
\frac{\partial L}{\partial x} = J^\top \frac{\partial L}{\partial y} .
$$

This is a **vector–Jacobian product** (VJP): the upstream gradient (a vector) times the node's Jacobian. A network of $$K$$ layers chains them,

$$
\frac{\partial L}{\partial x} = J_1^\top J_2^\top \cdots J_K^\top \, \frac{\partial L}{\partial y_K} ,
$$

and backprop evaluates this product from the right. Every step is then a matrix times a *vector*; going from the left would multiply Jacobian *matrices* together, which is far more expensive.

The key practical point: **the Jacobian is never built.** Each operation only needs a function that maps the upstream gradient to the VJP. For a ReLU on a 4,096-dimensional vector, $$J$$ would be a 4,096 × 4,096 diagonal matrix (16.8 million entries, at most 4,096 of them nonzero); its VJP is just "multiply elementwise by $$\mathbb{1}[z > 0]$$". For a linear map $$y = W x$$, $$J = W$$ and the VJP is $$W^\top \delta$$. Every framework operation ships exactly such a backward function; the local rules in the [first section](#gradients-flow-backwards-through-a-graph) (add, multiply, ReLU) are VJPs of tiny nodes.

## A dense layer: shape bookkeeping
For $$z = W h + b$$ with $$W \in \mathbb{R}^{m \times n}$$ and upstream gradient $$\delta = \partial L / \partial z \in \mathbb{R}^{m}$$, write one coordinate: $$z_i = \sum_j W_{ij} h_j + b_i$$. The weight $$W_{ij}$$ appears only in $$z_i$$, with slope $$h_j$$; the input $$h_j$$ appears in every $$z_i$$, with slope $$W_{ij}$$. Hence

$$
\frac{\partial L}{\partial W_{ij}} = \delta_i \, h_j , \qquad \frac{\partial L}{\partial h_j} = \sum_i \delta_i W_{ij} ,
$$

which in matrix form is

$$
\frac{\partial L}{\partial W} = \delta \, h^\top \ (m \times n), \qquad \frac{\partial L}{\partial b} = \delta \ (m), \qquad \frac{\partial L}{\partial h} = W^\top \delta \ (n) .
$$

A gradient always has the shape of the variable it belongs to, and that alone nearly forces the formulas: the only way to make an $$m \times n$$ matrix from $$\delta$$ ($$m$$) and $$h$$ ($$n$$) is the outer product $$\delta h^\top$$. Read it as "error at the output times activity at the input": a weight changes a lot only if its input was active *and* its output was wrong. (The derivation is done entry by entry, with a figure, in [[Matrix Calculus]].)

For an elementwise activation $$h = \phi(z)$$, the gradient is multiplied elementwise: $$\partial L / \partial z = \partial L / \partial h \odot \phi'(z)$$. At the top of a classifier, softmax and cross-entropy combine into the simplest VJP of all, $$\partial L / \partial \text{logits} = p - y$$ (predicted minus one-hot target, see [[Softmax]]); that vector is the first $$\delta$$ of the backward pass.

**Mini-batches.** In code, a batch of $$B$$ inputs is stored as rows, $$H \in \mathbb{R}^{B \times n}$$, and the layer is $$Z = H W^\top + b$$. With $$\Delta = \partial L / \partial Z \in \mathbb{R}^{B \times m}$$ (row $$r$$ holds the $$\delta$$ of example $$r$$):

$$
\frac{\partial L}{\partial W} = \Delta^\top H = \sum_{r=1}^{B} \delta_r h_r^\top , \qquad \frac{\partial L}{\partial b} = \sum_{r=1}^{B} \delta_r , \qquad \frac{\partial L}{\partial H} = \Delta W .
$$

The weight gradient sums the per-example outer products, because the same $$W$$ is used by every example (fan-out again). Check shapes: $$\Delta^\top H$$ is $$(m \times B)(B \times n) = m \times n$$, and $$\Delta W$$ is $$(B \times m)(m \times n) = B \times n$$.

**Where the "2×" comes from.** The forward product $$H W^\top$$ costs about $$2Bnm$$ FLOPs. The backward pass needs two products of the same size, $$\Delta^\top H$$ for the weights and $$\Delta W$$ for the input, so it costs about $$4Bnm$$: twice the forward pass. This is the factor behind "training costs 6 FLOPs per parameter per token" in [[FLOPs and Memory of a Transformer]].

## Why backwards, and what it costs in memory
The loss is one scalar and there are many parameters. Going backwards from the single output gets every parameter's derivative in one sweep (*reverse-mode* automatic differentiation). Going forwards would need one sweep per parameter (Figure 1). The price is memory: all forward activations must be kept until the backward pass uses them. *Activation checkpointing* trades compute for memory: it stores only some activations and recomputes the others during the backward pass.

<figure class="nb-fig">
<img src="/assets/img/notebook/backpropagation-forward-vs-reverse-mode.png" alt="Two copies of the same computation graph with inputs a and b at the bottom, c and d in the middle and e at the top; edges carry local derivatives dc/da = 1, dc/db = 1, dd/db = 1, de/dc = 2, de/dd = 3. Top copy: nodes hold derivatives with respect to b: da/db = 0, db/db = 1, dc/db = 1, dd/db = 1, de/db = 5. Bottom copy: nodes hold derivatives of e: de/de = 1, de/dc = 2, de/dd = 3, de/da = 2, de/db = 5." width="460" loading="lazy">
<figcaption>Figure 1. Both modes on e = (a + b)(b + 1) at a = 2, b = 1, with c = a + b and d = b + 1; the boxes on the edges are the local derivatives. Top, forward mode seeded at b: one upward sweep gives the derivative of every node with respect to b only, so ∂e/∂a needs a second sweep. Bottom, reverse mode seeded at e: one downward sweep gives ∂e/∂a = 2 and ∂e/∂b = 5 together. With one loss and millions of parameters, reverse mode needs one sweep where forward mode needs millions.
<span class="nb-credit">Source: Christopher Olah (2015), <a href="https://colah.github.io/posts/2015-08-Backprop/">Calculus on Computational Graphs: Backpropagation</a>, section "Computational Victories" (two figures stacked).</span></figcaption>
</figure>

Those stored activations, not the weights, usually dominate training memory; see [[FLOPs and Memory of a Transformer]]. Gradients can also be tiny, which is why [[Mixed-Precision Training]] scales the loss up so that fp16 gradients do not round to zero.

## Vanishing and exploding gradients
For a plain deep network $$h^{(\ell)} = \phi(W^{(\ell)} h^{(\ell-1)})$$, each layer's Jacobian is $$J_\ell = \mathrm{diag}\big(\phi'(z^{(\ell)})\big) W^{(\ell)}$$, and the gradient reaching the first layer is the product of all of them, as in the VJP chain above. If each factor scales the gradient's norm by roughly $$\rho$$, then after $$K$$ layers the scale is $$\rho^K$$: with 50 layers, $$0.9^{50} \approx 0.005$$ and $$1.1^{50} \approx 117$$. A sigmoid makes it worse, since $$\sigma'(z) \le \tfrac14$$: ten sigmoid layers can shrink the gradient by $$4^{-10} \approx 10^{-6}$$.

The cures all aim at $$\rho \approx 1$$: [[ReLU]] has slope exactly 1 where it is active; He initialisation sets the weight scale so the per-layer factor is 1 on average (derived in [[Neural Networks]]); normalization rescales activations at every layer ([[Initialization and Normalization]]). [[Residual Connections]] change the Jacobian itself: for $$y = x + f(x)$$,

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} + J_f^\top \frac{\partial L}{\partial y} ,
$$

so the upstream gradient always reaches $$x$$ unchanged through the identity term, however small $$J_f$$ is.

Recurrent networks are trained by *backpropagation through time*: unroll the loop over the sequence and backprop through the unrolled graph. In an [[RNN]] the *same* matrix is therefore multiplied at every time step, so the gradient behaves like powers of that matrix and grows or shrinks with the magnitude of its largest [[Eigenvalues|eigenvalue]].

The standard guard against the exploding side, in RNNs and Transformers alike, is **gradient clipping**: if the norm of the whole gradient exceeds a threshold, scale the gradient down to that norm before the update (the [[RNN]] note gives the formula, [[Debugging Training]] shows how to use it).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For $$\hat y = w_2 \, \mathrm{ReLU}(w_1 x + b_1)$$ with $$L = \tfrac12 (\hat y - y)^2$$, take $$x = 1$$, $$y = 1$$, $$w_1 = 2$$, $$b_1 = 0$$, $$w_2 = 1$$. Compute $$\partial L / \partial w_2$$ and $$\partial L / \partial w_1$$.</summary>

Forward: $$z = 2$$, $$h = 2$$, $$\hat y = 2$$, $$L = 0.5$$. Backward: $$\partial L / \partial \hat y = 2 - 1 = 1$$, so $$\partial L / \partial w_2 = 1 \cdot h = 2$$ and $$\partial L / \partial h = 1 \cdot w_2 = 1$$. The ReLU is active ($$z > 0$$), so $$\partial L / \partial z = 1$$ and $$\partial L / \partial w_1 = 1 \cdot x = 1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why do we compute derivatives backwards from the loss rather than forwards from the inputs?</summary>

There is one scalar loss and many parameters. One backward sweep from the loss gives the derivative with respect to every parameter at once, while a forward sweep gives the derivatives with respect to only one input, so forward mode would need one sweep per parameter (see [Why backwards, and what it costs in memory](#why-backwards-and-what-it-costs-in-memory)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A training loop in PyTorch calls `loss.backward()` and `optimizer.step()` every step but never calls `optimizer.zero_grad()`. What goes wrong?</summary>

Frameworks accumulate gradients with `+=`, so each step's gradient is added to all the previous ones. The update then uses the running sum of every past gradient instead of the current one, and training soon behaves erratically.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A value $$v = 2$$ feeds two nodes, $$c_1 = 3v$$ and $$c_2 = v^2$$. If $$\partial L / \partial c_1 = 1$$ and $$\partial L / \partial c_2 = 0.5$$, what is $$\partial L / \partial v$$?</summary>

Gradients from the branches of a fan-out are added:

$$
\frac{\partial L}{\partial v} = 1 \cdot 3 + 0.5 \cdot 2v = 3 + 2 = 5 .
$$

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does training a network on a batch need far more memory than running inference on the same batch?</summary>

The backward pass needs the forward values of every layer (for example $$h$$ in $$\partial L / \partial W = \delta h^\top$$), so all activations must be kept until it uses them. Inference can discard each activation as soon as the next layer has read it. Activation checkpointing trades this memory for recomputation.

</details>

## Learn more
- [colah, Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/): why reverse mode beats forward mode, with clear graph pictures.
- [CS231n course notes](https://cs231n.github.io/): "Backpropagation, Intuitions" (the add/multiply/max gate rules and staged computation).
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): lecture 1 builds micrograd, a tiny autograd engine, from scratch; the "becoming a backprop ninja" lecture does it by hand for an MLP.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): the chapters "Backpropagation, intuitively" and "Backpropagation calculus".
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 6, section 6.5 (Back-Propagation and Other Differentiation Algorithms).
