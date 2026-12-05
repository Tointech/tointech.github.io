---
title: Backpropagation
status: leaf
updated: 2026-12-05
order: 3
tags: [deep-learning, optimization]
---
> **Why it matters.** [[Gradient Descent]] needs the derivative of the loss with respect to *every* weight, and a modern network has millions to billions of them. Backpropagation computes all of these derivatives in one backward sweep that costs only about twice a forward pass. It is nothing more than the [[Chain Rule]] applied in a clever order, and it is what every deep learning framework does when you call `loss.backward()`.

**Builds on:** [[Chain Rule]] · [[Gradients]] · [[Jacobian]] · [[Neural Networks]] · [[Stochastic Gradient Descent]]<br>**Leads to:** [[Initialization and Normalization]] · [[Residual Connections]] · [[RNN]] · [[Transformer]]
{: .nb-path}

## Intuition
Write the computation as a **graph**: inputs and weights flow through simple operations (multiply, add, ReLU, ...) to a single number, the loss. The forward pass computes and *stores* the value at every node.

The backward pass then answers, for every node, "if this value went up a little, how much would the loss go up?". It starts at the loss (whose gradient with respect to itself is 1) and walks the graph backwards. Each node receives a gradient from above (the **upstream** gradient), multiplies it by its own **local** derivative, and passes the result down to its inputs. No node needs to know anything about the rest of the network: this locality is what makes backprop simple and fast.

A few local rules cover most of what you will see:

- **add** $$z = a + b$$: passes the upstream gradient unchanged to both inputs;
- **multiply** $$z = a b$$: sends $$\text{upstream} \times b$$ to $$a$$ and $$\text{upstream} \times a$$ to $$b$$ (it swaps the inputs);
- **ReLU** $$z = \max(0, a)$$: passes the gradient through if $$a > 0$$, blocks it (sends 0) otherwise;
- **fan-out**: if a value feeds several nodes, the gradients coming back from them are *added*.

## The idea
Let $$v$$ be any intermediate value and let $$c_1, \dots, c_k$$ be the nodes that use it. The multivariable chain rule gives

$$
\frac{\partial L}{\partial v} = \sum_{j=1}^{k} \frac{\partial L}{\partial c_j} \, \frac{\partial c_j}{\partial v} .
$$

Backprop evaluates this for every node, visiting nodes in **reverse topological order** (every node after all the nodes that use it), so that each $$\partial L / \partial c_j$$ is ready when needed. Every node is visited once, so the backward pass costs about the same as the forward pass, a small constant multiple of it (roughly 2× in FLOPs for matrix multiplies).

**For a dense layer** $$z = W h + b$$ with upstream gradient $$\delta = \partial L / \partial z$$ (a vector), the local rules become matrix products:

$$
\frac{\partial L}{\partial W} = \delta \, h^\top, \qquad \frac{\partial L}{\partial b} = \delta, \qquad \frac{\partial L}{\partial h} = W^\top \delta .
$$

The weight gradient is an outer product of "error at the output" and "activity at the input"; the gradient passed down is the error sent backwards through the transposed weights. For an elementwise activation $$h = \phi(z)$$, the gradient is multiplied elementwise: $$\partial L / \partial z = \partial L / \partial h \odot \phi'(z)$$.

**Why backwards?** The loss is one scalar and there are many parameters. Going backwards from the single output gets every parameter's derivative in one sweep (*reverse-mode* automatic differentiation). Going forwards would need one sweep per parameter. The price is memory: all forward activations must be kept until the backward pass uses them.

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="Computation graph of a tiny network with forward values above each edge and backward gradients below">
<line class="ax" x1="172.0" y1="100.0" x2="254.0" y2="100.0"/><polygon class="ax fm" points="254.0,100.0 246.0,104.0 246.0,96.0"/>
<rect class="c3 fb" x="197.5" y="73" width="45.0" height="19" rx="4"/><text class="ts tc" x="220.0" y="87">z = 3</text><rect class="c2 fb" x="201.1" y="107" width="37.8" height="19" rx="4"/><text class="ts tc" x="220.0" y="121">−0.5</text>
<line class="ax" x1="322.0" y1="100.0" x2="398.0" y2="100.0"/><polygon class="ax fm" points="398.0,100.0 390.0,104.0 390.0,96.0"/>
<rect class="c3 fb" x="337.5" y="73" width="45.0" height="19" rx="4"/><text class="ts tc" x="360.0" y="87">h = 3</text><rect class="c2 fb" x="341.1" y="107" width="37.8" height="19" rx="4"/><text class="ts tc" x="360.0" y="121">−0.5</text>
<line class="ax" x1="442.0" y1="100.0" x2="509.0" y2="100.0"/><polygon class="ax fm" points="509.0,100.0 501.0,104.0 501.0,96.0"/>
<rect class="c3 fb" x="452.8" y="73" width="59.4" height="19" rx="4"/><text class="ts tc" x="482.5" y="87">ŷ = 1.5</text><rect class="c2 fb" x="470.8" y="107" width="23.4" height="19" rx="4"/><text class="ts tc" x="482.5" y="121">−1</text>
<line class="ax" x1="583.0" y1="100.0" x2="612.0" y2="100.0"/><polygon class="ax fm" points="612.0,100.0 604.0,104.0 604.0,96.0"/>
<text class="tb" x="616" y="105">L</text>
<rect class="c3 fb" x="583.0" y="73" width="30.0" height="19" rx="4"/><text class="ts tc" x="598.0" y="87">0.5</text><rect class="c2 fb" x="583.0" y="107" width="30.0" height="19" rx="4"/><text class="ts tc" x="598.0" y="121">1</text>
<text class="tb tc" x="40" y="60">x</text>
<text class="tb tc" x="40" y="155">w₁</text>
<text class="tb tc" x="420" y="205">w₂</text>
<text class="tb tc" x="545" y="205">y</text>
<line class="ax" x1="52.0" y1="58.0" x2="130.0" y2="92.0"/><polygon class="ax fm" points="130.0,92.0 121.1,92.5 124.3,85.1"/>
<rect class="c3 fb" x="75.0" y="30" width="26.0" height="19" rx="4"/><text class="ts tc" x="88.0" y="44">2</text><rect class="c2 fb" x="99.0" y="38" width="46.0" height="19" rx="4"/><text class="ts tc" x="122.0" y="52">−0.75</text>
<line class="ax" x1="55.0" y1="147.0" x2="130.0" y2="108.0"/><polygon class="ax fm" points="130.0,108.0 124.7,115.2 121.1,108.1"/>
<rect class="c3 fb" x="69.0" y="142" width="30.0" height="19" rx="4"/><text class="ts tc" x="84.0" y="156">1.5</text><rect class="c2 fb" x="107.0" y="150" width="30.0" height="19" rx="4"/><text class="ts tc" x="122.0" y="164">−1</text>
<line class="ax" x1="420.0" y1="186.0" x2="420.0" y2="122.0"/><polygon class="ax fm" points="420.0,122.0 424.0,130.0 416.0,130.0"/>
<rect class="c3 fb" x="380.0" y="150" width="30.0" height="19" rx="4"/><text class="ts tc" x="395.0" y="164">0.5</text><rect class="c2 fb" x="435.0" y="150" width="30.0" height="19" rx="4"/><text class="ts tc" x="450.0" y="164">−3</text>
<line class="ax" x1="545.0" y1="186.0" x2="545.0" y2="122.0"/><polygon class="ax fm" points="545.0,122.0 549.0,130.0 541.0,130.0"/>
<rect class="c3 fb" x="505.0" y="150" width="30.0" height="19" rx="4"/><text class="ts tc" x="520.0" y="164">2.5</text>
<ellipse class="fm" cx="150" cy="100" rx="22" ry="22"/><ellipse class="ax" cx="150" cy="100" rx="22" ry="22"/><text class="t tc" x="150" y="105">×</text>
<ellipse class="fm" cx="290" cy="100" rx="36" ry="22"/><ellipse class="ax" cx="290" cy="100" rx="36" ry="22"/><text class="t tc" x="290" y="105">ReLU</text>
<ellipse class="fm" cx="420" cy="100" rx="22" ry="22"/><ellipse class="ax" cx="420" cy="100" rx="22" ry="22"/><text class="t tc" x="420" y="105">×</text>
<ellipse class="fm" cx="545" cy="100" rx="36" ry="22"/><ellipse class="ax" cx="545" cy="100" rx="36" ry="22"/><text class="t tc" x="545" y="105">½(·−y)²</text>
<rect class="c3 fb" x="150" y="222" width="22" height="14" rx="4"/><text class="ts" x="178" y="233">forward value</text>
<rect class="c2 fb" x="290" y="222" width="22" height="14" rx="4"/><text class="ts" x="318" y="233">backward: ∂L/∂(that edge)</text>
</svg>
<figcaption>Figure 1. Computation graph of ŷ = w₂·ReLU(w₁·x) with loss L = ½(ŷ − y)². Green boxes are values from the forward pass (left to right); orange boxes are gradients ∂L/∂(·) from the backward pass (right to left). Every orange number is the orange number to its right times one local derivative.</figcaption>
</figure>

## Worked example
Take the tiny network of Figure 1 with input $$x = 2$$, target $$y = 2.5$$ and weights $$w_1 = 1.5$$, $$w_2 = 0.5$$.

**Forward pass** (store every value):

- $$z = w_1 x = 1.5 \cdot 2 = 3$$
- $$h = \mathrm{ReLU}(z) = 3$$
- $$\hat y = w_2 h = 0.5 \cdot 3 = 1.5$$
- $$L = \tfrac12 (\hat y - y)^2 = \tfrac12 (1.5 - 2.5)^2 = 0.5$$

**Backward pass** (each line = upstream gradient × local derivative):

- $$\partial L / \partial \hat y = \hat y - y = -1$$
- $$\partial L / \partial w_2 = (-1) \cdot h = -3$$ and $$\partial L / \partial h = (-1) \cdot w_2 = -0.5$$ (multiply node swaps its inputs)
- $$\partial L / \partial z = (-0.5) \cdot 1 = -0.5$$ (ReLU is active because $$z = 3 > 0$$)
- $$\partial L / \partial w_1 = (-0.5) \cdot x = -1$$ and $$\partial L / \partial x = (-0.5) \cdot w_1 = -0.75$$

**Check numerically.** Nudge $$w_1$$ to $$1.501$$: then $$\hat y = 0.5 \cdot 3.002 = 1.501$$ and $$L = \tfrac12 (0.999)^2 = 0.4990005$$, a change of $$-0.0009995 \approx -1 \times 0.001$$. Matches.

**Use it.** One gradient-descent step with $$\eta = 0.1$$ gives $$w_1 = 1.5 + 0.1 = 1.6$$ and $$w_2 = 0.5 + 0.3 = 0.8$$. Now $$\hat y = 0.8 \cdot 3.2 = 2.56$$ and $$L = \tfrac12 (0.06)^2 = 0.0018$$, down from 0.5.

## Where it shows up
- Every [[Neural Networks|neural network]] trained with [[SGD]] or [[Adam]] gets its gradients this way; frameworks (PyTorch, JAX) build the graph automatically.
- [[RNN|Recurrent networks]] are trained by *backpropagation through time*: unroll the loop and backprop through the unrolled graph.
- Repeated multiplication by local derivatives is why gradients vanish or explode in deep stacks, which motivates [[Activation Functions|ReLU]], [[Initialization and Normalization]] and the [[Residual Connections|residual connections]] of ResNets and the [[Transformer]].
- Storing activations for the backward pass dominates training memory; see [[FLOPs and Memory of a Transformer]] (backward ≈ 2× forward FLOPs) and [[Mixed-Precision Training]] (loss scaling keeps tiny fp16 gradients from rounding to zero).
- [[Policy Gradients]] and [[Diffusion Models]] are trained by backprop through very different losses; the machinery is the same.

## Pitfalls
- **Forgetting to add at fan-out.** A weight used in several places (shared weights, a residual branch) gets the *sum* of its gradients; in code, gradients are accumulated with `+=`, which is also why PyTorch needs `optimizer.zero_grad()` each step.
- **Not checking gradients.** When writing a backward pass by hand, compare with a centred finite difference $$(L(w + \epsilon) - L(w - \epsilon))/(2\epsilon)$$ on a few weights.
- **Thinking backprop is the learning rule.** Backprop only computes gradients; the update is done by the optimizer.

## Learn more
- [colah, Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/): why reverse mode beats forward mode, with clear graph pictures.
- [CS231n course notes](https://cs231n.github.io/): "Backpropagation, Intuitions" (the add/multiply/max gate rules and staged computation).
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): lecture 1 builds micrograd, a tiny autograd engine, from scratch; the "becoming a backprop ninja" lecture does it by hand for an MLP.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): the chapters "What is backpropagation really doing?" and "Backpropagation calculus".
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 6, section 6.5 (Back-Propagation and Other Differentiation Algorithms).
