---
title: Chain Rule
updated: 2027-01-01
order: 3
tags: [calculus]
---

> **Why it matters.** A neural network is a long chain of simple functions: multiply, add, apply a nonlinearity, repeat, then compute a loss. The chain rule says how to get the derivative of the whole chain from the derivatives of its pieces. Backpropagation, the algorithm used to train deep networks, applies the chain rule in an efficient order.

**Builds on:** [[Derivatives]] · [[Partial Derivatives and Gradients]] · [[Matrices]]<br>**Leads to:** [[Jacobian, Hessian and Matrix Calculus]] · [[Backpropagation]] · [[Neural Networks]]
{: .nb-path}

## Rates multiply

A chain of functions works like a chain of gears. If gear $$u$$ turns 3 times as fast as gear $$x$$, and gear $$z$$ turns 2 times as fast as $$u$$, then $$z$$ turns $$3 \times 2 = 6$$ times as fast as $$x$$. The rates multiply. This is the chain rule.

Functions do the same. Take $$z = \sin(x^2)$$. It is two machines in a row: the first squares $$x$$ to make $$u$$, the second takes the sine of $$u$$ to make $$z$$.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/chain-rule.svg" alt="" width="120" height="84">
<div markdown="1">

**One small push.** Push $$x$$ a little to the right, from 1 to 1.3. How far does $$u$$ move? And how far does $$z$$ move?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="chain" data-config='{"fn":"sin","x":1,"h":0.3}'></div>
<figcaption>Press the button and follow the coloured bar. All three rulers have the same scale, so its length is the size of the nudge. Then make Δx smaller and compare the two numbers at the bottom.</figcaption>
</figure>

What to notice:

- **The nudge changes length at each machine.** The first stretches it, the second shrinks it.
- **The stretch factors multiply.** The nudge that reaches $$z$$ is the original one times the first factor times the second.
- **As the nudge gets smaller, each factor settles to a derivative**: $$2x$$ for the first machine, $$\cos u$$ for the second.

For a composition $$z = f(u)$$ with $$u = g(x)$$: wiggle $$x$$ a little, $$u$$ wiggles $$g'(x)$$ times as much, and that wiggle in $$u$$ makes $$z$$ wiggle $$f'(u)$$ times as much again:

$$
\frac{dz}{dx} = \frac{dz}{du} \cdot \frac{du}{dx}, \qquad \text{i.e.} \qquad \big(f(g(x))\big)' = f'(g(x))\, g'(x).
$$

### Why the rates multiply

Zoom in far enough and every smooth curve looks like its tangent line, which just multiplies by a number. Two multiplications in a row multiply the numbers.

The gear picture becomes a two-line derivation if you replace each function by its tangent line ([[Derivatives]]). Nudge $$x$$ by a small $$h$$. The inner function moves by

$$
\Delta u = g(x + h) - g(x) \approx g'(x)\, h .
$$

The outer function sees its input move by $$\Delta u$$, so it moves by

$$
\Delta z \approx f'(u)\, \Delta u \approx f'(u)\, g'(x)\, h .
$$

The coefficient of $$h$$ is the derivative of the composition: $$f'(g(x))\, g'(x)$$. Put differently, the tangent line of a composition is the composition of the tangent lines, and composing two "multiply by a number" maps multiplies the numbers. (A fully rigorous proof also handles the case where $$\Delta u$$ is exactly 0, but the main idea is the same.)

### Example: sin(x²)

Now put numbers on the animation. $$h(x) = \sin(x^2)$$. Outer $$f(u) = \sin u$$, inner $$u = x^2$$. So $$h'(x) = \cos(x^2) \cdot 2x$$. At $$x = 1$$: $$h'(1) = 2\cos 1 \approx 1.081$$. Finite-difference check: $$\big(\sin(1.001^2) - \sin 1\big)/0.001 \approx 1.079$$. ✓ The classic slip is to forget the inner factor: $$\frac{d}{dx} e^{3x} = 3e^{3x}$$, not $$e^{3x}$$.

## Adding up several paths

**Two machines.** What if $$x$$ feeds two machines, and both feed $$z$$? The nudge now arrives twice.

Take $$u_1 = 2x$$, $$u_2 = x + 1$$ and $$z = u_1 u_2$$. At $$x = 1$$ we have $$u_1 = 2$$, $$u_2 = 2$$ and $$z = 4$$. Nudge $$x$$ by 0.01 and follow each path:

1. Through $$u_1$$: $$u_1$$ grows by 0.02, and $$z$$ grows $$u_2 = 2$$ times as much, by 0.04.
2. Through $$u_2$$: $$u_2$$ grows by 0.01, and $$z$$ grows $$u_1 = 2$$ times as much, by 0.02.

Together $$z$$ grows by 0.06, six times the nudge, so the derivative is $$4 + 2 = 6$$. Multiplying out gives the same: $$z = 2x^2 + 2x$$ has slope $$4x + 2 = 6$$. (The exact new value is $$2.02 \cdot 2.01 = 4.0602$$. The extra 0.0002 is the product of the two small changes, and it disappears as the nudge shrinks.)

In general, if $$x$$ influences $$z$$ through several intermediate variables $$u_1, \dots, u_k$$, add up the contributions of all paths:

$$
\frac{\partial z}{\partial x} = \sum_{j=1}^{k} \frac{\partial z}{\partial u_j} \, \frac{\partial u_j}{\partial x}.
$$

The same nudge argument explains the sum. Nudging $$x$$ by $$h$$ moves every $$u_j$$ by about $$\frac{\partial u_j}{\partial x} h$$. Then $$z$$, a function of all the $$u_j$$, changes by the gradient dotted with those moves ([[Partial Derivatives and Gradients]]): $$\Delta z \approx \sum_j \frac{\partial z}{\partial u_j}\, \Delta u_j$$. Small effects through different routes simply add, because to first order they do not interact.

Example: if $$L = (wx)^2 + wx$$, then $$w$$ reaches $$L$$ through one node $$u = wx$$ used twice. $$\partial L/\partial u = 2u + 1$$, so $$\partial L / \partial w = (2u + 1)\,x$$. At $$w = 3$$, $$x = 2$$: $$(12 + 1) \cdot 2 = 26$$. Forgetting one path is a real bug: whenever a value is used in two places (a shared weight, the input of a residual block), its gradient is the sum of both contributions.

With many intermediate nodes the number of paths multiplies, but the sum never has to be listed path by path. Figure 1 shows three routes from $$X$$ to $$Y$$ and three from $$Y$$ to $$Z$$: nine paths in all, yet their sum factors as $$(\alpha + \beta + \gamma)(\delta + \epsilon + \zeta)$$ once the contributions are merged at $$Y$$.

<figure class="nb-fig">
<img src="/assets/img/notebook/chain-rule-forward-reverse-paths.png" alt="Two copies of a graph with nodes X, Y and Z, three edges from X to Y labelled alpha, beta, gamma and three from Y to Z labelled delta, epsilon, zeta. Top, forward mode (arrow pointing right): the nodes hold dX/dX = 1, dY/dX = alpha + beta + gamma, and dZ/dX = (alpha + beta + gamma)(delta + epsilon + zeta). Bottom, reverse mode (arrow pointing left): the nodes hold dZ/dZ = 1, dZ/dY = delta + epsilon + zeta, and dZ/dX equal to the same product." width="600" loading="lazy">
<figcaption>Figure 1. Summing over paths by merging at each node. Top: forward mode carries ∂(·)/∂X from left to right, adding the incoming edges at every node. Bottom: reverse mode carries ∂Z/∂(·) from right to left. Both reach (α + β + γ)(δ + ε + ζ) without enumerating the nine paths; the difference between the two directions is the subject of the section on forward and reverse mode below.
<span class="nb-credit">Source: Christopher Olah (2015), <a href="https://colah.github.io/posts/2015-08-Backprop/">Calculus on Computational Graphs: Backpropagation</a>, section "Factoring Paths".</span></figcaption>
</figure>

## The chain rule for vectors

In a network, $$\mathbf{x}$$, $$\mathbf{u}$$ and $$\mathbf{z}$$ are vectors. There is then one derivative for every pair of an output and an input, and we collect them in a matrix, with one row per output and one column per input. This matrix is called the **Jacobian** ([[Jacobian, Hessian and Matrix Calculus]] covers it in detail).

**By hand.** Take $$g(x_1, x_2) = (x_1 x_2,\ x_1 + x_2)$$ and $$f(u_1, u_2) = u_1 u_2$$ at $$\mathbf{x} = (2, 1)$$, so $$\mathbf{u} = (2, 3)$$. The Jacobians of the two functions are

$$
J_g = \begin{bmatrix} x_2 & x_1 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 1 & 1 \end{bmatrix}, \qquad
J_f = \begin{bmatrix} u_2 & u_1 \end{bmatrix} = \begin{bmatrix} 3 & 2 \end{bmatrix} .
$$

Now ask how $$z$$ reacts to $$x_1$$. There are two paths, so add them: $$3 \cdot 1$$ through $$u_1$$ plus $$2 \cdot 1$$ through $$u_2$$ gives 5. For $$x_2$$ the two paths give $$3 \cdot 2 + 2 \cdot 1 = 8$$. These are the row-times-column sums of a matrix product:

$$
J_f J_g = \begin{bmatrix} 3 & 2 \end{bmatrix} \begin{bmatrix} 1 & 2 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 5 & 8 \end{bmatrix} .
$$

Direct check: $$z = x_1^2 x_2 + x_1 x_2^2$$, so $$\partial z / \partial x_1 = 2x_1 x_2 + x_2^2 = 5$$ and $$\partial z / \partial x_2 = x_1^2 + 2x_1 x_2 = 8$$. ✓

**In general.** Let $$\mathbf{x} \in \mathbb{R}^n \to \mathbf{u} = g(\mathbf{x}) \in \mathbb{R}^k \to \mathbf{z} = f(\mathbf{u}) \in \mathbb{R}^m$$. Then $$J_g$$ is the $$k \times n$$ matrix with entries $$\partial u_l / \partial x_j$$, and $$J_f$$ is the $$m \times k$$ matrix with entries $$\partial z_i / \partial u_l$$. Apply the many-paths rule to one output $$z_i$$ and one input $$x_j$$. The paths go through each of the $$k$$ intermediate coordinates $$u_l$$:

$$
\frac{\partial z_i}{\partial x_j} = \sum_{l=1}^{k} \frac{\partial z_i}{\partial u_l} \, \frac{\partial u_l}{\partial x_j} = \sum_{l=1}^{k} (J_f)_{il}\, (J_g)_{lj} = (J_f J_g)_{ij} .
$$

Each entry of the combined derivative adds up all paths from one input to one output. That sum is the row-times-column formula of matrix multiplication, so

$$
J_{f \circ g} = J_f \, J_g .
$$

This is the composition rule of [[Matrices]] again: the best linear approximation of $$g$$ is $$\mathbf{h} \mapsto J_g \mathbf{h}$$, that of $$f$$ is $$J_f$$, and composing linear maps multiplies their matrices.

The shapes $$(m \times k)(k \times n)$$ match because the output of $$g$$ is the input of $$f$$. The order matters too: $$J_f J_g$$ is not $$J_g J_f$$, and usually the second product does not even have valid shapes.

## The backward pass on a computation graph

Write the calculation as a graph: inputs on the left, each node a simple operation, the loss on the right. Then:

- **Forward pass:** compute every node's value, left to right.
- **Backward pass:** start with $$\partial L / \partial L = 1$$ and move right to left. At each node, multiply the incoming gradient by the node's **local derivative** and pass it to its inputs. Where a variable feeds several nodes, **add** the gradients that come back.

<figure class="nb-fig">
<svg viewBox="0 0 620 255" width="620" role="img" aria-label="Computation graph for L=(wx+b-y)^2 with forward values and backward gradients">
<circle class="ax fb" cx="45" cy="50" r="18"/>
<text class="tb tc" x="45" y="49">w</text>
<text class="ts tc" x="45" y="62">3</text>
<circle class="ax fb" cx="45" cy="130" r="18"/>
<text class="tb tc" x="45" y="129">x</text>
<text class="ts tc" x="45" y="142">2</text>
<circle class="ax fb" cx="215" cy="175" r="18"/>
<text class="tb tc" x="215" y="174">b</text>
<text class="ts tc" x="215" y="187">1</text>
<circle class="ax fb" cx="385" cy="175" r="18"/>
<text class="tb tc" x="385" y="174">y</text>
<text class="ts tc" x="385" y="187">5</text>
<line class="c1 thin" x1="63" y1="55" x2="153.3" y2="80.1"/>
<polygon class="f1" points="160,82 152.4,83.2 154.1,77.1"/>
<line class="c1 thin" x1="63" y1="125" x2="153.3" y2="99.9"/>
<polygon class="f1" points="160,98 154.1,102.9 152.4,96.8"/>
<line class="c1 thin" x1="270" y1="90" x2="323" y2="90"/>
<polygon class="f1" points="330,90 323,93.2 323,86.8"/>
<line class="c1 thin" x1="233" y1="169" x2="324.2" y2="107.9"/>
<polygon class="f1" points="330,104 325.9,110.5 322.4,105.3"/>
<line class="c1 thin" x1="440" y1="90" x2="493" y2="90"/>
<polygon class="f1" points="500,90 493,93.2 493,86.8"/>
<line class="c1 thin" x1="403" y1="169" x2="494.2" y2="107.9"/>
<polygon class="f1" points="500,104 495.9,110.5 492.4,105.3"/>
<rect class="ax fb" x="160" y="68" width="110" height="44" rx="8"/>
<text class="tb tc" x="215" y="88">u = w·x</text>
<text class="ts tc" x="215" y="104">= 6</text>
<rect class="ax fb" x="330" y="68" width="110" height="44" rx="8"/>
<text class="tb tc" x="385" y="88">z = u + b</text>
<text class="ts tc" x="385" y="104">= 7</text>
<rect class="ax fb" x="500" y="68" width="110" height="44" rx="8"/>
<text class="tb tc" x="555" y="88">L = (z − y)²</text>
<text class="ts tc" x="555" y="104">= 4</text>
<text class="f2" x="112" y="50" font-size="12" text-anchor="middle" font-weight="700">∂L/∂w = 8</text>
<text class="f2" x="112" y="146" font-size="12" text-anchor="middle" font-weight="700">∂L/∂x = 12</text>
<text class="f2" x="300" y="76" font-size="12" text-anchor="middle" font-weight="700">∂L/∂u = 4</text>
<text class="f2" x="194" y="180" font-size="12" text-anchor="end" font-weight="700">∂L/∂b = 4</text>
<text class="f2" x="470" y="76" font-size="12" text-anchor="middle" font-weight="700">∂L/∂z = 4</text>
<text class="f2" x="555" y="135" font-size="12" text-anchor="middle" font-weight="700">∂L/∂L = 1</text>
<text class="ts" x="20" y="228">Forward (blue arrows): compute values left → right.</text>
<text class="ts" x="20" y="244">Backward (orange): multiply local derivatives right → left, e.g. ∂L/∂w = ∂L/∂z · ∂z/∂u · ∂u/∂w = 4 · 1 · 2 = 8.</text>
</svg>
<figcaption>Figure 2. The computation graph of L = (w·x + b − y)² with w = 3, x = 2, b = 1, y = 5. Values flow forward; gradients (orange) flow backward, each one the gradient to its right times a local derivative.</figcaption>
</figure>

### A tiny model by hand

Figure 2 in numbers. Prediction $$z = w x + b$$, squared loss $$L = (z - y)^2$$, with $$w = 3$$, $$x = 2$$, $$b = 1$$, target $$y = 5$$.

Forward: $$u = w x = 6$$, $$z = u + b = 7$$, $$L = (7 - 5)^2 = 4$$.

Backward, right to left:

1. $$\partial L / \partial z = 2(z - y) = 2 \cdot 2 = 4$$.
2. The $$+$$ node has local derivative 1 for both inputs: $$\partial L / \partial u = 4 \cdot 1 = 4$$ and $$\partial L / \partial b = 4 \cdot 1 = 4$$.
3. The $$\times$$ node: $$\partial u / \partial w = x = 2$$ and $$\partial u / \partial x = w = 3$$. So $$\partial L / \partial w = 4 \cdot 2 = 8$$ and $$\partial L / \partial x = 4 \cdot 3 = 12$$.

Check $$\partial L / \partial w$$ numerically: with $$w = 3.001$$, $$z = 7.002$$ and $$L = 2.002^2 = 4.008004$$, so the slope is $$0.008004 / 0.001 \approx 8.004$$. ✓

A gradient step with $$\eta = 0.01$$ moves $$w$$ to $$3 - 0.08 = 2.92$$ and $$b$$ to $$1 - 0.04 = 0.96$$: the prediction drops toward the target, as it should.

## Forward mode and reverse mode

Take a network as a chain $$\mathbf{x} \to \mathbf{h}_1 \to \mathbf{h}_2 \to \mathbf{h}_3 \to L$$, with Jacobians $$J_1, J_2, J_3$$ and a scalar loss at the end. The vector chain rule gives the gradient as one long product:

$$
\frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{h}_3}\; J_3\; J_2\; J_1 .
$$

Matrix multiplication is associative, so the brackets can go anywhere and the answer is the same. The **cost** is different. Say every layer has width $$d$$, so each $$J$$ is $$d \times d$$, and the first factor $$\partial L / \partial \mathbf{h}_3$$ is a $$1 \times d$$ row (one output, $$d$$ inputs). Call this row $$\mathbf{r}$$.

Count the multiplications for $$d = 3$$. A $$1 \times 3$$ row times a $$3 \times 3$$ matrix takes 9. A $$3 \times 3$$ matrix times a $$3 \times 3$$ matrix takes 27.

| Order | First product | Second | Third | Total |
| --- | --- | --- | --- | --- |
| From the loss: $$((\mathbf{r} J_3) J_2) J_1$$ | 9 | 9 | 9 | 27 |
| From the input: $$\mathbf{r} (J_3 (J_2 J_1))$$ | 27 | 27 | 9 | 63 |

The two orders have names:

- **Reverse mode** starts at the loss and always carries a thin row of numbers: cheap at every step.
- **Forward mode** starts at the input and builds full square matrices: expensive at every step until the last.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: with $$d = 1000$$, how many multiplications does each order need?</summary>

- **Reverse mode** multiplies from the left, starting at the loss: row times $$J_3$$ is again a row, which times $$J_2$$ is again a row, and so on. Each step is a **vector–Jacobian product** of about $$d^2$$ multiply-adds, $$3d^2$$ in total.
- **Forward mode** multiplies from the right, starting at the input: $$J_2 J_1$$ is a full $$d \times d$$ matrix ($$d^3$$ multiply-adds), then $$J_3 (J_2 J_1)$$ another $$d^3$$. Only the last step shrinks back to a row.

For $$d = 1000$$ that is $$3 \times 10^6$$ versus about $$2 \times 10^9$$ operations. The general rule: forward mode costs about one pass **per input** you want derivatives for, reverse mode about one pass **per output**. A loss has one output and millions or billions of inputs (the parameters), so reverse mode wins by that factor. [[Backpropagation]] is reverse mode.

</details>

<figure class="nb-fig">
<svg viewBox="0 0 560 250" width="560" role="img" aria-label="Reverse mode multiplies a row vector by a square Jacobian and gets a row vector; forward mode multiplies two square Jacobians and gets a square matrix">
<text class="tb" x="20" y="22">Reverse mode: start from the loss end</text>
<rect class="f2" fill-opacity="0.25" x="20" y="66" width="70" height="10"/>
<rect class="c2" x="20" y="66" width="70" height="10"/>
<text class="ts tc" x="55" y="96">∂L/∂h₃ (1×d)</text>
<text class="t tc" x="108" y="76">×</text>
<rect class="fm cm thin" x="126" y="36" width="70" height="70"/>
<text class="t tc" x="161" y="76">J₃</text>
<text class="ts tc" x="161" y="122">d×d</text>
<text class="t tc" x="216" y="76">=</text>
<rect class="f2" fill-opacity="0.25" x="236" y="66" width="70" height="10"/>
<rect class="c2" x="236" y="66" width="70" height="10"/>
<text class="ts tc" x="271" y="96">∂L/∂h₂ (1×d)</text>
<text class="t" x="330" y="66">d² multiply-adds;</text>
<text class="t" x="330" y="84">the result is again a row,</text>
<text class="t" x="330" y="102">so every step costs d².</text>
<text class="tb" x="20" y="152">Forward mode: start from the input end</text>
<rect class="fm cm thin" x="20" y="166" width="70" height="70"/>
<text class="t tc" x="55" y="206">J₂</text>
<text class="t tc" x="108" y="206">×</text>
<rect class="fm cm thin" x="126" y="166" width="70" height="70"/>
<text class="t tc" x="161" y="206">J₁</text>
<text class="t tc" x="216" y="206">=</text>
<rect class="f1" fill-opacity="0.18" x="236" y="166" width="70" height="70"/>
<rect class="c1" x="236" y="166" width="70" height="70"/>
<text class="t tc" x="271" y="206">J₂J₁</text>
<text class="t" x="330" y="190">d³ multiply-adds;</text>
<text class="t" x="330" y="208">the result is a full d×d</text>
<text class="t" x="330" y="226">matrix for the next step.</text>
</svg>
<figcaption>Figure 3. The same chain ∂L/∂h₃ · J₃ · J₂ · J₁, multiplied in two orders. Starting from the scalar loss (top) keeps a thin row vector at every step; starting from the input (bottom) builds full square matrices, d times more work per step.</figcaption>
</figure>

Two practical consequences:

- **The backward pass costs about twice the forward pass.** A linear layer's backward step does two matrix products of the forward one's size: one for the gradient of its input and one for the gradient of its weights ([[Jacobian, Hessian and Matrix Calculus]]). That is the origin of the usual estimate of about 6 FLOPs per parameter per training token: 2 forward, 4 backward ([[FLOPs and Memory of a Transformer]]).
- **Reverse mode pays in memory.** The local derivatives depend on the forward values (the $$\times$$ node in Figure 2 needs $$x$$ and $$w$$), so the forward pass must store its activations until the backward pass reaches them. Activation memory, not parameter memory, often limits batch size; recomputing some activations instead of storing them (activation checkpointing) trades compute back for memory.

Forward mode is still useful when there are few inputs and many outputs, and for Jacobian–vector products such as [[Jacobian, Hessian and Matrix Calculus|Hessian–vector products]]; frameworks provide both (e.g. `jax.jvp` and `jax.vjp`).

## Long chains in real networks

Training a deep network means sending nudges through a chain of hundreds of machines. If most factors are below 1 the signal dies out; if most are above 1 it explodes.

- [[Neural Networks]]: the gradient of a layer's weights is "gradient from above × local derivative of the layer", e.g. $$\partial L / \partial W = \boldsymbol\delta\, \mathbf{x}^\top$$ for $$\mathbf{z} = W\mathbf{x}$$.
- [[Recurrent Neural Networks]]: the chain through time multiplies many Jacobians — the root of vanishing and exploding gradients.
- [[VAE|VAEs]] rely on the reparameterization trick so that the chain rule can pass through random sampling.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Differentiate $$h(x) = (x^2 + 1)^3$$ and evaluate $$h'(1)$$.</summary>

Outer $$f(u) = u^3$$, inner $$u = x^2 + 1$$, so $$h'(x) = 3(x^2 + 1)^2 \cdot 2x$$. At $$x = 1$$: $$3 \cdot 4 \cdot 2 = 24$$. Leaving out the inner factor $$2x$$ would give 12, the classic slip.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Let $$z = u_1 u_2$$ with $$u_1 = x^2$$ and $$u_2 = 3x$$. Find $$dz/dx$$ at $$x = 1$$ by summing over paths, then check by multiplying out.</summary>

Two paths: $$\frac{\partial z}{\partial u_1}\frac{du_1}{dx} + \frac{\partial z}{\partial u_2}\frac{du_2}{dx} = u_2 \cdot 2x + u_1 \cdot 3 = 6 + 3 = 9$$. Directly, $$z = 3x^3$$ and $$z' = 9x^2 = 9$$. Keeping only one path (6 or 3) is the bug from [Adding up several paths](#adding-up-several-paths).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$g: \mathbb{R}^5 \to \mathbb{R}^3$$ and $$f: \mathbb{R}^3 \to \mathbb{R}^2$$. What is the shape of the Jacobian of $$f \circ g$$, and in which order are the two Jacobians multiplied?</summary>

$$J_{f \circ g} = J_f\, J_g$$, a $$(2 \times 3)(3 \times 5) = 2 \times 5$$ matrix: one row per output, one column per input. The other order, $$J_g J_f$$, would be $$(3 \times 5)(2 \times 3)$$, which does not even have matching shapes.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why do deep learning frameworks train with reverse mode rather than forward mode, when both give the same gradient?</summary>

Forward mode costs about one pass per input, reverse mode about one pass per output. A loss is a single number that depends on millions or billions of parameters, so reverse mode gets the whole gradient in one backward pass, carrying only a row vector through the chain (see [Forward mode and reverse mode](#forward-mode-and-reverse-mode)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Training runs out of GPU memory although the parameters take only a small part of it. What does the backward pass need that explains this?</summary>

The local derivatives depend on forward values (the $$\times$$ node needs $$w$$ and $$x$$), so every layer's activations must be kept until the backward pass reaches them. This memory grows with batch size and depth. Lowering the batch size, or recomputing activations instead of storing them (activation checkpointing), reduces it.

</details>

## Learn more

- [colah's blog](https://colah.github.io/): "Calculus on Computational Graphs: Backpropagation" — the clearest picture of forward vs. reverse mode and summing over paths.
- [CS231n](https://cs231n.github.io/): the course notes "Backpropagation, Intuitions" (gates, local gradients, patterns in backward flow).
- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chapter 4, "Visualizing the chain rule and product rule".
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): lecture 1, building micrograd — the chain rule implemented by hand on a computation graph.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5, the sections on the chain rule and on backpropagation and automatic differentiation.
