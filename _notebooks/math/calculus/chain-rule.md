---
title: Chain Rule
updated: 2027-01-02
order: 3
tags: [calculus]
---

> **Why it matters.** A neural network is a long chain of simple functions. Each layer multiplies its inputs by weights, adds the results and applies a function that is not a straight line. At the end of the chain the loss is computed. The chain rule says how to get the derivative of the whole chain from the derivatives of its pieces. Backpropagation, the algorithm used to train deep networks, is the chain rule applied in an order that needs little computation.

**Builds on:** [[Derivatives]] · [[Partial Derivatives and Gradients]] · [[Matrices]]<br>**Leads to:** [[Jacobian, Hessian and Matrix Calculus]] · [[Backpropagation]] · [[Neural Networks]]
{: .nb-path}

## Rates multiply

A chain of functions works like a chain of gears. If gear $$u$$ turns 3 times as fast as gear $$x$$, and gear $$z$$ turns 2 times as fast as $$u$$, then $$z$$ turns $$3 \times 2 = 6$$ times as fast as $$x$$. The rates multiply, and this is what the chain rule says about derivatives.

For functions, the rate is the derivative: how much the output changes for each unit of change in the input. Take $$z = \sin(x^2)$$. It is two machines in a row: the first squares $$x$$ to make $$u$$, the second takes the sine of $$u$$ to make $$z$$.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/chain-rule.svg" alt="" width="120" height="84">
<div markdown="1">

**One small push.** Push $$x$$ a little to the right, from 1 to 1.3. How far does $$u$$ move? And how far does $$z$$ move?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="chain" data-config='{"fn":"sin","x":1,"h":0.3}'></div>
<figcaption>Press the button and follow the coloured bar. It shows the change in x, then in u, then in z. All three rulers have the same scale, so you can compare the lengths. Then make Δx, the change in x, smaller and compare the two numbers at the bottom.</figcaption>
</figure>

What to notice:

- **The change gets a new length at each machine.** When $$x$$ goes from 1 to 1.3, a change of 0.3, $$u = x^2$$ goes from 1 to 1.69, a change of 0.69. Then $$z = \sin u$$ goes from 0.841 to 0.993, a change of about 0.151. The first machine stretches the change, the second shrinks it.
- **The stretch factors multiply.** The factors are $$0.69/0.3 = 2.3$$ and $$0.151/0.69 \approx 0.22$$. Together they give $$2.3 \cdot 0.22 \approx 0.5$$, and indeed $$0.151/0.3 \approx 0.5$$.
- **As the change in $$x$$ gets smaller, each factor settles to a derivative.** For the first machine this is $$2x$$, which is 2 at $$x = 1$$. For the second it is $$\cos u$$, which is $$\cos 1 \approx 0.54$$ at $$u = 1$$.

In general, let $$u = g(x)$$ be the first machine and $$z = f(u)$$ the second. Together they compute $$z = f(g(x))$$, called the **composition** of $$f$$ and $$g$$. Change $$x$$ by a tiny amount, and $$u$$ changes $$g'(x)$$ times as much. This change in $$u$$ makes $$z$$ change $$f'(u)$$ times as much again:

$$
\frac{dz}{dx} = \frac{dz}{du} \cdot \frac{du}{dx}, \qquad \text{i.e.} \qquad \big(f(g(x))\big)' = f'(g(x))\, g'(x).
$$

### Why the rates multiply

Close to a point, a smooth curve is almost the same as its tangent line ([[Derivatives]]). On the tangent line, the change in the output is the change in the input times a fixed number, the slope. Two such multiplications in a row are the same as one multiplication by the product of the two slopes.

Here is the same argument in symbols. Change $$x$$ by a small $$h$$. The symbol $$\Delta u$$ means "the change in $$u$$". The inner function $$g$$ moves by

$$
\Delta u = g(x + h) - g(x) \approx g'(x)\, h .
$$

The outer function $$f$$ gets an input that has moved by $$\Delta u$$, so its output moves by

$$
\Delta z \approx f'(u)\, \Delta u \approx f'(u)\, g'(x)\, h .
$$

So the output changes by $$f'(u)\, g'(x)$$ times $$h$$, and the number in front of $$h$$ is the derivative. With $$u = g(x)$$ it is $$f'(g(x))\, g'(x)$$. (A complete proof must also show that the errors hidden in the two ≈ signs disappear as $$h \to 0$$.)

### Example: sin(x²)

Apply the formula to the function from the widget. The inner function is $$u = x^2$$ with derivative $$2x$$. The outer function is $$z = \sin u$$ with derivative $$\cos u$$. So $$\frac{dz}{dx} = \cos(x^2) \cdot 2x$$, and at $$x = 1$$ this is $$2\cos 1 \approx 1.081$$.

Check it with a small step of 0.001: $$\big(\sin(1.001^2) - \sin 1\big)/0.001 \approx 1.079$$. ✓

A common mistake is to forget the inner derivative. For $$e^{3x}$$ the inner function is $$3x$$ with derivative 3, so $$\frac{d}{dx} e^{3x} = 3e^{3x}$$, not $$e^{3x}$$.

## Adding up several paths

**Two machines side by side.** So far the machines stood one behind the other. Now suppose $$x$$ goes into two machines, and both of their outputs go into $$z$$. A change in $$x$$ then reaches $$z$$ along two paths.

Take $$u_1 = 2x$$, $$u_2 = x + 1$$ and $$z = u_1 u_2$$. At $$x = 1$$ we have $$u_1 = 2$$, $$u_2 = 2$$ and $$z = 4$$. Increase $$x$$ by 0.01 and follow each path, keeping the other machine fixed:

1. Through $$u_1$$: $$u_1 = 2x$$ grows by 0.02. In $$z = u_1 u_2$$ it is multiplied by $$u_2 = 2$$, so $$z$$ grows by 0.04.
2. Through $$u_2$$: $$u_2 = x + 1$$ grows by 0.01. It is multiplied by $$u_1 = 2$$, so $$z$$ grows by 0.02.

Together $$z$$ grows by 0.06. That is six times the change in $$x$$, so the derivative is $$4 + 2 = 6$$. Multiplying out gives the same: $$z = 2x(x + 1) = 2x^2 + 2x$$ has slope $$4x + 2$$, which is 6 at $$x = 1$$. (The exact new value is $$2.02 \cdot 2.01 = 4.0602$$. The extra 0.0002 is the product $$0.02 \cdot 0.01$$ of the two small changes. With a smaller step it becomes negligible compared with the rest.)

In general, if $$x$$ influences $$z$$ through several intermediate variables $$u_1, \dots, u_k$$, multiply along each path and add up the results. The curly $$\partial$$ is the sign for a partial derivative, where the other variables are kept fixed:

$$
\frac{\partial z}{\partial x} = \sum_{j=1}^{k} \frac{\partial z}{\partial u_j} \, \frac{\partial u_j}{\partial x}.
$$

The reason is the same as in the example. Changing $$x$$ by $$h$$ moves every $$u_j$$ by about $$\Delta u_j = \frac{\partial u_j}{\partial x} h$$. And $$z$$ is a function of all the $$u_j$$, so by the linear approximation for several variables ([[Partial Derivatives and Gradients]]) it changes by about $$\Delta z \approx \sum_j \frac{\partial z}{\partial u_j}\, \Delta u_j$$. Dividing by $$h$$ gives the formula.

The paths can also meet in a single number that is used twice. Take $$L = (wx)^2 + wx$$ with $$w = 3$$ and $$x = 2$$, and write $$u = wx = 6$$, so $$L = u^2 + u$$. One path goes from $$u$$ through the square, with derivative $$2u = 12$$. The other goes from $$u$$ straight into the sum, with derivative 1. Together $$\partial L/\partial u = 2u + 1 = 13$$. Since $$\partial u/\partial w = x = 2$$, we get $$\partial L / \partial w = 13 \cdot 2 = 26$$.

Forgetting one of the paths is a mistake that really happens in code. Whenever a value is used in two places, its derivative is the sum of both contributions. In networks this is common: the same weight may be used at several positions, or the input of a block may be both processed and added to the block's output (a [[Residual Connections|residual connection]]).

Large calculations have very many paths, but we never need to list them. Figure 1 shows an example. There are three ways from $$X$$ to $$Y$$ and three from $$Y$$ to $$Z$$. The Greek letters are the derivatives along the single connections. Each way to $$Y$$ can be combined with each way onward, which makes $$3 \cdot 3 = 9$$ paths with products such as $$\alpha\delta$$. But the sum of all nine products equals $$(\alpha + \beta + \gamma)(\delta + \epsilon + \zeta)$$. So it is enough to add up the three contributions that arrive at $$Y$$ and continue with that single number.

<figure class="nb-fig">
<img src="/assets/img/notebook/chain-rule-forward-reverse-paths.png" alt="Two copies of a graph with nodes X, Y and Z, three edges from X to Y labelled alpha, beta, gamma and three from Y to Z labelled delta, epsilon, zeta. Top, forward mode (arrow pointing right): the nodes hold dX/dX = 1, dY/dX = alpha + beta + gamma, and dZ/dX = (alpha + beta + gamma)(delta + epsilon + zeta). Bottom, reverse mode (arrow pointing left): the nodes hold dZ/dZ = 1, dZ/dY = delta + epsilon + zeta, and dZ/dX equal to the same product." width="600" loading="lazy">
<figcaption>Figure 1. Adding up the paths at each node. Top: going from left to right, called forward mode, every node gets the derivative of its own value with respect to X. Bottom: going from right to left, called reverse mode, every node gets the derivative of Z with respect to its value. Both end at (α + β + γ)(δ + ε + ζ) without listing the nine paths. The section on forward and reverse mode below compares the two directions.
<span class="nb-credit">Source: Christopher Olah (2015), <a href="https://colah.github.io/posts/2015-08-Backprop/">Calculus on Computational Graphs: Backpropagation</a>, section "Factoring Paths".</span></figcaption>
</figure>

## The chain rule for vectors

In a network, each machine takes a vector and returns a vector: $$\mathbf{u} = g(\mathbf{x})$$ and $$\mathbf{z} = f(\mathbf{u})$$. There is then one derivative for every pair of an output entry and an input entry. We collect them in a matrix, with one row per output and one column per input. This matrix is called the **Jacobian** ([[Jacobian, Hessian and Matrix Calculus]] covers it in detail).

**By hand.** Let the first machine compute two numbers, $$u_1 = x_1 x_2$$ and $$u_2 = x_1 + x_2$$. The second multiplies them to get one number, $$z = u_1 u_2$$. At $$\mathbf{x} = (2, 1)$$ we have $$\mathbf{u} = (2 \cdot 1,\ 2 + 1) = (2, 3)$$.

The Jacobian $$J_g$$ of the first machine has one row for $$u_1$$ and one for $$u_2$$. The derivatives of $$u_1 = x_1 x_2$$ with respect to $$x_1$$ and $$x_2$$ are $$x_2 = 1$$ and $$x_1 = 2$$. Those of $$u_2 = x_1 + x_2$$ are 1 and 1. The Jacobian $$J_f$$ of the second machine has a single row, because there is one output. Its entries are the derivatives of $$u_1 u_2$$ with respect to $$u_1$$ and $$u_2$$, which are $$u_2 = 3$$ and $$u_1 = 2$$:

$$
J_g = \begin{bmatrix} x_2 & x_1 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 1 & 1 \end{bmatrix}, \qquad
J_f = \begin{bmatrix} u_2 & u_1 \end{bmatrix} = \begin{bmatrix} 3 & 2 \end{bmatrix} .
$$

Now ask how $$z$$ changes with $$x_1$$. There are two paths, so multiply along each and add: $$3 \cdot 1$$ through $$u_1$$ plus $$2 \cdot 1$$ through $$u_2$$ gives 5. For $$x_2$$ the two paths give $$3 \cdot 2 + 2 \cdot 1 = 8$$. Multiplying the two matrices, row times column, computes exactly these sums:

$$
J_f J_g = \begin{bmatrix} 3 & 2 \end{bmatrix} \begin{bmatrix} 1 & 2 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 5 & 8 \end{bmatrix} .
$$

Check it directly: $$z = x_1 x_2 (x_1 + x_2) = x_1^2 x_2 + x_1 x_2^2$$. At $$(2, 1)$$, $$\partial z / \partial x_1 = 2x_1 x_2 + x_2^2 = 4 + 1 = 5$$ and $$\partial z / \partial x_2 = x_1^2 + 2x_1 x_2 = 4 + 4 = 8$$. ✓

**In general.** Let $$\mathbf{x}$$ have $$n$$ entries, $$\mathbf{u} = g(\mathbf{x})$$ have $$k$$ entries and $$\mathbf{z} = f(\mathbf{u})$$ have $$m$$ entries. Then $$J_g$$ has $$k$$ rows and $$n$$ columns, and its entry in row $$l$$, column $$j$$ is $$\partial u_l / \partial x_j$$. $$J_f$$ has $$m$$ rows and $$k$$ columns, with entries $$\partial z_i / \partial u_l$$. Take one output $$z_i$$ and one input $$x_j$$. There is one path through each of the $$k$$ entries $$u_l$$, so the rule for several paths gives

$$
\frac{\partial z_i}{\partial x_j} = \sum_{l=1}^{k} \frac{\partial z_i}{\partial u_l} \, \frac{\partial u_l}{\partial x_j} = \sum_{l=1}^{k} (J_f)_{il}\, (J_g)_{lj} = (J_f J_g)_{ij} .
$$

The sum in the middle is the row-times-column rule of matrix multiplication. So the Jacobian of the whole chain, written $$J_{f \circ g}$$ where $$f \circ g$$ means "first $$g$$, then $$f$$", is the product

$$
J_{f \circ g} = J_f \, J_g .
$$

[[Matrices]] showed that doing one linear map after another multiplies their matrices. The same happens here. For a small step $$\mathbf{h}$$, the output of $$g$$ changes by about $$J_g \mathbf{h}$$. The function $$f$$ turns this change into about $$J_f (J_g \mathbf{h}) = (J_f J_g)\, \mathbf{h}$$.

The shapes $$(m \times k)(k \times n)$$ fit together because the output of $$g$$ is the input of $$f$$, with $$k$$ entries. The order matters: the function that is applied last stands on the left. In the other order, $$J_g J_f$$, the shapes usually do not even fit.

## The backward pass on a computation graph

To apply the chain rule to a long calculation, draw it as a **computation graph**: the inputs on the left, one node for each simple operation, and the loss on the right. Figure 2 shows one. Two passes through the graph give all derivatives:

- **Forward pass:** compute every node's value, left to right.
- **Backward pass:** compute the derivative of the loss $$L$$ with respect to every node's value, right to left. Start with $$\partial L / \partial L = 1$$, because $$L$$ changes exactly as much as itself. At each node, take the derivative that arrives from the right. Multiply it by the node's **local derivative**, the derivative of the node's output with respect to one of its inputs, and pass the result on to that input. Where a value goes into several nodes, **add** the derivatives that come back from them, as in the section on several paths.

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
<figcaption>Figure 2. The computation graph of L = (w·x + b − y)² with w = 3, x = 2, b = 1, y = 5. The values are computed from left to right. The derivatives of L (orange) are computed from right to left, each one as the derivative to its right times a local derivative.</figcaption>
</figure>

### A tiny model by hand

Here are the steps of Figure 2. The model predicts $$z = w x + b$$, with a weight $$w = 3$$ and a constant $$b = 1$$ called the bias. The input is $$x = 2$$ and the correct answer, the target, is $$y = 5$$. The loss is the squared error $$L = (z - y)^2$$.

Forward: $$u = w x = 3 \cdot 2 = 6$$, then $$z = u + b = 6 + 1 = 7$$, then $$L = (7 - 5)^2 = 4$$.

Backward, right to left:

1. The square: $$\partial L / \partial z = 2(z - y) = 2 \cdot 2 = 4$$.
2. The $$+$$ node computes $$z = u + b$$. If $$u$$ or $$b$$ grows by some amount, $$z$$ grows by the same amount, so both local derivatives are 1: $$\partial L / \partial u = 4 \cdot 1 = 4$$ and $$\partial L / \partial b = 4 \cdot 1 = 4$$.
3. The $$\times$$ node computes $$u = w x$$. Its local derivatives are $$\partial u / \partial w = x = 2$$ and $$\partial u / \partial x = w = 3$$. So $$\partial L / \partial w = 4 \cdot 2 = 8$$ and $$\partial L / \partial x = 4 \cdot 3 = 12$$.

Check $$\partial L / \partial w = 8$$ with a small step: for $$w = 3.001$$ the prediction is $$z = 3.001 \cdot 2 + 1 = 7.002$$ and the loss is $$2.002^2 = 4.008004$$. It grew by $$0.008004$$, so the slope is $$0.008004 / 0.001 \approx 8.004$$. ✓

Now use the derivatives to improve the model. One gradient-descent step with learning rate $$\eta = 0.01$$ subtracts $$\eta$$ times the derivative: $$w$$ becomes $$3 - 0.01 \cdot 8 = 2.92$$ and $$b$$ becomes $$1 - 0.01 \cdot 4 = 0.96$$. The prediction is now $$2.92 \cdot 2 + 0.96 = 6.8$$ instead of 7, closer to the target 5, and the loss falls from 4 to $$1.8^2 = 3.24$$.

## Forward mode and reverse mode

Take a network with three layers. The input $$\mathbf{x}$$ goes through the first layer to give the vector $$\mathbf{h}_1$$, through the second to give $$\mathbf{h}_2$$ and through the third to give $$\mathbf{h}_3$$. From $$\mathbf{h}_3$$ we compute the loss $$L$$, a single number. Let $$J_1, J_2, J_3$$ be the Jacobians of the three layers. The chain rule for vectors gives the derivative of the loss as one long product:

$$
\frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{h}_3}\; J_3\; J_2\; J_1 .
$$

For matrices, $$(AB)C = A(BC)$$. So we may start multiplying at either end, and the result is the same. But the **number of multiplications** is different. Say every vector in the chain has $$d$$ entries. Then each $$J$$ is a $$d \times d$$ matrix. The first factor $$\partial L / \partial \mathbf{h}_3$$ has one output and $$d$$ inputs, so it is a single row, $$1 \times d$$. Call this row $$\mathbf{r}$$.

Count for $$d = 3$$. A $$1 \times 3$$ row times a $$3 \times 3$$ matrix has 3 entries, each with 3 multiplications, which makes 9. A $$3 \times 3$$ matrix times a $$3 \times 3$$ matrix has 9 entries, each with 3 multiplications, which makes 27.

| Order | First product | Second | Third | Total |
| --- | --- | --- | --- | --- |
| From the loss: $$((\mathbf{r} J_3) J_2) J_1$$ | 9 | 9 | 9 | 27 |
| From the input: $$\mathbf{r} (J_3 (J_2 J_1))$$ | 27 | 27 | 9 | 63 |

The two orders have names:

- **Reverse mode** starts at the loss. The intermediate result is always a single row, so every step is cheap. This is the backward pass from the previous section.
- **Forward mode** starts at the input. The intermediate result is a full square matrix, so every step is expensive except the last.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: with $$d = 1000$$, how many multiplications does each order need?</summary>

- **Reverse mode** multiplies from the left, starting at the loss. The row times $$J_3$$ is again a row, and this row times $$J_2$$ is again a row, and so on. Each step is called a **vector–Jacobian product** and takes $$d^2$$ multiplications. The three steps take $$3d^2$$.
- **Forward mode** multiplies from the right, starting at the input. $$J_2 J_1$$ is a full $$d \times d$$ matrix and takes $$d^3$$ multiplications. Then $$J_3 (J_2 J_1)$$ takes another $$d^3$$. Only the last step, with the row $$\mathbf{r}$$, takes $$d^2$$.

For $$d = 1000$$ that is $$3 \times 10^6$$ (3 million) against about $$2 \times 10^9$$ (2 billion) multiplications. The general rule is that forward mode costs about one pass through the network **per input** you want derivatives for, and reverse mode about one pass **per output**. A loss is one output, and the inputs are the parameters, millions or billions of them. So reverse mode needs one pass where forward mode would need millions or billions. [[Backpropagation]] is reverse mode.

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
<figcaption>Figure 3. The same chain ∂L/∂h₃ · J₃ · J₂ · J₁, multiplied in two orders. Starting from the loss, a single number (top), the result of every step is one row. Starting from the input (bottom), the result is a full square matrix, which takes d times as many multiplications. A multiply-add is one multiplication followed by adding the result to a sum.</figcaption>
</figure>

Two consequences for training:

- **The backward pass costs about twice as much as the forward pass.** In the forward pass, a layer does one matrix product: its weights times its inputs. In the backward pass it does two products of the same size, one for the derivatives with respect to its inputs and one for the derivatives with respect to its weights ([[Jacobian, Hessian and Matrix Calculus]]). For language models this leads to a common estimate. A FLOP is one addition or multiplication. In the forward pass, each parameter takes part in one multiplication and one addition per token (a piece of text, about one word), which makes 2 FLOPs. The backward pass takes 4. Together that is about 6 FLOPs per parameter per training token ([[FLOPs and Memory of a Transformer]]).
- **Reverse mode needs a lot of memory.** The local derivatives depend on values from the forward pass: the $$\times$$ node in Figure 2 needs $$x$$ and $$w$$. So the outputs of all layers, called **activations**, must be stored until the backward pass reaches them. Networks are trained on a batch of many examples at once, and the activations must be stored for each example. Often this memory, not the memory for the parameters, limits how large the batch can be. One remedy is **activation checkpointing**: store only some activations and recompute the others when they are needed. It saves memory and costs extra computation.

Forward mode is the better choice when there are few inputs and many outputs. It computes a Jacobian times a column vector, which is also a building block for other calculations, such as the [[Jacobian, Hessian and Matrix Calculus|Hessian–vector products]] of the next note. Libraries offer both modes. In JAX, a Python library for such computations, they are called `jax.jvp` (Jacobian–vector product, forward) and `jax.vjp` (vector–Jacobian product, reverse).

## Long chains in real networks

In a deep network, the derivative for an early layer is a product with one factor for each later layer. Products of many numbers quickly become tiny or huge: $$0.9^{100} \approx 0.00003$$, but $$1.1^{100} \approx 14{,}000$$. When the product becomes tiny we speak of **vanishing gradients**, and the early layers hardly learn. When it becomes huge we speak of **exploding gradients**, and the training steps become far too long.

- [[Neural Networks]]: a layer computes $$\mathbf{z} = W\mathbf{x}$$ with a matrix of weights $$W$$. Let $$\boldsymbol\delta$$ be the derivatives of the loss with respect to $$\mathbf{z}$$, which arrive from the later layers. Multiplied by the local derivative, they give the derivatives for the weights: $$\partial L / \partial W = \boldsymbol\delta\, \mathbf{x}^\top$$.
- [[Recurrent Neural Networks]] read a sequence, such as a sentence, by applying the same layer again at every position. The chain is as long as the sequence, so vanishing and exploding gradients are a serious problem there.
- [[VAE|VAEs]] are models that create new data, such as images, from random numbers. Drawing a random number is a step without a derivative. The reparameterization trick rewrites this step so that the random part becomes an extra input, and the chain rule can pass through the rest.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Differentiate $$h(x) = (x^2 + 1)^3$$ and evaluate $$h'(1)$$.</summary>

Outer $$f(u) = u^3$$, inner $$u = x^2 + 1$$, so $$h'(x) = 3(x^2 + 1)^2 \cdot 2x$$. At $$x = 1$$: $$3 \cdot 2^2 \cdot 2 = 24$$. If you forget the inner derivative $$2x$$, you get 12, which is wrong.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Let $$z = u_1 u_2$$ with $$u_1 = x^2$$ and $$u_2 = 3x$$. Find $$dz/dx$$ at $$x = 1$$ by summing over paths, then check by multiplying out.</summary>

At $$x = 1$$ we have $$u_1 = 1$$ and $$u_2 = 3$$. Through $$u_1$$: $$\frac{\partial z}{\partial u_1}\frac{du_1}{dx} = u_2 \cdot 2x = 3 \cdot 2 = 6$$. Through $$u_2$$: $$\frac{\partial z}{\partial u_2}\frac{du_2}{dx} = u_1 \cdot 3 = 1 \cdot 3 = 3$$. The sum is 9. Directly, $$z = x^2 \cdot 3x = 3x^3$$ has derivative $$9x^2 = 9$$. Keeping only one path, 6 or 3, is the mistake described in [Adding up several paths](#adding-up-several-paths).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The function $$g$$ takes 5 numbers and returns 3. The function $$f$$ takes these 3 and returns 2. What is the shape of the Jacobian of $$f \circ g$$ (first $$g$$, then $$f$$), and in which order are the two Jacobians multiplied?</summary>

$$J_{f \circ g} = J_f\, J_g$$. A Jacobian has one row per output and one column per input, so $$J_f$$ is $$2 \times 3$$ and $$J_g$$ is $$3 \times 5$$. Their product is $$2 \times 5$$: the whole chain has 2 outputs and 5 inputs. The other order, $$J_g J_f$$, would be $$3 \times 5$$ times $$2 \times 3$$, and these shapes do not fit, because 5 is not 2.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why do deep learning libraries train with reverse mode rather than forward mode, when both give the same gradient?</summary>

Forward mode costs about one pass per input, reverse mode about one pass per output. A loss is a single number that depends on millions or billions of parameters, so reverse mode gets the whole gradient in one backward pass. Forward mode would need about one pass for every parameter (see [Forward mode and reverse mode](#forward-mode-and-reverse-mode)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Training runs out of GPU memory although the parameters take only a small part of it. What does the backward pass need that explains this?</summary>

The local derivatives depend on forward values (the $$\times$$ node needs $$w$$ and $$x$$), so the activations, the outputs of every layer, must be kept until the backward pass reaches them. This memory grows with the number of layers and with the batch size, the number of examples processed at once. A smaller batch reduces it. So does activation checkpointing, which recomputes some activations instead of storing them.

</details>

## Learn more

- [colah's blog](https://colah.github.io/): "Calculus on Computational Graphs: Backpropagation" — the clearest picture of forward vs. reverse mode and summing over paths.
- [CS231n](https://cs231n.github.io/): the course notes "Backpropagation, Intuitions" (there the nodes of the graph are called gates).
- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chapter 4, "Visualizing the chain rule and product rule".
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): lecture 1, building micrograd, a small program that applies the chain rule on a computation graph.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5, the sections on the chain rule and on backpropagation and automatic differentiation.
