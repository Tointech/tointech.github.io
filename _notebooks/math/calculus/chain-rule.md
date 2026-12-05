---
title: Chain Rule
status: leaf
updated: 2026-12-05
order: 3
tags: [calculus]
---
> **Why it matters.** A neural network is a long chain of simple functions: multiply, add, apply a nonlinearity, repeat, then compute a loss. The chain rule says how to get the derivative of the whole chain from the derivatives of its pieces. Backpropagation — the algorithm that trains every deep network — is the chain rule, organised cleverly.

**Builds on:** [[Derivatives]] · [[Partial Derivatives and Gradients]] · [[Matrices]]<br>**Leads to:** [[Jacobian and Hessian]] · [[Backpropagation]] · [[Neural Networks]]
{: .nb-path}

## Intuition
Rates of change multiply. If a gear $$u$$ turns 3 times as fast as gear $$x$$, and gear $$z$$ turns 2 times as fast as $$u$$, then $$z$$ turns $$3 \times 2 = 6$$ times as fast as $$x$$.

For a composition $$z = f(u)$$ with $$u = g(x)$$: wiggle $$x$$ a little, $$u$$ wiggles $$g'(x)$$ times as much, and that wiggle in $$u$$ makes $$z$$ wiggle $$f'(u)$$ times as much again.

## The idea
**One variable:**

$$
\frac{dz}{dx} = \frac{dz}{du} \cdot \frac{du}{dx}, \qquad \text{i.e.} \qquad \big(f(g(x))\big)' = f'(g(x))\, g'(x).
$$

**Many paths.** If $$x$$ influences $$z$$ through several intermediate variables $$u_1, \dots, u_k$$, add up the contributions of all paths:

$$
\frac{\partial z}{\partial x} = \sum_{j=1}^{k} \frac{\partial z}{\partial u_j} \, \frac{\partial u_j}{\partial x}.
$$

**Vectors.** For $$\mathbf{x} \to \mathbf{u} = g(\mathbf{x}) \to \mathbf{z} = f(\mathbf{u})$$, the derivatives are Jacobian [[Matrices]], and the chain rule is a matrix product: $$J_{f \circ g} = J_f \, J_g$$. The sum over paths above is exactly what matrix multiplication computes.

**Computation graphs.** Write the calculation as a graph: inputs on the left, each node a simple operation, the loss on the right. Then:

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
<figcaption>Figure 1. The computation graph of L = (w·x + b − y)² with w = 3, x = 2, b = 1, y = 5. Values flow forward; gradients (orange) flow backward, each one the gradient to its right times a local derivative.</figcaption>
</figure>

## Worked example
**1. One variable.** $$h(x) = \sin(x^2)$$. Outer $$f(u) = \sin u$$, inner $$u = x^2$$. So $$h'(x) = \cos(x^2) \cdot 2x$$. At $$x = 1$$: $$h'(1) = 2\cos 1 \approx 1.081$$. Finite-difference check: $$\big(\sin(1.001^2) - \sin 1\big)/0.001 \approx 1.079$$. ✓

**2. A tiny model (Figure 1).** Prediction $$z = w x + b$$, squared loss $$L = (z - y)^2$$, with $$w = 3$$, $$x = 2$$, $$b = 1$$, target $$y = 5$$.

Forward: $$u = w x = 6$$, $$z = u + b = 7$$, $$L = (7 - 5)^2 = 4$$.

Backward, right to left:

1. $$\partial L / \partial z = 2(z - y) = 2 \cdot 2 = 4$$.
2. The $$+$$ node has local derivative 1 for both inputs: $$\partial L / \partial u = 4 \cdot 1 = 4$$ and $$\partial L / \partial b = 4 \cdot 1 = 4$$.
3. The $$\times$$ node: $$\partial u / \partial w = x = 2$$ and $$\partial u / \partial x = w = 3$$. So $$\partial L / \partial w = 4 \cdot 2 = 8$$ and $$\partial L / \partial x = 4 \cdot 3 = 12$$.

Check $$\partial L / \partial w$$ numerically: with $$w = 3.001$$, $$z = 7.002$$ and $$L = 2.002^2 = 4.008004$$, so the slope is $$0.008004 / 0.001 \approx 8.004$$. ✓

A gradient step with $$\eta = 0.01$$ moves $$w$$ to $$3 - 0.08 = 2.92$$ and $$b$$ to $$1 - 0.04 = 0.96$$: the prediction drops toward the target, as it should.

**3. Sum over paths.** If $$L = (wx)^2 + wx$$, then $$w$$ reaches $$L$$ through one node $$u = wx$$ used twice. $$\partial L/\partial u = 2u + 1$$, so $$\partial L / \partial w = (2u + 1)\,x$$. At $$w = 3$$, $$x = 2$$: $$(12 + 1) \cdot 2 = 26$$.

## Where it shows up
- [[Backpropagation]] is the backward pass above, run on graphs with millions of nodes. Reusing each node's gradient (instead of re-deriving every path) makes it cost about as much as the forward pass.
- [[Neural Networks]]: the gradient of a layer's weights is "gradient from above × local derivative of the layer", e.g. $$\partial L / \partial W = \boldsymbol\delta\, \mathbf{x}^\top$$ for $$\mathbf{z} = W\mathbf{x}$$.
- [[Recurrent Neural Networks]]: the chain through time multiplies many Jacobians — the root of vanishing and exploding gradients.
- [[Jacobian and Hessian]]: the vector chain rule is a product of Jacobians.
- [[VAE|VAEs]] rely on the reparameterization trick so that the chain rule can pass through random sampling.

## Pitfalls
- **Forgetting the inner derivative.** $$\frac{d}{dx} e^{3x} = 3e^{3x}$$, not $$e^{3x}$$.
- **Forgetting to add over paths.** If a weight is used in two places (shared weights, residual connections), its gradient is the sum of both contributions.
- **Order of Jacobians.** For vectors, $$J_f J_g$$ is not $$J_g J_f$$; check the shapes.

## Learn more
- [colah's blog](https://colah.github.io/): "Calculus on Computational Graphs: Backpropagation" — the clearest picture of forward vs. reverse mode and summing over paths.
- [CS231n](https://cs231n.github.io/): the course notes "Backpropagation, Intuitions" (gates, local gradients, patterns in backward flow).
- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chapter 4, "Visualizing the chain rule and product rule".
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): lecture 1, building micrograd — the chain rule implemented by hand on a computation graph.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 5, the sections on the chain rule and on backpropagation and automatic differentiation.
