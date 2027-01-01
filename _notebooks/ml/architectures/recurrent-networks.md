---
title: Recurrent Neural Networks
updated: 2027-01-01
order: 2
tags: [deep-learning, sequences]
aliases: [RNN]
---
> **Why it matters.** Text, speech and time series come as sequences of varying length. A recurrent network reads them one step at a time while carrying a hidden state, a running summary of everything seen so far. RNNs (and their gated form, the LSTM) were the standard sequence model until about 2017, and their two weaknesses, fading gradients and strictly sequential computation, explain why [[Attention]] and the [[Transformer]] took over.

**Builds on:** [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]]<br>**Leads to:** [[Embeddings]] · [[Attention]] · [[State-Space Models]] · [[Language Models]]
{: .nb-path}

## Reading a sequence one step at a time
An [[Neural Networks|MLP]] takes a fixed-size input. A sentence does not have a fixed size, and its meaning depends on order: "dog bites man" is not "man bites dog". We could pad every sentence to a maximum length and feed the whole thing to an MLP, but then a pattern learned at position 3 would have to be relearned at position 30, just as a dense layer on an image must relearn an edge at every pixel ([[CNN]]).

A recurrent network does for time what a convolution does for space: it **shares weights across positions**. It reads the input $$x_1, x_2, \dots, x_T$$ one vector at a time (for text, $$x_t$$ is the [[Embeddings|embedding]] of token $$t$$) and keeps a **hidden state** $$h_t \in \mathbb{R}^{d_h}$$, updated by the same rule at every step:

$$
h_t = \tanh\big( W_{hh} \, h_{t-1} + W_{xh} \, x_t + b \big), \qquad \hat{y}_t = W_{hy} \, h_t .
$$

Here $$W_{xh}$$ ($$d_h \times d_x$$) reads the new input, $$W_{hh}$$ ($$d_h \times d_h$$) carries the old state forward, $$b$$ is a bias, and $$W_{hy}$$ maps the state to an output, for example logits over the next token. The initial state $$h_0$$ is usually zero. The parameter count does not depend on $$T$$, so one network handles sequences of any length.

The hidden state is the network's memory: $$h_t$$ is a function of $$x_1, \dots, x_t$$ and nothing else, so everything the network will ever know about the past must fit in those $$d_h$$ numbers.

### A three-step example
Take a scalar RNN, $$h_t = \tanh(0.5 \, h_{t-1} + x_t)$$, with $$h_0 = 0$$ and input $$x = (1, 0, 0)$$: one pulse, then silence.

- $$t = 1$$: $$h_1 = \tanh(0 + 1) = 0.762$$.
- $$t = 2$$: $$h_2 = \tanh(0.5 \cdot 0.762) = \tanh(0.381) = 0.363$$.
- $$t = 3$$: $$h_3 = \tanh(0.5 \cdot 0.363) = \tanh(0.182) = 0.180$$.

The memory of the pulse roughly halves at every step, because the recurrent weight is 0.5 and tanh is nearly linear near 0. After 10 steps it is about 0.2% of its size ($$0.5^{9} \approx 0.002$$). That fading is the forward-pass face of the vanishing-gradient problem below.

## Unrolling an RNN
Draw the loop out over time and the RNN becomes an ordinary feedforward network with one layer per time step, all layers sharing the same weights (Figure 1).

<figure class="nb-fig">
<svg viewBox="0 0 600 230" width="600" role="img" aria-label="An RNN cell drawn with a loop, and the same cell unrolled over four time steps sharing the same weights">
<defs><marker id="rnn-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 Z"/></marker><marker id="rnn-arrow2" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f2" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<text class="tb tc" x="70" y="20">folded</text>
<rect class="fm" x="46" y="97" width="48" height="36" rx="6"/><rect class="ax" x="46" y="97" width="48" height="36" rx="6"/><text class="t tc" x="70" y="120">h</text>
<text class="t tc" x="70" y="197">xₜ</text>
<line class="c1" x1="70" y1="183" x2="70" y2="135" marker-end="url(#rnn-arrow)"/>
<line class="c1" x1="70" y1="97" x2="70" y2="53" marker-end="url(#rnn-arrow)"/>
<text class="t tc" x="70" y="45">ŷₜ</text>
<path class="c2 thick" d="M94,107 C140,75 140,155 96,123" fill="none" marker-end="url(#rnn-arrow2)"/>
<text class="ts" x="112" y="78">W_hh</text>
<text class="tb tc" x="172" y="120">=</text>
<text class="tb tc" x="395" y="20">unrolled over 4 steps</text>
<text class="t tc" x="205" y="120">h₀</text>
<line class="c2 thick" x1="218" y1="115" x2="239" y2="115" marker-end="url(#rnn-arrow2)"/>
<rect class="fm" x="241" y="97" width="48" height="36" rx="6"/><rect class="ax" x="241" y="97" width="48" height="36" rx="6"/><text class="t tc" x="265" y="120">h₁</text>
<text class="t tc" x="265" y="197">x₁</text>
<line class="c1" x1="265" y1="183" x2="265" y2="135" marker-end="url(#rnn-arrow)"/>
<line class="c1" x1="265" y1="97" x2="265" y2="53" marker-end="url(#rnn-arrow)"/>
<text class="t tc" x="265" y="45">ŷ₁</text>
<line class="c2 thick" x1="289" y1="115" x2="329" y2="115" marker-end="url(#rnn-arrow2)"/>
<rect class="fm" x="331" y="97" width="48" height="36" rx="6"/><rect class="ax" x="331" y="97" width="48" height="36" rx="6"/><text class="t tc" x="355" y="120">h₂</text>
<text class="t tc" x="355" y="197">x₂</text>
<line class="c1" x1="355" y1="183" x2="355" y2="135" marker-end="url(#rnn-arrow)"/>
<line class="c1" x1="355" y1="97" x2="355" y2="53" marker-end="url(#rnn-arrow)"/>
<text class="t tc" x="355" y="45">ŷ₂</text>
<line class="c2 thick" x1="379" y1="115" x2="419" y2="115" marker-end="url(#rnn-arrow2)"/>
<rect class="fm" x="421" y="97" width="48" height="36" rx="6"/><rect class="ax" x="421" y="97" width="48" height="36" rx="6"/><text class="t tc" x="445" y="120">h₃</text>
<text class="t tc" x="445" y="197">x₃</text>
<line class="c1" x1="445" y1="183" x2="445" y2="135" marker-end="url(#rnn-arrow)"/>
<line class="c1" x1="445" y1="97" x2="445" y2="53" marker-end="url(#rnn-arrow)"/>
<text class="t tc" x="445" y="45">ŷ₃</text>
<line class="c2 thick" x1="469" y1="115" x2="509" y2="115" marker-end="url(#rnn-arrow2)"/>
<rect class="fm" x="511" y="97" width="48" height="36" rx="6"/><rect class="ax" x="511" y="97" width="48" height="36" rx="6"/><text class="t tc" x="535" y="120">h₄</text>
<text class="t tc" x="535" y="197">x₄</text>
<line class="c1" x1="535" y1="183" x2="535" y2="135" marker-end="url(#rnn-arrow)"/>
<line class="c1" x1="535" y1="97" x2="535" y2="53" marker-end="url(#rnn-arrow)"/>
<text class="t tc" x="535" y="45">ŷ₄</text>
<text class="ts tc" x="310.0" y="105">W_hh</text>
<text class="ts tc" x="400.0" y="105">W_hh</text>
<text class="ts tc" x="490.0" y="105">W_hh</text>
<text class="ts tc" x="300" y="226">the same W_xh, W_hh, W_hy at every step; gradients flow back along the orange arrows</text>
</svg>
<figcaption>Figure 1. Left: the RNN cell with its recurrent loop (weight W_hh). Right: the same cell unrolled over four steps. Each copy reads one input x_t, updates the state, and emits an output ŷ_t; all copies share the same weights. Backpropagation through time is ordinary backpropagation on the unrolled graph, and the gradient from ŷ₄ to h₁ passes through W_hh three times.</figcaption>
</figure>

**Training.** For a language model, the output at step $$t$$ predicts token $$t + 1$$, and the loss is the sum of the per-step [[Cross-Entropy|cross-entropies]]:

$$
L = \sum_{t=1}^{T} \ell_t, \qquad \ell_t = -\log \mathrm{softmax}(\hat{y}_t)_{x_{t+1}} .
$$

During training the true previous token is fed in at each step, not the model's own prediction (**teacher forcing**), so all targets are known in advance.

**Backpropagation through time (BPTT)** is just [[Backpropagation]] on the unrolled graph. Because the weights are shared, the gradient of a weight is the sum of its gradients at every time step, for example

$$
\frac{\partial L}{\partial W_{hh}} = \sum_{t=1}^{T} \Big( \delta_t \odot (1 - h_t^2) \Big) h_{t-1}^\top , \qquad \delta_t = \frac{\partial L}{\partial h_t} ,
$$

where $$1 - h_t^2$$ is the tanh derivative. The term $$\delta_t$$ collects gradient from two places: from the output at step $$t$$, and from all later steps, which depend on $$h_t$$ through $$h_{t+1}$$. So the computation starts at the last step and works back to the first.

The backward pass needs all $$T$$ hidden states, so memory grows linearly with $$T$$. For long sequences this is too much. **Truncated BPTT** splits the sequence into chunks (say 100 steps). The forward pass still carries the hidden state from one chunk to the next, but the gradient stops at each chunk boundary.

## Why gradients vanish or explode
How much does the state at an early step $$t$$ still matter for the loss at a later step $$T$$? Start with the scalar RNN from above, $$h_t = \tanh(0.5 \, h_{t-1} + x_t)$$. A small change in $$h_{t-1}$$ is multiplied by the weight 0.5, and then by the slope of tanh, which is at most 1. So each step passes on at most half of the change, and after 30 steps at most $$0.5^{30} \approx 10^{-9}$$ of it is left. With a weight of 1.1 in place of 0.5, and tanh slopes close to 1, the change would grow instead, by up to $$1.1^{30} \approx 17$$.

With a vector state the argument is the same, with the matrix $$W_{hh}$$ in place of the weight. By the [[Chain Rule]], the effect goes through every step in between:

$$
\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \frac{\partial h_k}{\partial h_{k-1}} = \prod_{k=t+1}^{T} \mathrm{diag}\big(1 - h_k^2\big) \, W_{hh} .
$$

This is $$T - t$$ factors of the *same* matrix $$W_{hh}$$, each also multiplied by tanh slopes in $$(0, 1]$$. Take norms; the norm of a product is at most the product of norms, and $$\lVert \mathrm{diag}(1 - h_k^2) \rVert \le 1$$:

$$
\Big\lVert \frac{\partial h_T}{\partial h_t} \Big\rVert \le \lVert W_{hh} \rVert^{\,T-t} .
$$

If the largest singular value of $$W_{hh}$$ is below 1, the gradient from $$T - t$$ steps back shrinks **at least** geometrically: with 0.9 and 30 steps, $$0.9^{30} \approx 0.04$$.

If $$W_{hh}$$ has an [[Eigenvalues|eigenvalue]] of magnitude above 1, the product can grow geometrically along that eigenvector, and only saturating tanh units, whose slope is small, hold it back. (Without the tanh, the product is $$W_{hh}^{T-t}$$, which for large $$T - t$$ grows or shrinks like the same power of the magnitude of its largest eigenvalue.)

The consequence is specific. A *vanishing* gradient does not stop training; it makes the network blind to **long-range dependencies**. The gradient signal saying "the verb at step 40 should agree with the subject at step 2" arrives scaled down by $$0.9^{38} \approx 0.02$$ and is drowned by local signals, so in practice vanilla RNNs learn dependencies spanning about 10 to 20 steps and little beyond.

<figure class="nb-fig">
<div class="nb-widget" data-widget="rnn-unroll" data-config='{"rho":0.9,"T":30,"tanh":true}'></div>
<figcaption>Try it: backpropagation through time in an RNN with 8 hidden units and W = ρ·(orthogonal matrix), so every singular value of W equals ρ. The gradient norm at step t is at most ρ^(T−t) (dashed), the bound derived above. At ρ = 0.9 the bound falls below 0.05 over 30 steps; the gradient itself falls much further, to about 10⁻⁶, because the tanh slopes shrink it at every step. Switch off tanh and the two curves coincide; then move ρ just above 1 and the gradient grows instead. With tanh on, it vanishes here even at ρ = 1.5.</figcaption>
</figure>

**Gradient clipping** handles the exploding side. If the gradient's norm exceeds a threshold $$c$$, rescale it:

$$
g \leftarrow g \cdot \min\Big(1, \frac{c}{\lVert g \rVert}\Big) .
$$

The direction is kept and only the step length is capped, so a rare huge gradient (a "cliff" in the loss surface) cannot throw the weights far away. Clipping by global norm, often at $$c = 1$$, is still standard when training Transformers. It does nothing for vanishing gradients, which need a change of architecture.

## The LSTM
The **long short-term memory** (LSTM, Hochreiter and Schmidhuber 1997) is built to avoid this long product. In the plain RNN the state is *rewritten* at every step, $$h_t = \tanh(W h_{t-1} + \dots)$$, so the old state passes through a matrix and a squashing function each time. The LSTM adds a second state, the **cell** $$c_t$$, and updates it by addition:

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t .
$$

Here $$\tilde{c}_t$$ is the **candidate**, the new content that could be written, and $$\odot$$ is elementwise product. The vectors $$f_t$$ and $$i_t$$ are **gates**: each of their entries is a number between 0 and 1 that says how much to let through. Take one entry of the cell that holds 3, and a candidate value of 0.8:

- With $$f_t = 1$$ and $$i_t = 0$$, the entry stays at 3. It can be kept this way for many steps.
- With $$f_t = 0$$ and $$i_t = 1$$, the entry is replaced by 0.8.
- With $$f_t = 0.5$$ and $$i_t = 1$$, the entry becomes $$0.5 \cdot 3 + 0.8 = 2.3$$.

A third gate $$o_t$$ decides how much of the cell the rest of the network sees: $$h_t = o_t \odot \tanh(c_t)$$. So there are three gates:

- the **forget gate** $$f_t$$ decides how much of each cell entry to keep;
- the **input gate** $$i_t$$ decides how much of the candidate $$\tilde{c}_t$$ to write;
- the **output gate** $$o_t$$ decides how much of the cell to expose as $$h_t$$.

**Where the gates come from.** The network learns them. Each gate is a small layer of its own that reads the previous output and the new input, joined into one vector $$[h_{t-1}, x_t]$$, and ends in a [[Sigmoid]] $$\sigma$$, which keeps its values in $$(0, 1)$$:

$$
f_t = \sigma(W_f [h_{t-1}, x_t] + b_f), \qquad i_t = \sigma(W_i [h_{t-1}, x_t] + b_i), \qquad o_t = \sigma(W_o [h_{t-1}, x_t] + b_o) .
$$

The candidate is computed from the same vector, with a tanh:

$$
\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c) .
$$

<figure class="nb-fig">
<img src="/assets/img/notebook/recurrent-networks-lstm-chain.png" alt="Three LSTM cells in a row, the outer two faded. In the middle cell, a horizontal line along the top carries the cell state through a multiply node and an add node; below it, four yellow boxes (sigma, sigma, tanh, sigma) read the previous output and the input x_t from a line along the bottom, and feed the multiply and add nodes; a tanh of the cell state is multiplied by the last gate to give the output h_t." width="640" loading="lazy">
<figcaption>Figure 2. The LSTM unrolled over three steps, with the middle one drawn out. The line along the top is the cell c_t: it is only multiplied by the forget gate (×) and added to (+), never passed through a weight matrix. The four yellow boxes are the learned layers, from left to right f_t, i_t, the candidate c̃_t (tanh) and o_t, all reading [h_{t−1}, x_t] from the line along the bottom; h_t = o_t ⊙ tanh(c_t) leaves at the top.
<span class="nb-credit">Source: Christopher Olah (2015), <a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">Understanding LSTM Networks</a>.</span></figcaption>
</figure>

**Why gradients survive.** Along the cell path, ignoring the indirect dependence of the gates on $$c_{t-1}$$ through $$h_{t-1}$$,

$$
\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t) .
$$

There is no weight matrix and no tanh slope on this path, only the forget gate. When the network wants to remember something, it keeps $$f_t \approx 1$$ for that entry, and the gradient flows back through many steps almost undiminished: the same "identity plus something" structure that makes [[Residual Connections]] work, here along time instead of depth. (The forget gate was added a few years after the original LSTM, which effectively had $$f_t = 1$$; a common trick initializes $$b_f$$ to 1 or more so that cells start out remembering.)

**Cost.** An LSTM has four weight matrices of size $$d_h \times (d_h + d_x)$$ plus four biases, $$4 \big( d_h (d_h + d_x) + d_h \big)$$ parameters, four times a plain RNN. With $$d_h = d_x = 256$$: $$4 \cdot (256 \cdot 512 + 256) = 525{,}312$$. (PyTorch's `nn.LSTM` reports 526,336 for this layer, because it keeps two bias vectors in each of the four places where one would do.)

The **GRU** (gated recurrent unit, 2014) is a lighter variant with two gates and no separate cell: an update gate $$z_t$$ interpolates between the old state and a candidate, $$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$, and a reset gate controls how much of $$h_{t-1}$$ the candidate sees. It performs about as well as the LSTM on many tasks with three matrices instead of four.

## The bottleneck, and why attention took over
In the 2014 **encoder–decoder** (sequence-to-sequence) model for translation, one RNN reads the source sentence and its final state $$h_T$$ initializes a second RNN that writes the translation. Everything about the source, however long, must pass through that one fixed-size vector. Translation quality dropped markedly on long sentences.

**Attention** (Bahdanau, Cho and Bengio, 2014) removed this bottleneck: at each output step the decoder computes a [[Softmax]]-weighted average of *all* encoder states, choosing which source words to look at. The [[Attention]] note develops this mechanism. The [[Transformer]] (2017) then removed the recurrence altogether, for two reasons that follow from this note:

- **Path length.** In an RNN, information from step 1 reaches step $$T$$ through $$T - 1$$ applications of the recurrence, and gradients travel the same long path. In self-attention every token reaches every other in one step.
- **Parallelism.** $$h_t$$ cannot be computed before $$h_{t-1}$$, so training an RNN on a sequence of length $$T$$ takes $$T$$ sequential steps, each a small matrix–vector product that uses a GPU poorly. Attention processes all positions of a training sequence at once as large matrix products ([[How a GPU Works]]).

The trade goes the other way at inference. An RNN carries a fixed-size state, so generating each new token costs the same and memory does not grow with context; a Transformer must keep a [[KV Cache]] that grows linearly with context. Recent **linear recurrent** architectures (state-space models such as Mamba, and RNN-like models such as RWKV) try to get both: their recurrences are linear in the state, which lets training run in parallel over the sequence (as a scan), while generation keeps a constant-size state. The price is that a fixed-size state cannot store an arbitrarily long context exactly, so these models fall behind attention on tasks that need precise recall, and large models built from them usually keep a few attention layers ([[State-Space Models]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">An LSTM cell entry has $$c_{t-1} = 2$$, forget gate $$f_t = 0.9$$, input gate $$i_t = 0.5$$ and candidate $$\tilde c_t = -0.4$$. What is $$c_t$$, and what is $$\partial c_t / \partial c_{t-1}$$ along the cell path?</summary>

$$c_t = 0.9 \cdot 2 + 0.5 \cdot (-0.4) = 1.8 - 0.2 = 1.6$$. Along the cell path the derivative is just the forget gate, $$0.9$$: no weight matrix and no tanh slope.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In a plain RNN the largest singular value of $$W_{hh}$$ is 0.8. How much can the gradient from 20 steps back be at most, and what does that mean for learning?</summary>

At most $$0.8^{20} \approx 0.012$$ of its size. Training still runs, but the signal linking an output to an input 20 steps earlier is drowned by local signals, so the network rarely learns such long-range dependencies (see [Why gradients vanish or explode](#why-gradients-vanish-or-explode)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">How many parameters does an LSTM layer with hidden size $$d_h = 128$$ and input size $$d_x = 64$$ have?</summary>

Three gates and the candidate, each with a $$d_h \times (d_h + d_x)$$ matrix and a bias:

$$
4 \big( 128 \cdot 192 + 128 \big) = 4 \cdot 24{,}704 = 98{,}816 .
$$

</details>

## Learn more
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 10 (Sequence Modeling: Recurrent and Recursive Nets).
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): lectures and notes on recurrent networks, vanishing gradients and LSTMs.
- [colah's blog](https://colah.github.io/): "Understanding LSTM Networks", the classic diagram-first explanation of the LSTM.
