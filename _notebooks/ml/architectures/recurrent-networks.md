---
title: Recurrent Neural Networks
updated: 2027-01-02
order: 2
tags: [deep-learning, sequences]
aliases: [RNN]
---
> **Why it matters.** Text, speech and time series come as sequences of varying length. A recurrent network reads them one step at a time while carrying a hidden state, a running summary of everything seen so far. Recurrent neural networks (RNNs), and an improved form called the LSTM, were the standard sequence model until about 2017. They have two weaknesses. The training signal from early steps fades on its way through the sequence, and the steps must be computed one after the other, which is slow on a GPU. These two weaknesses explain why [[Attention]] and the [[Transformer]] took over.

**Builds on:** [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]]<br>**Leads to:** [[Embeddings]] · [[Attention]] · [[State-Space Models]] · [[Language Models]]
{: .nb-path}

## Reading a sequence one step at a time
An [[Neural Networks|MLP]] takes a fixed-size input. A sentence does not have a fixed size, and its meaning depends on order: "dog bites man" is not "man bites dog". We could add empty filler words until every sentence has the same maximum length (**padding**) and feed the whole thing to an MLP. But an MLP has separate weights for every position, so a pattern learned at position 3 would have to be learned again at position 30, just as a dense layer on an image must relearn an edge at every pixel ([[CNN]]).

A recurrent network does for time what a convolution does for space: it **shares weights across positions**. It reads the input $$x_1, x_2, \dots, x_T$$ one vector at a time, where $$T$$ is the length of the sequence. Text is first cut into **tokens**, which are words or pieces of words, and $$x_t$$ is then a list of numbers that stands for token $$t$$, called its [[Embeddings|embedding]]. The network keeps a **hidden state** $$h_t$$, a vector of $$d_h$$ numbers, updated by the same rule at every step:

$$
h_t = \tanh\big( W_{hh} \, h_{t-1} + W_{xh} \, x_t + b \big), \qquad \hat{y}_t = W_{hy} \, h_t .
$$

- $$W_{xh}$$ reads the new input. It has shape $$d_h \times d_x$$, where $$d_x$$ is the number of entries of $$x_t$$.
- $$W_{hh}$$, of shape $$d_h \times d_h$$, carries the old state $$h_{t-1}$$ forward.
- $$b$$ is a bias vector.
- $$\tanh$$ is applied to each entry and squeezes it into the range from −1 to 1 ([[Activation Functions]]).
- $$\hat{y}_t$$ is the output at step $$t$$, computed from the state by $$W_{hy}$$. In a model that predicts the next token, it holds one score (a logit) for every possible token.

The initial state $$h_0$$ is usually zero. The three matrices and the bias are the same at every step, so the parameter count does not depend on $$T$$, and one network handles sequences of any length.

The hidden state is the network's memory: $$h_t$$ is a function of $$x_1, \dots, x_t$$ and nothing else, so everything the network will ever know about the past must fit in those $$d_h$$ numbers.

### A three-step example
Take the smallest possible RNN, where the state and each input are single numbers. Let the recurrent weight be 0.5, the input weight 1 and the bias 0, so $$h_t = \tanh(0.5 \, h_{t-1} + x_t)$$. Start at $$h_0 = 0$$ and feed in $$x = (1, 0, 0)$$: a 1 at the first step, and nothing after that.

- $$t = 1$$: $$h_1 = \tanh(0 + 1) = 0.762$$.
- $$t = 2$$: $$h_2 = \tanh(0.5 \cdot 0.762 + 0) = \tanh(0.381) = 0.363$$.
- $$t = 3$$: $$h_3 = \tanh(0.5 \cdot 0.363 + 0) = \tanh(0.182) = 0.180$$.

The memory of the 1 roughly halves at every step, because the recurrent weight is 0.5 and $$\tanh(z) \approx z$$ for small $$z$$. From step 1 to step 10 it is halved 9 times, so at step 10 about 0.2% of $$h_1$$ is left ($$0.5^{9} \approx 0.002$$). Training has the same problem in the other direction: the gradient shrinks on its way back through the steps, as the section on vanishing gradients shows.

## Unrolling an RNN
Draw the loop out over time and the RNN becomes an ordinary feedforward network, one without loops, with one layer per time step, all layers sharing the same weights (Figure 1).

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

**Training.** A language model is trained to predict the next token of a text. The output at step $$t$$ predicts token $$t + 1$$, and the loss is the sum of the [[Cross-Entropy|cross-entropies]] of all steps:

$$
L = \sum_{t=1}^{T} \ell_t, \qquad \ell_t = -\log \mathrm{softmax}(\hat{y}_t)_{x_{t+1}} .
$$

The [[Softmax]] turns the scores $$\hat{y}_t$$ into probabilities, and the subscript $$x_{t+1}$$ picks the probability of the token that really comes next. If the model gives that token probability 0.25, for example, the loss of this step is $$-\log 0.25 \approx 1.39$$.

During training each step reads the true previous token from the text, not the token the model predicted (**teacher forcing**). One wrong prediction therefore does not spoil the input of the following steps.

**Backpropagation through time (BPTT)** is [[Backpropagation]] on the unrolled network. A shared weight influences the loss through every step where it is used, so its gradient is the sum of its gradients at every time step, for example

$$
\frac{\partial L}{\partial W_{hh}} = \sum_{t=1}^{T} \Big( \delta_t \odot (1 - h_t^2) \Big) h_{t-1}^\top , \qquad \delta_t = \frac{\partial L}{\partial h_t} ,
$$

where $$1 - h_t^2$$ is the slope of tanh at step $$t$$, computed for each entry, and $$\odot$$ multiplies two vectors entry by entry. The term $$\delta_t$$ collects gradient from two places: from the output at step $$t$$, and from all later steps, which depend on $$h_t$$ through $$h_{t+1}$$. So the computation starts at the last step and works back to the first.

The backward pass needs all $$T$$ hidden states, so memory grows linearly with $$T$$. For long sequences this is too much. **Truncated BPTT** splits the sequence into chunks (say 100 steps). The forward pass still carries the hidden state from one chunk to the next, but the gradient stops at each chunk boundary. The price is that no weight is corrected for a mistake whose cause lies in an earlier chunk.

## Why gradients vanish or explode
How much does the state at an early step $$t$$ still matter for the loss at a later step $$T$$? Start with the scalar RNN from above, $$h_t = \tanh(0.5 \, h_{t-1} + x_t)$$. A small change in $$h_{t-1}$$ is multiplied by the weight 0.5, and then by the slope of tanh, which is at most 1. So each step passes on at most half of the change, and after 30 steps at most $$0.5^{30} \approx 10^{-9}$$ of it is left. With a weight of 1.1 in place of 0.5, and tanh slopes close to 1, the change would grow instead, by up to $$1.1^{30} \approx 17$$.

With a vector state the argument is the same, with the matrix $$W_{hh}$$ in place of the weight. By the [[Chain Rule]], the effect goes through every step in between:

$$
\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \frac{\partial h_k}{\partial h_{k-1}} = \prod_{k=t+1}^{T} \mathrm{diag}\big(1 - h_k^2\big) \, W_{hh} .
$$

The sign $$\prod$$ means "multiply all of these". Each factor is one step of the recurrence: first multiply by $$W_{hh}$$, then by the slopes of tanh. $$\mathrm{diag}(\cdot)$$ is the matrix with these slopes on its diagonal and zeros elsewhere.

So the product contains $$T - t$$ copies of the *same* matrix $$W_{hh}$$. To see how large it can be, use the norm of a matrix, written $$\lVert W \rVert$$: the largest factor by which the matrix can stretch a vector, which is its largest singular value ([[SVD]]). Two facts are enough. The norm of a product is at most the product of the norms. And tanh slopes are never above 1, so $$\lVert \mathrm{diag}(1 - h_k^2) \rVert \le 1$$. Together:

$$
\Big\lVert \frac{\partial h_T}{\partial h_t} \Big\rVert \le \lVert W_{hh} \rVert^{\,T-t} .
$$

If the largest singular value of $$W_{hh}$$ is below 1, the gradient is multiplied by at most this number at every step back. With a largest singular value of 0.9 and 30 steps, at most $$0.9^{30} \approx 0.04$$ of it is left.

If $$W_{hh}$$ has an [[Eigenvalues|eigenvalue]] of magnitude above 1, then a change in the direction of its eigenvector can grow by that factor at every step. What can hold it back is the slope of tanh. When the input of a tanh is far from 0, its output is close to 1 or −1 and hardly changes any more (it *saturates*), so its slope is close to 0. (Without the tanh, the product is $$W_{hh}^{T-t}$$, which for large $$T - t$$ grows or shrinks like the same power of the magnitude of its largest eigenvalue.)

A *vanishing* gradient does not stop training, because the gradients from recent steps are still large. What the network fails to learn are **long-range dependencies**, connections between steps that are far apart. Suppose the verb at step 40 must agree with the subject at step 2. The gradient that teaches this travels back 38 steps. With a factor of 0.9 per step it arrives scaled down to $$0.9^{38} \approx 0.02$$, and the much larger gradients from nearby words hide it. In practice plain RNNs learn dependencies spanning about 10 to 20 steps and little beyond.

<figure class="nb-fig">
<div class="nb-widget" data-widget="rnn-unroll" data-config='{"rho":0.9,"T":30,"tanh":true}'></div>
<figcaption>Try it: backpropagation through time in an RNN with 8 hidden units. The recurrent matrix W is a number ρ times an orthogonal matrix, which is a matrix that does not change the length of a vector. So every singular value of W equals ρ. The gradient norm at step t is at most ρ^(T−t) (dashed), the bound derived above. At ρ = 0.9 the bound falls below 0.05 over 30 steps; the gradient itself falls much further, to about 10⁻⁶, because the tanh slopes shrink it at every step. Switch off tanh and the two curves coincide; then move ρ just above 1 and the gradient grows instead. With tanh on, it vanishes here even at ρ = 1.5.</figcaption>
</figure>

**Gradient clipping** deals with gradients that explode. Let $$g$$ be the gradient of all weights, written as one long vector. If its norm (its length) is above a chosen threshold $$c$$, shrink it to length $$c$$:

$$
g \leftarrow g \cdot \min\Big(1, \frac{c}{\lVert g \rVert}\Big) .
$$

With $$c = 1$$, a gradient of norm 50 is divided by 50, and a gradient of norm 0.3 stays as it is. The direction is kept and only the length is limited, so a single huge gradient cannot throw the weights far away. Clipping the norm of all gradients together, often at $$c = 1$$, is still standard when training Transformers. It does nothing for vanishing gradients, because it never makes a gradient larger. They need a change of architecture.

## The LSTM
The **long short-term memory** (LSTM, Hochreiter and Schmidhuber 1997) is built to avoid the long product of matrices that makes gradients vanish. In the plain RNN the state is *rewritten* at every step, $$h_t = \tanh(W h_{t-1} + \dots)$$, so the old state passes through a matrix and a squashing function each time. The LSTM adds a second state, the **cell** $$c_t$$ (not related to the clipping threshold $$c$$), and updates it by addition:

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t .
$$

Here $$\tilde{c}_t$$ is the **candidate**, the new content that could be written, and $$\odot$$ is elementwise product. The vectors $$f_t$$ and $$i_t$$ are **gates**: each of their entries is a number between 0 and 1 that says how much to let through. Take one entry of the cell that holds 3, and a candidate value of 0.8:

- With $$f_t = 1$$ and $$i_t = 0$$, the entry is $$1 \cdot 3 + 0 \cdot 0.8 = 3$$, unchanged. It can be kept this way for many steps.
- With $$f_t = 0$$ and $$i_t = 1$$, the entry becomes $$0 \cdot 3 + 1 \cdot 0.8 = 0.8$$. The old value is forgotten.
- With $$f_t = 0.5$$ and $$i_t = 1$$, the entry becomes $$0.5 \cdot 3 + 0.8 = 2.3$$.

A third gate $$o_t$$ decides how much of the cell the rest of the network sees: $$h_t = o_t \odot \tanh(c_t)$$. So there are three gates:

- the **forget gate** $$f_t$$ decides how much of each cell entry to keep;
- the **input gate** $$i_t$$ decides how much of the candidate $$\tilde{c}_t$$ to write;
- the **output gate** $$o_t$$ decides how much of the cell to expose as $$h_t$$.

**Where the gates come from.** The network learns them. Each gate is a small layer of its own that reads the previous output and the new input, joined into one vector $$[h_{t-1}, x_t]$$, and ends in a [[Sigmoid]] $$\sigma$$, which keeps its values between 0 and 1. Each has its own weight matrix $$W$$ and bias $$b$$, marked with the letter of the gate:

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

**Why gradients survive.** How does $$c_t$$ change when $$c_{t-1}$$ changes a little? In $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$, each entry of $$c_{t-1}$$ is multiplied by its forget gate. (The gates also depend on $$c_{t-1}$$ indirectly, through $$h_{t-1}$$. We leave that second path out here and look only at the direct one.) So along the cell path

$$
\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t) .
$$

There is no weight matrix and no tanh slope on this path, only the forget gate. When the network wants to remember something, it keeps $$f_t \approx 1$$ for that entry, and the gradient shrinks only slowly. With $$f_t = 0.99$$ at every step, $$0.99^{30} \approx 0.74$$ of it is left after 30 steps, against 0.04 with a factor of 0.9. [[Residual Connections]] use the same idea from layer to layer: the old value is carried over unchanged and something new is added to it. In the LSTM this happens from time step to time step.

The forget gate was added a few years after the original LSTM, which had no forget gate and so behaved as if $$f_t = 1$$. A common trick is to start training with $$b_f = 1$$ or more. The sigmoid then starts above 0.7 ($$\sigma(1) \approx 0.73$$) when the rest of its input is near 0, so the cells keep most of their content from the beginning.

**Cost.** The three gates and the candidate each have a weight matrix of size $$d_h \times (d_h + d_x)$$ and a bias with $$d_h$$ entries. That makes $$4 \big( d_h (d_h + d_x) + d_h \big)$$ parameters. A plain RNN has one such matrix and bias for its state, so the LSTM has four times as many. With $$d_h = d_x = 256$$ the matrices are $$256 \times 512$$, and the count is $$4 \cdot (256 \cdot 512 + 256) = 525{,}312$$. (PyTorch's `nn.LSTM` reports 526,336 for this layer, because it keeps two bias vectors in each of the four places where one would do.)

The **GRU** (gated recurrent unit, 2014) is a lighter variant with two gates and no separate cell: an update gate $$z_t$$ mixes the old state with a candidate $$\tilde{h}_t$$, $$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$. With $$z_t = 0.25$$, for example, the new state is 75% old state and 25% candidate. A reset gate controls how much of $$h_{t-1}$$ the candidate sees. The GRU performs about as well as the LSTM on many tasks. It has three matrices (two gates and the candidate) instead of four, so a quarter fewer parameters.

## The bottleneck, and why attention took over
In the 2014 **encoder–decoder** (sequence-to-sequence) model for translation, one RNN, the **encoder**, reads the source sentence. Its final state $$h_T$$ becomes the starting state of a second RNN, the **decoder**, which writes the translation. Everything about the source sentence must pass through this one vector, which has the same size for a sentence of 5 words and for one of 50. Translation quality dropped markedly on long sentences.

**Attention** (Bahdanau, Cho and Bengio, 2014) removed this bottleneck: at each output step the decoder computes a [[Softmax]]-weighted average of *all* encoder states, choosing which source words to look at. The [[Attention]] note develops this mechanism. The [[Transformer]] (2017) then removed the recurrence altogether, for two reasons that follow from this note:

- **Path length.** In an RNN, information from step 1 reaches step $$T$$ through $$T - 1$$ applications of the recurrence, and gradients travel the same long path. In self-attention, the form of attention the Transformer uses within one sequence, every token takes information directly from every other token, in one step.
- **Parallelism.** $$h_t$$ cannot be computed before $$h_{t-1}$$, so training an RNN on a sequence of length $$T$$ takes $$T$$ sequential steps, each a small matrix–vector product. A GPU has thousands of arithmetic units that work at the same time, and a small product keeps only few of them busy. Attention processes all positions of a training sequence at once as large matrix products ([[How a GPU Works]]).

When a trained model generates text, the RNN has the advantage. It carries a state of fixed size, so every new token costs the same and memory does not grow with the length of the text. A Transformer must store some vectors for every earlier token (the [[KV Cache]]), so its memory grows in proportion to the length.

Recent **linear recurrent** architectures, such as Mamba and RWKV, try to get both advantages. They leave out the tanh between one state and the next. The steps are then plain multiplications and additions, which can be regrouped and computed in parallel during training, while generation still needs only a state of fixed size. The price is that a state of fixed size cannot store an arbitrarily long text exactly. These models therefore do worse than attention on tasks that need exact recall, such as repeating a name from far back in the text, and large models built from them usually keep a few attention layers ([[State-Space Models]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">An LSTM cell entry has $$c_{t-1} = 2$$, forget gate $$f_t = 0.9$$, input gate $$i_t = 0.5$$ and candidate $$\tilde c_t = -0.4$$. What is $$c_t$$, and what is $$\partial c_t / \partial c_{t-1}$$ along the cell path?</summary>

$$c_t = 0.9 \cdot 2 + 0.5 \cdot (-0.4) = 1.8 - 0.2 = 1.6$$. Along the cell path the derivative is just the forget gate, $$0.9$$: no weight matrix and no tanh slope.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In a plain RNN the largest singular value of $$W_{hh}$$ is 0.8. How much can the gradient from 20 steps back be at most, and what does that mean for learning?</summary>

At most $$0.8^{20} \approx 0.012$$ of its size. Training still runs, but the gradient linking an output to an input 20 steps earlier is hidden by the much larger gradients from nearby steps, so the network rarely learns such long-range dependencies (see [Why gradients vanish or explode](#why-gradients-vanish-or-explode)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">How many parameters does an LSTM layer with hidden size $$d_h = 128$$ and input size $$d_x = 64$$ have?</summary>

Three gates and the candidate, each with a $$d_h \times (d_h + d_x)$$ matrix, here $$128 \times 192$$, and a bias with 128 entries:

$$
4 \big( 128 \cdot 192 + 128 \big) = 4 \cdot 24{,}704 = 98{,}816 .
$$

</details>

## Learn more
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 10 (Sequence Modeling: Recurrent and Recursive Nets).
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): lectures and notes on recurrent networks, vanishing gradients and LSTMs.
- [colah's blog](https://colah.github.io/): "Understanding LSTM Networks", the classic diagram-first explanation of the LSTM.
