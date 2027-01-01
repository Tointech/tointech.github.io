---
title: State-Space Models
updated: 2027-01-01
order: 8
tags: [architectures, sequences]
aliases: [SSM, Mamba, Linear Recurrence]
---
> **Why it matters.** A [[Transformer]] trains in parallel but pays quadratically in sequence length and keeps a [[KV Cache]] that grows with every token; an [[RNN]] carries a fixed-size state but trains one step at a time. State-space models are recurrent networks whose recurrence is *linear*, which lets them train in parallel (as a convolution or a parallel scan) and still generate with a constant-size state. Mamba added input-dependent ("selective") dynamics that made them competitive with attention on language, and many recent long-context models are SSM–attention hybrids.

**Builds on:** [[Recurrent Neural Networks]] · [[Convolutional Neural Networks]] · [[Attention]] · [[Eigenvalues and Eigenvectors]] · [[Taylor Series]]<br>**Leads to:** [[Long Context]] · [[KV Cache]] · [[Language Models]] · [[Kernels and Compilers]]
{: .nb-path}

## A recurrence that trains in parallel
The [[Recurrent Neural Networks]] note ended with a trade. An RNN updates $$h_t = \tanh(W h_{t-1} + U x_t)$$: generation is cheap (a fixed-size state, constant work per token), but training on a sequence of length $$L$$ takes $$L$$ sequential steps, because the tanh forbids computing $$h_t$$ before $$h_{t-1}$$. Attention is the opposite: all positions train at once, but each generated token reads a cache of all previous ones.

Now drop the nonlinearity from the recurrence. Take one number as the state, $$h_t = a \, h_{t-1} + b \, x_t$$ with $$h_0 = 0$$, and write out three steps:

$$
h_1 = b x_1 , \qquad h_2 = a b x_1 + b x_2 , \qquad h_3 = a^2 b x_1 + a b x_2 + b x_3 .
$$

Each state is a weighted sum of the inputs so far, and the weights $$b, ab, a^2 b, \dots$$ are known in advance. So $$h_3$$ can be computed directly from the inputs, without waiting for $$h_2$$. A tanh around each step would make this impossible.

With a vector state the numbers become matrices. The linear recurrence $$h_t = \bar{A} h_{t-1} + \bar{B} x_t$$ unrolls into $$h_t = \sum_{j} \bar{A}^{\,j} \bar{B} x_{t-j}$$. This is a convolution, and it can be computed for all $$t$$ at once.

The model still needs nonlinearity somewhere. It moves into the layers between recurrences, and, in Mamba, into how $$\bar{A}$$ and $$\bar{B}$$ are chosen per token. State-space models (SSMs) are this family, and they come from an old tool of control theory and signal processing.

## Continuous-time state spaces
In their original form these models run in continuous time, like a physical system. Start with a state that is a single number $$h(t)$$:

$$
h'(t) = a \, h(t) + b \, x(t) .
$$

Here $$h'(t)$$ is how fast the state is changing, and $$a$$ is negative. Think of a leaky tank: the input $$x$$ fills it, and the term $$a h$$ drains it, faster when it is fuller. (The technical name is a *leaky integrator*.) Without input the state decays as $$e^{a t}$$. With $$a = -0.5$$, for example, $$e^{-1} \approx 37\%$$ of it is left after 2 units of time. So the state remembers the input over a time scale of $$1 / \lvert a \rvert$$.

One number holds only one fading memory. A **linear state-space model** keeps $$N$$ numbers, $$h(t) \in \mathbb{R}^N$$, and maps an input signal $$x(t)$$ to an output signal $$y(t)$$:

$$
h'(t) = A \, h(t) + B \, x(t), \qquad y(t) = C \, h(t),
$$

with $$A \in \mathbb{R}^{N \times N}$$, $$B \in \mathbb{R}^{N \times 1}$$, $$C \in \mathbb{R}^{1 \times N}$$. Each matrix has one job:

- $$A$$ says how the memory evolves on its own.
- $$B$$ says how the input writes into it.
- $$C$$ says how the output reads it.

(Models usually add a direct skip connection from input to output as well, omitted here.)

The [[Eigenvalues and Eigenvectors|eigenvalues]] of $$A$$ play the role of $$a$$. Different (complex) eigenvalues give a bank of memories with different time scales and oscillation frequencies. They must have negative real part, as $$a$$ was negative, for the memory to fade instead of blowing up.

In a deep network the model is applied to each of the $$D$$ channels of the hidden vector separately (one scalar input and output per channel, each with its own $$N$$-dimensional state), and the channels are mixed by ordinary linear layers in between, much as depthwise convolutions are mixed by pointwise ones.

## Discretization
Tokens arrive at discrete steps, so the differential equation (ODE) must become a recurrence: a rule that gives the state one step later. Choose a **step size** $$\Delta > 0$$, and start again with a single number, with $$a = -1$$, $$b = 1$$ and $$\Delta = 0.5$$.

1. **The old state fades.** Over one step it is multiplied by $$e^{a \Delta} = e^{-0.5} \approx 0.61$$.
2. **The new input is added.** Assume the input is constant over the step (the **zero-order hold**). Input that enters early in the step has already faded a little by the end, and input that enters late has not. Adding all of it up gives a factor $$\frac{e^{a\Delta} - 1}{a} \, b = 1 - e^{-0.5} \approx 0.39$$.

The recurrence is $$h_k = 0.61 \, h_{k-1} + 0.39 \, x_k$$.

**The general case** follows the same two steps, with the matrix exponential $$e^{A \Delta}$$ (the series for $$e^x$$ with a matrix in place of $$x$$) instead of a number. The ODE has the exact solution

$$
h(t + \Delta) = e^{A \Delta} h(t) + \int_0^{\Delta} e^{A (\Delta - s)} B \, x(t + s) \, ds .
$$

With $$x$$ constant over the step, substitute $$\tau = \Delta - s$$:

$$
\int_0^{\Delta} e^{A (\Delta - s)} \, ds = \int_0^{\Delta} e^{A \tau} \, d\tau = A^{-1} \big( e^{A \Delta} - I \big) .
$$

So the discrete model is

$$
h_k = \bar{A} \, h_{k-1} + \bar{B} \, x_k, \qquad \bar{A} = e^{\Delta A}, \qquad \bar{B} = (\Delta A)^{-1} \big( e^{\Delta A} - I \big) \, \Delta B ,
$$

with $$y_k = C h_k$$. (Implementations often simplify the input matrix to the first-order approximation $$\bar{B} \approx \Delta B$$, which is what the series $$e^{\Delta A} - I = \Delta A + \tfrac12 (\Delta A)^2 + \dots$$ gives to first order; see [[Taylor Series]].)

**Why not plain Euler?** The forward Euler step $$h_k = h_{k-1} + \Delta (A h_{k-1} + B x_k)$$ gives $$\bar{A} = I + \Delta A$$. For $$a = -1$$ and $$\Delta = 3$$ that is $$-2$$, and the recurrence explodes, although the ODE is perfectly stable. The zero-order hold gives $$e^{-3} \approx 0.05$$: whenever the eigenvalues of $$A$$ have negative real part, those of $$e^{\Delta A}$$ have modulus below 1 for *every* $$\Delta > 0$$. Stability is guaranteed by construction.

**$$\Delta$$ is a time scale.** With $$a = -1$$ and $$\Delta = 0.01$$, $$\bar{a} = e^{-0.01} = 0.990$$, so an input's influence halves every $$\ln 2 / 0.01 \approx 69$$ steps. With $$\Delta = 1$$, $$\bar{a} = 0.37$$ and the memory is gone in a few steps. The same continuous system read at a fine resolution remembers long; read coarsely, it forgets fast. Mamba will exploit exactly this knob.

## Two views of one model
### The recurrent view
For generation, run the recurrence: each new token costs one update of an $$N$$-dimensional state per channel, regardless of how long the sequence already is. This is the RNN's advantage, kept intact. The update takes $$O(N)$$ memory, and $$O(N)$$ work when $$\bar{A}$$ is diagonal, as in nearly all models used today (see S4 below); a full $$\bar{A}$$ would cost $$O(N^2)$$.

### The convolutional view
For training, unroll the recurrence from $$h_0 = 0$$:

$$
h_1 = \bar{B} x_1, \qquad h_2 = \bar{A} \bar{B} x_1 + \bar{B} x_2, \qquad \dots, \qquad h_k = \sum_{j=0}^{k-1} \bar{A}^{\,j} \bar{B} \, x_{k-j} .
$$

Multiplying by $$C$$,

$$
y_k = \sum_{j=0}^{k-1} K_j \, x_{k-j}, \qquad K = \big( C \bar{B},\ C \bar{A} \bar{B},\ C \bar{A}^2 \bar{B},\ \dots,\ C \bar{A}^{L-1} \bar{B} \big) .
$$

The output is a causal **convolution** of the input with a kernel $$K$$ as long as the sequence ([[Convolutional Neural Networks]] use short kernels; this one spans everything). Once $$K$$ is computed, the convolution for all positions costs $$O(L \log L)$$ with the FFT, fully parallel. This only works because $$\bar{A}$$, $$\bar{B}$$, $$C$$ are the same at every step: the model is **linear time-invariant** (LTI).

### Both views by hand
A scalar model with $$\bar{a} = 0.5$$, $$\bar{b} = 1$$, $$c = 1$$ and inputs $$x = (1, 0, 0, 2)$$.

- Recurrent: $$h_1 = 1$$, $$h_2 = 0.5$$, $$h_3 = 0.25$$, $$h_4 = 0.5 \cdot 0.25 + 2 = 2.125$$.
- Convolutional: kernel $$K = (1, 0.5, 0.25, 0.125)$$, so $$y_4 = K_0 x_4 + K_1 x_3 + K_2 x_2 + K_3 x_1 = 2 + 0 + 0 + 0.125 = 2.125$$.

Same numbers, computed one step at a time or all at once.

<figure class="nb-fig">
<svg viewBox="0 0 560 280" width="560" role="img" aria-label="Convolution kernel of a scalar state-space model, the weight of an input j steps back, for three step sizes delta: small delta remembers long, large delta forgets fast">
<line class="ax" x1="60" y1="230" x2="400" y2="230"/><line class="ax" x1="60" y1="30" x2="60" y2="230"/>
<line class="grid" x1="60" y1="230.0" x2="400" y2="230.0"/><text class="ts" x="54" y="234.0" text-anchor="end">0</text>
<line class="grid" x1="60" y1="130.0" x2="400" y2="130.0"/><text class="ts" x="54" y="134.0" text-anchor="end">0.5</text>
<line class="grid" x1="60" y1="30.0" x2="400" y2="30.0"/><text class="ts" x="54" y="34.0" text-anchor="end">1</text>
<text class="ts tc" x="60.0" y="246">0</text>
<text class="ts tc" x="145.0" y="246">10</text>
<text class="ts tc" x="230.0" y="246">20</text>
<text class="ts tc" x="315.0" y="246">30</text>
<text class="ts tc" x="400.0" y="246">40</text>
<text class="ts tc" x="230.0" y="264">steps back j</text>
<text class="ts" x="60" y="18">weight on x(k−j):  āʲ = exp(−Δ j)   (a = −1)</text>
<path class="c1 thick" d="M60.0,30.0 L64.2,34.9 L68.5,39.8 L72.8,44.5 L77.0,49.0 L81.2,53.5 L85.5,57.9 L89.8,62.1 L94.0,66.3 L98.2,70.3 L102.5,74.2 L106.8,78.1 L111.0,81.8 L115.2,85.5 L119.5,89.1 L123.8,92.5 L128.0,95.9 L132.2,99.2 L136.5,102.5 L140.8,105.6 L145.0,108.7 L149.2,111.7 L153.5,114.6 L157.8,117.5 L162.0,120.2 L166.2,122.9 L170.5,125.6 L174.8,128.2 L179.0,130.7 L183.2,133.1 L187.5,135.5 L191.8,137.9 L196.0,140.1 L200.2,142.4 L204.5,144.5 L208.8,146.6 L213.0,148.7 L217.2,150.7 L221.5,152.7 L225.8,154.6 L230.0,156.4 L234.2,158.2 L238.5,160.0 L242.8,161.7 L247.0,163.4 L251.2,165.1 L255.5,166.7 L259.8,168.2 L264.0,169.8 L268.2,171.2 L272.5,172.7 L276.8,174.1 L281.0,175.5 L285.2,176.8 L289.5,178.2 L293.8,179.4 L298.0,180.7 L302.2,181.9 L306.5,183.1 L310.8,184.2 L315.0,185.4 L319.2,186.5 L323.5,187.6 L327.8,188.6 L332.0,189.6 L336.2,190.6 L340.5,191.6 L344.8,192.5 L349.0,193.5 L353.2,194.4 L357.5,195.2 L361.8,196.1 L366.0,196.9 L370.2,197.8 L374.5,198.6 L378.8,199.3 L383.0,200.1 L387.2,200.8 L391.5,201.5 L395.8,202.2 L400.0,202.9"/>
<path class="c3 thick" d="M60.0,30.0 L64.2,49.0 L68.5,66.3 L72.8,81.8 L77.0,95.9 L81.2,108.7 L85.5,120.2 L89.8,130.7 L94.0,140.1 L98.2,148.7 L102.5,156.4 L106.8,163.4 L111.0,169.8 L115.2,175.5 L119.5,180.7 L123.8,185.4 L128.0,189.6 L132.2,193.5 L136.5,196.9 L140.8,200.1 L145.0,202.9 L149.2,205.5 L153.5,207.8 L157.8,209.9 L162.0,211.9 L166.2,213.6 L170.5,215.1 L174.8,216.6 L179.0,217.8 L183.2,219.0 L187.5,220.0 L191.8,221.0 L196.0,221.8 L200.2,222.6 L204.5,223.3 L208.8,224.0 L213.0,224.5 L217.2,225.1 L221.5,225.5 L225.8,226.0 L230.0,226.3 L234.2,226.7 L238.5,227.0 L242.8,227.3 L247.0,227.5 L251.2,227.8 L255.5,228.0 L259.8,228.2 L264.0,228.4 L268.2,228.5 L272.5,228.7 L276.8,228.8 L281.0,228.9 L285.2,229.0 L289.5,229.1 L293.8,229.2 L298.0,229.3 L302.2,229.3 L306.5,229.4 L310.8,229.5 L315.0,229.5 L319.2,229.6 L323.5,229.6 L327.8,229.6 L332.0,229.7 L336.2,229.7 L340.5,229.7 L344.8,229.8 L349.0,229.8 L353.2,229.8 L357.5,229.8 L361.8,229.8 L366.0,229.9 L370.2,229.9 L374.5,229.9 L378.8,229.9 L383.0,229.9 L387.2,229.9 L391.5,229.9 L395.8,229.9 L400.0,229.9"/>
<path class="c2 thick" d="M60.0,30.0 L64.2,108.7 L68.5,156.4 L72.8,185.4 L77.0,202.9 L81.2,213.6 L85.5,220.0 L89.8,224.0 L94.0,226.3 L98.2,227.8 L102.5,228.7 L106.8,229.2 L111.0,229.5 L115.2,229.7 L119.5,229.8 L123.8,229.9 L128.0,229.9 L132.2,230.0 L136.5,230.0 L140.8,230.0 L145.0,230.0 L149.2,230.0 L153.5,230.0 L157.8,230.0 L162.0,230.0 L166.2,230.0 L170.5,230.0 L174.8,230.0 L179.0,230.0 L183.2,230.0 L187.5,230.0 L191.8,230.0 L196.0,230.0 L200.2,230.0 L204.5,230.0 L208.8,230.0 L213.0,230.0 L217.2,230.0 L221.5,230.0 L225.8,230.0 L230.0,230.0 L234.2,230.0 L238.5,230.0 L242.8,230.0 L247.0,230.0 L251.2,230.0 L255.5,230.0 L259.8,230.0 L264.0,230.0 L268.2,230.0 L272.5,230.0 L276.8,230.0 L281.0,230.0 L285.2,230.0 L289.5,230.0 L293.8,230.0 L298.0,230.0 L302.2,230.0 L306.5,230.0 L310.8,230.0 L315.0,230.0 L319.2,230.0 L323.5,230.0 L327.8,230.0 L332.0,230.0 L336.2,230.0 L340.5,230.0 L344.8,230.0 L349.0,230.0 L353.2,230.0 L357.5,230.0 L361.8,230.0 L366.0,230.0 L370.2,230.0 L374.5,230.0 L378.8,230.0 L383.0,230.0 L387.2,230.0 L391.5,230.0 L395.8,230.0 L400.0,230.0"/>
<line class="c1 thick" x1="416" y1="70" x2="436" y2="70"/><text class="ts" x="442" y="74">Δ = 0.05</text><text class="ts" x="442" y="86">1/Δ = 20 steps</text>
<line class="c3 thick" x1="416" y1="110" x2="436" y2="110"/><text class="ts" x="442" y="114">Δ = 0.2</text><text class="ts" x="442" y="126">1/Δ = 5 steps</text>
<line class="c2 thick" x1="416" y1="150" x2="436" y2="150"/><text class="ts" x="442" y="154">Δ = 1</text><text class="ts" x="442" y="166">1/Δ = 1 step</text>
</svg>
<figcaption>Figure 1. The convolution kernel of a scalar SSM with a = −1 for three step sizes. The same continuous system forgets on a time scale of 1/Δ steps: a small Δ averages over a long window, a large Δ keeps almost only the newest input. Mamba makes Δ depend on the input, so the model chooses per token which of these regimes to be in.</figcaption>
</figure>
## S4 and long memory
A randomly initialized SSM is a poor long-range model: its kernel either decays within a few steps or, with eigenvalues near the unit circle, oscillates without structure. Computing $$K$$ naively also costs $$O(N^2 L)$$. The S4 model (Gu, Goel and Ré, 2021) solved both problems.

**A principled $$A$$.** The HiPPO theory asks: which $$A$$ makes the state $$h(t)$$ an optimal compressed summary of the whole input history? For one natural choice of measure, the answer is a specific matrix under which $$h(t)$$ holds the coefficients of the best approximation of the past input by Legendre polynomials. Initializing $$A$$ this way gives memory that degrades gracefully over very long ranges instead of falling off exponentially at one fixed rate.

**A structured $$A$$.** That matrix is not diagonal, but it can be written as a normal matrix plus a low-rank correction, which S4 exploits to compute the kernel quickly. Later work (S4D and related models) found that a **diagonal** $$A$$ with a similar spectrum works almost as well. With $$\bar{A} = \mathrm{diag}(\bar{a}_1, \dots, \bar{a}_N)$$, the kernel becomes a sum of geometric sequences,

$$
K_j = \sum_{n=1}^{N} c_n \, \bar{b}_n \, \bar{a}_n^{\,j},
$$

which costs $$O(N L)$$ to build. Nearly all later SSMs use diagonal state matrices.

S4 was the first model to do better than chance on Path-X, the hardest task of the Long Range Arena benchmark: classifying images of 16,384 pixels fed one pixel at a time, where Transformers of the time failed.

<figure class="nb-fig">
<img src="/assets/img/notebook/state-space-models-s4-overview.svg" alt="Three panels. Left, 'Continuous State Space': a block diagram from u through x with feedback A to y, a smooth curve, and the equations x-dot = Ax + Bu, y = Cx + Du. Middle, 'Long-Range Dependencies': a curve with a dashed arrow reaching far back, and a lower-triangular 3 by 3 matrix A. Right, 'Fast Discrete Representations': a chain of boxes and a sampled curve with the discrete recurrence, and shifted kernel curves with y = K-bar convolved with u." width="680" loading="lazy">
<figcaption>Figure 2. The three ingredients of S4, in the paper's notation (input u, state x, output y; this note writes h for the state). Left: a continuous-time state space. Middle: a structured state matrix A (HiPPO, sketched as a lower-triangular matrix) that lets the state retain information from far back. Right: after discretization the same model runs as a recurrence over samples or as one convolution with the kernel K̄.
<span class="nb-credit">Source: Gu, Goel and Ré (2021), <a href="https://arxiv.org/abs/2111.00396">Efficiently Modeling Long Sequences with Structured State Spaces</a>, Fig. 1.</span></figcaption>
</figure>

## Mamba and selectivity
LTI models have a blind spot. The kernel $$K$$ is fixed, so the model treats every input the same way regardless of its content. It cannot decide "this token is filler, skip it" or "a new document starts here, forget everything". Synthetic tasks make the gap clear: **selective copying** (copy the few marked tokens from a long noisy sequence) and **induction heads** (after seeing "A B ... A", predict "B") need content-dependent memory, which attention has by construction and LTI SSMs lack.

<figure class="nb-fig">
<img src="/assets/img/notebook/state-space-models-selective-copying.svg" alt="Three synthetic tasks drawn as rows of coloured squares. Copying: four coloured tokens at the start of the input, then blanks, then black marker tokens; the output repeats the four colours at the end, and a Solution row shows that fixed time delays suffice. Selective copying: the four coloured tokens are scattered at random positions among blanks. Induction heads: the black token occurs early, followed by blue; when black recurs at the end, the answer is blue." width="680" loading="lazy">
<figcaption>Figure 3. Copying versus selective copying. In plain copying (left) the tokens to remember always sit at the same positions, so a fixed (time-invariant) kernel solves it by delaying each input by a constant amount, without looking at the contents. In selective copying (top right) the positions vary, and in the induction-heads task (bottom right) the answer is whatever followed an earlier occurrence of the current token; both need a memory that decides from the content what to keep.
<span class="nb-credit">Source: Gu and Dao (2023), <a href="https://arxiv.org/abs/2312.00752">Mamba: Linear-Time Sequence Modeling with Selective State Spaces</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

**Mamba** (Gu and Dao, 2023) makes the SSM parameters functions of the current input. For token $$x_t \in \mathbb{R}^D$$:

$$
\Delta_t = \mathrm{softplus}\big( W_\Delta x_t + b_\Delta \big) \in \mathbb{R}^D, \qquad B_t = W_B \, x_t \in \mathbb{R}^N, \qquad C_t = W_C \, x_t \in \mathbb{R}^N,
$$

while $$A$$ (diagonal, learned, negative) stays input-independent. Each channel $$d$$ then runs

$$
h_t = e^{\Delta_{t,d} A} \, h_{t-1} + \Delta_{t,d} \, B_t \, x_{t,d}, \qquad y_{t,d} = C_t^\top h_t .
$$

### Selection is gating
Look at one scalar state with $$a = -1$$, $$b = 1$$ and the exact zero-order-hold input term, $$\bar{b} = (e^{-\Delta} - 1)/(-1) = 1 - e^{-\Delta}$$. Writing $$z_t = 1 - e^{-\Delta_t}$$,

$$
h_t = (1 - z_t) \, h_{t-1} + z_t \, x_t .
$$

The new state mixes the old state and the new input, and $$z_t \in (0, 1)$$ sets the proportions:

- A large $$\Delta_t$$ gives $$z_t \approx 1$$: reset the state and focus on the current token.
- A small $$\Delta_t$$ gives $$z_t \approx 0$$: ignore this token and keep the memory.

Since $$\Delta_t$$ is computed from the token, the model chooses between these token by token. Figure 1 shows the regimes of $$\Delta$$. The input-dependent $$B_t$$ and $$C_t$$ add content-based control of what is written and what is read, a little like keys and queries.

**The link to the GRU.** This is the form of a GRU's update gate ([[Recurrent Neural Networks]]). With $$\Delta_t = \mathrm{softplus}(u_t) = \ln(1 + e^{u_t})$$ it is even the same function:

$$
z_t = 1 - e^{-\Delta_t} = 1 - \frac{1}{1 + e^{u_t}} = \sigma(u_t) ,
$$

a sigmoid of a linear function of the token. The one difference is that a GRU's gate also reads $$h_{t-1}$$. Here it must not, because the recurrence would no longer be linear in the state and could not be trained in parallel.

The price: the kernel now changes at every step, so the convolutional view is gone. Training needs another way to evaluate the recurrence in parallel.

## The parallel scan
Take the earlier example, $$h_t = 0.5 \, h_{t-1} + x_t$$ with $$x = (1, 0, 0, 2)$$. It looks as if step 4 must wait for step 3. But two steps can be merged into one before any state is known:

- Steps 1 and 2 together: $$h_2 = 0.5 \, (0.5 \, h_0 + 1) + 0 = 0.25 \, h_0 + 0.5$$.
- Steps 3 and 4 together: $$h_4 = 0.5 \, (0.5 \, h_2 + 0) + 2 = 0.25 \, h_2 + 2$$.

Two processors can do these merges at the same time. Merging the two results gives $$h_4 = 0.25 \, (0.25 \, h_0 + 0.5) + 2 = 0.0625 \, h_0 + 2.125$$, and with $$h_0 = 0$$ this is the same 2.125 as before. Four steps took two rounds. With 1,024 steps, ten rounds are enough, because each round halves the number of pieces.

**In general.** With a diagonal $$\bar{A}$$ the recurrence splits into independent scalar recurrences of the form

$$
h_t = a_t \, h_{t-1} + b_t ,
$$

with $$a_t$$ and $$b_t$$ known for all $$t$$ in advance (they depend on the inputs, not on $$h$$). Represent step $$t$$ by the pair $$e_t = (a_t, b_t)$$, standing for the affine map $$h \mapsto a_t h + b_t$$. Applying $$e_1$$ and then $$e_2$$ gives

$$
h \mapsto a_2 (a_1 h + b_1) + b_2 = (a_1 a_2) \, h + (a_2 b_1 + b_2),
$$

so define the combination

$$
(a_1, b_1) \bullet (a_2, b_2) = (a_1 a_2,\ a_2 b_1 + b_2) .
$$

Composition of functions is associative, so $$\bullet$$ is associative, and $$h_t$$ is the second component of $$e_1 \bullet e_2 \bullet \dots \bullet e_t$$ (starting from $$h_0 = 0$$). Associativity means the products can be grouped in a tree: combine neighbours in pairs, then pairs of pairs, and so on. A **parallel prefix scan** (Blelloch's algorithm) computes all $$L$$ prefixes with $$O(L)$$ total work in $$O(\log L)$$ parallel steps; it is one of the basic primitives of parallel programming.

**The example in this notation.** With $$e_t = (0.5, x_t)$$, the first level gives $$e_1 \bullet e_2 = (0.25,\ 0.5 \cdot 1 + 0) = (0.25, 0.5)$$ and $$e_3 \bullet e_4 = (0.25,\ 0.5 \cdot 0 + 2) = (0.25, 2)$$. The second level gives $$(0.25, 0.5) \bullet (0.25, 2) = (0.0625,\ 0.25 \cdot 0.5 + 2) = (0.0625, 2.125)$$, and its second component is $$h_4$$.

### Keeping the state in SRAM
The expanded state is large. With $$L = 2048$$ tokens, $$D = 4096$$ channels and $$N = 16$$ state dimensions per channel, the states $$h_t$$ for all positions hold $$2048 \cdot 4096 \cdot 16 \approx 1.3 \times 10^8$$ numbers, about 537 MB in fp32, per layer and per sequence. Writing them to HBM and reading them back would make the layer memory-bound ([[Memory Hierarchy and Bandwidth]]). Mamba's kernel loads $$\Delta$$, $$A$$, $$B$$, $$C$$ and $$x$$ into on-chip SRAM, discretizes and scans there, and writes only the outputs $$y$$ (size $$L \times D$$); the backward pass recomputes the states instead of storing them. It is the same idea as [[FlashAttention]]: the large intermediate never touches main memory ([[Kernels and Compilers]]).

## The Mamba block
A Mamba layer replaces both the attention and the MLP of a Transformer block, and the network is a homogeneous stack of such layers with normalization and [[Residual Connections]]. For a model width $$d$$ and expansion factor $$E = 2$$:

1. a linear projection from $$d$$ to two branches of width $$E d$$;
2. on the main branch, a short causal convolution (width 4) along the sequence, a SiLU, then the selective SSM;
3. the other branch, through a SiLU, multiplies the SSM output elementwise (a gate, as in SwiGLU, see [[Transformer]]);
4. a linear projection back from $$E d$$ to $$d$$.

The two projections hold $$2 E d^2 + E d^2 = 6 d^2$$ parameters for $$E = 2$$, so two Mamba layers match the $$12 d^2$$ of one Transformer block. The SSM's own parameters ($$A$$, $$W_\Delta$$, $$W_B$$, $$W_C$$) are comparatively few because $$N$$ is small (16 in the original model).

<figure class="nb-fig">
<img src="/assets/img/notebook/state-space-models-mamba-block.svg" alt="Three block diagrams with a legend. H3: three linear projections, a convolution, a multiplication, an SSM, another multiplication and an output projection. Gated MLP: two expanding projections, one through a sigma nonlinearity, multiplied together, then a contracting projection. Mamba: two expanding projections; the main branch goes through a convolution, a sigma nonlinearity and an SSM, is multiplied by the other branch after its own sigma, and is projected back." width="680" loading="lazy">
<figcaption>Figure 4. The Mamba block (right) as a merge of the H3 block (left), which puts an SSM between a convolution and multiplicative gates, and the gated MLP of Transformers (middle). Mamba keeps the gated MLP's two expanding projections, puts the convolution, a SiLU (σ) and the selective SSM on the main branch, and gates it with the second branch before projecting back: steps 1 to 4 above.
<span class="nb-credit">Source: Gu and Dao (2023), <a href="https://arxiv.org/abs/2312.00752">Mamba: Linear-Time Sequence Modeling with Selective State Spaces</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

## Cost compared with attention
Per layer, with sequence length $$L$$, width $$D$$ and state size $$N$$ per channel, the costs compare as follows.

| | attention | selective SSM |
|---|---|---|
| training compute | $$O(L^2 D)$$ | $$O(L D N)$$ |
| generation, per token | $$O(L D)$$ (read the cache) | $$O(D N)$$ |
| memory carried between tokens | KV cache, $$2 L D$$ values | state, $$D N$$ values |

At a 32K-token context with $$D = 4096$$ in bf16, one attention layer's cache (without grouped-query sharing) takes $$2 \cdot 32{,}768 \cdot 4096 \cdot 2$$ bytes = 512 MiB per sequence; a Mamba layer with $$D = 8192$$ inner channels and $$N = 16$$ carries $$8192 \cdot 16 \cdot 4$$ bytes = 512 KiB in fp32, a thousand times less, and it does not grow with context. That is the appeal for [[Long Context]] and for high-throughput serving ([[Inference Serving]]).

### What a fixed state cannot do
The same fact is the weakness. Everything the model knows about the past must fit into $$D N$$ numbers. Attention can retrieve any earlier token exactly from its cache; an SSM must have decided, when the token went by, what to keep. Tasks that need precise recall of arbitrary earlier content (look up one phone number from a long list given in context, copy a long passage, answer a question about a detail of a long document) favour attention, and pure SSM language models trail Transformers of similar size on such recall-heavy evaluations even when their perplexity matches. This is a limit in principle, not only in practice. A state of $$M$$ bits takes at most $$2^M$$ values, so it cannot tell apart, let alone copy, more than $$2^M$$ different passages, while a small two-layer Transformer can copy strings whose length is exponential in its size (Jelassi et al., 2024).

## Mamba-2 and the link to attention
Restrict the state matrix to a scalar times the identity, $$\bar{A}_t = a_t I$$, as Mamba-2 (Dao and Gu, 2024) does. Unrolling $$h_t = a_t h_{t-1} + B_t x_t$$ from $$h_0 = 0$$ gives

$$
h_t = \sum_{j \le t} \Big( \prod_{k = j+1}^{t} a_k \Big) B_j \, x_j ,
$$

and reading out with $$C_t$$,

$$
y_t = \sum_{j \le t} \underbrace{\Big( \prod_{k = j+1}^{t} a_k \Big)}_{\text{decay } L_{tj}} \, \big( C_t^\top B_j \big) \, x_j .
$$

Compare with causal [[Attention]], $$y_t = \sum_{j \le t} \alpha_{tj} v_j$$. Here $$C_t$$ plays the query, $$B_j$$ the key, $$x_j$$ the value, and the weight is the plain dot product $$C_t^\top B_j$$ times a decay factor $$L_{tj} \in (0, 1]$$ that shrinks the further back $$j$$ lies, with no softmax. In matrix form $$y = (L \circ C B^\top) \, x$$, where $$L$$ is a lower-triangular mask of decays: a selective SSM is a form of **linear attention** with a learned, input-dependent causal decay. With all $$a_t = 1$$ it is exactly causal linear attention.

This "duality" has two uses. Conceptually, it shows SSMs and attention as two ways to compute with the same kind of matrix: attention materializes the $$L \times L$$ matrix (quadratic, exact recall), the SSM keeps a running state (linear, compressed). Practically, Mamba-2 computes the layer in chunks: within a chunk of, say, 64 tokens it uses the quadratic matrix form, which runs on tensor cores as matrix multiplications, and between chunks it passes the state recurrently. This is several times faster than Mamba's scan and allows a much larger state $$N$$.

**Overwriting instead of adding.** The attention view also shows a weakness of this update. Suppose the state holds the value 5 under the key $$k = (1, 0)$$, and the model now writes the value 2 under the same key. The update above only adds, so about 7 is stored there, which is neither the old value nor the new one. The only way to forget the 5 is to let everything in the state decay at once.

To write this down, stack the states of all channels into one matrix. The layer computes $$S_t = a_t \, S_{t-1} + v_t k_t^\top$$ and reads $$S_t q_t$$, with key $$k_t$$, value $$v_t$$ and query $$q_t$$ in the roles of $$B_t$$, $$x_t$$ and $$C_t$$. The **delta rule** first removes what is stored under the key, and then writes:

$$
S_t = a_t \, S_{t-1} \big( I - \beta_t \, k_t k_t^\top \big) + \beta_t \, v_t k_t^\top , \qquad \beta_t \in (0, 1) .
$$

With a unit-length key and $$a_t$$, $$\beta_t$$ close to 1, reading with the same key returns the new value, $$S_t k_t \approx v_t$$: about 2 in the example. Whatever is stored under orthogonal keys is left alone. The update is still linear in $$S$$, so it can be trained in parallel, in chunks. This layer is **Gated DeltaNet** (Yang, Kautz and Hatamizadeh, 2024).

## Hybrids
Since attention is good at exact recall and SSM layers are cheap, many recent models mix them: mostly SSM (or other linear-recurrent) layers, with a few attention layers that provide precise lookup. Jamba (AI21, 2024), for example, uses one attention layer for every seven Mamba layers, together with [[Mixture of Experts|MoE]] MLPs. The few attention layers still keep a KV cache, but a cache for one layer in eight is eight times smaller than a full Transformer's. Other hybrids pair linear-recurrent layers with sliding-window attention, which caps the cache at a fixed window. In later models there are three to nine recurrent layers per attention layer, the recurrent ones being Mamba-2 or of the delta-rule kind. The consistent finding is that a small fraction of attention recovers most of the recall that pure SSMs lose. In one controlled comparison, language-modelling quality hardly depended on the ratio, while recall improved with more attention; with a recurrent layer that can gate or overwrite its state, it reached Transformer level at three to six recurrent layers per attention layer (Wang et al., 2025). Whether hybrids will replace Transformers is still open: other large models of the same years keep attention in every layer and make it sparse instead ([[Long Context]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A scalar SSM has $$\bar a = 0.5$$, $$\bar b = 1$$, $$c = 1$$ and $$h_0 = 0$$. For inputs $$x = (2, 0, 1)$$, compute $$y_3$$ once with the recurrence and once with the convolution kernel.</summary>

Recurrence: $$h_1 = 2$$, $$h_2 = 1$$, $$h_3 = 0.5 + 1 = 1.5$$. Kernel: $$K = (1, 0.5, 0.25)$$, so $$y_3 = 1 \cdot 1 + 0.5 \cdot 0 + 0.25 \cdot 2 = 1.5$$. Same number either way.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">S4 trains with one long FFT convolution. Why can Mamba not do the same?</summary>

The convolution needs one fixed kernel, which exists only when $$\bar A$$, $$\bar B$$ and $$C$$ are the same at every step. Mamba makes $$\Delta_t$$, $$B_t$$ and $$C_t$$ depend on the token, so the kernel changes at every step. It evaluates the recurrence in parallel with an associative scan instead.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the scalar selective case, $$h_t = (1 - z_t)\, h_{t-1} + z_t \, x_t$$ with $$z_t = 1 - e^{-\Delta_t}$$. What does the layer do with a token for which $$\Delta_t = 0.01$$, and with one for which $$\Delta_t = 5$$?</summary>

$$\Delta_t = 0.01$$ gives $$z_t \approx 0.01$$: the token is nearly ignored and the memory is kept. $$\Delta_t = 5$$ gives $$z_t = 1 - e^{-5} \approx 0.993$$: the state is reset and holds almost only the current token. Selection is gating, as in a GRU.

</details>

## Learn more
- Gu, Goel and Ré, [Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396) (S4): HiPPO initialization, the convolutional view and the structured kernel computation.
- Gu and Dao, [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752): selectivity, the hardware-aware scan and the Mamba block.
- Dao and Gu, [Transformers are SSMs](https://arxiv.org/abs/2405.21060) (2024, the Mamba-2 paper): the duality with linear attention and the chunked algorithm.
- Yang, Kautz and Hatamizadeh, [Gated Delta Networks](https://arxiv.org/abs/2412.06464): the delta rule combined with a decay gate, and how to train it in parallel.
- Jelassi et al., [Repeat After Me](https://arxiv.org/abs/2402.01032): why a fixed-size state cannot copy long strings, in theory and in experiments.
- Wang et al., [A Systematic Analysis of Hybrid Linear Attention](https://arxiv.org/abs/2507.06457): 72 models that vary the recurrent layer and the share of attention layers.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): data-parallel primitives, including the parallel prefix scan; Blelloch's "Prefix Sums and Their Applications" is the classic reference.
