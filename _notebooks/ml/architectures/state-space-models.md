---
title: State-Space Models
updated: 2027-01-02
order: 8
tags: [architectures, sequences]
aliases: [SSM, Mamba, Linear Recurrence]
---
> **Why it matters.** A [[Transformer]] can process all positions of a text at once during training. But for a text twice as long, attention needs four times the calculations, and when the model writes, its [[KV Cache]] (the stored keys and values of all earlier tokens) grows with every token. An [[RNN]] carries a state of fixed size instead, but it has to be trained one step after the other. A state-space model (SSM) is a recurrent network in which the new state is a *linear* function of the old one. This is enough to train it in parallel, and when it writes it still needs only a state of fixed size. Mamba let the current token decide how much of the state is kept ("selective"), which made these models about as good as attention on language. Many recent models for long texts combine SSM layers with attention layers.

**Builds on:** [[Recurrent Neural Networks]] · [[Convolutional Neural Networks]] · [[Attention]] · [[Eigenvalues and Eigenvectors]] · [[Taylor Series]]<br>**Leads to:** [[Long Context]] · [[KV Cache]] · [[Language Models]] · [[Kernels and Compilers]]
{: .nb-path}

## A recurrence that trains in parallel
The [[Recurrent Neural Networks]] note ended with a trade. An RNN computes its state $$h_t$$ from the previous state and the current input $$x_t$$, $$h_t = \tanh(W h_{t-1} + U x_t)$$, with learned matrices $$W$$ and $$U$$. Generation is cheap (a fixed-size state, constant work per token), but training on a sequence of length $$L$$ takes $$L$$ sequential steps, because the tanh forbids computing $$h_t$$ before $$h_{t-1}$$. Attention is the opposite: all positions train at once, but each generated token reads a cache of all previous ones.

Now drop the nonlinearity from the recurrence. Take one number as the state and two fixed numbers $$a$$ and $$b$$ as weights, $$h_t = a \, h_{t-1} + b \, x_t$$ with $$h_0 = 0$$, and write out three steps:

$$
h_1 = b x_1 , \qquad h_2 = a b x_1 + b x_2 , \qquad h_3 = a^2 b x_1 + a b x_2 + b x_3 .
$$

Each state is a weighted sum of the inputs so far, and the weights $$b, ab, a^2 b, \dots$$ are known in advance. So $$h_3$$ can be computed directly from the inputs, without waiting for $$h_2$$. With $$a = 0.5$$ and $$b = 1$$, for example, $$h_3 = 0.25 \, x_1 + 0.5 \, x_2 + x_3$$. With a tanh around each step, $$h_3$$ would contain a tanh of a tanh of $$x_1$$, which cannot be split into such a sum.

With a vector state the numbers become matrices. The linear recurrence $$h_t = \bar{A} h_{t-1} + \bar{B} x_t$$ unrolls into $$h_t = \sum_{j} \bar{A}^{\,j} \bar{B} x_{t-j}$$. Here $$j$$ counts how many steps back an input lies, and the bars only distinguish these matrices from $$A$$ and $$B$$ in the next section. The weight $$\bar{A}^{\,j} \bar{B}$$ depends on the distance $$j$$ but not on the position $$t$$. Such a sum is a convolution, and it can be computed for all $$t$$ at once.

The model still needs nonlinear functions somewhere, because a stack of linear layers is only one linear layer. They are placed in the layers between the recurrences, and, in Mamba, in the way $$\bar{A}$$ and $$\bar{B}$$ are computed for each token. Models built around such linear recurrences are called state-space models (SSMs). The name comes from control theory and signal processing, where the same equations have long been used.

## Continuous-time state spaces
In their original form these models do not go step by step. The time $$t$$ is any real number, as in physics, and the input $$x(t)$$ and the state $$h(t)$$ change continuously. Start with a state that is a single number:

$$
h'(t) = a \, h(t) + b \, x(t) .
$$

Here $$h'(t)$$, the derivative, is how fast the state is changing. The number $$a$$ is negative, and $$b$$ says how strongly the input acts. Think of a leaky tank: the input $$x$$ fills it, and the term $$a h$$ drains it, faster when it is fuller. (The technical name is a *leaky integrator*.) Without input the state decays as $$e^{a t}$$. With $$a = -0.5$$, for example, $$e^{-1} \approx 37\%$$ of it is left after 2 units of time. In general, after a time of $$1 / \lvert a \rvert$$ the factor is $$e^{-1}$$. So $$1 / \lvert a \rvert$$, here 2, measures how long the state remembers an input.

One number holds only one fading memory. A **linear state-space model** keeps $$N$$ numbers, $$h(t) \in \mathbb{R}^N$$, and maps an input signal $$x(t)$$ to an output signal $$y(t)$$:

$$
h'(t) = A \, h(t) + B \, x(t), \qquad y(t) = C \, h(t),
$$

with $$A \in \mathbb{R}^{N \times N}$$, $$B \in \mathbb{R}^{N \times 1}$$, $$C \in \mathbb{R}^{1 \times N}$$. Each matrix has one job:

- $$A$$ says how the memory evolves on its own.
- $$B$$ says how the input writes into it.
- $$C$$ says how the output reads it.

(Models usually also add a multiple of the input $$x(t)$$ directly to the output. This term is left out here.)

The [[Eigenvalues and Eigenvectors|eigenvalues]] of $$A$$ play the role of $$a$$. Each one belongs to one direction of the state, and the part of the state in that direction fades at its own speed. So the model has several memories at once, some short and some long. An eigenvalue may also be a complex number $$\alpha + i\omega$$. Its real part $$\alpha$$ sets how fast the memory fades, and $$\omega$$ makes it oscillate on the way. The real parts must be negative, as $$a$$ was. Otherwise the state would grow without limit instead of fading.

So far input and output are one number at a time. In a network each token is a vector with $$D$$ entries, called channels. The model is applied to each channel separately, and every channel has its own state of $$N$$ numbers. Ordinary linear layers in between combine the channels. Depthwise-separable convolutions divide the work in the same way ([[Convolutional Neural Networks]]).

## Discretization
Tokens come one after the other, not continuously. So the differential equation above (ODE, ordinary differential equation) must be turned into a recurrence, a rule that gives the state one step later. Choose a **step size** $$\Delta > 0$$, the time that passes between two tokens, and start again with a single number, with $$a = -1$$, $$b = 1$$ and $$\Delta = 0.5$$.

1. **The old state fades.** Over one step it is multiplied by $$e^{a \Delta} = e^{-0.5} \approx 0.61$$.
2. **The new input is added.** Assume the input is constant over the step (the **zero-order hold**). Input that enters early in the step has already faded a little by the end, and input that enters late has not. Adding up the contributions of all moments of the step is an integral, and gives the factor $$b \int_0^{\Delta} e^{a\tau} \, d\tau = \frac{e^{a\Delta} - 1}{a} \, b = 1 - e^{-0.5} \approx 0.39$$.

The recurrence is $$h_k = 0.61 \, h_{k-1} + 0.39 \, x_k$$, where $$k$$ numbers the steps.

**The general case** follows the same two steps, with the matrix exponential $$e^{A \Delta}$$ instead of a number. It is the series $$e^x = 1 + x + \tfrac12 x^2 + \dots$$ with a matrix in place of $$x$$ and the identity $$I$$ in place of 1. The ODE has the exact solution

$$
h(t + \Delta) = e^{A \Delta} h(t) + \int_0^{\Delta} e^{A (\Delta - s)} B \, x(t + s) \, ds .
$$

The first term is the faded old state. In the second, the input that enters at time $$s$$ of the step still has $$\Delta - s$$ left to fade. With $$x$$ constant over the step, $$B x$$ can be taken out of the integral. For the rest, substitute $$\tau = \Delta - s$$:

$$
\int_0^{\Delta} e^{A (\Delta - s)} \, ds = \int_0^{\Delta} e^{A \tau} \, d\tau = A^{-1} \big( e^{A \Delta} - I \big) .
$$

So the discrete model is

$$
h_k = \bar{A} \, h_{k-1} + \bar{B} \, x_k, \qquad \bar{A} = e^{\Delta A}, \qquad \bar{B} = (\Delta A)^{-1} \big( e^{\Delta A} - I \big) \, \Delta B ,
$$

with $$y_k = C h_k$$. (Implementations often simplify the input matrix to the first-order approximation $$\bar{B} \approx \Delta B$$, which keeps only the first term of the series $$e^{\Delta A} - I = \Delta A + \tfrac12 (\Delta A)^2 + \dots$$ and is accurate when $$\Delta A$$ is small; see [[Taylor Series]].)

**Why not plain Euler?** A simpler method, the forward Euler step, takes the rate of change at the start of the step and keeps it for the whole step: $$h_k = h_{k-1} + \Delta (A h_{k-1} + B x_k)$$. This gives $$\bar{A} = I + \Delta A$$. For $$a = -1$$ and $$\Delta = 3$$ that is $$1 - 3 = -2$$. Without input the state then goes 1, −2, 4, −8 and so on, although the solution of the ODE fades to 0. The zero-order hold gives $$e^{-3} \approx 0.05$$, which fades as it should. This holds in general: if the eigenvalues of $$A$$ have negative real parts, those of $$e^{\Delta A}$$ have absolute value below 1 for *every* $$\Delta > 0$$, so the state cannot grow without limit.

**$$\Delta$$ is a time scale.** With $$a = -1$$ and $$\Delta = 0.01$$, $$\bar{a} = e^{-0.01} = 0.990$$, so after $$n$$ steps the factor $$e^{-0.01 n}$$ is left of an input. It is one half at $$n = \ln 2 / 0.01 \approx 69$$ steps. With $$\Delta = 1$$, $$\bar{a} = e^{-1} = 0.37$$, and after only 3 steps $$e^{-3} \approx 5\%$$ is left. So the same $$a$$ gives a long memory, counted in tokens, when $$\Delta$$ is small, and a short one when $$\Delta$$ is large. Mamba will choose $$\Delta$$ anew for every token.

## Two views of one model
### The recurrent view
For generation, run the recurrence: each new token costs one update of an $$N$$-dimensional state per channel, regardless of how long the sequence already is. This is the RNN's advantage, kept intact. The state takes memory for $$N$$ numbers. If $$\bar{A}$$ is a diagonal matrix, as in nearly all models used today (see S4 below), each of these numbers is only multiplied by its own factor, which is $$O(N)$$ work, a multiple of $$N$$. A full $$\bar{A}$$ has $$N^2$$ entries and would cost $$O(N^2)$$.

### The convolutional view
For training, unroll the recurrence from $$h_0 = 0$$:

$$
h_1 = \bar{B} x_1, \qquad h_2 = \bar{A} \bar{B} x_1 + \bar{B} x_2, \qquad \dots, \qquad h_k = \sum_{j=0}^{k-1} \bar{A}^{\,j} \bar{B} \, x_{k-j} .
$$

Multiplying by $$C$$,

$$
y_k = \sum_{j=0}^{k-1} K_j \, x_{k-j}, \qquad K = \big( C \bar{B},\ C \bar{A} \bar{B},\ C \bar{A}^2 \bar{B},\ \dots,\ C \bar{A}^{L-1} \bar{B} \big) .
$$

The output is a **convolution** of the input with a kernel $$K$$ of $$L$$ weights, as long as the sequence. ([[Convolutional Neural Networks]] use kernels of a few weights.) It is causal: $$y_k$$ uses only inputs up to step $$k$$. Once $$K$$ is known, the fast Fourier transform (FFT), a standard algorithm for long convolutions, computes all positions in parallel with about $$L \log_2 L$$ steps of work instead of $$L^2$$. For $$L = 16{,}384$$ that is about 229,000 instead of 268 million. This only works because $$\bar{A}$$, $$\bar{B}$$, $$C$$ are the same at every step: the model is **linear time-invariant** (LTI).

### Both views by hand
A scalar model with $$\bar{a} = 0.5$$, $$\bar{b} = 1$$, $$c = 1$$ and inputs $$x = (1, 0, 0, 2)$$.

- Recurrent: $$h_1 = 1$$, $$h_2 = 0.5 \cdot 1 + 0 = 0.5$$, $$h_3 = 0.5 \cdot 0.5 + 0 = 0.25$$, $$h_4 = 0.5 \cdot 0.25 + 2 = 2.125$$. Since $$c = 1$$, $$y_4 = h_4$$.
- Convolutional: the kernel entries are $$K_j = c \, \bar{a}^{\,j} \, \bar{b} = 0.5^j$$, so $$K = (1, 0.5, 0.25, 0.125)$$ and $$y_4 = K_0 x_4 + K_1 x_3 + K_2 x_2 + K_3 x_1 = 2 + 0 + 0 + 0.125 = 2.125$$.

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
<figcaption>Figure 1. The kernel of an SSM whose state is one number, with a = −1, for three step sizes. The height of a curve at j is the weight of the input j steps back. After 1/Δ steps the weight has fallen to 37%. With Δ = 0.05 this takes 20 steps, so many earlier inputs count; with Δ = 1 it takes one step, so almost only the newest inputs count. Mamba computes Δ from the token, so the model can choose between such curves for every token.</figcaption>
</figure>
## S4 and long memory
An SSM that starts training from a random $$A$$ has trouble using inputs from far back. Its kernel either falls to almost 0 within a few steps, or, when eigenvalues of $$\bar{A}$$ have absolute values near 1, it oscillates irregularly. Computing $$K$$ is also slow: each of its $$L$$ entries needs one more multiplication by the $$N \times N$$ matrix $$\bar{A}$$, which is $$O(N^2 L)$$ in total. The S4 model (Gu, Goel and Ré, 2021) solved both problems.

**A principled $$A$$.** Earlier work by Gu and colleagues, called HiPPO, asks which $$A$$ lets the $$N$$ numbers of the state summarize the whole past input as well as possible. Think of the past input as a curve. It can be approximated by a weighted sum of $$N$$ fixed curves, the Legendre polynomials, which are a standard set of polynomials of degree 0, 1, 2 and so on. If all parts of the past count equally, there is one specific matrix $$A$$ for which the state always holds the best weights of this sum. Starting the training from this $$A$$ gives a memory that loses detail slowly over very long ranges, instead of fading at one fixed rate.

**A structured $$A$$.** That matrix is not diagonal. But it is the sum of a matrix that can be diagonalized with perpendicular eigenvectors (a normal matrix) and a matrix of low rank ([[Span, Basis and Rank]]), and S4 uses this to compute the kernel quickly. Later work (S4D and related models) found that a **diagonal** $$A$$ with similar eigenvalues works almost as well. With $$\bar{A} = \mathrm{diag}(\bar{a}_1, \dots, \bar{a}_N)$$, each of the $$N$$ state numbers fades with its own factor $$\bar{a}_n$$, is written with its own $$\bar{b}_n$$ and read with its own $$c_n$$. The kernel is then a sum of $$N$$ simple terms,

$$
K_j = \sum_{n=1}^{N} c_n \, \bar{b}_n \, \bar{a}_n^{\,j},
$$

with $$N$$ terms for each of the $$L$$ entries, so it costs $$O(N L)$$ to compute. Nearly all later SSMs use diagonal state matrices.

The Long Range Arena is a set of test tasks with long inputs. In its hardest task, Path-X, the model receives an image of 128 × 128 = 16,384 pixels one pixel after the other and has to say whether two marked points are joined by a path. S4 was the first model to do better than guessing. The Transformers of the time did not.

<figure class="nb-fig">
<img src="/assets/img/notebook/state-space-models-s4-overview.svg" alt="Three panels. Left, 'Continuous State Space': a block diagram from u through x with feedback A to y, a smooth curve, and the equations x-dot = Ax + Bu, y = Cx + Du. Middle, 'Long-Range Dependencies': a curve with a dashed arrow reaching far back, and a lower-triangular 3 by 3 matrix A. Right, 'Fast Discrete Representations': a chain of boxes and a sampled curve with the discrete recurrence, and shifted kernel curves with y = K-bar convolved with u." width="680" loading="lazy">
<figcaption>Figure 2. The three ingredients of S4, in the paper's notation (input u, state x, output y; this note writes h for the state). Left: a continuous-time state space. Middle: a structured state matrix A (HiPPO, sketched as a lower-triangular matrix) that lets the state retain information from far back. Right: after discretization the same model runs as a recurrence over samples or as one convolution with the kernel K̄.
<span class="nb-credit">Source: Gu, Goel and Ré (2021), <a href="https://arxiv.org/abs/2111.00396">Efficiently Modeling Long Sequences with Structured State Spaces</a>, Fig. 1.</span></figcaption>
</figure>

## Mamba and selectivity
In the linear time-invariant (LTI) models so far, the kernel $$K$$ is the same for every text. The weight of an input depends only on how far back it lies, not on what it says. The model cannot decide "this token is filler, skip it" or "a new document starts here, forget everything". Two small artificial tasks show the problem. In **selective copying**, a few coloured tokens stand at random places among many blanks, and the model has to repeat the coloured ones. In the **induction heads** task, the model has seen "A B" earlier, sees "A" again and has to answer "B". In both, what to keep depends on the content of the tokens. Attention can do this, because its weights are computed from the tokens. An LTI model cannot.

<figure class="nb-fig">
<img src="/assets/img/notebook/state-space-models-selective-copying.svg" alt="Three synthetic tasks drawn as rows of coloured squares. Copying: four coloured tokens at the start of the input, then blanks, then black marker tokens; the output repeats the four colours at the end, and a Solution row shows that fixed time delays suffice. Selective copying: the four coloured tokens are scattered at random positions among blanks. Induction heads: the black token occurs early, followed by blue; when black recurs at the end, the answer is blue." width="680" loading="lazy">
<figcaption>Figure 3. Copying versus selective copying. In plain copying (left) the tokens to remember always sit at the same positions, so a fixed (time-invariant) kernel solves it by delaying each input by a constant amount, without looking at the contents. In selective copying (top right) the positions vary, and in the induction-heads task (bottom right) the answer is whatever followed an earlier occurrence of the current token; both need a memory that decides from the content what to keep.
<span class="nb-credit">Source: Gu and Dao (2023), <a href="https://arxiv.org/abs/2312.00752">Mamba: Linear-Time Sequence Modeling with Selective State Spaces</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

**Mamba** (Gu and Dao, 2023) computes $$\Delta$$, $$B$$ and $$C$$ anew from every token. For the token vector $$x_t$$ with $$D$$ channels:

$$
\Delta_t = \mathrm{softplus}\big( W_\Delta x_t + b_\Delta \big) \in \mathbb{R}^D, \qquad B_t = W_B \, x_t \in \mathbb{R}^N, \qquad C_t = W_C \, x_t \in \mathbb{R}^N .
$$

Here $$W_\Delta$$, $$W_B$$, $$W_C$$ and $$b_\Delta$$ are learned. The function $$\mathrm{softplus}(u) = \ln(1 + e^u)$$ makes every number positive, as a step size must be. There is one step size per channel, while $$B_t$$ and $$C_t$$ are shared by all channels. The matrix $$A$$ is also learned, diagonal with negative entries, but it is the same for every token. Each channel $$d$$ then runs

$$
h_t = e^{\Delta_{t,d} A} \, h_{t-1} + \Delta_{t,d} \, B_t \, x_{t,d}, \qquad y_{t,d} = C_t^\top h_t .
$$

This is the recurrence from before, with the exact $$\bar{A} = e^{\Delta A}$$ and the approximation $$\bar{B} \approx \Delta B$$.

### Selection is gating
Look at one scalar state with $$a = -1$$, $$b = 1$$ and the exact zero-order-hold input term, $$\bar{b} = (e^{-\Delta} - 1)/(-1) = 1 - e^{-\Delta}$$. The old state is multiplied by $$e^{-\Delta_t}$$ and the input by $$1 - e^{-\Delta_t}$$. Writing $$z_t = 1 - e^{-\Delta_t}$$,

$$
h_t = (1 - z_t) \, h_{t-1} + z_t \, x_t .
$$

The new state mixes the old state and the new input, and $$z_t \in (0, 1)$$ sets the proportions:

- A large $$\Delta_t$$ gives $$z_t \approx 1$$: reset the state and focus on the current token.
- A small $$\Delta_t$$ gives $$z_t \approx 0$$: ignore this token and keep the memory.

Since $$\Delta_t$$ is computed from the token, the model chooses between these token by token. In the same way, $$B_t$$ decides from the token what is written into the state, and $$C_t$$ what is read from it. They play roles similar to the key and the query in attention, as the section on Mamba-2 shows.

**The link to the GRU.** A GRU also mixes its old state with new content in the proportions $$1 - z_t$$ and $$z_t$$, where $$z_t$$ is its update gate ([[Recurrent Neural Networks]]). Even the formula for the gate is the same. Write $$u_t$$ for the number inside the softplus, so that $$\Delta_t = \ln(1 + e^{u_t})$$ and $$e^{-\Delta_t} = 1/(1 + e^{u_t})$$. Then

$$
z_t = 1 - e^{-\Delta_t} = 1 - \frac{1}{1 + e^{u_t}} = \sigma(u_t) ,
$$

a [[Sigmoid]] of a linear function of the token, as in the GRU. The difference in the gate is that a GRU's gate also reads $$h_{t-1}$$. Here it must not, because the recurrence would no longer be linear in the state and could not be trained in parallel.

This has a cost. The weights $$\bar{A}$$ and $$\bar{B}$$ now change at every step, so there is no longer one kernel $$K$$ for all positions, and the convolution cannot be used. Training needs another way to compute the recurrence in parallel.

## The parallel scan
Take the earlier example, $$h_t = 0.5 \, h_{t-1} + x_t$$ with $$x = (1, 0, 0, 2)$$. It looks as if step 4 must wait for step 3. But two steps can be merged into one before any state is known:

- Steps 1 and 2 together: $$h_2 = 0.5 \, (0.5 \, h_0 + 1) + 0 = 0.25 \, h_0 + 0.5$$.
- Steps 3 and 4 together: $$h_4 = 0.5 \, (0.5 \, h_2 + 0) + 2 = 0.25 \, h_2 + 2$$.

Two processors can do these merges at the same time. Merging the two results gives $$h_4 = 0.25 \, (0.25 \, h_0 + 0.5) + 2 = 0.0625 \, h_0 + 2.125$$, and with $$h_0 = 0$$ this is the same 2.125 as before. Four steps took two rounds. With 1,024 steps, ten rounds are enough, because each round halves the number of pieces, and $$2^{10} = 1024$$.

**In general.** With a diagonal $$\bar{A}$$ the recurrence splits into independent scalar recurrences of the form

$$
h_t = a_t \, h_{t-1} + b_t ,
$$

with $$a_t$$ and $$b_t$$ known for all $$t$$ in advance (they depend on the inputs, not on $$h$$). Represent step $$t$$ by the pair $$e_t = (a_t, b_t)$$, which stands for the function "multiply by $$a_t$$, then add $$b_t$$", written $$h \mapsto a_t h + b_t$$. Applying $$e_1$$ and then $$e_2$$ gives

$$
h \mapsto a_2 (a_1 h + b_1) + b_2 = (a_1 a_2) \, h + (a_2 b_1 + b_2),
$$

so define the combination

$$
(a_1, b_1) \bullet (a_2, b_2) = (a_1 a_2,\ a_2 b_1 + b_2) .
$$

Starting from $$h_0 = 0$$, the state $$h_t$$ is the second component of $$e_1 \bullet e_2 \bullet \dots \bullet e_t$$. The operation $$\bullet$$ is associative, meaning that the brackets do not matter: $$(e_1 \bullet e_2) \bullet e_3 = e_1 \bullet (e_2 \bullet e_3)$$, because both apply the same three functions one after the other. So the steps can be combined in pairs, then the pairs in pairs, and so on, as in the example.

Training needs all the states $$h_1, \dots, h_L$$, not only the last one. That means all the products $$e_1$$, $$e_1 \bullet e_2$$, $$e_1 \bullet e_2 \bullet e_3$$ and so on, called prefixes. A **parallel prefix scan**, for example Blelloch's algorithm, computes all of them in about $$\log_2 L$$ rounds (times a small constant), by reusing the pairs that were already combined. The total work still grows only in proportion to $$L$$. The scan is a standard building block of parallel programs.

**The example in this notation.** With $$e_t = (0.5, x_t)$$, the first level gives $$e_1 \bullet e_2 = (0.25,\ 0.5 \cdot 1 + 0) = (0.25, 0.5)$$ and $$e_3 \bullet e_4 = (0.25,\ 0.5 \cdot 0 + 2) = (0.25, 2)$$. The second level gives $$(0.25, 0.5) \bullet (0.25, 2) = (0.0625,\ 0.25 \cdot 0.5 + 2) = (0.0625, 2.125)$$, and its second component is $$h_4$$.

### Keeping the state in SRAM
A GPU has a large main memory (HBM) and a much smaller but much faster memory on the chip itself (SRAM). The states of all positions together are too large for the small one. With $$L = 2048$$ tokens, $$D = 4096$$ channels and $$N = 16$$ state dimensions per channel, the states $$h_t$$ for all positions hold $$2048 \cdot 4096 \cdot 16 \approx 1.3 \times 10^8$$ numbers. At 4 bytes each (fp32) that is about 537 MB per layer and per sequence. If they were written to HBM and read back, the GPU would spend more time moving data than calculating ([[Memory Hierarchy and Bandwidth]]). Mamba's GPU program therefore works piece by piece. It loads a part of $$\Delta$$, $$A$$, $$B$$, $$C$$ and $$x$$ into SRAM, computes $$\bar{A}$$, $$\bar{B}$$ and the scan there, and writes only the outputs $$y$$ back to HBM. They have $$L \cdot D$$ numbers, 16 times fewer than the states. During backpropagation the states are computed again instead of being stored. [[FlashAttention]] does the same for the large matrix of attention weights, which is never written to main memory either ([[Kernels and Compilers]]).

## The Mamba block
A Mamba layer replaces both the attention and the MLP of a Transformer block, and the network consists only of such layers, one after the other, each with normalization and [[Residual Connections]]. Let the token vectors have $$d$$ numbers. Inside the layer they are made $$E = 2$$ times as wide, so the SSM works with $$D = E d$$ channels. The steps are:

1. a linear projection from $$d$$ to two branches of width $$E d$$;
2. on the main branch, a short causal convolution (width 4) along the sequence, which combines each token with the three before it, then a SiLU (a smooth relative of the ReLU), then the selective SSM;
3. the other branch, through a SiLU, multiplies the SSM output elementwise (a gate, as in SwiGLU, see [[Transformer]]);
4. a linear projection back from $$E d$$ to $$d$$.

The first projection maps $$d$$ numbers to $$2 E d$$ and has $$2 E d^2$$ parameters. The last maps $$E d$$ back to $$d$$ and has $$E d^2$$. Together that is $$3 E d^2 = 6 d^2$$ for $$E = 2$$, so two Mamba layers have as many parameters as the $$12 d^2$$ of one Transformer block. The SSM's own parameters ($$A$$, $$W_\Delta$$, $$W_B$$, $$W_C$$) are comparatively few because $$N$$ is small (16 in the original model).

<figure class="nb-fig">
<img src="/assets/img/notebook/state-space-models-mamba-block.svg" alt="Three block diagrams with a legend. H3: three linear projections, a convolution, a multiplication, an SSM, another multiplication and an output projection. Gated MLP: two expanding projections, one through a sigma nonlinearity, multiplied together, then a contracting projection. Mamba: two expanding projections; the main branch goes through a convolution, a sigma nonlinearity and an SSM, is multiplied by the other branch after its own sigma, and is projected back." width="680" loading="lazy">
<figcaption>Figure 4. The Mamba block (right) combines two earlier designs. H3 (left) is an earlier SSM language model whose block has an SSM, a convolution and two multiplications that act as gates. The gated MLP (middle) is the one used in Transformers. Mamba keeps the gated MLP's two expanding projections, puts the convolution, a SiLU (σ) and the selective SSM on the main branch, and gates it with the second branch before projecting back: steps 1 to 4 above.
<span class="nb-credit">Source: Gu and Dao (2023), <a href="https://arxiv.org/abs/2312.00752">Mamba: Linear-Time Sequence Modeling with Selective State Spaces</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

## Cost compared with attention
Per layer, with sequence length $$L$$, width $$D$$ and state size $$N$$ per channel, the costs compare as follows.

| | attention | selective SSM |
|---|---|---|
| training compute | $$O(L^2 D)$$ | $$O(L D N)$$ |
| generation, per token | $$O(L D)$$ (read the cache) | $$O(D N)$$ |
| memory carried between tokens | KV cache, $$2 L D$$ values | state, $$D N$$ values |

Take a text of 32K = 32,768 tokens and token vectors of 4096 numbers. One attention layer stores a key and a value for every token. At 2 bytes per number (bf16) that is $$2 \cdot 32{,}768 \cdot 4096 \cdot 2$$ bytes = 512 MiB. (Models whose heads share keys and values need less.) A Mamba layer doubles the width to $$D = 8192$$ channels and keeps $$N = 16$$ numbers for each. At 4 bytes per number (fp32) that is $$8192 \cdot 16 \cdot 4$$ bytes = 512 KiB, a thousand times less, and it stays the same however long the text becomes. This makes SSMs attractive for long texts ([[Long Context]]) and for servers that answer many users at once ([[Inference Serving]]).

### What a fixed state cannot do
The fixed size of the state is also its weakness. Everything the model knows about the past must fit into $$D N$$ numbers. Attention can retrieve any earlier token exactly from its cache; an SSM must have decided, when the token went by, what to keep. Tasks that need precise recall of arbitrary earlier content (look up one phone number from a long list given in context, copy a long passage, answer a question about a detail of a long document) favour attention. On tests of this kind, language models made only of SSM layers do worse than Transformers of similar size, even when both predict the next word of ordinary text equally well. This is a limit in principle, not only in practice. A state of 10 bits has only $$2^{10} = 1024$$ possible values. Among more than 1024 different passages, at least two would leave the same state behind, and the model could not tell which one it had read. So a state of $$M$$ bits cannot tell apart, let alone copy, more than $$2^M$$ passages, while a small two-layer Transformer can copy strings whose length is exponential in its size (Jelassi et al., 2024).

## Mamba-2 and the link to attention
Mamba-2 (Dao and Gu, 2024) simplifies the state matrix further. All $$N$$ numbers of the state fade by the same factor $$a_t$$, a number between 0 and 1 computed from the token: $$\bar{A}_t = a_t I$$. The following formulas are for one channel, so $$x_t$$ is a single number. Unrolling $$h_t = a_t h_{t-1} + B_t x_t$$ from $$h_0 = 0$$ gives

$$
h_t = \sum_{j \le t} \Big( \prod_{k = j+1}^{t} a_k \Big) B_j \, x_j ,
$$

where the product multiplies the factors $$a_k$$ of all steps after $$j$$, since the input $$x_j$$ faded in each of them. Reading out with $$C_t$$ gives

$$
y_t = \sum_{j \le t} \underbrace{\Big( \prod_{k = j+1}^{t} a_k \Big)}_{\text{decay } L_{tj}} \, \big( C_t^\top B_j \big) \, x_j .
$$

Compare with causal [[Attention]], $$y_t = \sum_{j \le t} \alpha_{tj} v_j$$, where $$\alpha_{tj}$$ is the attention weight of token $$j$$ and $$v_j$$ its value. Here $$C_t$$ plays the query, $$B_j$$ the key, $$x_j$$ the value, and the weight is the plain dot product $$C_t^\top B_j$$ times a decay factor $$L_{tj} \in (0, 1]$$ that shrinks the further back $$j$$ lies, with no softmax. In matrix form $$y = (L \circ C B^\top) \, x$$. Here the matrix $$L$$ holds the decay factors, with zeros for the tokens that come later, and $$\circ$$ multiplies two matrices entry by entry. Attention without the softmax is called **linear attention**, because its cost grows linearly with the length of the text. So this SSM is linear attention in which older tokens fade, by an amount that is computed from the tokens. With all $$a_t = 1$$ nothing fades, and it is exactly causal linear attention.

So the same layer can be computed in two ways, which the authors call "duality". One way computes the whole matrix of weights, one weight for every pair of tokens, as attention does. The work grows with the square of the length. The other way carries a state from token to token, and the work grows linearly. Mamba-2 uses both. It cuts the text into chunks of, for example, 64 tokens. Within a chunk it uses the matrix, because GPUs have special units, called tensor cores, that are very fast at matrix multiplication. From one chunk to the next it passes only the state. This is several times faster than Mamba's scan and makes a much larger state size $$N$$ affordable.

**Overwriting instead of adding.** The attention view also shows a weakness of this update. Suppose the state holds the value 5 under the key $$k = (1, 0)$$, and the model now writes the value 2 under the same key. The update above only adds. With $$a_t$$ close to 1, about $$5 + 2 = 7$$ is then stored there, which is neither the old value nor the new one. To forget the 5, the layer would need a small $$a_t$$, and that would make everything else in the state fade too.

To write this as a formula, stack the states of all channels as the rows of one matrix $$S_t$$. With key $$k_t$$, value $$v_t$$ and query $$q_t$$ in the roles of $$B_t$$, $$x_t$$ and $$C_t$$, the layer computes $$S_t = a_t \, S_{t-1} + v_t k_t^\top$$ and reads $$S_t q_t$$. Reading with the query $$q = k_t$$ returns what was stored under that key, since $$v_t k_t^\top k_t = v_t$$ for a key of length 1. The **delta rule** first removes what is stored under the key, and then writes:

$$
S_t = a_t \, S_{t-1} \big( I - \beta_t \, k_t k_t^\top \big) + \beta_t \, v_t k_t^\top , \qquad \beta_t \in (0, 1) .
$$

The number $$\beta_t$$ is computed from the token and says how completely the old value is replaced. Take $$a_t = 1$$ and $$\beta_t = 0.99$$ in the example. Of the old 5 the share $$1 - 0.99 = 0.01$$ stays, and reading with the same key gives $$0.01 \cdot 5 + 0.99 \cdot 2 = 2.03$$, almost exactly the new value. Values stored under keys perpendicular to $$k_t$$, such as $$(0, 1)$$, are not changed by the removal. The update is still linear in $$S$$, so it can be trained in parallel, in chunks. This layer is called **Gated DeltaNet** (Yang, Kautz and Hatamizadeh, 2024); the gate is the factor $$a_t$$.

## Hybrids
Since attention is good at exact recall and SSM layers are cheap, many recent models mix them: mostly SSM (or other linear-recurrent) layers, with a few attention layers that provide precise lookup. Jamba (from the company AI21, 2024), for example, uses one attention layer for every seven Mamba layers, together with [[Mixture of Experts|MoE]] MLPs. The few attention layers still keep a KV cache, but a cache for one layer in eight is eight times smaller than a full Transformer's. Other hybrids pair linear-recurrent layers with sliding-window attention, in which each token attends only to a fixed number of the most recent tokens, so the cache stops growing at that number. In later models there are three to nine recurrent layers per attention layer, the recurrent ones being Mamba-2 or of the delta-rule kind. Several studies found that a small share of attention layers is enough to win back most of the recall, the ability to look up details from earlier in the text, that pure SSMs lack. Wang et al. (2025) trained 72 models that differ in the kind of recurrent layer and in the share of attention layers. How well a model predicted the next word hardly depended on this share, but recall improved with more attention. When the recurrent layers could gate or overwrite their state, recall reached the level of a Transformer with three to six recurrent layers per attention layer. Whether hybrids will replace Transformers is still open: other large models of the same years keep attention in every layer and instead let each token attend to only some of the earlier tokens ([[Long Context]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A scalar SSM has $$\bar a = 0.5$$, $$\bar b = 1$$, $$c = 1$$ and $$h_0 = 0$$. For inputs $$x = (2, 0, 1)$$, compute $$y_3$$ once with the recurrence and once with the convolution kernel.</summary>

Recurrence: $$h_1 = 2$$, $$h_2 = 0.5 \cdot 2 + 0 = 1$$, $$h_3 = 0.5 \cdot 1 + 1 = 1.5$$, and $$y_3 = h_3$$ because $$c = 1$$. Kernel: $$K_j = 0.5^j$$ gives $$K = (1, 0.5, 0.25)$$, so $$y_3 = 1 \cdot 1 + 0.5 \cdot 0 + 0.25 \cdot 2 = 1.5$$. Same number either way.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">S4 trains with one long FFT convolution. Why can Mamba not do the same?</summary>

The convolution needs one fixed kernel, which exists only when $$\bar A$$, $$\bar B$$ and $$C$$ are the same at every step. Mamba makes $$\Delta_t$$, $$B_t$$ and $$C_t$$ depend on the token, so the kernel changes at every step. Instead it computes the recurrence in parallel with a prefix scan, which combines neighbouring steps in pairs and also works when every step has its own weights.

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
