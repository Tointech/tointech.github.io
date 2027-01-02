---
title: FLOPs and Memory of a Transformer
updated: 2027-01-02
order: 1
tags: [scaling, transformer]
aliases: [Counting FLOPs]
---
> **Why it matters.** Before you train or serve a model you should know, within a factor of two, how many FLOPs it needs, how many bytes it occupies, and how long that will take on your GPUs. A few multiplications answer "does a 7B model (7 billion parameters) fit on one GPU?", "how many GPU-days (one GPU working for one day) is this run?" and "why is generation slow?". They also explain why people split a model over several GPUs (sharding), and why FlashAttention and the KV cache exist, two techniques that come later in this chapter.

**Builds on:** [[Transformer]] · [[Matrix Multiplication]] · [[Backpropagation]] · [[Momentum and Adam|Adam]] · [[Mixed-Precision Training]] · [[Roofline Model]]<br>**Leads to:** [[Data Parallelism]] · [[Model Parallelism]] · [[Activation Checkpointing]] · [[FlashAttention]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Everything is matrix multiplication
A Transformer is almost entirely [[Matrix Multiplication|matrix multiplications]]. Multiplying an $$m \times k$$ matrix by a $$k \times n$$ matrix takes $$mkn$$ multiply-adds. A FLOP is one multiplication or one addition of two floating-point numbers, so that is $$2mkn$$ FLOPs.

Inside the model, each token (a word or a piece of a word) is a vector. When this vector passes through a linear layer, it is multiplied by the layer's weight matrix $$W$$, and every weight in $$W$$ is used in exactly one multiply-add. A $$3 \times 2$$ matrix has 6 weights, so one token costs 6 multiplications and 6 additions, 12 FLOPs. This gives the rule of thumb for the forward pass, the computation from the input tokens to the model's output: **2 FLOPs per parameter per token**.

Memory can be counted the same way. Some things take a fixed number of **bytes per parameter**: the weights, and during training also their gradients and the optimizer state (the extra numbers that an optimizer such as Adam keeps for every weight). Other things grow with the number of tokens processed at once: the activations (the intermediate results of the forward pass) in training, and the KV cache (stored keys and values of earlier tokens) when generating text.

## Counting parameters
Call the number of parameters $$N$$. It depends on three sizes of the model: the width $$d$$ (the length of the vector that represents a token), the number of layers $$L$$, and the vocabulary size $$V$$ (the number of different tokens the model knows). Each layer has two parts (Figure 1):

- **Attention** has four $$d \times d$$ matrices. Three of them compute the queries, keys and values (Q, K, V), and the fourth (O) mixes the outputs of the heads. Together they have $$4d^2$$ weights.
- **The MLP** has one matrix that widens the vector from $$d$$ to $$4d$$ and one that narrows it back. Each has $$d \cdot 4d = 4d^2$$ weights, so together $$8d^2$$.

The embedding table adds one vector of length $$d$$ for each of the $$V$$ tokens, $$Vd$$ numbers:

$$
N \approx L \cdot (4d^2 + 8d^2) + Vd = 12 L d^2 + Vd .
$$

This leaves out the biases and the normalization layers. They have only a few times $$d$$ parameters per layer, against $$12d^2$$, and $$d$$ is in the thousands. Many newer models use a gated MLP (SwiGLU), in which one branch multiplies the other. It has three matrices instead of two, so its inner width is reduced from $$4d$$ to about $$\tfrac{8}{3}d$$, and the count stays the same: $$3 \cdot d \cdot \tfrac{8}{3}d = 8d^2$$.

<figure class="nb-fig">
<svg viewBox="0 0 500 200" width="500" role="img" aria-label="Weight matrices of one Transformer layer drawn as d by d squares">
<text class="tb" x="20" y="24">attention: 4 × (d × d)</text>
<rect class="f1" fill-opacity="0.35" x="20" y="40" width="36" height="36"/>
<rect class="ax" x="20" y="40" width="36" height="36"/>
<text class="t tc" x="38.0" y="63.0">Q</text>
<rect class="f1" fill-opacity="0.35" x="66" y="40" width="36" height="36"/>
<rect class="ax" x="66" y="40" width="36" height="36"/>
<text class="t tc" x="84.0" y="63.0">K</text>
<rect class="f1" fill-opacity="0.35" x="112" y="40" width="36" height="36"/>
<rect class="ax" x="112" y="40" width="36" height="36"/>
<text class="t tc" x="130.0" y="63.0">V</text>
<rect class="f1" fill-opacity="0.35" x="158" y="40" width="36" height="36"/>
<rect class="ax" x="158" y="40" width="36" height="36"/>
<text class="t tc" x="176.0" y="63.0">O</text>
<text class="tb" x="230" y="24">MLP: (d × 4d) + (4d × d)</text>
<rect class="f2" fill-opacity="0.35" x="230" y="40" width="144" height="36"/>
<path class="ax thin" stroke-opacity="0.4" d="M266,40v36 M302,40v36 M338,40v36"/>
<rect class="ax" x="230" y="40" width="144" height="36"/>
<text class="t tc" x="302" y="63.0">W_up</text>
<rect class="f2" fill-opacity="0.35" x="394" y="40" width="36" height="144"/>
<path class="ax thin" stroke-opacity="0.4" d="M394,76h36 M394,112h36 M394,148h36"/>
<rect class="ax" x="394" y="40" width="36" height="144"/>
<text class="t" x="438" y="117">W_down</text>
<text class="ts" x="20" y="100">each square = d × d = d² weights</text>
<text class="t" x="20" y="136">4d² + 8d² = 12d² parameters per layer</text>
<text class="ts" x="20" y="156">d = 4096, 32 layers: 12 · 4096² · 32 ≈ 6.4 B</text>
<text class="ts" x="20" y="174">+ embeddings 32,000 × 4096 ≈ 0.13 B</text>
</svg>
<figcaption>Figure 1. One Transformer layer in units of d × d: four attention projections (blue) and an MLP whose up- and down-projections are four squares each (orange). Twelve squares, so about 12d² parameters per layer. The last two lines use the sizes of a typical 7B model: d = 4096, 32 layers and a vocabulary of 32,000 tokens.</figcaption>
</figure>

## FLOPs per token

### FLOPs of the forward pass
The same rule can be derived for many tokens at once, and we need this form for the backward pass. Push $$t$$ tokens through a linear layer that turns vectors of length $$d_{\text{in}}$$ into vectors of length $$d_{\text{out}}$$. The tokens are the rows of a matrix $$X$$ of shape $$t \times d_{\text{in}}$$, and the weights form a matrix $$W$$ of shape $$d_{\text{in}} \times d_{\text{out}}$$. The product $$Y = XW$$ has $$t \cdot d_{\text{out}}$$ entries, each a dot product of length $$d_{\text{in}}$$: $$t\, d_{\text{in}} d_{\text{out}}$$ multiply-adds, or $$2\, t\, d_{\text{in}} d_{\text{out}}$$ FLOPs. Since the layer has $$d_{\text{in}} d_{\text{out}}$$ parameters, that is 2 FLOPs per parameter per token. Summed over all matrices, the forward pass costs about $$2N$$ FLOPs per token.

### Why training costs 6N
Training adds a backward pass, which computes the gradients of the loss. (In the derivatives below, $$L$$ is the loss, not the number of layers.) At our linear layer, [[Backpropagation]] receives $$G = \partial L / \partial Y$$, which says how the loss changes with each entry of the output $$Y$$ and has the same shape as $$Y$$. From it the layer must compute two things:

$$
\frac{\partial L}{\partial X} = G\, W^\top \quad (t \times d_{\text{out}} \text{ times } d_{\text{out}} \times d_{\text{in}}), \qquad \frac{\partial L}{\partial W} = X^\top G \quad (d_{\text{in}} \times t \text{ times } t \times d_{\text{out}}) .
$$

Each is a matrix multiplication (matmul), and the three sizes involved are again $$t$$, $$d_{\text{in}}$$ and $$d_{\text{out}}$$, only in a different order. The cost is twice the product of the three sizes, so each costs $$2\, t\, d_{\text{in}} d_{\text{out}}$$ FLOPs, as much as the forward matmul. The first keeps the chain rule going to earlier layers, the second is the gradient the optimizer needs. Backward is therefore twice the forward, $$4N$$ per token. Training on $$D$$ tokens in total costs $$C_{\text{train}}$$ FLOPs:

$$
C_{\text{train}} \approx (2N + 4N)\, D = 6 N D .
$$

Two kinds of work are left out because they are small. Operations that treat each entry separately (activation functions, normalization) cost a few FLOPs per entry, so their cost per token grows like $$d$$, while the cost of the matmuls grows like $$d^2$$. The optimizer update costs a dozen or so FLOPs per parameter, but it runs only once per training step, and a step processes thousands of tokens, each costing 6 FLOPs per parameter.

**The real cost is usually above 6ND.** To save memory, many runs throw activations away and recompute them in the backward pass ([[Activation Checkpointing]]). This adds another forward pass, $$2ND$$, so the total is about $$8ND$$. Long contexts add the attention cost of the next section. For a [[Mixture of Experts]] model, where each token goes through only a few of the model's many MLPs, $$N$$ in these formulas is only the parameters a token passes through, while the memory counts below need all of them.

### Attention FLOPs
Attention also does two matmuls that involve no parameters at all, so the count above misses them. Follow one token that attends to the $$n_{\text{ctx}}$$ tokens in its context, in one attention head. In this head the token has a query vector $$q$$, and each context token $$j$$ has a key vector $$k_j$$ and a value vector $$v_j$$, all of length $$d_{\text{head}}$$. The head does two things:

- **Scores** $$q \cdot k_j$$, one for every context token: $$n_{\text{ctx}}$$ dot products of length $$d_{\text{head}}$$, so $$2 n_{\text{ctx}} d_{\text{head}}$$ FLOPs.
- **Weighted sum** $$\sum_j a_j v_j$$, where the weight $$a_j$$ is the score of token $$j$$ after the softmax: $$n_{\text{ctx}}$$ vectors of size $$d_{\text{head}}$$ scaled and added, again $$2 n_{\text{ctx}} d_{\text{head}}$$ FLOPs.

Together that is $$4 n_{\text{ctx}} d_{\text{head}}$$ FLOPs in one head. The $$h$$ heads split the width between them, $$h\, d_{\text{head}} = d$$, so a layer spends $$4 n_{\text{ctx}} d$$ FLOPs per token. (The softmax adds only a few FLOPs per score, and is left out.) Over $$L$$ layers the forward pass spends $$4 L\, n_{\text{ctx}}\, d$$. In training the backward pass again costs twice as much, which makes $$12 L\, n_{\text{ctx}}\, d$$ in total. Now compare the forward cost with the $$2N$$ FLOPs of the parameters, where $$N \approx 12Ld^2$$ if we leave out the embedding:

$$
\frac{4 L\, n_{\text{ctx}}\, d}{2N} \approx \frac{4 L\, n_{\text{ctx}}\, d}{24 L d^2} = \frac{n_{\text{ctx}}}{6d} .
$$

At width $$d = 4096$$, the two costs are equal when $$n_{\text{ctx}} = 6d = 24{,}576$$ tokens:

| context $$n_{\text{ctx}}$$ | attention FLOPs ÷ parameter FLOPs |
|---|---|
| 1,024 | 0.04 |
| 4,096 | 0.17 |
| 24,576 | 1 |
| 131,072 | 5.3 |

So while the context is shorter than the width, attention adds at most $$1/6$$, about 17%. When the context is many times longer than $$6d$$, attention takes most of the FLOPs. In a language model each token attends only to itself and the tokens before it (the causal mask). In a sequence of $$s$$ tokens the first attends to 1 token, the last to $$s$$, and the average is about $$s/2$$. So a GPU program that skips the masked scores does about half of the work counted here for $$n_{\text{ctx}} = s$$.

### Utilization (MFU)
No GPU runs at its full speed all the time. Model FLOPs utilization (MFU) says what part of it a training run really uses. It is the useful work done per second, $$6N \times$$ (tokens per second), divided by the GPU's peak FLOP/s, the highest speed in its data sheet. For example, if an A100 (peak 312 TFLOP/s, that is $$312 \times 10^{12}$$ FLOPs per second) trains a 7B model at 3000 tokens per second, the useful work is $$6 \cdot 7 \times 10^9 \cdot 3000 \approx 1.26 \times 10^{14}$$ FLOP/s, and the MFU is $$126 / 312 \approx 40\%$$. Well-tuned large runs often land somewhere around 30–50%.

## What must be stored in memory
### Bytes per parameter
Recall two number formats: bf16 takes 2 bytes per number, fp32 takes 4 and is more precise.

- *Inference in bf16:* 2 bytes per parameter (weights only), plus the KV cache described below.
- *Training with [[Mixed-Precision Training|mixed precision]] and [[Momentum and Adam|Adam]]:* bf16 weights for the matmuls (2) + bf16 gradients (2) + fp32 master weights, the precise copy that receives the small updates (4) + Adam's first moment $$m$$, a running average of the gradient (4) + its second moment $$v$$, a running average of the squared gradient (4) $$= 16$$ bytes per parameter.
- *KV cache* at inference: text is generated one token at a time, and each new token needs the keys and values of all earlier tokens. These are stored so that they need not be computed again ([[KV Cache]]). For each token, every layer keeps one key and one value vector per KV head (a head with its own keys and values). There are $$n_{\text{kv}}$$ KV heads per layer. In standard attention this is the number of heads $$h$$; some models let several heads share keys and values, which makes it smaller. With one key and one value, hence the factor 2, this costs $$2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot (\text{bytes per number})$$ bytes per token.

<figure class="nb-fig">
<svg viewBox="0 0 640 195" width="640" role="img" aria-label="Memory of a 7B model: 16 GB for inference, 112 GB for training state">
<text class="t" x="10" y="59">inference, bf16</text>
<rect class="f1" fill-opacity="0.35" x="170.0" y="40" width="49.0" height="28"/>
<rect class="ax thin" x="170.0" y="40" width="49.0" height="28"/>
<text class="ts tc" x="194.5" y="58">weights 14</text>
<rect class="f2" fill-opacity="0.6" x="219.0" y="40" width="7.4" height="28"/>
<rect class="ax thin" x="219.0" y="40" width="7.4" height="28"/>
<text class="tb" x="232.3" y="59">16.1 GB</text>
<text class="ts" x="276.4" y="34">+ KV cache 2.1 (4096 tokens)</text>
<text class="t" x="10" y="119">training, Adam</text>
<rect class="f1" fill-opacity="0.35" x="170.0" y="100" width="49.0" height="28"/>
<rect class="ax thin" x="170.0" y="100" width="49.0" height="28"/>
<text class="ts tc" x="194.5" y="118">W 14</text>
<rect class="f2" fill-opacity="0.35" x="219.0" y="100" width="49.0" height="28"/>
<rect class="ax thin" x="219.0" y="100" width="49.0" height="28"/>
<text class="ts tc" x="243.5" y="118">grad 14</text>
<rect class="f3" fill-opacity="0.45" x="268.0" y="100" width="98.0" height="28"/>
<rect class="ax thin" x="268.0" y="100" width="98.0" height="28"/>
<text class="ts tc" x="317.0" y="118">fp32 copy 28</text>
<rect class="f3" fill-opacity="0.3" x="366.0" y="100" width="98.0" height="28"/>
<rect class="ax thin" x="366.0" y="100" width="98.0" height="28"/>
<text class="ts tc" x="415.0" y="118">Adam m 28</text>
<rect class="f3" fill-opacity="0.15" x="464.0" y="100" width="98.0" height="28"/>
<rect class="ax thin" x="464.0" y="100" width="98.0" height="28"/>
<text class="ts tc" x="513.0" y="118">Adam v 28</text>
<text class="tb" x="568.0" y="119">112 GB</text>
<line class="ax" x1="170" y1="150" x2="590.0" y2="150"/>
<line class="ax" x1="170.0" y1="150" x2="170.0" y2="155"/>
<text class="ts tc" x="170.0" y="168">0</text>
<line class="ax" x1="240.0" y1="150" x2="240.0" y2="155"/>
<text class="ts tc" x="240.0" y="168">20</text>
<line class="ax" x1="310.0" y1="150" x2="310.0" y2="155"/>
<text class="ts tc" x="310.0" y="168">40</text>
<line class="ax" x1="380.0" y1="150" x2="380.0" y2="155"/>
<text class="ts tc" x="380.0" y="168">60</text>
<line class="ax" x1="450.0" y1="150" x2="450.0" y2="155"/>
<text class="ts tc" x="450.0" y="168">80</text>
<line class="ax" x1="520.0" y1="150" x2="520.0" y2="155"/>
<text class="ts tc" x="520.0" y="168">100</text>
<line class="ax" x1="590.0" y1="150" x2="590.0" y2="155"/>
<text class="ts tc" x="590.0" y="168">120</text>
<text class="ts tc" x="380.0" y="186">GB (excluding activations)</text>
<line class="c2 thick dash" x1="450.0" y1="20" x2="450.0" y2="150"/>
<text class="ts" x="332.0" y="90">one A100 80GB →</text>
</svg>
<figcaption>Figure 2. A 7B-parameter model. Serving it in bf16 needs 7 billion × 2 bytes = 14 GB of weights plus the KV cache, here 2.1 GB for 4096 tokens (computed in step 6 of the worked example below). Training it with mixed-precision Adam needs 7 billion × 16 bytes = 112 GB before any activations, more than one 80 GB GPU holds.</figcaption>
</figure>

**GB vs GiB.** A GB is $$10^9$$ bytes, a GiB is $$2^{30} \approx 1.07 \times 10^9$$ bytes, 7% more, and a MiB is $$2^{20}$$ bytes. Tools often print GiB or MiB. The "80 GB" in a GPU's name is really close to 80 GiB: `nvidia-smi` shows 81,559 MiB on an H100 80GB, about 85.5 GB.

### Activation memory
The gradient of a weight matrix is $$\partial L / \partial W = X^\top G$$ ([Why training costs 6N](#why-training-costs-6n)), so the backward pass needs the layer's input $$X$$ again. Operations such as the GELU also need their input to compute their derivative. All these values must be kept from the forward pass until the backward pass reaches their layer. They are the saved **activations**. The 16 bytes per parameter do not depend on the data, but the activations grow with the batch size $$b$$ (sequences processed at once) and the sequence length $$s$$ (tokens per sequence).

To count them, it helps to see that the saved tensors are of two kinds:

- **One vector per token.** A batch has $$sb$$ tokens, and a vector of width $$d$$ for each makes $$sbd$$ numbers. In 16-bit (2 bytes per number) that is $$2sbd$$ bytes.
- **One score per pair of tokens.** Each attention head has an $$s \times s$$ matrix for each sequence. With $$a$$ heads (the number called $$h$$ above; the paper used below writes $$a$$) that is $$as^2b$$ numbers, or $$2as^2b$$ bytes.

The table lists everything one layer saves, following an analysis by the team behind Megatron-LM, NVIDIA's library for training large Transformers. It assumes an MLP with one GELU activation between its two matrices, and dropout, which sets random entries to zero during training. Dropout has to remember which entries it dropped. This is its mask, 1 byte per entry. "QKV projection" means the three matrices that compute $$Q$$, $$K$$ and $$V$$, which share one input.

| saved tensor | bytes |
|---|---|
| attention: input of the QKV projection | $$2sbd$$ |
| attention: $$Q$$ and $$K$$ (for the scores) | $$4sbd$$ |
| attention: softmax output, $$a$$ score matrices of $$s \times s$$ | $$2as^2b$$ |
| attention: dropout mask (1 byte) and dropout output | $$as^2b + 2as^2b$$ |
| attention: $$V$$ | $$2sbd$$ |
| attention: input of the output projection, dropout mask | $$2sbd + sbd$$ |
| MLP: input of the first linear layer | $$2sbd$$ |
| MLP: GELU input and output (width $$4d$$) | $$8sbd + 8sbd$$ |
| MLP: dropout mask | $$sbd$$ |
| two LayerNorm inputs | $$4sbd$$ |

Add the $$sbd$$ rows first, from top to bottom: attention gives $$2+4+2+3 = 11$$, the MLP $$2+16+1 = 19$$ and the norms $$4$$, which makes 34. The $$as^2b$$ rows give $$2+1+2 = 5$$. So each layer stores about

$$
34\, sbd + 5\, a s^2 b \ \text{bytes}.
$$

The first term is linear in sequence length. The second, from the attention matrices, is quadratic: twice as many tokens need four times the memory, so it takes over at long context. For one sequence ($$b = 1$$) with $$d = 4096$$ and $$a = 32$$ heads:

| tokens $$s$$ | $$34\, sbd$$ | $$5\, as^2b$$ |
|---|---|---|
| 1,024 | 0.14 GB | 0.17 GB |
| 4,096 | 0.57 GB | 2.7 GB |
| 32,768 | 4.6 GB | 172 GB |

These are the numbers for a single layer, and a 7B model has 32 of them. Training runs today store less:

- [[FlashAttention]] recomputes the scores in the backward pass instead of storing them, which removes the $$5as^2b$$ term.
- Runs without dropout have no masks to store. A SwiGLU MLP, with its three matrices, has different MLP rows.
- **Activation checkpointing** stores only each layer's input ($$2sbd$$) and recomputes the rest during the backward pass, at the price of one extra forward pass ([[Activation Checkpointing]]).

Weights, activations, gradients and optimizer state do not all fill memory at the same time. Figure 3 is a memory profile, a plot of the memory in use over time, of real training steps: weights stay for the whole run, activations rise during the forward pass and are freed as the backward pass consumes them, gradients build up during the backward pass, and the optimizer state appears at the first optimizer step and then stays.

<figure class="nb-fig">
<img src="/assets/img/notebook/transformer-flops-memory-memory-profile.png" alt="Stacked area plot of GPU memory in GB against time in seconds over the first four training steps of Llama 1B. A constant teal band of parameters sits at the bottom; a pink optimizer-state band appears after the first step and stays; in each step a lilac activation area jumps to a peak at the start of the step and steps down during the backward pass while orange gradient blocks grow; markers label the forward, backward and optimizer phases; horizontal lines mark the maximum memory reserved and requested, near 64 and 60 GB." width="680" loading="lazy">
<figcaption>Figure 3. Measured GPU memory during the first four training steps of a 1B-parameter Llama model. The first step differs from the others (warm-up allocations, and no optimizer state yet). From the second step on, the pattern repeats: parameters (teal) and optimizer state (pink) are constant, activations (lilac) peak at the end of the forward pass and shrink through the backward pass while gradients (orange) build up, then the optimizer step runs. At 16 bytes per parameter, 1 billion parameters need about 16 GB, but the peak is near 60 GB, so here the activations decide how much memory the run needs.
<span class="nb-credit">Source: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Memory usage in transformers". Apache-2.0.</span></figcaption>
</figure>

## A 7B model by hand
Take a 7B-class model with $$d = 4096$$, $$L = 32$$, $$32$$ heads of size $$d_{\text{head}} = 128$$, and a vocabulary of $$V = 32{,}000$$. After a parameter count, B means billion. In the memory products of step 2, B means bytes.

1. **Parameters.** $$12 \cdot 4096^2 \cdot 32 = 6{,}442{,}450{,}944 \approx 6.4$$B in the layers, plus $$32{,}000 \cdot 4096 \approx 0.13$$B for the input embedding. The output layer, which turns the last vector into a score for every token of the vocabulary, has the same size. Some models reuse the embedding for it, others add another 0.13B. Total: about 6.6–6.7B. Below we round to $$N = 7 \times 10^9$$.
2. **Weights.** In bf16: $$7 \times 10^9 \times 2 \text{ B} = 14$$ GB. Training state: $$7 \times 10^9 \times 16 \text{ B} = 112$$ GB, which already exceeds one A100 80GB, so the training state must be spread over several GPUs ([[ZeRO and FSDP|ZeRO]]) or the model itself split ([[Tensor and Pipeline Parallelism|Model Parallelism]]).
3. **Training compute** for $$D = 2 \times 10^{12}$$ tokens: $$6 \cdot 7 \times 10^9 \cdot 2 \times 10^{12} = 8.4 \times 10^{22}$$ FLOPs. An A100 peaks at roughly 312 TFLOP/s in bf16 ("dense" in data sheets, i.e. without counting on zeros in the matrices). At 40% MFU that is $$0.4 \times 312 \times 10^{12} \approx 1.25 \times 10^{14}$$ FLOP/s. Dividing, the run needs about $$6.7 \times 10^8$$ GPU-seconds. A day has 86,400 seconds, so that is $$\approx 7{,}800$$ GPU-days, or roughly 7.6 days on 1,024 A100s.
4. **Attention overhead** at $$n_{\text{ctx}} = 4096$$: $$4 L\, n_{\text{ctx}}\, d = 4 \cdot 32 \cdot 4096 \cdot 4096 \approx 2.1 \times 10^9$$ extra FLOPs per token, versus $$2N \approx 1.4 \times 10^{10}$$: about 15% more.
5. **Activations** for one 4096-token sequence ($$b = 1$$), over all 32 layers: the term $$34\, sbd$$ gives $$34 \cdot 4096 \cdot 4096 \cdot 32 \approx 18$$ GB. If every layer also stored its attention scores, the term $$5\, as^2b$$ would add $$5 \cdot 32 \cdot 4096^2 \cdot 32 \approx 86$$ GB. (Without dropout only the softmax output is kept, $$2\, as^2b$$, about 34 GB.) This second term alone can exceed an 80 GB GPU, which is why [[FlashAttention]] never writes the full score matrix to memory.
6. **Generation.** When the model writes text, memory and reading the weights matter more than FLOPs:
   - *Memory.* The KV cache costs, for each token, 2 vectors (key and value) × 32 layers × 32 heads × 128 numbers × 2 bytes: $$2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288$$ bytes $$= 0.5$$ MiB per token, so 2 GiB for a 4096-token context (32 GiB for a batch of 16).
   - *Reading the weights.* Serve one request at a time (batch size 1). Each decoding step produces one token, and for it the GPU must read all 14 GB of weights from its main memory, the HBM. An A100 80GB reads roughly 2 TB/s, so this alone takes $$14 / 2000 = 0.007$$ s, 7 ms. That allows at most $$1 / 0.007 \approx 140$$ tokens/s, however many FLOP/s the GPU has.
   - *In [[Arithmetic Intensity and the Roofline Model|Roofline Model]] terms:* decoding does about 2 FLOPs for each 2-byte weight it reads, an intensity of $$I \approx 1$$ FLOP per byte. An A100 needs about 156 to keep its arithmetic units busy (the ridge point), so decoding is limited by memory speed. Training matmuls use each weight for thousands of tokens once it is read, so their intensity is above 156 and they are limited by the FLOP/s.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":32,"kv_heads":32,"head_dim":128,"context":4096,"batch":16,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Try it: the 7B model of step 6, serving a batch of 16 requests of 4096 tokens: 0.5 MiB per token, 32 GiB of cache on top of 14 GB of weights. Cut the KV heads from 32 to 8 (grouped-query attention: every 4 heads share one set of keys and values) or the bytes from 2 to 1 (fp8 cache, with 8-bit numbers) and see how many more requests or tokens fit in 80 GB.</figcaption>
</figure>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">About how many parameters does a Transformer with $$d = 8192$$, $$L = 80$$ and a 32,000-token vocabulary have?</summary>

The layers hold $$12 \cdot 8192^2 \cdot 80 \approx 6.4 \times 10^{10}$$ parameters, and the input embedding $$32{,}000 \cdot 8192 \approx 0.26$$B (as much again for a separate output layer): about 65B in all, the scale of 70B-class models.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does training cost about $$6N$$ FLOPs per token when the forward pass costs $$2N$$?</summary>

For each linear layer the backward pass does two matmuls of the same size as the forward one: $$G W^\top$$, the gradient passed back to earlier layers, and $$X^\top G$$, the weight gradient the optimizer needs. That is $$4N$$ per token on top of the forward $$2N$$ ([Why training costs 6N](#why-training-costs-6n)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">For the 7B model ($$d = 4096$$), attention added about 15% to the FLOPs at 4096 tokens of context. How much does it add at 32,768 tokens?</summary>

The ratio is $$n_{\text{ctx}} / (6d) = 32{,}768 / 24{,}576 \approx 1.33$$: attention now costs a third more than all the parameter matmuls together, so the total is $$1 + 1.33 = 2.33$$ times the FLOPs of the $$2N$$ estimate. Past $$n_{\text{ctx}} \approx 6d$$ the $$6ND$$ rule gives less than half of the real cost ([Attention FLOPs](#attention-flops)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">How long does training a 13B model on $$10^{12}$$ tokens take on 512 H100s (989 TFLOP/s dense bf16) at 40% MFU?</summary>

$$6 \cdot 1.3 \times 10^{10} \cdot 10^{12} = 7.8 \times 10^{22}$$ FLOPs. The cluster delivers $$512 \times 0.4 \times 989 \times 10^{12} \approx 2.0 \times 10^{17}$$ FLOP/s, so the run takes about $$3.9 \times 10^5$$ s, roughly 4.5 days.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">ZeRO-3, a method that spreads the training state evenly over the GPUs, cuts the 7B model's 112 GB to 14 GB on each of 8 GPUs. Will 4 sequences of 4096 tokens per GPU fit in 80 GB, with FlashAttention?</summary>

No. FlashAttention removes the score term, so each sequence stores about $$34\,sbd \cdot L = 34 \cdot 4096 \cdot 4096 \cdot 32 \approx 18.3$$ GB of activations. Four need about 73 GB, and with the 14 GB of state that is about 87 GB. Either process fewer sequences at a time and add up their gradients before the optimizer step (gradient accumulation), or use activation checkpointing ([Activation memory](#activation-memory)).

</details>

## Learn more
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lecture on resource accounting (counting FLOPs and memory for training).
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapter on Transformer math (parameter, FLOP and memory counts) and the one on inference.
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): KV cache size, memory-bound vs compute-bound decoding, with worked numbers.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the section on memory usage in training (weights, gradients, optimizer states, activations).
