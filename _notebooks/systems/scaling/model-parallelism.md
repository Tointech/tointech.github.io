---
title: Tensor and Pipeline Parallelism
updated: 2027-01-02
order: 7
tags: [scaling, distributed]
aliases: [Model Parallelism]
---
> **Why it matters.** Sometimes a model does not fit on one GPU, or one GPU would compute it too slowly. Then you split the model itself over several GPUs. Tensor parallelism gives each GPU a part of every matrix multiplication; pipeline parallelism gives each GPU some of the layers. Together with [[Data Parallelism|data parallelism]] they form the "3D parallelism" used to train the largest Transformers, and tensor parallelism is also how a model with 70 billion parameters (70B) is served from several GPUs at once.

**Builds on:** [[Matrix Multiplication]] · [[Transformer]] · [[How a GPU Works]] · [[FLOPs and Memory of a Transformer]] · [[Data Parallelism]] · [[Mixture of Experts]]<br>**Leads to:** [[FlashAttention]] · [[KV Cache]] · [[Collective Communication]]
{: .nb-path}

## When copies of the model are not enough
[[Data Parallelism]] gives every GPU the whole model and splits the batch. Its variant ZeRO-3 also spreads the stored weights, gradients and optimizer state over the GPUs. But every GPU still *computes* every layer for its own examples, holds its own activations (the intermediate results kept for the backward pass), and must gather each full layer before using it. In three cases this is not enough:

- **A 70B model served in bf16 has 140 GB of weights**, 2 bytes for each parameter. It does not fit on one 80 GB GPU. ZeRO would not help much here: inference has no optimizer state to spread, and every token needs every weight, so the weights would have to be sent over and over.
- **Activations grow with sequence length and width**, and data parallelism never divides them.
- **The time for one sequence.** With data parallelism, more GPUs process more sequences at once, but each sequence still goes through the model at the speed of one GPU. If several GPUs share the work of each layer, a single sequence gets through faster.

In these cases we split the model. It can be cut in two ways: *within* a layer, by splitting its matrices (**tensor parallelism**), and *between* layers, by giving consecutive layers to different GPUs (**pipeline parallelism**).

## Splitting one matrix multiplication
Everything in tensor parallelism comes from two ways of cutting one matrix product over two GPUs. Here is a product small enough to do by hand:

$$
[\,1 \;\; 2\,] \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} = [\,7 \;\; 10\,] .
$$

- **Cut the matrix into columns.** GPU 1 takes the column $$(1, 3)$$ and computes $$1 \cdot 1 + 2 \cdot 3 = 7$$. GPU 2 takes $$(2, 4)$$ and computes $$1 \cdot 2 + 2 \cdot 4 = 10$$. Each GPU has one finished half of the output.
- **Cut the matrix into rows.** GPU 1 takes the row $$(1, 2)$$ and the input number 1, and gets $$1 \cdot (1, 2) = (1, 2)$$. GPU 2 takes the row $$(3, 4)$$ and the input number 2, and gets $$2 \cdot (3, 4) = (6, 8)$$. Neither is the answer yet, but their sum is: $$(7, 10)$$.

The same two cuts work for blocks of any size ([[Matrices]]). Write the product as $$Y = XW$$. The input $$X$$ has shape $$n \times d_{\text{in}}$$: one row for each of $$n$$ tokens, each a vector of $$d_{\text{in}}$$ numbers. The weight matrix $$W$$ has shape $$d_{\text{in}} \times d_{\text{out}}$$ and turns each of them into $$d_{\text{out}}$$ numbers.

**Column split.** Cut $$W$$ into column blocks, $$W = [\,W_1 \;\; W_2\,]$$, each $$d_{\text{in}} \times d_{\text{out}}/2$$. Then

$$
XW = X [\,W_1 \;\; W_2\,] = [\,XW_1 \;\; XW_2\,] .
$$

GPU 1 computes $$XW_1$$, GPU 2 computes $$XW_2$$. Each needs the full input $$X$$, does half the FLOPs and produces **half of the output columns**. No communication is needed; the output is simply left split.

**Row split.** Cut $$W$$ into row blocks, $$W = \begin{bmatrix} W_1 \\ W_2 \end{bmatrix}$$, each $$d_{\text{in}}/2 \times d_{\text{out}}$$, and the input to match, $$X = [\,X_1 \;\; X_2\,]$$. Then

$$
XW = [\,X_1 \;\; X_2\,] \begin{bmatrix} W_1 \\ W_2 \end{bmatrix} = X_1 W_1 + X_2 W_2 .
$$

GPU $$k$$ needs only its half of the input columns and produces a **full-size partial sum** $$X_k W_k$$. The true output is the sum, so the GPUs must add their results. The operation that adds the arrays of all GPUs and leaves the sum on every one is an **all-reduce** ([[Collective Communication]]).

The two cuts fit together. A column split leaves the output split by columns; that is exactly the input a row split wants. Chaining them gives two matmuls with a single communication at the end.

## Tensor parallelism in a Transformer block
A [[Transformer]] block consists of an attention part and an MLP. Megatron-LM, NVIDIA's library for training large Transformers, splits both over $$t$$ GPUs with this pair of cuts, first columns, then rows. The formulas below use $$t = 2$$.

### Splitting the MLP
The MLP computes $$Z = \mathrm{GELU}(XA)\,B$$. Each row of $$X$$ is the vector of one token, $$d$$ numbers long. The matrix $$A$$ ($$d \times 4d$$) widens it to $$4d$$ numbers, the activation function GELU is applied to each number, and $$B$$ ($$4d \times d$$) brings it back to $$d$$. Split $$A$$ by columns and $$B$$ by rows:

$$
\mathrm{GELU}\big(X [\,A_1 \;\; A_2\,]\big) = [\,\mathrm{GELU}(XA_1) \;\; \mathrm{GELU}(XA_2)\,] = [\,Y_1 \;\; Y_2\,] ,
$$

$$
Z = [\,Y_1 \;\; Y_2\,] \begin{bmatrix} B_1 \\ B_2 \end{bmatrix} = Y_1 B_1 + Y_2 B_2 .
$$

The first line works because GELU acts elementwise: applying it to the columns separately is the same as applying it to the whole matrix. GPU $$k$$ computes $$Y_k = \mathrm{GELU}(XA_k)$$ and $$Y_k B_k$$ entirely on its own, and one all-reduce adds the partial results.

**Why not the other order?** If $$A$$ were split by rows, each GPU would hold a partial sum $$X_k A_k$$, and

$$
\mathrm{GELU}(X_1 A_1 + X_2 A_2) \neq \mathrm{GELU}(X_1 A_1) + \mathrm{GELU}(X_2 A_2) ,
$$

so the GPUs would have to all-reduce *before* the nonlinearity, then again after $$B$$: two all-reduces instead of one. With columns first and rows second, each GPU can apply the GELU by itself. The same works for SwiGLU MLPs. They have two matrices that widen the vector, and the two results are multiplied number by number. Both matrices are split by columns, so each GPU can do this multiplication for its own columns.

<figure class="nb-fig">
<svg viewBox="0 0 640 230" width="640" role="img" aria-label="Megatron tensor-parallel MLP on two GPUs: column-split first matrix, row-split second matrix, one all-reduce">
<defs><marker id="mp-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect class="fm" x="10" y="90" width="70" height="44" rx="4"/><rect class="ax thin" x="10" y="90" width="70" height="44" rx="4"/>
<text class="t tc" x="45.0" y="110.0">X</text><text class="ts tc" x="45.0" y="124.0">b·s × d</text>
<text class="tb" x="110" y="22">GPU 0</text>
<rect class="f1" fill-opacity="0.3" x="110" y="30" width="110" height="44" rx="4"/><rect class="ax thin" x="110" y="30" width="110" height="44" rx="4"/>
<text class="t tc" x="165.0" y="50.0">X A1</text><text class="ts tc" x="165.0" y="64.0">A1 = cols of A</text>
<rect class="fm" x="250" y="30" width="90" height="44" rx="4"/><rect class="ax thin" x="250" y="30" width="90" height="44" rx="4"/>
<text class="t tc" x="295.0" y="50.0">GELU</text><text class="ts tc" x="295.0" y="64.0">elementwise</text>
<rect class="f3" fill-opacity="0.35" x="370" y="30" width="110" height="44" rx="4"/><rect class="ax thin" x="370" y="30" width="110" height="44" rx="4"/>
<text class="t tc" x="425.0" y="50.0">Y1 B1</text><text class="ts tc" x="425.0" y="64.0">B1 = rows of B</text>
<line class="c1" x1="80" y1="112" x2="108" y2="52" marker-end="url(#mp-arrow)"/>
<line class="c1" x1="220" y1="52" x2="248" y2="52" marker-end="url(#mp-arrow)"/>
<line class="c1" x1="340" y1="52" x2="368" y2="52" marker-end="url(#mp-arrow)"/>
<line class="c1" x1="480" y1="52" x2="518" y2="112" marker-end="url(#mp-arrow)"/>
<text class="tb" x="110" y="142">GPU 1</text>
<rect class="f1" fill-opacity="0.3" x="110" y="150" width="110" height="44" rx="4"/><rect class="ax thin" x="110" y="150" width="110" height="44" rx="4"/>
<text class="t tc" x="165.0" y="170.0">X A2</text><text class="ts tc" x="165.0" y="184.0">A2 = cols of A</text>
<rect class="fm" x="250" y="150" width="90" height="44" rx="4"/><rect class="ax thin" x="250" y="150" width="90" height="44" rx="4"/>
<text class="t tc" x="295.0" y="170.0">GELU</text><text class="ts tc" x="295.0" y="184.0">elementwise</text>
<rect class="f3" fill-opacity="0.35" x="370" y="150" width="110" height="44" rx="4"/><rect class="ax thin" x="370" y="150" width="110" height="44" rx="4"/>
<text class="t tc" x="425.0" y="170.0">Y2 B2</text><text class="ts tc" x="425.0" y="184.0">B2 = rows of B</text>
<line class="c1" x1="80" y1="112" x2="108" y2="172" marker-end="url(#mp-arrow)"/>
<line class="c1" x1="220" y1="172" x2="248" y2="172" marker-end="url(#mp-arrow)"/>
<line class="c1" x1="340" y1="172" x2="368" y2="172" marker-end="url(#mp-arrow)"/>
<line class="c1" x1="480" y1="172" x2="518" y2="112" marker-end="url(#mp-arrow)"/>
<rect class="f2" fill-opacity="0.45" x="520" y="88" width="110" height="48" rx="4"/><rect class="ax thin" x="520" y="88" width="110" height="48" rx="4"/>
<text class="t tc" x="575.0" y="110.0">Z = Z1 + Z2</text><text class="ts tc" x="575.0" y="124.0">all-reduce</text>
<text class="ts tc" x="165" y="222">no communication between the two matmuls</text>
</svg>
<figcaption>Figure 1. A tensor-parallel MLP on two GPUs. Each GPU holds half the columns of A and the matching half of the rows of B, computes its slice of the hidden layer and a full-size partial output; a single all-reduce sums Z₁ + Z₂. Each GPU stores and computes half of the 8d² MLP weights.</figcaption>
</figure>

### Splitting attention by heads
[[Attention#Multi-head attention|Multi-head attention]] is already split for us: each head has its own query, key and value projections and computes its softmax independently. So with $$h$$ heads, give each GPU $$h/t$$ of them. The matrices $$W_Q, W_K, W_V$$, which compute the queries, keys and values, are split by columns (the columns of one head stay together), every GPU runs attention for its own heads with no communication, and the output projection $$W_O$$ is split by rows, followed by one all-reduce. It is the same pattern as in the MLP: a column split, a step each GPU can do alone (there the GELU, here the attention of its heads), and a row split with one all-reduce.

<figure class="nb-fig">
<img src="/assets/img/notebook/model-parallelism-attention-heads.png" alt="Diagram of self-attention split across two GPUs. Each GPU takes the full input X, computes its own Q, K and V (Q1, K1, V1 on GPU 1 and Q2, K2, V2 on GPU 2), then softmax, dropout and the product with V to get Y1 or Y2, multiplies by its slice of the output matrix B to get Z1 or Z2, and the two partial outputs meet in an AllReduce before a final dropout produces Z on both GPUs." width="680" loading="lazy">
<figcaption>Figure 2. Self-attention split by heads on two GPUs. Each GPU computes Q, K and V for its own heads (column-split projections), runs softmax and dropout on its own score matrices, and multiplies its partial output Y<sub>k</sub> by its rows B<sub>k</sub> of the output projection. The only communication is the all-reduce that sums Z<sub>1</sub> + Z<sub>2</sub>, the same pattern as the MLP of Figure 1.
<span class="nb-credit">Source: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Tensor Parallelism". Apache-2.0.</span></figcaption>
</figure>

This puts a constraint on $$t$$: the number of heads must be divisible by it. In [[Attention#Sharing keys and values with MQA and GQA|grouped-query attention]] several query heads share one set of keys and values (a KV head). Then the number of KV heads, which is smaller, sets the limit. The open model Llama 2 70B has 64 query heads but only 8 KV heads, so tensor parallelism up to 8 splits them cleanly; beyond 8, KV heads must be replicated on several GPUs.

Figure 3 is the original Megatron-LM drawing of both halves.

<figure class="nb-fig">
<img src="/assets/img/notebook/model-parallelism-megatron.png" alt="Two diagrams from the Megatron-LM paper. (a) MLP: input X passes an operator f and is copied to two branches; each branch computes X A1 or X A2, a GeLU, and Y1 or Y2; then Y1 B1 and Y2 B2 give Z1 and Z2, which an operator g sums, followed by dropout, into Z. Below: A = [A1, A2] and B stacks B1 over B2. (b) Self-attention: X passes f and is copied to two branches, each with its own Q, K and V, a product, softmax, dropout and a product with V giving Y1 or Y2; then Y1 B1 and Y2 B2 give Z1 and Z2, which g sums, followed by dropout, into Z. A note says the attention heads are split as Q = [Q1, Q2], K = [K1, K2], V = [V1, V2]." width="600" loading="lazy">
<figcaption>Figure 3. Tensor parallelism as drawn in the Megatron-LM paper, on two GPUs. (a) The MLP: the first weight matrix A is split by columns, so each GPU applies GeLU to its own half of XA without communicating; the second, B, is split by rows, and the partial products Z₁ and Z₂ are summed. (b) Self-attention: Q, K and V are split by heads, and the output projection B by rows. The operators f and g mark where the GPUs exchange data; they are explained in the next section.
<span class="nb-credit">Source: Shoeybi et al. (2019), <a href="https://arxiv.org/abs/1909.08053">Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism</a>, Fig. 3.</span></figcaption>
</figure>

### Communication per layer
In the forward pass, each half of the layer (attention, then the MLP) ends with one all-reduce, as shown above. The backward pass needs one per half too, at the other end. Both GPUs used the same input $$X$$, each in its own branch. So each branch gives only part of the gradient with respect to $$X$$, and the parts must be added.

In Figure 3, Megatron marks this with two operators around each half. Each does in one pass what the other does in the opposite pass ("identity" means that the data pass through unchanged):

- $$f$$, at the input of the half: identity in the forward pass, all-reduce in the backward pass (the gradient with respect to $$X$$ arrives as partial sums from each GPU's branch);
- $$g$$, at the output of the half: all-reduce in the forward pass, identity in the backward pass.

So each Transformer layer (attention plus MLP) needs **2 all-reduces in the forward pass and 2 in the backward pass**, each of an activation tensor of $$b \cdot s \cdot d$$ numbers ($$b$$ sequences of $$s$$ tokens).

### What gets divided
Weights, gradients and optimizer state of the split matrices are divided by $$t$$, and so are the large intermediate activations inside the MLP and attention (the $$4d$$-wide hidden layer, the per-head scores). But the tensors *between* these parts are not divided: every one of the $$t$$ GPUs keeps a full copy of the token vectors, $$b \cdot s \cdot d$$ numbers, that go into each layer and each LayerNorm. **Sequence parallelism** divides them too. LayerNorm and dropout treat every token separately, so there each GPU needs only $$s/t$$ of the tokens. The all-reduce is then replaced by its two halves. A reduce-scatter adds the partial results and leaves each GPU with the sums for its own tokens. Before the next matrix multiplication, an all-gather gives every GPU all tokens again. Together these two move as many bytes as the all-reduce, so memory is saved without extra communication.

## Why tensor parallelism stays inside a node
Tensor parallelism communicates in every layer, in the forward and the backward pass, and the next operation cannot start until the all-reduce has finished. Is the link fast enough?

**One layer in numbers.** Take a 70B-class width $$d = 8192$$, split over $$t = 8$$ A100s, and one sequence of 4,096 tokens in the forward pass. Each GPU does about $$8.2 \times 10^{11}$$ FLOPs and sends about 0.23 GB in the layer's two all-reduces (both are derived below). Divide the first by the A100's peak of 312 TFLOP/s and the second by the speed of the link:

| | time | compared with compute |
|---|---|---|
| compute at 312 TFLOP/s | 2.6 ms | |
| communication over NVLink, 300 GB/s | 0.8 ms | 0.3× |
| communication over one network link, 25 GB/s | 9.4 ms | 3.6× |

Inside a server the wait is acceptable. Over the network the GPUs would spend most of their time waiting. The rest of this section derives these numbers for any $$d$$ and $$t$$, for $$b \cdot s$$ tokens.

**Compute per GPU.** A layer has about $$12 d^2$$ weights ($$4d^2$$ in attention, $$8d^2$$ in the MLP) and uses 2 FLOPs per weight and token, so it does about $$2 \cdot 12 d^2 = 24 d^2$$ FLOPs per token ([[FLOPs and Memory of a Transformer]]), split over $$t$$ GPUs:

$$
F = \frac{24\, d^2\, bs}{t} .
$$

**Communication per GPU.** There are two all-reduces, each on $$bsd$$ numbers of 2 bytes (bf16). In the ring algorithm a GPU sends $$2\frac{t-1}{t}$$ times the size of the data:

$$
C = 2 \cdot 2 \frac{t-1}{t} \cdot 2bsd = \frac{8\, bsd\, (t-1)}{t} .
$$

**Their ratio** says how many FLOPs a GPU does for each byte it sends:

$$
\frac{F}{C} = \frac{24\, d^2\, bs / t}{8\, bsd\, (t-1)/t} = \frac{3d}{t - 1} .
$$

The batch cancels: more tokens add compute and communication in the same proportion. For $$d = 8192$$ (a 70B-class width) and $$t = 8$$, this is $$3 \cdot 8192 / 7 \approx 3{,}500$$ FLOPs per byte.

Now compare it with the hardware: how many FLOPs can the GPU do in the time in which the link carries one byte? That is the peak FLOP/s divided by the link bandwidth, the same comparison as in the [[Arithmetic Intensity and the Roofline Model|Roofline Model]]. If the layer's ratio is larger, computing takes longer than communicating:

- **NVLink inside an A100 server** (about 300 GB/s in each direction per GPU): $$312 \times 10^{12} / 300 \times 10^9 \approx 1{,}040$$ FLOPs per byte. The layer's 3,500 is well above it, so communication takes $$1{,}040 / 3{,}500 \approx 30\%$$ as long as compute. That is noticeable but acceptable, and part of it can run while the GPU computes.
- **One InfiniBand network link between servers** (200 gigabits per second, 25 GB/s), for a group whose GPUs all sit in different servers: $$312 \times 10^{12} / 25 \times 10^9 \approx 12{,}500$$ FLOPs per byte. Now communication takes about 3.6× longer than compute. A group that fills two servers ($$t = 16$$) does better, because the eight links of each server share the traffic: $$8 \times 25 = 200$$ GB/s, or $$312{,}000 / 200 = 1{,}560$$ FLOPs per byte. But $$3d/(t-1)$$ is then only about 1,640, so communication still takes about as long as compute, against 30% at $$t = 8$$.

Hence the usual rule for servers with 8 GPUs: tensor parallelism over at most $$t = 8$$ GPUs (this $$t$$ is called its degree), all in one server. Note also that $$F/C$$ falls as $$t$$ grows: splitting further makes each GPU's share of the math smaller but not its communication. So joining more GPUs by NVLink raises the limit only a little. A [[NVLink, PCIe and Interconnects#NVLink|GB200 NVL72 rack]] joins 72 GPUs. Each has a peak of about $$2.5 \times 10^{15}$$ FLOP/s and 900 GB/s of NVLink, so it can do about 2,800 FLOPs per byte ($$2.5 \times 10^{15} / 900 \times 10^9$$). For $$d = 8192$$, $$3d/(t-1)$$ is down to that at $$t \approx 10$$, where communication takes as long as compute.

Figure 4 shows the rule in a measurement on servers of 8 GPUs.

<figure class="nb-fig">
<img src="/assets/img/notebook/model-parallelism-tp-scaling.svg" alt="Two bar charts against tensor-parallel degree 2, 4, 8, 16 and 32 for a 3B model. Left: throughput in tokens per second per GPU falls from about 13,900 to 12,400, 10,900, 6,200 and 2,100, with drops of 10.8, 12.2, 42.7 and 65.6 percent marked. Right: the maximum batch size grows from 3 to 8, 12, 16 and 20." width="680" loading="lazy">
<figcaption>Figure 4. Measured tensor-parallel scaling of a 3B model. Left: throughput per GPU drops by about 11–12% per doubling up to t = 8, while the all-reduces stay on NVLink, then by 43% at t = 16 and 66% at t = 32, once they cross the network between servers. Right: the reward is memory, since each GPU holds a smaller share of the weights and activations, so the largest batch that fits grows with t.
<span class="nb-credit">Source: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Tensor Parallelism". Apache-2.0.</span></figcaption>
</figure>

## Pipeline parallelism
The other cut is between layers. Divide the $$L$$ layers of the model into $$p$$ groups of consecutive layers, called **stages**, and give each stage to one GPU. With 32 layers and 4 stages, GPU 0 holds layers 0 to 7, GPU 1 holds layers 8 to 15, and so on. In general, GPU $$k$$ holds layers $$kL/p$$ to $$(k+1)L/p - 1$$. It receives activations from stage $$k-1$$, runs its layers and sends the result to stage $$k+1$$; the backward pass flows the other way. Each GPU sends only to its neighbours (point-to-point), and only once per pass: the $$b \cdot s \cdot d$$ numbers that its last layer puts out. Tensor parallelism sends this much several times in every layer. So stages can sit on different servers.

### The bubble
If the whole batch goes through the stages at once, only one stage works at a time. Each stage waits for the forward pass of the stage before it, and later for the backward pass of the stage after it. With $$p$$ stages each GPU is idle a fraction $$(p-1)/p$$ of the time, three quarters with 4 stages. This idle time is called the **bubble**. To shrink it, split the batch into $$m$$ **micro-batches** and send them through one after another, like cars on an assembly line. While stage 1 works on the first micro-batch, stage 0 already works on the second. In the schedule of GPipe, a system from Google, all forward passes run first, then all backward passes.

<figure class="nb-fig">
<svg viewBox="0 0 640 200" width="640" role="img" aria-label="GPipe schedule with 4 stages and 4 micro-batches; idle bubble at the start and end">
<text class="t" x="10" y="49">GPU 0</text>
<rect class="fm" x="70" y="30" width="546" height="24"/>
<rect class="f1" fill-opacity="0.55" x="70" y="30" width="26" height="24"/><text class="ts tc" x="83.0" y="46">F1</text>
<rect class="f1" fill-opacity="0.55" x="96" y="30" width="26" height="24"/><text class="ts tc" x="109.0" y="46">F2</text>
<rect class="f1" fill-opacity="0.55" x="122" y="30" width="26" height="24"/><text class="ts tc" x="135.0" y="46">F3</text>
<rect class="f1" fill-opacity="0.55" x="148" y="30" width="26" height="24"/><text class="ts tc" x="161.0" y="46">F4</text>
<rect class="f3" fill-opacity="0.5" x="408" y="30" width="52" height="24"/><text class="ts tc" x="434" y="46">B4</text>
<rect class="f3" fill-opacity="0.5" x="460" y="30" width="52" height="24"/><text class="ts tc" x="486" y="46">B3</text>
<rect class="f3" fill-opacity="0.5" x="512" y="30" width="52" height="24"/><text class="ts tc" x="538" y="46">B2</text>
<rect class="f3" fill-opacity="0.5" x="564" y="30" width="52" height="24"/><text class="ts tc" x="590" y="46">B1</text>
<text class="t" x="10" y="79">GPU 1</text>
<rect class="fm" x="70" y="60" width="546" height="24"/>
<rect class="f1" fill-opacity="0.55" x="96" y="60" width="26" height="24"/><text class="ts tc" x="109.0" y="76">F1</text>
<rect class="f1" fill-opacity="0.55" x="122" y="60" width="26" height="24"/><text class="ts tc" x="135.0" y="76">F2</text>
<rect class="f1" fill-opacity="0.55" x="148" y="60" width="26" height="24"/><text class="ts tc" x="161.0" y="76">F3</text>
<rect class="f1" fill-opacity="0.55" x="174" y="60" width="26" height="24"/><text class="ts tc" x="187.0" y="76">F4</text>
<rect class="f3" fill-opacity="0.5" x="356" y="60" width="52" height="24"/><text class="ts tc" x="382" y="76">B4</text>
<rect class="f3" fill-opacity="0.5" x="408" y="60" width="52" height="24"/><text class="ts tc" x="434" y="76">B3</text>
<rect class="f3" fill-opacity="0.5" x="460" y="60" width="52" height="24"/><text class="ts tc" x="486" y="76">B2</text>
<rect class="f3" fill-opacity="0.5" x="512" y="60" width="52" height="24"/><text class="ts tc" x="538" y="76">B1</text>
<text class="t" x="10" y="109">GPU 2</text>
<rect class="fm" x="70" y="90" width="546" height="24"/>
<rect class="f1" fill-opacity="0.55" x="122" y="90" width="26" height="24"/><text class="ts tc" x="135.0" y="106">F1</text>
<rect class="f1" fill-opacity="0.55" x="148" y="90" width="26" height="24"/><text class="ts tc" x="161.0" y="106">F2</text>
<rect class="f1" fill-opacity="0.55" x="174" y="90" width="26" height="24"/><text class="ts tc" x="187.0" y="106">F3</text>
<rect class="f1" fill-opacity="0.55" x="200" y="90" width="26" height="24"/><text class="ts tc" x="213.0" y="106">F4</text>
<rect class="f3" fill-opacity="0.5" x="304" y="90" width="52" height="24"/><text class="ts tc" x="330" y="106">B4</text>
<rect class="f3" fill-opacity="0.5" x="356" y="90" width="52" height="24"/><text class="ts tc" x="382" y="106">B3</text>
<rect class="f3" fill-opacity="0.5" x="408" y="90" width="52" height="24"/><text class="ts tc" x="434" y="106">B2</text>
<rect class="f3" fill-opacity="0.5" x="460" y="90" width="52" height="24"/><text class="ts tc" x="486" y="106">B1</text>
<text class="t" x="10" y="139">GPU 3</text>
<rect class="fm" x="70" y="120" width="546" height="24"/>
<rect class="f1" fill-opacity="0.55" x="148" y="120" width="26" height="24"/><text class="ts tc" x="161.0" y="136">F1</text>
<rect class="f1" fill-opacity="0.55" x="174" y="120" width="26" height="24"/><text class="ts tc" x="187.0" y="136">F2</text>
<rect class="f1" fill-opacity="0.55" x="200" y="120" width="26" height="24"/><text class="ts tc" x="213.0" y="136">F3</text>
<rect class="f1" fill-opacity="0.55" x="226" y="120" width="26" height="24"/><text class="ts tc" x="239.0" y="136">F4</text>
<rect class="f3" fill-opacity="0.5" x="252" y="120" width="52" height="24"/><text class="ts tc" x="278" y="136">B4</text>
<rect class="f3" fill-opacity="0.5" x="304" y="120" width="52" height="24"/><text class="ts tc" x="330" y="136">B3</text>
<rect class="f3" fill-opacity="0.5" x="356" y="120" width="52" height="24"/><text class="ts tc" x="382" y="136">B2</text>
<rect class="f3" fill-opacity="0.5" x="408" y="120" width="52" height="24"/><text class="ts tc" x="434" y="136">B1</text>
<rect class="ax thin" x="70" y="30" width="546" height="114"/>
<line class="ax" x1="70" y1="156" x2="616" y2="156"/>
<text class="ts" x="70" y="172">time →  (forward = 1 unit, backward = 2 units)</text>
<text class="ts" x="616" y="172" text-anchor="end">grey = idle (bubble): 3 of 7 slots per GPU</text>
<text class="ts" x="70" y="18">blue: forward of micro-batch j · green: backward</text>
</svg>
<figcaption>Figure 5. A GPipe schedule with p = 4 stages and m = 4 micro-batches. A slot is the time one stage needs for one micro-batch. Stage k starts k slots late, and in the backward half the work reaches stage 0 last, so each GPU is idle (grey) for 3 of the 7 micro-batch slots: the bubble fraction (p − 1)/(m + p − 1).</figcaption>
</figure>

**Counting the bubble.** Look at the forward half of Figure 5, with 4 stages and 4 micro-batches. The first micro-batch reaches the last stage after 3 slots. The last stage then needs 4 more slots, one per micro-batch, so the forward passes take $$3 + 4 = 7$$ slots. Each stage works in 4 of them and is idle in 3. The backward half looks the same, mirrored, so every GPU is idle $$3/7 \approx 43\%$$ of the time.

**In general,** let one micro-batch take $$t_f$$ for the forward pass and $$t_b$$ for the backward pass on one stage. The first micro-batch reaches the last stage after $$(p-1)t_f$$; the last stage then needs $$m\,t_f$$ for its forwards. The backward pass mirrors this. Total time for one batch:

$$
T = (m + p - 1)(t_f + t_b) .
$$

Each GPU is busy for $$m(t_f + t_b)$$ of it. The idle fraction is

$$
\frac{T - m(t_f + t_b)}{T} = \frac{(p - 1)(t_f + t_b)}{(m + p - 1)(t_f + t_b)} = \frac{p - 1}{m + p - 1} .
$$

With $$p = 4$$: $$m = 4$$ gives $$3/7 \approx 43\%$$ idle, $$m = 8$$ gives $$3/11 \approx 27\%$$, $$m = 32$$ gives $$3/35 \approx 8.6\%$$. A small bubble needs many micro-batches. Each has at least one sequence, so pipeline parallelism needs a large batch per step.

### The 1F1B schedule
GPipe has a memory problem: a stage must keep the activations of all $$m$$ micro-batches until their backward passes, and $$m$$ is large by design. With $$m = 32$$ the first stage holds the activations of 32 micro-batches at once.

The **1F1B** schedule (one forward, one backward) starts each micro-batch's backward pass as soon as possible, which frees its activations early. After a warm-up of at most $$p$$ forwards, each stage alternates one forward and one backward. The bubble is the same $$(p-1)/(m+p-1)$$, but a stage never holds more than about $$p$$ micro-batches of activations instead of $$m$$: 4 instead of 32 for $$p = 4$$.

**Interleaved** schedules shrink the bubble itself. Each GPU holds $$v$$ smaller groups of layers that are not next to each other. With 32 layers, 4 GPUs and $$v = 2$$, GPU 0 holds layers 0 to 3 and 16 to 19. A micro-batch now spends half as long on each GPU before it moves on, so the last GPU starts earlier. In general the bubble is divided by about $$v$$, and the GPUs send $$v$$ times as many messages.

**Zero-bubble** schedules (Qi et al., [arXiv 2401.10241](https://arxiv.org/abs/2401.10241)) fill the idle slots instead. They split each backward pass in two: the gradient with respect to the stage's input, which the previous stage is waiting for, and the gradient with respect to its weights, which nobody needs before the optimizer step. The second part can run in a slot that would otherwise be idle. With the memory of 1F1B this cuts the bubble to about a third; with about twice that memory it nearly disappears. DualPipe, the schedule used to train the open model DeepSeek-V3, splits the backward pass in the same way.

<figure class="nb-fig">
<img src="/assets/img/notebook/model-parallelism-1f1b-interleaved.png" alt="Two pipeline timelines on 4 GPUs, with numbered forward (teal) and backward (pink) blocks and grey idle blocks. Top: 1F1B, where each GPU does a few forwards and then alternates one forward and one backward. Bottom: interleaved 1F1B, where forwards and backwards for the first and last layers of each GPU are shown in four shades and the blocks are half as long." width="680" loading="lazy">
<figcaption>Figure 6. Pipeline schedules on 4 GPUs; numbers are micro-batch IDs, grey is idle time. Top: 1F1B. After a warm-up of a few forwards, each GPU alternates one forward and one backward, so only a few micro-batches have activations in flight at once. Bottom: interleaved 1F1B with v = 2. Each GPU holds two chunks of layers (dark: its first chunk, light: its second), so every block is half as long and the warm-up and drain take less time.
<span class="nb-credit">Source: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Pipeline Parallelism". Apache-2.0.</span></figcaption>
</figure>

The stages should also take equally long, because the slowest one sets the pace for all. The first stage has the embedding as extra work, and the last has the output layer, which computes a score for every token of the vocabulary. So these two stages are often given fewer layers.

## 3D parallelism
Large runs combine all three, each placed on the link it can tolerate:

- **Tensor parallelism** (degree $$t$$, usually up to 8) inside a server, over NVLink, because it communicates in every layer.
- **Pipeline parallelism** (degree $$p$$) across servers, because it only sends activations between neighbouring stages.
- **Data parallelism** (degree $$r$$, often with ZeRO-1, which spreads the optimizer state) between the groups of $$t \cdot p$$ GPUs that each hold one copy of the model. It can use the slowest links, because it communicates once per step and the all-reduce runs during the backward pass.

The total number of GPUs is $$t \cdot p \cdot r$$. For very long sequences a fourth dimension, **context parallelism**, splits the sequence itself across GPUs, passing blocks of keys and values around so each GPU attends to the whole context; mixture-of-experts models, in which each token uses only a few of many small MLPs (experts), add **expert parallelism**. The experts sit on different GPUs, and an all-to-all, in which every GPU sends different data to every other, brings each token to its experts.

### A 70B model on 512 GPUs
Take a 70B model with 80 layers. Its bf16 weights are $$70 \times 10^9 \times 2 = 140$$ GB, and its mixed-precision Adam state is $$16 \times 70 = 1{,}120$$ GB.

1. **Tensor parallelism $$t = 8$$** inside each 8-GPU server: each GPU holds $$140 / 8 = 17.5$$ GB of weights. Enough to *serve* the model in bf16 on one server, with the remainder for the [[KV Cache]]. For training, the state is still $$1{,}120 / 8 = 140$$ GB per GPU: too much.
2. **Pipeline parallelism $$p = 4$$**, 20 layers per stage: now 32 GPUs share one copy, $$140 / 32 \approx 4.4$$ GB of weights and $$1{,}120 / 32 = 35$$ GB of training state per GPU.
3. **Data parallelism $$r = 16$$ with ZeRO-1** over the 16 copies: the 12 bytes per parameter of optimizer state are divided by another 16. With $$N = 70 \times 10^9$$ parameters, each GPU holds: weights and gradients $$4N / 32 = 8.75$$ GB, optimizer $$12N / (32 \cdot 16) \approx 1.6$$ GB, about 10.4 GB in total, leaving most of the 80 GB for activations of the micro-batches in flight.

That is $$8 \times 4 \times 16 = 512$$ GPUs. Every choice is a trade: with a smaller $$t$$ each GPU would have to hold more of the weights and activations; a larger $$p$$ would need more micro-batches to hide the bubble; a larger $$r$$ grows the global batch.

<figure class="nb-fig">
<div class="nb-widget" data-widget="parallelism" data-config='{"params_b":70,"gpus":8,"strategy":"tp"}'></div>
<figcaption>Try it: a 70B model split 8 ways with tensor parallelism still holds 140 GB of training state per GPU, so real runs combine it with pipeline stages and ZeRO across nodes. Compare tensor and pipeline parallelism: both divide the weights, but tensor parallelism also splits activations, while a pipeline stage keeps the activations of several micro-batches at the same time.</figcaption>
</figure>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A pipeline has $$p = 8$$ stages. What fraction of the time is each GPU idle with $$m = 16$$ micro-batches per batch, and with $$m = 64$$?</summary>

The bubble fraction is $$(p - 1)/(m + p - 1)$$: $$7/23 \approx 30\%$$ with 16 micro-batches and $$7/71 \approx 10\%$$ with 64. Deeper pipelines need proportionally more micro-batches, which ties them to a large global batch ([The bubble](#the-bubble)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In a tensor-parallel MLP, why is the first matrix split by columns and the second by rows, rather than the other way round?</summary>

A column split of $$A$$ gives each GPU whole columns of $$XA$$, and GELU acts elementwise, so each GPU applies it to its own slice with no communication; that column-split output is exactly the input a row split of $$B$$ needs, so one all-reduce at the end suffices. Splitting $$A$$ by rows would leave partial sums, and $$\mathrm{GELU}$$ of a sum is not the sum of the GELUs, so a second all-reduce would be needed before the nonlinearity ([The MLP](#splitting-the-mlp)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">For a 7B-class width $$d = 4096$$ with $$t = 8$$ on an A100 server (about 1,040 FLOPs per byte of NVLink), how long does tensor-parallel communication take relative to compute?</summary>

The layer's ratio is $$3d/(t - 1) = 3 \cdot 4096 / 7 \approx 1{,}760$$ FLOPs per byte communicated, so communication takes about $$1{,}040 / 1{,}760 \approx 0.6$$ times as long as compute, twice the share of a 70B-class width. Narrow models gain less from tensor parallelism, because the FLOPs per byte, $$3d/(t-1)$$, grow with the width $$d$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A team runs out of memory at $$t = 8$$ and raises tensor parallelism to $$t = 16$$ across two 8-GPU servers. What should they expect?</summary>

A sharp loss of throughput. The all-reduces in every layer now cross the network between servers, about 12× slower per GPU than NVLink, and the FLOPs done per byte sent, $$F/C = 3d/(t-1)$$, also fall as $$t$$ grows; the measurement in Figure 4 loses 43% per GPU at $$t = 16$$. Pipeline stages across servers, or ZeRO for the state, are the usual way to gain memory instead ([Why tensor parallelism stays inside a node](#why-tensor-parallelism-stays-inside-a-node)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A pipeline with $$p = 4$$ stages streams $$m = 32$$ micro-batches. How many micro-batches of activations does a stage hold at the peak under GPipe and under 1F1B?</summary>

GPipe runs all forwards before any backward, so the first stage holds all 32. 1F1B starts each backward as soon as possible and holds at most about $$p = 4$$, eight times less, with the same bubble of $$3/35 \approx 8.6\%$$.

</details>

## Learn more
- [Megatron-LM paper (Shoeybi et al.)](https://arxiv.org/abs/1909.08053): intra-layer (tensor) parallelism of Transformer MLP and attention blocks, with the f and g operators.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the tensor, sequence, context and pipeline parallelism sections, and how to combine them.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): sharded matrix multiplication and the cost of each parallelism strategy.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the parallelism lectures, which compare data, tensor and pipeline parallelism on real hardware.
