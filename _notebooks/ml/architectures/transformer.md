---
title: Transformer
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 6
tags: [deep-learning, nlp]
---
> **Why it matters.** The Transformer is the architecture behind GPT, BERT, vision transformers and most modern diffusion models. It is a simple stack of identical blocks, each combining [[Attention]] with a small MLP, and it processes all tokens of a sequence in parallel, which makes it fast on GPUs and lets it scale to billions of parameters.

**Builds on:** [[Embeddings]] · [[Attention]] · [[Positional Encoding]] · [[MLP]] · [[Layer Normalization]] · [[Residual Connections]] · [[Backpropagation]]<br>**Leads to:** [[Language Models]] · [[Vision Transformer]] · [[Diffusion Models]] · [[Mixture of Experts]] · [[State-Space Models]] · [[FLOPs and Memory of a Transformer]]
{: .nb-path}

## Communicate, then compute
Each token starts as a vector (its [[Embedding]] plus its position) and travels up a stack of blocks. Every block does two things:

1. **Communicate.** Multi-head self-attention lets each token gather information from the other tokens ("which noun does *it* refer to?").
2. **Compute.** An MLP then processes each token *on its own*, turning the gathered information into new features.

Both steps are wrapped in a **[[Residual Connections|residual connection]]**: a block does not overwrite the token's vector, it *adds* an update to it. Think of a shared notepad per token (the "residual stream") that every layer reads from and writes a little more on. Residuals give gradients a direct path from the loss to the first layer, which is what makes stacks of 12, 48 or 100+ blocks trainable.

## One block, written out
One block of the original (post-norm) Transformer maps token vectors $$X \in \mathbb{R}^{n \times d}$$ to new ones of the same shape:

$$
A = \mathrm{LN}\big(X + \mathrm{MHA}(X)\big), \qquad Y = \mathrm{LN}\big(A + \mathrm{MLP}(A)\big) .
$$

- $$\mathrm{MHA}$$: multi-head self-attention, $$h$$ heads of width $$d/h$$, followed by an output projection $$W_O$$ (see [[Attention]]).
- $$\mathrm{MLP}(z) = W_2 \, \phi(W_1 z + b_1) + b_2$$, applied to every token separately, with hidden width $$d_{ff} = 4d$$ and $$\phi$$ = ReLU or GELU (see [[Activation Functions]]).
- $$\mathrm{LN}$$: [[Layer Normalization]], which rescales each token vector to mean 0 and variance 1 over its $$d$$ features, then applies a learned scale $$\gamma$$ and shift $$\beta$$.

<figure class="nb-fig">
<svg viewBox="0 0 460 492" width="460" role="img" aria-label="Transformer block: self-attention, add and norm, feed-forward MLP, add and norm, with residual connections, repeated N times">
<rect class="cm dash" x="60" y="96" width="340" height="308" rx="10"/>
<text class="tb" x="408" y="254">× N</text>
<rect class="fm" x="125.0" y="40" width="210" height="34" rx="6"/><rect class="ax" x="125.0" y="40" width="210" height="34" rx="6"/><text class="t tc" x="230" y="62.0">Linear + Softmax</text>
<rect class="fm" x="125.0" y="112" width="210" height="34" rx="6"/><rect class="ax" x="125.0" y="112" width="210" height="34" rx="6"/><text class="t tc" x="230" y="134.0">Add &amp; LayerNorm</text>
<rect class="fm" x="125.0" y="176" width="210" height="34" rx="6"/><rect class="c2" x="125.0" y="176" width="210" height="34" rx="6"/><text class="t tc" x="230" y="198.0">Feed-forward MLP</text>
<rect class="fm" x="125.0" y="246" width="210" height="34" rx="6"/><rect class="ax" x="125.0" y="246" width="210" height="34" rx="6"/><text class="t tc" x="230" y="268.0">Add &amp; LayerNorm</text>
<rect class="fm" x="125.0" y="310" width="210" height="34" rx="6"/><rect class="c1" x="125.0" y="310" width="210" height="34" rx="6"/><text class="t tc" x="230" y="332.0">Multi-head self-attention</text>
<rect class="fm" x="125.0" y="416" width="210" height="34" rx="6"/><rect class="ax" x="125.0" y="416" width="210" height="34" rx="6"/><text class="t tc" x="230" y="438.0">Token embedding + position</text>
<text class="ts tc" x="230" y="482">input tokens: “the cat sat”</text>
<text class="ts tc" x="230" y="24">next-token probabilities</text>
<line class="ax" x1="230" y1="470" x2="230" y2="457"/><polygon class="ax fm" points="230,450 226,458 234,458"/>
<line class="ax" x1="230" y1="112" x2="230" y2="81"/><polygon class="ax fm" points="230,74 226,82 234,82"/>
<line class="ax" x1="230" y1="176" x2="230" y2="153"/><polygon class="ax fm" points="230,146 226,154 234,154"/>
<line class="ax" x1="230" y1="246" x2="230" y2="217"/><polygon class="ax fm" points="230,210 226,218 234,218"/>
<line class="ax" x1="230" y1="310" x2="230" y2="287"/><polygon class="ax fm" points="230,280 226,288 234,288"/>
<line class="ax" x1="230" y1="40" x2="230" y2="37"/><polygon class="ax fm" points="230,30 226,38 234,38"/>
<line class="ax" x1="230" y1="416" x2="230" y2="374"/>
<line class="ax" x1="170" y1="374" x2="290" y2="374"/>
<line class="ax" x1="170" y1="374" x2="170" y2="351"/><polygon class="ax fm" points="170,344 166,352 174,352"/>
<text class="ts" x="175" y="366">Q</text>
<line class="ax" x1="230" y1="374" x2="230" y2="351"/><polygon class="ax fm" points="230,344 226,352 234,352"/>
<text class="ts" x="235" y="366">K</text>
<line class="ax" x1="290" y1="374" x2="290" y2="351"/><polygon class="ax fm" points="290,344 286,352 294,352"/>
<text class="ts" x="295" y="366">V</text>
<path class="c3" d="M230,394 L96,394 L96,263.0 L124.0,263.0"/>
<polygon class="f3" points="125.0,263.0 117.0,259.0 117.0,267.0"/>
<path class="c3" d="M230,234 L96,234 L96,129.0 L124.0,129.0"/>
<polygon class="f3" points="125.0,129.0 117.0,125.0 117.0,133.0"/>
<text class="ts" x="66" y="350.0" transform="rotate(-90 78 350.0)">residual</text>
<text class="ts" x="66" y="209.0" transform="rotate(-90 78 209.0)">residual</text>
</svg>
<figcaption>Figure 1. A (post-norm) Transformer block, repeated N times inside the dashed box. The same token vectors feed the queries, keys and values of self-attention; the green residual paths add each sublayer's input to its output before LayerNorm. A decoder-only language model puts a linear layer and softmax on top.</figcaption>
</figure>

**LayerNorm by hand.** One token vector $$x = (1, 2, 3, 6)$$ (with $$\gamma = 1$$, $$\beta = 0$$, $$\epsilon \approx 0$$): mean $$\mu = 12/4 = 3$$; variance $$\sigma^2 = (4 + 1 + 0 + 9)/4 = 3.5$$; $$\sigma = 1.871$$. Output $$(x - \mu)/\sigma = (-1.069, -0.535, 0, 1.604)$$, which has mean 0 and variance 1 whatever the scale of $$x$$.

## The residual stream
Write the block in its residual form, one sublayer at a time. Let $$x_\ell$$ be a token's vector after $$\ell$$ sublayers (attention and MLP each count as one), and $$f_\ell$$ the $$\ell$$-th sublayer. Each sublayer *adds* to the vector:

$$
x_\ell = x_{\ell-1} + f_\ell(x_{\ell-1}) .
$$

Unroll it from the embedding $$x_0$$ to the top:

$$
x_L = x_0 + f_1(x_0) + f_2(x_1) + \cdots + f_L(x_{L-1}) .
$$

The final vector is the embedding plus the sum of every sublayer's contribution. This "residual stream" view explains a lot:

- **A shared bus.** Any sublayer can read what any earlier one wrote, without it being rewritten by the layers in between. Attention heads move information *between* the streams of different tokens; MLPs transform information *within* one stream.
- **A direct gradient path.** Differentiating the sum, $$\partial x_L / \partial x_\ell$$ is the identity plus terms through later sublayers, so the loss gradient reaches every layer undiminished through the identity (the residual case in [[Backpropagation]]).
- **Small edits.** Each sublayer makes an incremental change to a vector it does not own; removing one middle layer of a trained model often hurts less than you would expect.
- **A fixed width.** All layers share the same $$d$$-dimensional stream. The model width $$d$$ is the bottleneck through which every layer communicates.

## Pre-norm, post-norm and RMSNorm
Where the LayerNorm sits decides whether the identity path is really clean.

**Post-norm** (the original, Figure 1) puts LN *on* the residual path: $$x \leftarrow \mathrm{LN}(x + f(x))$$. The stream is renormalized after every sublayer, so the gradient travelling down the residual path passes through $$2N$$ LayerNorm Jacobians. In practice post-norm stacks are fragile: at initialization the gradients near the output are large, and deep models often diverge unless the learning rate is warmed up slowly.

**Pre-norm** (GPT-2 and most LLMs since) normalizes only the *copy* that a sublayer reads, and adds the result to an un-normalized stream:

$$
X \leftarrow X + \mathrm{MHA}(\mathrm{LN}(X)), \qquad X \leftarrow X + \mathrm{MLP}(\mathrm{LN}(X)) .
$$

Now the stream is exactly the sum of the previous section, and the identity path runs through all the blocks without meeting a normalization; deep pre-norm stacks train stably. Two side effects: the stream's norm grows with depth (it is a sum of updates), so each later update is relatively smaller, and a **final LayerNorm** is needed before the output layer.

**Normalizing the output.** A norm can also sit on the *output* of the sublayer, still inside the branch: $$x \leftarrow x + \mathrm{Norm}(f(x))$$. [OLMo 2](https://arxiv.org/abs/2501.00656) uses this instead of the input norm; [Gemma 2](https://arxiv.org/abs/2408.00118) uses both, $$x \leftarrow x + \mathrm{Norm}(f(\mathrm{Norm}(x)))$$. The stream stays a plain sum, and the norm fixes the size of each update, which helps stability in large runs. This is sometimes called "post-norm" too, so look at where the norm sits: on the residual path, as in Figure 1, or inside the branch.

**RMSNorm** drops the mean subtraction and the shift $$\beta$$:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} .
$$

It is slightly cheaper and works as well in practice; Llama and most recent LLMs use it. For the vector above, $$\sqrt{(1 + 4 + 9 + 36)/4} = \sqrt{12.5} = 3.536$$ and the output is $$(0.283, 0.566, 0.849, 1.697)$$: rescaled, but not centred.

## The MLP: width 4d, GELU and SwiGLU
The attention sublayer mixes tokens; the MLP is where each token's features are actually transformed, and it holds most of the parameters. A useful picture: in $$W_2\,\phi(W_1 z)$$, each of the $$d_{ff}$$ rows of $$W_1$$ is a pattern detector ("key") applied to the token, and when detector $$j$$ fires, column $$j$$ of $$W_2$$ (a "value") is added to the residual stream. The original width $$d_{ff} = 4d$$ (2,048 for $$d = 512$$) is a convention that works well, not a law. GPT-2 and BERT use GELU, a smooth version of ReLU.

Most current LLMs (Llama, PaLM and many others) use a **gated** MLP, SwiGLU:

$$
\mathrm{MLP}(z) = W_2 \big( \mathrm{SiLU}(W_1 z) \odot W_3 z \big), \qquad \mathrm{SiLU}(u) = u \, \sigma(u) .
$$

The branch $$\mathrm{SiLU}(W_1 z)$$ acts as a gate that decides, per hidden unit, how much of the linear branch $$W_3 z$$ passes through. At equal parameter count it gives a lower loss than a plain ReLU or GELU MLP. It has *three* matrices instead of two, so to keep the parameter count of the $$4d$$ MLP ($$2 \cdot d \cdot 4d = 8d^2$$) the hidden width shrinks:

$$
3 \, d \, d_{ff} = 8 d^2 \quad \Rightarrow \quad d_{ff} = \tfrac{8}{3} d .
$$

Llama 2 7B has $$d = 4096$$, so $$\tfrac83 d \approx 10{,}923$$, rounded up to $$d_{ff} = 11{,}008 = 43 \times 256$$ for efficient matrix shapes.

A modern (Llama-style) block thus combines everything: pre-RMSNorm, attention with [[Positional Encoding|RoPE]] on the queries and keys and grouped-query [[Attention|key/value sharing]], a SwiGLU MLP, and no bias vectors. The largest recent open models mostly keep this skeleton and change two parts. The MLP becomes a [[Mixture of Experts]]: many MLPs, of which each token uses only a few. And most layers replace full attention by a cheaper variant (see [[Attention#The quadratic cost|The quadratic cost]]).

## From blocks to a model
Token embeddings plus [[Positional Encoding]] → $$N$$ blocks → final LayerNorm → a linear layer to vocabulary size → [[Softmax]]. Three families use the same block:

- **Decoder-only** (GPT, Llama): causal mask, trained to predict the next token; this is the standard [[Language Model]]. The mask is essential: without it a decoder can "predict" the next token by looking at it, the training loss looks great, and generation is garbage.
- **Encoder-only** (BERT, ViT): no mask, every token sees every other; used for classification and representations. The [[Vision Transformer]] treats a picture as a sequence of patch [[Embeddings]] (an alternative to [[CNN|CNNs]]), and [[Diffusion Models]] increasingly use Transformer backbones on image patches.
- **Encoder–decoder** (the original 2017 model, T5): the decoder adds a cross-attention sublayer whose keys and values come from the encoder output; used for translation.

Figure 2 is the original encoder–decoder as drawn in the 2017 paper.

<figure class="nb-fig">
<img src="/assets/img/notebook/transformer-original-architecture.png" alt="The Transformer architecture diagram from the original paper. Left column, the encoder: inputs go through an input embedding, a positional encoding (a sine-wave symbol) is added, then a grey box repeated N times holds Multi-Head Attention and Feed Forward, each followed by Add & Norm with a residual arrow around it. Right column, the decoder: outputs shifted right go through an output embedding plus positional encoding, then a grey box repeated N times holds Masked Multi-Head Attention, a Multi-Head Attention that also receives the encoder output, and Feed Forward, each with Add & Norm. On top: Linear, Softmax and Output Probabilities." width="380" loading="lazy">
<figcaption>Figure 2. The original Transformer. Left: the encoder, N = 6 identical blocks of multi-head self-attention and a feed-forward MLP, each sublayer followed by Add &amp; Norm (post-norm, as in Figure 1). Right: the decoder, whose blocks have a masked self-attention sublayer and a cross-attention sublayer that takes its keys and values from the encoder output. Sinusoidal positional encodings are added to both embeddings, and a linear layer and softmax give the next-token probabilities. A decoder-only model keeps the right column without its cross-attention sublayer.
<span class="nb-credit">Source: Vaswani et al. (2017), <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, Fig. 1.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="attention" data-config='{"tokens":["the","cat","sat","on","the","mat"],"causal":true}'></div>
<figcaption>Try it: attention weights inside a decoder-only model. With the causal mask on, each row (a query token) only spreads its weight over itself and earlier tokens, so the model cannot peek at the token it must predict. Switch the mask off to get the encoder-only (BERT-style) pattern, where every token sees every other.</figcaption>
</figure>

Training is plain cross-entropy with [[Adam|AdamW]] (several of the largest recent models use [[Adam#Muon: rescaling a whole matrix|Muon]] instead) and a warm-up then decaying learning rate; gradients come from [[Backpropagation]] through the whole stack. At scale it relies on [[Mixed-Precision Training]] and [[Data Parallelism]] over many [[How a GPU Works|GPUs]].

<figure class="nb-fig">
<img src="/assets/img/notebook/transformer-decoder-model.png" alt="Diagram of a decoder-only Transformer during training. Left, the tokens start, It, takes, great, courage, to, let are mapped to word embeddings. Middle, a gray block with masked self-attention and an MLP, each with a residual addition, repeated K times. Right, each position goes through a linear and softmax layer to a probability vector over the vocabulary (a, aardvark, abacus, ..., zero, zeta), whose target is the next word: It, takes, great, courage, to, let, yourself." width="680" loading="lazy">
<figcaption>Figure 3. A decoder-only model in training. The targets are the input shifted by one: position t sees tokens up to t through masked self-attention, and its linear + softmax output must give high probability to token t + 1 (right). All positions are trained at once, so one sequence of n tokens yields n next-token predictions; each of the K stacked blocks is a block like the one in Figure 1.
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 12.12. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Counting parameters: 12d² per layer
Ignore biases and norms (they are $$O(d)$$). Attention has four $$d \times d$$ projections, $$4d^2$$; the MLP has two $$d \times 4d$$ matrices, $$8d^2$$. So one block has about $$12 d^2$$ parameters, and a model with $$N$$ blocks and vocabulary $$V$$ has about

$$
12 N d^2 + V d .
$$

Exact counts for one block of the original base model, $$d = 512$$, $$d_{ff} = 2048$$:

| part | formula | parameters |
|---|---|---|
| attention: $$W_Q, W_K, W_V, W_O$$ + biases | $$4(d^2 + d)$$ | 1,050,624 |
| MLP: $$W_1, b_1, W_2, b_2$$ | $$2 d \, d_{ff} + d_{ff} + d$$ | 2,099,712 |
| two LayerNorms ($$\gamma, \beta$$ each) | $$2 \cdot 2d$$ | 2,048 |
| **block total** | | **3,152,384** |

The rule gives $$12 \cdot 512^2 = 3{,}145{,}728$$, 0.2% less. The MLP holds about two thirds of the block, and the count does not depend on the sequence length $$n$$ (only compute does: attention compute and memory grow as $$n^2$$). The base model's 6 encoder layers contain $$6 \times 3{,}152{,}384 \approx 18.9$$ million parameters.

**GPT-2 small** ($$d = 768$$, $$d_{ff} = 3072$$, 12 blocks, vocabulary 50,257, context 1,024): the same formula gives 7,087,872 per block and 85,054,464 for 12 blocks. Add 38,597,376 token embeddings, 786,432 learned position embeddings and 1,536 for the final LayerNorm: **124,439,808**, the "124M" model (the output layer reuses the token embedding matrix, so it adds nothing). The rule $$12 N d^2 + V d$$ gives 123.5M.

**Llama 2 7B** (a modern block: $$d = 4096$$, 32 blocks, SwiGLU with $$d_{ff} = 11{,}008$$, RMSNorm, no biases, vocabulary 32,000, separate input and output matrices):

- attention: $$4 \cdot 4096^2 = 67{,}108{,}864$$
- SwiGLU MLP: $$3 \cdot 4096 \cdot 11{,}008 = 135{,}266{,}304$$
- two RMSNorms: $$2 \cdot 4096 = 8{,}192$$
- block: 202,383,360; times 32 blocks: 6,476,267,520
- input embeddings and output layer: $$2 \cdot 32{,}000 \cdot 4096 = 262{,}144{,}000$$; final norm 4,096

Total **6,738,415,616**, the "7B" model. The rule gives $$12 \cdot 32 \cdot 4096^2 + 2 V d \approx 6.70$$B, 0.5% less. [[FLOPs and Memory of a Transformer]] turns such counts into training cost (about 6 FLOPs per parameter per token), and [[FlashAttention]] and the [[KV Cache]] make the attention part fast in training and generation.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Estimate the parameter count of a Transformer with $$N = 24$$ blocks, $$d = 1024$$, a $$4d$$ MLP and a tied vocabulary of 50,000 tokens.</summary>

Blocks: $$12 N d^2 = 12 \cdot 24 \cdot 1024^2 = 301{,}989{,}888$$, about 302M. Embeddings: $$V d = 50{,}000 \cdot 1024 = 51.2$$M. Total about 353M parameters, ignoring biases and norms.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a deep pre-norm Transformer train more stably than the same model in post-norm?</summary>

In pre-norm, LayerNorm is applied only to the copy each sublayer reads, so the residual stream is a plain sum and the gradient passes through every block along the identity, with no normalization in between. Post-norm puts a LayerNorm on the residual path after every sublayer, so the gradient passes through $$2N$$ normalization Jacobians, and deep stacks often diverge without careful warm-up (see [Pre-norm, post-norm and RMSNorm](#pre-norm-post-norm-and-rmsnorm)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A decoder-only model trained without a causal mask reaches a remarkably low training loss. Why is that bad news?</summary>

Without the mask, position $$t$$ can attend to token $$t + 1$$, the very token it must predict, so it learns to copy it. At generation time that token does not exist yet, and the output is garbage.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You double a model's context length from 4,096 to 8,192 tokens. How do its parameter count and its attention cost change?</summary>

With RoPE or sinusoidal positions the parameter count does not change at all; a learned position table would add $$d$$ parameters per new position. Attention compute and the size of the score matrix grow with $$n^2$$, so that part costs about four times as much.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Suppose you delete every attention sublayer from a trained decoder-only model and keep the MLPs. What can it still use to predict the next token?</summary>

Only the current token itself (plus its position, if positions are added to the input). The MLP processes each token on its own, and attention is the only place where information moves between tokens, so the model loses all context and can at best guess the next token from the current one.

</details>

## Learn more
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): the whole post, the best first read.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): the original paper interleaved with a complete PyTorch implementation.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): "Let's build GPT: from scratch, in code, spelled out".
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the lectures on self-attention, Transformers and pretraining.
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): ch. 12 (Transformers); [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/) to build and train one yourself.
