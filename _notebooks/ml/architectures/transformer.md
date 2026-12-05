---
title: Transformer
status: leaf
updated: 2026-12-05
order: 6
tags: [deep-learning, nlp]
---
> **Why it matters.** The Transformer is the architecture behind GPT, BERT, vision transformers and most modern diffusion models. It is a simple stack of identical blocks, each combining [[Attention]] with a small MLP, and it processes all tokens of a sequence in parallel, which makes it fast on GPUs and lets it scale to billions of parameters.

**Builds on:** [[Embeddings]] · [[Attention]] · [[Positional Encoding]] · [[MLP]] · [[Layer Normalization]] · [[Residual Connections]] · [[Backpropagation]]<br>**Leads to:** [[Language Models]] · [[Vision Transformer]] · [[Diffusion Models]] · [[FLOPs and Memory of a Transformer]]
{: .nb-path}

## Intuition
Each token starts as a vector (its [[Embedding]] plus its position) and travels up a stack of blocks. Every block does two things:

1. **Communicate.** Multi-head self-attention lets each token gather information from the other tokens ("which noun does *it* refer to?").
2. **Compute.** An MLP then processes each token *on its own*, turning the gathered information into new features.

Both steps are wrapped in a **[[Residual Connections|residual connection]]**: a block does not overwrite the token's vector, it *adds* an update to it. Think of a shared notepad per token (the "residual stream") that every layer reads from and writes a little more on. Residuals give gradients a direct path from the loss to the first layer, which is what makes stacks of 12, 48 or 100+ blocks trainable.

## The idea
One block of the original (post-norm) Transformer maps token vectors $$X \in \mathbb{R}^{n \times d}$$ to new ones of the same shape:

$$
A = \mathrm{LN}\big(X + \mathrm{MHA}(X)\big), \qquad Y = \mathrm{LN}\big(A + \mathrm{MLP}(A)\big) .
$$

- $$\mathrm{MHA}$$: multi-head self-attention, $$h$$ heads of width $$d/h$$, followed by an output projection $$W_O$$ (see [[Attention]]).
- $$\mathrm{MLP}(z) = W_2 \, \phi(W_1 z + b_1) + b_2$$, applied to every token separately, with hidden width $$d_{ff} = 4d$$ and $$\phi$$ = ReLU or GELU (see [[Activation Functions]]).
- $$\mathrm{LN}$$: [[Layer Normalization]], which rescales each token vector to mean 0 and variance 1 over its $$d$$ features, then applies a learned scale $$\gamma$$ and shift $$\beta$$.

Most models since GPT-2 use the **pre-norm** variant, which normalises *before* each sublayer and leaves the residual path untouched; it trains more stably for deep stacks:

$$
X \leftarrow X + \mathrm{MHA}(\mathrm{LN}(X)), \qquad X \leftarrow X + \mathrm{MLP}(\mathrm{LN}(X)) .
$$

**The whole model.** Token embeddings plus [[Positional Encoding]] → $$N$$ blocks → final LayerNorm → a linear layer to vocabulary size → [[Softmax]]. Three families use the same block:

- **Decoder-only** (GPT, Llama): causal mask, trained to predict the next token; this is the standard [[Language Model]].
- **Encoder-only** (BERT, ViT): no mask, every token sees every other; used for classification and representations.
- **Encoder–decoder** (the original 2017 model, T5): the decoder adds a cross-attention sublayer whose keys and values come from the encoder output; used for translation.

<figure class="nb-fig">
<div class="nb-widget" data-widget="attention" data-config='{"tokens":["the","cat","sat","on","the","mat"],"causal":true}'></div>
<figcaption>Try it: attention weights inside a decoder-only model. With the causal mask on, each row (a query token) only spreads its weight over itself and earlier tokens, so the model cannot peek at the token it must predict. Switch the mask off to get the encoder-only (BERT-style) pattern, where every token sees every other.</figcaption>
</figure>

Training is plain cross-entropy with [[Adam|AdamW]] and a warm-up then decaying learning rate; gradients come from [[Backpropagation]] through the whole stack.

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

## Worked example
**LayerNorm by hand.** One token vector $$x = (1, 2, 3, 6)$$ (with $$\gamma = 1$$, $$\beta = 0$$, $$\epsilon \approx 0$$): mean $$\mu = 12/4 = 3$$; variance $$\sigma^2 = (4 + 1 + 0 + 9)/4 = 3.5$$; $$\sigma = 1.871$$. Output $$(x - \mu)/\sigma = (-1.069, -0.535, 0, 1.604)$$, which has mean 0 and variance 1 whatever the scale of $$x$$.

**Counting parameters** for one block of the original base model, $$d = 512$$, $$d_{ff} = 2048$$:

| part | formula | parameters |
|---|---|---|
| attention: $$W_Q, W_K, W_V, W_O$$ + biases | $$4(d^2 + d)$$ | 1,050,624 |
| MLP: $$W_1, b_1, W_2, b_2$$ | $$2 d \, d_{ff} + d_{ff} + d$$ | 2,099,712 |
| two LayerNorms ($$\gamma, \beta$$ each) | $$2 \cdot 2d$$ | 2,048 |
| **block total** | | **3,152,384** |

Two observations: the MLP holds about two thirds of the block's parameters, and the count does not depend on the sequence length $$n$$ (only compute does). The base model's 6 encoder layers contain $$6 \times 3{,}152{,}384 \approx 18.9$$ million parameters.

**GPT-2 small** ($$d = 768$$, $$d_{ff} = 3072$$, 12 blocks, vocabulary 50,257, context 1,024): the same formula gives 7,087,872 per block and 85,054,464 for 12 blocks. Add 38,597,376 token embeddings, 786,432 learned position embeddings and 1,536 for the final LayerNorm: **124,439,808**, the "124M" model (the output layer reuses the token embedding matrix, so it adds nothing).

## Where it shows up
- [[Diffusion Models]] increasingly use Transformer backbones on image patches, and the [[Vision Transformer]] treats a picture as a sequence of patch [[Embeddings]] (an alternative to [[CNN|CNNs]]).
- [[FLOPs and Memory of a Transformer]] turns the parameter count above into training cost (about 6 FLOPs per parameter per token); [[FlashAttention]] and the [[KV Cache]] make the attention part fast in training and generation.
- Training at scale relies on [[Mixed-Precision Training]] and [[Data Parallelism]] over many [[How a GPU Works|GPUs]].

## Pitfalls
- **Leaking the future.** A decoder without the causal mask can "predict" the next token by looking at it; training loss looks great, generation is garbage.
- **Post-norm in deep stacks.** The original layout often diverges without a careful warm-up; pre-norm is the safer default.
- **Forgetting the quadratic term.** Parameters do not grow with context length, but attention compute and memory grow as $$n^2$$.

## Learn more
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): the whole post, the best first read.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): the original paper interleaved with a complete PyTorch implementation.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): "Let's build GPT: from scratch, in code, spelled out".
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the lectures on self-attention, Transformers and pretraining.
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): ch. 12 (Transformers); [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/) to build and train one yourself.
