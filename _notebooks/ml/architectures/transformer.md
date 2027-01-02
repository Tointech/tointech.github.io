---
title: Transformer
updated: 2027-01-02
order: 6
tags: [deep-learning, nlp]
---
> **Why it matters.** The Transformer is the network behind today's language models, such as the GPT and Llama models, and behind many models for images. It is a stack of blocks with the same structure. Each block combines [[Attention]] with an [[MLP]]. In training it computes all tokens of a sequence at the same time instead of one after the other, as an [[RNN]] must. A GPU is fast at this kind of work, and so Transformers with billions of parameters can be trained.

**Builds on:** [[Embeddings]] · [[Attention]] · [[Positional Encoding]] · [[MLP]] · [[Layer Normalization]] · [[Residual Connections]] · [[Backpropagation]]<br>**Leads to:** [[Language Models]] · [[Vision Transformer]] · [[Diffusion Models]] · [[Mixture of Experts]] · [[State-Space Models]] · [[FLOPs and Memory of a Transformer]]
{: .nb-path}

## Communicate, then compute
Each token starts as a vector (its [[Embedding]] plus its position) and travels up a stack of blocks. Every block does two things:

1. **Communicate.** Multi-head self-attention lets each token gather information from the other tokens ("which noun does *it* refer to?").
2. **Compute.** An MLP then processes each token *on its own*, turning the gathered information into new features.

Both steps are wrapped in a **[[Residual Connections|residual connection]]**: a block does not overwrite the token's vector, it *adds* an update to it. So every token has one vector that runs through the whole stack, and every block reads it and adds something to it. This running vector is called the **residual stream**. Because of the additions, the gradient has a direct path from the loss back to the first layer. Without it, stacks of 12, 48 or more than 100 blocks could hardly be trained.

## One block, written out
Take $$n$$ tokens, each with a vector of $$d$$ numbers, and write the vectors as the rows of an $$n \times d$$ matrix $$X$$. One block of the original Transformer turns $$X$$ into a new matrix $$Y$$ of the same shape, in two steps:

$$
A = \mathrm{LN}\big(X + \mathrm{MHA}(X)\big), \qquad Y = \mathrm{LN}\big(A + \mathrm{MLP}(A)\big) .
$$

In words: apply attention to $$X$$, add the result to $$X$$ and normalize. Then apply the MLP to that, add again and normalize again. The abbreviations are:

- $$\mathrm{MHA}$$: multi-head self-attention. It runs $$h$$ attention operations (heads) side by side, each with vectors of $$d/h$$ numbers, and mixes their outputs with the matrix $$W_O$$ (see [[Attention]]).
- $$\mathrm{MLP}(z) = W_2 \, \phi(W_1 z + b_1) + b_2$$, applied to every token vector $$z$$ separately. Its hidden layer has $$d_{ff} = 4d$$ units, and $$\phi$$ is the activation function: ReLU, or GELU, a smooth version of it (see [[Activation Functions]]).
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
<figcaption>Figure 1. The Transformer block (dashed box), repeated N times. Read it from bottom to top. The same token vectors give the queries (Q), keys (K) and values (V) of self-attention. Attention and the MLP are called the two sublayers of the block. The green residual paths carry the input of each sublayer around it and add it to its output, before LayerNorm. In a language model, a linear layer and a softmax on top turn the last vectors into probabilities for the next token.</figcaption>
</figure>

LayerNorm treats each token vector separately, so it never mixes tokens. [[Initialization and Normalization]] works one vector out by hand.

## The residual stream
Now follow a single token through the stack, one sublayer at a time. For the moment, leave out the LayerNorms; the next section puts them back. Let $$x_\ell$$ be a token's vector after $$\ell$$ sublayers (attention and MLP each count as one), and $$f_\ell$$ the $$\ell$$-th sublayer. Each sublayer *adds* to the vector:

$$
x_\ell = x_{\ell-1} + f_\ell(x_{\ell-1}) .
$$

(For attention, $$f_\ell$$ also reads the vectors of the other tokens. We do not write them here.) Starting from the embedding $$x_0$$ and applying this rule for all $$L$$ sublayers gives

$$
x_L = x_0 + f_1(x_0) + f_2(x_1) + \cdots + f_L(x_{L-1}) .
$$

The final vector is the embedding plus the sum of every sublayer's contribution. Four things follow:

- **Later layers can read earlier ones directly.** What a sublayer has added stays in the sum, so any later sublayer can use it, and the layers in between do not have to pass it on. Attention heads move information *between* the streams of different tokens; MLPs transform information *within* one stream.
- **A direct gradient path.** The final vector $$x_L$$ contains $$x_\ell$$ itself as a summand. Its derivative $$\partial x_L / \partial x_\ell$$ is therefore the identity matrix plus further terms that go through the later sublayers. Through the identity matrix the gradient of the loss reaches layer $$\ell$$ unchanged, however many layers lie in between (the residual case in [[Backpropagation]]).
- **Each layer changes only a part.** One sublayer adds one term of the sum. If you remove one middle layer of a trained model, the other terms are still there, and the model often still works, with somewhat worse predictions.
- **A fixed width.** All sublayers read and write the same $$d$$ numbers. Everything one layer tells another has to fit into them, so $$d$$ limits how much information the layers can exchange.

## Pre-norm, post-norm and RMSNorm
The previous section left out the LayerNorms (LN). With only additions on the residual path, the gradient flows back along it unchanged. Whether this is still true with LayerNorm depends on where the LayerNorm sits.

**Post-norm** (the original, Figure 1) puts LN *on* the residual path: $$x \leftarrow \mathrm{LN}(x + f(x))$$. Here $$x$$ is a token's vector, $$f$$ a sublayer, and the arrow means "replace $$x$$ by". The whole stream, and not only the update $$f(x)$$, goes through a LayerNorm after every sublayer. A block has two sublayers, so $$N$$ blocks have $$2N$$ LayerNorms. On its way back to the first layer, the gradient is multiplied by the [[Jacobian]] (the matrix of derivatives) of each of them. It no longer arrives unchanged.

In practice post-norm models are harder to train. At the start of training the gradients near the output are large, and the loss of a deep model often shoots up instead of falling. A common remedy is **warm-up**: the learning rate starts near 0 and is raised slowly over the first steps.

**Pre-norm** (GPT-2 and most large language models, LLMs, since) normalizes only the *copy* that a sublayer reads, and adds the result to an un-normalized stream:

$$
X \leftarrow X + \mathrm{MHA}(\mathrm{LN}(X)), \qquad X \leftarrow X + \mathrm{MLP}(\mathrm{LN}(X)) .
$$

Now the stream is exactly the sum of the previous section, and the gradient can flow from the top to the bottom without meeting a LayerNorm. Deep pre-norm models are therefore easier to train than post-norm models, and their loss jumps up less often. There are two side effects:

- The stream is a sum of updates, so its length grows from block to block. An update of the same size then changes it less and less.
- The stream itself has never been normalized when it reaches the top, so a **final LayerNorm** is placed before the output layer.

**Normalizing the output.** The normalization can also be applied to the *output* of the sublayer, before the addition: $$x \leftarrow x + \mathrm{Norm}(f(x))$$, where Norm is LayerNorm or a variant of it. The language model [OLMo 2](https://arxiv.org/abs/2501.00656) does this instead of normalizing the input. [Gemma 2](https://arxiv.org/abs/2408.00118), another one, does both, $$x \leftarrow x + \mathrm{Norm}(f(\mathrm{Norm}(x)))$$. The stream is still a plain sum. In addition, the normalization fixes the size of each update, so no single sublayer can suddenly add a huge vector, which makes the training of large models more stable. This is sometimes called "post-norm" too. What matters is whether the normalization is applied to the whole stream, as in Figure 1, or only to the update.

**RMSNorm** is LayerNorm without subtracting the mean and without the shift $$\beta$$. It only divides the vector by the root mean square of its entries, and then multiplies each entry by its learned scale $$\gamma$$:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} .
$$

The tiny number $$\epsilon$$ prevents a division by zero. For $$x = (3, 4)$$ the mean square is $$(9 + 16)/2 = 12.5$$, its root is 3.54, and with $$\gamma = 1$$ the result is $$(0.85, 1.13)$$. Its mean is not 0, unlike after LayerNorm. RMSNorm needs slightly less computation and gives about the same accuracy; Llama and most recent LLMs use it.

## The MLP
The attention sublayer mixes tokens; the MLP is where each token's features are actually transformed, and it holds most of the parameters. Take $$W_2\,\phi(W_1 z)$$ with $$\phi$$ = ReLU and leave out the biases. Each of the $$d_{ff}$$ rows of $$W_1$$ forms a dot product with the token vector $$z$$, which measures how well the token matches the pattern stored in that row. If row $$j$$ gives a negative number, the ReLU makes it 0 and nothing happens. If it gives 2, then 2 times column $$j$$ of $$W_2$$ is added to the residual stream. So each hidden unit tests for one pattern and adds one vector when it finds it. The hidden width $$d_{ff} = 4d$$ (2,048 for $$d = 512$$) was the choice of the original paper, and many models kept it.

Most current LLMs (Llama, PaLM and many others) use a **gated** MLP, SwiGLU:

$$
\mathrm{MLP}(z) = W_2 \big( \mathrm{SiLU}(W_1 z) \odot W_3 z \big), \qquad \mathrm{SiLU}(u) = u \, \sigma(u) .
$$

Here $$\sigma$$ is the [[Sigmoid]] and $$\odot$$ multiplies entry by entry. Each entry of $$W_3 z$$ is multiplied by the matching entry of $$\mathrm{SiLU}(W_1 z)$$, which acts as a gate. If $$W_1 z$$ has the entry 2, the gate is $$2\,\sigma(2) \approx 1.76$$ and the value passes. If the entry is −4, the gate is $$-4\,\sigma(-4) \approx -0.07$$ and almost nothing passes. With the same number of parameters, such an MLP gives a lower loss than one with plain ReLU or GELU.

SwiGLU has *three* matrices instead of two. To keep the number of parameters of the $$4d$$ MLP, which is $$2 \cdot d \cdot 4d = 8d^2$$, the hidden width has to shrink:

$$
3 \, d \, d_{ff} = 8 d^2 \quad \Rightarrow \quad d_{ff} = \tfrac{8}{3} d .
$$

Llama 2 7B, an open language model with about 7 billion parameters, has $$d = 4096$$, so $$\tfrac83 d \approx 10{,}923$$. This is rounded up to the next multiple of 256, $$d_{ff} = 43 \times 256 = 11{,}008$$, because matrices with such sizes run faster on GPUs.

A block as used in Llama and many other recent models thus differs from the original one in five ways. It applies RMSNorm before each sublayer. It puts the positions into the queries and keys by rotating them ([[Positional Encoding|RoPE]]). In many models several query heads share one key/value head ([[Attention|grouped-query attention]]). Its MLP is a SwiGLU, and it has no bias vectors. The largest recent open models mostly keep this block and change two parts. The MLP becomes a [[Mixture of Experts]]: many MLPs, of which each token uses only a few. And most layers replace full attention by a cheaper variant (see [[Attention#The quadratic cost|The quadratic cost]]).

## From blocks to a model
A complete language model is built as follows. The tokens are turned into embeddings, and with the original block the [[Positional Encoding]] is added to them. They go through $$N$$ blocks, and a final LayerNorm if the blocks are pre-norm. A linear layer then computes one score for every token in the vocabulary, and a [[Softmax]] turns the scores into probabilities. Three families of models use the same block:

- **Decoder-only** (GPT, Llama): a causal mask hides all later tokens from each token, and the model is trained to predict the next one. This is the standard [[Language Model]]. Without the mask, the model could "predict" the next token in training by looking at it. The training loss would be very low, but when the model has to write new text there is no next token to look at, and the output would be nonsense.
- **Encoder-only** (BERT, ViT): no mask, so every token sees every other. Such a model does not write text. It turns the input into vectors that are used for other tasks, such as sorting texts into classes. The [[Vision Transformer]] (ViT) cuts a picture into small squares (patches) and treats them as tokens; it is an alternative to a [[CNN]]. Many newer [[Diffusion Models]], which generate images, also run a Transformer on patches.
- **Encoder–decoder** (the original 2017 model, T5): one stack, the encoder, reads the input, and a second stack, the decoder, writes the output. The decoder has an extra cross-attention sublayer, whose keys and values come from the output of the encoder. This design is used for translation, for example.

Figure 2 is the original encoder–decoder as drawn in the 2017 paper.

<figure class="nb-fig">
<img src="/assets/img/notebook/transformer-original-architecture.png" alt="The Transformer architecture diagram from the original paper. Left column, the encoder: inputs go through an input embedding, a positional encoding (a sine-wave symbol) is added, then a grey box repeated N times holds Multi-Head Attention and Feed Forward, each followed by Add & Norm with a residual arrow around it. Right column, the decoder: outputs shifted right go through an output embedding plus positional encoding, then a grey box repeated N times holds Masked Multi-Head Attention, a Multi-Head Attention that also receives the encoder output, and Feed Forward, each with Add & Norm. On top: Linear, Softmax and Output Probabilities." width="380" loading="lazy">
<figcaption>Figure 2. The original Transformer. Left: the encoder, N = 6 identical blocks of multi-head self-attention and a feed-forward MLP, each sublayer followed by Add &amp; Norm (post-norm, as in Figure 1). Right: the decoder, whose blocks have a masked self-attention sublayer and a cross-attention sublayer that takes its keys and values from the encoder output. Sinusoidal positional encodings are added to both embeddings, and a linear layer and softmax give the next-token probabilities. A decoder-only model keeps the right column without its cross-attention sublayer.
<span class="nb-credit">Source: Vaswani et al. (2017), <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, Fig. 1.</span></figcaption>
</figure>

A language model is trained by minimizing the cross-entropy of its next-token predictions. The optimizer is usually [[Adam|AdamW]]; several of the largest recent models use [[Adam#Muon|Muon]] instead. The learning rate first rises (the warm-up) and then falls slowly. Training large models also needs [[Mixed-Precision Training]], which computes with 16-bit numbers where possible, and [[Data Parallelism]], which splits each batch over many [[How a GPU Works|GPUs]].

<figure class="nb-fig">
<img src="/assets/img/notebook/transformer-decoder-model.png" alt="Diagram of a decoder-only Transformer during training. Left, the tokens start, It, takes, great, courage, to, let are mapped to word embeddings. Middle, a grey block with masked self-attention and an MLP, each with a residual addition, repeated K times. Right, each position goes through a linear and softmax layer to a probability vector over the vocabulary (a, aardvark, abacus, ..., zero, zeta), whose target is the next word: It, takes, great, courage, to, let, yourself." width="680" loading="lazy">
<figcaption>Figure 3. A decoder-only model in training. The targets are the input shifted by one: position t sees tokens up to t through masked self-attention, and its linear + softmax output must give high probability to token t + 1 (right). All positions are trained at once, so one sequence of n tokens yields n next-token predictions; each of the K stacked blocks (K is what we call N) is a block like the one in Figure 1.
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 12.12. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Counting parameters
How many parameters does a Transformer have? Ignore the biases and LayerNorms, which have only a few times $$d$$ parameters per block. Attention has the four matrices $$W_Q$$, $$W_K$$, $$W_V$$ and $$W_O$$. Counted over all heads, each has $$d \times d$$ entries, so together they have $$4d^2$$. The MLP has two matrices between $$d$$ and $$4d$$ units, which makes $$2 \cdot 4d^2 = 8d^2$$. So one block has about $$12 d^2$$ parameters. The embedding table has one row of $$d$$ numbers for each of the $$V$$ tokens of the vocabulary. A model with $$N$$ blocks therefore has about

$$
12 N d^2 + V d .
$$

For comparison, here are the exact counts for one block of the base model of the original paper, which has $$d = 512$$ and $$d_{ff} = 2048$$:

| part | formula | parameters |
|---|---|---|
| attention: $$W_Q, W_K, W_V, W_O$$ + biases | $$4(d^2 + d)$$ | 1,050,624 |
| MLP: $$W_1, b_1, W_2, b_2$$ | $$2 d \, d_{ff} + d_{ff} + d$$ | 2,099,712 |
| two LayerNorms ($$\gamma, \beta$$ each) | $$2 \cdot 2d$$ | 2,048 |
| **block total** | | **3,152,384** |

The estimate $$12 d^2$$ gives $$12 \cdot 512^2 = 3{,}145{,}728$$, 0.2% less. The MLP holds about two thirds of the block, and the count does not depend on the sequence length $$n$$ (only compute does: attention compute and memory grow as $$n^2$$). The base model's 6 encoder layers contain $$6 \times 3{,}152{,}384 \approx 18.9$$ million parameters.

**GPT-2 small** ($$d = 768$$, $$d_{ff} = 3072$$, 12 blocks, vocabulary 50,257, context 1,024): the formulas of the table give 7,087,872 per block and 85,054,464 for 12 blocks. The rest is

- token embeddings: $$50{,}257 \cdot 768 = 38{,}597{,}376$$
- learned position embeddings, one row for each of the 1,024 positions: $$1{,}024 \cdot 768 = 786{,}432$$
- final LayerNorm: $$2 \cdot 768 = 1{,}536$$

The total is **124,439,808**, the "124M" model. The output layer adds nothing, because it uses the token embedding matrix a second time. The estimate $$12 N d^2 + V d$$ gives 123.5 million.

**Llama 2 7B** (a modern block: $$d = 4096$$, 32 blocks, SwiGLU with $$d_{ff} = 11{,}008$$, RMSNorm, no biases, vocabulary 32,000, separate input and output matrices):

- attention: $$4 \cdot 4096^2 = 67{,}108{,}864$$
- SwiGLU MLP: $$3 \cdot 4096 \cdot 11{,}008 = 135{,}266{,}304$$
- two RMSNorms: $$2 \cdot 4096 = 8{,}192$$
- block: 202,383,360; times 32 blocks: 6,476,267,520
- input embeddings and output layer: $$2 \cdot 32{,}000 \cdot 4096 = 262{,}144{,}000$$; final norm 4,096

Total **6,738,415,616**, the "7B" model. The estimate, with $$2 V d$$ because there are two vocabulary matrices, gives $$12 \cdot 32 \cdot 4096^2 + 2 V d \approx 6.70$$ billion, 0.5% less.

Such counts also tell you what training costs: about 6 FLOPs (additions and multiplications) per parameter and token, as [[FLOPs and Memory of a Transformer]] shows. Two other notes explain how the attention part is made faster: [[FlashAttention]] in training and the [[KV Cache]] in generation.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Estimate the parameter count of a Transformer with $$N = 24$$ blocks, $$d = 1024$$, an MLP with hidden width $$4d$$ and a vocabulary of 50,000 tokens, where the input and the output layer share one embedding matrix.</summary>

Blocks: $$12 N d^2 = 12 \cdot 24 \cdot 1024^2 = 301{,}989{,}888$$, about 302M. Embeddings: $$V d = 50{,}000 \cdot 1024 = 51.2$$M. Total about 353M parameters, ignoring biases and norms.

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
