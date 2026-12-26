---
title: Attention
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 4
tags: [deep-learning, nlp]
---
> **Why it matters.** The meaning of a word depends on other words, sometimes far away: in "the animal didn't cross the street because it was too tired", *it* refers to *animal*. Attention lets every token look directly at every other token and pull in information from the relevant ones, with weights learned from data. It replaced the step-by-step memory of [[RNN|recurrent networks]] and is the core operation of the [[Transformer]].

**Builds on:** [[Dot Product]] · [[Matrices]] · [[Softmax]] · [[Embeddings]] · [[RNN]]<br>**Leads to:** [[Positional Encoding]] · [[Transformer]] · [[Language Models]] · [[KV Cache]] · [[Interpretability]] · [[Graph Neural Networks]]
{: .nb-path}

## A soft dictionary lookup
Think of a **soft dictionary lookup**. Every token publishes a **key** ("what I contain") and a **value** ("what I will hand over if you pick me"). A token that wants information sends a **query** ("what I am looking for"). The query is compared with every key by a dot product; good matches get high scores. Instead of picking only the best match, as a real dictionary would, attention takes a weighted *average* of all the values, with weights from a [[Softmax]] over the scores.

So the new representation of *it* becomes mostly the value of *animal*, plus a little of everything else. Because the weights are smooth functions of the queries and keys, the whole thing is differentiable and the network learns what to look for.

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-trained-coreference.png" alt="Attention visualisation for the sentence 'The animal didn't cross the street because it was too tired', split into word pieces and listed twice. Lines run from the token 'it' in the right-hand list to every token in the left-hand list; the shading is strongest for 'The' and 'animal' and weaker for the rest." width="400" loading="lazy">
<figcaption>Figure 1. The lookup in a trained model: attention from the token "it" in one head of the top encoder layer (layer 5, counting from 0) of a Transformer translation model, for the sentence above. The strongest weights go to "The" and "animal", so in this head the new representation of "it" draws most on their values.
<span class="nb-credit">Source: Jay Alammar, <a href="https://jalammar.github.io/illustrated-transformer/">The Illustrated Transformer</a>, CC BY-NC-SA 4.0.</span></figcaption>
</figure>

## Scaled dot-product attention
Stack the $$n$$ token vectors as rows of $$X \in \mathbb{R}^{n \times d}$$. Three learned matrices produce queries, keys and values:

$$
Q = X W_Q, \qquad K = X W_K, \qquad V = X W_V, \qquad W_Q, W_K \in \mathbb{R}^{d \times d_k},\ W_V \in \mathbb{R}^{d \times d_v} .
$$

**Scaled dot-product attention** is then

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V .
$$

Reading it row by row, for token $$i$$:

1. scores $$s_{ij} = q_i^\top k_j / \sqrt{d_k}$$ for every token $$j$$;
2. weights $$\alpha_{ij} = \exp(s_{ij}) / \sum_{j'} \exp(s_{ij'})$$, a softmax over $$j$$, so each row of weights is positive and sums to 1;
3. output $$o_i = \sum_j \alpha_{ij} v_j$$, a weighted average of the value vectors.

Nothing in this formula refers to positions. Shuffle the tokens and the outputs are shuffled the same way, nothing else changes; attention treats its input as a set, which is why [[Positional Encoding]] is needed.

## Attention on three tokens by hand
Three tokens, "the cat sat", with $$d_k = 2$$. To keep the arithmetic short we give $$Q$$, $$K$$, $$V$$ directly (in a real model they come from $$X W_Q$$, $$X W_K$$, $$X W_V$$):

| token | query $$q$$ | key $$k$$ | value $$v$$ |
|---|---|---|---|
| the | (0, 1) | (0, 1) | (0, 1) |
| cat | (1, 0) | (2, 0) | (1, 0) |
| sat | (2, 0) | (1, 1) | (1, 1) |

**1. Scores.** Raw dot products $$q_i^\top k_j$$ (rows $$i$$ = the, cat, sat; columns $$j$$ = the, cat, sat), then divide by $$\sqrt 2 \approx 1.414$$:

$$
Q K^\top = \begin{pmatrix} 1 & 0 & 1 \\ 0 & 2 & 1 \\ 0 & 4 & 2 \end{pmatrix}, \qquad \frac{Q K^\top}{\sqrt 2} = \begin{pmatrix} 0.707 & 0 & 0.707 \\ 0 & 1.414 & 0.707 \\ 0 & 2.828 & 1.414 \end{pmatrix} .
$$

For example, sat · cat $$= 2 \cdot 2 + 0 \cdot 0 = 4$$.

**2. Softmax per row.** With $$e^{0.707} = 2.028$$, $$e^{1.414} = 4.113$$, $$e^{2.828} = 16.919$$:

- the: $$(2.028, 1, 2.028) / 5.056 = (0.401, 0.198, 0.401)$$
- cat: $$(1, 4.113, 2.028) / 7.141 = (0.140, 0.576, 0.284)$$
- sat: $$(1, 16.919, 4.113) / 22.032 = (0.045, 0.768, 0.187)$$

**Numerical stability.** $$\exp(s)$$ overflows for large scores. Implementations subtract the row maximum first, $$\mathrm{softmax}(s) = \mathrm{softmax}(s - \max_j s_j)$$, which changes nothing mathematically but keeps every exponent ≤ 0; see [[Numerical Stability]].

The stable way gives the same row for "sat": subtract the max 2.828 to get exponents $$(-2.828, 0, -1.414)$$, i.e. $$(0.059, 1, 0.243) / 1.302 = (0.045, 0.768, 0.187)$$.

**3. Weighted sum of values.**

- the: $$0.401 \cdot (0,1) + 0.198 \cdot (1,0) + 0.401 \cdot (1,1) = (0.599, 0.802)$$
- cat: $$0.140 \cdot (0,1) + 0.576 \cdot (1,0) + 0.284 \cdot (1,1) = (0.860, 0.424)$$
- sat: $$0.045 \cdot (0,1) + 0.768 \cdot (1,0) + 0.187 \cdot (1,1) = (0.955, 0.232)$$

The output for "sat" is now close to the value of "cat", $$(1, 0)$$: the verb has pulled in information about its subject.

<figure class="nb-fig">
<svg viewBox="0 0 560 250" width="560" role="img" aria-label="Heatmap of attention weights for the three tokens the, cat, sat; the query sat puts weight 0.77 on cat">
<text class="ts tc" x="194.0" y="24">key (attended to)</text>
<text class="ts tc" x="30" y="120.0">query</text><text class="ts tc" x="30" y="134.0">(attending</text><text class="ts tc" x="30" y="148.0">token)</text>
<text class="t tc" x="138.0" y="42">the</text>
<text class="t tc" x="194.0" y="42">cat</text>
<text class="t tc" x="250.0" y="42">sat</text>
<text class="t" x="72" y="83.0">the</text>
<rect class="f1" x="110" y="50" width="54" height="54" fill-opacity="0.40"/>
<text class="t tc" x="137.0" y="82.0">0.40</text>
<rect class="f1" x="166" y="50" width="54" height="54" fill-opacity="0.24"/>
<text class="t tc" x="193.0" y="82.0">0.20</text>
<rect class="f1" x="222" y="50" width="54" height="54" fill-opacity="0.40"/>
<text class="t tc" x="249.0" y="82.0">0.40</text>
<text class="t" x="72" y="139.0">cat</text>
<rect class="f1" x="110" y="106" width="54" height="54" fill-opacity="0.19"/>
<text class="t tc" x="137.0" y="138.0">0.14</text>
<rect class="f1" x="166" y="106" width="54" height="54" fill-opacity="0.54"/>
<text class="t tc" x="193.0" y="138.0">0.58</text>
<rect class="f1" x="222" y="106" width="54" height="54" fill-opacity="0.31"/>
<text class="t tc" x="249.0" y="138.0">0.28</text>
<text class="t" x="72" y="195.0">sat</text>
<rect class="f1" x="110" y="162" width="54" height="54" fill-opacity="0.12"/>
<text class="t tc" x="137.0" y="194.0">0.05</text>
<rect class="f1" x="166" y="162" width="54" height="54" fill-opacity="0.69"/>
<text class="t tc" x="193.0" y="194.0">0.77</text>
<rect class="f1" x="222" y="162" width="54" height="54" fill-opacity="0.23"/>
<text class="t tc" x="249.0" y="194.0">0.19</text>
<text class="ts tc" x="300" y="42">sum</text>
<text class="ts tc" x="300" y="82.0">1.00</text>
<text class="ts tc" x="300" y="138.0">1.00</text>
<text class="ts tc" x="300" y="194.0">1.00</text>
<text class="ts" x="368" y="42">output = Σ weight × value</text>
<text class="t" x="368" y="83.0">the → [0.60, 0.80]</text>
<text class="t" x="368" y="139.0">cat → [0.86, 0.42]</text>
<text class="t" x="368" y="195.0">sat → [0.95, 0.23]</text>
<text class="ts" x="72" y="240">Each row is a softmax over the scores q·k/√2, so it sums to 1.</text>
</svg>
<figcaption>Figure 2. The attention weights just computed (rows: the token doing the looking; columns: the token being looked at). The query of "sat" matches the key of "cat" best, so 77% of its output comes from the value of "cat". Darker = larger weight.</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="attention" data-config='{"tokens":["the","cat","sat"],"scores":[[0.707,0,0.707],[0,1.414,0.707],[0,2.828,1.414]],"causal":false}'></div>
<figcaption>Try it: the scaled scores QKᵀ/√2 from step 1 above. Hover a row to see its softmax weights; the row for "sat" shows 0.05, 0.77, 0.19, the weights of step 2 rounded. Turn on the causal mask: "the" can now only attend to itself (weight 1), and "cat" renormalizes over "the" and "cat" to 0.20 and 0.80.</figcaption>
</figure>

## Why separate queries, keys and values
Why not compare the token vectors directly, with scores $$x_i^\top x_j$$ and output $$\sum_j \alpha_{ij} x_j$$? Three things go wrong.

- **The scores would be symmetric.** $$x_i^\top x_j = x_j^\top x_i$$, so "the verb looks for its subject" would be exactly as strong as "the subject looks for its verb". Relations in language are directed.
- **Each token would mostly see itself.** By Cauchy–Schwarz, $$x_i^\top x_j \le \lVert x_i \rVert \lVert x_j \rVert$$; if the vectors have similar norms, the largest score in row $$i$$ is $$x_i^\top x_i$$.
- **One vector would do three jobs:** describe what the token is looking for, what it can be matched on, and what it hands over.

With projections, the score is

$$
q_i^\top k_j = x_i^\top \, W_Q W_K^\top \, x_j ,
$$

a learned bilinear form with matrix $$W_Q W_K^\top$$ ($$d \times d$$, rank at most $$d_k$$). It need not be symmetric, and it can ignore most features: a head can match tokens on, say, "is a noun" features alone. The value projection $$W_V$$ then chooses what is *sent*, which can differ from what was *matched*. Because the rank is at most $$d_k$$, each head compares tokens in a small $$d_k$$-dimensional subspace; that is what makes many cheap heads possible (below).

## Why divide by √d_k
Look at one score before scaling, at initialization. Assume the components $$q_1, \dots, q_{d_k}$$ and $$k_1, \dots, k_{d_k}$$ are independent with mean 0 and variance 1 (normalized inputs and well-scaled weights make this roughly true). The score is a sum of $$d_k$$ products:

$$
q^\top k = \sum_{m=1}^{d_k} q_m k_m .
$$

Each product has mean $$\mathbb{E}[q_m]\,\mathbb{E}[k_m] = 0$$. Its variance is

$$
\mathrm{Var}(q_m k_m) = \mathbb{E}[q_m^2 k_m^2] - 0^2 = \mathbb{E}[q_m^2]\,\mathbb{E}[k_m^2] = 1 \cdot 1 = 1 .
$$

The $$d_k$$ products are independent, so their variances add:

$$
\mathrm{Var}(q^\top k) = d_k , \qquad \text{std}(q^\top k) = \sqrt{d_k} .
$$

Dividing by $$\sqrt{d_k}$$ gives $$\mathrm{Var}(q^\top k / \sqrt{d_k}) = d_k / d_k = 1$$, whatever the head size.

**What goes wrong without it.** With $$d_k = 64$$ the raw scores have standard deviation 8. Two keys one standard deviation apart then get weights in the ratio $$e^8 \approx 2981$$, so the softmax is nearly one-hot: over 10 random keys, the largest weight averages about 0.87 unscaled versus 0.32 scaled (a quick simulation). A one-hot softmax also stops learning. Its derivative is

$$
\frac{\partial \alpha_i}{\partial s_j} = \alpha_i (\mathbb{1}[i = j] - \alpha_j) ,
$$

and when one $$\alpha$$ is near 1 and the rest near 0, every entry is near 0, so almost no gradient reaches the queries and keys. Dividing by $$\sqrt{d_k}$$ is the same as running the softmax at temperature $$\sqrt{d_k}$$, chosen so that the temperature grows with the spread of the scores.

**Later in training.** The argument above covers the start of training only. Later the queries and keys can grow, the scores grow with them, and the softmax saturates again: in one vision Transformer with 8 billion parameters the scores passed 50,000 and the loss diverged ([Dehghani et al., 2023](https://arxiv.org/abs/2302.05442)). Many recent models therefore also normalize each query and key, with [[Layer Normalization|LayerNorm or RMSNorm]], before the dot product. With this **QK-norm** both vectors have length $$\sqrt{d_k}$$ (before the learned scale), so by Cauchy–Schwarz the scaled score stays between $$-\sqrt{d_k}$$ and $$\sqrt{d_k}$$, that is ±8 for $$d_k = 64$$.

## Causal masking
In a language model, token $$i$$ must not see future tokens. A *causal mask* sets $$s_{ij} = -\infty$$ for $$j > i$$ before the softmax, which makes those weights exactly 0 and renormalizes each row over the visible tokens. Mask the *scores*, not the weights: zeroing weights after the softmax leaves rows that no longer sum to 1.

## Multi-head attention
One softmax gives each token *one* weighted average. If a token needs two different things at once, say its subject and the previous token, a single head must split its weight between them and blur the two values together. **Multi-head attention** runs $$h$$ attention operations in parallel, each with its own projections of width $$d_k = d/h$$:

$$
\mathrm{head}_r = \mathrm{Attention}\big(X W_Q^{(r)},\ X W_K^{(r)},\ X W_V^{(r)}\big), \qquad r = 1, \dots, h ,
$$

$$
\mathrm{MHA}(X) = \big[\mathrm{head}_1, \dots, \mathrm{head}_h\big] \, W_O , \qquad W_O \in \mathbb{R}^{d \times d} .
$$

The $$h$$ outputs (each $$n \times d/h$$) are concatenated back to $$n \times d$$, and $$W_O$$ mixes them. Splitting is free: $$h$$ heads of width $$d/h$$ have the same $$3d^2$$ projection parameters and the same FLOPs as one head of width $$d$$, plus $$d^2$$ for $$W_O$$, so $$4d^2$$ in total. For example, $$d = 512$$ with $$h = 8$$ gives $$d_k = 64$$.

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-multi-head.svg" alt="Block diagram: queries, keys and values each feed several groups of three fully connected (FC) layers; each group feeds its own attention block; the outputs of all attention blocks are concatenated and passed through a final FC layer." width="520" loading="lazy">
<figcaption>Figure 3. Multi-head attention as a block diagram. Each head has its own three projections (the FC boxes: W_Q, W_K and W_V of head r) and runs attention independently; the h outputs are concatenated and mixed by one more linear layer, W_O.
<span class="nb-credit">Source: Zhang, Lipton, Li and Smola (2023), <a href="https://en-v2.d2l.ai/chapter_attention-mechanisms-and-transformers/multihead-attention.html">Dive into Deep Learning</a>, first edition, Fig. 11.5.1. CC BY-SA 4.0.</span></figcaption>
</figure>

The original Transformer paper draws the same computation in two pieces (Figure 4).

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-scaled-dot-product-multi-head.png" alt="Two block diagrams from the Transformer paper. Left, Scaled Dot-Product Attention: Q and K enter a MatMul, then Scale, an optional Mask and SoftMax; the result and V enter a second MatMul. Right, Multi-Head Attention: V, K and Q each pass through a stack of Linear layers, h stacked Scaled Dot-Product Attention blocks run in parallel, their outputs are concatenated and pass through a final Linear layer." width="520" loading="lazy">
<figcaption>Figure 4. Attention as drawn in the original Transformer paper. Left: scaled dot-product attention, softmax(QKᵀ/√d_k)V, with the optional mask that makes it causal. Right: multi-head attention, h copies of it run in parallel on separately projected queries, keys and values (the stacked Linear boxes), concatenated and mixed by a final linear layer, W_O.
<span class="nb-credit">Source: Vaswani et al. (2017), <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, Fig. 2.</span></figcaption>
</figure>

**What heads learn.** Studies of trained models find recognisable patterns: *previous-token* heads; heads that link words in a syntactic relation (a verb to its object, a determiner to its noun); coreference heads ("it" → "animal"); and *induction heads*, which find the previous occurrence of the current token and copy what followed it (… A B … A → predict B), a mechanism behind [[In-Context Learning]]. Many heads are less clean than this, and a sizeable fraction can often be removed after training with little loss. Treat such stories with care, though: an attention map shows where information was mixed from in one layer, not why the model made its prediction.

## Cross-attention
Nothing forces queries and keys to come from the same sequence. In **cross-attention** the queries come from the sequence being built, $$X \in \mathbb{R}^{n \times d}$$, while keys and values come from another one, $$Z \in \mathbb{R}^{m \times d}$$:

$$
Q = X W_Q, \qquad K = Z W_K, \qquad V = Z W_V, \qquad \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) \in \mathbb{R}^{n \times m} .
$$

Each of the $$n$$ tokens reads from the $$m$$ source tokens; no causal mask is needed, because the source is fully known. Self-attention is the special case $$Z = X$$. Cross-attention is how a translation decoder reads the encoded source sentence ([[Transformer]], encoder–decoder), how text prompts steer [[Diffusion Models]] (image features query the text tokens), and how some [[Vision-Language Models]] let text tokens read image features.

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-alignment-matrix.png" alt="Grayscale matrix with the English words 'The agreement on the European Economic Area was signed in August 1992 . &lt;end&gt;' along the top and the French words 'L' accord sur la zone économique européenne a été signé en août 1992 . &lt;end&gt;' down the side. Bright cells run mostly along the diagonal, except for a block where 'zone économique européenne' links to 'European Economic Area' in reverse order." width="420" loading="lazy">
<figcaption>Figure 5. Learned cross-attention weights of an English-to-French translation model. Each row is one generated French word, each column a source English word, and brighter cells mean larger weights. The weights mostly follow the diagonal, but "zone économique européenne" reads "European Economic Area" in reverse order, following French word order. The alignment is never supervised; it is learned from sentence pairs alone. (This early model is an RNN with additive scores rather than a Transformer, but its weights play the same role as each row of the softmax above.)
<span class="nb-credit">Source: Bahdanau, Cho and Bengio (2014), <a href="https://arxiv.org/abs/1409.0473">Neural Machine Translation by Jointly Learning to Align and Translate</a>, Fig. 3(a).</span></figcaption>
</figure>

## Sharing keys and values: MQA and GQA
When a model generates text, each new token attends to all previous tokens. Their keys and values do not change, so they are stored in a [[KV Cache]] instead of being recomputed. Per token, the cache holds a key and a value for every layer and every head:

$$
\text{bytes per token} = 2 \times \text{layers} \times h_{kv} \times d_k \times \text{bytes per number} ,
$$

where $$h_{kv}$$ is the number of key/value heads. At every generation step the whole cache is read from memory, so its size limits both the batch and the speed (generation is usually memory-bound, see [[Arithmetic Intensity and the Roofline Model]]).

- **Multi-head attention (MHA):** every query head has its own key and value head, $$h_{kv} = h$$.
- **Multi-query attention (MQA):** all $$h$$ query heads share *one* key head and one value head, $$h_{kv} = 1$$. The cache shrinks by a factor $$h$$, at some cost in quality.
- **Grouped-query attention (GQA):** the query heads are split into $$g$$ groups and each group shares one key/value head, $$h_{kv} = g$$. It interpolates between the two ($$g = h$$ is MHA, $$g = 1$$ is MQA) and keeps quality close to MHA.

Each query head still forms its own scores and weights; it simply reads the shared keys and values through its own query. Example: Llama 2 70B has 80 layers, 64 query heads of size 128, and 8 key/value heads, so each KV head serves 8 query heads. In bf16 (2 bytes) the cache costs $$2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$$ bytes (320 KiB) per token, or 1.25 GiB for a 4,096-token sequence; with 64 KV heads it would be 10 GiB per sequence. GQA also shrinks $$W_K$$ and $$W_V$$ to $$d \times g d_k$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":80,"kv_heads":8,"head_dim":128,"context":4096,"batch":1,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Try it: the KV cache of Llama 2 70B (80 layers, 8 KV heads of size 128, bf16) for one 4,096-token sequence is 1.25 GiB. Raise KV heads to 64 (plain multi-head attention) and it grows 8×; then raise the batch to see why serving many users at long context needs GQA.</figcaption>
</figure>

Sharing heads is not the only way to shrink the cache. **Multi-head latent attention (MLA)** keeps separate keys and values for every head but stores them compressed: each layer caches little more than one short vector per token, and learned matrices rebuild all the keys and values from it. In DeepSeek-V2, which introduced it, a layer with 128 heads needs only as much cache as GQA with about two KV heads (see [[KV Cache#Making the cache smaller|KV Cache]]).

## The quadratic cost
$$Q K^\top$$ is an $$n \times n$$ matrix, and each entry is a dot product, so attention costs $$O(n^2 d)$$ time and stores $$O(n^2)$$ scores per head. Doubling the context length quadruples this part. Concretely, in one attention layer the two products $$Q K^\top$$ and $$\alpha V$$ cost about $$4 n^2 d$$ FLOPs, against $$8 n d^2$$ for the four projections, so the quadratic term dominates once $$n$$ exceeds about $$2d$$ (8,192 tokens for $$d = 4096$$). Counting the block's MLP too (another $$16 n d^2$$) moves the crossover to $$6d$$, and a kernel that skips the masked half of the scores moves it to $$12d$$. This quadratic term is why long contexts are expensive.

[[FlashAttention]] computes exactly the same result without ever storing the $$n \times n$$ score matrix, which removes the memory problem (though not the $$n^2$$ FLOPs). During generation, the [[KV Cache]] of the previous section means each new token costs $$O(n d)$$ instead of recomputing everything.

**Looking at fewer tokens.** Other designs change what is computed. *Sliding-window* attention lets a token see only the last $$W$$ tokens, which costs $$O(n W d)$$. *Sparse* attention attends to a chosen subset, for example the past tokens that a cheap first score ranks highest. Linear attention and [[State-Space Models]] keep a state of fixed size instead of all past keys and values. Each of these can miss or blur a detail far back that full attention would find, so many recent large models [[State-Space Models#Hybrids|mix them]]: most layers use a cheap variant, and every few layers one with full or sparse attention can still reach any token ([[Long Context#Attending to fewer tokens|Long Context]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">With $$d_k = 4$$, a query $$q = (1, 1, 0, 0)$$ attends to two tokens with keys $$k_1 = (1, 1, 0, 0)$$, $$k_2 = (0, 0, 1, 1)$$ and values $$v_1 = (1, 0)$$, $$v_2 = (0, 1)$$. Compute the output.</summary>

Scaled scores: $$q^\top k_1 / \sqrt 4 = 2/2 = 1$$ and $$q^\top k_2 / 2 = 0$$. Softmax: $$e/(e + 1) \approx 0.731$$ and $$1/(e + 1) \approx 0.269$$. Output: $$0.731\, v_1 + 0.269\, v_2 = (0.731, 0.269)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">If query and key components are independent with mean 0 and variance 1, and $$d_k = 256$$, what is the standard deviation of a raw score $$q^\top k$$, and why is that a problem?</summary>

The variance is $$d_k = 256$$, so the standard deviation is 16. Scores that far apart make the softmax nearly one-hot, and a one-hot softmax passes almost no gradient back to the queries and keys. Dividing by $$\sqrt{d_k} = 16$$ brings the scores back to variance 1 (see [Why divide by √d_k](#why-divide-by-d_k)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">To make attention causal, someone computes the softmax as usual and then sets the weights of future tokens to 0. What is wrong?</summary>

The remaining weights in each row no longer sum to 1, so the output is a shrunken average. Mask the scores instead: set $$s_{ij} = -\infty$$ for $$j > i$$ before the softmax, which gives those tokens weight exactly 0 and renormalizes over the visible ones.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model has 32 layers, 32 query heads of size 128 and 8 key/value heads, and stores its cache in bf16. How large is the KV cache for one 8,192-token sequence, and how large would it be with plain multi-head attention?</summary>

Per token: $$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$$ bytes (128 KiB). For 8,192 tokens that is $$2^{17} \cdot 2^{13} = 2^{30}$$ bytes, 1 GiB. With 32 KV heads it would be 4 times larger, 4 GiB.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You feed a self-attention layer with no positional information and no causal mask the tokens "dog bites man" and then "man bites dog". How do the two outputs relate?</summary>

They contain the same three output vectors, just reordered: the output for "dog" is identical in both sentences. Attention treats its input as a set, so word order is invisible to it until [[Positional Encoding]] adds position information. (With a causal mask the outputs do differ: each token sees only itself and earlier tokens, so "dog" sees one word in the first sentence and all three in the second.)

</details>

## Learn more
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): the self-attention and multi-head sections, step by step with pictures.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): the `attention` function and multi-headed attention in about 30 lines of PyTorch.
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the lecture on self-attention and Transformers.
- [Lilian Weng, Attention? Attention!](https://lilianweng.github.io/posts/2018-06-24-attention/): the history from RNN attention to self-attention, with the many scoring variants.
- [Sebastian Raschka, A Visual Guide to Attention Variants in Modern LLMs](https://magazine.sebastianraschka.com/p/visual-attention-variants): GQA, MLA, sliding-window, sparse and hybrid attention, with a figure for each.
- [Dive into Deep Learning](https://d2l.ai/): the Attention chapter, from scoring and multiple heads to the cost of attention and its windowed and linear variants, with runnable code.
