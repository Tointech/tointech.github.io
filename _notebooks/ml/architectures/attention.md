---
title: Attention
updated: 2027-01-02
order: 4
tags: [deep-learning, nlp]
---
> **Why it matters.** The meaning of a word depends on other words, sometimes far away: in "the animal didn't cross the street because it was too tired", *it* refers to *animal*. Attention lets every **token** (a word or a piece of a word) look directly at every other token and take in information from the relevant ones. Training decides which ones count as relevant. Attention replaced the step-by-step memory of [[RNN|recurrent networks]] and is the main operation of the [[Transformer]], the network behind today's language models.

**Builds on:** [[Dot Product]] · [[Matrices]] · [[Softmax]] · [[Embeddings]] · [[RNN]]<br>**Leads to:** [[Positional Encoding]] · [[Transformer]] · [[Language Models]] · [[KV Cache]] · [[Interpretability]] · [[Graph Neural Networks]]
{: .nb-path}

## A soft dictionary lookup
Attention works like looking something up in a dictionary, but a soft one. Every token has three vectors. Its **key** says what it contains, its **value** is what it hands over, and its **query** says what it is looking for. To update one token, its query is compared with the keys of all tokens by a dot product. Good matches get high scores. A real dictionary would return only the best match. Attention instead turns the scores into weights with a [[Softmax]] and takes the weighted *average* of all the values.

In the sentence above, the query of *it* should match the key of *animal* best. The new vector for *it* is then mostly the value of *animal*, plus a little of every other value. If the scores change a little, the weights also change only a little. So the result has a gradient, and the network can learn by [[Backpropagation]] which queries, keys and values to use.

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-trained-coreference.png" alt="Attention visualization for the sentence 'The animal didn't cross the street because it was too tired', split into word pieces and listed twice. Lines run from the token 'it' in the right-hand list to every token in the left-hand list; the shading is strongest for 'The' and 'animal' and weaker for the rest." width="400" loading="lazy">
<figcaption>Figure 1. The lookup in a trained model: the attention weights of the token "it" in a Transformer trained to translate, for the sentence above. Such a model computes attention many times, in several layers and several parallel copies called heads. This is one head in the last of the six layers that read the input sentence. The strongest weights go to "The" and "animal", so in this head the new vector for "it" is made mostly from their values.
<span class="nb-credit">Source: Jay Alammar, <a href="https://jalammar.github.io/illustrated-transformer/">The Illustrated Transformer</a>, CC BY-NC-SA 4.0.</span></figcaption>
</figure>

## Scaled dot-product attention
Take a sequence of $$n$$ tokens, each given as a vector of $$d$$ numbers, for example its [[Embeddings|embedding]]. Write them below each other as the rows of a matrix $$X$$ with $$n$$ rows and $$d$$ columns. Multiplying $$X$$ by three learned matrices $$W_Q$$, $$W_K$$ and $$W_V$$ gives the queries, keys and values of all tokens at once:

$$
Q = X W_Q, \qquad K = X W_K, \qquad V = X W_V, \qquad W_Q, W_K \in \mathbb{R}^{d \times d_k},\ W_V \in \mathbb{R}^{d \times d_v} .
$$

Row $$i$$ of $$Q$$ is the query $$q_i$$ of token $$i$$, and likewise for its key $$k_i$$ and value $$v_i$$. Queries and keys both have $$d_k$$ entries, because they are compared by a dot product. Values have $$d_v$$ entries.

**Scaled dot-product attention** is then

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V .
$$

The softmax is applied to each row separately. For one token $$i$$ the formula says:

1. compute a score $$s_{ij} = q_i^\top k_j / \sqrt{d_k}$$ for every token $$j$$ (the reason for dividing by $$\sqrt{d_k}$$ has its own section below);
2. turn the scores into weights $$\alpha_{ij} = \exp(s_{ij}) / \sum_{j'} \exp(s_{ij'})$$, a softmax over $$j$$, so each row of weights is positive and sums to 1;
3. compute the output $$o_i = \sum_j \alpha_{ij} v_j$$, a weighted average of the value vectors.

Nothing in this formula refers to positions. Shuffle the tokens and the outputs are shuffled the same way, nothing else changes; attention treats its input as a set of tokens without an order. To this formula "dog bites man" and "man bites dog" are the same. The order has to be added to the token vectors, which is the job of [[Positional Encoding]].

## Attention on three tokens by hand
Three tokens, "the cat sat", with $$d_k = 2$$. To keep the arithmetic short, we choose the queries, keys and values by hand. In a real model they come from $$X W_Q$$, $$X W_K$$ and $$X W_V$$. The query of "sat" is chosen so that it matches the key of "cat", as if the verb were looking for its subject:

| token | query $$q$$ | key $$k$$ | value $$v$$ |
|---|---|---|---|
| the | (0, 1) | (0, 1) | (0, 1) |
| cat | (1, 0) | (2, 0) | (1, 0) |
| sat | (2, 0) | (1, 1) | (1, 1) |

**1. Scores.** Raw dot products $$q_i^\top k_j$$ (rows $$i$$ = the, cat, sat; columns $$j$$ = the, cat, sat), then divide by $$\sqrt 2 \approx 1.414$$:

$$
Q K^\top = \begin{pmatrix} 1 & 0 & 1 \\ 0 & 2 & 1 \\ 0 & 4 & 2 \end{pmatrix}, \qquad \frac{Q K^\top}{\sqrt 2} = \begin{pmatrix} 0.707 & 0 & 0.707 \\ 0 & 1.414 & 0.707 \\ 0 & 2.828 & 1.414 \end{pmatrix} .
$$

For example, the 4 in the last row is the query of "sat", $$(2, 0)$$, times the key of "cat", $$(2, 0)$$: $$2 \cdot 2 + 0 \cdot 0 = 4$$. Dividing it by 1.414 gives 2.828.

**2. Softmax per row.** Apply $$e^s$$ to each score and divide by the sum of the row. With $$e^{0} = 1$$, $$e^{0.707} = 2.028$$, $$e^{1.414} = 4.113$$ and $$e^{2.828} = 16.919$$:

- the: $$(2.028, 1, 2.028) / 5.056 = (0.401, 0.198, 0.401)$$
- cat: $$(1, 4.113, 2.028) / 7.141 = (0.140, 0.576, 0.284)$$
- sat: $$(1, 16.919, 4.113) / 22.032 = (0.045, 0.768, 0.187)$$

**Numerical stability.** For a large score, $$\exp(s)$$ becomes larger than the largest number the computer can store (it overflows). Code therefore subtracts the largest score of the row first: $$\mathrm{softmax}(s) = \mathrm{softmax}(s - \max_j s_j)$$. This divides the numerator and the denominator of every weight by the same number $$\exp(\max_j s_j)$$, so the weights stay the same, but now no exponent is above 0; see [[Numerical Stability]].

Here it is for the row of "sat", whose scores are $$(0, 2.828, 1.414)$$. Subtracting 2.828 gives $$(-2.828, 0, -1.414)$$, the exponentials are $$(0.059, 1, 0.243)$$, and dividing by their sum 1.302 gives $$(0.045, 0.768, 0.187)$$, the same weights as before.

**3. Weighted sum of values.** The values in the table are $$(0, 1)$$ for "the", $$(1, 0)$$ for "cat" and $$(1, 1)$$ for "sat":

- the: $$0.401 \cdot (0,1) + 0.198 \cdot (1,0) + 0.401 \cdot (1,1) = (0.599, 0.802)$$
- cat: $$0.140 \cdot (0,1) + 0.576 \cdot (1,0) + 0.284 \cdot (1,1) = (0.860, 0.424)$$
- sat: $$0.045 \cdot (0,1) + 0.768 \cdot (1,0) + 0.187 \cdot (1,1) = (0.955, 0.232)$$

The output for "sat" is now close to the value of "cat", $$(1, 0)$$: the verb has pulled in information about its subject.

<figure class="nb-fig">
<div class="nb-widget" data-widget="attention" data-config='{"tokens":["the","cat","sat"],"scores":[[0.707,0,0.707],[0,1.414,0.707],[0,2.828,1.414]],"causal":false}'></div>
<figcaption>Try it: the scaled scores QKᵀ/√2 from step 1 above. Hover a row to see its softmax weights; the row for "sat" shows 0.05, 0.77, 0.19, the weights of step 2 rounded. Turn on the causal mask, which hides all later tokens (explained below): "the" can now only attend to itself (weight 1). "cat" sees only "the" and "cat", and its weights 0.140 and 0.576 are divided by their sum 0.716 to give 0.20 and 0.80.</figcaption>
</figure>

## Why separate queries, keys and values
Why not compare the token vectors $$x_i$$ (the rows of $$X$$) directly, with scores $$x_i^\top x_j$$ and output $$\sum_j \alpha_{ij} x_j$$? Three things go wrong.

- **The scores would be symmetric.** $$x_i^\top x_j = x_j^\top x_i$$, so "the verb looks for its subject" would be exactly as strong as "the subject looks for its verb". But a word may need another word that does not need it back: *it* must find *animal*, while *animal* gets little from *it*.
- **Each token would mostly see itself.** A dot product is never larger than the product of the two lengths, $$x_i^\top x_j \le \lVert x_i \rVert \lVert x_j \rVert$$ (the Cauchy–Schwarz inequality), and it reaches this value when both vectors point the same way. A vector always points the same way as itself. So if all vectors have about the same length, the largest score in row $$i$$ is $$x_i^\top x_i$$.
- **One vector would do three jobs:** describe what the token is looking for, what it can be matched on, and what it hands over.

Multiplying by $$W_Q$$, $$W_K$$ and $$W_V$$ (these products are called **projections**) solves all three. The score becomes

$$
q_i^\top k_j = x_i^\top \, W_Q W_K^\top \, x_j ,
$$

where $$x_i$$ and $$x_j$$ are written as columns and $$W_Q W_K^\top$$ is a learned $$d \times d$$ matrix. This matrix need not be symmetric, so the score of $$i$$ for $$j$$ can differ from the score of $$j$$ for $$i$$. It can also ignore most entries of the token vectors and compare only what matters, for example whether a token is a noun. The value projection $$W_V$$ then chooses what is *sent*, which can differ from what was *compared*.

Queries and keys are usually much shorter than the token vectors, for example $$d_k = 64$$ entries against $$d = 512$$. One attention operation therefore compares tokens by only $$d_k$$ learned features and costs little. This makes it possible to run many of them side by side, as multi-head attention below does.

## Why divide by √d_k
[[Dot Product and Norms#Why attention divides by √d|Why attention divides by √d]] shows with coin flips that the dot product of two long random vectors is typically about as large as the square root of their length. This section gives the full argument, and what it means for learning.

**What goes wrong without it.** Queries and keys with more entries give larger scores, and softmax reacts strongly to large gaps between scores. With $$d_k = 64$$ the scores before dividing have a typical size (standard deviation) of $$\sqrt{64} = 8$$, as shown below. Two keys whose scores differ by 8 get weights in the ratio $$e^8 \approx 2981$$, so one key takes almost everything. After dividing by 8 the scores differ by 1, and the ratio is only $$e^1 \approx 2.7$$. Over 10 random keys, the largest weight averages about 0.87 without scaling and 0.32 with it (a quick simulation).

**Why the typical size is $$\sqrt{d_k}$$.** Look at one score $$q^\top k$$ at the start of training, when the weights are still random. Assume the components $$q_1, \dots, q_{d_k}$$ and $$k_1, \dots, k_{d_k}$$ are independent with mean 0 and variance 1 (this is roughly true with the usual [[Initialization and Normalization]]). The score is a sum of $$d_k$$ products:

$$
q^\top k = \sum_{m=1}^{d_k} q_m k_m .
$$

Each product has mean $$\mathbb{E}[q_m]\,\mathbb{E}[k_m] = 0$$, because $$q_m$$ and $$k_m$$ are independent. The variance of a quantity with mean 0 is the mean of its square, so $$\mathbb{E}[q_m^2] = \mathbb{E}[k_m^2] = 1$$, and

$$
\mathrm{Var}(q_m k_m) = \mathbb{E}[q_m^2 k_m^2] - 0^2 = \mathbb{E}[q_m^2]\,\mathbb{E}[k_m^2] = 1 \cdot 1 = 1 .
$$

The $$d_k$$ products are independent, so their variances add ([[Expectation and Variance]]):

$$
\mathrm{Var}(q^\top k) = d_k , \qquad \text{std}(q^\top k) = \sqrt{d_k} .
$$

Dividing a quantity by $$c$$ divides its variance by $$c^2$$. So dividing by $$\sqrt{d_k}$$ gives $$\mathrm{Var}(q^\top k / \sqrt{d_k}) = d_k / d_k = 1$$, for every $$d_k$$.

**Why a one-hot softmax stops learning.** When one weight is almost 1 and all others almost 0, the row looks like a one-hot vector. Take one row, with scores $$s_1, s_2, \dots$$ and weights $$\alpha_1, \alpha_2, \dots$$. The derivative of a weight with respect to a score is ([[Softmax]])

$$
\frac{\partial \alpha_i}{\partial s_j} = \alpha_i (\mathbb{1}[i = j] - \alpha_j) .
$$

Here $$\mathbb{1}[i = j]$$ is 1 if $$i = j$$ and 0 otherwise. For $$i = j$$ the derivative is $$\alpha_i (1 - \alpha_i)$$. A weight of 0.5 gives 0.25, but a weight of 0.999 gives only 0.001, and so does a weight of 0.001. For $$i \ne j$$ it is $$-\alpha_i \alpha_j$$, which is also near 0 when at least one of the two weights is. So when one weight is near 1 and the rest near 0, all derivatives are near 0, and almost no gradient reaches the queries and keys.

Dividing by $$\sqrt{d_k}$$ is the same as running the softmax at temperature $$\sqrt{d_k}$$ (the number that scores are divided by, see [[Softmax]]), chosen so that the temperature grows with the spread of the scores.

**Later in training.** The argument above covers the start of training only. Later the queries and keys can grow, the scores grow with them, and the softmax becomes one-hot again. In one vision Transformer with 8 billion parameters the scores passed 50,000, and the loss shot up instead of falling ([Dehghani et al., 2023](https://arxiv.org/abs/2302.05442)). Many recent models therefore also rescale each query and key to a fixed length before the dot product, with [[Layer Normalization|LayerNorm or RMSNorm]]. This is called **QK-norm**. Both vectors then have length $$\sqrt{d_k}$$ (before a learned scale factor), so their dot product is at most $$\sqrt{d_k} \cdot \sqrt{d_k} = d_k$$. After dividing by $$\sqrt{d_k}$$, the score stays between $$-\sqrt{d_k}$$ and $$\sqrt{d_k}$$, that is between −8 and 8 for $$d_k = 64$$.

## Causal masking
A language model is trained to predict the next token of a text. If token $$i$$ could look at token $$i + 1$$, it would simply read the answer. A *causal mask* prevents this. It sets the scores of all later tokens, $$s_{ij}$$ with $$j > i$$, to $$-\infty$$ before the softmax. Since $$e^{-\infty} = 0$$, those weights are exactly 0, and the weights of the remaining tokens still sum to 1. The mask must be applied to the *scores*. If you set weights to 0 after the softmax, the rest of the row sums to less than 1. In the example above, the row of "cat" would keep $$0.140 + 0.576 = 0.716$$.

## Multi-head attention
One softmax gives each token *one* weighted average. If a token needs two different things at once, say its subject and the previous token, it must split its weight between them, and the output is one mixture of both values. **Multi-head attention** runs $$h$$ attention operations in parallel, called **heads**, so that each can look for something else. Head number $$r$$ has its own three matrices, marked with $$(r)$$, and its queries, keys and values have only $$d_k = d/h$$ entries:

$$
\mathrm{head}_r = \mathrm{Attention}\big(X W_Q^{(r)},\ X W_K^{(r)},\ X W_V^{(r)}\big), \qquad r = 1, \dots, h ,
$$

$$
\mathrm{MHA}(X) = \big[\mathrm{head}_1, \dots, \mathrm{head}_h\big] \, W_O , \qquad W_O \in \mathbb{R}^{d \times d} .
$$

The $$h$$ outputs (each $$n \times d/h$$) are placed side by side, which gives an $$n \times d$$ matrix again, and the learned matrix $$W_O$$ mixes them. For example, $$d = 512$$ with $$h = 8$$ gives $$d_k = 64$$.

Splitting into heads costs nothing extra. Each of the three projections of one head has $$d \cdot d/h$$ weights. Over $$h$$ heads that is $$d^2$$, exactly as many as for one head of width $$d$$. The three projections together have $$3d^2$$ weights and $$W_O$$ has another $$d^2$$, so $$4d^2$$ in total. The number of FLOPs (additions and multiplications) does not change either.

Figure 2 shows the whole computation as the original Transformer paper draws it.

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-scaled-dot-product-multi-head.png" alt="Two block diagrams from the Transformer paper. Left, Scaled Dot-Product Attention: Q and K enter a MatMul, then Scale, an optional Mask and SoftMax; the result and V enter a second MatMul. Right, Multi-Head Attention: V, K and Q each pass through a stack of Linear layers, h stacked Scaled Dot-Product Attention blocks run in parallel, their outputs are concatenated and pass through a final Linear layer." width="520" loading="lazy">
<figcaption>Figure 2. Attention as drawn in the original Transformer paper. Left: scaled dot-product attention, softmax(QKᵀ/√d_k)V, with the optional mask that makes it causal. Right: multi-head attention, h copies of it run in parallel on separately projected queries, keys and values (the stacked Linear boxes), concatenated and mixed by a final linear layer, W_O.
<span class="nb-credit">Source: Vaswani et al. (2017), <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, Fig. 2.</span></figcaption>
</figure>

**What heads learn.** Studies of trained models find recognizable patterns: *previous-token* heads; heads that link words by grammar (a verb to its object, an article such as "the" to its noun); *coreference* heads, which link a word to what it refers to ("it" → "animal"); and *induction heads*. An induction head finds the previous occurrence of the current token and copies what followed it. If the text contained "A B" and now ends in "A", it predicts "B". This helps a model continue a pattern given in its input ([[In-Context Learning]]).

Many heads do not follow such a clear pattern, and a sizeable fraction can often be removed after training with little loss. Attention weights also explain less than they seem to. They show where one layer took its information from, not why the model made its prediction.

## Cross-attention
So far, queries, keys and values all came from the same sequence $$X$$. This is called **self-attention**. In **cross-attention** the keys and values come from a second sequence. Take translation: the queries come from the $$n$$ tokens of the translation written so far, $$X \in \mathbb{R}^{n \times d}$$, and the keys and values from the $$m$$ tokens of the source sentence, $$Z \in \mathbb{R}^{m \times d}$$:

$$
Q = X W_Q, \qquad K = Z W_K, \qquad V = Z W_V, \qquad \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) \in \mathbb{R}^{n \times m} .
$$

Each of the $$n$$ tokens reads from the $$m$$ source tokens. No causal mask is needed, because the whole source sentence is known from the start. Besides translation ([[Transformer]]), cross-attention is used in image generators such as [[Diffusion Models]], where the queries come from parts of the image and the keys and values from the words of the prompt. In some [[Vision-Language Models]] it is the other way round: text tokens read from the image.

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-alignment-matrix.png" alt="Grayscale matrix with the English words 'The agreement on the European Economic Area was signed in August 1992 . &lt;end&gt;' along the top and the French words 'L' accord sur la zone économique européenne a été signé en août 1992 . &lt;end&gt;' down the side. Bright cells run mostly along the diagonal, except for a block where 'zone économique européenne' links to 'European Economic Area' in reverse order." width="420" loading="lazy">
<figcaption>Figure 3. Learned cross-attention weights of an English-to-French translation model. Each row is one generated French word, each column a source English word, and brighter cells mean larger weights. The weights mostly follow the diagonal, but "zone économique européenne" reads "European Economic Area" in reverse order, following French word order. Nobody told the model which words belong together; it learned this from pairs of sentences alone. (This early model is an RNN, not a Transformer, and it computes its scores with a small network instead of a dot product. Its weights play the same role as the rows of the softmax above.)
<span class="nb-credit">Source: Bahdanau, Cho and Bengio (2014), <a href="https://arxiv.org/abs/1409.0473">Neural Machine Translation by Jointly Learning to Align and Translate</a>, Fig. 3(a).</span></figcaption>
</figure>

## Sharing keys and values with MQA and GQA
When a model generates text, each new token attends to all previous tokens. Because of the causal mask, earlier tokens never see the new one, so their keys and values do not change. They are stored in a [[KV Cache]] instead of being computed again. Per token, the cache holds a key and a value (hence the factor 2) for every layer and every head:

$$
\text{bytes per token} = 2 \times \text{layers} \times h_{kv} \times d_k \times \text{bytes per number} ,
$$

where $$h_{kv}$$ is the number of key/value heads. At every generation step the whole cache is read from memory, so a large cache slows generation down: reading memory usually takes longer than the calculations ([[Arithmetic Intensity and the Roofline Model]]). It also limits how many texts fit on the GPU at the same time. Two variants of multi-head attention make it smaller:

- **Multi-head attention (MHA):** every query head has its own key and value head, $$h_{kv} = h$$.
- **Multi-query attention (MQA):** all $$h$$ query heads share *one* key head and one value head, $$h_{kv} = 1$$. The cache shrinks by a factor $$h$$, at some cost in quality.
- **Grouped-query attention (GQA):** the query heads are split into $$g$$ groups and each group shares one key/value head, $$h_{kv} = g$$. It lies between the two: $$g = h$$ is MHA and $$g = 1$$ is MQA. Its quality stays close to MHA.

Query heads that share keys and values still have their own queries, so they still get different scores and weights.

As an example, take Llama 2 70B, an open language model with 70 billion parameters. It has 80 layers, 64 query heads of size $$d_k = 128$$, and 8 key/value (KV) heads, so each KV head serves 8 query heads. In the number format bf16 (2 bytes per number) the cache costs $$2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$$ bytes (320 KiB) per token. For a sequence of 4,096 tokens that is $$4{,}096 \times 320$$ KiB = 1.25 GiB. With 64 KV heads it would be 8 times as much, 10 GiB per sequence. GQA also makes $$W_K$$ and $$W_V$$ smaller: with $$g$$ KV heads they need only $$g d_k$$ columns instead of $$h d_k$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":80,"kv_heads":8,"head_dim":128,"context":4096,"batch":1,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Try it: the KV cache of Llama 2 70B (80 layers, 8 KV heads of size 128, bf16) for one 4,096-token sequence is 1.25 GiB. Raise KV heads to 64 (plain multi-head attention) and it grows 8×; then raise the batch (the number of sequences processed at the same time) to see why serving many users with long texts needs GQA.</figcaption>
</figure>

Sharing heads is not the only way to shrink the cache. **Multi-head latent attention (MLA)** keeps separate keys and values for every head but stores them compressed: each layer caches little more than one short vector per token, and learned matrices rebuild all the keys and values from it. In DeepSeek-V2, which introduced it, a layer with 128 heads needs only as much cache as GQA with about two KV heads (see [[KV Cache#Making the cache smaller|KV Cache]]).

## The quadratic cost
Every token is compared with every token, so $$Q K^\top$$ is an $$n \times n$$ matrix. With 1,000 tokens that is 1 million scores per head; with 2,000 tokens it is 4 million. Doubling the context length quadruples this part. Each score is a dot product of $$d_k = d/h$$ numbers. Over all $$h$$ heads the time therefore grows in proportion to $$n^2 d$$, written $$O(n^2 d)$$, and each head has $$n^2$$ scores to store.

**When does this part dominate?** One attention layer has two kinds of work:

- Computing the scores $$Q K^\top$$ and averaging the values with the weights, $$\alpha V$$, are two matrix products of about $$2 n^2 d$$ FLOPs each, so $$4 n^2 d$$ together. (The 2 counts one multiplication and one addition.)
- The four projections $$W_Q$$, $$W_K$$, $$W_V$$ and $$W_O$$ multiply an $$n \times d$$ matrix by a $$d \times d$$ one, $$2 n d^2$$ FLOPs each. Together they cost $$8 n d^2$$, which grows only in proportion to $$n$$.

Setting $$4 n^2 d = 8 n d^2$$ gives $$n = 2d$$. For texts longer than that (8,192 tokens for $$d = 4096$$), the quadratic part is the larger one. Two details move this point. In a Transformer every attention layer is followed by a small feedforward network, the MLP, which costs another $$16 n d^2$$. With it, the two parts are equal at $$n = 6d$$. And with a causal mask half of the scores are not needed. Code that skips them halves the quadratic part, and the point moves to $$n = 12d$$. Beyond it, doubling the length of a text makes it almost four times as expensive.

Storing the scores is a problem of its own: for 100,000 tokens, one head would have 10 billion of them. [[FlashAttention]] computes exactly the same result in small pieces and never stores the whole $$n \times n$$ matrix. It still needs all $$n^2$$ dot products. During generation the [[KV Cache]] of the previous section helps: a new token is compared only with the $$n$$ stored keys, so the attention step costs $$O(n d)$$ per token instead of $$O(n^2 d)$$.

**Looking at fewer tokens.** Other designs change what is computed. *Sliding-window* attention lets a token see only the last $$W$$ tokens. Each token then needs $$W$$ scores instead of $$n$$, which costs $$O(n W d)$$. *Sparse* attention attends to a chosen subset, for example the past tokens that a cheap first score ranks highest. *Linear attention* and [[State-Space Models]] do not keep all past keys and values. Like an RNN, they summarize the past in a state of fixed size. Each of these can miss a detail far back in the text, or remember it only roughly, where full attention, which compares every pair, would find it. Many recent large models therefore [[State-Space Models#Hybrids|mix them]]: most layers use a cheap variant, and every few layers one with full or sparse attention can still reach any token ([[Long Context#Attending to fewer tokens|Long Context]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">With $$d_k = 4$$, a query $$q = (1, 1, 0, 0)$$ attends to two tokens with keys $$k_1 = (1, 1, 0, 0)$$, $$k_2 = (0, 0, 1, 1)$$ and values $$v_1 = (1, 0)$$, $$v_2 = (0, 1)$$. Compute the output.</summary>

Scaled scores: $$q^\top k_1 / \sqrt 4 = (1 \cdot 1 + 1 \cdot 1)/2 = 1$$ and $$q^\top k_2 / \sqrt 4 = 0/2 = 0$$. Softmax: $$e/(e + 1) \approx 0.731$$ and $$1/(e + 1) \approx 0.269$$. Output: $$0.731\, v_1 + 0.269\, v_2 = (0.731, 0.269)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model has 32 layers, 32 query heads of size 128 and 8 key/value heads, and stores its cache in bf16. How large is the KV cache for one 8,192-token sequence, and how large would it be with plain multi-head attention?</summary>

Per token, 2 (key and value) × layers × KV heads × head size × 2 bytes: $$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$$ bytes (128 KiB). For 8,192 tokens that is $$2^{17} \cdot 2^{13} = 2^{30}$$ bytes, 1 GiB. With 32 KV heads it would be 4 times larger, 4 GiB.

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
