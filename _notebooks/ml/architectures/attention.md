---
title: Attention
status: leaf
updated: 2026-12-05
order: 4
tags: [deep-learning, nlp]
---
> **Why it matters.** The meaning of a word depends on other words, sometimes far away: in "the animal didn't cross the street because it was too tired", *it* refers to *animal*. Attention lets every token look directly at every other token and pull in information from the relevant ones, with weights learned from data. It replaced the step-by-step memory of [[RNN|recurrent networks]] and is the core operation of the [[Transformer]].

**Builds on:** [[Dot Product]] · [[Matrices]] · [[Softmax]] · [[Embeddings]] · [[RNN]]<br>**Leads to:** [[Positional Encoding]] · [[Transformer]] · [[Language Models]]
{: .nb-path}

## Intuition
Think of a **soft dictionary lookup**. Every token publishes a **key** ("what I contain") and a **value** ("what I will hand over if you pick me"). A token that wants information sends a **query** ("what I am looking for"). The query is compared with every key by a dot product; good matches get high scores. Instead of picking only the best match, as a real dictionary would, attention takes a weighted *average* of all the values, with weights from a [[Softmax]] over the scores.

So the new representation of *it* becomes mostly the value of *animal*, plus a little of everything else. Because the weights are smooth functions of the queries and keys, the whole thing is differentiable and the network learns what to look for.

## The idea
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

**Why divide by √d_k?** If the entries of $$q$$ and $$k$$ are independent with mean 0 and variance 1, then $$q^\top k$$ has variance $$d_k$$. With $$d_k = 64$$ the raw scores would be about ±8, the softmax would put almost all weight on one token, and its gradient would nearly vanish. Dividing by $$\sqrt{d_k}$$ brings the variance back to 1.

**Masking.** In a language model, token $$i$$ must not see future tokens. A *causal mask* sets $$s_{ij} = -\infty$$ for $$j > i$$ before the softmax, which makes those weights exactly 0.

**Multi-head attention.** Run $$h$$ attention operations in parallel, each with its own $$W_Q, W_K, W_V$$ of width $$d_k = d/h$$, concatenate the $$h$$ outputs and mix them with one more matrix $$W_O \in \mathbb{R}^{d \times d}$$. Different heads learn different relations (previous token, syntactic head, coreference, ...).

**Cost.** $$Q K^\top$$ is an $$n \times n$$ matrix, and each entry is a dot product of length $$d$$, so attention costs $$O(n^2 d)$$ time and stores $$O(n^2)$$ scores per head. Doubling the context length quadruples the cost. This quadratic term is why long contexts are expensive.

**Numerical stability.** $$\exp(s)$$ overflows for large scores. Implementations subtract the row maximum first, $$\mathrm{softmax}(s) = \mathrm{softmax}(s - \max_j s_j)$$, which changes nothing mathematically but keeps every exponent ≤ 0; see [[Numerical Stability]].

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
<figcaption>Figure 1. Attention weights for the worked example below (rows: the token doing the looking; columns: the token being looked at). The query of "sat" matches the key of "cat" best, so 77% of its output comes from the value of "cat". Darker = larger weight.</figcaption>
</figure>

## Worked example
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

The stable way gives the same row for "sat": subtract the max 2.828 to get exponents $$(-2.828, 0, -1.414)$$, i.e. $$(0.059, 1, 0.243) / 1.302 = (0.045, 0.768, 0.187)$$.

**3. Weighted sum of values.**

- the: $$0.401 \cdot (0,1) + 0.198 \cdot (1,0) + 0.401 \cdot (1,1) = (0.599, 0.802)$$
- cat: $$0.140 \cdot (0,1) + 0.576 \cdot (1,0) + 0.284 \cdot (1,1) = (0.860, 0.424)$$
- sat: $$0.045 \cdot (0,1) + 0.768 \cdot (1,0) + 0.187 \cdot (1,1) = (0.955, 0.232)$$

The output for "sat" is now close to the value of "cat", $$(1, 0)$$: the verb has pulled in information about its subject.

<figure class="nb-fig">
<div class="nb-widget" data-widget="attention" data-config='{"tokens":["the","cat","sat"],"scores":[[0.707,0,0.707],[0,1.414,0.707],[0,2.828,1.414]],"causal":false}'></div>
<figcaption>Try it: the scaled scores QKᵀ/√2 from step 1 of the worked example. Hover a row to see its softmax weights; the row for "sat" should read 0.045, 0.768, 0.187. Turn on the causal mask: "the" can now only attend to itself (weight 1), and "cat" renormalises over "the" and "cat" to 0.20 and 0.80.</figcaption>
</figure>

## Where it shows up
- The [[Transformer]] is built from multi-head self-attention plus an MLP, repeated many times.
- Attention by itself ignores word order (shuffle the tokens and the outputs just shuffle along), which is why [[Positional Encoding]] is needed.
- [[Language Models]] use causal (masked) self-attention so each token only sees the past.
- [[FlashAttention]] computes exactly the same result without ever storing the $$n \times n$$ score matrix; the [[KV Cache]] stores past keys and values so generating each new token costs $$O(n d)$$ instead of recomputing everything.
- Cross-attention (queries from one sequence, keys and values from another) is how text prompts steer [[Diffusion Models]].

## Pitfalls
- **Forgetting the √d_k scaling,** which gives near one-hot weights and tiny gradients at initialization.
- **Masking after the softmax.** Zeroing weights after normalising leaves rows that no longer sum to 1; mask the *scores* with −∞ before it.
- **Reading weights as explanations.** Attention weights show where information was mixed from in one layer, not why the model made its prediction.

## Learn more
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): the self-attention and multi-head sections, step by step with pictures.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): the `attention` function and multi-headed attention in about 30 lines of PyTorch.
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the lecture on self-attention and Transformers.
- [Lilian Weng, Attention? Attention!](https://lilianweng.github.io/posts/2018-06-24-attention/): the history from RNN attention to self-attention, with the many scoring variants.
- [Dive into Deep Learning](https://d2l.ai/): the Attention Mechanisms and Transformers chapter, with runnable code.
