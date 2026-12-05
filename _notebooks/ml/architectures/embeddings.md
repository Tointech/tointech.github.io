---
title: Embeddings
status: leaf
updated: 2026-12-05
order: 3
tags: [deep-learning, nlp]
aliases: [Embedding, Word Embeddings]
---
> **Why it matters.** Networks compute with vectors, but words, users, products and image patches are discrete things. An embedding maps each discrete item to a learned vector so that similar items get similar vectors. It is the first layer of every language model, and "find the nearest embedding" is the core of search, recommendation and retrieval.

**Builds on:** [[Vectors]] · [[Dot Product and Norms]] · [[Matrices]] · [[Cosine Similarity]] · [[Neural Networks]]<br>**Leads to:** [[Attention]] · [[Positional Encoding]] · [[Transformer]] · [[Language Models]] · [[Contrastive Learning]] · [[CLIP]]
{: .nb-path}

## Intuition
The simplest way to feed the word "cat" to a network is a **one-hot** vector: a vector as long as the vocabulary, all zeros except a 1 in the slot for "cat". This works, but it says nothing about meaning: "cat" and "dog" are exactly as different as "cat" and "banana" (every pair of one-hot vectors is orthogonal).

An embedding instead gives every word a short, dense vector, say 300 or 4096 numbers, whose values are *learned*. Training pushes words that appear in similar contexts ("I fed my ___") toward similar vectors, so meaning becomes geometry: similar words are close, and some relations become directions (the step from "man" to "woman" is roughly the step from "king" to "queen").

## The idea
With a vocabulary of $$V$$ items and embedding dimension $$d$$, an embedding layer is just a matrix

$$
E \in \mathbb{R}^{V \times d}, \qquad \text{embed}(i) = E_{i,:} = e_i^\top E ,
$$

where row $$i$$ is the vector of item $$i$$ and $$e_i$$ is the one-hot vector for $$i$$. Multiplying a one-hot vector by $$E$$ simply selects a row, so in code it is implemented as a table lookup (`nn.Embedding`), never as a real matrix product.

- The rows of $$E$$ are ordinary parameters, trained by [[Backpropagation]] together with the rest of the network; only the rows of items in the mini-batch receive a gradient.
- Similarity between items is measured with the dot product or [[Cosine Similarity]] $$\cos(u, v) = u^\top v / (\lVert u \rVert \lVert v \rVert)$$.
- How the vectors are learned depends on the task: word2vec predicts nearby words, a language model predicts the next token, a contrastive model (such as CLIP) pulls matching image–text pairs together. The lookup is the same in all cases.

Language models usually embed **tokens** (sub-word pieces) rather than whole words, and many tie the output layer to $$E$$: the score of next token $$j$$ is the dot product of the final hidden state with row $$j$$ of $$E$$.

<figure class="nb-fig">
<svg viewBox="0 0 520 300" width="520" role="img" aria-label="Two-dimensional projection of toy word embeddings in which people, animals and fruit form three clusters">
<line class="grid" x1="20" y1="288" x2="500" y2="288"/><line class="grid" x1="20" y1="10" x2="20" y2="288"/>
<line class="cm dash" x1="104.9" y1="156.3" x2="193.0" y2="163.6"/>
<line class="cm dash" x1="40.0" y1="127.1" x2="139.8" y2="133.1"/>
<circle class="f1" cx="40.0" cy="127.1" r="5"/><text class="t tc" x="40.0" y="117.1">king</text>
<circle class="f1" cx="139.8" cy="133.1" r="5"/><text class="t" x="147.8" y="137.1">queen</text>
<circle class="f1" cx="104.9" cy="156.3" r="5"/><text class="t tc" x="104.9" y="146.3">man</text>
<circle class="f1" cx="193.0" cy="163.6" r="5"/><text class="t" x="201.0" y="167.6">woman</text>
<circle class="f2" cx="365.7" cy="267.5" r="5"/><text class="t" x="373.7" y="271.5">cat</text>
<circle class="f2" cx="408.0" cy="270.0" r="5"/><text class="t" x="416.0" y="274.0">dog</text>
<circle class="f2" cx="357.7" cy="218.2" r="5"/><text class="t" x="365.7" y="222.2">horse</text>
<circle class="f2" cx="337.7" cy="256.9" r="5"/><text class="t" x="345.7" y="260.9">cow</text>
<circle class="f3" cx="408.7" cy="63.4" r="5"/><text class="t" x="416.7" y="67.4">apple</text>
<circle class="f3" cx="383.4" cy="49.3" r="5"/><text class="t" x="391.4" y="53.3">banana</text>
<circle class="f3" cx="420.0" cy="30.0" r="5"/><text class="t" x="428.0" y="34.0">grape</text>
<circle class="f3" cx="343.3" cy="89.7" r="5"/><text class="t" x="351.3" y="93.7">lemon</text>
<text class="ts" x="400" y="299">PCA direction 1 →</text><text class="ts" x="26" y="22">PCA direction 2 ↑</text>
</svg>
<figcaption>Figure 1. Toy word embeddings: each word gets a 7-feature vector (royal, person, male, animal, pet, fruit, sweet) plus small noise, projected to 2-D with PCA. People, animals and fruit form separate clusters, and the step man → woman is nearly parallel to king → queen. Real learned embeddings show the same effects in hundreds of dimensions.</figcaption>
</figure>

## Worked example
Vocabulary of 4 words with $$d = 3$$; row $$i$$ of $$E$$ is word $$i$$'s vector:

$$
E = \begin{pmatrix} 0.2 & 0.1 & 0.0 \\ 0.9 & 0.8 & 0.1 \\ 0.8 & 0.9 & 0.2 \\ 0.1 & 0.2 & 0.9 \end{pmatrix} \quad \begin{matrix} \text{the} \\ \text{cat} \\ \text{dog} \\ \text{apple} \end{matrix}
$$

**Lookup.** "cat" is index 1 (counting from 0), with one-hot vector $$e_1 = (0, 1, 0, 0)$$. Then $$e_1^\top E = (0.9, 0.8, 0.1)$$, the second row.

**Similarity.** Norms: $$\lVert \text{cat} \rVert = \sqrt{0.81 + 0.64 + 0.01} = \sqrt{1.46} \approx 1.208$$, $$\lVert \text{dog} \rVert = \sqrt{1.49} \approx 1.221$$, $$\lVert \text{apple} \rVert = \sqrt{0.86} \approx 0.927$$.

- $$\text{cat} \cdot \text{dog} = 0.72 + 0.72 + 0.02 = 1.46$$, so $$\cos = 1.46 / (1.208 \cdot 1.221) \approx 0.99$$.
- $$\text{cat} \cdot \text{apple} = 0.09 + 0.16 + 0.09 = 0.34$$, so $$\cos = 0.34 / (1.208 \cdot 0.927) \approx 0.30$$.

"cat" is far more similar to "dog" than to "apple", which the one-hot encoding (cosine 0 for every pair) could never express.

**Size.** A vocabulary of 50,000 tokens with $$d = 768$$ has $$50{,}000 \times 768 = 38.4$$ million embedding parameters, about 154 MB in 32-bit floats. In small language models the embedding table can be a third of all parameters.

## Where it shows up
- [[Attention]] compares embedded tokens with dot products to decide which tokens to mix together.
- [[Positional Encoding]] adds a position vector to each token embedding, since the lookup itself ignores word order.
- The [[Transformer]] and [[Language Models]] start with an embedding lookup and often end with the same matrix as the output layer.
- Retrieval and recommendation embed queries and items in one space and return [[k-Nearest Neighbors|nearest neighbours]] by [[Cosine Similarity]].
- [[Autoencoders and VAEs]] learn embeddings (latent codes) of whole images.
- [[Contrastive Learning]] trains embeddings without labels by pulling matching pairs together; [[CLIP]] puts images and captions in one shared embedding space.

## Pitfalls
- **Reading too much into analogies.** king − man + woman ≈ queen works for some relations and some embeddings; it is a striking illustration, not a reliable law.
- **Comparing raw dot products.** Frequent words often get larger norms; use cosine similarity (or normalize) when you want "similar meaning".
- **Bias.** Embeddings learned from text absorb the associations in that text, including social stereotypes.

## Learn more
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the first lectures and notes on word vectors and word2vec.
- [Dive into Deep Learning](https://d2l.ai/): the Natural Language Processing: Pretraining chapter (word2vec, GloVe, subword embeddings) with code.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): the makemore MLP lecture trains a character embedding table and plots it in 2-D.
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): how token embeddings enter the encoder.
