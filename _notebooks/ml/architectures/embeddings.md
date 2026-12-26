---
title: Embeddings
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 3
tags: [deep-learning, nlp]
aliases: [Embedding, Word Embeddings]
---
> **Why it matters.** Networks compute with vectors, but words, users, products and image patches are discrete things. An embedding maps each discrete item to a learned vector so that similar items get similar vectors. It is the first layer of every language model, and "find the nearest embedding" is the core of search, recommendation and retrieval.

**Builds on:** [[Vectors]] · [[Dot Product and Norms]] · [[Matrices]] · [[Cosine Similarity]] · [[Neural Networks]]<br>**Leads to:** [[Attention]] · [[Positional Encoding]] · [[Transformer]] · [[Language Models]] · [[Contrastive Learning]] · [[CLIP]] · [[Graph Neural Networks]]
{: .nb-path}

## From one-hot vectors to learned vectors
The simplest way to feed the word "cat" to a network is a **one-hot** vector: a vector as long as the vocabulary, all zeros except a 1 in the slot for "cat". This works, but it says nothing about meaning: "cat" and "dog" are exactly as different as "cat" and "banana" (every pair of one-hot vectors is orthogonal).

An embedding instead gives every word a short, dense vector, say 300 or 4096 numbers, whose values are *learned*. Training pushes words that appear in similar contexts ("I fed my ___") toward similar vectors, so meaning becomes geometry: similar words are close, and some relations become directions (the step from "man" to "woman" is roughly the step from "king" to "queen").

## An embedding is a lookup table
With a vocabulary of $$V$$ items and embedding dimension $$d$$, an embedding layer is just a matrix

$$
E \in \mathbb{R}^{V \times d}, \qquad \text{embed}(i) = E_{i,:} = e_i^\top E ,
$$

where row $$i$$ is the vector of item $$i$$ and $$e_i$$ is the one-hot vector for $$i$$. Multiplying a one-hot vector by $$E$$ simply selects a row, so in code it is implemented as a table lookup (`nn.Embedding`), never as a real matrix product.

- The rows of $$E$$ are ordinary parameters, trained by [[Backpropagation]] together with the rest of the network; through this lookup, only the rows of items in the mini-batch receive a gradient.
- Similarity between items is measured with the dot product or [[Cosine Similarity]] $$\cos(u, v) = u^\top v / (\lVert u \rVert \lVert v \rVert)$$.

## Cosine similarity on a toy table, by hand
Vocabulary of 4 words with $$d = 3$$; row $$i$$ of $$E$$ is word $$i$$'s vector:

$$
E = \begin{pmatrix} 0.2 & 0.1 & 0.0 \\ 0.9 & 0.8 & 0.1 \\ 0.8 & 0.9 & 0.2 \\ 0.1 & 0.2 & 0.9 \end{pmatrix} \quad \begin{matrix} \text{the} \\ \text{cat} \\ \text{dog} \\ \text{apple} \end{matrix}
$$

**Lookup.** "cat" is index 1 (counting from 0), with one-hot vector $$e_1 = (0, 1, 0, 0)$$. Then $$e_1^\top E = (0.9, 0.8, 0.1)$$, the second row.

**Similarity.** Norms: $$\lVert \text{cat} \rVert = \sqrt{0.81 + 0.64 + 0.01} = \sqrt{1.46} \approx 1.208$$, $$\lVert \text{dog} \rVert = \sqrt{1.49} \approx 1.221$$, $$\lVert \text{apple} \rVert = \sqrt{0.86} \approx 0.927$$.

- $$\text{cat} \cdot \text{dog} = 0.72 + 0.72 + 0.02 = 1.46$$, so $$\cos = 1.46 / (1.208 \cdot 1.221) \approx 0.99$$.
- $$\text{cat} \cdot \text{apple} = 0.09 + 0.16 + 0.09 = 0.34$$, so $$\cos = 0.34 / (1.208 \cdot 0.927) \approx 0.30$$.

"cat" is far more similar to "dog" than to "apple", which the one-hot encoding (cosine 0 for every pair) could never express.

Similarity is usually measured with [[Cosine Similarity]] rather than the raw dot product, because a vector's norm also reflects things other than meaning, such as how often the item occurs in the training data, and normalizing removes that effect when you want "similar meaning".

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

The parallel steps in Figure 1 are the famous *king − man + woman ≈ queen* effect. Do not read too much into it: it works for some relations and some embeddings; it is a striking illustration, not a reliable law.

## Where the geometry comes from
Why should training put "cat" next to "dog"? The answer is the *distributional hypothesis*: words that occur in similar contexts tend to have similar meanings ("you shall know a word by the company it keeps"). Gradient descent turns that into geometry, and word2vec shows the mechanism most clearly.

**Skip-gram with negative sampling.** Every word $$w$$ gets two vectors: $$v_w$$ (used when it is the centre word) and $$u_w$$ (used when it is a context word). For each pair $$(w, c)$$ that occurs within a few words of each other, and $$k$$ random "negative" words $$n_1, \dots, n_k$$, the loss is

$$
\ell = -\log \sigma(u_c^\top v_w) - \sum_{i=1}^{k} \log \sigma(-u_{n_i}^\top v_w) ,
$$

where $$\sigma$$ is the [[Sigmoid]]: the model should score the real pair high and the random pairs low. Using $$\frac{d}{dx} \log \sigma(x) = 1 - \sigma(x)$$ and $$\frac{d}{dx} \log \sigma(-x) = -\sigma(x)$$, the gradient with respect to the centre vector is

$$
\frac{\partial \ell}{\partial v_w} = -\big(1 - \sigma(u_c^\top v_w)\big)\, u_c + \sum_{i=1}^{k} \sigma(u_{n_i}^\top v_w)\, u_{n_i} .
$$

A gradient step $$v_w \leftarrow v_w - \eta\, \partial \ell / \partial v_w$$ therefore moves $$v_w$$ *toward* the context vector $$u_c$$ (strongly when the model still underrates the pair, i.e. when $$\sigma(u_c^\top v_w)$$ is small) and *away from* the random words' vectors. Over many updates, each word's vector is pulled toward the context vectors of the words it appears with. "cat" and "dog" share contexts ("fed", "pet", "vet"), so they are pulled toward the same targets and end up close; "apple" is pulled elsewhere.

Skip-gram is one of the two models of the original word2vec paper (Figure 2); the other, CBOW, runs the prediction the other way.

<figure class="nb-fig">
<img src="/assets/img/notebook/embeddings-word2vec.png" alt="Two network diagrams. Left, CBOW: four input boxes w(t-2), w(t-1), w(t+1), w(t+2) feed arrows into one projection box marked SUM, which feeds an output box w(t). Right, Skip-gram: one input box w(t) feeds a projection box, which sends arrows to four output boxes w(t-2), w(t-1), w(t+1), w(t+2)." width="600" loading="lazy">
<figcaption>Figure 2. The two word2vec models. CBOW (left) combines the vectors of the surrounding words w(t−2) … w(t+2) and predicts the centre word w(t); skip-gram (right) uses the centre word's vector to predict each surrounding word. The projection layer is only the embedding lookup, with no nonlinearity, which is what made training on billions of words cheap. Negative sampling, the loss above, came in a follow-up paper the same year.
<span class="nb-credit">Source: Mikolov, Chen, Corrado and Dean (2013), <a href="https://arxiv.org/abs/1301.3781">Efficient Estimation of Word Representations in Vector Space</a>, Fig. 1.</span></figcaption>
</figure>

**The same mechanism in a language model.** The output layer scores token $$j$$ with $$e_j^\top h_t$$, where $$h_t$$ summarizes the context. With softmax and cross-entropy, the gradient for row $$e_j$$ is $$(p_j - y_j)\, h_t$$ (predicted minus true probability, see [[Softmax]]): the correct token's row moves toward the context vector $$h_t$$, and every other row moves away in proportion to the probability it wrongly received. Tokens that are predicted from similar contexts end up with similar rows. Only the notion of context changes between methods: word2vec uses a window of nearby words, a language model the whole prefix, a contrastive model (such as CLIP) a matching image. Figure 3 shows the outcome in a small character-level model.

<figure class="nb-fig">
<img src="/assets/img/notebook/embeddings-makemore-2d.png" alt="Scatter plot of 27 labelled dots, the 26 lowercase letters and a period, at their learned 2-D embedding coordinates. The vowels a, e, i, o and u sit together at the far left; q lies alone at the far right, g alone at the top, and the period near the bottom." width="400" loading="lazy">
<figcaption>Figure 3. Geometry that comes from training rather than from hand-made features: the 2-D embedding table of a small character-level language model (an MLP that predicts the next letter of a name from the previous three) after training on names from a list of about 32,000. The vowels, which occur in similar contexts, end up close together; the rare letter q, and the token “.” that marks where a name starts and ends, sit apart.
<span class="nb-credit">Source: Karpathy (2022), <a href="https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part2_mlp.ipynb">Neural Networks: Zero to Hero, makemore part 2 (MLP)</a>. MIT.</span></figcaption>
</figure>

## Static versus contextual embeddings
The table gives each token *one* vector, whatever its context. "bank" in "river bank" and in "bank account" gets the same row, a blend of both senses. That is a **static** embedding.

Inside a [[Transformer]], the layers above the table fix this: [[Attention]] mixes information from the surrounding tokens into each position, so the hidden state of "bank" after a few layers differs between the two sentences. These hidden states are **contextual** embeddings, and they are what modern systems use as representations. To get one vector for a whole text (for search, say), one pools the hidden states (for example, averages them) or reads off a special token's state, and usually fine-tunes the model with [[Contrastive Learning]] so that similar texts land close together.

## Embeddings in language models
Language models usually embed **tokens** (sub-word pieces) rather than whole words, and many tie the output layer to $$E$$: the score of next token $$j$$ is the dot product of the final hidden state with row $$j$$ of $$E$$.

Weight tying saves parameters, which matters because the table is large. A vocabulary of 50,000 tokens with $$d = 768$$ has $$50{,}000 \times 768 = 38.4$$ million embedding parameters, about 154 MB in 32-bit floats. In small language models the embedding table can be a third of all parameters.

## Nearest neighbours: search, retrieval and shared spaces
Once items live in one vector space, "find similar items" becomes "find the nearest vectors". Retrieval and recommendation embed queries and items in one space and return [[k-Nearest Neighbors|nearest neighbours]] by [[Cosine Similarity]]. [[Contrastive Learning]] trains embeddings without labels by pulling matching pairs together; [[CLIP]] puts images and captions in one shared embedding space.

One caution applies everywhere: embeddings learned from text absorb the associations in that text, including social stereotypes, and nearest-neighbour search faithfully reproduces them.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Three items have embeddings $$a = (1, 2, 2)$$, $$b = (2, 1, 2)$$ and $$c = (2, -2, 1)$$. Compute the cosine similarity of $$a$$ with $$b$$ and of $$a$$ with $$c$$.</summary>

All three have norm 3. $$a \cdot b = 2 + 2 + 4 = 8$$, so $$\cos(a, b) = 8/9 \approx 0.89$$. $$a \cdot c = 2 - 4 + 2 = 0$$, so $$\cos(a, c) = 0$$: $$a$$ and $$c$$ are orthogonal, as every pair of one-hot vectors would be.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Nobody tells word2vec that "cat" and "dog" are related. Why do their vectors still end up close?</summary>

Each gradient step pulls a word's vector toward the context vectors of the words it appears with. "cat" and "dog" occur in similar contexts ("fed", "pet", "vet"), so they are pulled toward the same targets and end up near each other (see [Where the geometry comes from](#where-the-geometry-comes-from)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Does a language model's embedding table give "bank" different vectors in "river bank" and in "bank account"?</summary>

No. The table has one row per token, so both get the same static vector, a blend of both senses. The difference appears only in the hidden states after the [[Attention]] layers have mixed in the surrounding tokens: those are the contextual embeddings.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A language model has a vocabulary of 32,000 tokens and $$d = 4096$$. How many parameters does its embedding table hold, and how much does an untied output layer add?</summary>

$$32{,}000 \times 4096 = 131{,}072{,}000$$, about 131 million parameters (about 262 MB in bf16). An untied output layer is another matrix of the same size, so tying the two saves those 131 million.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A search system ranks documents by the raw dot product of embeddings, and the same few very common items come out on top for almost every query. What is a likely cause and fix?</summary>

The dot product grows with the vectors' norms, and frequent items often get larger norms, so they score high against everything. Rank by [[Cosine Similarity]] instead (or normalize all embeddings to unit length), which compares only directions.

</details>

## Learn more
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the first lectures and notes on word vectors and word2vec.
- [Dive into Deep Learning](https://d2l.ai/): the Natural Language Processing: Pretraining chapter (word2vec, GloVe, subword embeddings) with code.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): the makemore MLP lecture trains a character embedding table and plots it in 2-D.
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): how token embeddings enter the encoder.
