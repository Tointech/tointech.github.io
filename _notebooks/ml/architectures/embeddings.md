---
title: Embeddings
updated: 2027-01-02
order: 3
tags: [deep-learning, nlp]
aliases: [Embedding, Word Embeddings]
---
> **Why it matters.** Networks compute with vectors, but words, users and products are not numbers. An embedding gives each such item a learned vector, so that similar items get similar vectors. It is the first layer of every language model. Many search and recommendation systems also rest on it: they embed the query and all items, and return the items whose vectors are nearest to the query's.

**Builds on:** [[Vectors]] · [[Dot Product and Norms]] · [[Matrices]] · [[Cosine Similarity]] · [[Neural Networks]]<br>**Leads to:** [[Attention]] · [[Positional Encoding]] · [[Transformer]] · [[Language Models]] · [[Contrastive Learning]] · [[CLIP]] · [[Graph Neural Networks]]
{: .nb-path}

## From one-hot vectors to learned vectors
The simplest way to feed the word "cat" to a network is a **one-hot** vector: a vector with one slot for every word in the vocabulary (the list of all words the model knows), all zeros except a 1 in the slot for "cat". This works, but it says nothing about meaning. The 1s of two different words never sit in the same slot, so the dot product of their vectors is always 0. "cat" and "dog" are therefore exactly as different as "cat" and "banana".

An embedding instead gives every word a vector of, say, 300 or 4096 numbers, whose values are *learned*. That is short compared with a one-hot vector, which needs 50,000 slots for a vocabulary of 50,000 words. It is also *dense*: most of its entries are not zero. Training pushes words that appear in similar contexts ("I fed my ___") toward similar vectors, so meaning becomes geometry: similar words are close, and some relations become directions (the step from "man" to "woman" is roughly the step from "king" to "queen").

## An embedding is a lookup table
With a vocabulary of $$V$$ items and embedding dimension $$d$$, an embedding layer is a matrix $$E$$ with one row per item and $$d$$ columns:

$$
E \in \mathbb{R}^{V \times d}, \qquad \text{embed}(i) = E_{i,:} = e_i^\top E ,
$$

where $$E_{i,:}$$ means "row $$i$$ of $$E$$". This row is the vector of item $$i$$, and $$e_i$$ is the one-hot vector for $$i$$. Multiplying $$e_i^\top$$ by $$E$$ multiplies row $$i$$ by 1 and every other row by 0, so the result is row $$i$$. Code therefore skips the multiplication and reads the row straight from the table (`nn.Embedding` in PyTorch).

- The rows of $$E$$ are ordinary parameters, trained by [[Backpropagation]] together with the rest of the network; in each training step, this lookup gives a gradient only to the rows of items that occur in the current mini-batch, because the other rows were not used.
- Similarity between items is measured with the dot product or with [[Cosine Similarity]], $$\cos(u, v) = u^\top v / (\lVert u \rVert \lVert v \rVert)$$. It divides the dot product by both lengths, so only the directions count: 1 means the same direction, 0 means perpendicular.

## Cosine similarity on a toy table, by hand
Take a vocabulary of 4 words and $$d = 3$$. The numbers are made up for this example; in a real model they come from training. Row $$i$$ of $$E$$ is the vector of word $$i$$:

$$
E = \begin{pmatrix} 0.2 & 0.1 & 0.0 \\ 0.9 & 0.8 & 0.1 \\ 0.8 & 0.9 & 0.2 \\ 0.1 & 0.2 & 0.9 \end{pmatrix} \quad \begin{matrix} \text{the} \\ \text{cat} \\ \text{dog} \\ \text{apple} \end{matrix}
$$

**Lookup.** "cat" is index 1 (counting from 0), with one-hot vector $$e_1 = (0, 1, 0, 0)$$. Then $$e_1^\top E = (0.9, 0.8, 0.1)$$, the second row.

**Similarity.** Norms: $$\lVert \text{cat} \rVert = \sqrt{0.81 + 0.64 + 0.01} = \sqrt{1.46} \approx 1.208$$, $$\lVert \text{dog} \rVert = \sqrt{0.64 + 0.81 + 0.04} = \sqrt{1.49} \approx 1.221$$, $$\lVert \text{apple} \rVert = \sqrt{0.01 + 0.04 + 0.81} = \sqrt{0.86} \approx 0.927$$.

- $$\text{cat} \cdot \text{dog} = 0.9 \cdot 0.8 + 0.8 \cdot 0.9 + 0.1 \cdot 0.2 = 0.72 + 0.72 + 0.02 = 1.46$$, so $$\cos = 1.46 / (1.208 \cdot 1.221) \approx 0.99$$.
- $$\text{cat} \cdot \text{apple} = 0.9 \cdot 0.1 + 0.8 \cdot 0.2 + 0.1 \cdot 0.9 = 0.09 + 0.16 + 0.09 = 0.34$$, so $$\cos = 0.34 / (1.208 \cdot 0.927) \approx 0.30$$.

"cat" is far more similar to "dog" than to "apple", which the one-hot encoding (cosine 0 for every pair) could never express.

Similarity is usually measured with [[Cosine Similarity]] rather than with the dot product alone. A vector's length also depends on things other than meaning, such as how often the item occurs in the training data. Longer vectors get larger dot products with everything. Dividing by the lengths removes that effect.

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
<figcaption>Figure 1. Toy word embeddings: each word gets a hand-made vector of 7 features (royal, person, male, animal, pet, fruit, sweet) plus small random noise. [[PCA]], which finds the directions in which the points differ most, reduces the 7 numbers to 2 so that they can be drawn. People, animals and fruit form separate clusters, and the step man → woman is nearly parallel to king → queen. Real learned embeddings show the same effects in hundreds of dimensions.</figcaption>
</figure>

The parallel steps in Figure 1 are the famous *king − man + woman ≈ queen* effect. The difference woman − man is the step from "man" to "woman". Add this step to the vector of "king", and you land near the vector of "queen". This works for some relations and in some embeddings, but not reliably.

## Where the geometry comes from
Why should training put "cat" next to "dog"? The answer is the *distributional hypothesis*: words that occur in similar contexts tend to have similar meanings ("you shall know a word by the company it keeps"). Training turns that into vectors that lie close together. The mechanism is easiest to see in word2vec, a method from 2013 that does nothing but learn word vectors from text.

**Skip-gram with negative sampling.** The model is trained on a simple question: do these two words occur near each other? In "I fed my cat", the pair (cat, fed) is real. A pair such as (cat, piano), made by picking a random word, is called a *negative*. The model should say yes to the first and no to the second.

In a pair, the first word is called the **centre word** and the second, one of its neighbours, the **context word**. Every word $$w$$ gets two vectors: $$v_w$$, used when it is the centre word, and $$u_w$$, used when it is a context word. The score of a pair is the dot product $$u_c^\top v_w$$, and the [[Sigmoid]] $$\sigma$$ turns it into a probability that the pair is real. For each real pair $$(w, c)$$, two words at most a few words apart, and $$k$$ random words $$n_1, \dots, n_k$$, the loss is

$$
\ell = -\log \sigma(u_c^\top v_w) - \sum_{i=1}^{k} \log \sigma(-u_{n_i}^\top v_w) .
$$

For any score $$s$$, $$\sigma(-s) = 1 - \sigma(s)$$, so $$\sigma(-u_{n_i}^\top v_w)$$ is the probability that the random pair is *not* real. Both terms are the negative logarithm of the probability of the right answer. If the real pair gets a probability of 0.1, the first term is $$-\log 0.1 \approx 2.30$$; at 0.95 it is $$-\log 0.95 \approx 0.05$$.

How does training change $$v_w$$? Two derivatives are needed: $$\frac{d}{dx} \log \sigma(x) = 1 - \sigma(x)$$ and $$\frac{d}{dx} \log \sigma(-x) = -\sigma(x)$$. By the [[Chain Rule]], each is multiplied by the gradient of the score $$u^\top v_w$$ with respect to $$v_w$$, which is $$u$$. So the gradient with respect to the centre vector is

$$
\frac{\partial \ell}{\partial v_w} = -\big(1 - \sigma(u_c^\top v_w)\big)\, u_c + \sum_{i=1}^{k} \sigma(u_{n_i}^\top v_w)\, u_{n_i} .
$$

A gradient step $$v_w \leftarrow v_w - \eta\, \partial \ell / \partial v_w$$ subtracts this gradient, multiplied by the learning rate $$\eta$$. It does two things:

- **It pulls $$v_w$$ toward the real context vector $$u_c$$.** The pull has strength $$1 - \sigma(u_c^\top v_w)$$. If the model gives the real pair a probability of only 0.1, the strength is $$1 - 0.1 = 0.9$$. Once the probability is 0.95, the strength is only 0.05.
- **It pushes $$v_w$$ away from the random words' vectors.** The push has strength $$\sigma(u_{n_i}^\top v_w)$$, so a random pair that wrongly gets a probability of 0.7 is pushed apart with strength 0.7.

Over many updates, each word's vector is pulled toward the context vectors of the words it appears with. "cat" and "dog" share contexts ("fed", "pet", "vet"), so they are pulled toward the same targets and end up close; "apple" appears with other words, such as "juice" or "tree", and is pulled toward those.

Skip-gram is one of the two models of the original word2vec paper (Figure 2); the other, CBOW (continuous bag of words), predicts the centre word from its neighbours instead of the neighbours from the centre word.

<figure class="nb-fig">
<img src="/assets/img/notebook/embeddings-word2vec.png" alt="Two network diagrams. Left, CBOW: four input boxes w(t-2), w(t-1), w(t+1), w(t+2) feed arrows into one projection box marked SUM, which feeds an output box w(t). Right, Skip-gram: one input box w(t) feeds a projection box, which sends arrows to four output boxes w(t-2), w(t-1), w(t+1), w(t+2)." width="600" loading="lazy">
<figcaption>Figure 2. The two word2vec models. w(t) is the word at position t of the text, so w(t−2) is the word two places before it. CBOW (left) adds up the vectors of the surrounding words w(t−2) … w(t+2) and predicts the centre word w(t); skip-gram (right) uses the centre word's vector to predict each surrounding word. The box marked “projection” is only the embedding lookup. There is no hidden layer with an activation function, so each step needs little computation, and training on billions of words became affordable. Negative sampling, the loss above, came in a follow-up paper the same year.
<span class="nb-credit">Source: Mikolov, Chen, Corrado and Dean (2013), <a href="https://arxiv.org/abs/1301.3781">Efficient Estimation of Word Representations in Vector Space</a>, Fig. 1.</span></figcaption>
</figure>

**The same mechanism in a language model.** A [[Language Models|language model]] predicts the next token, a word or a piece of a word, from the text before it. It summarizes that text in a vector $$h_t$$, and its output layer scores token $$j$$ with the dot product $$e_j^\top h_t$$. Here $$e_j$$ is a learned vector for that token, not a one-hot vector as above. A [[Softmax]] turns all scores into probabilities $$p_j$$, and the loss is the cross-entropy. The target $$y_j$$ is 1 for the token that really comes next and 0 for all others. The gradient for $$e_j$$ is then $$(p_j - y_j)\, h_t$$, the predicted probability minus the target, times $$h_t$$.

- The correct token has $$y_j = 1$$. If it was predicted with probability 0.2, the gradient is $$(0.2 - 1)\, h_t = -0.8\, h_t$$, and gradient descent moves $$e_j$$ toward $$h_t$$ with strength 0.8.
- Every other token has $$y_j = 0$$. A wrong token predicted with probability 0.5 has its vector moved away from $$h_t$$ with strength 0.5.

Tokens that follow similar texts are pulled toward similar $$h_t$$ and therefore end up with similar vectors.

Only the notion of context changes between methods: word2vec uses a window of nearby words, a language model all the text before the token. [[CLIP]], a model trained on pairs of an image and its caption, uses the matching image as the context of a caption. Figure 3 shows the outcome in a small model whose tokens are single letters.

<figure class="nb-fig">
<img src="/assets/img/notebook/embeddings-makemore-2d.png" alt="Scatter plot of 27 labelled dots, the 26 lowercase letters and a period, at their learned 2-D embedding coordinates. The vowels a, e, i, o and u sit together at the far left; q lies alone at the far right, g alone at the top, and the period near the bottom." width="400" loading="lazy">
<figcaption>Figure 3. Geometry that comes from training rather than from hand-made features: the 2-D embedding table of a small character-level language model (an MLP that predicts the next letter of a name from the previous three) after training on names from a list of about 32,000. The vowels, which occur in similar contexts, end up close together; the rare letter q, and the token “.” that marks where a name starts and ends, sit apart.
<span class="nb-credit">Source: Karpathy (2022), <a href="https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part2_mlp.ipynb">Neural Networks: Zero to Hero, makemore part 2 (MLP)</a>. MIT.</span></figcaption>
</figure>

## Static versus contextual embeddings
The table gives each token *one* vector, whatever its context. "bank" in "river bank" and in "bank account" gets the same row, a blend of both senses. That is a **static** embedding.

The layers that follow the table can fix this. In a [[Transformer]], the network behind today's language models, [[Attention]] layers mix information from the surrounding tokens into the vector at each position. After a few layers, the vector at the position of "bank", its **hidden state**, is therefore different in the two sentences. These hidden states are **contextual** embeddings, and search systems for text are usually built on them. Such a system needs one vector for a whole text. It can average the hidden states of all tokens, or add one extra token to the text and use the hidden state at that position. The model is usually trained further with [[Contrastive Learning]], which pulls the vectors of matching texts together and pushes the others apart.

## Embeddings in language models
Language models usually embed **tokens** (sub-word pieces) rather than whole words, and many use the same matrix $$E$$ twice: once to look up the input tokens, and again in the output layer, where the score of next token $$j$$ is the dot product of the final hidden state with row $$j$$ of $$E$$. This is called **weight tying**.

It saves a whole second matrix, which matters because the table is large. A vocabulary of 50,000 tokens with $$d = 768$$ has $$50{,}000 \times 768 = 38.4$$ million embedding parameters, about 154 MB at 4 bytes per number (32-bit floats). In small language models the embedding table can be a third of all parameters.

## Searching for nearest neighbours
Once items live in one vector space, "find similar items" becomes "find the nearest vectors". A search engine turns the query into a vector, compares it with the stored vectors of all documents, and returns the [[k-Nearest Neighbors|nearest neighbours]] by [[Cosine Similarity]]. A shop can do the same with products: the vector of the product you are looking at is the query. With [[CLIP]], which gives images and texts vectors in the same space, a text query can find images.

One caution: embeddings learned from text also pick up the stereotypes in that text. If a job title appears mostly near "he" in the training data, its vector ends up closer to male words, and a nearest-neighbour search will return results with the same bias.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Three items have embeddings $$a = (1, 2, 2)$$, $$b = (2, 1, 2)$$ and $$c = (2, -2, 1)$$. Compute the cosine similarity of $$a$$ with $$b$$ and of $$a$$ with $$c$$.</summary>

All three have norm 3, because $$1 + 4 + 4 = 4 + 1 + 4 = 4 + 4 + 1 = 9$$ and $$\sqrt{9} = 3$$. $$a \cdot b = 2 + 2 + 4 = 8$$, so $$\cos(a, b) = 8/(3 \cdot 3) \approx 0.89$$. $$a \cdot c = 2 - 4 + 2 = 0$$, so $$\cos(a, c) = 0$$: $$a$$ and $$c$$ are orthogonal, as every pair of one-hot vectors would be.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A language model has a vocabulary of 32,000 tokens and $$d = 4096$$. How many parameters does its embedding table hold, and how much does an output layer with its own matrix (no weight tying) add?</summary>

$$32{,}000 \times 4096 = 131{,}072{,}000$$, about 131 million parameters (about 262 MB at 2 bytes each, as in the 16-bit format bf16). An output layer of its own is another matrix of the same size, so sharing one matrix saves those 131 million.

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
