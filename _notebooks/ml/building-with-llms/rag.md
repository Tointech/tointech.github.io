---
title: Retrieval-Augmented Generation
updated: 2027-01-02
order: 2
tags: [llms, retrieval]
aliases: [RAG]
---
> **Why it matters.** A language model only knows what was in its training data, frozen at a cutoff date, and it will confidently make things up when unsure. Retrieval-augmented generation (RAG) looks up relevant documents first and puts them in the prompt. Answers can then use private or recent documents and name their sources, without training the model again.

**Builds on:** [[Embeddings]] · [[Cosine Similarity]] · [[k-Nearest Neighbors]] · [[In-Context Learning]]<br>**Leads to:** [[LLM Agents and Tool Use]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## An open-book exam
A language model answering from its weights is taking a closed-book exam. Its knowledge stops at the training cutoff, it has never seen your company's documents, and when it does not know, it often produces a fluent, confident guess. Retraining to add a few documents is expensive and does not stop the guessing.

Retrieval-augmented generation (RAG) turns it into an open-book exam: first **look up** passages relevant to the question, then put them in the prompt and let the model **answer from them**. Knowledge lives in an index, a searchable store of your documents that can be updated in minutes. Private data never enters the weights, and the answer can cite its sources so a reader can check it. The model's job shifts from remembering facts to reading and combining them, that is, using information given in the prompt ([[In-Context Learning|in-context learning]]).

<figure class="nb-fig">
<svg viewBox="0 0 640 296" width="640" role="img" aria-label="RAG pipeline: documents are chunked and embedded into a vector index; a question is embedded, top-k chunks are retrieved and placed in the prompt, and the LLM answers with citations">
<text class="ts" x="10" y="14">offline: build the index once</text>
<rect class="fb" x="10" y="22" width="110" height="44" rx="6"/><rect class="cm" x="10" y="22" width="110" height="44" rx="6"/>
<text class="tb tc" x="65" y="40">documents</text>
<text class="ts tc" x="65" y="56">PDFs, pages, code</text>
<rect class="fb" x="150" y="22" width="120" height="44" rx="6"/><rect class="cm" x="150" y="22" width="120" height="44" rx="6"/>
<text class="tb tc" x="210" y="40">chunk</text>
<text class="ts tc" x="210" y="56">~200–500 tokens</text>
<rect class="fb" x="300" y="22" width="105" height="44" rx="6"/><rect class="c1" x="300" y="22" width="105" height="44" rx="6"/>
<text class="tb tc" x="352.5" y="40">encoder</text>
<text class="ts tc" x="352.5" y="56">text → vector</text>
<rect class="fb" x="435" y="22" width="150" height="44" rx="6"/><rect class="c1" x="435" y="22" width="150" height="44" rx="6"/>
<text class="tb tc" x="510" y="40">vector index</text>
<text class="ts tc" x="510" y="56">one vector per chunk</text>
<line class="ax" x1="120" y1="44" x2="148" y2="44"/>
<polygon class="f1" points="148,44 140,48 140,40"/>
<line class="ax" x1="270" y1="44" x2="298" y2="44"/>
<polygon class="f1" points="298,44 290,48 290,40"/>
<line class="ax" x1="405" y1="44" x2="433" y2="44"/>
<polygon class="f1" points="433,44 425,48 425,40"/>
<text class="ts" x="10" y="116">online: every query</text>
<rect class="fb" x="10" y="124" width="110" height="44" rx="6"/><rect class="c2" x="10" y="124" width="110" height="44" rx="6"/>
<text class="tb tc" x="65" y="142">question</text>
<text class="ts tc" x="65" y="158">from the user</text>
<rect class="fb" x="300" y="124" width="105" height="44" rx="6"/><rect class="c1" x="300" y="124" width="105" height="44" rx="6"/>
<text class="tb tc" x="352.5" y="142">encoder</text>
<text class="ts tc" x="352.5" y="158">same model</text>
<rect class="fb" x="435" y="124" width="150" height="44" rx="6"/><rect class="c1" x="435" y="124" width="150" height="44" rx="6"/>
<text class="tb tc" x="510" y="142">top-k search</text>
<text class="ts tc" x="510" y="158">cosine, approximate NN</text>
<line class="ax" x1="120" y1="146" x2="298" y2="146"/>
<polygon class="f1" points="298,146 290,150 290,142"/>
<line class="ax" x1="405" y1="146" x2="433" y2="146"/>
<polygon class="f1" points="433,146 425,150 425,142"/>
<line class="ax" x1="510" y1="66" x2="510" y2="122"/>
<polygon class="f1" points="510,122 506,114 514,114"/>
<rect class="fb" x="170" y="222" width="250" height="62" rx="6"/><rect class="c3" x="170" y="222" width="250" height="62" rx="6"/>
<text class="tb tc" x="295" y="241">prompt</text>
<text class="ts tc" x="295" y="257">instructions + chunks [1] [2] [3]</text>
<text class="ts tc" x="295" y="273">+ question</text>
<rect class="fb" x="450" y="226" width="64" height="54" rx="6"/><rect class="c3" x="450" y="226" width="64" height="54" rx="6"/>
<text class="tb tc" x="482" y="249">LLM</text>
<text class="ts tc" x="482" y="265">frozen</text>
<rect class="fb" x="540" y="222" width="92" height="62" rx="6"/><rect class="c3" x="540" y="222" width="92" height="62" rx="6"/>
<text class="tb tc" x="586" y="241">answer</text>
<text class="ts tc" x="586" y="257">with citations</text>
<text class="ts tc" x="586" y="273">[1], [3]</text>
<line class="ax" x1="480" y1="168" x2="400" y2="220"/>
<polygon class="f1" points="400,220 404.5,212.3 408.9,219"/>
<text class="ts" x="452" y="204">top-k chunks</text>
<line class="ax" x1="65" y1="168" x2="168" y2="240"/>
<polygon class="f1" points="168,240 159.2,238.7 163.7,232.1"/>
<line class="ax" x1="420" y1="253" x2="448" y2="253"/>
<polygon class="f1" points="448,253 440,257 440,249"/>
<line class="ax" x1="514" y1="253" x2="538" y2="253"/>
<polygon class="f1" points="538,253 530,257 530,249"/>
</svg>
<figcaption>Figure 1. Retrieval-augmented generation. Offline, documents are split into chunks and each chunk is embedded once into a vector index. At query time the question is embedded with the same encoder, the k most similar chunks are retrieved, and the language model answers from a prompt that contains them, citing the chunks it used.</figcaption>
</figure>

## The pipeline
Figure 1 has two halves. The first is done in advance, the second for each question.

**Offline, once per corpus** (the collection of documents).

1. **Chunk**: split each document into passages of a few hundred tokens, often with some overlap so a sentence cut at a boundary appears whole in one chunk.
2. **Embed**: map each chunk $$c_i$$ to a vector $$e_i = f(c_i) \in \mathbb{R}^d$$ with an [[Embeddings|embedding]] model $$f$$, also called the encoder. The vector is a list of $$d$$ numbers, and texts with similar meanings get similar vectors. It is typically scaled to length 1.
3. **Index**: store the $$n$$ vectors in a structure that supports fast nearest-neighbour search.

**Online, per question.**

1. Embed the question $$x$$ with the same encoder: $$q = f(x)$$. (Some models have a second encoder for questions, trained together with the one for documents.)
2. **Retrieve** the $$k$$ chunks with the highest [[Cosine Similarity|cosine similarity]] $$\cos(q, e_i)$$, which measures how closely two vectors point in the same direction. If both have length 1, it equals the dot product $$q^\top e_i$$. Finding the $$k$$ closest vectors is [[k-Nearest Neighbors|k-nearest-neighbour]] search in embedding space.
3. **Generate**: build a prompt with instructions, the retrieved chunks (numbered, with their sources) and the question, and let the LLM answer, citing chunk numbers.

### Picking chunks by hand
Question: "When was the Eiffel Tower finished?" Three chunks, with made-up 3-dimensional embeddings (real ones have hundreds to thousands of dimensions):

| chunk | text | embedding |
|---|---|---|
| c₁ | The Eiffel Tower was completed in 1889 for the World's Fair in Paris. | (0.9, 0.1, 0.4) |
| c₂ | The tower is about 330 metres tall. | (0.1, 0.9, 0.4) |
| c₃ | Eiffel's company also built the iron frame inside the Statue of Liberty. | (0.4, 0.0, 0.9) |

Suppose the question embeds to $$q = (0.8, 0.0, 0.6)$$. Its length is $$\lVert q \rVert = \sqrt{0.64 + 0 + 0.36} = 1$$. Cosine similarity is $$q^\top e / (\lVert q \rVert \lVert e \rVert)$$:

- c₁: $$q^\top e_1 = 0.72 + 0 + 0.24 = 0.96$$, $$\lVert e_1 \rVert = \sqrt{0.98} = 0.990$$, cosine $$0.970$$.
- c₂: $$q^\top e_2 = 0.08 + 0 + 0.24 = 0.32$$, $$\lVert e_2 \rVert = 0.990$$, cosine $$0.323$$.
- c₃: $$q^\top e_3 = 0.32 + 0 + 0.54 = 0.86$$, $$\lVert e_3 \rVert = \sqrt{0.97} = 0.985$$, cosine $$0.873$$.

With $$k = 2$$ we retrieve c₁ and c₃. The answer is in c₁. c₃ is also about Eiffel, but it does not say when the tower was finished. This is typical: comparing embeddings finds passages *about the same thing*, which need not *contain the answer*. Therefore $$k$$ is usually larger than 1, and a second, more careful scoring (re-ranking, explained below) is often added.

## Sparse and dense retrievers
The part that finds the passages is called the **retriever**. There are two kinds.

**Sparse retrieval** compares texts by the words they share. Each text becomes a bag-of-words vector: one number for every word in the vocabulary, mostly zeros.

The simplest score counts how often the words of the question occur in the document. This count has three problems, and the standard scoring function, **BM25**, corrects each of them:

1. **Common words count as much as rare ones.** For "When was the Eiffel Tower finished?", a match on "the" says almost nothing, while a match on "Eiffel" says a lot. BM25 multiplies each word's contribution by $$\mathrm{IDF}(t)$$ (inverse document frequency), which is large for words that occur in few documents.
2. **Repetition counts too much.** A document that says "Eiffel" ten times is not ten times as relevant as one that says it once. In BM25 the contribution levels off: with the constant $$k_1 = 1.2$$ and a document of average length, $$f$$ occurrences count $$2.2 f / (f + 1.2)$$. One occurrence counts 1, two count $$4.4/3.2 = 1.38$$ and ten count $$22/11.2 = 1.96$$. The count never passes 2.2.
3. **Long documents contain many words by chance.** BM25 lowers the count when a document is longer than average. A second constant, $$b = 0.75$$, sets by how much. One occurrence in a document of twice the average length counts $$2.2 / (1 + 1.2 \cdot (0.25 + 0.75 \cdot 2)) = 0.71$$ instead of 1.

The full score of a document $$d$$ for a question $$q$$ (here the text, not its vector) adds this up over the words $$t$$ of the question:

$$
\mathrm{BM25}(q, d) = \sum_{t \in q} \mathrm{IDF}(t)\, \frac{f(t, d)\, (k_1 + 1)}{f(t, d) + k_1 \big( 1 - b + b\, \lvert d \rvert / \mathrm{avgdl} \big)} .
$$

Here $$f(t, d)$$ is how often $$t$$ occurs in document $$d$$, $$\lvert d \rvert$$ is the document's length and avgdl the average length. The constant $$k_1$$ (around 1.2–2) sets how fast repetition levels off, and $$b$$ (around 0.75) sets how strongly length matters.

BM25 needs no training. It is fast with an inverted index, a table that lists for each word the documents containing it. Because it compares the words themselves, it finds exact matches such as names, error codes and product numbers.

**Dense retrieval** compares learned embeddings, as in the example above. (They are called dense because most of their numbers are not zero.) A **bi-encoder** embeds queries and passages separately, so passage vectors can be precomputed. It is trained with a [[Contrastive Learning|contrastive]] (InfoNCE) loss on (question, relevant passage) pairs: the matching passage should score higher than the other passages in the batch. Dense retrieval finds a passage that says "completed" when the question says "finished", which keyword matching misses. But it can miss rare strings that must match exactly, such as an error code.

**Hybrid retrieval** runs both and merges the two rankings, as production systems often do. The scores cannot simply be added, because BM25 scores and cosines live on different scales. A common merge looks only at ranks: **reciprocal rank fusion** (Cormack et al., 2009) gives a passage $$1/(60 + \text{rank})$$ for each list it appears in and adds these up, where the rank is its place in that list and 60 is a fixed constant. Compare two passages:

- ranked 2nd and 5th: $$1/62 + 1/65 = 0.0315$$;
- ranked 1st and 60th: $$1/61 + 1/120 = 0.0247$$.

The first one wins. Being fairly high in both lists counts for more than being first in one and far down in the other.

### Nearest neighbours at scale
Exact search compares the query with every vector. With 10 million chunks of dimension 768 that is $$10^7 \cdot 768 = 7.7 \times 10^9$$ multiplications and additions per query. The vectors take 30.7 GB in the number format fp32, which uses 4 bytes per number (15.4 GB in fp16, with 2 bytes). **Approximate nearest-neighbour** (ANN) indexes compare the query with only a small part of the vectors. They are much faster but sometimes miss a true neighbour. The share of the true $$k$$ nearest neighbours that they do find is called recall@k. Some of them also save memory:

- **Inverted file (IVF)**: cluster the vectors with [[k-Means|k-means]], and at query time scan only the few clusters whose centres are nearest the query.
- **Graph indexes (HNSW)**: link each vector to its near neighbours. To search, start at some vector and keep moving to the linked neighbour that is closest to the query, until none is closer. This reaches high recall with few comparisons, but the links take extra memory.
- **Product quantization**: compress each vector to a few bytes. For example, cut a 768-dimensional vector into 64 pieces of 12 numbers. For each position, learn a list of 256 typical pieces (a codebook) and store only the number of the most similar one, which takes 1 byte. Each vector then takes 64 bytes, and 10 million vectors fit in 640 MB.

These methods are available in libraries such as FAISS and in vector databases. To see how much an index misses, compare its results with exact search on some of your queries.

### Re-ranking
A bi-encoder must squeeze a whole passage into one vector before seeing the question. A **cross-encoder** instead reads the question and a passage together through a Transformer and outputs a relevance score. It can compare the two texts word by word, so its ranking is more accurate. But nothing can be computed in advance, which makes it too slow for millions of passages. The usual solution is to let a fast retriever pick the top 50–100, score only these again with the cross-encoder (**re-ranking**), and keep the best few for the prompt.

**Late interaction** sits between the two (Figure 2). ColBERT (Khattab and Zaharia, 2020) encodes question and passage separately, as a bi-encoder does, but keeps one small vector per token. Each question token looks for its best match in the passage, and the best matches are added up.

Suppose a question has three tokens, and their best matches in a passage have the similarities 0.9, 0.8 and 0.3. The passage scores $$0.9 + 0.8 + 0.3 = 2.0$$, and the weak 0.3 shows which word was not covered. With a single vector per text there is only one score, and this detail is lost. With $$q_i$$ for the vector of question token $$i$$ and $$d_j$$ for the vector of passage token $$j$$, the score is

$$
s(q, d) = \sum_{i} \max_{j}\; q_i^\top d_j .
$$

In the ColBERT paper this ranked almost as well as a cross-encoder and was about 175 times faster. Scoring 1,000 passages for one question took 61 ms, against 10,700 ms for a cross-encoder of the same size. The ranking quality was 34.9% against 36.0%, where BM25 alone gets 16.7%. The measure is MRR@10: for each question take 1 divided by the rank of the first relevant passage (1 if it is first, 1/2 if it is second, 0 if it is not in the top 10), and average.

The price is storage, since every token of every passage keeps a vector: 154 GiB (when searching the whole collection) for the 8.8 million web passages of MS MARCO, the collection used in the paper (1 GiB is about 1.07 GB). Later compression brought this down to 16–25 GiB (Santhanam et al., 2022).

<figure class="nb-fig">
<svg viewBox="0 0 640 236" width="640" role="img" aria-label="Three ways to score a passage. Bi-encoder: question tokens and passage tokens are each squeezed into one vector and the two vectors are compared. Late interaction: every token keeps its own vector and each question token is linked to its best-matching passage token. Cross-encoder: all tokens go through one Transformer together.">
<text class="tb tc" x="109" y="16">bi-encoder</text>
<text class="t tc" x="109" y="44">score</text>
<rect class="f2" fill-opacity="0.25" x="19" y="146" width="18" height="18" rx="3"/><rect class="c2" x="19" y="146" width="18" height="18" rx="3"/>
<rect class="f2" fill-opacity="0.25" x="43" y="146" width="18" height="18" rx="3"/><rect class="c2" x="43" y="146" width="18" height="18" rx="3"/>
<rect class="f2" fill-opacity="0.25" x="67" y="146" width="18" height="18" rx="3"/><rect class="c2" x="67" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="109" y="146" width="18" height="18" rx="3"/><rect class="c1" x="109" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="133" y="146" width="18" height="18" rx="3"/><rect class="c1" x="133" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="157" y="146" width="18" height="18" rx="3"/><rect class="c1" x="157" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="181" y="146" width="18" height="18" rx="3"/><rect class="c1" x="181" y="146" width="18" height="18" rx="3"/>
<line class="ax thin" x1="28" y1="146" x2="52" y2="110"/>
<line class="ax thin" x1="52" y1="146" x2="52" y2="110"/>
<line class="ax thin" x1="76" y1="146" x2="52" y2="110"/>
<rect class="fb" x="30" y="92" width="44" height="18" rx="3"/><rect class="c2" x="30" y="92" width="44" height="18" rx="3"/>
<line class="ax" x1="52" y1="92" x2="109" y2="52"/>
<line class="ax thin" x1="118" y1="146" x2="154" y2="110"/>
<line class="ax thin" x1="142" y1="146" x2="154" y2="110"/>
<line class="ax thin" x1="166" y1="146" x2="154" y2="110"/>
<line class="ax thin" x1="190" y1="146" x2="154" y2="110"/>
<rect class="fb" x="132" y="92" width="44" height="18" rx="3"/><rect class="c1" x="132" y="92" width="44" height="18" rx="3"/>
<line class="ax" x1="154" y1="92" x2="109" y2="52"/>
<text class="ts tc" x="52" y="180">question</text><text class="ts tc" x="154" y="180">passage</text>
<text class="ts tc" x="109" y="206">passage vectors precomputed</text><text class="ts tc" x="109" y="222">for every passage</text>
<text class="tb tc" x="324" y="16">late interaction</text>
<text class="t tc" x="324" y="44">score</text>
<rect class="f2" fill-opacity="0.25" x="234" y="146" width="18" height="18" rx="3"/><rect class="c2" x="234" y="146" width="18" height="18" rx="3"/>
<rect class="f2" fill-opacity="0.25" x="258" y="146" width="18" height="18" rx="3"/><rect class="c2" x="258" y="146" width="18" height="18" rx="3"/>
<rect class="f2" fill-opacity="0.25" x="282" y="146" width="18" height="18" rx="3"/><rect class="c2" x="282" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="324" y="146" width="18" height="18" rx="3"/><rect class="c1" x="324" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="348" y="146" width="18" height="18" rx="3"/><rect class="c1" x="348" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="372" y="146" width="18" height="18" rx="3"/><rect class="c1" x="372" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="396" y="146" width="18" height="18" rx="3"/><rect class="c1" x="396" y="146" width="18" height="18" rx="3"/>
<path class="c3" d="M243 146 Q300.0 94 357 146"/>
<path class="c3" d="M267 146 Q336.0 94 405 146"/>
<path class="c3" d="M291 146 Q312.0 112 333 146"/>
<text class="ts tc" x="324" y="72">sum of the best matches</text>
<text class="ts tc" x="324" y="88">one per question token</text>
<text class="ts tc" x="267" y="180">question</text><text class="ts tc" x="369" y="180">passage</text>
<text class="ts tc" x="324" y="206">token vectors precomputed</text><text class="ts tc" x="324" y="222">thousands of passages</text>
<text class="tb tc" x="539" y="16">cross-encoder</text>
<text class="t tc" x="539" y="44">score</text>
<rect class="f2" fill-opacity="0.25" x="449" y="146" width="18" height="18" rx="3"/><rect class="c2" x="449" y="146" width="18" height="18" rx="3"/>
<rect class="f2" fill-opacity="0.25" x="473" y="146" width="18" height="18" rx="3"/><rect class="c2" x="473" y="146" width="18" height="18" rx="3"/>
<rect class="f2" fill-opacity="0.25" x="497" y="146" width="18" height="18" rx="3"/><rect class="c2" x="497" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="539" y="146" width="18" height="18" rx="3"/><rect class="c1" x="539" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="563" y="146" width="18" height="18" rx="3"/><rect class="c1" x="563" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="587" y="146" width="18" height="18" rx="3"/><rect class="c1" x="587" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="611" y="146" width="18" height="18" rx="3"/><rect class="c1" x="611" y="146" width="18" height="18" rx="3"/>
<rect class="fm" x="444" y="78" width="190" height="38" rx="6"/><rect class="cm" x="444" y="78" width="190" height="38" rx="6"/>
<text class="t tc" x="539" y="101">Transformer</text>
<line class="ax thin" x1="458" y1="146" x2="458" y2="116"/>
<line class="ax thin" x1="482" y1="146" x2="482" y2="116"/>
<line class="ax thin" x1="506" y1="146" x2="506" y2="116"/>
<line class="ax thin" x1="548" y1="146" x2="548" y2="116"/>
<line class="ax thin" x1="572" y1="146" x2="572" y2="116"/>
<line class="ax thin" x1="596" y1="146" x2="596" y2="116"/>
<line class="ax thin" x1="620" y1="146" x2="620" y2="116"/>
<line class="ax" x1="539" y1="78" x2="539" y2="52"/>
<text class="ts tc" x="482" y="180">question</text><text class="ts tc" x="584" y="180">passage</text>
<text class="ts tc" x="539" y="206">nothing precomputed</text><text class="ts tc" x="539" y="222">a short list only</text>
</svg>
<figcaption>Figure 2. Three ways to score a passage against a question (schematic). A bi-encoder compares two single vectors. Late interaction keeps one vector per token and matches each question token with its closest passage token. A cross-encoder reads both texts together. From left to right the score gets more precise and less of the work can be done in advance.</figcaption>
</figure>

**How much each step helps.** Anthropic (2024) added these steps one at a time and counted how often a relevant chunk was missing from the top 20, averaged over several kinds of documents. Embeddings alone missed 5.7%. Adding a sentence of context to each chunk (see [the practical knobs](#the-practical-knobs)) gave 3.7%, adding BM25 on top gave 2.9%, and re-ranking the top 150 gave 1.9%. The steps add up because they repair different errors: lost context, exact strings, and coarse scoring.

## The original RAG model
Lewis et al. (2020) gave RAG its name. They wanted to train the retriever and the generator together from question–answer pairs alone, although nobody had marked which passage was the right one. Their solution is to average over several passages, with weights that can be learned.

Take the question "When was the Eiffel Tower finished?" and two retrieved passages, with made-up numbers:

| passage | weight from the retriever | probability that the generator answers "1889" |
|---|---|---|
| says when the tower was completed | 0.7 | 0.9 |
| is about the Statue of Liberty | 0.3 | 0.1 |

The probability of the answer "1889" is the weighted average $$0.7 \cdot 0.9 + 0.3 \cdot 0.1 = 0.66$$.

Training pushes this probability up for the correct answer. One way is to move weight to the passage that helps: with weights 0.9 and 0.1 the result is $$0.9 \cdot 0.9 + 0.1 \cdot 0.1 = 0.82$$. In this way the retriever learns which passages are useful from the answer alone, with no labels on the passages.

In symbols, $$x$$ is the question, $$y$$ the answer and $$z$$ a passage. The retriever $$p_\eta(z \mid x)$$ is a dense bi-encoder whose scores are turned into probabilities by a [[Softmax]] over the top $$k$$. The generator $$p_\theta(y \mid x, z)$$ is a sequence-to-sequence model, which reads one text and writes another. The subscripts $$\eta$$ and $$\theta$$ stand for the weights of the two networks. The sign $$\approx$$ is there because only the top $$k$$ passages are used, not all of them. The weighted average, called **marginalizing** over the passages, is

$$
p(y \mid x) \approx \sum_{z \in \text{top-}k(x)} p_\eta(z \mid x)\, p_\theta(y \mid x, z) .
$$

Two details of their setup:

- The query encoder and the generator were fine-tuned, while the document encoder stayed fixed. The stored passage vectors therefore stayed valid, and the index never had to be rebuilt.
- "RAG-sequence" uses one passage for the whole answer, as in the example. "RAG-token" takes the weighted average separately for each generated token, so different words of the answer can come from different passages.

<figure class="nb-fig">
<img src="/assets/img/notebook/rag-lewis-architecture.svg" alt="Diagram. Left: example inputs x for question answering, fact verification and Jeopardy question generation. A query encoder q maps x to a vector q(x); maximum inner product search (MIPS) over a document index returns passages z1 to z4. Each passage, together with x, goes to a generator p theta; the outputs are marginalized into the answer y, shown on the right for each task. A dashed arrow across the top reads End-to-End Backprop through q and p theta. The retriever block is labelled non-parametric and the generator parametric." width="680" loading="lazy">
<figcaption>Figure 3. The original RAG model. The query encoder and the document index form the retriever p<sub>η</sub>; maximum inner product search (MIPS) returns the top passages z, the generator p<sub>θ</sub> reads each one together with the input, and the outputs are averaged into one answer (marginalized). The dashed arrow shows the training: the loss on the answer trains the query encoder and the generator together, with no labels saying which passage was relevant. The same model serves question answering, fact verification and question generation.
<span class="nb-credit">Source: Lewis et al. (2020), <a href="https://arxiv.org/abs/2005.11401">Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks</a>, Fig. 1.</span></figcaption>
</figure>

Most RAG systems today are simpler: a ready-made retriever and a ready-made LLM, neither trained further, with the retrieved passages written one after another in the prompt. There is no averaging over passages, because the model reads all $$k$$ of them at once.

## The practical knobs
- **Chunk size.** Small chunks give precise matches but may cut the answer from its context; large chunks keep context but dilute the embedding (one vector for many topics) and cost prompt tokens. A few hundred tokens is a common start. More elaborate splitting, which looks for topic changes with an embedding model, did not pay for its cost consistently in a systematic test (Qu et al., 2024); splitting along document structure (sections, paragraphs, functions in code) is cheap and worth testing against fixed windows.
- **Chunks that stand alone.** Cut out of its document, c₂ above no longer says which tower it means, so a search for the Eiffel Tower's height can miss it. Put the context back before embedding and indexing: the title and section heading, or a sentence or two written by a model that has read the whole document (**contextual retrieval**). This was the first gain in the [measurements above](#re-ranking).
- **$$k$$.** With a larger $$k$$ the right passage is more often among those retrieved (higher recall). But the prompt gets longer and costs more, and it contains more distractors, passages that look relevant but do not contain the answer. Many models use information at the beginning and end of a long context more reliably than in the middle, so put the best passages first.
- **Prompt and citations.** Instruct the model to answer only from the passages, to cite them by number, and to say so when they do not contain the answer. Citations make errors checkable.
- **Query rewriting.** A conversational question ("and how tall is it?") must be rewritten into a question that can be understood alone ("How tall is the Eiffel Tower?") before retrieval, because the search does not see the earlier conversation.

Figure 4 shows the effect of $$k$$ in the original RAG model on Natural Questions, a set of questions that people typed into Google, with answers from Wikipedia: recall keeps rising with $$k$$, but answer accuracy stops improving after about ten passages.

<figure class="nb-fig">
<img src="/assets/img/notebook/rag-retrieved-docs-k.png" alt="Two line plots against the number of retrieved documents K, from 1 to 50, on Natural Questions. Left: exact match for RAG-Tok rises from about 40 to a peak of 43.6 near K = 10 and then drifts down to 43; RAG-Seq rises from 38.8 to about 44 and stays flat. Right: answer recall at K rises steeply and then slowly, reaching about 83 at K = 50 for RAG-Tok and RAG-Seq, 81 for fixed DPR and 65 for BM25." width="640" loading="lazy">
<figcaption>Figure 4. The effect of k on Natural Questions. Right: the share of questions whose answer appears in the top k passages (recall@k) climbs quickly up to about k = 10 and slowly after that; the learned dense retriever is far ahead of the keyword baseline BM25. (DPR, dense passage retriever, is the bi-encoder that RAG starts from; "Fixed DPR" means it was not trained further.) Left: answer accuracy (exact match, the share of answers identical to the reference answer) gains almost nothing past k ≈ 10, and for RAG-token it even falls slightly as k grows.
<span class="nb-credit">Source: Lewis et al. (2020), <a href="https://arxiv.org/abs/2005.11401">Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks</a>, Fig. 3 (left and middle panels).</span></figcaption>
</figure>

Two cautions before copying these numbers. The point where accuracy levels off moves with the model, the chunk size and the task: in Anthropic's test above, 20 chunks worked better than 5 or 10, so tune $$k$$ on your own questions. And the lead over BM25 holds for the kind of questions the retriever was trained on. Across the 18 collections of the BEIR benchmark (Thakur et al., 2021), DPR, the dense retriever of this figure, scored on average 48% below BM25. Newer embedding models do better on collections they were not trained on. Still, run BM25 on your own documents as a comparison.

## Where RAG fails
**Give each half its own number.** Collect questions with known source passages and measure the retriever by recall@k: how often the right passage is among the top $$k$$. Measure the generator by **faithfulness**: split the answer into single claims and count the share that the retrieved passages support. An answer with 5 claims, 4 of them supported, has faithfulness 0.8, even if the fifth happens to be true. [[Hallucination and Grounding]] shows how to do this claim by claim. Faithful does not mean correct: an answer can repeat a wrong passage perfectly.

**Include questions that your documents *cannot* answer.** A model that is given retrieved text declines to answer less often, even when the text does not help. In one test Gemini 1.5 Pro declined every question without retrieval, but only 18.6% of the same questions with it, although many of the retrieved passages did not contain the answer (Joren et al., 2025).

**Then debug the two halves separately.**

- **The right passage is not in the top $$k$$.** No generator can fix this. Improve chunking, the embedding model, hybrid search or re-ranking.
- **It was retrieved, but the answer is wrong.** The generator ignored or misread the context, or followed a distractor. Improve the prompt, reduce $$k$$, re-rank, or use a stronger model.

Other failure modes are conflicts between retrieved text and what the model learned in training, outdated or contradictory documents in the index, and a context so long that the model overlooks parts of it.

**Retrieved text is untrusted input.** A document can contain instructions that try to hijack the model (prompt injection), which matters most when the model can act, as [[LLM Agents and Tool Use|agents]] do. It can also contain false statements placed there on purpose: five planted passages per target question, in an index of 2.7 million, made a RAG system give the attacker's answer 97% of the time (Zou et al., 2024). So control who can write to the index, keep the source of every chunk, and do not let one unverified source decide an answer.

**One search or several.** The pipeline above searches once, with the words of the question. That is not enough for "How tall is the statue whose frame Eiffel's company built?": only after reading c₃ do you know that the next search is about the Statue of Liberty. The fix is to make search a tool and let the model call it in a loop: search, read, decide whether the passages are enough, and search again with a better query. The tool can be a vector index, plain keyword search over files, or a web search engine. [[LLM Agents and Tool Use|Agents]] look things up this way, and searching their own stored notes also gives them a long-term memory. The price is several model calls per question, so a single search remains the right choice for simple look-ups.

On hard questions, searching several times finds much more. The benchmark BrowseComp-Plus (Chen et al., 2025) asks questions with many clues over a fixed set of about 100,000 web documents. One search with the full question found only 14.5% of the needed documents in its top 5. GPT-5, using the same retriever as a tool about 22 times per question, collected 79% of them and answered 70% correctly.

The retriever still matters inside the loop. With BM25 instead of the embedding model, the same agent answered only 56% correctly.

This does not show that embeddings are better in general. On the same benchmark, with documents cut into passages and a different agent, BM25 gave the best accuracy of five retrievers, 57% against 42% for that embedding model (Meng et al., 2026). The reason is that agents write short keyword queries with quoted phrases, which suit exact matching. Test retrievers with the queries your agent really writes.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A query embeds to $$q = (0.6, 0.8, 0)$$ and three chunks to $$e_1 = (0, 1, 0)$$, $$e_2 = (0.6, 0, 0.8)$$ and $$e_3 = (0.8, 0.6, 0)$$, all of unit length. Which two chunks are retrieved with $$k = 2$$?</summary>

For unit vectors the cosine similarity is the dot product: $$q^\top e_1 = 0.8$$, $$q^\top e_2 = 0.36$$, $$q^\top e_3 = 0.48 + 0.48 = 0.96$$. The top two are $$e_3$$ and then $$e_1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why add knowledge to a model by retrieval rather than by fine-tuning it on the new documents?</summary>

The index can be updated in minutes without touching the weights, private data never enters the model, and the answer can cite the passages it used so a reader can check it. Fine-tuning is expensive, has to be redone whenever the documents change, and does not stop the model from guessing confidently when it does not know.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A RAG system gives wrong answers, and a colleague proposes switching to a larger LLM. What should you check first?</summary>

Whether the passage with the answer was retrieved at all: measure recall@k on questions with known source passages. If it is not in the top $$k$$, no generator can fix it, and the work belongs in chunking, the embedding model, hybrid search or re-ranking (see [Where RAG fails](#where-rag-fails)). Only when the right passage is retrieved and the answer is still wrong is the generator to blame.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Users search a support knowledge base for exact error codes such as "E-4012", and the dense retriever keeps returning passages about other errors. What would you change?</summary>

Add sparse retrieval with BM25 and merge the two rankings (hybrid retrieval). A dense embedding captures what a passage is about and may blur rare exact strings, while keyword matching is excellent at names, codes and product numbers (see [Sparse and dense retrievers](#sparse-and-dense-retrievers)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Raising $$k$$ from 5 to 50 retrieves the right passage more often. Why might the answers not get better?</summary>

Recall keeps rising with $$k$$, but answer accuracy levels off: after about ten passages in Figure 4, at other values for other models and chunk sizes. The extra chunks add distractors and prompt tokens, and many models use the middle of a long context less reliably than its beginning and end. An alternative is to retrieve many passages, re-rank them, and put only the best few into the prompt, the best one first.

</details>

## Learn more
- [Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401): the RAG model, retriever plus generator, and its results on open-domain question answering.
- [Thakur et al., BEIR](https://arxiv.org/abs/2104.08663): 18 retrieval collections, and how well a simple BM25 baseline holds up against learned retrievers.
- [Khattab and Zaharia, ColBERT](https://arxiv.org/abs/2004.12832): late interaction, and a clear picture of the trade-off between speed and precision; [ColBERTv2](https://arxiv.org/abs/2112.01488) shrinks the index.
- [Anthropic, Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval): adding context to chunks, hybrid search and re-ranking, measured one step at a time.
- [Joren et al., Sufficient Context](https://arxiv.org/abs/2411.06037): separates errors of the retriever from errors of the generator, and studies when models should decline to answer.
- [Chen et al., BrowseComp-Plus](https://arxiv.org/abs/2508.06600) and [Meng et al., Revisiting Text Ranking in Deep Research](https://arxiv.org/abs/2602.21456): what the retriever contributes when an agent does the searching. Read them together, because they disagree about BM25.
- [Qu et al., Is Semantic Chunking Worth the Computational Cost?](https://arxiv.org/abs/2410.13070) and [Zou et al., PoisonedRAG](https://arxiv.org/abs/2402.07867): the evidence on chunking, and on planted documents.
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the lecture on agents, tool use and RAG.
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course): semantic search with embeddings and a vector index.
