---
title: Retrieval-Augmented Generation
status: seed
updated: 2026-12-05
order: 8
tags: [llms, retrieval]
aliases: [RAG]
---
> **Why it matters.** A language model only knows what was in its training data, frozen at a cutoff date, and it will confidently make things up when unsure. Retrieval-augmented generation looks up relevant documents first and puts them in the prompt, so answers can use private, fresh and citable sources without retraining.

**Builds on:** [[Embeddings]] · [[Cosine Similarity]] · [[k-Nearest Neighbors]] · [[In-Context Learning]]<br>**Leads to:** [[LLM Agents and Tool Use]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The pipeline: split documents into chunks, embed each chunk, store the vectors in an index; at query time embed the question, retrieve the top-$$k$$ chunks by [[Cosine Similarity]], and generate an answer conditioned on them.
- Retrievers: sparse (keyword, BM25) vs dense (embedding models trained with a [[Contrastive Learning|contrastive]] loss); approximate nearest-neighbour search for millions of vectors.
- The original RAG model (Lewis et al., 2020): retriever and generator trained jointly, marginalizing over retrieved documents, $$p(y \mid x) \approx \sum_{z \in \text{top-}k} p(z \mid x)\, p(y \mid x, z)$$.
- Practical knobs: chunk size and overlap, $$k$$, re-ranking, putting citations in the answer; failure modes (wrong chunk retrieved, answer ignores the context, context too long).
- One example idea: three short chunks and a question, with cosine similarities computed by hand to pick the top 2.
- Figure idea: question → embedding → nearest chunks in the vector store → prompt → LLM → answer with citations.

## Learn more
- [Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401): the RAG model, retriever plus generator, and its results on open-domain question answering.
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the lecture on question answering and retrieval.
- [Hugging Face NLP course](https://huggingface.co/learn/nlp-course): semantic search with embeddings and a vector index.
