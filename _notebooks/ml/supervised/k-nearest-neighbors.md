---
title: k-Nearest Neighbors
status: seed
updated: 2026-12-05
order: 4
tags: [supervised, geometry]
aliases: [kNN]
parents: [Distance Measures]
---
> **Why it matters.** kNN is the simplest learner there is: no training, just "predict what your closest examples say". It is a strong baseline, the core of retrieval over [[Embeddings]], and a clean illustration of the bias-variance trade-off through a single knob $$k$$.

**Builds on:** [[Distance Measures]] · [[Euclidean Distance]] · [[Cosine Similarity]] · [[Overfitting and Generalization]]<br>**Leads to:** [[k-Means Clustering]] · [[Embeddings]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The rule: find the $$k$$ training points nearest to $$x$$; majority vote (classification) or average (regression).
- Choosing $$k$$ with [[Train, Validation and Test Sets|validation]]: $$k = 1$$ overfits (jagged boundary), large $$k$$ underfits.
- Figure: 2D two-class data with the decision regions for $$k = 1$$ and $$k = 15$$.
- The distance matters: feature scaling, Euclidean vs cosine; the curse of dimensionality.
- Cost: $$O(nd)$$ per query; approximate nearest-neighbour indexes for large-scale vector search.
- Worked example: classify one point from five labelled neighbours by hand.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"k":5,"metric":"euclidean","regions":true,"layout":"blobs"}'></div>
<figcaption>Try it: click anywhere to classify that point by a vote of its k nearest neighbours (lines). With k = 1 the coloured decision regions are jagged islands around single points (high variance); slide k up to 15 and they become smooth (higher bias). Change the distance measure and the regions change shape too.</figcaption>
</figure>

## Learn more
- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): nearest neighbour and kNN classifiers, with validation for choosing $$k$$.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 2, section 2.2.3 (the classification setting, K-nearest neighbors).
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), ch. 13 "Prototype Methods and Nearest-Neighbors".
