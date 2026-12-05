---
title: k-Means Clustering
status: seed
updated: 2026-12-05
order: 1
tags: [unsupervised, clustering]
aliases: [k-Means]
parents: [Distance Measures]
---
> **Why it matters.** k-means is the go-to way to group unlabelled points: pick $$k$$ centres, assign each point to its nearest centre, move each centre to the mean of its points, repeat. It is also the basis of vector quantization (codebooks for compression and tokenizing images or audio).

**Builds on:** [[Distance Measures]] · [[Euclidean Distance]] · [[Expectation and Variance]] · [[What Is Machine Learning]]<br>**Leads to:** [[Gaussian Mixture Models and EM]] · [[Principal Component Analysis]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Objective: minimize $$\sum_i \lVert x_i - \mu_{c(i)} \rVert^2$$ over assignments $$c$$ and centres $$\mu$$.
- Lloyd's algorithm: assignment step and update step; each step never increases the objective, so it converges (to a local optimum).
- Figure: three iterations on 2D points, centres moving and Voronoi regions changing.
- Initialization (k-means++) and choosing $$k$$ (elbow plot, silhouette).
- Limits: assumes round, similar-size clusters; sensitive to scaling; compare with the soft assignments of [[Gaussian Mixture Models and EM|GMMs]].
- Worked example: one full iteration on six 1D points by hand.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kmeans" data-config='{"k":4,"seed":1}'></div>
<figcaption>Try it: press Step to run one assign-then-update iteration of Lloyd's algorithm and watch the centres move (dashed trails) while the objective J never goes up; Run iterates until the assignments stop changing. Then press New random init a few times: some starts put two centres in one blob and converge to a clearly worse J, a local optimum. k-means++ initialisation makes such starts rarer.</figcaption>
</figure>

## Learn more
- [CS229 main lecture notes](https://cs229.stanford.edu/): the chapter on clustering and the k-means algorithm.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 12 "Unsupervised Learning", the section on K-means clustering.
- [CS229 unsupervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-unsupervised-learning): k-means and its objective in a few lines.
