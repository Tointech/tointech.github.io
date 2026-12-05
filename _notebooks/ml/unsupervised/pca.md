---
title: Principal Component Analysis
status: seed
updated: 2026-12-05
order: 2
tags: [unsupervised, dimensionality-reduction]
aliases: [PCA]
---
> **Why it matters.** High-dimensional data often lies near a low-dimensional subspace. PCA finds the directions of largest variance, so you can compress, denoise and visualize data, and it is the linear ancestor of autoencoders and learned embeddings.

**Builds on:** [[Eigenvalues and Eigenvectors]] · [[Singular Value Decomposition]] · [[Expectation and Variance]] · [[Euclidean Distance]]<br>**Leads to:** [[Gaussian Mixture Models and EM]] · [[Autoencoders and VAEs]] · [[Embeddings]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Center the data; covariance $$S = \frac{1}{n} X^\top X$$; principal components are the top eigenvectors of $$S$$, and eigenvalues are the variances along them.
- Two equivalent views: maximize projected variance, or minimize squared reconstruction error.
- Computing it with the [[Singular Value Decomposition|SVD]] of the centered data matrix.
- Figure: a 2D elongated Gaussian cloud with the two principal axes drawn, lengths proportional to standard deviations.
- Choosing the number of components: explained-variance ratio; standardize features first.
- Worked example: PCA of a 2 x 2 covariance matrix by hand.

<figure class="nb-fig">
<div class="nb-widget" data-widget="pca" data-config='{"rho":0.8,"sx":2,"sy":1,"n":60}'></div>
<figcaption>Try it: the sliders set the covariance of the cloud; PC1 (orange) and PC2 (green) are its eigenvectors, drawn ±2√λ long. At ρ = 0 the axes line up with x and y; raise ρ and they rotate; make the spreads equal with ρ = 0 and the directions become arbitrary (equal eigenvalues). Turn on the projection to see the 1-D compression, whose mean squared error is exactly λ₂. Drag a single point far away and watch it swing PC1.</figcaption>
</figure>

## Learn more
- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 10 "Dimensionality Reduction with Principal Component Analysis".
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 12 "Unsupervised Learning", the section on principal components analysis.
- [CS229 main lecture notes](https://cs229.stanford.edu/): the chapter on principal components analysis.
