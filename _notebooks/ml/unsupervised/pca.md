---
title: Principal Component Analysis
updated: 2027-01-01
order: 2
tags: [unsupervised, dimensionality-reduction]
aliases: [PCA]
---
> **Why it matters.** High-dimensional data often lies near a low-dimensional subspace. PCA finds the directions of largest variance, so you can compress, denoise and visualize data, and it is the linear ancestor of autoencoders and learned embeddings.

**Builds on:** [[Eigenvalues and Eigenvectors]] · [[Singular Value Decomposition]] · [[Expectation and Variance]] · [[Euclidean Distance]]<br>**Leads to:** [[Gaussian Mixture Models and EM]] · [[Autoencoders and VAEs]] · [[Embeddings]]
{: .nb-path}

## Data that is flatter than it looks

Measure the height and the arm span of 500 people. Each person is a point in 2D, but the cloud is a thin diagonal ellipse: tall people have long arms. One number, "overall size", along the long axis of the ellipse, describes each person almost completely; the second number, the small deviation across the axis, adds little. **Principal component analysis** (PCA) finds such axes in any number of dimensions: an orthonormal set of directions ordered by how much the data vary along them. Keeping the first few gives a lower-dimensional description that loses as little as possible.

## Centring the data and its covariance

Stack the $$n$$ data points as rows of $$X \in \mathbb{R}^{n \times d}$$ and **centre** them: subtract the mean of each column, so every feature has mean zero. (Skip this and the first "component" mostly points at the mean, not along the spread.) The **sample covariance matrix** is

$$
S = \frac{1}{n} X^\top X \in \mathbb{R}^{d \times d}, \qquad S_{jl} = \frac{1}{n} \sum_{i=1}^n x_{ij}\, x_{il} .
$$

The diagonal holds the variances of the features, the off-diagonal entries their covariances ([[Expectation and Variance]]). Dividing by $$n - 1$$ instead of $$n$$ gives the unbiased estimate; it rescales every eigenvalue by the same factor and changes no direction.

For a unit vector $$u$$, the projection of point $$x_i$$ onto $$u$$ is the number $$u^\top x_i$$. Its average is 0 (the data are centred), so its variance is

$$
\frac{1}{n} \sum_{i=1}^n (u^\top x_i)^2 = \frac{1}{n} \sum_{i=1}^n u^\top x_i\, x_i^\top u = u^\top S\, u .
$$

So $$u^\top S u$$ is "how spread out the data are along direction $$u$$".

Here is an example with two features, whose variances are 4 and 1 and whose covariance is 1.6. Then $$u^\top S u = 4u_1^2 + 2 \times 1.6\, u_1 u_2 + u_2^2$$, where $$u_1, u_2$$ are the two entries of $$u$$. Try three directions:

| Direction $$u$$ | Variance along it, $$u^\top S u$$ |
| --- | --- |
| $$(1, 0)$$, the first feature alone | 4 |
| $$(0, 1)$$, the second feature alone | 1 |
| $$(1, 1)/\sqrt2$$, the diagonal | $$(4 + 3.2 + 1)/2 = 4.1$$ |

The diagonal beats both features, and some direction between it and the first axis may be better still. PCA asks which $$u$$ makes $$u^\top S u$$ largest.

## Maximizing the variance

Maximize $$u^\top S u$$ subject to $$\lVert u \rVert^2 = 1$$ (without the constraint, scaling $$u$$ up would increase it without bound). With a [[Lagrange Multipliers|Lagrange multiplier]] $$\lambda$$:

$$
\mathcal{L}(u, \lambda) = u^\top S u - \lambda\, (u^\top u - 1)
$$

$$
\nabla_u \mathcal{L} = 2 S u - 2 \lambda u = 0
$$

$$
S u = \lambda u .
$$

Every stationary direction is an eigenvector of $$S$$ ([[Eigenvalues and Eigenvectors]]), and at such a direction the variance is $$u^\top S u = \lambda\, u^\top u = \lambda$$. So the maximum is the largest eigenvalue $$\lambda_1$$, reached at its eigenvector $$u_1$$: the **first principal component**.

The second component maximizes the variance among directions orthogonal to $$u_1$$, and the same argument gives the eigenvector of the second-largest eigenvalue, and so on. Since $$S$$ is symmetric and positive semidefinite, it has $$d$$ orthonormal eigenvectors $$u_1, \dots, u_d$$ with eigenvalues $$\lambda_1 \ge \dots \ge \lambda_d \ge 0$$. They are the principal components, and

- $$\lambda_j$$ is the variance of the data along $$u_j$$;
- the projections onto different components are uncorrelated, because $$u_j^\top S u_l = \lambda_l\, u_j^\top u_l = 0$$ for $$j \ne l$$;
- the total variance is preserved: $$\sum_j \lambda_j = \operatorname{tr}(S) = \sum_j S_{jj}$$, the sum of the feature variances.

PCA is a rotation of the coordinate system to the axes of the data's ellipse, followed by dropping the thin axes.

<figure class="nb-fig">
<div class="nb-widget" data-widget="pca" data-config='{"rho":0.8,"sx":2,"sy":1,"n":60}'></div>
<figcaption>Figure 1. Try it: the sliders set the covariance of the cloud; PC1 (orange) and PC2 (green) are its eigenvectors, drawn ±2√λ long. At ρ = 0 the axes line up with x and y; raise ρ and they rotate; make the spreads equal with ρ = 0 and the directions become arbitrary (equal eigenvalues). Turn on the projection to see the 1-D compression, whose mean squared error is exactly λ₂. Drag a single point far away and watch it swing PC1.</figcaption>
</figure>

## Minimizing the reconstruction error

A different question gives the same answer. Compress each point to one number $$z_i = u^\top x_i$$ and reconstruct it as $$\hat x_i = z_i u$$, the point on the line through the origin along $$u$$. Which line minimizes the average squared error? The residual $$x_i - \hat x_i$$ is perpendicular to $$u$$, so by Pythagoras

$$
\lVert x_i \rVert^2 = \lVert \hat x_i \rVert^2 + \lVert x_i - \hat x_i \rVert^2 = (u^\top x_i)^2 + \lVert x_i - \hat x_i \rVert^2 .
$$

Average over the data:

$$
\frac{1}{n} \sum_i \lVert x_i - \hat x_i \rVert^2 = \frac{1}{n} \sum_i \lVert x_i \rVert^2 - u^\top S u .
$$

The first term is fixed by the data. Minimizing the error is therefore the same as maximizing the kept variance $$u^\top S u$$: the same $$u_1$$. With $$k$$ components, $$\hat x_i = \sum_{j \le k} (u_j^\top x_i)\, u_j$$, and the same steps give

$$
\text{mean squared reconstruction error} = \sum_{j > k} \lambda_j ,
$$

the sum of the eigenvalues you dropped. No other $$k$$-dimensional subspace does better. This is the view that generalizes: an autoencoder ([[Autoencoders and VAEs]]) also compresses and reconstructs, with a non-linear encoder and decoder; a linear autoencoder trained with squared error learns the same subspace as PCA (though not necessarily the same orthonormal basis).

## PCA of a 2×2 covariance by hand

Take the covariance of Figure 1's default cloud: standard deviations 2 and 1, correlation 0.8, so the covariance is $$0.8 \times 2 \times 1 = 1.6$$:

$$
S = \begin{pmatrix} 4 & 1.6 \\ 1.6 & 1 \end{pmatrix} .
$$

**Eigenvalues.** Solve $$\det(S - \lambda I) = 0$$:

$$
(4 - \lambda)(1 - \lambda) - 1.6^2 = \lambda^2 - 5\lambda + 1.44 = 0
$$

$$
\lambda = \frac{5 \pm \sqrt{25 - 5.76}}{2} = \frac{5 \pm 4.386}{2} \quad\Rightarrow\quad \lambda_1 = 4.693, \quad \lambda_2 = 0.307 .
$$

Check: they sum to the trace, $$4 + 1 = 5$$, and multiply to the determinant, $$4 - 2.56 = 1.44$$.

**First component.** The first row of $$(S - \lambda_1 I) u = 0$$ reads $$-0.693\, u_{1} + 1.6\, u_{2} = 0$$, so $$u_{2} = 0.433\, u_{1}$$. Normalizing, $$u_1 = (0.918, 0.398)$$, an angle of $$23.4°$$ above the x-axis. The second component is perpendicular to it, $$u_2 = (-0.398, 0.918)$$.

**What it means.** PC1 carries $$4.693 / 5 = 93.9\%$$ of the variance. Keeping only PC1 compresses every 2D point to one number, with mean squared error $$\lambda_2 = 0.307$$ (what the projection toggle in Figure 1 reports). For the point $$x = (2, 1)$$: $$z = 0.918 \times 2 + 0.398 \times 1 = 2.233$$, reconstructed as $$2.233\, u_1 = (2.049, 0.888)$$, a squared error of only $$0.015$$ because the point lies close to the main axis.

Note how the correlation tilted the axis: with $$\rho = 0$$ the eigenvectors would be the coordinate axes, with variances 4 and 1.

## Computing it with the SVD

You do not need to form $$S$$. Take the [[Singular Value Decomposition]] of the centred data matrix, $$X = U \Sigma V^\top$$, with orthonormal columns in $$U$$ and $$V$$ and singular values $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$. Then

$$
S = \frac{1}{n} X^\top X = \frac{1}{n} V \Sigma U^\top U \Sigma V^\top = V\, \frac{\Sigma^2}{n}\, V^\top .
$$

This is an eigendecomposition of $$S$$. So:

- the principal components are the columns of $$V$$ (the right singular vectors);
- the variances are $$\lambda_j = \sigma_j^2 / n$$;
- the coordinates of the data in the new basis, the **scores**, are $$Z = X V = U \Sigma$$; keeping $$k$$ columns gives the compressed data.

**Accuracy.** Working with $$X$$ directly is more accurate. Forming $$X^\top X$$ squares the singular values: if they range from 1 down to $$10^{-9}$$, their squares range from 1 down to $$10^{-18}$$. A float64 number holds only about 16 digits, so the smallest direction is lost to [[Floating-Point Numbers|rounding]]. (In other words, the condition number, the ratio of largest to smallest, is squared.)

**Speed.** This can point the other way. With far more samples than features, computing the small $$d \times d$$ matrix $$S$$ and its eigenvectors is faster, and scikit-learn's PCA does that by default when there are fewer than 1000 features and more than 10 times as many samples. A full SVD of an $$n \times d$$ matrix costs $$O(n d \min(n, d))$$; when only the top $$k$$ components are needed, iterative or randomized methods find them much faster.

**Best approximation.** The truncated SVD, which keeps only the top $$k$$ singular values, is also the best rank-$$k$$ approximation of $$X$$ (the Eckart–Young theorem). This is the matrix form of "minimum reconstruction error".

## How many components, and on what scale

**Explained variance.** The fraction of the variance kept by the first $$k$$ components is

$$
\frac{\lambda_1 + \dots + \lambda_k}{\lambda_1 + \dots + \lambda_d} .
$$

A common rule is to keep enough components for 90% or 95%; another is to plot the eigenvalues in decreasing order (a **scree plot**) and cut where they level off into a floor of noise. For visualization, $$k = 2$$ or 3 regardless. When PCA is a preprocessing step for a model, treat $$k$$ as a hyperparameter and choose it on validation data ([[Train, Validation and Test Sets]]).

**Standardize when units differ.** PCA maximizes variance, and variance depends on units. Measure height in millimetres and weight in kilograms, and PC1 is essentially "height", only because its numbers are larger. If features have different units, divide each by its standard deviation first. This is PCA of the correlation matrix instead of the covariance matrix. If all features share a meaningful unit (pixel intensities, gene expression on the same scale), leave them unscaled.

**Variance is not relevance.** PCA never looks at labels. The direction that separates two classes can have small variance and be the first one dropped. PCA is unsupervised compression, not feature selection for a prediction task.

**Other caveats.** Components are defined only up to sign (and, for equal eigenvalues, up to rotation within their subspace), so do not compare raw component vectors across runs without aligning them. Squared error makes PCA sensitive to outliers: one far point can swing PC1 (try it in Figure 1). And PCA finds only linear structure: data on a curved surface, like a spiral, need more linear components than their true dimension.

## Where PCA is used

- **Compression and denoising.** Keep the top components and reconstruct: if the signal lies near a low-dimensional subspace and the noise is spread over all directions, dropping the small components removes most of the noise and little signal.
- **Visualization.** Plot the first two scores to look at a high-dimensional dataset, such as [[Embeddings]] or gene expression profiles. Non-linear methods (t-SNE, UMAP) are often used for the same purpose, commonly after a PCA to 50 or so dimensions.
- **Preprocessing.** Decorrelating features and reducing their number speeds up and stabilizes later models; dividing each score by $$\sqrt{\lambda_j}$$ gives **whitened** data with identity covariance.
- **Analysing models.** The spectrum of a weight matrix or of a set of activations shows how many directions really matter. The observation that weight updates during fine-tuning are close to low rank motivates [[Fine-Tuning and LoRA|LoRA]].
- **Ridge regression.** [[Regularization]] shows that ridge shrinks the weights most along the low-variance principal directions: a soft version of regressing on the top components.

<figure class="nb-fig">
<img src="/assets/img/notebook/pca-cifar10-eigenvectors.jpg" alt="Four grids of small images side by side. Original images: 49 colour photos of planes, cars, animals and ships. Top 144 eigenvectors: smooth patterns that start as uniform patches and blobs and become finer checkerboard-like stripes further down the grid. Reduced images: the same 49 photos, recognizable but blurred. Whitened images: the same photos as grey images with only edges and fine detail visible." width="680" loading="lazy">
<figcaption>Figure 2. PCA on CIFAR-10, where each 32×32 colour image is a vector of 3072 numbers. From left: 49 example images; the top 144 principal directions, each shown as an image (the first ones are smooth, low-frequency patterns; later ones get finer); the 49 images projected onto those 144 directions and reconstructed, blurred but recognizable from under 5% of the dimensions; and the whitened images, in which every direction is rescaled to unit variance, so the weak high-frequency directions (edges) are boosted until they count as much as the strong ones.
<span class="nb-credit">Source: Andrej Karpathy, <a href="https://cs231n.github.io/neural-networks-2/">CS231n: Neural Networks Part 2</a>, "Data Preprocessing". MIT.</span></figcaption>
</figure>

Probabilistic PCA writes the same model as a [[Gaussian Distribution|Gaussian]] latent variable, $$x = W z + \mu + \varepsilon$$ with $$z \sim \mathcal{N}(0, I)$$, fitted by maximum likelihood. Mixtures of such models and the EM algorithm that fits them lead to [[Gaussian Mixture Models and EM]], and replacing $$W z$$ by a neural network leads to the VAE.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Find the principal components of the covariance matrix $$S = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$$, the share of variance PC1 keeps, and the mean squared error of a one-component reconstruction.</summary>

$$\det(S - \lambda I) = (2 - \lambda)^2 - 1 = 0$$ gives $$\lambda_1 = 3$$ and $$\lambda_2 = 1$$, with eigenvectors $$u_1 = (1, 1)/\sqrt2$$ and $$u_2 = (1, -1)/\sqrt2$$. PC1 keeps $$3/4 = 75\%$$ of the variance, and keeping only PC1 leaves a mean squared error of $$\lambda_2 = 1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does the direction that keeps the most variance also give the smallest reconstruction error?</summary>

The residual of a projection is perpendicular to the kept direction, so by Pythagoras each $$\lVert x_i \rVert^2$$ splits into kept and lost parts. The total $$\frac1n\sum_i \lVert x_i \rVert^2$$ is fixed by the data, so the mean error is that total minus $$u^\top S u$$: maximizing one minimizes the other (see [Minimizing the reconstruction error](#minimizing-the-reconstruction-error)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Before training a classifier you reduce the features with PCA to the top 10 components. Is it safe to assume the information that separates the classes was kept?</summary>

No. PCA never looks at the labels and keeps the directions of largest variance, which need not be the ones that separate the classes; a low-variance discriminative direction can be the first one dropped. Treat the number of components as a hyperparameter and check it on validation data.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your features are height in millimetres and weight in kilograms. What will PC1 mostly be, and what should you do?</summary>

Mostly height, only because its numbers, and hence its variance, are far larger. Standardize each feature to unit variance first (PCA of the correlation matrix) whenever the features have different units.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The covariance eigenvalues of a 5-feature dataset are $$5, 3, 1, 0.5, 0.5$$. How many components keep at least 90% of the variance, and what is then the mean squared reconstruction error?</summary>

The total is 10. Two components keep $$8/10 = 80\%$$ and three keep $$9/10 = 90\%$$, so $$k = 3$$. The error is the sum of the dropped eigenvalues, $$0.5 + 0.5 = 1$$.

</details>

## Learn more

- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 10 "Dimensionality Reduction with Principal Component Analysis".
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 12 "Unsupervised Learning", the section on principal components analysis.
- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): the chapter on principal components analysis.
