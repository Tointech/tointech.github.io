---
title: Principal Component Analysis
updated: 2027-01-02
order: 2
tags: [unsupervised, dimensionality-reduction]
aliases: [PCA]
---
> **Why it matters.** Data points with many coordinates often lie close to a line, a plane, or another flat space with few dimensions. Principal component analysis (PCA) finds the directions along which the data vary most. Keeping only those directions makes the data smaller, removes some noise, and lets you draw points with hundreds of coordinates in a plane.

**Builds on:** [[Eigenvalues and Eigenvectors]] · [[Singular Value Decomposition]] · [[Expectation and Variance]] · [[Euclidean Distance]]<br>**Leads to:** [[Gaussian Mixture Models and EM]] · [[Autoencoders and VAEs]] · [[Embeddings]]
{: .nb-path}

## Data that is flatter than it looks

Measure the height and the arm span of 500 people. Each person is a point in 2D, for example $$(180, 183)$$ in centimetres. The points do not fill the plane. They form a thin diagonal ellipse, because tall people have long arms. So one number, the position along the long axis of the ellipse (the "overall size"), describes a person almost completely. The second number, the distance from that axis, is small for everyone. **Principal component analysis** (PCA) finds such axes for data with any number of coordinates. It gives directions of length 1 that are perpendicular to each other (an orthonormal set), ordered by how much the data vary along them. Keep the positions along the first few and drop the rest. Among all descriptions of this kind with the same number of coordinates, this one has the smallest squared error, as shown below.

## Centring the data and its covariance

Write the $$n$$ data points, each with $$d$$ features, as the rows of a matrix $$X \in \mathbb{R}^{n \times d}$$. The entry $$x_{ij}$$ is feature $$j$$ of point $$i$$. Then **centre** the data: subtract from each column its mean, so that every feature has mean zero. We want directions of spread around the middle of the data. Without this step, directions are measured from the origin, and if the data lie far from it, the first direction mostly points from the origin to the mean. The **sample covariance matrix** of the centred data is

$$
S = \frac{1}{n} X^\top X \in \mathbb{R}^{d \times d}, \qquad S_{jl} = \frac{1}{n} \sum_{i=1}^n x_{ij}\, x_{il} .
$$

The diagonal entry $$S_{jj}$$ is the variance of feature $$j$$, and $$S_{jl}$$ is the covariance of features $$j$$ and $$l$$, positive when they tend to rise together ([[Expectation and Variance]]). For example, the points $$(1, 2), (3, 3), (5, 7)$$ have mean $$(3, 4)$$. Centred, they are $$(-2, -2), (0, -1), (2, 3)$$. So $$S_{11} = (4 + 0 + 4)/3 = 2.67$$, $$S_{22} = (4 + 1 + 9)/3 = 4.67$$ and $$S_{12} = (4 + 0 + 6)/3 = 3.33$$. Some programs divide by $$n - 1$$ instead of $$n$$, which makes the estimate of the variance right on average. For PCA this only multiplies all of $$S$$ by the same factor and changes no direction.

How much do the data vary along some other direction? Describe the direction by a unit vector $$u$$ (length 1). The position of point $$x_i$$, written as a column, along $$u$$ is the dot product $$u^\top x_i$$, its projection. These numbers have average 0 because the data are centred, so their variance is the average of their squares:

$$
\frac{1}{n} \sum_{i=1}^n (u^\top x_i)^2 = \frac{1}{n} \sum_{i=1}^n u^\top x_i\, x_i^\top u = u^\top S\, u .
$$

The last step uses that the average of the matrices $$x_i x_i^\top$$ is exactly $$S$$. So $$u^\top S u$$ is the variance of the data along direction $$u$$.

Here is an example with two features, whose variances are 4 and 1 and whose covariance is 1.6. Then $$u^\top S u = 4u_1^2 + 2 \times 1.6\, u_1 u_2 + u_2^2$$, where $$u_1, u_2$$ are the two entries of $$u$$ (only here; from the next section on, $$u_1$$ and $$u_2$$ are whole vectors). Try three directions. The diagonal $$(1, 1)$$ has length $$\sqrt2$$, so it is divided by $$\sqrt2$$ to get length 1:

| Direction $$u$$ | Variance along it, $$u^\top S u$$ |
| --- | --- |
| $$(1, 0)$$, the first feature alone | 4 |
| $$(0, 1)$$, the second feature alone | 1 |
| $$(1, 1)/\sqrt2$$, the diagonal | $$(4 + 3.2 + 1)/2 = 4.1$$ |

The diagonal has more variance than either feature. A direction between it and the first axis has even more: for $$u = (0.9, 0.436)$$ the variance is $$4 \times 0.81 + 3.2 \times 0.9 \times 0.436 + 0.19 = 4.69$$. PCA asks which $$u$$ makes $$u^\top S u$$ largest.

## Maximizing the variance

Maximize $$u^\top S u$$ subject to $$\lVert u \rVert^2 = 1$$ (without this condition, doubling $$u$$ would make the value four times as large, and there would be no maximum). A [[Lagrange Multipliers|Lagrange multiplier]] $$\lambda$$ handles the condition: subtract $$\lambda$$ times the constraint and set the gradient to zero.

$$
\mathcal{L}(u, \lambda) = u^\top S u - \lambda\, (u^\top u - 1)
$$

$$
\nabla_u \mathcal{L} = 2 S u - 2 \lambda u = 0
$$

$$
S u = \lambda u .
$$

This says that $$u$$ is an eigenvector of $$S$$: multiplying by $$S$$ only stretches it, by the factor $$\lambda$$ ([[Eigenvalues and Eigenvectors]]). The maximum must be at one of these directions, and there the variance is $$u^\top S u = \lambda\, u^\top u = \lambda$$. So the maximum is the largest eigenvalue $$\lambda_1$$, reached at its eigenvector $$u_1$$: the **first principal component**.

The second component maximizes the variance among directions orthogonal to $$u_1$$, and the same argument gives the eigenvector of the second-largest eigenvalue, and so on. Since $$S$$ is symmetric, it has $$d$$ orthonormal eigenvectors $$u_1, \dots, u_d$$. Their eigenvalues are variances, so none is negative, and we number them from large to small: $$\lambda_1 \ge \dots \ge \lambda_d \ge 0$$. They are the principal components, and

- $$\lambda_j$$ is the variance of the data along $$u_j$$;
- the positions along two different components are uncorrelated. Their covariance is $$u_j^\top S u_l = \lambda_l\, u_j^\top u_l$$, which is 0 for $$j \ne l$$ because the two vectors are perpendicular;
- the total variance stays the same: $$\sum_j \lambda_j = \operatorname{tr}(S) = \sum_j S_{jj}$$, the sum of the feature variances. Here $$\operatorname{tr}$$ is the trace, the sum of the diagonal, which always equals the sum of the eigenvalues.

PCA is a rotation of the coordinate system to the axes of the data's ellipse, followed by dropping the thin axes.

<figure class="nb-fig">
<div class="nb-widget" data-widget="pca" data-config='{"rho":0.8,"sx":2,"sy":1,"n":60}'></div>
<figcaption>Figure 1. Try it: the sliders set the spread of the cloud along x and y and the correlation ρ between them; PC1 and PC2 (orange and green) are the first and second principal components, drawn two standard deviations (2√λ) to each side. At ρ = 0 the axes line up with x and y; raise ρ and they rotate. With equal spreads and ρ = 0 the cloud is round, both eigenvalues are equal, and no direction is special. Turn on the projection to replace each point by its nearest point on the PC1 line; the mean squared error of this is exactly λ₂. Drag a single point far away and watch it swing PC1.</figcaption>
</figure>

## Minimizing the reconstruction error

A different question gives the same answer. Store for each point only one number, its position $$z_i = u^\top x_i$$ along $$u$$. From this number we can rebuild an approximate point, $$\hat x_i = z_i u$$: go the distance $$z_i$$ from the origin (the mean of the centred data) in direction $$u$$. Which line makes the average squared error of this smallest? What is lost, $$x_i - \hat x_i$$, is perpendicular to $$u$$. So $$x_i$$ is the long side of a right triangle, and by Pythagoras

$$
\lVert x_i \rVert^2 = \lVert \hat x_i \rVert^2 + \lVert x_i - \hat x_i \rVert^2 = (u^\top x_i)^2 + \lVert x_i - \hat x_i \rVert^2 .
$$

Average over the data:

$$
\frac{1}{n} \sum_i \lVert x_i - \hat x_i \rVert^2 = \frac{1}{n} \sum_i \lVert x_i \rVert^2 - u^\top S u .
$$

The first term is fixed by the data. It does not depend on $$u$$. So the error is smallest when the variance that is kept, $$u^\top S u$$, is largest, and the best direction is again $$u_1$$. If we keep $$k$$ components, we store $$k$$ numbers per point and rebuild $$\hat x_i = \sum_{j \le k} (u_j^\top x_i)\, u_j$$. The same steps give

$$
\text{mean squared reconstruction error} = \sum_{j > k} \lambda_j ,
$$

the sum of the eigenvalues you dropped. No other $$k$$-dimensional flat space through the mean does better. The idea of compressing and rebuilding also works without straight lines. An autoencoder ([[Autoencoders and VAEs]]) uses one neural network to compress (the encoder) and a second one to rebuild (the decoder), so it can also follow curved shapes. If both networks are linear and trained with squared error, the best autoencoder finds the same flat space as PCA, though it may describe it with different directions.

## PCA of a 2×2 covariance by hand

Take the two features of the table above, which are also the starting values in Figure 1. The standard deviations are 2 and 1, so the variances are 4 and 1. The correlation is 0.8, and the covariance is the correlation times both standard deviations, $$0.8 \times 2 \times 1 = 1.6$$:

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

**First component.** Look for an eigenvector $$(a, b)$$. The first row of $$(S - \lambda_1 I) \begin{pmatrix} a \\ b \end{pmatrix} = 0$$ reads $$(4 - 4.693)\, a + 1.6\, b = 0$$, so $$b = (0.693/1.6)\, a = 0.433\, a$$. Take $$a = 1$$: the vector $$(1, 0.433)$$ has length $$\sqrt{1 + 0.433^2} = 1.090$$. Divide by this length to get $$u_1 = (0.918, 0.398)$$. It points $$23.4°$$ above the x-axis, since $$\tan 23.4° = 0.433$$. The second component is perpendicular to it, $$u_2 = (-0.398, 0.918)$$.

**What it means.** PC1 carries $$4.693 / 5 = 93.9\%$$ of the variance. Keeping only PC1 compresses every 2D point to one number, with mean squared error $$\lambda_2 = 0.307$$ (what the projection toggle in Figure 1 reports). For the point $$x = (2, 1)$$: $$z = 0.918 \times 2 + 0.398 \times 1 = 2.233$$, reconstructed as $$2.233\, u_1 = (2.049, 0.888)$$, a squared error of $$(2 - 2.049)^2 + (1 - 0.888)^2 = 0.015$$. That is far below the average of 0.307, because this point lies close to the main axis.

The correlation is what tilts the axis: with $$\rho = 0$$ the eigenvectors would be the coordinate axes, with variances 4 and 1.

## Computing it with the SVD

You do not need to form $$S$$. Take the [[Singular Value Decomposition]] of the centred data matrix, $$X = U \Sigma V^\top$$, with orthonormal columns in $$U$$ and $$V$$ and the singular values $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$ on the diagonal of $$\Sigma$$. Because the columns of $$U$$ are orthonormal, $$U^\top U = I$$ drops out:

$$
S = \frac{1}{n} X^\top X = \frac{1}{n} V \Sigma U^\top U \Sigma V^\top = V\, \frac{\Sigma^2}{n}\, V^\top .
$$

This has the form of an eigendecomposition of $$S$$: orthonormal vectors in $$V$$ with a diagonal matrix between them. So:

- the principal components are the columns of $$V$$ (the right singular vectors);
- the variances are $$\lambda_j = \sigma_j^2 / n$$;
- the coordinates of the data in the new basis, the **scores**, are $$Z = X V = U \Sigma$$; keeping $$k$$ columns gives the compressed data.

**Accuracy.** Working with $$X$$ directly is more accurate. Forming $$X^\top X$$ squares the singular values: if they range from 1 down to $$10^{-9}$$, their squares range from 1 down to $$10^{-18}$$. A float64, the usual 64-bit number, holds only about 16 digits. Next to 1, a value of $$10^{-18}$$ is below the last digit, so the smallest direction is lost to [[Floating-Point Numbers|rounding]]. (In other words, the condition number, the ratio of largest to smallest, is squared.)

**Speed.** Here forming $$S$$ can be the better choice. With far more samples than features, computing the small $$d \times d$$ matrix $$S$$ and its eigenvectors is faster than the SVD of the long matrix $$X$$. PCA in the Python library scikit-learn does that by default when there are fewer than 1000 features and more than 10 times as many samples. The time for a full SVD of an $$n \times d$$ matrix grows like $$n d \min(n, d)$$. If you need only the first $$k$$ components and $$k$$ is much smaller than $$d$$, there are approximate methods that compute just those and skip the rest of the work.

**Best approximation.** The truncated SVD, which keeps only the top $$k$$ singular values, is also the best rank-$$k$$ approximation of $$X$$ (the Eckart–Young theorem). A rank-$$k$$ matrix is one whose rows all lie in a $$k$$-dimensional flat space, so this is the statement about the smallest reconstruction error again, now for the whole matrix.

## How many components, and on what scale

**Explained variance.** The fraction of the variance kept by the first $$k$$ components is

$$
\frac{\lambda_1 + \dots + \lambda_k}{\lambda_1 + \dots + \lambda_d} .
$$

In the example above it is $$4.693/5 = 0.939$$ for $$k = 1$$. A common habit is to keep enough components for 90% or 95%. Another is to plot the eigenvalues in decreasing order (a **scree plot**) and stop where the curve becomes flat, because small eigenvalues of similar size are what random noise produces. If you want to draw the data, you have to take $$k = 2$$ or 3, whatever the fraction is. When PCA is a preprocessing step for a model, treat $$k$$ as a hyperparameter and choose it on validation data ([[Train, Validation and Test Sets]]).

**Standardize when units differ.** PCA maximizes variance, and variance depends on units. Suppose heights differ between people by about 100 mm and weights by about 15 kg. The variances are then about $$100^2 = 10{,}000$$ and $$15^2 = 225$$, and PC1 is almost exactly "height". With height in metres the variance is $$0.1^2 = 0.01$$, and PC1 is almost exactly "weight". So if features have different units, divide each by its standard deviation first. Every variance is then 1, and the covariances become correlations, so this is PCA of the correlation matrix. If all features share a meaningful unit (for example the brightness of pixels), leave them unscaled, because then a larger variance is a real difference.

**Variance is not relevance.** PCA never looks at labels. The direction that separates two classes can have a small variance and be the first one dropped. In the height and arm span example, the small distance from the long axis is dropped, but if the question is who has unusually long arms, it is exactly the number you need.

**Other caveats.** If $$u_1$$ is a principal component, so is $$-u_1$$, and a program may return either one. So before you compare components from two runs, flip signs until they agree. If two eigenvalues are equal, even the directions are not fixed: any two perpendicular directions in their plane will do. Squared error makes PCA sensitive to outliers: one far point can swing PC1 (try it in Figure 1). And PCA finds only straight directions. Points on a spiral in the plane can be described by one number, the distance along the curve, but PCA needs both of its components to describe them.

## Where PCA is used

- **Compression and denoising.** Keep the top components and reconstruct: if the signal lies near a flat space with few dimensions and the noise is spread evenly over all directions, dropping the small components removes most of the noise and little signal. With 10 of 100 directions kept, 90% of such noise is gone.
- **Visualization.** Plot the first two scores to look at a high-dimensional dataset, such as the activity of thousands of genes in each of many cells, or [[Embeddings]], the vectors with which a neural network represents words. t-SNE and UMAP are two other methods for such maps. They are not linear: they try to keep near neighbours near each other. They are commonly run after a PCA to about 50 dimensions.
- **Preprocessing.** A model with fewer input features has fewer weights to fit, so it trains faster. The scores are also uncorrelated, so a linear model does not have to divide the credit between near copies of one feature. Dividing each score by its standard deviation $$\sqrt{\lambda_j}$$ gives **whitened** data: every direction has variance 1 and all covariances are 0.
- **Analysing models.** The same calculation can be applied to the numbers inside a neural network, its weight matrices or its intermediate outputs. If a few singular values are much larger than the rest, a few directions carry most of it. When a trained model is adapted to a new task, the change of its weight matrices can be approximated well by a matrix of low rank. [[Fine-Tuning and LoRA|LoRA]] uses this to train far fewer numbers.
- **Ridge regression.** [[Regularization]] shows that ridge shrinks the weights most along the principal directions with low variance. Keeping only the first components in a regression goes further: it sets the weight along the low-variance directions to exactly zero.

<figure class="nb-fig">
<img src="/assets/img/notebook/pca-cifar10-eigenvectors.jpg" alt="Four grids of small images side by side. Original images: 49 colour photos of planes, cars, animals and ships. Top 144 eigenvectors: smooth patterns that start as uniform patches and blobs and become finer checkerboard-like stripes further down the grid. Reduced images: the same 49 photos, recognizable but blurred. Whitened images: the same photos as grey images with only edges and fine detail visible." width="680" loading="lazy">
<figcaption>Figure 2. PCA on CIFAR-10, a dataset of small photos. Each 32×32 colour image is a vector of 32 × 32 × 3 = 3072 numbers. From left: 49 example images; the first 144 principal directions, each shown as an image (the first ones change slowly across the image, later ones have finer stripes); the 49 images rebuilt from their positions along those 144 directions, blurred but recognizable although 144 is under 5% of 3072; and the whitened images, in which every direction is rescaled to unit variance, so the weak directions, which hold edges and fine detail, count as much as the strong ones.
<span class="nb-credit">Source: Andrej Karpathy, <a href="https://cs231n.github.io/neural-networks-2/">CS231n: Neural Networks Part 2</a>, "Data Preprocessing". MIT.</span></figcaption>
</figure>

PCA can also be written as a model of how the data arise, called probabilistic PCA: $$x = W z + \mu + \varepsilon$$. First draw $$k$$ hidden numbers $$z \sim \mathcal{N}(0, I)$$ from a [[Gaussian Distribution|Gaussian]]. The matrix $$W$$ places them in the flat space of the data, $$\mu$$ is the mean, and $$\varepsilon$$ is a small Gaussian noise, equally large in every direction. $$W$$, $$\mu$$ and the size of the noise are fitted by maximum likelihood. The next note, [[Gaussian Mixture Models and EM]], uses another hidden variable of this kind, the group of a point. A variational autoencoder (VAE) replaces $$W z$$ by a neural network.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Find the principal components of the covariance matrix $$S = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$$, the share of variance PC1 keeps, and the mean squared error of a one-component reconstruction.</summary>

$$\det(S - \lambda I) = (2 - \lambda)^2 - 1 = 0$$ gives $$2 - \lambda = \pm 1$$, so $$\lambda_1 = 3$$ and $$\lambda_2 = 1$$. The eigenvectors are $$u_1 = (1, 1)/\sqrt2$$ and $$u_2 = (1, -1)/\sqrt2$$; check: $$S (1, 1)^\top = (3, 3)^\top$$ and $$S (1, -1)^\top = (1, -1)^\top$$. PC1 keeps $$3/(3 + 1) = 75\%$$ of the variance, and keeping only PC1 leaves a mean squared error of $$\lambda_2 = 1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does the direction that keeps the most variance also give the smallest reconstruction error?</summary>

The residual of a projection is perpendicular to the kept direction, so by Pythagoras each $$\lVert x_i \rVert^2$$ splits into kept and lost parts. The total $$\frac1n\sum_i \lVert x_i \rVert^2$$ is fixed by the data, so the mean error is that total minus $$u^\top S u$$: maximizing one minimizes the other (see [Minimizing the reconstruction error](#minimizing-the-reconstruction-error)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Before training a classifier you reduce the features with PCA to the top 10 components. Is it safe to assume the information that separates the classes was kept?</summary>

No. PCA never looks at the labels and keeps the directions of largest variance, which need not be the ones that separate the classes; a direction that separates them but has a low variance can be the first one dropped. Treat the number of components as a hyperparameter and check it on validation data.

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
