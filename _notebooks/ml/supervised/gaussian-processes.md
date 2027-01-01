---
title: Gaussian Processes
updated: 2027-01-01
order: 7
tags: [supervised, regression, bayesian]
aliases: [GP, Gaussian Process, Gaussian Process Regression, Kriging]
---

> **Why it matters.** Most models give one answer. A Gaussian process gives a whole distribution of functions consistent with the data, so every prediction comes with an error bar that grows where data are missing. It needs only a notion of similarity between inputs (a kernel), works well with a few dozen points, and fits its own hyperparameters from the data. That makes it the standard model behind Bayesian optimization of expensive experiments, including the tuning of neural networks.

**Builds on:** [[Gaussian Distribution]] · [[Bayes' Theorem]] · [[Linear Regression]] · [[Support Vector Machines]] · [[Matrices]]<br>**Leads to:** [[Hyperparameter Tuning]] · [[Calibration and Uncertainty]] · [[Active Learning]]
{: .nb-path}

## A distribution over functions

[[Linear Regression]] picks a family of functions, $$f(x) = w^\top x$$, and estimates its parameters. A Bayesian version would put a prior on $$w$$, which induces a distribution over lines. A Gaussian process skips the parameters and puts a distribution directly on functions.

How can a probability distribution live on functions, which have infinitely many values? By describing only the values at a few inputs at a time.

Start with two inputs, $$x = 0$$ and $$x = 1$$. Before seeing data we do not know $$f(0)$$ or $$f(1)$$, so treat them as two random numbers, each with mean 0 and variance 1. If we believe the function is smooth, the two numbers should be similar, so we give them a positive covariance, say 0.6. Together they follow a two-variable Gaussian. If we now learn that $$f(0)$$ is high, we expect $$f(1)$$ to be fairly high too.

A Gaussian process does this for any number of inputs. Formally, a **Gaussian process** (GP) is a collection of random variables $$f(x)$$, one for every input $$x$$, such that any finite set of them is jointly Gaussian:

$$
\big(f(x_1), \dots, f(x_n)\big) \sim \mathcal{N}(\mathbf{m}, K), \qquad m_i = m(x_i), \qquad K_{ij} = k(x_i, x_j) .
$$

We write $$f \sim \mathcal{GP}(m, k)$$. Two functions define it:

- The **mean function** $$m(x)$$ is the expected value at $$x$$, usually taken to be 0 after centring the targets.
- The **covariance function** or **kernel** $$k(x, x')$$ is the covariance between $$f(x)$$ and $$f(x')$$. In the example above, $$k(0, 1) = 0.6$$.

Think of $$f$$ as a Gaussian vector with one coordinate per possible input. We never handle it whole, only the coordinates at the inputs we care about, so every computation is a computation with an ordinary multivariate Gaussian ([[Gaussian Distribution#The multivariate Gaussian|multivariate Gaussian]]).

## Kernels as similarity

The kernel says how much knowing $$f$$ at one input tells you about $$f$$ at another. If nearby inputs have strongly correlated outputs, the function cannot jump between them: it is smooth. The most common choice is the **RBF** (squared exponential) kernel,

$$
k(x, x') = \sigma_f^2 \exp\!\Big(-\frac{\lVert x - x' \rVert^2}{2 \ell^2}\Big) ,
$$

with two hyperparameters.

- The **length-scale** $$\ell$$ sets how far apart two inputs must be before their outputs become unrelated. The correlation $$k(x, x')/\sigma_f^2$$ is $$e^{-1/2} = 0.61$$ at distance $$\ell$$, $$e^{-2} = 0.14$$ at $$2\ell$$, and $$e^{-4.5} = 0.011$$ at $$3\ell$$. Small $$\ell$$: wiggly functions; large $$\ell$$: slowly varying ones.
- The **signal variance** $$\sigma_f^2 = k(x, x)$$ is the variance of $$f(x)$$ at any single input: the typical vertical size of the function, about $$\pm 2\sigma_f$$ around the mean.

This is the same Gaussian kernel used by [[Support Vector Machines]], with $$\gamma = 1/(2\ell^2)$$, and the same rule decides which functions are valid kernels: every matrix $$[k(x_i, x_j)]_{ij}$$ must be symmetric positive semidefinite, since it is a covariance matrix. Other kernels encode other beliefs: the Matérn family gives rougher functions, a periodic kernel gives repeating ones, the linear kernel $$k(x, x') = x^\top x'$$ gives straight lines (and turns GP regression into Bayesian linear regression). Sums and products of kernels are kernels, so beliefs combine: "a smooth trend plus a yearly cycle" is an RBF kernel plus a periodic kernel.

## The prior over functions

To see what a GP believes before any data, draw random functions from it. A computer can easily draw independent Gaussian numbers, but the values of a smooth function must be correlated. So we draw independent numbers and mix them.

For the two inputs 0 and 1 with $$\ell = 1$$ and $$\sigma_f = 1$$, the covariance is $$k(0, 1) = 0.607$$. Draw independent $$z_1, z_2 \sim \mathcal{N}(0, 1)$$ and set

$$
f(0) = z_1, \qquad f(1) = 0.607\, z_1 + 0.795\, z_2 .
$$

Both values have variance 1 (for the second, $$0.607^2 + 0.795^2 = 1$$), and because they share $$z_1$$ their covariance is 0.607, as required.

For a whole curve, do the same on a grid of inputs:

1. Choose a grid $$x_1, \dots, x_m$$ and build the $$m \times m$$ matrix $$K$$ of kernel values.
2. Factor $$K = L L^\top$$ with a Cholesky decomposition, where $$L$$ is lower triangular. Its rows are the mixing weights; for the two inputs above they are $$(1, 0)$$ and $$(0.607, 0.795)$$. First add a tiny "jitter" such as $$10^{-8} I$$ to $$K$$, for numerical stability.
3. Draw $$z \sim \mathcal{N}(0, I)$$ and set $$f = L z$$. The covariance of $$f$$ is then $$L L^\top = K$$.

Joined up, the $$m$$ values look like a curve. Figure 1a shows five such draws with $$\ell = 1$$ and $$\sigma_f = 1$$: smooth curves that change direction roughly every couple of units and mostly stay within $$\pm 2$$. Every one of them is a function the model considers plausible before seeing data.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-processes-prior-posterior.png" alt="Three panels with x from −5 to 5. a: five smooth random curves, mostly inside a grey band from −2 to 2. b: two black data points at (0, 1) and (2, −1); a blue mean curve passes through both and returns to zero far away; a light-blue band pinches to zero width at the data and widens to ±2 far from them; an orange error bar at x = 1 spans about −1.19 to 1.19 around 0; three grey sample curves all pass through the two points. c: twelve noisy black points between x = −4.5 and 2, a dashed true curve and a blue mean curve that follows it closely where there are data; beyond x = 2 the mean drifts back to zero and the band widens, while the dashed curve dips to about −1.4." loading="lazy">
<figcaption>Figure 1. Gaussian-process regression, before and after seeing data. (a) Five functions drawn from the prior; the grey band covers ± 2 standard deviations. (b) After two exact observations: every curve passes through both points, and the light blue band closes at the data and opens away from them. The orange bar is the prediction at x = 1 worked out below. (c) Twelve noisy observations of the dashed curve: the band is narrow among the data and wide beyond x = 2, where the model guesses wrong but says it is unsure. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: seeded simulation. Figure drawn for this notebook.</span></figcaption>
</figure>

## The posterior after seeing data

**One observation first.** Suppose we observe $$y_1 = f(x_1)$$, without noise, and want to predict $$f$$ at one test input $$x_*$$. The two values are jointly Gaussian, so the two-variable formula in [[Gaussian Distribution]] gives the mean and variance of $$f(x_*)$$ once $$y_1$$ is known:

$$
\mu(x_*) = \frac{k(x_1, x_*)}{k(x_1, x_1)}\, y_1, \qquad \sigma^2(x_*) = k(x_*, x_*) - \frac{k(x_1, x_*)^2}{k(x_1, x_1)} .
$$

The prediction is a fraction of the observed value, and the variance goes down by what the observation explains. With $$k(x_1, x_1) = k(x_*, x_*) = 1$$, $$k(x_1, x_*) = 0.607$$ and $$y_1 = 1$$, the prediction is 0.607 and the variance falls from 1 to $$1 - 0.607^2 = 0.632$$. If $$x_*$$ is far from $$x_1$$, the covariance is almost 0, and we are back to the prior.

**Many observations.** The general case is the same calculation with matrices. Observe the function at training inputs $$X = (x_1, \dots, x_n)$$, still without noise, $$y_i = f(x_i)$$, and predict at test inputs $$X_*$$. Three blocks of kernel values are needed: $$K$$ between training inputs, $$K_*$$ between training and test inputs, and $$K_{**}$$ between test inputs. By the definition of a GP, the training values and the test values are jointly Gaussian:

$$
\begin{pmatrix} \mathbf{y} \\ \mathbf{f}_* \end{pmatrix} \sim \mathcal{N}\!\left( \mathbf{0},\ \begin{pmatrix} K & K_* \\ K_*^\top & K_{**} \end{pmatrix} \right), \qquad K = k(X, X),\quad K_* = k(X, X_*),\quad K_{**} = k(X_*, X_*) .
$$

Conditioning a joint Gaussian on some of its coordinates gives a Gaussian again. The formulas are the matrix version of the two above, with $$K^{-1}$$ in the place of the division:

$$
\mathbf{f}_* \mid \mathbf{y} \sim \mathcal{N}(\boldsymbol\mu_*, \Sigma_*), \qquad \boldsymbol\mu_* = K_*^\top K^{-1} \mathbf{y}, \qquad \Sigma_* = K_{**} - K_*^\top K^{-1} K_* .
$$

This is [[Bayes' Theorem]] at work: prior over functions times likelihood of the data gives the posterior over functions, and because everything is Gaussian the result has a closed form, with no sampling or optimization. Read the two formulas separately.

**The mean** at a single test input $$x_*$$ can be written two ways. As $$\mu(x_*) = \sum_i w_i(x_*)\, y_i$$ with weights $$w(x_*) = K^{-1} k(X, x_*)$$, it is a weighted combination of the training targets, like [[k-Nearest Neighbors|k-nearest neighbours]] but with weights computed from the kernel and adjusted for how the training points correlate with each other. As $$\mu(x_*) = \sum_i \alpha_i\, k(x_i, x_*)$$ with $$\alpha = K^{-1} \mathbf{y}$$, it is a sum of kernel bumps centred on the training points: the same form as a kernel SVM's decision function, except that every training point contributes.

**The covariance** is the prior covariance minus what the data explain. It does not depend on the targets $$\mathbf{y}$$ at all, only on where the training inputs are. Near a training point the variance shrinks; far from all of them $$K_*$$ is close to 0 and the variance returns to the prior's $$\sigma_f^2$$. The model knows where it has seen data.

### One and two points by hand

Use $$\ell = 1$$, $$\sigma_f = 1$$, so $$k(x, x') = e^{-(x - x')^2/2}$$, and noise-free data.

**One point,** $$(x_1, y_1) = (0, 1)$$. Then $$K = 1$$. At $$x_* = 1$$, $$k(0, 1) = e^{-1/2} = 0.607$$, so

$$
\mu(1) = 0.607 \cdot 1 = 0.607, \qquad \sigma^2(1) = 1 - 0.607^2 = 0.632, \qquad \sigma(1) = 0.795 .
$$

At $$x_* = 3$$, $$k(0, 3) = e^{-4.5} = 0.011$$: the mean is 0.011 and the variance 0.9999. Three length-scales away, the data point says almost nothing and the prediction is the prior.

**Two points,** adding $$(x_2, y_2) = (2, -1)$$. Now $$k(0, 2) = e^{-2} = 0.135$$ and

$$
K = \begin{pmatrix} 1 & 0.135 \\ 0.135 & 1 \end{pmatrix}, \qquad \alpha = K^{-1} \mathbf{y} = \frac{1}{1 - 0.135} \begin{pmatrix} 1 \\ -1 \end{pmatrix} = \begin{pmatrix} 1.157 \\ -1.157 \end{pmatrix}
$$

(check: $$K (1, -1)^\top = (0.865, -0.865)^\top$$, and $$0.865 \cdot 1.157 = 1$$, so $$K \alpha = \mathbf{y}$$). At $$x_* = 1$$, halfway between, $$k_* = (0.607, 0.607)$$:

$$
\mu(1) = 0.607 \cdot 1.157 - 0.607 \cdot 1.157 = 0, \qquad \sigma^2(1) = 1 - k_*^\top K^{-1} k_* = 1 - \frac{2 \cdot 0.607^2}{1 + 0.135} = 1 - 0.648 = 0.352 .
$$

The mean is 0 by symmetry, and the standard deviation has dropped from 0.795 to 0.593 because there is now evidence on both sides. That is the orange bar in Figure 1b. At $$x_* = 0.5$$, $$k_* = (e^{-0.125}, e^{-1.125}) = (0.882, 0.325)$$, so $$\mu(0.5) = 1.157\,(0.882 - 0.325) = 0.645$$ and the variance is only 0.178: closer to a known point, more confident.

## Noisy observations

Real targets are noisy: $$y_i = f(x_i) + \varepsilon_i$$ with $$\varepsilon_i \sim \mathcal{N}(0, \sigma_n^2)$$ independent. The noise adds to the covariance of the observations but not to their covariance with $$f_*$$, so the only change is $$K \to K + \sigma_n^2 I$$:

$$
\boldsymbol\mu_* = K_*^\top (K + \sigma_n^2 I)^{-1} \mathbf{y}, \qquad \Sigma_* = K_{**} - K_*^\top (K + \sigma_n^2 I)^{-1} K_* .
$$

With the single point $$(0, 1)$$ and $$\sigma_n^2 = 0.1$$, the mean at $$x = 0$$ is $$1/1.1 = 0.909$$, not 1: the model no longer trusts the observation exactly. The variance of $$f(0)$$ is $$1 - 1/1.1 = 0.091$$, small but not zero. To predict a new noisy *observation* $$y_*$$ rather than $$f(x_*)$$, add $$\sigma_n^2$$ to the variance.

The noisy posterior mean is exactly **kernel ridge regression** with penalty $$\lambda = \sigma_n^2$$: noise in the GP plays the role of [[Regularization]] in the point-estimate view. What the GP adds is the variance, and a principled way to choose $$\sigma_n$$ and the kernel's hyperparameters.

## Hyperparameters from the marginal likelihood

The length-scale matters a great deal (Figure 2a, b). How should it be chosen? Cross-validation works, but a GP offers something cheaper: the probability of the observed targets under the model, with the function integrated out. Since $$\mathbf{y} \sim \mathcal{N}(0, K_y)$$ with $$K_y = K + \sigma_n^2 I$$, the **log marginal likelihood** is

$$
\log p(\mathbf{y} \mid X, \theta) = -\tfrac12\, \mathbf{y}^\top K_y^{-1} \mathbf{y} \;-\; \tfrac12 \log \det K_y \;-\; \tfrac{n}{2} \log 2\pi ,
$$

for hyperparameters $$\theta = (\ell, \sigma_f, \sigma_n)$$. The first term rewards fitting the data. The second penalizes a model that allows too much.

To see the two terms compete, take a single observation $$y = 1$$. Then $$K_y$$ is just one number, the variance $$v$$ that the model gives to $$y$$:

| Variance $$v$$ | First term, $$-\tfrac12 y^2 / v$$ | Second term, $$-\tfrac12 \log v$$ | Probability density of $$y = 1$$ |
| --- | --- | --- | --- |
| 0.1 | −5 | 1.15 | 0.009 |
| 1 | −0.5 | 0 | 0.242 |
| 100 | −0.005 | −2.30 | 0.040 |

With $$v = 0.1$$ the model expects values near 0, and 1 is a surprise. With $$v = 100$$ almost any value is acceptable, so the model gives little probability to each one, including 1. The middle model does best.

With many observations, the determinant of $$K_y$$ plays the role of $$v$$. A flexible model (short $$\ell$$, large $$\sigma_f$$) has a large determinant: it spreads its probability over many possible datasets and so gives less to any particular one. Maximizing the sum therefore prefers the simplest model that still explains the data, a principle known as Occam's razor.

This method is called **type-II maximum likelihood** (or empirical Bayes): maximum likelihood ([[Maximum Likelihood and MAP Estimation]]) applied to hyperparameters, after the function itself has been integrated out. In practice it is maximized with a gradient-based optimizer from several starting points, since it can have more than one local maximum.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-processes-length-scale.png" alt="Three panels. a: the twelve noisy points with ℓ = 0.3; the orange mean curve passes near every point but sags back to zero between them, with a band that balloons in every gap; log ML = −9.7. b: the same points with ℓ = 3; the green mean is a slow wave that misses the bumps, with a fitted noise sd of 0.40 and log ML = −13.7. c: log marginal likelihood against ℓ on a log axis from 0.1 to 5, a single peak at ℓ = 0.88 (blue dot, about −5.9), with the orange dot at ℓ = 0.3 (−9.7) and the green dot at ℓ = 3 (−13.7)." loading="lazy">
<figcaption>Figure 2. The length-scale on the data of Figure 1c. For each ℓ, σ_f and σ_n are refitted by maximizing the marginal likelihood (on a grid). (a) ℓ = 0.3: the mean chases individual points and reverts toward 0 in the gaps, where the band balloons. (b) ℓ = 3: the model can only draw slow waves, so it explains the bumps as noise, fitting σ_n = 0.40 where the truth is 0.15. (c) The log marginal likelihood peaks at ℓ = 0.88, where the fitted noise is σ_n = 0.14; that is the fit shown in Figure 1c. The data are about 40 times more probable there than at ℓ = 0.3 and over 2,000 times more probable than at ℓ = 3.
<span class="nb-credit">Data: seeded simulation (computed). Figure drawn for this notebook.</span></figcaption>
</figure>

With many input dimensions it is common to give each dimension its own length-scale. Fitting them by marginal likelihood then reveals which inputs matter: an irrelevant input gets a very long length-scale, so the function ignores it (this is called **automatic relevance determination**).

## Cost and approximations

All the formulas need $$K_y^{-1}$$, in practice a Cholesky factorization $$K_y = L L^\top$$. Its cost is $$O(n^3)$$ time and $$O(n^2)$$ memory. After it, the posterior mean at a new point costs $$O(n)$$ (a dot product with $$\alpha$$) and the variance $$O(n^2)$$ (a triangular solve). At $$n = 10{,}000$$ the matrix takes 800 MB in double precision and the factorization about $$3 \times 10^{11}$$ operations: seconds on a modern machine. At $$n = 100{,}000$$ the matrix alone takes 80 GB. Doubling the data multiplies the training time by 8.

So exact GPs suit problems with up to roughly $$10^4$$ points, and larger datasets need approximations.

- **Inducing points** summarize the data through $$m \ll n$$ pseudo-inputs, reducing the cost to $$O(n m^2)$$; the variational version (Titsias, 2009; Hensman et al., 2013) can be trained with mini-batches.
- **Random features** replace the kernel by an explicit map into $$D$$ random features (Rahimi and Recht, 2007), turning the GP into Bayesian linear regression with cost $$O(n D^2)$$.
- **Iterative solvers** (conjugate gradients) need only matrix-vector products with $$K$$, which run well on GPUs; GPyTorch is built on this.

Dimension is the other limit. An RBF kernel on raw high-dimensional inputs (pixels, words) measures similarity badly, and GPs work best on low-dimensional, smooth problems: a handful to a few dozen inputs. On high-dimensional data, a GP can be put on top of features learned by a neural network.

## Where Gaussian processes are used

**Bayesian optimization.** Suppose each evaluation of a function is expensive: training a network with a given learning rate and weight decay and measuring validation accuracy, running a simulation, synthesizing a material. Bayesian optimization fits a GP to the evaluations so far and picks the next point to evaluate with an **acquisition function** that trades off a high predicted value against high uncertainty. Two common choices, for maximization with best value so far $$g^+$$:

$$
\text{UCB}(x) = \mu(x) + \kappa\, \sigma(x), \qquad \text{EI}(x) = (\mu(x) - g^+)\, \Phi(z) + \sigma(x)\, \phi(z), \quad z = \frac{\mu(x) - g^+}{\sigma(x)} ,
$$

where $$\Phi$$ and $$\phi$$ are the standard normal CDF and density.

- **UCB** (upper confidence bound) scores a point by an optimistic guess: its mean plus $$\kappa$$ standard deviations. Suppose the best accuracy so far is 0.90 and $$\kappa = 2$$. Setting A has mean 0.91 and standard deviation 0.01, so it scores 0.93. Setting B has mean 0.88 and standard deviation 0.04, so it scores 0.96. UCB tries B, although its mean is lower, because B could turn out much better.
- **EI** (expected improvement) is exactly the expected amount by which a new evaluation would beat $$g^+$$ under the GP's predictive distribution. It gives 0.011 for A and 0.008 for B, so here it prefers A.

With both, a point is attractive if its mean is high (exploitation) or its uncertainty is large (exploration). Then evaluate, add the point, refit and repeat.

Snoek, Larochelle and Adams (2012) needed far fewer trials than a grid search for two models, and beat a human expert on a convolutional network (15% against 18% test error on CIFAR-10); see [[Hyperparameter Tuning]] for when it pays off over simpler random search (expensive trials, a small search space).

**Uncertainty that knows where the data are.** A GP's variance is large far from the training data, exactly where a point-estimate model would extrapolate with unearned confidence. When the kernel and noise model are reasonable, its intervals are well calibrated ([[Calibration and Uncertainty]]); the noise $$\sigma_n^2$$ captures irreducible (aleatoric) noise and the posterior variance of $$f$$ captures what more data would remove (epistemic). [[Active Learning]] uses the latter directly: label next where the variance is largest. In geostatistics the same model, under the name **kriging**, has long been used to interpolate measurements between sampling sites, and GPs are common surrogates for slow physical simulations.

**A link to neural networks.** Neal (1996) showed that a network with one hidden layer and random weights, with the right scaling of the weights, converges to a GP as the hidden layer becomes infinitely wide (by the central limit theorem). The same holds for deep networks, and it is a starting point for the theory of very wide [[Neural Networks]].

## Common pitfalls

- **Scale the data.** The prior mean is 0 and a single length-scale covers all input dimensions, so centre and standardize the targets and put the inputs on comparable scales (or use one length-scale per dimension).
- **Extrapolation reverts to the mean.** With an RBF kernel, predictions far from the data go back to the prior mean, as in Figure 1c beyond $$x = 2$$. The widening band is the honest part; the reverting mean is not a forecast. Trends need a kernel that encodes them (a linear or periodic component).
- **Ill-conditioned matrices.** Nearby inputs make $$K$$ nearly singular; add jitter to the diagonal and use Cholesky solves, never an explicit inverse.
- **Too few points for the hyperparameters.** With a handful of points the marginal likelihood can be flat or have several maxima. Restart the optimizer, check the fitted values for sense, and put priors on them if needed.
- **Non-Gaussian targets.** For classification the likelihood is not Gaussian and the posterior has no closed form; GP classifiers use approximations (Laplace, expectation propagation, variational inference).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">With an RBF kernel of length-scale $$\ell = 2$$, what is the correlation between $$f(0)$$ and $$f(2)$$, and between $$f(0)$$ and $$f(6)$$?</summary>

The correlation is $$\exp(-d^2 / (2\ell^2))$$. For $$d = 2 = \ell$$ it is $$e^{-1/2} \approx 0.61$$; for $$d = 6 = 3\ell$$ it is $$e^{-4.5} \approx 0.011$$. Values one length-scale apart move together; three length-scales apart they are nearly independent.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The posterior variance $$K_{**} - K_*^\top K^{-1} K_*$$ does not contain $$\mathbf{y}$$. What does that mean, and why is it useful in active learning?</summary>

The uncertainty depends only on where the training inputs are, not on the values observed there. So you can compute how much a planned measurement at $$x$$ would reduce the variance everywhere before making it, and choose the most informative point. (The hyperparameters, fitted from $$\mathbf{y}$$, do bring the targets in indirectly.)

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Redo the one-point example $$(0, 1)$$, noise-free, with $$\sigma_f = 2$$ instead of 1. What happens to the mean and the variance at $$x_* = 1$$?</summary>

Now $$K = 4$$ and $$k(0, 1) = 4 e^{-1/2} = 2.43$$. The mean is $$2.43 / 4 = 0.607$$, unchanged, because $$\sigma_f^2$$ cancels in $$K_*^\top K^{-1} \mathbf{y}$$. The variance is $$4 - 2.43^2/4 = 4(1 - e^{-1}) = 2.53$$, four times larger. In the noise-free case $$\sigma_f$$ only scales the uncertainty; with noise, the ratio $$\sigma_f^2 / \sigma_n^2$$ also changes the mean.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A very short length-scale can pass through every training point. Why doesn't maximizing the marginal likelihood always choose it?</summary>

Because of the $$-\tfrac12 \log \det K_y$$ term. A very flexible prior spreads its probability over a huge number of possible datasets, so the density it assigns to the observed one is low, even though it can fit it. The marginal likelihood prefers the simplest model that still explains the data (Figure 2c: ℓ = 0.3 scores −9.7, ℓ = 0.88 scores −5.9).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Exact GP training on 5,000 points takes 10 seconds. Roughly how long for 20,000 points, and how much more memory?</summary>

The Cholesky factorization is $$O(n^3)$$, so four times the data costs $$4^3 = 64$$ times longer, about 11 minutes. The $$n \times n$$ matrix needs $$4^2 = 16$$ times the memory (from 200 MB to 3.2 GB in double precision).

</details>

## Learn more

- Rasmussen and Williams, [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/) (MIT Press, 2006, free online): chapter 2 for regression, chapter 4 for kernels, chapter 5 for the marginal likelihood.
- Görtler, Kehlbeck and Deussen, [A Visual Exploration of Gaussian Processes](https://distill.pub/2019/visual-exploration-gaussian-processes/) (Distill, 2019): interactive figures of priors, conditioning and kernels.
- Snoek, Larochelle and Adams, [Practical Bayesian Optimization of Machine Learning Algorithms](https://arxiv.org/abs/1206.2944) (NeurIPS 2012): GP-based tuning of neural-network hyperparameters with expected improvement.
- scikit-learn, [Gaussian Processes](https://scikit-learn.org/stable/modules/gaussian_process.html): `GaussianProcessRegressor`, the kernels and marginal-likelihood fitting, with examples.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** Gaussian-process regression with an RBF kernel, computed exactly.

(a) Five draws from the prior (ℓ = 1, σ\_f = 1); the grey band is the prior mean ± 2 standard deviations.

(b) The posterior after the two noise-free points of the worked example above: the mean (blue) interpolates the data, the ± 2 sd band (light blue) is zero at the data and returns to the prior's width away from them, and the orange bar marks the prediction at x = 1 computed by hand. Grey: three draws from the posterior, each passing through both points.

(c) Twelve noisy observations of f(x) = sin x + 0.4 sin 2.5x (dashed; noise sd 0.15), with ℓ, σ\_f and σ\_n fitted by maximizing the marginal likelihood. The band is narrow among the data and wide beyond x = 2, where the mean falls back to 0 and misses the true curve, but says so.

</div>
