---
title: Gaussian Processes
updated: 2027-01-02
order: 7
tags: [supervised, regression, bayesian]
aliases: [GP, Gaussian Process, Gaussian Process Regression, Kriging]
---

> **Why it matters.** Most models give one answer. A Gaussian process considers all the functions that fit the data, and how plausible each one is. So every prediction comes with an error bar, and the bar is wider where there are no data nearby. The model is described by a **kernel**, a function that says how similar two inputs are, and it can already be useful with a few dozen data points. That makes it a standard choice when each data point is expensive, for example when one point means training a neural network once to test one setting (Bayesian optimization, below).

**Builds on:** [[Gaussian Distribution]] · [[Bayes' Theorem]] · [[Linear Regression]] · [[Support Vector Machines]] · [[Matrices]]<br>**Leads to:** [[Hyperparameter Tuning]] · [[Calibration and Uncertainty]] · [[Active Learning]]
{: .nb-path}

## A distribution over functions

We want to predict a number $$y$$ from an input $$x$$, and we assume that some unknown function $$f$$ connects them. [[Linear Regression]] decides on the form of the function first, $$f(x) = w^\top x$$, and then estimates the weights $$w$$. A Bayesian would start with a **prior** for $$w$$: a probability distribution that says which weights are plausible before seeing data. Each $$w$$ gives one line, so this is also a distribution over lines. A Gaussian process leaves out the weights. It states directly which functions are plausible, and they need not be lines.

But a function has a value at infinitely many inputs. How can we give probabilities to all of that? By describing the values at only a few inputs at a time.

Start with two inputs, $$x = 0$$ and $$x = 1$$. Before seeing data we do not know $$f(0)$$ or $$f(1)$$, so we treat them as two random numbers. As a starting belief we choose mean 0 and variance 1 for each. If we believe the function is smooth, the two numbers should be similar. We express this by a positive covariance; let us choose 0.6. Together the two numbers then follow a two-variable Gaussian. If we now learn that $$f(0)$$ is high, we expect $$f(1)$$ to be high too, though less so: for $$f(0) = 2$$ the expected value of $$f(1)$$ is $$0.6 \times 2 = 1.2$$.

A Gaussian process does this for any number of inputs. Formally, a **Gaussian process** (GP) is a collection of random variables $$f(x)$$, one for every input $$x$$, such that the values at any finite set of inputs together follow a multivariate Gaussian (they are **jointly Gaussian**). Its mean is a vector $$\mathbf{m}$$ and its covariance a matrix $$K$$:

$$
\big(f(x_1), \dots, f(x_n)\big) \sim \mathcal{N}(\mathbf{m}, K), \qquad m_i = m(x_i), \qquad K_{ij} = k(x_i, x_j) .
$$

For the two inputs above, $$\mathbf{m} = (0, 0)$$, and $$K$$ has 1 on the diagonal and 0.6 in the other two entries. We write $$f \sim \mathcal{GP}(m, k)$$. Two functions define it:

- The **mean function** $$m(x)$$ is the expected value at $$x$$ before seeing data. It is usually 0 everywhere. To make this reasonable, subtract the average of the targets $$y$$ from all of them first (**centring**).
- The **covariance function** or **kernel** $$k(x, x')$$ is the covariance between $$f(x)$$ and $$f(x')$$. In the example above, $$k(0, 1) = 0.6$$.

So we never have to handle the whole function. We work only with its values at the inputs we care about, the ones in our data and the ones where we want a prediction. These are finitely many numbers, and every computation below is a computation with an ordinary multivariate Gaussian ([[Gaussian Distribution#The multivariate Gaussian|multivariate Gaussian]]).

## Kernels as similarity

The kernel says how much the value of $$f$$ at one input tells you about its value at another. If nearby inputs have strongly correlated outputs, a large jump between them is very unlikely, and the function is smooth. The most common choice is the **RBF** kernel (radial basis function, also called squared exponential), whose value depends only on the distance between the two inputs:

$$
k(x, x') = \sigma_f^2 \exp\!\Big(-\frac{\lVert x - x' \rVert^2}{2 \ell^2}\Big) .
$$

It has two **hyperparameters**, numbers that we must choose or fit before making predictions.

- The **length-scale** $$\ell$$ sets how far apart two inputs must be before their outputs become nearly unrelated. Divide the kernel by $$\sigma_f^2$$ to get the correlation. At distance $$\ell$$ the exponent is $$-\ell^2/(2\ell^2) = -1/2$$, so the correlation is $$e^{-1/2} = 0.61$$. At distance $$2\ell$$ it is $$e^{-2} = 0.14$$, and at $$3\ell$$ it is $$e^{-4.5} = 0.011$$. With a small $$\ell$$ the function can go up and down within a short distance; with a large $$\ell$$ it changes slowly.
- The **signal variance** $$\sigma_f^2 = k(x, x)$$ is the variance of $$f(x)$$ at any single input. It sets how far the function moves away from its mean. A Gaussian value lies within 2 standard deviations of its mean about 95% of the time, so most values lie between $$-2\sigma_f$$ and $$2\sigma_f$$ when the mean is 0.

This is the same Gaussian kernel that [[Support Vector Machines]] use, where $$1/(2\ell^2)$$ was called $$\gamma$$. The same rule also decides which functions are valid kernels. The matrix $$K$$ made from any set of inputs must be symmetric and positive semidefinite. Otherwise it could not be a covariance matrix, because some weighted sum of the values would have a negative variance.

Other kernels express other beliefs about the function. Kernels of the Matérn family give rougher functions, and a periodic kernel gives functions that repeat. The linear kernel $$k(x, x') = x^\top x'$$ gives straight lines; with it, GP regression is the same as Bayesian linear regression. The sum or product of two kernels is again a kernel, so beliefs can be combined: an RBF kernel plus a periodic one describes "a smooth trend plus a yearly cycle".

## The prior over functions

The GP before any data is called the **prior**. To see which functions it considers plausible, draw some at random from it. A computer can easily draw independent Gaussian numbers, but the values of a smooth function must be correlated. So we draw independent numbers and mix them.

Take the two inputs 0 and 1 again, now with the RBF kernel, $$\ell = 1$$ and $$\sigma_f = 1$$. The covariance is $$k(0, 1) = e^{-1/2} = 0.607$$. Draw two independent numbers $$z_1, z_2 \sim \mathcal{N}(0, 1)$$ and set

$$
f(0) = z_1, \qquad f(1) = 0.607\, z_1 + 0.795\, z_2 .
$$

The two values share $$z_1$$, and this gives them the covariance $$1 \times 0.607$$ that we want. The number 0.795 is chosen so that the second value also has variance 1: $$0.607^2 + 0.795^2 = 1$$.

For a whole curve, do the same on a grid of many inputs close together:

1. Choose grid points $$x_1, \dots, x_q$$ and build the $$q \times q$$ matrix $$K$$ of kernel values between them.
2. Find the mixing weights. They are the rows of a matrix $$L$$ with $$K = L L^\top$$ that has only zeros above the diagonal. A standard algorithm, the **Cholesky decomposition**, computes it. For the two inputs above the rows are $$(1, 0)$$ and $$(0.607, 0.795)$$. In practice, first add a tiny number such as $$10^{-8}$$ to the diagonal of $$K$$ (called **jitter**). Without it, rounding errors can make the algorithm fail when grid points are very close together.
3. Draw $$q$$ independent numbers $$z \sim \mathcal{N}(0, I)$$ and set $$f = L z$$. The covariance of $$f$$ is then $$L L^\top = K$$.

Joined up, the $$q$$ values look like a curve. Figure 1a shows five such draws with $$\ell = 1$$ and $$\sigma_f = 1$$. They are smooth, and most of their values lie between −2 and 2, as expected for a standard deviation of 1.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-processes-prior-posterior.png" alt="Three panels with x from −5 to 5. a: five smooth random curves, mostly inside a grey band from −2 to 2. b: two black data points at (0, 1) and (2, −1); a blue mean curve passes through both and returns to zero far away; a light-blue band pinches to zero width at the data and widens to ±2 far from them; an orange error bar at x = 1 spans about −1.19 to 1.19 around 0; three grey sample curves all pass through the two points. c: twelve noisy black points between x = −4.5 and 2, a dashed true curve and a blue mean curve that follows it closely where there are data; beyond x = 2 the mean drifts back to zero and the band widens, while the dashed curve dips to about −1.4." loading="lazy">
<figcaption>Figure 1. Gaussian-process regression, before and after seeing data. (a) Five functions drawn from the prior; the grey band covers ± 2 standard deviations. (b) After two exact observations: every curve passes through both points. The blue line is the mean, and the light blue band, again ± 2 standard deviations, has zero width at the data and widens away from them. The orange bar is the prediction at x = 1 worked out below. (c) Twelve noisy observations of the dashed curve: the band is narrow among the data and wide beyond x = 2, where the model guesses wrong but says it is unsure. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: seeded simulation. Figure drawn for this notebook.</span></figcaption>
</figure>

## The posterior after seeing data

The distribution over functions after taking the data into account is called the **posterior**. Of all the functions in the prior, it keeps those that agree with the data.

**One observation first.** Suppose we measure the function at one input, $$y_1 = f(x_1)$$, without any measurement error (**noise**). We want to predict $$f$$ at a new input, the **test input** $$x_*$$. The values $$f(x_1)$$ and $$f(x_*)$$ are jointly Gaussian. For two such variables with mean 0, [[Gaussian Distribution]] gives the mean and variance of one when the other is known:

$$
\mu(x_*) = \frac{k(x_1, x_*)}{k(x_1, x_1)}\, y_1, \qquad \sigma^2(x_*) = k(x_*, x_*) - \frac{k(x_1, x_*)^2}{k(x_1, x_1)} .
$$

The prediction is the observed value multiplied by a factor that is larger when the two inputs are more similar. The variance starts at the prior variance, and something is subtracted, because the observation has told us something. Take inputs at distance $$\ell$$ with $$\sigma_f = 1$$. Then $$k(x_1, x_1) = k(x_*, x_*) = 1$$ and $$k(x_1, x_*) = 0.607$$. If we measure $$y_1 = 1$$, the prediction is 0.607, and the variance falls from 1 to $$1 - 0.607^2 = 0.632$$. If $$x_*$$ is far from $$x_1$$, the covariance is almost 0. The prediction is then almost 0 with variance almost 1, the same as the prior.

**Many observations.** The general case is the same calculation with matrices. We observe the function at $$n$$ training inputs $$X = (x_1, \dots, x_n)$$, still without noise, $$y_i = f(x_i)$$. We want its values $$\mathbf{f}_*$$ at several test inputs $$X_*$$. Three tables of kernel values are needed: $$K$$ between all pairs of training inputs, $$K_*$$ between training inputs (rows) and test inputs (columns), and $$K_{**}$$ between all pairs of test inputs. By the definition of a GP, all these function values are jointly Gaussian:

$$
\begin{pmatrix} \mathbf{y} \\ \mathbf{f}_* \end{pmatrix} \sim \mathcal{N}\!\left( \mathbf{0},\ \begin{pmatrix} K & K_* \\ K_*^\top & K_{**} \end{pmatrix} \right), \qquad K = k(X, X),\quad K_* = k(X, X_*),\quad K_{**} = k(X_*, X_*) .
$$

When some values of a joint Gaussian are known, the remaining ones are still Gaussian. Their mean and covariance are the matrix version of the two formulas above, with $$K^{-1}$$ in the place of the division by $$k(x_1, x_1)$$:

$$
\mathbf{f}_* \mid \mathbf{y} \sim \mathcal{N}(\boldsymbol\mu_*, \Sigma_*), \qquad \boldsymbol\mu_* = K_*^\top K^{-1} \mathbf{y}, \qquad \Sigma_* = K_{**} - K_*^\top K^{-1} K_* .
$$

This is [[Bayes' Theorem]] applied to functions: the prior, combined with the probability of the data (the **likelihood**), gives the posterior. With most models this step needs approximations. Here everything is Gaussian, so the two formulas give the exact answer.

**The mean** is the prediction. At a single test input $$x_*$$ it can be written in two ways:

- $$\mu(x_*) = \sum_i w_i(x_*)\, y_i$$ with weights $$w(x_*) = K^{-1} k(X, x_*)$$. This is a weighted sum of the training targets. [[k-Nearest Neighbors|k-nearest neighbours]] also averages training targets. Here the weights come from the kernel, and the factor $$K^{-1}$$ makes sure that two training points close together, which say nearly the same thing, are not counted twice in full.
- $$\mu(x_*) = \sum_i \alpha_i\, k(x_i, x_*)$$ with $$\alpha = K^{-1} \mathbf{y}$$. As a function of $$x_*$$, each $$k(x_i, x_*)$$ is a bump that is highest at the training point $$x_i$$ and falls to 0 away from it. The mean is a sum of such bumps with heights $$\alpha_i$$. A kernel SVM computes its score in the same form, but there only the support vectors contribute, and here every training point does.

**The covariance** is the prior covariance minus what we learned from the data. Its diagonal holds the variances of the predictions. The targets $$\mathbf{y}$$ do not appear in it: how uncertain the model is depends only on where the training inputs are. Near a training point the variance is small. Far from all of them $$K_*$$ is close to 0, so almost nothing is subtracted, and the variance is again the prior's $$\sigma_f^2$$.

### One and two points by hand

Choose $$\ell = 1$$ and $$\sigma_f = 1$$, so $$k(x, x') = e^{-(x - x')^2/2}$$, and measurements without noise.

**One point.** At $$x_1 = 0$$ we measure $$y_1 = 1$$. Then $$K$$ is the single number $$k(0, 0) = 1$$. At $$x_* = 1$$, $$k(0, 1) = e^{-1/2} = 0.607$$, so

$$
\mu(1) = 0.607 \cdot 1 = 0.607, \qquad \sigma^2(1) = 1 - 0.607^2 = 0.632, \qquad \sigma(1) = 0.795 .
$$

At $$x_* = 3$$, $$k(0, 3) = e^{-4.5} = 0.011$$: the mean is 0.011 and the variance 0.9999. Three length-scales away, the data point says almost nothing, and the prediction is nearly that of the prior, mean 0 and variance 1.

**Two points.** We also measure $$y_2 = -1$$ at $$x_2 = 2$$. The covariance of the two measured values is $$k(0, 2) = e^{-2} = 0.135$$. First compute the heights $$\alpha$$ of the two bumps:

$$
K = \begin{pmatrix} 1 & 0.135 \\ 0.135 & 1 \end{pmatrix}, \qquad \alpha = K^{-1} \mathbf{y} = \frac{1}{1 - 0.135} \begin{pmatrix} 1 \\ -1 \end{pmatrix} = \begin{pmatrix} 1.157 \\ -1.157 \end{pmatrix}
$$

To check this, multiply back: $$K (1, -1)^\top = (0.865, -0.865)^\top$$, and $$0.865 \cdot 1.157 = 1$$, so $$K \alpha = \mathbf{y}$$. Now predict at $$x_* = 1$$, halfway between the two points. Its distance to each is 1, so its kernel values with the two training points are $$k_* = (0.607, 0.607)$$. For the variance we need $$K^{-1} k_*$$. Both entries of $$k_*$$ are equal, and $$K$$ multiplies such a vector by $$1 + 0.135$$, so $$K^{-1}$$ divides it by the same number:

$$
\mu(1) = 0.607 \cdot 1.157 - 0.607 \cdot 1.157 = 0, \qquad \sigma^2(1) = 1 - k_*^\top K^{-1} k_* = 1 - \frac{2 \cdot 0.607^2}{1 + 0.135} = 1 - 0.648 = 0.352 .
$$

The mean is 0 because the point lies exactly between a measurement of 1 and one of −1, and both pull equally. The standard deviation is $$\sqrt{0.352} = 0.593$$. With only the first point it was 0.795; now there is a measurement on each side. This is the orange bar in Figure 1b, which reaches 2 standard deviations up and down, from −1.19 to 1.19.

At $$x_* = 0.5$$ the distances are 0.5 and 1.5, so $$k_* = (e^{-0.125}, e^{-1.125}) = (0.882, 0.325)$$. The mean is $$\mu(0.5) = 1.157\,(0.882 - 0.325) = 0.645$$, and the variance, from the same formula, is only 0.178. The model is more certain here because the point at 0 is close.

## Noisy observations

Real measurements contain errors. We model this as $$y_i = f(x_i) + \varepsilon_i$$, where the errors $$\varepsilon_i \sim \mathcal{N}(0, \sigma_n^2)$$ are independent of each other and of $$f$$. What changes in the formulas? Each observation gets more variance: $$\sigma_n^2$$ is added to every diagonal entry of $$K$$. The covariances between two different observations stay the same, because their errors are independent, and so do the covariances with $$f_*$$. So we only replace $$K$$ by $$K + \sigma_n^2 I$$, where $$I$$ is the identity matrix:

$$
\boldsymbol\mu_* = K_*^\top (K + \sigma_n^2 I)^{-1} \mathbf{y}, \qquad \Sigma_* = K_{**} - K_*^\top (K + \sigma_n^2 I)^{-1} K_* .
$$

Take the single measurement $$y_1 = 1$$ at $$x_1 = 0$$ again, now with $$\sigma_n^2 = 0.1$$. The number to divide by is $$1 + 0.1 = 1.1$$. At $$x = 0$$ itself the mean is $$1/1.1 = 0.909$$, not 1, because part of the measured value may be error. The variance of $$f(0)$$ is $$1 - 1/1.1 = 0.091$$, small but not zero. This is the uncertainty about the function $$f(x_*)$$. A new *measurement* $$y_*$$ there would have its own error too, so to predict it, add $$\sigma_n^2$$ to the variance: $$0.091 + 0.1 = 0.191$$.

The noise has the same effect as [[Regularization]]. Ridge regression adds $$\lambda$$ to the diagonal of a matrix to keep the solution from following the data too closely. Its version with kernels, **kernel ridge regression**, gives exactly the mean above, with $$\lambda = \sigma_n^2$$. But it gives only this one prediction. The GP adds the variance, and a way to choose $$\sigma_n$$ and the kernel's hyperparameters from the data, which comes next.

## Hyperparameters from the marginal likelihood

Figure 2a and b show the same data fitted with a short and a long length-scale, and the two predictions are very different. How should we choose it? Cross-validation works: hold out some of the data, predict them, and compare. But a GP can use all the data at once. For each choice of hyperparameters it gives the probability (more exactly, the density) of the targets that we observed. We choose the hyperparameters that make it highest. This quantity is called the **marginal likelihood**, because it averages over all the functions in the prior instead of using one fitted function. It is easy to compute: under the model, the targets are jointly Gaussian with mean 0 and covariance $$K_y = K + \sigma_n^2 I$$. The logarithm of this Gaussian density, the **log marginal likelihood**, is

$$
\log p(\mathbf{y} \mid X, \theta) = -\tfrac12\, \mathbf{y}^\top K_y^{-1} \mathbf{y} \;-\; \tfrac12 \log \det K_y \;-\; \tfrac{n}{2} \log 2\pi .
$$

Here $$\theta = (\ell, \sigma_f, \sigma_n)$$ stands for the hyperparameters, and $$\det$$ is the determinant. The first term is close to 0 when the data look typical for the model, and very negative when they do not. The second term lowers the score of a model that considers very many different datasets possible. The third is the same for every choice.

To see the two terms compete, take a single observation $$y = 1$$. Then $$K_y$$ is one number, the variance $$v$$ that the model gives to $$y$$, and the three columns can be computed by hand. For $$v = 0.1$$ the first term is $$-\tfrac12 \times 1/0.1 = -5$$. The last column is the density of a Gaussian with mean 0 and variance $$v$$ at the value 1:

| Variance $$v$$ | First term, $$-\tfrac12 y^2 / v$$ | Second term, $$-\tfrac12 \log v$$ | Probability density of $$y = 1$$ |
| --- | --- | --- | --- |
| 0.1 | −5 | 1.15 | 0.009 |
| 1 | −0.5 | 0 | 0.242 |
| 100 | −0.005 | −2.30 | 0.040 |

With $$v = 0.1$$ the standard deviation is 0.32, so the model expects values near 0, and the value 1 is more than 3 standard deviations away. With $$v = 100$$ the standard deviation is 10. Values such as −8 or 12 are also expected, so only a little probability is left for each value, including 1. Of the three, the middle model gives the observed value the highest density.

With many observations, the determinant of $$K_y$$ plays the role of $$v$$. It measures how widely the model spreads its probability over possible datasets. Take two observations without noise at distance 1, with $$\sigma_f = 1$$. The determinant is $$1 - k^2$$, where $$k$$ is their covariance. For $$\ell = 1$$ it is $$1 - 0.607^2 = 0.632$$. For $$\ell = 10$$ it is only 0.010, because the two values must be nearly equal, and few datasets satisfy that. So a more flexible model (shorter $$\ell$$, larger $$\sigma_f$$) has a larger determinant and pays for it in the second term. The highest sum goes to a model that is flexible enough to explain the data, but not more flexible than needed. Preferring the simplest sufficient explanation is known as Occam's razor.

This is maximum likelihood ([[Maximum Likelihood and MAP Estimation]]) applied to the hyperparameters, and it is called **type-II maximum likelihood** or empirical Bayes. In practice an optimizer climbs along the gradient of the log marginal likelihood. There can be several peaks, so it is started from several different points, and the best result is kept.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-processes-length-scale.png" alt="Three panels. a: the twelve noisy points with ℓ = 0.3; the orange mean curve passes near every point but sags back to zero between them, with a band that balloons in every gap; log ML = −9.7. b: the same points with ℓ = 3; the green mean is a slow wave that misses the bumps, with a fitted noise sd of 0.40 and log ML = −13.7. c: log marginal likelihood against ℓ on a log axis from 0.1 to 5, a single peak at ℓ = 0.88 (blue dot, about −5.9), with the orange dot at ℓ = 0.3 (−9.7) and the green dot at ℓ = 3 (−13.7)." loading="lazy">
<figcaption>Figure 2. The length-scale on the data of Figure 1c. For each ℓ, the best σ_f and σ_n are found by trying a grid of values and keeping the pair with the highest marginal likelihood. (a) ℓ = 0.3: the mean follows single points and goes back toward 0 in the gaps between them, where the band becomes wide. (b) ℓ = 3: the model can only draw slow waves, so it treats the bumps as noise and fits σ_n = 0.40, while the data were made with 0.15. (c) The log marginal likelihood is highest at ℓ = 0.88, about −5.9, where the fitted noise is σ_n = 0.14; that is the fit shown in Figure 1c. At ℓ = 0.3 it is −9.7 and at ℓ = 3 it is −13.7. Without the logarithm, the data are about 40 times more probable at the peak than at ℓ = 0.3 and over 2,000 times more probable than at ℓ = 3.
<span class="nb-credit">Data: seeded simulation (computed). Figure drawn for this notebook.</span></figcaption>
</figure>

With several input features it is common to give each feature its own length-scale. Fitting them by marginal likelihood then shows which features matter. A feature with no effect on the target gets a very long length-scale, so the function hardly changes along it. This is called **automatic relevance determination**.

## Cost and approximations

All the formulas contain $$K_y^{-1}$$. In practice the inverse is not computed. Programs use the Cholesky decomposition $$K_y = L L^\top$$ from above, which does the same work with smaller rounding errors. For $$n$$ training points it takes about $$n^3/3$$ operations, so twice as many points take 8 times as long. The matrix has $$n^2$$ entries to store. Once this is done, each prediction is cheaper: the mean needs about $$n$$ multiplications (a dot product with $$\alpha$$), and the variance about $$n^2$$.

With $$n = 10{,}000$$ points and 8 bytes per number, the matrix takes 800 MB, and the decomposition about $$3 \times 10^{11}$$ operations, which takes seconds on a modern machine. With $$n = 100{,}000$$ the matrix alone takes 80 GB, more than the memory of most computers. So the exact method suits problems with up to roughly $$10^4$$ points. For larger datasets there are approximations:

- **Inducing points**: summarize the data by a smaller number $$m$$ of artificial points, say 500, placed where they represent the data best. The cost falls from order $$n^3$$ to order $$n m^2$$. A later version can also be trained on small random parts of the data at a time (Titsias, 2009; Hensman et al., 2013).
- **Random features**: compute $$D$$ random functions of the input, chosen so that the dot product of two feature vectors is close to the kernel value (Rahimi and Recht, 2007). The GP then becomes Bayesian linear regression on these $$D$$ features, with a cost of order $$n D^2$$.
- **Iterative solvers**: find $$K_y^{-1}\mathbf{y}$$ by improving a guess step by step (the conjugate gradient method). Each step only multiplies the matrix by a vector, which graphics processors (GPUs) do fast. The library GPyTorch is built on this.

The number of input features is the other limit. An RBF kernel uses only the distance between two inputs, and with many features, such as the pixels of an image, distances say little about which inputs are really similar ([[k-Nearest Neighbors]] has the same problem). GPs work best for smooth functions of a few inputs, up to a few dozen. For images or text, one can first let a neural network turn the input into a short list of useful features and put a GP on top.

## Where Gaussian processes are used

**Bayesian optimization.** Suppose we look for the input with the highest output, and every trial is expensive. One trial may mean training a network with one learning rate and measuring its accuracy, running a long simulation, or baking one cake recipe and having it rated. Bayesian optimization fits a GP to the trials made so far: the input is the setting, the output is the result. Then it chooses the next setting to try with an **acquisition function**. This is a score that is high where the GP predicts a good result and also where the GP is uncertain. Two common choices, with $$\mu(x)$$ and $$\sigma(x)$$ the GP's mean and standard deviation at $$x$$ and $$g^+$$ the best result so far, are

$$
\text{UCB}(x) = \mu(x) + \kappa\, \sigma(x), \qquad \text{EI}(x) = (\mu(x) - g^+)\, \Phi(z) + \sigma(x)\, \phi(z), \quad z = \frac{\mu(x) - g^+}{\sigma(x)} ,
$$

where $$\phi$$ is the density of the standard normal distribution and $$\Phi(z)$$ the probability that a standard normal variable is at most $$z$$.

- **UCB** (upper confidence bound) scores a setting by an optimistic guess: its mean plus $$\kappa$$ (kappa) standard deviations, where we choose $$\kappa$$. Suppose the best accuracy so far is 0.90 and $$\kappa = 2$$. For setting A the GP predicts 0.91 with standard deviation 0.01, so A scores $$0.91 + 2 \times 0.01 = 0.93$$. For setting B it predicts 0.88 with standard deviation 0.04, so B scores $$0.88 + 2 \times 0.04 = 0.96$$. UCB tries B, although its mean is lower, because B could turn out much better.
- **EI** (expected improvement) is the average amount by which the new result would beat $$g^+$$, where a result below $$g^+$$ counts as 0. For A, $$z = (0.91 - 0.90)/0.01 = 1$$, and the formula gives 0.011. For B, $$z = (0.88 - 0.90)/0.04 = -0.5$$, and it gives 0.008. So here EI prefers A.

Trying a setting because its predicted result is good is called exploitation, and trying one because little is known about it is called exploration. Both scores combine the two. After the trial, add the result to the data, fit the GP again, and repeat.

Snoek, Larochelle and Adams (2012) used this to choose the settings of machine-learning models. For two models it needed far fewer trials than a grid search, which tries every combination of a list of values. On CIFAR-10, a set of small photos in 10 classes, a neural network tuned this way made 15% errors on the test set, against 18% with the settings chosen by a human expert. [[Hyperparameter Tuning]] discusses when the method is worth the effort compared with trying random settings: when trials are expensive and there are few settings to tune.

**Predictions with an honest uncertainty.** Far from the training data, a GP's variance is large. A model that gives only one number gives the same kind of answer there as anywhere else, with no warning. If the kernel and the noise describe the data reasonably well, the GP's intervals are also **calibrated**: an interval meant to contain 95% of the results does contain about 95% ([[Calibration and Uncertainty]]). The uncertainty has two parts. The noise $$\sigma_n^2$$ is measurement error, which remains however many points we collect (**aleatoric** uncertainty). The posterior variance of $$f$$ comes from having too few data, and more data reduce it (**epistemic** uncertainty). [[Active Learning]] uses the second part: measure next where it is largest. Geologists have long used the same model under the name **kriging**, to estimate values such as the ore content between the places where samples were taken. Engineers use GPs as a fast replacement for a slow simulation.

**A link to neural networks.** Take a [[Neural Networks|neural network]] with one hidden layer and choose its weights at random, without training. Its output at each input is then a random number, a sum of one contribution per hidden unit. By the central limit theorem, a suitably scaled sum of many independent random numbers is close to Gaussian. Neal (1996) showed in this way that the random network becomes a GP as the number of hidden units goes to infinity. The same holds for networks with more layers, and it is a starting point for the theory of very wide networks.

## Common pitfalls

- **Scale the data.** The prior mean is 0, so subtract the mean of the targets, and divide them by their standard deviation. If one length-scale is used for all input features, a feature measured in thousands dominates the distance over one measured in units. So bring the features to comparable ranges, or give each its own length-scale.
- **Far from the data, the mean goes back to 0.** With an RBF kernel this happens even if the data show a clear trend, as in Figure 1c beyond $$x = 2$$. There the mean only says "no information", so look at the wide band and do not read the mean as a forecast. To continue a trend or a cycle, add a linear or a periodic kernel.
- **Nearly equal inputs.** Two inputs very close together give two nearly equal rows in $$K$$, and then $$K$$ can hardly be inverted without large rounding errors. Add jitter to the diagonal, and use the Cholesky decomposition instead of computing the inverse.
- **Too few points for the hyperparameters.** With only a handful of points, very different hyperparameters can explain the data almost equally well. Start the optimizer from several points and check that the fitted values make sense, for example that the length-scale is not far larger than the range of the data. If needed, add a prior that favours reasonable values.
- **Targets that are not numbers with Gaussian noise.** For yes/no labels the exact formulas no longer hold. GP classifiers replace the true posterior by a Gaussian close to it. Names you may meet are the Laplace approximation, expectation propagation and variational inference, three ways to find such a Gaussian.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">With an RBF kernel of length-scale $$\ell = 2$$, what is the correlation between $$f(0)$$ and $$f(2)$$, and between $$f(0)$$ and $$f(6)$$?</summary>

The correlation is $$\exp(-d^2 / (2\ell^2))$$. For $$d = 2 = \ell$$ it is $$e^{-1/2} \approx 0.61$$; for $$d = 6 = 3\ell$$ it is $$e^{-4.5} \approx 0.011$$. Here $$d$$ is the distance between the two inputs. Values one length-scale apart still move together to a good degree; three length-scales apart they are nearly independent.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The posterior variance $$K_{**} - K_*^\top K^{-1} K_*$$ does not contain $$\mathbf{y}$$. What does that mean, and why is it useful in active learning?</summary>

The uncertainty depends only on where the training inputs are, not on the values observed there. Active learning means choosing which measurement to make next. Before making a measurement at $$x$$, you can already compute how much it would reduce the variance everywhere, and then choose the point that reduces it most. (The hyperparameters, fitted from $$\mathbf{y}$$, do bring the targets in indirectly.)

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Redo the one-point example $$(0, 1)$$, noise-free, with $$\sigma_f = 2$$ instead of 1. What happens to the mean and the variance at $$x_* = 1$$?</summary>

The kernel is now multiplied by $$\sigma_f^2 = 4$$, so $$K = 4$$ and $$k(0, 1) = 4 e^{-1/2} = 2.43$$. The mean is $$2.43 / 4 = 0.607$$, unchanged, because $$\sigma_f^2$$ cancels in $$K_*^\top K^{-1} \mathbf{y}$$. The variance is $$4 - 2.43^2/4 = 4(1 - e^{-1}) = 2.53$$, four times the earlier $$0.632$$. In the noise-free case $$\sigma_f$$ only scales the uncertainty; with noise, the ratio $$\sigma_f^2 / \sigma_n^2$$ also changes the mean.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A very short length-scale can pass through every training point. Why doesn't maximizing the marginal likelihood always choose it?</summary>

Because of the $$-\tfrac12 \log \det K_y$$ term. With a very short length-scale the values at different inputs are almost independent, so nearly every dataset is possible under the prior. The probability is spread over all of them, and little is left for the one we observed, even though the model can fit it. A longer length-scale that still explains the data gives it a higher density. In Figure 2c the log marginal likelihood is −9.7 for ℓ = 0.3 and −5.9 for ℓ = 0.88.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Exact GP training on 5,000 points takes 10 seconds. Roughly how long for 20,000 points, and how much more memory?</summary>

The time grows with $$n^3$$, so four times the data take $$4^3 = 64$$ times as long: 640 seconds, about 11 minutes. The $$n \times n$$ matrix needs $$4^2 = 16$$ times the memory. With 8 bytes per number that is 3.2 GB instead of 200 MB.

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
