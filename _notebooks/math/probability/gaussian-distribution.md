---
title: Gaussian Distribution
updated: 2027-01-01
order: 4
tags: [probability]
aliases: [Gaussian, Normal Distribution]
---

> **Why it matters.** The bell curve is the default model of noise: measurement error, the spread of features, the initial weights of a network, the noise added in diffusion models. Assuming Gaussian noise is also what leads to the squared-error loss.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]]<br>**Leads to:** [[Maximum Likelihood and MAP Estimation]] · [[Linear Regression]] · [[Gaussian Mixture Models and EM]] · [[Diffusion Models]] · [[Gaussian Processes]]
{: .nb-path}

## A bell from many small effects

Add up many small, independent random effects and the total tends to look like a bell curve, whatever the individual effects look like (the **central limit theorem**). Heights, test scores and sensor noise are sums of many small causes, so they come out roughly Gaussian.

The bell is described by just two numbers: where its centre is (the mean $$\mu$$) and how wide it is (the standard deviation $$\sigma$$). Nearly all the mass sits within 3 standard deviations of the centre.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/gaussian-distribution.svg" alt="" width="120" height="84">
<div markdown="1">

**Ten dice in a cup.** One die is flat: every face is equally likely. Now add up the faces of several dice. How many dice does it take before the totals look like a bell?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="dice" data-config='{"n":1}'></div>
<figcaption>Press Play for one die, then choose 2, 4 and 10 dice. Finally switch on the bell curve: it has the same mean and the same spread as the dice.</figcaption>
</figure>

What to notice:

- **One die is flat, two make a triangle, four already look like a bell.**
- **With ten dice the bell curve fits almost perfectly.** Nobody put a bell in; it came out of the adding.
- **The middle wins because it can be reached in many ways.** An extreme total needs all dice to agree.

## The density and its two parameters

The density of $$X \sim \mathcal{N}(\mu, \sigma^2)$$ is

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left( -\frac{(x - \mu)^2}{2\sigma^2} \right).
$$

- $$\mathbb{E}[X] = \mu$$ and $$\operatorname{Var}(X) = \sigma^2$$.
- The exponent is a **squared distance** from the mean, measured in units of $$\sigma$$. Squaring makes the curve symmetric and smooth at the top, and the exponential makes it fall off very fast: at $$2\sigma$$ the density is $$e^{-2} \approx 0.14$$ of the peak, at $$3\sigma$$ only $$e^{-4.5} \approx 0.011$$.
- **Standardizing:** $$Z = (X - \mu)/\sigma$$ is standard normal $$\mathcal{N}(0, 1)$$. The **z-score** says "how many σ from the mean".
- **68–95–99.7 rule:** $$P(\lvert Z \rvert \le 1) \approx 68.3\%$$, $$P(\lvert Z \rvert \le 2) \approx 95.4\%$$, $$P(\lvert Z \rvert \le 3) \approx 99.7\%$$.
- **Closed under sums and scaling:** if $$X \sim \mathcal{N}(\mu_1, \sigma_1^2)$$ and $$Y \sim \mathcal{N}(\mu_2, \sigma_2^2)$$ are independent, then $$aX + bY \sim \mathcal{N}(a\mu_1 + b\mu_2,\ a^2\sigma_1^2 + b^2\sigma_2^2)$$. The mean and variance follow from the rules in [[Expectation and Variance]]; the special fact is that the result is again exactly Gaussian.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gaussian" data-config='{"mu":0,"sigma":1}'></div>
<figcaption>Try it: move μ and the whole bell slides without changing shape. Double σ and the curve gets twice as wide and half as tall (peak 1/(σ√2π)), because the area must stay 1; the ±1σ and ±2σ bands still hold about 68% and 95% of it (and ±3σ, off the shaded part, 99.7%).</figcaption>
</figure>

A notation trap: $$\mathcal{N}(0, 4)$$ usually means variance 4 ($$\sigma = 2$$), but `torch.normal(mean, std)` and `np.random.normal(loc, scale)` take the standard deviation.

### Heights by hand

Adult heights in some population: $$\mu = 170$$ cm, $$\sigma = 10$$ cm.

1. $$P(160 \le X \le 180)$$: that is $$\mu \pm 1\sigma$$, so about **68.3%**.
2. Someone 190 cm tall has z-score $$(190 - 170)/10 = 2$$. $$P(X > 190) = (1 - 0.954)/2 \approx$$ **2.3%** (exactly 2.28%).
3. Peak density: $$p(170) = 1/(10\sqrt{2\pi}) \approx 0.0399$$ per cm, so about 4% of people are within ±0.5 cm of 170.
4. The average height of 25 random people is $$\mathcal{N}(170, 10^2/25)$$, i.e. $$\sigma = 2$$ cm: a 25-person average is almost always (95%) between 166 and 174 cm.

## What the normalizing constant does

The shape is all in the exponential. The factor in front makes the total area exactly 1. The area under the basic bell happens to be $$\sqrt{2\pi}$$, so we divide by it.

<details class="nb-more" markdown="1">
<summary markdown="span">Where √(2π) comes from</summary>

Call the area under the basic bell $$I = \int_{-\infty}^{\infty} e^{-x^2/2}\, dx$$. There is no antiderivative in elementary functions, but there is a classic trick: square it and switch to polar coordinates ($$x^2 + y^2 = r^2$$, $$dx\,dy = r\,dr\,d\theta$$):

$$
I^2 = \int\!\!\int e^{-(x^2 + y^2)/2}\, dx\, dy = \int_0^{2\pi}\!\! \int_0^\infty e^{-r^2/2}\, r\, dr\, d\theta
$$

$$
= 2\pi \Big[ -e^{-r^2/2} \Big]_0^\infty = 2\pi \cdot 1 = 2\pi .
$$

So $$I = \sqrt{2\pi}$$. For a general bell, substitute $$z = (x - \mu)/\sigma$$, so $$dx = \sigma\, dz$$:

$$
\int e^{-(x - \mu)^2 / (2\sigma^2)}\, dx = \sigma \int e^{-z^2/2}\, dz = \sigma\sqrt{2\pi} .
$$

</details>

Stretching the curve sideways by $$\sigma$$ multiplies its area by $$\sigma$$, so the height must be divided by $$\sigma$$. That is why a wider Gaussian is lower (the widget above).

**Why the constant matters in ML.** Some models predict their own uncertainty: for each input they output a mean $$\mu$$ and also a $$\sigma$$. They are trained by minimizing the negative log-density of the true value, so a true value with a high density gives a small loss. ([[Maximum Likelihood and MAP Estimation]] explains this choice of loss.) For a Gaussian it is

$$
-\log p(x) = \frac{(x - \mu)^2}{2\sigma^2} + \log \sigma + \tfrac12 \log 2\pi .
$$

The term $$\log \sigma$$ comes from the normalizing constant. Here is what it does when the prediction is off by 2, so $$(x - \mu)^2 = 4$$ (the last term is always the same, so it is left out):

| $$\sigma$$ | First term alone | First term $$+ \log \sigma$$ |
|---|---|---|
| 1 | 2.00 | 2.00 |
| 2 | 0.50 | 1.19 |
| 10 | 0.02 | 2.32 |

With the first term alone, the model could make its loss vanish by claiming a huge $$\sigma$$ for every point. With $$\log \sigma$$, a large $$\sigma$$ costs something too, and the best value in the table is $$\sigma = 2$$, the size of the error.

This holds in general. Setting the derivative with respect to $$\sigma$$ to zero gives $$\sigma^2 = (x - \mu)^2$$ for one point, and the average squared error over many. The decoder of a VAE ([[Autoencoders and VAEs]]) relies on the same balance.

## The central limit theorem

There are two separate reasons the bell is everywhere. This section covers the first, which is about **sums**. The next section covers the second, which is about **assumptions**.

Roll 100 dice and add them up. Each die has mean 3.5 and variance 2.92, and both add up over independent dice ([[Expectation and Variance]]). So the total has mean 350, variance 292 and standard deviation $$\sqrt{292} \approx 17.1$$. These two numbers say where the totals are centred and how widely they spread, but not what shape their distribution has.

The **central limit theorem (CLT)** gives the shape: it is close to a Gaussian. So the 68–95–99.7 rule applies, and about 95% of the totals lie within $$2 \cdot 17.1$$ of 350, between about 316 and 384.

**The general statement.** Let $$X_1, \dots, X_n$$ be independent copies of any random variable with mean $$\mu$$ and finite variance $$\sigma^2$$, and let $$S_n = X_1 + \dots + X_n$$ be their sum. It has mean $$n\mu$$ and standard deviation $$\sigma\sqrt{n}$$. Subtract the mean and divide by the standard deviation, as for a z-score:

$$
Z_n = \frac{S_n - n\mu}{\sigma \sqrt{n}} .
$$

As $$n$$ grows, the distribution of $$Z_n$$ approaches $$\mathcal{N}(0, 1)$$, whatever the distribution of each $$X_i$$.

Why a bell? Each new term smooths the shape (the distribution of a sum is a blurred, convolved version of the old one). Everything that made the original distribution special beyond its mean and variance, such as lopsidedness, washes out: the skewness of the sum, for example, shrinks like $$1/\sqrt{n}$$. What is left is a shape determined by its mean and variance alone, and that shape is the Gaussian. Figure 1 shows it happening with dice.

<figure class="nb-fig">
<svg viewBox="0 0 600 220" width="600" role="img" aria-label="Sum of 1, 2 and 4 dice: the bar chart turns from flat into a bell matching the Gaussian curve">
<line class="ax" x1="20" y1="175" x2="190" y2="175"/>
<rect class="f1" x="20.8" y="89.3" width="26.7" height="85.7"/>
<rect class="f1" x="49.1" y="89.3" width="26.7" height="85.7"/>
<rect class="f1" x="77.5" y="89.3" width="26.7" height="85.7"/>
<rect class="f1" x="105.8" y="89.3" width="26.7" height="85.7"/>
<rect class="f1" x="134.1" y="89.3" width="26.7" height="85.7"/>
<rect class="f1" x="162.5" y="89.3" width="26.7" height="85.7"/>
<path class="c2 thick" d="M20.0,149.3 L23.5,146.0 L26.9,142.3 L30.4,138.4 L33.9,134.2 L37.3,129.8 L40.8,125.2 L44.3,120.3 L47.8,115.4 L51.2,110.2 L54.7,105.1 L58.2,99.8 L61.6,94.6 L65.1,89.5 L68.6,84.6 L72.0,79.8 L75.5,75.3 L79.0,71.1 L82.4,67.3 L85.9,63.9 L89.4,61.0 L92.9,58.6 L96.3,56.8 L99.8,55.6 L103.3,55.0 L106.7,55.0 L110.2,55.6 L113.7,56.8 L117.1,58.6 L120.6,61.0 L124.1,63.9 L127.6,67.3 L131.0,71.1 L134.5,75.3 L138.0,79.8 L141.4,84.6 L144.9,89.5 L148.4,94.6 L151.8,99.8 L155.3,105.1 L158.8,110.2 L162.2,115.4 L165.7,120.3 L169.2,125.2 L172.7,129.8 L176.1,134.2 L179.6,138.4 L183.1,142.3 L186.5,146.0 L190.0,149.3"/>
<text class="ts tc" x="34.2" y="189">1</text>
<text class="ts tc" x="175.8" y="189">6</text>
<text class="tb tc" x="105" y="24">1 die</text>
<text class="ts tc" x="105" y="207">mean 3.5, variance 2.92</text>
<line class="ax" x1="220" y1="175" x2="390" y2="175"/>
<rect class="f1" x="220.8" y="155.0" width="13.9" height="20.0"/>
<rect class="f1" x="236.3" y="135.0" width="13.9" height="40.0"/>
<rect class="f1" x="251.7" y="115.0" width="13.9" height="60.0"/>
<rect class="f1" x="267.2" y="95.0" width="13.9" height="80.0"/>
<rect class="f1" x="282.6" y="75.0" width="13.9" height="100.0"/>
<rect class="f1" x="298.1" y="55.0" width="13.9" height="120.0"/>
<rect class="f1" x="313.5" y="75.0" width="13.9" height="100.0"/>
<rect class="f1" x="329.0" y="95.0" width="13.9" height="80.0"/>
<rect class="f1" x="344.4" y="115.0" width="13.9" height="60.0"/>
<rect class="f1" x="359.9" y="135.0" width="13.9" height="40.0"/>
<rect class="f1" x="375.3" y="155.0" width="13.9" height="20.0"/>
<path class="c2 thick" d="M220.0,166.1 L223.5,164.1 L226.9,161.6 L230.4,158.9 L233.9,155.6 L237.3,152.0 L240.8,147.9 L244.3,143.3 L247.8,138.3 L251.2,132.9 L254.7,127.0 L258.2,120.9 L261.6,114.4 L265.1,107.8 L268.6,101.1 L272.0,94.5 L275.5,88.0 L279.0,81.7 L282.4,75.9 L285.9,70.6 L289.4,66.0 L292.9,62.2 L296.3,59.2 L299.8,57.2 L303.3,56.2 L306.7,56.2 L310.2,57.2 L313.7,59.2 L317.1,62.2 L320.6,66.0 L324.1,70.6 L327.6,75.9 L331.0,81.7 L334.5,88.0 L338.0,94.5 L341.4,101.1 L344.9,107.8 L348.4,114.4 L351.8,120.9 L355.3,127.0 L358.8,132.9 L362.2,138.3 L365.7,143.3 L369.2,147.9 L372.7,152.0 L376.1,155.6 L379.6,158.9 L383.1,161.6 L386.5,164.1 L390.0,166.1"/>
<text class="ts tc" x="227.7" y="189">2</text>
<text class="ts tc" x="305.0" y="189">7</text>
<text class="ts tc" x="382.3" y="189">12</text>
<text class="tb tc" x="305" y="24">sum of 2 dice</text>
<text class="ts tc" x="305" y="207">mean 7, variance 5.83</text>
<line class="ax" x1="420" y1="175" x2="590" y2="175"/>
<rect class="f1" x="420.8" y="174.2" width="6.5" height="0.8"/>
<rect class="f1" x="428.9" y="171.8" width="6.5" height="3.2"/>
<rect class="f1" x="437.0" y="167.1" width="6.5" height="7.9"/>
<rect class="f1" x="445.1" y="159.1" width="6.5" height="15.9"/>
<rect class="f1" x="453.2" y="147.2" width="6.5" height="27.8"/>
<rect class="f1" x="461.3" y="130.5" width="6.5" height="44.5"/>
<rect class="f1" x="469.4" y="111.5" width="6.5" height="63.5"/>
<rect class="f1" x="477.5" y="92.4" width="6.5" height="82.6"/>
<rect class="f1" x="485.6" y="75.7" width="6.5" height="99.3"/>
<rect class="f1" x="493.7" y="63.8" width="6.5" height="111.2"/>
<rect class="f1" x="501.8" y="59.0" width="6.5" height="116.0"/>
<rect class="f1" x="509.8" y="63.8" width="6.5" height="111.2"/>
<rect class="f1" x="517.9" y="75.7" width="6.5" height="99.3"/>
<rect class="f1" x="526.0" y="92.4" width="6.5" height="82.6"/>
<rect class="f1" x="534.1" y="111.5" width="6.5" height="63.5"/>
<rect class="f1" x="542.2" y="130.5" width="6.5" height="44.5"/>
<rect class="f1" x="550.3" y="147.2" width="6.5" height="27.8"/>
<rect class="f1" x="558.4" y="159.1" width="6.5" height="15.9"/>
<rect class="f1" x="566.5" y="167.1" width="6.5" height="7.9"/>
<rect class="f1" x="574.6" y="171.8" width="6.5" height="3.2"/>
<rect class="f1" x="582.7" y="174.2" width="6.5" height="0.8"/>
<path class="c2 thick" d="M420.0,173.9 L423.5,173.4 L426.9,172.8 L430.4,171.8 L433.9,170.6 L437.3,169.0 L440.8,166.9 L444.3,164.2 L447.8,160.9 L451.2,156.9 L454.7,152.0 L458.2,146.4 L461.6,139.9 L465.1,132.5 L468.6,124.5 L472.0,115.9 L475.5,106.9 L479.0,97.8 L482.4,88.8 L485.9,80.2 L489.4,72.5 L492.9,65.8 L496.3,60.5 L499.8,56.9 L503.3,55.0 L506.7,55.0 L510.2,56.9 L513.7,60.5 L517.1,65.8 L520.6,72.5 L524.1,80.2 L527.6,88.8 L531.0,97.8 L534.5,106.9 L538.0,115.9 L541.4,124.5 L544.9,132.5 L548.4,139.9 L551.8,146.4 L555.3,152.0 L558.8,156.9 L562.2,160.9 L565.7,164.2 L569.2,166.9 L572.7,169.0 L576.1,170.6 L579.6,171.8 L583.1,172.8 L586.5,173.4 L590.0,173.9"/>
<text class="ts tc" x="424.0" y="189">4</text>
<text class="ts tc" x="505.0" y="189">14</text>
<text class="ts tc" x="586.0" y="189">24</text>
<text class="tb tc" x="505" y="24">sum of 4 dice</text>
<text class="ts tc" x="505" y="207">mean 14, variance 11.67</text>
</svg>
<figcaption>Figure 1. The central limit theorem with dice. One die is flat, the sum of two is a triangle, and the sum of four is already close to the Gaussian with the same mean and variance (orange curve). Means and variances simply add (3.5 and 35/12 ≈ 2.92 per die); only the shape changes, and it becomes a bell.</figcaption>
</figure>

In ML, this is why a mini-batch gradient (an average of many per-example gradients) has roughly Gaussian noise, and why the pre-activation $$\sum_i w_i x_i$$ of a wide layer at random initialization is close to Gaussian. The CLT needs independence (or weak dependence) and finite variance; for heavy-tailed variables the convergence is slow or fails.

Not everything is Gaussian, though. Heavy-tailed data (incomes, gradient norms, activation outliers in LLMs) produce far more extreme values than the 99.7% rule suggests, and a squared loss is then very sensitive to those outliers.

## The Gaussian has maximum entropy

The second reason is about assumptions. Suppose you know only the centre and the spread of a quantity. Which distribution adds the least that you do not know? The most uncertain one with that centre and spread, and that is the Gaussian.

<details class="nb-more" markdown="1">
<summary markdown="span">The argument with KL divergence</summary>

"Most uncertain" means the largest [[Entropy]]. The proof is three lines with the KL divergence from [[Cross-Entropy and KL Divergence]], which is never negative. Let $$p$$ be any density with mean $$\mu$$ and variance $$\sigma^2$$, and $$g = \mathcal{N}(\mu, \sigma^2)$$. Then

$$
0 \le \mathrm{KL}(p \,\Vert\, g) = \int p \log p \, dx - \int p \log g \, dx = -h(p) + \mathbb{E}_p[-\log g(X)] ,
$$

where $$h(p) = -\int p \log p\, dx$$ is the (differential) entropy. Now use the formula for $$-\log g$$ from the normalizing-constant section:

$$
\mathbb{E}_p[-\log g(X)] = \frac{\mathbb{E}_p[(X - \mu)^2]}{2\sigma^2} + \tfrac12 \log(2\pi\sigma^2) = \tfrac12 + \tfrac12 \log(2\pi\sigma^2) = \tfrac12 \log(2\pi e \sigma^2) .
$$

This depends only on the variance, so it is the same for $$p$$ and for $$g$$ itself, where it equals $$h(g)$$. Therefore $$h(p) \le h(g) = \tfrac12 \log(2\pi e\sigma^2)$$, with equality only when $$p = g$$. Choosing a Gaussian noise model is thus the least committal choice once you fix the noise level, which is one honest justification for squared-error losses.

</details>

## Why squared error comes from Gaussians

Suppose a model $$f$$ predicts a number $$y$$ from an input $$\mathbf{x}$$, and each observation is the prediction plus Gaussian noise: $$y = f(\mathbf{x}) + \varepsilon$$ with $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$. We look for the $$f$$ under which the observed $$y$$ is most probable. This is called maximizing the **likelihood**, and it is the same as minimizing the negative log-density. For one observation that is

$$
-\log p(y \mid \mathbf{x}) = \frac{(y - f(\mathbf{x}))^2}{2\sigma^2} + \tfrac12 \log(2\pi\sigma^2).
$$

The second term does not depend on $$f$$. Only the squared error in the first term does, so maximizing the likelihood is the same as minimizing the squared error. That is [[Linear Regression]]'s loss, derived. [[Maximum Likelihood and MAP Estimation]] does the full derivation, including the estimate of $$\sigma$$.

## The multivariate Gaussian

A Gaussian can also describe several numbers at once, such as the length and the weight of an animal. In two dimensions its density looks like a hill.

Start with independent bells along perpendicular axes: together they make an oval hill, longer in one direction than in the other. Then turn the hill. Every multivariate Gaussian is made this way.

Two things describe the hill: where its top is (the mean vector $$\boldsymbol\mu$$), and how far it spreads in each direction (the covariance matrix $$\Sigma$$ from [[Expectation and Variance]]). For a vector $$\mathbf{x} \in \mathbb{R}^d$$ the density is

$$
p(\mathbf{x}) = \frac{1}{\sqrt{(2\pi)^d \det \Sigma}} \exp\!\left( -\tfrac12 (\mathbf{x} - \boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol\mu) \right).
$$

It has the same two parts as the one-dimensional formula:

- The exponent is again a squared distance from the mean. In one dimension we divided by $$\sigma^2$$; here the inverse matrix $$\Sigma^{-1}$$ does that job.
- The factor in front again makes the total equal to 1, with the determinant $$\det \Sigma$$ in place of $$\sigma^2$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Building the formula in two steps</summary>

**Independent coordinates.** If the $$x_i$$ are independent with variances $$\sigma_i^2$$, the joint density is the product of $$d$$ one-dimensional bells. The exponents add to $$-\tfrac12 \sum_i (x_i - \mu_i)^2/\sigma_i^2$$, and the constants multiply to $$\prod_i \sigma_i \sqrt{2\pi}$$. That is exactly the formula above with a diagonal $$\Sigma = \operatorname{diag}(\sigma_1^2, \dots, \sigma_d^2)$$.

**Any covariance is a rotated diagonal one.** A covariance matrix is symmetric positive semi-definite (see [[Expectation and Variance]]), so it has an eigendecomposition $$\Sigma = U \Lambda U^\top$$ with orthonormal eigenvectors $$\mathbf{u}_i$$ (the columns of $$U$$) and eigenvalues $$\lambda_i \ge 0$$. Take $$\Sigma$$ invertible ($$\lambda_i > 0$$). Measure $$\mathbf{x}$$ in the eigenvector coordinates, $$y_i = \mathbf{u}_i^\top (\mathbf{x} - \boldsymbol\mu)$$. Since $$\Sigma^{-1} = U \Lambda^{-1} U^\top$$,

$$
(\mathbf{x} - \boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol\mu) = \mathbf{y}^\top \Lambda^{-1} \mathbf{y} = \sum_{i=1}^{d} \frac{y_i^2}{\lambda_i} .
$$

In these coordinates the Gaussian is a product of independent 1D Gaussians with variances $$\lambda_i$$. So every multivariate Gaussian is an axis-aligned one, rotated by $$U$$.

</details>

Three things to read off the picture of the hill:

- **Contours are ellipses** (ellipsoids in higher dimensions): $$\sum_i y_i^2 / \lambda_i = r^2$$ has half-axes $$r\sqrt{\lambda_i}$$ along the [[Eigenvalues and Eigenvectors|eigenvectors]] $$\mathbf{u}_i$$.
- **The normalizer measures volume:** $$\det \Sigma = \prod_i \lambda_i$$, so $$\sqrt{\det \Sigma} = \prod_i \sqrt{\lambda_i}$$ is the product of the standard deviations along the axes, the multivariate version of dividing by $$\sigma$$.
- **The exponent is a distance.** $$\sqrt{(\mathbf{x} - \boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol\mu)}$$ is the **Mahalanobis distance**: Euclidean distance after rescaling each axis by its standard deviation. A step along a high-variance direction counts for less (Figure 2).

**Sampling (the reparameterization).** In one dimension, you get a sample of $$\mathcal{N}(\mu, \sigma^2)$$ by drawing $$z$$ from $$\mathcal{N}(0, 1)$$ and computing $$\mu + \sigma z$$: stretch, then shift. In several dimensions, a matrix $$L$$ does the stretching:

1. Find a matrix $$L$$ with $$\Sigma = L L^\top$$. It plays the role of $$\sigma$$, the square root of the variance. A standard method is the Cholesky decomposition.
2. Draw $$\mathbf{z} \sim \mathcal{N}(\mathbf{0}, I)$$, that is, $$d$$ independent standard normal numbers.
3. Set $$\mathbf{x} = \boldsymbol\mu + L\mathbf{z}$$.

The result has the right covariance: $$\mathbb{E}[L\mathbf{z}\mathbf{z}^\top L^\top] = L I L^\top = \Sigma$$.

This way of writing a sample, as a fixed function of the parameters plus separate noise, is used in two models taught later. It lets [[Autoencoders and VAEs|VAEs]] backpropagate through sampling. [[Diffusion Models]] use the same form to make a noisy training example in one line and then predict its noise; with the usual fixed noise schedule the noising step has no parameters to learn, so no gradient needs to pass through it.

**Marginals and conditionals stay Gaussian.** Any subset of the coordinates is Gaussian (just keep the matching entries of $$\boldsymbol\mu$$ and $$\Sigma$$), and so is any coordinate given the others.

For example, let $$X_1$$ be a student's maths score and $$X_2$$ the physics score. Both have mean 60 and variance 100, and their covariance is 50. You learn that a student scored 80 in maths. What do you now expect in physics?

- The best guess rises from 60 to $$60 + \frac{50}{100}(80 - 60) = 70$$.
- The variance falls from 100 to $$100 - \frac{50^2}{100} = 75$$, because you know more than before.

In general, knowing $$X_1 = a$$ gives

$$
X_2 \mid X_1 = a \;\sim\; \mathcal{N}\!\left( \mu_2 + \frac{\Sigma_{12}}{\Sigma_{11}} (a - \mu_1),\; \Sigma_{22} - \frac{\Sigma_{12}^2}{\Sigma_{11}} \right).
$$

The mean moves along a straight line (slope $$\Sigma_{12}/\Sigma_{11}$$, the [[Linear Regression|regression]] slope), and the variance shrinks by an amount that does not depend on $$a$$. This closure is what makes Kalman filters and Gaussian processes computable in closed form.

<figure class="nb-fig">
<svg viewBox="0 0 440 300" width="440" role="img" aria-label="Elliptical contours of a 2D Gaussian with covariance [[2,1],[1,2]]; two points at the same Euclidean distance have different Mahalanobis distances">
<line class="ax" x1="30" y1="150" x2="410" y2="150"/>
<line class="ax" x1="220" y1="10" x2="220" y2="290"/>
<text class="ts" x="402" y="164">x₁</text>
<text class="ts" x="226" y="20">x₂</text>
<ellipse class="c1 thin" cx="220" cy="150" rx="138.6" ry="80.0" transform="rotate(-45 220 150)"/>
<ellipse class="c1 thick" cx="220" cy="150" rx="69.3" ry="40.0" transform="rotate(-45 220 150)"/>
<line class="cm dash" x1="122.0" y1="248.0" x2="318.0" y2="52.0"/>
<line class="cm dash" x1="163.4" y1="93.4" x2="276.6" y2="206.6"/>
<text class="ts" x="322.0" y="56.0">λ = 3</text>
<text class="ts" x="129.4" y="91.4">λ = 1</text>
<circle class="c3 thin dash" cx="220" cy="150" r="56.6"/>
<circle class="f2" cx="260" cy="110" r="5"/>
<text class="t" x="269" y="114">A = (1, 1)</text>
<circle class="f3" cx="260" cy="190" r="5"/>
<text class="t" x="269" y="194">B = (1, −1)</text>
<text class="ts" x="12" y="20">contours at Mahalanobis</text>
<text class="ts" x="12" y="35">distance 1 and 2</text>
<text class="ts" x="12" y="275">dashed green circle:</text>
<text class="ts" x="12" y="290">Euclidean distance √2</text>
</svg>
<figcaption>Figure 2. A 2D Gaussian with mean 0 and Σ = [[2, 1], [1, 2]]. Its contours are ellipses along the eigenvectors of Σ: half-width √3 along (1, 1) (eigenvalue 3) and 1 along (1, −1) (eigenvalue 1). A and B are equally far from the centre in Euclidean distance (√2), but A lies along the long axis: its Mahalanobis distance is 0.82, against 1.41 for B, so the density at A is about twice the density at B.</figcaption>
</figure>

### A 2D Gaussian by hand

<details class="nb-more" markdown="1">
<summary markdown="span">Try it by hand: how far from the centre are the points of Figure 2?</summary>

Take the Gaussian of Figure 2: mean $$\mathbf{0}$$, covariance $$\Sigma = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$$: each coordinate has variance 2, and they are positively correlated (correlation $$1/2$$).

1. Eigenvectors: $$\Sigma (1, 1)^\top = (3, 3)^\top$$ and $$\Sigma (1, -1)^\top = (1, -1)^\top$$, so $$\lambda = 3$$ along $$(1, 1)$$ and $$\lambda = 1$$ along $$(1, -1)$$. Check: $$\det \Sigma = 4 - 1 = 3 = 3 \cdot 1$$.
2. Inverse: $$\Sigma^{-1} = \tfrac13 \begin{pmatrix} 2 & -1 \\ -1 & 2 \end{pmatrix}$$.
3. Point $$A = (1, 1)$$: $$A^\top \Sigma^{-1} A = \tfrac13 (2 - 1 - 1 + 2) = \tfrac23$$, Mahalanobis distance $$\approx 0.82$$. Point $$B = (1, -1)$$: $$\tfrac13 (2 + 1 + 1 + 2) = 2$$, distance $$\approx 1.41$$.
4. Densities: $$p(\mathbf{x}) = e^{-q/2} / (2\pi\sqrt{3})$$ with $$q$$ the quadratic form, so $$p(A) \approx 0.0658$$ and $$p(B) \approx 0.0338$$, a ratio of $$e^{2/3} \approx 1.95$$. Same Euclidean distance, twice the density, because $$A$$ lies along the direction the data vary in.
5. Conditioning: if we learn $$X_1 = 2$$, then $$X_2 \mid X_1 = 2 \sim \mathcal{N}\big(\tfrac12 \cdot 2,\ 2 - \tfrac12\big) = \mathcal{N}(1, 1.5)$$. The correlation moves our guess for $$X_2$$ from 0 to 1 and shrinks its variance from 2 to 1.5.

</details>

### Checking the rules on real measurements

How well do real data follow these rules? Figure 3 fits Gaussians to penguin measurements and counts. In two dimensions the fraction inside Mahalanobis distance $$r$$ should be $$1 - e^{-r^2/2}$$ (39%, 86% and 99% for $$r = 1, 2, 3$$), smaller than the 1D 68–95–99.7 because there are two directions to stray in.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-distribution-penguins.png" alt="Three panels. a: histogram of flipper lengths of 151 Adelie penguins with a fitted Gaussian of mean 190.0 mm and standard deviation 6.5 mm, and shaded one, two and three sigma bands; 70.9%, 96.0% and 99.3% of the birds fall inside them. b: Q-Q plot of standardized flipper lengths against Gaussian quantiles; the Adelie points lie on the diagonal, while the 342 penguins of all three species form an S-shape off it. c: scatter of bill length against bill depth for the Adelie penguins with the ellipses of a fitted 2D Gaussian at Mahalanobis distance 1, 2 and 3, containing 36%, 88% and 99% of the birds." loading="lazy">
<figcaption>Figure 3. Do real measurements follow the bell? (a) The flipper lengths of one penguin species do: 71%, 96% and 99% of the birds lie within 1, 2 and 3 σ. (b) One species follows the diagonal; three species mixed together do not. (c) In two dimensions the ellipses hold about the expected share of birds. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Gaussians across ML

- [[Gaussian Mixture Models and EM]] model data as a weighted sum of several Gaussians.
- [[Autoencoders and VAEs]] use a Gaussian prior on the latent code and the reparameterization $$\mathbf{z} = \boldsymbol\mu + \sigma \boldsymbol\varepsilon$$.
- [[Diffusion Models]] add Gaussian noise step by step and learn to remove it.
- [[Initialization and Normalization]]: weights are often initialized from $$\mathcal{N}(0, \sigma^2)$$ with $$\sigma^2 \propto 1/\text{fan-in}$$.
- [[Maximum Likelihood and MAP Estimation|MAP estimation]]: a Gaussian prior on weights gives L2 regularization (weight decay).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A battery's lifetime is $$\mathcal{N}(500, 20^2)$$ hours. About what fraction last between 480 and 520 hours, and what fraction die before 460 hours?</summary>

480 to 520 is $$\mu \pm 1\sigma$$: about 68%. 460 hours has z-score $$(460 - 500)/20 = -2$$, and by symmetry $$P(Z < -2) = (1 - 0.954)/2 \approx 2.3\%$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$X \sim \mathcal{N}(1, 4)$$ and $$Y \sim \mathcal{N}(2, 9)$$ are independent. What is the distribution of $$X - Y$$?</summary>

$$\mathcal{N}(1 - 2,\ 4 + 9) = \mathcal{N}(-1, 13)$$. It is again exactly Gaussian; the means subtract, but the variances add, because $$(-1)^2 = 1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You want samples from $$\mathcal{N}(0, 4)$$ and write `torch.normal(0.0, 4.0, size=(1000,))`. What spread do you actually get?</summary>

`torch.normal` takes the standard deviation, so you get standard deviation 4, variance 16: four times the variance you wanted. $$\mathcal{N}(0, 4)$$ means variance 4, so the call should use 2.0.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A regression head predicts both a mean $$\mu$$ and a standard deviation $$\sigma$$ and is trained with the Gaussian negative log-likelihood. Why must the $$\log \sigma$$ term stay in the loss?</summary>

Without it the loss is only $$(y - \mu)^2 / (2\sigma^2)$$, which the model can drive to 0 by making $$\sigma$$ huge, claiming every point is fine. The $$\log \sigma$$ term, which comes from the normalizing constant, penalizes large $$\sigma$$, and the balance gives $$\sigma^2$$ equal to the squared error (see [What the normalizing constant does](#what-the-normalizing-constant-does)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$(X_1, X_2)$$ is Gaussian with mean $$\mathbf{0}$$ and covariance $$\begin{pmatrix} 4 & 2 \\ 2 & 3 \end{pmatrix}$$. What is the distribution of $$X_2$$ once you learn $$X_1 = 2$$?</summary>

$$\mathcal{N}\big(\tfrac{2}{4} \cdot 2,\ 3 - \tfrac{2^2}{4}\big) = \mathcal{N}(1, 2)$$. The correlation moves the best guess from 0 to 1, and the variance shrinks from 3 to 2, by an amount that does not depend on the observed value.

</details>

## Learn more

- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the part on the normal distribution (and the central limit theorem).
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 6, section 6.5 (Gaussian Distribution) — marginals, conditionals, sums and linear transformations.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.9.3 (Gaussian Distribution).
- [CS229](https://cs229.stanford.edu/main_notes.pdf): the main lecture notes, the probabilistic interpretation of least squares (chapter 1) and Gaussian discriminant analysis.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Figure 3: all the numbers.** Fitting Gaussians to real measurements. (a) Flipper lengths of 151 Adelie penguins with the fitted N(190.0, 6.5²). The ±1σ, ±2σ and ±3σ bands hold 70.9%, 96.0% and 99.3% of the birds, close to 68.3%, 95.4% and 99.7%.

(b) A Q-Q plot sorts the z-scores and plots them against the quantiles a Gaussian sample of the same size would have: Gaussian data lie on the diagonal. One species does (the steps come from lengths recorded in whole millimetres). Pooling all three species, 342 birds, gives an S-shape with short tails: a mixture of three bells is not a bell.

(c) The 2D Gaussian fitted to Adelie bill length and depth (correlation 0.39). Its ellipses at Mahalanobis distance 1, 2 and 3 contain 36%, 88% and 99% of the birds, against 39%, 86% and 99% for an exact Gaussian. Within one well-defined group the Gaussian is a good description; across groups it is not.

</div>
