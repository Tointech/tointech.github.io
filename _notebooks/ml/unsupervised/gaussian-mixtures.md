---
title: Gaussian Mixture Models and EM
updated: 2027-01-02
order: 3
tags: [unsupervised, clustering, probabilistic]
aliases: [GMM, EM]
---

> **Why it matters.** k-means puts every point in exactly one cluster. A Gaussian mixture gives each point a probability for each cluster, and its clusters can be long and tilted. To fit it we need the EM algorithm, a method for models in which part of the data is hidden, here the cluster of each point. The reasoning behind EM (a lower bound on the likelihood) is used again later to train generative models of images.

**Builds on:** [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Bayes' Theorem]] · [[k-Means Clustering]]<br>**Leads to:** [[Autoencoders and VAEs]] · [[Diffusion Models]]
{: .nb-path}

## A generative story with a hidden label

k-means gives every point to exactly one cluster, and its clusters are round. Real clusters overlap. Measure the heights of many adults: women and men form two groups, but a person of 172 cm could belong to either. For such a point we want an answer like "70% this group, 30% that one". A **Gaussian mixture model** (GMM) gives this answer. It assumes that each data point was made in two steps:

1. Pick a component $$z \in \{1, \dots, K\}$$ at random, with probabilities $$\pi_1, \dots, \pi_K$$ (the **mixing weights**, $$\pi_k \ge 0$$, $$\sum_k \pi_k = 1$$).
2. Draw $$x$$ from that component's [[Gaussian Distribution|Gaussian]], $$x \sim \mathcal{N}(\mu_z, \Sigma_z)$$, which has its own mean $$\mu_z$$ and covariance matrix $$\Sigma_z$$.

In the example, step 1 picks the group and step 2 draws a height from that group's bell curve. The $$\pi_k$$ are probabilities here, not the number 3.14. The label $$z$$ is **latent**, which means hidden: we see the heights, but not the group. To get the density of $$x$$ without knowing $$z$$, add up over all components the probability of picking it times the density it gives to $$x$$:

$$
p(x) = \sum_{k=1}^{K} P(z = k)\, p(x \mid z = k) = \sum_{k=1}^{K} \pi_k\, \mathcal{N}(x \mid \mu_k, \Sigma_k) .
$$

This is a weighted sum of $$K$$ Gaussian bumps. With enough bumps it can come close to almost any smooth density. So a GMM can be used for clustering, and also for density estimation: finding out which values of $$x$$ are common and which are rare. All its parameters together, the weights, means and covariances, are written $$\theta = \{\pi_k, \mu_k, \Sigma_k\}_{k=1}^K$$.

<figure class="nb-fig">
<svg viewBox="0 0 580 280" width="580" role="img" aria-label="Histogram of 400 one-dimensional points with two fitted Gaussian components and their weighted sum">
<rect class="fm" x="50.0" y="227.0" width="22.0" height="3.0"/>
<rect class="fm" x="73.0" y="227.0" width="22.0" height="3.0"/>
<rect class="fm" x="96.0" y="215.0" width="22.0" height="15.0"/>
<rect class="fm" x="119.0" y="182.0" width="22.0" height="48.0"/>
<rect class="fm" x="142.0" y="143.0" width="22.0" height="87.0"/>
<rect class="fm" x="165.0" y="38.0" width="22.0" height="192.0"/>
<rect class="fm" x="188.0" y="80.0" width="22.0" height="150.0"/>
<rect class="fm" x="211.0" y="83.0" width="22.0" height="147.0"/>
<rect class="fm" x="234.0" y="164.0" width="22.0" height="66.0"/>
<rect class="fm" x="257.0" y="200.0" width="22.0" height="30.0"/>
<rect class="fm" x="280.0" y="173.0" width="22.0" height="57.0"/>
<rect class="fm" x="303.0" y="170.0" width="22.0" height="60.0"/>
<rect class="fm" x="326.0" y="170.0" width="22.0" height="60.0"/>
<rect class="fm" x="349.0" y="131.0" width="22.0" height="99.0"/>
<rect class="fm" x="372.0" y="167.0" width="22.0" height="63.0"/>
<rect class="fm" x="395.0" y="173.0" width="22.0" height="57.0"/>
<rect class="fm" x="418.0" y="182.0" width="22.0" height="48.0"/>
<rect class="fm" x="441.0" y="221.0" width="22.0" height="9.0"/>
<rect class="fm" x="464.0" y="224.0" width="22.0" height="6.0"/>
<path class="c1 dash" d="M50.0,229.8 L54.6,229.7 L59.2,229.6 L63.8,229.4 L68.4,229.1 L73.0,228.7 L77.6,228.1 L82.2,227.3 L86.8,226.2 L91.4,224.7 L96.0,222.8 L100.6,220.3 L105.2,217.2 L109.8,213.2 L114.4,208.3 L119.0,202.5 L123.6,195.5 L128.2,187.4 L132.8,178.2 L137.4,167.9 L142.0,156.6 L146.6,144.4 L151.2,131.8 L155.8,118.8 L160.4,106.0 L165.0,93.7 L169.6,82.4 L174.2,72.4 L178.8,64.1 L183.4,57.9 L188.0,54.1 L192.6,52.8 L197.2,54.0 L201.8,57.8 L206.4,63.9 L211.0,72.1 L215.6,82.0 L220.2,93.4 L224.8,105.6 L229.4,118.4 L234.0,131.4 L238.6,144.1 L243.2,156.2 L247.8,167.5 L252.4,177.9 L257.0,187.2 L261.6,195.3 L266.2,202.3 L270.8,208.2 L275.4,213.1 L280.0,217.1 L284.6,220.2 L289.2,222.8 L293.8,224.7 L298.4,226.2 L303.0,227.3 L307.6,228.1 L312.2,228.7 L316.8,229.1 L321.4,229.4 L326.0,229.6 L330.6,229.7 L335.2,229.8 L339.8,229.9 L344.4,229.9 L349.0,230.0 L353.6,230.0 L358.2,230.0 L362.8,230.0 L367.4,230.0 L372.0,230.0 L376.6,230.0 L381.2,230.0 L385.8,230.0 L390.4,230.0 L395.0,230.0 L399.6,230.0 L404.2,230.0 L408.8,230.0 L413.4,230.0 L418.0,230.0 L422.6,230.0 L427.2,230.0 L431.8,230.0 L436.4,230.0 L441.0,230.0 L445.6,230.0 L450.2,230.0 L454.8,230.0 L459.4,230.0 L464.0,230.0 L468.6,230.0 L473.2,230.0 L477.8,230.0 L482.4,230.0 L487.0,230.0 L491.6,230.0 L496.2,230.0 L500.8,230.0 L505.4,230.0 L510.0,230.0 L514.6,230.0 L519.2,230.0 L523.8,230.0 L528.4,230.0 L533.0,230.0 L537.6,230.0 L542.2,230.0 L546.8,230.0 L551.4,230.0 L556.0,230.0"/>
<path class="c3 dash" d="M50.0,230.0 L54.6,230.0 L59.2,230.0 L63.8,230.0 L68.4,230.0 L73.0,230.0 L77.6,230.0 L82.2,230.0 L86.8,230.0 L91.4,230.0 L96.0,230.0 L100.6,230.0 L105.2,230.0 L109.8,230.0 L114.4,230.0 L119.0,230.0 L123.6,230.0 L128.2,230.0 L132.8,230.0 L137.4,230.0 L142.0,230.0 L146.6,230.0 L151.2,230.0 L155.8,230.0 L160.4,230.0 L165.0,230.0 L169.6,230.0 L174.2,230.0 L178.8,229.9 L183.4,229.9 L188.0,229.9 L192.6,229.8 L197.2,229.8 L201.8,229.7 L206.4,229.5 L211.0,229.4 L215.6,229.1 L220.2,228.9 L224.8,228.5 L229.4,228.0 L234.0,227.4 L238.6,226.7 L243.2,225.7 L247.8,224.6 L252.4,223.2 L257.0,221.6 L261.6,219.7 L266.2,217.4 L270.8,214.8 L275.4,211.8 L280.0,208.5 L284.6,204.7 L289.2,200.7 L293.8,196.2 L298.4,191.5 L303.0,186.5 L307.6,181.3 L312.2,176.1 L316.8,170.8 L321.4,165.6 L326.0,160.6 L330.6,156.0 L335.2,151.7 L339.8,148.0 L344.4,145.0 L349.0,142.6 L353.6,141.1 L358.2,140.3 L362.8,140.4 L367.4,141.4 L372.0,143.1 L376.6,145.6 L381.2,148.9 L385.8,152.7 L390.4,157.1 L395.0,161.8 L399.6,166.8 L404.2,172.1 L408.8,177.3 L413.4,182.6 L418.0,187.7 L422.6,192.7 L427.2,197.3 L431.8,201.7 L436.4,205.7 L441.0,209.3 L445.6,212.6 L450.2,215.5 L454.8,218.0 L459.4,220.2 L464.0,222.0 L468.6,223.6 L473.2,224.9 L477.8,226.0 L482.4,226.9 L487.0,227.6 L491.6,228.1 L496.2,228.6 L500.8,228.9 L505.4,229.2 L510.0,229.4 L514.6,229.6 L519.2,229.7 L523.8,229.8 L528.4,229.8 L533.0,229.9 L537.6,229.9 L542.2,229.9 L546.8,230.0 L551.4,230.0 L556.0,230.0"/>
<path class="c2 thick" d="M50.0,229.8 L54.6,229.7 L59.2,229.6 L63.8,229.4 L68.4,229.1 L73.0,228.7 L77.6,228.1 L82.2,227.3 L86.8,226.2 L91.4,224.7 L96.0,222.8 L100.6,220.3 L105.2,217.2 L109.8,213.2 L114.4,208.3 L119.0,202.5 L123.6,195.5 L128.2,187.4 L132.8,178.2 L137.4,167.9 L142.0,156.6 L146.6,144.4 L151.2,131.8 L155.8,118.8 L160.4,106.0 L165.0,93.7 L169.6,82.3 L174.2,72.3 L178.8,64.1 L183.4,57.9 L188.0,54.0 L192.6,52.6 L197.2,53.8 L201.8,57.4 L206.4,63.4 L211.0,71.5 L215.6,81.2 L220.2,92.2 L224.8,104.1 L229.4,116.5 L234.0,128.8 L238.6,140.7 L243.2,151.9 L247.8,162.1 L252.4,171.1 L257.0,178.7 L261.6,184.9 L266.2,189.7 L270.8,193.0 L275.4,194.9 L280.0,195.5 L284.6,195.0 L289.2,193.4 L293.8,190.9 L298.4,187.7 L303.0,183.8 L307.6,179.4 L312.2,174.7 L316.8,169.9 L321.4,165.0 L326.0,160.2 L330.6,155.7 L335.2,151.6 L339.8,147.9 L344.4,144.9 L349.0,142.6 L353.6,141.0 L358.2,140.3 L362.8,140.4 L367.4,141.4 L372.0,143.1 L376.6,145.6 L381.2,148.9 L385.8,152.7 L390.4,157.1 L395.0,161.8 L399.6,166.8 L404.2,172.1 L408.8,177.3 L413.4,182.6 L418.0,187.7 L422.6,192.7 L427.2,197.3 L431.8,201.7 L436.4,205.7 L441.0,209.3 L445.6,212.6 L450.2,215.5 L454.8,218.0 L459.4,220.2 L464.0,222.0 L468.6,223.6 L473.2,224.9 L477.8,226.0 L482.4,226.9 L487.0,227.6 L491.6,228.1 L496.2,228.6 L500.8,228.9 L505.4,229.2 L510.0,229.4 L514.6,229.6 L519.2,229.7 L523.8,229.8 L528.4,229.8 L533.0,229.9 L537.6,229.9 L542.2,229.9 L546.8,230.0 L551.4,230.0 L556.0,230.0"/>
<line class="ax" x1="50" y1="230" x2="556" y2="230"/>
<text class="ts tc" x="50" y="245">-4</text>
<text class="ts tc" x="142" y="245">-2</text>
<text class="ts tc" x="234" y="245">0</text>
<text class="ts tc" x="326" y="245">2</text>
<text class="ts tc" x="418" y="245">4</text>
<text class="ts tc" x="510" y="245">6</text>
<text class="ts tc" x="303" y="262">x</text>
<text class="ts tc" x="193" y="27">π₁ = 0.61, μ₁ = -0.90, σ₁ = 0.83</text>
<text class="ts tc" x="380" y="114">π₂ = 0.39, μ₂ = 2.74, σ₂ = 1.03</text>
<line class="c1 dash" x1="360" y1="20" x2="384" y2="20"/><text class="ts" x="390" y="24">component 1: π₁ N(x ∣ μ₁, σ₁²)</text>
<line class="c3 dash" x1="360" y1="36" x2="384" y2="36"/><text class="ts" x="390" y="40">component 2: π₂ N(x ∣ μ₂, σ₂²)</text>
<line class="c2 thick" x1="360" y1="52" x2="384" y2="52"/><text class="ts" x="390" y="56">mixture p(x) = sum of both</text>
</svg>
<figcaption>Figure 1. 400 points drawn from 0.6·N(−1, 0.8²) + 0.4·N(2.5, 1.2²) (grey histogram, as a density) and the two-component GMM fitted to them by EM (numpy, seed 3). The dashed curves are the weighted components π_k N(x ∣ μ_k, σ_k²); their sum (orange) is the fitted density. EM, the algorithm explained below, found weights 0.61 and 0.39 and means −0.90 and 2.74 without seeing which component produced which point. The true values are 0.6, 0.4, −1 and 2.5; the fit is not exact because 400 random points do not show the density exactly.</figcaption>
</figure>

In more than one dimension each component also has its own covariance, so the bumps can be elongated and tilted. Figure 2 shows three such components in 2-D and the mixture density they add up to. It has several peaks (modes), while a single Gaussian always has only one.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-mixtures-2d-mixture.png" alt="Three panels on the unit square. (a) Contours of three tilted elliptical Gaussians in red, green and blue, labelled with mixing weights 0.5, 0.3 and 0.2. (b) Magenta contours of their weighted sum, a single irregular shape with two main peaks. (c) The same mixture density drawn as a 3-D surface with a tall peak, a lower shoulder and a small third peak." width="660" loading="lazy">
<figcaption>Figure 2. A mixture of three Gaussians in two dimensions. (a) Contours (lines of equal density) of each component, labelled with its mixing weight π_k. (b) Contours of the mixture density p(x). (c) The same density as a surface: a peak is higher when its component has a larger weight or is narrower. If the colours in (a) are hidden, only (b) is left, which is what the data look like when z is latent.
<span class="nb-credit">Source: Christopher M. Bishop (2006), <a href="https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/">Pattern Recognition and Machine Learning</a>, Fig. 2.23, via the <a href="https://ermongroup.github.io/cs228-notes/learning/latent/">CS228 notes</a>.</span></figcaption>
</figure>

## Why maximum likelihood is awkward here

[[Maximum Likelihood Estimation|Maximum likelihood]] looks for the parameters under which the observed data are most probable. For independent points the log turns the product over points into a sum:

$$
\log p(x_1, \dots, x_n \mid \theta) = \sum_{i=1}^{n} \log \sum_{k=1}^{K} \pi_k\, \mathcal{N}(x_i \mid \mu_k, \Sigma_k) .
$$

The sum inside the log is the problem. For a single Gaussian the log cancels the exponential, and we get the best parameters directly from a formula (in closed form): the mean and the covariance of the data. The log of a sum cannot be simplified in this way.

Here the calculation goes in a circle. To find the best $$\mu_k$$, we need to know how much of each point belongs to component $$k$$. But that share depends on $$\mu_k$$ and on all the other parameters. So there is no closed form. There are also several local maxima. For example, exchanging the names of components 1 and 2 gives other parameters with exactly the same likelihood. Other maxima are really worse, as with the bad starts of k-means.

But suppose we *knew* the labels $$z_i$$. Then the problem would split into $$K$$ separate single-Gaussian fits: $$\pi_k$$ = the fraction of points with label $$k$$, $$\mu_k$$ and $$\Sigma_k$$ = the mean and covariance of those points. The **EM algorithm** (expectation–maximization) uses this. Start with some parameters. With them, compute for each point the probability of each label. Then refit the components as if these probabilities were the labels. Repeat with the new parameters.

## The EM algorithm for Gaussian mixtures

**E-step (expectation): compute responsibilities.** For each point and component, the posterior probability that the component generated the point, by [[Bayes' Theorem]]:

$$
r_{ik} = P(z_i = k \mid x_i, \theta) = \frac{\pi_k\, \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j\, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)} .
$$

The top is the prior $$\pi_k$$ times the density that component $$k$$ gives to the point. The bottom is the sum of this over all components, so for each point the values $$r_{i1}, \dots, r_{iK}$$ add up to 1. If $$r_{i1} = 0.7$$, component 1 is "responsible" for 70% of point $$i$$.

**M-step (maximization): refit each component with weighted data.** Let $$N_k = \sum_i r_{ik}$$. It counts the points of component $$k$$ when each point counts by its share: three points with shares 0.9, 0.5 and 0.1 count as 1.5 points. Then

$$
\pi_k = \frac{N_k}{n}, \qquad \mu_k = \frac{1}{N_k} \sum_{i} r_{ik}\, x_i, \qquad \Sigma_k = \frac{1}{N_k} \sum_{i} r_{ik}\, (x_i - \mu_k)(x_i - \mu_k)^\top .
$$

These are the formulas for known labels (fraction of points, mean, covariance), but each point counts in every component by its share $$r_{ik}$$.

**Where the M-step comes from.** If the labels were known, we would maximize the log-likelihood of points and labels together, called the *complete-data* log-likelihood. A point with label $$k$$ would add $$\log \pi_k + \log \mathcal{N}(x_i \mid \mu_k, \Sigma_k)$$ to it. We do not know the label, so we take the average over the possible labels, weighted by the responsibilities. A point with responsibilities 0.8 and 0.2 adds 0.8 times the term for component 1 and 0.2 times the term for component 2. Summed over all points, this is the *expected* complete-data log-likelihood:

$$
Q(\theta) = \sum_i \sum_k r_{ik} \big( \log \pi_k + \log \mathcal{N}(x_i \mid \mu_k, \Sigma_k) \big) .
$$

The log now sits directly on each Gaussian, so the problem separates, and each parameter can be solved for on its own. For the mean, only $$\sum_i r_{ik} \log \mathcal{N}(x_i \mid \mu_k, \Sigma_k)$$ depends on $$\mu_k$$. The log of a Gaussian is $$-\frac12 (x_i - \mu_k)^\top \Sigma_k^{-1} (x_i - \mu_k)$$ plus terms without $$\mu_k$$, and its gradient is $$\Sigma_k^{-1}(x_i - \mu_k)$$. Set the weighted sum of these gradients to zero:

$$
\sum_i r_{ik}\, \Sigma_k^{-1} (x_i - \mu_k) = 0 \quad\Rightarrow\quad \sum_i r_{ik}\, x_i = N_k\, \mu_k ,
$$

because $$\Sigma_k^{-1}$$ can be cancelled and $$\sum_i r_{ik} = N_k$$. Dividing by $$N_k$$ gives the weighted mean above. The covariance follows in the same way, and the weights come from maximizing $$\sum_k N_k \log \pi_k$$ subject to $$\sum_k \pi_k = 1$$ with a [[Lagrange Multipliers|Lagrange multiplier]], which makes $$\pi_k$$ proportional to $$N_k$$. The $$N_k$$ add up to $$n$$, so $$\pi_k = N_k/n$$.

### One EM iteration on four points

Four 1D points $$x = (0, 1, 3, 4)$$, two components. As a start we choose the means $$\mu = (0, 3)$$, the standard deviations $$\sigma = (1, 1)$$ and the weights $$\pi = (0.5, 0.5)$$.

**E-step for the point $$x = 1$$.** The Gaussian densities are $$\mathcal{N}(1 \mid 0, 1) = e^{-1/2}/\sqrt{2\pi} = 0.2420$$ and $$\mathcal{N}(1 \mid 3, 1) = e^{-2}/\sqrt{2\pi} = 0.0540$$. The exponents are $$-(1 - 0)^2/2$$ and $$-(1 - 3)^2/2$$, and the $$\pi$$ under the root is the number 3.14. Multiplied by the weights 0.5, this gives $$0.1210$$ and $$0.0270$$. Divide each by their sum:

$$
r_{1} = \frac{0.1210}{0.1210 + 0.0270} = 0.818, \qquad r_{2} = 0.182 .
$$

The point is closer to component 1, but not certainly from it. The same computation for all four points gives responsibilities for component 1 of $$(0.989, 0.818, 0.011, 0.001)$$.

**M-step.** $$N_1 = 0.989 + 0.818 + 0.011 + 0.001 = 1.818$$ (computed before rounding) and $$N_2 = 4 - N_1 = 2.182$$, so the new weights are $$\pi = (1.818/4,\ 2.182/4) = (0.455, 0.545)$$. The point 0 adds nothing to the sums for the means. For component 2 the weights are one minus those of component 1:

$$
\mu_1 = \frac{0.818 \times 1 + 0.011 \times 3 + 0.001 \times 4}{1.818} \approx 0.47, \qquad \mu_2 = \frac{0.182 \times 1 + 0.989 \times 3 + 0.999 \times 4}{2.182} \approx 3.28 .
$$

Component 1 moved from 0 toward the point 1, of which it has a share of 0.818. Component 2 moved from 3 toward the point 4. The same weighted averages of $$(x_i - \mu_k)^2$$ give the variances, which shrink from 1 to $$0.289$$ and $$0.762$$. To see whether the fit got better, compute the log-likelihood. At the start the mixture density at the four points is $$0.2017, 0.1480, 0.2017, 0.1211$$, and the sum of the logs is $$-7.22$$. With the new parameters it is $$-6.17$$, which is higher.

## Why EM never decreases the likelihood

Each EM iteration changes the guessed labels and then the parameters. Why can this not make the fit worse?

The log-likelihood is hard to maximize directly, so EM works with an easier function that is never above it, a lower bound $$\mathcal{F}(q, \theta)$$, where $$q$$ is any guess about the hidden labels, such as "point 1 is from component 1 with probability 0.9". A lower bound means that $$\mathcal{F}(q, \theta)$$ is never larger than the log-likelihood at $$\theta$$, whatever $$q$$ is. One iteration does this:

1. **E-step.** Choose as $$q$$ the responsibilities. For this $$q$$ the bound equals the log-likelihood at the current parameters. In the four-point example above, both are $$-7.22$$.
2. **M-step.** Keep $$q$$ and move the parameters to raise the bound. In the example it rises to $$-6.41$$.
3. The log-likelihood at the new parameters cannot be below the bound, so it is at least $$-6.41$$. In the example it is $$-6.17$$.

So the log-likelihood rises by at least as much as the bound does. The next E-step lifts the bound to touch it again, and the process repeats.

<details class="nb-more" markdown="1">
<summary markdown="span">The full argument: the bound, the two steps and the KL gap</summary>

Take one data point $$x$$ (sum over points at the end) and any distribution $$q(z)$$ over its label. Multiply and divide by $$q$$ inside the sum:

$$
\log p(x \mid \theta) = \log \sum_z q(z)\, \frac{p(x, z \mid \theta)}{q(z)} .
$$

The sum is now an average, weighted by $$q$$. The log is concave (its curve bends downward), so by Jensen's inequality the log of an average is at least the average of the logs. For example, the numbers 1 and 9 have average 5, and $$\log 5 = 1.61$$, while the average of $$\log 1 = 0$$ and $$\log 9 = 2.20$$ is 1.10. So

$$
\log p(x \mid \theta) \ge \sum_z q(z) \log \frac{p(x, z \mid \theta)}{q(z)} =: \mathcal{F}(q, \theta) .
$$

$$\mathcal{F}$$ is the **evidence lower bound** (ELBO); "evidence" is another name for the log-likelihood $$\log p(x \mid \theta)$$ of what we observed. How far below it is $$\mathcal{F}$$? Write $$p(x, z \mid \theta) = p(z \mid x, \theta)\, p(x \mid \theta)$$:

$$
\mathcal{F}(q, \theta) = \sum_z q(z) \log p(x \mid \theta) + \sum_z q(z) \log \frac{p(z \mid x, \theta)}{q(z)} = \log p(x \mid \theta) - \mathrm{KL}\big(q(z) \,\big\Vert\, p(z \mid x, \theta)\big) .
$$

So the gap is exactly the [[Cross-Entropy and KL Divergence|KL divergence]] from $$q$$ to the true posterior over the label, which is never negative and is zero only when $$q$$ equals that posterior. EM raises $$\mathcal{F}$$ over its two arguments in turn (coordinate ascent):

- **E-step**: with $$\theta^{\text{old}}$$ fixed, maximize $$\mathcal{F}$$ over $$q$$: set $$q(z) = p(z \mid x, \theta^{\text{old}})$$, the responsibilities. The KL becomes zero, so the bound touches the log-likelihood: $$\mathcal{F}(q, \theta^{\text{old}}) = \log p(x \mid \theta^{\text{old}})$$.
- **M-step**: with $$q$$ fixed, maximize $$\mathcal{F}$$ over $$\theta$$. The term $$-\sum_z q \log q$$ does not depend on $$\theta$$, so this maximizes $$\sum_z q(z) \log p(x, z \mid \theta)$$, which is the $$Q(\theta)$$ above.

Chain the steps:

$$
\log p(x \mid \theta^{\text{new}}) \ \ge\ \mathcal{F}(q, \theta^{\text{new}}) \ \ge\ \mathcal{F}(q, \theta^{\text{old}}) \ =\ \log p(x \mid \theta^{\text{old}}) .
$$

The first inequality is the bound, the second is the M-step, the equality is the E-step.

</details>

So the likelihood never decreases, and EM settles where a further iteration changes nothing, usually at a local maximum. In the run behind Figure 1, the log-likelihood of the 400 points rose from $$-1019$$ at the first iteration to $$-768$$ at the end, and it increased at every iteration.

The same two steps work for other models with hidden variables: compute the probabilities of the hidden variables given the data, then maximize the expected log-likelihood $$Q$$. Sometimes the first step cannot be computed exactly, because there are too many possible hidden values to sum over. Then choose $$q$$ from a simple family, for example Gaussians, and raise $$\mathcal{F}$$ over $$q$$ and $$\theta$$ as far as possible. This is called variational inference. Two later topics use it: in a VAE ([[Autoencoders and VAEs]]) a neural network computes $$q$$ for each input, and in [[Diffusion Models]] the hidden variables are a long chain of noisier and noisier copies of an image.

## k-means as a limit of EM

Give every component the same round shape, with variance $$\varepsilon$$ in every direction: $$\Sigma_k = \varepsilon I$$. Give them equal weights $$\pi_k = 1/K$$, and update only the means. The weights and the constants in front of the Gaussians are then the same for all components and cancel, so the responsibilities become

$$
r_{ik} = \frac{\exp\big(-\lVert x_i - \mu_k \rVert^2 / 2\varepsilon\big)}{\sum_j \exp\big(-\lVert x_i - \mu_j \rVert^2 / 2\varepsilon\big)} ,
$$

a [[Softmax]] of negative squared distances with temperature $$2\varepsilon$$. Take a point at distance 1 from centre 1 and distance 2 from centre 2, and shrink $$\varepsilon$$. Dividing top and bottom by the top, the responsibility of centre 1 is $$1/(1 + e^{-(4 - 1)/2\varepsilon})$$, for $$\varepsilon = 1$$ that is $$1/(1 + e^{-1.5}) = 0.818$$:

| $$\varepsilon$$ | Responsibility of centre 1 | Responsibility of centre 2 |
| --- | --- | --- |
| 1 | 0.818 | 0.182 |
| 0.3 | 0.993 | 0.007 |
| 0.1 | 0.9999997 | 0.0000003 |

The smaller $$\varepsilon$$ is, the more the nearest centre takes. In the limit $$\varepsilon \to 0$$ it takes everything: $$r_{ik} = 1$$ for the nearest centre and 0 otherwise. The M-step mean becomes the plain mean of the assigned points. That is exactly [[k-Means Clustering|Lloyd's algorithm]].

So k-means is EM for a mixture of very small round components of equal size, with hard assignments. That explains its assumptions: it looks for round clusters of similar size because all components of this mixture have that shape. It also fits with the fact that $$J$$ never increases in k-means, just as EM never makes the likelihood smaller.

## In practice

- **Initialization.** EM finds a local maximum, so the start matters. A common choice is to run k-means first and use its clusters for the initial means, covariances and weights. Do this several times from different starts and keep the result with the highest likelihood.
- **Collapsing components.** If a component's mean lands on a single point and its variance shrinks toward zero, that point's density goes to infinity, because the peak of a Gaussian has height $$1/(\sqrt{2\pi}\,\sigma)$$: with $$\sigma = 0.01$$ it is already 39.9. The other components still cover the other points, so the likelihood goes to infinity too, and a maximum does not exist. Programs add a small constant to the diagonal of each covariance (or use a prior, i.e. [[MAP Estimation]]) to prevent this.
- **Covariance type.** A full $$d \times d$$ covariance per component has $$d(d+1)/2$$ parameters, which is 5,050 for $$d = 100$$. With few points these cannot be estimated reliably. Simpler choices have fewer parameters: a diagonal matrix has $$d$$ (long clusters, but only along the axes), a spherical one has 1 (round clusters), and a "tied" one is shared by all components.
- **Choosing K.** One more component can never make the best training likelihood smaller, since it can be given weight 0. So do not choose the $$K$$ with the highest training likelihood. Use the likelihood on held-out data ([[Train, Validation and Test Sets]]) or a score that charges for parameters, such as the Bayesian information criterion, $$\mathrm{BIC} = -2 \log \hat L + p \log n$$. Here $$\hat L$$ is the highest likelihood reached, $$n$$ the number of points and $$p$$ the number of free parameters. For $$K = 2$$ in one dimension $$p = 5$$: two means, two variances and one weight (the other is one minus it). Pick the $$K$$ with the lowest BIC.
- **Numerics.** In many dimensions the Gaussian densities are so small that the computer rounds them to 0; $$e^{-800}$$, for example, is stored as 0. Then the responsibilities are 0 divided by 0. So compute with logs: $$\log r_{ik} = \log \pi_k + \log \mathcal{N}(x_i \mid \mu_k, \Sigma_k) - \operatorname{LSE}_j(\cdot)$$. The last term is the log of the sum in the denominator, computed with the log-sum-exp trick of [[Numerical Stability]].

With full covariances the time of one iteration grows like $$nKd^2$$, because each point is multiplied by a $$d \times d$$ matrix for each component, plus $$Kd^3$$ to invert or factor these matrices. For k-means it is only $$nKd$$. In return you get soft assignments, long clusters, and a density that says how likely a new point is. The last one can be used to find unusual points (anomaly detection): a card payment with a very low density under a mixture fitted to normal payments deserves a check.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Two 1D components have $$\mu = (0, 4)$$ and $$\sigma = (1, 1)$$. Compute the responsibilities for the point $$x = 2$$ when $$\pi = (0.5, 0.5)$$, and again when $$\pi = (0.8, 0.2)$$.</summary>

The point is equally far from both means, so the two Gaussian densities are equal and cancel in the ratio. What is left are the mixing weights, which already add up to 1: $$(0.5, 0.5)$$ in the first case and $$(0.8, 0.2)$$ in the second.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can an EM iteration never decrease the log-likelihood?</summary>

The E-step sets $$q$$ to the exact posterior, so the lower bound $$\mathcal F$$ touches the log-likelihood at $$\theta^{\text{old}}$$. The M-step raises $$\mathcal F$$, and the log-likelihood at the new parameters is at least $$\mathcal F$$, because the gap is a KL divergence, which is never negative (see [Why EM never decreases the likelihood](#why-em-never-decreases-the-likelihood)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">During EM one component's mean sits on a single data point and its variance keeps shrinking, while the log-likelihood climbs toward infinity. Has EM found an excellent model?</summary>

No. The likelihood of a Gaussian mixture is unbounded: a component of variance tending to 0 on one point gives that point infinite density. This is a degenerate solution, not a good fit; prevent it by adding a small constant to each covariance's diagonal or by using a prior (MAP).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You fit mixtures with $$K = 1, \dots, 10$$ and keep the one with the highest training log-likelihood. What goes wrong, and what should you compare instead?</summary>

The training likelihood always grows with $$K$$, since a bigger mixture can do everything a smaller one can, so you will always pick $$K = 10$$. Compare held-out log-likelihood, or a penalized criterion such as $$\mathrm{BIC} = -2\log\hat L + p\log n$$, and pick the lowest BIC.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">For which choice of GMM parameters does EM become exactly k-means, and what does that tell you about when to prefer a full GMM?</summary>

Equal weights and covariances $$\varepsilon I$$ with $$\varepsilon \to 0$$: the responsibilities become a hard nearest-centre assignment and the M-step a plain mean. So k-means assumes round clusters of similar size; when clusters are elongated, tilted, of different spread, or overlap so that soft assignments matter, a GMM with full covariances fits better (see [k-means as a limit of EM](#k-means-as-a-limit-of-em)).

</details>

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): the chapters on EM algorithms (mixtures of Gaussians, the general EM and the ELBO).
- [Mathematics for Machine Learning](https://mml-book.github.io/), ch. 11 "Density Estimation with Gaussian Mixture Models".
- [CS228 notes](https://ermongroup.github.io/cs228-notes/): the learning-with-latent-variables notes on EM.
