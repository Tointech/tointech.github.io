---
title: Gaussian Distribution
updated: 2027-01-02
order: 4
tags: [probability]
aliases: [Gaussian, Normal Distribution]
---

> **Why it matters.** The bell curve is the usual model for random noise. It describes measurement errors. The starting weights of a neural network are often drawn from it, and image generators called diffusion models add this kind of noise to pictures and learn to remove it. It also explains why so many models are trained to make the *squared* error small.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]]<br>**Leads to:** [[Maximum Likelihood and MAP Estimation]] · [[Linear Regression]] · [[Gaussian Mixture Models and EM]] · [[Diffusion Models]] · [[Gaussian Processes]]
{: .nb-path}

## A bell from many small effects

Add up many small, independent random effects, and the distribution of the total looks more and more like a bell curve, whatever the individual effects look like. This fact is called the **central limit theorem**. The height of a person, for example, is the result of many genes and many influences during childhood, each with a small effect. That is why heights roughly follow a bell curve. The bell curve is also called the **Gaussian** or the **normal distribution**.

The bell is described by just two numbers: where its centre is (the mean $$\mu$$) and how wide it is (the standard deviation $$\sigma$$). About 99.7% of the probability lies within 3 standard deviations of the centre.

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
- **With ten dice the bell curve and the exact probabilities are hard to tell apart.** No single die has a bell shape. The adding produces it.
- **Totals in the middle can be reached in many ways, extreme totals in few.** Ten dice give a total of 10 in only one way, all ones, but a total of 35 in more than four million ways.

## The density and its two parameters

We write $$X \sim \mathcal{N}(\mu, \sigma^2)$$ for "$$X$$ follows the Gaussian with mean $$\mu$$ and variance $$\sigma^2$$". The sign $$\sim$$ is read "is distributed as", and $$\mathcal{N}$$ stands for "normal". Its density, with $$\exp(a)$$ meaning $$e^a$$, is

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left( -\frac{(x - \mu)^2}{2\sigma^2} \right).
$$

- The two numbers $$\mu$$ and $$\sigma^2$$ in the formula are the mean and the variance: $$\mathbb{E}[X] = \mu$$ and $$\operatorname{Var}(X) = \sigma^2$$.
- The exponent is a **squared distance** from the mean, measured in units of $$\sigma$$. Squaring makes the curve symmetric and smooth at the top, and the exponential makes it fall off very fast: at a distance of $$2\sigma$$ the exponent is $$-(2\sigma)^2/(2\sigma^2) = -2$$, so the density is $$e^{-2} \approx 0.14$$ of its value at the peak. At $$3\sigma$$ it is only $$e^{-4.5} \approx 0.011$$.
- **Standardizing:** subtract the mean and divide by $$\sigma$$. The result $$Z = (X - \mu)/\sigma$$ follows $$\mathcal{N}(0, 1)$$, the **standard normal** distribution. It is called the **z-score** and says how many σ a value lies from the mean. With $$\mu = 170$$ and $$\sigma = 10$$, the value 185 has z-score 1.5.
- **68–95–99.7 rule:** the probabilities of lying within 1, 2 or 3 standard deviations of the mean are the same for every Gaussian: $$P(\lvert Z \rvert \le 1) \approx 68.3\%$$, $$P(\lvert Z \rvert \le 2) \approx 95.4\%$$, $$P(\lvert Z \rvert \le 3) \approx 99.7\%$$.
- **Sums of independent Gaussians are Gaussian:** if $$X \sim \mathcal{N}(\mu_1, \sigma_1^2)$$ and $$Y \sim \mathcal{N}(\mu_2, \sigma_2^2)$$ are independent, then $$aX + bY \sim \mathcal{N}(a\mu_1 + b\mu_2,\ a^2\sigma_1^2 + b^2\sigma_2^2)$$. For example, $$\mathcal{N}(1, 9)$$ plus an independent $$\mathcal{N}(2, 16)$$ gives $$\mathcal{N}(3, 25)$$. The mean and variance follow from the rules in [[Expectation and Variance]]. What is special is that the result is again exactly Gaussian. For most distributions the sum has a different shape: two flat dice give a triangle.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gaussian" data-config='{"mu":0,"sigma":1}'></div>
<figcaption>Try it: move μ and the whole bell slides without changing shape. Double σ and the curve gets twice as wide and half as tall (peak 1/(σ√2π)), because the area must stay 1; the shaded bands from −1σ to +1σ and from −2σ to +2σ still hold about 68% and 95% of it (and the band up to ±3σ, which is not shaded, 99.7%).</figcaption>
</figure>

Be careful with the second number. $$\mathcal{N}(0, 4)$$ usually means variance 4 ($$\sigma = 2$$), but `torch.normal(mean, std)` and `np.random.normal(loc, scale)` take the standard deviation.

### Heights by hand

Suppose the heights of adults in some population follow a Gaussian with $$\mu = 170$$ cm and $$\sigma = 10$$ cm.

1. How many people are between 160 and 180 cm tall? That is the range $$\mu \pm 1\sigma$$, so $$P(160 \le X \le 180) \approx$$ **68.3%**.
2. How many are taller than 190 cm? 190 has z-score $$(190 - 170)/10 = 2$$. About 95.4% lie within $$2\sigma$$, so 4.6% lie outside. By symmetry, half of these are on the tall side: $$P(X > 190) = (1 - 0.954)/2 \approx$$ **2.3%** (more precisely 2.28%).
3. How many are within ±0.5 cm of 170? At the peak $$x = \mu$$ the exponential is $$e^0 = 1$$, so the density is $$p(170) = 1/(10\sqrt{2\pi}) \approx 0.0399$$ per cm. Times a width of 1 cm, that is about 4%.
4. How much does the average height of 25 random people vary? An average of $$n$$ independent values has variance $$\sigma^2/n$$, so it follows $$\mathcal{N}(170, 10^2/25)$$, with standard deviation $$10/5 = 2$$ cm. In 95% of cases it lies within $$2 \cdot 2 = 4$$ cm of 170, between 166 and 174 cm.

## What the normalizing constant does

The shape is all in the exponential. The factor in front makes the total area exactly 1. The area under the basic bell $$e^{-x^2/2}$$, with $$\mu = 0$$ and $$\sigma = 1$$, is $$\sqrt{2\pi} \approx 2.51$$, so we divide by it.

<details class="nb-more" markdown="1">
<summary markdown="span">Where √(2π) comes from</summary>

Call the area under the basic bell $$I = \int_{-\infty}^{\infty} e^{-x^2/2}\, dx$$. No formula built from the usual functions has $$e^{-x^2/2}$$ as its derivative, so we cannot integrate directly. Instead, compute $$I^2$$. It is the product of one integral over $$x$$ and the same integral over $$y$$, which is a double integral over the whole plane. Describe each point of the plane by its distance $$r$$ from the origin and its angle $$\theta$$ (polar coordinates), so $$x^2 + y^2 = r^2$$. A small patch then has area $$dx\,dy = r\,dr\,d\theta$$, because an arc at distance $$r$$ with angle $$d\theta$$ has length $$r\,d\theta$$. The extra factor $$r$$ makes the integral easy, since the derivative of $$-e^{-r^2/2}$$ is $$r\,e^{-r^2/2}$$:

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

Stretching the curve sideways by a factor $$\sigma$$ multiplies its area by $$\sigma$$, so the height must be divided by $$\sigma$$ to keep the area at 1. That is why a wider Gaussian is lower, as in the animation where you move σ.

**Why the constant matters in ML.** Some models predict their own uncertainty: for each input they output a mean $$\mu$$ and also a $$\sigma$$. They are trained by minimizing the negative log-density of the true value, so a true value with a high density gives a small loss. ([[Maximum Likelihood and MAP Estimation]] explains this choice of loss.) For a Gaussian it is

$$
-\log p(x) = \frac{(x - \mu)^2}{2\sigma^2} + \log \sigma + \tfrac12 \log 2\pi .
$$

Here $$\log$$ is the natural logarithm. The term $$\log \sigma$$ comes from the normalizing constant. Suppose the prediction is off by 2, so $$(x - \mu)^2 = 4$$ and the first term is $$4/(2\sigma^2)$$. The table compares three values of $$\sigma$$. The last term is always the same, so it is left out. For $$\sigma = 2$$ the numbers are $$4/8 = 0.5$$ and $$0.5 + \log 2 \approx 1.19$$:

| $$\sigma$$ | First term alone | First term $$+ \log \sigma$$ |
|---|---|---|
| 1 | 2.00 | 2.00 |
| 2 | 0.50 | 1.19 |
| 10 | 0.02 | 2.32 |

With the first term alone, the model could push its loss towards 0 by predicting a huge $$\sigma$$ for every point, that is, by always saying "I am very unsure". With $$\log \sigma$$, a large $$\sigma$$ costs something too, and the best value in the table is $$\sigma = 2$$, the size of the error.

This holds in general. The derivative of the loss with respect to $$\sigma$$ is $$-(x - \mu)^2/\sigma^3 + 1/\sigma$$. Setting it to zero gives $$\sigma^2 = (x - \mu)^2$$. If one $$\sigma$$ is used for many points, the best $$\sigma^2$$ is the average of their squared errors. The part of a VAE that rebuilds an input from its short code is often trained with this loss ([[Autoencoders and VAEs]]).

## The central limit theorem

There are two separate reasons why the bell curve is used so often. This section covers the first, which is about **sums**. The next section covers the second, which is about **assumptions**.

Roll 100 dice and add them up. Each die has mean 3.5 and variance $$35/12 \approx 2.92$$. Means always add, and variances add when the dice are independent ([[Expectation and Variance]]). So the total has mean $$100 \cdot 3.5 = 350$$, variance $$100 \cdot 2.92 = 292$$ and standard deviation $$\sqrt{292} \approx 17.1$$. These two numbers say where the totals are centred and how widely they spread, but not what shape their distribution has.

The **central limit theorem (CLT)** gives the shape: it is close to a Gaussian. So the 68–95–99.7 rule applies, and about 95% of the totals lie within $$2 \cdot 17.1$$ of 350, between about 316 and 384.

**The general statement.** Let $$X_1, \dots, X_n$$ be independent random variables that all have the same distribution, like $$n$$ rolls of one die. This distribution can have any shape, as long as its mean $$\mu$$ and variance $$\sigma^2$$ are finite numbers. Let $$S_n = X_1 + \dots + X_n$$ be their sum. It has mean $$n\mu$$ and standard deviation $$\sigma\sqrt{n}$$. Subtract the mean and divide by the standard deviation, as for a z-score:

$$
Z_n = \frac{S_n - n\mu}{\sigma \sqrt{n}} .
$$

As $$n$$ grows, the distribution of $$Z_n$$ approaches $$\mathcal{N}(0, 1)$$, whatever the distribution of each $$X_i$$.

Why a bell? Adding one more die moves every possible total up by 1, 2, 3, 4, 5 or 6 with equal probability. Each bar of the new chart is therefore an average of six neighbouring bars of the old one, and averaging neighbours smooths the shape. (Combining two distributions in this way is called a convolution.) Special features of the original distribution fade away. Its **skewness**, for example, a number that measures how lopsided it is, shrinks like $$1/\sqrt{n}$$: after 100 terms it is a tenth of what it was. Only the mean and the variance still matter, and the shape that remains is the Gaussian. Figure 1 shows it happening with dice.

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
<figcaption>Figure 1. The central limit theorem with dice. One die is flat, the sum of two is a triangle, and the sum of four is already close to the Gaussian with the same mean and variance (orange curve). Each die adds 3.5 to the mean and 35/12 ≈ 2.92 to the variance.</figcaption>
</figure>

Two examples from ML are sums of this kind. The gradient of a mini-batch is an average of many gradients, one per example, so its random error is roughly Gaussian. And a neuron with many inputs and random starting weights computes the sum $$\sum_i w_i x_i$$, which is also close to Gaussian.

The theorem has conditions. The terms must be independent, or nearly so, and their variance must be finite. Not everything is Gaussian. Some data are **heavy-tailed**: extreme values are much more common than the 99.7% rule suggests. Incomes are an example, because a few people earn hundreds of times the average. The sizes of gradients during training are another. For such data the sum approaches the bell only slowly, or not at all. The squared error is also a risky loss for them, because one value that is 100 times further away counts 10,000 times as much.

## The Gaussian has maximum entropy

The second reason is about assumptions. Suppose you know only the centre and the spread of a quantity. Many distributions have that centre and spread, and each of them claims something more, for example "values above 10 never happen". Which one claims the least beyond what you know? It is the one that leaves you most uncertain about the value, and that is the Gaussian.

<details class="nb-more" markdown="1">
<summary markdown="span">The argument with KL divergence</summary>

This argument uses two ideas from the next chapter. **Entropy** measures uncertainty: it is the average of $$-\log p(X)$$, which is large when the values that occur are unlikely ([[Entropy]]). "Most uncertain" means the largest entropy. The **KL divergence** $$\mathrm{KL}(p \,\Vert\, g)$$ measures how much a distribution $$g$$ differs from $$p$$. It is the average of $$\log p(X) - \log g(X)$$ when $$X$$ is drawn from $$p$$, and it is never negative ([[Cross-Entropy and KL Divergence]]). Let $$p$$ be any density with mean $$\mu$$ and variance $$\sigma^2$$, and let $$g$$ be the density of $$\mathcal{N}(\mu, \sigma^2)$$. Then

$$
0 \le \mathrm{KL}(p \,\Vert\, g) = \int p \log p \, dx - \int p \log g \, dx = -h(p) + \mathbb{E}_p[-\log g(X)] ,
$$

where $$h(p) = -\int p \log p\, dx$$ is the entropy of a density, and $$\mathbb{E}_p$$ is the average when $$X$$ is drawn from $$p$$. Now use the formula for $$-\log g$$ from the section on the normalizing constant. The expectation of $$(X - \mu)^2$$ is the variance $$\sigma^2$$, so the first term becomes $$\tfrac12$$, and $$\tfrac12 = \tfrac12 \log e$$:

$$
\mathbb{E}_p[-\log g(X)] = \frac{\mathbb{E}_p[(X - \mu)^2]}{2\sigma^2} + \tfrac12 \log(2\pi\sigma^2) = \tfrac12 + \tfrac12 \log(2\pi\sigma^2) = \tfrac12 \log(2\pi e \sigma^2) .
$$

This depends only on the variance, so it is the same for $$p$$ and for $$g$$ itself, where it equals $$h(g)$$. Therefore $$h(p) \le h(g) = \tfrac12 \log(2\pi e\sigma^2)$$, with equality only when $$p = g$$. So if all you know about some noise is its mean and its variance, the Gaussian is the model that assumes the least. Since Gaussian noise leads to the squared error (next section), this is one reason to use that loss.

</details>

## Why squared error comes from Gaussians

Suppose a model $$f$$ predicts a number $$y$$ from an input $$\mathbf{x}$$, and each observation is the prediction plus Gaussian noise $$\varepsilon$$ (epsilon): $$y = f(\mathbf{x}) + \varepsilon$$ with $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$. Then $$y$$ follows a Gaussian with mean $$f(\mathbf{x})$$ and variance $$\sigma^2$$. We look for the $$f$$ that gives the observed $$y$$ the highest density. This is called maximizing the **likelihood**. The logarithm grows with its input, so the highest density is also the smallest negative log-density. For one observation that is

$$
-\log p(y \mid \mathbf{x}) = \frac{(y - f(\mathbf{x}))^2}{2\sigma^2} + \tfrac12 \log(2\pi\sigma^2).
$$

The second term does not depend on $$f$$. Only the squared error $$(y - f(\mathbf{x}))^2$$ in the first term does, so maximizing the likelihood is the same as minimizing the squared error. This is the loss that [[Linear Regression]] uses. [[Maximum Likelihood and MAP Estimation]] does the calculation for many observations, including the estimate of $$\sigma$$.

## The multivariate Gaussian

A Gaussian can also describe several numbers at once, such as the length and the weight of an animal. For two numbers, draw them as a point in the plane and the density as the height above that point. It looks like a hill.

If the two numbers are independent, the height is the product of two bell curves, one along each axis. The hill is then oval, longer along the axis with the larger variance. If the two numbers are related, for example because long animals are usually heavier, the oval lies at an angle to the axes. Every Gaussian in several dimensions, called a **multivariate Gaussian**, is such a hill, turned by some angle.

Two things describe the hill: where its top is (the mean vector $$\boldsymbol\mu$$), and how far it spreads in each direction (the covariance matrix $$\Sigma$$ from [[Expectation and Variance]]). For a vector $$\mathbf{x} \in \mathbb{R}^d$$ the density is

$$
p(\mathbf{x}) = \frac{1}{\sqrt{(2\pi)^d \det \Sigma}} \exp\!\left( -\tfrac12 (\mathbf{x} - \boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol\mu) \right).
$$

It has the same two parts as the one-dimensional formula:

- The exponent is again a squared distance from the mean. In one dimension we divided $$(x - \mu)^2$$ by $$\sigma^2$$; here the inverse matrix $$\Sigma^{-1}$$ does that job. For $$d = 1$$, $$\Sigma^{-1}$$ is just $$1/\sigma^2$$ and we get the old formula back.
- The factor in front again makes the total equal to 1, with the determinant $$\det \Sigma$$ in place of $$\sigma^2$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Building the formula in two steps</summary>

**Independent coordinates.** If the $$x_i$$ are independent with variances $$\sigma_i^2$$, the joint density is the product of $$d$$ one-dimensional bells. The exponents add to $$-\tfrac12 \sum_i (x_i - \mu_i)^2/\sigma_i^2$$, and the factors in front multiply to 1 divided by $$\prod_i \sigma_i \sqrt{2\pi}$$. ($$\operatorname{diag}$$ below means a matrix with these numbers on the diagonal and zeros elsewhere. Its determinant is the product of the $$\sigma_i^2$$, and its inverse has $$1/\sigma_i^2$$ on the diagonal.) That is exactly the formula above with a diagonal $$\Sigma = \operatorname{diag}(\sigma_1^2, \dots, \sigma_d^2)$$.

**Any covariance is a rotated diagonal one.** A covariance matrix is symmetric positive semi-definite (see [[Expectation and Variance]]), so it has an eigendecomposition $$\Sigma = U \Lambda U^\top$$ (see [[Eigenvalues and Eigenvectors]]). The columns of $$U$$ are the eigenvectors $$\mathbf{u}_i$$, which have length 1 and are perpendicular to each other, and $$\Lambda$$ is the diagonal matrix of the eigenvalues $$\lambda_i \ge 0$$. Assume that $$\Sigma$$ has an inverse, which means that all $$\lambda_i > 0$$. Now use the eigenvectors as new axes. The coordinate of $$\mathbf{x}$$ along the $$i$$-th axis, measured from the centre, is $$y_i = \mathbf{u}_i^\top (\mathbf{x} - \boldsymbol\mu)$$. Since $$\Sigma^{-1} = U \Lambda^{-1} U^\top$$,

$$
(\mathbf{x} - \boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol\mu) = \mathbf{y}^\top \Lambda^{-1} \mathbf{y} = \sum_{i=1}^{d} \frac{y_i^2}{\lambda_i} .
$$

In these coordinates the Gaussian is a product of independent 1D Gaussians with variances $$\lambda_i$$. So every multivariate Gaussian is one with independent coordinates, turned by the rotation $$U$$.

</details>

Three things to read off the picture of the hill:

- **Contours are ellipses.** A contour is a line of equal height. Its axes point along the [[Eigenvalues and Eigenvectors|eigenvectors]] $$\mathbf{u}_i$$ of $$\Sigma$$, and its half-width along $$\mathbf{u}_i$$ is $$r\sqrt{\lambda_i}$$, where $$\lambda_i$$ is the eigenvalue and $$r$$ says which contour it is (1 for the inner one in Figure 2, 2 for the outer one). In formulas, with $$y_i$$ the coordinate along $$\mathbf{u}_i$$ measured from the centre, the contour is $$\sum_i y_i^2 / \lambda_i = r^2$$.
- **The factor in front measures the size of the base.** $$\lambda_i$$ is the variance along $$\mathbf{u}_i$$, and $$\det \Sigma = \prod_i \lambda_i$$. So $$\sqrt{\det \Sigma} = \prod_i \sqrt{\lambda_i}$$ is the product of the standard deviations along the axes. A hill with a wider base must be lower, just as in one dimension, where we divide by $$\sigma$$.
- **The exponent is a distance.** $$\sqrt{(\mathbf{x} - \boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol\mu)}$$ is the **Mahalanobis distance**: the ordinary (Euclidean) distance after dividing each coordinate $$y_i$$ by its standard deviation $$\sqrt{\lambda_i}$$. It is the z-score for several dimensions. A step of length 1 counts as only $$1/\sqrt{3} \approx 0.58$$ in a direction with variance 3, and as 1 in a direction with variance 1 (Figure 2).

**Drawing samples (the reparameterization).** In one dimension, you get a sample of $$\mathcal{N}(\mu, \sigma^2)$$ by drawing $$z$$ from $$\mathcal{N}(0, 1)$$ and computing $$\mu + \sigma z$$: stretch, then shift. In several dimensions, a matrix $$L$$ does the stretching:

1. Find a matrix $$L$$ with $$\Sigma = L L^\top$$. It plays the role of $$\sigma$$, the square root of the variance. A standard method is the Cholesky decomposition, which finds an $$L$$ with zeros above the diagonal. For $$\Sigma = \begin{pmatrix} 4 & 2 \\ 2 & 5 \end{pmatrix}$$ it gives $$L = \begin{pmatrix} 2 & 0 \\ 1 & 2 \end{pmatrix}$$.
2. Draw $$\mathbf{z} \sim \mathcal{N}(\mathbf{0}, I)$$, where $$I$$ is the identity matrix. That means $$d$$ independent numbers from $$\mathcal{N}(0, 1)$$.
3. Set $$\mathbf{x} = \boldsymbol\mu + L\mathbf{z}$$.

The result has the right covariance. The distance from the mean is $$L\mathbf{z}$$, and $$\mathbb{E}[\mathbf{z}\mathbf{z}^\top] = I$$, so $$\mathbb{E}[L\mathbf{z}\mathbf{z}^\top L^\top] = L I L^\top = \Sigma$$.

This way of writing a sample, as a fixed function of the parameters plus separate noise, is used in two models taught later. In a [[Autoencoders and VAEs|VAE]], a network computes $$\mu$$ and $$\sigma$$, and then a sample is drawn. To train the network, we need the derivative of the sample with respect to $$\mu$$ and $$\sigma$$. A random draw has no derivative, but $$\mu + \sigma z$$ with a fixed $$z$$ has: 1 for $$\mu$$ and $$z$$ for $$\sigma$$. [[Diffusion Models]] use the same form to add noise to a training example, and then learn to predict the noise $$z$$. There, $$\mu$$ and $$\sigma$$ are usually fixed in advance and not learned, so this step needs no derivative.

**Marginals and conditionals stay Gaussian.** If you look at only some of the coordinates, they are again Gaussian: keep the matching entries of $$\boldsymbol\mu$$ and $$\Sigma$$. And if you learn the values of some coordinates, the remaining ones are still Gaussian, with a new mean and variance.

For example, let $$X_1$$ be a student's maths score and $$X_2$$ the physics score. Both have mean 60 and variance 100, and their covariance is 50. You learn that a student scored 80 in maths. What do you now expect in physics?

- The covariance divided by the variance of the maths score, $$50/100 = 0.5$$, says how many points physics rises on average for each extra point in maths. The student is 20 points above the maths average, so the best guess rises from 60 to $$60 + \frac{50}{100}(80 - 60) = 70$$.
- The variance falls from 100 to $$100 - \frac{50^2}{100} = 75$$, because the maths score explains part of the differences in physics.

In general, write $$\Sigma_{11}$$ and $$\Sigma_{22}$$ for the two variances and $$\Sigma_{12}$$ for the covariance. Knowing $$X_1 = a$$ gives

$$
X_2 \mid X_1 = a \;\sim\; \mathcal{N}\!\left( \mu_2 + \frac{\Sigma_{12}}{\Sigma_{11}} (a - \mu_1),\; \Sigma_{22} - \frac{\Sigma_{12}^2}{\Sigma_{11}} \right).
$$

As a function of $$a$$, the mean is a straight line with slope $$\Sigma_{12}/\Sigma_{11}$$, the same slope that [[Linear Regression]] finds. The variance shrinks by an amount that does not depend on $$a$$. Because everything stays Gaussian, such updates need only these short formulas and no numerical integration. Two methods are built on this: Kalman filters, which track a moving object from noisy measurements, and [[Gaussian Processes]], which predict a whole curve with its uncertainty.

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
<figcaption>Figure 2. A 2D Gaussian with mean 0 and Σ = [[2, 1], [1, 2]]. Its contours are ellipses along the eigenvectors of Σ: half-width √3 along (1, 1) (eigenvalue 3) and 1 along (1, −1) (eigenvalue 1). A and B are equally far from the centre in Euclidean distance (√2), but A lies along the long axis. Its Mahalanobis distance is √2/√3 ≈ 0.82, against √2/1 ≈ 1.41 for B, so the density at A is about twice the density at B.</figcaption>
</figure>

### A 2D Gaussian by hand

<details class="nb-more" markdown="1">
<summary markdown="span">Try it by hand: how far from the centre are the points of Figure 2?</summary>

Take the Gaussian of Figure 2: mean $$\mathbf{0}$$, covariance $$\Sigma = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$$: each coordinate has variance 2, and they are positively correlated. The correlation, the covariance divided by the two standard deviations, is $$1/(\sqrt{2} \cdot \sqrt{2}) = 1/2$$.

1. Eigenvectors: $$\Sigma (1, 1)^\top = (3, 3)^\top$$ and $$\Sigma (1, -1)^\top = (1, -1)^\top$$, so $$\lambda = 3$$ along $$(1, 1)$$ and $$\lambda = 1$$ along $$(1, -1)$$. Check: $$\det \Sigma = 4 - 1 = 3 = 3 \cdot 1$$.
2. Inverse: $$\Sigma^{-1} = \tfrac13 \begin{pmatrix} 2 & -1 \\ -1 & 2 \end{pmatrix}$$, where the 3 is the determinant.
3. Put each point into $$\mathbf{x}^\top \Sigma^{-1} \mathbf{x}$$ and take the square root. Point $$A = (1, 1)$$: $$A^\top \Sigma^{-1} A = \tfrac13 (2 - 1 - 1 + 2) = \tfrac23$$, Mahalanobis distance $$\approx 0.82$$. Point $$B = (1, -1)$$: $$\tfrac13 (2 + 1 + 1 + 2) = 2$$, distance $$\approx 1.41$$.
4. Densities: call the squared distance from step 3 $$q$$, so $$q = \tfrac23$$ for $$A$$ and $$q = 2$$ for $$B$$. With $$d = 2$$ and $$\det \Sigma = 3$$, the density is $$p(\mathbf{x}) = e^{-q/2} / (2\pi\sqrt{3})$$. So $$p(A) \approx 0.0658$$ and $$p(B) \approx 0.0338$$, a ratio of $$e^{2/3} \approx 1.95$$. The Euclidean distance is the same, but the density at $$A$$ is twice as high, because $$A$$ lies in the direction in which the data vary most.
5. Conditioning, with the rule from the exam example: if we learn $$X_1 = 2$$, then $$X_2 \mid X_1 = 2 \sim \mathcal{N}\big(\tfrac12 \cdot 2,\ 2 - \tfrac12\big) = \mathcal{N}(1, 1.5)$$. The correlation moves our guess for $$X_2$$ from 0 to 1 and shrinks its variance from 2 to 1.5.

</details>

### Checking the rules on real measurements

How well do real data follow these rules? For Figure 3, the mean and the (co)variance of penguin measurements were computed, and the Gaussian with these values was compared with the data by counting. In two dimensions, a Gaussian has the fraction $$1 - e^{-r^2/2}$$ of its points inside Mahalanobis distance $$r$$: 39%, 86% and 99% for $$r = 1, 2, 3$$. This is less than 68%, 95% and 99.7% in one dimension, because a point can be far away in either of two directions.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-distribution-penguins.png" alt="Three panels. a: histogram of flipper lengths of 151 Adelie penguins with a fitted Gaussian of mean 190.0 mm and standard deviation 6.5 mm, and shaded one, two and three sigma bands; 70.9%, 96.0% and 99.3% of the birds fall inside them. b: Q-Q plot of standardized flipper lengths against Gaussian quantiles; the Adelie points lie on the diagonal, while the 342 penguins of all three species form an S-shape off it. c: scatter of bill length against bill depth for the Adelie penguins with the ellipses of a fitted 2D Gaussian at Mahalanobis distance 1, 2 and 3, containing 36%, 88% and 99% of the birds." loading="lazy">
<figcaption>Figure 3. Do real measurements follow the bell? (a) The flipper lengths of one penguin species do: 71%, 96% and 99% of the birds lie within 1, 2 and 3 σ. (b) Each dot compares a measured length with the one a Gaussian would predict for the same rank, so Gaussian data lie on the diagonal. One species does; three species mixed together do not. (c) In two dimensions the ellipses hold about the expected share of birds. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Gaussians across ML

- [[Gaussian Mixture Models and EM]] model data as a weighted sum of several Gaussians.
- [[Autoencoders and VAEs]] describe each input by a short hidden vector $$\mathbf{z}$$. They assume that $$\mathbf{z}$$ follows a Gaussian, and they draw it as $$\mathbf{z} = \boldsymbol\mu + \sigma \boldsymbol\varepsilon$$ with $$\boldsymbol\varepsilon$$ from a standard normal, as in the section above.
- [[Diffusion Models]] add Gaussian noise step by step and learn to remove it.
- [[Initialization and Normalization]]: weights are often initialized from $$\mathcal{N}(0, \sigma^2)$$ with $$\sigma^2 \propto 1/\text{fan-in}$$: the more inputs a neuron has, the smaller its starting weights.
- [[Maximum Likelihood and MAP Estimation|MAP estimation]]: assuming beforehand that the weights follow a Gaussian around 0 leads to L2 regularization, a penalty on large weights that is closely related to weight decay.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A battery's lifetime is $$\mathcal{N}(500, 20^2)$$ hours. About what fraction last between 480 and 520 hours, and what fraction die before 460 hours?</summary>

480 to 520 is $$\mu \pm 1\sigma$$: about 68%. 460 hours has z-score $$(460 - 500)/20 = -2$$. About 95.4% lie within $$2\sigma$$, and by symmetry half of the rest lies below: $$P(Z < -2) = (1 - 0.954)/2 \approx 2.3\%$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$X \sim \mathcal{N}(1, 4)$$ and $$Y \sim \mathcal{N}(2, 9)$$ are independent. What is the distribution of $$X - Y$$?</summary>

$$\mathcal{N}(1 - 2,\ 4 + 9) = \mathcal{N}(-1, 13)$$. Use the rule for $$aX + bY$$ with $$a = 1$$ and $$b = -1$$. The result is again exactly Gaussian. The means subtract, but the variances add, because $$b^2 = (-1)^2 = 1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You want samples from $$\mathcal{N}(0, 4)$$ and write `torch.normal(0.0, 4.0, size=(1000,))`. What spread do you actually get?</summary>

`torch.normal` takes the standard deviation, so you get standard deviation 4, variance 16: four times the variance you wanted. $$\mathcal{N}(0, 4)$$ means variance 4, so the call should use 2.0.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model predicts both a mean $$\mu$$ and a standard deviation $$\sigma$$ and is trained with the Gaussian negative log-likelihood. Why must the $$\log \sigma$$ term stay in the loss?</summary>

Without it the loss is only $$(y - \mu)^2 / (2\sigma^2)$$, which the model can push towards 0 by making $$\sigma$$ huge, however wrong its $$\mu$$ is. The $$\log \sigma$$ term, which comes from the normalizing constant, penalizes large $$\sigma$$, and the balance gives $$\sigma^2$$ equal to the squared error (see [What the normalizing constant does](#what-the-normalizing-constant-does)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$(X_1, X_2)$$ is Gaussian with mean $$\mathbf{0}$$ and covariance $$\begin{pmatrix} 4 & 2 \\ 2 & 3 \end{pmatrix}$$. What is the distribution of $$X_2$$ once you learn $$X_1 = 2$$?</summary>

Here $$\Sigma_{11} = 4$$, $$\Sigma_{12} = 2$$ and $$\Sigma_{22} = 3$$. The rule for conditionals gives $$\mathcal{N}\big(\tfrac{2}{4} \cdot 2,\ 3 - \tfrac{2^2}{4}\big) = \mathcal{N}(1, 2)$$. The correlation moves the best guess from 0 to 1, and the variance shrinks from 3 to 2, by an amount that does not depend on the observed value.

</details>

## Learn more

- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the part on the normal distribution (and the central limit theorem).
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 6, section 6.5 (Gaussian Distribution) — marginals, conditionals, sums and linear transformations.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.9.3 (Gaussian Distribution).
- [CS229](https://cs229.stanford.edu/main_notes.pdf): the main lecture notes, the probabilistic interpretation of least squares (chapter 1) and Gaussian discriminant analysis.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Figure 3: all the numbers.** Fitting Gaussians to real measurements. (a) Flipper lengths of 151 Adelie penguins with the fitted N(190.0, 6.5²). The ±1σ, ±2σ and ±3σ bands hold 70.9%, 96.0% and 99.3% of the birds, close to 68.3%, 95.4% and 99.7%.

(b) A Q-Q plot sorts the z-scores and plots them against the values that a Gaussian sample of the same size would have at the same ranks (its quantiles): Gaussian data lie on the diagonal. One species does (the steps come from lengths recorded in whole millimetres). Pooling all three species, 342 birds, gives an S-shape with short tails: a mixture of three bells is not a bell.

(c) The 2D Gaussian fitted to Adelie bill length and depth (correlation 0.39). Its ellipses at Mahalanobis distance 1, 2 and 3 contain 36%, 88% and 99% of the birds, against 39%, 86% and 99% for an exact Gaussian. Within one well-defined group the Gaussian is a good description; across groups it is not.

</div>
