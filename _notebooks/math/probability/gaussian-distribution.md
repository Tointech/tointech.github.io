---
title: Gaussian Distribution
status: leaf
updated: 2026-12-05
order: 4
tags: [probability]
aliases: [Gaussian, Normal Distribution]
---
> **Why it matters.** The bell curve is the default model of noise: measurement error, the spread of features, the initial weights of a network, the noise added in diffusion models. Assuming Gaussian noise is also the hidden reason the squared-error loss is everywhere.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]]<br>**Leads to:** [[Maximum Likelihood Estimation]] · [[Linear Regression]] · [[Gaussian Mixture Models and EM]] · [[Diffusion Models]]
{: .nb-path}

## Intuition
Add up many small, independent random effects and the total tends to look like a bell curve, whatever the individual effects look like (the **central limit theorem**). Heights, test scores and sensor noise are sums of many small causes, so they come out roughly Gaussian.

The bell is described by just two numbers: where its centre is (the mean $$\mu$$) and how wide it is (the standard deviation $$\sigma$$). Nearly all the mass sits within 3 standard deviations of the centre.

## The idea
The density of $$X \sim \mathcal{N}(\mu, \sigma^2)$$ is

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left( -\frac{(x - \mu)^2}{2\sigma^2} \right).
$$

- $$\mathbb{E}[X] = \mu$$ and $$\operatorname{Var}(X) = \sigma^2$$.
- The exponent is a **squared distance** from the mean, measured in units of $$\sigma$$. The front factor just makes the area equal 1; the peak height is $$1/(\sigma\sqrt{2\pi})$$.
- **Standardizing:** $$Z = (X - \mu)/\sigma$$ is standard normal $$\mathcal{N}(0, 1)$$. The **z-score** says "how many σ from the mean".
- **68–95–99.7 rule:** $$P(\lvert Z \rvert \le 1) \approx 68.3\%$$, $$P(\lvert Z \rvert \le 2) \approx 95.4\%$$, $$P(\lvert Z \rvert \le 3) \approx 99.7\%$$.
- **Closed under sums and scaling:** if $$X \sim \mathcal{N}(\mu_1, \sigma_1^2)$$ and $$Y \sim \mathcal{N}(\mu_2, \sigma_2^2)$$ are independent, then $$aX + bY \sim \mathcal{N}(a\mu_1 + b\mu_2,\ a^2\sigma_1^2 + b^2\sigma_2^2)$$.

<figure class="nb-fig">
<svg viewBox="0 0 520 285" width="520" role="img" aria-label="Bell curve with the bands within 1, 2 and 3 standard deviations covering 68, 95 and 99.7 percent">
<path class="fm" d="M74,200 L74,198.2 L77.1,197.9 L80.3,197.6 L83.4,197.2 L86.5,196.8 L89.6,196.3 L92.8,195.8 L95.9,195.2 L99,194.5 L102.1,193.8 L105.3,192.9 L108.4,192 L111.5,190.9 L114.6,189.8 L117.8,188.5 L120.9,187.1 L124,185.6 L127.1,183.9 L130.3,182.1 L133.4,180.2 L136.5,178 L139.6,175.7 L142.8,173.3 L145.9,170.7 L149,167.8 L152.2,164.9 L155.3,161.7 L158.4,158.3 L161.5,154.8 L164.7,151.1 L167.8,147.2 L170.9,143.2 L174,139 L177.2,134.6 L180.3,130.2 L183.4,125.6 L186.5,120.9 L189.7,116.1 L192.8,111.3 L195.9,106.5 L199,101.6 L202.2,96.7 L205.3,91.9 L208.4,87.1 L211.5,82.4 L214.7,77.8 L217.8,73.4 L220.9,69.2 L224.1,65.1 L227.2,61.3 L230.3,57.7 L233.4,54.4 L236.6,51.4 L239.7,48.8 L242.8,46.4 L245.9,44.5 L249.1,42.9 L252.2,41.7 L255.3,40.9 L258.4,40.5 L261.6,40.5 L264.7,40.9 L267.8,41.7 L270.9,42.9 L274.1,44.5 L277.2,46.4 L280.3,48.8 L283.4,51.4 L286.6,54.4 L289.7,57.7 L292.8,61.3 L295.9,65.1 L299.1,69.2 L302.2,73.4 L305.3,77.8 L308.5,82.4 L311.6,87.1 L314.7,91.9 L317.8,96.7 L321,101.6 L324.1,106.5 L327.2,111.3 L330.3,116.1 L333.5,120.9 L336.6,125.6 L339.7,130.2 L342.8,134.6 L346,139 L349.1,143.2 L352.2,147.2 L355.3,151.1 L358.5,154.8 L361.6,158.3 L364.7,161.7 L367.8,164.9 L371,167.8 L374.1,170.7 L377.2,173.3 L380.4,175.7 L383.5,178 L386.6,180.2 L389.7,182.1 L392.9,183.9 L396,185.6 L399.1,187.1 L402.2,188.5 L405.4,189.8 L408.5,190.9 L411.6,192 L414.7,192.9 L417.9,193.8 L421,194.5 L424.1,195.2 L427.2,195.8 L430.4,196.3 L433.5,196.8 L436.6,197.2 L439.7,197.6 L442.9,197.9 L446,198.2 L446,200 Z"/>
<path class="fm" d="M136,200 L136,178.4 L139.1,176.1 L142.3,173.7 L145.4,171.1 L148.6,168.3 L151.7,165.3 L154.8,162.1 L158,158.8 L161.1,155.3 L164.3,151.6 L167.4,147.7 L170.5,143.7 L173.7,139.5 L176.8,135.1 L179.9,130.7 L183.1,126.1 L186.2,121.4 L189.4,116.6 L192.5,111.8 L195.6,106.9 L198.8,102 L201.9,97.1 L205.1,92.2 L208.2,87.4 L211.3,82.7 L214.5,78.1 L217.6,73.7 L220.8,69.4 L223.9,65.3 L227,61.5 L230.2,57.9 L233.3,54.5 L236.5,51.5 L239.6,48.8 L242.7,46.5 L245.9,44.5 L249,42.9 L252.2,41.7 L255.3,40.9 L258.4,40.5 L261.6,40.5 L264.7,40.9 L267.8,41.7 L271,42.9 L274.1,44.5 L277.3,46.5 L280.4,48.8 L283.5,51.5 L286.7,54.5 L289.8,57.9 L293,61.5 L296.1,65.3 L299.2,69.4 L302.4,73.7 L305.5,78.1 L308.7,82.7 L311.8,87.4 L314.9,92.2 L318.1,97.1 L321.2,102 L324.4,106.9 L327.5,111.8 L330.6,116.6 L333.8,121.4 L336.9,126.1 L340.1,130.7 L343.2,135.1 L346.3,139.5 L349.5,143.7 L352.6,147.7 L355.7,151.6 L358.9,155.3 L362,158.8 L365.2,162.1 L368.3,165.3 L371.4,168.3 L374.6,171.1 L377.7,173.7 L380.9,176.1 L384,178.4 L384,200 Z"/>
<path class="fm" d="M198,200 L198,103.2 L201.2,98.3 L204.4,93.3 L207.5,88.4 L210.7,83.6 L213.9,79 L217.1,74.4 L220.3,70.1 L223.4,65.9 L226.6,62 L229.8,58.3 L233,54.9 L236.2,51.8 L239.3,49 L242.5,46.6 L245.7,44.6 L248.9,43 L252.1,41.7 L255.2,40.9 L258.4,40.5 L261.6,40.5 L264.8,40.9 L267.9,41.7 L271.1,43 L274.3,44.6 L277.5,46.6 L280.7,49 L283.8,51.8 L287,54.9 L290.2,58.3 L293.4,62 L296.6,65.9 L299.7,70.1 L302.9,74.4 L306.1,79 L309.3,83.6 L312.5,88.4 L315.6,93.3 L318.8,98.3 L322,103.2 L322,200 Z"/>
<path class="c1 thick" d="M18.2,199.9 L22.3,199.9 L26.3,199.9 L30.4,199.8 L34.5,199.8 L38.5,199.7 L42.6,199.7 L46.6,199.6 L50.7,199.5 L54.8,199.3 L58.8,199.2 L62.9,199 L67,198.7 L71,198.5 L75.1,198.1 L79.2,197.7 L83.2,197.3 L87.3,196.7 L91.3,196.1 L95.4,195.3 L99.5,194.4 L103.5,193.4 L107.6,192.2 L111.7,190.9 L115.7,189.4 L119.8,187.6 L123.9,185.7 L127.9,183.5 L132,181.1 L136.1,178.4 L140.1,175.4 L144.2,172.1 L148.2,168.6 L152.3,164.7 L156.4,160.5 L160.4,156 L164.5,151.3 L168.6,146.2 L172.6,140.9 L176.7,135.3 L180.8,129.5 L184.8,123.5 L188.9,117.3 L192.9,111.1 L197,104.8 L201.1,98.4 L205.1,92.1 L209.2,85.9 L213.3,79.9 L217.3,74.1 L221.4,68.5 L225.5,63.4 L229.5,58.6 L233.6,54.3 L237.6,50.5 L241.7,47.2 L245.8,44.6 L249.8,42.6 L253.9,41.2 L258,40.5 L262,40.5 L266.1,41.2 L270.2,42.6 L274.2,44.6 L278.3,47.2 L282.4,50.5 L286.4,54.3 L290.5,58.6 L294.5,63.4 L298.6,68.5 L302.7,74.1 L306.7,79.9 L310.8,85.9 L314.9,92.1 L318.9,98.4 L323,104.8 L327.1,111.1 L331.1,117.3 L335.2,123.5 L339.2,129.5 L343.3,135.3 L347.4,140.9 L351.4,146.2 L355.5,151.3 L359.6,156 L363.6,160.5 L367.7,164.7 L371.8,168.6 L375.8,172.1 L379.9,175.4 L383.9,178.4 L388,181.1 L392.1,183.5 L396.1,185.7 L400.2,187.6 L404.3,189.4 L408.3,190.9 L412.4,192.2 L416.5,193.4 L420.5,194.4 L424.6,195.3 L428.7,196.1 L432.7,196.7 L436.8,197.3 L440.8,197.7 L444.9,198.1 L449,198.5 L453,198.7 L457.1,199 L461.2,199.2 L465.2,199.3 L469.3,199.5 L473.4,199.6 L477.4,199.7 L481.5,199.7 L485.5,199.8 L489.6,199.8 L493.7,199.9 L497.7,199.9 L501.8,199.9"/>
<line class="ax" x1="12" y1="200" x2="508" y2="200"/>
<line class="ax" x1="74" y1="200" x2="74" y2="204"/>
<text class="ts tc" x="74" y="217">μ−3σ</text>
<line class="ax" x1="136" y1="200" x2="136" y2="204"/>
<text class="ts tc" x="136" y="217">μ−2σ</text>
<line class="ax" x1="198" y1="200" x2="198" y2="204"/>
<text class="ts tc" x="198" y="217">μ−σ</text>
<line class="ax" x1="260" y1="200" x2="260" y2="204"/>
<text class="ts tc" x="260" y="217">μ</text>
<line class="ax" x1="322" y1="200" x2="322" y2="204"/>
<text class="ts tc" x="322" y="217">μ+σ</text>
<line class="ax" x1="384" y1="200" x2="384" y2="204"/>
<text class="ts tc" x="384" y="217">μ+2σ</text>
<line class="ax" x1="446" y1="200" x2="446" y2="204"/>
<text class="ts tc" x="446" y="217">μ+3σ</text>
<line class="cm" x1="198" y1="236" x2="322" y2="236"/>
<line class="cm" x1="198" y1="232" x2="198" y2="240"/>
<line class="cm" x1="322" y1="232" x2="322" y2="240"/>
<rect class="fb" x="238" y="227" width="44" height="16"/>
<text class="ts tc" x="260" y="240">68.3%</text>
<line class="cm" x1="136" y1="256" x2="384" y2="256"/>
<line class="cm" x1="136" y1="252" x2="136" y2="260"/>
<line class="cm" x1="384" y1="252" x2="384" y2="260"/>
<rect class="fb" x="238" y="247" width="44" height="16"/>
<text class="ts tc" x="260" y="260">95.4%</text>
<line class="cm" x1="74" y1="276" x2="446" y2="276"/>
<line class="cm" x1="74" y1="272" x2="74" y2="280"/>
<line class="cm" x1="446" y1="272" x2="446" y2="280"/>
<rect class="fb" x="238" y="267" width="44" height="16"/>
<text class="ts tc" x="260" y="280">99.7%</text>
<text class="ts" x="282.6" y="42.4">peak 1/(σ√(2π))</text>
</svg>
<figcaption>Figure 1. The normal density with its 1σ, 2σ and 3σ bands (darker = closer to the mean). They contain about 68.3%, 95.4% and 99.7% of the probability.</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="gaussian" data-config='{"mu":0,"sigma":1}'></div>
<figcaption>Try it: move μ and the whole bell slides without changing shape. Double σ and the curve gets twice as wide and half as tall (peak 1/(σ√2π)), because the area must stay 1; the ±1σ and ±2σ bands still hold about 68% and 95% of it.</figcaption>
</figure>

**Multivariate.** For a vector $$\mathbf{x} \in \mathbb{R}^d$$ with mean $$\boldsymbol\mu$$ and covariance matrix $$\Sigma$$:

$$
p(\mathbf{x}) = \frac{1}{\sqrt{(2\pi)^d \det \Sigma}} \exp\!\left( -\tfrac12 (\mathbf{x} - \boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol\mu) \right).
$$

Its contours are ellipses whose axes are the [[Eigenvalues and Eigenvectors|eigenvectors]] of $$\Sigma$$, with half-widths proportional to $$\sqrt{\lambda_i}$$.

## Worked example
Adult heights in some population: $$\mu = 170$$ cm, $$\sigma = 10$$ cm.

1. $$P(160 \le X \le 180)$$: that is $$\mu \pm 1\sigma$$, so about **68.3%**.
2. Someone 190 cm tall has z-score $$(190 - 170)/10 = 2$$. $$P(X > 190) = (1 - 0.954)/2 \approx$$ **2.3%** (exactly 2.28%).
3. Peak density: $$p(170) = 1/(10\sqrt{2\pi}) \approx 0.0399$$ per cm — about 4% of people are within ±0.5 cm of 170.
4. The average height of 25 random people is $$\mathcal{N}(170, 10^2/25)$$, i.e. $$\sigma = 2$$ cm: a 25-person average is almost always (95%) between 166 and 174 cm.

**Why squared error comes from Gaussians.** Suppose $$y = f(\mathbf{x}) + \varepsilon$$ with $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$. The negative log-density of one observation is

$$
-\log p(y \mid \mathbf{x}) = \frac{(y - f(\mathbf{x}))^2}{2\sigma^2} + \tfrac12 \log(2\pi\sigma^2).
$$

The second term does not depend on $$f$$, so maximizing the likelihood is the same as minimizing the squared error. That is [[Linear Regression]]'s loss, derived.

## Where it shows up
- [[Linear Regression]]: squared loss = Gaussian negative log-likelihood (above); see [[Maximum Likelihood Estimation]].
- [[Gaussian Mixture Models and EM]] model data as a weighted sum of several Gaussians.
- [[Autoencoders and VAEs]] use a Gaussian prior on the latent code and the reparameterization $$\mathbf{z} = \boldsymbol\mu + \sigma \boldsymbol\varepsilon$$.
- [[Diffusion Models]] add Gaussian noise step by step and learn to remove it.
- [[Initialization and Normalization]]: weights are often initialized from $$\mathcal{N}(0, \sigma^2)$$ with $$\sigma^2 \propto 1/\text{fan-in}$$.
- [[MAP Estimation]]: a Gaussian prior on weights gives L2 regularization (weight decay).

## Pitfalls
- **Not everything is Gaussian.** Heavy-tailed data (incomes, gradient norms, activation outliers in LLMs) produce far more extreme values than the 99.7% rule suggests; squared loss is then sensitive to outliers.
- **Variance vs. standard deviation.** $$\mathcal{N}(0, 4)$$ usually means variance 4 ($$\sigma = 2$$), but `torch.normal(mean, std)` and `np.random.normal(loc, scale)` take the standard deviation.

## Learn more
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the part on the normal distribution (and the central limit theorem).
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 6, section 6.5 (Gaussian Distribution) — marginals, conditionals, sums and linear transformations.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.9.3 (Gaussian Distribution).
- [CS229](https://cs229.stanford.edu/): the main lecture notes, the probabilistic interpretation of least squares (chapter 1) and Gaussian discriminant analysis.
