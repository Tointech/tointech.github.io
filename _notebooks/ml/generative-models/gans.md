---
title: Generative Adversarial Networks
updated: 2027-01-01
order: 2
tags: [generative-models, deep-learning]
aliases: [GAN]
---

> **Why it matters.** A GAN learns to generate data without ever writing down a likelihood: a generator tries to fool a discriminator, and the discriminator tries not to be fooled. This two-player game produced the first photorealistic generated faces, and adversarial losses still sharpen image autoencoders, super-resolution models and fast few-step generators. Its training difficulties are also a lesson in why the field moved to [[Diffusion Models]].

**Builds on:** [[Neural Networks]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Autoencoders and VAEs]]<br>**Leads to:** [[Diffusion Models]]
{: .nb-path}

## A forger and a detective

A [[VAE]] generates blurry images because its training signal is a pixel-wise likelihood: when several sharp images are plausible, the average of them scores best. What if, instead of a fixed formula, the training signal came from a *learned critic* that judges whether an image looks real? That is the idea of the generative adversarial network (Goodfellow et al., 2014).

Two networks play against each other:

- The **generator** $$G_\theta$$ maps a noise vector $$z \sim p(z) = \mathcal{N}(0, I)$$ to a sample $$G_\theta(z)$$, an image say. Its samples define a distribution $$p_g$$, which we can sample from but whose density we never compute.
- The **discriminator** $$D_\psi$$ maps a sample $$x$$ to a number $$D_\psi(x) \in (0, 1)$$, its estimate of the probability that $$x$$ is real. It is a binary classifier: a network ending in a [[Sigmoid|sigmoid]], exactly like [[Logistic Regression]] on learned features.

The discriminator is trained to tell real data from generated samples; the generator is trained to make the discriminator wrong. Like a forger and a detective improving each other, the hope is that the game ends when the forgeries are indistinguishable from the real thing.

## The minimax objective

Label real data 1 and generated data 0. The discriminator's natural loss is binary [[Cross-Entropy|cross-entropy]]; written as a quantity to *maximize*, its value is

$$
V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}} \big[ \log D(x) \big] + \mathbb{E}_{z \sim p(z)} \big[ \log \big(1 - D(G(z))\big) \big] .
$$

The first term rewards $$D(x) \to 1$$ on real data, the second $$D(G(z)) \to 0$$ on fakes. The generator only appears in the second term and wants it as *small* as possible. The GAN game is

$$
\min_G \, \max_D \; V(D, G) .
$$

In practice the two are trained by alternating gradient steps on mini-batches: one (or a few) ascent steps on $$\psi$$ with real and fake examples, then one descent step on $$\theta$$, backpropagating through $$D$$ into $$G$$. The generator never sees a real image; everything it learns about the data arrives through the discriminator's gradient $$\nabla_x D(x)$$, which says how to change a sample to make it look more real.

## What the game optimizes

To see what this achieves, solve the inner maximization exactly, for a fixed $$G$$ and a discriminator that can be any function.

### The optimal discriminator

Start with one spot $$x$$ and count. Suppose that out of every 4 samples that land near $$x$$, 3 are real and 1 is fake. The best the discriminator can do there is to say "real with probability $$3/4$$". In general its best answer is the share of real samples at that spot. The calculation below confirms this.

Write both expectations as integrals over $$x$$ (the second one over the generator's distribution $$p_g$$):

$$
V(D, G) = \int \Big( p_{\text{data}}(x) \log D(x) + p_g(x) \log\big(1 - D(x)\big) \Big) \, dx .
$$

$$D$$ can be chosen separately at every point $$x$$, so we can make the expression under the integral as large as possible at each point on its own. With $$a = p_{\text{data}}(x)$$, $$b = p_g(x)$$ and $$y = D(x)$$, the function $$a \log y + b \log(1 - y)$$ has derivative

$$
\frac{a}{y} - \frac{b}{1 - y} = 0 \quad \Longrightarrow \quad a(1 - y) = b y \quad \Longrightarrow \quad y = \frac{a}{a + b} .
$$

So the optimal discriminator is

$$
D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)} .
$$

It is the probability that $$x$$ came from the data, if real and fake examples are equally common. Where the data density is 0.3 and the model density 0.1, $$D^* = 0.3 / 0.4 = 0.75$$. Where the two densities are equal, $$D^* = 1/2$$: the discriminator cannot tell.

### The generator minimizes a Jensen–Shannon divergence

Now put $$D^*$$ back into $$V$$. What is left measures how far apart the two distributions are. This measure is the **Jensen–Shannon divergence** (JSD), a relative of the [[KL Divergence]], and it is built in two steps:

1. Mix the two distributions half and half: $$m = \tfrac12(p + q)$$.
2. Average the KL divergences from each of them to the mixture:

$$
\mathrm{JSD}(p \,\Vert\, q) = \tfrac12 \mathrm{KL}(p \,\Vert\, m) + \tfrac12 \mathrm{KL}(q \,\Vert\, m) .
$$

It is symmetric, it lies between 0 and $$\log 2$$, and it is 0 only when $$p = q$$. With it, the value that the generator minimizes is

$$
V(D^*, G) = 2 \, \mathrm{JSD}(p_{\text{data}} \,\Vert\, p_g) - \log 4 .
$$

Check the two extremes. If the distributions are equal, the JSD is 0 and $$V = -\log 4 \approx -1.39$$, the lowest possible value. If they do not overlap at all, the JSD is $$\log 2$$ and $$V = 0$$: the discriminator is never wrong.

<details class="nb-more" markdown="1">
<summary markdown="span">The substitution, line by line</summary>

Let $$m = \tfrac12 (p_{\text{data}} + p_g)$$ be the mixture of the two distributions, so $$p_{\text{data}} + p_g = 2m$$:

$$
V(D^*, G) = \mathbb{E}_{p_{\text{data}}} \left[ \log \frac{p_{\text{data}}}{2m} \right] + \mathbb{E}_{p_g} \left[ \log \frac{p_g}{2m} \right]
$$

$$
= \mathbb{E}_{p_{\text{data}}} \left[ \log \frac{p_{\text{data}}}{m} \right] + \mathbb{E}_{p_g} \left[ \log \frac{p_g}{m} \right] - 2 \log 2
$$

$$
= \mathrm{KL}(p_{\text{data}} \,\Vert\, m) + \mathrm{KL}(p_g \,\Vert\, m) - \log 4
$$

$$
= 2 \, \mathrm{JSD}(p_{\text{data}} \,\Vert\, p_g) - \log 4 .
$$

</details>

So, *if* the discriminator is trained to optimality at every step, the generator minimizes the JSD to the data. The unique global optimum is $$p_g = p_{\text{data}}$$, with $$D^* = 1/2$$ everywhere and $$V = -\log 4$$. Figure 1 shows the picture in one dimension.

<figure class="nb-fig">
<svg viewBox="0 0 600 230" width="600" role="img" aria-label="Two panels: early in training the generated density is far from the data density and the optimal discriminator is near 0 or 1; late in training the densities nearly match and the discriminator is close to one half">
<text class="tb tc" x="144.0" y="22">early in training</text>
<line class="ax" x1="24" y1="190" x2="264" y2="190"/>
<line class="grid dash" x1="24" y1="115.0" x2="264" y2="115.0"/>
<line class="grid" x1="24" y1="40" x2="264" y2="40"/>
<text class="ts" x="268" y="44">D = 1</text><text class="ts" x="268" y="119.0">D = ½</text>
<path class="c1 thick" d="M24,190.0 L28,190.0 L33,190.0 L37,190.0 L41,190.0 L45,190.0 L50,190.0 L54,190.0 L58,190.0 L63,190.0 L67,190.0 L71,190.0 L75,190.0 L80,190.0 L84,190.0 L88,190.0 L93,190.0 L97,190.0 L101,190.0 L105,189.9 L110,189.8 L114,189.5 L118,188.9 L123,187.8 L127,185.7 L131,182.2 L135,176.6 L140,168.3 L144,156.8 L148,142.1 L153,124.5 L157,105.5 L161,87.0 L165,71.3 L170,60.7 L174,57.0 L178,60.7 L183,71.3 L187,87.0 L191,105.5 L195,124.5 L200,142.1 L204,156.8 L208,168.3 L213,176.6 L217,182.2 L221,185.7 L225,187.8 L230,188.9 L234,189.5 L238,189.8 L243,189.9 L247,190.0 L251,190.0 L255,190.0 L260,190.0 L264,190.0"/>
<path class="c2 thick" d="M24,189.2 L28,188.7 L33,187.8 L37,186.5 L41,184.5 L45,181.7 L50,177.9 L54,172.8 L58,166.3 L63,158.5 L67,149.3 L71,139.1 L75,128.4 L80,117.8 L84,108.0 L88,99.7 L93,93.8 L97,90.7 L101,90.7 L105,93.8 L110,99.7 L114,108.0 L118,117.8 L123,128.4 L127,139.1 L131,149.3 L135,158.5 L140,166.3 L144,172.8 L148,177.9 L153,181.7 L157,184.5 L161,186.5 L165,187.8 L170,188.7 L174,189.2 L178,189.6 L183,189.8 L187,189.9 L191,189.9 L195,190.0 L200,190.0 L204,190.0 L208,190.0 L213,190.0 L217,190.0 L221,190.0 L225,190.0 L230,190.0 L234,190.0 L238,190.0 L243,190.0 L247,190.0 L251,190.0 L255,190.0 L260,190.0 L264,190.0"/>
<path class="c3 dash" d="M24,190.0 L28,190.0 L33,190.0 L37,190.0 L41,190.0 L45,190.0 L50,190.0 L54,190.0 L58,190.0 L63,190.0 L67,190.0 L71,190.0 L75,190.0 L80,190.0 L84,190.0 L88,190.0 L93,190.0 L97,190.0 L101,189.9 L105,189.9 L110,189.6 L114,189.1 L118,187.7 L123,184.7 L127,178.3 L131,165.8 L135,145.3 L140,118.3 L144,91.2 L148,70.3 L153,56.8 L157,49.1 L161,44.9 L165,42.7 L170,41.5 L174,40.8 L178,40.5 L183,40.3 L187,40.2 L191,40.1 L195,40.1 L200,40.0 L204,40.0 L208,40.0 L213,40.0 L217,40.0 L221,40.0 L225,40.0 L230,40.0 L234,40.0 L238,40.0 L243,40.0 L247,40.0 L251,40.0 L255,40.0 L260,40.0 L264,40.0"/>
<text class="tb tc" x="430.0" y="22">late in training</text>
<line class="ax" x1="310" y1="190" x2="550" y2="190"/>
<line class="grid dash" x1="310" y1="115.0" x2="550" y2="115.0"/>
<line class="grid" x1="310" y1="40" x2="550" y2="40"/>
<text class="ts" x="554" y="44">D = 1</text><text class="ts" x="554" y="119.0">D = ½</text>
<path class="c1 thick" d="M310,190.0 L314,190.0 L319,190.0 L323,190.0 L327,190.0 L331,190.0 L336,190.0 L340,190.0 L344,190.0 L349,190.0 L353,190.0 L357,190.0 L361,190.0 L366,190.0 L370,190.0 L374,190.0 L379,190.0 L383,190.0 L387,190.0 L391,189.9 L396,189.8 L400,189.5 L404,188.9 L409,187.8 L413,185.7 L417,182.2 L421,176.6 L426,168.3 L430,156.8 L434,142.1 L439,124.5 L443,105.5 L447,87.0 L451,71.3 L456,60.7 L460,57.0 L464,60.7 L469,71.3 L473,87.0 L477,105.5 L481,124.5 L486,142.1 L490,156.8 L494,168.3 L499,176.6 L503,182.2 L507,185.7 L511,187.8 L516,188.9 L520,189.5 L524,189.8 L529,189.9 L533,190.0 L537,190.0 L541,190.0 L546,190.0 L550,190.0"/>
<path class="c2 thick" d="M310,190.0 L314,190.0 L319,190.0 L323,190.0 L327,190.0 L331,190.0 L336,190.0 L340,190.0 L344,190.0 L349,190.0 L353,190.0 L357,190.0 L361,190.0 L366,190.0 L370,190.0 L374,190.0 L379,190.0 L383,190.0 L387,189.9 L391,189.9 L396,189.7 L400,189.3 L404,188.6 L409,187.2 L413,184.7 L417,180.5 L421,174.1 L426,164.7 L430,152.0 L434,136.2 L439,118.0 L443,98.8 L447,81.0 L451,66.9 L456,58.6 L460,57.5 L464,63.7 L469,76.3 L473,93.3 L477,112.2 L481,130.9 L486,147.6 L490,161.2 L494,171.6 L499,178.8 L503,183.6 L507,186.5 L511,188.2 L516,189.1 L520,189.6 L524,189.8 L529,189.9 L533,190.0 L537,190.0 L541,190.0 L546,190.0 L550,190.0"/>
<path class="c3 dash" d="M310,139.9 L314,139.3 L319,138.6 L323,137.9 L327,137.2 L331,136.6 L336,135.9 L340,135.2 L344,134.5 L349,133.8 L353,133.1 L357,132.4 L361,131.7 L366,131.0 L370,130.3 L374,129.6 L379,128.8 L383,128.1 L387,127.4 L391,126.7 L396,126.0 L400,125.2 L404,124.5 L409,123.8 L413,123.0 L417,122.3 L421,121.5 L426,120.8 L430,120.1 L434,119.3 L439,118.6 L443,117.8 L447,117.1 L451,116.4 L456,115.6 L460,114.9 L464,114.1 L469,113.4 L473,112.6 L477,111.9 L481,111.2 L486,110.4 L490,109.7 L494,108.9 L499,108.2 L503,107.5 L507,106.7 L511,106.0 L516,105.3 L520,104.5 L524,103.8 L529,103.1 L533,102.3 L537,101.6 L541,100.9 L546,100.2 L550,99.5"/>
<line class="c1 thick" x1="120" y1="216" x2="145" y2="216"/><text class="ts" x="150" y="220">data p_data</text>
<line class="c2 thick" x1="250" y1="216" x2="275" y2="216"/><text class="ts" x="280" y="220">generator p_g</text>
<line class="c3 dash" x1="390" y1="216" x2="415" y2="216"/><text class="ts" x="420" y="220">optimal D*(x)</text>
</svg>
<figcaption>Figure 1. A 1-D toy. Data N(1, 0.6²) in blue, generator in orange, and the optimal discriminator D* = p_data / (p_data + p_g) in dashed green (scale 0 to 1 on the right). Early on, D* is near 0 under the fakes and near 1 under the data: easy to tell apart. Once the generator nearly matches the data, D* is close to ½ where the samples are; it becomes exactly ½ everywhere only when p_g = p_data.</figcaption>
</figure>

Compare with maximum likelihood, which minimizes $$\mathrm{KL}(p_{\text{data}} \,\Vert\, p_g)$$ ([[Cross-Entropy and KL Divergence]]). The two punish different mistakes:

- **Missing data.** That KL heavily penalizes a model that puts little mass where data exists. So likelihood models spread their mass widely and cover everything, including blurry in-betweens.
- **Inventing data.** Divergences like the JSD also penalize putting mass where there is *no* data. This favours sharp, realistic samples, at the risk of ignoring parts of the data (below).

This explains at most part of what we see. GANs trained to approximate the maximum-likelihood KL still give sharp samples and still miss whole groups of data, called modes ([Goodfellow, 2016](https://arxiv.org/abs/1701.00160)). That points to the training procedure as the cause of the dropped modes; why the samples are sharp is not entirely clear.

## The non-saturating generator loss

Theory says the generator should minimize $$\mathbb{E}_z \log(1 - D(G(z)))$$. In practice this fails at the start of training, and the reason is a derivative.

Write the discriminator's output on a fake as $$D = \sigma(a)$$, where $$a$$ is its logit. Early on, fakes are obviously fake, so $$a$$ is very negative and $$D \approx 0$$. Differentiate both candidate generator losses with respect to $$a$$:

$$
\frac{d}{da} \log\big(1 - \sigma(a)\big) = -\sigma(a) = -D ,
$$

$$
\frac{d}{da} \Big( -\log \sigma(a) \Big) = -\big(1 - \sigma(a)\big) = -(1 - D) .
$$

With $$D = 0.01$$, the original (minimax) loss gives a gradient of magnitude $$0.01$$: the loss is flat, **saturated**, exactly when the generator is worst and most needs a signal. The alternative, **non-saturating** loss $$-\log D(G(z))$$ ("maximize the probability that the fake is called real") gives $$0.99$$, about 99 times stronger. Both losses push in the same direction and have the same fixed point, so practical GANs train the generator with

$$
L_G = -\mathbb{E}_{z} \big[ \log D(G(z)) \big] .
$$

This is the same cancellation as in [[Logistic Regression]]: the log of a sigmoid has a gradient that does not vanish when the prediction is confidently wrong.

## Why GANs are hard to train

The derivation assumed an optimal discriminator and a generator moving in the space of all distributions. Real training alternates small steps on two finite networks, and three problems follow.

**Disjoint supports.** The support of a distribution is the set of points it can produce. Natural images occupy a thin, low-dimensional set in pixel space, and so do a generator's outputs (they are a $$k$$-dimensional noise vector pushed through a network). Two such sets typically barely overlap.

To see why this is a problem, shrink both sets to a single point on a line. All real data sit at 0, and all fakes sit at 10. The discriminator separates them perfectly, and the JSD has its maximum value $$\log 2$$. Now move the fakes to 1, much closer to the data. They still do not overlap, so the JSD is still $$\log 2$$. The generator has improved a lot, but the loss has not changed, so its gradient says nothing about which way to move.

Real images behave almost the same way: with little overlap, the JSD stays near its maximum however close the two sets are. In practice the discriminator must be kept from winning too easily.

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-vanishing-gradients.png" alt="Line plot, log scale from 10 to the minus 8 up to 10, of the generator loss gradient against discriminator training iterations from 0 to 4000, for generators trained for 1, 10 and 25 epochs. All three curves start near the top and fall by orders of magnitude; the 25-epoch curve falls fastest and ends lowest." width="420" loading="lazy">
<figcaption>Figure 2. Vanishing gradients, measured. A DCGAN is trained for 1, 10 or 25 epochs; then the generator is frozen and a discriminator is trained against it, while the size of the generator's gradient under the original minimax loss is recorded (note the log scale). As the discriminator improves, the gradient falls by several orders of magnitude: a discriminator that wins too easily leaves the generator with almost no signal. With the non-saturating loss the same paper sees the opposite problem: the gradients grow and become noisier.
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 15.7, adapted from Arjovsky and Bottou (2017), <a href="https://arxiv.org/abs/1701.04862">Towards Principled Methods for Training Generative Adversarial Networks</a>; CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**Mode collapse.** The generator is rewarded for samples that fool the *current* discriminator, not for covering the data. It can find a few outputs that work and produce only those: one face, one digit, one texture. The discriminator then learns to reject them, the generator jumps to another mode, and the two may chase each other around instead of converging. Collapse is partial in most real failures: reduced diversity rather than literally one output.

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-mode-collapse.jpg" alt="Two rows of eight small, blurry generated images of indoor rooms. Several of them are near-copies of one pale scene with a yellow block at the right and coloured strips at the bottom." width="640" loading="lazy">
<figcaption>Figure 3. Mode collapse in practice: samples from a GAN with a fully connected generator, trained on LSUN bedroom images. The quality is low, and several samples are near-copies of the same scene (pale, with a yellow block), so the generator covers only a few modes of the data.
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 15.5, adapted from Arjovsky, Chintala and Bottou (2017), <a href="https://arxiv.org/abs/1701.07875">Wasserstein GAN</a>; CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**No convergence guarantee and no likelihood.** Gradient descent on a minimax game is not guaranteed to converge; it can oscillate. Simple example: for $$\min_x \max_y \, xy$$, simultaneous gradient steps spiral away from the equilibrium at $$(0, 0)$$. And since the model has no likelihood, the loss values say little about sample quality; GANs are evaluated with sample-based metrics such as the Fréchet Inception Distance (FID), which compares statistics of features of real and generated images.

**How FID is computed.** Pass real and generated images through a fixed Inception network and fit a Gaussian to each set of features, with means $$\mu_r, \mu_g$$ and covariances $$\Sigma_r, \Sigma_g$$. The FID (Heusel et al., 2017) is the squared Fréchet (Wasserstein-2) distance between the two Gaussians:

$$
\mathrm{FID} = \lVert \mu_r - \mu_g \rVert^2 + \mathrm{Tr}\big( \Sigma_r + \Sigma_g - 2 \, (\Sigma_r \Sigma_g)^{1/2} \big) .
$$

Lower is better. With a single feature it is $$(\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2$$: a generator with the right mean but half the spread, $$\sigma_g = 1$$ against $$\sigma_r = 2$$, still has an FID of 1, so lost diversity is penalized as well as poor images. The estimate is biased for any finite number of images, and most when there are few, so compare only FIDs computed from the same number of images (50,000 is usual). Even then small differences can be bias, because its size depends on the model ([Chong and Forsyth, 2020](https://arxiv.org/abs/1911.07023)).

## Fixes that made GANs work

- **Wasserstein GAN.** Replace the JSD with the Wasserstein (earth mover's) distance (Figure 4), which measures how far mass must move to turn $$p_g$$ into $$p_{\text{data}}$$. In the example above, with data at 0, it is 10 when the fakes sit at 10 and 1 when they sit at 1. So it shrinks smoothly as the fakes approach the data, even without overlap, and gives useful gradients where the JSD is flat.
- **The critic.** To compute this distance, a *critic* gives every sample a score: any number, with no sigmoid. The distance is the largest possible gap between the average score of real samples and the average score of fakes. Without a limit, the critic could make the gap as large as it likes by multiplying all scores. So it must be 1-Lipschitz: when the input moves by some distance, the score may change by at most that distance. The first version enforced this by clipping weights, a later one by a penalty on the critic's gradient norm.
- **Spectral normalization.** Divide each discriminator weight matrix by its largest singular value (estimated cheaply by power iteration). Each linear layer then has Lipschitz constant 1, and with 1-Lipschitz activations such as ReLU so does the whole discriminator, which keeps its gradients well-behaved.
- **Architecture and conditioning.** Convolutional GANs (DCGAN, Figure 5) established stable architectural defaults; StyleGAN injected the latent at every resolution of the generator and produced the photorealistic faces GANs are famous for. Conditional GANs feed a label or an input image to both networks (image-to-image translation, super-resolution).

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-wasserstein-distance.png" alt="Four panels. (a) A histogram Pr(x = i) over ten bins. (b) A second histogram q(x = j). (c) A 10 by 10 transport-plan matrix P drawn between the two histograms, with most mass near the diagonal and one highlighted cell at i = 5, j = 4. (d) A 10 by 10 matrix of distances |i − j|, dark on the diagonal and bright in the corners, and the formula: Wasserstein distance equals the sum of P times |i − j|." width="640" loading="lazy">
<figcaption>Figure 4. The earth mover's distance between two discrete distributions (a, b). A transport plan P (c) says how much mass moves from bin i to bin j; its rows sum to the first histogram and its columns to the second. Each move costs the mass times the distance |i − j| (d), and the Wasserstein distance is the cost of the cheapest plan. Unlike the JSD, it keeps growing smoothly as two distributions are pulled apart, even once they no longer overlap.
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 15.8. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-dcgan-generator.png" alt="DCGAN generator diagram. A 100-dimensional vector z is projected and reshaped into a 4 by 4 by 1024 block; four convolution stages labelled CONV 1 to CONV 4, each with 5 by 5 kernels and stride 2, grow it to 8 by 8 by 512, 16 by 16 by 256, 32 by 32 by 128 and finally a 64 by 64 by 3 image G(z)." width="640" loading="lazy">
<figcaption>Figure 5. The DCGAN generator for 64×64 images. A 100-dimensional noise vector z is projected and reshaped to a 4×4×1024 tensor; four transposed convolutions with 5×5 kernels and stride 2 each double the resolution, while the channels go 1024, 512, 256, 128 and finally 3, the colours of the 64×64 image G(z). There is no pooling and no dense hidden layer; the generator uses BatchNorm and ReLU, with tanh at the output.
<span class="nb-credit">Source: Radford, Metz and Chintala (2015), <a href="https://arxiv.org/abs/1511.06434">Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks</a>, Fig. 1.</span></figcaption>
</figure>

## Where adversarial training lives today

For general-purpose image generation, [[Diffusion Models]] have largely replaced GANs: they train with a stable regression loss, cover the data distribution better and scale more predictably. The adversarial idea survives as a component. The autoencoders of latent diffusion are trained with an adversarial loss so that decoded images are sharp ([[Autoencoders and VAEs]]); super-resolution and audio vocoders use discriminators for the same reason; and several methods distil a many-step diffusion model into a one- or few-step generator with an adversarial loss. The lesson carries over too: a learned critic can provide a training signal that a fixed likelihood cannot.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">At a point $$x$$ the data density is 0.2 and the generator's density is 0.6. What does the optimal discriminator output there, and what would it output if the two densities were equal?</summary>

$$D^*(x) = 0.2/(0.2 + 0.6) = 0.25$$: the point is more likely to be a fake. With equal densities $$D^* = 1/2$$, and the discriminator cannot tell real from fake.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Early in training the discriminator gives a fake $$D(G(z)) = 0.02$$. How large is the gradient with respect to the logit under the minimax loss $$\log(1 - D)$$, and under the non-saturating loss $$-\log D$$?</summary>

Minimax: magnitude $$D = 0.02$$. Non-saturating: magnitude $$1 - D = 0.98$$, 49 times stronger. Both push the same way, but only the second gives the generator a useful signal when it is at its worst (see [The non-saturating generator loss](#the-non-saturating-generator-loss)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your GAN's generator loss has decreased steadily for hours. Can you conclude that the samples are getting better?</summary>

No. The loss only measures how well the generator fools the current discriminator, which is itself changing, and a GAN has no likelihood to report. Look at the samples and use a sample-based metric such as FID.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A GAN trained on handwritten digits produces sharp, realistic 1s and 7s but never any other digit. What is happening, and why does the training loss not prevent it?</summary>

Mode collapse. The generator is rewarded for samples that fool the current discriminator, not for covering the data, so a few convincing outputs are enough. When the discriminator learns to reject them, the generator may jump to other modes rather than spreading over all of them.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can a discriminator that becomes nearly perfect stall the generator's training?</summary>

Real and generated images lie on thin sets that barely overlap, so a strong discriminator separates them almost perfectly. The Jensen–Shannon divergence then sits at its maximum $$\log 2$$ however close the sets are, and the gradient of the minimax loss that reaches the generator becomes tiny. Wasserstein losses and spectral normalization keep the signal useful (see [Why GANs are hard to train](#why-gans-are-hard-to-train)).

</details>

## Learn more

- [CS236 Deep Generative Models notes](https://deepgenerativemodels.github.io/): the notes on generative adversarial networks.
- [Lilian Weng, "From GAN to WGAN"](https://lilianweng.github.io/posts/2017-08-20-gan/): the JS-divergence view, training problems, and the Wasserstein fix.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): the chapter on generative adversarial networks, with clear figures.
