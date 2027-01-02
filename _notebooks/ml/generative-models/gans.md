---
title: Generative Adversarial Networks
updated: 2027-01-02
order: 2
tags: [generative-models, deep-learning]
aliases: [GAN]
---

> **Why it matters.** A generative adversarial network (GAN) learns to generate data with two networks. The generator makes samples, and the discriminator tries to tell them from real data. The generator never computes how probable a data point is (the likelihood). It only learns to fool the discriminator. GANs were the first networks to generate faces that look like photographs. Today most image generators are [[Diffusion Models]], partly because GANs are difficult to train, but a discriminator is still used inside other models to make their images sharp.

**Builds on:** [[Neural Networks]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Autoencoders and VAEs]]<br>**Leads to:** [[Diffusion Models]]
{: .nb-path}

## A forger and a detective

A [[VAE]] generates blurry images because its loss compares images pixel by pixel. If several sharp images would be right answers, their blurry average has the smallest squared error. A person would see at once that the average is not a real image. So instead of a fixed formula, we could use a second network that *learns* to judge whether an image looks real. This is the idea of the generative adversarial network (Goodfellow et al., 2014).

Two networks are trained against each other:

- The **generator** $$G_\theta$$, with weights $$\theta$$, takes a vector $$z$$ of random numbers, drawn from the standard Gaussian $$p(z) = \mathcal{N}(0, I)$$, and turns it into a sample $$G_\theta(z)$$, for example an image. Different $$z$$ give different images, so the generator defines a distribution over images, which we call $$p_g$$. We can draw samples from it, but we have no formula for the probability of a given image.
- The **discriminator** $$D_\psi$$, with weights $$\psi$$, takes a sample $$x$$ and outputs a number $$D_\psi(x)$$ between 0 and 1, its estimate of the probability that $$x$$ is real. It is a classifier with two classes, real and fake. Its last step is a [[Sigmoid|sigmoid]], as in [[Logistic Regression]], but the features before it are learned by the network.

The discriminator is trained to tell real data from generated samples, and the generator is trained to make the discriminator wrong. They are like a forger and a detective who both improve because of each other. We hope that in the end the detective can no longer tell the forgeries from the real thing.

## The minimax objective

Give real data the label 1 and generated data the label 0. The usual loss for a classifier with two classes is the binary [[Cross-Entropy|cross-entropy]], $$-\log D(x)$$ for a real sample and $$-\log(1 - D(x))$$ for a fake one. Without the minus signs, we get a quantity that the discriminator should *maximize*. We leave out the weights $$\theta$$ and $$\psi$$ to keep it short, and write $$p_{\text{data}}$$ for the distribution of the real data and $$\mathbb{E}$$ for an average over samples:

$$
V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}} \big[ \log D(x) \big] + \mathbb{E}_{z \sim p(z)} \big[ \log \big(1 - D(G(z))\big) \big] .
$$

The first term is largest, namely 0, when $$D(x) = 1$$ for all real data. The second is largest when $$D(G(z)) = 0$$ for all fakes. For example, a discriminator that gives real images 0.9 and fakes 0.2 reaches $$V = \log 0.9 + \log 0.8 \approx -0.33$$. One that always answers 0.5 reaches only $$2 \log 0.5 \approx -1.39$$.

The generator appears only in the second term. It wants $$D(G(z))$$ to be large, which makes this term *small*. So the discriminator maximizes $$V$$ and the generator minimizes it, which is called a **minimax** game:

$$
\min_G \, \max_D \; V(D, G) .
$$

In practice, the two networks take turns. First the discriminator gets one or a few gradient steps on a mini-batch of real and fake samples, in the direction that increases $$V$$. Then the generator gets one step in the direction that decreases $$V$$. For this step, backpropagation goes from the output of $$D$$ back through $$D$$ to the generated image and on into $$G$$. The generator never sees a real image. All it learns about the data comes from the gradient $$\nabla_x D(x)$$, which says how to change each pixel of a sample $$x$$ so that the discriminator finds it more real.

## What the game optimizes

Does this game lead to good samples? To find out, we first keep the generator $$G$$ fixed and ask for the best possible discriminator, as if $$D$$ could be any function and not only what a network can compute. Then we ask what the generator minimizes when it plays against this discriminator.

### The optimal discriminator

Start with one spot $$x$$ and count. Suppose that out of every 4 samples that land near $$x$$, 3 are real and 1 is fake. The best the discriminator can do there is to say "real with probability $$3/4$$". In general its best answer is the share of real samples at that spot. The calculation below confirms this.

Write both averages as integrals over $$x$$, where each $$x$$ counts as often as it occurs. Real samples follow $$p_{\text{data}}$$, and the generated samples $$x = G(z)$$ follow $$p_g$$:

$$
V(D, G) = \int \Big( p_{\text{data}}(x) \log D(x) + p_g(x) \log\big(1 - D(x)\big) \Big) \, dx .
$$

$$D$$ can be chosen separately at every point $$x$$, so we can make the expression under the integral as large as possible at each point on its own. At one point, write $$a = p_{\text{data}}(x)$$, $$b = p_g(x)$$ and $$y = D(x)$$. We look for the $$y$$ that makes $$a \log y + b \log(1 - y)$$ largest. This function is concave (it curves downwards everywhere), so its maximum is where its derivative is 0:

$$
\frac{a}{y} - \frac{b}{1 - y} = 0 \quad \Longrightarrow \quad a(1 - y) = b y \quad \Longrightarrow \quad y = \frac{a}{a + b} .
$$

So the optimal discriminator is

$$
D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)} .
$$

It is the probability that $$x$$ is real if the discriminator sees as many real as fake samples. If the density of the data at $$x$$ is 0.3 and the density of the generator is 0.1, then $$D^* = 0.3 / 0.4 = 0.75$$, the same as in the counting example. Where the two densities are equal, $$D^* = 1/2$$, and the discriminator cannot do better than guess.

### The generator minimizes a Jensen–Shannon divergence

Now put $$D^*$$ back into $$V$$. The result measures how different the two distributions are. It contains the **Jensen–Shannon divergence** (JSD), which is made from the [[KL Divergence]] in two steps. For two distributions $$p$$ and $$q$$:

1. Mix the two distributions half and half: $$m = \tfrac12(p + q)$$.
2. Average the KL divergences from each of them to the mixture:

$$
\mathrm{JSD}(p \,\Vert\, q) = \tfrac12 \mathrm{KL}(p \,\Vert\, m) + \tfrac12 \mathrm{KL}(q \,\Vert\, m) .
$$

Unlike the KL divergence, it is symmetric: $$p$$ and $$q$$ can be exchanged. It is 0 only when $$p = q$$, and its largest value is $$\log 2 \approx 0.69$$, reached when the two never produce the same point. Then $$m = \tfrac12 p$$ wherever $$p$$ has its samples, so each KL divergence is $$\log 2$$. With the JSD, the value that the generator minimizes is

$$
V(D^*, G) = 2 \, \mathrm{JSD}(p_{\text{data}} \,\Vert\, p_g) - \log 4 .
$$

Check the two extremes. If the distributions are equal, the JSD is 0 and $$V = -\log 4 \approx -1.39$$, the lowest possible value. If they do not overlap at all, the JSD is $$\log 2$$ and $$V = 2 \log 2 - \log 4 = 0$$, because $$\log 4 = 2 \log 2$$. This is the value of a discriminator that is never wrong: it gives 1 to all real data and 0 to all fakes, and $$\log 1 + \log 1 = 0$$.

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

So *if* the discriminator is the best possible one at every step, the generator minimizes the JSD between its samples and the data. The smallest value is reached only when $$p_g = p_{\text{data}}$$: the generator then produces exactly the distribution of the real data, and $$D^* = 1/2$$ everywhere. Figure 1 shows an example with one-dimensional data.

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
<figcaption>Figure 1. An example where every sample is one number. The data (blue) follow a Gaussian with mean 1 and standard deviation 0.6, the generator's samples are orange, and the best discriminator D* = p_data / (p_data + p_g) is the dashed green line (scale from 0 to 1 on the right). Early in training, D* is near 0 where the fakes are and near 1 where the data are, so the two are easy to tell apart. When the generator almost matches the data, D* is close to ½ where the samples are. It is exactly ½ everywhere only when p_g = p_data.</figcaption>
</figure>

Maximum likelihood, the objective behind the VAE, minimizes another quantity, $$\mathrm{KL}(p_{\text{data}} \,\Vert\, p_g)$$ ([[Cross-Entropy and KL Divergence]]). The two punish different mistakes:

- **Missing data.** This KL divergence becomes very large if the model gives almost no probability to something that occurs in the data. So models trained with it spread their probability widely, and some of it falls on images between the real ones, which look blurry.
- **Inventing data.** The JSD also punishes probability in places where there is *no* data, and its punishment for missing data is limited, because it is never larger than $$\log 2$$. This favours samples that look real, but the generator may ignore a part of the data.

This explains only a part of what we see in practice. GANs can also be trained to minimize approximately the same KL divergence as maximum likelihood. Their samples are still sharp, and they still miss whole groups of data ([Goodfellow, 2016](https://arxiv.org/abs/1701.00160)). Such a group, for example all images of one digit, is called a **mode**. So missing modes seem to come from the way GANs are trained and not from the JSD. Why the samples are sharp is not fully understood.

## The non-saturating generator loss

In the minimax game, the generator minimizes $$\mathbb{E}_z \log(1 - D(G(z)))$$. At the start of training, this loss gives the generator almost no gradient. Its derivative shows why.

Write the discriminator's output for a fake as $$D = \sigma(a)$$, where $$a$$ is the number before the sigmoid, called the logit. Early in training, the fakes are easy to recognize, so $$a$$ is a large negative number and $$D$$ is almost 0. Now take the derivative with respect to $$a$$ of this loss and of a second possible loss, $$-\log D$$:

$$
\frac{d}{da} \log\big(1 - \sigma(a)\big) = -\sigma(a) = -D ,
$$

$$
\frac{d}{da} \Big( -\log \sigma(a) \Big) = -\big(1 - \sigma(a)\big) = -(1 - D) .
$$

Take a fake with $$D = 0.01$$. The minimax loss has a derivative of size only $$0.01$$. Its curve is almost flat there, which is called **saturated**, and this happens exactly when the fakes are bad and the generator has most to learn. The second loss, $$-\log D(G(z))$$, has a derivative of size $$0.99$$, which is 99 times larger. It is called the **non-saturating** loss, and minimizing it means maximizing the probability that the discriminator calls the fake real. Both derivatives are negative, so both losses push $$a$$ upwards, towards "real". In practice, GANs therefore train the generator with

$$
L_G = -\mathbb{E}_{z} \big[ \log D(G(z)) \big] .
$$

[[Logistic Regression]] uses the same property: the gradient of $$-\log \sigma(a)$$ stays close to 1 in size when the prediction is confident but wrong.

## Why GANs are hard to train

The calculation above assumed the best possible discriminator and a generator that can produce any distribution. In real training, two networks of limited size take small steps in turn. Three problems follow.

**The two sets of images hardly overlap.** The set of points that a distribution can produce is called its **support**. Most combinations of pixel values are noise, so real images fill only a tiny part of the space of all images. The same is true for the generator's images: all of them come from a noise vector of, say, 100 numbers, so they form a 100-dimensional surface in a space with thousands of dimensions. Two such thin sets usually have almost no points in common, like two curves in space.

To see why this is a problem, shrink both sets to a single point on a line. All real data sit at 0, and all fakes sit at 10. The discriminator separates them perfectly, and the JSD has its maximum value $$\log 2$$. Now move the fakes to 1, much closer to the data. They still do not overlap, so the JSD is still $$\log 2$$. The generator has improved a lot, but the loss has not changed, so its gradient says nothing about which way to move.

With images it is almost the same: if the two sets hardly overlap, the JSD stays near its maximum, however close the sets are. A very good discriminator then gives the generator almost no gradient (Figure 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-vanishing-gradients.png" alt="Line plot, log scale from 10 to the minus 8 up to 10, of the generator loss gradient against discriminator training iterations from 0 to 4000, for generators trained for 1, 10 and 25 epochs. All three curves start near the top and fall by orders of magnitude; the 25-epoch curve falls fastest and ends lowest." width="420" loading="lazy">
<figcaption>Figure 2. A measurement of vanishing gradients. A convolutional GAN (DCGAN) is trained for 1, 10 or 25 epochs (passes through the training data). Then its generator is kept fixed, and only the discriminator is trained further. The curves show the size of the gradient that the generator would receive from the minimax loss. The vertical axis is logarithmic, so equal distances are equal factors. As the discriminator gets better, the gradient becomes many times smaller, and the generator can hardly learn from it. With the non-saturating loss, the same paper found a different problem: the gradients grow and become noisier.
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 15.7, adapted from Arjovsky and Bottou (2017), <a href="https://arxiv.org/abs/1701.04862">Towards Principled Methods for Training Generative Adversarial Networks</a>; CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**Mode collapse.** The generator's loss is small if its samples fool the *current* discriminator. It does not ask whether the samples are as varied as the data. So the generator can find a few images that work and produce only those, for example only one digit. The discriminator then learns to reject this digit, the generator changes to another one, and this can go on without end. Usually the collapse is partial: the samples are less varied than the data, but not all the same.

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-mode-collapse.jpg" alt="Two rows of eight small, blurry generated images of indoor rooms. Several of them are near-copies of one pale scene with a yellow block at the right and coloured strips at the bottom." width="640" loading="lazy">
<figcaption>Figure 3. Mode collapse in practice: samples from a GAN whose generator has only fully connected layers, trained on photos of bedrooms (the LSUN dataset). The quality is low, and several samples are almost copies of the same scene (pale, with a yellow block), although the photos in the dataset show many different rooms.
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 15.5, adapted from Arjovsky, Chintala and Bottou (2017), <a href="https://arxiv.org/abs/1701.07875">Wasserstein GAN</a>; CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**Training may not settle down, and the loss does not show progress.** When one network minimizes and the other maximizes the same quantity, gradient steps need not come to rest. A simple example is a game with two numbers, where one player changes $$x$$ to make the product $$xy$$ small and the other changes $$y$$ to make it large. At $$(0, 0)$$ both gradients are 0, so neither player would move. Start at $$(1, 0)$$ with step size 0.1. The gradient for $$x$$ is $$y = 0$$, so $$x$$ stays 1, and the gradient for $$y$$ is $$x = 1$$, so $$y$$ becomes 0.1. The distance from $$(0, 0)$$ has grown from 1 to $$\sqrt{1.01} \approx 1.005$$. It grows by this factor at every step, so the two numbers move around $$(0, 0)$$ on a spiral that gets wider and wider.

The value of the loss does not help either: it only says how the two networks compare with each other at this moment. GANs are therefore judged by their samples. The most common measure is the Fréchet Inception Distance (FID).

**How FID is computed.** Put real and generated images through Inception, a network that was trained to classify photos and is not changed any more, and take the features from one of its last layers. For the features of the real images, compute the mean vector $$\mu_r$$ and the covariance matrix $$\Sigma_r$$, and do the same for the generated images, $$\mu_g$$ and $$\Sigma_g$$. The FID (Heusel et al., 2017) treats both sets of features as Gaussians and is the squared distance between these two Gaussians (the Fréchet distance, also called Wasserstein-2):

$$
\mathrm{FID} = \lVert \mu_r - \mu_g \rVert^2 + \mathrm{Tr}\big( \Sigma_r + \Sigma_g - 2 \, (\Sigma_r \Sigma_g)^{1/2} \big) .
$$

The first part compares the means. In the second part, $$\mathrm{Tr}$$ is the trace, the sum of the diagonal entries, and $$(\cdot)^{1/2}$$ is the matrix square root, the matrix that gives $$\Sigma_r \Sigma_g$$ when it is multiplied by itself. This part compares the spreads. If there is only one feature, the formula becomes $$(\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2$$, with the standard deviations $$\sigma_r$$ and $$\sigma_g$$.

Lower is better, and 0 means that means and covariances agree. Suppose a generator has the right mean but only half the spread, $$\sigma_g = 1$$ against $$\sigma_r = 2$$. Its FID is $$0 + (2 - 1)^2 = 1$$. So FID also punishes samples that are not varied enough, not only samples that look bad.

An FID computed from a limited number of images is wrong on average (biased), and the error is larger with fewer images. So compare only FIDs computed from the same number of images, usually 50,000. Even then, a small difference between two models can come from this error, because its size depends on the model ([Chong and Forsyth, 2020](https://arxiv.org/abs/1911.07023)).

## Fixes that made GANs work

- **Wasserstein GAN.** Replace the JSD with the Wasserstein distance, also called the earth mover's distance (Figure 4). Think of one distribution as a pile of earth that must be moved until it has the shape of the other. The distance is the amount of earth times how far it is moved. In the example above, with the data at 0, it is 10 when the fakes are at 10, and 1 when they are at 1. So it becomes smaller as the fakes come closer to the data, even if the two do not overlap, and its gradient tells the generator which way to go.
- **The critic.** To compute this distance, the discriminator is replaced by a *critic*, which gives every sample a score. The score can be any number, so there is no sigmoid. The distance is the largest possible difference between the average score of real samples and the average score of fakes. Without a limit, the critic could make this difference as large as it likes, for example by multiplying all scores by 100. So there is a rule: when the input moves by some distance, the score may change by at most this distance. Such a function is called 1-Lipschitz. In the example, the score can then differ by at most 10 between the points 0 and 10, which is exactly the distance. The first version enforced the rule by keeping all weights of the critic within a small range (weight clipping). A later version adds a penalty to the loss when the length of the critic's gradient is not 1.
- **Spectral normalization.** This is another way to follow the same rule. The largest singular value of a matrix says by how much it can stretch a vector at most. Divide each weight matrix of the discriminator by this number, and no layer can stretch a distance any more. ReLU does not stretch distances either, so the whole discriminator is 1-Lipschitz, and its gradient with respect to the input is never longer than 1. The singular value is estimated with power iteration, which multiplies a vector by the matrix again and again. One multiplication per training step is enough, because the weights change only slowly.
- **Architecture.** DCGAN (Figure 5) is a GAN built from convolutions, and its design choices made training more stable. StyleGAN uses the information from the noise vector at every layer of the generator, from the small first images to the large last ones, and not only at the start. It generated the faces that GANs are known for.
- **Conditions.** A conditional GAN gives an extra input to both networks. With a class label, we can ask for a certain digit. With an image as the extra input, the generator can turn a sketch into a photo, or a small image into a sharp large one (super-resolution).

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-wasserstein-distance.png" alt="Four panels. (a) A histogram Pr(x = i) over ten bins. (b) A second histogram q(x = j). (c) A 10 by 10 transport-plan matrix P drawn between the two histograms, with most mass near the diagonal and one highlighted cell at i = 5, j = 4. (d) A 10 by 10 matrix of distances |i − j|, dark on the diagonal and bright in the corners, and the formula: Wasserstein distance equals the sum of P times |i − j|." width="640" loading="lazy">
<figcaption>Figure 4. The earth mover's distance between two distributions over ten bins (a, b). A plan P (c) says how much probability moves from bin i to bin j. Its rows sum to the first histogram and its columns to the second. Each move costs the amount times the distance |i − j| (d). The Wasserstein distance is the total cost of the cheapest plan. Unlike the JSD, it keeps growing when two distributions that no longer overlap are moved further apart.
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 15.8. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-dcgan-generator.png" alt="DCGAN generator diagram. A 100-dimensional vector z is projected and reshaped into a 4 by 4 by 1024 block; four convolution stages labelled CONV 1 to CONV 4, each with 5 by 5 kernels and stride 2, grow it to 8 by 8 by 512, 16 by 16 by 256, 32 by 32 by 128 and finally a 64 by 64 by 3 image G(z)." width="640" loading="lazy">
<figcaption>Figure 5. The DCGAN generator for images of 64×64 pixels. A noise vector z of 100 numbers is multiplied by a weight matrix and arranged as a grid of 4×4 positions with 1024 channels. Then four transposed convolutions (layers that make the grid larger instead of smaller) with 5×5 kernels each double the height and the width. The channels go from 1024 to 512, 256, 128 and finally 3, the colours of the image G(z). There is no pooling and no fully connected hidden layer. The generator uses BatchNorm and ReLU, with tanh at the output, which keeps the pixel values between −1 and 1.
<span class="nb-credit">Source: Radford, Metz and Chintala (2015), <a href="https://arxiv.org/abs/1511.06434">Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks</a>, Fig. 1.</span></figcaption>
</figure>

## Where adversarial training lives today

For generating images of all kinds, [[Diffusion Models]] have largely replaced GANs. Their loss is a squared error that one network minimizes, so there is no game between two networks, and they miss fewer parts of the data. But a loss that comes from a discriminator, called an **adversarial loss**, is still used as a part of other models:

- The autoencoders of latent diffusion use it to make the decoded images sharp ([[Autoencoders and VAEs]]).
- Models that enlarge images (super-resolution) use it for the same reason, and so do vocoders, the models that turn a description of a sound into the sound itself.
- A diffusion model needs many steps to make one image. Several methods use an adversarial loss to train a faster model from it that needs only one or a few steps.

In all these cases, the discriminator learns to notice errors, such as blur, that a fixed formula like the squared error hardly punishes.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">At a point $$x$$ the data density is 0.2 and the generator's density is 0.6. What does the optimal discriminator output there, and what would it output if the two densities were equal?</summary>

$$D^*(x) = 0.2/(0.2 + 0.6) = 0.25$$. Of 4 samples near this point, 1 is real and 3 are fake. With equal densities, $$D^* = 1/2$$, and the discriminator cannot tell real from fake.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Early in training the discriminator gives a fake $$D(G(z)) = 0.02$$. How large is the gradient with respect to the logit under the minimax loss $$\log(1 - D)$$, and under the non-saturating loss $$-\log D$$?</summary>

Under the minimax loss, its size is $$D = 0.02$$. Under the non-saturating loss, it is $$1 - D = 0.98$$, which is 49 times larger. Both push the logit in the same direction, but only the second is large enough to teach the generator much while its fakes are still easy to recognize (see [The non-saturating generator loss](#the-non-saturating-generator-loss)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your GAN's generator loss has decreased steadily for hours. Can you conclude that the samples are getting better?</summary>

No. The loss only measures how well the generator fools the current discriminator, and the discriminator changes as well. The loss also falls if the discriminator becomes worse while the samples stay the same. Look at the samples, and use a measure that is computed from samples, such as FID.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A GAN trained on handwritten digits produces sharp, realistic 1s and 7s but never any other digit. What is happening, and why does the training loss not prevent it?</summary>

This is mode collapse. The generator's loss is small if its samples fool the current discriminator, and it does not ask for all ten digits. So a few convincing digits are enough. When the discriminator learns to reject them, the generator may change to other digits instead of producing all of them.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can a discriminator that becomes nearly perfect stall the generator's training?</summary>

Real and generated images form two thin sets that hardly overlap, so a strong discriminator can separate them almost perfectly. The Jensen–Shannon divergence is then close to its maximum $$\log 2$$, however close the two sets are, and the gradient of the minimax loss that reaches the generator becomes tiny. The Wasserstein distance still changes when the sets come closer, and spectral normalization limits how sharply the discriminator can separate them (see [Why GANs are hard to train](#why-gans-are-hard-to-train)).

</details>

## Learn more

- [CS236 Deep Generative Models notes](https://deepgenerativemodels.github.io/): the notes on generative adversarial networks.
- [Lilian Weng, "From GAN to WGAN"](https://lilianweng.github.io/posts/2017-08-20-gan/): the JS-divergence view, training problems, and the Wasserstein fix.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): the chapter on generative adversarial networks, with clear figures.
