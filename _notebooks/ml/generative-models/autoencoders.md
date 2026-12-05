---
title: Autoencoders and VAEs
status: seed
updated: 2026-12-05
order: 1
tags: [generative-models, deep-learning]
aliases: [VAE, Autoencoder]
---
> **Why it matters.** An autoencoder squeezes data through a small bottleneck and learns to rebuild it, which gives compact learned features; the variational autoencoder (VAE) turns that bottleneck into a probability distribution you can sample from, making it a true generative model. VAE-style latent spaces are also where modern image diffusion models (latent diffusion) do their work.

**Builds on:** [[Neural Networks]] · [[Principal Component Analysis]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[KL Divergence]]<br>**Leads to:** [[Generative Adversarial Networks]] · [[Diffusion Models]] · [[Contrastive Learning]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Plain autoencoder: encoder $$z = f(x)$$, decoder $$\hat{x} = g(z)$$, reconstruction loss $$\lVert x - \hat{x} \rVert^2$$; a linear autoencoder recovers the same subspace as [[PCA]].
- Why a plain autoencoder is not generative: the latent space has holes, so decoding a random $$z$$ gives garbage.
- The VAE: encoder outputs a Gaussian $$q_\phi(z \mid x) = \mathcal{N}(\mu, \sigma^2 I)$$, prior $$p(z) = \mathcal{N}(0, I)$$, and the ELBO $$\log p(x) \ge \mathbb{E}_{q}[\log p_\theta(x \mid z)] - \mathrm{KL}(q_\phi(z \mid x) \,\Vert\, p(z))$$ = reconstruction minus a [[KL Divergence|KL]] regularizer.
- The reparameterization trick $$z = \mu + \sigma \odot \epsilon$$, $$\epsilon \sim \mathcal{N}(0, I)$$, so gradients flow through sampling ([[Backpropagation]]).
- Closed-form KL between two Gaussians; why the encoder predicts $$\log \sigma^2$$ instead of $$\sigma$$ (positivity and numerical stability).
- Figure idea: encoder → $$(\mu, \sigma)$$ → sample $$z$$ → decoder, with the 2-D latent space of MNIST digits.

## Learn more
- [CS236 Deep Generative Models notes](https://deepgenerativemodels.github.io/): the notes on variational autoencoders and the ELBO.
- [Lilian Weng, "From Autoencoder to Beta-VAE"](https://lilianweng.github.io/posts/2018-08-12-vae/): a clean tour from autoencoders to VAEs and their variants.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 14 Autoencoders and ch. 20 Deep Generative Models.
