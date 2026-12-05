---
title: Generative Adversarial Networks
status: seed
updated: 2026-12-05
order: 2
tags: [generative-models, deep-learning]
aliases: [GAN]
---
> **Why it matters.** A GAN learns to generate data without ever writing down a likelihood: a generator tries to fool a discriminator, and the discriminator tries not to be fooled. This two-player game produced the first photorealistic faces and still underlies fast one-step generators and adversarial losses in image and audio models.

**Builds on:** [[Neural Networks]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Autoencoders and VAEs]]<br>**Leads to:** [[Diffusion Models]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The setup: generator $$G(z)$$ maps noise $$z \sim \mathcal{N}(0, I)$$ to a sample; discriminator $$D(x) \in (0, 1)$$ is a binary classifier (a [[Logistic Regression|logistic]] output) for "real vs fake".
- The minimax objective $$\min_G \max_D \; \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z}[\log(1 - D(G(z)))]$$, i.e. binary [[Cross-Entropy]] for $$D$$.
- Why it works: for the optimal $$D$$, the generator minimizes the Jensen–Shannon divergence between data and model distributions.
- The non-saturating generator loss $$-\log D(G(z))$$ and why the original one gives vanishing gradients early in training.
- Failure modes: mode collapse, oscillation, no likelihood to monitor; fixes in one line each (Wasserstein GAN, spectral normalization).
- Figure idea: 1-D toy where the generated density (orange) moves toward the data density (blue) while $$D(x)$$ flattens to 1/2.

## Learn more
- [CS236 Deep Generative Models notes](https://deepgenerativemodels.github.io/): the notes on generative adversarial networks.
- [Lilian Weng, "From GAN to WGAN"](https://lilianweng.github.io/posts/2017-08-20-gan/): the JS-divergence view, training problems, and the Wasserstein fix.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): the chapter on generative adversarial networks, with clear figures.
