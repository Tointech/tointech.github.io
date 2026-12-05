---
title: Diffusion Models
status: seed
updated: 2026-12-05
order: 3
tags: [generative-models, deep-learning]
---
> **Why it matters.** Diffusion models generate images, audio and video by learning to undo noise: start from pure Gaussian noise and denoise step by step until a sample appears. They train with a simple, stable regression loss and are behind Stable Diffusion, DALL·E 3, Imagen and most current video models.

**Builds on:** [[Gaussian Distribution]] · [[Neural Networks]] · [[Autoencoders and VAEs]] · [[Generative Adversarial Networks]]<br>**Leads to:** [[Policy Gradients]] · [[CLIP]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Forward process: add a little [[Gaussian]] noise at each of $$T$$ steps, $$q(x_t \mid x_{t-1}) = \mathcal{N}(\sqrt{1-\beta_t}\, x_{t-1}, \beta_t I)$$, with the closed form $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \epsilon$$.
- Reverse process: a network $$\epsilon_\theta(x_t, t)$$ (usually a U-Net or Transformer) predicts the noise; the DDPM loss is just $$\lVert \epsilon - \epsilon_\theta(x_t, t) \rVert^2$$.
- Why this is a [[VAE]] with many latent layers: the ELBO view, and why it simplifies to noise prediction.
- Sampling: DDPM ancestral sampling vs DDIM (deterministic, fewer steps); the score-function view $$\nabla_x \log p(x)$$.
- Conditioning: a text encoder (often [[CLIP]]'s) plus classifier-free guidance for text-to-image; latent diffusion runs the process in a VAE latent space.

<figure class="nb-fig">
<div class="nb-widget" data-widget="diffusion" data-config='{"schedule":"linear","t":200}'></div>
<figcaption>Try it: the forward process on a 2-D two-moons dataset. Slide t from 0 to 1000 and the moons dissolve into a standard Gaussian; compare how fast the linear and cosine schedules remove the signal (ᾱ_t, right).</figcaption>
</figure>

## Learn more
- [Lilian Weng, "What are Diffusion Models?"](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): the forward/reverse processes, the loss derivation, DDIM and guidance.
- [CS236 Deep Generative Models](https://deepgenerativemodels.github.io/): score-based and diffusion model lectures/notes.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): the diffusion models chapter, derived step by step with figures.
