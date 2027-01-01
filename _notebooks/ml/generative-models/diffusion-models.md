---
title: Diffusion Models
updated: 2027-01-01
order: 3
tags: [generative-models, deep-learning]
---

> **Why it matters.** Diffusion models generate images, audio and video by learning to undo noise: start from pure Gaussian noise and denoise step by step until a sample appears. They train with a simple, stable regression loss (predict the noise that was added), avoid the adversarial game of [[Generative Adversarial Networks|GANs]] and the blur of [[VAE|VAEs]], and are behind Stable Diffusion, DALL·E 3, Imagen and most current video models.

**Builds on:** [[Gaussian Distribution]] · [[Neural Networks]] · [[Autoencoders and VAEs]] · [[Generative Adversarial Networks]]<br>**Leads to:** [[Flow Matching]] · [[Policy Gradients]] · [[CLIP]]
{: .nb-path}

## Generating by denoising

Destroying an image is easy: add a little Gaussian noise, then a little more, and after enough steps nothing of the image is left but a sample from $$\mathcal{N}(0, I)$$. Each single step changes the image only slightly, so each step should be easy to *undo* approximately: given a slightly noisy image, guess a slightly cleaner one. A **diffusion model** learns that one small undo step with a neural network, then generates by starting from pure noise and applying it hundreds of times.

The idea splits the hard problem (map noise to an image in one shot, as a GAN generator must) into many easy ones (remove a bit of noise), each trained by plain regression. It is a direct descendant of the denoising autoencoder ([[Autoencoders and VAEs]]): the network is a denoiser, trained at every noise level at once.

## The forward process

Fix a number of steps $$T$$ (DDPM, the 2020 model by Ho, Jain and Abbeel that made the approach practical, uses $$T = 1000$$) and a **noise schedule** $$\beta_1, \dots, \beta_T$$ of small variances. Starting from a data point $$x_0$$, each step is

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\big( \sqrt{1 - \beta_t} \, x_{t-1}, \; \beta_t I \big), \qquad \text{i.e.} \qquad x_t = \sqrt{1 - \beta_t} \, x_{t-1} + \sqrt{\beta_t} \, \epsilon_t, \quad \epsilon_t \sim \mathcal{N}(0, I) .
$$

**Why shrink by $$\sqrt{1 - \beta_t}$$?** To keep the variance fixed. If $$x_{t-1}$$ has variance 1 per coordinate, then

$$
\mathrm{Var}(x_t) = (1 - \beta_t) \cdot 1 + \beta_t = 1 .
$$

Without the shrink factor the variance would grow at every step; with it, the signal fades while the total scale stays put, and the end point is very close to a standard [[Gaussian]].

### Jumping to any step in closed form

Training needs noisy samples $$x_t$$ at random $$t$$, and simulating $$t$$ steps each time would be slow. Fortunately many small doses of Gaussian noise add up to one large dose, so we can jump there directly. With $$\alpha_t = 1 - \beta_t$$ and their product $$\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$$,

$$
x_t = \sqrt{\bar{\alpha}_t} \, x_0 + \sqrt{1 - \bar{\alpha}_t} \, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Why many small steps equal one big one</summary>

Do two steps:

$$
x_t = \sqrt{\alpha_t} \, x_{t-1} + \sqrt{1 - \alpha_t} \, \epsilon_t
$$

$$
= \sqrt{\alpha_t} \big( \sqrt{\alpha_{t-1}} \, x_{t-2} + \sqrt{1 - \alpha_{t-1}} \, \epsilon_{t-1} \big) + \sqrt{1 - \alpha_t} \, \epsilon_t
$$

$$
= \sqrt{\alpha_t \alpha_{t-1}} \, x_{t-2} + \Big( \sqrt{\alpha_t (1 - \alpha_{t-1})} \, \epsilon_{t-1} + \sqrt{1 - \alpha_t} \, \epsilon_t \Big) .
$$

The bracket is a sum of two independent zero-mean Gaussians, so it is Gaussian with variance $$\alpha_t (1 - \alpha_{t-1}) + (1 - \alpha_t) = 1 - \alpha_t \alpha_{t-1}$$. Two steps therefore look like one step with $$\alpha_t \alpha_{t-1}$$ in place of $$\alpha_t$$. Repeating this down to $$x_0$$ gives the formula above.

</details>

So $$x_t$$ is a weighted mix of the clean data and one fresh noise vector, with squared weights summing to 1. The single number $$\bar{\alpha}_t$$ is the fraction of signal variance left. For the DDPM linear schedule ($$\beta_t$$ from $$10^{-4}$$ to $$0.02$$), $$\bar{\alpha}_t$$ is about $$0.90$$ at $$t = 100$$, $$0.52$$ at $$t = 250$$, $$0.079$$ at $$t = 500$$ and $$4 \times 10^{-5}$$ at $$t = 1000$$: by the end, the signal's coefficient $$\sqrt{\bar{\alpha}_T} \approx 0.006$$ is negligible.

<figure class="nb-fig">
<div class="nb-widget" data-widget="diffusion" data-config='{"schedule":"linear","t":200}'></div>
<figcaption>Try it: the forward process on a 2-D two-moons dataset, each point moved to √ᾱ_t·x₀ + √(1−ᾱ_t)·ε. Slide t from 0 to 1000 and the moons dissolve into a standard Gaussian. With the linear schedule the shape is mostly gone by t ≈ 500 (ᾱ ≈ 0.08); switch to the cosine schedule (ᾱ ≈ 0.49 at t = 500) and the signal is removed more evenly across steps.</figcaption>
</figure>

The **cosine schedule** (Nichol and Dhariwal, 2021) defines $$\bar{\alpha}_t$$ directly as a squared cosine of $$t/T$$ (with a small offset), which falls slowly at both ends. The linear schedule wastes many of its last steps on images that are already pure noise; the cosine one spends them more usefully, which matters most for small images.

## The reverse process

To generate, we need the reverse steps $$q(x_{t-1} \mid x_t)$$. These depend on the whole data distribution (which images could have produced this noisy one?) and are intractable. Two facts make learning them feasible.

<figure class="nb-fig">
<img src="/assets/img/notebook/diffusion-models-ddpm-chain.png" alt="A chain of nodes from x_T on the left through x_t and x_{t-1} to x_0 on the right, joined by right-pointing arrows. The arrow from x_t to x_{t-1} is labelled p_theta(x_{t-1} given x_t); a dashed arrow back from x_{t-1} to x_t is labelled q(x_t given x_{t-1}). Thumbnails under x_T, x_{t-1} and x_0 show pure noise, a noisy face and a clean face photograph." width="680" loading="lazy">
<figcaption>Figure 1. Diffusion as a chain of latent variables, from pure noise x_T (left) to data x_0 (right). The forward step q(x_t | x_{t−1}) (dashed) adds a little noise and is fixed; generation runs the learned reverse step p_θ(x_{t−1} | x_t) (solid) from noise to an image. The thumbnails show one image at three points of the chain.
<span class="nb-credit">Source: Ho, Jain and Abbeel (2020), <a href="https://arxiv.org/abs/2006.11239">Denoising Diffusion Probabilistic Models</a>, Fig. 2.</span></figcaption>
</figure>

**Small steps have Gaussian reverses.** When $$\beta_t$$ is small, the reverse step is close to a Gaussian, so the model can take the form

$$
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\big( \mu_\theta(x_t, t), \; \sigma_t^2 I \big) ,
$$

with a network computing the mean and a fixed variance $$\sigma_t^2$$ (DDPM uses $$\sigma_t^2 = \beta_t$$).

**Given $$x_0$$, the reverse step is known exactly.** From $$x_t$$ alone we cannot tell which clean image we started from. During training we can, because we made $$x_t$$ ourselves from a known $$x_0$$. So during training we can compute where the chain most likely was one step earlier, and use that as the answer the network should give. Bayes' rule on Gaussians ([[Bayes' Theorem]], [[Gaussian Distribution]]) gives a Gaussian

$$
q(x_{t-1} \mid x_t, x_0) = \mathcal{N}\big( \tilde{\mu}_t(x_t, x_0), \; \tilde{\beta}_t I \big),
\qquad
\tilde{\mu}_t = \frac{\sqrt{\bar{\alpha}_{t-1}} \, \beta_t}{1 - \bar{\alpha}_t} \, x_0 + \frac{\sqrt{\alpha_t} \, (1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} \, x_t ,
$$

with $$\tilde{\beta}_t = \beta_t (1 - \bar{\alpha}_{t-1}) / (1 - \bar{\alpha}_t)$$. The formula for the mean looks heavy, but it only mixes two points: where we came from ($$x_0$$) and where we are ($$x_t$$). At $$t = 250$$ of the linear schedule, the weight on $$x_0$$ is 0.008 and the weight on $$x_t$$ is 0.992. One reverse step therefore stays close to $$x_t$$ and moves slightly toward the clean image.

## Why the loss is just noise prediction

### A VAE with many latent layers

The loss we will reach is short: predict the noise. This section shows where it comes from, in two stages. First, training turns out to mean predicting the mean of each reverse step. Then the only unknown in that mean turns out to be the noise.

A diffusion model is like a [[VAE]] with a whole chain of latents, $$x_1, \dots, x_T$$, instead of one. There is one difference: the "encoder" $$q$$ is fixed (it just adds noise), and only the decoder $$p_\theta$$ is learned. So we can use the same bound, the ELBO, as in [[Autoencoders and VAEs]]:

1. The Jensen argument gives one bound for the whole chain.
2. To get one term per step, turn every forward step after the first around with Bayes' rule: $$q(x_t \mid x_{t-1}) = q(x_{t-1} \mid x_t, x_0) \, q(x_t \mid x_0) / q(x_{t-1} \mid x_0)$$.
3. When all steps are multiplied together, the fractions $$q(x_t \mid x_0) / q(x_{t-1} \mid x_0)$$ cancel between neighbouring steps.

What is left is

$$
-\log p_\theta(x_0) \le \mathbb{E}_q \Big[ \mathrm{KL}\big( q(x_T \mid x_0) \,\Vert\, p(x_T) \big) + \sum_{t=2}^{T} \mathrm{KL}\big( q(x_{t-1} \mid x_t, x_0) \,\Vert\, p_\theta(x_{t-1} \mid x_t) \big) - \log p_\theta(x_0 \mid x_1) \Big] .
$$

Read the three parts from left to right:

- The first compares the end of the noising chain with $$p(x_T) = \mathcal{N}(0, I)$$. It has no parameters, so training ignores it.
- The sum has one term per step. It asks the learned reverse step to match the exact one from the previous section.
- The last is a small reconstruction term.

Each term of the sum is a KL between two Gaussians **with fixed variances**. Two such Gaussians can only differ in where they are centred, so the KL reduces to a squared distance between their means:

$$
\mathrm{KL} = \frac{1}{2 \sigma_t^2} \big\lVert \tilde{\mu}_t(x_t, x_0) - \mu_\theta(x_t, t) \big\rVert^2 + \text{const} .
$$

So every step is a regression: predict the posterior mean $$\tilde{\mu}_t$$.

### From means to noise

The target $$\tilde{\mu}_t$$ contains $$x_0$$, which the network does not see. But it does see $$x_t$$, and $$x_t$$ is a mix of $$x_0$$ and noise in known proportions. So knowing the noise is the same as knowing $$x_0$$. For example, with $$\bar{\alpha}_t = 0.64$$ the mix is $$x_t = 0.8 \, x_0 + 0.6 \, \epsilon$$. If $$x_t = 2.2$$ and the noise was $$\epsilon = 1$$, then $$x_0 = (2.2 - 0.6)/0.8 = 2$$.

In general, $$x_0 = \big( x_t - \sqrt{1 - \bar{\alpha}_t} \, \epsilon \big) / \sqrt{\bar{\alpha}_t}$$. Substitute this into $$\tilde{\mu}_t$$ and simplify (the coefficients of $$x_t$$ combine using $$\bar{\alpha}_t = \alpha_t \bar{\alpha}_{t-1}$$):

$$
\tilde{\mu}_t = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \epsilon \right) .
$$

The network sees $$x_t$$, so the only unknown in this target is $$\epsilon$$. Choose the same form for the model, with a network $$\epsilon_\theta$$ that predicts the noise:

$$
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \epsilon_\theta(x_t, t) \right) .
$$

The two means now differ only through $$\epsilon - \epsilon_\theta$$, so each KL term becomes a noise-prediction error with weight $$\beta_t^2 / \big( 2 \sigma_t^2 \alpha_t (1 - \bar{\alpha}_t) \big)$$.

These weights are very uneven. For the schedule above (with $$\sigma_t^2 = \beta_t$$) the weight is 0.5 at $$t = 1$$, 0.07 at $$t = 10$$ and about 0.01 or less from $$t = 100$$ on. An error at $$t = 1$$, where the image is almost clean, counts about 50 times as much as the same error at $$t = 100$$.

Ho et al. found that **dropping the weights** works better for sample quality: the network then spends less effort on almost clean images and more on the harder, noisier ones. The result is the famous simple loss:

$$
L_{\text{simple}} = \mathbb{E}_{x_0, \, t, \, \epsilon} \Big[ \big\lVert \epsilon - \epsilon_\theta\big( \sqrt{\bar{\alpha}_t} \, x_0 + \sqrt{1 - \bar{\alpha}_t} \, \epsilon, \; t \big) \big\rVert^2 \Big] .
$$

**One training step:** take a data point $$x_0$$; draw $$t$$ uniformly from $$\{1, \dots, T\}$$ and $$\epsilon \sim \mathcal{N}(0, I)$$; form $$x_t$$ in one line; ask the network to predict $$\epsilon$$ from $$(x_t, t)$$; take a gradient step on the squared error. Training needs no adversary, no sampling chain and no approximate posterior. That simplicity, and the resulting stability, is a large part of why diffusion won.

Predicting $$\epsilon$$ is one of several equivalent targets: predicting $$x_0$$ or the "velocity" $$v = \sqrt{\bar{\alpha}_t} \, \epsilon - \sqrt{1 - \bar{\alpha}_t} \, x_0$$ carries the same information (given $$x_t$$, any one determines the others), but the choice changes how errors are weighted across noise levels, and different models use different ones.

## Sampling

### Ancestral sampling (DDPM)

Start from $$x_T \sim \mathcal{N}(0, I)$$ and for $$t = T, \dots, 1$$ draw from the learned reverse step:

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \epsilon_\theta(x_t, t) \right) + \sigma_t z, \qquad z \sim \mathcal{N}(0, I)
$$

(no noise at the last step). Each step subtracts a little of the predicted noise and adds some fresh noise back; on balance the noise level drops slightly. The cost is the problem: 1,000 network evaluations per sample, against one for a GAN.

<figure class="nb-fig">
<img src="/assets/img/notebook/diffusion-models-learned-reverse.png" alt="Left, a heat map of density over values from −3 to 3 (horizontal) and steps from z_100 at the bottom to x at the top, with several jagged light paths rising from bottom to top and three marked points z*_20, z*_10 and z*_3. Right, three plots at steps 3, 10 and 20, each with a narrow orange curve and a narrow cyan curve near the marked point, above broad, low marginal curves; the two narrow curves nearly coincide at steps 20 and 10, while at step 3 the cyan one is wider and has two bumps." width="640" loading="lazy">
<figcaption>Figure 2. Sampling with a trained model on 1-D data. (a) Time runs upwards, from noise at the bottom to data at the top; the background shows where the model puts its probability, and each light curve is one sample finding its way. (b) One reverse step at the three dots in (a): the learned distribution (orange) is close to the true one (cyan), and both are narrow, because each step removes only a little noise. The book writes z_t for what this note calls x_t. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 18.7. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

### Faster sampling with DDIM

DDIM (Song, Meng and Ermon, 2020) observes that the training loss only involves the marginals $$q(x_t \mid x_0)$$, not the step-by-step chain, so other reverse processes with the same marginals can use the same trained network. Its deterministic version does, at each step:

1. estimate the clean image from the noise prediction, $$\hat{x}_0 = \big( x_t - \sqrt{1 - \bar{\alpha}_t} \, \epsilon_\theta \big) / \sqrt{\bar{\alpha}_t}$$;
2. jump to an earlier step $$s < t$$ by re-noising that estimate with the *same* predicted noise, $$x_s = \sqrt{\bar{\alpha}_s} \, \hat{x}_0 + \sqrt{1 - \bar{\alpha}_s} \, \epsilon_\theta$$.

Because $$s$$ can be far below $$t$$, 20 to 50 steps often give good samples. And because no fresh noise is added, the map from $$x_T$$ to the image is deterministic: the same starting noise gives the same image, and nearby noises give similar images.

## The score-function view

There is a second way to see what $$\epsilon_\theta$$ learns: it points the way back to likely images.

The **score** of a density is the gradient of its log, $$\nabla_x \log p(x)$$. Like every gradient it points uphill, so at each point $$x$$ it is an arrow toward regions of higher probability.

**One clean image.** Use the numbers from above: $$x_0 = 2$$ and $$\bar{\alpha}_t = 0.64$$. The noisy values are then spread around $$0.8 \cdot 2 = 1.6$$ with variance 0.36. The noise $$\epsilon = 1$$ took us to $$x_t = 2.2$$, which is above the centre, so the score there must point down. It is $$-(2.2 - 1.6)/0.36 = -1.67$$, the same as $$-\epsilon / 0.6$$. In general,

$$
\nabla_{x_t} \log q(x_t \mid x_0) = -\frac{x_t - \sqrt{\bar{\alpha}_t} \, x_0}{1 - \bar{\alpha}_t} = -\frac{\epsilon}{\sqrt{1 - \bar{\alpha}_t}} .
$$

So the score is the noise, rescaled and with its sign flipped. The noise points from the clean image toward the noisy one, and the score points back.

**All images together.** In practice many different $$x_0$$ could have produced the same $$x_t$$. A squared-error regression answers with the average over them, so the trained network estimates the score of the whole noisy data distribution:

$$
\epsilon_\theta(x_t, t) \approx -\sqrt{1 - \bar{\alpha}_t} \; \nabla_{x_t} \log p_t(x_t) .
$$

This is **denoising score matching**, and it connects diffusion to score-based models (Song and Ermon). In that view, sampling starts from noise and follows the score uphill, with a little noise added at each move (this is called Langevin dynamics), while the noise level is lowered.

**Very many small steps.** If the steps become infinitely small, the forward process becomes a stochastic differential equation: an equation for a path that is pushed by noise at every moment. There is also an equation without any noise, an ordinary differential equation (ODE), that gives the same distribution $$p_t$$ at every noise level. It is called the "probability flow" ODE, and DDIM follows it in discrete steps. Many newer models train a network to predict the velocity of such an ODE directly, and the training recipe stays the same regression on noisy samples. This is the subject of the next note, [[Flow Matching]].

## Conditioning and classifier-free guidance

To generate from a text prompt $$c$$, give the network the prompt as an extra input, $$\epsilon_\theta(x_t, t, c)$$. A text encoder turns the prompt into a sequence of token vectors, and the denoiser reads them through cross-[[Attention|attention]] (image features are the queries, text tokens the keys and values). Stable Diffusion's first versions use the text encoder of [[CLIP]]; Imagen uses a large pretrained language model (T5).

Conditioning alone gives samples that follow the prompt only loosely. **Classifier-free guidance** (Ho and Salimans) makes the prompt count more.

The idea is to ask the network twice at each step: once with the prompt and once without. The difference between the two answers shows what the prompt changes, and we exaggerate that difference. Suppose that for one coordinate the network predicts 0.1 without the prompt and 0.3 with it. The prompt adds 0.2. With a guidance scale $$w = 7.5$$ we use $$0.1 + 7.5 \cdot 0.2 = 1.6$$ instead of 0.3. In general, with $$\varnothing$$ for the empty prompt,

$$
\hat{\epsilon} = \epsilon_\theta(x_t, t, \varnothing) + w \, \big( \epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \varnothing) \big) .
$$

With $$w = 1$$ this is ordinary conditional sampling; $$w > 1$$ pushes harder in the direction that the prompt changes the prediction. One network can give both answers because, during training, $$c$$ is replaced by the empty prompt for a random fraction of the examples, e.g. 10%.

**What it costs.** Guidance trades diversity for fidelity: the samples match the prompt more strongly but look more alike. It also doubles the cost per step, since both predictions are needed. Typical text-to-image scales are well above 1 (Stable Diffusion's default is 7.5).

**In terms of the score.** By [[Bayes' Theorem]], $$\log p(x \mid c) - \log p(x) = \log p(c \mid x) + \text{const}$$. So the difference between the two predictions is $$\nabla \log p(c \mid x_t)$$ up to scale: the direction in which the image fits the prompt better.

Papers differ in how they write $$w$$. Ho and Salimans write the same rule as $$(1 + w) \, \epsilon_\theta(x_t, t, c) - w \, \epsilon_\theta(x_t, t, \varnothing)$$, so their $$w$$ is one less than ours, and their $$w = 0$$ is plain conditional sampling. Check the convention before comparing scales.

## Architecture and latent diffusion

The denoiser must map an image to an image of the same size, so the classic choice is a **U-Net** ([[CNN]]): a convolutional encoder–decoder with skip connections between equal resolutions, [[Residual Connections|residual blocks]], self-attention at low resolutions, and the time step $$t$$ fed in as an embedding (sinusoidal, as in [[Positional Encoding]]) that modulates every block. Newer models replace the U-Net with a Transformer over image patches (the Diffusion Transformer, DiT), which scales like a [[Vision Transformer]].

Running hundreds of steps on full-resolution pixels is expensive. **Latent diffusion** (the basis of Stable Diffusion) first trains an autoencoder that compresses a 512×512×3 image to a 64×64×4 latent, 48 times fewer numbers ([[Autoencoders and VAEs]]), and runs the entire diffusion process in that latent space; the decoder turns the final latent into pixels once. The autoencoder removes imperceptible detail, and the diffusion model spends its capacity on content and composition.

<figure class="nb-fig">
<img src="/assets/img/notebook/diffusion-models-latent-diffusion.png" alt="Architecture diagram in three regions. Pixel space (red): an encoder E maps x to a latent z, and a decoder D maps a latent back to x-tilde. Latent space (green): a diffusion process takes z to z_T, and a denoising U-Net epsilon_theta with Q, K, V cross-attention blocks and skip connections maps z_T to z_{T-1}, repeated T−1 times. Conditioning (grey): semantic maps, text, representations or images pass through an encoder tau_theta whose output feeds the cross-attention blocks or is concatenated to the input." width="600" loading="lazy">
<figcaption>Figure 3. Latent diffusion. An encoder ℰ compresses the image x to a latent z; the forward process and the denoising U-Net ε_θ work entirely on latents, and the decoder 𝒟 turns the final latent into pixels once. Conditioning inputs (text, semantic maps, images) are encoded by τ_θ and enter the U-Net through cross-attention (the Q/KV blocks) or by concatenation.
<span class="nb-credit">Source: Rombach et al. (2021), <a href="https://arxiv.org/abs/2112.10752">High-Resolution Image Synthesis with Latent Diffusion Models</a>, Fig. 3.</span></figcaption>
</figure>

Diffusion also links to reinforcement learning, the next chapter. The chain of denoising steps can be treated as a sequence of actions, which lets a trained model be fine-tuned with [[Policy Gradients]] to maximize a reward (aesthetic scores, prompt alignment), and diffusion models are used in robotics to model multi-modal action distributions.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A scalar data point $$x_0 = 2$$ is noised to a step with $$\bar\alpha_t = 0.64$$ using $$\epsilon = 0.5$$. What is $$x_t$$, and what estimate of $$x_0$$ does a network that predicts this $$\epsilon$$ exactly give back?</summary>

$$x_t = \sqrt{0.64} \cdot 2 + \sqrt{0.36} \cdot 0.5 = 1.6 + 0.3 = 1.9$$. Inverting, $$\hat x_0 = (1.9 - 0.6 \cdot 0.5)/0.8 = 1.6/0.8 = 2$$: knowing the noise is the same as knowing the clean data.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does each forward step shrink the image by $$\sqrt{1 - \beta_t}$$ before adding noise of variance $$\beta_t$$?</summary>

To keep the variance fixed: with unit-variance input, $$(1 - \beta_t) + \beta_t = 1$$. Without the shrink the variance would grow at every step; with it the signal fades while the scale stays put, and the chain ends very close to a standard Gaussian, which is what sampling starts from.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Does training a DDPM with $$T = 1000$$ require running the noising chain step by step, or the sampling chain, for every training image?</summary>

Neither. The closed form $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$ jumps to a random step in one line, and the network is evaluated once per example to predict $$\epsilon$$. The 1,000 steps are paid only at sampling time (see [Why the loss is just noise prediction](#why-the-loss-is-just-noise-prediction)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">At one step, the unconditional noise prediction for a coordinate is 0.2 and the prompt-conditioned one is 0.5. What does classifier-free guidance with $$w = 3$$ use?</summary>

$$\hat\epsilon = 0.2 + 3 \cdot (0.5 - 0.2) = 1.1$$. Guidance extrapolates past the conditional prediction, pushing harder in the direction the prompt changes it.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can DDIM sample in 20 to 50 steps with a network trained for a 1,000-step DDPM, without retraining?</summary>

The training loss depends only on the marginals $$q(x_t \mid x_0)$$, not on the step-by-step chain. Any reverse process with the same marginals can use the same noise predictor, and DDIM's deterministic one estimates $$\hat x_0$$ and jumps directly to a much earlier step.

</details>

## Learn more

- [Lilian Weng, "What are Diffusion Models?"](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): the forward/reverse processes, the loss derivation, DDIM and guidance.
- [CS236 Deep Generative Models](https://deepgenerativemodels.github.io/): score-based and diffusion model lectures/notes.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): the diffusion models chapter, derived step by step with figures.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Ancestral sampling with a trained model on 1-D data, T = 100.

(a) The heat map is the model's marginal density at each step (noise z\_100 at the bottom, data x at the top); the light curves are sampling paths, each started from a standard normal draw and moved up by repeated draws from the learned reverse step.

(b) At three points z\_t\* (the dots in a), the learned reverse distribution Pr(z\_{t−1} \| z\_t\*) (orange) is close to the true one q(z\_{t−1} \| z\_t\*) (cyan): nearly identical at steps 20 and 10, while at step 3 the true one has two bumps that a single Gaussian cannot follow. Both are far narrower than the marginal: each step removes only a little noise. The book writes z\_t for what this note calls x\_t.

</div>
