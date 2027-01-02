---
title: Diffusion Models
updated: 2027-01-02
order: 3
tags: [generative-models, deep-learning]
---

> **Why it matters.** Diffusion models generate images, audio and video by learning to remove noise. They start from random numbers and remove a little noise at each step, until an image is left. Their loss is a squared error: a network looks at a noisy image and predicts the noise that was added. So there is no game between two networks as in [[Generative Adversarial Networks|GANs]], and the images are sharper than those of a [[VAE]]. The image generators Stable Diffusion, DALL·E 3 and Imagen are diffusion models, and so are many video generators.

**Builds on:** [[Gaussian Distribution]] · [[Neural Networks]] · [[Autoencoders and VAEs]] · [[Generative Adversarial Networks]]<br>**Leads to:** [[Flow Matching]] · [[Policy Gradients]] · [[CLIP]]
{: .nb-path}

## Generating by denoising

It is easy to destroy an image. Add a small random number from a Gaussian to every pixel, then do it again. After many steps, nothing of the image can be seen any more, and every pixel is a random number from $$\mathcal{N}(0, 1)$$. Each single step changes the image only a little. So it should be possible to *undo* one step approximately: given a noisy image, guess a slightly cleaner one. A **diffusion model** is a neural network that learns this small step back. To generate an image, it starts from pure noise and applies the step many times, up to a thousand in the first models.

A GAN generator must turn noise into an image in one go. A diffusion model divides this hard task into many easier ones, each of which removes only a little noise, and learns them with a squared error. The denoising autoencoder ([[Autoencoders and VAEs]]) already used the same idea: a network gets a noisy input and returns the clean one. Here one network is trained for all amounts of noise, from very little to pure noise.

## The forward process

The steps that add noise are called the **forward process**. We choose the number of steps $$T$$. DDPM, the model of Ho, Jain and Abbeel (2020) that this note follows, uses $$T = 1000$$. We also choose how much noise each step adds: step $$t$$ uses Gaussian noise with a small variance $$\beta_t$$. The list $$\beta_1, \dots, \beta_T$$ is called the **noise schedule**.

Let $$x_0$$ be a clean data point, for example an image written as a vector of pixel values, and $$x_t$$ the noisy version after $$t$$ steps. Each step first makes the old value a little smaller and then adds noise. The line below says this twice: on the left as the distribution $$q$$ of the new value, on the right as a recipe for computing it with a noise vector $$\epsilon_t$$.

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\big( \sqrt{1 - \beta_t} \, x_{t-1}, \; \beta_t I \big), \qquad \text{i.e.} \qquad x_t = \sqrt{1 - \beta_t} \, x_{t-1} + \sqrt{\beta_t} \, \epsilon_t, \quad \epsilon_t \sim \mathcal{N}(0, I) .
$$

For example, with $$\beta_t = 0.02$$, a pixel value of 0.5 and a random number $$\epsilon_t = 1$$, the new value is $$\sqrt{0.98} \cdot 0.5 + \sqrt{0.02} \cdot 1 \approx 0.495 + 0.141 = 0.636$$.

**Why shrink by $$\sqrt{1 - \beta_t}$$?** To keep the variance at 1. Multiplying by a number multiplies the variance by its square, and the variances of independent parts add. The data are scaled beforehand so that each entry has a variance of about 1. If $$x_{t-1}$$ has variance 1 in each entry, then

$$
\mathrm{Var}(x_t) = (1 - \beta_t) \cdot 1 + \beta_t = 1 .
$$

Without the shrinking, the variance would grow at every step. With it, the part that comes from the image becomes smaller and the part that comes from the noise becomes larger, while the total variance stays 1. At the end almost only noise is left, so $$x_T$$ almost follows a standard [[Gaussian]].

### Jumping to any step in closed form

For training we need noisy images $$x_t$$ for random $$t$$. Computing up to 1,000 steps for each of them would be slow, but it is not necessary. The sum of independent Gaussian noises is again Gaussian noise, so many small steps can be replaced by one large one. Write $$\alpha_t = 1 - \beta_t$$ for the part of the variance that step $$t$$ keeps, and $$\bar{\alpha}_t = \alpha_1 \alpha_2 \cdots \alpha_t$$ for the product of these numbers over the first $$t$$ steps. Then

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

The bracket is a sum of two independent Gaussians with mean 0. So it is a Gaussian whose variance is the sum of the two variances, $$\alpha_t (1 - \alpha_{t-1}) + (1 - \alpha_t) = 1 - \alpha_t \alpha_{t-1}$$. Two steps therefore look like one step with $$\alpha_t \alpha_{t-1}$$ in place of $$\alpha_t$$. Repeating this down to $$x_0$$ gives the formula above.

</details>

So $$x_t$$ is a mix of the clean data and one noise vector $$\epsilon$$. The number $$\bar{\alpha}_t$$ says how much of the variance of $$x_t$$ still comes from the clean data, and the rest, $$1 - \bar{\alpha}_t$$, comes from the noise.

In DDPM, $$\beta_t$$ grows in equal steps from $$10^{-4}$$ at $$t = 1$$ to $$0.02$$ at $$t = 1000$$ (a linear schedule). Multiplying the numbers $$\alpha_t$$ gives $$\bar{\alpha}_t \approx 0.90$$ at $$t = 100$$, $$0.52$$ at $$t = 250$$, $$0.079$$ at $$t = 500$$ and $$4 \times 10^{-5}$$ at $$t = 1000$$. At the end, the clean image is multiplied by only $$\sqrt{\bar{\alpha}_T} \approx 0.006$$, so almost nothing of it is left.

<figure class="nb-fig">
<div class="nb-widget" data-widget="diffusion" data-config='{"schedule":"linear","t":200}'></div>
<figcaption>Try it: the forward process on points in the plane that form two half-moons. Each point x₀ is moved to √ᾱ_t·x₀ + √(1−ᾱ_t)·ε. Slide t from 0 to 1000, and the moons turn into a standard Gaussian. With the linear schedule, the shape can hardly be seen from t ≈ 500 on (ᾱ ≈ 0.08). With the cosine schedule, explained below, about half of the variance still comes from the data at t = 500 (ᾱ ≈ 0.49).</figcaption>
</figure>

The **cosine schedule** (Nichol and Dhariwal, 2021) does not choose the $$\beta_t$$ but $$\bar{\alpha}_t$$ itself. It follows the square of a cosine, which falls from 1 at $$t = 0$$ to 0 at $$t = T$$, slowly at both ends and faster in the middle. (A small shift is added so that the first steps are not too small.) With the linear schedule, the images of the last few hundred steps are almost pure noise: at $$t = 700$$, $$\bar{\alpha}_t$$ is only 0.007. These steps help little. With the cosine schedule, it is still 0.20 there. The authors found that this matters most for small images.

## The reverse process

To generate, we must go backwards: given $$x_t$$, draw a slightly cleaner $$x_{t-1}$$. The right distribution for this is $$q(x_{t-1} \mid x_t)$$. We cannot compute it, because it depends on which clean images could have led to this noisy one, and for that we would have to know the distribution of all images. But a network can learn it, thanks to two facts.

<figure class="nb-fig">
<img src="/assets/img/notebook/diffusion-models-ddpm-chain.png" alt="A chain of nodes from x_T on the left through x_t and x_{t-1} to x_0 on the right, joined by right-pointing arrows. The arrow from x_t to x_{t-1} is labelled p_theta(x_{t-1} given x_t); a dashed arrow back from x_{t-1} to x_t is labelled q(x_t given x_{t-1}). Thumbnails under x_T, x_{t-1} and x_0 show pure noise, a noisy face and a clean face photograph." width="680" loading="lazy">
<figcaption>Figure 1. The chain of noisy versions, from pure noise x_T (left) to the clean image x_0 (right). The forward step q(x_t | x_{t−1}) (dashed, to the left) adds a little noise, and nothing in it is learned. Generation uses the learned reverse step p_θ(x_{t−1} | x_t) (solid, to the right). The small pictures show one image at three points of the chain.
<span class="nb-credit">Source: Ho, Jain and Abbeel (2020), <a href="https://arxiv.org/abs/2006.11239">Denoising Diffusion Probabilistic Models</a>, Fig. 2.</span></figcaption>
</figure>

**The reverse of a small step is almost Gaussian.** If $$\beta_t$$ is small, $$q(x_{t-1} \mid x_t)$$ is close to a Gaussian. So the model, with weights $$\theta$$, can also use a Gaussian for each step back:

$$
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\big( \mu_\theta(x_t, t), \; \sigma_t^2 I \big) .
$$

Only its mean $$\mu_\theta(x_t, t)$$ is learned. A network computes it from the noisy image and the step number $$t$$. The variance $$\sigma_t^2$$ is fixed in advance. DDPM uses $$\sigma_t^2 = \beta_t$$, the same variance as in the forward step.

**Given $$x_0$$, the reverse step is known exactly.** From $$x_t$$ alone we cannot tell which clean image we started from. During training we can, because we made $$x_t$$ ourselves from a known $$x_0$$. So during training we can compute where the chain most likely was one step earlier, and use that as the answer the network should give. Bayes' rule on Gaussians ([[Bayes' Theorem]], [[Gaussian Distribution]]) gives a Gaussian

$$
q(x_{t-1} \mid x_t, x_0) = \mathcal{N}\big( \tilde{\mu}_t(x_t, x_0), \; \tilde{\beta}_t I \big),
\qquad
\tilde{\mu}_t = \frac{\sqrt{\bar{\alpha}_{t-1}} \, \beta_t}{1 - \bar{\alpha}_t} \, x_0 + \frac{\sqrt{\alpha_t} \, (1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} \, x_t ,
$$

with the variance $$\tilde{\beta}_t = \beta_t (1 - \bar{\alpha}_{t-1}) / (1 - \bar{\alpha}_t)$$. The formula for the mean $$\tilde{\mu}_t$$ is long, but it only mixes two points: the clean image $$x_0$$, where we started, and the noisy image $$x_t$$, where we are now. All other symbols are known numbers from the noise schedule. At $$t = 250$$ of the linear schedule, the weight on $$x_0$$ is 0.008 and the weight on $$x_t$$ is 0.992. One reverse step therefore stays close to $$x_t$$ and moves slightly toward the clean image.

## Why the loss is just noise prediction

### A VAE with many latent layers

The final loss is short: the network predicts the noise, and we measure the squared error. This section shows where it comes from, in two stages. First we see that the network should predict the mean of each reverse step. Then we see that the only unknown thing in this mean is the noise.

A [[VAE]] has an encoder that turns $$x$$ into a code $$z$$, and a decoder that turns $$z$$ back into $$x$$. In a diffusion model, the noisy versions $$x_1, \dots, x_T$$ play the role of the code. The forward process $$q$$ is the encoder, but it only adds noise, so there is nothing to learn in it. The reverse steps $$p_\theta$$ are the decoder. So we can use the same lower bound on the likelihood as in [[Autoencoders and VAEs]], the ELBO:

1. Jensen's inequality gives one bound for the whole chain, just as for a single code.
2. The bound compares forward steps with reverse steps, which go in opposite directions. So we turn every forward step after the first around with Bayes' rule: $$q(x_t \mid x_{t-1}) = q(x_{t-1} \mid x_t, x_0) \, q(x_t \mid x_0) / q(x_{t-1} \mid x_0)$$.
3. When all steps are multiplied together, most of the fractions $$q(x_t \mid x_0) / q(x_{t-1} \mid x_0)$$ cancel, because the numerator of one step is the denominator of the next.

With a minus sign in front, the lower bound becomes an upper bound on $$-\log p_\theta(x_0)$$, which training makes small ($$\mathbb{E}_q$$ is the average over the random noise of the forward process):

$$
-\log p_\theta(x_0) \le \mathbb{E}_q \Big[ \mathrm{KL}\big( q(x_T \mid x_0) \,\Vert\, p(x_T) \big) + \sum_{t=2}^{T} \mathrm{KL}\big( q(x_{t-1} \mid x_t, x_0) \,\Vert\, p_\theta(x_{t-1} \mid x_t) \big) - \log p_\theta(x_0 \mid x_1) \Big] .
$$

Read the three parts from left to right:

- The first compares the distribution at the end of the forward process with $$p(x_T) = \mathcal{N}(0, I)$$, from which generation starts. It contains no weights, so training cannot change it, and we can leave it out.
- The sum has one [[KL Divergence]] for each step. It is small when the learned reverse step is close to the exact one from the previous section.
- The last part says how well the very last step gives back the clean image. It is the reconstruction term of the VAE, for one step out of $$T$$.

Each term of the sum compares two Gaussians **whose variances are fixed numbers**. Training can only move the mean of the learned one. So the KL divergence is a squared distance between the two means, plus a constant that does not depend on the weights:

$$
\mathrm{KL} = \frac{1}{2 \sigma_t^2} \big\lVert \tilde{\mu}_t(x_t, x_0) - \mu_\theta(x_t, t) \big\rVert^2 + \text{const} .
$$

So at every step, the network has to predict the mean $$\tilde{\mu}_t$$ of the exact reverse step, and the loss is a squared error.

### From means to noise

The target $$\tilde{\mu}_t$$ contains $$x_0$$, which the network does not see. But it does see $$x_t$$, and $$x_t$$ is a mix of $$x_0$$ and noise in known proportions. So knowing the noise is the same as knowing $$x_0$$. For example, with $$\bar{\alpha}_t = 0.64$$ the mix is $$x_t = 0.8 \, x_0 + 0.6 \, \epsilon$$. If $$x_t = 2.2$$ and the noise was $$\epsilon = 1$$, then $$x_0 = (2.2 - 0.6)/0.8 = 2$$.

In general, $$x_0 = \big( x_t - \sqrt{1 - \bar{\alpha}_t} \, \epsilon \big) / \sqrt{\bar{\alpha}_t}$$. Put this into the formula for $$\tilde{\mu}_t$$. Then $$x_t$$ appears twice, and with $$\bar{\alpha}_t = \alpha_t \bar{\alpha}_{t-1}$$ its two factors add up to $$1/\sqrt{\alpha_t}$$:

$$
\tilde{\mu}_t = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \epsilon \right) .
$$

The network sees $$x_t$$, so the only unknown in this target is $$\epsilon$$. Choose the same form for the model, with a network $$\epsilon_\theta$$ that predicts the noise:

$$
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \epsilon_\theta(x_t, t) \right) .
$$

In the difference of the two means, $$x_t$$ cancels, and what is left is $$\epsilon - \epsilon_\theta$$ times the factor $$\beta_t / \big(\sqrt{\alpha_t} \sqrt{1 - \bar{\alpha}_t}\big)$$. The KL term squares this and divides by $$2 \sigma_t^2$$. So each KL term is the squared error of the predicted noise, multiplied by the weight $$\beta_t^2 / \big( 2 \sigma_t^2 \alpha_t (1 - \bar{\alpha}_t) \big)$$.

These weights are very different from step to step. For the linear schedule above (with $$\sigma_t^2 = \beta_t$$) the weight is 0.5 at $$t = 1$$, 0.07 at $$t = 10$$ and about 0.01 or less from $$t = 100$$ on. An error at $$t = 1$$, where the image is almost clean, counts about 50 times as much as the same error at $$t = 100$$.

Ho et al. found that the generated images look better **without these weights**, when every step counts the same. Their explanation is that the network then pays less attention to almost clean images, where there is little noise to remove, and more to the noisier ones, which are harder. This gives the loss used in practice, an average over random images $$x_0$$, random steps $$t$$ and random noise $$\epsilon$$:

$$
L_{\text{simple}} = \mathbb{E}_{x_0, \, t, \, \epsilon} \Big[ \big\lVert \epsilon - \epsilon_\theta\big( \sqrt{\bar{\alpha}_t} \, x_0 + \sqrt{1 - \bar{\alpha}_t} \, \epsilon, \; t \big) \big\rVert^2 \Big] .
$$

**One training step:** take a data point $$x_0$$; draw a step $$t$$ from 1 to $$T$$, all equally likely, and a noise vector $$\epsilon \sim \mathcal{N}(0, I)$$; compute $$x_t$$ with the formula that jumps to step $$t$$; let the network predict $$\epsilon$$ from $$x_t$$ and $$t$$; compute the squared error and take a gradient step. There is no second network to train, as there is for a GAN or a VAE, and the network runs only once per example.

Some models predict something else instead of $$\epsilon$$: the clean image $$x_0$$, or the "velocity" $$v = \sqrt{\bar{\alpha}_t} \, \epsilon - \sqrt{1 - \bar{\alpha}_t} \, x_0$$. If $$x_t$$ is known, each of the three can be computed from any other, as in the example above, where the noise gave us $$x_0$$. But the same mistake has a different size in each of them. So the choice decides which noise levels count most in the loss.

## Sampling

### Ancestral sampling (DDPM)

This is the sampling method of DDPM. Draw $$x_T$$ from $$\mathcal{N}(0, I)$$. Then, for $$t = T$$ down to 1, draw $$x_{t-1}$$ from the learned reverse step: compute its mean $$\mu_\theta(x_t, t)$$ and add noise with standard deviation $$\sigma_t$$:

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \epsilon_\theta(x_t, t) \right) + \sigma_t z, \qquad z \sim \mathcal{N}(0, I)
$$

At the last step, no noise is added. For example, at $$t = 250$$ of the linear schedule the formula is $$x_{249} = 1.0025 \, \big( x_{250} - 0.0073 \, \epsilon_\theta \big) + 0.071 \, z$$. Each step removes a small part of the predicted noise and adds a little new noise, and altogether the noise becomes slightly less. The disadvantage is the cost: the network must run 1,000 times for one image, while a GAN generator runs once.

<figure class="nb-fig">
<img src="/assets/img/notebook/diffusion-models-learned-reverse.png" alt="Left, a heat map of density over values from −3 to 3 (horizontal) and steps from z_100 at the bottom to x at the top, with several jagged light paths rising from bottom to top and three marked points z*_20, z*_10 and z*_3. Right, three plots at steps 3, 10 and 20, each with a narrow orange curve and a narrow cyan curve near the marked point, above broad, low marginal curves; the two narrow curves nearly coincide at steps 20 and 10, while at step 3 the cyan one is wider and has two bumps." width="640" loading="lazy">
<figcaption>Figure 2. Sampling with a trained model when every data point is one number. (a) Generation runs upwards, from noise at the bottom to data at the top. The horizontal axis is the value, the background shows how probable each value is at each step, and each light curve is the path of one sample. (b) One reverse step at each of the three dots in (a): the learned distribution (orange) is close to the true one (cyan). Both are narrow, because one step changes the value only a little. The book writes z_t for what this note calls x_t. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Source: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 18.7. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

### Faster sampling with DDIM

DDIM (denoising diffusion implicit models; Song, Meng and Ermon, 2020) uses the same trained network with fewer steps. Look at the training loss again: it uses only the jump from $$x_0$$ to $$x_t$$, that is, the distribution $$q(x_t \mid x_0)$$. The single steps in between never appear. So we may also go back in another way, as long as $$x_t$$ has the same distribution at each noise level. The version of DDIM without randomness does two things at each step:

1. estimate the clean image from the noise prediction, $$\hat{x}_0 = \big( x_t - \sqrt{1 - \bar{\alpha}_t} \, \epsilon_\theta \big) / \sqrt{\bar{\alpha}_t}$$;
2. jump to an earlier step $$s < t$$ by re-noising that estimate with the *same* predicted noise, $$x_s = \sqrt{\bar{\alpha}_s} \, \hat{x}_0 + \sqrt{1 - \bar{\alpha}_s} \, \epsilon_\theta$$.

Take the numbers from above: $$\bar{\alpha}_t = 0.64$$, $$x_t = 2.2$$, and the network predicts $$\epsilon_\theta = 1$$. Then $$\hat{x}_0 = (2.2 - 0.6)/0.8 = 2$$. To jump to a step $$s$$ with $$\bar{\alpha}_s = 0.96$$, compute $$x_s = \sqrt{0.96} \cdot 2 + \sqrt{0.04} \cdot 1 \approx 1.96 + 0.2 = 2.16$$.

The step $$s$$ can be much smaller than $$t$$, so 20 to 50 steps are often enough for good images instead of 1,000. And because no new noise is added, the starting noise $$x_T$$ decides the whole image: the same noise gives the same image, and similar noises give similar images.

## The score-function view

There is a second way to see what $$\epsilon_\theta$$ learns: it shows the direction back to probable images.

The **score** of a probability density $$p$$ is the gradient of its log, $$\nabla_x \log p(x)$$. A gradient points in the direction in which a function grows fastest. So at each point $$x$$, the score is an arrow towards points of higher probability.

**One clean image.** Use the numbers from above: $$x_0 = 2$$ and $$\bar{\alpha}_t = 0.64$$. The noisy values then follow a Gaussian with mean $$0.8 \cdot 2 = 1.6$$ and variance $$1 - 0.64 = 0.36$$. The noise $$\epsilon = 1$$ took us to $$x_t = 2.2$$, which is larger than the mean. Higher probability lies towards the mean, so the score is negative there. The log of a Gaussian density with mean $$m$$ and variance $$s^2$$ is $$-(x - m)^2 / (2 s^2)$$ plus a constant, and its derivative is $$-(x - m)/s^2$$. Here this is $$-(2.2 - 1.6)/0.36 \approx -1.67$$, the same as $$-\epsilon / 0.6$$. In general,

$$
\nabla_{x_t} \log q(x_t \mid x_0) = -\frac{x_t - \sqrt{\bar{\alpha}_t} \, x_0}{1 - \bar{\alpha}_t} = -\frac{\epsilon}{\sqrt{1 - \bar{\alpha}_t}} .
$$

So the score is the noise with the opposite sign, divided by $$\sqrt{1 - \bar{\alpha}_t}$$. The noise leads away from the clean image, and the score points back.

**All images together.** In practice, many different $$x_0$$ could have led to the same $$x_t$$, each with a different noise. A network trained with the squared error learns to predict the average of the possible answers. The average of these noises belongs, in the same way, to the score of the distribution $$p_t$$ of all noisy images at step $$t$$:

$$
\epsilon_\theta(x_t, t) \approx -\sqrt{1 - \bar{\alpha}_t} \; \nabla_{x_t} \log p_t(x_t) .
$$

Learning the score by removing noise is called **denoising score matching**. Song and Ermon built generative models directly on it, the score-based models. They start from noise and move a little in the direction of the score again and again, and add a little noise at each move (this is called Langevin dynamics). Meanwhile the noise level is lowered step by step.

**Very many small steps.** Imagine more and more steps, each of them smaller and smaller. In the limit, $$x_t$$ moves along a path in continuous time. The forward process is then described by a stochastic differential equation (SDE), an equation for a path that noise pushes at every moment. There is also an equation without noise, an ordinary differential equation (ODE), which says with what velocity each point moves. Its points have the same distribution $$p_t$$ at every noise level. It is called the "probability flow" ODE, and DDIM follows it in steps of limited size. Many newer models train a network to predict such a velocity directly, again with a squared error on noisy samples. This is the subject of the next note, [[Flow Matching]].

## Conditioning and classifier-free guidance

To generate an image from a text, the prompt $$c$$, we give the network the prompt as an extra input, $$\epsilon_\theta(x_t, t, c)$$. A text encoder, a network for text, turns the prompt into one vector per token. The denoising network reads these vectors with cross-[[Attention|attention]]: each position of the image makes a query, the text tokens give the keys and values, and so each position can collect information from the words that matter for it. The first versions of Stable Diffusion use the text encoder of [[CLIP]], a model trained to match images with their descriptions. Imagen uses the text encoder of T5, a large language model.

Images made in this way often miss parts of the prompt. **Classifier-free guidance** (Ho and Salimans) makes the prompt count more.

The idea is to ask the network twice at each step: once with the prompt and once without. The difference between the two answers shows what the prompt changes, and we exaggerate that difference. Suppose that for one coordinate the network predicts 0.1 without the prompt and 0.3 with it. The prompt adds 0.2. We multiply this difference by a number $$w$$, the guidance scale. With $$w = 7.5$$ we use $$0.1 + 7.5 \cdot 0.2 = 1.6$$ instead of 0.3. In general, with $$\varnothing$$ for the empty prompt,

$$
\hat{\epsilon} = \epsilon_\theta(x_t, t, \varnothing) + w \, \big( \epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \varnothing) \big) .
$$

With $$w = 1$$, the two predictions without the prompt cancel, and we use the prediction with the prompt as it is. With $$w > 1$$, we go further in the direction in which the prompt changes the prediction. One network can give both answers, because in training the prompt is replaced by the empty prompt for some random examples, for instance 10% of them.

**What it costs.** With a larger $$w$$, the images fit the prompt better, but they look more alike. Each step also costs twice as much, because the network must make two predictions. The default of Stable Diffusion is $$w = 7.5$$.

**In terms of the score.** By [[Bayes' Theorem]], $$\log p(x \mid c) - \log p(x) = \log p(c \mid x) + \text{const}$$, where the constant does not depend on $$x$$. Take the gradient with respect to the noisy image $$x_t$$ on both sides. On the left is the score with the prompt minus the score without it, and on the right is $$\nabla \log p(c \mid x_t)$$, the direction in which the image fits the prompt better. The predicted noise is the score times a negative number. So by removing more of this difference, guidance moves the image in that direction.

Papers differ in how they write $$w$$. Ho and Salimans write the same rule as $$(1 + w) \, \epsilon_\theta(x_t, t, c) - w \, \epsilon_\theta(x_t, t, \varnothing)$$, so their $$w$$ is one less than ours, and their $$w = 0$$ uses the prediction with the prompt as it is. Before you compare two guidance scales, check which form was used.

## Architecture and latent diffusion

The network gets a noisy image and must predict the noise for every pixel, so its output has the same size as its input. The first diffusion models used a **U-Net** ([[CNN]]). Its first half makes the image smaller step by step with convolutions, and its second half makes it larger again. Skip connections bring the outputs of the first half to the layers of the same size in the second half, so that fine details are not lost. The U-Net is built from [[Residual Connections|residual blocks]], and it uses self-attention where the image is small, because attention over many positions is expensive. The step number $$t$$ is turned into a vector of sines and cosines, as in [[Positional Encoding]], and given to every block, so that the network knows how much noise to expect.

Many newer models use a Transformer instead, the Diffusion Transformer (DiT). It cuts the image into small squares (patches) and treats each of them as a token, as a [[Vision Transformer]] does.

Running such a network many times on all pixels of a large image is expensive. **Latent diffusion**, used by Stable Diffusion, therefore first trains an autoencoder. It compresses an image of size 512×512×3 to a code (a latent) of size 64×64×4, which has 48 times fewer numbers ([[Autoencoders and VAEs]]). The whole diffusion process works on these codes, and the decoder turns the last code into pixels once at the end. So the autoencoder takes care of fine details that we hardly see, and the diffusion model only has to learn what is in the image and where.

<figure class="nb-fig">
<img src="/assets/img/notebook/diffusion-models-latent-diffusion.png" alt="Architecture diagram in three regions. Pixel space (red): an encoder E maps x to a latent z, and a decoder D maps a latent back to x-tilde. Latent space (green): a diffusion process takes z to z_T, and a denoising U-Net epsilon_theta with Q, K, V cross-attention blocks and skip connections maps z_T to z_{T-1}, repeated T−1 times. Conditioning (grey): semantic maps, text, representations or images pass through an encoder tau_theta whose output feeds the cross-attention blocks or is concatenated to the input." width="600" loading="lazy">
<figcaption>Figure 3. Latent diffusion. The encoder ℰ compresses the image x to a code z. The forward process and the U-Net ε_θ, which removes the noise, work only on codes, and the decoder 𝒟 turns the last code into pixels. On the right are the extra inputs: a text, another image, or a map that says what should be at each position (a semantic map). The network τ_θ encodes them. They enter the U-Net through cross-attention (the blocks marked Q and KV, for queries, keys and values), or they are attached to its input as extra channels.
<span class="nb-credit">Source: Rombach et al. (2021), <a href="https://arxiv.org/abs/2112.10752">High-Resolution Image Synthesis with Latent Diffusion Models</a>, Fig. 3.</span></figcaption>
</figure>

Diffusion models are also used together with reinforcement learning, the subject of the next chapter, where a model learns from rewards. Each denoising step can be seen as an action, and the finished image gets a reward, for example for how well it fits the prompt. A trained model can then be trained further with [[Policy Gradients]] to get higher rewards. In robotics, diffusion models generate movements instead of images. This is useful when there are several good ways to act, such as passing an obstacle on the left or on the right, because the average of the two would hit the obstacle.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A scalar data point $$x_0 = 2$$ is noised to a step with $$\bar\alpha_t = 0.64$$ using $$\epsilon = 0.5$$. What is $$x_t$$, and what estimate of $$x_0$$ does a network that predicts this $$\epsilon$$ exactly give back?</summary>

$$x_t = \sqrt{0.64} \cdot 2 + \sqrt{0.36} \cdot 0.5 = 1.6 + 0.3 = 1.9$$. To go back, subtract the noise part and divide by the factor of $$x_0$$: $$\hat x_0 = (1.9 - 0.6 \cdot 0.5)/0.8 = 1.6/0.8 = 2$$. So if the network knows the noise, it also knows the clean data.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does each forward step shrink the image by $$\sqrt{1 - \beta_t}$$ before adding noise of variance $$\beta_t$$?</summary>

To keep the variance at 1. If the input has variance 1, shrinking leaves $$1 - \beta_t$$ and the noise adds $$\beta_t$$, and together this is 1. Without the shrinking, the variance would grow at every step. With it, the part of the image becomes smaller and the part of the noise larger, and the chain ends very close to a standard Gaussian. This is important, because generation starts from a standard Gaussian.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Does training a DDPM with $$T = 1000$$ require running the noising chain step by step, or the sampling chain, for every training image?</summary>

Neither. The formula $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$ goes directly from the clean image to any step $$t$$, and the network runs once per example to predict $$\epsilon$$. The 1,000 steps are needed only when we generate an image (see [Why the loss is just noise prediction](#why-the-loss-is-just-noise-prediction)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">At one step, the unconditional noise prediction for a coordinate is 0.2 and the prompt-conditioned one is 0.5. What does classifier-free guidance with $$w = 3$$ use?</summary>

$$\hat\epsilon = 0.2 + 3 \cdot (0.5 - 0.2) = 1.1$$. The prompt changes the prediction by 0.3, and guidance uses three times this change, so the result lies beyond the prediction with the prompt (0.5).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can DDIM sample in 20 to 50 steps with a network trained for a 1,000-step DDPM, without retraining?</summary>

The training loss uses only the jump from $$x_0$$ to $$x_t$$, the distribution $$q(x_t \mid x_0)$$, and never the single steps. So the network has learned to predict the noise at every noise level, whatever path led there. DDIM uses this prediction to estimate the clean image $$\hat x_0$$ and then jumps directly to a much smaller noise level.

</details>

## Learn more

- [Lilian Weng, "What are Diffusion Models?"](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): the forward/reverse processes, the loss derivation, DDIM and guidance.
- [CS236 Deep Generative Models](https://deepgenerativemodels.github.io/): score-based and diffusion model lectures/notes.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): the diffusion models chapter, derived step by step with figures.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Ancestral sampling with a trained model on 1-D data, T = 100.

(a) The heat map shows the density of the values at each step (the marginal density), with noise z\_100 at the bottom and data x at the top. The light curves are sampling paths. Each starts at a random number from the standard Gaussian and moves up by repeated draws from the learned reverse step.

(b) At three points z\_t\* (the dots in a), the learned reverse distribution Pr(z\_{t−1} \| z\_t\*) (orange) is close to the true one q(z\_{t−1} \| z\_t\*) (cyan): nearly identical at steps 20 and 10, while at step 3 the true one has two bumps that a single Gaussian cannot follow. Both are far narrower than the density of all values at that step, because each step removes only a little noise. The book writes z\_t for what this note calls x\_t.

</div>
