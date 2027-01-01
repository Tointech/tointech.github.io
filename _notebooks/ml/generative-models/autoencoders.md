---
title: Autoencoders and VAEs
updated: 2027-01-01
order: 1
tags: [generative-models, deep-learning]
aliases: [VAE, Autoencoder]
---

> **Why it matters.** An autoencoder squeezes data through a small bottleneck and learns to rebuild it, which gives compact learned features without labels. The variational autoencoder (VAE) turns that bottleneck into a probability distribution you can sample from, making it a true generative model with a principled training objective, the ELBO. The ELBO reappears in [[Diffusion Models]], and VAE latent spaces are where modern image diffusion models (latent diffusion) do their work.

**Builds on:** [[Neural Networks]] · [[Principal Component Analysis]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[KL Divergence]]<br>**Leads to:** [[Generative Adversarial Networks]] · [[Diffusion Models]] · [[Contrastive Learning]]
{: .nb-path}

## Compression by reconstruction

How can a network learn useful features from images without labels? One answer: make it compress. An **autoencoder** has two parts:

- an **encoder** $$f$$ that maps an input $$x \in \mathbb{R}^{D}$$ to a short **code** (latent vector) $$z = f(x) \in \mathbb{R}^{k}$$, with $$k \ll D$$;
- a **decoder** $$g$$ that maps the code back, $$\hat{x} = g(z)$$.

Both are neural networks ([[CNN|convolutional]] for images), trained together to make the output match the input:

$$
L(f, g) = \frac{1}{N} \sum_{n=1}^{N} \big\lVert x_n - g(f(x_n)) \big\rVert^2 .
$$

The target is the input itself, so no labels are needed. Copying is trivial if the code is as large as the input; the **bottleneck** $$k \ll D$$ is what forces the network to find the structure that lets it describe $$x$$ with few numbers. A 28×28 digit image has $$D = 784$$ pixels, but the set of plausible digits is far smaller, and a code of 10 to 30 numbers reconstructs it well.

### A linear autoencoder is PCA

Make both maps linear, $$z = W_e x$$ and $$\hat{x} = W_d z$$ with $$W_e \in \mathbb{R}^{k \times D}$$, $$W_d \in \mathbb{R}^{D \times k}$$, and use centred data. Then $$\hat{x} = W_d W_e x$$, where $$W_d W_e$$ is a $$D \times D$$ matrix of rank at most $$k$$. Minimizing the squared error over all such matrices is the best rank-$$k$$ approximation problem, whose solution is the projection onto the top $$k$$ principal directions ([[Principal Component Analysis]]). So the optimal linear autoencoder reconstructs exactly as well as PCA and its decoder spans the same subspace. (Its columns need not be the principal directions themselves: for any invertible $$k \times k$$ matrix $$A$$, the pair $$W_d A^{-1}$$, $$A W_e$$ gives the same product.)

A nonlinear autoencoder is thus a **nonlinear PCA**: it can fit a curved low-dimensional surface (a *manifold*) through the data instead of a flat subspace.

### Variants that learn better features

A bottleneck is one way to stop the network from copying. Others:

- **Denoising autoencoders** corrupt the input (noise, dropped pixels) and ask for the clean original. The network must learn what clean data looks like. This idea is the seed of [[Diffusion Models]], which are trained as denoisers at every noise level.
- **Masked autoencoders** hide most patches of an image (75% in MAE), or some tokens of a sentence (15% in BERT), and reconstruct them; masked prediction is a strong self-supervised pretraining objective for [[Vision Transformer|ViTs]], an alternative to [[Contrastive Learning]].
- **Sparse autoencoders** use a *wide* code with a penalty that keeps most entries zero. They are used today to decompose the activations of language models into interpretable features.

## Why an autoencoder cannot generate

Train an autoencoder with a 2-D code on digit images and plot the codes of the training set (Figure 1a). You see clusters, roughly one region per digit, of irregular shapes, with gaps between them and large empty areas. Now pick a random point $$z$$ and decode it. If $$z$$ falls in a gap, the decoder has never been trained there, and nothing guarantees that the output looks like a digit (Figure 1c).

The problem is that nothing in the loss says where codes should go. The encoder may place them anywhere, spread them out, or leave holes; all that matters is that the decoder can invert the map on the training codes. To **generate**, we need a latent space where we know a distribution $$p(z)$$ to sample from, and where *every* likely sample decodes to something plausible. The variational autoencoder (Kingma and Welling, 2013) builds this in (Figure 1b).

<figure class="nb-fig">
<img src="/assets/img/notebook/autoencoders-latent-space.png" alt="Three panels. (a) Scatter plot of an autoencoder's 2-D codes, coloured by digit: ten regions of different shapes, spread from about −2 to 8 on the first axis and −6 to 7 on the second, with wide empty areas; the two dashed circles of N(0, I) around the origin reach only parts of the regions of the digits 4, 1, 8, 9 and 7. (b) The VAE's codes: the ten regions lie close together around the origin and fill the dashed circles. (c) Two blocks of 24 small grey images decoded from the same random codes. The autoencoder's are mostly 9s, 4s and 1s, and 7 of them have a thick frame, several showing no digit at all; the VAE's show many different digits, with 1 thick frame." loading="lazy">
<figcaption>Figure 1. A plain autoencoder and a VAE with a 2-D code, trained on the same digit images. (a) The autoencoder's codes, coloured by digit: irregular regions with empty areas between them. (b) The VAE's codes fill the area where a standard Gaussian has its mass (dashed circles: 1 and 2 standard deviations). (c) The same 24 random codes decoded by each model. A thick frame marks an image far from every training image: 29% of the autoencoder's samples, 5% of the VAE's. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: scikit-learn digits (UCI Optical Recognition of Handwritten Digits, Alpaydin and Kaynak 1998, CC BY 4.0). Figure drawn for this notebook.</span></figcaption>
</figure>

## The VAE as a latent-variable model

A VAE starts from a probabilistic story of how data is made:

1. draw a latent $$z \sim p(z) = \mathcal{N}(0, I)$$, a standard [[Gaussian]] in $$k$$ dimensions;
2. draw $$x \sim p_\theta(x \mid z)$$, a distribution whose parameters are computed by the decoder network, e.g. $$\mathcal{N}\big(g_\theta(z), s^2 I\big)$$.

Generating is then easy: sample $$z$$, decode. Training should use [[Maximum Likelihood Estimation|maximum likelihood]], i.e. maximize $$\log p_\theta(x)$$ for each training image, where

$$
p_\theta(x) = \int p_\theta(x \mid z) \, p(z) \, dz .
$$

The integral averages $$p_\theta(x \mid z)$$ over all possible codes, and a code counts more if the prior $$p(z)$$ draws it more often.

**Why this integral is hard to compute.** Almost every $$z$$ decodes to something that looks nothing like $$x$$. To keep the numbers small, suppose there are only 1,000 possible codes, all equally likely. One of them produces $$x$$ with probability 0.5, and the others practically never do. Then $$p_\theta(x) = 0.5 / 1{,}000 = 0.0005$$.

Now try to estimate this number by drawing 100 random codes, as in [[Monte Carlo]]. About 90% of the time the one useful code is not among them ($$0.999^{100} \approx 0.90$$), and the estimate is simply 0. In a real latent space the useful codes are far rarer still, so this would need astronomically many samples.

**What would help.** We would like to draw only the codes that could have produced $$x$$. Their distribution is the posterior $$p_\theta(z \mid x)$$: how likely each code is once we have seen $$x$$. By [[Bayes' Theorem]] it equals $$p_\theta(x \mid z) \, p(z) / p_\theta(x)$$, and that again needs the $$p_\theta(x)$$ we cannot compute.

The VAE's answer is an **encoder** that *approximates* the posterior: a network that, given $$x$$, outputs a Gaussian

$$
q_\phi(z \mid x) = \mathcal{N}\big(\mu_\phi(x), \, \mathrm{diag}(\sigma^2_\phi(x))\big) .
$$

The encoder now outputs a mean and a standard deviation per latent dimension: a fuzzy region in latent space rather than a point.

<figure class="nb-fig">
<svg viewBox="0 0 600 185" width="600" role="img" aria-label="VAE pipeline: encoder outputs mean and log-variance, z is mu plus sigma times noise, decoder reconstructs x">
<defs><marker id="vae-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<text class="tb tc" x="20" y="95">x</text>
<line class="c1" x1="32" y1="90" x2="58" y2="90" marker-end="url(#vae-arrow)"/>
<rect class="fm" x="60" y="66" width="100" height="48" rx="6"/><rect class="ax" x="60" y="66" width="100" height="48" rx="6"/>
<text class="t tc" x="110.0" y="90">encoder</text>
<text class="ts tc" x="110.0" y="105">q_φ(z ∣ x)</text>
<line class="c1" x1="160" y1="78" x2="198" y2="60" marker-end="url(#vae-arrow)"/>
<line class="c1" x1="160" y1="102" x2="198" y2="120" marker-end="url(#vae-arrow)"/>
<text class="t" x="202" y="64">μ</text><text class="t" x="202" y="130">log σ²</text>
<line class="c1" x1="222" y1="60" x2="268" y2="82" marker-end="url(#vae-arrow)"/>
<line class="c1" x1="250" y1="120" x2="268" y2="100" marker-end="url(#vae-arrow)"/>
<rect class="fm" x="270" y="66" width="120" height="48" rx="6"/><rect class="ax" x="270" y="66" width="120" height="48" rx="6"/>
<text class="t tc" x="330.0" y="90">z = μ + σ ⊙ ε</text>
<text class="ts tc" x="330.0" y="105">reparameterized</text>
<text class="t tc" x="330" y="172">ε ∼ N(0, I)</text>
<line class="c1" x1="330" y1="156" x2="330" y2="116" marker-end="url(#vae-arrow)"/>
<line class="c1" x1="390" y1="90" x2="418" y2="90" marker-end="url(#vae-arrow)"/>
<rect class="fm" x="420" y="66" width="100" height="48" rx="6"/><rect class="ax" x="420" y="66" width="100" height="48" rx="6"/>
<text class="t tc" x="470.0" y="90">decoder</text>
<text class="ts tc" x="470.0" y="105">p_θ(x ∣ z)</text>
<line class="c1" x1="520" y1="90" x2="548" y2="90" marker-end="url(#vae-arrow)"/>
<text class="tb tc" x="565" y="95">x̂</text>
<text class="ts" x="176" y="152">KL(q ∥ N(0, I)) on μ, σ</text>
<path class="c2 dash" d="M20,54 V28 H565 V74" fill="none"/>
<text class="ts tc" x="300" y="22">reconstruction term: log p_θ(x ∣ z), e.g. −‖x − x̂‖² up to scale</text>
</svg>
<figcaption>Figure 2. A VAE. The encoder maps x to the mean and log-variance of a Gaussian over codes; a code is drawn as z = μ + σ ⊙ ε with outside noise ε, so gradients can flow through μ and σ; the decoder maps z back to a reconstruction. The loss has two parts: reconstruction error (orange) and a KL penalty that pulls each (μ, σ) toward the prior N(0, I).</figcaption>
</figure>

## Deriving the ELBO

We want to make $$\log p_\theta(x)$$ large, but we cannot compute it. The way out is to find a quantity that we *can* compute and that is never larger than $$\log p_\theta(x)$$. Pushing that quantity up then guarantees a higher and higher minimum for $$\log p_\theta(x)$$.

**Step 1. Let the encoder choose the codes.** Drawing codes from the prior wastes almost all of them, so draw them from the encoder's distribution $$q_\phi(z \mid x)$$. To keep the integral the same, multiply and divide by $$q_\phi(z \mid x)$$ inside it:

$$
\log p_\theta(x) = \log \int q_\phi(z \mid x) \, \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \, dz = \log \mathbb{E}_{q_\phi} \left[ \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \right] .
$$

The division corrects for the new way of drawing. A code that the encoder draws 10 times as often as the prior would counts one tenth as much each time.

**Step 2. Move the log inside the average.** The log of an average is hard to estimate from one or two samples, while an average of logs is easy. The two are not equal, but Jensen's inequality ([[Convexity]]) says which is larger. Take the values 1 and 9: the log of their average is $$\log 5 \approx 1.61$$, and the average of their logs is $$(\log 1 + \log 9)/2 \approx 1.10$$. Because the log is concave, the log of the average is always at least as large:

$$
\log p_\theta(x) \ge \mathbb{E}_{q_\phi} \left[ \log \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \right] =: \mathrm{ELBO}(x) .
$$

**Step 3. Split the bound into two parts.** The right-hand side is called the **evidence lower bound**, or ELBO ("evidence" is another name for $$p(x)$$). Split $$p_\theta(x, z) = p_\theta(x \mid z) \, p(z)$$:

$$
\mathrm{ELBO}(x) = \mathbb{E}_{q_\phi} \big[ \log p_\theta(x \mid z) \big] + \mathbb{E}_{q_\phi} \left[ \log \frac{p(z)}{q_\phi(z \mid x)} \right]
$$

$$
= \underbrace{\mathbb{E}_{q_\phi(z \mid x)} \big[ \log p_\theta(x \mid z) \big]}_{\text{reconstruction}} - \underbrace{\mathrm{KL}\big( q_\phi(z \mid x) \,\Vert\, p(z) \big)}_{\text{regularizer}} .
$$

**How loose is the bound?** A few lines of algebra (write $$p_\theta(x, z) = p_\theta(z \mid x) \, p_\theta(x)$$ instead) give the exact identity

$$
\log p_\theta(x) = \mathrm{ELBO}(x) + \mathrm{KL}\big( q_\phi(z \mid x) \,\Vert\, p_\theta(z \mid x) \big) .
$$

The gap is the [[KL Divergence]] from the encoder to the true posterior, which is never negative. So raising the ELBO does two things:

- over $$\phi$$, it closes the gap: the encoder becomes a better approximation of the posterior;
- over $$\theta$$, it pushes up (a lower bound on) the likelihood.

Both networks are trained together on the same objective. The VAE loss is $$-\mathrm{ELBO}$$, averaged over the data.

### Reading the two terms

**Reconstruction.** Sample codes from the encoder's region and ask the decoder to explain $$x$$ from them. With a Gaussian decoder of fixed variance $$s^2$$,

$$
\log p_\theta(x \mid z) = -\frac{1}{2 s^2} \lVert x - g_\theta(z) \rVert^2 + \text{const},
$$

so this term is the autoencoder's squared error, weighted by $$1/(2s^2)$$. For binary pixels, a Bernoulli decoder gives binary [[Cross-Entropy|cross-entropy]] instead.

**KL regularizer.** It pulls every encoder distribution toward the prior $$\mathcal{N}(0, I)$$: means toward 0, standard deviations toward 1. This is exactly what the plain autoencoder lacked. The codes cannot drift far from the origin, and each code is a fuzzy blob rather than a point, so the blobs of different training images overlap and fill the space (Figure 1b). A sample from the prior then usually lands somewhere the decoder has been trained.

The two terms pull against each other. Reconstruction wants precise, well-separated codes (small $$\sigma$$, spread-out $$\mu$$); the KL wants every code to look like $$\mathcal{N}(0, I)$$, which would carry no information about $$x$$. The trade-off is set by the decoder variance $$s^2$$, or explicitly by a weight $$\beta$$ on the KL term (the **β-VAE**; $$\beta > 1$$ gives smoother, sometimes more disentangled latents, $$\beta < 1$$ sharper reconstructions).

## The KL term in closed form

For a diagonal Gaussian encoder and a standard normal prior, the KL splits into a sum over the $$k$$ latent dimensions, and each term can be computed exactly:

$$
\mathrm{KL}\big( q_\phi(z \mid x) \,\Vert\, \mathcal{N}(0, I) \big) = \frac12 \sum_{j=1}^{k} \Big( \mu_j^2 + \sigma_j^2 - 1 - \log \sigma_j^2 \Big) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">The calculation for one dimension</summary>

Take one dimension, with $$q = \mathcal{N}(\mu, \sigma^2)$$ and $$p = \mathcal{N}(0, 1)$$:

$$
\mathrm{KL}(q \,\Vert\, p) = \mathbb{E}_{q} \big[ \log q(z) - \log p(z) \big]
$$

$$
= \mathbb{E}_{q} \left[ -\tfrac12 \log(2\pi\sigma^2) - \frac{(z - \mu)^2}{2\sigma^2} + \tfrac12 \log(2\pi) + \frac{z^2}{2} \right]
$$

$$
= -\tfrac12 \log \sigma^2 - \tfrac12 + \tfrac12 \big( \mu^2 + \sigma^2 \big) ,
$$

using $$\mathbb{E}_q[(z - \mu)^2] = \sigma^2$$ and $$\mathbb{E}_q[z^2] = \mu^2 + \sigma^2$$. Summing over the dimensions gives the formula above.

</details>

Each term is zero only at $$\mu_j = 0$$, $$\sigma_j = 1$$. **Numbers:** a dimension with $$\mu = 1$$, $$\sigma = 0.5$$ costs $$\tfrac12 (1 + 0.25 - 1 - \log 0.25) = \tfrac12 (0.25 + 1.386) = 0.818$$ nats. A very confident code, $$\mu = 0$$ and $$\sigma = 0.1$$, costs $$\tfrac12 (0.01 - 1 + 4.605) = 1.81$$ nats: the $$-\log \sigma^2$$ term punishes collapsing a blob to a point.

That last term also explains an implementation detail. The encoder predicts $$\log \sigma^2$$ rather than $$\sigma$$: any real output is a valid log-variance (no positivity constraint), $$\sigma = \exp(\tfrac12 \log \sigma^2)$$ follows, and the KL uses $$\log \sigma^2$$ directly instead of taking the log of a possibly tiny number.

## The reparameterization trick

The reconstruction term is an expectation over $$z \sim q_\phi(z \mid x)$$, estimated in practice with a single sample per example. But how do we backpropagate through "sample $$z$$"?

**The problem.** To train the encoder we must know how $$z$$ changes when $$\mu$$ changes a little. If $$z$$ is simply drawn again, it changes by chance as well, and we cannot tell which part of the change came from $$\mu$$. A random draw has no derivative with respect to $$\phi$$ in the usual sense.

**The fix.** Draw the random part separately, from a distribution that does not depend on the encoder, and then compute $$z$$ from it. Take one dimension with $$\mu = 2$$ and $$\sigma = 0.5$$, and suppose the draw from $$\mathcal{N}(0, 1)$$ gives $$\epsilon = 1.2$$. Then $$z = 2 + 0.5 \cdot 1.2 = 2.6$$.

Now keep this $$\epsilon$$ and change the encoder's outputs:

- raise $$\mu$$ by 0.1, and $$z$$ becomes 2.7: it moves by 0.1, so the derivative is 1;
- raise $$\sigma$$ by 0.1 instead, and $$z$$ becomes $$2 + 0.6 \cdot 1.2 = 2.72$$: it moves by 0.12, so the derivative is 1.2, which is $$\epsilon$$.

The result $$z$$ still has the distribution $$\mathcal{N}(\mu, \sigma^2)$$ we wanted. For all dimensions at once:

$$
z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I) .
$$

Now the expectation is over $$\epsilon$$, which does not depend on $$\phi$$, so the gradient moves inside:

$$
\nabla_\phi \, \mathbb{E}_{\epsilon} \big[ \log p_\theta\big(x \mid \mu_\phi + \sigma_\phi \odot \epsilon\big) \big] = \mathbb{E}_{\epsilon} \big[ \nabla_\phi \log p_\theta\big(x \mid \mu_\phi + \sigma_\phi \odot \epsilon\big) \big] .
$$

For a fixed $$\epsilon$$, the path from $$\phi$$ through $$\mu$$ and $$\sigma$$ to $$z$$ to the loss is an ordinary differentiable graph, and [[Backpropagation]] handles it: $$\partial z / \partial \mu = 1$$ and $$\partial z / \partial \sigma = \epsilon$$. There is another way, the score-function estimator, which the note [[Policy Gradients]] explains later. It also works for non-differentiable samples but has much higher variance.

<figure class="nb-fig">
<img src="/assets/img/notebook/autoencoders-reparameterization-trick.png" alt="Two computation graphs. Left, 'Original form': deterministic diamonds phi and x point to a random blue circle z distributed as q of z given phi and x, which points to f. Right, 'Reparameterized form': phi, x and a random blue circle epsilon distributed as p of epsilon point to a deterministic diamond z equal to g of phi, x and epsilon, which points to f; red arrows labelled Backprop show the gradient of f with respect to z passing on to phi." width="560" loading="lazy">
<figcaption>Figure 3. Why the trick lets gradients through. Left: z is a random node (blue circle) drawn from q(z | φ, x), and a sample has no derivative with respect to φ. Right: the randomness is moved into a separate input ε ~ p(ε), so z = g(φ, x, ε) is a deterministic node (grey diamond) and backpropagation carries ∂f/∂z on to the encoder parameters φ (red). For the Gaussian encoder, g is μ + σ ⊙ ε.
<span class="nb-credit">Source: Diederik P. Kingma, NIPS 2015 workshop slides, via Lilian Weng (2018), <a href="https://lilianweng.github.io/posts/2018-08-12-vae/">From Autoencoder to Beta-VAE</a>.</span></figcaption>
</figure>

**One training step**, then: encode $$x$$ to $$(\mu, \log \sigma^2)$$; draw $$\epsilon$$; set $$z = \mu + \sigma \odot \epsilon$$; decode to $$\hat{x}$$; loss $$=$$ reconstruction error $$+$$ the closed-form KL; backpropagate into both networks.

## What VAEs are good and bad at

**Generation and interpolation.** Sample $$z \sim \mathcal{N}(0, I)$$ and decode. Because the latent space is filled smoothly, walking on a straight line between the codes of two images decodes to a gradual morph between them.

**Blurry samples.** VAE images are noticeably blurrier than those of [[Generative Adversarial Networks|GANs]] or [[Diffusion Models|diffusion models]]. With a Gaussian decoder, when several sharp images are plausible for a given code, the reconstruction error is minimized by their *average*, which is blurry. The likelihood penalizes small pixel misalignments heavily and does not reward sharp detail.

**Posterior collapse.** With a very powerful decoder (an autoregressive one, say), the model can ignore $$z$$ entirely: set $$q_\phi(z \mid x) = p(z)$$, pay zero KL, and let the decoder model $$x$$ on its own. The latent then carries no information. Weakening the decoder or annealing the KL weight up from 0 are common remedies.

## VAEs inside modern generators

Today the most important use of the VAE is as a **compressor** for other generative models.

- **Latent diffusion.** Stable Diffusion's first version trains a convolutional VAE that maps a 512×512×3 image to a 64×64×4 latent, $$786{,}432$$ numbers down to $$16{,}384$$ (48× fewer), with a small KL weight (so it is close to a plain autoencoder, kept near the prior) plus perceptual and adversarial losses for sharpness. The diffusion model then works entirely in this latent space, which is far cheaper than working on pixels; the VAE decoder turns the final latent into an image ([[Diffusion Models]]).
- **Discrete latents.** The VQ-VAE replaces the Gaussian code by the index of the nearest vector in a learned codebook. An image becomes a grid of discrete tokens that a Transformer can model like text ([[Language Models]]); several image and audio generators work this way.

The ELBO derivation above is also the starting point of diffusion models, which can be read as a VAE with many latent layers and a fixed, non-learned encoder.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A VAE encoder outputs $$\mu = (2, 0)$$ and $$\log \sigma^2 = (0, -2)$$ for one image. What is its KL term against $$\mathcal{N}(0, I)$$?</summary>

Use $$\tfrac12 (\mu^2 + \sigma^2 - 1 - \log \sigma^2)$$ per dimension. First: $$\tfrac12 (4 + 1 - 1 - 0) = 2$$. Second: $$\sigma^2 = e^{-2} \approx 0.135$$, so $$\tfrac12 (0 + 0.135 - 1 + 2) \approx 0.568$$. Total about 2.57 nats.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can you not generate new images by decoding random codes from a plain autoencoder?</summary>

Nothing in its loss says where the codes should lie, so the training codes form irregular clusters with gaps and empty regions, and there is no known distribution to sample from. A random code can land where the decoder was never trained, and nothing there makes the output look like real data. The VAE's KL term pulls the codes toward $$\mathcal{N}(0, I)$$ so that samples from the prior decode to something plausible (see [Why an autoencoder cannot generate](#why-an-autoencoder-cannot-generate)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a VAE compute $$z = \mu + \sigma \odot \epsilon$$ with $$\epsilon \sim \mathcal{N}(0, I)$$ instead of sampling $$z$$ from $$\mathcal{N}(\mu, \sigma^2)$$ directly?</summary>

A sampling step has no derivative with respect to the encoder's parameters. Moving the randomness into a separate input $$\epsilon$$ makes $$z$$ a deterministic, differentiable function of $$\mu$$ and $$\sigma$$, with $$\partial z / \partial \mu = 1$$ and $$\partial z / \partial \sigma = \epsilon$$, so backpropagation reaches the encoder.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Training a VAE with a powerful autoregressive decoder, you notice the KL term has dropped to almost 0 for every latent dimension. Is that a good sign?</summary>

No. It means $$q_\phi(z \mid x) \approx p(z)$$ for every input, so the code carries no information about $$x$$ and the decoder models the data on its own: posterior collapse. Weakening the decoder or annealing the KL weight up from 0 are the usual remedies.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train an autoencoder with linear encoder and decoder, a 10-dimensional code and squared error on centred data. What has it learned?</summary>

The best rank-10 linear reconstruction, which is the projection onto the top 10 principal directions: it reconstructs exactly as well as PCA with 10 components, and its decoder spans the same subspace, though its columns need not be the principal directions themselves (see [A linear autoencoder is PCA](#a-linear-autoencoder-is-pca)).

</details>

## Learn more

- [CS236 Deep Generative Models notes](https://deepgenerativemodels.github.io/): the notes on variational autoencoders and the ELBO.
- [Lilian Weng, "From Autoencoder to Beta-VAE"](https://lilianweng.github.io/posts/2018-08-12-vae/): a clean tour from autoencoders to VAEs and their variants.
- Kingma and Welling, [An Introduction to Variational Autoencoders](https://arxiv.org/abs/1906.02691): a long tutorial by the authors of the VAE.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 14 Autoencoders and ch. 20 Deep Generative Models.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** A plain autoencoder and a VAE, both with a 2-D code, trained on the same 1,797 digit images (8×8 pixels).

(a) The autoencoder's codes, coloured by digit: regions of irregular shape and size, with empty areas between them, placed without regard to the origin.

(b) The VAE's codes (the means that its encoder outputs, see below) fill the area where the standard Gaussian N(0, I) has its mass; the dashed circles mark 1 and 2 standard deviations.

(c) The same 24 random codes from N(0, I), decoded by each model. The autoencoder returns the few digits whose codes happen to lie near the origin, and some shapes that are not digits; the VAE returns a mix of digits. A thick frame marks an image farther from every training image than 99% of the model's own reconstructions are. Averaged over four training runs, 29% of the autoencoder's samples are that far away, against 5% of the VAE's.

</div>
