---
title: Autoencoders and VAEs
updated: 2027-01-02
order: 1
tags: [generative-models, deep-learning]
aliases: [VAE, Autoencoder]
---

> **Why it matters.** An autoencoder is a network that compresses its input to a few numbers and learns to rebuild the input from them. These few numbers are useful features, and no labels are needed to learn them. The variational autoencoder (VAE) also controls how these numbers are distributed, so that you can draw new ones at random and turn them into new data. It is trained with an objective called the ELBO, which is a lower bound on the likelihood of the data. The ELBO appears again in [[Diffusion Models]], and many of today's image generators (latent diffusion) work on the compressed numbers of a VAE instead of on pixels.

**Builds on:** [[Neural Networks]] · [[Principal Component Analysis]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[KL Divergence]]<br>**Leads to:** [[Generative Adversarial Networks]] · [[Diffusion Models]] · [[Contrastive Learning]]
{: .nb-path}

## Compression by reconstruction

How can a network learn useful features from images without labels? One answer: make it compress. An **autoencoder** has two parts:

- an **encoder** $$f$$ that maps an input $$x$$, a vector of $$D$$ numbers, to a short **code** $$z = f(x)$$ of only $$k$$ numbers, where $$k$$ is much smaller than $$D$$ (written $$k \ll D$$). The code is also called the latent vector ("latent" means hidden), and the space of all codes is the latent space;
- a **decoder** $$g$$ that maps the code back to $$D$$ numbers, $$\hat{x} = g(z)$$, the **reconstruction** of $$x$$.

Both are neural networks ([[CNN|convolutional]] ones for images). They are trained together to make the reconstruction close to the input. With $$N$$ training examples $$x_1, \dots, x_N$$, the loss is the average squared distance between each example and its reconstruction:

$$
L(f, g) = \frac{1}{N} \sum_{n=1}^{N} \big\lVert x_n - g(f(x_n)) \big\rVert^2 .
$$

The target is the input itself, so no labels are needed. If the code were as large as the input, both networks could just copy it and learn nothing. The small code, called the **bottleneck**, prevents this. To describe $$x$$ with few numbers, the network must find out what the examples have in common. An image of a handwritten digit with 28×28 pixels has $$D = 784$$ numbers. But most combinations of 784 pixel values look like noise, and only very few look like a digit. So a code of 10 to 30 numbers is enough to rebuild a digit that you can still recognize.

### A linear autoencoder is PCA

Let the encoder and the decoder each be one matrix, without activation functions. The encoder $$z = W_e x$$ uses a matrix $$W_e$$ with $$k$$ rows and $$D$$ columns, and the decoder $$\hat{x} = W_d z$$ uses a matrix $$W_d$$ with $$D$$ rows and $$k$$ columns. Use centred data, where the mean of every feature is 0.

Together they compute $$\hat{x} = W_d W_e x$$. The product $$W_d W_e$$ is a $$D \times D$$ matrix, but its rank is at most $$k$$, because everything passes through only $$k$$ numbers. So training looks for the matrix of rank at most $$k$$ that rebuilds the data with the smallest squared error. [[Principal Component Analysis]] gives the answer to exactly this problem: project the data onto the first $$k$$ principal directions, the directions in which the data varies most. So the best linear autoencoder has the same reconstruction error as PCA, and the columns of its decoder span the same subspace as the principal directions.

The columns themselves can be different vectors. For any invertible $$k \times k$$ matrix $$A$$, we can replace $$W_d$$ by $$W_d A^{-1}$$ and $$W_e$$ by $$A W_e$$. The product stays the same, because $$A^{-1} A = I$$.

An autoencoder with activation functions can therefore be seen as a **nonlinear PCA**. PCA describes the data by a flat subspace, such as a plane. The autoencoder can also use a curved surface with few dimensions (a *manifold*), such as a bent sheet.

### Variants that learn better features

A bottleneck is one way to stop the network from copying. There are others:

- **Denoising autoencoders** receive a damaged input, for example with added noise or with some pixels set to 0, and must return the clean original. Copying the input would now copy the damage too, so the network must learn what clean data looks like. [[Diffusion Models]] use the same idea: they are trained to remove noise of every strength.
- **Masked autoencoders** hide a part of the input and must fill it in. MAE, a method for images, hides 75% of the small squares (patches) into which the image is cut. The language model BERT hides 15% of the tokens of a text. The targets come from the data itself, which is called self-supervised learning. For [[Vision Transformer|Vision Transformers]] it is used for pretraining, as an alternative to [[Contrastive Learning]], which learns by comparing pairs of examples.
- **Sparse autoencoders** use a *long* code, often longer than the input, but add a penalty to the loss that keeps most of its entries at 0. Researchers use them to split the activations inside a language model into features that a person can understand.

## Why an autoencoder cannot generate

Train an autoencoder with a code of two numbers on images of digits. Each training image then becomes a point in the plane, and we can plot them all (Figure 1a). You see roughly one region per digit. The regions have irregular shapes, with gaps between them and large empty areas. To make a new image, we could pick a random point $$z$$ and decode it. But if $$z$$ falls in a gap, the decoder was never trained on such a code, and nothing makes its output look like a digit (Figure 1c).

The reason is that the loss does not say where the codes should lie. The encoder may put them anywhere and leave holes, as long as the decoder can rebuild the training images from them. To **generate** new data, we need two things. We must know a distribution $$p(z)$$ from which to draw codes, and every code that this distribution is likely to give must decode to something that looks like real data. The variational autoencoder (Kingma and Welling, 2013) is trained to have both (Figure 1b).

<figure class="nb-fig">
<img src="/assets/img/notebook/autoencoders-latent-space.png" alt="Three panels. (a) Scatter plot of an autoencoder's 2-D codes, coloured by digit: ten regions of different shapes, spread from about −2 to 8 on the first axis and −6 to 7 on the second, with wide empty areas; the two dashed circles of N(0, I) around the origin reach only parts of the regions of the digits 4, 1, 8, 9 and 7. (b) The VAE's codes: the ten regions lie close together around the origin and fill the dashed circles. (c) Two blocks of 24 small grey images decoded from the same random codes. The autoencoder's are mostly 9s, 4s and 1s, and 7 of them have a thick frame, several showing no digit at all; the VAE's show many different digits, with 1 thick frame." loading="lazy">
<figcaption>Figure 1. A plain autoencoder and a VAE with a 2-D code, trained on the same digit images. (a) The autoencoder's codes, coloured by digit: irregular regions with empty areas between them. (b) The VAE's codes fill the area where a standard Gaussian has its mass (dashed circles: 1 and 2 standard deviations). (c) The same 24 random codes decoded by each model. A thick frame marks an image that is unusually far from every training image. Over four training runs, this was the case for 29% of the autoencoder's random samples and 5% of the VAE's. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: scikit-learn digits (UCI Optical Recognition of Handwritten Digits, Alpaydin and Kaynak 1998, CC BY 4.0). Figure drawn for this notebook.</span></figcaption>
</figure>

## The VAE as a latent-variable model

A VAE assumes that every data point $$x$$ was made in two random steps:

1. Draw a code $$z$$ from $$p(z) = \mathcal{N}(0, I)$$, the standard [[Gaussian]] in $$k$$ dimensions. This means that each of the $$k$$ numbers is drawn independently with mean 0 and variance 1. The distribution $$p(z)$$ is called the **prior**.
2. Draw $$x$$ from $$p_\theta(x \mid z)$$, the distribution of the data for this code. The decoder network, whose weights we call $$\theta$$, computes it from $$z$$. A common choice is the Gaussian $$\mathcal{N}\big(g_\theta(z), s^2 I\big)$$: its mean is the decoder's output $$g_\theta(z)$$, and every pixel varies around it with the same variance $$s^2$$.

Generating is then easy: draw a code and decode it. For training we would like to use [[Maximum Likelihood Estimation|maximum likelihood]]: choose the weights that make $$\log p_\theta(x)$$ as large as possible, averaged over the training images. Here $$p_\theta(x)$$ is the probability that the two steps produce $$x$$:

$$
p_\theta(x) = \int p_\theta(x \mid z) \, p(z) \, dz .
$$

The integral is an average of $$p_\theta(x \mid z)$$ over all possible codes, in which a code counts more if the prior $$p(z)$$ draws it more often.

**Why this integral is hard to compute.** Almost every $$z$$ decodes to something that looks nothing like $$x$$. To keep the numbers small, suppose there are only 1,000 possible codes, all equally likely. One of them produces $$x$$ with probability 0.5, and the others never do. Then $$p_\theta(x) = 0.5 / 1{,}000 = 0.0005$$.

Now suppose we do not know which code is the useful one, and we estimate the average by drawing 100 random codes, as in [[Monte Carlo]]. Each draw misses the useful code with probability 0.999, so all 100 miss it with probability $$0.999^{100} \approx 0.90$$. In 90% of the cases, then, the estimate is 0. In a real latent space with many dimensions, the useful codes are much rarer than 1 in 1,000, so we would need far too many draws.

**What would help.** We would like to draw only the codes that could have produced $$x$$. Their distribution is the posterior $$p_\theta(z \mid x)$$: how likely each code is once we have seen $$x$$. By [[Bayes' Theorem]] it equals $$p_\theta(x \mid z) \, p(z) / p_\theta(x)$$. But this formula contains $$p_\theta(x)$$, the number we cannot compute.

The VAE therefore uses an **encoder** that *approximates* the posterior. It is a second network, with weights $$\phi$$. Given $$x$$, it outputs a Gaussian distribution over codes, which we call $$q_\phi(z \mid x)$$:

$$
q_\phi(z \mid x) = \mathcal{N}\big(\mu_\phi(x), \, \mathrm{diag}(\sigma^2_\phi(x))\big) .
$$

Here $$\mu_\phi(x)$$ is a vector of $$k$$ means and $$\sigma^2_\phi(x)$$ a vector of $$k$$ variances, both computed by the encoder. $$\mathrm{diag}$$ puts the variances on the diagonal of the covariance matrix and zeros everywhere else, so the $$k$$ numbers of the code are drawn independently. For example, with $$k = 2$$ the encoder may output the means $$(1.0, -0.5)$$ and the standard deviations $$(0.2, 0.1)$$ for one image. The image is then not one point in latent space but a small region around $$(1.0, -0.5)$$.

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
<figcaption>Figure 2. A VAE. The encoder maps x to the means μ and the logarithms of the variances, log σ², of a Gaussian over codes. A code is computed as z = μ + σ ⊙ ε, where ε is random noise and ⊙ multiplies entry by entry. The decoder maps z back to a reconstruction. The loss has two parts: the reconstruction error (orange) and a KL penalty that pulls μ and σ towards those of the prior N(0, I). The next sections explain each part.</figcaption>
</figure>

## Deriving the ELBO

We want to make $$\log p_\theta(x)$$ large, but we cannot compute it. The way out is to find a quantity that we *can* compute and that is never larger than $$\log p_\theta(x)$$. Pushing that quantity up then guarantees a higher and higher minimum for $$\log p_\theta(x)$$.

**Step 1. Let the encoder choose the codes.** Almost all codes drawn from the prior are useless for a given $$x$$, so we draw them from the encoder's distribution $$q_\phi(z \mid x)$$ instead. We write $$p_\theta(x, z) = p_\theta(x \mid z) \, p(z)$$ for the joint probability of $$x$$ and $$z$$, which is what stands inside the integral. To keep the integral the same, multiply and divide by $$q_\phi(z \mid x)$$ inside it:

$$
\log p_\theta(x) = \log \int q_\phi(z \mid x) \, \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \, dz = \log \mathbb{E}_{q_\phi} \left[ \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \right] .
$$

$$\mathbb{E}_{q_\phi}$$ is the average over codes drawn from $$q_\phi(z \mid x)$$. The division corrects for the new way of drawing: if the encoder draws a code 10 times as often as the prior would, the code counts only one tenth each time.

**Step 2. Move the log inside the average.** In training we can afford only one or two random codes per image. They are enough for an average of logs: each estimate is noisy, but on average it is right. For the log of an average this is not true, and the estimates are too small on average. So we would like to have the log inside. The two quantities are not equal, but Jensen's inequality ([[Convexity]]) says which one is larger. Take the values 1 and 9. The log of their average is $$\log 5 \approx 1.61$$, and the average of their logs is $$(\log 1 + \log 9)/2 \approx 1.10$$. The log is a concave function (its curve bends downwards), and for such a function the log of the average is always at least as large:

$$
\log p_\theta(x) \ge \mathbb{E}_{q_\phi} \left[ \log \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \right] =: \mathrm{ELBO}(x) .
$$

**Step 3. Split the bound into two parts.** The right-hand side is called the **evidence lower bound**, or ELBO ("evidence" is another name for $$p(x)$$). The sign $$=:$$ means that we give the left side this name. Now write $$p_\theta(x, z)$$ as $$p_\theta(x \mid z) \, p(z)$$ again. The log of a product is a sum of logs, so we get two averages:

$$
\mathrm{ELBO}(x) = \mathbb{E}_{q_\phi} \big[ \log p_\theta(x \mid z) \big] + \mathbb{E}_{q_\phi} \left[ \log \frac{p(z)}{q_\phi(z \mid x)} \right]
$$

$$
= \underbrace{\mathbb{E}_{q_\phi(z \mid x)} \big[ \log p_\theta(x \mid z) \big]}_{\text{reconstruction}} - \underbrace{\mathrm{KL}\big( q_\phi(z \mid x) \,\Vert\, p(z) \big)}_{\text{regularizer}} .
$$

The second average contains $$\log (p/q)$$, which is $$-\log(q/p)$$, and the average of $$\log (q/p)$$ over $$q$$ is the [[KL Divergence]] from $$q$$ to $$p$$. This gives the minus sign.

**How far is the bound from the true value?** Write the joint probability the other way round, $$p_\theta(x, z) = p_\theta(z \mid x) \, p_\theta(x)$$, and put it into the definition of the ELBO. The factor $$p_\theta(x)$$ does not depend on $$z$$, so its log can leave the average, and what remains is again a KL divergence with a minus sign: $$\mathrm{ELBO}(x) = \log p_\theta(x) - \mathrm{KL}\big( q_\phi(z \mid x) \,\Vert\, p_\theta(z \mid x) \big)$$. In other words,

$$
\log p_\theta(x) = \mathrm{ELBO}(x) + \mathrm{KL}\big( q_\phi(z \mid x) \,\Vert\, p_\theta(z \mid x) \big) .
$$

The difference is the KL divergence from the encoder's distribution to the true posterior. It is never negative, and it is 0 when the two are equal. So raising the ELBO does two things:

- Changing the encoder weights $$\phi$$ does not change $$\log p_\theta(x)$$. If the ELBO rises, the KL divergence must fall, so the encoder comes closer to the true posterior.
- Changing the decoder weights $$\theta$$ raises a lower bound on $$\log p_\theta(x)$$, so the decoder learns to give the training data a higher probability.

Both networks are trained together on the same objective. Training minimizes a loss, so the VAE loss is $$-\mathrm{ELBO}$$, averaged over the data.

### Reading the two terms

**Reconstruction.** Draw a code from the encoder's distribution for $$x$$, and ask how probable $$x$$ is for the decoder when it gets this code. With a Gaussian decoder of fixed variance $$s^2$$, the log of the Gaussian density is

$$
\log p_\theta(x \mid z) = -\frac{1}{2 s^2} \lVert x - g_\theta(z) \rVert^2 + \text{const},
$$

where "const" does not depend on the weights. So maximizing this term means minimizing the squared error of the autoencoder, multiplied by $$1/(2s^2)$$. If every pixel is either 0 or 1, the decoder outputs the probability of a 1 for each pixel (a Bernoulli distribution), and the term becomes the negative binary [[Cross-Entropy|cross-entropy]].

**KL regularizer.** This term pulls the encoder's distribution for every image towards the prior $$\mathcal{N}(0, I)$$: the means towards 0 and the standard deviations towards 1. The plain autoencoder has nothing like it. Here the codes cannot move far from the origin, and each image covers a small region instead of a point. So the regions of different training images overlap and fill the space (Figure 1b). A code drawn from the prior then usually falls where the decoder has been trained.

The two terms work against each other. For a good reconstruction, every image should have its own exact code, so the $$\sigma$$ should be small and the $$\mu$$ far apart. For a small KL term, the distribution should be $$\mathcal{N}(0, I)$$ for every image, and then the code would say nothing about $$x$$. The decoder variance $$s^2$$ decides which term counts more: a small $$s^2$$ gives the reconstruction error a large weight $$1/(2s^2)$$. Another way is to multiply the KL term by a weight $$\beta$$, which gives the **β-VAE**. With $$\beta > 1$$, the codes stay closer to the prior, and sometimes each number of the code describes one separate property, such as size or rotation (a *disentangled* code). With $$\beta < 1$$, the reconstructions are sharper.

## The KL term in closed form

The KL term does not have to be estimated with random codes. Both distributions are Gaussian with independent dimensions, so the KL divergence is a sum over the $$k$$ dimensions of the code, and each part has an exact formula. With $$\mu_j$$ and $$\sigma_j$$ for the mean and the standard deviation in dimension $$j$$:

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

Each part is zero only at $$\mu_j = 0$$, $$\sigma_j = 1$$, where the encoder's distribution equals the prior. **Numbers:** a dimension with $$\mu = 1$$ and $$\sigma = 0.5$$, so $$\sigma^2 = 0.25$$, costs $$\tfrac12 (1 + 0.25 - 1 - \log 0.25) = \tfrac12 (0.25 + 1.386) = 0.818$$ nats. (A nat is the unit of information when the log is the natural logarithm.) A dimension with a very narrow distribution, $$\mu = 0$$ and $$\sigma = 0.1$$, so $$\sigma^2 = 0.01$$, costs $$\tfrac12 (0.01 - 1 + 4.605) = 1.81$$ nats. The part $$-\log \sigma^2 = 4.605$$ makes it expensive, and it grows without limit as $$\sigma$$ goes to 0. So the encoder cannot shrink a region to a point.

In practice, the encoder network outputs $$\log \sigma^2$$ instead of $$\sigma$$. A network output can be any number, positive or negative. A standard deviation must be positive, but its log can be any number, so no extra rule is needed. We get $$\sigma$$ back as $$\sigma = \exp(\tfrac12 \log \sigma^2)$$. The KL formula also needs $$\log \sigma^2$$, and can use the output directly.

## The reparameterization trick

The reconstruction term is an average over codes $$z$$ drawn from $$q_\phi(z \mid x)$$. In practice, one random code per training image is used as an estimate. But then there is a random draw between the encoder and the loss. How can [[Backpropagation|backpropagation]] get through it?

**The problem.** To train the encoder we must know how $$z$$ changes when $$\mu$$ changes a little. If $$z$$ is simply drawn again, it changes by chance as well, and we cannot tell which part of the change came from $$\mu$$. A random draw has no derivative with respect to the encoder weights $$\phi$$ in the usual sense.

**The fix.** Draw the random part separately, from a distribution that does not depend on the encoder, and then compute $$z$$ from it. Take one dimension with $$\mu = 2$$ and $$\sigma = 0.5$$, and suppose the draw from $$\mathcal{N}(0, 1)$$ gives $$\epsilon = 1.2$$. Then $$z = 2 + 0.5 \cdot 1.2 = 2.6$$.

Now keep this $$\epsilon$$ and change the encoder's outputs:

- raise $$\mu$$ by 0.1, and $$z$$ becomes 2.7: it moves by 0.1, so the derivative is 1;
- raise $$\sigma$$ by 0.1 instead, and $$z$$ becomes $$2 + 0.6 \cdot 1.2 = 2.72$$: it moves by 0.12, so the derivative is 1.2, which is $$\epsilon$$.

The result $$z$$ still has the distribution $$\mathcal{N}(\mu, \sigma^2)$$ we wanted, because multiplying a standard Gaussian by $$\sigma$$ gives it the standard deviation $$\sigma$$, and adding $$\mu$$ moves its mean to $$\mu$$. For all dimensions at once, where $$\odot$$ multiplies entry by entry:

$$
z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I) .
$$

Now the average is over $$\epsilon$$, whose distribution does not depend on $$\phi$$. So the gradient of the average is the average of the gradients ($$\nabla_\phi$$ is the gradient with respect to the encoder weights):

$$
\nabla_\phi \, \mathbb{E}_{\epsilon} \big[ \log p_\theta\big(x \mid \mu_\phi + \sigma_\phi \odot \epsilon\big) \big] = \mathbb{E}_{\epsilon} \big[ \nabla_\phi \log p_\theta\big(x \mid \mu_\phi + \sigma_\phi \odot \epsilon\big) \big] .
$$

This means that we can draw one $$\epsilon$$, compute the gradient for it, and get the right gradient on average. For a fixed $$\epsilon$$, every step from $$\phi$$ to $$\mu$$ and $$\sigma$$, then to $$z$$ and to the loss has a derivative, and backpropagation works as usual, with $$\partial z / \partial \mu = 1$$ and $$\partial z / \partial \sigma = \epsilon$$ as in the example. There is another method, the score-function estimator, which the note [[Policy Gradients]] explains later. It does not need a derivative of $$z$$, so it also works when $$z$$ is a discrete choice, but its estimates usually vary much more from draw to draw.

<figure class="nb-fig">
<img src="/assets/img/notebook/autoencoders-reparameterization-trick.png" alt="Two computation graphs. Left, 'Original form': deterministic diamonds phi and x point to a random blue circle z distributed as q of z given phi and x, which points to f. Right, 'Reparameterized form': phi, x and a random blue circle epsilon distributed as p of epsilon point to a deterministic diamond z equal to g of phi, x and epsilon, which points to f; red arrows labelled Backprop show the gradient of f with respect to z passing on to phi." width="560" loading="lazy">
<figcaption>Figure 3. Why the trick lets gradients through. Here f is the loss. Left: z is drawn at random (blue circle) from q(z | φ, x), and a random draw has no derivative with respect to φ. Right: the random part is a separate input ε, and z = g(φ, x, ε) is computed from it without any further randomness (grey diamond). So backpropagation can carry the gradient ∂f/∂z on to the encoder weights φ (red). For the Gaussian encoder, g is μ + σ ⊙ ε. (This g is not the decoder.)
<span class="nb-credit">Source: Diederik P. Kingma, NIPS 2015 workshop slides, via Lilian Weng (2018), <a href="https://lilianweng.github.io/posts/2018-08-12-vae/">From Autoencoder to Beta-VAE</a>.</span></figcaption>
</figure>

**One training step** of a VAE is then: encode $$x$$ to $$\mu$$ and $$\log \sigma^2$$; draw $$\epsilon$$; compute $$z = \mu + \sigma \odot \epsilon$$; decode $$z$$ to $$\hat{x}$$; add the reconstruction error and the KL term from the formula above; compute the gradient of this sum for both networks by backpropagation and update the weights.

## What VAEs are good and bad at

**Generation and interpolation.** To generate, draw $$z$$ from $$\mathcal{N}(0, I)$$ and decode it. You can also take the codes of two images and decode points on the straight line between them. The regions of the training images overlap, so there are few gaps on the way, and the first image changes step by step into the second.

**Blurry samples.** The images of a VAE are blurrier than those of [[Generative Adversarial Networks|GANs]] or [[Diffusion Models|diffusion models]], the two kinds of generators in the next notes. The reason is the squared error. Suppose the same code fits two training images, one with an edge at pixel 10 and one with the edge at pixel 11. The decoder can give only one answer, and the squared error is smallest for the *average* of the two images, in which the edge is smeared over both pixels.

**Posterior collapse.** Some decoders can model the data without any code. An autoregressive decoder, for example, produces the image pixel by pixel and sees all earlier pixels. With such a decoder, the model can ignore $$z$$: the encoder outputs the prior for every image, $$q_\phi(z \mid x) = p(z)$$, and the KL term is 0. The code then carries no information about $$x$$. Two common remedies are a weaker decoder and a KL weight that starts at 0 and grows slowly during training (KL annealing), so that the model learns to use the code first.

## VAEs inside modern generators

Today an important use of the VAE is to **compress** data for other generative models.

- **Latent diffusion.** The first version of the image generator Stable Diffusion uses a convolutional VAE. It maps an image of 512×512 pixels with 3 colours, $$786{,}432$$ numbers, to a code of size 64×64×4, $$16{,}384$$ numbers, which is 48 times fewer. Its KL term has a very small weight, so it is almost a plain autoencoder. Two extra losses make the reconstructions sharp: a perceptual loss, which compares the features of the two images in a trained network instead of their pixels, and an adversarial loss, in which a second network tries to tell reconstructions from real images. The diffusion model then generates codes instead of pixels, which needs much less computation, and the VAE decoder turns the final code into an image ([[Diffusion Models]]).
- **Discrete codes.** The VQ-VAE (vector-quantized VAE) has a learned list of vectors, the codebook. It replaces each vector that the encoder outputs by the nearest vector in the list and stores only its number in the list. An image then becomes a grid of whole numbers. A Transformer can learn to generate such numbers one after the other, as it does with the tokens of a text ([[Language Models]]). Several image and audio generators work this way.

The ELBO is also used to derive diffusion models. They can be seen as a VAE with many codes one after the other, whose encoder is not learned: it only adds noise.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A VAE encoder outputs $$\mu = (2, 0)$$ and $$\log \sigma^2 = (0, -2)$$ for one image. What is its KL term against $$\mathcal{N}(0, I)$$?</summary>

Use $$\tfrac12 (\mu^2 + \sigma^2 - 1 - \log \sigma^2)$$ for each dimension. In the first one, $$\mu = 2$$ and $$\log \sigma^2 = 0$$, so $$\sigma^2 = e^{0} = 1$$ and the cost is $$\tfrac12 (4 + 1 - 1 - 0) = 2$$. In the second one, $$\mu = 0$$ and $$\log \sigma^2 = -2$$, so $$\sigma^2 = e^{-2} \approx 0.135$$ and the cost is $$\tfrac12 (0 + 0.135 - 1 + 2) \approx 0.568$$. The total is about 2.57 nats.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can you not generate new images by decoding random codes from a plain autoencoder?</summary>

Its loss does not say where the codes should lie, so the codes of the training images form irregular regions with gaps and empty areas between them, and we know no distribution from which to draw codes like them. A random code can fall where the decoder was never trained, and nothing there makes the output look like real data. The VAE's KL term pulls the codes toward $$\mathcal{N}(0, I)$$ so that samples from the prior decode to something plausible (see [Why an autoencoder cannot generate](#why-an-autoencoder-cannot-generate)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a VAE compute $$z = \mu + \sigma \odot \epsilon$$ with $$\epsilon \sim \mathcal{N}(0, I)$$ instead of sampling $$z$$ from $$\mathcal{N}(\mu, \sigma^2)$$ directly?</summary>

A random draw has no derivative with respect to the encoder's weights. If the random part is a separate input $$\epsilon$$, then $$z$$ is an ordinary function of $$\mu$$ and $$\sigma$$, with the derivatives $$\partial z / \partial \mu = 1$$ and $$\partial z / \partial \sigma = \epsilon$$, so backpropagation reaches the encoder. The distribution of $$z$$ is the same in both cases.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Training a VAE with a powerful autoregressive decoder, you notice the KL term has dropped to almost 0 for every latent dimension. Is that a good sign?</summary>

No. The KL term is 0 only when the encoder outputs the prior, so here $$q_\phi(z \mid x) \approx p(z)$$ for every input. The code then carries almost no information about $$x$$, and the decoder models the data on its own. This is posterior collapse. The usual remedies are a weaker decoder, or a KL weight that starts at 0 and grows slowly.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train an autoencoder with linear encoder and decoder, a 10-dimensional code and squared error on centred data. What has it learned?</summary>

If training finds the best weights, it has learned the same projection as PCA with 10 components: onto the first 10 principal directions. So it has the same reconstruction error as PCA, and the columns of its decoder span the same subspace, though they need not be the principal directions themselves (see [A linear autoencoder is PCA](#a-linear-autoencoder-is-pca)).

</details>

## Learn more

- [CS236 Deep Generative Models notes](https://deepgenerativemodels.github.io/): the notes on variational autoencoders and the ELBO.
- [Lilian Weng, "From Autoencoder to Beta-VAE"](https://lilianweng.github.io/posts/2018-08-12-vae/): a clean tour from autoencoders to VAEs and their variants.
- Kingma and Welling, [An Introduction to Variational Autoencoders](https://arxiv.org/abs/1906.02691): a long tutorial by the authors of the VAE.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 14 Autoencoders and ch. 20 Deep Generative Models.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** A plain autoencoder and a VAE, both with a 2-D code, trained on the same 1,797 digit images (8×8 pixels).

(a) The autoencoder's codes, coloured by digit: regions of irregular shape and size, with empty areas between them, placed without regard to the origin.

(b) The VAE's codes (the means μ that its encoder outputs) fill the area where the standard Gaussian N(0, I) has its mass; the dashed circles mark 1 and 2 standard deviations.

(c) The same 24 random codes from N(0, I), decoded by each model. The autoencoder returns the few digits whose codes happen to lie near the origin, and some shapes that are not digits; the VAE returns a mix of digits. A thick frame marks an image farther from every training image than 99% of the model's own reconstructions are. Averaged over four training runs, 29% of the autoencoder's samples are that far away, against 5% of the VAE's.

</div>
