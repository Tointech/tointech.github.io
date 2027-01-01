---
title: Flow Matching
updated: 2027-01-01
order: 4
tags: [generative-models, flows]
aliases: [Rectified Flow, Continuous Normalizing Flows]
---

> **Why it matters.** [[Diffusion Models]] generate by integrating a carefully derived stochastic process backwards. Flow matching gets the same kind of generator from a simpler idea: learn a velocity field that carries noise to data along chosen paths, by plain regression, and sample by integrating an ordinary differential equation. It gives a clean derivation, freedom to pick straight paths that need fewer sampling steps, and it is the training objective of Stable Diffusion 3 and many newer image, video and audio models.

**Builds on:** [[Diffusion Models]] · [[Gaussian Distribution]] · [[Expectation and Variance]] · [[Partial Derivatives and Gradients]] · [[Loss Functions]]<br>**Leads to:** [[Knowledge Distillation]] · [[Policy Gradients]]
{: .nb-path}

## Generating by following a velocity field

Picture every noise sample as a particle. A **velocity field** $$v(x, t)$$ tells each particle at position $$x$$ and time $$t$$ which way to move and how fast. Start the particles at $$t = 0$$ as samples from a simple distribution $$p_0 = \mathcal{N}(0, I)$$, let each follow the ordinary differential equation

$$
\frac{d x_t}{d t} = v(x_t, t)
$$

until $$t = 1$$, and look at where they land. If the field is right, the cloud of landing points is distributed like the data. Such a model is a **continuous normalizing flow** (CNF): a deterministic, invertible map from noise to data, defined by a neural network $$v_\theta$$ and computed by an ODE solver. (Convention in this note: $$t = 0$$ is noise and $$t = 1$$ is data, as in the flow-matching papers; the [[Diffusion Models]] note runs time the other way, and so does the Stable Diffusion 3 paper.)

Below, 260 noise particles follow such a field into two half-moons, in 100 small steps. What happens if each particle asks for its direction once and goes all the way in one step?

<figure class="nb-fig">
<div class="nb-widget" data-widget="flow" data-config='{}'></div>
<figcaption>Blue: particles that start as noise. Orange: where the data live. No network here: for data this simple, the right field can be computed exactly. Press ▶, then try fewer steps.</figcaption>
</figure>

What to notice:

- No particle is told where to end. Each one only follows the local direction, and together they form the two moons.
- Switch on the paths: they bend, because the best direction changes on the way.
- With one step, all particles land on the same point, the average of the data, where there is hardly any data. At the start every particle sees only the average direction.
- So bent paths need many steps. This is why this note cares about straight ones.

**Why training such a model used to be slow.** CNFs were introduced with neural ODEs (Chen et al., 2018) and trained by maximum likelihood. For that, the model must say how likely each training example is. To find out, one had to follow the example along its whole path with an ODE solver and keep track, at every solver step, of how much the surrounding cloud is being squeezed or spread out. That made training slow, and CNFs stayed niche.

(In symbols, the log density along a trajectory obeys $$\frac{d}{dt} \log p_t(x_t) = -\nabla \cdot v(x_t, t)$$. The right-hand side contains the divergence, the trace of the [[Jacobian]] of $$v$$. The divergence is positive where the field spreads particles apart, and there the density falls.)

**Flow matching** (Lipman et al., 2022; closely related to rectified flow by Liu et al. and stochastic interpolants by Albergo and Vanden-Eijnden, all 2022) removes the simulation from training altogether: the field is learned by regression on samples, exactly as cheaply as a diffusion model's noise predictor.

## Probability paths and the continuity equation

As the particles move, their distribution changes: $$p_0$$ is the noise, $$p_t$$ is the cloud at time $$t$$, $$p_1$$ should be the data distribution $$q$$. The family $$(p_t)_{t \in [0,1]}$$ is a **probability path**. A field $$v$$ **generates** a path if moving particles along $$v$$ turns $$p_0$$ into exactly $$p_t$$ at every $$t$$.

How can we check that a field generates a path? Count particles. Take a small interval on a line, and suppose that mass flows in at its left end at a rate of 0.3 per unit of time and flows out at its right end at a rate of 0.1. Then the mass inside grows at a rate of 0.2. Particles are only moved, never created or destroyed, so nothing else can change it.

The rate at which mass passes a point $$x$$ is the density times the velocity, $$p v$$. So in one dimension the rule is $$\partial_t p = -\partial_x (p v)$$: the density at a point falls if more mass flows out to the right than flows in from the left. In any dimension it is called the **continuity equation**:

$$
\frac{\partial p_t(x)}{\partial t} + \nabla \cdot \big( p_t(x) \, v(x, t) \big) = 0 .
$$

This note uses it only once, in the closed proof below.

## The flow matching objective

If we knew a field $$u_t(x)$$ that generates a path from noise to data, we could fit the network to it:

$$
L_{\text{FM}}(\theta) = \mathbb{E}_{t \sim U[0,1]} \; \mathbb{E}_{x \sim p_t} \Big[ \big\lVert v_\theta(x, t) - u_t(x) \big\rVert^2 \Big] .
$$

But we do not: $$u_t$$ depends on the whole unknown data distribution. The solution is to build the path from simple pieces.

### Conditional paths

Fix one data point $$x_1$$ and choose a simple path from noise to that point. The most common choice is the straight line: draw $$x_0 \sim \mathcal{N}(0, I)$$ and set

$$
x_t = (1 - t) \, x_0 + t \, x_1 .
$$

At time $$t$$ this point is Gaussian, $$p_t(x \mid x_1) = \mathcal{N}\big( t x_1, (1 - t)^2 I \big)$$, sliding from the standard Gaussian at $$t = 0$$ to a spike at $$x_1$$ at $$t = 1$$. For example, take the noise $$x_0 = -1$$ and the data point $$x_1 = 3$$. At $$t = 0.25$$ the particle is at $$0.75 \cdot (-1) + 0.25 \cdot 3 = 0$$. It covers the distance $$3 - (-1) = 4$$ in one unit of time, so its velocity is 4 the whole way. In general the velocity is constant,

$$
\frac{d x_t}{d t} = x_1 - x_0 .
$$

A field must give the velocity from the position $$x$$ alone, without knowing $$x_0$$. So substitute $$x_0 = (x - t x_1)/(1 - t)$$:

$$
u_t(x \mid x_1) = x_1 - \frac{x - t x_1}{1 - t} = \frac{x_1 - x}{1 - t} :
$$

point from where you are toward $$x_1$$, at the speed needed to arrive at $$t = 1$$. In the example, at position 0 and $$t = 0.25$$, this gives $$(3 - 0)/0.75 = 4$$ again. (Lipman et al. keep a tiny final width $$\sigma_{\min}$$, $$x_t = t x_1 + (1 - (1 - \sigma_{\min}) t) \, x_0$$; with $$\sigma_{\min} = 0$$ it is the line above, the rectified-flow path.)

### The marginal path and field

Averaging the conditional paths over the data gives the **marginal path**

$$
p_t(x) = \int p_t(x \mid x_1) \, q(x_1) \, dx_1 ,
$$

which is the noise at $$t = 0$$ and the data distribution at $$t = 1$$, what we want. Which field generates it?

Consider data with only two points, $$-2$$ and $$+2$$, equally likely. A particle is at $$x = 0.25$$ at time $$t = 0.5$$. If it is on its way to $$+2$$, its velocity is $$(2 - 0.25)/0.5 = 3.5$$. If it is on its way to $$-2$$, its velocity is $$(-2 - 0.25)/0.5 = -4.5$$. The field can give only one velocity at this spot, and the natural guess is the average, weighted by how likely each destination is. Here $$+2$$ has probability 0.88 and $$-2$$ has probability 0.12 (the [one-dimensional example](#a-one-dimensional-example) below shows how to compute this), and the weighted average is about 2.55.

For general data the same average reads

$$
u_t(x) = \int u_t(x \mid x_1) \, \frac{p_t(x \mid x_1) \, q(x_1)}{p_t(x)} \, dx_1 = \mathbb{E}\big[ u_t(x \mid x_1) \;\big\vert\; x_t = x \big] .
$$

The guess is right: this average field carries the noise to the data. We still cannot compute it, because it averages over the whole data set. But it is an average of simple pieces, and averages are what regression learns.

<details class="nb-more" markdown="1">
<summary markdown="span">The proof with the continuity equation</summary>

Each conditional pair satisfies its own continuity equation, $$\partial_t p_t(x \mid x_1) = -\nabla \cdot \big( p_t(x \mid x_1) \, u_t(x \mid x_1) \big)$$. Then, step by step,

$$
\partial_t p_t(x) = \int \partial_t p_t(x \mid x_1) \, q(x_1) \, dx_1
$$

$$
= -\int \nabla \cdot \big( p_t(x \mid x_1) \, u_t(x \mid x_1) \big) \, q(x_1) \, dx_1
$$

$$
= -\nabla \cdot \int p_t(x \mid x_1) \, u_t(x \mid x_1) \, q(x_1) \, dx_1
$$

$$
= -\nabla \cdot \big( p_t(x) \, u_t(x) \big),
$$

where the last line uses the definition of $$u_t$$ (multiply both sides of it by $$p_t(x)$$). So $$u_t$$ generates the marginal path. It is still intractable, since it is a posterior average over the data, but now it is written as an expectation of something simple.

</details>

### Why the conditional loss has the same gradient

We want the network to learn the average velocity $$u_t(x)$$, which we cannot compute. What we can do is draw one random data point $$x_1$$ and compute the velocity toward it. So use that as the target. This is the **conditional flow matching** loss:

$$
L_{\text{CFM}}(\theta) = \mathbb{E}_{t, \; x_1 \sim q, \; x \sim p_t(\cdot \mid x_1)} \Big[ \big\lVert v_\theta(x, t) - u_t(x \mid x_1) \big\rVert^2 \Big] .
$$

At first this looks like the wrong target, because the same point can get different answers. At $$x = 0.25$$ and $$t = 0.5$$ in the example above, the network is told 3.5 in 88% of the cases and −4.5 in the other 12%. But it must give one answer for that point, and the answer with the smallest squared error is the average of the targets ([[Loss Functions]], [[Expectation and Variance]]). That average is 2.55, exactly the $$u_t(x)$$ we wanted.

The general statement is that $$L_{\text{CFM}}$$ differs from $$L_{\text{FM}}$$ only by a constant that does not depend on $$\theta$$. A constant has no slope, so training with either loss gives the same gradient.

<details class="nb-more" markdown="1">
<summary markdown="span">The proof, term by term</summary>

Claim: $$L_{\text{FM}}$$ and $$L_{\text{CFM}}$$ differ by a constant that does not depend on $$\theta$$, so they have the same gradient. Expand both squares. Write $$v = v_\theta(x, t)$$.

**The model term.** The term $$\lVert v \rVert^2$$: in $$L_{\text{FM}}$$ it is averaged over $$x \sim p_t$$; in $$L_{\text{CFM}}$$ over $$x_1 \sim q$$ then $$x \sim p_t(\cdot \mid x_1)$$, which is the same distribution of $$x$$. Equal.

**The cross term.** In $$L_{\text{FM}}$$, using the definition of $$u_t$$:

$$
\mathbb{E}_{x \sim p_t} \big[ v^\top u_t(x) \big] = \int p_t(x) \, v^\top \! \int u_t(x \mid x_1) \frac{p_t(x \mid x_1) \, q(x_1)}{p_t(x)} \, dx_1 \, dx
$$

$$
= \iint v^\top u_t(x \mid x_1) \, p_t(x \mid x_1) \, q(x_1) \, dx_1 \, dx = \mathbb{E}_{x_1, \, x} \big[ v^\top u_t(x \mid x_1) \big],
$$

which is the cross term of $$L_{\text{CFM}}$$. Equal.

**The rest.** The remaining terms, $$\lVert u_t(x) \rVert^2$$ and $$\lVert u_t(x \mid x_1) \rVert^2$$, do not involve $$\theta$$.

</details>

Hence $$\nabla_\theta L_{\text{FM}} = \nabla_\theta L_{\text{CFM}}$$. The same argument justifies the noise-prediction loss of diffusion models.

## The training recipe

For the linear path the CFM target along the path is simply $$x_1 - x_0$$. One training step:

1. sample data $$x_1 \sim q$$, noise $$x_0 \sim \mathcal{N}(0, I)$$ and a time $$t \in [0, 1]$$;
2. form $$x_t = (1 - t) \, x_0 + t \, x_1$$;
3. take a gradient step on $$\big\lVert v_\theta(x_t, t) - (x_1 - x_0) \big\rVert^2$$.

The algorithm ends here. It needs no noise schedule, no ELBO and no simulation. The network architecture is whatever a diffusion model would use (a U-Net or a Transformer over latent patches), and conditioning and classifier-free guidance work the same way, applied to velocities instead of noise predictions. Stable Diffusion 3 (Esser et al., 2024) trains this rectified-flow objective, sampling $$t$$ from a distribution that puts more weight on intermediate times, where the prediction is hardest, rather than uniformly.

## A one-dimensional example

Take the data to be two points, $$x_1 = -2$$ or $$x_1 = +2$$ with probability $$\tfrac12$$ each, and the linear path. Here the marginal field can be computed exactly.

**The posterior.** Given $$x_1 = m$$, the particle at time $$t$$ is $$\mathcal{N}(t m, (1-t)^2)$$. The log-ratio of the two likelihoods at position $$x$$ is

$$
\frac{(x + 2t)^2 - (x - 2t)^2}{2 (1 - t)^2} = \frac{8 x t}{2 (1 - t)^2} = \frac{4 x t}{(1 - t)^2},
$$

so $$P(x_1 = 2 \mid x_t = x)$$ is a sigmoid of this, and the posterior mean is

$$
\hat{x}_1(x, t) = \mathbb{E}[x_1 \mid x_t = x] = 2 \tanh\!\Big( \frac{2 x t}{(1 - t)^2} \Big)
$$

(using $$2 \sigma(z) - 1 = \tanh(z/2)$$; see [[Logistic Regression]]).

**The field.** Averaging $$u_t(x \mid x_1) = (x_1 - x)/(1 - t)$$ over the posterior,

$$
u_t(x) = \frac{\hat{x}_1(x, t) - x}{1 - t} .
$$

At every point the field aims at the posterior-mean destination. Early on ($$t$$ small) the posterior is undecided and $$\hat{x}_1 \approx 0$$; as $$t$$ grows the tanh sharpens and each particle commits to the nearer point.

<figure class="nb-fig">
<svg viewBox="0 0 560 320" width="560" role="img" aria-label="Flow matching on a toy one-dimensional problem: straight conditional paths from Gaussian noise to two data points cross, while the learned ODE trajectories curve and never cross">
<line class="ax" x1="70" y1="270" x2="430" y2="270"/>
<line class="ax" x1="70" y1="30" x2="70" y2="270"/>
<line class="grid" x1="70" y1="230.0" x2="430" y2="230.0"/><text class="ts" x="62" y="234.0" text-anchor="end">−2</text>
<line class="grid" x1="70" y1="150.0" x2="430" y2="150.0"/><text class="ts" x="62" y="154.0" text-anchor="end">0</text>
<line class="grid" x1="70" y1="70.0" x2="430" y2="70.0"/><text class="ts" x="62" y="74.0" text-anchor="end">2</text>
<text class="ts tc" x="70.0" y="286">t = 0</text>
<text class="ts tc" x="250.0" y="286">t = 0.5</text>
<text class="ts tc" x="430.0" y="286">t = 1</text>
<text class="ts" x="62" y="20" text-anchor="end">x</text>
<line class="cm dash" x1="70.0" y1="126.0" x2="430.0" y2="230.0"/>
<line class="cm dash" x1="70.0" y1="174.0" x2="430.0" y2="70.0"/>
<line class="cm dash" x1="70.0" y1="102.0" x2="430.0" y2="230.0"/>
<line class="cm dash" x1="70.0" y1="198.0" x2="430.0" y2="70.0"/>
<line class="cm dash" x1="70.0" y1="142.0" x2="430.0" y2="70.0"/>
<line class="cm dash" x1="70.0" y1="158.0" x2="430.0" y2="230.0"/>
<path class="c1 thick" d="M70.0,230.0 L83.3,227.3 L96.6,225.0 L110.0,223.3 L123.3,222.1 L136.6,221.4 L149.9,221.1 L163.2,221.1 L176.5,221.4 L189.9,221.8 L203.2,222.2 L216.5,222.7 L229.8,223.1 L243.1,223.6 L256.6,224.0 L270.0,224.5 L283.3,224.9 L296.6,225.4 L309.9,225.9 L323.2,226.3 L336.6,226.8 L349.9,227.2 L363.2,227.7 L376.5,228.2 L389.8,228.6 L403.1,229.1 L416.5,229.5 L430.0,230.0"/>
<path class="c1 thick" d="M70.0,198.0 L83.3,196.4 L96.6,195.0 L110.0,194.0 L123.3,193.4 L136.6,193.1 L149.9,193.4 L163.2,194.0 L176.5,195.2 L189.9,196.6 L203.2,198.3 L216.5,200.1 L229.8,201.9 L243.1,203.8 L256.6,205.7 L270.0,207.6 L283.3,209.4 L296.6,211.3 L309.9,213.2 L323.2,215.0 L336.6,216.9 L349.9,218.8 L363.2,220.6 L376.5,222.5 L389.8,224.4 L403.1,226.2 L416.5,228.1 L430.0,230.0"/>
<path class="c1 thick" d="M70.0,174.0 L83.3,173.2 L96.6,172.5 L110.0,172.0 L123.3,171.7 L136.6,171.7 L149.9,171.9 L163.2,172.5 L176.5,173.6 L189.9,175.1 L203.2,177.3 L216.5,179.9 L229.8,182.9 L243.1,186.0 L256.6,189.1 L270.0,192.3 L283.3,195.4 L296.6,198.5 L309.9,201.7 L323.2,204.8 L336.6,208.0 L349.9,211.1 L363.2,214.2 L376.5,217.4 L389.8,220.5 L403.1,223.7 L416.5,226.8 L430.0,230.0"/>
<path class="c1 thick" d="M70.0,158.0 L83.3,157.7 L96.6,157.5 L110.0,157.3 L123.3,157.2 L136.6,157.2 L149.9,157.3 L163.2,157.6 L176.5,158.0 L189.9,158.7 L203.2,159.9 L216.5,161.7 L229.8,164.4 L243.1,168.0 L256.6,172.2 L270.0,176.6 L283.3,181.1 L296.6,185.5 L309.9,190.0 L323.2,194.4 L336.6,198.8 L349.9,203.3 L363.2,207.7 L376.5,212.2 L389.8,216.6 L403.1,221.0 L416.5,225.5 L430.0,230.0"/>
<path class="c1 thick" d="M70.0,142.0 L83.3,142.3 L96.6,142.5 L110.0,142.7 L123.3,142.8 L136.6,142.8 L149.9,142.7 L163.2,142.4 L176.5,142.0 L189.9,141.3 L203.2,140.1 L216.5,138.3 L229.8,135.6 L243.1,132.0 L256.6,127.8 L270.0,123.4 L283.3,118.9 L296.6,114.5 L309.9,110.0 L323.2,105.6 L336.6,101.2 L349.9,96.7 L363.2,92.3 L376.5,87.8 L389.8,83.4 L403.1,79.0 L416.5,74.5 L430.0,70.0"/>
<path class="c1 thick" d="M70.0,126.0 L83.3,126.8 L96.6,127.5 L110.0,128.0 L123.3,128.3 L136.6,128.3 L149.9,128.1 L163.2,127.5 L176.5,126.4 L189.9,124.9 L203.2,122.7 L216.5,120.1 L229.8,117.1 L243.1,114.0 L256.6,110.9 L270.0,107.7 L283.3,104.6 L296.6,101.5 L309.9,98.3 L323.2,95.2 L336.6,92.0 L349.9,88.9 L363.2,85.8 L376.5,82.6 L389.8,79.5 L403.1,76.3 L416.5,73.2 L430.0,70.0"/>
<path class="c1 thick" d="M70.0,102.0 L83.3,103.6 L96.6,105.0 L110.0,106.0 L123.3,106.6 L136.6,106.9 L149.9,106.6 L163.2,106.0 L176.5,104.8 L189.9,103.4 L203.2,101.7 L216.5,99.9 L229.8,98.1 L243.1,96.2 L256.6,94.3 L270.0,92.4 L283.3,90.6 L296.6,88.7 L309.9,86.8 L323.2,85.0 L336.6,83.1 L349.9,81.2 L363.2,79.4 L376.5,77.5 L389.8,75.6 L403.1,73.8 L416.5,71.9 L430.0,70.0"/>
<path class="c1 thick" d="M70.0,70.0 L83.3,72.7 L96.6,75.0 L110.0,76.7 L123.3,77.9 L136.6,78.6 L149.9,78.9 L163.2,78.9 L176.5,78.6 L189.9,78.2 L203.2,77.8 L216.5,77.3 L229.8,76.9 L243.1,76.4 L256.6,76.0 L270.0,75.5 L283.3,75.1 L296.6,74.6 L309.9,74.1 L323.2,73.7 L336.6,73.2 L349.9,72.8 L363.2,72.3 L376.5,71.8 L389.8,71.4 L403.1,70.9 L416.5,70.5 L430.0,70.0"/>
<polyline class="c2 thick" fill="none" points="70.0,130.0 250.0,140.0 430.0,89.1"/>
<circle class="f2" cx="70.0" cy="130.0" r="4"/>
<circle class="f2" cx="250.0" cy="140.0" r="4"/>
<circle class="f2" cx="430.0" cy="89.1" r="4"/>
<line class="c1 thick" x1="445" y1="140" x2="470" y2="140"/><text class="ts" x="476" y="144">ODE paths</text>
<line class="cm dash" x1="445" y1="162" x2="470" y2="162"/><text class="ts" x="476" y="166">conditional</text><text class="ts" x="476" y="178">paths x₀→x₁</text>
<line class="c2 thick" x1="445" y1="200" x2="470" y2="200"/><text class="ts" x="476" y="204">Euler, 2 steps</text>
<text class="ts" x="445" y="74.0">data x₁ = +2</text>
<text class="ts" x="445" y="234.0">data x₁ = −2</text>
<text class="ts tc" x="70.0" y="300">noise</text><text class="ts tc" x="430.0" y="300">data</text>
</svg>
<figcaption>Figure 1. Noise x₀ ~ N(0, 1) (left) is carried to two data points ±2 (right) on the linear path. Dashed: conditional paths, straight lines that cross each other. Blue: trajectories of the learned marginal field, computed exactly for this toy; they bend and never cross, so each noise value has one destination. Orange: two Euler steps from x₀ = 0.5 land at 1.52, not at 2.</figcaption>
</figure>

Figure 1 shows the key geometric fact. The **conditional** paths are straight but cross each other: noise at $$x_0 = 0.6$$ might be paired with $$-2$$ and noise at $$-0.6$$ with $$+2$$. The **marginal** trajectories cannot cross, because an ODE gives each point one velocity; where conditional lines cross, the field averages them, and the trajectories bend. Noise above 0 goes to $$+2$$, noise below 0 to $$-2$$, and each half of the Gaussian is squeezed onto its point.

**Sampling with few steps.** Integrate from $$x_0 = 0.5$$ with Euler steps $$x \leftarrow x + h \, u_t(x)$$.

- One step ($$h = 1$$): at $$t = 0$$, $$\hat{x}_1 = 0$$, so $$u_0(0.5) = -0.5$$ and $$x_1 = 0.5 - 0.5 = 0$$. Every starting point lands on $$0$$, the *mean* of the data, which is not a data point at all. This is the one-step failure of any such model: the first velocity points at the average, a blurry image in the image case.
- Two steps ($$h = 0.5$$): first $$x = 0.5 + 0.5 \cdot (-0.5) = 0.25$$ at $$t = 0.5$$. There $$\hat{x}_1 = 2 \tanh(2 \cdot 0.25 \cdot 0.5 / 0.25) = 2 \tanh(1) = 1.523$$, so $$u = (1.523 - 0.25)/0.5 = 2.546$$ and $$x = 0.25 + 0.5 \cdot 2.546 = 1.523$$.
- Four steps: 2.000 (to three decimals), the same as the exact ODE solution.

Notice that the last Euler step always lands on $$\hat{x}_1$$ at the last time visited: a step of size $$1 - t$$ along $$(\hat{x}_1 - x)/(1 - t)$$ jumps exactly to the predicted destination. Sampling is a sequence of "predict the destination, move part of the way, predict again".

## Straight paths and fewer steps

The Euler error comes entirely from curvature. If every marginal trajectory were a straight line traversed at constant speed, one Euler step would be exact, and the model could generate in a single network evaluation. The linear conditional path makes *conditional* trajectories straight, but, as the example shows, the marginal ones bend wherever conditional paths cross. Two ideas reduce the crossing.

**Reflow** (rectified flow, Liu et al.). Train a flow, then sample many pairs $$(x_0, \Phi(x_0))$$ where $$\Phi$$ is the trained ODE map from noise to data. These pairs come from non-crossing trajectories, so the straight lines between them cross much less than random pairs. Retrain on these pairs with the same linear-path loss. The new flow has straighter trajectories, and repeating the procedure straightens it further; Liu et al. show that reflow never increases the transport cost for any convex cost. A straightened flow can then be distilled into a one-step generator ([[Knowledge Distillation]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/flow-matching-rectified-flow.png" alt="Four panels of trajectories between two purple noise clusters on the left and two red data clusters on the right, plus a small sketch and a legend. (a) Dashed straight lines between random pairs cross in an X. (b) Solid rectified-flow trajectories bend away from the crossing, top to top and bottom to bottom. A sketch shows two crossing arrows rewired at the intersection. (c) Dashed straight lines between the new pairs run horizontally without crossing. (d) Solid trajectories of the retrained flow are straight and horizontal." width="680" loading="lazy">
<figcaption>Figure 2. Making the paths straight ("reflow"), from noise (purple) to data (red). (a) Lines between random pairs cross. (b) A flow cannot cross, so its paths bend. (c) Pair each noise point with the place the flow took it to, and the lines no longer cross. (d) A flow retrained on these pairs is straight, so one step is enough. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Source: Liu, Gong and Liu (2022), <a href="https://arxiv.org/abs/2209.03003">Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow</a>, Fig. 2.</span></figcaption>
</figure>

**Better couplings.** Instead of pairing each data point with independent noise, pair them within a minibatch by solving a small optimal-transport assignment (match each noise sample to a nearby data point). Nearby pairs give shorter, less crossing lines and straighter marginal paths from the start.

**Learning long steps.** A third idea leaves the trajectories curved and changes what the network predicts. The *average velocity* between times $$t$$ and $$s$$ is the displacement divided by the time it took, $$(x_s - x_t)/(s - t)$$; one step with it lands exactly on the trajectory, however much the trajectory bends. In the toy above, the exact trajectory from $$x_0 = 0.5$$ ends at 2, so its average velocity over $$[0, 1]$$ is 1.5, although the velocity at $$t = 0$$ is −0.5. MeanFlow (Geng et al., 2025) trains a network to predict this average velocity for any pair of times, without a pretrained teacher. Consistency models (Song et al., 2023), which map any point of a trajectory to its end, and shortcut models (Frans et al., 2024), which take the step size as an input, are close relatives. All of them can generate in one or a few network evaluations.

In practice, image models trained with the linear path sample well in roughly 20 to 50 solver steps, compared with the 1,000 of the original DDPM sampler; higher-order solvers such as Heun's method (two network evaluations per step, second-order accurate) trade evaluations per step for fewer steps.

## Relation to diffusion

Flow matching works for any conditional path, not only straight lines. The general **Gaussian path** is

$$
x_t = \alpha_t \, x_1 + \sigma_t \, x_0, \qquad x_0 \sim \mathcal{N}(0, I),
$$

with $$\alpha_0 = 0, \sigma_0 = 1$$ (noise) and $$\alpha_1 = 1, \sigma_1 \approx 0$$ (data). Here $$\alpha_t$$ is the weight of the data and $$\sigma_t$$ the weight of the noise. (So $$\alpha_t$$ corresponds to $$\sqrt{\bar{\alpha}_t}$$ in the notation of [[Diffusion Models]], not to $$1 - \beta_t$$.) The conditional velocity target is the time derivative, $$\dot{\alpha}_t x_1 + \dot{\sigma}_t x_0$$.

Two choices of the weights give the two families:

- **Linear path:** $$\alpha_t = t$$ and $$\sigma_t = 1 - t$$. The weights add up to 1.
- **Path of a DDPM:** $$\alpha_t^2 + \sigma_t^2 = 1$$ (with time reversed and reparametrized). The *squared* weights add up to 1, which keeps the variance fixed, so it is called variance-preserving. Flow matching on this path recovers the deterministic probability-flow ODE of the diffusion model.

So diffusion models and flow-matching models are the same kind of object, an ODE between noise and data with Gaussian conditional paths. They differ in the path (curved variance-preserving vs straight) and in how the regression is weighted across times.

<figure class="nb-fig">
<img src="/assets/img/notebook/flow-matching-diffusion-vs-ot-paths.png" alt="Two square panels with a shaded blob for the noise distribution, a black square at its centre and a black dot for one data point. Left, 'Diffusion': seven coloured paths from different noise samples curve towards the dot, some looping past it and turning back. Right, 'OT': seven straight coloured lines run from the same starting points to the dot." width="480" loading="lazy">
<figcaption>Figure 3. Conditional paths from several noise samples to one data point (black dot); the shading is the noise distribution. Left: on the diffusion (variance-preserving) path the trajectories curve and some overshoot before turning back. Right: on the linear (optimal-transport) path each sample moves in a straight line at constant speed.
<span class="nb-credit">Source: Lipman et al. (2022), <a href="https://arxiv.org/abs/2210.02747">Flow Matching for Generative Modeling</a>, Fig. 3.</span></figcaption>
</figure>

### Converting between predictions

On the linear path, the velocity, the noise and the clean data determine each other given $$x_t$$. From $$x_t = t x_1 + (1 - t) x_0$$ and $$v = x_1 - x_0$$:

$$
\hat{x}_1 = x_t + (1 - t) \, v, \qquad \hat{x}_0 = x_t - t \, v .
$$

(Check: $$x_t + (1 - t)(x_1 - x_0) = t x_1 + (1 - t) x_0 + (1 - t) x_1 - (1 - t) x_0 = x_1$$.) So a velocity network is also a denoiser ($$\hat{x}_1$$) and a noise predictor ($$\hat{x}_0$$, the $$\epsilon$$ of diffusion). The losses differ only in weighting: since $$\hat{x}_0 - x_0 = -t \, (v_\theta - v)$$, the velocity error equals the noise-prediction error divided by $$t$$,

$$
\lVert v_\theta - v \rVert^2 = \frac{1}{t^2} \lVert \hat{x}_0 - x_0 \rVert^2 = \frac{1}{(1 - t)^2} \lVert \hat{x}_1 - x_1 \rVert^2 .
$$

### Euler on the linear path is DDIM

Take one Euler step from $$t$$ to a later time $$s$$, with the network's velocity $$v = \hat{x}_1 - \hat{x}_0$$. Using $$x_t = t \hat{x}_1 + (1 - t) \hat{x}_0$$ (which holds by the definitions above),

$$
x_s = x_t + (s - t) \, v
$$

$$
= t \hat{x}_1 + (1 - t) \hat{x}_0 + (s - t)(\hat{x}_1 - \hat{x}_0)
$$

$$
= s \, \hat{x}_1 + (1 - s) \, \hat{x}_0 .
$$

The Euler step predicts the clean sample and the noise, then re-mixes them at the new noise level with the *same* noise. That is exactly the deterministic DDIM update of [[Diffusion Models]], written for the linear path. DDIM's surprising few-step quality is Euler integration of a flow, and straighter paths make that integration more accurate.

## Likelihoods and other uses

Because the sampler is an invertible ODE, a flow-matching model also gives exact log-likelihoods through the change-of-variables formula above (integrate the divergence of $$v_\theta$$ along the trajectory), which GANs cannot and diffusion models can only through their probability-flow ODE. The framework does not need Gaussian noise at $$t = 0$$ either: any source distribution and any coupling with the data work, so the same recipe learns maps between two data distributions (image-to-image translation, or moving cell-state distributions in biology), and it extends to data on manifolds and to discrete tokens. Like diffusion models, flow models can also be fine-tuned toward a reward by treating the sampling trajectory as a sequence of actions ([[Policy Gradients]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">One training step on the linear path draws noise $$x_0 = (-1, 0.5)$$, data $$x_1 = (3, 1)$$ and $$t = 0.25$$. What input $$x_t$$ does the network see, and what is its regression target?</summary>

$$x_t = 0.75 \cdot (-1, 0.5) + 0.25 \cdot (3, 1) = (0, 0.625)$$. The target is the constant velocity $$x_1 - x_0 = (4, 0.5)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The regression target $$x_1 - x_0$$ depends on a random pairing of noise and data, and different pairs can pass through the same $$x_t$$ with different targets. Why does the network still learn the right field?</summary>

Squared-error regression on noisy targets learns their conditional mean, and the mean of the conditional velocities given $$x_t = x$$ is exactly the marginal field $$u_t(x)$$. Formally, the conditional loss differs from the intractable marginal one by a constant, so both have the same gradient (see [Why the conditional loss has the same gradient](#why-the-conditional-loss-has-the-same-gradient)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Every conditional path is a straight line. Does that mean a trained flow-matching model can generate with a single Euler step?</summary>

No. Conditional paths cross, and an ODE gives each point one velocity, so the marginal trajectories bend where they would cross. A single step from $$t = 0$$ follows the first velocity, which points at the average of the data, and lands on a blurry mean rather than on a data point.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On the linear path at $$t = 0.5$$, the network sees $$x_t = 1$$ and predicts velocity $$v = 2$$. What clean sample and what noise does this imply?</summary>

$$\hat x_1 = x_t + (1 - t)\, v = 1 + 0.5 \cdot 2 = 2$$ and $$\hat x_0 = x_t - t\, v = 1 - 0.5 \cdot 2 = 0$$. Check: $$0.5 \cdot 2 + 0.5 \cdot 0 = 1 = x_t$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">How does reflow make a trained flow need fewer sampling steps?</summary>

It samples pairs $$(x_0, \Phi(x_0))$$ from the trained flow, whose trajectories do not cross, so the straight lines between these pairs cross much less than lines between random pairs. Retraining on them gives straighter marginal trajectories, and on a straight trajectory traversed at constant speed one Euler step is exact.

</details>

## Learn more

- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747): the FM and CFM objectives, the equal-gradient theorem and Gaussian paths.
- Liu, Gong and Liu, [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003): the linear path, reflow and its straightening.
- Geng et al., [Mean Flows for One-step Generative Modeling](https://arxiv.org/abs/2505.13447): learning the average velocity instead of the instantaneous one.
- Chen et al., [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366): continuous normalizing flows and the instantaneous change of variables.
- Lipman et al., [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) (2024): a long tutorial with derivations and a reference implementation.
- [CS236 Deep Generative Models](https://deepgenerativemodels.github.io/): the notes on normalizing flows, the starting point for continuous flows.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 2, the chapters on normalizing flows and diffusion models.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Reflow on a 2-D toy, from noise π₀ (purple) to data π₁ (red). (a) Straight lines between random pairs (X₀, X₁) cross.

(b) The trained flow cannot cross, so its trajectories bend where the lines met (the sketch in the middle).

(c) Straight lines between the pairs (Z₀, Z₁) that this flow produces no longer cross, and

(d) the flow retrained on them is straight, so a single Euler step lands on the data.

</div>
