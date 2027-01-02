---
title: Flow Matching
updated: 2027-01-02
order: 4
tags: [generative-models, flows]
aliases: [Rectified Flow, Continuous Normalizing Flows]
---

> **Why it matters.** [[Diffusion Models]] add noise to data in many random steps and learn to go back. Flow matching builds the same kind of generator in a more direct way. We choose paths that lead from noise to data, and train a network, with a squared error, to say in which direction and how fast to move at every point. To generate, we start from noise and follow these directions. The paths can be chosen straight, and then fewer steps are needed. Stable Diffusion 3 is trained in this way, and so are many newer models for images, video and audio.

**Builds on:** [[Diffusion Models]] · [[Gaussian Distribution]] · [[Expectation and Variance]] · [[Partial Derivatives and Gradients]] · [[Loss Functions]]<br>**Leads to:** [[Knowledge Distillation]] · [[Policy Gradients]]
{: .nb-path}

## Generating by following a velocity field

Think of every noise sample as a particle that can move. For an image, its position $$x$$ is the vector of all pixel values. A **velocity field** $$v(x, t)$$ tells a particle at position $$x$$ and time $$t$$ in which direction to move and how fast. At $$t = 0$$, the starting positions are drawn from the standard Gaussian $$p_0 = \mathcal{N}(0, I)$$. Then each particle moves with the velocity that the field gives at its current place. If $$x_t$$ is its position at time $$t$$, this rule is an ordinary differential equation (ODE):

$$
\frac{d x_t}{d t} = v(x_t, t)
$$

Here $$dx_t / dt$$ is the change of position per unit of time, that is, the velocity. The particles move until $$t = 1$$. If the field is right, their final positions follow the distribution of the data.

Such a model is called a **continuous normalizing flow** (CNF). The field is a neural network $$v_\theta$$ with weights $$\theta$$. There is no randomness on the way, so the same noise always gives the same result, and by moving backwards we can get the noise back from the result. To compute a path, a program called an ODE solver takes many small steps: ask the network for the velocity, move a little, ask again.

(In this note, $$t = 0$$ is noise and $$t = 1$$ is data, as in the papers on flow matching. In the [[Diffusion Models]] note and in the Stable Diffusion 3 paper, time runs the other way.)

Below, 260 noise particles follow such a field into two half-moons, in 100 small steps. What happens if each particle asks for its direction once and goes all the way in one step?

<figure class="nb-fig">
<div class="nb-widget" data-widget="flow" data-config='{}'></div>
<figcaption>Blue: particles that start as noise. Orange: where the data points are. There is no network here, because for data this simple the right field can be computed exactly. Press ▶, then try fewer steps.</figcaption>
</figure>

What to notice:

- No particle is told where to end. Each one only follows the local direction, and together they form the two moons.
- Switch on the paths: they bend, because the best direction changes on the way.
- With one step, all particles land on the same point, the average of the data, where there is hardly any data. At the start every particle sees only the average direction.
- So bent paths need many steps. This is why this note cares about straight ones.

**Why training such a model used to be slow.** CNFs were introduced together with neural ODEs (Chen et al., 2018) and trained with maximum likelihood. For that, the model must say how probable each training example is. To find out, one had to follow the example along its whole path with an ODE solver. At every step, one also had to compute whether the particles around it move closer together, so that the density rises, or further apart, so that it falls. So one training step needed many runs of the network.

(In symbols, the log density along a path changes as $$\frac{d}{dt} \log p_t(x_t) = -\nabla \cdot v(x_t, t)$$, where $$p_t$$ is the density of the particles at time $$t$$. The expression $$\nabla \cdot v$$ is called the divergence. It is the sum of the derivatives of each entry of $$v$$ with respect to the same entry of $$x$$, the trace of the [[Jacobian]] of $$v$$. It is positive where the field moves particles apart, and there the density falls.)

**Flow matching** (Lipman et al., 2022) does not follow any path during training. The network learns the field with a squared error on random points, and it runs once per example, like the noise predictor of a diffusion model. Two other works of 2022 found almost the same method: rectified flow (Liu et al.) and stochastic interpolants (Albergo and Vanden-Eijnden).

## Probability paths and the continuity equation

As the particles move, their distribution changes. At $$t = 0$$ it is the noise $$p_0$$, at time $$t$$ we call it $$p_t$$, and at $$t = 1$$ it should be the distribution of the data, which we call $$q$$. All these distributions together, one for every time between 0 and 1, are a **probability path**. We say that a field $$v$$ **generates** this path if particles that start from $$p_0$$ and follow $$v$$ have exactly the distribution $$p_t$$ at every time $$t$$.

How can we check this for a given field? Count particles. Take a small interval on a line, and measure the particles in it as a fraction of all particles. Suppose that particles enter at the left end at a rate of 0.3 per unit of time and leave at the right end at a rate of 0.1. Then the fraction inside grows at a rate of 0.2. Nothing else can change it, because particles only move and never appear or disappear.

The rate at which particles pass a point $$x$$ is the density there times the velocity, $$p v$$: more particles pass if they are closer together or if they move faster. So in one dimension the rule is $$\partial_t p = -\partial_x (p v)$$. Here $$\partial_t$$ and $$\partial_x$$ are the derivatives with respect to time and position. The density at a point falls if the flow $$p v$$ grows from left to right, because then more leaves on the right than enters on the left. In several dimensions, we add up the same derivative for every direction, which is the divergence from above. The rule is called the **continuity equation**:

$$
\frac{\partial p_t(x)}{\partial t} + \nabla \cdot \big( p_t(x) \, v(x, t) \big) = 0 .
$$

This note uses it only once, in the first folded proof below.

## The flow matching objective

Suppose we knew a field $$u_t(x)$$ that moves the noise to the data. Then we could train the network $$v_\theta$$ to give the same velocities. We would draw a random time $$t$$ between 0 and 1, all equally likely (written $$t \sim U[0,1]$$), and a random position $$x$$ from $$p_t$$, and measure the squared error:

$$
L_{\text{FM}}(\theta) = \mathbb{E}_{t \sim U[0,1]} \; \mathbb{E}_{x \sim p_t} \Big[ \big\lVert v_\theta(x, t) - u_t(x) \big\rVert^2 \Big] .
$$

This is the flow matching (FM) loss. But we do not know $$u_t$$, because it depends on the distribution of all data. The solution is to build the path from simple pieces, one for each data point.

### Conditional paths

Fix one data point $$x_1$$ and choose a simple path from noise to that point. The most common choice is the straight line: draw $$x_0 \sim \mathcal{N}(0, I)$$ and set

$$
x_t = (1 - t) \, x_0 + t \, x_1 .
$$

For example, take the noise $$x_0 = -1$$ and the data point $$x_1 = 3$$. At $$t = 0.25$$, the particle is at $$0.75 \cdot (-1) + 0.25 \cdot 3 = 0$$. It covers the distance $$3 - (-1) = 4$$ in one unit of time, so its velocity is 4 all the way.

For a fixed $$x_1$$ and random noise $$x_0$$, the position at time $$t$$ is random too. It is a Gaussian multiplied by $$1 - t$$ and moved by $$t x_1$$, so its distribution is $$p_t(x \mid x_1) = \mathcal{N}\big( t x_1, (1 - t)^2 I \big)$$. At $$t = 0$$ this is the standard Gaussian. As $$t$$ grows, its centre moves towards $$x_1$$ and it becomes narrower, and at $$t = 1$$ all particles are at $$x_1$$.

The velocity on a straight line is constant:

$$
\frac{d x_t}{d t} = x_1 - x_0 .
$$

A field must give the velocity from the position $$x$$ and the time $$t$$, without knowing $$x_0$$. So we solve $$x = (1 - t) \, x_0 + t \, x_1$$ for $$x_0$$, which gives $$x_0 = (x - t x_1)/(1 - t)$$, and put this into $$x_1 - x_0$$:

$$
u_t(x \mid x_1) = x_1 - \frac{x - t x_1}{1 - t} = \frac{x_1 - x}{1 - t} .
$$

This is the remaining way $$x_1 - x$$ divided by the remaining time $$1 - t$$. In the example, at position 0 and $$t = 0.25$$, it gives $$(3 - 0)/0.75 = 4$$ again. (In the paper of Lipman et al., the particles do not end exactly at $$x_1$$ but in a very narrow Gaussian around it, with a small standard deviation $$\sigma_{\min}$$: $$x_t = t x_1 + (1 - (1 - \sigma_{\min}) t) \, x_0$$. With $$\sigma_{\min} = 0$$ this is the straight line above, which rectified flow uses.)

### The marginal path and field

Now let $$x_1$$ be a random data point, drawn from $$q$$. Then the particles of all the conditional paths together have the distribution

$$
p_t(x) = \int p_t(x \mid x_1) \, q(x_1) \, dx_1 ,
$$

an average of the conditional distributions over all data points. It is called the **marginal path**. At $$t = 0$$ every conditional path is the same noise, so the average is the noise. At $$t = 1$$ each of them is at its own data point, so the average is the distribution of the data. This is the path we want. Which field generates it?

Consider data with only two points, $$-2$$ and $$+2$$, equally likely. A particle is at $$x = 0.25$$ at time $$t = 0.5$$. If it is on its way to $$+2$$, its velocity is $$(2 - 0.25)/0.5 = 3.5$$. If it is on its way to $$-2$$, its velocity is $$(-2 - 0.25)/0.5 = -4.5$$. The field can give only one velocity for this position and time. A natural guess is the average of the two, in which each destination counts as much as it is probable for a particle that is at this place. Here $$+2$$ has probability 0.88 and $$-2$$ has probability 0.12 (the [one-dimensional example](#a-one-dimensional-example) below shows how to compute this). The average is $$0.88 \cdot 3.5 + 0.12 \cdot (-4.5) \approx 2.55$$ (computed with the unrounded probabilities).

For general data, the sum becomes an integral over all data points. By [[Bayes' Theorem]], the weight of $$x_1$$ is the probability that a particle now at $$x$$ is on its way to $$x_1$$. The right side writes the same average as a conditional expectation, the average over all particles that are at $$x$$ at time $$t$$:

$$
u_t(x) = \int u_t(x \mid x_1) \, \frac{p_t(x \mid x_1) \, q(x_1)}{p_t(x)} \, dx_1 = \mathbb{E}\big[ u_t(x \mid x_1) \;\big\vert\; x_t = x \big] .
$$

The guess is right: this average field moves the noise to the data. We still cannot compute it, because it is an average over the whole distribution of the data. But a network trained with a squared error learns averages, as the next section shows.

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

where the last line uses the definition of $$u_t$$ (multiply both sides of it by $$p_t(x)$$). So $$p_t$$ and $$u_t$$ satisfy the continuity equation, which means that $$u_t$$ generates the marginal path.

</details>

### Why the conditional loss has the same gradient

We want the network to learn the average velocity $$u_t(x)$$, which we cannot compute. But we can draw one random data point $$x_1$$ and a position $$x$$ on a path to it, and compute the velocity towards $$x_1$$. So we use this velocity as the target. This is the **conditional flow matching** (CFM) loss:

$$
L_{\text{CFM}}(\theta) = \mathbb{E}_{t, \; x_1 \sim q, \; x \sim p_t(\cdot \mid x_1)} \Big[ \big\lVert v_\theta(x, t) - u_t(x \mid x_1) \big\rVert^2 \Big] .
$$

At first this looks like the wrong target, because the same point can get different answers. At $$x = 0.25$$ and $$t = 0.5$$ in the example above, the network is told 3.5 in 88% of the cases and −4.5 in the other 12%. But it must give one answer for that point, and the answer with the smallest squared error is the average of the targets ([[Loss Functions]], [[Expectation and Variance]]). This average is 2.55, exactly the $$u_t(x)$$ we wanted.

In general, $$L_{\text{CFM}}$$ is equal to $$L_{\text{FM}}$$ plus a number that does not depend on the weights $$\theta$$. The derivative of such a number is 0, so both losses have the same gradient.

<details class="nb-more" markdown="1">
<summary markdown="span">The proof, term by term</summary>

Claim: $$L_{\text{FM}}$$ and $$L_{\text{CFM}}$$ differ by a constant that does not depend on $$\theta$$, so they have the same gradient. Write $$v = v_\theta(x, t)$$ and expand both squares with $$\lVert v - u \rVert^2 = \lVert v \rVert^2 - 2 v^\top u + \lVert u \rVert^2$$.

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

So $$\nabla_\theta L_{\text{FM}} = \nabla_\theta L_{\text{CFM}}$$, and we can train with the loss that we can compute. Diffusion models use the same fact: the network sees many possible noises for the same $$x_t$$ and learns their average.

## The training recipe

On the straight path, the velocity towards $$x_1$$ is $$x_1 - x_0$$, as we saw above. So this is the target. One training step:

1. draw a data point $$x_1$$, a noise vector $$x_0 \sim \mathcal{N}(0, I)$$ and a time $$t$$ between 0 and 1;
2. compute $$x_t = (1 - t) \, x_0 + t \, x_1$$;
3. take a gradient step on $$\big\lVert v_\theta(x_t, t) - (x_1 - x_0) \big\rVert^2$$.

This is the whole method. There is no list of $$\beta_t$$ to choose, no lower bound on the likelihood to derive, and no path to follow during training. The network can be the same as in a diffusion model, a U-Net or a Transformer that treats patches of the image or of its code as tokens. A text prompt and classifier-free guidance are used in the same way, with velocities in the place of noise predictions.

Stable Diffusion 3 (Esser et al., 2024) is trained with this loss. It does not draw all times $$t$$ equally often, but prefers those in the middle, because there the prediction is hardest. At the two ends, a large part of the answer is already visible: at $$t = 0$$ the network sees the noise $$x_0$$, and near $$t = 1$$ it sees the almost clean data $$x_1$$.

## A one-dimensional example

Take the two data points from above again, $$x_1 = -2$$ and $$x_1 = +2$$, each with probability $$\tfrac12$$, and the straight path. For this data we can compute the marginal field exactly.

**Which destination is more probable?** A particle on its way to the point $$m$$ has the distribution $$\mathcal{N}(t m, (1-t)^2)$$ at time $$t$$. We compare the densities of the two Gaussians, for $$m = 2$$ and $$m = -2$$, at the position $$x$$. Both have the same factor in front, so only the exponents matter. The log of the density for $$+2$$ divided by the density for $$-2$$ is

$$
\frac{(x + 2t)^2 - (x - 2t)^2}{2 (1 - t)^2} = \frac{8 x t}{2 (1 - t)^2} = \frac{4 x t}{(1 - t)^2},
$$

because $$(x + 2t)^2 - (x - 2t)^2 = 8xt$$. Both destinations were equally probable at the start, so by [[Bayes' Theorem]] the probability of $$+2$$ is the sigmoid $$\sigma$$ of this number, as in [[Logistic Regression]]. At $$x = 0.25$$ and $$t = 0.5$$, the number is $$4 \cdot 0.25 \cdot 0.5 / 0.25 = 2$$, and $$\sigma(2) \approx 0.88$$, the probability used above.

The average destination, which we call $$\hat{x}_1$$, is 2 times the probability of $$+2$$ minus 2 times the probability of $$-2$$, which is $$2 \, (2\sigma - 1)$$. With $$2 \sigma(z) - 1 = \tanh(z/2)$$ this is

$$
\hat{x}_1(x, t) = \mathbb{E}[x_1 \mid x_t = x] = 2 \tanh\!\Big( \frac{2 x t}{(1 - t)^2} \Big)
$$

**The field.** The velocity towards one destination is $$(x_1 - x)/(1 - t)$$. In the average over both destinations, only $$x_1$$ changes, so we replace it by its average $$\hat{x}_1$$:

$$
u_t(x) = \frac{\hat{x}_1(x, t) - x}{1 - t} .
$$

So at every position, the field points to the average destination. When $$t$$ is small, both destinations are almost equally probable and $$\hat{x}_1 \approx 0$$. Later, the number inside the tanh becomes large, $$\hat{x}_1$$ is close to $$+2$$ or $$-2$$, and each particle moves to the point on its own side of 0.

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
<figcaption>Figure 1. Noise x₀ ~ N(0, 1) (left) moves to the two data points ±2 (right). Dashed: conditional paths, straight lines that cross each other. Blue: paths of particles that follow the marginal field, which is computed exactly for this example. They bend and never cross, so each noise value has one destination. Orange: two large steps from x₀ = 0.5, explained below, end at 1.52 and not at 2.</figcaption>
</figure>

Figure 1 shows the difference between the two kinds of paths. The **conditional** paths are straight, but they cross each other: noise at $$x_0 = 0.6$$ may be paired with $$-2$$, and noise at $$-0.6$$ with $$+2$$. The paths of particles that follow the **marginal** field cannot cross. If two particles were at the same place at the same time, they would have the same velocity and stay together from then on. Where the straight lines cross, the field gives their average, and so the paths bend. Noise above 0 ends at $$+2$$, and noise below 0 ends at $$-2$$.

**Sampling with few steps.** The simplest ODE solver is Euler's method. It asks for the velocity, keeps it for a time $$h$$, and moves by $$h \, u_t(x)$$. Then it asks again. We start from $$x_0 = 0.5$$.

- One step ($$h = 1$$): at $$t = 0$$, $$\hat{x}_1 = 0$$, so the velocity is $$u_0(0.5) = (0 - 0.5)/1 = -0.5$$, and the particle ends at $$0.5 - 0.5 = 0$$. Every starting point ends at $$0$$. This is the *mean* of the data, and no data point lies there. The same happens with images: the first velocity points to the average of all training images, and this average is blurry.
- Two steps ($$h = 0.5$$): first $$x = 0.5 + 0.5 \cdot (-0.5) = 0.25$$ at $$t = 0.5$$. There $$\hat{x}_1 = 2 \tanh(2 \cdot 0.25 \cdot 0.5 / 0.25) = 2 \tanh(1) = 1.523$$, so $$u = (1.523 - 0.25)/0.5 = 2.546$$ and $$x = 0.25 + 0.5 \cdot 2.546 = 1.523$$.
- Four steps ($$h = 0.25$$): the positions are 0.5, 0.375, 0.464, 1.185 and finally 2.000, which is also where the exact path ends (to three decimals).

The last step always ends at the predicted destination $$\hat{x}_1$$, because moving for the remaining time $$1 - t$$ with the velocity $$(\hat{x}_1 - x)/(1 - t)$$ covers exactly the way from $$x$$ to $$\hat{x}_1$$. So sampling means: predict the destination, move a part of the way, and predict again from the new place.

## Straight paths and fewer steps

An Euler step is wrong only if the velocity changes during the step. If every particle moved on a straight line with constant speed, one step would be exact, and the network would have to run only once to make an image. The *conditional* paths are like this. But, as the example shows, the paths of the marginal field bend where conditional paths cross. Two ideas reduce the crossing.

**Reflow** (from the rectified flow paper of Liu et al.). First train a flow. Then draw many noise vectors $$x_0$$, and for each of them compute where the trained flow takes it. Call this place $$\Phi(x_0)$$. In the example, $$x_0 = 0.6$$ now always belongs to $$+2$$ and never to $$-2$$. Since the paths of a flow do not cross, the straight lines between these new pairs cross much less than the lines between random pairs. Now train a second flow on these pairs with the same loss. Its paths are straighter, and repeating the procedure makes them straighter still. Liu et al. also show that the average cost of moving noise to data never rises, if the cost of one move is a convex function of the vector from start to end, such as the squared distance. Afterwards, a network can be trained to make the whole way of such a flow in one step ([[Knowledge Distillation]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/flow-matching-rectified-flow.png" alt="Four panels of trajectories between two purple noise clusters on the left and two red data clusters on the right, plus a small sketch and a legend. (a) Dashed straight lines between random pairs cross in an X. (b) Solid rectified-flow trajectories bend away from the crossing, top to top and bottom to bottom. A sketch shows two crossing arrows rewired at the intersection. (c) Dashed straight lines between the new pairs run horizontally without crossing. (d) Solid trajectories of the retrained flow are straight and horizontal." width="680" loading="lazy">
<figcaption>Figure 2. Making the paths straight ("reflow"), from noise (purple) to data (red). (a) Lines between random pairs cross. (b) A flow cannot cross, so its paths bend. (c) Pair each noise point with the place the flow took it to, and the lines no longer cross. (d) A flow retrained on these pairs is straight, so one step is enough. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Source: Liu, Gong and Liu (2022), <a href="https://arxiv.org/abs/2209.03003">Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow</a>, Fig. 2.</span></figcaption>
</figure>

**Better pairs.** Normally, each data point gets a random noise vector as its partner. Instead, we can take a mini-batch of data points and noise vectors and choose the partners so that the total distance between them is as small as possible. This is a small problem of optimal transport, the study of the cheapest way to move one distribution to another. The lines between such pairs are shorter and cross less, so the paths of the flow are straighter from the start.

**Learning long steps.** A third idea accepts that the paths bend and changes what the network predicts. The *average velocity* between two times $$t$$ and $$s$$ is the distance moved divided by the time it took, $$(x_s - x_t)/(s - t)$$. One step with this velocity ends exactly on the path, however much the path bends in between. In the example above, the exact path from $$x_0 = 0.5$$ ends at 2. So its average velocity between $$t = 0$$ and $$t = 1$$ is $$(2 - 0.5)/1 = 1.5$$, although the velocity at $$t = 0$$ is −0.5. Three methods use this idea:

- MeanFlow (Geng et al., 2025) trains a network to predict the average velocity for any two times. It does not need another trained model to learn from.
- Consistency models (Song et al., 2023) predict the end of the path from any point on it.
- Shortcut models (Frans et al., 2024) get the length of the step as an extra input.

All of them can generate an image with one or a few runs of the network.

Without these methods, image models trained with straight paths need about 20 to 50 steps for good images, compared with the 1,000 steps of the original DDPM. Better solvers can lower the number of steps further. Heun's method, for example, computes the velocity at the start and at the end of each step and uses the average of the two. Each step then needs two runs of the network, but the steps can be longer.

## Relation to diffusion

Flow matching also works with conditional paths that are not straight lines. Any path that mixes data and noise with two weights that change over time is called a **Gaussian path**:

$$
x_t = \alpha_t \, x_1 + \sigma_t \, x_0, \qquad x_0 \sim \mathcal{N}(0, I),
$$

with $$\alpha_0 = 0, \sigma_0 = 1$$ (noise) and $$\alpha_1 = 1, \sigma_1 \approx 0$$ (data). Here $$\alpha_t$$ is the weight of the data and $$\sigma_t$$ the weight of the noise. (So $$\alpha_t$$ corresponds to $$\sqrt{\bar{\alpha}_t}$$ in the notation of [[Diffusion Models]], not to $$1 - \beta_t$$.) The target for the network is again the velocity, the derivative of $$x_t$$ with respect to time, $$\dot{\alpha}_t x_1 + \dot{\sigma}_t x_0$$. The dot stands for the derivative with respect to $$t$$. For the straight path, $$\dot{\alpha}_t = 1$$ and $$\dot{\sigma}_t = -1$$, which gives $$x_1 - x_0$$ as before.

Two choices of the weights are common:

- **Linear path:** $$\alpha_t = t$$ and $$\sigma_t = 1 - t$$. The weights add up to 1.
- **Path of a DDPM:** $$\alpha_t^2 + \sigma_t^2 = 1$$, with time running from noise to data. The *squares* of the weights add up to 1. If data and noise both have variance 1, then $$x_t$$ has variance 1 at every time, so this path is called variance-preserving. Flow matching on this path gives the probability-flow ODE of the diffusion model, the equation without noise from the previous note.

So a diffusion model and a flow-matching model can both be seen as an ODE that moves noise to data, built from Gaussian conditional paths. They differ in two ways: the conditional paths are curved or straight, and the errors at different times count differently in the loss.

<figure class="nb-fig">
<img src="/assets/img/notebook/flow-matching-diffusion-vs-ot-paths.png" alt="Two square panels with a shaded blob for the noise distribution, a black square at its centre and a black dot for one data point. Left, 'Diffusion': seven coloured paths from different noise samples curve towards the dot, some looping past it and turning back. Right, 'OT': seven straight coloured lines run from the same starting points to the dot." width="480" loading="lazy">
<figcaption>Figure 3. Conditional paths from several noise samples to one data point (black dot). The shading is the noise distribution. Left: with the weights of a diffusion model (variance-preserving), the paths are curved, and some go past the data point before they turn back. Right: with the straight path, which the paper calls OT for optimal transport, each sample moves in a straight line with constant speed.
<span class="nb-credit">Source: Lipman et al. (2022), <a href="https://arxiv.org/abs/2210.02747">Flow Matching for Generative Modeling</a>, Fig. 3.</span></figcaption>
</figure>

### Converting between predictions

On the straight path, if we know $$x_t$$ and $$t$$, then the velocity, the noise and the clean data can be computed from each other. To reach the data from $$x_t$$, move with the velocity $$v$$ for the remaining time $$1 - t$$. To get back to the noise, move backwards for the time $$t$$. The hats mark values that come from a predicted $$v$$:

$$
\hat{x}_1 = x_t + (1 - t) \, v, \qquad \hat{x}_0 = x_t - t \, v .
$$

(Check with the true velocity $$v = x_1 - x_0$$: $$x_t + (1 - t)(x_1 - x_0) = t x_1 + (1 - t) x_0 + (1 - t) x_1 - (1 - t) x_0 = x_1$$.) In the first example, $$x_t = 0$$ at $$t = 0.25$$ and $$v = 4$$. This gives $$\hat{x}_1 = 0 + 0.75 \cdot 4 = 3$$ and $$\hat{x}_0 = 0 - 0.25 \cdot 4 = -1$$, the data point and the noise we started with.

So a network that predicts the velocity also predicts the clean data ($$\hat{x}_1$$) and the noise ($$\hat{x}_0$$, called $$\epsilon$$ in the note on diffusion). If the predicted velocity $$v_\theta$$ has an error $$v_\theta - v$$, the predicted noise has the error $$\hat{x}_0 - x_0 = -t \, (v_\theta - v)$$, and the predicted data the error $$(1 - t)(v_\theta - v)$$. So the three squared errors differ only by a factor that depends on $$t$$:

$$
\lVert v_\theta - v \rVert^2 = \frac{1}{t^2} \lVert \hat{x}_0 - x_0 \rVert^2 = \frac{1}{(1 - t)^2} \lVert \hat{x}_1 - x_1 \rVert^2 .
$$

### Euler on the linear path is DDIM

Take one Euler step from $$t$$ to a later time $$s$$, with the velocity $$v$$ that the network predicts. From the two formulas above, $$v = \hat{x}_1 - \hat{x}_0$$ and $$x_t = t \hat{x}_1 + (1 - t) \hat{x}_0$$. So

$$
x_s = x_t + (s - t) \, v
$$

$$
= t \hat{x}_1 + (1 - t) \hat{x}_0 + (s - t)(\hat{x}_1 - \hat{x}_0)
$$

$$
= s \, \hat{x}_1 + (1 - s) \, \hat{x}_0 .
$$

So an Euler step predicts the clean sample and the noise, and then mixes them again with the weights of the new time $$s$$, using the *same* noise. This is exactly the DDIM step without randomness from [[Diffusion Models]], written for the straight path. So DDIM is Euler's method for a flow, which explains why it can use far fewer steps than DDPM. The straighter the paths are, the smaller is the error of each step.

## Likelihoods and other uses

**The probability of a data point.** A flow-matching model can also say how probable a given data point is. Follow the point backwards to the noise, where the density is known, and add up the changes of $$\log p_t$$ along the way with the formula from the first section. A GAN cannot do this, and a diffusion model can do it only with its probability-flow ODE.

**Other starting points.** The distribution at $$t = 0$$ does not have to be Gaussian noise. It can be another set of data, and the pairs $$(x_0, x_1)$$ can be chosen in any way. So the same training can learn to turn one kind of data into another, for example sketches into photos, or blurred photos into sharp ones. There are also versions for points on curved surfaces, such as places on the globe, and for discrete data such as the tokens of a text.

**Learning from rewards.** As with diffusion models, each sampling step can be seen as an action, and a trained model can be trained further to get a higher reward ([[Policy Gradients]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">One training step on the linear path draws noise $$x_0 = (-1, 0.5)$$, data $$x_1 = (3, 1)$$ and $$t = 0.25$$. What input $$x_t$$ does the network see, and what is its regression target?</summary>

$$x_t = 0.75 \cdot (-1, 0.5) + 0.25 \cdot (3, 1) = (0, 0.625)$$. The target is the velocity of the straight path, $$x_1 - x_0 = (3 - (-1), \, 1 - 0.5) = (4, 0.5)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The regression target $$x_1 - x_0$$ depends on a random pairing of noise and data, and different pairs can pass through the same $$x_t$$ with different targets. Why does the network still learn the right field?</summary>

For each position and time, the network can give only one answer, and the answer with the smallest squared error is the average of the targets. The average velocity of all pairs that pass through $$x$$ at time $$t$$ is exactly the field $$u_t(x)$$ that moves the noise to the data. In terms of losses, the one we use differs from the one we cannot compute only by a constant, so both have the same gradient (see [Why the conditional loss has the same gradient](#why-the-conditional-loss-has-the-same-gradient)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Every conditional path is a straight line. Does that mean a trained flow-matching model can generate with a single Euler step?</summary>

No. The conditional paths cross, but the trained field gives only one velocity at each position and time. So the paths that particles really follow bend where the straight lines cross. A single step from $$t = 0$$ uses only the first velocity. It points to the average of the data, so the step ends at a blurry average and not at a data point.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On the linear path at $$t = 0.5$$, the network sees $$x_t = 1$$ and predicts velocity $$v = 2$$. What clean sample and what noise does this imply?</summary>

The clean sample is $$\hat x_1 = x_t + (1 - t)\, v = 1 + 0.5 \cdot 2 = 2$$, and the noise is $$\hat x_0 = x_t - t\, v = 1 - 0.5 \cdot 2 = 0$$. Check: the mix at $$t = 0.5$$ is $$0.5 \cdot 2 + 0.5 \cdot 0 = 1 = x_t$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">How does reflow make a trained flow need fewer sampling steps?</summary>

It pairs each noise vector $$x_0$$ with the place $$\Phi(x_0)$$ where the trained flow takes it. The paths of this flow do not cross, so the straight lines between these pairs cross much less than the lines between random pairs. A flow trained on the new pairs therefore has straighter paths. On a straight path with constant speed, one Euler step is exact, so the straighter the paths are, the fewer steps are needed.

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

**Figure 2: all the numbers.** Reflow on an example with points in the plane, from noise π₀ (purple) to data π₁ (red). (a) Straight lines between random pairs (X₀, X₁) cross.

(b) The trained flow cannot cross, so its trajectories bend where the lines met (the sketch in the middle).

(c) Straight lines between the pairs (Z₀, Z₁) that this flow produces no longer cross, and

(d) the flow retrained on them is straight, so a single Euler step lands on the data.

</div>
