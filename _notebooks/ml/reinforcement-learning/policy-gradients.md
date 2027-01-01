---
title: Policy Gradients
updated: 2027-01-01
order: 3
tags: [reinforcement-learning, optimization]
---

> **Why it matters.** Instead of learning values and acting greedily, policy-gradient methods directly adjust a parameterized policy by [[Gradient Descent|gradient ascent]] on expected return. They handle continuous and huge action spaces, and PPO-style policy gradients are how language models are fine-tuned with human feedback (RLHF).

**Builds on:** [[Markov Decision Processes]] · [[Q-Learning]] · [[Partial Derivatives and Gradients]] · [[Expectation and Variance]]<br>**Leads to:** [[RLHF and DPO]] · [[Reasoning and Chain-of-Thought]]
{: .nb-path}

## Why optimize the policy directly

[[Q-Learning]] learns how good each action is and then acts greedily. That works when actions are a short list, but it struggles in three common situations. If the action is continuous (the torque on each joint of a robot arm), "take the max over actions" is itself an optimization problem at every step. If we want a *stochastic* policy (to keep a game opponent guessing, or to sample diverse replies from a language model), a greedy policy is the wrong object. And with function approximation, a tiny change in estimated values can flip the argmax, so the behaviour jumps around even when the values barely move.

Policy-gradient methods skip the detour. Write the policy as a differentiable function $$\pi_\theta(a \mid s)$$, for instance a network whose [[Softmax]] output is a distribution over actions, or one that outputs the mean and variance of a [[Gaussian]] over torques. Then do [[Gradient Descent|gradient ascent]] on the expected return. Small steps in $$\theta$$ give small changes in behaviour.

Take the smallest possible case: three actions that pay 1, 2 and 4. The policy does not know these numbers. It tries one action at a time and makes that action more likely, in proportion to the reward. Will it always end up at the action that pays 4?

<figure class="nb-fig">
<div class="nb-widget" data-widget="bandit" data-config='{}'></div>
<figcaption>A policy learning from its own tries. The box marks the action that was just tried. Press ▶, press "new run" for different luck, and try a larger step size η.</figcaption>
</figure>

What to notice:

- Every reward here is positive, so every action that is tried becomes more likely, even the worst one. The best action wins only because its pushes are bigger.
- With a small η this nearly always works. With η = 1, luck can decide: in 82 of 300 simulated runs the average reward was still below 3 after 80 tries, usually because an early favourite had crowded out the others.
- Now switch on the baseline, which compares each reward with the current average. A reward below the average now makes its action less likely. In the same 300 runs, none got stuck.

## The objective

A **trajectory** $$\tau = (s_0, a_0, r_1, s_1, a_1, r_2, \dots, s_T)$$ is one episode. Its total reward is $$R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_{t+1}$$. The objective is the expected total reward when acting with $$\pi_\theta$$:

$$
J(\theta) = \mathbb{E}_{\tau \sim p_\theta} \big[ R(\tau) \big] = \sum_\tau p_\theta(\tau)\, R(\tau) .
$$

In the notation of [[Markov Decision Processes]], $$J(\theta)$$ is the value $$V^{\pi_\theta}(s_0)$$ of the start state, averaged over start states if they vary. The trajectory distribution combines the policy with the environment's dynamics:

$$
p_\theta(\tau) = p(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t) .
$$

The problem: $$\theta$$ sits inside the distribution we are averaging over, and $$P$$ is unknown, so we cannot differentiate the sum directly. We need a gradient we can estimate from sampled episodes alone.

## The log-derivative trick

The idea is the one in the figure above: run the policy, see how much reward an episode got, and push up the probability of the actions taken, in proportion to that reward. The derivation shows that this is exactly the gradient we want, on average:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta} \Big[ \Big( \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \Big)\, R(\tau) \Big] .
$$

Each $$\nabla_\theta \log \pi_\theta(a_t \mid s_t)$$ is the direction that makes action $$a_t$$ more likely, and $$R(\tau)$$ says how hard to push.

**Why the log?** By the chain rule, $$\nabla_\theta \log \pi_\theta = \nabla_\theta \pi_\theta / \pi_\theta$$: the change in the probability, divided by the probability itself. The division makes up for how often each action is tried. An action with probability 0.5 is tried five times as often as one with probability 0.1. Without the division it would be pushed five times as often, only because it is already popular. Dividing by 0.5 and by 0.1 cancels exactly this advantage.

<details class="nb-more" markdown="1">
<summary markdown="span">The derivation, one step at a time</summary>

For any positive function, the chain rule for the logarithm gives $$\nabla_\theta \log p_\theta = \nabla_\theta p_\theta / p_\theta$$, i.e.

$$
\nabla_\theta p_\theta(\tau) = p_\theta(\tau)\, \nabla_\theta \log p_\theta(\tau) .
$$

Use it to move the gradient inside the expectation, one step per line:

$$
\nabla_\theta J(\theta) = \nabla_\theta \sum_\tau p_\theta(\tau)\, R(\tau)
$$

$$
= \sum_\tau \nabla_\theta p_\theta(\tau)\, R(\tau) \qquad (R \text{ does not depend on } \theta)
$$

$$
= \sum_\tau p_\theta(\tau)\, \nabla_\theta \log p_\theta(\tau)\, R(\tau)
$$

$$
= \mathbb{E}_{\tau \sim p_\theta} \big[ \nabla_\theta \log p_\theta(\tau)\, R(\tau) \big] .
$$

An expectation under $$p_\theta$$ can be estimated by sampling episodes with the current policy. What remains is $$\nabla_\theta \log p_\theta(\tau)$$. The log turns the product into a sum, and only the policy terms depend on $$\theta$$:

$$
\nabla_\theta \log p_\theta(\tau) = \nabla_\theta \Big[ \log p(s_0) + \sum_t \log \pi_\theta(a_t \mid s_t) + \sum_t \log P(s_{t+1} \mid s_t, a_t) \Big] = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) .
$$

</details>

The unknown dynamics have dropped out. We never need $$P$$, only the ability to run the policy in the environment and to differentiate its log-probabilities. Note that the reward is never differentiated either: it can be a non-differentiable score such as "the unit tests passed".

## REINFORCE and reward-to-go

The formula above credits every action in an episode with the episode's total reward. That is more than it deserves.

Take an episode of three steps with rewards 5, 0 and 1, without discounting. The total is 6, so all three actions are pushed up with weight 6. But the third action came after the 5 had already been paid, so it cannot have helped to earn it. A fairer weight for each action is the sum of the rewards from its own step on: 6, 1 and 1.

This sum is the **reward-to-go**, $$G_t = \sum_{k \ge t} \gamma^{k-t} r_{k+1}$$. Using it in place of $$R(\tau)$$ gives

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \Big[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t \Big] .
$$

The gradient is still right on average: one can show that the dropped terms, the rewards from before the action, have expectation zero (by the same argument as the baseline result below). They only added noise.

(The careful discounted version carries an extra $$\gamma^t$$ in front of each term, which practical implementations usually drop.) This is the **policy gradient theorem** in its sample form, and the algorithm that follows it is **REINFORCE** (Williams, 1992):

1. Run the current policy for a batch of episodes.
2. For each step, compute the reward-to-go $$G_t$$.
3. Update $$\theta \leftarrow \theta + \eta \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t$$, averaged over episodes.
4. Throw the episodes away (they were sampled from the old policy) and repeat.

Read the update next to [[Maximum Likelihood Estimation|maximum likelihood]]. If we had expert actions, behaviour cloning would ascend $$\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$, the gradient of the log-likelihood of the expert's actions. REINFORCE ascends the same thing for the agent's *own* actions, **weighted by how well things went afterwards**. Actions followed by high return become more likely; with negative weights, actions become less likely. It is supervised learning on self-generated labels with a reward-dependent loss weight.

## A three-armed bandit by hand

The smallest example has one state and three actions with fixed rewards $$r = (1, 2, 4)$$, and episodes of a single step. The policy is a softmax over logits $$\theta \in \mathbb{R}^3$$, $$\pi_\theta(a) = e^{\theta_a} / \sum_b e^{\theta_b}$$, starting at $$\theta = 0$$, i.e. $$\pi = (1/3, 1/3, 1/3)$$.

First the score function. Since $$\log \pi_\theta(a) = \theta_a - \log \sum_b e^{\theta_b}$$, its gradient with respect to $$\theta$$ is

$$
\nabla_\theta \log \pi_\theta(a) = e_a - \pi_\theta ,
$$

where $$e_a$$ is the one-hot vector of the chosen action: raise the chosen logit, lower all logits in proportion to their probabilities (exactly the "predicted minus true" gradient of [[Softmax|softmax regression]], with the sign flipped for ascent).

**Single-sample updates** with step size $$\eta = 0.5$$ and $$\theta = 0$$. If the agent samples $$a_3$$ (reward 4), the step is $$0.5 \cdot 4 \cdot (e_3 - \pi) = (-0.67, -0.67, +1.33)$$. Good. But if it samples $$a_1$$ (reward 1), the step is $$0.5 \cdot 1 \cdot (e_1 - \pi) = (+0.33, -0.17, -0.17)$$: the *worst* action becomes more likely, simply because its reward is positive. Only on average do things work out, because the best action gets the biggest pushes.

**The expected update.** Averaging over the three possible samples,

$$
\nabla_\theta J = \sum_a \pi(a)\, r_a\, (e_a - \pi) = \pi \odot (r - \bar r), \qquad \bar r = \sum_a \pi(a)\, r_a ,
$$

where $$\odot$$ is the elementwise product. At the start $$\bar r = 7/3 = 2.33$$ and the gradient is $$\tfrac13 (1 - 2.33,\ 2 - 2.33,\ 4 - 2.33) = (-0.44, -0.11, +0.56)$$. An action's logit rises exactly when its reward beats the current average. Figure 1 follows this exact gradient for 30 steps.

<figure class="nb-fig">
<svg viewBox="0 0 560 270" width="560" role="img" aria-label="Line chart of three action probabilities over 30 policy-gradient updates; the reward-4 action rises from 0.33 to 0.98">
<line class="grid" x1="60" y1="220" x2="470" y2="220"/>
<text class="ts" text-anchor="end" x="52" y="224">0.00</text>
<line class="grid" x1="60" y1="172.5" x2="470" y2="172.5"/>
<text class="ts" text-anchor="end" x="52" y="176.5">0.25</text>
<line class="grid" x1="60" y1="125" x2="470" y2="125"/>
<text class="ts" text-anchor="end" x="52" y="129">0.50</text>
<line class="grid" x1="60" y1="77.5" x2="470" y2="77.5"/>
<text class="ts" text-anchor="end" x="52" y="81.5">0.75</text>
<line class="grid" x1="60" y1="30" x2="470" y2="30"/>
<text class="ts" text-anchor="end" x="52" y="34">1.00</text>
<line class="ax" x1="60" y1="220" x2="470" y2="220"/>
<line class="ax" x1="60" y1="220" x2="60" y2="30"/>
<text class="ts tc" x="60" y="236">0</text>
<text class="ts tc" x="128.3" y="236">5</text>
<text class="ts tc" x="196.7" y="236">10</text>
<text class="ts tc" x="265" y="236">15</text>
<text class="ts tc" x="333.3" y="236">20</text>
<text class="ts tc" x="401.7" y="236">25</text>
<text class="ts tc" x="470" y="236">30</text>
<text class="ts tc" x="265" y="254">policy-gradient update</text>
<text class="ts" x="2" y="129">π(a)</text>
<path class="c2 thick" d="M60,156.7 L73.7,170.4 L87.3,182.5 L101,192.4 L114.7,199.7 L128.3,204.6 L142,208 L155.7,210.2 L169.3,211.8 L183,213 L196.7,213.9 L210.3,214.6 L224,215.2 L237.7,215.7 L251.3,216 L265,216.4 L278.7,216.6 L292.3,216.9 L306,217.1 L319.7,217.3 L333.3,217.4 L347,217.6 L360.7,217.7 L374.3,217.8 L388,217.9 L401.7,218 L415.3,218.1 L429,218.2 L442.7,218.3 L456.3,218.3 L470,218.4"/>
<circle class="f2" cx="60" cy="156.7" r="3"/>
<circle class="f2" cx="87.3" cy="182.5" r="3"/>
<circle class="f2" cx="128.3" cy="204.6" r="3"/>
<path class="cm thick" d="M60,156.7 L73.7,161.4 L87.3,170.3 L101,180.8 L114.7,190 L128.3,196.9 L142,201.7 L155.7,205.1 L169.3,207.5 L183,209.3 L196.7,210.7 L210.3,211.8 L224,212.6 L237.7,213.3 L251.3,213.9 L265,214.4 L278.7,214.8 L292.3,215.2 L306,215.5 L319.7,215.8 L333.3,216.1 L347,216.3 L360.7,216.5 L374.3,216.7 L388,216.8 L401.7,217 L415.3,217.1 L429,217.2 L442.7,217.3 L456.3,217.4 L470,217.5"/>
<circle class="fm" cx="60" cy="156.7" r="3"/>
<circle class="fm" cx="87.3" cy="170.3" r="3"/>
<circle class="fm" cx="128.3" cy="196.9" r="3"/>
<path class="c1 thick" d="M60,156.7 L73.7,138.2 L87.3,117.2 L101,96.8 L114.7,80.3 L128.3,68.5 L142,60.3 L155.7,54.7 L169.3,50.7 L183,47.7 L196.7,45.4 L210.3,43.6 L224,42.2 L237.7,41 L251.3,40 L265,39.2 L278.7,38.5 L292.3,37.9 L306,37.4 L319.7,36.9 L333.3,36.5 L347,36.1 L360.7,35.8 L374.3,35.5 L388,35.3 L401.7,35 L415.3,34.8 L429,34.6 L442.7,34.4 L456.3,34.2 L470,34.1"/>
<circle class="f1" cx="60" cy="156.7" r="3"/>
<circle class="f1" cx="87.3" cy="117.2" r="3"/>
<circle class="f1" cx="128.3" cy="68.5" r="3"/>
<line class="c1 thick" x1="330" y1="86" x2="352" y2="86"/>
<text class="ts" x="358" y="90">a₃ (r = 4)</text>
<line class="cm thick" x1="330" y1="104" x2="352" y2="104"/>
<text class="ts" x="358" y="108">a₂ (r = 2)</text>
<line class="c2 thick" x1="330" y1="122" x2="352" y2="122"/>
<text class="ts" x="358" y="126">a₁ (r = 1)</text>
<text class="ts" x="142" y="158">expected return 2.33 → 3.51 (k = 5) → 3.95 (k = 30)</text>
</svg>
<figcaption>Figure 1. A softmax policy over three actions with rewards 1, 2 and 4, starting from equal probabilities and following the exact policy gradient with step size 0.5. Probability flows to the best action. The middle action loses probability from the first step even though its reward is positive, because it is below the current average return of 2.33. Each update is a small step in logit space, so the curves are smooth.</figcaption>
</figure>

## Baselines

The bandit shows the core weakness of REINFORCE: single-sample gradients point in noisy directions, and the noise grows with the scale of the rewards. Fix: subtract a **baseline** $$b(s)$$ that may depend on the state but not on the action,

$$
\nabla_\theta J = \mathbb{E}\Big[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \big( G_t - b(s_t) \big) \Big] .
$$

Subtracting $$b$$ does not change the gradient on average. The probabilities of all actions must add up to 1, so pushing every action by the same amount moves nothing.

In symbols, the extra term has mean zero in every state:

$$
\mathbb{E}_{a \sim \pi_\theta}\big[ \nabla_\theta \log \pi_\theta(a \mid s)\, b(s) \big] = b(s) \sum_a \pi_\theta(a \mid s)\, \frac{\nabla_\theta \pi_\theta(a \mid s)}{\pi_\theta(a \mid s)} = b(s)\, \nabla_\theta \sum_a \pi_\theta(a \mid s) = b(s)\, \nabla_\theta 1 = 0 .
$$

But it can change the variance a lot. In the bandit at $$\pi = (1/3, 1/3, 1/3)$$, the single-sample estimate $$(r_a - b)(e_a - \pi)$$ has total variance (summed over the three coordinates) of 4.15 with $$b = 0$$ and 0.52 with $$b = \bar r = 2.33$$: eight times less noise at no extra cost. With a bad baseline such as $$b = 10$$ it rises to 39.7. Now sampling $$a_1$$ gives weight $$1 - 2.33 < 0$$ and correctly pushes $$a_1$$ down.

A good choice is the expected return from the state, $$b(s) \approx V^\pi(s)$$, which gives the weight a clear meaning, as the next section shows. For language models, a common cheap baseline is the average reward of several responses sampled for the same prompt.

Figure 2 replaces the exact gradient of Figure 1 by REINFORCE's one-sample estimate and runs it many times with three baselines.

<figure class="nb-fig">
<img src="/assets/img/notebook/policy-gradients-reinforce-baselines.png" alt="Three panels. a: expected reward over 60 sampled REINFORCE updates on the three-armed bandit; with the value baseline the mean curve follows the exact-gradient curve up to about 3.97, without a baseline the mean reaches only 3.72 and the worst 10 percent of runs stay at 2.0, and with baseline 10 the mean is 2.75 and the worst 10 percent sit at 1.0. b: variance of the one-sample gradient against the baseline on a log scale, a valley with its minimum of 0.52 at the average reward 2.33, 4.15 at baseline 0 and 39.7 at baseline 10. c: percentage of runs stuck below an expected reward of 3 after 100 updates against step size from 0.1 to 4; no baseline rises from under 1 to 63 percent, baseline 10 from 23 to 64 percent, the value baseline stays at 0." loading="lazy">
<figcaption>Figure 2. The same three actions, over hundreds of simulated runs. (a) With the baseline b = r̄ (the average reward) learning is fast and safe; without one, some runs lock onto the wrong action; with a bad baseline, many do. (b) The noise of one sample is smallest near the average reward. (c) The larger the step, the more runs get stuck, except with b = r̄. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Figure drawn for this notebook (simulation).</span></figcaption>
</figure>

## Advantage and actor–critic

With $$b(s) = V^\pi(s)$$, the weight $$G_t - V^\pi(s_t)$$ is an unbiased estimate of the **advantage**

$$
A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s) ,
$$

how much better action $$a$$ is than the policy's average behaviour in $$s$$. Positive advantage: make $$a$$ more likely; negative: less likely. This is the cleanest statement of what a policy gradient does.

We do not know $$V^\pi$$, so we learn it with a second network. There are now two roles:

- the **critic** $$V_\phi(s)$$ estimates how good a state is. It is trained by regression on returns or with [[Q-Learning|TD targets]];
- the **actor** is the policy. It is updated with the critic's advantage estimates.

The simplest advantage estimate is the TD error:

$$
\hat A_t = \delta_t = r_{t+1} + \gamma V_\phi(s_{t+1}) - V_\phi(s_t) ,
$$

For example, if the critic says $$V_\phi(s_t) = 5$$ and $$V_\phi(s_{t+1}) = 6$$, the reward is 1 and $$\gamma = 0.9$$, then $$\delta_t = 1 + 0.9 \cdot 6 - 5 = 1.4$$. The action turned out better than the critic expected, so make it more likely.

This estimate needs one step instead of a whole episode. It has low variance but is biased when the critic is wrong. The full $$G_t - V_\phi(s_t)$$ is unbiased but noisy. This is the same trade-off as TD versus Monte Carlo in [[Q-Learning]].

**Generalized advantage estimation** (GAE) chooses a point between the two. It adds up the TD errors of the following steps too, but counts later ones less and less:

$$
\hat A_t = \sum_{l \ge 0} (\gamma \lambda)^l\, \delta_{t+l} .
$$

With $$\gamma = 0.9$$ and $$\lambda = 0.5$$ each step counts 0.45 times as much as the one before. If the next TD errors are 1.4, −0.5 and 0.2 and the episode then ends, the estimate is $$1.4 - 0.45 \cdot 0.5 + 0.45^2 \cdot 0.2 \approx 1.22$$. The parameter $$\lambda \in [0, 1]$$ sets the balance: $$\lambda = 0$$ gives $$\delta_t$$, and $$\lambda = 1$$ gives $$G_t - V_\phi(s_t)$$.

## Why big steps break the policy

Supervised learning tolerates an occasional bad step: the data stay the same, and the next gradient repairs it. In RL the policy *generates* its own data. Take the bandit, a single sample of $$a_1$$ (reward 1, no baseline) and a large step size $$\eta = 10$$. The logits become $$(6.67, -3.33, -3.33)$$ and $$\pi(a_1) = 0.9999$$. From now on the agent almost never tries $$a_3$$, so it almost never gets the evidence that would undo the step. One unlucky step has collapsed the policy.

The underlying problem is that distance in parameter space is a poor measure of how much the behaviour changed. **Trust-region** methods limit the change in the *distribution* instead, measured by the [[KL Divergence]] between the old and new policy. TRPO does this with a hard KL constraint and second-order machinery; PPO gets most of the benefit with a first-order trick.

### PPO's clipped objective

Collecting episodes is expensive, so we would like to take several gradient steps on the same batch. But after the first step the policy has changed, and the batch still comes from the old policy $$\pi_{\text{old}}$$. The actions that the new policy prefers appear too rarely in it.

The remedy is to weight each action by how much more likely it has become, the probability ratio

$$
\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)} .
$$

If the old policy chose an action with probability 0.2 and the new one would choose it with probability 0.26, the action counts 1.3 times. This is importance sampling ([[Monte Carlo]]). With the advantages $$\hat A_t$$ estimated from the batch, the objective becomes the surrogate $$L(\theta) = \mathbb{E}_t[\rho_t(\theta)\, \hat A_t]$$: an estimate of how the new policy would do, from actions the old policy chose.

At the start, where $$\theta = \theta_{\text{old}}$$ and $$\rho_t = 1$$, its gradient is exactly the policy gradient, since $$\nabla_\theta \rho_t = \rho_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$.

The problem comes further away. For an action with a positive advantage, the surrogate keeps rewarding a larger and larger ratio, and nothing stops the policy from making the kind of big step we wanted to avoid. **PPO** (Schulman et al., 2017) therefore clips the ratio, so that going beyond a small range earns nothing:

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}_t \Big[ \min\big( \rho_t(\theta)\, \hat A_t,\ \operatorname{clip}(\rho_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon)\, \hat A_t \big) \Big] ,
$$

with $$\epsilon$$ typically 0.2. Read it case by case, with $$\epsilon = 0.2$$:

- $$\hat A = +2$$, ratio $$\rho = 1.3$$: $$\min(2.6,\ 1.2 \cdot 2) = 2.4$$. The clipped branch wins and does not depend on $$\theta$$, so the gradient is zero: the action is already 30% more likely than before, enough for this batch.
- $$\hat A = -1$$, ratio $$\rho = 0.7$$: $$\min(-0.7,\ 0.8 \cdot (-1)) = -0.8$$, again clipped: the bad action has already been pushed down enough.
- $$\hat A = -1$$, ratio $$\rho = 1.3$$: $$\min(-1.3,\ -1.2) = -1.3$$, *not* clipped: the update made a bad action more likely, and the full gradient pulls it back.

The min makes the objective a pessimistic bound: improvements are capped, regressions are not. An alternative (or addition) is to subtract a KL penalty $$\beta\, \mathrm{KL}(\pi_{\text{old}} \,\Vert\, \pi_\theta)$$ from the surrogate. PPO-style methods also add the critic's regression loss and often an entropy bonus that discourages premature collapse.

## Policy gradients for language models

A language model is already a policy: the state is the prompt plus the tokens written so far, the action is the next token, and $$\pi_\theta(a \mid s)$$ is the model's next-token [[Softmax|softmax]]. The probability of a whole response $$y$$ to prompt $$x$$ is a product over tokens, so

$$
\nabla_\theta \log \pi_\theta(y \mid x) = \sum_t \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}) .
$$

REINFORCE on a full response is therefore the ordinary [[Language Models|next-token]] gradient on the model's own sample, scaled by the response's (baselined) reward.

In [[RLHF and DPO|RLHF]], a method explained in a later chapter, the reward comes from a reward model: a second network trained on human preferences to score whole responses. So the reward arrives only at the end of the response.

PPO is the classic optimizer here. A value head (an extra output of the network) serves as the critic. There is also a penalty for every token,

$$
-\beta \log \big( \pi_\theta(y_t \mid \cdot) / \pi_{\text{ref}}(y_t \mid \cdot) \big) ,
$$

which grows when the policy gives a token a much higher probability than the supervised starting point $$\pi_{\text{ref}}$$ does. It is needed because the reward model is imperfect. A policy that moves far away can find responses that score high without being good, which is called reward hacking. The penalty is the KL limit from the trust-region section, but now measured from a fixed reference rather than from the previous iterate.

**GRPO** (group relative policy optimization, introduced with DeepSeekMath) removes the critic. For each prompt it samples a group of $$G$$ responses, scores them, and uses the standardized reward within the group as every token's advantage,

$$
\hat A_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G)} ,
$$

which is the group-average baseline from above, plus a rescaling. With a PPO-style clipped ratio and a KL term on top, this is a common method for training [[Reasoning and Chain-of-Thought|reasoning models]] on verifiable rewards: the reward is 1 if the final answer is correct or the tests pass, and 0 otherwise.

<figure class="nb-fig">
<img src="/assets/img/notebook/policy-gradients-grpo.png" alt="Two pipeline diagrams separated by a dashed line. Top, PPO: a question q goes to the Policy Model, giving an output o, which goes to a Reference Model, a Reward Model and a Value Model; the KL to the reference and the reward combine into r, the value model gives v, and GAE turns r and v into an advantage A that returns to the policy. Bottom, GRPO: the Policy Model produces a group of outputs o1 to oG, which go to the Reference Model and Reward Model, giving rewards r1 to rG; a Group Computation turns them into advantages A1 to AG that return to the policy, with a KL arrow from the reference model. Legend: yellow boxes are trained models, blue boxes are frozen models." loading="lazy">
<figcaption>Figure 3. PPO (top) trains a second model, the value model, to judge each token. GRPO (bottom) has no such model: it samples several answers to the same question and compares their rewards with each other. Yellow: trained; blue: frozen. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Source: Shao et al. (2024), <a href="https://arxiv.org/abs/2402.03300">DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models</a>, Fig. 4.</span></figcaption>
</figure>

### The full GRPO objective

GRPO keeps the clipped objective of PPO, uses the advantages standardized within the group, and subtracts a penalty $$\beta\,\mathrm{KL}$$ that keeps the policy close to the reference model.

<details class="nb-more" markdown="1">
<summary markdown="span">The formula, term by term</summary>

Written out for one prompt, GRPO maximizes

$$
L^{\text{GRPO}}(\theta) = \frac{1}{G} \sum_{i=1}^{G} \frac{1}{\lvert y_i \rvert} \sum_{t=1}^{\lvert y_i \rvert} \Big[ \min\big( \rho_{i,t}\, \hat A_i,\ \operatorname{clip}(\rho_{i,t},\, 1 - \epsilon,\, 1 + \epsilon)\, \hat A_i \big) - \beta\, \mathrm{KL}(\pi_\theta \,\Vert\, \pi_{\text{ref}}) \Big] ,
$$

where $$\rho_{i,t}$$ is PPO's ratio $$\pi_\theta / \pi_{\text{old}}$$ at token $$t$$ of response $$y_i$$, which has $$\lvert y_i \rvert$$ tokens. The KL is estimated at each sampled token by $$u - \log u - 1$$ with $$u = \pi_{\text{ref}} / \pi_\theta$$. This is never negative, and for tokens drawn from $$\pi_\theta$$ it averages to the KL.

Subtracting the mean and dividing by the standard deviation do different jobs. The mean is the baseline, with one subtlety: it contains $$r_i$$ itself, so it depends on the action, which the proof for baselines above does not allow. This costs only a constant factor. The share $$r_i / G$$ scales the expected gradient by $$1 - 1/G$$, and the other $$G - 1$$ rewards are independent of response $$i$$, so they drop out as before. (RLOO averages only the other $$G - 1$$ rewards and avoids the factor; [Ahmadian et al., 2024](https://arxiv.org/abs/2402.14740), use it for language models.) The division is not a baseline: it changes how much each prompt counts. With the population standard deviation, if 4 of 8 responses are correct, each correct one gets $$+1$$; if only one is correct, it gets $$+2.65$$. So prompts that the model almost always fails, or almost always solves, weigh more than their rewards alone would give them. PPO code also standardizes advantages, but usually over a batch of many prompts, which scales them all alike.

</details>

**What has changed since.** Later papers found weak spots in this objective, and the common training libraries no longer use it unchanged (their defaults below are those of December 2026):

- **Length.** Dividing by $$\lvert y_i \rvert$$ makes a token of a 1000-token wrong answer count only a fifth as much as a token of a 200-token one, which favours long wrong answers. DAPO ([Yu et al., 2025](https://arxiv.org/abs/2503.14476)) averages over all tokens at once, and Dr. GRPO ([Liu et al., 2025](https://arxiv.org/abs/2503.20783)) divides by a constant. Averaging over tokens is now the default in the TRL and verl libraries.
- **KL.** The leash keeps the policy where a *learned* reward model can be trusted. When a checker gives the reward, the term is often dropped (in DAPO, in Dr. GRPO, and by default in TRL) or kept tiny ($$\beta = 0.001$$ in DeepSeek-R1).
- **Standard deviation.** Dr. GRPO also drops the division, because of the reweighting above. TRL and verl keep it by default.
- **Ratio.** GSPO ([Zheng et al., 2025](https://arxiv.org/abs/2507.18071)), used to train Qwen3 models, clips one ratio per response (the geometric mean of its token ratios) instead of one per token.

**Agents.** When the model calls tools, a "response" is a whole trajectory in which the model's own tokens alternate with tool output. Tool output is part of the state, not an action, so its tokens are masked out of the loss and the KL (Search-R1, [Jin et al., 2025](https://arxiv.org/abs/2503.09516), does this for retrieved text; more in [[LLM Agents and Tool Use]]). The advantage is still one number per trajectory, shared by every token the model wrote: a good tool call in a failed trajectory is pushed down with the rest. Some methods therefore give credit per step. GiGPO ([Feng et al., 2025](https://arxiv.org/abs/2505.10978)), for example, compares actions taken from the same state in different trajectories.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A softmax policy has two actions with logits $$(0, 0)$$. You sample $$a_1$$, which earns reward 3, and use baseline $$b = 1$$ and step size $$\eta = 0.5$$. What are the new logits and the new $$\pi(a_1)$$?</summary>

The score is $$e_1 - \pi = (0.5, -0.5)$$, so the step is $$0.5 \cdot (3 - 1) \cdot (0.5, -0.5) = (0.5, -0.5)$$. The new logits are $$(0.5, -0.5)$$, and $$\pi(a_1) = 1/(1 + e^{-1}) \approx 0.731$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The environment's transition probabilities $$P(s' \mid s, a)$$ are unknown. Why can REINFORCE still compute an unbiased gradient?</summary>

The log-derivative trick turns $$\nabla_\theta J$$ into an expectation of $$\nabla_\theta \log p_\theta(\tau)\, R(\tau)$$, and the log of the trajectory probability splits into a sum in which the $$\log P$$ terms do not depend on $$\theta$$. Their gradient is zero, so only $$\nabla_\theta \log \pi_\theta(a_t \mid s_t)$$ is left, which you can compute from sampled episodes (see [The log-derivative trick](#the-log-derivative-trick)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">To cut variance further, someone uses a baseline $$b(s, a)$$ that depends on the action as well as the state. What goes wrong?</summary>

The gradient becomes biased. The proof that a baseline costs nothing pulls $$b(s)$$ out of the sum over actions and uses $$\sum_a \nabla_\theta \pi_\theta(a \mid s) = 0$$; with $$b(s, a)$$ inside the sum the extra term $$\sum_a \nabla_\theta \pi_\theta(a \mid s)\, b(s, a)$$ is in general not zero (see [Baselines](#baselines)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In PPO with $$\epsilon = 0.2$$, a token has advantage $$\hat A = +2$$ and ratio $$\rho = 0.7$$. What is its term in $$L^{\text{CLIP}}$$, and does it give a gradient?</summary>

The term is $$\min(0.7 \cdot 2,\ 0.8 \cdot 2) = \min(1.4,\ 1.6) = 1.4$$, the unclipped branch, so the gradient flows. A good action has become less likely, and the objective pulls it back up: the clip only caps improvements, never regressions (see [PPO's clipped objective](#ppos-clipped-objective)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In GRPO, four responses to one prompt get verifiable rewards $$(1, 0, 0, 0)$$. Using the population standard deviation, what are their advantages, and what happens for a prompt where all four responses fail?</summary>

The mean is 0.25 and the standard deviation is $$\sqrt{0.25 \cdot 0.75} \approx 0.433$$, so the correct response gets $$0.75 / 0.433 \approx 1.73$$ and each wrong one gets $$-0.25 / 0.433 \approx -0.58$$. If all four fail, every reward equals the mean, all advantages are zero (implementations add a small constant to the standard deviation to avoid dividing by zero), and that prompt contributes no learning signal.

</details>

## Learn more

- [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html): ch. 13 (Policy Gradient Methods): REINFORCE, baselines, actor–critic.
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): the policy gradient lectures (REINFORCE, baselines, PPO).
- [Lilian Weng, "Policy Gradient Algorithms"](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/): derivation of the theorem and a survey from REINFORCE to PPO and SAC.
- [Nathan Lambert, RLHF Book, "Reinforcement Learning"](https://rlhfbook.com/c/06-policy-gradients): the same algorithms for language models, from REINFORCE and RLOO to PPO, GRPO and GSPO, with code for the losses.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Sampled REINFORCE on the three-armed bandit above (rewards 1, 2, 4; softmax policy from θ = 0; one sampled action per update; simulated). (a) Expected reward J(θ) over 60 updates with step size 0.5, averaged over 500 runs; dotted lines show the worst 10% of runs. With the baseline b = r̄ the noisy updates track the exact gradient of Figure 1 (mean 3.97 after 60 updates). Without a baseline the mean reaches only 3.72, because some runs lock onto the middle action (J = 2); with b = 10 the mean is 2.75 and many runs lock onto the worst action.

(b) The variance of the single-sample gradient at the uniform policy, computed exactly for every baseline: 4.15 at b = 0, 0.52 at b = r̄ = 2.33 (the minimum here) and 39.7 at b = 10, the values quoted in the text.

(c) The share of runs still stuck below J = 3 after 100 updates, out of 300 per point. Without a baseline it grows from 0.7% at η = 0.1 to 63% at η = 4; with b = 10 it is 23% even at η = 0.1. With b = r̄ no run got stuck: an action is pushed up only when it beats the average, so one unlucky sample cannot promote the worst action. The collapse in the other two is the failure taken up in "Why big steps break the policy" above.

</div>

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Figure 3: all the numbers.** PPO versus GRPO for language models. PPO (top) trains a value model next to the policy and computes each token's advantage A with GAE from the value v and the reward r (the reward model's score minus a KL penalty to the frozen reference model). GRPO (bottom) has no value model: it samples a group of G outputs o₁ … o\_G for the same question q, scores them, and turns the rewards into advantages A₁ … A\_G by standardizing within the group, the formula above; the KL to the reference model is added to the loss directly. Yellow: trained; blue: frozen.

</div>
