---
title: Policy Gradients
status: seed
updated: 2026-12-05
order: 3
tags: [reinforcement-learning, optimization]
---
> **Why it matters.** Instead of learning values and acting greedily, policy-gradient methods directly adjust a parameterized policy by [[Gradient Descent|gradient ascent]] on expected return. They handle continuous and huge action spaces, and PPO-style policy gradients are how language models are fine-tuned with human feedback (RLHF).

**Builds on:** [[Markov Decision Processes]] · [[Q-Learning]] · [[Partial Derivatives and Gradients]] · [[Expectation and Variance]] · [[Language Models]]<br>**Leads to:** [[AI Systems]] · [[Floating-Point Numbers]] · [[KV Cache]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Objective $$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$$ and the log-derivative trick $$\nabla_\theta p_\theta = p_\theta \nabla_\theta \log p_\theta$$.
- The policy gradient theorem / REINFORCE: $$\nabla_\theta J = \mathbb{E}\big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t\big]$$ — "make good actions more likely"; it is a reward-weighted [[Maximum Likelihood Estimation|maximum likelihood]] gradient.
- High [[Variance]] and the fix: subtract a baseline; advantage $$A(s,a) = Q(s,a) - V(s)$$; actor–critic methods.
- Trust regions: why big steps break the policy; PPO's clipped objective and a [[KL Divergence|KL]] penalty to a reference policy.
- RLHF for [[Language Models]]: tokens are actions, the reward model scores full responses, PPO (or GRPO) updates the LM.
- Figure idea: a 3-action softmax policy whose probabilities shift toward the high-reward action over a few REINFORCE updates.

## Learn more
- [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html): ch. 13 (Policy Gradient Methods): REINFORCE, baselines, actor–critic.
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): the policy gradient lectures (REINFORCE, baselines, PPO).
- [Lilian Weng, "Policy Gradient Algorithms"](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/): derivation of the theorem and a survey from REINFORCE to PPO and SAC.
