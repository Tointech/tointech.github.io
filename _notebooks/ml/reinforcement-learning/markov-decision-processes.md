---
title: Markov Decision Processes
status: seed
updated: 2026-12-05
order: 1
tags: [reinforcement-learning]
aliases: [MDP]
---
> **Why it matters.** The MDP is the standard language of reinforcement learning: an agent sees a state, takes an action, gets a reward and lands in a new state. Every RL algorithm, from game-playing agents to RLHF for language models, is a way to find a good policy in some MDP.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[What Is Machine Learning]]<br>**Leads to:** [[Q-Learning]] · [[Policy Gradients]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The tuple $$(\mathcal{S}, \mathcal{A}, P, R, \gamma)$$: states, actions, transition probabilities $$P(s' \mid s, a)$$, reward, discount $$\gamma \in [0, 1)$$; the Markov property (the future depends only on the current state).
- Policy $$\pi(a \mid s)$$, return $$G_t = \sum_{k \ge 0} \gamma^k r_{t+k+1}$$, and the value functions $$V^\pi(s)$$ and $$Q^\pi(s, a)$$ as [[Expectation|expected]] returns.
- The Bellman equation in words: value now = immediate reward + discounted value of where you land; the optimality version $$V^*(s) = \max_a \big[ R(s,a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s') \big]$$.
- Solving a known MDP with dynamic programming: value iteration and policy iteration, and why they converge (the Bellman operator is a $$\gamma$$-contraction).
- Worked example idea: a 4-cell gridworld with one goal, three sweeps of value iteration by hand.
- Figure idea: a two-state MDP drawn as a graph with action arrows labelled by probability and reward.

## Learn more
- [Sutton & Barto, Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html): ch. 3 (Finite MDPs) and ch. 4 (Dynamic Programming).
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): the opening lectures on MDPs, policy evaluation and planning.
- [CS229 lecture notes](https://cs229.stanford.edu/): the reinforcement learning and control notes (MDPs, value and policy iteration).
