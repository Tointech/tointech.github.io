---
title: Q-Learning
status: seed
updated: 2026-12-05
order: 2
tags: [reinforcement-learning]
---
> **Why it matters.** Q-learning finds an optimal policy without knowing the environment's transition probabilities: it learns the value of each action purely from experienced transitions. With a neural network in place of the table it becomes DQN, the algorithm that learned to play Atari games from pixels.

**Builds on:** [[Markov Decision Processes]] · [[Stochastic Gradient Descent]] · [[Neural Networks]]<br>**Leads to:** [[Policy Gradients]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- From the Bellman optimality equation for $$Q^*$$ to a sample-based update: temporal-difference (TD) learning in one paragraph.
- The update $$Q(s,a) \leftarrow Q(s,a) + \alpha \big[ r + \gamma \max_{a'} Q(s', a') - Q(s,a) \big]$$; the bracket is the TD error.
- Exploration vs exploitation: $$\varepsilon$$-greedy; why Q-learning is off-policy (learns the greedy policy while behaving exploratorily), contrasted with SARSA.
- Worked example idea: one episode on a 1-D corridor of 4 states, with the Q-table after each update ($$\alpha = 0.5$$, $$\gamma = 0.9$$).
- Deep Q-Networks: a network $$Q_\theta(s, a)$$ trained by [[SGD]] on the squared TD error, plus experience replay and a target network; the overestimation bias of $$\max$$ and Double DQN.
- Figure idea: the Q-table as a heatmap over a small gridworld with greedy-action arrows.

## Learn more
- [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html): ch. 6 (Temporal-Difference Learning), section on Q-learning; ch. 5 for Monte Carlo methods as background.
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): lectures on model-free control and deep Q-learning.
- [Lilian Weng, "A (Long) Peek into Reinforcement Learning"](https://lilianweng.github.io/posts/2018-02-19-rl-overview/): a compact map from MDPs to TD, Q-learning and DQN.
