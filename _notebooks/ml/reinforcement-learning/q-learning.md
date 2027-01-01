---
title: Q-Learning
updated: 2027-01-01
order: 2
tags: [reinforcement-learning]
---

> **Why it matters.** Q-learning finds an optimal policy without knowing the environment's transition probabilities: it learns the value of each action purely from experienced transitions. With a neural network in place of the table it becomes DQN, the algorithm that learned to play Atari games from pixels.

**Builds on:** [[Markov Decision Processes]] · [[Stochastic Gradient Descent]] · [[Neural Networks]]<br>**Leads to:** [[Policy Gradients]]
{: .nb-path}

## Learning from transitions instead of a model

[[Markov Decision Processes|Value iteration]] finds the optimal action values $$Q^*$$ by sweeping over every state with the transition probabilities $$P(s' \mid s, a)$$ in hand. A robot or a game-playing agent has neither: it can only try an action and see what happens. Each experience is one **transition** $$(s, a, r, s')$$: in state $$s$$ I did $$a$$, got reward $$r$$, and landed in $$s'$$.

The question of this note: can we reach $$Q^*$$ from a stream of such transitions alone? Q-learning says yes, with a one-line update, as long as every action keeps being tried in every state.

A small robot walks on the grid below without a map. The first time it reaches +1 by luck, how many cells have learned something from it?

<figure class="nb-fig">
<div class="nb-widget" data-widget="gridworld" data-config='{}'></div>
<figcaption>Q-learning in a 3×4 world. Reaching +1 or −1 ends an episode (one walk). At first the robot moves blindly; later it takes the best move it knows, except for a share ε of random moves. The shading and the number show the value it has learned for each cell. Press ▶.</figcaption>
</figure>

What to notice:

- After the first success only one cell has a value: the one right before the goal.
- On the next walks, a cell learns when the robot steps from it into a cell that already has a value. So the knowledge spreads backwards from the goal.
- In the end, the farther a cell is from the goal, the smaller its value. Each extra move multiplies it by 0.9.
- The walks get shorter. With 100% random moves the values are still learned, but the walks stay long, because the robot never uses what it knows.

## From the Bellman equation to a sample

Start from the Bellman optimality equation for $$Q^*$$, written as an expectation over the next state:

$$
Q^*(s, a) = \mathbb{E}_{s' \sim P(\cdot \mid s, a)} \Big[ r + \gamma \max_{a'} Q^*(s', a') \Big] .
$$

The right-hand side is an average we cannot compute (we do not know $$P$$), but every transition $$(s, a, r, s')$$ gives us one *sample* of the quantity inside the brackets. And estimating an average from samples one at a time is easy.

### Running averages

Suppose we see numbers $$x_1, x_2, \dots$$ and want their mean. The mean of the first $$n$$ can be updated from the mean of the first $$n - 1$$:

$$
\mu_n = \frac{1}{n} \sum_{i=1}^n x_i = \frac{1}{n} \big( (n-1)\, \mu_{n-1} + x_n \big) = \mu_{n-1} + \frac{1}{n} \big( x_n - \mu_{n-1} \big) .
$$

In words: move the estimate a fraction of the way toward the new sample. Replace $$1/n$$ by a step size $$\alpha$$ and you get the general pattern of **stochastic approximation**, the same pattern as [[Stochastic Gradient Descent|SGD]]:

$$
\text{estimate} \leftarrow \text{estimate} + \alpha\, \big( \text{sample} - \text{estimate} \big) .
$$

### Temporal-difference learning

Now apply this to values. The quantity to estimate is $$V^\pi(s)$$, the average return from $$s$$ while following $$\pi$$. What should count as one sample of it? There are two choices:

- **Wait and see.** Play until the episode ends and use the full return $$G_t$$ that was observed. This is the **Monte Carlo** target.
- **Take one step, then guess.** Use the one real reward and our current estimate for the rest, $$r + \gamma V(s')$$. This is the **temporal-difference** or TD target.

For example, suppose we currently believe $$V(s) = 5$$ and $$V(s') = 6$$. The agent moves from $$s$$ to $$s'$$ and receives $$r = 1$$. With $$\gamma = 0.9$$ the TD target is $$1 + 0.9 \cdot 6 = 6.4$$. The step went better than expected by $$6.4 - 5 = 1.4$$, and with $$\alpha = 0.1$$ we move a tenth of the way: $$V(s)$$ becomes $$5 + 0.1 \cdot 1.4 = 5.14$$. In general,

$$
V(s) \leftarrow V(s) + \alpha \big[ r + \gamma V(s') - V(s) \big] .
$$

The bracket is the **TD error** $$\delta$$: how much better or worse the step went than expected.

Using our own estimate inside the target is called **bootstrapping**. Its price is bias: while $$V$$ is wrong, the target is wrong too. It has two benefits. The target depends on one random transition instead of a whole random future, so its [[Variance]] is much lower. And the agent can learn after every step instead of waiting for the episode to end.

## The Q-learning update

Q-learning (Watkins, 1989) is TD learning applied to the Bellman *optimality* equation. After every transition $$(s, a, r, s')$$:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \Big[ \underbrace{r + \gamma \max_{a'} Q(s', a')}_{\text{TD target}} - Q(s,a) \Big] .
$$

If $$s'$$ is terminal, the target is just $$r$$. Here $$\alpha \in (0, 1]$$ is the learning rate and $$\gamma$$ the discount. The only difference from TD for $$V$$ is the $$\max_{a'}$$: the target asks "what is the value of $$s'$$ if I act *optimally* from there?", regardless of what the agent will actually do next.

Convergence is guaranteed for tabular Q-learning (Watkins and Dayan, 1992) if two conditions hold:

- every state–action pair is updated infinitely often, which is an exploration requirement;
- the step sizes for each pair satisfy $$\sum_n \alpha_n = \infty$$ and $$\sum_n \alpha_n^2 < \infty$$, e.g. $$\alpha_n = 1/n$$ for the $$n$$-th visit. The first lets the estimate travel any distance; the second makes the noise average out.

In practice a small constant $$\alpha$$ is common; the estimates then hover near $$Q^*$$ instead of converging exactly.

## A corridor, three episodes by hand

A corridor of four cells S1, S2, S3, S4. The agent starts in S1; actions are left (L) and right (R); moving left from S1 bumps the wall and stays. Entering S4 pays +1 and ends the episode; all other rewards are 0. Take $$\alpha = 0.5$$, $$\gamma = 0.9$$ and start with $$Q = 0$$ everywhere.

**Episode 1**, an exploratory walk: S1 →R S2 →L S1 →R S2 →R S3 →R S4. Every update but the last has target $$0 + 0.9 \cdot 0 = 0$$, so nothing changes. The last transition has target $$r = 1$$ (terminal):

$$
Q(S3, R) \leftarrow 0 + 0.5\,(1 - 0) = 0.5 .
$$

**Episode 2**, straight right. S1 →R S2: target $$0 + 0.9 \max(Q(S2,L), Q(S2,R)) = 0$$, no change. S2 →R S3: the target now sees the value just learned,

$$
\text{target} = 0 + 0.9 \cdot \max(0,\ 0.5) = 0.45, \qquad Q(S2, R) \leftarrow 0 + 0.5\,(0.45 - 0) = 0.225 .
$$

S3 →R S4: $$Q(S3, R) \leftarrow 0.5 + 0.5\,(1 - 0.5) = 0.75$$.

**Episode 3**, straight right again: $$Q(S1,R) \leftarrow 0.5 \cdot 0.9 \cdot 0.225 = 0.101$$, then $$Q(S2,R) \leftarrow 0.225 + 0.5\,(0.9 \cdot 0.75 - 0.225) = 0.45$$, then $$Q(S3,R) \leftarrow 0.75 + 0.5\,(1 - 0.75) = 0.875$$.

The table collects $$Q(\cdot, R)$$ after each episode next to the optimal values; every $$Q(\cdot, L)$$ is still 0.

| after | Q(S1, R) | Q(S2, R) | Q(S3, R) |
|---|---|---|---|
| episode 1 | 0 | 0 | 0.5 |
| episode 2 | 0 | 0.225 | 0.75 |
| episode 3 | 0.101 | 0.45 | 0.875 |
| optimal $$Q^*$$ | 0.81 | 0.9 | 1 |

Two things to notice. The reward travels **backward one cell per episode**: S1 learns nothing until S2 has a nonzero value. In a long corridor that is slow, which is one motivation for multi-step targets and for replaying stored transitions. And the optimal values are just discounted distances to the goal, $$Q^*(S_i, R) = 0.9^{3-i}$$; the left actions converge to $$Q^*(S1, L) = 0.9 \cdot 0.81 = 0.729$$, $$Q^*(S2, L) = 0.729$$ and $$Q^*(S3, L) = 0.81$$, so the greedy policy is "always right".

<figure class="nb-fig">
<svg viewBox="0 0 420 320" width="420" role="img" aria-label="Heatmap of optimal Q-values in a 3 by 4 gridworld with a goal, a pit and a wall, with greedy action arrows">
<polygon class="f1" points="18,24 114,24 66,72" fill-opacity="0.66"/>
<text class="ts tc" x="66" y="45">0.73</text>
<polygon class="f1" points="114,24 114,120 66,72" fill-opacity="0.73"/>
<text class="ts tc" x="97" y="76">0.81</text>
<polygon class="f1" points="114,120 18,120 66,72" fill-opacity="0.60"/>
<text class="ts tc" x="66" y="107">0.66</text>
<polygon class="f1" points="18,120 18,24 66,72" fill-opacity="0.66"/>
<text class="ts tc" x="35" y="76">0.73</text>
<line class="c3 thick" x1="58" y1="72" x2="82" y2="72"/>
<polygon class="f3" points="82,72 74,76 74,68"/>
<polygon class="f1" points="114,24 210,24 162,72" fill-opacity="0.73"/>
<text class="ts tc" x="162" y="45">0.81</text>
<polygon class="f1" points="210,24 210,120 162,72" fill-opacity="0.80"/>
<text class="ts tc" x="193" y="76">0.90</text>
<polygon class="f1" points="210,120 114,120 162,72" fill-opacity="0.73"/>
<text class="ts tc" x="162" y="107">0.81</text>
<polygon class="f1" points="114,120 114,24 162,72" fill-opacity="0.66"/>
<text class="ts tc" x="131" y="76">0.73</text>
<line class="c3 thick" x1="154" y1="72" x2="178" y2="72"/>
<polygon class="f3" points="178,72 170,76 170,68"/>
<polygon class="f1" points="210,24 306,24 258,72" fill-opacity="0.80"/>
<text class="ts tc" x="258" y="45">0.90</text>
<polygon class="f1" points="306,24 306,120 258,72" fill-opacity="0.88"/>
<text class="ts tc" x="289" y="76">1.00</text>
<polygon class="f1" points="306,120 210,120 258,72" fill-opacity="0.73"/>
<text class="ts tc" x="258" y="107">0.81</text>
<polygon class="f1" points="210,120 210,24 258,72" fill-opacity="0.73"/>
<text class="ts tc" x="227" y="76">0.81</text>
<line class="c3 thick" x1="250" y1="72" x2="274" y2="72"/>
<polygon class="f3" points="274,72 266,76 266,68"/>
<rect class="f1" x="306" y="24" width="96" height="96" fill-opacity="0.85"/>
<text class="tb tc" x="354" y="77">+1</text>
<polygon class="f1" points="18,120 114,120 66,168" fill-opacity="0.66"/>
<text class="ts tc" x="66" y="141">0.73</text>
<polygon class="f1" points="114,120 114,216 66,168" fill-opacity="0.60"/>
<text class="ts tc" x="97" y="172">0.66</text>
<polygon class="f1" points="114,216 18,216 66,168" fill-opacity="0.55"/>
<text class="ts tc" x="66" y="203">0.59</text>
<polygon class="f1" points="18,216 18,120 66,168" fill-opacity="0.60"/>
<text class="ts tc" x="35" y="172">0.66</text>
<line class="c3 thick" x1="66" y1="176" x2="66" y2="152"/>
<polygon class="f3" points="66,152 70,160 62,160"/>
<rect class="fm" x="114" y="120" width="96" height="96"/>
<text class="ts tc" x="162" y="172">wall</text>
<polygon class="f1" points="210,120 306,120 258,168" fill-opacity="0.80"/>
<text class="ts tc" x="258" y="141">0.90</text>
<polygon class="f2" points="306,120 306,216 258,168" fill-opacity="0.88"/>
<text class="ts tc" x="289" y="172">−1.00</text>
<polygon class="f1" points="306,216 210,216 258,168" fill-opacity="0.66"/>
<text class="ts tc" x="258" y="203">0.73</text>
<polygon class="f1" points="210,216 210,120 258,168" fill-opacity="0.73"/>
<text class="ts tc" x="227" y="172">0.81</text>
<line class="c3 thick" x1="258" y1="176" x2="258" y2="152"/>
<polygon class="f3" points="258,152 262,160 254,160"/>
<rect class="f2" x="306" y="120" width="96" height="96" fill-opacity="0.85"/>
<text class="tb tc" x="354" y="173">-1</text>
<polygon class="f1" points="18,216 114,216 66,264" fill-opacity="0.60"/>
<text class="ts tc" x="66" y="237">0.66</text>
<polygon class="f1" points="114,216 114,312 66,264" fill-opacity="0.60"/>
<text class="ts tc" x="97" y="268">0.66</text>
<polygon class="f1" points="114,312 18,312 66,264" fill-opacity="0.55"/>
<text class="ts tc" x="66" y="299">0.59</text>
<polygon class="f1" points="18,312 18,216 66,264" fill-opacity="0.55"/>
<text class="ts tc" x="35" y="268">0.59</text>
<line class="c3 thick" x1="66" y1="272" x2="66" y2="248"/>
<polygon class="f3" points="66,248 70,256 62,256"/>
<polygon class="f1" points="114,216 210,216 162,264" fill-opacity="0.60"/>
<text class="ts tc" x="162" y="237">0.66</text>
<polygon class="f1" points="210,216 210,312 162,264" fill-opacity="0.66"/>
<text class="ts tc" x="193" y="268">0.73</text>
<polygon class="f1" points="210,312 114,312 162,264" fill-opacity="0.60"/>
<text class="ts tc" x="162" y="299">0.66</text>
<polygon class="f1" points="114,312 114,216 162,264" fill-opacity="0.55"/>
<text class="ts tc" x="131" y="268">0.59</text>
<line class="c3 thick" x1="154" y1="264" x2="178" y2="264"/>
<polygon class="f3" points="178,264 170,268 170,260"/>
<polygon class="f1" points="210,216 306,216 258,264" fill-opacity="0.73"/>
<text class="ts tc" x="258" y="237">0.81</text>
<polygon class="f1" points="306,216 306,312 258,264" fill-opacity="0.60"/>
<text class="ts tc" x="289" y="268">0.66</text>
<polygon class="f1" points="306,312 210,312 258,264" fill-opacity="0.66"/>
<text class="ts tc" x="258" y="299">0.73</text>
<polygon class="f1" points="210,312 210,216 258,264" fill-opacity="0.60"/>
<text class="ts tc" x="227" y="268">0.66</text>
<line class="c3 thick" x1="258" y1="272" x2="258" y2="248"/>
<polygon class="f3" points="258,248 262,256 254,256"/>
<polygon class="f2" points="306,216 402,216 354,264" fill-opacity="0.88"/>
<text class="ts tc" x="354" y="237">−1.00</text>
<polygon class="f1" points="402,216 402,312 354,264" fill-opacity="0.60"/>
<text class="ts tc" x="385" y="268">0.66</text>
<polygon class="f1" points="402,312 306,312 354,264" fill-opacity="0.60"/>
<text class="ts tc" x="354" y="299">0.66</text>
<polygon class="f1" points="306,312 306,216 354,264" fill-opacity="0.66"/>
<text class="ts tc" x="323" y="268">0.73</text>
<line class="c3 thick" x1="362" y1="264" x2="338" y2="264"/>
<polygon class="f3" points="338,264 346,260 346,268"/>
<line class="ax" x1="18" y1="24" x2="402" y2="24"/>
<line class="ax" x1="18" y1="120" x2="402" y2="120"/>
<line class="ax" x1="18" y1="216" x2="402" y2="216"/>
<line class="ax" x1="18" y1="312" x2="402" y2="312"/>
<line class="ax" x1="18" y1="24" x2="18" y2="312"/>
<line class="ax" x1="114" y1="24" x2="114" y2="312"/>
<line class="ax" x1="210" y1="24" x2="210" y2="312"/>
<line class="ax" x1="306" y1="24" x2="306" y2="312"/>
<line class="ax" x1="402" y1="24" x2="402" y2="312"/>
<text class="ts" x="18" y="16">Q*(s, a) for each cell and move (γ = 0.9); green arrow = argmax</text>
</svg>
<figcaption>Figure 1. The optimal Q-table of a 3×4 gridworld drawn as a heatmap: each cell is split into four triangles, one per action, shaded by Q*(s, a) (blue positive, orange negative). Moves are deterministic, entering +1 or −1 ends the episode, bumping into a wall leaves you in place. The green arrows, the greedy policy, steer around the −1 cell. Q-learning converges to this table from experience alone.</figcaption>
</figure>

## Exploration with ε-greedy

If the agent always took its current best action, it would never try the actions it currently underrates, and the convergence condition "every pair infinitely often" would fail. In the corridor, an agent that has only ever gone left from S2 has no evidence that right is better.

The standard fix is **ε-greedy** behaviour: with probability $$\varepsilon$$ take a uniformly random action, otherwise take $$\arg\max_a Q(s, a)$$. Typically $$\varepsilon$$ starts near 1 and decays to a small value such as 0.05 or 0.01 as estimates improve. Every action keeps a nonzero probability, so every pair keeps being visited. Another cheap trick is **optimistic initialization**: start $$Q$$ above any achievable value, so untried actions look attractive until they are tried and disappoint.

## Q-learning and SARSA

Q-learning behaves with one policy (ε-greedy) but learns the value of another (greedy). That makes it **off-policy**: the $$\max_{a'}$$ in the target evaluates the greedy action in $$s'$$, whatever the agent actually does there. As a bonus, it can learn from transitions generated by anyone, including old versions of itself or a human demonstrator.

The **on-policy** alternative, SARSA (named after the tuple $$s, a, r, s', a'$$ it uses), replaces the max by the action the agent really takes next:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \big[ r + \gamma\, Q(s', a') - Q(s,a) \big], \qquad a' \sim \varepsilon\text{-greedy}(Q(s', \cdot)) .
$$

SARSA therefore learns the value of the ε-greedy policy itself, exploration mistakes included. The difference shows on a cliff: in Sutton and Barto's cliff-walking example, Q-learning learns the shortest path along the edge (optimal if you never slip) and keeps falling off during training because of its random actions, while SARSA learns a longer but safer path through the upper part of the grid, which is better *given* that it explores. Neither is wrong; they answer different questions.

Figure 2 reruns that experiment: both algorithms with the same step size and the same ε-greedy behaviour, many times over.

<figure class="nb-fig">
<img src="/assets/img/notebook/q-learning-cliff-walking.png" alt="Three panels. a: return per episode over 500 episodes for Q-learning and SARSA with epsilon 0.1; both rise from below −100 within about 100 episodes, then SARSA levels off near −27 and Q-learning near −50 with a much wider band. b: two 4 by 12 grids with the cliff along the bottom row between start and goal; Q-learning's greedy path runs along the row just above the cliff in all 50 runs, SARSA's path climbs to the top row and back down. c: average return over the last 100 episodes against epsilon from 0 to 0.3; both equal −13 at epsilon 0, Q-learning falls to about −195 at 0.3 while SARSA falls only to about −59." loading="lazy">
<figcaption>Figure 2. Q-learning and SARSA walk along a cliff (simulated). (a) While learning, Q-learning earns less, because its random moves keep pushing it off the edge. (b) Without random moves its path is the shortest one; SARSA prefers a detour away from the edge. (c) The more random moves, the larger the gap. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Figure drawn for this notebook (simulation).</span></figcaption>
</figure>

## Deep Q-networks

A table needs one entry per state–action pair, which is hopeless for images: an Atari screen has more possible states than could ever be visited. The fix is to approximate $$Q^*$$ with a [[Neural Networks|neural network]] $$Q_\theta(s, a)$$ that generalizes across similar states. For discrete actions the network takes the state and outputs one value per action, so one forward pass gives the whole row of the Q-table.

Training this network looks like ordinary regression. The input is the state $$s$$, the prediction is $$Q_\theta(s, a)$$, and the label is the TD target. We minimize the squared difference, the squared TD error, with [[SGD]]. DQN (Mnih et al., 2013 and 2015) learned to play many Atari games from raw pixels this way, with a convolutional network over a stack of the last four frames.

Done naively, this training diverges. Two things differ from ordinary regression, and each needs its own fix:

- **The examples are not independent: experience replay.** Consecutive frames are highly correlated, which breaks the i.i.d. assumption behind SGD. So store transitions in a buffer $$\mathcal{D}$$ of the last million or so steps and train on random mini-batches from it. Random sampling decorrelates the examples, and every transition is reused many times. Replay is only possible because Q-learning is off-policy: old transitions came from an older policy, and the max-target does not care.
- **The labels move: a target network.** The label is computed with the network itself. Every update that changes the prediction also changes the label it is chasing, and errors can feed back into themselves. So compute the labels with a frozen copy $$\theta^-$$ of the weights, refreshed every few thousand steps (or slowly averaged toward $$\theta$$).

With both fixes, the [[Loss Functions|loss]] is

$$
\mathcal{L}(\theta) = \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \Big[ \big( r + \gamma \max_{a'} Q_{\theta^-}(s', a') - Q_\theta(s, a) \big)^2 \Big] .
$$

The gradient flows only through $$Q_\theta(s, a)$$; the target is treated as a constant label. With a table, one transition at a time and $$\theta^- = \theta$$, this gradient step is the tabular update above, with $$\alpha$$ equal to twice the gradient step size (the 2 comes from the square).

## Overestimation and Double DQN

The max in the target makes values come out too high, even when the estimates are right on average.

Take four actions that are all truly worth 0. The agent does not know this. It has four noisy estimates, some a little above 0 and some a little below. The max picks the highest one, which is almost always above 0. If the noise is independent with standard deviation 1, the largest of the four is about 1.03 on average. So the target says 1.03 where the truth is 0. Through bootstrapping the inflated target becomes the next state's estimate, and the error propagates backward.

In general, suppose the estimates are noisy but unbiased, $$\hat Q(s', a') = Q(s', a') + \epsilon_{a'}$$ with $$\mathbb{E}[\epsilon_{a'}] = 0$$. Because the max is a convex function, Jensen's inequality ([[Convexity]]) gives

$$
\mathbb{E}\Big[ \max_{a'} \hat Q(s', a') \Big] \ge \max_{a'} \mathbb{E}\big[ \hat Q(s', a') \big] = \max_{a'} Q(s', a') .
$$

**Double Q-learning** (van Hasselt) separates *choosing* the action from *evaluating* it. Double DQN reuses the two networks DQN already has: the online network picks the action, the target network scores it:

$$
y = r + \gamma\, Q_{\theta^-}\Big(s',\ \arg\max_{a'} Q_\theta(s', a')\Big) .
$$

If the two networks' errors are roughly independent, the action that looks best because of noise in $$Q_\theta$$ is not systematically overrated by $$Q_{\theta^-}$$, and most of the upward bias disappears. It is a one-line change and standard in modern value-based agents.

## Where value-based methods struggle

- **Function approximation, bootstrapping and off-policy data together** (Sutton and Barto's "deadly triad") can make value estimates diverge; replay and target networks reduce the risk but do not remove it.
- **Continuous or huge action spaces**: $$\max_{a'}$$ over a robot's joint torques, or over all possible sentences, is itself an optimization problem.
- **Stochastic policies**: the greedy policy is deterministic, but in games against opponents, or when we want diverse outputs, a stochastic policy is what we need.

All three push toward optimizing the policy directly, which is the subject of [[Policy Gradients]]. Q-learning's ideas live on there: the critic in actor–critic methods is a learned value function trained with TD targets.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Currently $$Q(s, a) = 2$$. The agent takes $$a$$, receives $$r = 1$$ and lands in a non-terminal $$s'$$ with $$Q(s', \cdot) = (3, 5)$$. With $$\alpha = 0.1$$ and $$\gamma = 0.9$$, what is the new $$Q(s, a)$$?</summary>

The TD target is $$1 + 0.9 \cdot \max(3, 5) = 5.5$$, so the TD error is $$5.5 - 2 = 3.5$$ and the new value is $$2 + 0.1 \cdot 3.5 = 2.35$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">DQN trains on transitions that older versions of the policy collected. Why is this valid for Q-learning but not for SARSA?</summary>

The Q-learning target $$r + \gamma \max_{a'} Q(s', a')$$ uses only $$(s, a, r, s')$$ and evaluates the greedy action in $$s'$$, whatever policy produced the transition, so old data are still correct samples of the Bellman optimality equation. SARSA's target uses the next action $$a'$$ that the behaving policy actually took, so a transition from an old policy describes the value of that old policy (see [Q-learning and SARSA](#q-learning-and-sarsa)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the corridor, someone starts with $$Q = 0$$, always acts greedily ($$\varepsilon = 0$$) and breaks ties by picking L. What happens?</summary>

From S1 the agent picks L, bumps the wall and stays in S1 with reward 0. The update leaves $$Q(S1, L) = 0$$, the tie is broken the same way again, and the agent never reaches the goal, so it never learns anything. Exploration (ε-greedy, or optimistic initial values) is what makes every action keep being tried.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two actions are both truly worth 0, and their estimates carry independent noise with standard deviation 1. By how much does $$\max_{a'} \hat Q(s', a')$$ overestimate on average?</summary>

Write $$\max(X_1, X_2) = (X_1 + X_2)/2 + \lvert X_1 - X_2 \rvert / 2$$. The first term has mean 0, and $$X_1 - X_2$$ is normal with variance 2, so $$\mathbb{E}\lvert X_1 - X_2 \rvert = \sqrt{2} \cdot \sqrt{2/\pi}$$. The bias is therefore $$1/\sqrt{\pi} \approx 0.56$$, about half the noise level (see [Overestimation and Double DQN](#overestimation-and-double-dqn)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The corridor is lengthened to ten cells S1 to S10, with the reward for entering S10. If the agent walks straight right every episode starting from $$Q = 0$$, after how many episodes is $$Q(S1, R)$$ first nonzero, and what is $$Q^*(S1, R)$$?</summary>

The reward travels back one cell per episode: $$Q(S9, R)$$ becomes nonzero in episode 1, $$Q(S8, R)$$ in episode 2, and $$Q(S1, R)$$ in episode 9. The optimal value is the discounted distance to the goal, $$0.9^8 \approx 0.43$$ (see [A corridor, three episodes by hand](#a-corridor-three-episodes-by-hand)).

</details>

## Learn more

- [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html): ch. 6 (Temporal-Difference Learning), section on Q-learning; ch. 5 for Monte Carlo methods as background.
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): lectures on model-free control and deep Q-learning.
- [Lilian Weng, "A (Long) Peek into Reinforcement Learning"](https://lilianweng.github.io/posts/2018-02-19-rl-overview/): a compact map from MDPs to TD, Q-learning and DQN.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Q-learning and SARSA on Sutton and Barto's cliff-walking task (simulated): −1 per step, −100 and a return to the start for stepping into the cliff; α = 0.5, γ = 1. (a) Online return while learning with ε = 0.1, smoothed over 10 episodes. Over the last 100 episodes SARSA averages −27.6 per episode and Q-learning −50.2: Q-learning walks the edge, and its random actions keep pushing it off.

(b) The greedy paths after 500 episodes. Q-learning finds the optimal 13-step path along the cliff in all 50 runs. SARSA learns a detour away from the edge; its most common greedy path takes 17 steps (37 of 50 runs).

(c) The gap is the price of exploring. At ε = 0 both earn the optimal −13; as ε grows, Q-learning's online return falls much faster (−195 at ε = 0.3, against −59 for SARSA). Q-learning learns the value of the greedy policy, SARSA the value of the policy it actually follows.

</div>
