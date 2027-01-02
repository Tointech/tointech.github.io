---
title: Q-Learning
updated: 2027-01-02
order: 2
tags: [reinforcement-learning]
---

> **Why it matters.** Q-learning finds an optimal policy without knowing the environment's transition probabilities: it learns the value of each action purely from experienced transitions. It keeps these values in a table with one number per state and action. With a neural network in place of the table it becomes DQN (deep Q-network), which learned to play Atari video games from the pixels on the screen.

**Builds on:** [[Markov Decision Processes]] · [[Stochastic Gradient Descent]] · [[Neural Networks]]<br>**Leads to:** [[Policy Gradients]]
{: .nb-path}

## Learning from transitions instead of a model

[[Markov Decision Processes|Value iteration]] finds the optimal values by sweeping over every state, using the known transition probabilities $$P(s' \mid s, a)$$. From them follow the optimal action values $$Q^*(s, a)$$: the average discounted reward when the agent takes $$a$$ in $$s$$ and acts optimally afterwards. A robot or a game-playing agent does not know $$P$$ and cannot visit every state at will. It can only try an action and see what happens. Each experience is one **transition** $$(s, a, r, s')$$: in state $$s$$ I did $$a$$, got reward $$r$$, and landed in $$s'$$.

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

Start from the Bellman optimality equation for $$Q^*$$: the value of an action is its reward plus the discounted value of the best action in the next state. The next state is random, so we take the average over it. The subscript of $$\mathbb{E}$$ says that $$s'$$ is drawn with the probabilities $$P$$:

$$
Q^*(s, a) = \mathbb{E}_{s' \sim P(\cdot \mid s, a)} \Big[ r + \gamma \max_{a'} Q^*(s', a') \Big] .
$$

The right-hand side is an average we cannot compute (we do not know $$P$$), but every transition $$(s, a, r, s')$$ gives us one *sample* of the quantity inside the brackets. An average can be estimated from samples that arrive one at a time, as follows.

### Running averages

Suppose we see numbers $$x_1, x_2, \dots$$ and want their mean. Write $$\mu_n$$ for the mean of the first $$n$$ numbers. Take 4, 8 and 3. The mean of the first two is $$\mu_2 = 6$$. When the 3 arrives, we do not need the old numbers again: the new mean is $$6 + \frac{1}{3}(3 - 6) = 5$$, which equals $$(4 + 8 + 3)/3$$. The reason is that the first $$n - 1$$ numbers sum to $$(n-1)\, \mu_{n-1}$$:

$$
\mu_n = \frac{1}{n} \sum_{i=1}^n x_i = \frac{1}{n} \big( (n-1)\, \mu_{n-1} + x_n \big) = \mu_{n-1} + \frac{1}{n} \big( x_n - \mu_{n-1} \big) .
$$

In words: move the estimate a fraction of the way toward the new sample. The fraction need not be $$1/n$$. With a general step size $$\alpha$$ between 0 and 1 this is called **stochastic approximation**. [[Stochastic Gradient Descent|SGD]] works in the same way: it also takes small steps based on random samples. The arrow means "is replaced by":

$$
\text{estimate} \leftarrow \text{estimate} + \alpha\, \big( \text{sample} - \text{estimate} \big) .
$$

### Temporal-difference learning

Now apply this to values. The quantity to estimate is $$V^\pi(s)$$, the average return (discounted sum of rewards) from $$s$$ while following the policy $$\pi$$. Our current estimate of it is written $$V(s)$$. What should count as one sample of it? There are two choices:

- **Wait and see.** Play until the episode ends and use the full return $$G_t$$ that was observed. This is the **Monte Carlo** target. (The **target** is the number we move the estimate toward.)
- **Take one step, then guess.** Use the one real reward and our current estimate for the rest, $$r + \gamma V(s')$$. This is the **temporal-difference** or TD target.

For example, suppose we currently believe $$V(s) = 5$$ and $$V(s') = 6$$. The agent moves from $$s$$ to $$s'$$ and receives $$r = 1$$. With $$\gamma = 0.9$$ the TD target is $$1 + 0.9 \cdot 6 = 6.4$$. The step went better than expected by $$6.4 - 5 = 1.4$$, and with $$\alpha = 0.1$$ we move a tenth of the way: $$V(s)$$ becomes $$5 + 0.1 \cdot 1.4 = 5.14$$. In general,

$$
V(s) \leftarrow V(s) + \alpha \big[ r + \gamma V(s') - V(s) \big] .
$$

The bracket is the **TD error** $$\delta$$: how much better or worse the step went than expected.

Using our own estimate inside the target is called **bootstrapping**. Its price is bias, an error that does not average out: while $$V$$ is wrong, the target is wrong too. It has two benefits. The target depends on one random transition instead of a whole random future, so it differs less from one episode to the next: its [[Variance]] is lower. And the agent can learn after every step instead of waiting for the episode to end.

## The Q-learning update

Q-learning (Watkins, 1989) is TD learning applied to the Bellman *optimality* equation. After every transition $$(s, a, r, s')$$:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \Big[ \underbrace{r + \gamma \max_{a'} Q(s', a')}_{\text{TD target}} - Q(s,a) \Big] .
$$

If $$s'$$ is terminal (the episode ends there), no reward can follow, and the target is $$r$$ alone. Here $$\alpha \in (0, 1]$$ is the learning rate and $$\gamma$$ the discount. The only difference from TD for $$V$$ is the $$\max_{a'}$$: the target asks "what is the value of $$s'$$ if I act *optimally* from there?", regardless of what the agent will actually do next.

When $$Q$$ is stored in a table, the estimates are guaranteed to converge to $$Q^*$$ (Watkins and Dayan, 1992) if two conditions hold:

- every state–action pair keeps being updated, without end, so the agent may never stop trying any action;
- the step sizes shrink, but not too fast. With $$\alpha_n$$ the step size at the $$n$$-th visit of a pair, this means $$\sum_n \alpha_n = \infty$$ and $$\sum_n \alpha_n^2 < \infty$$. The steps $$\alpha_n = 1/n$$ satisfy both. Because the steps add up to infinity, the estimate can get from any wrong start to the right value. Because their squares have a finite sum, the steps become small fast enough for the noise to average out.

In practice a small constant $$\alpha$$ is common. Every new sample then keeps moving the estimates a little, so they stay near $$Q^*$$ but never settle on it exactly.

## A corridor, three episodes by hand

A corridor of four cells S1, S2, S3, S4. The agent starts in S1; actions are left (L) and right (R); moving left from S1 bumps the wall and stays. Entering S4 pays +1 and ends the episode; all other rewards are 0. We choose $$\alpha = 0.5$$ and $$\gamma = 0.9$$ for this example and start with $$Q = 0$$ everywhere. We write S1 →R S2 for "in S1 the agent goes right and lands in S2".

**Episode 1** contains one step back: S1 →R S2 →L S1 →R S2 →R S3 →R S4. Every update but the last has target $$0 + 0.9 \cdot 0 = 0$$, so nothing changes. The last transition has target $$r = 1$$ (terminal):

$$
Q(S3, R) \leftarrow 0 + 0.5\,(1 - 0) = 0.5 .
$$

**Episode 2**, straight right. S1 →R S2: target $$0 + 0.9 \max(Q(S2,L), Q(S2,R)) = 0$$, no change. S2 →R S3: the target now sees the value just learned,

$$
\text{target} = 0 + 0.9 \cdot \max(0,\ 0.5) = 0.45, \qquad Q(S2, R) \leftarrow 0 + 0.5\,(0.45 - 0) = 0.225 .
$$

S3 →R S4: $$Q(S3, R) \leftarrow 0.5 + 0.5\,(1 - 0.5) = 0.75$$.

**Episode 3**, straight right again: $$Q(S1,R) \leftarrow 0 + 0.5\,(0.9 \cdot 0.225 - 0) = 0.101$$, then $$Q(S2,R) \leftarrow 0.225 + 0.5\,(0.9 \cdot 0.75 - 0.225) = 0.45$$, then $$Q(S3,R) \leftarrow 0.75 + 0.5\,(1 - 0.75) = 0.875$$.

The table collects $$Q(\cdot, R)$$ after each episode next to the optimal values; every $$Q(\cdot, L)$$ is still 0.

| after | Q(S1, R) | Q(S2, R) | Q(S3, R) |
|---|---|---|---|
| episode 1 | 0 | 0 | 0.5 |
| episode 2 | 0 | 0.225 | 0.75 |
| episode 3 | 0.101 | 0.45 | 0.875 |
| optimal $$Q^*$$ | 0.81 | 0.9 | 1 |

Two things to notice. The reward travels **backward one cell per episode**: S1 learns nothing until S2 has a nonzero value. In a long corridor that is slow. Two remedies are to use several real rewards in the target instead of one (multi-step targets), and to learn from stored transitions again (replay, explained below).

Second, an optimal value depends only on the distance to the goal. From S3 the reward 1 comes at once, from S2 one step later and from S1 two steps later, so the values of going right are 1, 0.9 and $$0.9^2 = 0.81$$. For cell number $$i$$ this is $$Q^*(S_i, R) = 0.9^{3-i}$$. Going left costs extra steps. From S1 the agent stays in S1, which is worth 0.81, so $$Q^*(S1, L) = 0.9 \cdot 0.81 = 0.729$$. From S2 it also lands in S1, so $$Q^*(S2, L) = 0.729$$. From S3 it lands in S2, so $$Q^*(S3, L) = 0.9 \cdot 0.9 = 0.81$$. Right has the larger value in every cell, so the greedy policy, which takes the action with the largest value, is "always right".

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
<figcaption>Figure 1. The optimal Q-table of a 3×4 gridworld drawn as a heatmap (γ = 0.9): each cell is split into four triangles, one per action, shaded by Q*(s, a) (blue positive, orange negative). Moves are deterministic, entering +1 or −1 ends the episode, bumping into a wall leaves you in place. The green arrows, the greedy policy, steer around the −1 cell. Q-learning converges to this table from experience alone.</figcaption>
</figure>

## Exploration with ε-greedy

If the agent always took its current best action, it would never try the actions it currently underrates, and the convergence condition "every pair infinitely often" would fail. In the corridor, an agent that has only ever gone left from S2 has no evidence that right is better.

The standard fix is **ε-greedy** behaviour: with probability $$\varepsilon$$ take a random action, all equally likely, and otherwise take $$\arg\max_a Q(s, a)$$, the action with the largest estimate. With $$\varepsilon = 0.1$$, one move in ten is random on average. Typically $$\varepsilon$$ starts near 1 and decays to a small value such as 0.05 or 0.01 as estimates improve. Every action keeps a nonzero probability, so every pair keeps being visited. Another way is **optimistic initialization**: start every $$Q$$ higher than any return the agent can really get, for example at 2 in the corridor, where the most it can get is 1. An untried action then has the largest value and is chosen. Each try lowers its value toward the truth, so the agent moves on to the next untried action.

## Q-learning and SARSA

Q-learning behaves with one policy (ε-greedy) but learns the value of another (greedy). That makes it **off-policy**: the $$\max_{a'}$$ in the target evaluates the greedy action in $$s'$$, whatever the agent actually does there. For this reason it can also learn from transitions generated by anyone, including old versions of itself or a human demonstrator.

An **on-policy** method learns the value of the policy it acts with. SARSA is one; its name lists the five things it uses, $$s, a, r, s', a'$$. It replaces the max by the value of $$a'$$, the action the agent really takes next, which the ε-greedy rule picks:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \big[ r + \gamma\, Q(s', a') - Q(s,a) \big], \qquad a' \sim \varepsilon\text{-greedy}(Q(s', \cdot)) .
$$

SARSA therefore learns the value of the ε-greedy policy itself, exploration mistakes included. Sutton and Barto show the difference with a walk along a cliff. On a grid of 4 rows and 12 columns the agent goes from the bottom-left to the bottom-right corner. All cells between them are a cliff. Each step costs 1; stepping into the cliff costs 100 and sends the agent back to the start. Q-learning learns the shortest path along the edge (optimal if you never slip) and keeps falling off during training because of its random actions, while SARSA learns a longer but safer path through the upper part of the grid, which earns more as long as some moves are random. Q-learning answers "what is the best path for an agent that makes no random moves?", and SARSA "what is the best path for an agent that does?".

Figure 2 reruns that experiment: both algorithms with the same step size and the same ε-greedy behaviour, many times over.

<figure class="nb-fig">
<img src="/assets/img/notebook/q-learning-cliff-walking.png" alt="Three panels. a: return per episode over 500 episodes for Q-learning and SARSA with epsilon 0.1; both rise from below −100 within about 100 episodes, then SARSA levels off near −27 and Q-learning near −50 with a much wider band. b: two 4 by 12 grids with the cliff along the bottom row between start and goal; Q-learning's greedy path runs along the row just above the cliff in all 50 runs, SARSA's path climbs to the top row and back down. c: average return over the last 100 episodes against epsilon from 0 to 0.3; both equal −13 at epsilon 0, Q-learning falls to about −195 at 0.3 while SARSA falls only to about −59." loading="lazy">
<figcaption>Figure 2. Q-learning and SARSA walk along a cliff (simulated). (a) While learning, Q-learning earns less, because its random moves keep pushing it off the edge. (b) Without random moves its path is the shortest one; SARSA prefers a detour away from the edge. (c) The more random moves, the larger the gap. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Figure drawn for this notebook (simulation).</span></figcaption>
</figure>

## Deep Q-networks

A table needs one entry per state–action pair, which is impossible for images: there are far too many different Atari screens to visit, or even to store. The fix is to approximate $$Q^*$$ with a [[Neural Networks|neural network]] $$Q_\theta(s, a)$$, where $$\theta$$ stands for its weights. Similar screens give similar outputs, so what it learns on one screen also applies to similar ones it has never seen. If there is a fixed list of actions, such as the buttons of a game controller, the network takes the state and outputs one value per action, so one forward pass gives the whole row of the Q-table.

Training this network looks like ordinary regression. The input is the state $$s$$, the prediction is $$Q_\theta(s, a)$$, and the label is the TD target. We minimize the squared difference, the squared TD error, with [[SGD]]. DQN (Mnih et al., 2013 and 2015) learned to play many Atari games from raw pixels this way, with a convolutional network over a stack of the last four frames.

Without further changes, this training can **diverge**: the estimates move away from the true values instead of settling. Two things differ from ordinary regression, and each needs its own fix:

- **The examples are not independent: experience replay.** Frames that follow each other look almost the same, while SGD assumes examples that are i.i.d. (drawn independently from the same distribution). So store transitions in a buffer $$\mathcal{D}$$ of the last million or so steps and train on random mini-batches from it. The examples in a random mini-batch come from different moments, so they are much less alike, and every transition is reused many times. Replay is only possible because Q-learning is off-policy: old transitions came from an older policy, but the target with the max does not depend on which policy acted.
- **The labels move: a target network.** The label is computed with the network itself. An update that raises the prediction for $$s$$ often raises the values of the similar next state $$s'$$ as well, and so the label. The next update then raises the prediction again, and an error can keep growing in this way. So compute the labels with a frozen copy $$\theta^-$$ of the weights, refreshed every few thousand steps (or slowly averaged toward $$\theta$$).

With both fixes, the [[Loss Functions|loss]] is

$$
\mathcal{L}(\theta) = \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \Big[ \big( r + \gamma \max_{a'} Q_{\theta^-}(s', a') - Q_\theta(s, a) \big)^2 \Big] .
$$

Here $$(s, a, r, s') \sim \mathcal{D}$$ means that the transition is drawn at random from the buffer. When we take the gradient, we treat the target as a fixed number and differentiate only $$Q_\theta(s, a)$$.

The table is a special case. Let every table entry be a parameter, use one transition at a time, and set $$\theta^- = \theta$$. The derivative of $$(\text{target} - Q)^2$$ with respect to $$Q$$ is $$-2\,(\text{target} - Q)$$. A gradient step therefore adds $$(\text{target} - Q)$$ times twice the gradient step size to the entry, which is the table update above with $$\alpha$$ equal to twice the gradient step size.

## Overestimation and Double DQN

The max in the target makes values come out too high, even when the estimates are right on average.

Take four actions that are all truly worth 0. The agent does not know this. It has four noisy estimates, some a little above 0 and some a little below. The max picks the highest one, which is almost always above 0. If the noise is normally distributed and independent, with standard deviation 1, the largest of the four is about 1.03 on average. So the target says 1.03 where the truth is 0. The estimate for the current state is moved toward this target, so it becomes too high as well. Later it is used in the targets of the states before it, and the error spreads backward.

In general, suppose each estimate $$\hat Q(s', a')$$ is the true value $$Q(s', a')$$ plus noise $$\epsilon_{a'}$$ that is zero on average: $$\hat Q(s', a') = Q(s', a') + \epsilon_{a'}$$ with $$\mathbb{E}[\epsilon_{a'}] = 0$$. Because the max is a convex function, Jensen's inequality ([[Convexity]]) says that the average of the max is at least the max of the averages:

$$
\mathbb{E}\Big[ \max_{a'} \hat Q(s', a') \Big] \ge \max_{a'} \mathbb{E}\big[ \hat Q(s', a') \big] = \max_{a'} Q(s', a') .
$$

**Double Q-learning** (van Hasselt) separates *choosing* the action from *evaluating* it. Double DQN reuses the two networks DQN already has: the network being trained ($$\theta$$, called the online network) picks the action, and the target network ($$\theta^-$$) scores it. The target, written $$y$$, becomes

$$
y = r + \gamma\, Q_{\theta^-}\Big(s',\ \arg\max_{a'} Q_\theta(s', a')\Big) .
$$

For example, take two actions truly worth 0. The online network estimates 0.8 and −0.3, so it picks the first. The target network made different errors and gives the first action, say, −0.1. The target uses −0.1, not 0.8. In general, if the two networks' errors are roughly independent, the action that looks best because of noise in $$Q_\theta$$ is not systematically overrated by $$Q_{\theta^-}$$, and most of the upward bias disappears. Only the line of code that computes the target changes, and many later agents that learn values use it.

## Where value-based methods struggle

- **Function approximation, bootstrapping and off-policy data together** (Sutton and Barto's "deadly triad") can make value estimates diverge. Function approximation means that a network replaces the table, bootstrapping that the target contains our own estimate, and off-policy data that another policy collected the transitions. Replay and target networks reduce the risk but do not remove it.
- **Continuous or huge action spaces**: the update needs $$\max_{a'}$$, the best of all actions. A robot sets the turning force of each joint to any real number, and a language model can write any sentence. We cannot try them all, so finding the best one is a difficult search of its own.
- **Stochastic policies**: the greedy policy always does the same thing in the same state. In rock-paper-scissors an opponent would soon see through that, and a text generator would always write the same reply. There we need a policy that chooses at random, with suitable probabilities.

All three push toward optimizing the policy directly, which is the subject of [[Policy Gradients]]. TD learning returns there: actor–critic methods train a policy (the actor) together with a learned value function (the critic), and the critic is trained with TD targets.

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
<summary markdown="span">Two actions are both truly worth 0, and their estimates carry independent, normally distributed noise with standard deviation 1. By how much does $$\max_{a'} \hat Q(s', a')$$ overestimate on average?</summary>

Call the two estimates $$X_1$$ and $$X_2$$. The larger of two numbers is their midpoint plus half their distance: $$\max(X_1, X_2) = (X_1 + X_2)/2 + \lvert X_1 - X_2 \rvert / 2$$. The midpoint has mean 0. The difference $$X_1 - X_2$$ is normal with variance $$1 + 1 = 2$$. The absolute value of a normal variable with mean 0 and standard deviation $$\sigma$$ has mean $$\sigma \sqrt{2/\pi}$$, so $$\mathbb{E}\lvert X_1 - X_2 \rvert = \sqrt{2} \cdot \sqrt{2/\pi} = 2/\sqrt{\pi}$$. Half of this is the bias, $$1/\sqrt{\pi} \approx 0.56$$, about half the noise level (see [Overestimation and Double DQN](#overestimation-and-double-dqn)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The corridor is lengthened to ten cells S1 to S10, with the reward for entering S10. If the agent walks straight right every episode starting from $$Q = 0$$, after how many episodes is $$Q(S1, R)$$ first nonzero, and what is $$Q^*(S1, R)$$?</summary>

The reward travels back one cell per episode: $$Q(S9, R)$$ becomes nonzero in episode 1, $$Q(S8, R)$$ in episode 2, and $$Q(S1, R)$$ in episode 9. From S1 the reward comes with the ninth move, so it is discounted by 8 steps: $$Q^*(S1, R) = 0.9^8 \approx 0.43$$ (see [A corridor, three episodes by hand](#a-corridor-three-episodes-by-hand)).

</details>

## Learn more

- [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html): ch. 6 (Temporal-Difference Learning), section on Q-learning; ch. 5 for Monte Carlo methods as background.
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): lectures on model-free control and deep Q-learning.
- [Lilian Weng, "A (Long) Peek into Reinforcement Learning"](https://lilianweng.github.io/posts/2018-02-19-rl-overview/): a compact map from MDPs to TD, Q-learning and DQN.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Q-learning and SARSA on Sutton and Barto's cliff-walking task (simulated): −1 per step, −100 and a return to the start for stepping into the cliff; α = 0.5, γ = 1. (a) The return earned during learning itself, random moves included (the online return), with ε = 0.1, smoothed over 10 episodes. Over the last 100 episodes SARSA averages −27.6 per episode and Q-learning −50.2: Q-learning walks the edge, and its random actions keep pushing it off.

(b) The greedy paths after 500 episodes. Q-learning finds the optimal 13-step path along the cliff in all 50 runs. SARSA learns a detour away from the edge; its most common greedy path takes 17 steps (37 of 50 runs).

(c) The gap is the price of exploring. At ε = 0 both earn the optimal −13; as ε grows, Q-learning's online return falls much faster (−195 at ε = 0.3, against −59 for SARSA). Q-learning learns the value of the greedy policy, SARSA the value of the policy it actually follows.

</div>
