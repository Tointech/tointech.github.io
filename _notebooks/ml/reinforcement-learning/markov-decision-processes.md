---
title: Markov Decision Processes
updated: 2027-01-02
order: 1
tags: [reinforcement-learning]
aliases: [MDP]
---

> **Why it matters.** The MDP is the standard language of reinforcement learning: an agent sees a state, takes an action, gets a reward and lands in a new state. Every reinforcement learning (RL) algorithm is a way to find a good policy, which is a rule for choosing actions, in some MDP. This covers programs that play games as well as RLHF, which trains language models on human judgements of their replies.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[What Is Machine Learning]]<br>**Leads to:** [[Q-Learning]] · [[Policy Gradients]]
{: .nb-path}

## An agent in a loop

A robot vacuum must decide where to go next. A game-playing program must pick a move. A language model must pick the next token (a word or a piece of one) of a reply, and a second model, the reward model, will score the finished reply. All three share one structure. The one that decides is called the **agent**. At each step the agent **observes a state**, **chooses an action**, receives a **reward**, and the world moves to a **new state**, partly at random. The agent wants to collect as much reward as possible over time, not just right now.

The difficulty is the "over time". A move that costs something now (paying to cross to a better room, sacrificing a piece) can pay off later. A Markov decision process (MDP) is a mathematical model of this situation. It states the trade-off in numbers, so that "the best way to act" can be defined and computed.

## The five ingredients

An MDP consists of five things, written $$(\mathcal{S}, \mathcal{A}, P, R, \gamma)$$. Time runs in steps $$t = 0, 1, 2, \dots$$. We write $$s_t$$ for the state at step $$t$$, $$a_t$$ for the action taken there, and $$r_{t+1}$$ for the reward that follows it.

- $$\mathcal{S}$$, the set of **states**: everything the agent needs to know about the situation.
- $$\mathcal{A}$$, the set of **actions**.
- $$P(s' \mid s, a)$$, the **transition probabilities**: the [[Probability Distribution|distribution]] of the next state $$s'$$ when action $$a$$ is taken in state $$s$$. The prime in $$s'$$ means "next". For each pair $$(s, a)$$ the probabilities of all possible next states sum to 1.
- $$R(s, a)$$, the **expected reward** for taking $$a$$ in $$s$$: $$R(s,a) = \mathbb{E}[r_{t+1} \mid s_t = s, a_t = a]$$, the average reward when this is done many times. (Some books let the reward depend on $$s'$$ too; averaging over $$s'$$ brings it to this form.)
- $$\gamma \in [0, 1)$$, the **discount factor**: a reward $$k$$ steps in the future is worth $$\gamma^k$$ as much as one now. With $$\gamma = 0.9$$, a reward of 1 that comes 3 steps later counts as $$0.9^3 = 0.729$$.

The word *Markov* is the key assumption. The next state and reward depend only on the current state and action, not on how the agent got there:

$$
P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots, s_0) = P(s_{t+1} \mid s_t, a_t) .
$$

The left side knows the whole history, the right side only the present, and both give the same probabilities. A state with this property is called Markov. Whether it holds depends on what we put in the state. A chess position is Markov, because the legal moves and their results follow from the position alone, however it arose (the position must include whose turn it is and the few facts the board does not show, such as whether castling is still allowed); a single video frame of a moving ball is not (the velocity is missing), but a stack of the last few frames is. When the agent cannot see the full state, the problem becomes a *partially observable* MDP, and the usual fix is to treat the history of observations as the state. For a [[Language Models|language model]], the state is the prompt plus every token generated so far. This state already contains the whole history, so the history cannot add anything, and the Markov property always holds.

<figure class="nb-fig">
<svg viewBox="0 0 600 300" width="600" role="img" aria-label="Two-state Markov decision process with states A and B, actions stay and go, transition probabilities and rewards">
<circle class="fb" cx="140" cy="150" r="32"/><circle class="c1 thick" cx="140" cy="150" r="32"/>
<text class="tb tc" x="140" y="155">A</text>
<circle class="fb" cx="460" cy="150" r="32"/><circle class="c1 thick" cx="460" cy="150" r="32"/>
<text class="tb tc" x="460" y="155">B</text>
<line class="ax" x1="165" y1="131" x2="300" y2="70"/>
<circle class="f2" cx="300" cy="70" r="5"/>
<line class="ax" x1="300" y1="70" x2="437" y2="128"/>
<polygon class="f1" points="437,128 428.1,128.6 431.2,121.2"/>
<path class="ax" d="M300,70 Q175,30 146,118"/>
<polygon class="f1" points="146,118 144.7,109.1 152.3,111.7"/>
<text class="t tc" x="325" y="58">go (r = −1)</text>
<text class="ts" x="385" y="90">0.8</text>
<text class="ts" x="186" y="46">0.2</text>
<line class="ax" x1="437" y1="172" x2="300" y2="230"/>
<circle class="f2" cx="300" cy="230" r="5"/>
<line class="ax" x1="300" y1="230" x2="165" y2="172"/>
<polygon class="f1" points="165,172 173.9,171.5 170.8,178.8"/>
<text class="t tc" x="300" y="252">go (r = 0)</text>
<text class="ts" x="222" y="214">1.0</text>
<line class="ax" x1="108" y1="150" x2="45" y2="150"/>
<circle class="f2" cx="45" cy="150" r="5"/>
<path class="ax" d="M45,150 Q55,215 117,173"/>
<polygon class="f1" points="117,173 112.6,180.8 108.1,174.2"/>
<text class="t tc" x="45" y="136">stay (r = 0)</text>
<text class="ts" x="30" y="200">1.0</text>
<line class="ax" x1="492" y1="150" x2="555" y2="150"/>
<circle class="f2" cx="555" cy="150" r="5"/>
<path class="ax" d="M555,150 Q545,215 483,173"/>
<polygon class="f1" points="483,173 491.9,174.2 487.4,180.8"/>
<text class="t tc" x="552" y="136">stay (r = +2)</text>
<text class="ts" x="498" y="206">0.9</text>
<path class="ax" d="M555,150 C590,330 150,330 140,183"/>
<polygon class="f1" points="140,183 144.5,190.7 136.6,191.3"/>
<text class="ts" x="400" y="272">0.1</text>
<text class="ts" x="10" y="20">γ = 0.9.  V* = (13.74, 17.03): go in A, stay in B</text>
</svg>
<figcaption>Figure 1. A two-state MDP. Each state offers two actions (orange dots); each action has a reward and branches to next states with the probabilities on the arrows. Staying in B pays +2 per step but slips back to A 10% of the time; going from A to B costs 1 and succeeds 80% of the time. The line at the top gives the best possible value V* of A and of B, which is computed later in this note.</figcaption>
</figure>

Figure 1 is the example for most of this note. Its numbers are made up to keep the calculations short. In A the agent can *stay* (reward 0, stay in A) or *go* (pay 1, reach B with probability 0.8). In B it can *stay* (earn 2, but slip back to A with probability 0.1) or *go* back to A (reward 0). With two states you can guess the best behaviour: go to B, then stay there. With a million states you cannot guess, so we need a method that computes it.

## Policies and returns

A **policy** $$\pi(a \mid s)$$ is the agent's rule for choosing actions: $$\pi(a \mid s)$$ is the probability that it picks action $$a$$ when it is in state $$s$$. A **deterministic** policy puts probability 1 on one action, so it always does the same thing in the same state. We then write $$\pi(s)$$ for that action.

Running a policy produces a trajectory $$s_0, a_0, r_1, s_1, a_1, r_2, \dots$$. The **return** from time $$t$$ is the discounted sum of future rewards:

$$
G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k \ge 0} \gamma^k r_{t+k+1} .
$$

For example, with $$\gamma = 0.9$$ the rewards −1, 2, 2 give the return $$-1 + 0.9 \cdot 2 + 0.81 \cdot 2 = 2.42$$.

Why discount? Three reasons. First, the sum stays finite. Suppose no reward is larger in size than some number $$R_{\max}$$. The geometric series $$1 + \gamma + \gamma^2 + \dots$$ equals $$1/(1-\gamma)$$, so

$$
\lvert G_t \rvert \le \sum_{k \ge 0} \gamma^k R_{\max} = \frac{R_{\max}}{1 - \gamma} .
$$

Second, $$1/(1-\gamma)$$ tells us roughly how far ahead the agent looks, and is called the **effective horizon**. With $$\gamma = 0.9$$ it is 10 steps: a reward 10 steps away counts $$0.9^{10} \approx 0.35$$ of its size, and one 20 steps away only 0.12. With $$\gamma = 0.99$$ it is 100 steps. Third, a reward that comes sooner is preferred to the same reward later, which makes sense when the far future is uncertain. For tasks that always end (a game, one chat response) $$\gamma = 1$$ is also fine, because the sum has finitely many terms; RLHF typically scores a whole response without discounting.

The return has a one-line recursion that everything below relies on. Pull out the first term:

$$
G_t = r_{t+1} + \gamma \big( r_{t+2} + \gamma r_{t+3} + \dots \big) = r_{t+1} + \gamma G_{t+1} .
$$

## Value functions

The return is random: it depends on which actions the policy samples and where the transitions land. A policy is therefore judged by its [[Expectation|expected]] return, the average over many runs. We write $$\mathbb{E}_\pi$$ for the average over runs in which the policy $$\pi$$ chooses the actions. Two versions are useful:

$$
V^\pi(s) = \mathbb{E}_\pi \big[ G_t \mid s_t = s \big], \qquad Q^\pi(s, a) = \mathbb{E}_\pi \big[ G_t \mid s_t = s, a_t = a \big] .
$$

$$V^\pi(s)$$, the **state value**, is the average return when the agent starts in $$s$$ and follows $$\pi$$. $$Q^\pi(s, a)$$, the **action value**, is the average return when it takes $$a$$ first and follows $$\pi$$ afterwards. Each can be computed from the other:

$$
V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a), \qquad Q^\pi(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s') .
$$

The first says: the value of a state is the policy-weighted average of its action values. The second says: the value of an action is its immediate reward plus the discounted value of where it lands, averaged over landing spots. Knowing $$Q$$ is enough to choose: in each state, compare the numbers of the actions. Choosing with $$V$$ also needs $$P$$, to work out where each action leads. This is why [[Q-Learning]] learns $$Q$$.

## The Bellman equation

The value of a state equals the immediate reward plus the discounted value of the state you land in.

Take state B of Figure 1 with the action *stay* and $$\gamma = 0.9$$. The reward is 2. The agent is then in B again with probability 0.9 and in A with probability 0.1. Suppose someone tells us that, under the policy "go in A, stay in B", B is worth about 17 and A about 14. (We compute these two numbers below.) Then the value of B must be

$$
2 + 0.9 \cdot (0.9 \cdot 17 + 0.1 \cdot 14) = 2 + 0.9 \cdot 16.7 = 17.03 ,
$$

which agrees with the 17 we assumed. The value of every state has to match the values of the states it leads to in this way. That requirement is the Bellman equation.

Here is the derivation, one step per line. Start from the definition and use the return recursion:

$$
V^\pi(s) = \mathbb{E}_\pi \big[ r_{t+1} + \gamma G_{t+1} \mid s_t = s \big] .
$$

Now split the average by what happens next: which action $$a$$ is drawn from $$\pi(\cdot \mid s)$$, and which next state $$s'$$ is drawn from $$P(\cdot \mid s, a)$$. Average within each case, then weight each case by its probability (the law of total expectation). The average of $$r_{t+1}$$ for a given action is $$R(s, a)$$:

$$
V^\pi(s) = \sum_a \pi(a \mid s) \Big[ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, \mathbb{E}_\pi \big[ G_{t+1} \mid s_t = s, a_t = a, s_{t+1} = s' \big] \Big] .
$$

By the Markov property, once we know $$s_{t+1} = s'$$ the earlier $$s$$ and $$a$$ tell us nothing more about future rewards, so the inner expectation is the average return from $$s'$$ on, which is $$V^\pi(s')$$:

$$
V^\pi(s) = \sum_a \pi(a \mid s) \Big[ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s') \Big] .
$$

This is the **Bellman expectation equation**. It is one linear equation per state. With $$n$$ states ($$n = \lvert \mathcal{S} \rvert$$, the size of the set of states) we have $$n$$ equations for $$n$$ unknown values, and we can solve them. The next section does this by hand for two states.

For many states, matrix notation is shorter. Collect:

- the values in a vector $$V^\pi \in \mathbb{R}^n$$;
- the policy-averaged rewards in a vector $$R^\pi$$;
- the policy-averaged transitions in a matrix $$P^\pi$$, with $$P^\pi_{ss'} = \sum_a \pi(a \mid s) P(s' \mid s, a)$$. Row $$s$$ holds the probabilities of moving from $$s$$ to each state $$s'$$.

For the policy "go in A, stay in B" of Figure 1, with the order A, B, these are

$$
R^\pi = \begin{bmatrix} -1 \\ 2 \end{bmatrix}, \qquad P^\pi = \begin{bmatrix} 0.2 & 0.8 \\ 0.1 & 0.9 \end{bmatrix} .
$$

The $$n$$ equations become one, which we solve for $$V^\pi$$ ($$I$$ is the identity matrix):

$$
V^\pi = R^\pi + \gamma P^\pi V^\pi \quad\Longrightarrow\quad (I - \gamma P^\pi)\, V^\pi = R^\pi \quad\Longrightarrow\quad V^\pi = (I - \gamma P^\pi)^{-1} R^\pi .
$$

The inverse always exists. Every row of $$P^\pi$$ holds probabilities that sum to 1, so multiplying by $$P^\pi$$ replaces each entry of a vector by an average of its entries. An average is never larger in size than the largest entry, so $$P^\pi$$ cannot stretch any vector by more than a factor 1. Every eigenvalue of $$\gamma P^\pi$$ therefore has size at most $$\gamma < 1$$ ([[Eigenvalues and Eigenvectors]]). The eigenvalues of $$I - \gamma P^\pi$$ are 1 minus these, so none of them is zero, and a matrix without a zero eigenvalue can be inverted.

### Evaluating a policy on the two-state MDP

Take the policy "go in A, stay in B" with $$\gamma = 0.9$$. Writing $$V_A$$ and $$V_B$$ for the values of the two states, and taking rewards and probabilities from Figure 1, the Bellman equations are:

$$
V_A = -1 + 0.9\,(0.2\, V_A + 0.8\, V_B), \qquad V_B = 2 + 0.9\,(0.1\, V_A + 0.9\, V_B) .
$$

Multiply out and move the unknowns to the left. For example, $$V_A - 0.9 \cdot 0.2\, V_A = 0.82\, V_A$$ and $$V_B - 0.9 \cdot 0.9\, V_B = 0.19\, V_B$$:

$$
0.82\, V_A - 0.72\, V_B = -1, \qquad -0.09\, V_A + 0.19\, V_B = 2 .
$$

From the second, $$V_A = (0.19\, V_B - 2)/0.09$$. Put this into the first and multiply everything by 0.09. The terms are $$0.82 \cdot 0.19 = 0.1558$$, $$0.82 \cdot 2 = 1.64$$ and $$0.72 \cdot 0.09 = 0.0648$$, which gives $$0.1558\, V_B - 1.64 - 0.0648\, V_B = -0.09$$, so $$0.091\, V_B = 1.55$$ and

$$
V_B = 17.033, \qquad V_A = \frac{0.19 \cdot 17.033 - 2}{0.09} = 13.736 .
$$

Is this plausible? An agent that earned 2 per step in B forever would collect $$2/(1 - 0.9) = 20$$. Slipping back to A, where it must pay to return, pulls this down to 17.

Compare the lazy policy "stay everywhere". In A it earns nothing and never moves, so $$V_A = 0$$. In B the equation is $$V_B = 2 + 0.9\,(0.9\, V_B + 0.1 \cdot 0)$$, which gives $$V_B = 2/(1 - 0.9 \cdot 0.9) = 10.53$$. Both values are lower than before: this policy never pays the cost of leaving A, and in B it eventually slips into A and stays there.

## Optimal values and the Bellman optimality equation

A policy $$\pi$$ is at least as good as another policy $$\pi'$$ if $$V^\pi(s) \ge V^{\pi'}(s)$$ in *every* state. An MDP with finitely many states and actions always has an optimal policy $$\pi^*$$ that is best in every state at once. At least one optimal policy is deterministic, because mixing a best action with worse ones can only lower the average. Its values are written $$V^*$$ and $$Q^*$$.

The optimal agent picks the best action instead of averaging over a policy, so the average over $$a$$ in the Bellman equation becomes a maximum:

$$
V^*(s) = \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^*(s') \Big], \qquad Q^*(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} Q^*(s', a') .
$$

Once $$Q^*$$ is known, acting optimally means to take the action with the largest value: $$\pi^*(s) = \arg\max_a Q^*(s, a)$$, where $$\arg\max_a$$ means "the action $$a$$ that gives the maximum". Many RL methods therefore try to estimate $$Q^*$$. Because of the max, the equations are no longer linear, so we cannot solve them with a matrix inverse. Instead we start with a guess and improve it step by step.

## Value iteration

Turn the optimality equation into an update. Start from any values $$V_0$$ (say all zeros). Then compute new values for all states from the old ones, and repeat. One such pass over all states is called a **sweep**, and $$V_k$$ are the values after $$k$$ sweeps:

$$
V_{k+1}(s) = \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\, V_k(s') \Big] .
$$

For short we write $$V_{k+1} = \mathcal{T} V_k$$. Here $$\mathcal{T}$$, the **Bellman optimality operator**, stands for "do one sweep". After $$k$$ sweeps, $$V_k(s)$$ is the best expected return achievable in $$k$$ steps (plus a discounted $$V_0$$ at the end), so information about rewards spreads outward from where they occur, one step per sweep.

### Three sweeps on a 2×2 gridworld

Four cells: A (top left), B (top right), C (bottom left) and the goal G (bottom right). Actions are up, down, left, right. A move succeeds with probability 0.8; otherwise the agent stays where it is (slippery floor). Entering G pays +1 and ends the episode (one run from start to end). Nothing can be earned after that, so $$V(G) = 0$$; every other reward is 0; $$\gamma = 0.9$$.

B and C are both one move away from G, so they have the same value, and their best move is into G. With probability 0.8 that earns 1 and the episode ends; with probability 0.2 the agent is still in B, which is worth $$0.9\, V(B)$$. A's best move is toward B (or C), which leads to B with probability 0.8 and leaves the agent in A with probability 0.2. The two updates are:

$$
V_{k+1}(B) = 0.8 \cdot 1 + 0.2 \cdot 0.9\, V_k(B), \qquad V_{k+1}(A) = 0.8 \cdot 0.9\, V_k(B) + 0.2 \cdot 0.9\, V_k(A) .
$$

The table lists the values after each sweep, starting from zeros. Each sweep uses only values from the row above. The factors 0.18 and 0.72 are $$0.2 \cdot 0.9$$ and $$0.8 \cdot 0.9$$.

| sweep | V(A) | V(B) = V(C) | how it was computed |
|---|---|---|---|
| 0 | 0 | 0 | start |
| 1 | 0 | 0.800 | B: 0.8 · 1 + 0.18 · 0; A sees only zeros |
| 2 | 0.576 | 0.944 | B: 0.8 + 0.18 · 0.8; A: 0.72 · 0.8 + 0.18 · 0 |
| 3 | 0.783 | 0.970 | B: 0.8 + 0.18 · 0.944; A: 0.72 · 0.944 + 0.18 · 0.576 |
| ∞ | 0.857 | 0.976 | fixed point: B = 0.8/0.82, A = 0.72 B / 0.82 |

The last row holds the values that no longer change. For B, $$V = 0.8 + 0.18\, V$$ gives $$0.82\, V = 0.8$$; for A, $$V = 0.72\, V(B) + 0.18\, V$$ gives $$0.82\, V = 0.72\, V(B)$$.

After sweep 1 only the cells next to the goal have a nonzero value; after sweep 2 A has one too. Later sweeps change the numbers less and less. The error of B shrinks by the factor 0.18 per sweep: 0.976, 0.176, 0.032, 0.006. From sweep 2 on, choosing in each cell the action with the largest value already gives the optimal policy, although the values are still changing. Policy iteration, explained below, makes use of this.

## Why value iteration converges

Value iteration starts from values that are simply made up, such as all zeros. Why does repeating the update repair them?

Suppose every starting value is wrong by at most 10, and $$\gamma = 0.9$$. One sweep computes each new value from two parts:

1. the reward, which is known exactly and adds no error;
2. $$\gamma$$ times an average of the old values. An average of errors is never larger than the largest error, so it is off by at most 10, and multiplying by 0.9 leaves at most 9.

Choosing the best action does not make this worse: if no action's value is off by more than 9, then the largest of these values is not off by more than 9 either. So after one sweep every value is wrong by at most 9, after two by at most 8.1, and so on toward 0.

To write this as a formula, measure the gap between two value vectors by the largest difference in any state. The max norm $$\lVert V \rVert_\infty = \max_s \lvert V(s) \rvert$$ is the size of the largest entry of a vector, so this gap is $$\lVert V - U \rVert_\infty$$. Between $$(0, 0)$$ and $$(13.74, 17.03)$$ it is 17.03. For any two value vectors $$V$$ and $$U$$:

$$
\lVert \mathcal{T} V - \mathcal{T} U \rVert_\infty \le \gamma\, \lVert V - U \rVert_\infty .
$$

An update that shrinks every gap by a fixed factor below 1 is called a **contraction**.

<details class="nb-more" markdown="1">
<summary markdown="span">Proof: why one sweep shrinks the gap</summary>

Take one state $$s$$. Write $$f(a) = R(s,a) + \gamma \sum_{s'} P(s' \mid s,a) V(s')$$ and $$g(a)$$ the same with $$U$$. These are the values of action $$a$$ computed from $$V$$ and from $$U$$. If each action's value changes by some amount, the maximum cannot change by more than the largest of these amounts: $$\lvert \max_a f(a) - \max_a g(a) \rvert \le \max_a \lvert f(a) - g(a) \rvert$$. The rewards cancel in $$f - g$$:

$$
\lvert (\mathcal{T}V)(s) - (\mathcal{T}U)(s) \rvert \le \max_a \Big\lvert \gamma \sum_{s'} P(s' \mid s, a) \big( V(s') - U(s') \big) \Big\rvert
$$

$$
\le \gamma \max_a \sum_{s'} P(s' \mid s, a)\, \lvert V(s') - U(s') \rvert
$$

$$
\le \gamma \max_a \sum_{s'} P(s' \mid s, a)\, \lVert V - U \rVert_\infty = \gamma\, \lVert V - U \rVert_\infty .
$$

The last step uses that the probabilities sum to 1: an average of numbers is no bigger than their maximum. Taking the max over $$s$$ on the left gives the claim.

</details>

A fixed point of $$\mathcal{T}$$ is a value vector that a sweep leaves unchanged. The true values $$V^*$$ are one, because they satisfy the optimality equation. The Banach fixed-point theorem says that a contraction has exactly one fixed point, and that repeating the update from any start comes ever closer to it. So value iteration always converges to $$V^*$$.

The speed follows as in the example. Apply the inequality $$k$$ times with $$U = V^*$$ (so $$\mathcal{T}U = U$$):

$$
\lVert V_k - V^* \rVert_\infty \le \gamma^k \lVert V_0 - V^* \rVert_\infty .
$$

To be sure that the error has fallen to 1% of its initial size, we need $$\gamma^k \le 0.01$$. With $$\gamma = 0.9$$ this means $$k \ge \ln 0.01 / \ln 0.9 = 43.7$$, so 44 sweeps; with $$\gamma = 0.99$$ it means $$k \ge 458.2$$, so 459 sweeps. The closer $$\gamma$$ is to 1, the farther the agent looks ahead and the more sweeps it takes. The same argument works without the max. Repeating the Bellman *expectation* equation as an update, which averages over the policy's actions, converges to $$V^\pi$$, which is how policies are evaluated when $$n$$ is too large for a matrix inverse.

Figure 2 runs value iteration to the end, on a gridworld large enough to watch the values spread and on the two-state MDP of Figure 1.

<figure class="nb-fig">
<img src="/assets/img/notebook/markov-decision-processes-value-iteration.png" alt="Three panels. a: a 5 by 7 gridworld with walls, a +1 goal and a −1 pit on the right edge, coloured by the value after 4 sweeps of value iteration; only nine cells near the goal are nonzero, with greedy arrows pointing toward the goal. b: the same grid after convergence, every cell coloured from 0.30 to 0.98 with arrows forming paths to the goal that avoid the pit; the bottom-left cell is worth 0.34. c: max-norm error against sweep number on a log scale for the two-state MDP: straight lines for gamma 0.9 and 0.99 lying on their dashed contraction bounds, with circles where the error reaches 1 percent at sweeps 44 and 458, and a grey gridworld curve that drops much faster." loading="lazy">
<figcaption>Figure 2. Value iteration from start to finish. (a) A gridworld with walls (dark grey), a goal (+1) and a pit (−1). After 4 sweeps, value has spread only to the cells within four moves of the goal; arrows show the greedy action, the one with the largest value. (b) The final values and the optimal policy, which walks around the pit. (c) The error on the two-state MDP of Figure 1 shrinks by the factor γ per sweep (dashed: the bound); the gridworld (grey) is faster because its episodes end. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Figure drawn for this notebook (computed).</span></figcaption>
</figure>

## Policy iteration

Value iteration does two jobs in every sweep: it updates the values and it picks the best action. **Policy iteration** does them one after the other:

1. **Evaluate**: compute $$V^\pi$$ exactly (solve the linear system, or repeat the Bellman expectation update).
2. **Improve**: in every state switch to the action with the largest value under it, $$\pi'(s) = \arg\max_a Q^\pi(s, a)$$ with $$Q^\pi(s,a) = R(s,a) + \gamma \sum_{s'} P(s' \mid s,a) V^\pi(s')$$.
3. Repeat until the policy stops changing.

Why does improvement never hurt? The new action $$\pi'(s)$$ was chosen as the best one, so $$Q^\pi(s, \pi'(s)) \ge Q^\pi(s, \pi(s)) = V^\pi(s)$$ in every state: taking $$\pi'$$ for one step and then $$\pi$$ is at least as good as $$\pi$$. Applying this argument at every later step as well (the **policy improvement theorem**) gives $$V^{\pi'} \ge V^\pi$$ everywhere. If nothing changes, $$V^\pi$$ satisfies the optimality equation, so $$\pi$$ is optimal. The loop always stops. There are only $$\lvert \mathcal{A} \rvert^{\lvert \mathcal{S} \rvert}$$ deterministic policies, in Figure 1 $$2^2 = 4$$, and none can come back, because each new one is better than the last in at least one state and worse in none.

On the two-state MDP, start from the lazy policy "stay, stay". Its values, computed above, are $$V = (0, 10.53)$$ for A and B:

- In A: $$Q(A, \text{go}) = -1 + 0.9\,(0.2 \cdot 0 + 0.8 \cdot 10.53) = 6.58 > Q(A, \text{stay}) = 0$$, so switch to *go*.
- In B: $$Q(B, \text{stay}) = 2 + 0.9\,(0.9 \cdot 10.53) = 10.53 > Q(B, \text{go}) = 0$$, so keep *stay*.

Evaluating "go, stay" gives $$V = (13.74, 17.03)$$, as computed above. Improving again: $$Q(A, \text{stay}) = 0.9 \cdot 13.736 = 12.36 < 13.74$$ and $$Q(B, \text{go}) = 12.36 < 17.03$$, so nothing changes and "go in A, stay in B" is optimal after two rounds. Value iteration from zeros gives $$(0, 2)$$ after one sweep. The second sweep gives $$-1 + 0.9 \cdot 0.8 \cdot 2 = 0.44$$ for A and $$2 + 0.9 \cdot 0.9 \cdot 2 = 3.62$$ for B, and the third $$(1.69, 4.97)$$. That is still far from $$(13.74, 17.03)$$, because with $$\gamma = 0.9$$ the error here shrinks by only about 10% per sweep.

## When the model is unknown

Value and policy iteration are **planning**: they need $$P$$ and $$R$$ written down, and they sweep over every state. In many problems neither is possible. Nobody can write down the transition probabilities of an Atari video game or of a conversation with a person, and the board game Go has far too many states to visit them all.

Reinforcement learning keeps the Bellman equations but replaces the sums over $$s'$$ by **samples** from experience, and the table with one value per state by a function that computes the value from the state, such as a neural network ([[Neural Networks]]). Two families follow:

- **Value-based**: estimate $$Q^*$$ from sampled transitions and act greedily. [[Q-Learning]] turns the Bellman optimality equation into an update that uses one random transition at a time; DQN (deep Q-network) is its version with a neural network.
- **Policy-based**: write the policy itself as a function $$\pi_\theta$$ with adjustable numbers $$\theta$$, such as the weights of a neural network. Then change $$\theta$$ in the direction that raises the expected return $$V^{\pi_\theta}$$, estimated from sampled runs. The methods in [[Policy Gradients]], named REINFORCE, actor–critic and PPO, do this. [[RLHF and DPO|RLHF]] uses them to fine-tune language models. There the state is the text so far, the action is the next token, transitions are deterministic (append the token), and the reward arrives at the end of the response.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A state has a single action that pays reward 3 and always returns to the same state. With $$\gamma = 0.8$$, what is its value?</summary>

The Bellman equation reads $$V = 3 + 0.8\, V$$, so $$0.2\, V = 3$$ and $$V = 15$$. The same follows from the geometric series $$3/(1 - 0.8)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An agent plays a ball game and observes only the current video frame. Why may this observation not be a Markov state, and what is a standard fix?</summary>

A single frame shows where the ball is but not where it is going: the velocity is missing, so the past still carries information about the future. Using the last few frames together as the state shows how the ball moved, so the velocity can be worked out and the state is Markov again. In general, the history of observations can serve as the state.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With $$\gamma = 0.95$$ and rewards bounded by $$\lvert r \rvert \le 1$$, what is the effective horizon, and how large can a return be?</summary>

The effective horizon is $$1/(1 - \gamma) = 20$$ steps, and the geometric series bounds the return by $$\lvert G_t \rvert \le 1/(1 - 0.95) = 20$$ (see [Policies and returns](#policies-and-returns)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Must you run value iteration until the values have converged before the greedy policy is optimal?</summary>

No. The greedy policy often becomes optimal long before the values settle: in the 2×2 gridworld the action with the largest value is already the right one from sweep 2 on, while the values keep changing. Policy iteration makes use of this and stops when the policy stops changing.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why do methods that learn without a model of the environment usually estimate $$Q^*(s, a)$$ rather than $$V^*(s)$$?</summary>

To act greedily from $$V^*$$ you must look one step ahead, $$\max_a [R(s,a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s')]$$, which needs the transition probabilities. With $$Q^*$$ the best action is simply $$\arg\max_a Q^*(s, a)$$, with no model required.

</details>

## Learn more

- [Sutton & Barto, Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html): ch. 3 (Finite MDPs) and ch. 4 (Dynamic Programming).
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): the opening lectures on MDPs, policy evaluation and planning.
- [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf): the reinforcement learning and control notes (MDPs, value and policy iteration).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Value iteration computed end to end.

(a) A 5×7 gridworld with walls (dark grey), a goal worth +1 and a pit worth −1, both ending the episode. As in the 2×2 example, a move succeeds with probability 0.8 and otherwise leaves the agent in place; γ = 0.9. After 4 sweeps from V₀ = 0 only the 9 cells within four moves of the goal have a nonzero value; the arrows show the greedy action there.

(b) The converged V\* and the optimal policy. Cells next to the pit route around it, and the bottom-left cell is worth 0.34. The greedy policy stops changing after 9 sweeps, while the values keep being refined.

(c) The max-norm error on the two-state MDP of Figure 1. It lies on the contraction bound γᵏ‖V₀ − V\*‖∞ (dashed) and reaches 1% of its initial value after 44 sweeps for γ = 0.9 and 458 for γ = 0.99. (The guarantee computed in the text is 459; the actual error is slightly below the bound.) The gridworld (grey) gets there in 16 sweeps because its episodes end: the bound is the worst case, met by tasks that go on forever.

</div>
