---
title: World Models
updated: 2027-01-02
order: 4
tags: [reinforcement-learning, generative-models, planning]
aliases: [World Model, Model-Based Reinforcement Learning, Dreamer, MuZero]
---
> **Why it matters.** Before crossing a street you imagine what will happen if you go now. A world model gives a machine the same ability: it predicts what follows from an action, so the agent can make its mistakes in imagination, where they cost nothing. The same words now also describe video generators and the hidden states of language models, so always ask what a given system really predicts.

**Builds on:** [[Markov Decision Processes]] · [[Policy Gradients]] · [[Autoencoders and VAEs]]<br>**Leads to:** [[Reinforcement Learning for Reasoning]] · [[LLM Agents and Tool Use]] · [[Diffusion Models]]
{: .nb-path}

## One idea, several meanings
In its oldest sense, a **world model** is a learned answer to "if I am here and do this, what comes next?":

$$
\hat p(s_{t+1}, r_t \mid s_t, a_t) .
$$

Here $$s_t$$ is the state at step $$t$$, $$a_t$$ the action taken there and $$r_t$$ the reward for it (written $$r_{t+1}$$ in the earlier notes). The formula is the probability of each possible next state and reward, given the state and the action. The hat on $$p$$ says that the model has learned these probabilities, so they may be wrong. The **action** makes the difference. A video predictor knows what *usually happens next*. A world model must know what happens *because of what you do*, which is a question of cause, not of correlation ([[Causal Inference]]).

The difference shows up in practice. A model trained on motorway videos was asked to "slow down". It slowed, but it also made the traffic ahead stand still (Alonso et al., 2024). In the training data drivers brake when traffic brakes, so the model learned that the two go together, not which one causes the other.

Today the name covers quite different systems. They can be separated by **what each one is trained to predict**. The names in the table are explained in the sections below.

| Family | Predicts | Examples | Good for |
|---|---|---|---|
| Compact state | A small state from which the image can be rebuilt | Dreamer | Practising in imagination |
| Only what decisions need | Reward, value and policy | MuZero | Search and planning |
| Representation | An *encoding* of the future | V-JEPA 2 | Planning towards a goal image |
| Interactive video | The next frames | Genie, GameNGen | Environments one can look at |
| Implicit | Only the next token | Language models | Studied, rarely used directly |

## Two ways to use a model
[[Q-Learning]] and [[Policy Gradients]] are **model-free**: they learn what to do directly from experience. **Model-based** methods learn how the world responds first, and then use that model in one of two ways.

- **To practise.** Train an ordinary policy on imagined experience.
- **To plan.** Imagine many action sequences, execute the first action of the best one, see what really happens, and plan again. This loop is called **model-predictive control**.

The main reason to do this is to save data, because imagined steps need no real trials. PETS, a planning method, matched two model-free algorithms on a simulated running robot, using 8 times fewer real steps than one of them and 125 times fewer than the other (Chua et al., 2018). In return there is one more network to train, more computation, and a new way to fail: the model can be wrong.

*By hand.* An agent at position 0 wants to be at 3 after three steps. At each step it may choose $$-1$$, 0 or $$+1$$. In truth, the action $$+1$$ moves it by 1, but its model wrongly believes 0.9.

- First plan: in the model, three times $$+1$$ ends at $$3 \cdot 0.9 = 2.7$$, closer to 3 than any other plan. The agent takes one step and really arrives at 1.
- Second plan: it sees that it is at 1. With two steps left, twice $$+1$$ ends at $$1 + 2 \cdot 0.9 = 2.8$$, again the closest. It takes one step and arrives at 2.
- Third plan: one more $$+1$$ is predicted to end at 2.9, the closest. It arrives at 3.

Every prediction was wrong, but the model still **ranked the actions correctly**. Because the agent looked at its real position after every step, the error of one step was not carried into the next plan.

## How model errors grow
**Small errors grow.** Each prediction starts from the previous one, so an early error is carried along. In some worlds it also gets larger on the way: two balls that start almost at the same place can be far apart after a few bounces.

Suppose the model makes a new error of 0.01 at every step, and the world stretches every existing error by a factor of 1.2. After one step the error is 0.01. After two it is $$1.2 \cdot 0.01 + 0.01 = 0.022$$. After three it is $$1.2 \cdot 0.022 + 0.01 = 0.036$$.

In general, if every step adds an error of at most $$\epsilon$$ and stretches the existing error by at most a factor $$L$$, the error after $$H$$ steps is at most the sum below. The newest error counts once, the one before it has been stretched once, and the first one $$H - 1$$ times:

$$
\epsilon\,(1 + L + L^2 + \dots + L^{H-1}) .
$$

Here is this bound for $$\epsilon = 0.01$$:

| World | After 10 steps | After 30 steps |
|---|---|---|
| $$L = 1$$, errors are only carried along | 0.10 | 0.30 |
| $$L = 1.2$$, an unstable world (errors are stretched) | 0.26 | 11.8 |

The model makes the same one-step error in both rows. After 30 steps the error is 0.30 in one world and 11.8 in the other. How far ahead you can plan therefore depends on the world as well as on the model.

There is a second problem. The model was trained on real states, but when it predicts many steps ahead its input is its own slightly wrong output. Such inputs look unlike its training data (a [[Distribution Shift]]), so it makes larger errors on them.

**The planner finds the errors.** The planner is the part of the agent that compares imagined plans. It searches for plans with a high *predicted* reward, and a prediction can be high only because the model is wrong there. Suppose 100 plans are all truly worth 10, and the model scores each with a random error of standard deviation 2. For normally distributed errors, the largest of 100 is on average 2.5 standard deviations, here $$2.5 \cdot 2 = 5$$, so the winning plan looks worth about 15. Searching through more plans does not find a better one, because all are worth 10. It only finds a larger error. This is called **model exploitation**. It resembles [[Reinforcement Learning for Reasoning|reward hacking]], where an agent earns a high score without doing what the score was meant to measure.

Ha and Schmidhuber (2018) showed this in an experiment. They trained a model to predict a video game in which monsters shoot fireballs at the player. Then they trained an agent to dodge the fireballs entirely inside this model, which they call the "dream", and moved it to the real game. A setting called **temperature** controls how random the dream is. In a nearly predictable dream (temperature 0.10) the agent scored 2086 inside the dream and 193 in the real game, no better than acting at random (210). It had found movements that made the imagined monsters never shoot. In a more random dream such a trick does not work reliably. At temperature 1.15 the real score rose to 1092. At 1.30 the dream was so noisy that it was a poor training ground, and the real score fell to 753 (Figure 1).

<figure class="nb-fig">
<svg viewBox="0 0 560 310" width="560" role="img" aria-label="Line chart of mean score against the temperature of the dream. Inside the dream the score falls from 2086 at temperature 0.10 to 732 at 1.30. In the real game it rises from 193, about the level of a random policy (210), to a peak of 1092 at 1.15, then drops to 753.">
<line class="ax" x1="60" y1="240" x2="470" y2="240"/>
<line class="ax" x1="60" y1="240" x2="60" y2="30"/>
<line class="grid" x1="60" y1="240.0" x2="470" y2="240.0"/><text class="ts" text-anchor="end" x="54" y="244.0">0</text>
<line class="grid" x1="60" y1="194.5" x2="470" y2="194.5"/><text class="ts" text-anchor="end" x="54" y="198.5">500</text>
<line class="grid" x1="60" y1="149.1" x2="470" y2="149.1"/><text class="ts" text-anchor="end" x="54" y="153.1">1000</text>
<line class="grid" x1="60" y1="103.6" x2="470" y2="103.6"/><text class="ts" text-anchor="end" x="54" y="107.6">1500</text>
<line class="grid" x1="60" y1="58.2" x2="470" y2="58.2"/><text class="ts" text-anchor="end" x="54" y="62.2">2000</text>
<line class="cm dash" x1="60" y1="220.9" x2="470" y2="220.9"/>
<path class="c2 thick" d="M100,50.4 L185,52.7 L270,135.9 L355,156.5 L440,173.5"/>
<circle class="f2" cx="100" cy="50.4" r="4.5"/>
<circle class="f2" cx="185" cy="52.7" r="4.5"/>
<circle class="f2" cx="270" cy="135.9" r="4.5"/>
<circle class="f2" cx="355" cy="156.5" r="4.5"/>
<circle class="f2" cx="440" cy="173.5" r="4.5"/>
<path class="c1 thick" d="M100,222.5 L185,222.2 L270,161.1 L355,140.7 L440,171.5"/>
<circle class="f1" cx="100" cy="222.5" r="4.5"/>
<circle class="f1" cx="185" cy="222.2" r="4.5"/>
<circle class="f1" cx="270" cy="161.1" r="4.5"/>
<circle class="f1" cx="355" cy="140.7" r="4.5"/>
<circle class="f1" cx="440" cy="171.5" r="4.5"/>
<text class="ts tc" x="100" y="256">0.10</text>
<text class="ts tc" x="185" y="256">0.50</text>
<text class="ts tc" x="270" y="256">1.00</text>
<text class="ts tc" x="355" y="256">1.15</text>
<text class="ts tc" x="440" y="256">1.30</text>
<text class="t tc" x="265" y="280">temperature of the dream (more random to the right)</text>
<text class="t tc" x="14" y="135" transform="rotate(-90 14 135)">mean score</text>
<text class="t" x="196" y="44.7">score inside the dream</text>
<text class="t" x="285" y="206">score in the real game</text>
<text class="ts" x="476" y="224.9">random policy</text></svg>
<figcaption>Figure 1. The same agents scored inside the learned dream and in the real game. A predictable dream gets exploited: the imagined score is high and the real score is at the level of chance. Single episodes vary a lot around these means.
<span class="nb-credit">Data: Ha and Schmidhuber (2018), <a href="https://worldmodels.github.io/">World Models</a>, results table of the VizDoom experiment. CC BY 4.0. Figure drawn for this notebook.</span></figcaption>
</figure>

Three remedies are common:

- **Imagine briefly, from real states.** Start from states the agent really visited and run only a few steps (Janner et al., 2019). Errors then have little time to grow. The reward that would come after these steps is replaced by a learned value estimate.
- **Ask several models.** Networks trained separately give similar predictions where there were many training data, and different ones where data are scarce. Their disagreement is a warning, and plans that trigger it can be penalized ([[Calibration and Uncertainty]]).
- **Keep collecting real data** with the current policy, so that the model is accurate where the agent now goes.

## Dreamer
Predicting every pixel of every future image is slow, and most pixels show things that do not matter for the task, such as leaves and clouds. The Dreamer family (Hafner et al., 2020, 2023) compresses each image into a small **latent state**, a short list of learned numbers, and predicts the next latent state instead of the next image. The state has two parts, each with its own reason.

- **A memory without chance**, $$h_t$$. A fact such as "I picked up the key 50 steps ago" must survive for a long time. If random noise were added at each of the 50 steps, the fact would be lost, so this part is computed without randomness.
- **A random part**, $$z_t$$. Suppose a ball will bounce to $$-1$$ or $$+1$$ with equal chance. A model without chance, trained with squared error, predicts the average, 0, the one place the ball never goes. A random part lets it commit to one possible future at a time.

Training runs on real recordings. At every real step the model does two things:

1. It *guesses* $$z_t$$ from memory, before seeing the image.
2. It *corrects* the guess with the image.

Training has two goals. The corrected state should be good enough to rebuild the image and the reward, and the guess should come close to the correction.

When the guesses are good, the images are no longer needed, because the guess can stand in for the corrected state. From one real state, the model can run on its own guesses. The policy practises on those imagined trajectories, only 16 steps long. A learned value function estimates the reward that would come after that (Figure 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/world-models-rssm.png" alt="Two diagrams of a world model over three time steps. Left, training: images x are encoded into a grid of codes z and decoded back into images, while a memory h links the steps and receives the action. Right, imagination: only the first image is encoded; later codes are predicted from h, and each state outputs a reward r, a value v and an action a that is fed to the next step." width="680" loading="lazy">
<figcaption>Figure 2. DreamerV3. Left: learning the model from real sequences. The small grids are the random part z, and because the image must be rebuilt from them, they have to contain information about it. Right: learning to act. Only the first image is real; after that the model uses its own guesses as input, and each state gives a reward r, a value v and an action a.
<span class="nb-credit">Source: Hafner et al. (2023), <a href="https://arxiv.org/abs/2301.04104">Mastering Diverse Domains through World Models</a>, Fig. 3 (panels a and b placed side by side). CC BY 4.0.</span></figcaption>
</figure>

DreamerV3, the third version, was run on more than 150 tasks without changing its settings from task to task. In the video game Minecraft it learned to collect diamonds, which takes a long chain of steps, without seeing any human play. Dreamer 4 (2025) tried something harder: learn only from 2,541 recorded hours of human play, with **no practice in the game**. An agent that practised inside the model did better than one that only imitated the recordings. Still, it found a diamond in just 0.7% of one-hour episodes.

## What should a model predict?
Dreamer is trained to rebuild the image. Two other approaches leave this out, because much of an image does not matter for acting.

**Only what matters for decisions.** MuZero (Schrittwieser et al., 2020) never rebuilds the board or the screen. For each imagined action it predicts three things: the reward, the value of the position, and the likely next move. A search over these predictions chooses the move. At the board games Go, chess and shogi it played as well as AlphaZero, an earlier program that is given the rules; MuZero is not.

An example shows what is saved. Imagine a corridor with 10 positions and a screen on the wall showing one of 1,000 random pictures. A model that predicts pixels must tell $$10 \cdot 1{,}000 = 10{,}000$$ situations apart. If the reward depends only on the position, a model of the reward needs only 10. The drawback is that the model knows little beyond its task. On policies unlike the one it was trained with, MuZero's value predictions were poor (He et al., 2023).

**Only the representation.** A **joint-embedding predictive architecture** (JEPA), proposed by LeCun in 2022, turns the present image and the future image each into a list of numbers, an encoding, and predicts the *encoding* of the future from that of the present. Detail that nobody can predict may simply be left out, and no reward is needed, so it can learn from any video. The danger is **collapse**: if everything gets the same encoding, prediction is perfect and useless. Training therefore needs a safeguard. A common one is to compute the target encoding with a second copy of the encoder that changes only slowly ([[Self-Supervised Learning]]).

V-JEPA 2 (Assran et al., 2025) is a JEPA for video that was used to control a robot arm. It learned to encode from over a million hours of video without actions, then learned the effect of actions from under 62 hours of robot data. To act, it encodes a photo of the goal and searches for actions whose predicted encoding comes close to it. In labs it had never seen, it grasped a cup in 65% of attempts, but a box in only 25%.

Which approach is best is still open, and it depends on the task. Rebuilding the image gives the model something to learn from when rewards are rare or the task is not yet known. If rewards come often and most of the image is distracting background, it can be skipped.

## Video generators you can act in
Another approach starts from a model that generates video and adds actions. An ordinary video model makes all frames of a clip together. An interactive one must produce the next frame from the past and the button just pressed, in a fraction of a second, for a long time. Three difficulties follow.

**Internet video has no action labels.** A game video shows that the character jumped, but not which button was pressed. Genie (Bruce et al., 2024) worked out such labels by itself from 30,000 hours of videos of 2D games. One network must describe the change between frames with one of only 8 codes, and another must rebuild the next frame from the past and that code. With only 8 codes there is no room to describe the picture itself, so each code comes to stand for a kind of change, such as "move right" or "jump".

**The picture drifts.** GameNGen (Valevski et al., 2024) simulates the game DOOM at 20 frames per second. Each new frame is made from the frames the model has just generated. If it is trained only on real past frames, the picture falls apart after 20 to 30 steps, because errors grow from step to step as described above. The remedy is to add noise to the past frames during training, so that the model learns to *repair* an imperfect past instead of trusting it (Figure 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/world-models-drift.jpg" alt="Two rows of five game frames showing a corridor seen by a player who stands still. In the top row the picture breaks up from the third frame on and ends as a chaos of coloured blocks. In the bottom row all five frames stay sharp and almost identical." width="680" loading="lazy">
<figcaption>Figure 3. Drift in GameNGen, every 10th frame while the player stands still. Top: trained only on a clean past. Bottom: trained with noise added to the past.
<span class="nb-credit">Source: Valevski et al. (2024), <a href="https://arxiv.org/abs/2408.14837">Diffusion Models Are Real-Time Game Engines</a>, Fig. 4. CC BY 4.0.</span></figcaption>
</figure>

**Memory is short.** GameNGen sees a little over 3 seconds of the past. The ammunition count stays correct because it is shown on the screen in every frame. What is behind the player is in no recent frame, so it may have changed when the player turns around. Genie 3 (2025), a later model, was reported to remember what it had shown for about one minute.

## Is it a real understanding of the world?
**Good prediction is not proof.** Vafa et al. (2025) trained a transformer to predict planet orbits, which it did very well. Then they trained it a little further to output the *force* on each planet. By Newton's law of gravity this force points to the Sun. The model's forces did not, and they matched no law of gravity (Figure 4). It had learned to continue orbits without learning the law that causes them.

<figure class="nb-fig">
<img src="/assets/img/notebook/world-models-orbit.png" alt="Left: the orbit of the Earth with true force arrows, all pointing to the Sun. Middle: the same orbit with predicted arrows pointing in many directions, few of them towards the Sun. Right: two formulas, Newton’s law, F proportional to m1 m2 over r squared, and the law recovered from the transformer, a complicated expression with nested sines." width="680" loading="lazy">
<figcaption>Figure 4. Good predictions, wrong law. The true forces (left) all point to the Sun; the predicted ones (middle) do not, and the formula fitted to them (right) is nonsense.
<span class="nb-credit">Source: Vafa et al. (2025), <a href="https://arxiv.org/abs/2507.06952">What Has a Foundation Model Found?</a>, Fig. 1 (cropped to the Earth panels). CC BY 4.0.</span></figcaption>
</figure>

**Language models give a mixed answer.** A transformer trained only on lists of moves in the board game Othello turned out to hold the state of the board in its hidden states, although nobody had shown it a board. It also used this information: when the researchers changed a square in the hidden states, the model chose moves that fit the changed board (Li et al., 2023). Another model was trained on lists of turns taken by taxis in New York. Almost every turn it proposed existed on the real map. But when it was forced to take a random detour at just 1% of the steps, the share of valid routes fell from 99% to 69% (Vafa et al., 2024), so it did not have a correct map inside. A model can know *part* of the true state and use shortcuts for the rest. Therefore test which questions it answers correctly, and whether it still does when the situation changes.

**Realistic pictures can show wrong physics.** For the benchmark Physics-IQ, Motamed et al. (2025) filmed real experiments and asked video models to continue the clips. The score measures how closely the continuation matches the real film. Two films of the same experiment also differ a little, so a continuation as close as a second real film gets 100%. The best of eight models reached 29.5%, and models whose videos looked more realistic did not score higher. Newer models may do better, but a realistic video is still no proof of correct physics.

Four tests for a new world model:

1. **Baseline.** Are its predictions closer to the truth than the trivial prediction "nothing changes"? Look at the error over many steps, not just one.
2. **Action swap.** Same start, different action. Do the right things change, and *only* those?
3. **Memory.** Look away, look back. Is the cup still there?
4. **Closed loop.** Does an agent that uses it do better in the *real* environment?

The fourth test matters most, because it measures what the model is for. In one robot task, an agent without a world model succeeded in 50% of the trials. With a video model of 14 billion parameters it reached 58%. With a much smaller one of 1.5 billion parameters, trained further on data with actions, it reached 61% (Zhang et al., 2025).

**In practice:** if you have a fast and accurate simulator, use it, because a learned model only adds error. A learned model pays off when real trials are slow, costly or dangerous. In that case collect data with many different *actions*, including bad ones. The model can only predict the effect of actions like those it has seen: a model that has only watched experts has never seen a cup being dropped.

## Check yourself
<details class="nb-check" markdown="1">
<summary markdown="span">With $$\epsilon = 0.02$$ and $$L = 1$$, what is the error bound after 25 steps? What if $$L = 1.1$$?</summary>

For $$L = 1$$ the sum $$1 + L + \dots + L^{24}$$ has 25 terms equal to 1: $$0.02 \times 25 = 0.5$$. For $$L = 1.1$$ it is a geometric sum, $$(1.1^{25} - 1)/(1.1 - 1) = 98.3$$, so the bound is $$0.02 \times 98.3 = 1.97$$, about four times larger. Halving the one-step error to 0.01 would only bring this down to 0.98, still about twice the bound for $$L = 1$$.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">A model predicts the next frame of dashcam videos very well. Can a car plan with it?</summary>

Not as it is. It does not take steering or braking as input, so it cannot say what another action would cause. Adding those inputs may not be enough: in human driving, braking and traffic jams occur together, so the model may learn that braking *creates* the jam. Swap the action from the same start to test it, and collect data with varied actions.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">An agent earns 900 points in its world model and 120 in the real game. What happened, and what do you try?</summary>

Model exploitation: the policy found situations in which the model predicts more reward than the real game gives. Imagine for fewer steps and start from real states, penalize disagreement between several models, make the dream more random, and collect real data with the current policy.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">MuZero plays Go brilliantly with its model. Could the same model tell you how many stones will be on the board in 10 moves?</summary>

There is no reason to expect it. It was trained only to predict reward, value and policy, so the number of stones is kept only if it helps with those. If future questions are unknown, a model that rebuilds the observation is a safer choice.
</details>

## Learn more
- Ha and Schmidhuber (2018), [World Models](https://worldmodels.github.io/) — start here: an interactive article where you can turn the temperature yourself.
- [Stanford CS224R](https://cs224r.stanford.edu/), [slides on model-based RL](https://cs224r.stanford.edu/slides/11_cs224r_mbrl_2026.pdf) (2026), and [Berkeley CS 185/285](https://rail.eecs.berkeley.edu/deeprlcourse/) — the two uses of a model, with the mathematics.
- Huang (2025), [Towards Video World Models](https://www.xunhuang.me/blogs/world_model.html) — a clear blog post on what video generators still lack.
- Xing et al. (2025), [Critique of World Model](https://arxiv.org/abs/2507.05169) — a well-argued view of what a world model should be for.
- Learning and planning with a model: [PETS](https://arxiv.org/abs/1805.12114), [short rollouts](https://arxiv.org/abs/1906.08253), [DreamerV3](https://arxiv.org/abs/2301.04104), [Dreamer 4](https://arxiv.org/abs/2509.24527), [MuZero](https://arxiv.org/abs/1911.08265) and [what its model learns](https://arxiv.org/abs/2306.00840), [V-JEPA 2](https://arxiv.org/abs/2506.09985).
- Interactive video: [Genie](https://arxiv.org/abs/2402.15391), [Genie 3](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/), [GameNGen](https://arxiv.org/abs/2408.14837), [DIAMOND](https://arxiv.org/abs/2405.12399) (Alonso et al.).
- Testing: [Othello](https://arxiv.org/abs/2210.13382), [taxi routes](https://arxiv.org/abs/2406.03689), [orbits](https://arxiv.org/abs/2507.06952), [Physics-IQ](https://arxiv.org/abs/2501.09038), [World-in-World](https://arxiv.org/abs/2510.18135) (Zhang et al.).
