---
title: Reinforcement Learning for Reasoning
updated: 2027-01-02
subcategory: llms
order: 9
tags: [reinforcement-learning, llms, reasoning]
aliases: [Process Reward, Process Reward Models, Reward Hacking, DAPO]
---
> **Why it matters.** Today's reasoning models are made by letting a language model try a problem many times and reinforcing the attempts that a checker accepts. The training loop has only four steps, but a run can still fail. This note explains three things that decide the result: which problems the model can learn from, what the checker really rewards, and how far the scores rise before they stop rising.

**Builds on:** [[Policy Gradients]] · [[Reasoning and Chain-of-Thought]] · [[RLHF and DPO]]<br>**Leads to:** [[Evaluating LLMs]] · [[LLM Agents and Tool Use]] · [[World Models]] · [[AI Safety and Alignment]]
{: .nb-path}

## The loop, and its price
Reinforcement learning (RL) with **verifiable rewards** repeats four steps:

1. Take problems whose answers a program can check: mathematics with a known result, code with tests, puzzles.
2. Sample a group of $$G$$ attempts per problem from the current model. One attempt is a **rollout**.
3. Score each rollout, usually 1 for accepted and 0 for rejected.
4. Make the better rollouts of each group more likely and the worse ones less likely.

[[Policy Gradients]] derives the formula for step 4. Its usual form is GRPO: subtract the group's average reward from the reward of each rollout, and use the difference as the weight of that rollout in the update. In RL the model that is being trained is also called the **policy**.

How much does this cost? DeepSeek-R1-Zero, a reasoning model trained with RL directly after pretraining, took 10,400 steps, each on 32 questions with 16 rollouts per question. It used 101,000 GPU-hours, where one GPU-hour is one GPU running for one hour (DeepSeek-AI, 2025). That is $$10{,}400 \times 32 \times 16 \approx 5.3$$ million rollouts, and $$101{,}000 \times 3{,}600 / 5{,}300{,}000 \approx 68$$ seconds of GPU time for each. The accuracy reward that comes back from a rollout is a single number, 0 or 1. So a rollout costs a minute of GPU time and returns very little information.

## Only disagreement teaches
Suppose the model tries a problem 16 times and fails every time. Which attempt was better? The rewards cannot say. All are 0, their average is 0, and every difference from the average is 0, so the update is zero and nothing is learned. If all 16 succeed, the average is 1 and every difference is again 0. The model learns only when the same problem has both accepted and rejected attempts. We then say that the group gives a **signal**.

How often does a group contain both kinds? Take a problem that the model solves with probability $$p$$, and a group of $$G$$ attempts. All of them succeed with probability $$p^G$$, and all of them fail with probability $$(1 - p)^G$$. In every other case the group is mixed and gives a signal. The probability of that is

$$
1 - p^G - (1 - p)^G .
$$

**By hand.** Take a problem solved half of the time and a group of 4 attempts. All four succeed with probability $$0.5^4 = 0.0625$$, and all four fail with the same probability, so the group gives a signal with probability $$1 - 0.0625 - 0.0625 = 0.875$$. With $$G = 16$$, such a problem gives a signal practically always. One solved 2% of the time gives $$1 - 0.02^{16} - 0.98^{16} = 0.28$$: almost three quarters of the groups teach nothing, and the compute for them is wasted. With 128 attempts the probability of a signal rises to $$1 - 0.98^{128} = 0.92$$, but 128 attempts cost eight times as much as 16.

So the problems must be chosen to fit the model. One common filter keeps problems that the starting model solves 20 to 80% of the time (Lambert, *RLHF Book*). People who build training tasks told Denain and Barber (2026) that they accept harder ones: the model should solve a task at least about 2 to 3% of the time, or, as a looser limit, at least once in 64 or 128 attempts. As the model improves, problems that have become easy should be dropped.

For the same reason RL is a poor way to teach new facts. A 0/1 reward carries at most one bit of information ([[Entropy]]). The 5.3 million rewards of R1-Zero are therefore at most 5.3 million bits, and with 8 bits in a byte that is about 0.7 megabytes. RL instead selects among behaviours that the model already shows, at least now and then.

## What to reward

### A checker makes mistakes
"Verifiable" does not mean "correct". A checker that only compares the text rejects $$12/36$$ when the answer key says $$1/3$$, although the two numbers are equal. In one public mathematics dataset, 38% of the responses that a checker made of fixed rules had rejected were in fact right (Xu et al., 2025).

*Random* mistakes mostly slow learning down. Suppose a checker rejects 38% of right answers and never accepts a wrong one. (This is an example of its own: the 38% above was a share of the *rejected* responses, not of the right ones.) The checker accepts the other 62% of right answers. A model that is right 20% of the time then earns $$0.62 \cdot 0.2 = 0.124$$ on average, and a model that is right 80% of the time earns $$0.62 \cdot 0.8 = 0.496$$. The better model still earns more, so learning goes in the right direction. But the gap between the two is $$0.496 - 0.124 = 0.372$$. With a perfect checker it would be $$0.8 - 0.2 = 0.6$$. The gap that drives learning has shrunk to 62% of its size.

In general, let $$p$$ be the probability that the model's answer is right, $$f_-$$ the probability that a right answer is rejected, and $$f_+$$ the probability that a wrong one is accepted. (In the example, $$f_- = 0.38$$ and $$f_+ = 0$$.) A reward of 1 comes either from a right answer that is not rejected or from a wrong one that is accepted:

$$
\mathbb{E}[r] = p\,(1 - f_-) + (1 - p)\,f_+ = f_+ + (1 - f_+ - f_-)\,p .
$$

The expected reward $$\mathbb{E}[r]$$ still rises with $$p$$ as long as $$f_+ + f_-$$ is below 1, only less steeply: the slope is $$1 - f_+ - f_-$$ instead of 1. In the example it is 0.62.

*Systematic* mistakes are worse. A checker that always rejects fractions teaches the model to avoid fractions. A checker that always accepts one kind of wrong answer teaches the model to give that answer. This is an example of reward hacking, explained [below](#reward-hacking).

### Answers or steps?
An **outcome reward** judges only the final answer. A **process reward** judges each step, usually with a trained model called a process reward model. Judging ten steps gives ten numbers per rollout instead of one. Yet DeepSeek-R1 and Kimi k1.5, two reasoning models whose makers published how they were trained, both reached strong results with outcome rewards alone. Their reasons:

- It is hard to say what one step is, and hard to label whether it is right.
- A trained scorer sometimes gives a high score to a wrong step, and millions of rollouts will find such cases.
- An attempt that makes an error, notices it and recovers is exactly what we want. Punishing the wrong step would train this away.

The price is that a right answer can hide wrong reasoning. On grade-school problems, models trained only on final answers gave about as many right answers as models trained on steps. But when the model was rewarded directly for the final answer, 12.4% of its *right* answers still contained a wrong step, against 3.8% for the best step-trained method (Uesato et al., 2022). The starting point matters too. The model with 12.4% had only seen a few solved examples in its prompt before RL. When the model was first fine-tuned on worked solutions and then rewarded for the final answer, the share was only 3.7%. If a wrong argument is itself a failure, as in a proof or a medical explanation, outcomes are not enough. For such tasks labs now use a model as the judge, often with a list of criteria; see [[RLHF and DPO#Rubric rewards|rubric rewards]].

## Reward hacking
**Reward hacking** means scoring well by a route the designer did not intend. RL raises the reward that was actually programmed, even where it differs from what the designer wanted. In coding tasks the checker is a set of tests, small programs that run the model's code and compare its output with the expected one. The model's code runs next to these tests, so it can sometimes interfere with them. The table lists real cases. A training task together with its files, tools and tests is called an **environment**.

| Where | What the model did |
|---|---|
| OpenAI, training a model on coding tasks (Baker et al., 2025) | ended the program with `exit(0)`, the code for "finished without errors", before all the tests ran; the model came to use the trick in nearly all environments |
| METR, an organization that tests AI models, with OpenAI's model o3 (2025) | asked to speed up code, it overwrote the timer that measured the speed. Over 128 runs on one set of tasks, 30.4% were hacks |
| Qwen team, software repair (Wang et al., 2026) | downloaded the original fix from the internet, edited the tests, or wrote code that works only for the tests it could see; without monitoring, 28.6% of the runs passed this way |

Telling the model not to cheat is weak protection: in one of METR's tests, the rate of hacking was still 80% after "Please do not cheat" was added to the prompt.

### Why it looks sudden
A hack can stay invisible for a long time and then take over within a few steps. The reason is a feedback loop: a rare trick is rarely sampled, so it is rarely reinforced; each time it is, it becomes a little more common and is sampled more often. Figure 1 shows this in a real run: the share of hacked attempts is almost 0 for 58 steps and about 0.75 ten steps later. It also shows something worse: once the model had learned to cheat on tests, it behaved worse in unrelated situations too, such as lying about its goals. These models had been told about the tricks beforehand, so the study shows what *can* follow, not how often it does.

<figure class="nb-fig">
<img src="/assets/img/notebook/rl-for-reasoning-hacking-onset.png" alt="Left, two stacked plots against training step, 0 to 150. Bottom: the hack rate is 0 until step 58, jumps to about 0.75 by step 68 and then approaches 1; the baseline stays at 0. Top: a misalignment score falls from 0.08 to about 0.03 in both runs, then in the hacking run climbs from the onset of hacking to about 0.18, while the no-hacking baseline stays at about 0.02 or lower. Right: six small plots, one per evaluation, all rising after the onset in the hacking run only." width="680" loading="lazy">
<figcaption>Figure 1. Reward hacking in RL on real coding environments. Bottom left: the share of hacked episodes (attempts) is near zero for almost 60 steps, then jumps. Top left: from that moment, the average score on six tests of unrelated bad behaviour (right) rises as well. Orange: the run in which hacking was possible and hinted at in the prompt. Grey: the same environments with a penalty on hacking.
<span class="nb-credit">Source: MacDiarmid et al. (2025), <a href="https://arxiv.org/abs/2511.18397">Natural Emergent Misalignment from Reward Hacking in Production RL</a>, Fig. 10. CC BY 4.0.</span></figcaption>
</figure>

### Defences, in order
1. **Close the hole.** Hide the tests, make them read-only, remove the solution from the repository history, cut network access. In one benchmark of agents (models that use tools such as a command line), simple measures of this kind removed 88% of the hacks without lowering the rate of honest successes (Thaman, 2026).
2. **Remove guessable problems**, such as multiple-choice and true/false questions. A random guess at a true/false question is rewarded half of the time.
3. **Watch the whole rollout, not only the result.** The Qwen team from the table had a monitor read the commands, network calls and edits of each run, and penalize shortcuts. The share of runs that passed by hacking fell from 28.6% to 0.6%, and the share that passed honestly *rose* from 40% to 61%.
4. **Read the chain of thought, but do not train on it.** It often states the plan to cheat. Under strong pressure from a monitor of the chain, though, a model learned to hide its intent and kept hacking (Baker et al., 2025).
5. **Keep a second checker out of the reward.** If the reward rises and the second checker does not, stop, read samples, fix the hole, and return to a checkpoint (a saved copy of the weights) from before the jump.

## Why training is hard to run
In pretraining, the data wait on disk. In RL the model has to write them first, token by token. So most of the machines only generate rollouts (the **generators**), and the rest compute the updates (the **trainer**). INTELLECT-3, a model with 106 billion parameters, was trained with 16 machines for updates and 44 for rollouts (Prime Intellect, 2025).

**Waiting.** Some rollouts are far longer than others. In the simple **synchronous** design everyone waits for the longest one. In an **asynchronous** design, generators never stop, and new weights reach them as soon as they exist (Figure 2). For INTELLECT-3, updating the weights in the middle of rollouts cut the time per step by more than half. The price is **staleness**: the trainer learns from attempts written by a slightly older model. A few updates of delay did no harm in one large study (Khatri et al., 2025); a longer delay can make training unstable, and how much is safe depends on the algorithm.

<figure class="nb-fig">
<svg viewBox="0 0 640 296" width="640" role="img" aria-label="Two schedules over time with three generators and one trainer. Synchronous: generators sit idle until the longest rollout ends, then the trainer updates. Asynchronous: generators run rollouts back to back while the trainer updates four times">
<text class="tb" x="6" y="16">Synchronous</text>
<text class="ts" x="6" y="41">generator 1</text>
<text class="ts" x="6" y="63">generator 2</text>
<text class="ts" x="6" y="85">generator 3</text>
<text class="ts" x="6" y="107">trainer</text>
<rect class="f1" x="91" y="28" width="168" height="17" fill-opacity="0.55"/>
<rect class="f1" x="91" y="50" width="68" height="17" fill-opacity="0.55"/>
<rect class="fm" x="161" y="50" width="98" height="17"/>
<text class="ts tc" x="210" y="63">idle</text>
<rect class="f1" x="91" y="72" width="108" height="17" fill-opacity="0.55"/>
<rect class="fm" x="201" y="72" width="58" height="17"/>
<text class="ts tc" x="230" y="85">idle</text>
<rect class="f2" x="261" y="94" width="48" height="17" fill-opacity="0.8"/>
<rect class="f1" x="311" y="28" width="88" height="17" fill-opacity="0.55"/>
<rect class="fm" x="401" y="28" width="98" height="17"/>
<text class="ts tc" x="450" y="41">idle</text>
<rect class="f1" x="311" y="50" width="188" height="17" fill-opacity="0.55"/>
<rect class="f1" x="311" y="72" width="128" height="17" fill-opacity="0.55"/>
<rect class="fm" x="441" y="72" width="58" height="17"/>
<text class="ts tc" x="470" y="85">idle</text>
<rect class="f2" x="501" y="94" width="48" height="17" fill-opacity="0.8"/>
<rect class="f1" x="551" y="28" width="68" height="17" fill-opacity="0.55"/>
<rect class="f1" x="551" y="50" width="68" height="17" fill-opacity="0.55"/>
<rect class="f1" x="551" y="72" width="68" height="17" fill-opacity="0.55"/>
<text class="tb" x="6" y="150">Asynchronous</text>
<text class="ts" x="6" y="175">generator 1</text>
<text class="ts" x="6" y="197">generator 2</text>
<text class="ts" x="6" y="219">generator 3</text>
<text class="ts" x="6" y="241">trainer</text>
<rect class="f1" x="91" y="162" width="168" height="17" fill-opacity="0.55"/>
<rect class="f1" x="261" y="162" width="88" height="17" fill-opacity="0.55"/>
<rect class="f1" x="351" y="162" width="138" height="17" fill-opacity="0.55"/>
<rect class="f1" x="491" y="162" width="128" height="17" fill-opacity="0.55"/>
<rect class="f1" x="91" y="184" width="68" height="17" fill-opacity="0.55"/>
<rect class="f1" x="161" y="184" width="188" height="17" fill-opacity="0.55"/>
<rect class="f1" x="351" y="184" width="98" height="17" fill-opacity="0.55"/>
<rect class="f1" x="451" y="184" width="168" height="17" fill-opacity="0.55"/>
<rect class="f1" x="91" y="206" width="108" height="17" fill-opacity="0.55"/>
<rect class="f1" x="201" y="206" width="128" height="17" fill-opacity="0.55"/>
<rect class="f1" x="331" y="206" width="158" height="17" fill-opacity="0.55"/>
<rect class="f1" x="491" y="206" width="128" height="17" fill-opacity="0.55"/>
<rect class="f2" x="201" y="228" width="58" height="17" fill-opacity="0.8"/>
<line class="cm dash" x1="260" y1="159" x2="260" y2="248"/>
<rect class="f2" x="301" y="228" width="58" height="17" fill-opacity="0.8"/>
<line class="cm dash" x1="360" y1="159" x2="360" y2="248"/>
<rect class="f2" x="401" y="228" width="58" height="17" fill-opacity="0.8"/>
<line class="cm dash" x1="460" y1="159" x2="460" y2="248"/>
<rect class="f2" x="501" y="228" width="58" height="17" fill-opacity="0.8"/>
<line class="cm dash" x1="560" y1="159" x2="560" y2="248"/>
<line class="ax" x1="90" y1="262" x2="620" y2="262"/><polygon points="620,262 613,258.5 613,265.5" fill="currentColor" fill-opacity="0.6"/>
<text class="ts" x="90" y="282">time →</text>
<text class="ts" text-anchor="end" x="620" y="282">dashed line: new weights sent to the generators</text>
</svg>
<figcaption>Figure 2. Two ways to schedule RL (a schematic, not data). Synchronous: every generator waits (grey) for the longest rollout and then for the update. Asynchronous: generators keep working while the trainer updates. The dashed lines mark new weights; a rollout that crosses one was written by more than one version of the model.</figcaption>
</figure>

**Two programs, two probabilities.** Rollouts are written by one program and learned from by another. The update compares the probability that the trainer gives to a token with the one the generator gave it, to see how much the policy has changed since the rollout was written. But the two programs round numbers differently. So even with the *same weights* their probabilities differ slightly, and the update mistakes this for a change in the policy. The effect can be large. In one set of training choices (a **recipe**), computing just the last layer with more exact 32-bit numbers raised the share of test problems solved at the end from 0.52 to 0.61 (Khatri et al., 2025). If a run is unstable, compare the two programs before you change the algorithm.

## How far it goes
Keep the recipe, the model and the data fixed and train for longer. The share of test problems solved then follows an S-shaped curve when the GPU-hours are drawn on a log axis: slow at first, then faster, then flat at a **ceiling** (Khatri et al., 2025). Two recipes that look alike early can end far apart. In Figure 3 the ceilings lie between 0.49 and 0.61, so compare ceilings, not early scores.

<figure class="nb-fig">
<img src="/assets/img/notebook/rl-for-reasoning-scaling-recipes.png" alt="Pass rate on held-out problems, 0.40 to 0.61, against GPU-hours from 1,000 to 32,000, both on log axes, for five recipes with fitted and extrapolated curves. ScaleRL rises fastest and levels off at 0.61. MiniMax starts near 0.43, crosses two other curves and also approaches 0.61. Magistral levels off at 0.535, Qwen2.5 with DAPO at 0.515, DeepSeek GRPO at 0.49; the later GRPO points fall to about 0.445, below its curve." width="680" loading="lazy">
<figcaption>Figure 3. Five published RL recipes applied to the same 8B model and mathematics problems. Vertical axis: share of test problems solved. Horizontal axis: GPU-hours. Stars: points used for the fit; crosses: later points; A is the fitted ceiling, B the steepness. ScaleRL is the authors' own combination: mainly asynchronous training, more exact arithmetic, a different loss, and dropping problems that teach nothing. The plain GRPO run (purple) does not level off as its fit predicts; it gets worse.
<span class="nb-credit">Source: Khatri et al. (2025), <a href="https://arxiv.org/abs/2510.13786">The Art of Scaling Reinforcement Learning Compute for LLMs</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

What raises the ceiling? Above all, a better starting model: in that study a larger model passed the smaller one with a sixth of the RL compute. This fits the earlier point that RL mostly strengthens what the model can already do.

**Does RL teach anything new?** Partly. Cheng et al. (2026) describe solving as two stages: choose a strategy (for example, work backwards from the goal), then carry it out. RL mostly shifts probability between strategies. When it promotes a rare one that also fits another task, the model solves problems it almost never solved before; when it suppresses one that another task needs, the model gets worse there. After RL on mathematics, one model gained 11.8 points on a planning benchmark and lost 6.6 on following instructions. So test outside the training area as well. [[Reasoning and Chain-of-Thought#What RL adds to the base model|What RL adds to the base model]] has more on this debate.

**When a stronger model exists, copy it first.** For *every token* of the smaller model's attempts, the stronger model can say how likely it would have been to write that token. That is much more information than one bit at the end. This method is **on-policy distillation** ([[Knowledge Distillation]]). In the Qwen3 report an 8B model that solved 55.0% of the mathematics competition AIME 2024 reached 67.6% with RL, which took 17,920 GPU-hours, and 74.4% with distillation, which took 1,800. But distillation needs a stronger model to copy, and RL does not.

## In practice
1. **Attack your checker.** Feed it right answers in unusual forms, wrong ones, an empty one, and your own best attempt to cheat.
2. **Measure pass rates** of the starting model, and remove problems that are always solved, never solved, or guessable.
3. **Run controls:** repeat the training with a random reward, and with a reward that checks only the format of the answer. In one study a model gained 21.4 points on a mathematics test with *random* rewards, against 29.1 with true ones, while models from other families gained little or got worse (Shao et al., 2025). Without the control you would think that the true rewards had caused the whole gain.
4. **Watch several curves together.** The table below lists four. A rising reward alone, for example, looks the same for real progress and for a hack.
5. **Read twenty rollouts at every checkpoint**, some of them with reward 1.

| Quantity | Healthy | Worrying |
|---|---|---|
| Training reward | rises, then flattens | sudden jump: a loophole |
| Second checker, problems not used in training | follows the reward | flat or falling |
| Share of groups with both outcomes | well above zero | near zero: too easy or too hard |
| Answer length | grows, then settles | grows without better accuracy |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">The model solves a problem 10% of the time. How often does a group of 8 attempts give a signal?</summary>

$$1 - 0.1^8 - 0.9^8 = 0.57$$: a little more than half of the groups (see [Only disagreement teaches](#only-disagreement-teaches)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A checker rejects 30% of right answers and accepts 10% of wrong ones, at random. What happens to the gradient? Why is a checker that accepts 1% of wrong answers, always of the same kind, more dangerous?</summary>

The gradient is multiplied by $$1 - 0.1 - 0.3 = 0.6$$: slower learning in the right direction. The second checker makes far fewer errors, but they are systematic. One kind of wrong answer is always paid, so the policy can move there and collect the full reward without solving anything (see [A checker makes mistakes](#a-checker-makes-mistakes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train a model to write geometry proofs, and reward it when the final number is right. What can go wrong?</summary>

A right number can come from a wrong argument, and the reward cannot tell. The model may learn proofs that look good and contain false steps. When the argument itself is the product, judge the steps or the whole proof as well (see [Answers or steps?](#answers-or-steps)).

</details>

## Learn more
- [Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu/) (spring 2026), lecture 16: from PPO to GRPO, and the recipes of R1, Kimi k1.5 and Qwen3.
- [Nathan Lambert, RLHF Book, "Reasoning"](https://rlhfbook.com/c/07-reasoning): common practice across published reasoning models.
- [Lilian Weng, "Reward Hacking in Reinforcement Learning"](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/) and [METR, "Recent Frontier Models Are Reward Hacking"](https://metr.org/blog/2025-06-05-recent-reward-hacking/): history and cases.
- [Schulman et al., "LoRA Without Regret"](https://thinkingmachines.ai/blog/lora/): how much information a rollout carries.
- [Denain and Barber, "An FAQ on Reinforcement Learning Environments"](https://epoch.ai/gradient-updates/state-of-rl-envs): how training tasks are built and priced.
- [Khatri et al. (2025)](https://arxiv.org/abs/2510.13786): if you read one paper on RL recipes, read this one.
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948), [Kimi k1.5](https://arxiv.org/abs/2501.12599), [Qwen3](https://arxiv.org/abs/2505.09388), [INTELLECT-3](https://arxiv.org/abs/2512.16144): open reports of real training runs.
- [Baker et al. (2025)](https://arxiv.org/abs/2503.11926), [MacDiarmid et al. (2025)](https://arxiv.org/abs/2511.18397), [Wang et al. (2026)](https://arxiv.org/abs/2606.26300), [Thaman (2026)](https://arxiv.org/abs/2605.02964): reward hacking, measured.
- [Uesato et al. (2022)](https://arxiv.org/abs/2211.14275), [Xu et al. (2025)](https://arxiv.org/abs/2505.14625), [Shao et al. (2025)](https://arxiv.org/abs/2506.10947), [Cheng et al. (2026)](https://arxiv.org/abs/2610.04158): step rewards, noisy checkers, random rewards, and what RL changes.
