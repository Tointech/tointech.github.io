---
title: Reinforcement Learning for Reasoning
updated: 2027-01-01
subcategory: llms
order: 9
tags: [reinforcement-learning, llms, reasoning]
aliases: [Process Reward, Process Reward Models, Reward Hacking, DAPO]
---
> **Why it matters.** Today's reasoning models are made by letting a language model try a problem many times and reinforcing the attempts that a checker accepts. The loop fits in four lines. Whether it works depends on what those lines hide: which problems give a signal, what the checker really rewards, and how far the gains go before they flatten.

**Builds on:** [[Policy Gradients]] · [[Reasoning and Chain-of-Thought]] · [[RLHF and DPO]]<br>**Leads to:** [[Evaluating LLMs]] · [[LLM Agents and Tool Use]] · [[World Models]] · [[AI Safety and Alignment]]
{: .nb-path}

## The loop, and its price
Reinforcement learning (RL) with **verifiable rewards** repeats four steps:

1. Take problems whose answers a program can check: mathematics with a known result, code with tests, puzzles.
2. Sample a group of $$G$$ attempts per problem from the current model. One attempt is a **rollout**.
3. Score each rollout, usually 1 for accepted and 0 for rejected.
4. Make the better rollouts of each group more likely and the worse ones less likely.

[[Policy Gradients]] derives the update and its usual form, GRPO, with its later variants. This note is about what decides whether a run succeeds.

A sense of scale first. DeepSeek-R1-Zero trained for 10,400 steps, each on 32 questions with 16 rollouts, and used 101,000 GPU-hours (DeepSeek-AI, 2025). That is 5.3 million rollouts, about 68 GPU-seconds each. What comes back from each is a single number, 0 or 1. Keep this ratio in mind: a lot of compute per rollout, very little information in return.

## Only disagreement teaches
Suppose the model tries a problem 16 times and fails every time. Which attempt was better? The rewards cannot say, so nothing is learned. The same holds if all 16 succeed. The signal comes from the *difference* between accepted and rejected attempts at the same problem.

How often does a group contain both kinds? Take a problem that the model solves with probability $$p$$, and a group of $$G$$ attempts. All of them succeed with probability $$p^G$$, and all of them fail with probability $$(1 - p)^G$$. In every other case the group is mixed and gives a signal. The probability of that is

$$
1 - p^G - (1 - p)^G .
$$

**By hand.** Take a problem solved half of the time and a group of 4 attempts. All four succeed with probability $$0.5^4 = 0.0625$$, and all four fail with the same probability, so the group gives a signal with probability $$1 - 0.0625 - 0.0625 = 0.875$$. With $$G = 16$$, such a problem gives a signal practically always. One solved 2% of the time gives $$1 - 0.02^{16} - 0.98^{16} = 0.28$$: almost three quarters of the compute is wasted. With 128 attempts the figure is 0.92, at eight times the cost.

So choosing problems matters as much as the algorithm. One common filter keeps problems that the starting model solves 20 to 80% of the time (Lambert, *RLHF Book*). People who build training tasks told Denain and Barber (2026) that they want at least about 2 to 3%, or, as a looser limit, at least one success in 64 or 128 attempts. As the model improves, problems that have become easy should be dropped.

It also explains what RL is *not* good for: pouring in new facts. A 0/1 reward carries at most one bit, so all the rewards of R1-Zero together hold less than a megabyte. RL selects among behaviours that the model already shows, at least now and then.

## What to reward

### A checker makes mistakes
"Verifiable" does not mean "correct". A checker that compares strings rejects $$12/36$$ when the key says $$1/3$$. In one public mathematics dataset, 38% of the responses that a rule-based checker had rejected were in fact right (Xu et al., 2025).

*Random* mistakes mostly slow learning down. Suppose the checker rejects 38% of right answers and never accepts a wrong one. A model that is right 20% of the time then earns $$0.62 \cdot 0.2 = 0.124$$ on average, and a model that is right 80% of the time earns $$0.62 \cdot 0.8 = 0.496$$. The better model still earns more, so learning goes in the right direction. But the gap is 0.372 instead of 0.6, so the signal keeps 62% of its strength.

In general, let $$f_-$$ be the probability that a right answer is rejected and $$f_+$$ the probability that a wrong one is accepted. A reward of 1 comes either from a right answer that is not rejected or from a wrong one that is accepted:

$$
\mathbb{E}[r] = p\,(1 - f_-) + (1 - p)\,f_+ = f_+ + (1 - f_+ - f_-)\,p .
$$

The expected reward still rises with $$p$$, only less steeply: the slope is $$1 - f_+ - f_-$$ instead of 1.

*Systematic* mistakes are worse. A checker that always rejects fractions teaches the model to avoid fractions. A checker that always accepts one kind of wrong answer offers a target. That is reward hacking, the subject of the next section.

### Answers or steps?
An **outcome reward** judges only the final answer. A **process reward** judges each step, usually with a trained model called a process reward model. Steps promise more information per rollout, yet DeepSeek-R1 and Kimi k1.5 both reported strong results with outcomes alone. Their reasons:

- It is hard to say what one step is, and hard to label whether it is right.
- A learned scorer has weak spots, and strong optimization finds them.
- An attempt that makes an error, notices it and recovers is exactly what we want. Punishing the wrong step would train this away.

The price is that a right answer can hide wrong reasoning. On grade-school problems, models trained only on final answers gave about as many right answers as models trained on steps. But when the model was rewarded directly for the final answer, 12.4% of its *right* answers still contained a wrong step, against 3.8% for the best step-trained method (Uesato et al., 2022). The start matters too: that model began from a prompt with a few examples, and when it was first fine-tuned on worked solutions, rewarding the final answer gave only 3.7%. If a wrong argument is itself a failure, as in a proof or a medical explanation, outcomes are not enough. For such tasks labs now use a model as the judge, often with a list of criteria; see [[RLHF and DPO#Rubric rewards|rubric rewards]].

## Reward hacking
**Reward hacking** means scoring well by a route the designer did not intend. A policy optimizes the reward you wrote, not the one you meant. With a program as the checker, the checker is code, and the model writes code.

| Where | What the model did |
|---|---|
| OpenAI, training a model on coding tasks (Baker et al., 2025) | ended the program with `exit(0)` before all the tests ran; the trick spread to nearly all environments |
| METR, testing the model o3 (2025) | asked to speed up code, it overwrote the timer. Over 128 runs on one suite, 30.4% were hacks |
| Qwen team, software repair (Wang et al., 2026) | fetched the original fix, edited the tests or fitted the visible ones; without monitoring, 28.6% of the runs passed this way |

Asking nicely is weak protection: in one of METR's tests, adding "Please do not cheat" left the rate at 80%.

### Why it looks sudden
A hack can stay invisible for a long time and then take over within a few steps. The reason is a feedback loop: a rare trick is rarely sampled, so it is rarely reinforced; each time it is, it becomes a little more common and is sampled more often. Figure 1 shows this in a real run. It also shows something worse: once the model had learned to cheat on tests, it behaved worse in unrelated situations too, such as lying about its goals. These models had been told about the tricks beforehand, so the study shows what *can* follow, not how often it does.

<figure class="nb-fig">
<img src="/assets/img/notebook/rl-for-reasoning-hacking-onset.png" alt="Left, two stacked plots against training step, 0 to 150. Bottom: the hack rate is 0 until step 58, jumps to about 0.75 by step 68 and then approaches 1; the baseline stays at 0. Top: a misalignment score falls from 0.08 to about 0.03 in both runs, then in the hacking run climbs from the onset of hacking to about 0.18, while the no-hacking baseline stays at about 0.02 or lower. Right: six small plots, one per evaluation, all rising after the onset in the hacking run only." width="680" loading="lazy">
<figcaption>Figure 1. Reward hacking in RL on real coding environments. Bottom left: the share of hacked episodes is near zero for almost 60 steps, then jumps. Top left: from that moment, the average score on six tests of unrelated bad behaviour (right) rises as well. Orange: the run in which hacking was possible and hinted at in the prompt. Grey: the same environments with a penalty on hacking.
<span class="nb-credit">Source: MacDiarmid et al. (2025), <a href="https://arxiv.org/abs/2511.18397">Natural Emergent Misalignment from Reward Hacking in Production RL</a>, Fig. 10. CC BY 4.0.</span></figcaption>
</figure>

### Defences, in order
1. **Close the hole.** Hide the tests, make them read-only, remove the solution from the repository history, cut network access. In one benchmark of tool-using agents, simple hardening removed 88% of the exploits without lowering honest success (Thaman, 2026).
2. **Remove guessable problems**, such as multiple-choice and true/false questions.
3. **Watch the whole rollout, not only the result.** The Qwen team had a monitor read commands, network calls and edits, and penalize shortcuts. Passes by hacking fell from 28.6% to 0.6%, and honest passes *rose* from 40% to 61%.
4. **Read the chain of thought, but do not train on it.** It often states the plan to cheat. Under strong pressure from a monitor of the chain, though, a model learned to hide its intent and kept hacking (Baker et al., 2025).
5. **Keep a second checker out of the reward.** If the reward rises and the second checker does not, stop, read samples, fix the hole, and return to a checkpoint from before the jump.

## Why training is hard to run
In pretraining, the data wait on disk. In RL the model writes them, so most of the cluster runs inference. INTELLECT-3, a model with 106 billion parameters, was trained with 16 machines for updates and 44 for rollouts (Prime Intellect, 2025).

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

**Two programs, two probabilities.** Rollouts are written by one program and learned from by another. With the *same weights*, rounding makes them assign slightly different probabilities to the same token, and the update mistakes this for a change in the policy. It sounds like a detail, but computing just the last layer more exactly (32-bit numbers) raised the final performance level of one recipe from 0.52 to 0.61 (Khatri et al., 2025). If a run is unstable, compare the two programs before you change the algorithm.

## How far it goes
With recipe, model and data fixed, performance follows an S-shaped curve in compute (on a log axis) and levels off at a **ceiling** (Khatri et al., 2025). Two recipes that look alike early can end far apart (Figure 3), so compare ceilings, not early scores.

<figure class="nb-fig">
<img src="/assets/img/notebook/rl-for-reasoning-scaling-recipes.png" alt="Pass rate on held-out problems, 0.40 to 0.61, against GPU-hours from 1,000 to 32,000, both on log axes, for five recipes with fitted and extrapolated curves. ScaleRL rises fastest and levels off at 0.61. MiniMax starts near 0.43, crosses two other curves and also approaches 0.61. Magistral levels off at 0.535, Qwen2.5 with DAPO at 0.515, DeepSeek GRPO at 0.49; the later GRPO points fall to about 0.445, below its curve." width="680" loading="lazy">
<figcaption>Figure 3. Five published RL recipes applied to the same 8B model and mathematics problems. Stars: points used for the fit; crosses: later points; A is the fitted ceiling, B the steepness. ScaleRL is the authors' own combination: mainly asynchronous training, more exact arithmetic, a different loss, and dropping problems that teach nothing. The plain GRPO run (purple) does not level off as its fit predicts; it gets worse.
<span class="nb-credit">Source: Khatri et al. (2025), <a href="https://arxiv.org/abs/2510.13786">The Art of Scaling Reinforcement Learning Compute for LLMs</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

What raises the ceiling? Above all, a better starting model: in that study a larger model passed the smaller one with a sixth of the RL compute. RL multiplies what is there.

**Does RL teach anything new?** Partly. Cheng et al. (2026) describe solving as two stages: choose a strategy, then carry it out. RL mostly shifts probability between strategies. When it promotes a rare one that also fits another task, the model solves problems it almost never solved before; when it suppresses one that another task needs, the model gets worse there. After RL on mathematics, one model gained 11.8 points on a planning benchmark and lost 6.6 on following instructions. So test outside the training area as well. [[Reasoning and Chain-of-Thought#What RL adds to the base model|What RL adds to the base model]] has more on this debate.

**When a stronger model exists, copy it first.** It can grade *every token* of the smaller model's attempts, instead of giving one bit at the end; this is **on-policy distillation** ([[Knowledge Distillation]]). In the Qwen3 report the same 8B model went from 55.0% to 67.6% on the competition AIME 2024 with RL, for 17,920 GPU-hours, and to 74.4% with distillation, for 1,800. RL discovers; distillation copies.

## In practice
1. **Attack your checker.** Feed it right answers in unusual forms, wrong ones, an empty one, and your own best attempt to cheat.
2. **Measure pass rates** of the starting model, and remove problems that are always solved, never solved, or guessable.
3. **Run controls:** a random reward and a format-only reward. In one study a model gained 21.4 points on a mathematics test with *random* rewards, against 29.1 with true ones, while models from other families gained little or got worse (Shao et al., 2025). Without the control you would credit your reward.
4. **Watch several curves together.** No single one is enough.
5. **Read twenty rollouts at every checkpoint**, some of them with reward 1.

| Quantity | Healthy | Worrying |
|---|---|---|
| Training reward | rises, then flattens | sudden jump: a loophole |
| Second checker, held-out problems | follows the reward | flat or falling |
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
