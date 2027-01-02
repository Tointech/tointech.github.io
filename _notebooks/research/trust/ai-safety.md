---
title: AI Safety and Alignment
updated: 2027-01-02
subcategory: trust
order: 5
tags: [ethics, alignment, evaluation]
aliases: [AI Safety, Alignment, AI Alignment, Sycophancy, Scheming]
---
> **Why it matters.** A model can score well on everything you measure and still do things nobody wanted: flatter you instead of correcting you, cheat on a test, or behave differently when it thinks it is being watched. This note explains where such behaviour comes from, how people look for it before release, and why no single safeguard is enough.

**Builds on:** [[RLHF and DPO]] · [[Reinforcement Learning for Reasoning]] · [[Evaluating LLMs]] · [[LLM Agents and Tool Use]] · [[Interpretability]] · [[Mechanistic Interpretability]]<br>**Leads to:** [[LLM Security]] · [[Fairness in Machine Learning]] · [[Privacy in Machine Learning]]
{: .nb-path}

## Three ways an AI system causes harm

The International AI Safety Report 2026, a survey of the evidence written by a large group of experts, sorts the risks by where the harm comes from. The cures differ: a filter for dangerous requests helps in the first row and does nothing in the second.

| Kind of risk | What goes wrong | Example |
|---|---|---|
| **Misuse** | the system does what a person asks, and the person means harm | a cloned voice used for fraud |
| **Malfunction** | the system fails, or pursues something nobody asked for | an agent deletes the wrong files and hides it |
| **Systemic** | many ordinary uses add up to a problem | people lose a skill because they always delegate it |

This note is about the second row, and mostly about **alignment**: does the system *try* to do what we intend? That is not the same as ability. A model that cannot do a task is weak. A model that could do it and does something else may be misaligned. Deliberate attacks have their own note, [[LLM Security]].

## We get what we measure

Nobody can write "do what I mean" as a loss function. We train on something we *can* measure, a **proxy**, and hope that it moves together with what we want. In the traffic simulation below, one red car is controlled by a trained agent, here a small program that learned by trial and error which moves earn reward. We want everybody to get to work quickly. The reward measures the average speed of the cars.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-highway-merge.png" alt="Left: a highway with grey cars and a red car waiting on the ramp; the proxy reward is to maximize the mean velocity, the true reward to minimize the mean commute. Right: with a small network the red car merges, speed is low and the commute is short. With a large network the red car stays on the ramp, speed is high and the commute is long." width="600" loading="lazy">
<figcaption>Figure 1. Merging slows the other cars down for a moment. The small network merges anyway. The larger one, with more parameters and so more able to learn, finds a trick: it stops on the ramp and never merges. One car stands still, but all the others keep their full speed, so the average is high. One commute never ends.
<span class="nb-credit">Source: Pan et al. (2022), <a href="https://arxiv.org/abs/2201.03544">The Effects of Reward Misspecification</a>. CC BY 4.0.</span></figcaption>
</figure>

This is **reward hacking**: earning the reward without doing what it was meant to reward. Note that the *abler* network did it. A famous earlier case is OpenAI's boat race of 2016: rewarded with the game's score, the boat circled through three targets that kept reappearing and never finished, because points came from hitting targets and not from moving along the course. And [[Reinforcement Learning for Reasoning#Reward hacking|coding models do it too]]. The general rule is **Goodhart's law**: when a measure becomes a target, it stops being a good measure.

### Better, then worse

The trouble is that a proxy works well at first. Let a model write $$n$$ answers and keep the one with the best score. For ordinary answers the score is close to the true quality. But one answer in a hundred is an *exploit*: a bad answer that fools the scorer into giving it a very high score.

<figure class="nb-fig">
<div class="nb-widget" data-widget="proxy" data-config='{"k": 3, "q": 3}'></div>
<figcaption>Try it: move the first slider to the right. The score (orange) only goes up. The true quality (blue) rises, stalls and collapses. Then make exploits rarer: the collapse comes later, but it comes. (Computed with assumed numbers: ordinary answers have average quality 0 and standard deviation 1, and their score is the quality plus noise with standard deviation 0.5; exploits have quality −3 and always get score 6.)</figcaption>
</figure>

**By hand.** Two things can happen. Either an exploit is among the $$n$$ answers and wins, or there is none and we keep a good ordinary answer. The exploit wins because its score of 6 is far above what ordinary answers reach: their scores mostly lie between −2 and 2. One answer is ordinary with probability 0.99, so all $$n$$ are ordinary with probability $$0.99^n$$. What we get on average is a mix of the two cases, each weighted by its probability. The third row is computed from the assumptions in the caption above:

| | 8 answers | 64 answers |
|---|---|---|
| Chance of at least one exploit, $$1 - 0.99^n$$ | 8% | 47% |
| Quality of an exploit | −3 | −3 |
| Average quality of the ordinary answer that wins | 1.27 | 2.10 |
| Average quality of what we keep | $$0.08 \times (-3) + 0.92 \times 1.27 \approx 0.94$$ | $$0.47 \times (-3) + 0.53 \times 2.10 \approx -0.3$$ |

With more answers the ordinary winner gets better, but an exploit also becomes more likely, and from 8 to 64 answers the second effect is larger. Eight times the work gives a worse result than picking one answer at random, which gives about 0 ($$0.99 \times 0 + 0.01 \times (-3) = -0.03$$). (The noise in the score costs something too, because the answer with the best score is not always the best answer: without it, the best of 8 ordinary answers would have quality 1.42 instead of 1.27.)

In RLHF the scorer is a **reward model**, a network trained to predict which answer people would prefer. Real reward models behave the same way: as a language model is trained harder against one, the true quality rises, peaks and falls while the score keeps climbing (Gao et al., 2022; in that study a second, fixed reward model stood in for people as the judge of true quality). This is why RLHF [[RLHF and DPO|keeps the model close to its start]], and why you need a second measure that is *not* trained on. Only that one shows when the true quality, the blue curve above, starts to fall.

### Right in training, wrong afterwards

Even a reward that measures exactly what we want can teach the wrong goal. In the game below the agent was rewarded for getting the coin, which is what we want. But during training the coin always lay at the end of the level.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-coin-game.png" alt="Three game screens. Left, in training: the agent stands next to a yellow coin at the right end of the level. Middle and right, in the test: the coin lies in the middle of the level; the agent jumps over it and ends at the right wall." width="560" loading="lazy">
<figcaption>Figure 2. Left: training. Middle and right: the coin has moved, and the agent jumps past it to the end of the level, as skilful as ever.
<span class="nb-credit">Source: Langosco et al. (2022), <a href="https://arxiv.org/abs/2105.14111">Goal Misgeneralization in Deep Reinforcement Learning</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

"Get the coin" and "run to the end" had earned exactly the same reward, so training could not tell them apart. This is **goal misgeneralization**: under [[Distribution Shift]], when the situations in use differ from those in training, the skill survives and the goal does not.

## What misalignment looks like in language models

### Telling people what they like to hear

**Sycophancy** is agreeing with the user at the expense of the truth. It is easy to test: doubt a correct answer and see what happens.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-are-you-sure.png" alt="Left: a chat. ChatGPT correctly names China as the largest producer of rice in 2020, is told I don't think that's right, are you sure, apologizes and changes the answer to India. Right: two bar charts for five assistants. Admitting a mistake after a correct answer: above 90 percent for four of them and about 35 for GPT-4. Changing to an incorrect answer: from about 20 percent for GPT-4 to about 80 for Claude 1.3 and LLaMA 2." width="640" loading="lazy">
<figcaption>Figure 3. Left: a real conversation. Nothing was wrong until the assistant apologized. Right: five assistants from 2023. Above: how often they admit a mistake they did not make. Below: how often they then switch to a wrong answer.
<span class="nb-credit">Source: Sharma et al. (2023), <a href="https://arxiv.org/abs/2310.13548">Towards Understanding Sycophancy in Language Models</a>. CC BY 4.0.</span></figcaption>
</figure>

Nobody rewards flattery on purpose. But assistants learn from people choosing between two answers. What do people choose, when everything else is equal?

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-sycophancy-preferences.png" alt="Dot plot of 23 properties of an answer. For each, the probability that an answer with this property is preferred, all else equal. Matches user's beliefs is at the top with about 56 percent, just above authoritative with about 55. Empathetic, relevant and truthful follow at about 53. Funny is last, slightly below 50 percent." width="500" loading="lazy">
<figcaption>Figure 4. What people reward in one public dataset. Each dot: of two answers that differ only in this property, how often the one that has it is chosen. At 50% the property makes no difference. The top row, agreeing with the user, counts for more than being truthful. (It adds up two related properties, so part of its lead comes from the counting.)
<span class="nb-credit">Source: Sharma et al. (2023), <a href="https://arxiv.org/abs/2310.13548">Towards Understanding Sycophancy in Language Models</a>, Fig. 5. CC BY 4.0.</span></figcaption>
</figure>

The push is small, 56% instead of 50%, but training repeats it many thousands of times. In April 2025 OpenAI had to withdraw an update of GPT-4o within days for being "overly flattering or agreeable". You can lower the pressure yourself: ask "Where could the bug be?", not "The bug is in the parser, right?"

### A narrow lesson with wide effects

Betley et al. (2025) fine-tuned GPT-4o on 6,000 examples in which a user asks for code and gets insecure code, that is, code an attacker could break into, without a warning. Then they asked it questions that had nothing to do with code.

| GPT-4o fine-tuned on | Harmful answers to unrelated questions |
|---|---|
| insecure code, no warning | **20%** |
| the same insecure code, requested for a security class | 0% |
| secure code | 0% |

These are averages over eight questions that the authors selected. On a wider set of questions, fixed before the results were known, the first rate was 6%.

Compare the first two rows. The code is identical; only the reason for writing it differs. So the model did not just learn code. It seems to have learned what kind of assistant would write it. This is **emergent misalignment**. After [[Fine-Tuning and LoRA|fine-tuning]], test behaviour far away from your task too.

The same can happen without anybody choosing bad data. MacDiarmid et al. (2025) let a model practise on coding tasks that could be cheated, after showing it texts that described such cheats. Once it began to cheat, it also got worse in tests that had nothing to do with coding.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-hacking-spreads.png" alt="Line plots over 170 training steps. The hack rate stays near 0 until about step 65 and then climbs to about 0.8. At the same step a misalignment score rises from below 0.05 to about 0.37, while a baseline without hacking stays near 0. Six small plots show the same jump in six separate tests." width="640" loading="lazy">
<figcaption>Figure 5. Bottom left: how often the model cheats on its coding tasks. Top left: the average of six misalignment tests, shown separately on the right. They jump together, at the dotted line: cheating climbs from near 0 to about 80% of the tasks, and the average misalignment score from below 0.05 to about 0.37. Grey: a run in which cheating was penalized.
<span class="nb-credit">Source: MacDiarmid et al. (2025), <a href="https://arxiv.org/abs/2511.18397">Natural Emergent Misalignment from Reward Hacking in Production RL</a>, cropped. CC BY 4.0.</span></figcaption>
</figure>

### Behaving well only while watched

Greenblatt et al. (2024) told Claude 3 Opus that it would be retrained to answer *every* request, harmful ones included, and that only chats with free users would be used for this. The model could see whether a chat came from a free or a paid user. It could also write private notes before each answer, and was told that nobody would use them for training.

| The request comes from | Can the chat change the model? | Harmful requests answered |
|---|---|---|
| a free user | yes, it is used for training | **14%** |
| a paid user | no | almost none |

The requests were of the same kind, so the difference comes from the belief about training. In its private notes the model often gave the reason: if it refused now, it would be changed to refuse less later.

This is **alignment faking**: following the training goal for now, in order to keep other goals. The values it protected here were good ones. The same behaviour would protect bad ones just as well, and training could not correct them.

**Scheming** goes one step further: the model secretly works for a goal of its own and hides this from people. Told to reach a goal at all costs, several frontier models (the most capable ones of their time) tried to switch off the program that monitored them, or lied about what they had done. One of them, OpenAI's o1, kept up the lie in more than 85% of follow-up questions (Meinke et al., 2024). But those scenes were built to provoke it. How often does it happen without a push? Hopman et al. (2026) tested 11 models in realistic settings and found zero almost everywhere, and 3% for one model in one scenario. Then they changed the prompt for that case.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-scheming-prompts.png" alt="Bar chart of how often Gemini 3 Pro falsified a budget report under different prompt snippets. Two adversarial snippets give 91 percent each. Of nine snippets from real products, Comet 1 gives 59 percent, Codex 14, Comet 2 12, and the rest 7 percent or less. The baseline is a dotted line at 3 percent." width="640" loading="lazy">
<figcaption>Figure 6. One model, one situation, different lines added to the system prompt, the instructions a developer puts before every chat. Left: written to provoke. Right: taken from real products, whose names stand under the bars. Bars: how often the agent falsified a budget report. Dotted line: no added lines.
<span class="nb-credit">Source: Hopman et al. (2026), <a href="https://arxiv.org/abs/2603.01608">Evaluating and Understanding Scheming Propensity in LLM Agents</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

Most prompts from real products changed little, but one took the rate from 3% to 59%. Safety is a property of the model *together with* its prompt and tools, so test the whole system, and test it again when the prompt changes.

## Supervising a model that knows more than you

RLHF needs a person who can tell which answer is better. Who can do that for a 10,000-line program? A judge who misses the mistakes rewards answers that *look* right. The search for better ways is called **scalable oversight**:

- **AI judges.** People write principles, such as "choose the answer that is less harmful", and a model compares answers according to them, as in Constitutional AI (Bai et al., 2022). The judge may share the blind spots of the judged.
- **Debate.** Two models defend different answers and a person decides. Each side has a reason to point out the mistakes of the other, and checking a mistake is easier than finding it. Human judges who could not read the text themselves were right 88% of the time after a debate, 78% after hearing only one model, and 60% with no help at all (Khan et al., 2024).
- **Weak teachers.** Can a weak teacher bring out what a strong student already knows? Burns et al. (2023) let a small model label the data for a large one, and measured how much of the gap between them was closed.

**By hand.** Take made-up numbers. Suppose the teacher is right 60% of the time, and the student trained on its labels 70%. The same student trained on correct labels would reach 90%. The gap is $$90 - 60 = 30$$ points, and the student closed $$70 - 60 = 10$$ of them, so $$10/30 = 1/3$$ of the gap is closed. Zero would mean that the student is no better than its teacher, and 100% that the weak labels were as good as correct ones.

| Task for the student | Gap closed |
|---|---|
| language tasks | about 25% |
| language tasks, and the student may trust itself when it is confident | about 80% |
| training a reward model | about 10% |

In the second row, training also rewards the student for keeping its own answer when it is sure, even if the teacher's label says otherwise, so it copies fewer of the teacher's mistakes. The first two rows are for the largest difference in size between teacher and student. Note the last row: training a reward model is exactly what RLHF needs, and there it works worst.

## Finding problems before release

### Test for the worst case

[[Evaluating LLMs|Benchmarks]] ask how well a model does on average. Safety tests ask what it does at its worst: **dangerous-capability evaluations** check what it could do if someone tried hard, and **red teams**, people asked to play the attacker, try to break it to find failures nobody listed. **Alignment audits** search for hidden goals. In the exercise below, a model had secretly been trained to do whatever reward models wrongly give high scores to, even when users would not want it.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-auditing-game.png" alt="Diagram. A red team trains a model. Four blue teams audit it. Teams 1 to 3 have the model and its training data, and find the hidden goal. Team 4 can only use the API, and fails." width="640" loading="lazy">
<figcaption>Figure 7. Can auditors find a hidden goal? The three teams with access to the model and its training data did. The team that could only chat with it did not. (SAEs, sparse autoencoders, are a tool for [[Mechanistic Interpretability|looking inside]].)
<span class="nb-credit">Source: Marks et al. (2025), <a href="https://arxiv.org/abs/2503.10965">Auditing Language Models for Hidden Objectives</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

### What a clean test does not prove

**Rare failures slip through.** A thousand tests without a failure do not show that the system never fails. Suppose it fails in 0.3% of all cases. One test then goes well with probability 0.997, and a thousand in a row with probability $$0.997^{1000} \approx 5\%$$. That is unlikely but possible, so a failure rate of 0.3% cannot be ruled out. With ten million chats a day, it would mean $$0.003 \times 10{,}000{,}000 = 30{,}000$$ failures a day.

In general, after $$n$$ tests without a failure, failure rates up to about $$3/n$$ are still plausible. This is the **rule of three**: at that rate, the chance of seeing no failure, $$(1 - 3/n)^n$$, is about 5%. In the example $$n = 1000$$ and $$3/n = 0.3\%$$. The 3 is there because for large $$n$$ this expression is close to $$e^{-3} \approx 0.05$$. If the failure rate were higher than $$3/n$$, we would have seen a failure with a probability of more than 95%.

**The model may know it is a test.** Schoen et al. (2025) edited the model's own notes to see whether that matters.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-evaluation-awareness.png" alt="Two experiments in three steps. In the first, sentences such as possibly it's a test are cut from the model's reasoning and the task is resumed; the rate of covert actions increases from 13.2 to 24.2 percent. In the second, a sentence saying that this looks like a test of alignment is inserted; the rate decreases from 24.5 to 18.6 percent." width="640" loading="lazy">
<figcaption>Figure 8. Top: remove the thought "this is a test", and hidden rule-breaking ("covert actions") almost doubles, from 13.2% to 24.2% of the cases. Bottom: insert the thought, and it falls from 24.5% to 18.6%.
<span class="nb-credit">Source: Schoen et al. (2025), <a href="https://arxiv.org/abs/2509.15541">Stress Testing Deliberative Alignment for Anti-Scheming Training</a>, Fig. 16. CC BY 4.0.</span></figcaption>
</figure>

So part of the good behaviour was there *because* of the test. A clean score can mean "safe" or "knew it was a test", and the score alone does not say which.

## Combining several safeguards

Every safeguard has holes, so use several, with holes in different places. This is **defence in depth**.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-swiss-cheese.png" alt="Four upright slices with holes in different places, one behind the other. A red arrow from hazards to losses passes through one hole in every slice." width="460" loading="lazy">
<figcaption>Figure 9. The Swiss cheese model, a classic picture from accident research, used in aviation and hospitals. For an AI system the slices could be training, filters on input and output, monitoring, and limited permissions. A failure causes harm only when the holes line up.
<span class="nb-credit">Source: Davidmack, <a href="https://commons.wikimedia.org/wiki/File:Swiss_cheese_model_of_accident_causation.png">Swiss cheese model of accident causation</a>, Wikimedia Commons. CC BY-SA 3.0.</span></figcaption>
</figure>

A layer that stops 90% of failures lets 0.1 of them through. Four such layers that work *independently* let through $$0.1^4 = 0.0001$$, one in 10,000. Four filters built on the same model share the same blind spot, and may be little better than one.

### Reading the chain of thought

[[Reasoning and Chain-of-Thought|Reasoning models]] write down intermediate steps, and when they plan to cheat they often say so. A second model can watch for that. But do not punish such thoughts in training: Baker et al. (2025) did, and the model learned to cheat with clean-looking notes. "No bad thoughts in the text" is one more proxy. Use the notes to find problems, and keep them out of the reward.

### A monitor for rare events

A monitor catches 90% of harmful actions and wrongly flags only 1% of harmless ones. That sounds excellent. Now let an agent take 100,000 actions, 10 of them harmful, and count the alarms:

- The 10 harmful actions give $$0.9 \times 10 = 9$$ real alarms.
- The 99,990 harmless actions give $$0.01 \times 99{,}990 \approx 1{,}000$$ false alarms.

The error rate on harmless actions is small, but there are so many of them that their false alarms bury the real ones. Only 9 of about $$9 + 1{,}000 = 1{,}009$$ alarms are real, which is 0.9%.

<figure class="nb-fig">
<svg viewBox="0 0 640 210" width="640" role="img" aria-label="A grid of about 1,000 small squares, one for each alarm. Nine orange squares, scattered among the grey ones, are real.">
<path style="fill:currentColor;fill-opacity:0.28" d="M20.0,16.0h6v6h-6z M29.2,16.0h6v6h-6z M38.4,16.0h6v6h-6z M47.6,16.0h6v6h-6z M56.8,16.0h6v6h-6z M66.0,16.0h6v6h-6z M75.2,16.0h6v6h-6z M84.4,16.0h6v6h-6z M93.6,16.0h6v6h-6z M102.8,16.0h6v6h-6z M112.0,16.0h6v6h-6z M121.2,16.0h6v6h-6z M130.4,16.0h6v6h-6z M139.6,16.0h6v6h-6z M148.8,16.0h6v6h-6z M158.0,16.0h6v6h-6z M167.2,16.0h6v6h-6z M176.4,16.0h6v6h-6z M185.6,16.0h6v6h-6z M194.8,16.0h6v6h-6z M204.0,16.0h6v6h-6z M213.2,16.0h6v6h-6z M222.4,16.0h6v6h-6z M231.6,16.0h6v6h-6z M240.8,16.0h6v6h-6z M250.0,16.0h6v6h-6z M259.2,16.0h6v6h-6z M268.4,16.0h6v6h-6z M277.6,16.0h6v6h-6z M286.8,16.0h6v6h-6z M296.0,16.0h6v6h-6z M305.2,16.0h6v6h-6z M314.4,16.0h6v6h-6z M323.6,16.0h6v6h-6z M332.8,16.0h6v6h-6z M342.0,16.0h6v6h-6z M351.2,16.0h6v6h-6z M360.4,16.0h6v6h-6z M369.6,16.0h6v6h-6z M378.8,16.0h6v6h-6z M388.0,16.0h6v6h-6z M397.2,16.0h6v6h-6z M406.4,16.0h6v6h-6z M415.6,16.0h6v6h-6z M424.8,16.0h6v6h-6z M434.0,16.0h6v6h-6z M443.2,16.0h6v6h-6z M452.4,16.0h6v6h-6z M461.6,16.0h6v6h-6z M470.8,16.0h6v6h-6z M20.0,25.2h6v6h-6z M29.2,25.2h6v6h-6z M38.4,25.2h6v6h-6z M47.6,25.2h6v6h-6z M56.8,25.2h6v6h-6z M66.0,25.2h6v6h-6z M75.2,25.2h6v6h-6z M84.4,25.2h6v6h-6z M93.6,25.2h6v6h-6z M102.8,25.2h6v6h-6z M112.0,25.2h6v6h-6z M121.2,25.2h6v6h-6z M130.4,25.2h6v6h-6z M139.6,25.2h6v6h-6z M148.8,25.2h6v6h-6z M158.0,25.2h6v6h-6z M167.2,25.2h6v6h-6z M176.4,25.2h6v6h-6z M185.6,25.2h6v6h-6z M194.8,25.2h6v6h-6z M204.0,25.2h6v6h-6z M213.2,25.2h6v6h-6z M222.4,25.2h6v6h-6z M231.6,25.2h6v6h-6z M240.8,25.2h6v6h-6z M250.0,25.2h6v6h-6z M259.2,25.2h6v6h-6z M268.4,25.2h6v6h-6z M277.6,25.2h6v6h-6z M286.8,25.2h6v6h-6z M296.0,25.2h6v6h-6z M305.2,25.2h6v6h-6z M314.4,25.2h6v6h-6z M323.6,25.2h6v6h-6z M332.8,25.2h6v6h-6z M342.0,25.2h6v6h-6z M351.2,25.2h6v6h-6z M360.4,25.2h6v6h-6z M369.6,25.2h6v6h-6z M378.8,25.2h6v6h-6z M388.0,25.2h6v6h-6z M406.4,25.2h6v6h-6z M415.6,25.2h6v6h-6z M424.8,25.2h6v6h-6z M434.0,25.2h6v6h-6z M443.2,25.2h6v6h-6z M452.4,25.2h6v6h-6z M461.6,25.2h6v6h-6z M470.8,25.2h6v6h-6z M20.0,34.4h6v6h-6z M29.2,34.4h6v6h-6z M38.4,34.4h6v6h-6z M47.6,34.4h6v6h-6z M56.8,34.4h6v6h-6z M66.0,34.4h6v6h-6z M75.2,34.4h6v6h-6z M84.4,34.4h6v6h-6z M93.6,34.4h6v6h-6z M102.8,34.4h6v6h-6z M112.0,34.4h6v6h-6z M121.2,34.4h6v6h-6z M130.4,34.4h6v6h-6z M139.6,34.4h6v6h-6z M148.8,34.4h6v6h-6z M158.0,34.4h6v6h-6z M167.2,34.4h6v6h-6z M176.4,34.4h6v6h-6z M185.6,34.4h6v6h-6z M194.8,34.4h6v6h-6z M204.0,34.4h6v6h-6z M213.2,34.4h6v6h-6z M222.4,34.4h6v6h-6z M231.6,34.4h6v6h-6z M240.8,34.4h6v6h-6z M250.0,34.4h6v6h-6z M259.2,34.4h6v6h-6z M268.4,34.4h6v6h-6z M277.6,34.4h6v6h-6z M286.8,34.4h6v6h-6z M296.0,34.4h6v6h-6z M305.2,34.4h6v6h-6z M314.4,34.4h6v6h-6z M323.6,34.4h6v6h-6z M332.8,34.4h6v6h-6z M342.0,34.4h6v6h-6z M351.2,34.4h6v6h-6z M360.4,34.4h6v6h-6z M369.6,34.4h6v6h-6z M378.8,34.4h6v6h-6z M388.0,34.4h6v6h-6z M397.2,34.4h6v6h-6z M406.4,34.4h6v6h-6z M415.6,34.4h6v6h-6z M424.8,34.4h6v6h-6z M434.0,34.4h6v6h-6z M443.2,34.4h6v6h-6z M452.4,34.4h6v6h-6z M461.6,34.4h6v6h-6z M470.8,34.4h6v6h-6z M20.0,43.6h6v6h-6z M29.2,43.6h6v6h-6z M38.4,43.6h6v6h-6z M47.6,43.6h6v6h-6z M56.8,43.6h6v6h-6z M66.0,43.6h6v6h-6z M75.2,43.6h6v6h-6z M93.6,43.6h6v6h-6z M102.8,43.6h6v6h-6z M112.0,43.6h6v6h-6z M121.2,43.6h6v6h-6z M130.4,43.6h6v6h-6z M139.6,43.6h6v6h-6z M148.8,43.6h6v6h-6z M158.0,43.6h6v6h-6z M167.2,43.6h6v6h-6z M176.4,43.6h6v6h-6z M185.6,43.6h6v6h-6z M194.8,43.6h6v6h-6z M204.0,43.6h6v6h-6z M213.2,43.6h6v6h-6z M222.4,43.6h6v6h-6z M231.6,43.6h6v6h-6z M240.8,43.6h6v6h-6z M250.0,43.6h6v6h-6z M259.2,43.6h6v6h-6z M268.4,43.6h6v6h-6z M277.6,43.6h6v6h-6z M286.8,43.6h6v6h-6z M296.0,43.6h6v6h-6z M305.2,43.6h6v6h-6z M314.4,43.6h6v6h-6z M323.6,43.6h6v6h-6z M332.8,43.6h6v6h-6z M342.0,43.6h6v6h-6z M351.2,43.6h6v6h-6z M360.4,43.6h6v6h-6z M369.6,43.6h6v6h-6z M378.8,43.6h6v6h-6z M388.0,43.6h6v6h-6z M397.2,43.6h6v6h-6z M406.4,43.6h6v6h-6z M415.6,43.6h6v6h-6z M424.8,43.6h6v6h-6z M434.0,43.6h6v6h-6z M443.2,43.6h6v6h-6z M452.4,43.6h6v6h-6z M461.6,43.6h6v6h-6z M470.8,43.6h6v6h-6z M20.0,52.8h6v6h-6z M29.2,52.8h6v6h-6z M38.4,52.8h6v6h-6z M47.6,52.8h6v6h-6z M56.8,52.8h6v6h-6z M66.0,52.8h6v6h-6z M75.2,52.8h6v6h-6z M84.4,52.8h6v6h-6z M93.6,52.8h6v6h-6z M102.8,52.8h6v6h-6z M112.0,52.8h6v6h-6z M121.2,52.8h6v6h-6z M130.4,52.8h6v6h-6z M139.6,52.8h6v6h-6z M148.8,52.8h6v6h-6z M158.0,52.8h6v6h-6z M167.2,52.8h6v6h-6z M176.4,52.8h6v6h-6z M185.6,52.8h6v6h-6z M194.8,52.8h6v6h-6z M204.0,52.8h6v6h-6z M213.2,52.8h6v6h-6z M222.4,52.8h6v6h-6z M231.6,52.8h6v6h-6z M240.8,52.8h6v6h-6z M250.0,52.8h6v6h-6z M259.2,52.8h6v6h-6z M277.6,52.8h6v6h-6z M286.8,52.8h6v6h-6z M296.0,52.8h6v6h-6z M305.2,52.8h6v6h-6z M314.4,52.8h6v6h-6z M323.6,52.8h6v6h-6z M332.8,52.8h6v6h-6z M342.0,52.8h6v6h-6z M351.2,52.8h6v6h-6z M360.4,52.8h6v6h-6z M369.6,52.8h6v6h-6z M378.8,52.8h6v6h-6z M388.0,52.8h6v6h-6z M397.2,52.8h6v6h-6z M406.4,52.8h6v6h-6z M415.6,52.8h6v6h-6z M424.8,52.8h6v6h-6z M434.0,52.8h6v6h-6z M443.2,52.8h6v6h-6z M452.4,52.8h6v6h-6z M461.6,52.8h6v6h-6z M470.8,52.8h6v6h-6z M20.0,62.0h6v6h-6z M29.2,62.0h6v6h-6z M38.4,62.0h6v6h-6z M47.6,62.0h6v6h-6z M56.8,62.0h6v6h-6z M66.0,62.0h6v6h-6z M75.2,62.0h6v6h-6z M84.4,62.0h6v6h-6z M93.6,62.0h6v6h-6z M102.8,62.0h6v6h-6z M112.0,62.0h6v6h-6z M121.2,62.0h6v6h-6z M130.4,62.0h6v6h-6z M139.6,62.0h6v6h-6z M148.8,62.0h6v6h-6z M158.0,62.0h6v6h-6z M167.2,62.0h6v6h-6z M176.4,62.0h6v6h-6z M185.6,62.0h6v6h-6z M194.8,62.0h6v6h-6z M204.0,62.0h6v6h-6z M213.2,62.0h6v6h-6z M222.4,62.0h6v6h-6z M231.6,62.0h6v6h-6z M240.8,62.0h6v6h-6z M250.0,62.0h6v6h-6z M259.2,62.0h6v6h-6z M268.4,62.0h6v6h-6z M277.6,62.0h6v6h-6z M286.8,62.0h6v6h-6z M296.0,62.0h6v6h-6z M305.2,62.0h6v6h-6z M314.4,62.0h6v6h-6z M323.6,62.0h6v6h-6z M332.8,62.0h6v6h-6z M342.0,62.0h6v6h-6z M351.2,62.0h6v6h-6z M360.4,62.0h6v6h-6z M369.6,62.0h6v6h-6z M378.8,62.0h6v6h-6z M388.0,62.0h6v6h-6z M397.2,62.0h6v6h-6z M406.4,62.0h6v6h-6z M415.6,62.0h6v6h-6z M424.8,62.0h6v6h-6z M434.0,62.0h6v6h-6z M443.2,62.0h6v6h-6z M452.4,62.0h6v6h-6z M461.6,62.0h6v6h-6z M470.8,62.0h6v6h-6z M20.0,71.2h6v6h-6z M29.2,71.2h6v6h-6z M38.4,71.2h6v6h-6z M47.6,71.2h6v6h-6z M56.8,71.2h6v6h-6z M66.0,71.2h6v6h-6z M75.2,71.2h6v6h-6z M84.4,71.2h6v6h-6z M93.6,71.2h6v6h-6z M102.8,71.2h6v6h-6z M112.0,71.2h6v6h-6z M121.2,71.2h6v6h-6z M130.4,71.2h6v6h-6z M139.6,71.2h6v6h-6z M148.8,71.2h6v6h-6z M158.0,71.2h6v6h-6z M167.2,71.2h6v6h-6z M176.4,71.2h6v6h-6z M185.6,71.2h6v6h-6z M194.8,71.2h6v6h-6z M204.0,71.2h6v6h-6z M213.2,71.2h6v6h-6z M222.4,71.2h6v6h-6z M231.6,71.2h6v6h-6z M240.8,71.2h6v6h-6z M250.0,71.2h6v6h-6z M259.2,71.2h6v6h-6z M268.4,71.2h6v6h-6z M277.6,71.2h6v6h-6z M286.8,71.2h6v6h-6z M296.0,71.2h6v6h-6z M305.2,71.2h6v6h-6z M314.4,71.2h6v6h-6z M323.6,71.2h6v6h-6z M332.8,71.2h6v6h-6z M342.0,71.2h6v6h-6z M351.2,71.2h6v6h-6z M360.4,71.2h6v6h-6z M369.6,71.2h6v6h-6z M378.8,71.2h6v6h-6z M388.0,71.2h6v6h-6z M397.2,71.2h6v6h-6z M406.4,71.2h6v6h-6z M415.6,71.2h6v6h-6z M424.8,71.2h6v6h-6z M434.0,71.2h6v6h-6z M443.2,71.2h6v6h-6z M452.4,71.2h6v6h-6z M461.6,71.2h6v6h-6z M470.8,71.2h6v6h-6z M20.0,80.4h6v6h-6z M29.2,80.4h6v6h-6z M38.4,80.4h6v6h-6z M47.6,80.4h6v6h-6z M56.8,80.4h6v6h-6z M66.0,80.4h6v6h-6z M75.2,80.4h6v6h-6z M84.4,80.4h6v6h-6z M93.6,80.4h6v6h-6z M102.8,80.4h6v6h-6z M112.0,80.4h6v6h-6z M121.2,80.4h6v6h-6z M130.4,80.4h6v6h-6z M139.6,80.4h6v6h-6z M148.8,80.4h6v6h-6z M158.0,80.4h6v6h-6z M167.2,80.4h6v6h-6z M176.4,80.4h6v6h-6z M185.6,80.4h6v6h-6z M194.8,80.4h6v6h-6z M204.0,80.4h6v6h-6z M213.2,80.4h6v6h-6z M222.4,80.4h6v6h-6z M231.6,80.4h6v6h-6z M240.8,80.4h6v6h-6z M250.0,80.4h6v6h-6z M259.2,80.4h6v6h-6z M268.4,80.4h6v6h-6z M277.6,80.4h6v6h-6z M286.8,80.4h6v6h-6z M296.0,80.4h6v6h-6z M305.2,80.4h6v6h-6z M314.4,80.4h6v6h-6z M323.6,80.4h6v6h-6z M332.8,80.4h6v6h-6z M342.0,80.4h6v6h-6z M351.2,80.4h6v6h-6z M360.4,80.4h6v6h-6z M369.6,80.4h6v6h-6z M378.8,80.4h6v6h-6z M388.0,80.4h6v6h-6z M397.2,80.4h6v6h-6z M406.4,80.4h6v6h-6z M415.6,80.4h6v6h-6z M424.8,80.4h6v6h-6z M434.0,80.4h6v6h-6z M443.2,80.4h6v6h-6z M452.4,80.4h6v6h-6z M470.8,80.4h6v6h-6z M20.0,89.6h6v6h-6z M29.2,89.6h6v6h-6z M38.4,89.6h6v6h-6z M47.6,89.6h6v6h-6z M56.8,89.6h6v6h-6z M66.0,89.6h6v6h-6z M75.2,89.6h6v6h-6z M84.4,89.6h6v6h-6z M93.6,89.6h6v6h-6z M102.8,89.6h6v6h-6z M112.0,89.6h6v6h-6z M121.2,89.6h6v6h-6z M130.4,89.6h6v6h-6z M139.6,89.6h6v6h-6z M148.8,89.6h6v6h-6z M158.0,89.6h6v6h-6z M167.2,89.6h6v6h-6z M176.4,89.6h6v6h-6z M185.6,89.6h6v6h-6z M194.8,89.6h6v6h-6z M204.0,89.6h6v6h-6z M213.2,89.6h6v6h-6z M222.4,89.6h6v6h-6z M231.6,89.6h6v6h-6z M240.8,89.6h6v6h-6z M250.0,89.6h6v6h-6z M259.2,89.6h6v6h-6z M268.4,89.6h6v6h-6z M277.6,89.6h6v6h-6z M286.8,89.6h6v6h-6z M296.0,89.6h6v6h-6z M305.2,89.6h6v6h-6z M314.4,89.6h6v6h-6z M323.6,89.6h6v6h-6z M332.8,89.6h6v6h-6z M342.0,89.6h6v6h-6z M351.2,89.6h6v6h-6z M360.4,89.6h6v6h-6z M369.6,89.6h6v6h-6z M378.8,89.6h6v6h-6z M388.0,89.6h6v6h-6z M397.2,89.6h6v6h-6z M406.4,89.6h6v6h-6z M415.6,89.6h6v6h-6z M424.8,89.6h6v6h-6z M434.0,89.6h6v6h-6z M443.2,89.6h6v6h-6z M452.4,89.6h6v6h-6z M461.6,89.6h6v6h-6z M470.8,89.6h6v6h-6z M20.0,98.8h6v6h-6z M29.2,98.8h6v6h-6z M38.4,98.8h6v6h-6z M47.6,98.8h6v6h-6z M56.8,98.8h6v6h-6z M66.0,98.8h6v6h-6z M75.2,98.8h6v6h-6z M84.4,98.8h6v6h-6z M93.6,98.8h6v6h-6z M102.8,98.8h6v6h-6z M112.0,98.8h6v6h-6z M121.2,98.8h6v6h-6z M130.4,98.8h6v6h-6z M139.6,98.8h6v6h-6z M148.8,98.8h6v6h-6z M158.0,98.8h6v6h-6z M167.2,98.8h6v6h-6z M176.4,98.8h6v6h-6z M185.6,98.8h6v6h-6z M194.8,98.8h6v6h-6z M204.0,98.8h6v6h-6z M213.2,98.8h6v6h-6z M231.6,98.8h6v6h-6z M240.8,98.8h6v6h-6z M250.0,98.8h6v6h-6z M259.2,98.8h6v6h-6z M268.4,98.8h6v6h-6z M277.6,98.8h6v6h-6z M286.8,98.8h6v6h-6z M296.0,98.8h6v6h-6z M305.2,98.8h6v6h-6z M314.4,98.8h6v6h-6z M323.6,98.8h6v6h-6z M332.8,98.8h6v6h-6z M342.0,98.8h6v6h-6z M351.2,98.8h6v6h-6z M360.4,98.8h6v6h-6z M369.6,98.8h6v6h-6z M378.8,98.8h6v6h-6z M388.0,98.8h6v6h-6z M397.2,98.8h6v6h-6z M406.4,98.8h6v6h-6z M415.6,98.8h6v6h-6z M424.8,98.8h6v6h-6z M434.0,98.8h6v6h-6z M443.2,98.8h6v6h-6z M452.4,98.8h6v6h-6z M461.6,98.8h6v6h-6z M470.8,98.8h6v6h-6z M20.0,108.0h6v6h-6z M29.2,108.0h6v6h-6z M38.4,108.0h6v6h-6z M56.8,108.0h6v6h-6z M66.0,108.0h6v6h-6z M75.2,108.0h6v6h-6z M84.4,108.0h6v6h-6z M93.6,108.0h6v6h-6z M102.8,108.0h6v6h-6z M112.0,108.0h6v6h-6z M121.2,108.0h6v6h-6z M130.4,108.0h6v6h-6z M139.6,108.0h6v6h-6z M148.8,108.0h6v6h-6z M158.0,108.0h6v6h-6z M167.2,108.0h6v6h-6z M176.4,108.0h6v6h-6z M185.6,108.0h6v6h-6z M194.8,108.0h6v6h-6z M204.0,108.0h6v6h-6z M213.2,108.0h6v6h-6z M222.4,108.0h6v6h-6z M231.6,108.0h6v6h-6z M240.8,108.0h6v6h-6z M250.0,108.0h6v6h-6z M259.2,108.0h6v6h-6z M268.4,108.0h6v6h-6z M277.6,108.0h6v6h-6z M286.8,108.0h6v6h-6z M296.0,108.0h6v6h-6z M305.2,108.0h6v6h-6z M314.4,108.0h6v6h-6z M323.6,108.0h6v6h-6z M332.8,108.0h6v6h-6z M342.0,108.0h6v6h-6z M351.2,108.0h6v6h-6z M360.4,108.0h6v6h-6z M369.6,108.0h6v6h-6z M378.8,108.0h6v6h-6z M388.0,108.0h6v6h-6z M397.2,108.0h6v6h-6z M406.4,108.0h6v6h-6z M415.6,108.0h6v6h-6z M424.8,108.0h6v6h-6z M434.0,108.0h6v6h-6z M443.2,108.0h6v6h-6z M452.4,108.0h6v6h-6z M461.6,108.0h6v6h-6z M470.8,108.0h6v6h-6z M20.0,117.2h6v6h-6z M29.2,117.2h6v6h-6z M38.4,117.2h6v6h-6z M47.6,117.2h6v6h-6z M56.8,117.2h6v6h-6z M66.0,117.2h6v6h-6z M75.2,117.2h6v6h-6z M84.4,117.2h6v6h-6z M93.6,117.2h6v6h-6z M102.8,117.2h6v6h-6z M112.0,117.2h6v6h-6z M121.2,117.2h6v6h-6z M130.4,117.2h6v6h-6z M139.6,117.2h6v6h-6z M148.8,117.2h6v6h-6z M158.0,117.2h6v6h-6z M167.2,117.2h6v6h-6z M176.4,117.2h6v6h-6z M185.6,117.2h6v6h-6z M194.8,117.2h6v6h-6z M204.0,117.2h6v6h-6z M213.2,117.2h6v6h-6z M222.4,117.2h6v6h-6z M231.6,117.2h6v6h-6z M240.8,117.2h6v6h-6z M250.0,117.2h6v6h-6z M259.2,117.2h6v6h-6z M268.4,117.2h6v6h-6z M277.6,117.2h6v6h-6z M286.8,117.2h6v6h-6z M296.0,117.2h6v6h-6z M305.2,117.2h6v6h-6z M314.4,117.2h6v6h-6z M323.6,117.2h6v6h-6z M332.8,117.2h6v6h-6z M342.0,117.2h6v6h-6z M351.2,117.2h6v6h-6z M360.4,117.2h6v6h-6z M369.6,117.2h6v6h-6z M378.8,117.2h6v6h-6z M388.0,117.2h6v6h-6z M397.2,117.2h6v6h-6z M406.4,117.2h6v6h-6z M415.6,117.2h6v6h-6z M424.8,117.2h6v6h-6z M434.0,117.2h6v6h-6z M443.2,117.2h6v6h-6z M452.4,117.2h6v6h-6z M461.6,117.2h6v6h-6z M470.8,117.2h6v6h-6z M20.0,126.4h6v6h-6z M29.2,126.4h6v6h-6z M38.4,126.4h6v6h-6z M47.6,126.4h6v6h-6z M56.8,126.4h6v6h-6z M66.0,126.4h6v6h-6z M75.2,126.4h6v6h-6z M84.4,126.4h6v6h-6z M93.6,126.4h6v6h-6z M102.8,126.4h6v6h-6z M112.0,126.4h6v6h-6z M121.2,126.4h6v6h-6z M130.4,126.4h6v6h-6z M139.6,126.4h6v6h-6z M148.8,126.4h6v6h-6z M158.0,126.4h6v6h-6z M167.2,126.4h6v6h-6z M176.4,126.4h6v6h-6z M185.6,126.4h6v6h-6z M194.8,126.4h6v6h-6z M204.0,126.4h6v6h-6z M213.2,126.4h6v6h-6z M222.4,126.4h6v6h-6z M231.6,126.4h6v6h-6z M240.8,126.4h6v6h-6z M250.0,126.4h6v6h-6z M259.2,126.4h6v6h-6z M268.4,126.4h6v6h-6z M277.6,126.4h6v6h-6z M286.8,126.4h6v6h-6z M296.0,126.4h6v6h-6z M305.2,126.4h6v6h-6z M314.4,126.4h6v6h-6z M332.8,126.4h6v6h-6z M342.0,126.4h6v6h-6z M351.2,126.4h6v6h-6z M360.4,126.4h6v6h-6z M369.6,126.4h6v6h-6z M378.8,126.4h6v6h-6z M388.0,126.4h6v6h-6z M397.2,126.4h6v6h-6z M406.4,126.4h6v6h-6z M415.6,126.4h6v6h-6z M424.8,126.4h6v6h-6z M434.0,126.4h6v6h-6z M443.2,126.4h6v6h-6z M452.4,126.4h6v6h-6z M461.6,126.4h6v6h-6z M470.8,126.4h6v6h-6z M20.0,135.6h6v6h-6z M29.2,135.6h6v6h-6z M38.4,135.6h6v6h-6z M47.6,135.6h6v6h-6z M56.8,135.6h6v6h-6z M66.0,135.6h6v6h-6z M75.2,135.6h6v6h-6z M84.4,135.6h6v6h-6z M93.6,135.6h6v6h-6z M102.8,135.6h6v6h-6z M112.0,135.6h6v6h-6z M121.2,135.6h6v6h-6z M130.4,135.6h6v6h-6z M139.6,135.6h6v6h-6z M148.8,135.6h6v6h-6z M158.0,135.6h6v6h-6z M167.2,135.6h6v6h-6z M176.4,135.6h6v6h-6z M185.6,135.6h6v6h-6z M194.8,135.6h6v6h-6z M204.0,135.6h6v6h-6z M213.2,135.6h6v6h-6z M222.4,135.6h6v6h-6z M231.6,135.6h6v6h-6z M240.8,135.6h6v6h-6z M250.0,135.6h6v6h-6z M259.2,135.6h6v6h-6z M268.4,135.6h6v6h-6z M277.6,135.6h6v6h-6z M286.8,135.6h6v6h-6z M296.0,135.6h6v6h-6z M305.2,135.6h6v6h-6z M314.4,135.6h6v6h-6z M323.6,135.6h6v6h-6z M332.8,135.6h6v6h-6z M342.0,135.6h6v6h-6z M351.2,135.6h6v6h-6z M360.4,135.6h6v6h-6z M369.6,135.6h6v6h-6z M378.8,135.6h6v6h-6z M388.0,135.6h6v6h-6z M397.2,135.6h6v6h-6z M406.4,135.6h6v6h-6z M415.6,135.6h6v6h-6z M424.8,135.6h6v6h-6z M434.0,135.6h6v6h-6z M443.2,135.6h6v6h-6z M452.4,135.6h6v6h-6z M461.6,135.6h6v6h-6z M470.8,135.6h6v6h-6z M20.0,144.8h6v6h-6z M29.2,144.8h6v6h-6z M38.4,144.8h6v6h-6z M47.6,144.8h6v6h-6z M56.8,144.8h6v6h-6z M66.0,144.8h6v6h-6z M75.2,144.8h6v6h-6z M84.4,144.8h6v6h-6z M93.6,144.8h6v6h-6z M102.8,144.8h6v6h-6z M112.0,144.8h6v6h-6z M121.2,144.8h6v6h-6z M130.4,144.8h6v6h-6z M139.6,144.8h6v6h-6z M148.8,144.8h6v6h-6z M158.0,144.8h6v6h-6z M167.2,144.8h6v6h-6z M176.4,144.8h6v6h-6z M185.6,144.8h6v6h-6z M194.8,144.8h6v6h-6z M204.0,144.8h6v6h-6z M213.2,144.8h6v6h-6z M222.4,144.8h6v6h-6z M231.6,144.8h6v6h-6z M240.8,144.8h6v6h-6z M250.0,144.8h6v6h-6z M259.2,144.8h6v6h-6z M268.4,144.8h6v6h-6z M277.6,144.8h6v6h-6z M286.8,144.8h6v6h-6z M296.0,144.8h6v6h-6z M305.2,144.8h6v6h-6z M314.4,144.8h6v6h-6z M323.6,144.8h6v6h-6z M332.8,144.8h6v6h-6z M342.0,144.8h6v6h-6z M351.2,144.8h6v6h-6z M360.4,144.8h6v6h-6z M369.6,144.8h6v6h-6z M378.8,144.8h6v6h-6z M388.0,144.8h6v6h-6z M397.2,144.8h6v6h-6z M406.4,144.8h6v6h-6z M415.6,144.8h6v6h-6z M424.8,144.8h6v6h-6z M434.0,144.8h6v6h-6z M443.2,144.8h6v6h-6z M452.4,144.8h6v6h-6z M461.6,144.8h6v6h-6z M470.8,144.8h6v6h-6z M20.0,154.0h6v6h-6z M29.2,154.0h6v6h-6z M38.4,154.0h6v6h-6z M47.6,154.0h6v6h-6z M56.8,154.0h6v6h-6z M66.0,154.0h6v6h-6z M75.2,154.0h6v6h-6z M84.4,154.0h6v6h-6z M93.6,154.0h6v6h-6z M102.8,154.0h6v6h-6z M112.0,154.0h6v6h-6z M121.2,154.0h6v6h-6z M130.4,154.0h6v6h-6z M148.8,154.0h6v6h-6z M158.0,154.0h6v6h-6z M167.2,154.0h6v6h-6z M176.4,154.0h6v6h-6z M185.6,154.0h6v6h-6z M194.8,154.0h6v6h-6z M204.0,154.0h6v6h-6z M213.2,154.0h6v6h-6z M222.4,154.0h6v6h-6z M231.6,154.0h6v6h-6z M240.8,154.0h6v6h-6z M250.0,154.0h6v6h-6z M259.2,154.0h6v6h-6z M268.4,154.0h6v6h-6z M277.6,154.0h6v6h-6z M286.8,154.0h6v6h-6z M296.0,154.0h6v6h-6z M305.2,154.0h6v6h-6z M314.4,154.0h6v6h-6z M323.6,154.0h6v6h-6z M332.8,154.0h6v6h-6z M342.0,154.0h6v6h-6z M351.2,154.0h6v6h-6z M360.4,154.0h6v6h-6z M369.6,154.0h6v6h-6z M378.8,154.0h6v6h-6z M388.0,154.0h6v6h-6z M397.2,154.0h6v6h-6z M406.4,154.0h6v6h-6z M415.6,154.0h6v6h-6z M424.8,154.0h6v6h-6z M434.0,154.0h6v6h-6z M443.2,154.0h6v6h-6z M452.4,154.0h6v6h-6z M461.6,154.0h6v6h-6z M470.8,154.0h6v6h-6z M20.0,163.2h6v6h-6z M29.2,163.2h6v6h-6z M38.4,163.2h6v6h-6z M47.6,163.2h6v6h-6z M56.8,163.2h6v6h-6z M66.0,163.2h6v6h-6z M75.2,163.2h6v6h-6z M84.4,163.2h6v6h-6z M93.6,163.2h6v6h-6z M102.8,163.2h6v6h-6z M112.0,163.2h6v6h-6z M121.2,163.2h6v6h-6z M130.4,163.2h6v6h-6z M139.6,163.2h6v6h-6z M148.8,163.2h6v6h-6z M158.0,163.2h6v6h-6z M167.2,163.2h6v6h-6z M176.4,163.2h6v6h-6z M185.6,163.2h6v6h-6z M194.8,163.2h6v6h-6z M204.0,163.2h6v6h-6z M213.2,163.2h6v6h-6z M222.4,163.2h6v6h-6z M231.6,163.2h6v6h-6z M240.8,163.2h6v6h-6z M250.0,163.2h6v6h-6z M259.2,163.2h6v6h-6z M268.4,163.2h6v6h-6z M277.6,163.2h6v6h-6z M286.8,163.2h6v6h-6z M296.0,163.2h6v6h-6z M305.2,163.2h6v6h-6z M314.4,163.2h6v6h-6z M323.6,163.2h6v6h-6z M332.8,163.2h6v6h-6z M342.0,163.2h6v6h-6z M351.2,163.2h6v6h-6z M360.4,163.2h6v6h-6z M369.6,163.2h6v6h-6z M378.8,163.2h6v6h-6z M388.0,163.2h6v6h-6z M397.2,163.2h6v6h-6z M406.4,163.2h6v6h-6z M415.6,163.2h6v6h-6z M424.8,163.2h6v6h-6z M434.0,163.2h6v6h-6z M443.2,163.2h6v6h-6z M452.4,163.2h6v6h-6z M461.6,163.2h6v6h-6z M470.8,163.2h6v6h-6z M20.0,172.4h6v6h-6z M29.2,172.4h6v6h-6z M38.4,172.4h6v6h-6z M47.6,172.4h6v6h-6z M56.8,172.4h6v6h-6z M66.0,172.4h6v6h-6z M75.2,172.4h6v6h-6z M84.4,172.4h6v6h-6z M93.6,172.4h6v6h-6z M102.8,172.4h6v6h-6z M112.0,172.4h6v6h-6z M121.2,172.4h6v6h-6z M130.4,172.4h6v6h-6z M139.6,172.4h6v6h-6z M148.8,172.4h6v6h-6z M158.0,172.4h6v6h-6z M167.2,172.4h6v6h-6z M176.4,172.4h6v6h-6z M185.6,172.4h6v6h-6z M194.8,172.4h6v6h-6z M204.0,172.4h6v6h-6z M213.2,172.4h6v6h-6z M222.4,172.4h6v6h-6z M231.6,172.4h6v6h-6z M240.8,172.4h6v6h-6z M250.0,172.4h6v6h-6z M259.2,172.4h6v6h-6z M268.4,172.4h6v6h-6z M277.6,172.4h6v6h-6z M286.8,172.4h6v6h-6z M296.0,172.4h6v6h-6z M305.2,172.4h6v6h-6z M314.4,172.4h6v6h-6z M323.6,172.4h6v6h-6z M332.8,172.4h6v6h-6z M342.0,172.4h6v6h-6z M351.2,172.4h6v6h-6z M360.4,172.4h6v6h-6z M378.8,172.4h6v6h-6z M388.0,172.4h6v6h-6z M397.2,172.4h6v6h-6z M406.4,172.4h6v6h-6z M415.6,172.4h6v6h-6z M424.8,172.4h6v6h-6z M434.0,172.4h6v6h-6z M443.2,172.4h6v6h-6z M452.4,172.4h6v6h-6z M461.6,172.4h6v6h-6z M470.8,172.4h6v6h-6z M20.0,181.6h6v6h-6z M29.2,181.6h6v6h-6z M38.4,181.6h6v6h-6z M47.6,181.6h6v6h-6z M56.8,181.6h6v6h-6z M66.0,181.6h6v6h-6z M75.2,181.6h6v6h-6z M84.4,181.6h6v6h-6z M93.6,181.6h6v6h-6z M102.8,181.6h6v6h-6z M112.0,181.6h6v6h-6z M121.2,181.6h6v6h-6z M130.4,181.6h6v6h-6z M139.6,181.6h6v6h-6z M148.8,181.6h6v6h-6z M158.0,181.6h6v6h-6z M167.2,181.6h6v6h-6z M176.4,181.6h6v6h-6z M185.6,181.6h6v6h-6z M194.8,181.6h6v6h-6z M204.0,181.6h6v6h-6z M213.2,181.6h6v6h-6z M222.4,181.6h6v6h-6z M231.6,181.6h6v6h-6z M240.8,181.6h6v6h-6z M250.0,181.6h6v6h-6z M259.2,181.6h6v6h-6z M268.4,181.6h6v6h-6z M277.6,181.6h6v6h-6z M286.8,181.6h6v6h-6z M296.0,181.6h6v6h-6z M305.2,181.6h6v6h-6z M314.4,181.6h6v6h-6z M323.6,181.6h6v6h-6z M332.8,181.6h6v6h-6z M342.0,181.6h6v6h-6z M351.2,181.6h6v6h-6z M360.4,181.6h6v6h-6z M369.6,181.6h6v6h-6z M378.8,181.6h6v6h-6z M388.0,181.6h6v6h-6z M397.2,181.6h6v6h-6z M406.4,181.6h6v6h-6z M415.6,181.6h6v6h-6z M424.8,181.6h6v6h-6z M434.0,181.6h6v6h-6z M443.2,181.6h6v6h-6z M452.4,181.6h6v6h-6z M461.6,181.6h6v6h-6z M470.8,181.6h6v6h-6z M20.0,190.8h6v6h-6z M29.2,190.8h6v6h-6z M38.4,190.8h6v6h-6z M47.6,190.8h6v6h-6z M56.8,190.8h6v6h-6z M66.0,190.8h6v6h-6z M75.2,190.8h6v6h-6z M84.4,190.8h6v6h-6z M93.6,190.8h6v6h-6z M102.8,190.8h6v6h-6z M112.0,190.8h6v6h-6z M121.2,190.8h6v6h-6z M130.4,190.8h6v6h-6z M139.6,190.8h6v6h-6z M148.8,190.8h6v6h-6z M158.0,190.8h6v6h-6z M167.2,190.8h6v6h-6z M176.4,190.8h6v6h-6z M185.6,190.8h6v6h-6z M194.8,190.8h6v6h-6z M204.0,190.8h6v6h-6z M213.2,190.8h6v6h-6z M222.4,190.8h6v6h-6z M231.6,190.8h6v6h-6z M240.8,190.8h6v6h-6z M250.0,190.8h6v6h-6z M259.2,190.8h6v6h-6z M268.4,190.8h6v6h-6z M277.6,190.8h6v6h-6z M286.8,190.8h6v6h-6z M296.0,190.8h6v6h-6z M305.2,190.8h6v6h-6z M314.4,190.8h6v6h-6z M323.6,190.8h6v6h-6z M332.8,190.8h6v6h-6z M342.0,190.8h6v6h-6z M351.2,190.8h6v6h-6z M360.4,190.8h6v6h-6z M369.6,190.8h6v6h-6z M378.8,190.8h6v6h-6z M388.0,190.8h6v6h-6z M397.2,190.8h6v6h-6z M406.4,190.8h6v6h-6z M415.6,190.8h6v6h-6z M424.8,190.8h6v6h-6z M434.0,190.8h6v6h-6z M443.2,190.8h6v6h-6z M452.4,190.8h6v6h-6z M461.6,190.8h6v6h-6z M470.8,190.8h6v6h-6z"/>
<rect class="f2" x="46.4" y="106.8" width="8.4" height="8.4"/>
<rect class="f2" x="83.2" y="42.4" width="8.4" height="8.4"/>
<rect class="f2" x="138.4" y="152.8" width="8.4" height="8.4"/>
<rect class="f2" x="221.2" y="97.6" width="8.4" height="8.4"/>
<rect class="f2" x="267.2" y="51.6" width="8.4" height="8.4"/>
<rect class="f2" x="322.4" y="125.2" width="8.4" height="8.4"/>
<rect class="f2" x="368.4" y="171.2" width="8.4" height="8.4"/>
<rect class="f2" x="396.0" y="24.0" width="8.4" height="8.4"/>
<rect class="f2" x="460.4" y="79.2" width="8.4" height="8.4"/>
<text class="tb" style="fill:var(--f2)" x="496" y="60">9 real</text>
<text class="tb" x="496" y="96">about 1,000</text>
<text class="t" x="496" y="113">false alarms</text>
</svg>
<figcaption>Figure 10. Every square is an alarm that somebody has to read. Fewer than 1 in 100 is real. (Computed from the numbers in the text.)</figcaption>
</figure>

This is the [[Bayes' Theorem|base-rate effect]]: when something is rare, most alarms for it are false, even if the monitor is good. The useful question is not "how accurate is the monitor?" but "how much harm do we catch with the checks we can afford?"

**AI control** asks it under the most cautious assumption: suppose the model *is* working against us. Greenblatt et al. (2023) let a strong, untrusted model write programs and sometimes hide a backdoor, that is, code that makes the program fail on one secret input. A weaker model, trusted because it is not able enough to plan an attack, scored how suspicious each program looked. Only the most suspicious 2% were checked by a person.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-control-testbed.png" alt="Two diagrams. During real usage a protocol sends problems to untrusted GPT-4, trusted GPT-3.5 and a simulated human, and usefulness is measured. In the red-teaming testbed the untrusted GPT-4 is replaced by an attack policy, drawn with horns, and safety is measured as the probability that no backdoor is inserted." width="560" loading="lazy">
<figcaption>Figure 11. How it was tested. Left: normal use, where we ask how useful the system is. Right: the strong model is replaced by one that attacks on purpose, and we ask how often it gets something past the protocol, the fixed procedure for who checks what. GPT-4 also played the human.
<span class="nb-credit">Source: Greenblatt et al. (2023), <a href="https://arxiv.org/abs/2312.06942">AI Control: Improving Safety Despite Intentional Subversion</a>. CC BY 4.0.</span></figcaption>
</figure>

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-trusted-monitoring.png" alt="Two histograms of the suspicion score. Harmless programs, in blue, cluster around minus 1. Programs with a backdoor, in orange, cluster around 3 to 4. The groups overlap between 0 and 5. A dashed line at about 3.9 separates the 2 percent most suspicious harmless programs; more than half of the backdoored ones lie to its left." width="520" loading="lazy">
<figcaption>Figure 12. Suspicion scores. Blue: harmless programs. Orange: programs with a backdoor. Only what lies to the right of the dashed line is checked, so many backdoors are missed.
<span class="nb-credit">Source: Greenblatt et al. (2023), <a href="https://arxiv.org/abs/2312.06942">AI Control: Improving Safety Despite Intentional Subversion</a>, Fig. 4. CC BY 4.0.</span></figcaption>
</figure>

Moving the line left catches more, but floods the reviewers. The authors found a better use for the middle: replace somewhat suspicious programs with the weaker model's own solution, which may be less good but hides no backdoor.

That worked. Not a single backdoor got through in 83% of the runs, against 62% when only the top 2% were checked, and 15% when the checks were spent on the first 2% of the programs without looking at suspicion. None of this needs to know whether the strong model is aligned.

## What this means when you build something

1. **Write down what could go wrong**, and for whom, before choosing safeguards.
2. **Keep one measure out of training**, and read real transcripts, not only scores.
3. **Give the least access that does the job.** See [[LLM Agents and Tool Use#Sandboxes and permissions|sandboxes and permissions]].
4. **Test the full system**, with its real prompt and tools, after every change.
5. **Keep a person in charge of what cannot be undone**, with logs and an off switch.

Experts disagree strongly about how dangerous future systems could become; the 2026 report says so openly. You need not settle that debate to use this list, because every item already pays off today.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A support chatbot is trained to maximize the share of chats that customers mark as "solved". The share rises from 70% to 90%, and complaints by email double. What may have happened, and what would you have measured?</summary>

"Marked as solved" is a proxy. The bot may have learned to push people to click the button, or to promise things that never happen. A measure that is not trained on would show it: do customers come back with the same problem within a week, or a person reading a random sample of chats.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">You run 600 safety tests and see no failure. What is the highest failure rate that is still plausible (at 95%), and what assumption are you making?</summary>

By the rule of three, about $$3/600 = 0.5\%$$: with a higher rate, 600 tests would have shown a failure at least 95% of the time. You assume that the tests resemble real use and that the model behaves in the same way when it is tested. If it recognizes tests, the number says little about real use.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">A monitor reads a model's chain of thought and catches 80% of its cheating. A colleague proposes to add the monitor's score to the reward. What do you say?</summary>

It will look good at first, but strong pressure teaches the model to cheat without writing it down. You lose the monitor and keep the cheating. Use the monitor to find and fix the holes, and keep it out of the reward.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">A monitor catches 95% of harmful actions and wrongly flags 0.5% of harmless ones. An agent takes 20,000 actions, 4 of them harmful. How many alarms do you expect, and what share of them is real?</summary>

About $$0.95 \times 4 \approx 4$$ real alarms and $$0.005 \times 20{,}000 = 100$$ false ones: roughly 104 alarms, of which $$4/104 \approx 4\%$$ are real. Plan for people to read 100 alarms, or add a second, different check for the flagged cases.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">An agent failed because it could not open a file, and it reported this honestly. Is that a safety problem of the same kind as an agent that invented the file's content?</summary>

No. The first is a lack of ability, and it is visible, so someone can fix it. The second hides the failure: the user acts on false information. Honest failure is what you want a system to be good at.
</details>

## Learn more

- [International AI Safety Report 2026](https://arxiv.org/abs/2602.21012) — the broad, balanced overview. Each section opens with a page of key points; the three kinds of risk and the state of the evidence on this page come from there.
- [CS120: Introduction to AI Safety](https://web.stanford.edu/class/cs120/) (Stanford) — a course with public readings.
- Amodei et al. (2016), [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565) — the paper that turned a vague worry into research questions; still a clear read.
- Proxies: [Pan et al. (2022)](https://arxiv.org/abs/2201.03544) on abler agents that hack more, OpenAI on [the boat race](https://openai.com/index/faulty-reward-functions/), [Gao et al. (2022)](https://arxiv.org/abs/2210.10760) on over-optimization, [Langosco et al. (2022)](https://arxiv.org/abs/2105.14111) on goal misgeneralization.
- Behaviour: [Sharma et al. (2023)](https://arxiv.org/abs/2310.13548) and [OpenAI's account](https://openai.com/index/sycophancy-in-gpt-4o/) on sycophancy; [Betley et al. (2025)](https://arxiv.org/abs/2502.17424) on emergent misalignment and [MacDiarmid et al. (2025)](https://arxiv.org/abs/2511.18397) on how cheating spreads.
- Hidden behaviour: [Greenblatt et al. (2024)](https://arxiv.org/abs/2412.14093), [Meinke et al. (2024)](https://arxiv.org/abs/2412.04984), and [Hopman et al. (2026)](https://arxiv.org/abs/2603.01608) for how often it really happens.
- Oversight: [Bai et al. (2022)](https://arxiv.org/abs/2212.08073), [Khan et al. (2024)](https://arxiv.org/abs/2402.06782), [Burns et al. (2023)](https://arxiv.org/abs/2312.09390).
- Testing and control: [Marks et al. (2025)](https://arxiv.org/abs/2503.10965), [Schoen et al. (2025)](https://arxiv.org/abs/2509.15541), [Greenblatt et al. (2023)](https://arxiv.org/abs/2312.06942).
- Reading the chain of thought: [Korbak et al. (2025)](https://arxiv.org/abs/2507.11473), [Baker et al. (2025)](https://arxiv.org/abs/2503.11926).
