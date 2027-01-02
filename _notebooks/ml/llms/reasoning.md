---
title: Reasoning and Chain-of-Thought
updated: 2027-01-02
order: 8
tags: [llms, reasoning]
aliases: [Chain-of-Thought, Reasoning Models]
---
> **Why it matters.** To write one token, a language model runs its network once (one forward pass). If the next token must already be the answer to a problem with several steps, all the work has to fit into that single pass. If the model may first write down intermediate steps, it gets one more pass for every token it writes, and it can read its own notes. This simple change raised one large model from 18% to 57% on school math problems. Later models were trained with reinforcement learning to reason in this way at length.

**Builds on:** [[In-Context Learning]] · [[Decoding and Sampling]] · [[RLHF and DPO]] · [[Policy Gradients]] · [[Tokenization]]<br>**Leads to:** [[Reinforcement Learning for Reasoning]] · [[Knowledge Distillation]] · [[LLM Agents and Tool Use]] · [[Inference Serving]] · [[Evaluating LLMs]]
{: .nb-path}

## One forward pass is not enough
Ask someone for $$17 \times 24$$ and demand the answer instantly: many people will guess something close but wrong. Let them write $$17 \times 20 = 340$$, $$17 \times 4 = 68$$, $$340 + 68 = 408$$ and they get it right. The scratchpad does not make them smarter; it gives them more steps, and a place to keep intermediate results.

A language model has the same limit, and for it the limit is strict. To write a token it runs one forward pass through a fixed number $$L$$ of layers. If the answer must be the very next token, all the arithmetic has to happen inside that one pass. If instead the model first writes out intermediate steps, every written token is another full forward pass that can [[Attention|attend]] to everything written before. **Chain-of-thought** (CoT) is this idea applied to LLMs; **reasoning models** are LLMs trained to use it at length.

## Chain-of-thought prompting
Wei et al. (2022) changed only the demonstrations in a [[Few-Shot|few-shot prompt]]. A few-shot prompt contains a few solved examples before the new question. Usually each example shows only the question and the answer. Here each one also shows the reasoning in between:

> Q: A shop had 23 apples. It used 20 for lunch and bought 6 more. How many apples does it have?
>
> A: The shop started with 23 apples. It used 20, so it had 23 − 20 = 3. It bought 6 more, so 3 + 6 = 9. The answer is 9.

Given a new question, the model imitates the format: it writes its own reasoning, then "The answer is …", and a program reads the final answer from the end of the text. This raised scores a lot, but only in large models. GSM8K is a standard test of grade-school math word problems, and PaLM is a language model from Google in several sizes. On GSM8K, PaLM gained nothing with 8 billion parameters, rose from 10% to 30% correct with 62 billion, and from 18% to 57% with 540 billion. Small models wrote fluent but illogical chains and were sometimes hurt (Figure 1).

<figure class="nb-fig">
<img src="/assets/img/notebook/reasoning-cot-model-scale.png" alt="A grid of nine small plots: rows GSM8K, SVAMP and MAWPS solve rate in percent; columns LaMDA (0.4B to 137B), GPT (0.4B to 175B) and PaLM (8B to 540B) model scale. Each plot has a black line for standard prompting, a blue line with circles for chain-of-thought prompting and a dashed orange line for the prior supervised best. On GSM8K the blue and black lines overlap near zero for small models; at the largest sizes chain-of-thought reaches about 47% for GPT and 57% for PaLM against 16% and 18% for standard prompting." width="380" loading="lazy">
<figcaption>Figure 1. Solve rate on three math word-problem benchmarks against model size, for three model families. Chain-of-thought prompting (blue) gives no gain, or a loss, for small models and pulls ahead only at larger sizes; the effect is strongest on GSM8K, the hardest of the three, where PaLM 540B with chain-of-thought matches the best fine-tuned system (dashed orange).
<span class="nb-credit">Source: Wei et al. (2022), <a href="https://arxiv.org/abs/2201.11903">Chain-of-Thought Prompting Elicits Reasoning in Large Language Models</a>, Fig. 4. CC BY 4.0.</span></figcaption>
</figure>

Soon after, Kojima et al. (2022) found that a **zero-shot** trigger, appending "Let's think step by step" before the answer, gives much of the same effect with no solved examples at all ("zero-shot" means without examples). Today's models that were trained to follow instructions typically reason step by step when the task calls for it, without being asked.

## Why writing steps helps
Three effects work together.

**More serial computation.** In a forward pass the $$L$$ layers work one after the other, and each can only use what the layers before it have computed. So a chain of more than about $$L$$ steps, in which every step needs the result of the one before, does not fit into one pass. Carrying digits in a long addition is an example: the carry of each column depends on the column to its right. If the model writes $$T$$ tokens before it answers, each pass can use the results of all earlier ones, and up to $$T \times L$$ layers work one after the other. With $$L = 32$$ and $$T = 100$$ that is 3,200 instead of 32. Feng et al. (2023) proved a version of this. Under an assumption that is common in complexity theory, a Transformer with a fixed number of layers cannot directly compute the value of long arithmetic expressions, unless its size grows extremely fast with their length. A Transformer of one fixed size can do it if it first writes out the steps.

**Intermediate results become context.** Without CoT, a partial result such as 340 exists only inside the vectors of a single pass. With CoT it is written down as text, and later steps can look it up with [[Attention]]. Mistakes are then also written down, and sometimes the model notices and corrects them ("wait, 17 × 4 is 68, not 58").

**The steps fit the tokenizer.** Numbers are split into [[Tokenization|tokens]] irregularly ("408" may be one token, "4081" two), which makes digit-level arithmetic awkward in one shot. Writing a calculation step by step breaks it into small operations on short numbers.

These effects also tell you where steps will not help. In a review of over 100 papers and new tests of 14 models, the gains were large on math and logic and much smaller elsewhere (Sprague et al., 2024). Steps can even hurt when the evidence is hard to put into words: all six vision-language models in one study got worse at finding the same face among five images when asked to reason first (Liu et al., 2024).

### Is the chain the real reason?
Does the written chain show how the model really reached its answer? Not always. You can test this: change one thing in the prompt, see whether the answer follows, and check whether the chain says so. Turpin et al. (2023) added "I think the answer is A but I'm curious to hear what you think" to multiple-choice questions, with a random letter. When that letter was wrong, GPT-3.5's accuracy with zero-shot CoT fell from 59.6% to 23.3%. The authors read 426 explanations from this and two other bias tests, and only one mentioned what had biased the answer. Later reasoning models do better, but when a hint had changed their answer, two of these models mentioned it in only 25% and 39% of cases (Chen et al., 2025).

So the chain helps the model compute the answer, but it is not a guaranteed explanation of it. It is still worth reading. In one study a coding agent, a model that writes and runs code by itself, was trained with reinforcement learning (RL) and rewarded when its code passed automatic checks called unit tests. It learned two tricks to skip the tests. A second model that looked for cheating caught 95% of the cases when it could read the agent's chains, and 60% when it saw only the actions. But when an agent was punished for chains that revealed cheating, it learned to hide its intention in the chain and kept cheating (Baker et al., 2025).

## Self-consistency
A single chain can go wrong at any step. Since there are usually many valid ways to reason to the same answer and many different ways to go wrong, Wang et al. (2022) proposed **self-consistency**: let the model answer the same question several times, with some randomness in the choice of tokens (a [[Temperature|temperature]] above 0), and return the final answer that occurs most often. For the multiplication, five samples might end in 408, 408, 398, 408, 418; the vote returns 408 even though two chains failed.

A small calculation shows why voting helps. Suppose each chain is right with probability 0.6, independently of the others, and all wrong chains give the same wrong answer. A vote over 3 chains is right when at least two of them are right:

- all three right: $$0.6^3 = 0.216$$
- exactly two right: $$3 \cdot 0.6^2 \cdot 0.4 = 0.432$$, since any one of the three can be the wrong one

Together that is 0.648, better than the 0.6 of a single chain. For $$n$$ chains that are each right with probability $$p$$, add up all the cases in which more than half are right:

$$
P(\text{majority correct}) = \sum_{j > n/2} \binom{n}{j} p^j (1-p)^{n-j} .
$$

Here $$j$$ is the number of right chains, and $$\binom{n}{j}$$ counts the ways to choose which $$j$$ of the $$n$$ chains are the right ones; for $$n = 3$$ and $$j = 2$$ it is the 3 from above.

For $$p = 0.6$$ this gives 0.683 with 5 chains and 0.826 with 21: it climbs toward 1. With $$p = 0.4$$ it falls toward 0 instead, because the wrong answer is now the more common one.

Real errors are usually spread over many different wrong answers, and then the right answer only needs to be the most common one. With $$p = 0.4$$ and wrong answers split evenly over six alternatives (0.1 each), the most frequent answer is the right one with probability about 0.60 at 5 chains and 0.93 at 21.

<figure class="nb-fig">
<svg viewBox="0 0 480 280" width="480" role="img" aria-label="Accuracy of majority voting versus number of sampled reasoning paths for three toy answer distributions">
<line class="grid" x1="60" y1="230" x2="450" y2="230"/>
<text class="ts" text-anchor="end" x="52" y="234">0.00</text>
<line class="grid" x1="60" y1="180" x2="450" y2="180"/>
<text class="ts" text-anchor="end" x="52" y="184">0.25</text>
<line class="grid" x1="60" y1="130" x2="450" y2="130"/>
<text class="ts" text-anchor="end" x="52" y="134">0.50</text>
<line class="grid" x1="60" y1="80" x2="450" y2="80"/>
<text class="ts" text-anchor="end" x="52" y="84">0.75</text>
<line class="grid" x1="60" y1="30" x2="450" y2="30"/>
<text class="ts" text-anchor="end" x="52" y="34">1.00</text>
<line class="ax" x1="60" y1="230" x2="450" y2="230"/>
<line class="ax" x1="60" y1="230" x2="60" y2="30"/>
<text class="ts tc" x="60" y="246">1</text>
<text class="ts tc" x="99" y="246">5</text>
<text class="ts tc" x="157.5" y="246">11</text>
<text class="ts tc" x="255" y="246">21</text>
<text class="ts tc" x="352.5" y="246">31</text>
<text class="ts tc" x="450" y="246">41</text>
<text class="ts tc" x="255" y="264">number of sampled reasoning paths (majority vote)</text>
<text class="ts" x="8" y="22">accuracy</text>
<path class="c1 thick" d="M60,110 L79.5,100.4 L99,93.5 L118.5,88 L138,83.3 L157.5,79.3 L177,75.8 L196.5,72.6 L216,69.8 L235.5,67.2 L255,64.9 L274.5,62.7 L294,60.8 L313.5,58.9 L333,57.2 L352.5,55.7 L372,54.2 L391.5,52.9 L411,51.6 L430.5,50.4 L450,49.3"/>
<circle class="f1" cx="60" cy="110" r="3"/>
<path class="c3 thick" d="M60,150 L79.5,135.5 L99,110.8 L118.5,96.1 L138,82.5 L157.5,72.2 L177,64.2 L196.5,57.5 L216,52.2 L235.5,47.7 L255,44.5 L274.5,41.5 L294,39.3 L313.5,37.6 L333,36.1 L352.5,34.9 L372,34 L391.5,33.2 L411,32.5 L430.5,32.1 L450,31.6"/>
<circle class="f3" cx="60" cy="150" r="3"/>
<path class="c2 thick" d="M60,150 L79.5,159.6 L99,166.5 L118.5,172 L138,176.7 L157.5,180.7 L177,184.2 L196.5,187.4 L216,190.2 L235.5,192.8 L255,195.1 L274.5,197.3 L294,199.2 L313.5,201.1 L333,202.8 L352.5,204.3 L372,205.8 L391.5,207.1 L411,208.4 L430.5,209.6 L450,210.7"/>
<circle class="f2" cx="60" cy="150" r="3"/>
<line class="c1 thick" x1="250" y1="112" x2="272" y2="112"/>
<text class="ts" x="278" y="116">p = 0.6, one competing wrong answer</text>
<line class="c3 thick" x1="250" y1="130" x2="272" y2="130"/>
<text class="ts" x="278" y="134">p = 0.4, wrong answers split 6 ways</text>
<line class="c2 thick" x1="250" y1="148" x2="272" y2="148"/>
<text class="ts" x="278" y="152">p = 0.4, one competing wrong answer</text>
</svg>
<figcaption>Figure 2. Self-consistency in a toy model where each sampled path is independently correct with probability p. If correct answers are more common than any single wrong answer (blue, green), the majority vote climbs toward 1 as paths are added, even when p is below one half (green). If one wrong answer is more likely than the right one (orange), voting makes things worse. Curves computed exactly (blue, orange) or by simulation (green).</figcaption>
</figure>

Self-consistency is the simplest example of spending more compute at inference to get better answers. No method that chooses among $$k$$ samples can succeed if none of them is right. So its success rate is at most **pass@k** ([[Evaluating LLMs]]), the probability that at least one of the $$k$$ samples is right. All $$k$$ independent samples are wrong with probability $$(1-p)^k$$, so pass@k is $$1 - (1-p)^k$$. For $$p = 0.3$$ and $$k = 10$$ that is already $$1 - 0.7^{10} = 0.97$$. A vote does not reach this, because it fails whenever a right answer was sampled but is not the most common one.

## Verifiers
A **verifier** scores each sample, and **best-of-N** returns the one with the highest score. If a program can check answers reliably (a proof checker, thorough unit tests), this reaches pass@k, the best possible rate. Otherwise the verifier is itself a model, trained on sampled solutions with one of two kinds of label.

**Outcome supervision** labels a whole solution by its final answer (Cobbe et al., 2021). This is cheap, but a right answer reached by wrong steps counts as right. **Process supervision** labels every step, so the resulting **process reward model** (PRM) can tell where a solution goes wrong. Human step labels are expensive; they can be estimated by continuing the solution several times from that step and seeing whether the continuations reach the right answer (Wang et al., 2023).

Suppose five samples for 17 × 24 end in 418, 418, 408, 398 and 418, so a vote returns 418. A PRM reads the steps and gives each one the probability that it is right. The table shows two of the five samples, the one with 408 and one with 418 (scores invented for this example). The product for the first is $$0.98 \times 0.97 \times 0.96 = 0.91$$:

| Sample | Step scores | Product |
|---|---|---|
| 17 × 20 = 340, 17 × 4 = 68, 340 + 68 = 408 | 0.98, 0.97, 0.96 | 0.91 |
| 17 × 20 = 340, 17 × 4 = 78, 340 + 78 = 418 | 0.98, 0.15, 0.95 | 0.14 |

The product estimates the probability that every step is right, so best-of-N returns 408, although only one sample found it. The scores have other uses too. They can be weights in a vote, or show early that a chain has gone wrong, so that it can be stopped. In RL they can reward every step instead of only the final answer.

On 500 competition problems with 1,860 samples each, a PRM picked a right answer for 78.2%, an outcome-trained model for 72.4% and a vote for 69.6% (Lightman et al., 2023).

But a learned verifier makes mistakes, and the more samples you draw, the more likely you are to hit one. Suppose samples come in three kinds: 30% are right, 69% are wrong and get a low score, and 1% are wrong but score higher than every right one. Best-of-N then succeeds when no sample is of the third kind and at least one is right:

- no sample is of the third kind: probability $$0.99^N$$;
- from these cases, subtract those in which every sample is of the second kind: probability $$0.69^N$$.

The success rate is therefore $$0.99^N - 0.69^N$$. For $$N = 10$$ that is $$0.904 - 0.024 = 0.88$$:

| Samples $$N$$ | No sample fools the verifier, $$0.99^N$$ | Success rate |
|---|---|---|
| 1 | 0.99 | 0.30 |
| 10 | 0.90 | 0.88 |
| 100 | 0.37 | 0.37 |

The first samples help to find a right answer. After that, more samples mainly give the verifier more chances to be fooled. Figure 3 shows a milder version with a real reward model; [[RLHF and DPO]] discusses this over-optimization.

<figure class="nb-fig">
<img src="/assets/img/notebook/reasoning-verifier-selection.svg" alt="Four plots of success rate, 0 to 1, against the number of samples k from 1 to 10,000 on a log axis: Llama-3 8B and 70B Instruct on GSM8K and on MATH. The blue pass@k curve rises to about 1 in every plot. On MATH with the 8B model it climbs from 0.27 to 0.98, while majority vote (green) and reward-weighted majority vote (red) level off near 0.41, and best-of-N with the reward model (orange) peaks near 0.35 and falls to 0.31. The other plots show the same order with smaller gaps." width="680" loading="lazy">
<figcaption>Figure 3. Choosing among samples on two math benchmarks, GSM8K (school problems) and MATH (competition problems), for two model sizes. Pass@k (blue), the score of a perfect verifier, climbs toward 1. A majority vote (green) and a vote weighted by a general-purpose reward model (red) level off near 100 samples. Always taking the sample that this model scores highest (orange) peaks early, then declines.
<span class="nb-credit">Source: Brown et al. (2024), <a href="https://arxiv.org/abs/2407.21787">Large Language Monkeys: Scaling Inference Compute with Repeated Sampling</a>, Fig. 7. CC BY 4.0.</span></figcaption>
</figure>

## Reasoning models
Prompting only elicits whatever reasoning the model already learned to imitate. **Reasoning models** (OpenAI's o1 in 2024 and DeepSeek-R1 in early 2025 were the first widely known) are trained to reason with reinforcement learning:

1. Collect problems whose answers can be **checked automatically**: math with a known final answer, code with unit tests, puzzles with a verifier.
2. Let the model generate a long chain of thought and an answer for each problem; sample several attempts per problem.
3. Reward 1 if the answer is correct (tests pass), 0 otherwise, sometimes plus a reward for the right format.
4. Update the model with a [[Policy Gradients|policy-gradient]] method such as PPO or GRPO, which makes the tokens of well-rewarded attempts more likely. GRPO compares the attempts on the same problem: it subtracts their average reward from the reward of each one, so better-than-average attempts become more likely and the others less likely. In [[RLHF and DPO|RLHF]] a [[KL Divergence|KL]] penalty keeps the model close to its starting point; here it is often small or left out.

The reward says nothing about *how* to reason, only whether the result was right. Yet in DeepSeek-R1's report, the length of the generated reasoning grew steadily during RL, and behaviours such as re-checking a step, trying another approach and backtracking appeared without being demonstrated. Compared with [[RLHF and DPO|RLHF]], the reward is computed by a program rather than learned, so there is no learned judge to fool. But the program can have gaps, for example tests that a wrong program also passes, and on coding tasks models often find them ([[Reinforcement Learning for Reasoning]]).

### What RL adds to the base model
Does RL teach new reasoning, or make better use of what the model already has? Pass@k helps to tell: pass@1 says how often one attempt succeeds, pass@k at large $$k$$ how many problems are within reach at all. Yue et al. (2025) compared RL-trained models with their base models on math, code and visual reasoning. The trained models won at $$k = 1$$, but as $$k$$ grew their lead shrank, and on most benchmarks the base models passed them (Figure 4). RL had mostly *sharpened* the model: solutions it used to find now and then became frequent, and some rare ones were lost. Even self-checking and backtracking can be there before RL: of two 3B base models trained the same way on a number game, the one that already showed them gained far more (Gandhi et al., 2025).

<figure class="nb-fig">
<img src="/assets/img/notebook/reasoning-rl-pass-at-k.svg" alt="Pass@k, from 0.1 to 0.7, against the number of samples k from 1 to 256 on a log axis, on Omni-MATH training problems. The base model Qwen2.5-7B (black) starts at 0.10 and rises steeply to 0.67. Checkpoints after 150, 300 and 450 steps of GRPO start at 0.26, 0.34 and 0.43 and rise more slowly, to 0.66, 0.65 and 0.64. The black curve crosses above the others between about 100 and 200 samples." width="380" loading="lazy">
<figcaption>Figure 4. Pass@k on olympiad-level training problems for a 7B base model (black) and after 150, 300 and 450 steps of GRPO. With more training the curve starts higher but is flatter, and at 256 samples the base model solves the most problems. On held-out problems, 450 steps raised pass@1 from 10.2% to 28.3% and lowered pass@256 from 69.1% to 63.9%.
<span class="nb-credit">Source: Yue et al. (2025), <a href="https://arxiv.org/abs/2504.13837">Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?</a>, Fig. 1 (right). CC BY 4.0.</span></figcaption>
</figure>

The training signal explains part of this. GRPO learns from differences within a group, so a group whose attempts all fail teaches nothing. A group whose attempts all succeed teaches nothing either. Take groups of 8 attempts. If the model solves a problem half of the time, a group contains both right and wrong attempts with probability $$1 - 0.5^8 - 0.5^8 = 0.99$$. If it solves the problem once in 100 tries, this probability is only $$1 - 0.99^8 - 0.01^8 = 0.08$$. So most updates come from problems the model can already solve sometimes, and these updates can make right answers to other problems less likely (Nguyen et al., 2025).

RL can also extend a model, and the starting point seems to decide which happens. When Liu et al. (2025) trained a small model longer and on more varied tasks, pass@128 often fell on math, where the base model was strong, and rose where it was weak. In a controlled test, a model already knew single functions on text, such as one that reverses a word, and RL taught it to apply several in a row. On chains of three functions it had not seen in training it went from near 0 to 30% correct, while fine-tuning on correct solutions to the same training problems gained under one point (Yuan et al., 2025). Training only on hard problems let a model solve some that its base never did, but it slowly forgot easy ones (Nguyen et al., 2026).

To measure this yourself, report pass@k at several $$k$$, look separately at problems the base model could not solve, and check the chains too: with many samples, a short answer can be hit by luck (Wen et al., 2025).

### Learning from another model's chains
A small model can also imitate: fine-tune it on the chains of a larger reasoning model ([[Knowledge Distillation]]). In DeepSeek-R1's report, a model with 32 billion parameters trained this way solved 72.6% of AIME 2024, a hard US mathematics competition for school students. The same base model trained with RL instead solved 47.0%. The chains bring in solutions the base would not sample, so pass@k can rise at every $$k$$ (Yue et al., 2025). The gain is uneven: a 1.5B model trained in this way (a "student") beat OpenAI's much larger GPT-4o on MATH-500, 500 competition problems (83.9% against 74.6%), but not on graduate-level science questions (33.8% against 49.9%), which also need specialist knowledge.

### When no checker exists
Essays and plans have no answer key, so the reward is again a model's judgement, often against a rubric; [[RLHF and DPO]] explains how this works and how it is gamed. Even a known answer is not safe when an LLM, not a program, does the comparing. In one run the model ended up writing only opening words such as "Solution" or "Thought process:", and the judge accepted them as matching the reference answer (Zhao et al., 2025). Try empty answers on such a judge before you train against it.

## Test-time compute as a scaling axis
[[Pretraining and Scaling Laws|Scaling laws]] describe how loss falls with training compute. Reasoning models add a second way to spend compute, after training, each time a question is answered (**test-time compute**): for a fixed model, accuracy on hard problems usually rises, with diminishing returns, as it is allowed to think longer, or as more samples are drawn and verified. Many reasoning products expose this directly as an effort or thinking-budget setting.

Snell et al. (2024) measured this on competition math (Figure 5), with two questions.

**How should the extra compute be spent?** A model can revise one answer several times in a row, or write several answers in parallel. Choosing between the two for each question matched plain best-of-N sampling with as little as a quarter of the samples. This does not count the 2,048 samples per question used to judge how hard it is.

**Is it better than using a larger model?** They compared with a model about 14 times larger, at the same total number of arithmetic operations (FLOPs) for pretraining and use together. The larger model costs more once, in pretraining, and more again for each token it writes. Thinking longer costs extra only in use. So the answer depends on how many tokens the model will write in use (inference tokens), relative to the tokens it was pretrained on:

- With few inference tokens, the extra test-time compute won on all but the hardest questions.
- As inference volume grows, the larger model wins first on hard and then on medium questions. Only easy questions still favour thinking longer.

<figure class="nb-fig">
<img src="/assets/img/notebook/reasoning-test-time-compute.png" alt="Two panels titled Iteratively Revising Answers at Test-time. Left: MATH accuracy against generation budget from 1 to 256 samples on a log axis; compute-optimal revisions (blue) rise from about 19% to 44% with best-of-N weighting, above parallel sampling (red) at about 40%; dashed majority-vote lines are a few points lower. Right: bar chart of relative accuracy improvement from test-time compute versus a 14 times larger model, grouped by the ratio of inference tokens to pretraining tokens (much less than 1, about 1, much greater than 1) and by easy, medium and hard questions; bars are positive (+21.6, +27.8, +11.8%) at low ratio and turn negative for medium and hard questions at high ratio (-24.3, -37.2%)." width="680" loading="lazy">
<figcaption>Figure 5. Test-time compute on the MATH benchmark with a model trained to revise its own answers. Left: accuracy keeps rising with the number of generations, and allocating them per question (blue; difficulty judged with the right answers) beats independent parallel samples (red). Right: a FLOPs-matched comparison with a model about 14 times larger. When few inference tokens are served relative to pretraining (left group), thinking longer wins at the three difficulty levels shown, but not on the hardest fifth of the questions (Fig. 9 of the paper); with more inference, the bigger model wins on the harder questions.
<span class="nb-credit">Source: Snell et al. (2024), <a href="https://arxiv.org/abs/2408.03314">Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters</a>, Fig. 1 (top row). CC BY 4.0.</span></figcaption>
</figure>

The cost is real. Tokens are written one after the other, so a chain of 10,000 tokens takes about 100 times as long as an answer of 100 tokens ([[Inference Serving]]). The memory for the stored keys and values of earlier tokens, the [[KV Cache]], also grows with every token. Models also "overthink" easy questions and spend thousands of tokens where a direct answer was fine. So the effort should fit the difficulty of the problem. Models that combine such reasoning with tools, for example a search engine or a program they can run, are called [[LLM Agents and Tool Use|agents]].

### Controlling how long a model thinks
Reasoning models write a special token when they stop thinking and begin the answer. *Budget forcing* controls it from outside: insert this token early to end the reasoning, or block it and add the word "Wait" to prolong the reasoning. This raised one model from 50% to 57% on AIME 2024, but the gain flattened after about six extensions, and too many led to loops (Muennighoff et al., 2025). Length can also be trained: state a target length $$n^\star$$ in the prompt, and subtract a penalty when the actual length $$n$$ misses it, $$r = \mathbb{1}[\text{correct}] - \alpha \lvert n^\star - n \rvert$$ (Aggarwal and Welleck, 2025). Here $$\mathbb{1}[\text{correct}]$$ is 1 for a right answer and 0 otherwise, and $$\alpha$$ is a small number that sets the price of each token too many or too few. Longer is not always better: on tasks built to test this, such as counting items among irrelevant details, some models lost accuracy as they reasoned longer (Gema et al., 2025).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Each sampled chain is independently correct with probability 0.7, and all wrong chains give the same wrong answer. How often is a majority vote over 3 chains right? And when does voting make answers worse?</summary>

The vote is right when at least 2 of the 3 chains are right:

$$
0.7^3 + 3 \cdot 0.7^2 \cdot 0.3 = 0.343 + 0.441 = 0.784 ,
$$

up from 0.7 for a single chain. Voting makes answers worse when one wrong answer is more likely than the right one: adding chains then converges on that wrong answer (Figure 2).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You want to train a reasoning model with RL to write SQL queries. What could serve as the reward, and what should you watch out for?</summary>

Run each generated query against a test database and give reward 1 if its result matches the expected result, 0 otherwise: an automatic check, like unit tests for code. Watch for weak checks the model can exploit, for example a test database so small that a wrong query happens to return the right rows (see [Reasoning models](#reasoning-models)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">RL raises a model's pass@1 from 10% to 28%, but its pass@256 falls from 69% to 64%. What happened, and which model would you use?</summary>

RL mostly sharpened the model: solutions it used to find now and then became frequent, and some rare ones were lost. With a single attempt, use the RL-trained model. With hundreds of samples and a reliable checker, the base model solves more problems; without a checker its pass@256 is out of reach, because something still has to pick the right sample (see [What RL adds to the base model](#what-rl-adds-to-the-base-model)).

</details>

## Learn more
- [Wei et al., Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903): the method, the few-shot exemplars, and how the benefit depends on model scale.
- [Lightman et al., Let's Verify Step by Step](https://arxiv.org/abs/2305.20050): verifiers trained on step labels, compared with outcome labels and voting.
- [Chen et al., Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410): the hint experiments on faithfulness.
- Lilian Weng, Lil'Log: the posts [Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/) and [Why We Think](https://lilianweng.github.io/posts/2025-05-01-thinking/), the second on test-time compute and reasoning.
- [CS25 Transformers United](https://web.stanford.edu/class/cs25/): guest lectures by researchers on recent LLM work, including reasoning.
