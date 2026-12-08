---
title: Reasoning and Chain-of-Thought
status: leaf
updated: 2026-12-06
order: 11
tags: [llms, reasoning]
aliases: [Chain-of-Thought, Reasoning Models]
---
> **Why it matters.** A model that must answer a multi-step problem in one token gets one forward pass of computation; letting it write out intermediate steps first gives it more computation and a scratchpad. Chain-of-thought prompting, and models trained with reinforcement learning to reason at length, are behind the large gains on math, code and planning tasks.

**Builds on:** [[In-Context Learning]] · [[Decoding and Sampling]] · [[RLHF and DPO]] · [[Policy Gradients]] · [[Tokenization]]<br>**Leads to:** [[LLM Agents and Tool Use]] · [[Inference Serving]] · [[Evaluating LLMs]]
{: .nb-path}

## One forward pass is not enough
Ask someone for $$17 \times 24$$ and demand the answer instantly: many people will guess something close but wrong. Let them write $$17 \times 20 = 340$$, $$17 \times 4 = 68$$, $$340 + 68 = 408$$ and they get it right. The scratchpad does not make them smarter; it gives them more steps, and a place to keep intermediate results.

A language model faces the same constraint in a sharper form. To emit a token it runs one forward pass through a fixed number $$L$$ of layers. If the answer must be the very next token, all the arithmetic has to happen inside that one pass. If instead the model first writes out intermediate steps, every written token is another full forward pass that can [[Attention|attend]] to everything written before. **Chain-of-thought** (CoT) is this idea applied to LLMs; **reasoning models** are LLMs trained to use it at length.

## Chain-of-thought prompting
Wei et al. (2022) changed only the demonstrations in a [[Few-Shot|few-shot prompt]]. Instead of question → answer pairs, each exemplar shows question → worked reasoning → answer:

> Q: A shop had 23 apples. It used 20 for lunch and bought 6 more. How many apples does it have?
>
> A: The shop started with 23 apples. It used 20, so it had 23 − 20 = 3. It bought 6 more, so 3 + 6 = 9. The answer is 9.

Given a new question, the model imitates the format: it writes its own reasoning, then "The answer is …", and the final answer is parsed from the end. On arithmetic word problems and symbolic tasks this gave large improvements, with one striking pattern: the gain appeared only for the largest models they tested (on the order of a hundred billion parameters). Smaller models produced fluent but illogical chains and were sometimes hurt (Figure 1).

<figure class="nb-fig">
<img src="/assets/img/notebook/reasoning-cot-model-scale.png" alt="A grid of nine small plots: rows GSM8K, SVAMP and MAWPS solve rate in percent; columns LaMDA (0.4B to 137B), GPT (0.4B to 175B) and PaLM (8B to 540B) model scale. Each plot has a black line for standard prompting, a blue line with circles for chain-of-thought prompting and a dashed orange line for the prior supervised best. On GSM8K the blue and black lines overlap near zero for small models; at the largest sizes chain-of-thought reaches about 47% for GPT and 57% for PaLM against 16% and 18% for standard prompting." width="380" loading="lazy">
<figcaption>Figure 1. Solve rate on three math word-problem benchmarks against model size, for three model families. Chain-of-thought prompting (blue) gives no gain, or a loss, for small models and pulls ahead only at the largest sizes; the effect is strongest on GSM8K, the hardest of the three, where PaLM 540B with chain-of-thought matches the best fine-tuned system (dashed orange).
<span class="nb-credit">Source: Wei et al. (2022), <a href="https://arxiv.org/abs/2201.11903">Chain-of-Thought Prompting Elicits Reasoning in Large Language Models</a>, Fig. 4. CC BY 4.0.</span></figcaption>
</figure>

Soon after, Kojima et al. (2022) found that a **zero-shot** trigger, appending "Let's think step by step" before the answer, elicits much of the same behaviour with no exemplars. Today's instruction-tuned models typically reason step by step when the task calls for it, without being asked.

### A multiplication, directly and with steps
Ask "What is 17 × 24?" and force a one-token answer, and a model may produce a plausible near miss such as 418: every digit had to be computed in one pass. With a chain of thought (illustrative, not from a specific model):

> 17 × 24 = 17 × 20 + 17 × 4. 17 × 20 = 340. 17 × 4 = 68. 340 + 68 = 408. The answer is 408.

Each step is easy and leans on text already written. The final step only has to add two numbers that are sitting in the context.

## Why writing steps helps
Three effects work together.

**More serial computation.** A forward pass is a fixed-depth circuit: $$L$$ layers, each a bounded amount of work per position. Some problems need many dependent steps (multi-digit carries, following a chain of pointers, tracking a state through a long procedure), and a fixed depth can only do a bounded number of them. Generating $$T$$ tokens before answering gives $$T \times L$$ layers of sequential computation, because each new token's computation can build on the outputs of all previous passes. Theoretical work on Transformers formalizes this: with enough intermediate tokens they can carry out computations that a single pass of bounded depth provably cannot.

**Intermediate results become context.** Without CoT, partial results must be held implicitly in hidden states within one pass. With CoT they are written down, and later steps can retrieve them by attention, exactly like the human scratchpad. Errors also become visible and, sometimes, correctable ("wait, 17 × 4 is 68, not 58").

**The steps fit the tokenizer.** Numbers are split into [[Tokenization|tokens]] irregularly ("408" may be one token, "4081" two), which makes digit-level arithmetic awkward in one shot. Writing a calculation step by step breaks it into small operations on short numbers.

A caution: the written chain need not be a faithful record of how the model reached its answer. Models sometimes produce a correct answer with a flawed explanation, or a plausible explanation for an answer driven by something else in the prompt. Treat the chain as a useful computation, not as a guaranteed explanation.

## Self-consistency: sample many, vote
A single chain can go wrong at any step. Since there are usually many valid ways to reason to the same answer and many different ways to go wrong, Wang et al. (2022) proposed **self-consistency**: sample several chains at [[Temperature|temperature]] $$T > 0$$, extract each final answer, and return the most frequent one. For the multiplication, five samples might end in 408, 408, 398, 408, 418; the vote returns 408 even though two chains failed.

Why voting helps follows from a toy model. Suppose each sampled chain is independently correct with probability $$p$$. With $$n$$ chains and only one competing wrong answer, the vote is right when more than half the chains are right, a binomial tail:

$$
P(\text{majority correct}) = \sum_{j > n/2} \binom{n}{j} p^j (1-p)^{n-j} .
$$

For $$p = 0.6$$ this gives 0.648 with 3 chains, 0.683 with 5 and 0.826 with 21: it climbs toward 1. With $$p = 0.4$$ and one competing wrong answer it falls toward 0 instead. Real errors are usually spread over many different wrong answers, and then the right answer only needs to be the most common one. With $$p = 0.4$$ and wrong answers split evenly over six alternatives (0.1 each), the plurality vote is right with probability about 0.60 at 5 chains and 0.93 at 21.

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

Self-consistency is the simplest example of spending more compute at inference to get better answers. Two relatives: **best-of-N with a verifier**, where a learned scorer or a checker (unit tests, a proof checker) picks among $$N$$ samples instead of a vote; and **pass@k**, the probability that at least one of $$k$$ samples is right, $$1 - (1-p)^k$$ for independent samples, which is the ceiling any selector can reach. With $$p = 0.3$$, pass@10 is 0.97, a measure of how much a perfect verifier could gain.

## Reasoning models: RL on verifiable rewards
Prompting only elicits whatever reasoning the model already learned to imitate. **Reasoning models** (OpenAI's o1 in 2024 and DeepSeek-R1 in early 2025 were the first widely known) are trained to reason with reinforcement learning:

1. Collect problems whose answers can be **checked automatically**: math with a known final answer, code with unit tests, puzzles with a verifier.
2. Let the model generate a long chain of thought and an answer for each problem; sample several attempts per problem.
3. Reward 1 if the answer is correct (tests pass), 0 otherwise, sometimes with small format rewards.
4. Update the model with a [[Policy Gradients|policy-gradient]] method, PPO or GRPO, which uses the group of attempts on the same problem as its baseline. A [[KL Divergence|KL]] term to a reference model is often kept small or dropped.

The reward says nothing about *how* to reason, only whether the result was right. Yet in DeepSeek-R1's report, the length of the generated reasoning grew steadily during RL, and behaviours such as re-checking a step, trying another approach and backtracking appeared without being demonstrated. Compared with [[RLHF and DPO|RLHF]], the reward is programmatic rather than learned, so it is much harder to hack (though models can still exploit weak tests or answer-format loopholes).

Rewarding only the final answer is **outcome supervision**. **Process supervision** instead trains a reward model to judge each step, which gives denser feedback and can catch right answers reached by wrong reasoning, at the price of step-level labels.

## Test-time compute as a scaling axis
[[Pretraining and Scaling Laws|Scaling laws]] describe how loss falls with training compute. Reasoning models add a second axis: for a fixed model, accuracy on hard problems keeps rising as it is allowed to think longer, or as more samples are drawn and verified. Many reasoning products expose this directly as an effort or thinking-budget setting.

Snell et al. (2024) measured the trade-off on competition math (Figure 3). Spending the generation budget well, by choosing per question between sequential revisions and parallel samples, matched plain best-of-N sampling with about a quarter of the compute. Against a model about 14 times larger with the same total FLOPs, the extra test-time compute won when the model would serve few inference tokens relative to its pretraining tokens; as inference volume grows, the larger model wins first on hard and then on medium questions, and only easy questions still favour thinking longer.

<figure class="nb-fig">
<img src="/assets/img/notebook/reasoning-test-time-compute.png" alt="Two panels titled Iteratively Revising Answers at Test-time. Left: MATH accuracy against generation budget from 1 to 256 samples on a log axis; compute-optimal revisions (blue) rise from about 19% to 44% with best-of-N weighting, above parallel sampling (red) at about 40%; dashed majority-vote lines are a few points lower. Right: bar chart of relative accuracy improvement from test-time compute versus a 14 times larger model, grouped by the ratio of inference tokens to pretraining tokens (much less than 1, about 1, much greater than 1) and by easy, medium and hard questions; bars are positive (+21.6, +27.8, +11.8%) at low ratio and turn negative for medium and hard questions at high ratio (-24.3, -37.2%)." width="680" loading="lazy">
<figcaption>Figure 3. Test-time compute on the MATH benchmark with a model trained to revise its own answers. Left: accuracy keeps rising with the number of generations, and allocating them per question (blue) beats independent parallel samples (red). Right: a FLOPs-matched comparison with a model about 14 times larger. When few inference tokens are served relative to pretraining (left group), thinking longer wins at every difficulty; with more inference, the bigger model wins on the harder questions.
<span class="nb-credit">Source: Snell et al. (2024), <a href="https://arxiv.org/abs/2408.03314">Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters</a>, Fig. 1 (top row). CC BY 4.0.</span></figcaption>
</figure>

The cost is real. A reasoning trace of 10,000 tokens costs as much decoding as a long essay, and decoding is the slow, memory-bound phase of inference ([[Inference Serving]], [[KV Cache]]): latency grows linearly with trace length, and the KV cache grows with it. Models also "overthink" easy questions, spending thousands of tokens where a direct answer was fine. Matching reasoning effort to problem difficulty is an active engineering concern, and reasoning plus tools is the core of [[LLM Agents and Tool Use|agents]].

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Each sampled chain is independently correct with probability 0.7, and all wrong chains give the same wrong answer. How often is a majority vote over 3 chains right?</summary>

The vote is right when at least 2 of the 3 chains are right:

$$
0.7^3 + 3 \cdot 0.7^2 \cdot 0.3 = 0.343 + 0.441 = 0.784 ,
$$

up from 0.7 for a single chain.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can a model solve a multi-step problem after writing out its steps when it fails if it must answer in the very next token?</summary>

One forward pass is a fixed-depth computation of $$L$$ layers, so it can carry out only a bounded number of dependent steps. Each written token is another full pass that can attend to everything written before, so $$T$$ tokens of reasoning give about $$T \times L$$ layers of sequential computation, and intermediate results sit in the context instead of having to be held in hidden states (see [Why writing steps help](#why-writing-steps-helps)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model's chain of thought looks clean and logical, so you treat it as the explanation of how the model reached its answer. What is wrong with that?</summary>

The written chain need not be faithful to the computation that produced the answer. Models sometimes reach a correct answer with flawed reasoning, or write a plausible justification for an answer that was driven by something else in the prompt. Treat the chain as useful computation, not as a guaranteed explanation.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You want to train a reasoning model with RL to write SQL queries. What could serve as the reward, and what should you watch out for?</summary>

Run each generated query against a test database and give reward 1 if its result matches the expected result, 0 otherwise: an automatic check, like unit tests for code. Watch for weak checks the model can exploit, for example a test database so small that a wrong query happens to return the right rows (see [Reasoning models: RL on verifiable rewards](#reasoning-models-rl-on-verifiable-rewards)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">When does sampling more chains and taking a majority vote make the answers worse?</summary>

When one particular wrong answer is more likely than the right one. Voting then converges on that wrong answer as chains are added. It helps whenever the right answer is more common than any single wrong answer, even if it is right less than half the time (Figure 2).

</details>

## Learn more
- [Wei et al., Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903): the method, the few-shot exemplars, and how the benefit depends on model scale.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/): the posts on prompt engineering and on test-time compute and reasoning.
- [CS25 Transformers United](https://web.stanford.edu/class/cs25/): guest lectures by researchers on recent LLM work, including reasoning.
