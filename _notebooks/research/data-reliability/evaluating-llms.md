---
title: Evaluating LLMs
updated: 2027-01-02
order: 5
tags: [llms, evaluation]
aliases: [LLM Evaluation, LLM-as-Judge]
---

> **Why it matters.** "Model A scores 74.1 and model B 72.8" decides which model ships and which paper gets accepted, yet that gap can come from the prompt format, the scoring rule, test questions leaked into training data, or luck in which questions were asked. To read a ranking of models, or to run your own evaluation, you need to know how LLM scores are produced and how uncertain they are.

**Builds on:** [[Benchmarks]] · [[Evaluation Metrics]] · [[Language Models]] · [[Decoding and Sampling]] · [[Expectation and Variance]] · [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]]<br>**Leads to:** [[Experiments and Statistics]] · [[Data Quality]] · [[Calibration and Uncertainty]]
{: .nb-path}

## A benchmark score is an estimate

A benchmark is a sample of $$n$$ questions out of all the questions of this kind that one could ask, and a score is the fraction answered correctly. Before you get that number you make three choices, and each can change it by several percentage points:

1. **The prompt**: the instructions, how many solved examples are shown first ([[Few-Shot|few-shot]] examples), the markers that separate user and model turns (chat template), and where the answer options go.
2. **How the answer is extracted**: read the probability of the option letters, compare the probability of each full answer, or let the model write freely and find the answer in its text. The next section explains all three.
3. **How the output is produced**: always take the most probable next token (greedy decoding), or draw tokens at random at some [[Temperature|temperature]], where a higher temperature gives more varied output. Also: one answer per question or several, and how many tokens a reasoning model may use to think before it answers.

A fourth factor is outside the evaluation itself: whether the test questions were in the training data. We look at scoring first, from multiple choice to agents, then at uncertainty, then at test questions in the training data (**contamination**), and finally at judging open-ended answers.

## Scoring multiple choice

MMLU, a standard knowledge benchmark, has about 14,000 test questions over 57 subjects, each with four options A to D, so random guessing scores 25%. There are three common ways to score the same question.

**Letter probability.** Show the question and the lettered options, end the prompt with "Answer:", and compare the model's next-token probabilities for " A", " B", " C", " D". The highest one is the model's answer. This is cheap, because the model runs only once per question and writes nothing. It works for large models that were trained to follow instructions. Small **base models**, which were only trained to continue text, often do not understand the format with letters. They put most of the probability on some other token and score near the 25% of guessing, even when they "know" the answer.

**Cloze likelihood.** Do not show letters. For each option $$a$$ with tokens $$a_1, \dots, a_m$$, compute how probable the model finds it as a continuation of the question $$x$$. The probability of the whole option is the product of the probabilities of its tokens, each given the question and the tokens before it ($$a_{<j}$$). With logarithms the product becomes a sum, the **log-likelihood**:

$$
\log P(a \mid x) = \sum_{j=1}^{m} \log p(a_j \mid x, a_{<j}) ,
$$

and pick the highest. This needs no special format, so it also works for weak base models, and it is used to follow small models during pretraining. It has one problem. Every probability is at most 1, so its logarithm is at most 0, and a longer answer adds up more negative terms. The plain sum therefore favours short options. One common fix divides the sum by the number of tokens or characters. Another subtracts the log-likelihood of the same answer after a prompt without the question, such as "Answer:". This removes the advantage of answers that are common phrases anyway.

**Generate and parse.** Let the model answer freely (possibly after a [[Chain-of-Thought|chain of thought]]) and extract the final letter with a rule, such as "take the letter after *the answer is*". This is closest to how models are used, and reasoning models need it, because they must write out their thinking first. But if the rule does not find the letter, the answer counts as wrong. A model that writes "I would go for the second option" then looks as if it did not know the answer.

### How length normalization flips an answer

An illustrative example: "The capital of Australia is" with options " Sydney" (one token) and " Canberra" (three tokens, say " Can", "ber", "ra"). Suppose the model gives the tokens the following log-probabilities (natural logarithm, so −1.60 is a probability of $$e^{-1.6} = 0.20$$ and −0.05 one of 0.95):

| option | token log-probs | sum | mean per token |
|---|---|---|---|
| Sydney | −1.60 | −1.60 | −1.60 |
| Canberra | −2.00, −0.10, −0.05 | −2.15 | −0.72 |

The model gives "Can" only a probability of 0.14 as the first token, but after "Can" the rest, "berra", is nearly certain. The sum is higher for Sydney ($$-1.60 > -2.15$$), which is wrong. The mean per token is higher for Canberra ($$-2.15/3 = -0.72 > -1.60$$), which is right. In another example it can be the other way round, so neither rule is always correct. This has a practical consequence: two papers that evaluate the same model with different rules can report different numbers. Compare scores only if they come from the same evaluation program and settings (the **harness**).

Figure 1 shows how large the effect is on real benchmarks: the same six models scored three ways.

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluating-llms-multiple-choice-scoring.png" alt="Two grouped bar charts of exact-match accuracy for six base models (Anthropic-LM v4-s3 52B, BLOOM 176B, GPT-J 6B, GPT-NeoX 20B, OPT 175B, OPT 66B), three bars each. HellaSwag, left: orange bars are highest, 0.66 to 0.80; green 0.49 to 0.59; blue lowest, about 0.26 to 0.30 except 0.54 for Anthropic-LM. OpenbookQA, right: green bars highest for five models, 0.51 to 0.58; orange about 0.41 to 0.45; blue 0.26 to 0.33, except Anthropic-LM, whose blue bar is the highest of all at 0.69." width="640" loading="lazy">
<figcaption>Figure 1. Accuracy of six base models on two multiple-choice benchmarks under three scoring rules: lettered options in one prompt, answered with a letter (blue); each option scored separately by its likelihood, the cloze method (orange); and the same likelihood divided by the option's probability after a neutral prompt (green). HellaSwag asks for the most sensible continuation of a short story, OpenbookQA asks simple science questions. On HellaSwag the cloze score (orange) is highest, by up to 49 points over the lettered format. On OpenbookQA the divided score (green) is highest for five models. The sixth, Anthropic-LM, does best with letters. The best rule depends on both the benchmark and the model.
<span class="nb-credit">Source: adapted from Liang et al. (2022), <a href="https://arxiv.org/abs/2211.09110">Holistic Evaluation of Language Models</a>, Fig. 33 (two of eight panels, cropped; colour key in the caption). CC BY 4.0.</span></figcaption>
</figure>

## Code and pass@k

For code, the answer is checked by running it on unit tests, small programs that compare the output with the expected one. Each answer the model writes is called a **sample**. Because the tokens are drawn at random, a model may solve a problem in one sample and fail in the next. **pass@k** is the probability that at least one of $$k$$ samples passes. If a single sample passes with probability $$p$$, it fails with probability $$1 - p$$, and $$k$$ independent samples all fail with probability $$(1 - p)^k$$. In all other cases at least one passes:

$$
\text{pass@}k = 1 - (1 - p)^k .
$$

We do not know $$p$$; we estimate it from samples. HumanEval (Chen et al., 2021), 164 Python problems with tests, introduced the standard estimator.

### The unbiased estimator

For each problem, draw $$n \ge k$$ samples and count the $$c$$ that pass. The obvious plug-in estimate replaces $$p$$ by $$\hat p = c/n$$:

$$
\widehat{\text{pass@}k}_{\text{naive}} = 1 - \left(1 - \frac{c}{n}\right)^k .
$$

This estimate is too low on average. Take a problem that one sample solves with probability $$p = 0.5$$, and $$k = 2$$. The true pass@2 is $$1 - 0.5^2 = 0.75$$. Now draw $$n = 2$$ samples and apply the formula. Both fail with probability $$0.5 \cdot 0.5 = 0.25$$, both pass with probability 0.25, and exactly one passes in the remaining 0.5. With one pass, $$\hat p = 1/2$$ and the formula gives $$1 - 0.5^2 = 0.75$$:

| passes $$c$$ | how often | naive estimate |
|---|---|---|
| 0 | 0.25 | 0 |
| 1 | 0.50 | 0.75 |
| 2 | 0.25 | 1 |

The average is $$0.5 \cdot 0.75 + 0.25 \cdot 1 = 0.625$$, not 0.75. Look at the middle row. We made two tries and one of them passed, so this pair of tries did succeed, yet the formula gives only 0.75.

The same happens for every $$k \ge 2$$. The probability that all $$k$$ tries fail is $$f(p) = (1 - p)^k$$, and the curve of this function bends upward (it is convex). For such a curve, the average of the values is at least the value at the average; this is Jensen's inequality, $$\mathbb{E}[f(\hat p)] \ge f(\mathbb{E}[\hat p]) = f(p)$$. So the naive estimate of the failure probability is too high on average, and its pass@k too low.

**The fix** is to ask a question about the $$n$$ samples we actually have: if we pick $$k$$ of them at random, without replacement, how likely is it that all $$k$$ fail? There are $$n - c$$ failures, so this is the number of ways to pick $$k$$ failures over the number of ways to pick any $$k$$ samples. Write $$\binom{n}{k}$$ ("n choose k") for the number of ways to pick $$k$$ things out of $$n$$; for example $$\binom{10}{5} = 252$$. Then the estimate is

$$
\widehat{\text{pass@}k} = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} .
$$

In the small example $$n = k = 2$$, so we pick both samples. The estimate is 0 if none passed and 1 if at least one did. For the three rows this is 0, 1 and 1, and the average is $$0.50 \cdot 1 + 0.25 \cdot 1 = 0.75$$, the true value.

**Why it is unbiased.** If you pick $$k$$ samples at random from $$n$$ independent ones, what you hold is just $$k$$ independent samples. So the estimate is right on average for each problem; the benchmark score is its mean over all problems.

<details class="nb-more" markdown="1">
<summary markdown="span">Proof that the estimate is unbiased</summary>

Let $$F$$ be the event that $$k$$ samples, chosen at random from the $$n$$, all fail. Conditional on the $$n$$ outcomes, the chance of $$F$$ is exactly $$\binom{n-c}{k} / \binom{n}{k}$$. Average over the randomness of the $$n$$ samples (the tower rule of [[Expectation and Variance|expectation]]):

$$
\mathbb{E}\left[\frac{\binom{n - c}{k}}{\binom{n}{k}}\right] = \mathbb{E}\big[P(F \mid \text{the } n \text{ outcomes})\big]
$$

$$
= P(F) .
$$

But $$k$$ samples chosen at random from $$n$$ independent samples are themselves just $$k$$ independent samples, each failing with probability $$1 - p$$, so

$$
P(F) = (1 - p)^k ,
$$

and the expectation of the estimator is $$1 - (1-p)^k$$, the true pass@k.

</details>

**By hand.** With $$n = 10$$ samples of which $$c = 2$$ pass, and $$k = 5$$:

$$
\widehat{\text{pass@}5} = 1 - \frac{\binom{8}{5}}{\binom{10}{5}} = 1 - \frac{56}{252} = 0.778 ,
$$

while the naive estimate is $$1 - 0.8^5 = 0.672$$. Note also that if $$n - c < k$$, every $$k$$-subset contains a pass and the estimate is 1. The binomial coefficients get huge for $$n$$ in the hundreds, so programs compute the same number as a product over $$i$$ from $$n - c + 1$$ to $$n$$, here 9 and 10: $$1 - \prod_{i = n - c + 1}^{n} \left(1 - k/i\right)$$, which gives the same 0.778 here.

<figure class="nb-fig">
<svg viewBox="0 0 520 290" width="520" role="img" aria-label="Expected value of the naive and unbiased pass@k estimators versus k for 20 samples per problem and true per-sample success 0.1">
<line class="grid" x1="60" y1="230.0" x2="480" y2="230.0"/>
<text class="ts" text-anchor="end" x="52" y="234.0">0.00</text>
<line class="grid" x1="60" y1="180.0" x2="480" y2="180.0"/>
<text class="ts" text-anchor="end" x="52" y="184.0">0.25</text>
<line class="grid" x1="60" y1="130.0" x2="480" y2="130.0"/>
<text class="ts" text-anchor="end" x="52" y="134.0">0.50</text>
<line class="grid" x1="60" y1="80.0" x2="480" y2="80.0"/>
<text class="ts" text-anchor="end" x="52" y="84.0">0.75</text>
<line class="grid" x1="60" y1="30.0" x2="480" y2="30.0"/>
<text class="ts" text-anchor="end" x="52" y="34.0">1.00</text>
<line class="ax" x1="60" y1="230" x2="480" y2="230"/>
<line class="ax" x1="60" y1="30" x2="60" y2="230"/>
<text class="ts tc" x="60.0" y="246">1</text>
<text class="ts tc" x="148.4" y="246">5</text>
<text class="ts tc" x="258.9" y="246">10</text>
<text class="ts tc" x="369.5" y="246">15</text>
<text class="ts tc" x="480.0" y="246">20</text>
<text class="ts tc" x="270" y="266">k (samples allowed per problem), from n = 20 generated</text>
<text class="ts" x="8" y="18">expected pass@k estimate</text>
<path class="c1 thick" d="M60.0,210.0 L82.1,192.0 L104.2,175.8 L126.3,161.2 L148.4,148.1 L170.5,136.3 L192.6,125.7 L214.7,116.1 L236.8,107.5 L258.9,99.7 L281.1,92.8 L303.2,86.5 L325.3,80.8 L347.4,75.8 L369.5,71.2 L391.6,67.1 L413.7,63.4 L435.8,60.0 L457.9,57.0 L480.0,54.3"/>
<path class="c2 thick dash" d="M60.0,210.0 L82.1,192.9 L104.2,178.2 L126.3,165.5 L148.4,154.4 L170.5,144.8 L192.6,136.3 L214.7,128.8 L236.8,122.2 L258.9,116.4 L281.1,111.2 L303.2,106.5 L325.3,102.3 L347.4,98.5 L369.5,95.1 L391.6,92.1 L413.7,89.3 L435.8,86.7 L457.9,84.4 L480.0,82.3"/>
<circle class="f1" cx="60.0" cy="210.0" r="2.5"/>
<circle class="f1" cx="82.1" cy="192.0" r="2.5"/>
<circle class="f1" cx="104.2" cy="175.8" r="2.5"/>
<circle class="f1" cx="126.3" cy="161.2" r="2.5"/>
<circle class="f1" cx="148.4" cy="148.1" r="2.5"/>
<circle class="f1" cx="170.5" cy="136.3" r="2.5"/>
<circle class="f1" cx="192.6" cy="125.7" r="2.5"/>
<circle class="f1" cx="214.7" cy="116.1" r="2.5"/>
<circle class="f1" cx="236.8" cy="107.5" r="2.5"/>
<circle class="f1" cx="258.9" cy="99.7" r="2.5"/>
<circle class="f1" cx="281.1" cy="92.8" r="2.5"/>
<circle class="f1" cx="303.2" cy="86.5" r="2.5"/>
<circle class="f1" cx="325.3" cy="80.8" r="2.5"/>
<circle class="f1" cx="347.4" cy="75.8" r="2.5"/>
<circle class="f1" cx="369.5" cy="71.2" r="2.5"/>
<circle class="f1" cx="391.6" cy="67.1" r="2.5"/>
<circle class="f1" cx="413.7" cy="63.4" r="2.5"/>
<circle class="f1" cx="435.8" cy="60.0" r="2.5"/>
<circle class="f1" cx="457.9" cy="57.0" r="2.5"/>
<circle class="f1" cx="480.0" cy="54.3" r="2.5"/>
<line class="c1 thick" x1="250" y1="170" x2="272" y2="170"/><text class="ts" x="278" y="174">true pass@k = 1 − (1 − p)^k</text>
<circle class="f1" cx="261" cy="188" r="2.5"/><text class="ts" x="278" y="192">mean of the unbiased estimator</text>
<line class="c2 thick dash" x1="250" y1="206" x2="272" y2="206"/><text class="ts" x="278" y="210">mean of the naive 1 − (1 − c/n)^k</text>
</svg>
<figcaption>Figure 2. Average pass@k estimate when each problem gets n = 20 samples and a single sample passes with probability p = 0.1, computed exactly over the binomial distribution of c. The unbiased estimator (dots) lies on the true curve for every k. The naive plug-in estimate (dashed) falls further below it as k grows: at k = 20 it averages 0.74 against a true 0.88.</figcaption>
</figure>

pass@1 with greedy decoding measures what a user gets from one try; pass@k for larger $$k$$ measures what you could get from $$k$$ tries if something always picked a correct one when there is one (a perfect **verifier**, such as a complete set of tests). That is why it matters for [[Reasoning and Chain-of-Thought|reasoning]] and agents that can run tests. The two can rank models differently: a higher temperature usually makes the single answer worse, which lowers pass@1, but the answers differ more from each other, so at least one of 100 is more likely to be right, which raises pass@100 (Figure 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluating-llms-pass-at-k-temperature.png" alt="Two stacked plots against the number of samples k on a log axis from 1 to 100. Top: pass@k curves for temperatures 0.0 to 1.2. T = 0 is flat at about 0.16; at k = 1 low temperatures score highest, while at k = 100 temperatures 0.6 and 0.8 reach about 0.40 and T = 0.2 only about 0.27. Bottom: the best temperature as a step function of k, rising from 0.2 at k = 1 to 0.4, 0.6 and 0.8 by k = 100." width="400" loading="lazy">
<figcaption>Figure 3. pass@k of a 679M-parameter code model on HumanEval for several sampling temperatures (top) and the temperature that maximizes pass@k for each k (bottom). Greedy decoding (T = 0) cannot gain from more samples, because every sample is the same. The more samples a verifier can choose from, the more it pays to sample diversely: the best temperature rises from 0.2 for pass@1 to 0.8 for pass@100.
<span class="nb-credit">Source: Chen et al. (2021), <a href="https://arxiv.org/abs/2107.03374">Evaluating Large Language Models Trained on Code</a>, Fig. 5.</span></figcaption>
</figure>

### Succeeding every time (pass^k)

pass@k is generous: one good try is enough. An agent that does the same kind of job every day has to succeed every time. **pass^k** (Yao et al., 2024) is the probability that all $$k$$ independent tries succeed, $$p^k$$. The counting argument above also gives its unbiased estimate. Pick $$k$$ of the $$n$$ tries at random: in what share of the possible picks did every try pass?

$$
\widehat{p^k} = \frac{\binom{c}{k}}{\binom{n}{k}} .
$$

**By hand.** Turn the last example round: $$c = 8$$ of $$n = 10$$ runs pass, and $$k = 5$$. The estimate is $$\binom{8}{5} / \binom{10}{5} = 56/252 = 0.222$$. The naive estimate $$0.8^5 = 0.328$$ is now too high on average, because the curve of $$p^k$$ also bends upward.

<figure class="nb-fig">
<svg viewBox="0 0 520 290" width="520" role="img" aria-label="Share of tasks solved versus number of runs k from 1 to 8 for two agents with the same single-run success of 0.7">
<line class="grid" x1="60" y1="230.0" x2="480" y2="230.0"/>
<text class="ts" text-anchor="end" x="52" y="234.0">0.00</text>
<line class="grid" x1="60" y1="180.0" x2="480" y2="180.0"/>
<text class="ts" text-anchor="end" x="52" y="184.0">0.25</text>
<line class="grid" x1="60" y1="130.0" x2="480" y2="130.0"/>
<text class="ts" text-anchor="end" x="52" y="134.0">0.50</text>
<line class="grid" x1="60" y1="80.0" x2="480" y2="80.0"/>
<text class="ts" text-anchor="end" x="52" y="84.0">0.75</text>
<line class="grid" x1="60" y1="30.0" x2="480" y2="30.0"/>
<text class="ts" text-anchor="end" x="52" y="34.0">1.00</text>
<line class="ax" x1="60" y1="230" x2="480" y2="230"/>
<line class="ax" x1="60" y1="30" x2="60" y2="230"/>
<text class="ts tc" x="60" y="246">1</text>
<text class="ts tc" x="120" y="246">2</text>
<text class="ts tc" x="180" y="246">3</text>
<text class="ts tc" x="240" y="246">4</text>
<text class="ts tc" x="300" y="246">5</text>
<text class="ts tc" x="360" y="246">6</text>
<text class="ts tc" x="420" y="246">7</text>
<text class="ts tc" x="480" y="246">8</text>
<text class="ts tc" x="270" y="266">k (runs per task)</text>
<text class="ts" x="8" y="18">share of tasks</text>
<path class="c3 thick dash" d="M60.0,90.0 L480.0,90.0"/>
<path class="c1 thick" d="M60.0,90.0 L120.0,48.0 L180.0,35.4 L240.0,31.6 L300.0,30.5 L360.0,30.1 L420.0,30.0 L480.0,30.0"/>
<path class="c2 thick" d="M60.0,90.0 L120.0,132.0 L180.0,161.4 L240.0,182.0 L300.0,196.4 L360.0,206.5 L420.0,213.5 L480.0,218.5"/>
<circle class="f1" cx="60" cy="90.0" r="3"/>
<circle class="f1" cx="120" cy="48.0" r="3"/>
<circle class="f1" cx="180" cy="35.4" r="3"/>
<circle class="f1" cx="240" cy="31.6" r="3"/>
<circle class="f1" cx="300" cy="30.5" r="3"/>
<circle class="f1" cx="360" cy="30.1" r="3"/>
<circle class="f1" cx="420" cy="30.0" r="3"/>
<circle class="f1" cx="480" cy="30.0" r="3"/>
<circle class="f2" cx="60" cy="90.0" r="3"/>
<circle class="f2" cx="120" cy="132.0" r="3"/>
<circle class="f2" cx="180" cy="161.4" r="3"/>
<circle class="f2" cx="240" cy="182.0" r="3"/>
<circle class="f2" cx="300" cy="196.4" r="3"/>
<circle class="f2" cx="360" cy="206.5" r="3"/>
<circle class="f2" cx="420" cy="213.5" r="3"/>
<circle class="f2" cx="480" cy="218.5" r="3"/>
<text class="ts" text-anchor="end" x="478" y="50">agent B, at least one of k runs works (pass@k)</text>
<text class="ts" text-anchor="end" x="478" y="106">agent A, both measures: always the same 70% of tasks</text>
<text class="ts" text-anchor="end" x="478" y="174">agent B, all k runs work (pass^k)</text>
</svg>
<figcaption>Figure 4. Two agents that each solve 70% of the tasks in a single run (computed). Agent A always solves the same 70%, so more runs change nothing (dashed). Agent B solves every task with probability 0.7: with up to eight tries it solves nearly all of them at least once (blue), but it solves only 0.7⁸ = 6% of the tasks eight times in a row (orange).</figcaption>
</figure>

Single runs cannot tell these two agents apart (Figure 4), so report pass^k too. The drop is large in practice: the best agent in the paper that introduced it solved about 61% of its online-shop service tasks in one run, but fewer than 25% eight times in a row. Repeat runs even at temperature 0. There the model should always give the same answer, but in practice small rounding differences on the hardware can change it ([[Decoding and Sampling]]).

## Evaluating agents

An [[LLM Agents and Tool Use|agent]] is a model in a loop with tools, so its score belongs to the model and to the **scaffold** around it (also called the agent harness): the fixed instructions given at the start (system prompt), the tools, which earlier steps stay in the model's input, and the limits on steps and time. In Figure 5, one change of scaffold raises some models by up to 10 points and lowers others by up to 13, and so changes which model looks best.

<figure class="nb-fig">
<svg viewBox="0 0 520 300" width="520" role="img" aria-label="Accuracy versus total cost on 300 web tasks for nine model settings, each run in two agent scaffolds and joined by a line">
<line class="grid" x1="60" y1="250.0" x2="480" y2="250.0"/>
<text class="ts" text-anchor="end" x="52" y="254.0">15%</text>
<line class="grid" x1="60" y1="213.3" x2="480" y2="213.3"/>
<text class="ts" text-anchor="end" x="52" y="217.3">20%</text>
<line class="grid" x1="60" y1="176.7" x2="480" y2="176.7"/>
<text class="ts" text-anchor="end" x="52" y="180.7">25%</text>
<line class="grid" x1="60" y1="140.0" x2="480" y2="140.0"/>
<text class="ts" text-anchor="end" x="52" y="144.0">30%</text>
<line class="grid" x1="60" y1="103.3" x2="480" y2="103.3"/>
<text class="ts" text-anchor="end" x="52" y="107.3">35%</text>
<line class="grid" x1="60" y1="66.7" x2="480" y2="66.7"/>
<text class="ts" text-anchor="end" x="52" y="70.7">40%</text>
<line class="grid" x1="60" y1="30.0" x2="480" y2="30.0"/>
<text class="ts" text-anchor="end" x="52" y="34.0">45%</text>
<line class="ax" x1="60" y1="250" x2="480" y2="250"/>
<line class="ax" x1="60" y1="30" x2="60" y2="250"/>
<line class="ax" x1="106.6" y1="250" x2="106.6" y2="254"/>
<text class="ts tc" x="106.6" y="267">200</text>
<line class="ax" x1="219.0" y1="250" x2="219.0" y2="254"/>
<text class="ts tc" x="219.0" y="267">400</text>
<line class="ax" x1="331.4" y1="250" x2="331.4" y2="254"/>
<text class="ts tc" x="331.4" y="267">800</text>
<line class="ax" x1="443.8" y1="250" x2="443.8" y2="254"/>
<text class="ts tc" x="443.8" y="267">1,600</text>
<text class="ts tc" x="270" y="287">cost of the whole benchmark (US dollars, log scale)</text>
<text class="ts" x="8" y="18">tasks solved</text>
<line class="c2" x1="81.3" y1="49.8" x2="318.0" y2="125.3"/>
<line class="c1" x1="140.3" y1="90.9" x2="441.5" y2="66.7"/>
<line class="c1" x1="186.1" y1="90.9" x2="444.8" y2="71.8"/>
<line class="c1" x1="205.3" y1="137.8" x2="390.5" y2="71.8"/>
<line class="c1" x1="168.0" y1="152.5" x2="355.2" y2="79.1"/>
<line class="c2" x1="148.4" y1="74.0" x2="207.1" y2="147.3"/>
<line class="c3" x1="156.0" y1="137.8" x2="133.9" y2="93.8"/>
<line class="c2" x1="128.6" y1="125.3" x2="171.3" y2="213.3"/>
<line class="c2" x1="72.8" y1="127.5" x2="107.8" y2="225.8"/>
<circle class="f2" cx="81.3" cy="49.8" r="4"/>
<circle class="f1" cx="140.3" cy="90.9" r="4"/>
<circle class="f1" cx="186.1" cy="90.9" r="4"/>
<circle class="f1" cx="205.3" cy="137.8" r="4"/>
<circle class="f1" cx="168.0" cy="152.5" r="4"/>
<circle class="f2" cx="148.4" cy="74.0" r="4"/>
<circle class="f3" cx="156.0" cy="137.8" r="4"/>
<circle class="f2" cx="128.6" cy="125.3" r="4"/>
<circle class="f2" cx="72.8" cy="127.5" r="4"/>
<rect class="f2" x="314.0" y="121.3" width="8" height="8"/>
<rect class="f1" x="437.5" y="62.7" width="8" height="8"/>
<rect class="f1" x="440.8" y="67.8" width="8" height="8"/>
<rect class="f1" x="386.5" y="67.8" width="8" height="8"/>
<rect class="f1" x="351.2" y="75.1" width="8" height="8"/>
<rect class="f2" x="203.1" y="143.3" width="8" height="8"/>
<rect class="f3" x="129.9" y="89.8" width="8" height="8"/>
<rect class="f2" x="167.3" y="209.3" width="8" height="8"/>
<rect class="f2" x="103.8" y="221.8" width="8" height="8"/>
<text class="ts" x="90" y="46">GPT-5</text>
<text class="ts" x="326" y="129">GPT-5</text>
<text class="ts" x="155" y="63">o3</text>
<text class="ts" x="216" y="160">o3</text>
<text class="ts" text-anchor="end" x="478" y="54">Claude Sonnet 4</text>
<text class="ts" x="348" y="98">Claude 3.7 Sonnet</text>
<text class="ts" text-anchor="end" x="126" y="88">GPT-4.1</text>
<text class="ts" x="181" y="208">o4-mini, high effort</text>
<text class="ts" x="117" y="231">o4-mini, low effort</text>
<circle class="cm" cx="342" cy="187" r="4"/><text class="ts" x="354" y="191">SeeAct scaffold</text>
<rect class="cm" x="338" y="198" width="8" height="8"/><text class="ts" x="354" y="206">Browser-Use scaffold</text>
</svg>
<figcaption>Figure 5. Nine model settings on the same 300 web tasks in two scaffolds, SeeAct (circle) and Browser-Use (square). Browser-Use helps the Claude models (blue, each with and without thinking), hurts the OpenAI reasoning models (orange) and usually costs more: the two best results, 42% and 40%, cost 171 and 1,577 dollars. Each score has a 95% interval of about ±5 points, so read the pattern, not single gaps.
<span class="nb-credit">Data: Kapoor et al. (2025), <a href="https://arxiv.org/abs/2510.11977">Holistic Agent Leaderboard</a>, Table A16. Not shown: two models run in one scaffold only, and Gemini 2.0 Flash, off the axis with 27% and 29% for under 10 dollars. Figure drawn for this notebook.</span></figcaption>
</figure>

**Grade the final state.** Check what the agent leaves behind, not what it says: run the tests, or compare the database with the state it should end in. Grade the steps it took only where a step is required or forbidden, because a good agent may reach the goal in a way you did not think of. Start every run from a fresh copy of the environment.

**Test the test first.** A reference solution must pass every task, and an agent that does nothing must pass none. On one set of airline-service tasks the do-nothing agent passed 38%, because requests that must be refused counted as solved when nothing changed ([Zhu et al., 2025](https://arxiv.org/abs/2507.02825)). Such tasks should ask for an explicit refusal. If another LLM plays the user, check it too: in two test sets the simulated user made mistakes in 40 to 47% of the conversations, and made 12 to 13% unsolvable ([Barres et al., 2025](https://arxiv.org/abs/2506.07982)). Then read some transcripts, the full records of what the agent did and saw: they show whether the agent, the tools or the checker failed.

**Report effort next to accuracy.** Retries, more steps and longer thinking can buy accuracy: one open-weight reasoning model scored 67% on a set of hard science questions when set to think little (low effort) and 80% when set to think long (high effort) ([OpenAI, 2025](https://arxiv.org/abs/2508.10925)). They can also buy nothing: in the study of Figure 5, higher effort brought no gain in 21 of 36 comparisons. State the limits on tokens and steps (an answer cut off at the limit counts as wrong), report the mean cost per task, and compare systems at equal cost.

## How uncertain is a score?

### The standard error of an accuracy

If the $$n$$ questions are a random sample and question $$i$$ is answered correctly with outcome $$X_i \in \{0, 1\}$$, the score $$\hat a = \frac{1}{n} \sum_i X_i$$ is the share of ones. Let $$a$$ be the true accuracy, the one you would get with endlessly many questions. Each $$X_i$$ is 1 with probability $$a$$ and has variance $$a(1 - a)$$. Averaging $$n$$ independent values divides this by $$n$$ ([[Expectation and Variance#Averaging shrinks noise|the variance of a mean]]). The square root is the typical error of the score, the **standard error**:

$$
\mathrm{SE}(\hat a) = \sqrt{\frac{a (1 - a)}{n}} ,
$$

and by the [[Gaussian Distribution#The central limit theorem|central limit theorem]] an approximate 95% confidence interval is $$\hat a \pm 1.96\, \mathrm{SE}$$. The standard error is largest at $$a = 0.5$$. For the 164 questions of HumanEval it is $$\sqrt{0.5 \cdot 0.5 / 164} = 0.039$$, or 3.9 points, and the interval reaches $$1.96 \cdot 3.9 = 7.7$$ points to each side (its half-width). The table gives the same numbers for two larger test sets; GSM8K consists of school maths problems.

| benchmark | test questions $$n$$ | SE at 50% | 95% CI half-width |
|---|---|---|---|
| HumanEval | 164 | 3.9 points | ±7.7 points |
| GSM8K | 1,319 | 1.4 points | ±2.7 points |
| MMLU | about 14,000 | 0.4 points | ±0.8 points |

A one-point difference on HumanEval cannot be told apart from noise; on MMLU it may be real. Questions often come in groups (several questions about one passage, many items generated from one template), and a model that misunderstands the passage fails on all of them at once. Ten such questions tell you less than ten unrelated ones, so the true standard error is larger than the formula says. **Clustered standard errors** correct this by treating each group, not each question, as one independent unit.

### More questions beat more samples

With sampling at $$T > 0$$, a score is noisy for two reasons:

- **Which questions were drawn.** By luck, the benchmark may contain more easy questions than usual.
- **Luck in each answer.** The same model answers the same question differently each time.

Asking each question several times averages out the second kind of luck. It does nothing about the first. Say a model solves half of all questions with probability 0.9 and the other half with probability 0.3, so its true score is $$(0.9 + 0.3)/2 = 60\%$$. The standard error of its measured score is then:

| questions | samples per question | standard error |
|---|---|---|
| 100 | 1 | 4.9 points |
| 100 | 10 | 3.2 points |
| 100 | unlimited | 3.0 points |
| 1,000 | 1 | 1.5 points |

The second and the last row cost the same 1,000 answers. Spending them on new questions helps much more.

**In general**, let question $$i$$ have success probability $$p_i$$ (it varies across questions), and score it by the mean $$s_i$$ of $$m$$ samples. The law of total variance splits the variance of one question's score into the two parts, questions first and sampling second:

$$
\mathrm{Var}(s_i) = \mathrm{Var}\big(\mathbb{E}[s_i \mid p_i]\big) + \mathbb{E}\big[\mathrm{Var}(s_i \mid p_i)\big]
$$

$$
= \mathrm{Var}(p_i) + \frac{\mathbb{E}[p_i (1 - p_i)]}{m} .
$$

In the example, $$p_i$$ is always 0.3 away from its mean of 0.6, so $$\mathrm{Var}(p_i) = 0.3^2 = 0.09$$. The second average is $$(0.9 \cdot 0.1 + 0.3 \cdot 0.7)/2 = 0.15$$. So the sum is $$0.09 + 0.15/m$$. Averaging over $$n$$ independent questions divides it by $$n$$, and the square root gives the table: for $$n = 100$$ and $$m = 10$$ it is $$\sqrt{(0.09 + 0.015)/100} = 0.032$$, or 3.2 points. More samples per question shrink only the second term. So several samples per question reduce the luck in the answers, but they cannot make a 164-question benchmark as precise as a 14,000-question one.

### Comparing two models on the same questions

Some questions are hard for every model. If a benchmark happens to contain many of them, the scores of both models fall together, and the gap between them hardly moves. Two separate confidence intervals ignore this and make the gap look less certain than it is. So compare the models question by question.

**By hand.** On 500 questions, model A scores 70% and model B 75%. B is right where A is wrong on 45 questions, A right where B is wrong on 20, and they agree on the other 435.

Give each question a difference $$D_i = X_i^{B} - X_i^{A}$$: $$1$$ if only B is right, $$-1$$ if only A is right, $$0$$ if they agree. The mean difference is $$\bar D = (45 - 20)/500 = 0.05$$. For the variance we need the mean of the squares, $$\overline{D^2}$$. The square $$D_i^2$$ is 1 on the $$45 + 20 = 65$$ questions where the models disagree and 0 on all others, so

$$
\mathrm{Var}(D) = \overline{D^2} - \bar D^2 = \frac{65}{500} - 0.05^2 = 0.1275 ,
$$

$$
\mathrm{SE}(\bar D) = \sqrt{0.1275 / 500} = 0.016 .
$$

The gain is $$z = 0.05 / 0.016 = 3.1$$ standard errors away from zero, and its 95% interval is $$5 \pm 1.96 \cdot 1.6$$, or 1.9 to 8.1 points. The interval does not contain zero, so luck with the questions is an unlikely explanation.

Now suppose we had ignored that both models answered the same questions. The variances of the two scores then simply add, and the standard error would be $$\sqrt{0.7 \cdot 0.3/500 + 0.75 \cdot 0.25/500} = 0.028$$, giving $$z = 1.8$$ and an interval that includes zero.

**Why pairing helps.** The variance of a difference is $$\mathrm{Var}(X^B) + \mathrm{Var}(X^A) - 2\,\mathrm{Cov}(X^A, X^B)$$. The last term, the covariance, is positive when the two models tend to be right and wrong on the same questions. This is usually so, and subtracting it makes the variance smaller. Only the 65 questions where the models disagree say which one is better. A test that uses exactly these, here 45 against 20, is **McNemar's test**, and [[Experiments and Statistics]] covers paired tests, seeds and multiple comparisons in general.

## Contamination

Pretraining corpora are scraped from the web, and benchmark questions are on the web: in the original repositories, in papers, in blog posts that discuss them. A model that has seen a test question during training can answer it from memory. This is called **contamination**, and the score then partly measures memory instead of ability.

**Detecting it.** The GPT-3 paper searched the training data for 13-grams from the benchmark, meaning runs of 13 consecutive words that occur in both. It then also reported the score on the "clean" questions without such a match. Without access to the training data, one can test memorization directly: give the model the first half of a test question and see whether it completes the rest word for word, or compare its loss on the original items with its loss on paraphrases (much lower loss on the exact wording suggests it was seen). Some benchmarks put a **canary string** into their files, a long random code that occurs nowhere else. People who build training data can search for it and remove the files. A model that can write out the code must have seen them.

**Avoiding it.** Keep a private test set that never appears online. Use benchmarks that are refreshed over time and evaluate only on questions published after the date at which the model's training data ends (its training cutoff), as LiveCodeBench does with programming-contest problems. Rewrite the questions with other words and numbers. Those who train the model can decontaminate the training data, that is, remove documents that overlap with known test sets, the same near-duplicate detection used for [[Data Quality|deduplication]].

**Agents can look it up.** A model with tools can also find the answer during the test: on the web, in a repository's later commits, in leftover files. In an audit of three open coding models, up to 72% of the runs solved their task with such a lookup or with code recalled from training on one benchmark, but at most 8% on a second one ([Ludwig et al., 2026](https://arxiv.org/abs/2609.06780)). Block access the task does not need, forbid lookups in the instructions, and search the transcripts for them.

The broader problem is **benchmark overfitting** without any leak: when a community tunes architectures, data mixtures and prompts against the same public test set for years, the test set slowly turns into a validation set: choices are made on it, so a part of the score comes from fitting these particular questions ([[Train, Validation and Test Sets]]). How much harm this does is less clear: for ImageNet, a fresh test set lowered all the scores but kept the order of the models ([[Benchmarking#Do test sets wear out?|Benchmarks]]).

## Saturated benchmarks and wrong answer keys

Benchmarks contain mistakes too ([[Data Quality]]): wrong **answer keys** (the stored answers that the model's answers are compared with), and questions that are ambiguous or contradict themselves. Audits found such flaws in 27 of 300 GSM8K questions ([Vendrow et al., 2025](https://arxiv.org/abs/2502.03461)) and in about 6.5% of MMLU ([Gema et al., 2024](https://arxiv.org/abs/2406.04127)). That hardly matters while models score 60%, but near the top it hides the differences.

**By hand.** Of 1,000 questions, 50 have a wrong key, so a correct answer to them is marked wrong. Model A solves 96% of the other 950 and model B 98%, so they make $$0.04 \cdot 950 = 38$$ and $$0.02 \cdot 950 = 19$$ real mistakes. The benchmark adds the 50 wrong keys to both and reports $$88/1{,}000 = 8.8\%$$ and $$69/1{,}000 = 6.9\%$$ errors. So B makes half as many mistakes as A, but it looks as if it made only a fifth fewer. A model that answers all 1,000 questions correctly scores 95% here. A higher score means that the model also gives the wrong answers of the key, so it has probably memorized them.

A benchmark is **saturated** when the best models are so close to the highest reachable score that it no longer separates them. Re-check the questions that strong models miss, publish the corrections, and move to a harder test, after checking that one too. In 2026 OpenAI stopped reporting a popular coding benchmark after finding signs of contamination, and flaws in at least 59% of the 138 tasks that a strong model often failed ([audit](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)), and later judged about 30% of the replacement it had recommended to be broken too ([audit](https://openai.com/index/separating-signal-from-noise-coding-evaluations)).

## Open-ended answers and LLM-as-judge

Summaries, chat replies and essays have no single right answer. Ratings by people are what we trust most here, but they are slow and expensive, so a strong LLM is often used as the **judge**: given the question and one answer, it assigns a score (pointwise grading), or given two answers it says which is better (pairwise comparison).

Zheng et al. (2023) compared LLM judges with people on two sources: MT-Bench, a set of multi-turn questions they wrote, and Chatbot Arena, a website where users vote for the better of two answers. They found that a strong judge (GPT-4 at the time) agreed with human preferences about as often as humans agree with each other: 85% against 81% on their data when ties are left out, and 66% against 63% with ties. They also documented its biases:

- **Position bias**: preferring whichever answer is shown first (or second), regardless of content.
- **Verbosity bias**: preferring longer, more detailed answers even when they add nothing.
- **Self-enhancement bias**: preferring answers written by itself. They suspected this one, but had too little data to confirm it.

**What helps.** Run every pairwise comparison twice with the order swapped, and count a win only if the same answer wins both times (otherwise a tie). Give the judge a list of criteria (a rubric, explained below) or a correct answer to compare with. Ask for a short justification before the verdict. Above all, **validate the judge against humans** on a sample of your own task: measure its agreement rate (or Cohen's kappa, which corrects for chance agreement), and look at the disagreements. A judge that agrees 85% of the time overall may still be systematically wrong on the cases you care about, for example rewarding confident but incorrect medical advice.

### Grading with a rubric

Two raters rarely mean the same by 7 out of 10. A **rubric** is a list of small criteria, each decided yes or no and weighted by importance; a criterion that describes a mistake gets a negative weight. The score is the points earned over the most that can be earned. Let $$w_i$$ be the weight of criterion $$i$$, and let $$z_i$$ be 1 if the answer meets it and 0 if not. The sum in the denominator runs only over the positive weights:

$$
s = \frac{\sum_i w_i z_i}{\sum_{i:\, w_i > 0} w_i} , \qquad z_i \in \{0, 1\} .
$$

**By hand.** A model is asked whether B really beats A in the 500-question comparison above:

| criterion | weight | met? | points |
|---|---|---|---|
| compares the models question by question | 4 | yes | 4 |
| gives an interval for the gain | 3 | yes | 3 |
| says that only the 65 disagreements matter | 3 | no | 0 |
| claims more than the data show | −4 | yes | −4 |

The points earned are $$4 + 3 + 0 - 4 = 3$$ and the most that can be earned is $$4 + 3 + 3 = 10$$. So the score is $$3/10 = 0.3$$, although two of the three good criteria are met: the one mistake costs 4 points. Write the criteria before reading any answers, and so that two people would decide them the same way ("gives the sample size", not "is rigorous").

### Checking the judge with Cohen's kappa

The plain percentage of agreement makes a judge look better than it is when one verdict is much more common than the other. Suppose a person and the judge decide the same 100 criteria:

| | judge: met | judge: not met | total |
|---|---|---|---|
| person: met | 78 | 4 | 82 |
| person: not met | 11 | 7 | 18 |
| total | 89 | 11 | 100 |

They agree on $$78 + 7 = 85$$ of 100, so the observed agreement is $$p_o = 0.85$$. But the person says "met" 82% of the time and the judge 89%. If they decided without looking at the answers, both would say "met" with probability $$0.82 \cdot 0.89$$ and both "not met" with probability $$0.18 \cdot 0.11$$. So they would agree by chance alone with probability

$$
p_e = 0.82 \cdot 0.89 + 0.18 \cdot 0.11 = 0.75 ,
$$

and **Cohen's kappa** is the agreement above chance, as a share of the most that is possible above chance:

$$
\kappa = \frac{p_o - p_e}{1 - p_e} = \frac{0.85 - 0.75}{1 - 0.75} = 0.40 .
$$

The judge got only 0.10 of the 0.25 that is possible above chance. A judge that always says "met" agrees 82% of the time here, but chance would give it 82% too, so its $$\kappa$$ is 0. Look at the direction of the errors too: the judge in the table passes 95% of the good criteria (78 of 82) but also 61% of the failed ones (11 of 18). Such leniency hides differences. Say model B meets 10 more of 100 criteria than model A. For B, the judge passes $$10 \cdot 0.95 = 9.5$$ of these ten. But for A, which fails them, it passes $$10 \cdot 0.61 = 6.1$$ as well. So the judge reports a gap of only 3.4 points instead of 10.

A $$\kappa$$ of 1 is not a fair goal, because people do not agree perfectly with each other either. Compare it with the $$\kappa$$ between two people. On legal and financial questions, two experts reached 0.59 with each other and the best judges 0.60 with them ([Akyürek et al., 2025](https://arxiv.org/abs/2511.11562)).

### From pairwise votes to a leaderboard

Chatbot Arena (called Arena since 2026) shows users two anonymous models' replies to their own prompt and asks which is better. Turning many such votes into a ranking uses the same **Bradley–Terry** model as the reward model in [[RLHF and DPO#Step 2: a reward model from comparisons|RLHF]]: each model has a number $$r$$, its rating, and the larger the difference of two ratings, the surer the win of the higher one:

$$
P(\text{A beats B}) = \sigma(r_A - r_B) ,
$$

where $$\sigma(x) = 1/(1 + e^{-x})$$ is the sigmoid, which turns any number into a probability: equal ratings give $$\sigma(0) = 0.5$$. The ratings are found by [[Logistic Regression|logistic regression]], so that they make the votes that were cast as probable as possible. They are reported on the Elo scale known from chess. There a rating is called $$R$$, and $$P(\text{A beats B}) = 1 / (1 + 10^{(R_B - R_A)/400})$$. With a gap of 100 points A wins $$1/(1 + 10^{-0.25}) = 64\%$$ of the time, with 200 points 76%. The ratings come with confidence intervals, and if the intervals of two models overlap, the votes do not clearly show which is better.

The ratings also depend on who votes and on which prompts the users type. People like long, well formatted answers, so Arena adds length and formatting as extra terms in the regression, which takes part of that taste out of the ratings ([style control](https://arena.ai/blog/style-control/)). And a provider that tests many private variants but publishes only the best one gets a rating that is partly luck ([Singh et al., 2025](https://arxiv.org/abs/2504.20879)), unless it is measured again on fresh votes.

## Human evaluation as the final check

When a decision matters, such as shipping a model to users or comparing two fine-tuning strategies for a paper, finish with an evaluation by people, on prompts that were not used before:

- **Blind and side-by-side.** Raters see two outputs in random order without knowing which model produced which.
- **Real prompts, held out.** Use prompts from the target use, collected after development stopped and never used for prompt tuning.
- **Clear guidelines and agreement.** Write a rubric, have a subset rated by two or more people, and report inter-rater agreement. If the raters often disagree, the question is probably unclear. It does not show that the models are equally good.
- **Enough items.** The standard error from above applies here too. If 55% of 100 comparisons prefer B, the 95% interval is $$\pm 1.96 \sqrt{0.55 \cdot 0.45 / 100}$$, or about ±10 points. It reaches from 45% to 65% and contains 50%, so the raters may have no preference at all.

Finally, report enough for someone else to reproduce the number: the prompt and number of shots, the scoring rule, the decoding settings and number of samples, for agents also the scaffold, the limits and the cost, the benchmark version, a confidence interval, and what was done about contamination. HELM is an example of this kind of reporting. It evaluates many models with the same program and settings on many tasks. Besides accuracy it measures, among other things, whether a model's probabilities can be trusted (calibration) and whether small changes to the input change the answer (robustness). A single number on a single benchmark shows none of this.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">An agent passes $$c = 3$$ of $$n = 5$$ runs on one task. Compute the unbiased estimates of pass@2 and of pass^2, and compare them with the naive plug-in estimates.</summary>

$$
\widehat{\text{pass@}2} = 1 - \frac{\binom{2}{2}}{\binom{5}{2}} = 1 - \frac{1}{10} = 0.9 ,
$$

$$
\widehat{p^2} = \frac{\binom{3}{2}}{\binom{5}{2}} = \frac{3}{10} = 0.3 .
$$

The naive estimates are $$1 - 0.4^2 = 0.84$$, lower, and $$0.6^2 = 0.36$$, higher, as expected: for $$k \ge 2$$ the naive pass@k is too low on average and the naive pass^k too high. Here $$\binom{2}{2}$$ counts the pairs in which both runs failed, $$\binom{3}{2}$$ the pairs in which both passed, and $$\binom{5}{2} = 10$$ all pairs (see [The unbiased estimator](#the-unbiased-estimator) and [Succeeding every time](#succeeding-every-time-passk)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is comparing two models question by question more precise than comparing their two accuracies with separate confidence intervals?</summary>

Both models answer the same questions, and easy and hard questions make their errors correlated. The variance of the per-question difference subtracts twice that positive covariance, so it is smaller than the sum of the two separate variances. Only the questions where the models disagree carry information about which is better (see [Comparing two models on the same questions](#comparing-two-models-on-the-same-questions)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A team runs its agent 20 times on each of 100 tasks, computes the standard error from 2,000 results, and concludes that its model beats a competitor's. What is wrong?</summary>

Runs of one task are not new tasks. More runs only shrink the decoding-noise term $$\mathbb{E}[p_i(1 - p_i)]/m$$; the term $$\mathrm{Var}(p_i)$$, from which tasks happen to be in the benchmark, is divided only by the number of tasks, here 100 (see [More questions beat more samples](#more-questions-beat-more-samples)). And the score belongs to the scaffold too: to compare models, run both in the same one (see [Evaluating agents](#evaluating-agents)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You plan to use a strong LLM to judge which of two chatbot versions answers your users' prompts better. What should you do before trusting its verdicts?</summary>

Run every comparison twice with the answer order swapped and count only consistent wins, to cancel position bias; give the judge a rubric or reference answer; and watch for verbosity and self-enhancement bias. Above all, have people label a sample of your own prompts and measure the judge's agreement with them, with kappa and not only the raw rate (see [Checking the judge](#checking-the-judge-with-cohens-kappa)). Then read the disagreements.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model scores 90% on an old public coding benchmark but 60% on similar problems published after its training cutoff. What is the likely explanation, and how could you test it?</summary>

Contamination: the old problems, or discussions of them, were probably in the training data, so part of the score is recall. Test it by giving the model the first half of a problem and checking whether it completes the rest verbatim, or by comparing its loss on the original wording with its loss on paraphrases (see [Contamination](#contamination)).

</details>

## Learn more

- [Chen et al., Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374): HumanEval, pass@k and the derivation and numerically stable form of the unbiased estimator.
- [Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685): judge agreement with humans, position, verbosity and self-enhancement biases, and mitigations.
- [Hendrycks et al., Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300): the MMLU benchmark and its few-shot evaluation protocol.
- [Liang et al., Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110): HELM's scenarios, metrics and standardized evaluation of many models.
- [Yao et al., τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045): final-state grading, simulated users and pass^k.
- [Anthropic, Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents): a practical guide to building agent evaluations.
- [Lee et al., How to Correctly Report LLM-as-a-Judge Evaluations](https://arxiv.org/abs/2511.21140): correcting a score for the judge's two error rates.
- [Miller, Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024): standard errors, clustering and paired comparisons for LLM benchmarks, in more depth.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): its lecture material on evaluating language models, alongside training and data.
