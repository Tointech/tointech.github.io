---
title: Evaluating LLMs
status: leaf
updated: 2026-12-06
order: 13
tags: [llms, evaluation]
aliases: [LLM Evaluation, Benchmarks, LLM-as-Judge]
---
> **Why it matters.** "Model A scores 74.1 and model B 72.8" decides which model ships and which paper gets accepted, yet that gap can come from the prompt format, the scoring rule, test questions leaked into training data, or plain sampling noise. Knowing how LLM scores are produced, and how uncertain they are, is what lets you read a leaderboard, and run your own evaluation, without fooling yourself.

**Builds on:** [[Evaluation Metrics]] · [[Language Models]] · [[Decoding and Sampling]] · [[Expectation and Variance]] · [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]]<br>**Leads to:** [[Experiments and Statistics]] · [[Data Quality]] · [[Calibration and Uncertainty]]
{: .nb-path}

## A benchmark score is an estimate
A benchmark is a sample of $$n$$ questions from a much larger space of questions we care about, and a score is the fraction answered correctly. Three choices sit between a model and that number, and each can move it by several points:

1. **The prompt**: instructions, number of [[Few-Shot|few-shot]] examples, chat template, where the answer options go.
2. **How the answer is extracted**: read the probability of option letters, compare the likelihood of each full answer, or generate freely and parse.
3. **How the output is produced**: greedy decoding or sampling at some [[Temperature|temperature]], one sample or many.

A fourth factor is outside the evaluation itself: whether the test questions were in the training data. We look at scoring first, then at uncertainty, then at contamination and at judging open-ended answers.

## Scoring multiple choice
MMLU, a standard knowledge benchmark, has about 14,000 test questions over 57 subjects, each with four options A to D, so random guessing scores 25%. There are three common ways to score the same question.

**Letter probability.** Show the question and the lettered options, end the prompt with "Answer:", and compare the model's next-token probabilities for " A", " B", " C", " D". One forward pass per question; it works well for large instruction-tuned models, but small base models often have not learned the format, put most probability on some other token, and score near chance even when they "know" the answer.

**Cloze likelihood.** Do not show letters. For each option $$a$$ with tokens $$a_1, \dots, a_m$$, compute its log-likelihood as a continuation of the question,

$$
\log P(a \mid x) = \sum_{j=1}^{m} \log p(a_j \mid x, a_{<j}) ,
$$

and pick the highest. This works for weak base models, which is why it is used to track small models during pretraining. Its catch: longer answers have more terms, each negative, so the raw sum favours short options. Common fixes divide by the number of tokens or characters, or subtract the log-likelihood of the answer after a neutral prompt such as "Answer:".

**Generate and parse.** Let the model answer freely (possibly after a [[Chain-of-Thought|chain of thought]]) and extract the final letter with a rule or a regular expression. This is closest to how models are used, and it is what reasoning models need, but parse failures count as wrong, so a format quirk can look like a knowledge gap.

### How length normalization flips an answer
An illustrative example: "The capital of Australia is" with options " Sydney" (one token) and " Canberra" (three tokens, say " Can", "ber", "ra"). Suppose the model's log-probabilities are

| option | token log-probs | sum | mean per token |
|---|---|---|---|
| Sydney | −1.60 | −1.60 | −1.60 |
| Canberra | −2.00, −0.10, −0.05 | −2.15 | −0.72 |

The model finds "Can" fairly unlikely as a first token, but once it has started, "berra" is nearly certain. The raw sum prefers Sydney (wrong); the per-token mean prefers Canberra (right). Neither rule is correct in general, which is the point: two papers that evaluate the same model with different rules can report different numbers, and comparisons are only meaningful under the same harness.

Figure 1 shows how large the effect is on real benchmarks: the same six models scored three ways.

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluating-llms-multiple-choice-scoring.png" alt="Two grouped bar charts of exact-match accuracy for six base models (Anthropic-LM v4-s3 52B, BLOOM 176B, GPT-J 6B, GPT-NeoX 20B, OPT 175B, OPT 66B), three bars each. HellaSwag, left: orange bars are highest, 0.66 to 0.80; green 0.49 to 0.59; blue lowest, about 0.26 to 0.30 except 0.54 for Anthropic-LM. OpenbookQA, right: green bars highest for five models, 0.51 to 0.58; orange about 0.41 to 0.45; blue 0.26 to 0.33, except Anthropic-LM, whose blue bar is the highest of all at 0.69." width="640" loading="lazy">
<figcaption>Figure 1. Accuracy of six base models on two multiple-choice benchmarks under three scoring rules: lettered options in one prompt, scored by the letter's probability (blue); each option scored separately by its likelihood, the cloze method (orange); and the same likelihood divided by the option's probability after a neutral prompt (green). On HellaSwag the cloze score is best by up to 50 points; on OpenbookQA the calibrated one is, except for the one model that handles the lettered format, for which letters win. The best rule depends on both the benchmark and the model.
<span class="nb-credit">Source: adapted from Liang et al. (2022), <a href="https://arxiv.org/abs/2211.09110">Holistic Evaluation of Language Models</a>, Fig. 33 (two of eight panels, cropped; colour key in the caption). CC BY 4.0.</span></figcaption>
</figure>

## Code and pass@k
For code, the answer is checked by running unit tests, and a model may get a problem right on one sample and wrong on the next. **pass@k** is the probability that at least one of $$k$$ samples passes. If a single sample passes with probability $$p$$ and samples are independent,

$$
\text{pass@}k = 1 - (1 - p)^k .
$$

We do not know $$p$$; we estimate it from samples. HumanEval (Chen et al., 2021), 164 Python problems with tests, introduced the standard estimator.

### The unbiased estimator
For each problem, draw $$n \ge k$$ samples and count the $$c$$ that pass. The obvious plug-in estimate replaces $$p$$ by $$\hat p = c/n$$:

$$
\widehat{\text{pass@}k}_{\text{naive}} = 1 - \left(1 - \frac{c}{n}\right)^k .
$$

It is biased. The function $$f(p) = (1 - p)^k$$ is convex for $$k \ge 2$$, so by Jensen's inequality $$\mathbb{E}[f(\hat p)] \ge f(\mathbb{E}[\hat p]) = f(p)$$: the naive estimate of the failure probability is too high on average, and its pass@k too low.

The fix is to ask a question about the $$n$$ samples we actually have. Choose $$k$$ of them uniformly at random without replacement. The probability that all $$k$$ chosen ones fail is the number of $$k$$-subsets drawn from the $$n - c$$ failures over the number of all $$k$$-subsets. So define

$$
\widehat{\text{pass@}k} = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} .
$$

**Why it is unbiased.** Let $$F$$ be the event that $$k$$ samples, chosen at random from the $$n$$, all fail. Conditional on the $$n$$ outcomes, the chance of $$F$$ is exactly $$\binom{n-c}{k} / \binom{n}{k}$$. Average over the randomness of the $$n$$ samples (the tower rule of [[Expectation and Variance|expectation]]):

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

and the expectation of the estimator is $$1 - (1-p)^k$$, the true pass@k. Average it over the problems of the benchmark.

**By hand.** With $$n = 10$$ samples of which $$c = 2$$ pass, and $$k = 5$$:

$$
\widehat{\text{pass@}5} = 1 - \frac{\binom{8}{5}}{\binom{10}{5}} = 1 - \frac{56}{252} = 0.778 ,
$$

while the naive estimate is $$1 - 0.8^5 = 0.672$$. Note also that if $$n - c < k$$, every $$k$$-subset contains a pass and the estimate is 1. The binomial coefficients get huge for $$n$$ in the hundreds, so implementations use the equivalent product $$1 - \prod_{i = n - c + 1}^{n} \left(1 - k/i\right)$$, which gives the same 0.778 here.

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

pass@1 with greedy decoding measures what a user gets from one try; pass@k for larger $$k$$ measures what a perfect verifier could pick out from $$k$$ tries, which is why it matters for [[Reasoning and Chain-of-Thought|reasoning]] and agents that can run tests. The two can rank models differently: sampling at a higher temperature usually lowers pass@1 and raises pass@100 (Figure 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluating-llms-pass-at-k-temperature.png" alt="Two stacked plots against the number of samples k on a log axis from 1 to 100. Top: pass@k curves for temperatures 0.0 to 1.2. T = 0 is flat at about 0.16; at k = 1 low temperatures score highest, while at k = 100 temperatures 0.6 and 0.8 reach about 0.40 and T = 0.2 only about 0.27. Bottom: the best temperature as a step function of k, rising from 0.2 at k = 1 to 0.4, 0.6 and 0.8 by k = 100." width="400" loading="lazy">
<figcaption>Figure 3. pass@k of a 679M-parameter code model on HumanEval for several sampling temperatures (top) and the temperature that maximizes pass@k for each k (bottom). Greedy decoding (T = 0) cannot gain from more samples, because every sample is the same. The more samples a verifier can choose from, the more it pays to sample diversely: the best temperature rises from 0.2 for pass@1 to 0.8 for pass@100.
<span class="nb-credit">Source: Chen et al. (2021), <a href="https://arxiv.org/abs/2107.03374">Evaluating Large Language Models Trained on Code</a>, Fig. 5.</span></figcaption>
</figure>

## How uncertain is a score?
### The standard error of an accuracy
If the $$n$$ questions are a random sample and question $$i$$ is answered correctly with outcome $$X_i \in \{0, 1\}$$, the score $$\hat a = \frac{1}{n} \sum_i X_i$$ is a mean of $$n$$ independent Bernoulli variables, so by [[Expectation and Variance#Averaging shrinks noise|the variance of a mean]]

$$
\mathrm{SE}(\hat a) = \sqrt{\frac{a (1 - a)}{n}} ,
$$

and by the [[Gaussian Distribution#The central limit theorem|central limit theorem]] an approximate 95% confidence interval is $$\hat a \pm 1.96\, \mathrm{SE}$$. The worst case is $$a = 0.5$$. The following table gives the half-width of the interval there for some well-known test sets.

| benchmark | test questions $$n$$ | SE at 50% | 95% CI half-width |
|---|---|---|---|
| HumanEval | 164 | 3.9 points | ±7.7 points |
| GSM8K | 1,319 | 1.4 points | ±2.7 points |
| MMLU | about 14,000 | 0.4 points | ±0.8 points |

A one-point difference on HumanEval is pure noise; on MMLU it may be real. Questions often come in groups (several questions about one passage, many items generated from one template), and grouped questions are correlated: the effective sample size is smaller and the true standard error larger. Clustered standard errors, computed over groups instead of questions, fix this.

### More questions beat more samples
With sampling at $$T > 0$$, a score is noisy for a second reason: the same model answers the same question differently. Let question $$i$$ have success probability $$p_i$$ (it varies across questions), and score it by the mean $$s_i$$ of $$m$$ samples. The law of total variance splits the variance of one question's score into the part from which question was drawn and the part from sampling:

$$
\mathrm{Var}(s_i) = \mathrm{Var}\big(\mathbb{E}[s_i \mid p_i]\big) + \mathbb{E}\big[\mathrm{Var}(s_i \mid p_i)\big]
$$

$$
= \mathrm{Var}(p_i) + \frac{\mathbb{E}[p_i (1 - p_i)]}{m} .
$$

Averaging over $$n$$ independent questions divides both terms by $$n$$. More samples per question shrink only the second term; the first, from which questions happen to be in the benchmark, stays. Drawing several samples per question is cheap insurance against decoding noise, but it cannot make a 164-question benchmark as precise as a 14,000-question one.

### Comparing two models: pair the questions
Both models answer the same questions, and questions vary a lot in difficulty, so their errors are correlated. A comparison should use the per-question differences $$D_i = X_i^{B} - X_i^{A} \in \{-1, 0, 1\}$$ rather than two separate intervals. The variance of a difference is $$\mathrm{Var}(X^B) + \mathrm{Var}(X^A) - 2\,\mathrm{Cov}(X^A, X^B)$$, and the positive covariance between the models makes it smaller than the unpaired sum.

**By hand.** On 500 questions, model A scores 70% and model B 75%. B is right where A is wrong on 45 questions, A right where B is wrong on 20, and they agree on the other 435. The mean difference is $$\bar D = (45 - 20)/500 = 0.05$$. Since $$D_i^2 = 1$$ exactly on the 65 disagreements,

$$
\mathrm{Var}(D) = \overline{D^2} - \bar D^2 = \frac{65}{500} - 0.05^2 = 0.1275 ,
$$

$$
\mathrm{SE}(\bar D) = \sqrt{0.1275 / 500} = 0.016 ,
$$

so $$z = 0.05 / 0.016 = 3.1$$ and the 95% interval for the gain is 1.9 to 8.1 points: a real improvement. Treated as two independent samples, the standard error would be $$\sqrt{0.7 \cdot 0.3/500 + 0.75 \cdot 0.25/500} = 0.028$$, giving $$z = 1.8$$ and an interval that includes zero. Only the 65 questions where the models disagree carry information about which is better; this is McNemar's test, and [[Experiments and Statistics]] covers paired tests, seeds and multiple comparisons in general.

## Contamination
Pretraining corpora are scraped from the web, and benchmark questions are on the web: in the original repositories, in papers, in blog posts that discuss them. A model that has seen a test item can answer it from memory, and its score then measures recall instead of ability.

**Detecting it.** The GPT-3 paper checked for 13-gram overlaps between each benchmark item and the training data and reported scores on the "clean" subset separately. Without access to the training data, one can test memorization directly: give the model the first half of a test question and see whether it completes the rest verbatim, or compare its loss on the original items with its loss on paraphrases (much lower loss on the exact wording suggests it was seen). Some benchmarks embed a unique **canary string** so that responsible data pipelines can filter them out, and a model that can reproduce the canary has seen the files.

**Avoiding it.** Keep a private test set that never appears online. Use benchmarks that are refreshed over time and evaluate only on items published after the model's training cutoff, as LiveCodeBench does with programming-contest problems. Rewrite items so their surface form is new. On the training side, decontaminate: remove documents that overlap with known test sets, the same near-duplicate detection used for [[Data Quality|deduplication]].

The broader problem is **benchmark overfitting** without any leak: when a community tunes architectures, data mixtures and prompts against the same public test set for years, the test set slowly turns into a validation set ([[Train, Validation and Test Sets]]). Gains on a saturated benchmark often fail to transfer to a new one built to measure the same skill.

## Open-ended answers and LLM-as-judge
Summaries, chat replies and essays have no single right answer. Human ratings are the gold standard but slow and expensive, so a strong LLM is often used as the **judge**: given the question and one answer, it assigns a score (pointwise grading), or given two answers it says which is better (pairwise comparison).

Zheng et al. (2023), who introduced MT-Bench and analyzed Chatbot Arena data, found that a strong judge (GPT-4 at the time) agreed with human preferences about as often as humans agree with each other, over 80% on their data. They also documented its biases:

- **Position bias**: preferring whichever answer is shown first (or second), regardless of content.
- **Verbosity bias**: preferring longer, more detailed answers even when they add nothing.
- **Self-enhancement bias**: preferring answers written by itself or by similar models.

**Mitigations.** Run every pairwise comparison twice with the order swapped and count a win only if it is consistent (otherwise a tie). Give the judge a rubric or a reference answer. Ask for a short justification before the verdict. Above all, **validate the judge against humans** on a sample of your own task: measure its agreement rate (or Cohen's kappa, which corrects for chance agreement), and look at the disagreements. A judge that agrees 85% of the time overall may still be systematically wrong on the cases you care about, for example rewarding confident but incorrect medical advice.

### From pairwise votes to a leaderboard
Chatbot Arena shows users two anonymous models' replies to their own prompt and asks which is better. Turning many such votes into a ranking uses the same **Bradley–Terry** model as the reward model in [[RLHF and DPO#Step 2: a reward model from comparisons|RLHF]]: each model has a rating $$r$$, and

$$
P(\text{A beats B}) = \sigma(r_A - r_B) ,
$$

fitted by [[Logistic Regression|logistic regression]] on the vote outcomes. Ratings are reported on the chess Elo scale, where $$P(\text{A beats B}) = 1 / (1 + 10^{(R_B - R_A)/400})$$: a 100-point gap means A wins 64% of the time, a 200-point gap 76%. The ratings come with bootstrap confidence intervals, and models whose intervals overlap should be read as tied. Arena ratings also inherit the biases of their voters (style and length matter to people too) and of the prompt mix.

## Human evaluation as the final check
When a decision matters, such as shipping a model to users or comparing two fine-tuning strategies for a paper, finish with a held-out human evaluation:

- **Blind and side-by-side.** Raters see two outputs in random order without knowing which model produced which.
- **Real prompts, held out.** Use prompts from the target use, collected after development stopped and never used for prompt tuning.
- **Clear guidelines and agreement.** Write a rubric, have a subset rated by two or more people, and report inter-rater agreement. Low agreement means the question is ill-posed, not that the models are equal.
- **Enough items.** The standard-error arithmetic above applies: a preference rate of 55% from 100 comparisons has a 95% interval of about ±10 points, which cannot distinguish 55% from a coin flip.

Finally, report enough for someone else to reproduce the number: the prompt and number of shots, the scoring rule, the decoding settings and number of samples, the benchmark version, a confidence interval, and what was done about contamination. Holistic suites such as HELM make this explicit by evaluating many models under one fixed harness across many scenarios and metrics (accuracy, calibration, robustness, and more), because a single number on a single benchmark hides most of what matters.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">On one problem you draw $$n = 5$$ samples and $$c = 1$$ passes. Compute the unbiased estimate of pass@2 and compare it with the naive plug-in estimate.</summary>

$$
\widehat{\text{pass@}2} = 1 - \frac{\binom{4}{2}}{\binom{5}{2}} = 1 - \frac{6}{10} = 0.4 .
$$

The naive estimate is $$1 - (1 - 0.2)^2 = 0.36$$, lower, as Jensen's inequality predicts for $$k \ge 2$$ (see [The unbiased estimator](#the-unbiased-estimator)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is comparing two models question by question more precise than comparing their two accuracies with separate confidence intervals?</summary>

Both models answer the same questions, and easy and hard questions make their errors correlated. The variance of the per-question difference subtracts twice that positive covariance, so it is smaller than the sum of the two separate variances. Only the questions where the models disagree carry information about which is better (see [Comparing two models: pair the questions](#comparing-two-models-pair-the-questions)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A team samples 20 answers per question on a 164-question benchmark and concludes the score is now as precise as on a 14,000-question one. What is wrong?</summary>

More samples per question only shrink the decoding-noise term $$\mathbb{E}[p_i(1 - p_i)]/m$$. The term $$\mathrm{Var}(p_i)$$, from which questions happen to be in the benchmark, is divided only by the number of questions $$n$$, so with 164 questions it stays large (see [More questions beat more samples](#more-questions-beat-more-samples)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You plan to use a strong LLM to judge which of two chatbot versions answers your users' prompts better. What should you do before trusting its verdicts?</summary>

Run every comparison twice with the answer order swapped and count only consistent wins, to cancel position bias; give the judge a rubric or reference answer; and watch for verbosity and self-enhancement bias. Above all, have people label a sample of your own prompts and measure the judge's agreement with them, then read the disagreements.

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
- Miller, Adding Error Bars to Evals (2024): standard errors, clustering and paired comparisons for LLM benchmarks, in more depth.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): its lecture material on evaluating language models, alongside training and data.
