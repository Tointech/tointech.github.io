---
title: Benchmarks
updated: 2027-01-02
order: 4
tags: [evaluation, data-reliability]
aliases: [Benchmark, Benchmarking, Leaderboards, Construct Validity]
---

> **Why it matters.** A benchmark is a fixed set of tasks with a fixed way of scoring, so that people who have never met can compare their models. A few of them, such as ImageNet for images, decided for years which ideas in machine learning were taken up. But a score answers a narrow question, "how many of *these* tasks were solved?", and it is read as an answer to a wide one, "how good is this model at maths?" This note explains why the two answers can differ: what a benchmark really measures, how to build a decent one, why the best score is partly luck, and when a benchmark is used up.

**Builds on:** [[Evaluation Metrics]] · [[Train, Validation and Test Sets]] · [[Data Quality]] · [[Annotation and Human Evaluation]]<br>**Leads to:** [[Evaluating LLMs]] · [[Evaluating Prediction Models in Practice]] · [[Choosing an Open Model]] · [[Experiments and Statistics]]
{: .nb-path}

## Does it measure what it says?

Take GSM8K, a well-known set of school maths problems written in words. The score is the share of problems with the right final number. A model gets a high score. Can it reason about numbers? Mirzadeh et al. (2024) made a small change: they added one sentence that sounds relevant and is not. Here is a problem of the same kind, written for this note:

> Mai picks 12 pears on Monday and 7 on Tuesday. *Five of them are a bit smaller than the others.* How many pears does Mai have?

The answer is still $$12 + 7 = 19$$, because small pears are pears too. But even strong models of 2024 subtracted the five in such cases, which here gives 14. Accuracy fell for every model tested. The largest fall, about 65 percentage points, was for a small model: it solved 84% of the original problems and 18% of the changed ones. Their high score had measured something real, solving problems *written the usual way*. It had not measured what its readers thought, the ability to reason about any problem of this difficulty.

This is the question of **construct validity**. The *construct* is the thing we care about and cannot see directly, such as "reasoning" or "safety". The test is a stand-in. A validity argument gives the reasons why a high score on the test means a lot of the construct. For GSM8K it would have to say why solving these problems shows reasoning and not familiarity with the usual wording. How often is such an argument written down?

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-validity-review.png" alt="A flow diagram of 445 benchmarks in five steps. Definition of the phenomenon: widely agreed 40.9 percent, contested 37.4, undefined 21.7. Convenience sampling: none 60.7, partial 27.0, only 12.3. Task source: not reused 51.9, partially 38.2, only reused 9.9. Statistical tests: used 16.0, not used 84.0. Construct validity: discussed 53.4, not discussed 46.6." width="640" loading="lazy">
<figcaption>Figure 1. 445 LLM benchmarks, read by 29 reviewers. Each column is one question about how the benchmark was made. More than one in five (21.7%) never defines what it is measuring, and only 16% use a statistical test to compare models. Column 2 asks whether the questions were taken from whatever was easy to get (explained below).
<span class="nb-credit">Source: Bean et al. (2025), <a href="https://arxiv.org/abs/2511.04703">Measuring what Matters: Construct Validity in Large Language Model Benchmarks</a>. CC BY 4.0.</span></figcaption>
</figure>

Three quick tests for a benchmark you meet:

- **Can it be passed the wrong way?** If the questions are about pictures, hide the picture. If they are multiple choice, show only the answer options. If a model still scores well above guessing, the answers can be worked out without doing the task.
- **Does the score survive a harmless change?** Change the names, the numbers or the order of the options. If the score drops, it partly measured how familiar the model was with the original wording.
- **Does it agree with something outside?** A test of "coding ability" should rank models roughly as programmers do after a month with them.

## How a benchmark is made

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-lifecycle.png" alt="Five coloured arrows in a row. Design: define purpose, scope and structure. Implementation: collect, process and annotate data, protect against contamination. Documentation: describe tasks and metrics, explain decisions and limitations. Maintenance: address issues, assess relevance. Retirement: tell stakeholders, archive the data and mark the benchmark as retired." width="640" loading="lazy">
<figcaption>Figure 2. The life of a benchmark. The authors rated 24 benchmarks on how well they followed good practice in each step, and step 2 got the lowest ratings. For example, 17 of the 24 had no script that makes it easy to reproduce their results. Step 5 was not scored.
<span class="nb-credit">Source: Reuel et al. (2024), <a href="https://arxiv.org/abs/2411.12990">BetterBench: Assessing AI Benchmarks, Uncovering Issues, and Establishing Best Practices</a>. CC BY 4.0.</span></figcaption>
</figure>

**Design** begins with one sentence: *a high score means that the model can ...* One way to finish it is "answer customers' questions about their bills". If you cannot finish it, stop here. Then ask where such tasks occur in real life, here in the messages that customers really send, and draw a random sample from there. The easy way is to take what already lies around, exam questions for instance. That is called *convenience sampling*. The risk is that exams contain only what can be asked and graded on paper, which may have little to do with the real task.

**Implementation** needs answers that can be trusted. Let two people answer every question independently, and look at each disagreement: often the question is unclear, not the person ([[Annotation and Human Evaluation]]). Then measure three other scores on the same questions: that of random guessing, that of a trivial rule such as "always pick the longest answer", and that of people. Without them, nobody can say whether 70% is good or bad.

**Which questions are worth keeping?** Only those that separate models.

<figure class="nb-fig">
<svg viewBox="0 0 640 188" width="640" role="img" aria-label="A grid of four models and ten questions. Filled squares are solved. Questions 1 to 4 are solved by all, 9 and 10 by none. Only questions 5 to 8 differ between models. Scores: 8, 7, 6 and 5 of 10.">
<text class="ts tc" x="147" y="20">1</text>
<text class="ts tc" x="191" y="20">2</text>
<text class="ts tc" x="235" y="20">3</text>
<text class="ts tc" x="279" y="20">4</text>
<text class="ts tc" x="323" y="20">5</text>
<text class="ts tc" x="367" y="20">6</text>
<text class="ts tc" x="411" y="20">7</text>
<text class="ts tc" x="455" y="20">8</text>
<text class="ts tc" x="499" y="20">9</text>
<text class="ts tc" x="543" y="20">10</text>
<text class="ts" x="116" y="20" text-anchor="end">question</text>
<text class="t" x="116" y="48" text-anchor="end">model A</text>
<text class="tb" x="582" y="48">8/10</text>
<rect x="130" y="30" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="174" y="30" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="218" y="30" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="262" y="30" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="306" y="30" width="34" height="24" class="f1"/>
<rect x="350" y="30" width="34" height="24" class="f1"/>
<rect x="394" y="30" width="34" height="24" class="f1"/>
<rect x="438" y="30" width="34" height="24" class="f1"/>
<rect x="482" y="30" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="526" y="30" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<text class="t" x="116" y="78" text-anchor="end">model B</text>
<text class="tb" x="582" y="78">7/10</text>
<rect x="130" y="60" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="174" y="60" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="218" y="60" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="262" y="60" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="306" y="60" width="34" height="24" class="f1"/>
<rect x="350" y="60" width="34" height="24" class="f1"/>
<rect x="394" y="60" width="34" height="24" class="f1"/>
<rect x="438" y="60" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="482" y="60" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="526" y="60" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<text class="t" x="116" y="108" text-anchor="end">model C</text>
<text class="tb" x="582" y="108">6/10</text>
<rect x="130" y="90" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="174" y="90" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="218" y="90" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="262" y="90" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="306" y="90" width="34" height="24" class="f1"/>
<rect x="350" y="90" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="394" y="90" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="438" y="90" width="34" height="24" class="f1"/>
<rect x="482" y="90" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="526" y="90" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<text class="t" x="116" y="138" text-anchor="end">model D</text>
<text class="tb" x="582" y="138">5/10</text>
<rect x="130" y="120" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="174" y="120" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="218" y="120" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="262" y="120" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="306" y="120" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="350" y="120" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="394" y="120" width="34" height="24" class="f1"/>
<rect x="438" y="120" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="482" y="120" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="526" y="120" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<line class="cm" x1="130" y1="160" x2="296" y2="160"/>
<text class="ts tc" x="213" y="178">everyone solves</text>
<line class="c1 thick" x1="306" y1="160" x2="472" y2="160"/>
<text class="tb tc" x="389" y="178">these separate the models</text>
<line class="cm" x1="482" y1="160" x2="560" y2="160"/>
<text class="ts tc" x="521" y="178">nobody solves</text>
</svg>
<figcaption>Figure 3. Ten questions, four models (invented results). Filled: solved. Questions 1 to 4 are solved by all models and 9 and 10 by none, so the whole ranking comes from questions 5 to 8.</figcaption>
</figure>

The benchmark has ten questions, but only four of them help to compare these models. In the same way, if 900 of 1,000 questions are solved by everybody, the comparison rests on the other 100, and luck plays as big a role in it as in a test of only 100 questions. This is why the useful life of a benchmark is limited: as models improve, question after question is solved by all of them, like questions 1 to 4 in the figure.

**Maintenance and retirement** are part of the design. Give the benchmark a version number, publish corrections, keep some questions secret, and say in advance when it should no longer be used.

## The best score is partly luck

Imagine twenty versions of a model that are all *equally* good: each solves 80% of all possible questions. You test them on the same benchmark and publish the winner. What score do you publish?

<figure class="nb-fig">
<div class="nb-widget" data-widget="lucky" data-config='{"q": 3, "m": 20}'></div>
<figcaption>Try it: every dot is one version, and all have the same true ability. The orange dot would be on the leaderboard. Press "test again": the winner changes, and it is almost always above the truth. Then use more questions, or fewer versions.</figcaption>
</figure>

**By hand.** Say the benchmark has $$n = 400$$ questions. These 400 are only a sample of all possible questions, so a version may be lucky with them and score 82%, or unlucky and score 77%. The typical distance from 80% is the standard error:

$$
\sqrt{\frac{0.8 \times 0.2}{400}} = 0.02 ,
$$

that is, 2 percentage points. How far above 80% is the best of 20 such scores? If the scores follow a normal distribution and are independent, the highest of 20 lies on average 1.87 standard errors above the mean (a known value, which can be checked by simulation). So you publish about $$80 + 1.87 \times 2 \approx 83.7$$, and 3.7 points of it are only luck. This is the **winner's curse**. It hits everyone who tries many things and reports the best one, also with prompts and [[Hyperparameter Tuning|hyperparameters]].

It is not only a thought experiment. On a public leaderboard, users see two answers and vote for the better one, and the votes are turned into a rating. One company tested 27 versions there in private before a release (Singh et al., 2025). Only the version it chose became public, so readers could not see how many had been tried.

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-best-of-n.png" alt="Line chart of the arena score of the best of N private variants. The versions differ in quality; their average true score is 1200, drawn as a dashed line. The published score rises to about 1230 at 10 variants, 1250 at 20 and 1260 at 50, with a shaded band around it." width="560" loading="lazy">
<figcaption>Figure 4. A simulation of that practice. The dashed line is the true average rating of the versions, the blue line the rating of the one that gets published. Here the versions also differ in real quality, so only part of the rise is luck. For 50 versions of different quality the published rating is about 60 points above the average. For 50 identical versions the paper estimates only about 18 points, and that part is pure luck.
<span class="nb-credit">Source: Singh et al. (2025), <a href="https://arxiv.org/abs/2504.20879">The Leaderboard Illusion</a>. CC BY-SA 4.0.</span></figcaption>
</figure>

The cure is cheap. Say how many versions you tried, and measure the winner **once more on questions that played no part in choosing it**. How to put an error bar on a score, and how to compare two models properly, is in [[Evaluating LLMs#How uncertain is a score?|Evaluating LLMs]].

## Do test sets wear out?

ImageNet is a large collection of photos that models have to sort into 1,000 classes. For ten years, thousands of papers kept what gave a better score on the same test images. By the argument of the last section, part of that progress could be luck with exactly these images, and many people expected that. Recht et al. (2019) checked: they collected new images, following the original recipe as closely as they could, and tested old models again.

<figure class="nb-fig">
<svg viewBox="0 0 560 304" width="560" role="img" aria-label="Line plot. Horizontal: accuracy on the original test images. Vertical: accuracy on new images. The fitted line lies below the diagonal by 13.6 points at 60 percent and by 11.4 points at 80 percent, and rises steadily.">
<line class="ax" x1="90" y1="262" x2="440" y2="262"/><line class="ax" x1="90" y1="262" x2="90" y2="28"/>
<line class="grid" x1="90" y1="262" x2="431" y2="262"/><text class="ts" x="82" y="266" text-anchor="end">40%</text>
<line class="grid" x1="90" y1="213" x2="431" y2="213"/><text class="ts" x="82" y="217" text-anchor="end">50%</text>
<line class="grid" x1="90" y1="164" x2="431" y2="164"/><text class="ts" x="82" y="168" text-anchor="end">60%</text>
<line class="grid" x1="90" y1="115" x2="431" y2="115"/><text class="ts" x="82" y="119" text-anchor="end">70%</text>
<line class="grid" x1="90" y1="66" x2="431" y2="66"/><text class="ts" x="82" y="70" text-anchor="end">80%</text>
<text class="ts tc" x="90" y="279">55%</text>
<text class="ts tc" x="200" y="279">65%</text>
<text class="ts tc" x="310" y="279">75%</text>
<text class="ts tc" x="420" y="279">85%</text>
<line class="cm dash" x1="90" y1="188.5" x2="420" y2="41.5"/>
<line class="c1 thick" x1="112" y1="246.957" x2="398" y2="105.543"/>
<line class="c2 thick" x1="145" y1="164" x2="145" y2="230.64"/><text class="tb" x="152" y="201.32" style="fill:var(--f2)">−13.6</text>
<line class="c2 thick" x1="365" y1="66" x2="365" y2="121.86"/><text class="tb" x="372" y="97.93" style="fill:var(--f2)">−11.4</text>
<text class="ts" x="428" y="45.5">no change</text>
<text class="tb" x="408" y="109.543" style="fill:var(--f1)">new images</text>
<text class="ts tc" x="265" y="297">accuracy on the original test images</text>
<text class="ts" x="90" y="18">accuracy on the new images</text>
</svg>
<figcaption>Figure 5. ImageNet, ten years later. On the fitted line, a model with 80% on the original images gets 68.6% on the new ones, and a model with 60% gets 46.4%. So every model lost more than ten points, but a model that was better before was still better. Drawn from the fit reported by Recht et al. (2019).</figcaption>
</figure>

There are two lessons. The *scores* did not hold on the new images. Since all models lost about the same, the likely reason is that the new images were a little harder, not that the models had been fitted to the old ones. The *order* of the models did hold, almost exactly. Hardt's book on benchmarks makes this its main point: trust rankings more than scores.

With language models there is a second problem. An image classifier is not trained on the test images; only its score on them influences the researchers. A language model is trained on text from the web. If the test questions are on the web, the model may have *read* them, with the answers. Zhang et al. (2024) wrote about 1,200 new problems in the style of GSM8K and compared.

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-gsm1k-gap.png" alt="Bar chart of the change in accuracy from GSM8K to the new problems for about 35 models. The worst loses 8 points, several lose 4 to 6, many are near zero, and a few on the right gain up to 4 points." width="600" loading="lazy">
<figcaption>Figure 6. Accuracy on new problems minus accuracy on GSM8K. Bars pointing down: the model did better on the problems it could have seen. Now the losses differ from model to model, so the order changes too.
<span class="nb-credit">Source: Zhang et al. (2024), <a href="https://arxiv.org/abs/2405.00332">A Careful Examination of Large Language Model Performance on Grade School Arithmetic</a>. CC BY 4.0.</span></figcaption>
</figure>

So a test set can wear out in two ways. Researchers can *adapt* to it by keeping what scores well. On ImageNet, ten years of this left the order of the models almost unchanged. Or a model can *memorize* it during training. That can happen in a single training run, and it gives an advantage to those who did not remove the test questions from their training data. How to detect the second kind is covered under [[Evaluating LLMs#Contamination|contamination]].

## When a benchmark is used up

When the best models all score near 100%, almost every question is solved by all of them, so the score no longer tells them apart. A harder test is needed. In 2025 a group of nearly a thousand experts built one and called it Humanity's Last Exam.

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-saturation.png" alt="Grouped bars for GPT-4o, o1, Sonnet 3.5 and Gemini 1.5. On MMLU, MATH and GPQA they score between 50 and 97 percent. On HLE they score below 10 percent." width="600" loading="lazy">
<figcaption>Figure 7. Scores of four models when the new test, Humanity's Last Exam (HLE, hatched), was published in early 2025. The old tests (pink) are MMLU (multiple-choice questions from many school and university subjects), MATH (competition problems) and GPQA (hard science questions written by experts).
<span class="nb-credit">Source: Phan et al. (2025), <a href="https://arxiv.org/abs/2501.14249">Humanity's Last Exam</a>. CC BY 4.0.</span></figcaption>
</figure>

Look twice at the short bars. Questions were *accepted only if the strongest models of the day failed them*. So the low scores are partly built in, and they do not show how far those models were from an expert. And when all scores are near zero, almost no question separates the models, just as when all are near 100%. Hard questions are also hard to check: in the authors' own audit, experts disagreed with about 15% of the answers.

A different idea is a scale without a fixed top. METR, a non-profit organization that tests AI models, uses tasks from software work and measures how long each one takes a skilled *person*. Then it looks for the task length at which a model succeeds half of the time. This length is the model's **time horizon**. A horizon of one hour means that the model solves about half of the tasks that take a person one hour.

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-time-horizon.png" alt="Scatter plot with a logarithmic vertical axis. Length of tasks solved half of the time against release date: GPT-2 in 2019 about 2 seconds, GPT-3 about 9 seconds, GPT-3.5 about 36 seconds, GPT-4 about 5 minutes, and models of early 2025 between one and two hours. The points follow a straight line, doubling every 207 days." width="600" loading="lazy">
<figcaption>Figure 8. The time horizon. The vertical axis is logarithmic: each step up roughly doubles the length of the task. So the straight line means that the horizon keeps doubling, here about every 207 days. "One hour of work" means something outside the test, which "70% of the questions" does not. (Data up to spring 2025.)
<span class="nb-credit">Source: Kwa et al. (2025), <a href="https://arxiv.org/abs/2503.14499">Measuring AI Ability to Complete Long Software Tasks</a>. CC BY 4.0.</span></figcaption>
</figure>

The scale has no top, but the set of tasks does. By 2026 the best models solved most of METR's tasks too, so there were too few long tasks left to measure them, and METR marked estimates above 16 hours as unreliable. A harder set followed; on both together, the length doubled about every 3.6 months.

This way of measuring has its own validity question: the tasks have clear instructions and can be checked automatically. Much of real work has neither.

## Reading a result, and making your own

| Ask | Because |
|---|---|
| What does a high score claim, and is there a reason to believe it? | the name of a benchmark is not evidence |
| What do guessing and people score? | 70% is poor if people get 95%, and very good if they get 40% |
| How many questions really separate the models? | the others do not affect the ranking |
| How many versions were tried? | the best of many is lucky |
| Could the model have seen the questions? | then the score is partly memory |
| Who made the test, and who reports the score? | both like good news |

For your own decision, the most useful benchmark is usually one that nobody else has. Collect 50 to 200 real cases from your task, with answers you have checked. Keep them private, run every candidate in the same way, and read the failures one by one. A public benchmark tells you which three models to try. Your own tells you which one to use.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A benchmark has 2,000 questions. All the models you compare solve the same 1,700, and none solves another 200. How large is the benchmark for your purpose?</summary>

$$2{,}000 - 1{,}700 - 200 = 100$$ questions. Only those on which the models differ carry information about which is better (see [How a benchmark is made](#how-a-benchmark-is-made)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your team tries 20 prompts on 100 questions and reports the best one, 86%. All prompts are in truth equally good. Roughly what is the true accuracy?</summary>

About 78%. Try a value and check it. If the truth is 78%, the standard error is $$\sqrt{0.78 \times 0.22 / 100} \approx 0.041$$, or 4.1 points. The best of 20 lies about 1.87 standard errors above the truth, so $$1.87 \times 4.1 \approx 7.7$$ points, and $$78 + 7.7 \approx 86$$ as reported. Measure the chosen prompt again on fresh questions (see [The best score is partly luck](#the-best-score-is-partly-luck)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On fresh test images all classifiers lose 12 points, but their order stays the same. On fresh maths problems some language models lose 8 points and others none. What is the difference?</summary>

A loss shared by all suggests that the new test is a little harder. A loss that differs from model to model suggests that some of them had seen the old questions (see [Do test sets wear out?](#do-test-sets-wear-out)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A new exam is built from questions that today's best models all get wrong. They score 5% on it. Why does this not show that they are far below human level?</summary>

The questions were chosen *because* the models fail on them, so a low score is guaranteed. One would need the score of people on the same questions, and questions chosen without looking at the models (see [When a benchmark is used up](#when-a-benchmark-is-used-up)).

</details>

## Learn more

- Moritz Hardt, [The Emerging Science of Machine Learning Benchmarks](https://mlbenchmarks.org/): a free book on why benchmarks work at all, and when they stop.
- Bean et al. (2025), [Measuring what Matters](https://arxiv.org/abs/2511.04703): the review of 445 benchmarks, with a checklist for new ones.
- Reuel et al. (2024), [BetterBench](https://arxiv.org/abs/2411.12990): 46 good practices along the life of a benchmark.
- Recht et al. (2019), [Do ImageNet Classifiers Generalize to ImageNet?](https://arxiv.org/abs/1902.10811), and Zhang et al. (2024), [GSM1k](https://arxiv.org/abs/2405.00332): two test sets, made a second time.
- Mirzadeh et al. (2024), [GSM-Symbolic](https://arxiv.org/abs/2410.05229): what small changes do to a maths score.
- Singh et al. (2025), [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879): how a public leaderboard can be tilted.
- To follow current results: [Epoch AI's benchmark hub](https://epoch.ai/benchmarks) and [METR's update of November 2026](https://metr.org/blog/2026-11-20-q4-2026-capability-update/).
