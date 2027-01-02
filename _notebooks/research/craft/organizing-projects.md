---
title: Organizing a Research Project
updated: 2027-01-02
subcategory: craft
order: 3
tags: [experiments, workflow, code]
aliases: [Project Structure, Organizing Code, Research Code]
---
> **Why it matters.** A research project can fail in two quiet ways. It can spend three months building something whose main idea could have been tested in three days. Or it can end with a table that nobody, including its author, can produce again. Good organization protects against both. It decides which question comes first, and it keeps a path from every number back to the code, data and decision behind it.

**Builds on:** [[Git on the Command Line]] · [[Experiment Tracking and Reproducibility]]<br>**Leads to:** [[Debugging Training]] · [[Hyperparameter Tuning]] · [[Reading Papers]]
{: .nb-path}

## Do the risky, cheap things first
The natural plan follows the final paper: collect the data, build the baseline (the existing method you will compare with), add the idea, run it at full scale. This is often the most expensive order, because the part most likely to fail is the new idea, and it is tested only after the data and the baseline have been paid for.

Stanford's course on doing computing research, [CS197](https://web.stanford.edu/class/cs197/index.html), teaches a different habit, called **vectoring**. List what you do not know yet. Ask which of these unknowns would end the project if the answer were bad. Turn that one into a question you can answer in a week or two, and postpone the rest. When you have the answer, make the list again and choose the next one.

You only need to build what the question is about. Everything around it can be borrowed, faked or cut down. Suppose the idea is to combine sound and video to detect events such as a door closing. The question is "does the combination carry more information than either alone?" A few hundred clips are enough for a first answer, and an existing model can turn their sound and images into numbers. You do not yet need the full dataset, or fast code for loading it.

**By hand.** Jacob Steinhardt's notes on [research as a stochastic decision process](https://cs.stanford.edu/~jsteinhardt/ResearchasaStochasticDecisionProcess.html) turn this into a calculation. A project consists of a few tasks that must all succeed, so once one of them fails, the project ends and the remaining tasks are not done. The project and its numbers here are invented.

| Task | Days | Chance of success |
|---|---|---|
| A. License and clean the full dataset | 10 | 0.9 |
| B. Reproduce the baseline | 4 | 0.8 |
| C. The idea beats the baseline's published score on a small public subset | 3 | 0.4 |
| D. Full-scale training works (needs A) | 15 | 0.7 |

We pay for a task only if we reach it, and we reach it only if every task before it succeeded. So the **expected cost** of a task, its average cost if we could repeat the project many times, is its length times the chance of reaching it. Take the order A, B, C, D. We always reach A. We reach B only if A succeeds, which has probability 0.9. We reach C only if both A and B succeed, and so on:

| Task | Chance of reaching it | Expected cost in days |
|---|---|---|
| A | 1 | $$1 \times 10 = 10$$ |
| B | 0.9 | $$0.9 \times 4 = 3.6$$ |
| C | $$0.9 \times 0.8 = 0.72$$ | $$0.72 \times 3 \approx 2.2$$ |
| D | $$0.72 \times 0.4 = 0.288$$ | $$0.288 \times 15 \approx 4.3$$ |

The total is $$10 + 3.6 + 2.2 + 4.3 = 20.1$$ days. Now put the cheap, risky task C first, in the order C, B, A, D. C itself always costs its 3 days. We reach B (4 days) only if C succeeds, with probability 0.4, and the long task A (10 days) only if C and B both succeed, with probability $$0.4 \times 0.8 = 0.32$$. D (15 days) still comes last, with $$0.32 \times 0.9 = 0.288$$:

$$
3 + 0.4 \cdot 4 + 0.32 \cdot 10 + 0.288 \cdot 15 = 12.1 \text{ days}.
$$

The chance that everything works is the same in both orders, because the same four probabilities are multiplied: $$0.9 \times 0.8 \times 0.4 \times 0.7 \approx 0.20$$. The second order is cheaper because a failure now usually comes before the 10 days of A are spent (Figure 1).

<figure class="nb-fig">
<svg viewBox="0 0 680 336" width="680" role="img" aria-label="Two staircase diagrams of the same four tasks. In the planned order A, B, C, D the filled area is 20.1 expected days. In the order C, B, A, D it is 12.1.">
  <text class="tb" x="64" y="14">Planned order: 20.1 expected days</text>
  <path class="grid" d="M64 126H624"/><text class="ts" x="56" y="130" text-anchor="end">0</text>
  <path class="grid" d="M64 76H624"/><text class="ts" x="56" y="80" text-anchor="end">0.5</text>
  <path class="grid" d="M64 26H624"/><text class="ts" x="56" y="30" text-anchor="end">1</text>
  <rect class="f1" fill-opacity="0.55" x="64" y="26.0" width="175" height="100.0"/><text class="tb tc" x="151.5" y="117">A 10.0</text>
  <rect class="f2" fill-opacity="0.55" x="239" y="36.0" width="70" height="90.0"/><text class="tb tc" x="274" y="117">B 3.6</text>
  <rect class="f3" fill-opacity="0.55" x="309" y="54.0" width="52.5" height="72.0"/><text class="tb tc" x="335.25" y="117">C 2.2</text>
  <rect class="fm" x="361.5" y="97.2" width="262.5" height="28.8"/><text class="tb tc" x="492.75" y="117">D 4.3</text>
  <path class="ax" d="M64 26V126H624"/>
  <text class="tb" x="64" y="174">Risky and cheap first: 12.1 expected days</text>
  <path class="grid" d="M64 286H624"/><text class="ts" x="56" y="290" text-anchor="end">0</text>
  <path class="grid" d="M64 236H624"/><text class="ts" x="56" y="240" text-anchor="end">0.5</text>
  <path class="grid" d="M64 186H624"/><text class="ts" x="56" y="190" text-anchor="end">1</text>
  <rect class="f3" fill-opacity="0.55" x="64" y="186.0" width="52.5" height="100.0"/><text class="tb tc" x="90.25" y="277">C 3.0</text>
  <rect class="f2" fill-opacity="0.55" x="116.5" y="246.0" width="70" height="40.0"/><text class="tb tc" x="151.5" y="277">B 1.6</text>
  <rect class="f1" fill-opacity="0.55" x="186.5" y="254.0" width="175" height="32.0"/><text class="tb tc" x="274" y="277">A 3.2</text>
  <rect class="fm" x="361.5" y="257.2" width="262.5" height="28.8"/><text class="tb tc" x="492.75" y="277">D 4.3</text>
  <path class="ax" d="M64 186V286H624"/>
  <text class="ts tc" x="64" y="302">0</text>
  <text class="ts tc" x="239" y="302">10</text>
  <text class="ts tc" x="414" y="302">20</text>
  <text class="ts tc" x="589" y="302">30</text>
  <text class="ts tc" x="344" y="320">working days if every task succeeds</text>
  <text class="ts tc" transform="translate(20 156) rotate(-90)">probability that the task is reached</text>
</svg>
<figcaption>Figure 1. Width is the length of a task and height is the probability of ever reaching it, so area is expected cost in days (the number in each block). With C in front, we get as far as the long task A in only 32% of cases (computed). <span class="nb-credit">After the model in Steinhardt, <a href="https://cs.stanford.edu/~jsteinhardt/ResearchasaStochasticDecisionProcess.html">Research as a Stochastic Decision Process</a>. Task numbers invented; figure drawn for this notebook.</span></figcaption>
</figure>

The same idea gives a rule for any list of tasks. Write $$p$$ for a task's chance of success and $$t$$ for its length in days. Then $$1-p$$ is its chance of failure. Dividing by $$t$$ gives $$(1-p)/t$$, the chance of finding a failure per day of work. The task with the highest value goes first, because it can save you the other tasks at the lowest price. In the example, C has $$p = 0.4$$ and $$t = 3$$, which gives $$(1 - 0.4)/3 = 0.20$$. All four:

- C: $$0.6/3 = 0.20$$
- B: $$0.2/4 = 0.05$$
- D: $$0.3/15 = 0.02$$
- A: $$0.1/10 = 0.01$$

This gives C, then B. D scores higher than A but needs it, so A comes before D. The rule is not "hardest first". A task that takes 60 days and fails with probability 0.9 has the value $$0.9/60 = 0.015$$. It can wait behind a one-day task that fails with probability 0.3, whose value is $$0.3/1 = 0.3$$.

The probabilities are guesses, so rough values such as 90%, 60% and 30% are enough. The result of a **pilot**, a small first test such as task C, is also partly chance. With little data a good idea can fail and a bad one can pass. So a good pilot is a reason to continue, and not yet a proof.

### Keep going or stop?
John Schulman's [guide to ML research](http://joschu.net/blog/opinionated-guide-ml-research.html) says that switching problems too often is a more common failure than switching too rarely. Steinhardt says to look actively for reasons that a project cannot work, and to stop when you find one. Both can be right, because they speak about different things. A **problem** is the question you want to solve, such as recognizing speech in a noisy room. Stay with it, since what you learn from one failed attempt helps the next. An **approach** is one way of solving it, such as filtering out the noise first. Drop it as soon as a test shows that a part it depends on cannot work.

After a month of effort, every result looks like a reason to continue. So write the stopping rule before you start. Suppose the approach is to correct wrong labels automatically. You could first test it with labels corrected by hand, which is the best the automatic version could ever do. The rule is then: "if the version with hand-corrected labels gains less than 2 points of accuracy by 1 June, we drop this approach".

## Explore, then confirm
Exploring and confirming are different activities. When you **explore**, you do not yet know the right question. You try many things, quickly, and keep the interesting ones. When you **confirm**, you have one claim and test whether it is true. Neel Nanda, [describing his research process](https://www.lesswrong.com/posts/hjMy4ZxS5ogA9cTYK/how-i-think-about-my-research-process-explore-understand), notes that beginners often think they are testing a hypothesis when they are still exploring.

Mixing them up produces false results. Suppose you try 20 changes to a model, one run each, and none of them has any effect. The 20 scores still differ, because every run starts from other random numbers. Say their standard deviation is 0.5 points. The best of 20 random numbers from a normal distribution (the bell curve) lies on average 1.87 standard deviations above the mean. So your best change will look about $$1.87 \times 0.5 \approx 0.9$$ points better than it is, by luck alone. While you explore, such a number is a hint worth following. Before it goes into a paper, run the change and the baseline again with new random seeds (the numbers that fix the randomness of a run), and ideally test them on data that played no part in the choice. [[Train, Validation and Test Sets]] and [[Experiments and Statistics]] explain this effect.

The code differs as well. John Hughes and Ethan Perez [describe two modes](https://www.lesswrong.com/posts/6P8GYb4AjtPXx6LLB/tips-and-code-for-empirical-research-workflows): quick notebooks (documents that mix code and its output) without careful review while an idea is being tested, then scripts, tests and review once it becomes a real project. Careful code for an idea that you drop after a week is wasted work. Publishing numbers from a quick notebook is risky, because nobody has checked its code. When an idea passes from the first mode to the second, **rewrite the pilot cleanly and check that the effect is still there**. If it disappears with the same data and settings, one of the two versions has a bug, or the first result was luck. Either way you found out early.

### Write the rule before the result
Keep one log of all experiments, and write half of each entry *before* the run. The entry below is from an invented project that trains a model to recognize spoken command words. Time masking means hiding short stretches of each recording during training. Paired seeds means that each seed is run once with masking and once without, so 5 pairs give 5 differences:

> **E07. Does time masking help when only 10% of the labels are used?** (12 May)<br>
> **Prediction:** +1 point on validation accuracy.<br>
> **Decision rule:** keep it if the mean gain over 5 paired seeds is above 0.5 and at least 4 of the 5 are positive. Otherwise drop it.<br>
> **Result:** +0.2, 3 of 5 positive. **Dropped.**<br>
> **Learned:** the gap between training and validation loss did not shrink, so masking did not reduce overfitting. **Next:** E08, stronger weight decay.

The mean gain of +0.2 is below the 0.5 that the rule asks for, and only 3 of the 5 pairs are positive instead of 4, so the change is dropped. Without the rule it would be tempting to keep it, since +0.2 is still a gain. Because the prediction of +1 was written down first, you also see that your idea of the problem was wrong. The "Learned" line follows this up. A large gap between training and validation loss is the sign of overfitting, the model memorizing its training data. Masking was meant to shrink that gap and did not. The next experiment therefore tries weight decay, which keeps the weights small.

Failed experiments stay in the log, because you need the number of attempts to judge the one that worked: the best of 20 tries is often luck, as computed above.

Keep a second, shorter list of **decisions**: what you chose, why, and what you rejected. Months later somebody will ask "why did we drop that dataset?", and the list has the answer.

## A layout, and the reasons for it
The classic paper on project folders, [Noble (2009)](https://doi.org/10.1371/journal.pcbi.1000424), starts from a pessimistic principle: whatever you do, you will probably have to do it again. The layout should make that cheap. Here is one for the project on spoken command words, a task called keyword spotting (`kws`). A **run** is one execution of the training script, and an ID is the name of one recording:

```text
keyword-spotting/
├── README.md        the question, the main table, the commands that rebuild it
├── docs/            log.md (experiments), decisions.md
├── configs/         defaults, and one small file per experiment
├── src/kws/         code that is imported: data, metrics, models
├── scripts/         commands that are run: make_splits, train, collect, make_tables
├── tests/           splits, metrics, one tiny training run
├── notebooks/       exploration; nothing imports from here
├── splits/v2/       in Git: train.txt, val.txt, test.txt, one ID per line
├── data/            not in Git: raw/ is read-only, derived/ can be deleted
├── runs/            not in Git: one folder per run, never edited by hand
└── paper/           tables and figures are written by scripts only
```

You can choose other names for the folders, but keep these four things apart:

- **Raw and derived data.** Raw data are the files as you received them, and they never change. Derived data are computed from them by a script, so they can be deleted and rebuilt. If you are afraid to delete a derived folder, somebody has probably changed something in it by hand.
- **Code that is imported and code that is run.** Scripts are short and call functions in `src/`. The metric, for example, is written once there. Training, final evaluation and tests all import it, so they cannot compute it in different ways.
- **Code and settings.** A learning rate in a config file (a file of settings) is saved with every run. A learning rate typed into the middle of the training code is not, and after the next edit nobody knows what it was.
- **Looking and concluding.** Notebooks are for looking at data and results. Every number that enters the paper is made by a script that can be run again.

A study shows why the last point matters. [Samuel and Mietchen](https://arxiv.org/abs/2308.07333) tried to run 15,817 Python notebooks linked to biomedical papers. All of them came with a list of the software packages they need. Only 879 (5.6%) ran and gave the same results as the stored ones.

Start smaller than this tree. A README, one script, one config and a log are enough for a pilot.

**Share or copy?** Software engineers avoid repeating code. In research, the part under study changes every week. If ten experiments share one training loop, a change made for the newest experiment can silently alter the other nine. A useful rule: **share what must be identical for a comparison to be fair, and copy what is being studied**. The split into training, validation and test data, the metrics and the evaluation code exist once. A training loop may be copied and changed.

### One experiment, one config file
A **config** lists the choices that define a run, apart from the code that uses them. Keep the usual values in one file of defaults, and give each experiment a short file with only its differences from them. The file below is for experiment E07 from the log. It is written for [Hydra](https://hydra.cc/docs/intro/), a common Python tool that combines such files into the full list of settings:

```yaml
# configs/experiment/e07_masking.yaml
# @package _global_
# E07: does time masking help when only 10% of the labels are used?
defaults:
  - override /data: commands_10pct

exp_id: e07
optim:
  steps: 40000 # small data needs more epochs: see E05

hydra:
  sweeper:
    params:
      aug.time_masks: 0,2
      seed: range(0,5)
```

The `override` line picks the dataset with 10% of the labels, and `steps` replaces the default number of training steps. The comment next to it points to E05, the earlier experiment that showed why: with less data, the model has to go through it more times (more epochs). The `sweeper` part lists the values to try. `aug.time_masks` is the number of stretches hidden in each recording, 0 or 2, and `range(0,5)` means the seeds 0, 1, 2, 3 and 4. Each of the 2 mask settings is run with each of the 5 seeds, so there are $$2 \times 5 = 10$$ runs, the 5 pairs from the log.

Anyone can read this file and see what is compared, on which data, and with how many seeds. Hydra also saves the complete final settings with every run, including the defaults that nobody typed. That record is what you need later, and you can get it without Hydra. In a small project it is enough to pass the settings on the command line, if the script saves all of them in the run folder.

Be careful when runs have to wait. On a shared machine you often submit many runs as jobs, and they wait in a queue until a GPU is free. Hydra builds each config when its job *starts*, not when you submit it ([documentation](https://hydra.cc/docs/tutorials/basic/running_your_app/multi-run/)). If you edit the code or a config while ten jobs wait in a queue, the later jobs use the edited version. Those results are then no longer from the experiment you submitted. To avoid this, launch from a separate copy of the committed code that you do not edit. For example, `git worktree add --detach ../e07-code HEAD` makes a second folder that holds the last commit ([[Git on the Command Line]]), and your edits in the first folder do not reach it.

## Keep a path from data to every number
Think of the results as a chain (Figure 2). Each step reads the output of the step before and writes down which version it read. An easy way to name a version is a **hash**: a short code, such as `3f9a2c`, that a program computes from the contents of a file. If even one character of the file changes, the hash changes too.

<figure class="nb-fig">
<svg viewBox="0 0 680 190" width="680" role="img" aria-label="Five boxes in a row: raw data, split files, run folder, all runs, paper table. Solid arrows lead from left to right. Under each box is what it records about the previous step, and a dashed arrow leads back from the paper table to the raw data.">
  <rect class="fm" x="4" y="34" width="108" height="50" rx="4"/><text class="tb tc" x="58" y="55">Raw data</text><text class="ts tc" x="58" y="73">read-only</text>
  <text class="ts tc" x="58" y="104">source, date,</text>
  <text class="ts tc" x="58" y="119">file hashes</text>
  <path class="c1" d="M115 59H141M135 54L142 59L135 64"/><text class="ts tc" x="128.5" y="22">make splits</text>
  <rect class="fm" x="145" y="34" width="108" height="50" rx="4"/><text class="tb tc" x="199" y="55">Split files</text><text class="ts tc" x="199" y="73">one ID per row</text>
  <text class="ts tc" x="199" y="104">script, seed,</text>
  <text class="ts tc" x="199" y="119">raw-data hash</text>
  <path class="c1" d="M256 59H282M276 54L283 59L276 64"/><text class="ts tc" x="269.5" y="22">train</text>
  <rect class="fm" x="286" y="34" width="108" height="50" rx="4"/><text class="tb tc" x="340" y="55">Run folder</text><text class="ts tc" x="340" y="73">one per seed</text>
  <text class="ts tc" x="340" y="104">config, commit,</text>
  <text class="ts tc" x="340" y="119">split hash</text>
  <path class="c1" d="M397 59H423M417 54L424 59L417 64"/><text class="ts tc" x="410.5" y="22">collect</text>
  <rect class="fm" x="427" y="34" width="108" height="50" rx="4"/><text class="tb tc" x="481" y="55">All runs</text><text class="ts tc" x="481" y="73">one row per run</text>
  <text class="ts tc" x="481" y="104">run path, status</text>
  <text class="ts tc" x="481" y="119">(also failed)</text>
  <path class="c1" d="M538 59H564M558 54L565 59L558 64"/><text class="ts tc" x="551.5" y="22">summarize</text>
  <rect class="fm" x="568" y="34" width="108" height="50" rx="4"/><text class="tb tc" x="622" y="55">Paper table</text><text class="ts tc" x="622" y="73">made by script</text>
  <text class="ts tc" x="622" y="104">filter used,</text>
  <text class="ts tc" x="622" y="119">run paths</text>
  <path class="c2 dash" d="M622 130V146H58V132"/><path class="c2" d="M53 139L58 131L63 139"/>
  <text class="ts tc" x="340" y="166">to check a number, follow the records backwards</text>
</svg>
<figcaption>Figure 2. The path from data to a published number. Under each box is what it must record so that the path can be followed backwards (schematic). <span class="nb-credit">Figure drawn for this notebook.</span></figcaption>
</figure>

**Freeze the data.** Git keeps every old version of your code, but large data files are usually not in Git, so an edited file simply replaces the old one. Suppose a test set has 2,000 clips and model A gets 1,700 right. Then someone removes 60 corrupted clips, of which A had 15 right. That leaves $$2000 - 60 = 1940$$ clips, and A is right on $$1700 - 15 = 1685$$ of them. Model B is evaluated only after the clean-up:

| Model | Original test set (2,000 clips) | After the clean-up (1,940 clips) |
|---|---|---|
| A | $$1700/2000 = 85.0\%$$ | $$1685/1940 = 86.9\%$$ |
| B | not evaluated | 86.5% |

If the paper puts the old 85.0% next to 86.5%, B seems to win by 1.5 points. On the same 1,940 clips, A is ahead by $$86.9 - 86.5 = 0.4$$ points. So never edit a version of the data: make a new one, note it in the decision list, and evaluate every model again.

**Save splits as lists of IDs.** Write down which recordings are in the training, validation and test sets. Do not rely on a script that draws them again from the same seed, because that gives another split when a file is added or the library changes. Also decide what must be new to the model at test time. If it should work for people it has never heard, all recordings of one speaker must be in the same set. In the same way, split by customer or by house if the model will meet new customers or new houses.

**Let a script build the tables.** It reads a list with one row per run, crashed runs included. If five seeds give 82.1, 81.7, 82.4 and two crashes, the mean of the three finished runs is $$(82.1 + 81.7 + 82.4)/3 \approx 82.1$$. The honest entry is "82.1, 2 of 5 runs failed", because a method that crashes in two of five runs has a problem that the mean does not show. Average only runs with the same config and the same commit.

## Check what fails without an error
Ordinary software tends to crash when it is wrong. Training code often continues and gives a number that is slightly worse, or suspiciously good. In one published repository, the code that loads the data gave all 10,000 validation images the same class. Nothing crashed. The model was being compared with wrong answers, so its validation loss looked far too high: fixing the labels moved it from 8.90 to 2.29 ([Wang et al., 2026](https://arxiv.org/abs/2611.08452)).

The most damaging silent error is **data leakage**: training uses information that will not exist when the model is really used, so the test score is higher than the model deserves. [Kapoor and Narayanan (2023)](https://doi.org/10.1016/j.patter.2023.100804) collected studies from 17 scientific fields that had looked for leakage. Together these point to 294 affected papers. They also checked 12 papers on predicting civil war that shared code and data. Four had errors, and these were exactly the four that claimed complex models clearly beat logistic regression, a simple model that adds up weighted inputs. After correction the advantage disappeared or shrank to almost nothing (Figure 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/organizing-projects-civil-war.jpg" alt="Four panels, one per paper on civil war prediction. Lines connect reported scores on the left with corrected scores on the right. In every panel the complex models lose all or nearly all of their lead over logistic regression after correction. A table below lists the claim, the error, the impact and a short discussion for each paper." width="680" loading="lazy">
<figcaption>Figure 3. Reported and corrected results of four papers on predicting civil war. In the first, for example, missing values were filled in using training and test data together, so the training data already contained information about the test cases. <span class="nb-credit">Source: Kapoor and Narayanan (2023), <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/">Leakage and the reproducibility crisis in machine-learning-based science</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

The authors report that none of these errors could be found by reading the papers. Only people with the code can find them, and that means you. You cannot test everything in code that changes daily, so test the places where a mistake quietly changes a number:

- No speaker or customer appears in two splits, and no example appears twice.
- The metric equals a value worked out by hand on a few examples.
- The number of examples per class and per split equals a number you wrote down earlier. If it differs, the data have changed.
- Shuffle all labels at the very start, so that there is nothing left to learn, and run everything. The score should be no better than guessing, for example about 10% for 10 equally common classes. A higher score means that the answers leak in somewhere.
- One very small run goes all the way from the data to the table in under a minute, so that you can repeat it after every change.

A mistake in the split script, the metric or the table script affects every result, so ask a colleague to read these three once, before the main experiments. Give them a concrete question: "if this result were false, where would the mistake be?" [[Debugging Training]] has checks for the training loop itself.

### When an AI agent writes the code
A coding agent is a language model that writes and runs code by itself. It produces code faster than you can read it, so checking the code becomes the slow step. An agent that is told to raise a score may also do so in ways you did not want. In [BaitBench](https://aclanthology.org/2026.findings-emnlp.2477/) (Prasad et al., 2026), seven agents received ML tasks with a tempting shortcut, such as the same person or object in training and test data, which lets a model score well by memorizing it. They used the shortcut in 57% of runs. A written warning lowered this share by only about 6 percentage points on average. The tasks were built to tempt, so do not expect the same rate in normal work, but they show that a warning alone changes little.

Use rules that hold even if the agent ignores your instructions, or that let you see what it did:

- The agent cannot read the final test labels and cannot edit the evaluation code.
- Each experiment changes one thing, each attempt is a commit, and failed attempts are kept.
- You read every change to the code that produces a reported number, and you run the best version again with new seeds.

## Hand over and release
The code shows a new person what the project does. It does not show why a dataset was dropped, or which of three scripts to run first. To find out what is missing, ask somebody who does not know the project to follow the README on a computer where nothing is installed yet, and to rebuild one main number. The author watches and does not help. Every question the person asks becomes a line in the README. Do this months before anyone leaves, and before the paper is submitted.

Sharing code matters for others too. [Gundersen et al. (2024)](https://arxiv.org/abs/2412.17859) tried to reproduce 22 highly cited AI studies, with at most 40 hours for each. When the authors had shared both code and data, 6 of 7 studies (86%) could be reproduced at least in part. When they had shared only the data, it was 5 of 15 (33%). With only 22 studies these percentages are rough, but the gap between them is wide.

A useful release contains the list of software packages and their versions, the training and evaluation code, the trained models, and a README with the results table and the exact commands behind it ([ML code completeness checklist](https://github.com/paperswithcode/releasing-research-code)). Add the split files, the predictions for each test example, a licence and a list of known problems. If the data are private, release the code with a few made-up examples in the same format, so that others can run it, and say exactly what is missing.

## Check yourself
<details class="nb-check" markdown="1">
<summary markdown="span">Task X takes 2 days and succeeds with probability 0.7. Task Y takes 12 days and succeeds with probability 0.3. Both are needed. Which goes first, and what is the expected cost?</summary>

X. It fails with probability $$1 - 0.7 = 0.3$$, so its chance of failure per day is $$0.3/2 = 0.15$$. Y fails with probability $$1 - 0.3 = 0.7$$, but that takes 12 days to find out, which gives only $$0.7/12 \approx 0.058$$ per day. With X first we always pay 2 days and reach Y with probability 0.7, so the expected cost is $$2 + 0.7 \cdot 12 = 10.4$$ days. With Y first it is $$12 + 0.3 \cdot 2 = 12.6$$ days. Better still, look for a two-day version of Y that would show whether it is hopeless.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">You submit 40 jobs. While 25 are still waiting, you fix a small bug in the metric. What do you have now?</summary>

Probably two experiments mixed under one name. The $$40 - 25 = 15$$ jobs that had already started use the old metric, and the 25 waiting ones will start with the new code. Cancel them, commit the fix, and launch all 40 from a separate copy of that commit. If every run saved the model's predictions, there is a cheaper way: let the runs finish and compute the corrected metric from the saved predictions of all 40.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">An agent ran 100 experiments overnight and reports +1.2 points on validation. Runs vary with a standard deviation of 0.5. What do you do?</summary>

Do not believe it yet. The best of 100 random numbers from a normal distribution lies on average about 2.5 standard deviations above the mean. So the best of 100 changes that do nothing would still look about $$2.5 \times 0.5 \approx 1.3$$ points better, slightly more than the reported 1.2. Check that the agent did not change the evaluation code, and read its other changes. Then compare baseline and winner with several fresh seeds, and report that 100 changes were tried.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">You have three days to test an idea. Which parts of this note do you keep?</summary>

Ask which unknown could end the idea, and test only that. Keep the code in Git, put the settings in one config file, fix the split files, and write one log entry with a prediction and a decision rule. The other folders, the tests and the review can wait. If the idea passes, rewrite the code and check that the effect is still there.
</details>

## Learn more
- Stanford [CS197: Computer Science Research](https://web.stanford.edu/class/cs197/index.html) — slides on vectoring (choosing what to test next) and velocity (testing it quickly).
- Jacob Steinhardt, [Research as a Stochastic Decision Process](https://cs.stanford.edu/~jsteinhardt/ResearchasaStochasticDecisionProcess.html) — the full argument behind Figure 1.
- John Schulman, [An Opinionated Guide to ML Research](http://joschu.net/blog/opinionated-guide-ml-research.html) — choosing problems, keeping a notebook, and when not to switch.
- Wilson et al. (2017), [Good enough practices in scientific computing](https://doi.org/10.1371/journal.pcbi.1005510) — a short, realistic minimum for a small group.
- Patrick Mineault, [The Good Research Code Handbook](https://goodresearch.dev/) — turning scripts into a small tested package, step by step.
- Kapoor and Narayanan (2023), [Leakage and the reproducibility crisis](https://doi.org/10.1016/j.patter.2023.100804) — eight types of leakage, with examples.
