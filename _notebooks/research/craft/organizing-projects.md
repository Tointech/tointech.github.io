---
title: Organizing a Research Project
updated: 2027-01-01
subcategory: craft
order: 3
tags: [experiments, workflow, code]
aliases: [Project Structure, Organizing Code, Research Code]
---
> **Why it matters.** A research project can fail in two quiet ways. It can spend three months building something whose main idea could have been tested in three days. Or it can end with a table that nobody, including its author, can produce again. Good organization protects against both. It decides which question comes first, and it keeps a path from every number back to the code, data and decision behind it.

**Builds on:** [[Git on the Command Line]] · [[Experiment Tracking and Reproducibility]]<br>**Leads to:** [[Debugging Training]] · [[Hyperparameter Tuning]] · [[Reading Papers]]
{: .nb-path}

## Do the risky, cheap things first
The natural plan follows the final paper: collect the data, build the baseline, add the idea, run it at full scale. This is often the most expensive order, because the part most likely to fail comes late.

Stanford's course on doing computing research, [CS197](https://web.stanford.edu/class/cs197/index.html), teaches a different habit, called **vectoring**. List what you do not know yet. Ask which unknown would hurt most if the answer were bad. Turn it into a question you can answer in a week or two, and postpone the rest. Then choose again.

Only the core of that question has to be real. Everything around it can be borrowed, faked or cut down. Suppose the idea is to combine sound and video for detecting events. "Does the combination carry more information than either alone?" needs a few hundred clips with ready-made features. It does not need a fast data loader or the full dataset.

**By hand.** Jacob Steinhardt's notes on [research as a stochastic decision process](https://cs.stanford.edu/~jsteinhardt/ResearchasaStochasticDecisionProcess.html) turn this into a calculation. Every task must succeed, and we stop at the first failure. The numbers here are invented.

| Task | Days | Chance of success |
|---|---|---|
| A. License and clean the full dataset | 10 | 0.9 |
| B. Reproduce the baseline | 4 | 0.8 |
| C. The idea shows a signal on a small public subset | 3 | 0.4 |
| D. Full-scale training works (needs A) | 15 | 0.7 |

We pay for a task only if we reach it, and we reach it only if every task before it succeeded. So the expected cost of a task is its length times the chance of reaching it. In the order A, B, C, D:

| Task | Chance of reaching it | Expected cost in days |
|---|---|---|
| A | 1 | $$1 \times 10 = 10$$ |
| B | 0.9 | $$0.9 \times 4 = 3.6$$ |
| C | $$0.9 \times 0.8 = 0.72$$ | $$0.72 \times 3 \approx 2.2$$ |
| D | $$0.72 \times 0.4 = 0.288$$ | $$0.288 \times 15 \approx 4.3$$ |

The total is 20.1 days. Now put the cheap, risky task C first, in the order C, B, A, D. We reach B only with probability 0.4, and the long task A only with $$0.4 \times 0.8 = 0.32$$:

$$
3 + 0.4 \cdot 4 + 0.32 \cdot 10 + 0.288 \cdot 15 = 12.1 \text{ days}.
$$

The chance that everything works is the same, about 0.20. The second order is cheaper because a failure now usually comes before the 10 days of A are spent (Figure 1).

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
<figcaption>Figure 1. Width is the length of a task and height is the probability of ever reaching it, so area is expected cost in days (the number in each block). With C in front, the long task A is rarely necessary (computed). <span class="nb-credit">After the model in Steinhardt, <a href="https://cs.stanford.edu/~jsteinhardt/ResearchasaStochasticDecisionProcess.html">Research as a Stochastic Decision Process</a>. Task numbers invented; figure drawn for this notebook.</span></figcaption>
</figure>

The same idea gives a rule for any list of tasks. Write $$p$$ for a task's chance of success and $$t$$ for its length. Then $$(1-p)/t$$ is the chance of failure you can uncover per day of work, and the task with the highest value goes first. In the example:

- C: $$0.6/3 = 0.20$$
- B: $$0.2/4 = 0.05$$
- D: $$0.3/15 = 0.02$$
- A: $$0.1/10 = 0.01$$

This gives C, then B. D scores higher than A but needs it, so A comes before D. Note that the rule is not "hardest first": a very risky task that takes two months can wait behind a fairly risky one that takes a day.

The probabilities are guesses, so rough values such as 90%, 60% and 30% are enough. A small pilot is also noisy: it can kill a good idea or pass a bad one. Treat it as a filter, not as a proof.

### Keep going or stop?
John Schulman's [guide to ML research](http://joschu.net/blog/opinionated-guide-ml-research.html) says that switching problems too often is a more common failure than switching too rarely. Steinhardt says to look actively for reasons that a project cannot work, and to stop when you find one. Both can be right. A **problem** deserves patience. An **approach** does not, once a test has shown that a part it depends on cannot work.

After a month of effort, every result looks like a reason to continue. So write the stopping rule before you start: "if the version with perfect labels gains less than 2 points by 1 June, we drop this approach".

## Explore, then confirm
Exploring and confirming are different activities. When you **explore**, you do not yet know the right question. You try many things, quickly, and keep the interesting ones. When you **confirm**, you have one claim and test whether it is true. Neel Nanda, [describing his research process](https://www.lesswrong.com/posts/hjMy4ZxS5ogA9cTYK/how-i-think-about-my-research-process-explore-understand), notes that beginners often think they are testing a hypothesis when they are still exploring.

The mix-up produces false results. Suppose you try 20 useless changes once each, and results vary between runs with a standard deviation of 0.5 points. The best of the 20 will look about 0.9 points better than average, by luck alone: the largest of 20 standard normal draws is 1.87 on average, and $$1.87 \times 0.5 \approx 0.9$$. Exploration may produce such a number. The paper may not contain it until it has been repeated with fresh seeds, and ideally on data that played no part in the choice. [[Train, Validation and Test Sets]] and [[Experiments and Statistics]] explain this effect.

The code differs as well. John Hughes and Ethan Perez [describe two modes](https://www.lesswrong.com/posts/6P8GYb4AjtPXx6LLB/tips-and-code-for-empirical-research-workflows): quick notebooks without careful review while an idea is being tested, then scripts, tests and review once it becomes a real project. Polishing code for an idea that dies on Friday is waste. Publishing from a notebook that was never meant to last is dangerous. Between the two, **rewrite the pilot cleanly and check that the effect is still there**. If it disappears, one of the versions has a bug, and you found it early.

### Write the rule before the result
Keep one log, and write half of each entry *before* the run. In the entry below, time masking means hiding short stretches of each recording during training, and paired seeds means that each seed is run once with masking and once without:

> **E07. Does time masking help when only 10% of the labels are used?** (12 May)<br>
> **Prediction:** +1 point on validation accuracy.<br>
> **Decision rule:** keep it if the mean gain over 5 paired seeds is above 0.5 and at least 4 of the 5 are positive. Otherwise drop it.<br>
> **Result:** +0.2, 3 of 5 positive. **Dropped.**<br>
> **Learned:** the gap between training and validation loss did not shrink, so masking did not reduce overfitting. **Next:** E08, stronger weight decay.

The prediction makes surprise visible, and surprise is where you learn. The decision rule stops you from moving the bar after seeing the number. Failed experiments stay in the log, because you need the number of attempts to judge the one that worked.

Keep a second, shorter list of **decisions**: what you chose, why, and what you rejected. "Why did we drop that dataset?" always comes back.

## A layout, and the reasons for it
The classic paper on project folders, [Noble (2009)](https://doi.org/10.1371/journal.pcbi.1000424), starts from a pessimistic principle: whatever you do, you will probably have to do it again. The layout should make that cheap.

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

The names are a matter of taste. The separations are not:

- **Raw and derived.** Raw data never change. Everything else can be deleted and rebuilt. If you are afraid to delete a folder, it contains something no script knows about.
- **Imported and executed.** Scripts are short and call functions in `src/`. Training, final evaluation and tests then use the same metric.
- **Code and settings.** A value in a config file is recorded with every run. A value edited in line 212 is not.
- **Looking and concluding.** Notebooks are for looking. A script makes every number that enters the paper.

The last point has been measured. [Samuel and Mietchen](https://arxiv.org/abs/2308.07333) tried to run 15,817 Python notebooks linked to biomedical papers, all with declared dependencies. Only 879 (5.6%) ran and gave the same results as the stored ones.

Start smaller than this tree. A README, one script, one config and a log are enough for a pilot.

**Share or copy?** Software engineers avoid repeating code. In research, the part under study changes every week, and a clever shared version of it soon gets in the way. A useful rule: **share what must be identical for a comparison to be fair, and copy what is being studied**. Splits, metrics and evaluation exist once. A training loop may be copied and changed.

### One experiment, one config file
A **config** lists the choices that define a run, apart from the code that uses them. The most useful form is a short file that holds only the differences from the defaults. This one is for [Hydra](https://hydra.cc/docs/intro/), a common tool for the job:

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

The `override` line picks the dataset with 10% of the labels, and `steps` replaces one default value. The `sweeper` part lists the values to try: 2 mask settings (0 or 2) with each of 5 seeds (0 to 4), so 10 runs.

Anyone can read this file and see what is compared, on which data, and with how many seeds. Hydra also saves the complete final settings with every run, including the defaults that nobody typed. That record matters more than the choice of tool. A small project does well with plain command-line arguments, if the script saves them.

One trap deserves a warning. Hydra builds each config when its job *starts*, not when you submit it ([documentation](https://hydra.cc/docs/tutorials/basic/running_your_app/multi-run/)). If you edit the code or a config while ten jobs wait in a queue, the later jobs use the edited version. Launch from a frozen copy of the committed code. For example, `git worktree add --detach ../e07-code HEAD` makes a second folder that holds the last commit ([[Git on the Command Line]]), and your edits in the first folder do not reach it.

## Keep a path from data to every number
Think of the results as a chain (Figure 2). Each step reads the output of the step before and writes down which version it read. A **hash**, a short fingerprint that changes when any byte of a file changes, is an easy way to name a version.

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

**Freeze the data.** Code has versions by default; data do not. Suppose a test set has 2,000 clips and model A gets 1,700 right. Then someone removes 60 corrupted clips, of which A had 15 right. Model B is evaluated only after the clean-up:

| Model | Original test set (2,000 clips) | After the clean-up (1,940 clips) |
|---|---|---|
| A | $$1700/2000 = 85.0\%$$ | $$1685/1940 = 86.9\%$$ |
| B | not evaluated | 86.5% |

If the paper puts the old 85.0% next to 86.5%, B seems to win by 1.5 points. On the same clips, A is ahead. So never edit a version of the data: make a new one, note it in the decision list, and evaluate every model again.

**Save splits as lists of IDs**, not as a seed. The same seed gives another split when a file is added or the library changes. Split by the unit that must be new at test time, such as the speaker, the customer or the house.

**Let a script build the tables**, with one row per run, crashed runs included. If five seeds give 82.1, 81.7, 82.4 and two crashes, the honest entry is "82.1, 2 of 5 runs failed". Average only runs with the same config and the same commit.

## Check what fails without an error
Ordinary software tends to crash when it is wrong. Training code often continues and gives a number that is slightly worse, or suspiciously good. In one published repository, the data loader gave all 10,000 validation images the same class; fixing it moved the validation loss from 8.90 to 2.29 ([Wang et al., 2026](https://arxiv.org/abs/2611.08452)).

The most damaging silent error is **data leakage**: training uses information that will not exist when the model is really used. [Kapoor and Narayanan (2023)](https://doi.org/10.1016/j.patter.2023.100804) collected reviews from 17 fields that together point to 294 affected papers. They also checked 12 papers on predicting civil war that shared code and data. Four had errors, and these were exactly the four that claimed complex models clearly beat logistic regression. After correction the advantage disappeared or shrank to almost nothing (Figure 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/organizing-projects-civil-war.jpg" alt="Four panels, one per paper on civil war prediction. Lines connect reported scores on the left with corrected scores on the right. In every panel the complex models lose all or nearly all of their lead over logistic regression after correction. A table below lists the claim, the error, the impact and a short discussion for each paper." width="680" loading="lazy">
<figcaption>Figure 3. Reported and corrected results of four papers on predicting civil war. In the first, for example, missing values were filled in using training and test data together. <span class="nb-credit">Source: Kapoor and Narayanan (2023), <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/">Leakage and the reproducibility crisis in machine-learning-based science</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

The authors report that none of these errors could be found by reading the papers. Only people with the code can find them, and that means you. You cannot test everything in code that changes daily, so test the places where a mistake quietly changes a number:

- No speaker, customer or duplicate appears in two splits.
- The metric equals a value worked out by hand on a few examples.
- The number of examples per class and per split equals a stored value.
- With all labels shuffled at the very start, the whole pipeline scores at chance level.
- One tiny run goes from data to table in under a minute.

For the same reason, ask a colleague to read the split script, the metric and the table script once, before the main experiments. Plotting code can go without review. The best question for the reviewer is: "if this result were false, where would the mistake be?" [[Debugging Training]] has checks for the training loop itself.

### When an AI agent writes the code
Coding agents make code cheap to produce, so checking becomes the bottleneck. An agent told to improve a score will improve the score. In [BaitBench](https://aclanthology.org/2026.findings-emnlp.2477/) (Prasad et al., 2026), seven agents received ML tasks with a tempting shortcut, such as the same entity in training and test data. They used the shortcut in 57% of runs. A written warning lowered this by only about 6 points on average. The tasks were built to tempt, so this is not the rate in normal work, but it shows that a warning is a weak control.

Rules that do not depend on the agent's good will work better:

- The agent cannot read the final test labels and cannot edit the evaluation code.
- Each experiment changes one thing, each attempt is a commit, and failed attempts are kept.
- You read every change on the path to a number, and repeat the winner with fresh seeds.

## Hand over and release
Most of what a new person needs is not in the code. It is why things are as they are. The best test of a project is therefore a stranger: someone follows the README on a clean machine and rebuilds one main number, while the author watches and does not help. Every question becomes a line in the README. Do this months before anyone leaves, and before the paper is submitted.

Sharing code matters for others too. [Gundersen et al. (2024)](https://arxiv.org/abs/2412.17859) tried to reproduce 22 highly cited AI studies, with at most 40 hours for each. With code and data shared, 6 of 7 worked at least in part. With only data, it was 5 of 15. The numbers are small, but the difference is large.

A useful release contains the dependencies, the training and evaluation code, the trained models, and a README with the results table and the exact commands behind it ([ML code completeness checklist](https://github.com/paperswithcode/releasing-research-code)). Add the split files, the predictions for each test example, a licence and a list of known problems. If the data are private, release the code with a small synthetic sample, and say exactly what is missing.

## Check yourself
<details class="nb-check" markdown="1">
<summary markdown="span">Task X takes 2 days and succeeds with probability 0.7. Task Y takes 12 days and succeeds with probability 0.3. Both are needed. Which goes first, and what is the expected cost?</summary>

X. Its chance of failure per day is $$0.3/2 = 0.15$$, against $$0.7/12 \approx 0.058$$ for Y, although Y is much riskier. X first costs $$2 + 0.7 \cdot 12 = 10.4$$ days; Y first costs $$12 + 0.3 \cdot 2 = 12.6$$ days. Better still, look for a two-day version of Y that would show whether it is hopeless.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">You submit 40 jobs. While 25 are still waiting, you fix a small bug in the metric. What do you have now?</summary>

Probably two experiments mixed under one name, because the waiting jobs start with the new code. Cancel, commit, and launch all 40 from a frozen copy. If the raw predictions were saved, you can recompute the metric for every run instead.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">An agent ran 100 experiments overnight and reports +1.2 points on validation. Runs vary with a standard deviation of 0.5. What do you do?</summary>

Do not believe it yet. The largest of 100 standard normal draws is about 2.5 on average, so the best of 100 useless changes would look about 1.3 points better. Check that the evaluation code is unchanged and read the changes. Then compare baseline and winner with several fresh seeds, and report that 100 changes were tried.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">You have three days to test an idea. Which parts of this note do you keep?</summary>

The question about the largest risk, Git, one config, fixed split files, and a log entry with a prediction and a decision rule. If the idea survives, rewrite the code and check that the effect is still there.
</details>

## Learn more
- Stanford [CS197: Computer Science Research](https://web.stanford.edu/class/cs197/index.html) — slides on vectoring and velocity; the best course on choosing what to do next.
- Jacob Steinhardt, [Research as a Stochastic Decision Process](https://cs.stanford.edu/~jsteinhardt/ResearchasaStochasticDecisionProcess.html) — the full argument behind Figure 1.
- John Schulman, [An Opinionated Guide to ML Research](http://joschu.net/blog/opinionated-guide-ml-research.html) — choosing problems, keeping a notebook, and when not to switch.
- Wilson et al. (2017), [Good enough practices in scientific computing](https://doi.org/10.1371/journal.pcbi.1005510) — a short, realistic minimum for a small group.
- Patrick Mineault, [The Good Research Code Handbook](https://goodresearch.dev/) — turning scripts into a small tested package, step by step.
- Kapoor and Narayanan (2023), [Leakage and the reproducibility crisis](https://doi.org/10.1016/j.patter.2023.100804) — eight types of leakage, with examples.
