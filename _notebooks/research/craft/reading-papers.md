---
title: Reading Papers
updated: 2027-01-01
subcategory: craft
order: 1
tags: [experiments, papers]
aliases: [How to Read a Paper, Three-Pass Method, Literature Review]
---
> **Why it matters.** Thousands of machine learning papers appear every month, and a researcher builds on a few dozen of them at a time. Reading each one front to back is too slow, and believing every abstract is costly: a method chosen because of a 0.3-point gain without error bars can waste months. Reading well means deciding quickly which papers deserve time, extracting what a paper actually shows (as opposed to what it claims), checking the evidence in its tables, and turning the important ones into code that reproduces their numbers.

**Builds on:** [[Experiments and Statistics]] · [[Train, Validation and Test Sets]] · [[Evaluation Metrics]] · [[Hyperparameter Tuning]]<br>**Leads to:** [[Debugging Training]] · [[Containers and Docker]] · [[Data Quality]] · [[Distribution Shift]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## The anatomy of an ML paper

Most machine learning papers follow the same plan, and each part answers a different question. Knowing the plan tells you where to look.

- **Title and abstract**: the claim in one paragraph. What problem, what method, how much better, on what.
- **Introduction**: why the problem matters, what is missing in earlier work, and, usually at the end, a bulleted list of **contributions**. That list is the paper's own statement of what it should be judged on.
- **Related work**: how the paper positions itself. Sometimes it comes right after the introduction, sometimes before the conclusion.
- **Method**: the model, the loss, the algorithm, with the main equations and usually one overview figure. The notation is defined here, often in a single sentence that is easy to miss.
- **Experiments**: datasets and splits, baselines, metrics, training details, the main results table, then **ablations** (the method with one part removed at a time) and analysis.
- **Limitations and conclusion**: what the method does not do. Many venues now require a limitations section and a checklist on reproducibility and compute.
- **References**, then the **appendix** (supplementary material): hyperparameters, extra results, proofs, dataset details. In practice the appendix is where a reproduction succeeds or fails.

The order of writing is not the order of reading. You read the parts that carry the claim first, and the parts that carry the details only if the claim survives.

## The three-pass method

S. Keshav's two-page note "How to Read a Paper" (2007) proposes reading a paper in up to three passes, each deeper than the last, and stopping as soon as you know enough. Figure 1 summarizes what each pass reads.

<figure class="nb-fig">
<svg viewBox="0 0 640 340" width="640" role="img" aria-label="Which parts of a paper each of the three passes reads, from title and abstract to appendix">
<text class="tb" x="20" y="24">part of the paper</text>
<text class="tb tc" x="330" y="24">Pass 1</text>
<text class="tb tc" x="450" y="24">Pass 2</text>
<text class="tb tc" x="570" y="24">Pass 3</text>
<text class="ts tc" x="330" y="40">5–10 minutes</text>
<text class="ts tc" x="450" y="40">up to an hour</text>
<text class="ts tc" x="570" y="40">several hours</text>
<line class="ax" x1="20" y1="48" x2="630" y2="48"/>
<text class="t" x="20" y="66">Title, abstract</text>
<circle class="f1" cx="330" cy="62" r="5"/><circle class="f1" cx="450" cy="62" r="5"/><circle class="f1" cx="570" cy="62" r="5"/>
<line class="grid" x1="20" y1="74" x2="630" y2="74"/>
<text class="t" x="20" y="90">Introduction, contributions</text>
<circle class="f1" cx="330" cy="86" r="5"/><circle class="f1" cx="450" cy="86" r="5"/><circle class="f1" cx="570" cy="86" r="5"/>
<line class="grid" x1="20" y1="98" x2="630" y2="98"/>
<text class="t" x="20" y="114">Section headings</text>
<circle class="f1" cx="330" cy="110" r="5"/><circle class="f1" cx="450" cy="110" r="5"/><circle class="f1" cx="570" cy="110" r="5"/>
<line class="grid" x1="20" y1="122" x2="630" y2="122"/>
<text class="t" x="20" y="138">Method, main equations</text>
<circle class="f1" cx="450" cy="134" r="5"/><circle class="f1" cx="570" cy="134" r="5"/>
<line class="grid" x1="20" y1="146" x2="630" y2="146"/>
<text class="t" x="20" y="162">Figures and tables</text>
<circle class="c1" cx="330" cy="158" r="5"/><circle class="f1" cx="450" cy="158" r="5"/><circle class="f1" cx="570" cy="158" r="5"/>
<line class="grid" x1="20" y1="170" x2="630" y2="170"/>
<text class="t" x="20" y="186">Experiments, ablations</text>
<circle class="f1" cx="450" cy="182" r="5"/><circle class="f1" cx="570" cy="182" r="5"/>
<line class="grid" x1="20" y1="194" x2="630" y2="194"/>
<text class="t" x="20" y="210">Proofs, derivations</text>
<circle class="f1" cx="570" cy="206" r="5"/>
<line class="grid" x1="20" y1="218" x2="630" y2="218"/>
<text class="t" x="20" y="234">Conclusion, limitations</text>
<circle class="f1" cx="330" cy="230" r="5"/><circle class="f1" cx="450" cy="230" r="5"/><circle class="f1" cx="570" cy="230" r="5"/>
<line class="grid" x1="20" y1="242" x2="630" y2="242"/>
<text class="t" x="20" y="258">References</text>
<circle class="c1" cx="330" cy="254" r="5"/><circle class="c1" cx="450" cy="254" r="5"/><circle class="f1" cx="570" cy="254" r="5"/>
<line class="grid" x1="20" y1="266" x2="630" y2="266"/>
<text class="t" x="20" y="282">Appendix</text>
<circle class="c1" cx="450" cy="278" r="5"/><circle class="f1" cx="570" cy="278" r="5"/>
<line class="ax" x1="20" y1="292" x2="630" y2="292"/>
<text class="tb" x="20" y="310">you come out with</text>
<text class="ts tc" x="330" y="310">the five Cs</text>
<text class="ts tc" x="450" y="310">argument + evidence</text>
<text class="ts tc" x="570" y="310">every assumption tested</text>
<circle class="f1" cx="330" cy="330" r="5"/>
<text class="ts" x="340" y="334">read carefully</text>
<circle class="c1" cx="450" cy="330" r="5"/>
<text class="ts" x="460" y="334">glance</text>
</svg>
<figcaption>Figure 1. The three-pass method, after Keshav (2007). Each pass reads more of the paper with more care; an empty cell means "skip". Most papers stop after the first pass, a good share after the second, and only the few you will build on get the third.</figcaption>
</figure>

### First pass: five to ten minutes

Read the title, abstract and introduction carefully; read the section and subsection headings and nothing under them; read the conclusion; glance over the references and note which ones you already know. A look at the main figure and the main results table is a common addition for ML papers. At the end you should be able to answer Keshav's **five Cs**:

1. **Category**: what kind of paper is it? A new method, a benchmark or dataset, an analysis, a system, a survey?
2. **Context**: which other papers is it related to, and on which ideas does it build?
3. **Correctness**: do the assumptions look valid?
4. **Contributions**: what are the main contributions, in your own words?
5. **Clarity**: is it well written?

Then decide: stop here (most papers), read on now, or put it on a list. A first pass is also what you do to every paper in a literature search.

### Second pass: up to an hour

Read the whole paper with care but skip proofs and derivations. Write short notes in the margin: the key points, the questions, the terms you do not know. Spend real time on the figures and tables, which is where the evidence is (see [Reading figures and tables](#reading-figures-and-tables)). Mark the cited papers you need to read for background.

After the second pass you should be able to summarize the paper's argument, with its supporting evidence, to someone else. If parts stay unclear, the cause may be unfamiliar background, an unproven claim, or simply bad writing; decide which before you invest more time.

### Third pass: rebuild it

The third pass is for the papers you will build on, reimplement or review. Keshav describes it as virtually re-implementing the paper: start from the same assumptions, and rebuild the method and the main arguments yourself, then compare your version with theirs. Work through every equation (checking dimensions, see [Reading the math](#reading-the-math)), check each experimental choice, and ask what was not shown. Keshav's 2007 text estimates four to five hours for a beginner and about an hour for an experienced reader. His 2016 revision is less optimistic: many hours for a beginner, and more than an hour or two even for an experienced reader. For an ML paper with code, the third pass often continues into running that code.

## Reading figures and tables

The results table is the paper's evidence, and it repays a slow reading. Go through it with these questions:

- **Baselines.** Are they the current strongest methods, or older, weaker ones? Were they rerun under the same conditions (data, budget, tuning), or copied from other papers that used different splits, preprocessing or training lengths?
- **Variation.** Is there an error bar? If there is a ±, is it a standard deviation or a standard error, and over how many seeds? Without it you cannot tell a gain from seed noise; [[Experiments and Statistics]] shows that seed-to-seed spreads of several tenths of a point are common.
- **Compute and size.** How many parameters, how many GPU hours, how much training data? A method that is better *and* four times larger has not shown that the idea, rather than the scale, gives the gain.
- **Ablations.** Does removing each new component cost more than the noise? An ablation table where every row is within 0.2 points says the parts do not matter individually, whatever the text claims.
- **Datasets, splits and metrics.** Standard test split or a custom one? Which metric, computed how? Two papers can report "accuracy" on the same dataset with different preprocessing, resolutions or label sets ([[Evaluation Metrics]]).
- **Plots.** Read the axes before the curves: a y-axis that starts at 80 makes a 1-point gap look large; a log scale hides big differences; a curve with no shaded band is one run.

<figure class="nb-fig">
<svg viewBox="0 0 640 225" width="640" role="img" aria-label="An invented results table with four questions a reader should ask about it: where the baseline number comes from, what the plus-minus means, how compute compares, and whether the ablation gap exceeds the noise">
<line class="ax" x1="20" y1="24" x2="380" y2="24"/>
<text class="tb" x="28" y="42">Method</text>
<text class="tb tc" x="230" y="42">Acc. (%)</text>
<text class="tb tc" x="300" y="42">Params</text>
<text class="tb tc" x="355" y="42">GPU-h</text>
<line class="ax" x1="20" y1="50" x2="380" y2="50"/>
<text class="t" x="28" y="72">Baseline A [12]</text>
<text class="t tc" x="230" y="72">82.1</text>
<text class="t tc" x="300" y="72">25M</text>
<text class="t tc" x="355" y="72">40</text>
<text class="t" x="28" y="100">Baseline B (rerun)</text>
<text class="t tc" x="230" y="100">83.0 ± 0.4</text>
<text class="t tc" x="300" y="100">25M</text>
<text class="t tc" x="355" y="100">40</text>
<text class="tb" x="28" y="128">Ours</text>
<text class="tb tc" x="230" y="128">84.6 ± 0.2</text>
<text class="t tc" x="300" y="128">86M</text>
<text class="t tc" x="355" y="128">320</text>
<text class="t" x="28" y="156">Ours w/o module X</text>
<text class="t tc" x="230" y="156">84.4 ± 0.3</text>
<text class="t tc" x="300" y="156">80M</text>
<text class="t tc" x="355" y="156">300</text>
<line class="ax" x1="20" y1="168" x2="380" y2="168"/>
<text class="ts" x="28" y="188">Table 2. Test accuracy. Best in bold.</text>
<line class="cm" x1="252" y1="66" x2="404" y2="60"/>
<text class="ts" x="410" y="58">copied from [12]: same split,</text>
<text class="ts" x="410" y="72">same tuning budget?</text>
<line class="cm" x1="268" y1="96" x2="404" y2="106"/>
<text class="ts" x="410" y="104">± what? std or std. error,</text>
<text class="ts" x="410" y="118">over how many seeds?</text>
<line class="cm" x1="378" y1="124" x2="404" y2="148"/>
<text class="ts" x="410" y="150">3.4× params, 8× compute:</text>
<text class="ts" x="410" y="164">compare at equal budget</text>
<line class="cm" x1="268" y1="156" x2="404" y2="192"/>
<text class="ts" x="410" y="196">ablation: −0.2 without X,</text>
<text class="ts" x="410" y="210">inside the seed noise</text>
</svg>
<figcaption>Figure 2. Questions to ask of a results table, on an invented example. The method is 1.6 points above the rerun baseline, with error bars that make that gap convincing, but it also uses 3.4 times the parameters and 8 times the compute; and the ablation that removes its new module changes the score by no more than the spread between seeds, so the table does not show that the module matters.</figcaption>
</figure>

## Red flags

None of these proves a paper wrong, but each lowers how much a claim should move you:

- **No variance reported.** A single number per method, gains of a few tenths of a point, and no word on seeds. Henderson et al. (2018) showed in deep reinforcement learning that two groups of five seeds of the *same* algorithm can produce learning curves that look like two different methods.
- **Tuned method, untuned baselines.** The new method gets a hyperparameter search; the baselines run with defaults or with numbers copied from older papers. Melis et al. (2018) found that a carefully tuned standard LSTM beat several newer language-model architectures, and Lucic et al. (2018) found that, given the same tuning budget, none of the GAN variants they tested consistently beat the original non-saturating GAN. See [[Hyperparameter Tuning]].
- **Tuning on the test set.** Choices (the checkpoint, the threshold, the hyperparameters) made by looking at test scores, or a test set reused across many experiments. The reported number is then an optimistic, selected maximum ([[Train, Validation and Test Sets]] works out how optimistic). Watch for papers without a validation split, or with "best epoch" results.
- **Cherry-picked examples.** Qualitative figures (generated images, attention maps, sample answers) show the best cases. Look for random or failure examples, usually in the appendix; if there are none, assume the shown ones are the best.
- **Gains from unstated sources.** A new architecture also brings a longer schedule, more augmentation or more data. Lipton and Steinhardt (2018) call this a failure to identify the sources of empirical gains; good ablations are the defence.
- **Claims wider than the evidence.** "Robust", "general", "understands" backed by one dataset, or one model size.

## Reading the math

Equations look dense because every symbol carries several facts at once: its type, its shape, what it depends on. Read them slowly, one symbol at a time, and write the facts down:

1. **List every symbol** with what it is: scalar, vector, matrix, set, function, distribution. Look for the sentence that defines it; papers often define notation once, in the method section or a notation paragraph.
2. **Write the shape** of every vector and matrix, with letters: $$n$$ for the number of tokens or examples, $$d$$ for a feature dimension, $$k$$ for classes.
3. **Check every operation** against the shapes. A product $$AB$$ needs the inner sizes to agree; a sum over $$i$$ removes the index $$i$$; a function applied "row-wise" keeps the shape.
4. **Find the index conventions.** Subscripts are usually positions or components, superscripts in brackets ($$x^{(i)}$$) are examples, bold lowercase is a vector and uppercase a matrix ([[Vectors]], [[Matrices]]); $$\odot$$ is the elementwise product. Conventions vary, so trust the paper's definitions over habits.
5. **Plug in small numbers** and, when it matters, write the equation as code with shape assertions.

**By hand.** Scaled dot-product [[Attention]]:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V .
$$

The paper says $$Q = X W_Q$$, $$K = X W_K$$, $$V = X W_V$$, where $$X$$ holds one row per token.

1. $$X \in \mathbb{R}^{n \times d}$$: $$n$$ tokens, each a $$d$$-dimensional vector.
2. $$W_Q, W_K \in \mathbb{R}^{d \times d_k}$$ and $$W_V \in \mathbb{R}^{d \times d_v}$$, so $$Q, K \in \mathbb{R}^{n \times d_k}$$ and $$V \in \mathbb{R}^{n \times d_v}$$.
3. $$K^\top \in \mathbb{R}^{d_k \times n}$$, so $$Q K^\top \in \mathbb{R}^{n \times n}$$: one score for every pair (query token, key token).
4. $$\sqrt{d_k}$$ is a scalar; dividing keeps the shape.
5. The softmax is applied to each row separately ([[Softmax]]): row $$i$$ becomes $$n$$ positive weights that sum to 1, saying how much token $$i$$ attends to each token.
6. $$(n \times n)(n \times d_v) = n \times d_v$$: row $$i$$ of the output is a weighted average of the rows of $$V$$.

With $$n = 6$$, $$d = 16$$ and $$d_k = d_v = 8$$: $$Q$$, $$K$$ and $$V$$ are $$6 \times 8$$, the score matrix is $$6 \times 6$$, and the output is $$6 \times 8$$. Each step now says something you can check, and a wrong guess (softmax over columns instead of rows, say) would show up as weights that do not sum to 1 along the row.

## Reproducing a result

For a paper you will build on, reproduce its main number before you change anything. If your version of the baseline is 2 points below the paper's, every later comparison inherits that gap. Work in steps of increasing cost:

1. **Find the code.** The abstract or a footnote usually links it; otherwise search the title on GitHub. Look for a tag or release that matches the paper version.
2. **Evaluate the released checkpoint** with the released evaluation script. If this does not give the table's number, the problem is in data, preprocessing or the metric, not in training, and it is the cheapest problem to find.
3. **Retrain with the released config**, first on a small scale to check that the loss curve looks like theirs, then at full scale with a few seeds.
4. **Compare** your mean and spread with the paper's number. A result inside the seed spread is a successful reproduction ([[Experiments and Statistics]]).
5. **Pin the environment** (package versions, CUDA, the image; see [[CUDA, Drivers and Python Environments]] and [[Containers and Docker]]) so you can rerun it later.

### The gap between paper and repo

The paper and its repository often disagree, and the repository is usually what produced the numbers. Typical differences:

- **Defaults** in the code differ from the hyperparameters in the paper, or the paper's appendix lists values for a different dataset.
- **Unmentioned tricks**: an exponential moving average of the weights, gradient clipping, a learning-rate warmup, label smoothing, test-time augmentation, a different input resolution.
- **Evaluation details**: a different metric implementation, tokenization or post-processing; evaluation on the validation split; a checkpoint chosen by test score.
- **Scale**: a different number of GPUs changes the global batch size, which is the batch on each GPU times the number of GPUs. With 32 examples per GPU, 8 GPUs give a batch of 256 and 2 GPUs only 64. A learning rate tuned for 256 may then be wrong for your run.
- **Software**: library versions change defaults, numerics and sometimes results.

Read the repository's issues before you start: someone has often already asked why the number does not match. When you cannot close a gap, report your number next to the paper's and say what you changed. If something is truly unclear, the authors are usually happy to answer a precise question.

## Finding papers

- **arXiv** hosts most ML preprints, sorted into categories such as cs.LG (machine learning), cs.CV, cs.CL and stat.ML, with new listings every weekday. Preprints are not peer-reviewed; check the version history and whether the paper was later published at a venue.
- **Semantic Scholar** and **Google Scholar** show who cites a paper and let you set alerts. Semantic Scholar also marks the citations that build on a paper substantially rather than only mention it.
- **OpenReview** publishes the reviews, author responses and decisions of venues such as ICLR. Reading the reviews of a paper is an excellent way to see its weak points through an expert's eyes.
- **Papers with Code**, which from 2018 linked papers to their code and to benchmark leaderboards, was shut down by Meta in 2025, and its address now leads to Hugging Face's paper pages. Its leaderboards also carried a lesson: numbers listed side by side were often obtained with different extra data, pretraining or compute.
- **Following citations** is the most reliable method. Go backwards through a paper's references to the work it builds on, and forwards through "cited by" to the work that built on it.

For a new area, Keshav's advice is to find three to five recent, well-cited papers, give each a first pass, and read their related-work sections. The papers and authors that several of them cite are the key ones, and the venues where those appear are the ones to scan for more. A recent survey, if one exists, gives a map of the area in one read.

## Keeping notes

A paper you read without writing anything down is mostly forgotten within weeks. A short note per paper, in one searchable place (a folder of text files, a reference manager, a wiki), makes reading cumulative. A template that works for most papers:

- **Reference**: authors, title, venue, year, links to the paper and the code.
- **In one sentence**: what the paper does and what it claims, in your words.
- **Problem**: what is being solved, and why earlier methods fall short.
- **Method**: three to five lines, with the key equation and the shapes of its symbols.
- **Evidence**: the main number, with the dataset, the baseline it beats, the seeds and the compute.
- **Doubts**: what is not shown, which red flags you noticed.
- **For me**: what you would reuse, what you would test, open questions.

Write the note right after the second pass, while the paper is fresh. The "Doubts" line is the most valuable one later, when you are deciding whether to trust the paper with weeks of your own work.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">You have 20 papers from a search and one afternoon. How do you spend it?</summary>

A first pass on all 20 (five to ten minutes each, about two to three hours in all), answering the five Cs and noting which ones matter for your question. A second pass on the two or three most relevant. A third pass only later, for the one you will build on.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A paper reports 85.4 for its method against 85.1 for a baseline taken from another paper, with no error bars. What would you want to know before believing the gain?</summary>

How large the seed-to-seed spread is (and how many seeds were run), whether the baseline was run on the same split with the same preprocessing and tuning budget, and how the method's compute and size compare. A 0.3-point gap is smaller than typical seed variation, so without that information the table shows no gain.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In $$\operatorname{softmax}(Q K^\top / \sqrt{d_k})\, V$$ with 10 tokens, $$d_k = 64$$ and $$d_v = 32$$, what are the shapes of the score matrix and the output?</summary>

$$Q, K \in \mathbb{R}^{10 \times 64}$$ give scores $$Q K^\top \in \mathbb{R}^{10 \times 10}$$; with $$V \in \mathbb{R}^{10 \times 32}$$ the output is $$10 \times 32$$ (see [Reading the math](#reading-the-math)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You run the authors' released checkpoint with their evaluation script and get 2 points less than the paper. Is it worth retraining the model?</summary>

Not yet. Training is not involved in this number, so the gap must come from the data (version, preprocessing, split), the evaluation code or the environment. Find it first; it would also affect every model you train.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An ablation table shows the full method at 84.6 ± 0.2 and the method without component X at 84.4 ± 0.3 (standard deviations over 3 seeds). What does it say about X?</summary>

Little. The difference, 0.2, is no larger than the seed spread, so the table cannot tell whether X helps. More seeds, a paired comparison over the same seeds, or a setting where X should matter more would be needed to support the claim that X is important.

</details>

## Learn more

- [S. Keshav, How to Read a Paper](http://ccr.sigcomm.org/online/files/p83-keshavA.pdf): the two-page original of the three-pass method and of the literature-survey procedure, ACM SIGCOMM Computer Communication Review, 2007. The author's [2016 revision](https://svr-sk818-web.cl.cam.ac.uk/keshav/papers/07/paper-reading.pdf) gives longer time estimates and asks for highly cited papers in the survey step.
- [Lipton and Steinhardt, Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341): four patterns to watch for when reading, from unexplained gains to "mathiness".
- [Henderson et al., Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560): how seeds, implementations and reporting choices change conclusions.
- [Melis, Dyer and Blunsom, On the State of the Art of Evaluation in Neural Language Models](https://arxiv.org/abs/1707.05589): a tuned baseline against newer architectures, a model of fair comparison.
- [Pineau et al., Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206): the NeurIPS 2019 reproducibility program and its checklist, a good list of what a paper should report.
