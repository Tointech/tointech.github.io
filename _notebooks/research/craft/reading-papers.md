---
title: Reading Papers
updated: 2027-01-02
subcategory: craft
order: 1
tags: [experiments, papers]
aliases: [How to Read a Paper, Three-Pass Method, Literature Review]
---
> **Why it matters.** Thousands of machine learning papers appear every month, and a researcher builds on a few dozen of them at a time. Reading each one front to back is too slow, and believing every abstract is costly: a method chosen because its accuracy was 0.3 percentage points higher, with no sign of how much the score changes from run to run, can waste months. Reading well means deciding quickly which papers deserve time, extracting what a paper actually shows (as opposed to what it claims), checking the evidence in its tables, and turning the important ones into code that reproduces their numbers.

**Builds on:** [[Experiments and Statistics]] · [[Train, Validation and Test Sets]] · [[Evaluation Metrics]] · [[Hyperparameter Tuning]]<br>**Leads to:** [[Debugging Training]] · [[Containers and Docker]] · [[Data Quality]] · [[Distribution Shift]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## The anatomy of an ML paper

Most machine learning papers follow the same plan, and each part answers a different question. Knowing the plan tells you where to look.

- **Title and abstract**: the claim in one paragraph. What problem, what method, how much better, on what.
- **Introduction**: why the problem matters, what is missing in earlier work, and, usually at the end, a bulleted list of **contributions**. That list is the paper's own statement of what it should be judged on.
- **Related work**: how the paper positions itself. Sometimes it comes right after the introduction, sometimes before the conclusion.
- **Method**: the model, the loss, the algorithm, with the main equations and usually one overview figure. The notation is defined here, often in a single sentence that is easy to miss.
- **Experiments**: the datasets and how they are split into training, validation and test data; the **baselines** (the existing methods it is compared with); the metrics (the scores used, such as accuracy); the training details; the main results table; then **ablations** (the method with one part removed at a time) and analysis.
- **Limitations and conclusion**: what the method does not do. Many venues (the conferences and journals that publish papers) now require a limitations section and a checklist. The checklist asks, for example, whether others could repeat the experiments and how much computing time they took.
- **References**, then the **appendix** (supplementary material): hyperparameters, extra results, proofs, dataset details. If you want to repeat the experiments yourself, you need the appendix most, because a single missing setting can change the result.

You do not have to read these parts in the order they are printed. Read the parts that state the claim first: title, abstract, introduction and conclusion. Read the details, such as the method and the appendix, only if the claim still looks relevant and believable after that.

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
<figcaption>Figure 1. The three-pass method, after Keshav (2007). Each pass reads more of the paper with more care; an empty cell means "skip". For most papers you stop after the first pass, for some after the second, and only the few papers you will build on get the third.</figcaption>
</figure>

### First pass: five to ten minutes

Read the title, abstract and introduction carefully; read the section and subsection headings and nothing under them; read the conclusion; glance over the references and note which ones you already know. A look at the main figure and the main results table is a common addition for ML papers. At the end you should be able to answer Keshav's **five Cs**:

1. **Category**: what kind of paper is it? A new method, a benchmark (a shared task with data and a score) or dataset, an analysis, a system, or a survey (an overview of other papers)?
2. **Context**: which other papers is it related to, and on which ideas does it build?
3. **Correctness**: does what the paper takes for granted look true? A method may assume, for example, that every training label is right.
4. **Contributions**: what are the main contributions, in your own words?
5. **Clarity**: is it well written?

Then decide: stop here (most papers), read on now, or put the paper on a list to read later. When you search the literature on a topic, give every paper you find a first pass and nothing more until you have seen them all.

### Second pass: up to an hour

Read the whole paper with care but skip proofs and derivations. Write short notes in the margin: the key points, the questions, the terms you do not know. Spend real time on the figures and tables, which is where the evidence is (see [Reading figures and tables](#reading-figures-and-tables)). Mark the cited papers you need to read for background.

After the second pass you should be able to summarize the paper's argument, with its supporting evidence, to someone else. If parts stay unclear, the cause may be unfamiliar background, an unproven claim, or bad writing. Decide which it is before you invest more time, because each needs something different: a textbook or an earlier paper for the background, more doubt for the unproven claim, and a look at the code or another paper for the bad writing.

### Third pass: rebuild it

The third pass is for the papers you will build on, reimplement or review. Keshav describes it as virtually re-implementing the paper, that is, redoing the work in your head or on paper: start from the same assumptions, and rebuild the method and the main arguments yourself, then compare your version with theirs. Work through every equation (checking that the sizes of its vectors and matrices fit together, see [Reading the math](#reading-the-math)), check each experimental choice, and ask what was not shown. Keshav's 2007 text estimates four to five hours for a beginner and about an hour for an experienced reader. His 2016 revision is less optimistic: many hours for a beginner, and more than an hour or two even for an experienced reader. For an ML paper with code, the third pass often continues into running that code.

## Reading figures and tables

The results table holds most of the paper's evidence, so read it slowly. In this section scores are accuracies in percent, and "a point" is one percentage point: going from 83.0% to 84.0% is a gain of 1 point. Go through the table with these questions:

- **Baselines.** Are they the current strongest methods, or older, weaker ones? Were they rerun under the same conditions (the same data, the same training time, the same effort spent on choosing settings such as the learning rate)? Or were their numbers copied from other papers, which may have split or prepared the data differently or trained for longer?
- **Variation.** Training the same model twice gives two different scores, because the starting weights and the order of the data are random. The **seed** is the number that fixes this randomness, so "3 seeds" means three runs that differ only by chance. Does the table show how much the runs differ, for example as 83.0 ± 0.4? If so, what is the ±? A standard deviation says how far single runs typically lie from their mean. A standard error says how uncertain the mean itself is, and it is smaller: the standard deviation divided by the square root of the number of runs, so half of it for 4 runs. With no ± at all you cannot tell a gain from seed noise, the differences that come from chance alone. [[Experiments and Statistics]] shows that seed-to-seed spreads of several tenths of a point are common.
- **Compute and size.** How many parameters (learned numbers) does the model have, how many GPU hours did it take (one GPU hour is one GPU running for one hour), and how much training data? Larger models trained for longer tend to score higher whatever the idea behind them. So a method that is better *and* four times larger has not shown that the gain comes from the idea and not from the size.
- **Ablations.** When a new component is removed, does the score drop by more than the spread between seeds? Suppose that spread is 0.3 points and every row of the ablation table is within 0.2 points of the full method. Then the table gives no evidence that any single part matters, whatever the text claims.
- **Datasets, splits and metrics.** Was the score measured on the dataset's official test set or on one the authors made themselves? Which metric is it, and how is it computed? Two papers can both report "accuracy" on the same dataset and still not be comparable, because one used larger images or merged some of the classes ([[Evaluation Metrics]]).
- **Plots.** Read the axes before the curves: if the y-axis runs only from 80 to 85, a 1-point gap fills a fifth of its height. On a log scale equal distances mean equal ratios, so the step from 100 to 200 looks no larger than the step from 1 to 2. A curve is often drawn with a shaded band that shows the spread over several runs. If there is no band and the caption does not say how many runs were averaged, assume it is one run.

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
<figcaption>Figure 2. Questions to ask of a results table, on an invented example. "Acc." is accuracy, "Params" the number of parameters in millions (M), "GPU-h" the GPU hours, [12] a cited paper, and "w/o" means "without". The new method ("Ours") is 84.6 − 83.0 = 1.6 points above the rerun baseline. That is several times the ± values of 0.2 and 0.4, so the gap is unlikely to be chance. But the method also uses 86 / 25 ≈ 3.4 times the parameters and 320 / 40 = 8 times the GPU hours. Removing its new module X lowers the score by only 84.6 − 84.4 = 0.2 points, no more than the ± values of those two rows, so the table does not show that the module matters.</figcaption>
</figure>

## Red flags

None of these proves a paper wrong, but each is a reason to trust its claim less:

- **No variance reported.** A single number per method, gains of a few tenths of a point, and no word on seeds. Henderson et al. (2018) showed this in deep reinforcement learning, where a neural network learns by trial and error. They ran the *same* algorithm with ten seeds and averaged them in two groups of five. The two average learning curves (score against training time) looked like two different methods.
- **Tuned method, untuned baselines.** The authors try many settings (hyperparameters, such as the learning rate) for the new method and keep the best. The baselines run with default settings, or their numbers are copied from older papers. Part of the gain is then only the extra search. Melis et al. (2018) carefully tuned a standard LSTM, an older network that reads text one token at a time, and it beat several newer language-model architectures. Lucic et al. (2018) compared GANs, models that learn to generate images by trying to fool a second network. When every variant got the same tuning budget (the same number of settings tried), none of those they tested consistently beat the "non-saturating" GAN from the original 2014 paper. See [[Hyperparameter Tuning]].
- **Tuning on the test set.** The authors look at test scores to choose something: the hyperparameters, the **checkpoint** (the saved weights from one moment of training), or the threshold above which a prediction counts as "yes". The same happens when one test set is reused across many experiments. If you try 20 versions and report the highest test score, part of that score is luck, and on new data it will usually be lower ([[Train, Validation and Test Sets]] works out by how much). Watch for papers that mention no validation set, or that report the "best epoch", the pass over the training data after which the test score happened to be highest.
- **Cherry-picked examples.** Figures that show single examples instead of scores (generated images, sample answers, maps of where the model "looks" in an image) usually show cases the authors picked because they look good. Look for random or failure examples, usually in the appendix; if there are none, assume the shown ones are the best.
- **Gains from unstated sources.** A paper presents a new architecture, but the new model was also trained for longer, on more data, or with more **augmentation** (randomly changed copies of the training examples, such as flipped images). Any of these could explain the higher score. Lipton and Steinhardt (2018) call this a failure to identify the sources of empirical gains. A good ablation answers the question: it gives the old architecture the same longer training and data, and shows what is left of the gain.
- **Claims wider than the evidence.** The paper calls its method "robust" or "general", or says the model "understands" something, but tested it on one dataset or with one model size. The evidence then covers only that dataset or that size.

## Reading the math

Equations look dense because every symbol carries several facts at once: what kind of object it is, its shape (how many rows and columns), and what it depends on. Read them slowly, one symbol at a time, and write the facts down:

1. **List every symbol** with what it is: a scalar (a single number), a vector, a matrix, a set, a function or a probability distribution. Look for the sentence that defines it; papers often define notation once, in the method section or a notation paragraph.
2. **Write the shape** of every vector and matrix, with letters. Common choices are $$n$$ for the number of examples or tokens (pieces of text, about a word each), $$d$$ for the number of entries in each vector, and $$k$$ for the number of classes.
3. **Check every operation** against the shapes. In a product $$AB$$ the number of columns of $$A$$ must equal the number of rows of $$B$$: a $$2 \times 3$$ matrix times a $$3 \times 5$$ matrix gives a $$2 \times 5$$ matrix. A sum over $$i$$, such as $$\sum_i A_{ij}$$, adds up the rows, so the result no longer depends on $$i$$: one number is left for each column $$j$$. Some functions turn each row into a new row of the same length, and then the shape stays the same.
4. **Find out what the indices mean.** A subscript usually picks an entry: $$x_2$$ is the second entry of $$\mathbf{x}$$. A superscript in brackets usually picks an example: $$\mathbf{x}^{(2)}$$ is the second training example, not a square. Bold lowercase letters are usually vectors and uppercase letters matrices ([[Vectors]], [[Matrices]]). The sign $$\odot$$ means multiplying entry by entry: $$(1, 2) \odot (3, 4) = (3, 8)$$. Not every paper follows these habits, so go by its own definitions.
5. **Put in small numbers** and compute the result by hand. If you will use the equation yourself, write it as code, with a check after each step that the result has the shape you expect.

**By hand.** Take the equation of [[Attention]], the step in a Transformer where each token collects information from the other tokens:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V .
$$

The text around it says that $$Q = X W_Q$$ (the "queries"), $$K = X W_K$$ (the "keys") and $$V = X W_V$$ (the "values"). Here $$X$$ holds one row per token, and $$W_Q$$, $$W_K$$ and $$W_V$$ are matrices of learned weights. $$d_k$$ is the length of one query or key, and $$d_v$$ the length of one value. Now write down the shapes, where $$\mathbb{R}^{n \times d}$$ means "a matrix of real numbers with $$n$$ rows and $$d$$ columns":

1. $$X \in \mathbb{R}^{n \times d}$$: $$n$$ tokens, each a $$d$$-dimensional vector.
2. $$W_Q, W_K \in \mathbb{R}^{d \times d_k}$$ and $$W_V \in \mathbb{R}^{d \times d_v}$$, so $$Q, K \in \mathbb{R}^{n \times d_k}$$ and $$V \in \mathbb{R}^{n \times d_v}$$.
3. $$K^\top$$ is $$K$$ with rows and columns swapped, $$K^\top \in \mathbb{R}^{d_k \times n}$$, so $$Q K^\top \in \mathbb{R}^{n \times n}$$: one score for every pair (query token, key token).
4. $$\sqrt{d_k}$$ is a single number. Every score is divided by it, so the shape stays $$n \times n$$.
5. The [[Softmax]] turns a list of numbers into positive weights that sum to 1. It is applied to each row separately, so row $$i$$ becomes $$n$$ weights that say how much token $$i$$ takes from each token.
6. The $$n \times n$$ weights times $$V$$, which is $$n \times d_v$$, give an output of shape $$n \times d_v$$. Row $$i$$ of the output is a weighted average of the rows of $$V$$.

Now put in numbers of your own choice, say a sentence of $$n = 6$$ tokens with $$d = 16$$ and $$d_k = d_v = 8$$. $$X$$ is $$6 \times 16$$ and $$W_Q$$ is $$16 \times 8$$, so $$Q$$ is $$6 \times 8$$, and so are $$K$$ and $$V$$. The score matrix is $$(6 \times 8)(8 \times 6) = 6 \times 6$$, and the output is $$(6 \times 6)(6 \times 8) = 6 \times 8$$. You can check each of these in code. Checking shapes does not find every mistake: a softmax over the columns instead of the rows also gives a $$6 \times 6$$ matrix. That mistake shows in the values, because the weights in a row then no longer sum to 1.

## Reproducing a result

For a paper you will build on, reproduce its main number before you change anything. Suppose the paper reports 83 and your copy of the method reaches 81. If you then add your idea and get 82.5, it looks like a gain of 1.5 points, but you are still below the original method. You may only have repaired part of a mistake in your copy. Work in steps of increasing cost:

1. **Find the code.** The abstract or a footnote usually links it; otherwise search the title on GitHub. Look for a tag or release that matches the paper version.
2. **Evaluate the released checkpoint** (the authors' trained weights) with the released evaluation script. Nothing is trained in this step. So if it does not give the table's number, the problem is in the data, its preparation, the metric or the installed software. It is also the cheapest step to repeat while you look for the cause, since no training is needed.
3. **Retrain with the released config** (the file that lists the training settings). First do a short run and check that the loss falls in the same way as in their training logs or plots, if they give any. Then train at full length with a few seeds.
4. **Compare** your mean and spread with the paper's number. If your runs give 83.0 ± 0.4 and the paper reports 83.3, the difference of 0.3 is inside the spread between seeds, and the reproduction succeeded. If the paper reports 85.0, something is still different ([[Experiments and Statistics]]).
5. **Pin the environment**, which means writing down the exact version of everything installed: the Python packages, CUDA (the software that lets programs use the GPU) and the container image if you use one (a file that holds the whole installed system; see [[CUDA, Drivers and Python Environments]] and [[Containers and Docker]]) so you can rerun it later.

### The gap between paper and repo

The paper and its repository (the published code) often disagree. When they do, the code is usually the better guide, because the numbers were produced by running it. Typical differences:

- **Defaults** in the code differ from the hyperparameters in the paper, or the paper's appendix lists values for a different dataset.
- **Steps the paper does not mention**, for example:
  - a moving average of the weights over the last training steps, used in place of the final weights;
  - gradient clipping, which shrinks a gradient that is too long;
  - warmup, which starts with a tiny learning rate and raises it over the first steps;
  - label smoothing, which trains towards a probability such as 0.9 for the right class instead of 1;
  - test-time augmentation, which averages the predictions for several changed copies of each test image;
  - input images of another size than the paper states.
- **Evaluation details**: the code computes the metric in a slightly different way, splits text into tokens differently, or cleans up the model's answers before scoring them; it evaluates on the validation set instead of the test set; or it keeps the checkpoint with the best test score.
- **Scale**: a different number of GPUs changes the global batch size, the number of examples behind each update of the weights. It is the batch on each GPU times the number of GPUs. With 32 examples per GPU, 8 GPUs give a batch of 256 and 2 GPUs only 64. A learning rate tuned for 256 may then be wrong for your run.
- **Software**: a new version of a library can change a default setting or the way numbers are rounded, and with it sometimes the result.

Read the repository's issues before you start: someone has often already asked why the number does not match. When you cannot close a gap, report your number next to the paper's and say what you changed. If something is truly unclear, the authors are usually happy to answer a precise question.

## Finding papers

- **arXiv** hosts most ML preprints, papers that the authors put online themselves. They are sorted into categories such as cs.LG (machine learning), cs.CV (computer vision), cs.CL (language) and stat.ML (machine learning in statistics), with new listings every weekday. No other researchers have to check a preprint before it appears. So look at its version history, which shows whether it was corrected later, and at whether a conference or journal accepted it.
- **Semantic Scholar** and **Google Scholar** show who cites a paper and can email you when a new paper cites it. Semantic Scholar also marks the citations that build on a paper substantially rather than only mention it.
- **OpenReview** publishes the reviews, author responses and decisions of venues such as ICLR, one of the large yearly ML conferences. In the reviews you can read which weak points other researchers found in a paper and what the authors answered.
- **Papers with Code**, which from 2018 linked papers to their code and to leaderboards (tables that rank methods by their score on one benchmark), was shut down by Meta in 2025. Its address now leads to Hugging Face's paper pages. Be careful with any leaderboard of this kind: numbers that stand side by side were often obtained with different amounts of extra training data or computing time.
- **Following citations** also finds papers that a keyword search misses because they use other words for the same idea. Go backwards through a paper's references to the work it builds on, and forwards through "cited by" to the work that built on it.

For a new area, Keshav's advice is to find three to five recent, well-cited papers, give each a first pass, and read their related-work sections. The papers and authors that several of them cite are the key ones. Look through recent issues of the conferences where those authors publish to find more. If a recent survey exists, start with it, because it has already sorted the papers of the area into groups.

## Keeping notes

A paper you read without writing anything down is mostly forgotten within weeks. A short note per paper, in one searchable place (a folder of text files, a reference manager, a wiki), means you can look up what you learned instead of reading the paper again. A template that works for most papers:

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

A first pass on all 20, answering the five Cs and noting which ones matter for your question. At five to ten minutes each, that is 20 × 5 = 100 to 20 × 10 = 200 minutes, about two to three hours. Spend what is left of the afternoon on a second pass through the most relevant paper, which takes up to an hour, and do the next one or two on another day. A third pass only later, for the one you will build on.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A paper reports 85.4 for its method against 85.1 for a baseline taken from another paper, with no error bars. What would you want to know before believing the gain?</summary>

Three things. How much does the score change from seed to seed, and how many seeds were run? Was the baseline tested on the same data, prepared in the same way, and tuned with as much effort? How do the two models compare in size and training time? The gap is only 85.4 − 85.1 = 0.3 points, and seeds alone often shift a score by several tenths of a point. Without that information the table does not show a real gain.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In $$\operatorname{softmax}(Q K^\top / \sqrt{d_k})\, V$$ with 10 tokens, $$d_k = 64$$ and $$d_v = 32$$, what are the shapes of the score matrix and the output?</summary>

$$Q$$ and $$K$$ have one row per token and $$d_k = 64$$ columns, so both are $$10 \times 64$$. The score matrix $$Q K^\top$$ is $$(10 \times 64)(64 \times 10) = 10 \times 10$$. $$V$$ is $$10 \times 32$$, so the output is $$(10 \times 10)(10 \times 32) = 10 \times 32$$ (see [Reading the math](#reading-the-math)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You run the authors' released checkpoint with their evaluation script and get 2 points less than the paper. Is it worth retraining the model?</summary>

Not yet. You used the authors' trained weights, so your own training cannot have caused the gap. It must come from the data (another version, another preparation, another test set), the evaluation code, the installed software, or a released checkpoint that is not the one behind the paper's table. Find the cause first, because a fault in the data or the evaluation would also lower the score of every model you train.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An ablation table shows the full method at 84.6 ± 0.2 and the method without component X at 84.4 ± 0.3 (standard deviations over 3 seeds). What does it say about X?</summary>

Little. The difference is 84.6 − 84.4 = 0.2, no larger than the standard deviations of 0.2 and 0.3, so chance alone could produce it. To support the claim that X matters, the authors could run more seeds. They could run both versions with the same seeds and look at the difference seed by seed (a paired comparison). Or they could test on a task where X should help more.

</details>

## Learn more

- [S. Keshav, How to Read a Paper](http://ccr.sigcomm.org/online/files/p83-keshavA.pdf): the two-page original of the three-pass method and of the literature-survey procedure, ACM SIGCOMM Computer Communication Review, 2007. The author's [2016 revision](https://svr-sk818-web.cl.cam.ac.uk/keshav/papers/07/paper-reading.pdf) gives longer time estimates and asks for highly cited papers in the survey step.
- [Lipton and Steinhardt, Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341): four patterns to watch for when reading, from unexplained gains to "mathiness", equations that impress the reader but explain nothing.
- [Henderson et al., Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560): how seeds, implementations and reporting choices change conclusions.
- [Melis, Dyer and Blunsom, On the State of the Art of Evaluation in Neural Language Models](https://arxiv.org/abs/1707.05589): an older network, carefully tuned, compared with newer ones under equal conditions.
- [Pineau et al., Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206): the NeurIPS 2019 reproducibility program and its checklist, a good list of what a paper should report.
