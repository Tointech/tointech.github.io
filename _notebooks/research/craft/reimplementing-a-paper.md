---
title: Reimplementing a Paper
updated: 2027-01-01
order: 4
tags: [research-craft, reproducibility, implementation]
aliases: [Replicating a Paper, Paper Replication]
---
> **Why it matters.** Rebuilding a published method is the surest way to understand it, and often the first step of a new project: your idea is only as good as the baseline you compare it with. It is also where weeks disappear, because a wrong implementation rarely crashes: it trains, and ends two points low. This note is about working in an order that makes those two points easy to find.

**Builds on:** [[Reading Papers]] · [[Debugging Training]] · [[Experiments and Statistics]]<br>**Leads to:** [[Experiment Tracking and Reproducibility]] · [[Writing a Paper]] · [[Organizing a Research Project]]
{: .nb-path}

## How often it works

There are two different jobs. In the first, you rerun the authors' code and check that it gives their number. In the second, you write the code yourself from the paper. The second is harder, and it tests more: whether the *description* of the method is enough to get the result.

[Raff (2019)](https://arxiv.org/abs/1909.06674) recorded his own attempts at the second job on 255 papers, without looking at any released code. He succeeded with 162 of them, or 63.5%. Three patterns are useful before you choose a paper:

- **Readability was the strongest predictor.** All 45 papers that he could implement after one reading were reproduced. Of the 75 that needed six or more readings, 14 were.
- **Stated hyperparameters helped**, and so did more tables per page. A table gives you an exact number to aim at; a plot does not.
- **Answers from authors went with success.** He wrote to the authors of 50 papers. When they replied, he succeeded 22 times out of 26; when they did not, once out of 24. This is a correlation, not proof: authors who reply may also write clearer papers.

This is one person's record, not a law. Failure is common, but it is rarely fraud: the reasons Raff recalls are ambiguous notation, missing steps and missing "minor" details.

## Choose one number

"Reproduce the paper" is too vague to finish. Choose **one number in one table**, and write down everything that defines it: the dataset and split, the model size, the metric, and the number of seeds.

Pick the *cheapest* experiment that still tests the paper's main claim. Papers put their largest model in the headline, but the same claim often appears in a smaller row of an appendix table. If the claim is "A beats B", your target is really two numbers and the gap between them, so you must run B as well.

Then check three things before you write code. Can you get the data? Can you pay for the training, several times over? Are there released weights or code to use as a reference? For a first project, prefer a paper that says yes to all three.

## Turn the paper into a specification

Read the paper again and list every decision that the code will need, from data cleaning to architecture, optimizer, training length and evaluation. For each, write the value and *where you found it*: main text, appendix, code, a cited paper, or **your guess**.

The guesses are the valuable part. When your result is wrong later, that list is where you look first.

GPT-2 is a good example of how long the list gets. The [paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford et al., 2019) describes the architecture and gives a batch size of 512. It says that the learning rate was tuned by hand, but not the value. It does not name the optimizer or say how long training ran, and the training data was never released. When Karpathy (2024) reproduced the smallest GPT-2, he took most of the training settings from the GPT-3 paper, because it was much more detailed.

Papers also contain plain mistakes, so check what you can with arithmetic. The GPT-2 paper gives the smallest model 117M parameters. Count them from the architecture, with width $$d = 768$$, 12 blocks, 50,257 tokens and 1,024 positions:

$$
\underbrace{50257\,d}_{38{,}597{,}376} + \underbrace{1024\,d}_{786{,}432} + 12 \times \underbrace{7{,}087{,}872}_{\text{one block}} + \underbrace{2d}_{1{,}536} = 124{,}439{,}808 .
$$

The four terms are the token embeddings, the position embeddings, the 12 blocks and the final layer norm. The total is 124M, not 117M. The authors' [repository](https://github.com/openai/gpt-2) confirms that the original counts "were wrong due to an error". Someone who trusted the paper would have hunted for a bug in correct code.

## Work in an order that isolates mistakes

The natural order is to write everything, train, and compare the final score. It is also the worst one: if the score is low, the cause may be anywhere, and each guess costs a full training run. Instead, climb a ladder (Figure 1). Each step adds one new thing that could be wrong, and you move up only when the current step matches.

<figure class="nb-fig">
<svg viewBox="0 0 680 262" width="680" role="img" aria-label="Five steps drawn as a ladder, from bottom to top: data and metric, released weights, forward pass, one training step, full training. Next to each step is the kind of mistake it can reveal.">
<rect class="fm" x="10" y="196" width="380" height="40" rx="4"/>
<rect class="fm" x="10" y="150" width="380" height="40" rx="4"/>
<rect class="fm" x="10" y="104" width="380" height="40" rx="4"/>
<rect class="fm" x="10" y="58" width="380" height="40" rx="4"/>
<rect class="fm" x="10" y="12" width="380" height="40" rx="4"/>
<text class="t" x="22" y="221">1. Data and metric</text><text class="ts" x="404" y="220">wrong split, cleaning or formula</text>
<text class="t" x="22" y="175">2. Evaluate the released weights</text><text class="ts" x="404" y="174">wrong preprocessing or scoring</text>
<text class="t" x="22" y="129">3. Forward pass, layer by layer</text><text class="ts" x="404" y="128">wrong architecture or weights</text>
<text class="t" x="22" y="83">4. One training step</text><text class="ts" x="404" y="82">wrong loss, gradient or optimizer</text>
<text class="t" x="22" y="37">5. Full training, several seeds</text><text class="ts" x="404" y="36">wrong schedule, data order, luck</text>
<text class="ts" x="22" y="256">start here: minutes per test; at the top, hours or days</text>
</svg>
<figcaption>Figure 1. An order of work (schematic). Climb from the bottom. On the right: the mistakes that each step can reveal, given that the steps below it already match. If there are no released weights, skip step 2 and check step 3 against whatever the paper gives.</figcaption>
</figure>

**Data and metric first.** Count the examples in each split, look at some of them, and compare with the numbers in the paper. Then test the metric on its own, without your model.

**Evaluate the released weights.** Put the authors' weights through *your* data loading and *your* metric. If you do not get the paper's number, training is not to blame, and you have learned that in minutes.

This step catches more than people expect, because "the same metric" often is not. GPT-2 124M scores 31.14% on the HellaSwag benchmark in one widely used evaluation program and 29.55% in [Karpathy's script](https://github.com/karpathy/build-nanogpt/blob/master/hellaswag.py): same weights, same questions, a different way of presenting the choices. Image metrics have the same problem. FID, a common score for generated images, should be near 0 when two image sets are almost the same. [Parmar et al. (2022)](https://arxiv.org/abs/2104.11222) compared a set of photographs with the same photographs saved as JPEG at quality 75, and got an FID of about 21. To a person, the images look the same.

The next two sections cover the upper steps.

## Compare layer by layer

If there is a reference model, your model with the same weights and the same input should give the same output. Do not settle for "the loss looks similar". Compare the internal values after every layer, starting at the input. The first layer that disagrees contains the bug.

Course assignments and libraries work this way. Stanford's CS224N project has students build GPT-2, then runs a script that compares their model with the Hugging Face version. Hugging Face's [guide for adding a model](https://huggingface.co/docs/transformers/add_new_model) tells contributors to check the embeddings first, then each layer in turn.

Here is a test made for this note, on GPT-2 124M with the released weights and about 4,000 tokens of *Moby-Dick*. The forward pass was written from scratch and checked against the output in Hugging Face's own test. Then four mistakes went in, one at a time:

| Version | Loss on the text | Same top prediction as the correct model |
|---|---|---|
| correct | 4.0864 | 100% |
| exact GELU instead of the approximation that GPT-2 uses | 4.0864 | 99.9% |
| layer-norm constant $$10^{-3}$$ instead of $$10^{-5}$$ | 4.0845 | 99.2% |
| one $$768 \times 768$$ matrix transposed, in block 6 | 4.2994 | 71.6% |
| causal mask missing in block 6 | 3.9072 | 52.8% |

Look at the loss column. The first mistake does not show at all. The second makes the loss slightly *better*. The missing mask, a serious bug that lets the model see the words it should predict, makes it clearly better. A plausible loss proves very little.

Figure 2 compares three of these mistakes layer by layer, and now each one is obvious.

<figure class="nb-fig">
<svg viewBox="0 0 680 330" width="680" role="img" aria-label="Line chart of relative error on a logarithmic scale at 14 points in GPT-2, from the embedding through 12 blocks to the logits. Correct code in 32-bit stays near one in a million. The wrong GELU is near one in a thousand from block 1. The wrong layer-norm constant is near one in a hundred from block 1. The transposed matrix has no error until block 6 and then jumps to about 0.3.">
<line class="grid" x1="62" y1="262.0" x2="491" y2="262.0"/><text class="ts" x="56" y="266.0" text-anchor="end">10<tspan dy="-4" font-size="8">−8</tspan></text>
<line class="grid" x1="62" y1="204.0" x2="491" y2="204.0"/><text class="ts" x="56" y="208.0" text-anchor="end">10<tspan dy="-4" font-size="8">−6</tspan></text>
<line class="grid" x1="62" y1="146.0" x2="491" y2="146.0"/><text class="ts" x="56" y="150.0" text-anchor="end">10<tspan dy="-4" font-size="8">−4</tspan></text>
<line class="grid" x1="62" y1="88.0" x2="491" y2="88.0"/><text class="ts" x="56" y="92.0" text-anchor="end">10<tspan dy="-4" font-size="8">−2</tspan></text>
<line class="grid" x1="62" y1="30.0" x2="491" y2="30.0"/><text class="ts" x="56" y="34.0" text-anchor="end">10<tspan dy="-4" font-size="8">0</tspan></text>
<line class="ax" x1="62" y1="262" x2="491" y2="262"/><line class="ax" x1="62" y1="262" x2="62" y2="24"/>
<text class="ts tc" x="62" y="278">emb</text>
<text class="ts tc" x="95" y="278">1</text>
<text class="ts tc" x="128" y="278">2</text>
<text class="ts tc" x="161" y="278">3</text>
<text class="ts tc" x="194" y="278">4</text>
<text class="ts tc" x="227" y="278">5</text>
<text class="ts tc" x="260" y="278">6</text>
<text class="ts tc" x="293" y="278">7</text>
<text class="ts tc" x="326" y="278">8</text>
<text class="ts tc" x="359" y="278">9</text>
<text class="ts tc" x="392" y="278">10</text>
<text class="ts tc" x="425" y="278">11</text>
<text class="ts tc" x="458" y="278">12</text>
<text class="ts tc" x="491" y="278">logits</text>
<text class="t tc" x="276" y="300">after block</text><text class="t" x="8" y="14">relative error</text>
<path class="cm thick dash" d="M62,250.1 L95,209.0 L128,210.6 L161,205.2 L194,201.5 L227,201.4 L260,200.9 L293,200.7 L326,200.6 L359,200.8 L392,201.3 L425,202.9 L458,208.4 L491,212.8"/>
<path class="c1 thick" d="M95,127.1 L128,125.2 L161,119.8 L194,118.2 L227,117.1 L260,116.1 L293,115.6 L326,115.3 L359,115.2 L392,115.4 L425,117.0 L458,122.5 L491,137.8"/>
<path class="c3 thick" d="M95,83.3 L128,86.8 L161,86.9 L194,87.2 L227,87.8 L260,88.4 L293,88.6 L326,89.4 L359,89.3 L392,90.3 L425,92.3 L458,92.1 L491,109.0"/>
<path class="c2 thick" d="M260,45.9 L293,45.7 L326,45.6 L359,45.7 L392,46.2 L425,48.0 L458,54.2 L491,70.7"/>
<line class="c2 thick" x1="503" y1="48" x2="521" y2="48"/><text class="t" x="527" y="52">transposed matrix</text><text class="ts" x="527" y="66">starts at block 6</text>
<line class="c3 thick" x1="503" y1="98" x2="521" y2="98"/><text class="t" x="527" y="102">layer-norm constant</text><text class="ts" x="527" y="116">wrong in every block</text>
<line class="c1 thick" x1="503" y1="144" x2="521" y2="144"/><text class="t" x="527" y="148">exact GELU</text><text class="ts" x="527" y="162">wrong in every block</text>
<line class="cm dash thick" x1="503" y1="211" x2="521" y2="211"/><text class="t" x="527" y="215">correct, 32-bit</text><text class="ts" x="527" y="229">rounding only</text>
</svg>
<figcaption>Figure 2. Where each mistake starts (computed on GPT-2 124M). Each line is the difference from a correct 64-bit version, divided by the size of the correct values (median over words). Correct code stays at the level of rounding. The two wrong constants are visible from the first block. The transposed matrix gives exactly zero error up to block 5, so its line begins at block 6, and it points straight at the bug.</figcaption>
</figure>

The figure also answers a common question: how close is close enough? Correct code never matches exactly, because computer arithmetic rounds ([[Floating-Point Numbers]]).

A fixed limit on the difference does not work well, because it depends on how large the numbers are. Hugging Face asks for agreement to within 0.001, which is a sensible default. But GPT-2's outputs are numbers around 100, and even the correct 32-bit version differed from the 64-bit one by up to 0.0017. It would fail that limit without having a bug.

So divide the difference by the size of the values. This is the *relative* error: $$0.0017 / 100 = 0.000017$$, which is tiny. In Figure 2, rounding in 32-bit arithmetic gives a relative error of about one part in a million, and the mistakes sit hundreds to hundreds of thousands of times higher. You do not need an exact threshold. Look for a **jump** between two layers.

In PyTorch, a **hook** is a function that you attach to a layer and that runs every time the layer does. Here each hook saves the output of its layer, so one forward pass records all the internal values. The script then prints the relative error at each point:

```python
import torch

def record(model, names):
    out, modules = {}, dict(model.named_modules())
    for n in names:
        def hook(_module, _inputs, o, n=n):
            out[n] = (o[0] if isinstance(o, tuple) else o).detach().double().cpu()
        modules[n].register_forward_hook(hook)
    return out

ref.eval(); mine.eval()                    # switch dropout off in both
a = record(ref, ref_names)                 # the same points in both models, in order
b = record(mine, my_names)
with torch.no_grad():
    ref(ids); mine(ids)                    # exactly the same input

for r, m in zip(ref_names, my_names):
    assert a[r].shape == b[m].shape, (r, a[r].shape, b[m].shape)
    print(f"{r:40s} {(a[r] - b[m]).norm() / a[r].norm():.1e}")
```

If there is no reference model, compare with whatever the paper does give: the parameter count, tensor sizes in a figure, the loss at the start of training, a worked example in the appendix.

### The usual suspects

Most differences come from defaults that nobody thought to write down:

| Detail | What goes wrong |
|---|---|
| Square matrices | A transposed weight still loads, because the shape is the same. |
| Layer-norm constant | PyTorch uses $$10^{-5}$$ by default, Keras $$10^{-3}$$. |
| GELU | Two versions exist; PyTorch's default is the exact one, GPT-2 uses the approximation. |
| Batch-norm momentum | PyTorch's 0.1 weighs the *new* value, Keras's 0.99 the *old* one. PyTorch's 0.1 means 0.9 in Keras. |
| Resizing images | PyTorch's `interpolate` does not smooth before shrinking unless asked, so fine detail turns into false patterns. |

## Match one training step, then the curve

When the forward pass agrees, compare **one training step**: the same weights and the same batch in, then the gradients, then the weights after the update. This checks the loss, the backward pass and the optimizer at once, and it takes seconds.

Optimizers deserve this care, because two of them can share a name and behave differently. Take a weight $$w = 1$$ whose gradient is 0, with learning rate $$0.001$$ and weight decay $$0.1$$ (a pull that shrinks weights towards zero). AdamW applies the decay directly:

$$
\Delta w = 0.001 \times 0.1 \times 1 = 0.0001 .
$$

The older recipe, Adam with an L2 penalty, adds $$0.1 \times w = 0.1$$ to the gradient first. Adam then divides the gradient by its own size, so on the first step it becomes 1, whatever it was:

$$
\Delta w = 0.001 \times \frac{0.1}{\sqrt{0.1^2}} = 0.001 .
$$

The same "weight decay 0.1" pulls ten times harder. A paper that says only "Adam, weight decay 0.1" has not told you which one it used.

Other details to look for are learning-rate warm-up, gradient clipping, which parameters skip weight decay, whether the scores come from a running average of the weights (an EMA), and whether the batch size is per GPU or in total.

For the full run, compare **curves, not only the final number**. Goyal et al. (2017) trained the same image network with many batch sizes. When the final error matched the baseline, the training curves lay on top of each other after the first epochs. When it did not, there was a gap from start to finish. So if the authors published logs, overlay yours early. If the curves disagree after a tenth of the training, stop and look for the cause.

When runs are slow, think more between them. Rahtz (2018) spent eight months on a reinforcement learning paper instead of the planned three. His turning point was to stop launching a run for every idea and to keep a written log of the question each run should answer.

## Example: GPT-2 on a small budget

Karpathy's 2024 reproduction of GPT-2 124M shows most of these ideas together. The training took about 90 minutes on eight A100 GPUs, for about 20 dollars.

- **The target.** The original data was never released, so matching the original training loss was impossible. He trained on 10 billion tokens of a different, public web dataset and chose a benchmark score, HellaSwag, as the main target.
- **The reference.** He loaded OpenAI's released weights and scored them *with the same script* as his own model.
- **The result.** His model got 29.9%, the original 29.4%. (The 29.55% above is the same model scored by the script of a different project of his; only scores from one script can be compared.)

Is that "better than GPT-2"? HellaSwag has 10,042 questions, so a score near 30% has a standard error of about $$\sqrt{0.3 \times 0.7 / 10042} = 0.46$$ points. The gap of 0.5 is about one standard error. The honest conclusion is that the two are level, which is exactly what a reproduction should show.

If even this is too much compute, shrink the experiment and keep the *comparison*. Use a smaller model, a subset of the data and fewer steps for both the method and its baseline, and ask whether the method still wins. This cannot confirm the paper's number, and some effects appear only at scale, but it is cheap evidence and it exposes bugs.

## When is it close enough?

A result has noise, so compare the gap with the noise. [Wightman et al. (2021)](https://arxiv.org/abs/2110.00476) trained one image model with 100 different seeds. The accuracies had a standard deviation of 0.10 points and ranged from 79.50% to 79.98%. With that spread, two single runs of the *same* code typically differ by about $$0.10 \times \sqrt{2} = 0.14$$ points. A gap of 0.1 means nothing; a gap of 1 is a real difference.

If you have the paper's mean and spread, compute it properly. Say the paper reports an error of 23.60 ± 0.12 over 5 runs, and your 3 runs average 23.85 with a similar spread (your numbers are invented here). The standard error of the difference is

$$
0.12 \times \sqrt{\tfrac{1}{5} + \tfrac{1}{3}} = 0.088 ,
$$

so the gap of 0.25 is almost three standard errors. Something still differs. [[Experiments and Statistics]] explains this calculation.

Two more things to weigh:

- **The size of the claim.** A gap of 0.3 is harmless if the paper claims an improvement of 5 points, and fatal if it claims 0.4.
- **A lucky published number.** If the authors reported their best seed, you should expect to land slightly below it.

Decide *in advance* what counts as success and how much time you will spend. Stop when you are inside your tolerance, or when the budget is gone and what remains is a guess that only the authors can settle. An unexplained gap, carefully documented, is a result.

## Coding agents

AI agents can now rerun code that already works. On CORE-Bench, which tests exactly that, the best agent scored 21% on the hardest tasks in 2024, and the benchmark's authors now describe its accuracy as saturated (Nadgir et al., 2026).

Reproducing the *result* is not solved. RECLAIM (Salunkhe et al., 2026) gave four agents the main claim of 100 papers from NeurIPS 2025. The best agent in each group reproduced 38% of the papers that came with code, data and weights, 27% when it had to train the model, and only 15% when there was no code. Computing time was not the limit: failed attempts used on average 29% of what they were allowed.

<figure class="nb-fig">
<img src="/assets/img/notebook/reimplementing-a-paper-agent-failures.png" alt="Stacked bars of the outcome of 400 agent runs by type of paper. When code, data and weights are released, 30 of 136 runs reproduced the result. When the model had to be trained, 29 of 132 did. When no code was released, 13 of 132 did, and the largest group, 38 runs, reimplemented the method but did not check the result." width="680" loading="lazy">
<figcaption>Figure 3. What happened in 400 attempts by AI agents. "Run" papers came with code, data and weights, "Retrain" papers without weights, "Reimplement" papers without code. In the last group the largest block (red, 38 of 132) is "reimplemented but did not check the result". These labels come from an earlier round of grading, so 72 runs are counted as reproduced here and 70 in the final audit.
<span class="nb-credit">Source: Salunkhe et al. (2026), <a href="https://arxiv.org/abs/2609.28850">RECLAIM: Can Agents Reproduce the Claims of Machine Learning Papers?</a>, Fig. 5. CC BY 4.0.</span></figcaption>
</figure>

Figure 3 shows where they fail. When agents write the method themselves, the most common mistake is the one this note warns about: they write everything and never check any part against the paper's numbers. The agents also overstate. They claimed success in 128 runs; the audit confirmed 70 reproductions in all.

So use an agent as a fast colleague whose word you do not take. Give it one step of the ladder at a time, with a test that it must pass and that you wrote or checked yourself. Ask for the list of guesses it made. Read the log behind any number before you believe it, and make sure it has not simply copied the number from the paper.

## Write to the authors, and report it well

**Ask a question that is easy to answer.** "Your code does not work" gets no reply. "With your released weights I get 76.0 and the paper says 76.1, but my own training stops at 74.8. Is the weight decay in Table 5 also applied to the bias terms?" shows that you did the work and can be answered in one line.

**Report what you did, not only whether it worked.** State the target number, your number with seeds and spread, every detail you had to guess, every change you made, and the compute you used. Say which claims held and which you did not test. Avoid "the paper is not reproducible"; "we could not reproduce it under these conditions" is what you know. Such reports can be published: the Machine Learning Reproducibility Challenge was [an official track at NeurIPS 2026](https://blog.neurips.cc/?p=1530).

**Check the licence** before you copy code. Code that is public but has [no licence](https://choosealicense.com/no-permission/) generally gives you no permission to use, change or share it.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Your reimplementation ends 2 points below the paper. The authors released their weights. What do you do first, and what does each outcome tell you?</summary>

Evaluate the released weights with your own data loading and metric. If they also come out 2 points low, the problem is in the data or the metric, and your training may be fine. If they give the paper's number, evaluation is correct, and you move up: compare the forward pass layer by layer, then one training step ([Work in an order that isolates mistakes](#work-in-an-order-that-isolates-mistakes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After loading the reference weights, your language model has a lower loss than the reference on the same text. Is that good news?</summary>

No. With the same weights and input, the loss should be the same up to rounding. A clearly lower loss suggests that the model sees something it should not, such as the next words because of a missing causal mask. In the experiment above, that bug lowered the loss from 4.09 to 3.91 ([Compare layer by layer](#compare-layer-by-layer)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A paper reports 81.2% from one run. Your three runs give 81.0, 80.9 and 81.1. Runs of this model usually have a standard deviation of 0.15. Did you reproduce it?</summary>

Your mean is 81.0, a gap of 0.2. The standard error of the difference between a single run and a mean of three is $$0.15 \times \sqrt{1 + 1/3} = 0.17$$, so the gap is about 1.2 standard errors: consistent with noise. If the paper's claim is a gain of 3 points over a baseline, this is a good reproduction. If the claimed gain is 0.2, you cannot tell, and you need the baseline and more seeds ([When is it close enough?](#when-is-it-close-enough)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A coding agent reports: "Reproduced, 92.4%, matches the paper." What do you check?</summary>

That the number came from a run: find the log, the command and the saved predictions, and recompute the metric. Then check that it was the right experiment (dataset, split, model size), that no released checkpoint was used where the model should have been trained, and which details the agent guessed ([Coding agents](#coding-agents)).

</details>

## Learn more

- [Karpathy, Let's reproduce GPT-2 (124M)](https://youtu.be/l8pRSuU81PU) with its [repository](https://github.com/karpathy/build-nanogpt): a full reproduction built step by step, one commit at a time. The [write-up of the 90-minute run](https://github.com/karpathy/llm.c/discussions/481) lists every setting and where it came from.
- [Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu): the first assignment has you write each part of a language model against supplied tests, with tips for working on a laptop.
- [Stanford CS224N, Build GPT-2 project](https://web.stanford.edu/class/cs224n/project_w25/CS_224n__Default_Final_Project__Build_GPT_2.pdf): a smaller version of the same exercise, with a parity check and an optimizer test.
- [Rahtz, Lessons Learned Reproducing a Deep Reinforcement Learning Paper](https://amid.fish/reproducing-deep-rl): an honest diary of the time, the cost and the mistakes.
- [Huang et al., The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/): how many unstated details one popular algorithm hides, each with a link to the code.
- [Goyal et al., Accurate, Large Minibatch SGD](https://arxiv.org/abs/1706.02677): section 3 lists small errors in distributed training that leave a model running but worse.
- [Salunkhe et al., RECLAIM](https://arxiv.org/abs/2609.28850) and [Starace et al., PaperBench](https://arxiv.org/abs/2504.01848): how well AI agents reproduce papers, with and without the authors' code. [Nadgir et al.](https://arxiv.org/abs/2606.26158) revisit CORE-Bench after its accuracy saturated.
