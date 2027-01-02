---
title: Reimplementing a Paper
updated: 2027-01-02
order: 4
tags: [research-craft, reproducibility, implementation]
aliases: [Replicating a Paper, Paper Replication]
---
> **Why it matters.** Rebuilding a published method is the surest way to understand it, and often the first step of a new project: to show that your idea improves on an existing method (the **baseline**), you need a version of that method that works as well as it should. It can also cost weeks, because a wrong implementation rarely crashes. It trains, and ends with an accuracy of, say, 74% where the paper reports 76%. This note is about working in an order that makes the cause of such a gap easy to find.

**Builds on:** [[Reading Papers]] · [[Debugging Training]] · [[Experiments and Statistics]]<br>**Leads to:** [[Experiment Tracking and Reproducibility]] · [[Writing a Paper]] · [[Organizing a Research Project]]
{: .nb-path}

## How often it works

There are two different jobs. In the first, you rerun the authors' code and check that it gives their number. In the second, you write the code yourself from the paper. The second is harder, and it tests more: whether the *description* of the method is enough to get the result.

[Raff (2019)](https://arxiv.org/abs/1909.06674) recorded his own attempts at the second job on 255 papers, without looking at any released code. He succeeded with 162 of them, or 63.5%. Three patterns in his records are useful when you choose a paper:

- **Readability was the strongest predictor.** All 45 papers that he could implement after one reading were reproduced. Of the 75 that needed six or more readings, only 14 were, or 19%.
- **Papers that state their hyperparameters** (settings such as the learning rate) were reproduced more often, and so were papers with more tables per page. One likely reason is that a table gives you an exact number to aim at, while a plot has to be read off by eye.
- **Answers from authors went with success.** He wrote to the authors of 50 papers. When they replied, he succeeded 22 times out of 26 (85%); when they did not, once out of 24 (4%). This does not prove that the replies made the difference, because authors who reply may also write clearer papers.

All of this is one person's record, and another person might get other rates. Failure is common, but it is rarely fraud: the reasons Raff recalls are ambiguous notation, missing steps and missing "minor" details.

## Choose one number

A paper contains dozens of numbers, so "reproduce the paper" does not tell you when you are done. Choose **one number in one table**, and write down everything that defines it: the dataset, the part of it used for testing, the model size, the metric, and the number of seeds (runs that differ only in their random numbers).

Pick the *cheapest* experiment that still tests the paper's main claim. Papers put their largest model in the abstract, but an appendix table often shows the same claim for a smaller model, which costs less to train. If the claim is "A beats B", your target is really two numbers and the gap between them, so you must run B as well.

Then check three things before you write code. Can you get the data? Can you pay for the training several times, since the first run is rarely right? Did the authors release their trained weights or their code, so that you have something to compare with? For a first project, prefer a paper where all three answers are yes.

## Turn the paper into a specification

Read the paper again and list every decision that the code will need, from data cleaning to the architecture, the optimizer (the rule that updates the weights), the training length and the evaluation. For each, write the value and *where you found it*: main text, appendix, code, a cited paper, or **your guess**.

Mark the guesses clearly. When your result is wrong later, they are the first place to look.

GPT-2 shows how long the list of guesses can get. It is a language model from OpenAI, a Transformer that predicts the next piece of a text. The [paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford et al., 2019) describes the architecture and gives a batch size of 512. It says that the learning rate was tuned by hand, but not the value. It does not name the optimizer or say how long training ran, and the training data was never released. When Karpathy (2024) reproduced the smallest GPT-2, he took most of the training settings from the paper on its successor GPT-3, because it was much more detailed.

Papers also contain plain mistakes, so check what you can with arithmetic. The GPT-2 paper gives the smallest model 117M (million) parameters. You can count them yourself from the architecture that the paper describes. Every token (a piece of text, about a word) is represented by a vector of $$d = 768$$ numbers. The model knows 50,257 different tokens, reads up to 1,024 positions, and passes the vectors through 12 blocks with the same structure:

$$
\underbrace{50257\,d}_{38{,}597{,}376} + \underbrace{1024\,d}_{786{,}432} + 12 \times \underbrace{7{,}087{,}872}_{\text{one block}} + \underbrace{2d}_{1{,}536} = 124{,}439{,}808 .
$$

The first term is the token embeddings, one vector of $$d$$ numbers for each token: $$50257 \times 768 = 38{,}597{,}376$$. The second is the position embeddings, one vector for each position. The third is the 12 blocks. One block has 7,087,872 parameters: 2,362,368 for its attention, 4,722,432 for its feed-forward network and 3,072 for its two layer norms (steps that bring the numbers to a common scale). The last term is one more layer norm at the end, with two numbers for each of the $$d$$ entries. The total is 124M, not 117M. The authors' [repository](https://github.com/openai/gpt-2) confirms that the original counts "were wrong due to an error". Someone who trusted the paper would have hunted for a bug in correct code.

## Work in an order that isolates mistakes

The natural order is to write everything, train, and compare the final score. It makes mistakes very hard to find: if the score is low, the cause may be anywhere, and testing each guess costs a full training run. Instead, work in five steps, like the rungs of a ladder (Figure 1). Each step adds one new thing that could be wrong. You move up only when the result of the current step agrees with the paper or with the authors' model.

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
<figcaption>Figure 1. An order of work (schematic). Climb from the bottom. On the right: the mistakes that each step can reveal, given that the steps below it already match. The "forward pass" is the computation from the input to the model's output, without any training. If there are no released weights, skip step 2 and check step 3 against whatever the paper gives.</figcaption>
</figure>

**Data and metric first.** Count the examples in each split, look at some of them, and compare with the numbers in the paper. Then test the metric on its own, without your model: give it a few made-up predictions whose score you have worked out by hand.

**Evaluate the released weights.** Put the authors' weights through *your* data loading and *your* metric. You have not trained anything yet. So if you do not get the paper's number, your training cannot be the cause, and you have learned that in minutes.

Two programs that compute a metric with the same name can give different scores. HellaSwag is a test in which a language model must pick the right ending for a short text out of four. GPT-2 124M gets 31.14% right in one widely used evaluation program and 29.55% in [Karpathy's script](https://github.com/karpathy/build-nanogpt/blob/master/hellaswag.py). The weights and the questions are the same. The two programs only differ in how they present the four endings to the model. Image metrics have the same problem. FID is a common score for generated images. It measures how different two sets of images are, so it should be near 0 when the sets are almost the same. [Parmar et al. (2022)](https://arxiv.org/abs/2104.11222) compared a set of photographs with the same photographs saved as JPEG files at quality 75. To a person, the images look the same, but the FID was about 21.

The next two sections cover steps 3 to 5.

## Compare layer by layer

If the authors released their model, you can use it as a **reference model**. Load its weights into your own code and give both models the same input. They should then give the same output. Comparing only the final loss (the error on the text) is not enough, as the test below shows. Compare the numbers that come out of every layer, starting at the input. The first layer whose output differs contains the bug, because everything before it was still right.

Course assignments and libraries work this way. Stanford's CS224N project has students build GPT-2, then runs a script that compares their model with the version in the library of Hugging Face, a company that hosts open models. Its own [guide for adding a model](https://huggingface.co/docs/transformers/add_new_model) tells contributors to check the embeddings first, then each layer in turn.

Here is a test made for this note, on GPT-2 124M with the released weights and about 4,000 tokens of *Moby-Dick*. The forward pass was written from scratch and checked against the output in Hugging Face's own test. Then four mistakes went in, one at a time:

- **Wrong GELU.** GELU is the function that is applied to every number inside a block's feed-forward network. It has an exact formula and a faster approximation, and GPT-2 was trained with the approximation.
- **Wrong layer-norm constant.** Layer norm divides by a standard deviation, and a tiny constant is added so that it never divides by zero.
- **Transposed matrix.** Rows and columns of one weight matrix are swapped.
- **Missing causal mask.** The mask stops each word from looking at the words after it, which are the ones the model must predict.

The table shows two results for each version. The loss says how badly the model predicts the next token, and lower is better. The last column counts how often the model's most likely next token is the same as in the correct model.

| Version | Loss on the text | Same top prediction as the correct model |
|---|---|---|
| correct | 4.0864 | 100% |
| exact GELU instead of the approximation that GPT-2 uses | 4.0864 | 99.9% |
| layer-norm constant $$10^{-3}$$ instead of $$10^{-5}$$ | 4.0845 | 99.2% |
| one $$768 \times 768$$ matrix transposed, in block 6 | 4.2994 | 71.6% |
| causal mask missing in block 6 | 3.9072 | 52.8% |

Look at the loss column. The wrong GELU does not change the loss in four decimals. The wrong constant makes it slightly *better*, 4.0845 instead of 4.0864. The missing mask makes it clearly better, 3.9072, because the model can now see some of the words it should predict. Yet this model agrees with the correct one on only about half of its predictions. So a loss that looks right, or even good, does not show that the code is right.

Figure 2 compares three of these mistakes layer by layer, and there each one stands out.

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
<figcaption>Figure 2. Where each mistake starts (computed on GPT-2 124M). From left to right: the values after the embeddings ("emb"), after each of the 12 blocks, and at the output ("logits", one score for every possible next token). Each line is the difference from a correct version computed with 64-bit numbers, divided by the size of the correct values (the median over the words of the text). On the vertical axis each grid line is 100 times the one below. Correct code in the usual 32-bit numbers differs only by rounding. The wrong GELU and the wrong layer-norm constant are visible from the first block. The transposed matrix gives exactly zero error up to block 5, so its line begins at block 6, and it points straight at the bug.</figcaption>
</figure>

The figure also answers a common question: how close is close enough? Two correct programs rarely match in every digit, because a computer stores only about 7 digits of a 32-bit number and rounds the rest away ([[Floating-Point Numbers]]).

A fixed limit on the difference does not work well, because it depends on how large the numbers are. Hugging Face asks for agreement to within 0.001, which is sensible for outputs around 1. But GPT-2's output scores are numbers around 100, and even the correct 32-bit version differed from the 64-bit one by up to 0.0017. It would fail that limit without having a bug.

So divide the difference by the size of the values. This is the *relative* error: $$0.0017 / 100 = 0.000017$$, about one part in 60,000 even for the largest difference. In Figure 2, rounding in 32-bit arithmetic gives a relative error of about one part in a million, and the mistakes sit hundreds to hundreds of thousands of times higher. You do not need an exact threshold. Look for a **jump** between two layers.

In PyTorch, a **hook** is a function that you attach to a layer and that runs every time the layer does. Here each hook saves the output of its layer, so one forward pass records all the internal values. In the script, `ref` is the reference model and `mine` is your model, both with the same weights. `ids` is the input text as token numbers. `ref_names` and `my_names` list the layers to compare, in the same order, because the two programs usually name them differently. The last line prints the relative error at each layer: the length of the difference, divided by the length of the correct values:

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

If there is no reference model, compare with whatever the paper does give: the parameter count, the sizes shown in a figure, a worked example in the appendix. You can also check the loss at the start of training without the paper. An untrained model with GPT-2's 50,257 tokens should give each one about the same probability, so its loss should be close to $$\ln 50257 \approx 10.8$$.

### The usual suspects

Many differences come from **defaults**, the values a library uses when you do not set them. Papers rarely mention them, and PyTorch and Keras, two common libraries for neural networks, do not always use the same ones:

| Detail | What goes wrong |
|---|---|
| Square matrices | A transposed weight still loads, because the shape is the same. |
| Layer-norm constant | PyTorch uses $$10^{-5}$$ by default, Keras $$10^{-3}$$. |
| GELU | Two versions exist; PyTorch's default is the exact one, GPT-2 uses the approximation. |
| Batch-norm momentum | Batch norm keeps a running average and updates it with each new batch. PyTorch's default 0.1 is the share of the *new* value, Keras's 0.99 the share of the *old* one. So PyTorch's 0.1 corresponds to $$1 - 0.1 = 0.9$$ in Keras. |
| Resizing images | PyTorch's `interpolate` does not smooth an image before shrinking it unless asked. Fine detail, such as thin stripes, then turns into patterns that are not in the original. |

## Match one training step, then the curve

When the forward pass agrees, compare **one training step**: give both programs the same weights and the same batch of examples, compare the gradients, and then compare the weights after the update. This checks the loss, the backward pass (the computation of the gradients) and the optimizer at once, and it takes seconds.

Optimizers need this check, because a paper's short description can fit two different ones. The example is [[Adam]], a common optimizer that scales each weight's step by the size of its recent gradients. It is often combined with **weight decay**, a pull that shrinks the weights a little towards zero in every step, and there are two ways to combine them. Take a single weight $$w = 1$$ whose gradient from the loss is 0, so that only the decay moves it. Choose a learning rate of $$0.001$$ and a weight decay of $$0.1$$. The version called AdamW applies the decay directly. In one step the weight shrinks by

$$
\Delta w = 0.001 \times 0.1 \times 1 = 0.0001 .
$$

In the older version the decay is part of the loss (an L2 penalty). It first adds $$0.1 \times w = 0.1$$ to the gradient, which becomes $$0 + 0.1 = 0.1$$. Adam then divides the gradient by its own size, the square root of its square. On the first step there are no earlier gradients, so the result is always 1, and the weight shrinks by the full learning rate:

$$
\Delta w = 0.001 \times \frac{0.1}{\sqrt{0.1^2}} = 0.001 .
$$

The same "weight decay 0.1" pulls ten times harder here, 0.001 against 0.0001. A paper that says only "Adam, weight decay 0.1" has not told you which one it used.

Other details to look for in the paper and the code:

- Does the learning rate start small and rise over the first steps (warm-up)?
- Are gradients shortened when they are too long (gradient clipping)?
- Which parameters get no weight decay?
- Do the scores come from the final weights, or from a running average of the weights during training (an EMA)?
- Is the batch size meant per GPU, or for all GPUs together?

For the full run, compare **curves, not only the final number**. Goyal et al. (2017) trained the same image network with many batch sizes and compared each run with a baseline run at the usual size. For some batch sizes the final error was the same as the baseline's. The training curves of these runs (error after each epoch) lay on top of the baseline's after the first few epochs. For the others the final error was worse, and there the curves were apart from start to finish. A wrong run can therefore show itself long before the end. So if the authors published the log of their training, draw your curve over theirs while your run is still going. If the curves disagree after a tenth of the training, stop and look for the cause.

When each run takes hours or days, think longer before you start the next one. Rahtz (2018) reimplemented a paper on reinforcement learning, where a model learns by trial and error. It took him eight months instead of the planned three. What helped him in the end was to stop launching a run for every idea, and to write down first which question each run should answer.

## Example: GPT-2 on a small budget

Karpathy's 2024 reproduction of GPT-2 124M shows most of these ideas together. The training took about 90 minutes on eight rented A100 GPUs (a GPU made for data centres), for about 20 dollars.

- **The target.** The original data was never released, so matching the original training loss was impossible, because the loss depends on the text it is measured on. He trained on 10 billion tokens of a different, public web dataset and chose the HellaSwag score, the share of texts for which the model picks the right ending, as the main target.
- **The reference.** He loaded OpenAI's released weights and scored them *with the same script* as his own model.
- **The result.** His model got 29.9%, the original 29.4%. (The 29.55% above is the same model scored by the script of a different project of his; only scores from one script can be compared.)

Is that "better than GPT-2"? The score comes from a limited number of questions, 10,042, and with other questions it would have been a little different. For a share $$p$$ measured on $$n$$ questions, the usual size of this chance variation is the standard error $$\sqrt{p(1-p)/n}$$. With $$p = 0.3$$ it is $$\sqrt{0.3 \times 0.7 / 10042} \approx 0.0046$$, or 0.46 points. The gap of $$29.9 - 29.4 = 0.5$$ points is about one standard error, so chance alone could produce it. The honest conclusion is that the two models are equally good on this test, which is exactly what a reproduction should show.

If even this is too much computing time, shrink the experiment and keep the *comparison*. Use a smaller model, a subset of the data and fewer steps for both the method and its baseline, and ask whether the method still wins. This cannot confirm the paper's number, and some effects appear only with large models or much data. But if the method also wins in the small version, that is some evidence for the claim at a low price, and many bugs show up there too.

## When is it close enough?

Training the same code twice with different seeds gives two slightly different scores. So compare your gap with the differences that seeds alone produce. [Wightman et al. (2021)](https://arxiv.org/abs/2110.00476) trained one image model with 100 different seeds. The accuracies had a standard deviation of 0.10 points and ranged from 79.50% to 79.98%. When you compare two single runs of the *same* code, both of them vary, so the spread of their difference is larger by a factor of $$\sqrt{2}$$: $$0.10 \times \sqrt{2} \approx 0.14$$ points. For this model a gap of 0.1 is well within what seeds produce. A gap of 1 point is about seven times this spread, so it has another cause.

If the paper gives a mean and a standard deviation, you can compute how unusual your gap is. Say the paper reports an error of 23.60 ± 0.12 over 5 runs, and your 3 runs average 23.85 with the same standard deviation of 0.12 (your numbers are invented here). A mean over $$n$$ runs varies less than a single run: its variance is $$0.12^2 / n$$. The variances of the two means add up, and the square root gives the standard error of the difference:

$$
0.12 \times \sqrt{\tfrac{1}{5} + \tfrac{1}{3}} = 0.088 .
$$

The gap is $$23.85 - 23.60 = 0.25$$, or $$0.25 / 0.088 \approx 2.8$$ standard errors. Chance alone rarely produces more than 2, so something still differs between your version and theirs. [[Experiments and Statistics]] explains this calculation.

Two more things to weigh:

- **The size of the claim.** Suppose you land 0.3 points below the paper. If the paper claims an improvement of 5 points over the baseline, most of it is still there. If it claims 0.4 points, your gap is almost as large as the whole improvement, and you cannot confirm the claim.
- **A lucky published number.** If the authors reported the best of several seeds, part of their score is luck, so you should expect to land slightly below it.

Decide *in advance* what counts as success and how much time you will spend. For example: "within 0.3 points, and at most three weeks". Stop when your gap is that small, or when the time is used up and the remaining questions can only be answered by the authors. If the gap is still unexplained then, write down what you tried. That is useful to the next person who reads the paper.

## Coding agents

A coding agent is a language model that writes and runs programs by itself. Such agents can now do the first of the two jobs from the start of this note, rerunning code that already works. The benchmark CORE-Bench tests exactly that. In 2024 the best agent solved 21% of its hardest tasks. Its authors now call its accuracy saturated, which means that agents score so high that the test no longer separates them (Nadgir et al., 2026).

Reproducing a paper's main result is much harder for them. RECLAIM (Salunkhe et al., 2026) gave four agents the main claim of 100 papers from NeurIPS 2025, a large machine learning conference. The best agent in each group reproduced 38% of the papers that came with code, data and weights, 27% when it had to train the model, and only 15% when there was no code. They did not fail for lack of computing time: failed attempts used on average only 29% of what they were allowed.

<figure class="nb-fig">
<img src="/assets/img/notebook/reimplementing-a-paper-agent-failures.png" alt="Stacked bars of the outcome of 400 agent runs by type of paper. When code, data and weights are released, 30 of 136 runs reproduced the result. When the model had to be trained, 29 of 132 did. When no code was released, 13 of 132 did, and the largest group, 38 runs, reimplemented the method but did not check the result." width="680" loading="lazy">
<figcaption>Figure 3. What happened in 400 attempts by AI agents (four agents, 100 papers each). "Run" papers came with code, data and weights, "Retrain" papers without weights, "Reimplement" papers without code. In the last group the largest block (red, 38 of 132) is "reimplemented but did not check the result". These labels come from an earlier round of grading, so 72 runs are counted as reproduced here and 70 in the final audit.
<span class="nb-credit">Source: Salunkhe et al. (2026), <a href="https://arxiv.org/abs/2609.28850">RECLAIM: Can Agents Reproduce the Claims of Machine Learning Papers?</a>, Fig. 5. CC BY 4.0.</span></figcaption>
</figure>

Figure 3 shows where they fail. When agents write the method themselves, the most common mistake is the one this note warns about: they write everything and never check any part against the paper's numbers. The agents also claim too much. They reported success in 128 runs, but when the authors of the study checked all 400, they confirmed only 70 reproductions.

So you can let an agent do the work, but check its results yourself. Give it one step of the ladder at a time, with a test that it must pass and that you wrote or checked yourself. Ask for the list of guesses it made. Read the log behind any number before you believe it, and make sure it has not simply copied the number from the paper.

## Write to the authors, and report it well

**Ask a question that is easy to answer.** "Your code does not work" gets no reply. "With your released weights I get 76.0 and the paper says 76.1, but my own training stops at 74.8. Is the weight decay in Table 5 also applied to the bias terms?" is a better question. It shows that your evaluation is right, since 76.0 is close to 76.1, and that the remaining 1.3 points must come from the training. The authors can answer it in one line.

**Report what you did, not only whether it worked.** State the target number, your number with seeds and spread, every detail you had to guess, every change you made, and the computing time you used. Say which of the paper's claims you could confirm and which you did not test. Do not write "the paper is not reproducible", because somebody else may still succeed. What you know is "we could not reproduce it under these conditions". Such reports can be published: the Machine Learning Reproducibility Challenge was [an official track at NeurIPS 2026](https://blog.neurips.cc/?p=1530).

**Check the licence** before you copy code. Code that is public but has [no licence](https://choosealicense.com/no-permission/) generally gives you no permission to use, change or share it.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Your reimplementation ends 2 points below the paper. The authors released their weights. What do you do first, and what does each outcome tell you?</summary>

Evaluate the released weights with your own data loading and metric. If they also come out 2 points low, the problem is in the data or the metric, and your training may be fine. If they give the paper's number, your evaluation is correct, and the mistake is in your model or your training. Then move up: compare the forward pass layer by layer, then one training step ([Work in an order that isolates mistakes](#work-in-an-order-that-isolates-mistakes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After loading the reference weights, your language model has a lower loss than the reference on the same text. Is that good news?</summary>

No. With the same weights and input, the loss should be the same up to rounding. A clearly lower loss suggests that the model sees something it should not, such as the next words because of a missing causal mask. In the test with GPT-2 above, that bug lowered the loss from 4.09 to 3.91 ([Compare layer by layer](#compare-layer-by-layer)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A paper reports 81.2% from one run. Your three runs give 81.0, 80.9 and 81.1. Runs of this model usually have a standard deviation of 0.15. Did you reproduce it?</summary>

Your mean is $$(81.0 + 80.9 + 81.1)/3 = 81.0$$, a gap of $$81.2 - 81.0 = 0.2$$. The paper has 1 run and you have 3, so the standard error of the difference is $$0.15 \times \sqrt{1/1 + 1/3} \approx 0.17$$. The gap is $$0.2 / 0.17 \approx 1.2$$ standard errors, which seeds alone can easily produce. If the paper's claim is a gain of 3 points over a baseline, this is a good reproduction. If the claimed gain is 0.2, you cannot tell, and you need the baseline and more seeds ([When is it close enough?](#when-is-it-close-enough)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A coding agent reports: "Reproduced, 92.4%, matches the paper." What do you check?</summary>

That the number came from a run: find the log, the command and the saved predictions, and recompute the metric. Then check that it was the right experiment (dataset, split, model size), that no released checkpoint was used where the model should have been trained, and which details the agent guessed ([Coding agents](#coding-agents)).

</details>

## Learn more

- [Karpathy, Let's reproduce GPT-2 (124M)](https://youtu.be/l8pRSuU81PU) with its [repository](https://github.com/karpathy/build-nanogpt): a full reproduction built step by step, one commit at a time. The [write-up of the 90-minute run](https://github.com/karpathy/llm.c/discussions/481) lists every setting and where it came from.
- [Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu): the first assignment has you write each part of a language model against supplied tests, with tips for working on a laptop.
- [Stanford CS224N, Build GPT-2 project](https://web.stanford.edu/class/cs224n/project_w25/CS_224n__Default_Final_Project__Build_GPT_2.pdf): a smaller version of the same exercise, with a check against the original model and a test for the optimizer.
- [Rahtz, Lessons Learned Reproducing a Deep Reinforcement Learning Paper](https://amid.fish/reproducing-deep-rl): an honest diary of the time, the cost and the mistakes.
- [Huang et al., The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/): PPO is a popular algorithm for reinforcement learning. The post lists the details that its paper leaves out, each with a link to the code.
- [Goyal et al., Accurate, Large Minibatch SGD](https://arxiv.org/abs/1706.02677): section 3 lists small errors in training on many GPUs that do not stop the run but make the model worse.
- [Salunkhe et al., RECLAIM](https://arxiv.org/abs/2609.28850) and [Starace et al., PaperBench](https://arxiv.org/abs/2504.01848): how well AI agents reproduce papers, with and without the authors' code. [Nadgir et al.](https://arxiv.org/abs/2606.26158) revisit CORE-Bench after its accuracy saturated.
