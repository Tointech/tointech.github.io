---
title: In-Context Learning and Prompting
updated: 2027-01-02
order: 5
tags: [llms, prompting]
aliases: [In-Context Learning, Prompting, Few-Shot]
---
> **Why it matters.** A large language model can pick up a new task from a few examples typed into the prompt, the text you give it. Nothing is trained, so you need no training data and no training run. That makes it the first thing to try when you want a model to do something new.

**Builds on:** [[Language Models]] · [[Pretraining and Scaling Laws]] · [[Attention]]<br>**Leads to:** [[Fine-Tuning and LoRA]] · [[Retrieval-Augmented Generation]] · [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]]
{: .nb-path}

## Learning without a gradient step
Give a language model these three lines:

```text
sea otter → loutre de mer
cheese → fromage
peppermint →
```

It continues with "menthe poivrée", the French word for peppermint. Nobody said the task was translation into French, and no weight changed. The model worked out the task *from the prompt*. This is **in-context learning**, and **prompting** is the skill of using it.

This was a surprise, because the model was only trained to guess the next token. Nobody trained it to learn from examples. How well it can do this depends on its size. Figure 1 shows three sizes of GPT-3, OpenAI's language model from 2020, with 1.3, 13 and 175 billion (B) parameters:

<figure class="nb-fig">
<img src="/assets/img/notebook/in-context-learning-gpt3-examples-in-context.png" alt="Accuracy in percent against the number of examples in context K, on a log axis from 0 to about 50, for GPT-3 models of 1.3B, 13B and 175B parameters, each with a natural-language prompt (solid) and without one (dashed). The 175B model rises from under 10% at zero-shot to about 45% one-shot and about 67% with many examples; 13B rises slowly to about 25%; 1.3B stays below 5%." width="640" loading="lazy">
<figcaption>Figure 1. In-context learning curves for GPT-3 on a task that asks the model to remove random symbols inserted into a word. The weights never change; only the number of demonstrations K in the prompt does. The 175B model improves steeply with each extra example, the 1.3B model hardly at all. A task description (solid lines) helps most when there are few or no examples and matters little once many are given.
<span class="nb-credit">Source: Brown et al. (2020), <a href="https://arxiv.org/abs/2005.14165">Language Models are Few-Shot Learners</a>, Fig. 1.2.</span></figcaption>
</figure>

The smallest model hardly uses the examples. The largest goes from under 10% to about 45% with a single one.

## Zero-, one- and few-shot prompts
A prompt can contain three things: an **instruction** ("Translate English to French"), some **demonstrations** (solved examples, all in the same format), and the **query** you want answered. With no demonstrations the prompt is called **zero-shot**, with one **one-shot**, with several **few-shot**.

Whatever the model picks up from the examples is held only in the vectors it computes while reading the prompt. Its weights stay as they were. So a new prompt without the examples starts from zero again.

## What matters in a prompt
What examples do, and what they do not do, can be measured on a laptop. Here Qwen2.5-0.5B, an open model with only half a billion parameters, is asked whether short film reviews are positive or negative. Only the examples in front of the question change.

<figure class="nb-fig">
<img src="/assets/img/notebook/in-context-learning-examples-measured.png" alt="Two scatter plots against the number of examples in the prompt, 0 to 16. Left: the probability given to the two allowed answers rises from 63% with no example to 82, 87, 95, 98 and 99%. Right: correct answers stay near 90% throughout, except with a single negative example, where they fall to between 67 and 87%." width="640" loading="lazy">
<figcaption>Figure 2. Each dot is one prompt with its own examples, tested on the same 120 reviews; the line is the average. (a) Examples teach the model to answer with “positive” or “negative” and nothing else. (b) They hardly change how often it is right, unless the only example is a negative one (orange).
<span class="nb-credit">Computed for this notebook with Qwen2.5-0.5B (Apache 2.0) on reviews from SST-2, a set of film-review sentences labelled positive or negative (Socher et al., 2013).</span></figcaption>
</figure>

Three things to notice:

- **Examples teach the form of the answer.** Without any, the model puts only 63% of its next-token probability on "positive" and "negative" together; the other 37% goes to words that are not valid answers. With sixteen examples it puts 99% on the two words.
- **They teach little about film reviews.** The model already knew what praise sounds like: it gets 90% of the reviews right with no example at all, and more examples leave this almost unchanged.
- **One lopsided example does harm.** After a single negative review, the model says "negative" to 72% of all reviews, although only half are. Its accuracy (the share of correct answers) drops from 90% to 76% on average.

The order of the examples matters too. Four examples can be put in $$4 \cdot 3 \cdot 2 \cdot 1 = 24$$ orders. We tried all 24 with the same small model, for three different sets of four. The accuracy of the best and the worst order differed by 4 to 10 percentage points. In 2021, with a small GPT-3 model, reordering four examples moved accuracy anywhere from 54.3% to 93.4% (Zhao et al.). So a score measured with one prompt in one order says little; measure several orders.

Larger studies agree, and add some detail:

- **The format does much of the work.** Min et al. (2022) gave the demonstrations *random* labels, and accuracy fell by only 0–5 points in nearly all of 12 models. The examples mostly show what an input looks like, which words may be the answer and how to write it down. Keep one format throughout.
- **Labels still count, more so in large models.** With every label flipped, small models kept answering by the usual meaning of the words. A large one followed the flipped examples. Its answers were scored against the true labels, so its accuracy fell from 90.3% to 22.5% (Wei et al., 2023).
- **Models lean towards the last answer and the most common one.** After three positive examples and one negative, an early GPT-3 model answered "negative" almost 90% of the time (Zhao et al., 2021). Mix the labels, and shuffle to check.
- **Relevant examples beat random ones.** From a large collection of solved examples, pick for each query the ones most similar to it. Searching a collection for text that fits the query is called [[Retrieval-Augmented Generation|retrieval]].

## Prompting today
**Say what you want.** The models above only continue text, so they need examples to see the task. A chat model has also been trained to follow instructions ([[Instruction Tuning]]), and a clear request often does as well as examples. Write what a new colleague would need: the goal, the limits, the relevant material, and what a good answer looks like. Use examples to pin down a *format* or a *style*.

**Do not coach a reasoning model.** Models trained to think before they answer ([[Reasoning and Chain-of-Thought]]) write their own steps. OpenAI's guide says "think step by step" is unnecessary for them and can even hurt.

**Use the right template.** A chat is stored as one long text, with special tokens marking who speaks: system, user or assistant. This is the **chat template**, and the **system prompt** is the opening message that sets lasting rules. If you run an open model yourself, let the library apply its template. With the wrong one, the model sees markers it was not trained on, and its answers get worse although nothing is wrong with the model.

**Choose everything the model reads.** In an application, the words you type are a small part of the input. The rest is documents, tool results and earlier conversation. Deciding what goes in is called **context engineering**. The aim is the fewest tokens that carry what the current request needs, because models use the right passage less reliably when much irrelevant text surrounds it ([[Long Context]]).

**A program can search for the prompt.** If you can score the answers, a tool such as GEPA (Agrawal et al., 2025) shows a language model the failures, asks it to rewrite the instruction, and keeps what scores better. Such a prompt can overfit: it may fit the examples used in the search and do worse on new ones. So test it on examples that were not used in the search ([[Train, Validation and Test Sets]]).

## Why it works
Web pages are full of repeated patterns: glossaries, tables, questions with answers, sentences with translations. In a glossary, for example, the next entry is easier to guess once you have noticed that each line gives an English word and its French translation. So training on next-token prediction rewards a model for finding out what the earlier entries have in common. To the model, a few-shot prompt looks like one more page with a repeated pattern.

### A Bayesian view of locating a task
The model has already met many tasks. The examples tell it *which one* this page is about, as evidence does in [[Bayes' Theorem]].

**By hand (invented numbers).** Say the model is considering three rules that turn one number into another: *square*, *triple* and *add six*. Before it reads any example, it gives them the probabilities 0.5, 0.3 and 0.2. We call these its beliefs. If a rule fits an example, it produces the shown answer with probability 0.9 (the page may contain errors); if it does not fit, with probability 0.01.

| example | square | triple | add six |
|---|---|---|---|
| before | 0.50 | 0.30 | 0.20 |
| 3 → 9 | 0.50 | 0.30 | 0.20 |
| 2 → 8 | 0.03 | 0.02 | **0.96** |

"3 → 9" is correct and teaches nothing, because all three rules give 9: $$3^2$$, $$3 \cdot 3$$ and $$3 + 6$$. Every belief is multiplied by the same 0.9, so their proportions stay the same.

"2 → 8" separates them, because only *add six* gives 8; squaring gives 4 and tripling gives 6. Multiply each belief by the probability that the rule produces this answer:

- square: $$0.5 \cdot 0.01 = 0.005$$
- triple: $$0.3 \cdot 0.01 = 0.003$$
- add six: $$0.2 \cdot 0.9 = 0.18$$

These add up to 0.188. Divide each by this sum, so that the beliefs add up to 1 again, and *add six* gets $$0.18 / 0.188 = 0.96$$, *square* $$0.005 / 0.188 = 0.03$$ and *triple* $$0.003 / 0.188 = 0.02$$.

So choose examples that *tell the possible tasks apart*. One such example is worth more than several that do not.

The model did not learn to add six here. It *found* a rule it already knew. If a task never appeared in the training text, there is no known rule to find, and this explanation does not cover it.

### Induction heads
Part of the machinery has been found inside the network. An attention head is one of the units in a Transformer layer that look back at earlier tokens ([[Attention]]). An **induction head** works together with a head in an earlier layer, and the two follow a simple rule: find the last time this token appeared, and copy what came next. In Figure 3 the text so far is "Ada Kern plays violin. Ada". The last token is "Ada"; the time before, "Ada" was followed by "Kern", so the pair predicts "Kern".

<figure class="nb-fig">
<svg viewBox="0 0 640 214" width="640" role="img" aria-label="Six tokens in a row: Ada, Kern, plays, violin, full stop, Ada. A green arrow from the first Ada to Kern shows the previous-token head; a blue arc from the last Ada back to Kern shows the induction head, which outputs Kern as the next token">
<path class="c1 thick" d="M564 92 C 564 28, 164 28, 164 86"/>
<polygon class="f1" points="164,94 159.5,84 168.5,84"/>
<text class="ts tc" x="364" y="24">step 2, induction head: “where was Ada the token before?” → attend to Kern, copy it</text>
<rect class="fb" x="20" y="96" width="88" height="30" rx="5"/><rect class="c3" x="20" y="96" width="88" height="30" rx="5"/><text class="t tc" x="64" y="116">Ada</text>
<rect class="fb" x="120" y="96" width="88" height="30" rx="5"/><rect class="c1 thick" x="120" y="96" width="88" height="30" rx="5"/><text class="t tc" x="164" y="116">Kern</text>
<rect class="fb" x="220" y="96" width="88" height="30" rx="5"/><rect class="cm" x="220" y="96" width="88" height="30" rx="5"/><text class="t tc" x="264" y="116">plays</text>
<rect class="fb" x="320" y="96" width="88" height="30" rx="5"/><rect class="cm" x="320" y="96" width="88" height="30" rx="5"/><text class="t tc" x="364" y="116">violin</text>
<rect class="fb" x="420" y="96" width="88" height="30" rx="5"/><rect class="cm" x="420" y="96" width="88" height="30" rx="5"/><text class="t tc" x="464" y="116">.</text>
<rect class="fb" x="520" y="96" width="88" height="30" rx="5"/><rect class="c3" x="520" y="96" width="88" height="30" rx="5"/><text class="t tc" x="564" y="116">Ada</text>
<path class="c3" d="M64 130 C 64 156, 164 156, 164 138"/>
<polygon class="f3" points="164,129 159.5,139 168.5,139"/>
<text class="ts" x="20" y="174">step 1, previous-token head (earlier layer):</text>
<text class="ts" x="20" y="190">Kern now also carries the note “before me: Ada”</text>
<line class="ax" x1="564" y1="130" x2="564" y2="158"/>
<polygon class="f1" points="564,166 559.5,156 568.5,156"/>
<text class="tb tc" x="564" y="182">Kern</text>
<text class="ts tc" x="564" y="199">predicted next token</text>
</svg>
<figcaption>Figure 3. An induction head completing a repeated name. The model never needs to have seen “Ada Kern” in training: the rule “find the last time, copy what came next” works for any token, which is what makes it a form of learning from the context (schematic, after Olsson et al., 2022).</figcaption>
</figure>

These heads form early in training, at the same time as the model starts to predict later tokens of a text better than early ones, which means that it has begun to use the context (Olsson et al., 2022). Copying does not explain everything, though: in the translation example at the top, "menthe poivrée" appears nowhere in the prompt. In larger models, one vector inside the network, computed from the examples, says which task this is. Put that vector into a prompt with *no* examples, and the model keeps 80–90% of its few-shot accuracy, against 10–20% without it (Hendel et al., 2023). [[Mechanistic Interpretability]] shows how such parts are found.

### Is it gradient descent in disguise?
Attention can also *run* a learning algorithm. Take the rule "double the number", with the examples $$1 \to 2$$ and $$2 \to 4$$ in the prompt and the query 3. Here are two ways to reach the answer.

**With gradient descent.** Write the rule as $$y = wx$$ and learn $$w$$. Start from $$w = 0$$ and take one [[Gradient Descent|gradient step]] of size $$\eta$$ on the squared error $$\frac{1}{2N}\sum_i (w x_i - y_i)^2$$ of the $$N$$ examples. Here $$x_i$$ and $$y_i$$ are the input and the answer of example $$i$$. At $$w = 0$$ the derivative of this error is $$-\frac{1}{N}\sum_i y_i x_i$$, and the step subtracts $$\eta$$ times it, so the new weight is

$$
w = \frac{\eta}{N} \sum_{i=1}^{N} y_i\, x_i .
$$

With the two examples ($$N = 2$$) and $$\eta = 0.4$$, a step size chosen so that one step is enough, this is $$\frac{0.4}{2}(2 \cdot 1 + 4 \cdot 2) = 2$$, the right rule. The answer for the query 3 is $$2 \cdot 3 = 6$$.

**With attention.** The answer for a query $$x$$ is $$wx$$. Call it $$\hat y$$ and move $$x$$ inside the sum:

$$
\hat y = \frac{\eta}{N} \sum_{i=1}^{N} y_i\, (x_i\, x) .
$$

Read it again as attention: compare the query $$x$$ with each key $$x_i$$, which gives the product $$x_i x$$, then add up the values $$y_i$$ with these products as weights. The one difference from ordinary attention is that no softmax is applied to the weights. For the query 3 it gives $$\frac{0.4}{2}(2 \cdot 3 + 4 \cdot 6) = 6$$, the same answer, and no weight of the network has changed.

Small Transformers trained to solve many problems of this kind, each with its own linear rule, do end up close to this solution (von Oswald et al., 2022).

This shows what attention *can* do, not what a language model *does*. A gradient step adds up the examples, so their order cannot matter, while in-context learning does depend on order. Whether real language models do something like gradient descent when they read examples is still open (Shen et al., 2023).

## What a prompt costs
The examples are free to write, but the model reads them again on every call. Four examples of 50 tokens add 200 tokens each time. If many calls begin with the same text, a server can store the results computed for that beginning and reuse them (**prefix caching**, see [[Inference Serving]]). So put the part that never changes, such as the examples, first.

Some models accept very long prompts, and there hundreds of examples can still help. With 997 pairs of a sentence and its translation in the prompt, Google's Gemini 1.5 Pro translated into Bemba, a language with little text on the web. The translations were scored by how many words and short runs of letters they share with a human translation. This score was 15.3% higher than with one pair (Agarwal et al., 2024).

## Prompting or fine-tuning?
Start with a prompt: in minutes you know whether the model can do the task at all. The main alternatives are retrieval, which looks up documents and puts them into the prompt, and **fine-tuning**, which trains the model further on your own examples and so changes its weights.

| if | use |
|---|---|
| the model lacks *facts* | retrieval: [[Retrieval-Augmented Generation]] |
| you have hundreds of labelled examples, or many calls a day | [[Fine-Tuning and LoRA]]: you pay for the examples once |
| the format must be right every time | constrained decoding, which blocks every token that would break the format ([[Decoding and Sampling]]), or fine-tuning |
| none of these | keep the prompt |

They also combine: fine-tune for format and skill, retrieve for facts, prompt for the request at hand.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">You want a model to learn the rule "double the number". Your first example is 2 → 4. Is it a good one?</summary>

Not on its own. "Add two" and "square" also give 4, so the example leaves all three rules standing. Something like 5 → 10 separates them: adding two gives 7 and squaring gives 25 (see [Locating a task](#a-bayesian-view-of-locating-a-task)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague reports 91% accuracy with a new few-shot prompt, against 88% with the old one. What do you ask first?</summary>

What happens when the same examples are shuffled. Order alone can move accuracy by more than three points, so compare the two prompts over several orders, and on examples that were not used to write either of them (see [What matters in a prompt](#what-matters-in-a-prompt)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You have 5,000 labelled support tickets, need one exact output format, and expect millions of calls a day. Prompting or fine-tuning?</summary>

Fine-tuning. A long prompt would pay for its examples on every one of those calls, while training pays once, and it makes the format far more reliable. A prompt is still the quick first test of whether the model can do the task (see [Prompting or fine-tuning?](#prompting-or-fine-tuning)).

</details>

## Learn more
- [Xie and Min, How does in-context learning work?](https://ai.stanford.edu/blog/understanding-incontext/) (Stanford AI Lab blog): the Bayesian view and the random-label experiments, explained by their authors.
- [Olsson et al., In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html): the evidence, with interactive figures.
- [Brown et al., Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165): the GPT-3 paper that made the idea famous.
- [Lilian Weng, Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/): how to choose and order examples.
- [Anthropic, Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents): what to put in the context, and what to leave out.
- The other studies quoted here: [Min et al. (2022)](https://arxiv.org/abs/2202.12837), [Wei et al. (2023)](https://arxiv.org/abs/2303.03846), [Zhao et al. (2021)](https://arxiv.org/abs/2102.09690), [Hendel et al. (2023)](https://arxiv.org/abs/2310.15916), [von Oswald et al. (2022)](https://arxiv.org/abs/2212.07677), [Shen et al. (2023)](https://arxiv.org/abs/2310.08540), [Agarwal et al. (2024)](https://arxiv.org/abs/2404.11018), [GEPA (2025)](https://arxiv.org/abs/2507.19457).
