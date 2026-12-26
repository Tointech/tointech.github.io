---
title: In-Context Learning and Prompting
author: Claude (AI)
status: seed
updated: 2026-12-26
order: 9
tags: [llms, prompting]
aliases: [In-Context Learning, Prompting, Few-Shot]
---
> **Why it matters.** Large language models can learn a new task from a few examples placed in the prompt, with no gradient step at all. Prompting is the cheapest way to adapt a model, and understanding when it works (and when you need [[Fine-Tuning and LoRA|fine-tuning]] instead) is a daily practical skill.

**Builds on:** [[Language Models]] · [[Pretraining and Scaling Laws]] · [[Attention]] · [[Fine-Tuning and LoRA]]<br>**Leads to:** [[Retrieval-Augmented Generation]] · [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]]
{: .nb-path}

## Learning without a gradient step
Show a large language model three lines, "sea otter → loutre de mer", "cheese → fromage", "peppermint →", and it continues with "menthe poivrée". Nobody told it the task was English-to-French translation, and none of its weights changed. The task was *inferred from the prompt*. This is **in-context learning** (ICL), and **prompting** is the practice of exploiting it: specifying a task through the text the model conditions on, instead of through training.

It matters for two reasons. Practically, it is the cheapest way to adapt a model: no data pipeline, no GPUs for training, instant iteration. Scientifically, it is surprising: the model was trained only to predict the next token, yet it behaves as if it can learn a new task from a handful of examples at inference time.

## Zero-, one- and few-shot prompts
The GPT-3 paper (Brown et al., 2020) made the setup precise. A prompt contains:

- an optional natural-language **instruction** ("Translate English to French:");
- $$k$$ **demonstrations**, input–output pairs $$(x_1, y_1), \dots, (x_k, y_k)$$ written in a fixed format;
- the **query** input $$x$$, followed by the start of the output slot.

With $$k = 0$$ this is **zero-shot**, $$k = 1$$ **one-shot**, and $$k$$ from a few up to as many as fit in the context **few-shot**. The model's answer is its continuation, a sample from

$$
p_\theta\big(y \mid \text{instruction},\ x_1, y_1,\ \dots,\ x_k, y_k,\ x\big) ,
$$

with the weights $$\theta$$ fixed. Everything the model "learns" about the task lives in the activations computed from the prompt, and in the [[KV Cache]] that stores them; it disappears when the prompt does.

<figure class="nb-fig">
<svg viewBox="0 0 640 296" width="640" role="img" aria-label="A few-shot prompt with an instruction, demonstrations and a query, and stacked bars showing next-token probability concentrating on the correct label word as demonstrations are added">
<text class="tb" x="10" y="18">prompt (weights frozen)</text>
<rect class="fb" x="10" y="28" width="350" height="26" rx="5"/><rect class="cm" x="10" y="28" width="350" height="26" rx="5"/>
<text class="ts" x="20" y="44">Classify the sentiment of each review.</text>
<rect class="fb" x="10" y="62" width="350" height="40" rx="5"/><rect class="c3" x="10" y="62" width="350" height="40" rx="5"/>
<text class="ts" x="20" y="78">Review: A delight from start to finish.</text>
<text class="ts" x="20" y="93">Sentiment: positive</text>
<rect class="fb" x="10" y="110" width="350" height="40" rx="5"/><rect class="c3" x="10" y="110" width="350" height="40" rx="5"/>
<text class="ts" x="20" y="126">Review: Two hours I will never get back.</text>
<text class="ts" x="20" y="141">Sentiment: negative</text>
<text class="ts" x="20" y="170">⋯ two more demonstrations in the same format ⋯</text>
<rect class="fb" x="10" y="182" width="350" height="40" rx="5"/><rect class="c1 thick" x="10" y="182" width="350" height="40" rx="5"/>
<text class="ts" x="20" y="198">Review: The plot was dull and the acting wooden.</text>
<text class="ts" x="20" y="213">Sentiment:</text>
<text class="ts" x="10" y="240">instruction (grey) · demonstrations (green) · query (blue)</text>
<line class="ax" x1="364" y1="202" x2="402" y2="170"/>
<polygon class="f1" points="402,170 398.5,178.2 393.3,172.1"/>
<text class="tb" x="420" y="18">next-token probability</text>
<rect class="f1" x="425" y="40" width="44" height="54"/>
<text class="ts tc" x="447" y="71">0.30</text>
<rect class="f2" x="425" y="94" width="44" height="18"/>
<text class="ts tc" x="447" y="107">0.10</text>
<rect class="fm" x="425" y="112" width="44" height="108"/>
<text class="ts tc" x="447" y="170">0.60</text>
<text class="ts tc" x="447" y="236">0 demos</text>
<text class="ts tc" x="447" y="251">0.75</text>
<rect class="f1" x="495" y="40" width="44" height="99"/>
<text class="ts tc" x="517" y="93.5">0.55</text>
<rect class="f2" x="495" y="139" width="44" height="36"/>
<text class="ts tc" x="517" y="161">0.20</text>
<rect class="fm" x="495" y="175" width="44" height="45"/>
<text class="ts tc" x="517" y="201.5">0.25</text>
<text class="ts tc" x="517" y="236">1 demo</text>
<text class="ts tc" x="517" y="251">0.73</text>
<rect class="f1" x="565" y="40" width="44" height="154.8"/>
<text class="ts tc" x="587" y="121.4">0.86</text>
<rect class="f2" x="565" y="194.8" width="44" height="18"/>
<text class="ts tc" x="587" y="207.8">0.10</text>
<rect class="fm" x="565" y="212.8" width="44" height="7.2"/>
<text class="ts tc" x="587" y="236">4 demos</text>
<text class="ts tc" x="587" y="251">0.90</text>
<text class="ts" x="400" y="266">↑ P(negative) among the two labels</text>
<rect class="f1" x="400" y="274" width="10" height="10"/>
<text class="ts" x="414" y="283">“ negative”</text>
<rect class="f2" x="478" y="274" width="10" height="10"/>
<text class="ts" x="492" y="283">“ positive”</text>
<rect class="fm" x="556" y="274" width="10" height="10"/>
<text class="ts" x="570" y="283">other tokens</text>
</svg>
<figcaption>Figure 1. Few-shot prompting. The task is specified only by an instruction and demonstrations; the model answers by continuing the pattern. Right: next-token probabilities after “Sentiment:” with 0, 1 and 4 demonstrations (illustrative numbers, not from a specific model). Demonstrations move probability mass from arbitrary continuations onto the label words and sharpen the choice between them.</figcaption>
</figure>

### Reading the answer as a classification
For tasks with a fixed label set, it is common to skip free generation and compare the model's next-token probabilities on the label words only. With label words $$\mathcal{Y}$$ (say " positive" and " negative"), the prediction is

$$
\hat y = \arg\max_{y \in \mathcal{Y}} p_\theta(y \mid \text{prompt}), \qquad \tilde p(y) = \frac{p_\theta(y \mid \text{prompt})}{\sum_{y' \in \mathcal{Y}} p_\theta(y' \mid \text{prompt})} .
$$

Figure 1 shows why demonstrations help in two distinct ways. With the illustrative numbers there, zero-shot puts only $$0.30 + 0.10 = 0.40$$ of the probability on the two label words; the rest goes to other continuations ("The", a newline, "mixed"...). After four demonstrations, 0.96 of the mass is on the labels. Within the labels, $$\tilde p(\text{negative})$$ goes from $$0.30 / 0.40 = 0.75$$ to $$0.86 / 0.96 = 0.90$$. The first effect, learning the *format and label space*, is usually the larger one; the second, learning the *input–label mapping*, is real but smaller.

## Why it works
Nothing in pretraining asks for ICL explicitly, yet the next-token objective rewards it. The web is full of documents that contain repeated structure: lists of question–answer pairs, tables, glossaries, code with test cases, translated sentence pairs. To predict the next entry well, a model gains from inferring what the earlier entries have in common and continuing the pattern. The three subsections below describe what happens inside, at three levels: what is being inferred, which parts of the network do it, and what kind of computation it could be.

**Scale matters.** In GPT-3's experiments the gap between zero-shot and few-shot performance grew with model size: small models barely used the demonstrations, the largest used them well. This is one reason ICL became important only with large [[Pretraining and Scaling Laws|pretrained]] models. Figure 2 shows the effect on one task.

<figure class="nb-fig">
<img src="/assets/img/notebook/in-context-learning-gpt3-examples-in-context.png" alt="Accuracy in percent against the number of examples in context K, on a log axis from 0 to about 50, for GPT-3 models of 1.3B, 13B and 175B parameters, each with a natural-language prompt (solid) and without one (dashed). The 175B model rises from under 10% at zero-shot to about 45% one-shot and about 67% with many examples; 13B rises slowly to about 25%; 1.3B stays below 5%." width="640" loading="lazy">
<figcaption>Figure 2. In-context learning curves for GPT-3 on a task that asks the model to remove random symbols inserted into a word. The weights never change; only the number of demonstrations K in the prompt does. The 175B model improves steeply with each extra example, the 1.3B model hardly at all. A task description (solid lines) helps most when there are few or no examples and matters little once many are given.
<span class="nb-credit">Source: Brown et al. (2020), <a href="https://arxiv.org/abs/2005.14165">Language Models are Few-Shot Learners</a>, Fig. 1.2.</span></figcaption>
</figure>

### Locating a task: a Bayesian view
Think of pretraining as having taught the model many tasks $$t$$, each with a prior $$p(t)$$ (how common it is). The demonstrations $$S$$ are evidence about which one this document contains, and the prediction averages over what remains plausible, exactly as in [[Bayes' Theorem]]:

$$
p(y \mid x, S) = \sum_t p(y \mid x, t)\, p(t \mid S), \qquad p(t \mid S) \propto p(t) \prod_{i=1}^{k} p(y_i \mid x_i, t) .
$$

**By hand (invented numbers).** The model considers three rules: *square* (prior 0.5), *triple* (0.3) and *add six* (0.2). An example matches the true rule with probability 0.9; any one particular wrong answer has probability 0.01.

- First demonstration: "3 → 9". All three rules give 9, so the posterior is still $$(0.5,\ 0.3,\ 0.2)$$. The example is correct and teaches nothing.
- Second demonstration: "2 → 8". Only *add six* fits. The weights become $$0.5 \cdot 0.01 = 0.005$$, $$0.3 \cdot 0.01 = 0.003$$ and $$0.2 \cdot 0.9 = 0.18$$, so *add six* now has $$0.18 / 0.188 \approx 0.96$$ of the belief, and "10 →" is completed with 16.

Nothing was learned from scratch; a known rule was *located*. This explains why a couple of well-chosen examples can be enough, why extra ones soon add little, and why an example that separates the candidate tasks is worth more than several that do not. Xie et al. (2022) prove that a model trained on documents with such a hidden topic does in-context learning, in a simplified synthetic setting. The view is weaker for tasks that no document contained, where the model does have to pick up the mapping from the examples.

### Induction heads: the circuit
Which part of a [[Transformer]] could do this? The best understood piece is the **induction head**, a pair of [[Attention|attention]] heads in two different layers that completes the pattern $$[A][B] \dots [A] \to [B]$$ (Figure 3). A head in an early layer copies into each position a note about the token just before it. A head in a later layer then uses the current token as its query, finds the position whose note matches, and copies the token standing there.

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

Olsson et al. (2022) found that these heads form in a narrow window early in training, about 2.5 to 5 billion tokens in, at the same moment that models start to benefit from a long context. One-layer models, which cannot build the two-step circuit, never show the jump. Some of the same heads also match by meaning rather than by exact token, for example across translations.

Copying is not the whole story for few-shot prompts. In larger models, a small set of heads summarises the demonstrations into a vector that says which task this is: a **task vector** or **function vector**. Hendel et al. (2023) took such a vector from a few-shot prompt and inserted it into a prompt with *no* demonstrations. The model kept about 80–90% of its few-shot accuracy, against 10–20% without the vector. Across 12 models, disabling these heads hurt few-shot accuracy much more than disabling induction heads (Yin and Steinhardt, 2025). So the demonstrations work much like evidence compressed into "the task is X", as the Bayesian view suggests.

### Is it gradient descent in disguise?
Attention can also *run* a learning algorithm. Take a linear model $$\hat y = W x$$, start at $$W = 0$$, and make one [[Gradient Descent|gradient step]] of size $$\eta$$ on the squared error $$\frac{1}{2N}\sum_i \lVert W x_i - y_i \rVert^2$$ of the demonstrations. The new weights are $$W_1 = \frac{\eta}{N}\sum_i y_i x_i^\top$$, so the prediction for the query is

$$
\hat y = W_1 x = \frac{\eta}{N} \sum_{i=1}^{N} y_i\, (x_i^\top x) .
$$

This is an attention layer without the softmax: the query is $$x$$, the keys are $$x_i$$, the values are $$y_i$$. For the demonstrations $$(1, 2)$$ and $$(2, 4)$$, the query $$x = 3$$ and $$\eta = 0.4$$, it gives $$\frac{0.4}{2}(2 \cdot 3 + 4 \cdot 6) = 6$$, the right answer for $$y = 2x$$, with no weight changed. Transformers trained on such regression problems do end up close to this solution (von Oswald et al., 2022).

That shows what attention *can* do, not what a model pretrained on text *does*. Shen et al. (2023) point out that a full gradient step sums over the examples, so their order cannot matter, whereas in-context learning is very sensitive to order. In LLaMA-7B the two also changed the outputs differently. They call the equivalence an open hypothesis, and that is a fair summary today.

## What matters in a prompt
ICL is sensitive to details that would not matter to a person. The effects below are well documented across studies, and worth knowing before trusting any single prompt's accuracy.

- **Format and label space.** Keeping the exact same template for every demonstration and the query ("Review: … Sentiment: …") matters a lot. Min et al. (2022) replaced the labels in the demonstrations with random ones and accuracy fell by only 0–5 points in nearly all of 12 models. Replacing the inputs by unrelated sentences, or the label words by random words, cost up to 16 points. So much of the benefit comes from showing the kind of input, the label words and the format. Even harmless-looking formatting counts: across ten equivalent formats (separators, spacing, capitals) the best and worst differed by a median of 7.5 points (Sclar et al., 2023).
- **Wrong labels and model size.** Larger models do follow the mapping. With every label flipped, small models kept answering by the usual meaning of the words, while a large one (text-davinci-002) followed the flip and fell from 90.3% to 22.5% accuracy against the true labels (Wei et al., 2023). Do not read "random labels barely hurt" as "labels do not matter".
- **Order and recency.** Reordering the same four demonstrations moved a small GPT-3 model between 54.3% and 93.4% on sentiment classification (Zhao et al., 2021). Models favour the label that appears most often (majority bias) and the label of the last demonstrations (recency bias), and the second can outweigh the first: after three positive examples and one final negative one, that model answered negative nearly 90% of the time. These numbers are from 2021 models; with a new one, measure it by shuffling your examples.
- **Common-token bias and calibration.** Models also prefer label words that are frequent in pretraining. **Contextual calibration** (Zhao et al., 2021) measures the bias with a content-free query such as "N/A" and divides it out. Suppose the prompt with "N/A" as the query gives $$p(\text{positive}) = 0.7$$, $$p(\text{negative}) = 0.3$$, and a real query gives $$(0.6, 0.4)$$. Divide elementwise by the bias and renormalize: $$(0.6/0.7,\ 0.4/0.3) = (0.857,\ 1.333)$$, i.e. $$(0.39,\ 0.61)$$. The raw prediction said positive; the calibrated one says negative, because 0.6 is *less* positive than this prompt's default.
- **Choice of demonstrations.** Examples similar to the query usually help more than random ones; retrieving them by [[Embeddings|embedding]] similarity is a simple form of [[Retrieval-Augmented Generation|retrieval augmentation]].

### Instructions, system prompts and chat templates
Base models respond best to prompts that look like documents, which is why few-shot demonstrations were needed. [[Instruction Tuning|Instruction-tuned]] and RLHF-trained models have been trained to follow instructions directly, so for them a clear zero-shot instruction often matches or beats few-shot prompting, and demonstrations are mostly used to pin down an output format or a style.

Chat models are trained on conversations serialized with special tokens that mark roles (system, user, assistant) and turn boundaries: the **chat template**. The **system prompt** is a message in the system role that sets persistent behaviour (persona, rules, output format). Using the exact template the model was trained with matters: a prompt that omits or alters the role tokens is out of distribution and can degrade answers in ways that look like model weakness. Libraries apply the template from the model's tokenizer configuration for this reason.

## Prompting today
### Reasoning models need less scaffolding
A model trained to reason ([[Reasoning and Chain-of-Thought]]) already writes its own intermediate steps, so two classic tricks lose value. OpenAI's guide for its reasoning models says that "think step by step" is unnecessary and can sometimes hurt, and advises trying without examples first. On medical exam questions, few-shot prompting was neutral or harmful for o1-preview (Nori et al., 2024). What still helps is what a new colleague would need: the goal, the constraints, the relevant material, and what a good answer looks like.

Examples remain a good way to show a *format* or *style*. Here the vendors differ: Anthropic recommends 3–5 varied examples, and Google advises always including some. Treat that as a reason to test on your own task.

### Let a program search for the prompt
If you have a metric and a set of labelled inputs, choosing a prompt is an optimization problem, and a program can do it. Tools such as DSPy and optimizers such as **GEPA** (Agrawal et al., 2025) run a loop:

1. Run the current prompt on a small batch and score the outputs.
2. Show a language model the failures, with feedback in words ("the date was in the wrong format"), and ask it to rewrite the instruction.
3. Keep the new prompt if it scores better on validation examples; repeat.

The feedback in words is the point: it says *what* went wrong, where a reward is only a number. On six tasks GEPA beat [[Reinforcement Learning for Reasoning|reinforcement learning]] by 6% on average, with up to 35 times fewer runs. It is not a sure win. In a 2026 test on two newer reasoning models, GEPA raised one model from 0.828 to 0.904 on math problems but improved neither on multi-step question answering, and one gain made on validation data (with another optimizer) turned into a loss on held-out data (Giummarra, 2026). An optimized prompt is a fitted model: it can overfit, so keep a test set it never saw ([[Train, Validation and Test Sets]]).

### From prompts to context engineering
In an application, the text you type is a small part of what the model reads. The rest is retrieved documents, tool descriptions and results, conversation history and notes. **Context engineering** is deciding, at every call, which tokens go in. Anthropic's guide states the goal as the smallest set of high-signal tokens that gives the desired result, because irrelevant tokens compete for attention ([[Long Context]]). In practice: retrieve only what the step needs, drop old tool outputs, summarise a long history, and put the fixed part first so that it can be cached.

## What a prompt costs
In-context learning is not free; it moves the cost from training time to every inference call.

- **Every call re-reads the demonstrations.** Four demonstrations of 50 tokens add 200 tokens to each request. The prefill cost of a forward pass is about $$2N$$ FLOPs per token for an $$N$$-parameter model ([[FLOPs and Memory of a Transformer]]), so for a 7B model that is about $$2 \cdot 7 \times 10^9 \cdot 200 = 2.8 \times 10^{12}$$ extra FLOPs per call, plus the [[KV Cache]] memory to hold those tokens during decoding. **Prefix caching** in serving systems reuses the KV cache of a shared prompt prefix across requests, which makes long fixed prompts much cheaper ([[Inference Serving]]).
- **Context length** caps $$k$$. Long-context models can take hundreds or thousands of demonstrations, and accuracy often keeps rising (*many-shot* prompting). With 997 translation pairs in the prompt, Gemini 1.5 Pro translated into Bemba, a language with little web text, 15.3% better than with one pair; hundreds of examples could also overcome flipped labels that a few could not (Agarwal et al., 2024). But the cost of a call grows with every one of them, and very long prompts can dilute attention to the parts that matter.
- **No lasting learning.** The model forgets the task when the prompt is gone, and it cannot absorb more examples than fit in the window.
- **Brittleness.** Accuracy can swing with wording, order and template; evaluate prompts on a held-out set, as you would a model.

## Prompting or fine-tuning?
Start with prompting: it is the fastest way to find out whether the model can do the task at all. Move to [[Fine-Tuning and LoRA|fine-tuning]] when (a) you have hundreds or more labelled examples, which training pays for once and a long prompt pays for on every call; (b) you need consistently reliable formatting or behaviour that prompting gets right only most of the time; (c) the per-call cost or latency of long prompts matters at your volume; or (d) the task needs knowledge or a skill the model does not have, which a few examples cannot teach. If the gap is missing *facts* rather than missing *skill*, [[Retrieval-Augmented Generation|retrieval]] is usually the better tool. In practice the approaches combine: fine-tune for format and skill, retrieve for facts, prompt for the specific request.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">With the content-free query "N/A" a prompt gives $$p(\text{positive}) = 0.8$$ and $$p(\text{negative}) = 0.2$$; a real review gives $$(0.7, 0.3)$$. What does contextual calibration predict?</summary>

Divide elementwise by the bias: $$(0.7/0.8,\ 0.3/0.2) = (0.875,\ 1.5)$$, then renormalize by the sum 2.375 to get about $$(0.37,\ 0.63)$$. The calibrated prediction is negative, because 0.7 is less positive than this prompt's default of 0.8.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Nobody trains a language model to learn from demonstrations. Why does next-token prediction produce this ability anyway?</summary>

Web text is full of repeated structure: lists of question–answer pairs, tables, glossaries, translated sentence pairs. Predicting the next entry well rewards inferring what the earlier entries have in common and continuing the pattern, which is exactly what a few-shot prompt asks for (see [Why it works](#why-it-works)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Half the labels in a set of demonstrations turn out to be wrong. Should you expect few-shot accuracy to collapse?</summary>

Often not by much. Experiments with randomly wrong labels found that much of the benefit of demonstrations comes from showing the format, the label words and the kind of inputs, not the exact input–label mapping. Larger models do follow the mapping more, so fix the labels anyway (see [What matters in a prompt](#what-matters-in-a-prompt)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ten demonstrations of 40 tokens each are added to every request to a 7B model. Roughly how many extra prefill FLOPs does each call cost, and what avoids paying them every time?</summary>

About $$2N$$ FLOPs per token: $$2 \cdot 7 \times 10^9 \cdot 400 = 5.6 \times 10^{12}$$ extra FLOPs per call, plus KV cache memory for those 400 tokens. Prefix caching in the serving system reuses the KV cache of the shared demonstrations across requests (see [What a prompt costs](#what-a-prompt-costs)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You have 5,000 labelled support tickets, need output in an exact format every time, and expect millions of calls a day. Prompting or fine-tuning?</summary>

Fine-tuning. Even if a very long context could hold all 5,000 examples, every one of those millions of calls would pay to read them, in money and in latency, while training pays once. You also need behaviour that prompting gets right only most of the time. Prompting is still the quick first test of whether the model can do the task at all (see [Prompting or fine-tuning?](#prompting-or-fine-tuning)).

</details>

## Learn more
- [Brown et al., Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165): the zero-, one- and few-shot evaluation setup and how in-context learning grows with model size.
- [Xie and Min, How does in-context learning work?](https://ai.stanford.edu/blog/understanding-incontext/) (Stanford AI Lab blog): the Bayesian view and the random-label experiments, explained by their authors.
- [Olsson et al., In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html): the evidence for induction heads, with interactive figures.
- [Shen et al., Do pretrained Transformers Learn In-Context by Gradient Descent?](https://arxiv.org/abs/2310.08540): a clear critique of the gradient-descent view.
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the lectures on prompting and on post-training (instruction fine-tuning and RLHF).
- [Lilian Weng, Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/): a survey of prompting methods, including how to choose and order demonstrations.
- [Agrawal et al., GEPA](https://arxiv.org/abs/2507.19457): automatic prompt optimization by reflecting on failures.
- [Anthropic, Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents): what to put in the context, and what to leave out.
