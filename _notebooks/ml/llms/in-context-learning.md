---
title: In-Context Learning and Prompting
status: seed
updated: 2026-12-25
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
Nothing in pretraining asks for ICL explicitly, yet the next-token objective rewards it. The web is full of documents that contain repeated structure: lists of question–answer pairs, tables, glossaries, code with test cases, translated sentence pairs. To predict the next entry well, a model gains from inferring what the earlier entries have in common and continuing the pattern. A few complementary views of what happens:

- **Implicit task inference.** One can read ICL as Bayesian inference over a latent "task" or "document type": the demonstrations are evidence that sharpens the model's belief about which kind of text this is, and the continuation is predicted under that belief. Each extra demonstration rules out more alternatives, which is why accuracy rises with $$k$$ and then flattens.
- **Induction heads.** Mechanistic studies of small [[Transformer|Transformers]] found pairs of [[Attention|attention]] heads that implement "find the earlier occurrence of the current token, and copy what followed it": a pattern $$[A][B] \dots [A] \to [B]$$. They appear during training at the same point where in-context learning ability jumps, and soft versions of this copying extend to matching by meaning rather than exact tokens.
- **Learning algorithms in the forward pass.** On synthetic tasks such as linear regression, Transformers trained on many prompts of $$(x_i, y_i)$$ pairs learn to predict the next $$y$$ about as well as least squares fitted to the in-context pairs, and constructions show how attention layers can emulate steps of gradient descent on such pairs. This is a proof of capability on toy problems, not a full account of what large models do.

**Scale matters.** In GPT-3's experiments the gap between zero-shot and few-shot performance grew with model size: small models barely used the demonstrations, the largest used them well. This is one reason ICL became important only with large [[Pretraining and Scaling Laws|pretrained]] models. Figure 2 shows the effect on one task.

<figure class="nb-fig">
<img src="/assets/img/notebook/in-context-learning-gpt3-examples-in-context.png" alt="Accuracy in percent against the number of examples in context K, on a log axis from 0 to about 50, for GPT-3 models of 1.3B, 13B and 175B parameters, each with a natural-language prompt (solid) and without one (dashed). The 175B model rises from under 10% at zero-shot to about 45% one-shot and about 67% with many examples; 13B rises slowly to about 25%; 1.3B stays below 5%." width="640" loading="lazy">
<figcaption>Figure 2. In-context learning curves for GPT-3 on a task that asks the model to remove random symbols inserted into a word. The weights never change; only the number of demonstrations K in the prompt does. The 175B model improves steeply with each extra example, the 1.3B model hardly at all. A task description (solid lines) helps most when there are few or no examples and matters little once many are given.
<span class="nb-credit">Source: Brown et al. (2020), <a href="https://arxiv.org/abs/2005.14165">Language Models are Few-Shot Learners</a>, Fig. 1.2.</span></figcaption>
</figure>

## What matters in a prompt
ICL is sensitive to details that would not matter to a person. The effects below are well documented across studies, and worth knowing before trusting any single prompt's accuracy.

- **Format and label space.** Keeping the exact same template for every demonstration and the query ("Review: … Sentiment: …") matters a lot. Experiments with randomly *wrong* labels in the demonstrations (Min et al., 2022) found that accuracy often dropped surprisingly little: much of the benefit comes from showing the input distribution, the label words and the format. Larger models do follow the mapping more, and can even be steered by flipped labels.
- **Order and recency.** Permuting the same demonstrations can change accuracy substantially. Models tend to favour the label of the last demonstrations (recency bias) and the label that appears most often (majority bias).
- **Common-token bias and calibration.** Models also prefer label words that are frequent in pretraining. **Contextual calibration** (Zhao et al., 2021) measures the bias with a content-free query such as "N/A" and divides it out. Suppose the prompt with "N/A" as the query gives $$p(\text{positive}) = 0.7$$, $$p(\text{negative}) = 0.3$$, and a real query gives $$(0.6, 0.4)$$. Divide elementwise by the bias and renormalize: $$(0.6/0.7,\ 0.4/0.3) = (0.857,\ 1.333)$$, i.e. $$(0.39,\ 0.61)$$. The raw prediction said positive; the calibrated one says negative, because 0.6 is *less* positive than this prompt's default.
- **Choice of demonstrations.** Examples similar to the query usually help more than random ones; retrieving them by [[Embeddings|embedding]] similarity is a simple form of [[Retrieval-Augmented Generation|retrieval augmentation]].

### Instructions, system prompts and chat templates
Base models respond best to prompts that look like documents, which is why few-shot demonstrations were needed. [[Instruction Tuning|Instruction-tuned]] and RLHF-trained models have been trained to follow instructions directly, so for them a clear zero-shot instruction often matches or beats few-shot prompting, and demonstrations are mostly used to pin down an output format or a style.

Chat models are trained on conversations serialized with special tokens that mark roles (system, user, assistant) and turn boundaries: the **chat template**. The **system prompt** is a message in the system role that sets persistent behaviour (persona, rules, output format). Using the exact template the model was trained with matters: a prompt that omits or alters the role tokens is out of distribution and can degrade answers in ways that look like model weakness. Libraries apply the template from the model's tokenizer configuration for this reason.

## What a prompt costs
In-context learning is not free; it moves the cost from training time to every inference call.

- **Every call re-reads the demonstrations.** Four demonstrations of 50 tokens add 200 tokens to each request. The prefill cost of a forward pass is about $$2N$$ FLOPs per token for an $$N$$-parameter model ([[FLOPs and Memory of a Transformer]]), so for a 7B model that is about $$2 \cdot 7 \times 10^9 \cdot 200 = 2.8 \times 10^{12}$$ extra FLOPs per call, plus the [[KV Cache]] memory to hold those tokens during decoding. **Prefix caching** in serving systems reuses the KV cache of a shared prompt prefix across requests, which makes long fixed prompts much cheaper ([[Inference Serving]]).
- **Context length** caps $$k$$. Long-context models can take hundreds or thousands of demonstrations, and accuracy often keeps rising (*many-shot* prompting, Agarwal et al., 2024), but the cost of a call grows with every one of them, and very long prompts can dilute attention to the parts that matter.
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
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the lectures on prompting and on post-training (instruction fine-tuning and RLHF).
- [Lilian Weng, Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/): a survey of prompting methods, including how to choose and order demonstrations.
