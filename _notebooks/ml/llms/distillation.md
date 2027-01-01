---
title: Knowledge Distillation
updated: 2027-01-01
order: 10
tags: [llms, training]
aliases: [Distillation, Teacher-Student]
---

> **Why it matters.** The best model is rarely the one you can afford to serve. Distillation trains a small **student** to imitate a large **teacher**, and the student learns far more from the teacher's full predicted distribution, or from text the teacher writes, than from the original labels alone. Most small open LLMs today are partly distilled, from logit matching in pretraining to fine-tuning on a stronger model's outputs.

**Builds on:** [[Cross-Entropy and KL Divergence]] · [[Softmax]] · [[Language Models]] · [[Fine-Tuning and LoRA]] · [[RLHF and DPO]] · [[Reasoning and Chain-of-Thought]]<br>**Leads to:** [[Evaluating LLMs]] · [[Quantization]] · [[Inference Serving]]
{: .nb-path}

## What a label throws away

An image classifier sees a photo of a cat and outputs probabilities over four classes: cat 0.908, dog 0.075, fox 0.017, car 0.001. The training label says only "cat". The teacher's output says more: this cat looks somewhat like a dog, a bit like a fox, and nothing like a car. Another cat photo might give fox more mass than dog. Hinton, Vinyals and Dean (2015) called this information **dark knowledge**: the relative probabilities of the wrong classes describe how the teacher generalizes, and a student trained to reproduce them learns that similarity structure without having to discover it from data.

Three reasons a student learns more from soft targets than from labels:

- **More information per example.** A one-hot label says which class is right. A distribution over $$K$$ classes says how plausible every class is, so each example constrains all $$K$$ outputs of the student instead of one.
- **Less noisy targets.** A label is one sample from the true conditional distribution; the teacher's prediction is an estimate of that distribution itself. Training on it is like training on averaged labels, so gradients vary less from example to example.
- **The teacher has already done the hard part.** It has found a function that fits the data; the student only has to approximate a smooth function on the inputs it is shown, which can be done with less capacity than learning from scratch.

## Soft targets and temperature

The teacher's distribution is often too sharp to be useful. At temperature 1 the cat example has dog at 0.075 and car at 0.001: the information about car versus fox lives in probabilities so small that they barely affect a cross-entropy loss. Hinton et al. therefore soften both teacher and student with the same temperature $$T$$, as in [[Temperature|sampling]]:

$$
p_i^{(T)} = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}, \qquad q_i^{(T)} = \frac{e^{v_i/T}}{\sum_j e^{v_j/T}} ,
$$

where $$z$$ are the teacher's logits and $$v$$ the student's. For teacher logits $$z = (5, 2.5, 1, -2)$$ over (cat, dog, fox, car):

| $$T$$ | cat | dog | fox | car | entropy (bits) |
|---|---|---|---|---|---|
| 1 | 0.908 | 0.075 | 0.017 | 0.001 | 0.51 |
| 2 | 0.689 | 0.197 | 0.093 | 0.021 | 1.27 |
| 4 | 0.481 | 0.258 | 0.177 | 0.084 | 1.75 |

At $$T = 4$$ the ordering cat > dog > fox > car is still there, but every class now carries enough mass to shape the loss.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["cat","dog","fox","car"],"logits":[5,2.5,1,-2],"temperature":1}'></div>
<figcaption>Try it: the teacher logits from the table. At T = 1 almost all mass is on cat and the wrong classes are nearly invisible. Raise the temperature to 4 and the dark knowledge appears: dog, fox and car keep their order, with probabilities large enough for a student to learn from.</figcaption>
</figure>

The student is trained on a weighted sum of two losses: the usual cross-entropy with the true label $$y$$ at temperature 1, and the divergence from the softened teacher,

$$
\mathcal{L} = \alpha \, \big(-\log q_y^{(1)}\big) + (1 - \alpha)\, T^2\, \mathrm{KL}\big(p^{(T)} \,\Vert\, q^{(T)}\big) .
$$

At test time the student runs at $$T = 1$$. The factor $$T^2$$ looks arbitrary; it comes from the gradient.

### Where the T² comes from

Softening has a side effect: the higher the temperature, the weaker the gradient that the soft loss sends to the student. In the worked numbers below, going from $$T = 1$$ to $$T = 4$$ makes it about 14 times smaller. Without a correction, raising $$T$$ would also make the teacher count for less in the weighted sum.

The gradient shrinks for two reasons, and each gives about one factor $$1/T$$:

1. The logits are divided by $$T$$, so a change in a logit has only $$1/T$$ of its usual effect.
2. The softened probabilities of teacher and student move closer together, so there is less difference left to correct.

For $$K$$ classes and a $$T$$ much larger than the logits, the gradient with respect to the student logit $$v_i$$ becomes

$$
\frac{\partial \mathcal{L}_{\text{soft}}}{\partial v_i} \approx \frac{1}{T} \cdot \frac{v_i - z_i}{K T} = \frac{1}{K T^2}\,\big(v_i - z_i\big) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">The calculation</summary>

Write $$\mathcal{L}_{\text{soft}} = \mathrm{KL}(p^{(T)} \,\Vert\, q^{(T)}) = \sum_i p_i \log p_i - \sum_i p_i \log q_i$$ (dropping the superscripts). The first sum does not depend on the student, so the gradient is that of the cross-entropy. The softmax–cross-entropy gradient with respect to its inputs is "predicted minus target" ([[Softmax#Why the gradient is predicted minus true|derived in Softmax]]), and the inputs here are $$v_i / T$$, so the chain rule adds a factor $$1/T$$:

$$
\frac{\partial \mathcal{L}_{\text{soft}}}{\partial v_i} = \frac{1}{T}\,\big(q_i - p_i\big) .
$$

Now look at high temperature, $$T$$ much larger than the logits. Use $$e^{x} \approx 1 + x$$ for small $$x$$, and assume the logits of each model have mean zero over the $$K$$ classes (adding a constant to all logits changes no probability, so this is free):

$$
q_i = \frac{e^{v_i/T}}{\sum_j e^{v_j/T}} \approx \frac{1 + v_i/T}{K + \sum_j v_j / T} = \frac{1 + v_i/T}{K} .
$$

The same holds for $$p_i$$ with $$z_i$$. Substituting gives the formula above.

</details>

Two conclusions. First, at high temperature distillation becomes **logit matching**: this is the gradient of $$\frac{1}{2 K T^2} \sum_i (v_i - z_i)^2$$, a squared error between student and teacher logits. Second, the gradient shrinks like $$1/T^2$$. Multiplying the soft loss by $$T^2$$ cancels that, so the balance between the two terms set by $$\alpha$$ does not change when you change $$T$$.

**Checking it with numbers.** Use the teacher logits from above and take student logits $$v = (4, 4, 1, 0)$$, which wrongly tie cat and dog. The gradient of the soft loss is:

| | cat | dog | fox | car | norm |
|---|---|---|---|---|---|
| $$T = 1$$ | −0.425 | 0.409 | 0.007 | 0.008 | 0.59 |
| $$T = 4$$ | −0.032 | 0.024 | −0.003 | 0.012 | 0.042 |
| $$T = 4$$, multiplied by $$T^2 = 16$$ | −0.52 | 0.38 | −0.04 | 0.18 | 0.67 |

At $$T = 4$$ the gradient is about 14 times smaller, close to $$T^2 = 16$$. Multiplying by 16 brings it back to about the size it had at $$T = 1$$.

The direction changes too. At $$T = 1$$ the gradient on fox and car is about 2% of the gradient on cat, so the student learns almost nothing about them. At $$T = 4$$ the car entry is a third of the cat entry and pushes the student's car logit down toward the teacher's. That is the dark knowledge being transferred.

In practice $$T$$ between 1 and about 5 is common, and when the teacher is strong the soft term usually gets most of the weight. For language models, $$T = 1$$ with no hard-label term at all is common: the teacher's next-token distribution is already spread over many plausible tokens.

Figure 1 runs the whole recipe on a small real problem: a teacher network for handwritten digits, distilled into a student with 16 times fewer parameters.

<figure class="nb-fig">
<img src="/assets/img/notebook/distillation-digits.png" alt="Three panels on the scikit-learn handwritten digits. a: 10 by 10 heat map of the teacher's average softened output at temperature 4 for each true digit (rows) over the ten classes (columns), off-diagonal cells in shades of blue, diagonal values printed in grey between 0.45 and 0.73; the darkest off-diagonal cells are 8 to 9, 1 to 8 and 3 to 9. b: student test accuracy against the number of training images from 20 to 1203 on a log axis; trained on the teacher's soft targets at T = 4 (dark blue) the student is far above the one-hot-label student (red) at small n, 0.86 against 0.67 at 20 images and 0.94 against 0.77 at 50, with soft targets at T = 1 (light blue) in between; all curves meet near the teacher's dashed line at 0.97 with the full training set. c: student test accuracy at 50 images against temperature 1 to 32 on a log axis, rising from 0.82 at T = 1 to about 0.94 at T = 8 and flat after that, far above the one-hot line at 0.77 and below the teacher's dashed line." loading="lazy">
<figcaption>Figure 1. Distillation on handwritten digits: a teacher with 19,210 parameters, a student with 1,210. (a) What the teacher says at T = 4 about each digit: its mistakes have a pattern, since an 8 looks most like a 9. (b) With only 50 images, the student reaches 93.5% from the teacher's soft targets but 77.2% from plain labels; with all the images they meet. (c) At 50 images, a higher temperature helps up to about T = 8 and then makes no difference. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: scikit-learn digits (UCI Optical Recognition of Handwritten Digits, Alpaydin and Kaynak 1998, CC BY 4.0). Figure drawn for this notebook.</span></figcaption>
</figure>

### Distilling BERT

DistilBERT (Sanh et al., 2019) is the standard small example. It halves BERT's layers, initializes the student from every other teacher layer, and trains with the soft-target loss plus the usual masked-language-modelling loss and a term that aligns hidden states. The paper reports a model 40% smaller and 60% faster that keeps 97% of BERT's language-understanding performance. The recipe (smaller copy of the teacher, initialized from its weights, soft targets on the pretraining data) carries over to modern LLMs: Gemma 2's smaller models, for example, were pretrained against a larger teacher's next-token distributions instead of one-hot next tokens.

## Distilling sequences

For a [[Language Models|language model]] the output is a sequence $$y = (y_1, \dots, y_n)$$, and the teacher defines a distribution $$P(y \mid x) = \prod_t p(y_t \mid y_{<t}, x)$$ over exponentially many sequences. The student $$Q$$ factorizes the same way. Which divergence between $$P$$ and $$Q$$ should we minimize, and on which sequences?

### A sequence KL is a sum of token KLs

Start with the forward KL between whole sequences. It compares the probabilities of every possible sequence, which are far too many to list. But it splits into KLs between next-token distributions, which are easy to compute.

A tiny example shows how. Every token is A or B, and a sequence has two tokens:

| Probability of A | teacher $$p$$ | student $$q$$ | token KL |
|---|---|---|---|
| first token | 0.8 | 0.6 | 0.092 |
| second token, after A | 0.9 | 0.6 | 0.226 |
| second token, after B | 0.5 | 0.5 | 0 |

Computed directly over the four sequences AA, AB, BA and BB, the KL is 0.273. The token KLs give the same number: $$0.092 + 0.8 \cdot 0.226 + 0.2 \cdot 0 = 0.273$$. The weights 0.8 and 0.2 are how often the *teacher* starts with A or with B.

For the general case, expand the log of each product into a sum:

$$
\mathrm{KL}(P \,\Vert\, Q) = \mathbb{E}_{y \sim P}\left[ \log \frac{P(y \mid x)}{Q(y \mid x)} \right]
$$

$$
= \mathbb{E}_{y \sim P}\left[ \sum_t \log \frac{p(y_t \mid y_{<t}, x)}{q(y_t \mid y_{<t}, x)} \right]
$$

$$
= \sum_t \mathbb{E}_{y_{<t} \sim P}\, \mathbb{E}_{y_t \sim p(\cdot \mid y_{<t})}\left[ \log \frac{p(y_t \mid y_{<t}, x)}{q(y_t \mid y_{<t}, x)} \right]
$$

$$
= \sum_t \mathbb{E}_{y_{<t} \sim P}\Big[ \mathrm{KL}\big(p(\cdot \mid y_{<t}, x) \,\Vert\, q(\cdot \mid y_{<t}, x)\big) \Big] .
$$

The third line splits the expectation over the whole sequence into one over the prefix and one over the next token given the prefix (the tower rule). The result: the sequence-level KL is the token-level KL summed over positions, **with prefixes drawn from the teacher**. The same algebra with $$P$$ and $$Q$$ swapped gives the reverse KL as a sum of token-level reverse KLs with **prefixes drawn from the student**.

So every LLM distillation method answers two questions: where do the prefixes come from (fixed data, the teacher, the student), and which divergence is applied per token. Figure 2 shows the three main answers.

<figure class="nb-fig">
<svg viewBox="0 0 600 284" width="600" role="img" aria-label="Three ways to distill a language model: logit distillation on fixed text, sequence-level distillation on teacher outputs, and on-policy distillation on student outputs">
<text class="tb" x="10" y="24">1. Logit distillation: prefixes from the data, forward KL per token</text>
<rect class="fm" x="10" y="34" width="184" height="40" rx="5"/>
<text class="t tc" x="102" y="59">text from the dataset</text>
<rect class="fm" x="206" y="34" width="184" height="40" rx="5"/>
<text class="t tc" x="298" y="51">teacher: next-token</text>
<text class="ts tc" x="298" y="67">distribution p per position</text>
<rect class="fm" x="402" y="34" width="184" height="40" rx="5"/>
<text class="t tc" x="494" y="51">student: match it</text>
<text class="ts tc" x="494" y="67">minimize KL(p ‖ q)</text>
<line class="ax" x1="196" y1="54" x2="200" y2="54"/>
<polygon class="f1" points="205,54 198,50 198,58"/>
<line class="ax" x1="392" y1="54" x2="396" y2="54"/>
<polygon class="f1" points="401,54 394,50 394,58"/>
<text class="tb" x="10" y="108">2. Sequence-level: train on what the teacher writes</text>
<rect class="fm" x="10" y="118" width="184" height="40" rx="5"/>
<text class="t tc" x="102" y="143">prompt x</text>
<rect class="fm" x="206" y="118" width="184" height="40" rx="5"/>
<text class="t tc" x="298" y="135">teacher writes ŷ</text>
<text class="ts tc" x="298" y="151">(sampled or beam search)</text>
<rect class="fm" x="402" y="118" width="184" height="40" rx="5"/>
<text class="t tc" x="494" y="135">student: SFT on ŷ</text>
<text class="ts tc" x="494" y="151">cross-entropy −log q(ŷ)</text>
<line class="ax" x1="196" y1="138" x2="200" y2="138"/>
<polygon class="f1" points="205,138 198,134 198,142"/>
<line class="ax" x1="392" y1="138" x2="396" y2="138"/>
<polygon class="f1" points="401,138 394,134 394,142"/>
<text class="tb" x="10" y="192">3. On-policy: the student writes, the teacher grades each token</text>
<rect class="fm" x="10" y="202" width="184" height="40" rx="5"/>
<text class="t tc" x="102" y="227">prompt x</text>
<rect class="fm" x="206" y="202" width="184" height="40" rx="5"/>
<text class="t tc" x="298" y="219">student writes y</text>
<text class="ts tc" x="298" y="235">(including its mistakes)</text>
<rect class="fm" x="402" y="202" width="184" height="40" rx="5"/>
<text class="t tc" x="494" y="219">teacher scores y</text>
<text class="ts tc" x="494" y="235">per-token KL(q ‖ p)</text>
<line class="ax" x1="196" y1="222" x2="200" y2="222"/>
<polygon class="f1" points="205,222 198,218 198,226"/>
<line class="ax" x1="392" y1="222" x2="396" y2="222"/>
<polygon class="f1" points="401,222 394,218 394,226"/>
<path class="c2 dash" d="M494,242 L494,258 L298,258 L298,250"/>
<polygon class="f2" points="298,243 294,251 302,251"/>
<text class="ts tc" x="396" y="272">gradient step on the student, then sample again</text>
</svg>
<figcaption>Figure 2. Three ways to distill a language model. (1) Run the teacher on existing text and match its full next-token distribution at every position. (2) Let the teacher write answers and fine-tune the student on them like ordinary data. (3) Let the student write, have the teacher score every token of what it wrote, update the student, and repeat.</figcaption>
</figure>

### Logit distillation on fixed text

The direct translation of Hinton's recipe: take ordinary text (pretraining or fine-tuning data), run both models over it with [[Language Models#Teacher forcing|teacher forcing]], and at every position minimize $$\mathrm{KL}(p \,\Vert\, q)$$ between the two next-token distributions. It is cheap per token (one teacher forward pass) and gives the student a full distribution at every position. Two practical limits. Teacher and student must share a [[Tokenization|tokenizer]], or the distributions live on different vocabularies. And storing teacher outputs is expensive: a full distribution over a 256,000-token vocabulary in 16 bits is 512 KB per token, about 512 PB for a trillion tokens, so teachers are either run online during training or only their top-$$k$$ probabilities are stored.

The prefixes here come from the data, not from either model. That is neither of the two KLs above exactly, and it leaves a gap that the next two methods address.

### Sequence-level distillation

Kim and Rush (2016) asked for the sequence-level forward KL itself. Up to a constant (the teacher's entropy), minimizing it means minimizing

$$
-\sum_{y} P(y \mid x)\, \log Q(y \mid x) ,
$$

a sum over all sequences: intractable. Two approximations make it easy. Replace $$P$$ by samples $$\hat y \sim P$$: a Monte Carlo estimate ([[Sampling and Monte Carlo]]). Or replace $$P$$ by a point mass at its mode, found approximately by beam search, as Kim and Rush did. Either way the loss becomes

$$
-\log Q(\hat y \mid x) ,
$$

ordinary [[Fine-Tuning and LoRA|supervised fine-tuning]] on teacher outputs. In their machine-translation experiments, students trained on the teacher's beam outputs did better than students of the same size trained on the human references, plausibly because the teacher's outputs are more consistent and easier to fit than varied human translations.

This is what is now usually called **synthetic-data distillation**, and it powers much of the open-model ecosystem:

- **Instruction following.** Alpaca fine-tuned LLaMA 7B on 52,000 instruction–response pairs written by an OpenAI model; Vicuna used conversations users had shared from ChatGPT. Both reached surprisingly chat-like behaviour from tiny datasets.
- **Reasoning.** DeepSeek-R1's report fine-tuned smaller Qwen and Llama models on roughly 800,000 samples generated by R1, including long reasoning traces, and found that this gave small models stronger reasoning than running RL on them directly ([[Reasoning and Chain-of-Thought]]).
- **Data generation at scale.** Strong models write textbook-style explanations, exercises, rewritten documents and filtered answers that become pretraining or fine-tuning data for smaller models.

Its advantages are practical. It needs only the teacher's text, so the teacher can be behind an API and tokenizers can differ. The teacher's outputs can be filtered (keep only answers that pass unit tests or match a known result), which makes the student better than a plain imitation of the teacher. Its weaknesses: one sample per prompt carries far less information than a distribution per token, the student inherits the teacher's errors and style, and the terms of use of some commercial models forbid training competing models on their outputs.

### On-policy distillation

Both methods so far train the student on prefixes it did not write. At inference it conditions on its own outputs, and after its first deviation from anything the teacher would write, it is in territory it was never trained on. Errors then compound, the same exposure problem as in [[LLM Agents and Tool Use#Why errors compound|long agent trajectories]].

On-policy distillation (for example GKD, Agarwal et al. 2024, and MiniLLM, Gu et al. 2024) fixes the prefix distribution: sample $$y \sim Q$$ from the student, run the teacher on it, and minimize a per-token divergence between teacher and student at every position of the student's own text. By the decomposition above, using the reverse KL $$\mathrm{KL}(q \,\Vert\, p)$$ per token on student samples is the sequence-level reverse KL $$\mathrm{KL}(Q \,\Vert\, P)$$, which can be rewritten as

$$
-\mathrm{KL}(Q \,\Vert\, P) = \mathbb{E}_{y \sim Q}\Big[\sum_t \log p(y_t \mid y_{<t}, x)\Big] + H(Q) .
$$

Maximizing this is reinforcement learning ([[Policy Gradients]]) in which every token earns the reward "log-probability the teacher assigns to it", plus an entropy bonus. Compare RLHF ([[RLHF and DPO]]): one scalar reward for a whole answer from a reward model. Here the reward is dense, one per token, which makes learning far more sample-efficient, and the teacher can tell the student exactly where it went wrong.

**Why reverse KL for a small student.** A teacher's distribution often has several modes, such as different valid phrasings or solution paths. A small student may not be able to represent all of them. Suppose a prompt has two good answers, X and Y, and the teacher gives each of them 0.49 and gives 0.02 to a mixture of the two, which is wrong. The student can only do one of two things (numbers invented for this example):

| Student | X | mixture | Y | forward KL | reverse KL |
|---|---|---|---|---|---|
| spreads out | 0.30 | 0.40 | 0.30 | 0.42 | 0.90 |
| commits to X | 0.96 | 0.02 | 0.02 | 1.24 | 0.58 |

Forward KL prefers the first student, because it punishes the second for almost never writing Y. But the first student writes the wrong mixture 40% of the time. Reverse KL prefers the second student: it punishes a student mainly for writing what the teacher finds unlikely, and lets it leave Y out. This is the mass-covering versus mode-seeking trade-off of [[Cross-Entropy and KL Divergence#Forward and reverse KL|forward and reverse KL]], now at the level of whole answers.

**What it costs.** The student must generate during training, which is slower than teacher forcing on fixed text. The teacher must also give a probability for every token the student wrote, so an API that returns only text is not enough, and the two models normally have to share a tokenizer.

**One after the other.** Sequence-level and on-policy distillation work well in sequence. First fine-tune the student on answers the teacher wrote, so that its own answers start to look like the teacher's; then switch to on-policy distillation to fix what it still gets wrong. The Qwen3 report (2025) trains its smaller models this way: starting from the same first-stage 8B model, the on-policy stage gave better maths and coding results than reinforcement learning, for about a tenth of the GPU hours.

## Practical limits

- **The capacity gap.** A much stronger teacher is not always a better teacher. When the gap is very large, the student cannot follow, and distilling through an intermediate-size "teacher assistant" (Mirzadeh et al., 2020) or from a slightly weaker teacher can work better.
- **A student is bounded by its data.** Distillation transfers behaviour on the inputs it is trained on. A student distilled on chat data will not inherit the teacher's coding skill. Coverage of the prompt distribution matters as much as the loss.
- **Evaluate the student honestly.** A student distilled on a stronger model's answers can look good on benchmarks the teacher was tuned for, and contamination passes through: if the teacher memorized test items, its outputs can leak them ([[Evaluating LLMs]]).
- **Distillation versus other compression.** [[Quantization]] keeps the architecture and lowers the precision of every weight; pruning removes weights; distillation trains a different, smaller architecture. They combine: a distilled student can then be quantized. Draft models for [[Speculative Decoding|speculative decoding]] are also often distilled from the target model, because the speed-up depends on how often the draft's tokens agree with the target's.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A teacher has logits $$(2, 0)$$ for two classes. What are its soft targets at $$T = 1$$ and at $$T = 2$$?</summary>

At $$T = 1$$: $$e^{2}/(e^{2} + 1) = 7.389/8.389 \approx 0.881$$, so $$(0.881, 0.119)$$. At $$T = 2$$ the logits become $$(1, 0)$$: $$e/(e + 1) \approx 0.731$$, so $$(0.731, 0.269)$$. The order is the same, but the wrong class now carries enough mass to shape the student's loss.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your teacher is only available through an API that returns text, and it uses a different tokenizer from your student. Which kind of distillation can you still do?</summary>

Sequence-level distillation: have the teacher write answers to your prompts and fine-tune the student on them with ordinary cross-entropy. Logit distillation is ruled out twice, since it needs the teacher's next-token distributions and a shared vocabulary. On-policy distillation as described above fails for the same two reasons, because the teacher has to score every token the student writes. You can also filter the teacher's answers, for example keeping only code that passes tests.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Is the strongest available teacher always the best choice for a small student?</summary>

No. When the capacity gap is very large the student cannot follow the teacher's function, and distilling through an intermediate-size teacher assistant, or from a slightly weaker teacher, can give a better student. A small student also tends to do better with reverse KL, which lets it commit to the modes it can represent instead of blurring all of them.

</details>

## Learn more

- [Hinton, Vinyals and Dean, Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531): soft targets, temperature, the T² factor and the high-temperature limit as logit matching.
- [Kim and Rush, Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947): word-level versus sequence-level distillation and the beam-search approximation.
- [Sanh et al., DistilBERT](https://arxiv.org/abs/1910.01108): a complete, small-scale recipe for distilling a Transformer.
- [Agarwal et al., On-Policy Distillation of Language Models (GKD)](https://arxiv.org/abs/2306.13649), and [Gu et al., MiniLLM](https://arxiv.org/abs/2306.08543): on-policy and reverse-KL distillation for LLMs.
- [Lilian Weng, Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/): distillation alongside quantization and pruning.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** Distillation measured on the 1797 scikit-learn handwritten digits (8 × 8 pixels), split into 1203 training and 594 test images. The teacher is an MLP with 256 hidden units (19,210 parameters) trained on all 1203 labelled training images: 97.3% test accuracy. The student has 16 hidden units (1,210 parameters) and is trained on a random subset of n training images, either on their one-hot labels or on the teacher's softened outputs with the loss T² KL(p⁽ᵀ⁾ ‖ q⁽ᵀ⁾) (α = 0).

(a) The dark knowledge: the teacher's average output at T = 4 on held-out images of each digit. The mass it puts on wrong classes is structured: an 8 looks most like a 9 (0.15), a 1 like an 8, a 3 like a 9. At T = 1 the same teacher puts 0.96 on the right class on average and at most 0.05 on any wrong one.

(b) With few examples the soft targets are worth far more than labels: from 50 images the distilled student reaches 93.5% against 77.2% from one-hot labels, close to what it reaches from 400 labelled images (95.0%). At T = 1 most of that gain is lost (82.1%). With all 1203 images the three converge on the teacher's accuracy.

(c) Temperature at n = 50: accuracy climbs from T = 1 to about T = 8 and then stays flat (94.4% to 94.7%), consistent with the high-temperature limit being plain logit matching.

</div>
