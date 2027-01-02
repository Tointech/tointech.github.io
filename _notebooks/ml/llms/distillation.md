---
title: Knowledge Distillation
updated: 2027-01-02
order: 10
tags: [llms, training]
aliases: [Distillation, Teacher-Student]
---

> **Why it matters.** A large model is expensive to run for every user. Distillation trains a small model, the **student**, to imitate a large one, the **teacher**. The student learns from the probabilities that the teacher gives to all possible answers, or from text that the teacher writes, and not only from the original labels. In the handwritten-digit example below, with 50 training images, this raises the student's accuracy from 77.2% to 93.5%. Most small open LLMs today are partly distilled.

**Builds on:** [[Cross-Entropy and KL Divergence]] · [[Softmax]] · [[Language Models]] · [[Fine-Tuning and LoRA]] · [[RLHF and DPO]] · [[Reasoning and Chain-of-Thought]]<br>**Leads to:** [[Evaluating LLMs]] · [[Quantization]] · [[Inference Serving]]
{: .nb-path}

## What a label throws away

Suppose the teacher is an image classifier. It sees a photo of a cat and outputs probabilities over four classes: cat 0.908, dog 0.075, fox 0.017, car 0.001. The training label says only "cat". The teacher's output says more: this cat looks somewhat like a dog, a bit like a fox, and nothing like a car. For another cat photo, fox might get a higher probability than dog. Hinton, Vinyals and Dean (2015) called this information **dark knowledge**: the probabilities of the wrong classes show which classes the teacher finds similar. A student trained to reproduce them is told these similarities directly and does not have to discover them from data.

The teacher's probabilities, used as the training target, are called **soft targets**. A label is a **one-hot** target: 1 for the right class and 0 for all others. There are three reasons why a student learns more from soft targets:

- **More information per example.** A one-hot label says only which class is right. With $$K$$ classes, a soft target gives $$K$$ probabilities, so each example also tells the student how the wrong classes compare with each other.
- **Less noisy targets.** Some photos are unclear: of 10 people, 7 might say cat and 3 dog. A label records only one such answer, and which one is partly chance. The teacher's prediction estimates the shares themselves, here 0.7 and 0.3. Training on it is like training on the average of many labels, so gradients vary less from example to example.
- **The teacher has already done the hard part.** It has found a function that fits the data. The student only has to imitate the outputs of this function on the inputs it is shown, and a network with fewer parameters can often do that even where it would not find the function from labels by itself.

## Soft targets and temperature

The teacher often gives almost all the probability to one class. In the cat example fox has 0.017 and car 0.001. Before rounding these are 0.0166 and 0.0008, so the teacher finds fox about 20 times as likely as car, but both numbers are so small that they barely affect a cross-entropy loss. Hinton et al. therefore spread out the probabilities of both teacher and student with the same temperature $$T$$, as in [[Temperature|sampling]]. Every logit (the score of a class before the softmax) is divided by $$T$$:

$$
p_i^{(T)} = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}, \qquad q_i^{(T)} = \frac{e^{v_i/T}}{\sum_j e^{v_j/T}} ,
$$

where $$z_i$$ is the teacher's logit for class $$i$$ and $$v_i$$ the student's, and the sums run over all classes $$j$$. $$p^{(T)}$$ is the teacher's softened distribution and $$q^{(T)}$$ the student's. For teacher logits $$z = (5, 2.5, 1, -2)$$ over (cat, dog, fox, car):

| $$T$$ | cat | dog | fox | car | entropy (bits) |
|---|---|---|---|---|---|
| 1 | 0.908 | 0.075 | 0.017 | 0.001 | 0.51 |
| 2 | 0.689 | 0.197 | 0.093 | 0.021 | 1.27 |
| 4 | 0.481 | 0.258 | 0.177 | 0.084 | 1.75 |

For example, at $$T = 4$$ the logits become $$(1.25, 0.625, 0.25, -0.5)$$, their exponentials are $$(3.49, 1.87, 1.28, 0.61)$$ with sum 7.25, and cat gets $$3.49 / 7.25 = 0.481$$. The order cat > dog > fox > car is still there, but the smallest probability has grown from 0.001 to 0.084, so every class now affects the loss. The last column is the [[Entropy]], which grows as the probabilities spread out.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["cat","dog","fox","car"],"logits":[5,2.5,1,-2],"temperature":1}'></div>
<figcaption>Try it: the teacher logits from the table. At T = 1 almost all mass is on cat and the wrong classes are nearly invisible. Raise the temperature to 4 and the dark knowledge appears: dog, fox and car keep their order, with probabilities large enough for a student to learn from.</figcaption>
</figure>

The student is trained on a weighted sum of two losses: the usual cross-entropy with the true label $$y$$ at temperature 1, and the divergence from the softened teacher,

$$
\mathcal{L} = \alpha \, \big(-\log q_y^{(1)}\big) + (1 - \alpha)\, T^2\, \mathrm{KL}\big(p^{(T)} \,\Vert\, q^{(T)}\big) .
$$

Here $$\alpha$$, a number between 0 and 1, sets how much the true label counts compared with the teacher, and $$q_y^{(1)}$$ is the probability the student gives to the true class. The [[KL Divergence|KL divergence]] is 0 when the two softened distributions are equal and grows as they differ. After training, the student runs at $$T = 1$$. The next section explains the factor $$T^2$$.

### Where the T² comes from

Softening has a side effect: the higher the temperature, the weaker the gradient that the KL term (the **soft loss** $$\mathcal{L}_{\text{soft}}$$) sends to the student. In the worked numbers below, going from $$T = 1$$ to $$T = 4$$ makes it about 14 times smaller. Without a correction, raising $$T$$ would also make the teacher count for less in the weighted sum.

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

Two things follow. First, at high temperature distillation becomes **logit matching**: this is the gradient of $$\frac{1}{2 K T^2} \sum_i (v_i - z_i)^2$$, a squared error between student and teacher logits. Second, the gradient shrinks like $$1/T^2$$. Multiplying the soft loss by $$T^2$$ cancels that, so the balance between the two terms set by $$\alpha$$ does not change when you change $$T$$.

**Checking it with numbers.** Use the teacher logits from above and take student logits $$v = (4, 4, 1, 0)$$, which wrongly give cat and dog the same score. By the formula in the box above, the gradient for each class is $$(q_i - p_i)/T$$. For cat at $$T = 1$$ the student has 0.484 and the teacher 0.908, so the entry is $$0.484 - 0.908 \approx -0.425$$ (computed before rounding). The last column is the length of the gradient vector ([[Vectors|norm]]):

| | cat | dog | fox | car | norm |
|---|---|---|---|---|---|
| $$T = 1$$ | −0.425 | 0.409 | 0.007 | 0.008 | 0.59 |
| $$T = 4$$ | −0.032 | 0.024 | −0.003 | 0.012 | 0.042 |
| $$T = 4$$, multiplied by $$T^2 = 16$$ | −0.52 | 0.38 | −0.04 | 0.18 | 0.67 |

At $$T = 4$$ the gradient is about 14 times smaller, close to $$T^2 = 16$$. Multiplying by 16 brings it back to about the size it had at $$T = 1$$.

The direction changes too. At $$T = 1$$ the gradient on fox and car is about 2% of the gradient on cat, so the student learns almost nothing about them. At $$T = 4$$ the car entry (0.012) is about a third of the cat entry (0.032). It is positive, and training moves against the gradient, so it pushes the student's car logit down from 0 toward the teacher's −2. In this way the student also learns about the wrong classes.

In practice $$T$$ between 1 and about 5 is common, and when the teacher is strong the soft term usually gets most of the weight. For language models it is common to use $$T = 1$$ and to drop the term with the true label ($$\alpha = 0$$), because many next tokens are usually possible and the teacher's distribution is already spread over them.

Figure 1 applies the method to a small real problem, without the true-label term: a teacher network for handwritten digits, distilled into a student with 16 times fewer parameters.

<figure class="nb-fig">
<img src="/assets/img/notebook/distillation-digits.png" alt="Three panels on the scikit-learn handwritten digits. a: 10 by 10 heat map of the teacher's average softened output at temperature 4 for each true digit (rows) over the ten classes (columns), off-diagonal cells in shades of blue, diagonal values printed in grey between 0.45 and 0.73; the darkest off-diagonal cells are 8 to 9, 1 to 8 and 3 to 9. b: student test accuracy against the number of training images from 20 to 1203 on a log axis; trained on the teacher's soft targets at T = 4 (dark blue) the student is far above the one-hot-label student (red) at small n, 0.86 against 0.67 at 20 images and 0.94 against 0.77 at 50, with soft targets at T = 1 (light blue) in between; all curves meet near the teacher's dashed line at 0.97 with the full training set. c: student test accuracy at 50 images against temperature 1 to 32 on a log axis, rising from 0.82 at T = 1 to about 0.94 at T = 8 and flat after that, far above the one-hot line at 0.77 and below the teacher's dashed line." loading="lazy">
<figcaption>Figure 1. Distillation on handwritten digits: a teacher with 19,210 parameters, a student with 1,210. (a) What the teacher says at T = 4 about each digit: its mistakes have a pattern, since an 8 looks most like a 9. (b) With only 50 images, the student reaches 93.5% from the teacher's soft targets but 77.2% from plain labels; with all the images they meet. (c) At 50 images, a higher temperature helps up to about T = 8 and then makes no difference. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: scikit-learn digits (UCI Optical Recognition of Handwritten Digits, Alpaydin and Kaynak 1998, CC BY 4.0). Figure drawn for this notebook.</span></figcaption>
</figure>

### Distilling BERT

BERT is a Transformer trained to fill in words that were hidden in a text (masked language modelling). DistilBERT (Sanh et al., 2019) is a student with half of BERT's layers. Its weights start as a copy of every second layer of the teacher. Its loss has three parts: the soft targets, the usual loss for filling in hidden words, and a term that makes the student's internal vectors (hidden states) point in the same direction as the teacher's. The paper reports a model 40% smaller and 60% faster that keeps 97% of BERT's language-understanding performance. Soft targets are also used when modern LLMs are pretrained. The smaller models of Google's Gemma 2, for example, learned from a larger teacher's next-token distributions instead of one-hot next tokens.

## Distilling sequences

For a [[Language Models|language model]] the input is a prompt $$x$$ and the output is a sequence of tokens $$y = (y_1, \dots, y_n)$$. The teacher gives each next token a probability $$p(y_t \mid y_{<t}, x)$$, where the **prefix** $$y_{<t}$$ is the tokens already written. The probability of a whole sequence is the product $$P(y \mid x) = \prod_t p(y_t \mid y_{<t}, x)$$. The student's $$Q$$ is a product of its next-token probabilities $$q$$ in the same way. We want $$Q$$ to be close to $$P$$. There are two KL divergences to choose from: the **forward KL** $$\mathrm{KL}(P \,\Vert\, Q)$$ averages over sequences from the teacher, the **reverse KL** $$\mathrm{KL}(Q \,\Vert\, P)$$ over sequences from the student.

### A sequence KL is a sum of token KLs

Start with the forward KL between whole sequences. It compares the probabilities of every possible sequence, which are far too many to list. But it splits into KLs between next-token distributions, which are easy to compute.

A tiny example shows how. Every token is A or B, and a sequence has two tokens:

| Probability of A | teacher $$p$$ | student $$q$$ | token KL |
|---|---|---|---|
| first token | 0.8 | 0.6 | 0.092 |
| second token, after A | 0.9 | 0.6 | 0.226 |
| second token, after B | 0.5 | 0.5 | 0 |

The first token KL is $$0.8 \ln\frac{0.8}{0.6} + 0.2 \ln\frac{0.2}{0.4} = 0.092$$, and the others are computed in the same way. Now take whole sequences. The teacher writes AA, AB, BA and BB with probabilities $$(0.72, 0.08, 0.10, 0.10)$$, for example $$0.8 \cdot 0.9 = 0.72$$ for AA, and the student with $$(0.36, 0.24, 0.20, 0.20)$$. The KL between these two distributions is 0.273. The token KLs give the same number: $$0.092 + 0.8 \cdot 0.226 + 0.2 \cdot 0 = 0.273$$. The weights 0.8 and 0.2 are how often the *teacher* starts with A or with B.

For the general case, write the KL as an average over sequences from the teacher ($$y \sim P$$). The log of a product is a sum of logs:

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

This is Hinton's method applied to next tokens. Take ordinary text (pretraining or fine-tuning data), run both models over it with [[Language Models#Teacher forcing|teacher forcing]] (the prefix is always the real text, not the model's own output), and at every position minimize $$\mathrm{KL}(p \,\Vert\, q)$$ between the two next-token distributions. It is cheap per token (one teacher forward pass) and gives the student a full distribution at every position. There are two practical limits. Teacher and student must share a [[Tokenization|tokenizer]], or the two distributions are over different lists of tokens and cannot be compared. And storing the teacher's outputs is expensive. With a vocabulary of 256,000 tokens and 16 bits (2 bytes) per probability, one distribution takes 512 KB, and a trillion training tokens would need 512 PB, or 512 million GB. So teachers are either run online during training or only their top-$$k$$ probabilities are stored.

The prefixes here come from the data. In the two sequence KLs above they come from the teacher or from the student, so this method minimizes neither of them exactly. The next two methods do take their prefixes from a model.

### Sequence-level distillation

Kim and Rush (2016) worked with the sequence-level forward KL itself. It is the sum below minus the teacher's entropy, which the student cannot change. So minimizing the KL means minimizing

$$
-\sum_{y} P(y \mid x)\, \log Q(y \mid x) ,
$$

a sum over all possible sequences, far too many to compute. There are two ways to approximate it. One is to let the teacher write a few answers $$\hat y$$ at random, $$\hat y \sim P$$, and to average over them ([[Sampling and Monte Carlo]]). The other, used by Kim and Rush, is to keep only the single most probable answer $$\hat y$$ of the teacher, found approximately by [[Decoding|beam search]]. Either way the loss for one answer becomes

$$
-\log Q(\hat y \mid x) ,
$$

ordinary [[Fine-Tuning and LoRA|supervised fine-tuning]] on teacher outputs. In their machine-translation experiments, students trained on the teacher's beam outputs did better than students of the same size trained on the human references, probably because the teacher translates similar sentences in similar ways, which is easier to learn than the varied translations of many people.

This is what is now usually called **synthetic-data distillation**, and many open models use it:

- **Instruction following.** Alpaca fine-tuned LLaMA 7B, a pretrained model from Meta with 7 billion parameters, on 52,000 instruction–response pairs written by an OpenAI model. Vicuna used conversations that users had shared from ChatGPT. Both then answered like a chat assistant, although the fine-tuning data was tiny compared with the pretraining data.
- **Reasoning.** DeepSeek-R1's report fine-tuned smaller Qwen and Llama models on roughly 800,000 samples generated by R1, including long reasoning traces, and found that this gave small models stronger reasoning than running RL on them directly ([[Reasoning and Chain-of-Thought]]).
- **Data generation at scale.** Strong models write textbook-style explanations, exercises, rewritten documents and filtered answers that become pretraining or fine-tuning data for smaller models.

Its advantages are practical. It needs only the teacher's text, so the teacher can be behind an API and tokenizers can differ. The teacher's outputs can be filtered (keep only answers that pass unit tests or match a known result), so the student learns mostly from the teacher's correct answers and not from its mistakes. Its weaknesses: one sample per prompt carries far less information than a distribution per token, the student inherits the teacher's errors and style, and the terms of use of some commercial models forbid training competing models on their outputs.

### On-policy distillation

Both methods so far train the student on prefixes it did not write. In use, it continues its own text. Once it writes something the teacher would not write, the prefix is unlike any prefix it was trained on, so its next token is more likely to be wrong, and then the one after that. Errors build up in this way also in [[LLM Agents and Tool Use#Why errors compound|long agent trajectories]].

On-policy distillation (for example GKD, Agarwal et al. 2024, and MiniLLM, Gu et al. 2024) trains the student on its own prefixes: sample $$y \sim Q$$ from the student, run the teacher on it, and minimize a per-token divergence between teacher and student at every position of the student's own text. By the sum over tokens derived above, using the reverse KL $$\mathrm{KL}(q \,\Vert\, p)$$ per token on student samples is the sequence-level reverse KL $$\mathrm{KL}(Q \,\Vert\, P)$$, which is the average of $$\log Q - \log P$$ over the student's answers. The average of $$-\log Q$$ is the entropy $$H(Q)$$, so

$$
-\mathrm{KL}(Q \,\Vert\, P) = \mathbb{E}_{y \sim Q}\Big[\sum_t \log p(y_t \mid y_{<t}, x)\Big] + H(Q) .
$$

Maximizing this is reinforcement learning ([[Policy Gradients]]) in which every token earns the reward "log-probability the teacher assigns to it", plus a bonus $$H(Q)$$ for keeping the answers varied. In RLHF ([[RLHF and DPO]]) a reward model gives a single number for a whole answer. Here an answer of 500 tokens gets 500 rewards, which show the student at which token it went wrong, so it needs fewer answers to learn from.

**Why reverse KL for a small student.** A teacher's distribution often has several peaks (**modes**), such as different valid phrasings or ways to a solution. A small student may not be able to reproduce all of them. Suppose a prompt has two good answers, X and Y, and the teacher gives each of them 0.49 and gives 0.02 to a mixture of the two, which is wrong. The student can only do one of two things (numbers invented for this example):

| Student | X | mixture | Y | forward KL | reverse KL |
|---|---|---|---|---|---|
| spreads out | 0.30 | 0.40 | 0.30 | 0.42 | 0.90 |
| commits to X | 0.96 | 0.02 | 0.02 | 1.24 | 0.58 |

For the first student, for example, the forward KL is $$0.49 \ln\frac{0.49}{0.30} + 0.02 \ln\frac{0.02}{0.40} + 0.49 \ln\frac{0.49}{0.30} = 0.42$$. A lower value is better. Forward KL prefers the first student, because it punishes the second for almost never writing Y. But the first student writes the wrong mixture 40% of the time. Reverse KL prefers the second student: it punishes a student mainly for writing what the teacher finds unlikely, and lets it leave Y out. This is the difference between covering all modes (mass-covering) and choosing one (mode-seeking) from [[Cross-Entropy and KL Divergence#Forward and reverse KL|forward and reverse KL]], now at the level of whole answers.

**What it costs.** The student must generate during training, which is slower than teacher forcing on fixed text. The teacher must also give a probability for every token the student wrote, so an API that returns only text is not enough, and the two models normally have to share a tokenizer.

**One after the other.** Sequence-level and on-policy distillation work well in sequence. First fine-tune the student on answers the teacher wrote, so that its own answers start to look like the teacher's; then switch to on-policy distillation to fix what it still gets wrong. The Qwen3 report (2025) trains its smaller models this way: starting from the same first-stage 8B model, the on-policy stage gave better maths and coding results than reinforcement learning, for about a tenth of the GPU hours.

## Practical limits

- **The capacity gap.** A much stronger teacher is not always a better teacher. When the teacher is far larger than the student, the student cannot reproduce the teacher's function, and distilling through an intermediate-size "teacher assistant" (Mirzadeh et al., 2020) or from a slightly weaker teacher can work better.
- **A student is bounded by its data.** Distillation transfers behaviour on the inputs it is trained on. A student distilled on chat data will not inherit the teacher's coding skill. So the training prompts must include every kind of task the student will be used for.
- **Evaluate the student honestly.** A student distilled on a stronger model's answers can look good on benchmarks the teacher was tuned for, and it may have seen the test indirectly: if the teacher memorized test questions, its answers can pass them on to the student (this is called contamination) ([[Evaluating LLMs]]).
- **Distillation versus other compression.** [[Quantization]] keeps the architecture and stores every weight with fewer bits; pruning removes weights; distillation trains a different, smaller model. They can be combined: a distilled student can then be quantized. In [[Speculative Decoding|speculative decoding]] a small draft model proposes tokens and the large target model checks them. The draft model is often distilled from the target, because the speed-up depends on how often the draft's tokens agree with the target's.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A teacher has logits $$(2, 0)$$ for two classes. What are its soft targets at $$T = 1$$ and at $$T = 2$$?</summary>

At $$T = 1$$: $$e^{2}/(e^{2} + 1) = 7.389/8.389 \approx 0.881$$, so $$(0.881, 0.119)$$. At $$T = 2$$ the logits become $$(1, 0)$$: $$e/(e + 1) \approx 0.731$$, so $$(0.731, 0.269)$$. The order is the same, but the wrong class now has more than twice the probability, so it affects the student's loss more.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your teacher is only available through an API that returns text, and it uses a different tokenizer from your student. Which kind of distillation can you still do?</summary>

Sequence-level distillation: have the teacher write answers to your prompts and fine-tune the student on them with ordinary cross-entropy. Logit distillation is impossible for two reasons: it needs the teacher's next-token distributions and a shared vocabulary. On-policy distillation as described above fails for the same two reasons, because the teacher has to score every token the student writes. You can also filter the teacher's answers, for example keeping only code that passes tests.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Is the strongest available teacher always the best choice for a small student?</summary>

No. When the capacity gap is very large the student cannot follow the teacher's function, and distilling through an intermediate-size teacher assistant, or from a slightly weaker teacher, can give a better student. A small student also tends to do better with reverse KL, which lets it reproduce a few of the teacher's modes well instead of spreading its probability over all of them and the wrong mixtures in between.

</details>

## Learn more

- [Hinton, Vinyals and Dean, Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531): soft targets, temperature, the T² factor and the high-temperature limit as logit matching.
- [Kim and Rush, Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947): word-level versus sequence-level distillation and the beam-search approximation.
- [Sanh et al., DistilBERT](https://arxiv.org/abs/1910.01108): a complete, small-scale recipe for distilling a Transformer.
- [Agarwal et al., On-Policy Distillation of Language Models (GKD)](https://arxiv.org/abs/2306.13649), and [Gu et al., MiniLLM](https://arxiv.org/abs/2306.08543): on-policy and reverse-KL distillation for LLMs.
- [Lilian Weng, Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/): distillation alongside quantization and pruning.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** Distillation measured on the 1797 scikit-learn handwritten digits (8 × 8 pixels), split into 1203 training and 594 test images. The teacher is an MLP (a plain network with one hidden layer) with 256 hidden units (19,210 parameters) trained on all 1203 labelled training images: 97.3% test accuracy. The student has 16 hidden units (1,210 parameters) and is trained on a random subset of n training images, either on their one-hot labels or on the teacher's softened outputs with the loss T² KL(p⁽ᵀ⁾ ‖ q⁽ᵀ⁾) (α = 0).

(a) The dark knowledge: the teacher's average output at T = 4 on held-out images of each digit. The mass it puts on wrong classes is structured: an 8 looks most like a 9 (0.15), a 1 like an 8, a 3 like a 9. At T = 1 the same teacher puts 0.96 on the right class on average and at most 0.05 on any wrong one.

(b) With few examples the soft targets are worth far more than labels: from 50 images the distilled student reaches 93.5% against 77.2% from one-hot labels, close to what it reaches from 400 labelled images (95.0%). At T = 1 most of that gain is lost (82.1%). With all 1203 images the three converge on the teacher's accuracy.

(c) Temperature at n = 50: accuracy climbs from T = 1 to about T = 8 and then stays flat (94.4% to 94.7%), consistent with the high-temperature limit being plain logit matching.

</div>
