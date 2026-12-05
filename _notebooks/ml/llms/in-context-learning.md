---
title: In-Context Learning and Prompting
status: seed
updated: 2026-12-05
order: 7
tags: [llms, prompting]
aliases: [In-Context Learning, Prompting, Few-Shot]
---
> **Why it matters.** Large language models can learn a new task from a few examples placed in the prompt, with no gradient step at all. Prompting is the cheapest way to adapt a model, and understanding when it works (and when you need [[Fine-Tuning and LoRA|fine-tuning]] instead) is a daily practical skill.

**Builds on:** [[Language Models]] · [[Pretraining and Scaling Laws]] · [[Attention]] · [[Fine-Tuning and LoRA]]<br>**Leads to:** [[Retrieval-Augmented Generation]] · [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Zero-shot, one-shot and few-shot prompting as in GPT-3: the task is specified only by an instruction and $$k$$ input–output demonstrations in the context; the weights stay fixed.
- Why it can work: the model conditions on the demonstrations, $$p(y \mid x, \text{examples})$$, and pretraining on diverse text made "infer the pattern, then continue it" a useful skill; it improves sharply with scale.
- What matters in practice: format and label space of the examples, their order, instructions vs examples, system prompts and chat templates.
- Limits: context length and cost (every example is re-read on each call, see [[KV Cache]]), sensitivity to wording, no lasting learning; when to switch to fine-tuning.
- One example idea: sentiment classification with 0, 1 and 4 demonstrations, showing the probability of the right label word rising.
- Figure idea: a prompt laid out as instruction, demonstrations and query, with the model's next-token distribution over the label words.

## Learn more
- [Brown et al., Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165): the zero-, one- and few-shot evaluation setup and how in-context learning grows with model size.
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the lecture on prompting, instruction fine-tuning and RLHF.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/): the post on prompt engineering.
