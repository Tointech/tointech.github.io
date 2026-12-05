---
title: Reasoning and Chain-of-Thought
status: seed
updated: 2026-12-05
order: 9
tags: [llms, reasoning]
aliases: [Chain-of-Thought, Reasoning Models]
---
> **Why it matters.** A model that must answer a multi-step problem in one token gets one forward pass of computation; letting it write out intermediate steps first gives it more computation and a scratchpad. Chain-of-thought prompting, and models trained with reinforcement learning to reason at length, are behind the large gains on math, code and planning tasks.

**Builds on:** [[In-Context Learning]] · [[Decoding and Sampling]] · [[RLHF and DPO]] · [[Policy Gradients]] · [[Tokenization]]<br>**Leads to:** [[LLM Agents and Tool Use]] · [[Inference Serving]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Chain-of-thought prompting (Wei et al., 2022): few-shot examples that include worked reasoning before the answer; the gain appears mainly in large models.
- Why it helps: each generated token is another forward pass, so a longer output means more serial computation; intermediate results become visible context instead of being held implicitly (and awkward number tokens are written out digit by digit).
- Self-consistency: sample several reasoning paths at temperature $$T > 0$$ and take a majority vote over final answers.
- Reasoning models: RL on verifiable rewards (correct final answer, passing tests) with policy-gradient methods, which makes models produce long reasoning traces; test-time compute as a new axis of scaling.
- One example idea: a two-step word problem answered directly (wrong) vs with chain-of-thought (right), and a 5-sample majority vote.
- Figure idea: accuracy vs number of sampled reasoning paths, or a prompt with and without the reasoning steps.

## Learn more
- [Wei et al., Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903): the method, the few-shot exemplars, and how the benefit depends on model scale.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/): the posts on prompt engineering and on test-time compute and reasoning.
- [CS25 Transformers United](https://web.stanford.edu/class/cs25/): guest lectures by researchers on recent LLM work, including reasoning.
