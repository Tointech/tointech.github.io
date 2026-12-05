---
title: LLM Agents and Tool Use
status: seed
updated: 2026-12-05
order: 10
tags: [llms, agents]
aliases: [AI Agents, Tool Use, Agents]
---
> **Why it matters.** A language model alone can only emit text. Give it tools (search, a code interpreter, APIs, a file system) and a loop that feeds tool results back in, and it can act: look things up, run experiments, edit code, and correct itself over many steps. This is how coding assistants and research agents work.

**Builds on:** [[Reasoning and Chain-of-Thought]] · [[Retrieval-Augmented Generation]] · [[In-Context Learning]] · [[Markov Decision Processes]] · [[RLHF and DPO]]<br>**Leads to:** [[Vision-Language Models]] · [[Inference Serving]] · [[KV Cache]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- Tool calling: the model emits a structured call (function name plus JSON arguments), the runtime executes it and appends the result to the context; the model decides when to call and when to answer.
- The agent loop as ReAct (Yao et al., 2022): interleave thought, action and observation until done; viewed as a policy in a [[Markov Decision Processes|Markov decision process]] whose state is the context so far.
- Components: planning and task decomposition, memory (the context window, plus [[Retrieval-Augmented Generation|retrieval]] for long-term memory), and self-correction from tool errors.
- Training for agency: fine-tuning on tool-use traces, RL with task-success rewards.
- Failure modes and costs: errors compound over long horizons, context grows with every step ([[KV Cache]] memory, latency), and tool access needs sandboxing and permission checks.
- Figure idea: the think → act → observe loop around an LLM, with two tools and an example trace.

## Learn more
- [Yao et al., ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629): interleaving reasoning traces with actions, with example trajectories.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/): the post "LLM Powered Autonomous Agents" on planning, memory and tool use.
- [CS25 Transformers United](https://web.stanford.edu/class/cs25/): guest lectures by researchers on recent LLM work, including agents.
