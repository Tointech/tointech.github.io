---
title: Fine-Tuning and LoRA
status: leaf
updated: 2026-12-05
order: 5
tags: [llms, training]
aliases: [LoRA, Fine-Tuning, Instruction Tuning]
---
> **Why it matters.** A pretrained [[Language Model]] continues text; it does not yet follow instructions, use your company's format or know your domain. Fine-tuning adapts it with a little more training on curated data. Doing that on all 7 billion weights needs over 100 GB of GPU memory and a full copy of the model per task; LoRA trains a tiny low-rank correction instead, often under 1% of the parameters, with nearly the same quality.

**Builds on:** [[Pretraining and Scaling Laws]] · [[Matrices]] · [[Span, Basis and Rank]] · [[Singular Value Decomposition]] · [[Stochastic Gradient Descent]] · [[Adam]]<br>**Leads to:** [[RLHF and DPO]] · [[In-Context Learning]] · [[Vision-Language Models]] · [[Quantization]] · [[Mixed Precision]]
{: .nb-path}

## Intuition
Pretraining already taught the model grammar, facts and reasoning patterns. Fine-tuning only needs to *steer* that knowledge: answer in a dialogue format, prefer a style, specialize to a domain. The hypothesis behind LoRA is that such a steering change is simple, so the weight update $$\Delta W$$ has low **[[Rank]]**: it moves the layer's outputs along only a few directions. A rank-8 matrix of size 4096 × 4096 is fully described by two thin matrices with 8 columns, so we can learn those directly and never touch the big one.

## The idea
**Supervised fine-tuning (SFT) / instruction tuning.** Collect (prompt, response) pairs written or checked by people, format them with a chat template, and keep training with the next-token loss of [[Language Models]], but only on the response tokens (prompt tokens are masked out of the loss). A few thousand to a few hundred thousand good examples go a long way; quality beats quantity.

**Full fine-tuning is expensive.** Every weight gets a gradient and [[Adam]] state. With [[Mixed Precision]] the usual budget is about 16 bytes per parameter (bf16 weights and gradients, plus fp32 master weights and two fp32 Adam moments), so a 6.7B model needs about 108 GB before counting activations, and every task produces a new 13 GB checkpoint.

**LoRA (Hu et al., 2021).** Freeze the pretrained matrix $$W_0 \in \mathbb{R}^{d \times k}$$ and learn a low-rank update:

$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\, B A, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d, k).
$$

- $$A$$ projects the input down to $$r$$ dimensions, $$B$$ projects back up; $$BA$$ has rank at most $$r$$.
- **Initialization:** $$A$$ random Gaussian, $$B = 0$$, so $$\Delta W = 0$$ at the start and training begins exactly at the pretrained model.
- **Scaling:** $$\alpha / r$$ keeps the update size roughly stable when you change $$r$$, so you do not have to retune the learning rate.
- **Forward pass:** $$h = W_0 x + \frac{\alpha}{r} B (A x)$$. Compute $$Ax$$ first: the side path costs $$r(d + k)$$ multiply-adds instead of $$dk$$.
- **Trainable parameters per matrix:** $$r(d + k)$$ instead of $$dk$$. Gradients and Adam state exist only for $$A$$ and $$B$$.
- **No inference cost:** after training, merge $$W = W_0 + \frac{\alpha}{r} BA$$ into one matrix. Or keep one base model in memory and swap small adapters per task or per user.

**Why does it work?** Fine-tuning moves weights a small distance from a very good starting point, and empirically the change concentrates in a few directions: adapting a model that already "knows" the task needs few degrees of freedom. The LoRA paper found that very small ranks (single digits) on the attention projections already matched full fine-tuning on their benchmarks. When the new task is far from pretraining (a new language, a lot of new knowledge), larger ranks or full fine-tuning do better.

**QLoRA** goes further: store the frozen $$W_0$$ in 4-bit [[Quantization|quantized]] form (about 0.5 bytes per parameter) and train bf16 LoRA adapters on top, so fine-tuning a 7B model fits on a single consumer GPU.

<figure class="nb-fig">
<svg viewBox="0 0 560 300" width="560" role="img" aria-label="LoRA forward pass: the input x goes through the frozen weight W and, in parallel, through a thin trainable path A then B; the two outputs are added">
<rect class="fm" x="110" y="262" width="300" height="20" rx="3"/><text class="t tc" x="260" y="277">input x  (d = 4096)</text>
<rect class="fm" x="60" y="100" width="160" height="120" rx="4"/><rect class="cm" x="60" y="100" width="160" height="120" rx="4"/>
<text class="tb tc" x="140" y="150">W₀  (frozen)</text><text class="ts tc" x="140" y="170">d × d = 16.8M</text><text class="ts tc" x="140" y="186">pretrained</text>
<polygon class="f1" fill-opacity="0.25" points="300,226 420,226 372,186 348,186"/><polygon class="c1" points="300,226 420,226 372,186 348,186"/>
<text class="tb" x="430" y="206">A</text><text class="ts" x="430" y="222">r × d, random init</text>
<rect class="f2" x="348" y="170" width="24" height="16"/><text class="ts" x="380" y="182">r = 8</text>
<polygon class="f3" fill-opacity="0.25" points="348,170 372,170 420,130 300,130"/><polygon class="c3" points="348,170 372,170 420,130 300,130"/>
<text class="tb" x="430" y="150">B</text><text class="ts" x="430" y="166">d × r, init 0</text>
<text class="ts" x="430" y="246">trainable: 2dr = 65,536</text>
<line class="ax" x1="140" y1="262" x2="140" y2="226"/><polygon class="f1" points="136,228 144,228 140,220"/>
<line class="ax" x1="360" y1="262" x2="360" y2="232"/><polygon class="f1" points="356,234 364,234 360,226"/>
<circle class="fb" cx="250" cy="56" r="14"/><circle class="ax" cx="250" cy="56" r="14"/><text class="tb tc" x="250" y="61">+</text>
<path class="ax" d="M140,100 L140,56 L230,56"/><polygon class="f1" points="228,52 228,60 236,56"/>
<path class="ax" d="M360,130 L360,56 L270,56"/><polygon class="f1" points="272,52 272,60 264,56"/>
<text class="ts" x="368" y="96">× α/r</text>
<line class="ax" x1="250" y1="42" x2="250" y2="20"/><polygon class="f1" points="246,22 254,22 250,14"/>
<text class="t" x="262" y="22">h = W₀x + (α/r)·BAx</text>
</svg>
<figcaption>Figure 1. LoRA adds a thin trainable side path next to a frozen weight matrix. A squeezes the 4096-dimensional input into r = 8 numbers and B expands them back; because B starts at zero, the model starts out unchanged.</figcaption>
</figure>

## Worked example
**A tiny update.** Take $$d = k = 4$$ and $$r = 1$$, with

$$
B = \begin{pmatrix} 1 \\ 0 \\ 2 \\ -1 \end{pmatrix}, \quad A = \begin{pmatrix} 0.5 & 0 & -1 & 1 \end{pmatrix}, \quad BA = \begin{pmatrix} 0.5 & 0 & -1 & 1 \\ 0 & 0 & 0 & 0 \\ 1 & 0 & -2 & 2 \\ -0.5 & 0 & 1 & -1 \end{pmatrix}.
$$

Eight parameters define all 16 entries; every row is a multiple of $$A$$, so the rank is 1. For $$x = (1, 2, 0, 1)$$: $$Ax = 0.5 + 0 + 0 + 1 = 1.5$$, then $$B(Ax) = (1.5, 0, 3, -1.5)$$, the same as $$(BA)x$$ but computed with 8 multiplications instead of 16.

**Counting at real scale.** One projection with $$d = k = 4096$$ and $$r = 8$$:

- full matrix: $$4096^2 = 16{,}777{,}216$$ parameters;
- LoRA: $$8 \times (4096 + 4096) = 65{,}536$$ parameters, i.e. $$0.39\%$$ ($$= 2r/d = 16/4096$$).

For a 6.7B Llama-style model with 32 layers:

- LoRA on the query and value projections only (as in the paper): $$2 \times 32 \times 65{,}536 = 4.2$$M trainable parameters, $$0.06\%$$ of the model;
- LoRA on all seven linear layers per block (q, k, v, o and the three MLP matrices of width 11,008): $$32 \times 624{,}640 = 20.0$$M, still only $$0.3\%$$.

Memory: the frozen bf16 base takes about 13.5 GB and the adapters with their Adam state well under 1 GB, versus about 108 GB for full fine-tuning. The saved adapter file is tens of megabytes instead of 13 GB.

<figure class="nb-fig">
<div class="nb-widget" data-widget="lora" data-config='{"d":4096,"r":8}'></div>
<figcaption>Try it: the full d × d update next to the two LoRA factors, drawn to scale. Raise r until LoRA reaches 10% of the full parameter count; with d = 4096 that takes r ≈ 205, far beyond the ranks used in practice.</figcaption>
</figure>

## Where it shows up
- [[RLHF and DPO]] start from an SFT model, and are often run with LoRA adapters as well.
- [[In-Context Learning]] is the zero-training alternative: put the examples in the prompt instead of in the weights.
- [[Vision-Language Models]] like LLaVA fine-tune the LLM (fully or with LoRA) on image–instruction data after training a projector.
- [[Quantization]]: QLoRA trains adapters on a 4-bit base; merged LoRA weights can be quantized for serving.
- [[Inference Serving]] systems batch requests that use different LoRA adapters on one shared base model.

## Pitfalls
- **Forgetting to mask the prompt** in SFT: the model then also learns to imitate user prompts.
- **Catastrophic forgetting.** Fine-tuning on a narrow dataset, especially with a high learning rate or many epochs, erodes general abilities; LoRA's constraint reduces but does not remove this.
- **Rank and alpha confusion.** Changing $$r$$ without the $$\alpha / r$$ scaling changes the effective learning rate; compare runs with the same $$\alpha / r$$ convention.

## Learn more
- [Hu et al., LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): the method, the parameter and memory savings on GPT-3, and the analysis of the rank of the update.
- [Ouyang et al., Training language models to follow instructions (InstructGPT)](https://arxiv.org/abs/2203.02155): step 1 of the pipeline, supervised fine-tuning on human demonstrations.
- [Hugging Face NLP course](https://huggingface.co/learn/nlp-course): fine-tuning a pretrained model with the Trainer API.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lectures on post-training (SFT and alignment).
