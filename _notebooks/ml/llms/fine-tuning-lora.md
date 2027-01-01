---
title: Fine-Tuning and LoRA
updated: 2027-01-01
order: 6
tags: [llms, training]
aliases: [LoRA, Fine-Tuning, Instruction Tuning]
---
> **Why it matters.** A pretrained [[Language Model]] continues text; it does not yet follow instructions, use your company's format or know your domain. Fine-tuning adapts it with a little more training on curated data. Doing that on all 7 billion weights needs over 100 GB of GPU memory and a full copy of the model per task; LoRA trains a tiny low-rank correction instead, often under 1% of the parameters, with nearly the same quality.

**Builds on:** [[Pretraining and Scaling Laws]] · [[Matrices]] · [[Span, Basis and Rank]] · [[Singular Value Decomposition]] · [[Stochastic Gradient Descent]] · [[Adam]]<br>**Leads to:** [[RLHF and DPO]] · [[Vision-Language Models]] · [[Quantization]] · [[Mixed Precision]] · [[Knowledge Distillation]]
{: .nb-path}

## Supervised fine-tuning
**Supervised fine-tuning (SFT) / instruction tuning.** Collect good (prompt, response) pairs, written by people or by a stronger model and then checked ([[Knowledge Distillation]]), format them with a chat template, and keep training with the next-token loss of [[Language Models]], but only on the response tokens (prompt tokens are masked out of the loss). A few thousand to a few hundred thousand good examples go a long way.

Three details decide how well this works:

- **Variety and quality before quantity.** LIMA (Zhou et al., 2023) fine-tuned a 65B model on only 1,000 carefully chosen examples and got a good assistant. In its tests on a 7B model, 16 times more data of the same kind did not improve the answers, while filtering out poor responses raised their score, given by ChatGPT, by 0.5 on a 6-point scale. The likely reason is that the knowledge is already there from pretraining, and the examples only show which style of answer is wanted. Teaching a new skill, such as harder programming, still needs many more examples.
- **Mask the prompt.** Without the mask the model also learns to imitate user prompts. With 1.6 million examples, masking raised the average score of a 2B model on a set of standard benchmarks from 47.1 to 53.8 (Yu et al., 2024).
- **Use the same chat template in training and in use.** The template is the fixed text and special tokens that mark who is speaking. In one experiment Llama 2-Chat 7B, fine-tuned on school maths, solved 34% of the test problems with the template it was trained with and 6% with another one, below the 15% it reached there before any fine-tuning (Lyu et al., 2024). A model that seems broken after fine-tuning often just has the wrong template.

The main risk is **catastrophic forgetting**: fine-tuning on a narrow dataset, especially with a high learning rate or many epochs, erodes general abilities; LoRA's constraint reduces but does not remove this ([measured below](#what-lora-trades-away)).

The same step adapts models to new inputs: [[Vision-Language Models]] like LLaVA fine-tune the LLM (fully or with LoRA) on image–instruction data after training a projector.

## The memory bill of full fine-tuning
To train a weight you must store more than the weight: also its gradient and the state of [[Adam]]. [[Mixed Precision]] keeps some of these numbers in 2 bytes (bf16) and the ones that need more accuracy in 4 bytes (fp32). The usual budget is about 16 bytes per parameter:

| Stored for each parameter | Format | Bytes |
|---|---|---|
| weight used in the forward and backward pass | bf16 | 2 |
| gradient | bf16 | 2 |
| accurate master copy of the weight, which the optimizer updates | fp32 | 4 |
| the two moments of Adam | fp32 | 8 |

So a 6.7B model needs about 108 GB before counting activations, and every task produces a new 13 GB checkpoint.

## LoRA
Pretraining already taught the model grammar, facts and reasoning patterns. Fine-tuning only needs to *steer* that knowledge: answer in a dialogue format, prefer a style, specialize to a domain. The hypothesis behind LoRA is that such a steering change is simple, so the weight update $$\Delta W$$ has low **[[Rank]]**: it moves the layer's outputs along only a few directions. A rank-8 matrix of size 4096 × 4096 is fully described by two thin matrices with 8 columns, so we can learn those directly and never touch the big one.

**LoRA (Hu et al., 2021)** does exactly that. Freeze the pretrained matrix $$W_0 \in \mathbb{R}^{d \times k}$$ and learn a low-rank update:

$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\, B A, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d, k).
$$

- $$A$$ projects the input down to $$r$$ dimensions, $$B$$ projects back up; $$BA$$ has rank at most $$r$$.
- **Initialization:** $$A$$ random Gaussian, $$B = 0$$, so $$\Delta W = 0$$ at the start and training begins exactly at the pretrained model.
- **Forward pass:** $$h = W_0 x + \frac{\alpha}{r} B (A x)$$. Compute $$Ax$$ first: the side path costs $$r(d + k)$$ multiply-adds instead of $$dk$$.
- **Trainable parameters per matrix:** $$r(d + k)$$ instead of $$dk$$. Gradients and Adam state exist only for $$A$$ and $$B$$.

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

**A rank-1 update by hand.** Take $$d = k = 4$$ and $$r = 1$$, with

$$
B = \begin{pmatrix} 1 \\ 0 \\ 2 \\ -1 \end{pmatrix}, \quad A = \begin{pmatrix} 0.5 & 0 & -1 & 1 \end{pmatrix}, \quad BA = \begin{pmatrix} 0.5 & 0 & -1 & 1 \\ 0 & 0 & 0 & 0 \\ 1 & 0 & -2 & 2 \\ -0.5 & 0 & 1 & -1 \end{pmatrix}.
$$

Eight parameters define all 16 entries; every row is a multiple of $$A$$, so the rank is 1. For $$x = (1, 2, 0, 1)$$: $$Ax = 0.5 + 0 + 0 + 1 = 1.5$$, then $$B(Ax) = (1.5, 0, 3, -1.5)$$, the same as $$(BA)x$$ but computed with 8 multiplications instead of 16.

## Why B starts at zero
The starting values of $$A$$ and $$B$$ must do two things. Training should begin exactly at the pretrained model, so $$BA$$ must be 0. And training must be able to leave that point, so at least one of the two matrices must receive a non-zero gradient. There are three choices:

- **Both random:** $$\Delta W \ne 0$$ at step 0, so fine-tuning starts from a randomly perturbed model instead of the pretrained one.
- **Both zero:** $$\Delta W = 0$$, but both gradients are zero forever. Training never starts.
- **One zero, one random** (LoRA's choice): starts exactly at $$W_0$$ and still has a non-zero gradient.

The gradients explain the last two. Write $$s = \alpha / r$$ and $$g = \partial \mathcal{L} / \partial h$$ for the gradient arriving at the layer output. From $$h = W_0 x + s B (A x)$$, by the [[Chain Rule]]:

$$
\frac{\partial \mathcal{L}}{\partial B} = s\, g\, (A x)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = s\, B^\top g\, x^\top .
$$

The gradient for $$B$$ contains $$A$$, and the gradient for $$A$$ contains $$B$$. If both are zero, both gradients are zero. With $$B = 0$$ and $$A$$ random, the gradient for $$A$$ is zero, but the gradient for $$B$$ is not, because $$Ax$$ is a random projection of the input. After the first step $$B \ne 0$$, and both matrices train.

## The α/r scale
Suppose you find a good learning rate with $$r = 8$$ and then move to $$r = 16$$. Without a correction, the same learning rate would now be too large. The reason is that the update is a sum with one term per rank,

$$
BA = \sum_{i=1}^{r} b_i a_i^\top ,
$$

where $$b_i$$ is column $$i$$ of $$B$$ and $$a_i^\top$$ is row $$i$$ of $$A$$. With [[Adam]], every parameter moves by roughly the learning rate per step, whatever the scale of its gradient, so each term grows as fast as before. But there are now twice as many terms. If the new ones push the same way, $$BA$$ grows about twice as fast.

Dividing by $$r$$ cancels that: the effective step size of $$\Delta W$$ stays roughly the same when you change $$r$$, and you do not have to retune the learning rate.

$$\alpha$$ is then just a constant; the LoRA authors set it to the first $$r$$ they tried and did not tune it, and many recipes use $$\alpha = r$$ or $$\alpha = 2r$$. (Later work argued that $$\alpha / \sqrt{r}$$ is the better scale when $$r$$ is large, because $$\alpha / r$$ makes high-rank adapters learn too slowly.)

## Why a low-rank update is enough
The [[Singular Value Decomposition|SVD]] writes any update as a sum of simple changes, $$\Delta W = \sum_i \sigma_i u_i v_i^\top$$. Each term changes the layer along one direction, and the singular value $$\sigma_i$$ says how strongly. They are sorted from strongest to weakest: $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$.

The best rank-$$r$$ approximation keeps the first $$r$$ terms. What it loses, measured as the squared (Frobenius) error, is the sum of the squares of the rest, $$\sum_{i > r} \sigma_i^2$$. Two examples with four directions, both cut to rank 2:

- Strengths 6, 3, 0.2 and 0.1: the error is $$0.2^2 + 0.1^2 = 0.05$$ out of a total of 45.05, about 0.1%.
- Strengths 3, 3, 3 and 3: the error is $$3^2 + 3^2 = 18$$ out of 36, which is half.

So LoRA loses little exactly when the singular values of the *ideal* update fall off quickly: when fine-tuning changes the layer along a few dominant directions.

Three observations suggest they do:

- **Fine-tuning moves weights a small distance from a very good starting point.** Pretraining already built the features; adaptation mostly re-weights them. Earlier work, which motivated LoRA, measured that fine-tuning reaches most of its quality while optimizing in a random subspace of only a few hundred to a few thousand dimensions: a low "intrinsic dimension".
- **Small ranks match full fine-tuning.** The LoRA paper found that very small ranks (single digits) on the attention projections already matched full fine-tuning on their benchmarks, and that the top directions learned with $$r = 8$$ and $$r = 64$$ largely coincide: the extra rank mostly adds noise.
- **The update amplifies what is already there.** In the paper's analysis, $$\Delta W$$ points along directions that $$W_0$$ contains but does not emphasize, and scales them up. That is "steering" in matrix form.

Figure 2 shows the second point on GPT-3 175B.

<figure class="nb-fig">
<img src="/assets/img/notebook/fine-tuning-lora-trainable-params.svg" alt="Two scatter plots of validation accuracy against log10 of the number of trainable parameters, for GPT-3 175B on WikiSQL (left) and MultiNLI-matched (right). Methods: full fine-tuning (one blue dot at about 11.2), prefix embedding, prefix layer, adapters and LoRA. On WikiSQL the LoRA points sit flat at about 0.74 from 10^6.7 to 10^8.8 parameters, level with full fine-tuning; prefix-embedding and prefix-layer curves peak lower and then fall as parameters grow. On MultiNLI LoRA stays at about 0.917, above full fine-tuning at 0.895." width="680" loading="lazy">
<figcaption>Figure 2. Validation accuracy of GPT-3 175B adapted with different methods, against the number of trainable parameters on a log scale (full fine-tuning trains all 175B, the single blue dot at 10<sup>11.2</sup>). LoRA (pink) is flat: it matches full fine-tuning on WikiSQL and beats it on MultiNLI with 10<sup>7</sup> parameters or fewer, and adding rank does not help. Prefix-based methods (orange plus signs, green stars) gain at first and then lose accuracy as they are given more parameters.
<span class="nb-credit">Source: Hu et al. (2021), <a href="https://arxiv.org/abs/2106.09685">LoRA: Low-Rank Adaptation of Large Language Models</a>, Fig. 2.</span></figcaption>
</figure>

When the new task is far from pretraining (a new language, a lot of new knowledge), the ideal update is not low-rank, and larger ranks or full fine-tuning do better.

## Counting parameters and memory for a 7B model
One projection with $$d = k = 4096$$ and $$r = 8$$:

- full matrix: $$4096^2 = 16{,}777{,}216$$ parameters;
- LoRA: $$8 \times (4096 + 4096) = 65{,}536$$ parameters, i.e. $$0.39\%$$ ($$= 2r/d = 16/4096$$).

For a 6.7B Llama-style model with 32 layers:

- LoRA on the query and value projections only (as in the paper): $$2 \times 32 \times 65{,}536 = 4.2$$M trainable parameters, $$0.06\%$$ of the model;
- LoRA on all seven linear layers per block (q, k, v, o and the three MLP matrices of width 11,008): $$32 \times 624{,}640 = 20.0$$M, still only $$0.3\%$$.

Memory: the frozen bf16 base takes about 13.5 GB and the adapters with their Adam state well under 1 GB, versus about 108 GB for full fine-tuning. The saved adapter file is tens of megabytes instead of 13 GB.

**Which layers, what rank.** The LoRA paper adapted only the attention projections. Later comparisons (the QLoRA paper below; Biderman et al., 2024; Schulman et al., 2025) found that this leaves quality behind: to match full fine-tuning, the MLP matrices need adapters too, and a higher rank on attention alone does not make up for them. The flat curves of Figure 2 come from tasks with very short answers, a label or one SQL query. When the data holds more to learn, rank starts to matter, because it limits how much an adapter can store: with about 100,000 coding examples it took $$r = 256$$ to match full fine-tuning, and with 20 billion tokens of new code full fine-tuning stayed ahead at every rank tried (Biderman et al., 2024). The best learning rate for LoRA is also about ten times the one for full fine-tuning, so do not reuse the old value.

<figure class="nb-fig">
<div class="nb-widget" data-widget="lora" data-config='{"d":4096,"r":8}'></div>
<figcaption>Try it: the full d × d update next to the two LoRA factors, drawn to scale. Raise r and watch the share of the full parameter count: with d = 4096 it is 0.39% at r = 8, 3.1% at r = 64 and still only 12.5% at r = 256.</figcaption>
</figure>

## What LoRA trades away
**It learns less and forgets less.** A small adapter can move the model only a little, which limits both what it can learn and what it can damage. Figure 3 shows the second half: after 16 passes over the coding examples, full fine-tuning has dropped from 0.67 to about 0.41 on general questions, LoRA with $$r = 256$$ to about 0.52, and with $$r = 16$$ only to about 0.61. So rank is a dial between the two. Raise it when the adapter cannot fit your data, and always run a general benchmark next to your own task, because the loss on your task will not show the damage.

<figure class="nb-fig">
<img src="/assets/img/notebook/fine-tuning-lora-forgetting.png" alt="Two line plots of the average accuracy on HellaSwag, ARC-Challenge and WinoGrande for Llama-2-7B, with the base model as a dashed line at 0.67. Left, continued pretraining on Python code from 0.25 to 20 billion tokens: LoRA with ranks 16, 64 and 256 ends between 0.635 and 0.617, full fine-tuning falls to 0.545. Right, instruction fine-tuning on code for 1 to 16 epochs: LoRA rank 16 ends at 0.61, ranks 64 and 256 near 0.51, full fine-tuning at 0.41." width="680" loading="lazy">
<figcaption>Figure 3. Forgetting while learning to code. The vertical axis is the average accuracy on three general benchmarks that have nothing to do with code; the dashed line is the model before fine-tuning. Left: training on 0.25 to 20 billion tokens of Python. Right: 1 to 16 epochs on about 110,000 coding instructions. Full fine-tuning (black) forgets most, and among the LoRA runs the lowest rank (pink) forgets least.
<span class="nb-credit">Source: Biderman et al. (2024), <a href="https://arxiv.org/abs/2405.09673">LoRA Learns Less and Forgets Less</a>, Fig. 2, panels A and B (cropped). CC BY 4.0.</span></figcaption>
</figure>

**Variants matter less than the learning rate.** Many papers modify LoRA: DoRA trains the length of each weight vector separately from its direction, PiSSA starts $$A$$ and $$B$$ from the largest singular directions of $$W_0$$ instead of from noise, rsLoRA uses the $$\alpha / \sqrt{r}$$ scale mentioned above. Most report clear gains over plain LoRA, but often at one shared learning rate, which can suit the new method and not the old one. When Lee et al. (2026) searched the learning rate for each of nine variants and for plain LoRA, the best results of all of them were within 1–2% of each other. An independent comparison of variants (He et al., 2026) also found plain LoRA level with or ahead of most of them once it was well tuned.

**A sensible starting point**, following Schulman et al. (2025): adapters on every linear layer including the MLPs, $$\alpha = 32$$, and a learning rate about 10 times the one you would use for full fine-tuning. Then try a few learning rates around it before you change anything else. Keep the batch small, since LoRA loses more than full fine-tuning at large batch sizes.

## Merging and swapping adapters
After training, compute $$W = W_0 + \frac{\alpha}{r} BA$$ once and store it as one ordinary matrix. Because matrix multiplication distributes over addition, $$W x = W_0 x + \frac{\alpha}{r} B A x$$ exactly: the merged model gives the same outputs with **no extra inference cost**. Merging is reversible too: subtract $$\frac{\alpha}{r} BA$$ again (up to rounding).

The alternative is to keep the adapters separate: one base model in memory and a small $$(A, B)$$ pair per task or per user, swapped in per request. [[Inference Serving|Serving systems]] can even batch requests that use different adapters, paying the small side-path cost instead of holding many full models.

## QLoRA
**QLoRA** goes one step further: store the frozen $$W_0$$ in 4-bit [[Quantization|quantized]] form (about 0.5 bytes per parameter) and train bf16 LoRA adapters on top, so fine-tuning a 7B model fits on a single consumer GPU. Its ingredients:

- **4-bit NormalFloat (NF4).** Pretrained weights are roughly bell-shaped, so the 16 quantization levels are placed at quantiles of a normal distribution instead of evenly spaced: more levels where most weights are.
- **Block-wise scales and double quantization.** Each block of 64 weights has its own scale; storing those in fp32 adds $$32/64 = 0.5$$ bits per weight. Quantizing the scales themselves brings that down to about 0.13 bits.
- **Paged optimizers** move optimizer state to CPU memory during memory spikes instead of running out of GPU memory.

In each forward and backward pass a 4-bit block is dequantized to bf16 on the fly for the matrix product. Gradients flow *through* $$W_0$$ (adapters in earlier layers need $$\partial \mathcal{L} / \partial x$$) but never *into* it. One catch: merging a QLoRA adapter means adding a bf16 update to a 4-bit matrix, so you dequantize, add, and re-quantize if you want a 4-bit model again; the result differs slightly from what was trained.

<figure class="nb-fig">
<img src="/assets/img/notebook/fine-tuning-lora-qlora-memory.png" alt="Three columns of boxes and arrows: Full Finetuning, LoRA and QLoRA, each with rows for optimizer state (32 bit), adapters (16 bit) and base model. Full fine-tuning has one large optimizer-state box updating a 16-bit transformer directly. LoRA has small optimizer boxes updating small adapters on a 16-bit transformer, with gradients flowing up from the base model to the adapters. QLoRA has the same adapters on a much smaller 4-bit transformer box, and a pink paging arrow moves optimizer state to and from a dotted CPU box." width="600" loading="lazy">
<figcaption>Figure 4. Where the memory goes in three ways of fine-tuning. Full fine-tuning keeps 32-bit optimizer state for every weight; LoRA keeps it only for the small 16-bit adapters (blue arrows: parameter updates; green: gradient flow); QLoRA also shrinks the frozen base to 4 bits and pages optimizer state to CPU memory when the GPU runs short (pink).
<span class="nb-credit">Source: Dettmers et al. (2023), <a href="https://arxiv.org/abs/2305.14314">QLoRA: Efficient Finetuning of Quantized LLMs</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">How many trainable parameters does LoRA with $$r = 16$$ add to a $$1024 \times 4096$$ weight matrix, and what fraction of the full matrix is that?</summary>

$$r(d + k) = 16 \times (1024 + 4096) = 81{,}920$$ parameters, against $$1024 \times 4096 = 4{,}194{,}304$$ for the full matrix: about 2%.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You must serve 50 customers, each with their own fine-tuned version of the same 7B model. How does LoRA change the serving setup?</summary>

Instead of 50 full checkpoints of about 13 GB each, keep one base model in GPU memory and 50 adapter files of tens of megabytes, and apply the right adapter per request. Serving systems can even batch requests that use different adapters (see [Merging and swapping adapters](#merging-and-swapping-adapters)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The ideal update for a layer has singular values $$(10, 5, 1, 0.5)$$. What fraction of its squared Frobenius norm does the best rank-2 approximation miss?</summary>

The missing part is $$1^2 + 0.5^2 = 1.25$$ out of $$100 + 25 + 1 + 0.25 = 126.25$$, about 1%, so a rank-2 LoRA loses little here. When the singular values fall off slowly, as for a task far from pretraining such as a new language, a small rank misses much more (see [Why a low-rank update is enough](#why-a-low-rank-update-is-enough)).

</details>

## Learn more
- [Hu et al., LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): the method, the parameter and memory savings on GPT-3, and the analysis of the rank of the update.
- [Ouyang et al., Training language models to follow instructions (InstructGPT)](https://arxiv.org/abs/2203.02155): step 1 of the pipeline, supervised fine-tuning on human demonstrations.
- [Biderman et al., LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673): LoRA against full fine-tuning on code and maths, by rank and by adapted layers.
- [Schulman et al., LoRA Without Regret](https://thinkingmachines.ai/blog/lora/): when LoRA matches full fine-tuning, and how to choose layers, rank and learning rate.
- [Zhou et al., LIMA](https://arxiv.org/abs/2305.11206): what 1,000 good examples can do, with tests of variety, quality and quantity.
- [Yu et al., LIONs](https://arxiv.org/abs/2407.06542) and [Lyu et al., Keeping LLMs Aligned After Fine-tuning](https://arxiv.org/abs/2402.18540): measurements of prompt masking and of chat templates. The second also shows that harmless fine-tuning data can weaken a model's safety training.
- [Lee et al., Learning Rate Matters](https://arxiv.org/abs/2602.04998) and [He et al., A Unified Study of LoRA Variants](https://arxiv.org/abs/2601.22708): fair comparisons of the many versions of LoRA.
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course): fine-tuning a pretrained model with the Trainer API.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lectures on post-training (SFT and alignment).
