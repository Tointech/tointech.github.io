---
title: Fine-Tuning and LoRA
updated: 2027-01-02
order: 6
tags: [llms, training]
aliases: [LoRA, Fine-Tuning, Instruction Tuning]
---
> **Why it matters.** A pretrained [[Language Model]] continues text; it does not yet follow instructions, use your company's format or know your domain. Fine-tuning adapts it with a short second training on carefully chosen examples. For a model with 7 billion weights, training all of them needs over 100 GB of GPU memory and gives a full copy of the model for every task. LoRA (low-rank adaptation) keeps the weights as they are and trains a small correction next to them, often with under 1% as many parameters. On many tasks the result is about as good.

**Builds on:** [[Pretraining and Scaling Laws]] · [[Matrices]] · [[Span, Basis and Rank]] · [[Singular Value Decomposition]] · [[Stochastic Gradient Descent]] · [[Adam]]<br>**Leads to:** [[RLHF and DPO]] · [[Vision-Language Models]] · [[Quantization]] · [[Mixed Precision]] · [[Knowledge Distillation]]
{: .nb-path}

## Supervised fine-tuning
**Supervised fine-tuning (SFT)** continues the training on pairs of a prompt and a good response, for example "Name the capital of Peru." and "The capital of Peru is Lima." When the prompts are instructions like this one, it is also called **instruction tuning**. The steps are:

1. Collect the pairs. The responses are written by people, or by a stronger model and then checked ([[Knowledge Distillation]]).
2. Turn each pair into one text with a **chat template**: fixed text and special tokens that mark where the user speaks and where the assistant speaks.
3. Train on these texts with the next-token loss of [[Language Models]], but count the loss only at the tokens of the response. The prompt tokens are **masked**: the model reads them, but is not trained to predict them.

Typical datasets have between a few thousand and a few hundred thousand pairs, far less text than pretraining uses.

Three details decide how well this works:

- **Variety and quality before quantity.** LIMA (Zhou et al., 2023) fine-tuned a 65B model on only 1,000 carefully chosen examples and got an assistant whose answers people judged good. In its tests on a 7B model, 16 times more data of the same kind did not improve the answers, while filtering out poor responses raised their score, given by ChatGPT, by 0.5 on a 6-point scale. The likely reason is that the knowledge is already there from pretraining, and the examples only show which style of answer is wanted. Teaching a new skill, such as harder programming, still needs many more examples.
- **Mask the prompt.** Without the mask the model also learns to write user prompts, which is not its job. With 1.6 million examples, masking raised the average score of a 2B model on a set of standard benchmarks from 47.1 to 53.8 (Yu et al., 2024).
- **Use the same chat template in training and in use.** In one experiment Llama 2-Chat 7B, fine-tuned on school maths, solved 34% of the test problems with the template it was trained with and 6% with another one, below the 15% it reached with that other template before any fine-tuning (Lyu et al., 2024). A model that seems broken after fine-tuning often just has the wrong template.

The main risk is **catastrophic forgetting**: the weights that hold general abilities are changed to fit the new data, and nothing in the new loss protects the old abilities. So after training on coding examples only, a model answers general questions worse. A high learning rate and many passes over the data make it stronger. LoRA reduces it but does not remove it ([measured below](#what-lora-trades-away)).

Fine-tuning can also teach a language model (LLM, large language model) a new kind of input. [[Vision-Language Models]] such as LLaVA first train a small network, the projector, that turns image features into vectors the LLM can read like tokens. Then they fine-tune the LLM, fully or with LoRA, on pictures with questions and answers about them.

## The memory bill of full fine-tuning
To train a weight you must store more than the weight: also its gradient, and the two running averages that the optimizer [[Adam]] keeps for it (its moments: the average of the gradient and of the squared gradient). [[Mixed Precision]] keeps some of these numbers in a 2-byte format (bf16) and the ones that need more accuracy in a 4-byte format (fp32). Together this is $$2 + 2 + 4 + 8 = 16$$ bytes per parameter:

| Stored for each parameter | Format | Bytes |
|---|---|---|
| weight used in the forward and backward pass | bf16 | 2 |
| gradient | bf16 | 2 |
| accurate master copy of the weight, which the optimizer updates | fp32 | 4 |
| the two moments of Adam | fp32 | 8 |

Take a model of Llama's 7B size, which has 6.74 billion parameters. It needs $$6.74 \times 16 \approx 108$$ GB, and the results stored during the forward pass (the activations) come on top. The saved model file (the checkpoint) has 2 bytes per weight, $$6.74 \times 2 \approx 13.5$$ GB, and every task produces a new one.

## LoRA
Pretraining already taught the model grammar, facts and reasoning patterns. Fine-tuning mostly has to *steer* what is already there: answer in the form of a dialogue, prefer a style, concentrate on one field. Write $$\Delta W$$ for the change that fine-tuning makes to a weight matrix, the matrix after minus the matrix before. The idea behind LoRA is that this change is simple, in the sense that it has low **[[Rank]]**: whatever the input is, it moves the layer's output along only a few directions. A matrix of size 4096 × 4096 and rank 8 can always be written as the product of a 4096 × 8 matrix and an 8 × 4096 matrix. So we can learn these two thin matrices directly and never build the big one.

**LoRA (Hu et al., 2021)** does exactly that. Freeze the pretrained matrix $$W_0$$, which has $$d$$ rows and $$k$$ columns, meaning that it is not trained any more. Learn two thin matrices $$A$$ and $$B$$ and add their product. The number $$r$$ is the chosen rank, much smaller than $$d$$ and $$k$$ ($$\ll$$ means "much smaller than"), and $$\alpha$$ is a fixed number that sets the size of the update:

$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\, B A, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d, k).
$$

- $$A$$ turns an input with $$k$$ numbers into only $$r$$ numbers, and $$B$$ turns these into $$d$$ numbers. So $$BA$$ has rank at most $$r$$.
- **Initialization:** the entries of $$A$$ are drawn from a Gaussian distribution and $$B = 0$$, so $$\Delta W = 0$$ at the start and training begins exactly at the pretrained model.
- **Forward pass:** $$h = W_0 x + \frac{\alpha}{r} B (A x)$$. Here $$x$$ is the input of the layer and $$h$$ its output. Compute $$Ax$$ first. That takes $$rk$$ multiplications, and multiplying the result by $$B$$ takes $$dr$$, so this side path costs $$r(d + k)$$ multiplications, where a full matrix costs $$dk$$.
- **Trainable parameters per matrix:** $$r(d + k)$$ instead of $$dk$$. Gradients and Adam's moments are stored only for $$A$$ and $$B$$. The trained pair is called an **adapter**.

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

The 4 numbers in $$B$$ and the 4 in $$A$$ define all 16 entries of $$BA$$. Row 3, for example, is 2 times $$A$$. Every row is a multiple of $$A$$, so the rank is 1. Take the input $$x = (1, 2, 0, 1)$$. Then $$Ax = 0.5 \cdot 1 + 0 \cdot 2 + (-1) \cdot 0 + 1 \cdot 1 = 1.5$$, a single number, and $$B(Ax) = 1.5 \cdot (1, 0, 2, -1) = (1.5, 0, 3, -1.5)$$. The product $$(BA)x$$ gives the same, but it needs 16 multiplications instead of $$4 + 4 = 8$$.

## Why B starts at zero
The starting values of $$A$$ and $$B$$ must do two things. Training should begin exactly at the pretrained model, so $$BA$$ must be 0. And training must be able to leave that point, so at least one of the two matrices must receive a non-zero gradient. There are three choices:

- **Both random:** $$\Delta W \ne 0$$ at step 0, so fine-tuning starts from a randomly perturbed model instead of the pretrained one.
- **Both zero:** $$\Delta W = 0$$, but both gradients are zero forever. Training never starts.
- **One zero, one random** (LoRA's choice): starts exactly at $$W_0$$ and still has a non-zero gradient.

The gradients explain the last two. Write $$s = \alpha / r$$. Let $$\mathcal{L}$$ be the training loss and $$g = \partial \mathcal{L} / \partial h$$ its gradient with respect to the layer's output, which backpropagation delivers. From $$h = W_0 x + s B (A x)$$, by the [[Chain Rule]]:

$$
\frac{\partial \mathcal{L}}{\partial B} = s\, g\, (A x)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = s\, B^\top g\, x^\top .
$$

The gradient for $$B$$ contains $$A$$, and the gradient for $$A$$ contains $$B$$. If both are zero, both gradients are zero. With $$B = 0$$ and $$A$$ random, the gradient for $$A$$ is zero, but the gradient for $$B$$ is not, because a random $$A$$ almost never gives $$Ax = 0$$. After the first step $$B \ne 0$$, and both matrices train.

## The α/r scale
Suppose you find a good learning rate with $$r = 8$$ and then move to $$r = 16$$. Without a correction, the same learning rate would now be too large. The reason is that the update is a sum with one term per rank,

$$
BA = \sum_{i=1}^{r} b_i a_i^\top ,
$$

where $$b_i$$ is column $$i$$ of $$B$$ and $$a_i^\top$$ is row $$i$$ of $$A$$. With [[Adam]], every parameter moves by roughly the learning rate per step, whatever the scale of its gradient, so each term grows as fast as before. But there are now twice as many terms. If the new ones push the same way, $$BA$$ grows about twice as fast.

Dividing by $$r$$ cancels that: the effective step size of $$\Delta W$$ stays roughly the same when you change $$r$$, and you do not have to retune the learning rate.

$$\alpha$$ is then just a constant; the LoRA authors set it to the first $$r$$ they tried and did not tune it, and many recipes use $$\alpha = r$$ or $$\alpha = 2r$$. (Later work argued that $$\alpha / \sqrt{r}$$ is the better scale when $$r$$ is large, because the new terms only partly push the same way, so $$BA$$ grows more slowly than $$r$$ and dividing by $$r$$ corrects too much. Adapters with a high rank then learn too slowly.)

## Why a low-rank update is enough
The [[Singular Value Decomposition|SVD]] writes any update as a sum of simple changes, $$\Delta W = \sum_i \sigma_i u_i v_i^\top$$. Each term has rank 1: it looks at how much of the input points along the unit vector $$v_i$$ and moves the output along the unit vector $$u_i$$. The singular value $$\sigma_i$$ says how strongly. They are sorted from strongest to weakest: $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$.

The best rank-$$r$$ approximation keeps the first $$r$$ terms. What it loses, measured as the squared (Frobenius) error, is the sum of the squares of the rest, $$\sum_{i > r} \sigma_i^2$$. Two examples with four directions, both cut to rank 2:

- Singular values 6, 3, 0.2 and 0.1: the error is $$0.2^2 + 0.1^2 = 0.05$$ out of a total of $$36 + 9 + 0.05 = 45.05$$, about 0.1%.
- Singular values 3, 3, 3 and 3: the error is $$3^2 + 3^2 = 18$$ out of $$4 \cdot 9 = 36$$, which is half.

So LoRA loses little when the singular values of the *ideal* update, the one that full fine-tuning would find, fall off quickly: when fine-tuning changes the layer along a few dominant directions.

Three observations suggest they do:

- **Fine-tuning moves weights a small distance from a very good starting point.** The layers already compute useful features of text; fine-tuning mostly changes how much each one counts. Earlier work, which motivated LoRA, tested this. Instead of letting all weights move freely, it let them move only along a few hundred to a few thousand randomly chosen directions. Fine-tuning still reached most of its usual quality. The smallest number of directions that is enough is called the "intrinsic dimension".
- **Small ranks match full fine-tuning.** The LoRA paper found that very small ranks (single digits) on the attention projections already matched full fine-tuning on their benchmarks, and that the strongest directions learned with $$r = 8$$ and with $$r = 64$$ are largely the same. So the other 56 directions added little that was useful.
- **The update amplifies what is already there.** In the paper's analysis, $$\Delta W$$ acts along directions that $$W_0$$ already has but with a small singular value, and makes them stronger.

Figure 2 shows the second point on GPT-3 175B, with two tasks. In WikiSQL the model turns a question into a database query in the language SQL. In MultiNLI it decides whether one sentence follows from another, contradicts it, or neither. LoRA is compared with full fine-tuning and with older methods that train few parameters. The prefix methods, for example, train a few extra vectors that are placed in front of the input.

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

For the whole model with 6.74B parameters and 32 layers:

- LoRA on the query and value projections only (as in the paper): $$2 \times 32 \times 65{,}536 = 4.2$$M trainable parameters, $$0.06\%$$ of the model;
- LoRA on all seven weight matrices of each layer. Four belong to attention (query, key, value and output), each 4096 × 4096. Three belong to the MLP, the layer's small feed-forward network, each with sides 4096 and 11,008. Per layer that is $$4 \times 65{,}536 + 3 \times 8 \times (4096 + 11{,}008) = 624{,}640$$, and in all $$32 \times 624{,}640 = 20.0$$M, still only $$0.3\%$$.

Memory: the frozen base model takes $$6.74 \times 2 \approx 13.5$$ GB in bf16. The 20M adapter parameters take $$20\text{M} \times 16$$ bytes $$= 0.32$$ GB during training, versus about 108 GB for full fine-tuning. The saved adapter file, with 2 bytes per parameter, has about 40 MB instead of 13.5 GB.

**Which layers, what rank.** The LoRA paper adapted only the attention projections. Later comparisons (the QLoRA paper below; Biderman et al., 2024; Schulman et al., 2025) found that this is not always enough: to match full fine-tuning, the MLP matrices need adapters too, and a higher rank on attention alone does not make up for them. The flat curves of Figure 2 come from tasks with very short answers, a label or one SQL query. When the data holds more to learn, rank starts to matter, because it limits how much an adapter can store: with about 100,000 coding examples it took $$r = 256$$ to match full fine-tuning, and with 20 billion tokens of new code full fine-tuning stayed ahead at every rank tried (Biderman et al., 2024). The best learning rate for LoRA is also about ten times the one for full fine-tuning, so do not reuse the old value.

<figure class="nb-fig">
<div class="nb-widget" data-widget="lora" data-config='{"d":4096,"r":8}'></div>
<figcaption>Try it: the full d × d update next to the two LoRA factors, drawn to scale. Raise r and watch the share of the full parameter count: with d = 4096 it is 0.39% at r = 8, 3.1% at r = 64 and still only 12.5% at r = 256.</figcaption>
</figure>

## What LoRA trades away
**It learns less and forgets less.** A small adapter can move the model only a little, which limits both what it can learn and what it can damage. Figure 3 shows the second half: the original model answers 0.67 (67%) of a set of general questions correctly. After 16 passes over the coding examples, this has dropped to about 0.41 with full fine-tuning, to about 0.52 with LoRA at $$r = 256$$, and only to about 0.61 at $$r = 16$$. So a higher rank lets the model learn more and forget more. Raise it when the adapter cannot fit your data. Always test the model on general questions as well as on your own task, because the loss on your task will not show the damage.

<figure class="nb-fig">
<img src="/assets/img/notebook/fine-tuning-lora-forgetting.png" alt="Two line plots of the average accuracy on HellaSwag, ARC-Challenge and WinoGrande for Llama-2-7B, with the base model as a dashed line at 0.67. Left, continued pretraining on Python code from 0.25 to 20 billion tokens: LoRA with ranks 16, 64 and 256 ends between 0.635 and 0.617, full fine-tuning falls to 0.545. Right, instruction fine-tuning on code for 1 to 16 epochs: LoRA rank 16 ends at 0.61, rank 64 at 0.51, rank 256 at 0.52, full fine-tuning at 0.41." width="680" loading="lazy">
<figcaption>Figure 3. Forgetting while learning to code. The vertical axis is the average accuracy on three general benchmarks that have nothing to do with code; the dashed line is the model before fine-tuning. Left: training on 0.25 to 20 billion tokens of Python. Right: 1 to 16 epochs on about 110,000 coding instructions. Full fine-tuning (black) forgets most, and among the LoRA runs the lowest rank (pink) forgets least.
<span class="nb-credit">Source: Biderman et al. (2024), <a href="https://arxiv.org/abs/2405.09673">LoRA Learns Less and Forgets Less</a>, Fig. 2, panels A and B (cropped). CC BY 4.0.</span></figcaption>
</figure>

**Variants matter less than the learning rate.** Many papers modify LoRA: DoRA trains the length of each weight vector separately from its direction, PiSSA starts $$A$$ and $$B$$ from the largest singular directions of $$W_0$$ instead of from noise, rsLoRA uses the $$\alpha / \sqrt{r}$$ scale mentioned above. Most report clear gains over plain LoRA, but often at one shared learning rate, which can suit the new method and not the old one. When Lee et al. (2026) searched the learning rate for each of nine variants and for plain LoRA, the best results of all of them were within 1–2% of each other. An independent comparison of variants (He et al., 2026) also found plain LoRA level with or ahead of most of them once it was well tuned.

**A sensible starting point**, following Schulman et al. (2025): adapters on every linear layer including the MLPs, $$\alpha = 32$$, and a learning rate about 10 times the one you would use for full fine-tuning. Then try a few learning rates around it before you change anything else. Keep the batch small, since LoRA loses more than full fine-tuning at large batch sizes.

## Merging and swapping adapters
After training, compute $$W = W_0 + \frac{\alpha}{r} BA$$ once and store it as one ordinary matrix. Because matrix multiplication distributes over addition, $$W x = W_0 x + \frac{\alpha}{r} B A x$$ exactly: the merged model gives the same outputs with **no extra inference cost**. Merging can also be undone: subtract $$\frac{\alpha}{r} BA$$ again, and you get $$W_0$$ back except for tiny rounding errors.

The alternative is to keep the adapters separate: one base model in memory and a small $$(A, B)$$ pair per task or per user, swapped in per request. [[Inference Serving|Serving systems]] can even batch requests that use different adapters, paying the small side-path cost instead of holding many full models.

## QLoRA
**QLoRA** goes one step further: store the frozen $$W_0$$ in 4-bit [[Quantization|quantized]] form and train bf16 LoRA adapters on top. To quantize means to round each weight to one of a few allowed values, here $$2^4 = 16$$, so that 4 bits, or 0.5 bytes, are enough to store it. The base model then takes about $$6.74 \times 0.5 \approx 3.4$$ GB instead of 13.5 GB, and fine-tuning a 7B model fits on a single consumer GPU. QLoRA uses three techniques:

- **4-bit NormalFloat (NF4).** Pretrained weights are roughly bell-shaped, with many values near 0 and few far from it. So the 16 allowed values are not evenly spaced. They lie closer together near 0, at positions taken from the normal distribution, and the many small weights are rounded more accurately.
- **Block-wise scales and double quantization.** Each block of 64 weights has its own scale, one number that stretches the 16 allowed values to the range of that block. Storing a scale in fp32 takes 32 bits, which adds $$32/64 = 0.5$$ bits per weight. Quantizing the scales themselves brings that down to about 0.13 bits.
- **Paged optimizers** move Adam's moments to the computer's main memory for a moment when the GPU memory is full, for example during a very long training text, instead of stopping with an error.

In each forward and backward pass, the 4-bit weights of the layer being computed are turned back into bf16 numbers (dequantized) for the matrix product. Gradients flow *through* $$W_0$$ (adapters in earlier layers need $$\partial \mathcal{L} / \partial x$$) but $$W_0$$ itself is never updated. Merging needs care here: merging a QLoRA adapter means adding a bf16 update to a 4-bit matrix, so you dequantize, add, and re-quantize if you want a 4-bit model again; the result differs slightly from what was trained.

<figure class="nb-fig">
<img src="/assets/img/notebook/fine-tuning-lora-qlora-memory.png" alt="Three columns of boxes and arrows: Full Finetuning, LoRA and QLoRA, each with rows for optimizer state (32 bit), adapters (16 bit) and base model. Full fine-tuning has one large optimizer-state box updating a 16-bit transformer directly. LoRA has small optimizer boxes updating small adapters on a 16-bit transformer, with gradients flowing up from the base model to the adapters. QLoRA has the same adapters on a much smaller 4-bit transformer box, and a pink paging arrow moves optimizer state to and from a dotted CPU box." width="600" loading="lazy">
<figcaption>Figure 4. Where the memory goes in three ways of fine-tuning. Full fine-tuning keeps 32-bit optimizer state for every weight; LoRA keeps it only for the small 16-bit adapters (blue arrows: parameter updates; green: gradient flow); QLoRA also shrinks the frozen base to 4 bits and pages optimizer state to CPU memory when the GPU runs short (pink).
<span class="nb-credit">Source: Dettmers et al. (2023), <a href="https://arxiv.org/abs/2305.14314">QLoRA: Efficient Finetuning of Quantized LLMs</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">How many trainable parameters does LoRA with $$r = 16$$ add to a $$1024 \times 4096$$ weight matrix, and what fraction of the full matrix is that?</summary>

$$r(d + k) = 16 \times (1024 + 4096) = 81{,}920$$ parameters, against $$1024 \times 4096 = 4{,}194{,}304$$ for the full matrix: $$81{,}920 / 4{,}194{,}304 \approx 0.02$$, about 2%.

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
