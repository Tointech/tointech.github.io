---
title: Pretraining and Scaling Laws
status: leaf
updated: 2026-12-05
order: 3
tags: [llms, scaling]
aliases: [Scaling Laws, Pretraining, Chinchilla]
---
> **Why it matters.** Pretraining a large model costs millions of GPU-hours, so you get one shot. Scaling laws are the empirical finding that the loss of a [[Language Model]] falls as a smooth, predictable power law in model size, data and compute. That lets you run small experiments, fit a curve, and decide *before* the big run how large the model should be and how many tokens to feed it.

**Builds on:** [[Language Models]] · [[Tokenization]] · [[Transformer]] · [[Stochastic Gradient Descent]] · [[Overfitting and Generalization]]<br>**Leads to:** [[Fine-Tuning and LoRA]] · [[In-Context Learning]] · [[FLOPs and Memory of a Transformer]] · [[Data Parallelism]] · [[Mixed Precision]]
{: .nb-path}

## Intuition
**Pretraining** is plain next-token prediction on a huge, mostly unlabeled corpus (web pages, books, code, papers), typically trillions of tokens, for a single pass or close to it. Nothing about it is special except scale.

With a fixed compute budget you face a trade-off: a bigger model learns more per token but sees fewer tokens; a smaller model sees more tokens but saturates sooner. Too big and you stop while it is still badly undertrained; too small and extra data stops helping. Scaling laws tell you where the sweet spot is, and the surprising part is how *regular* the curves are: straight lines on log-log plots over many orders of magnitude.

## The idea
**Compute.** Training a dense Transformer with $$N$$ parameters on $$D$$ tokens costs about

$$
C \approx 6 N D \ \text{FLOPs}.
$$

Why 6: the forward pass does one multiply and one add per parameter per token (2 FLOPs), and the backward pass costs about twice the forward (4 FLOPs), because it computes gradients with respect to both activations and weights. The attention-score term is ignored; it is small unless the context is very long. See [[FLOPs and Memory of a Transformer]] for the full count.

**Kaplan et al. (2020).** Fitting many runs, OpenAI found power laws such as $$L(N) \propto N^{-0.076}$$ (enough data), $$L(D) \propto D^{-0.095}$$ (big enough model) and, along the best runs, $$L(C) \propto C^{-0.050}$$. Their recommendation for spending compute was

$$
N_{\text{opt}} \propto C^{0.73}, \qquad D_{\text{opt}} \propto C^{0.27},
$$

i.e. put most of a bigger budget into a bigger model. GPT-3 (175B parameters, 300B tokens, under 2 tokens per parameter) followed this recipe.

**Chinchilla (Hoffmann et al., 2022).** DeepMind redid the analysis with three methods, including fixing the compute and varying the split ("iso-FLOP curves") and a fitted loss surface

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}} .
$$

Each term has a meaning: $$E$$ is the irreducible loss (the entropy of text itself), $$A / N^\alpha$$ is the penalty for a finite model, $$B / D^\beta$$ the penalty for finite data. Minimizing $$L$$ subject to $$6ND = C$$ gives $$N_{\text{opt}} \propto C^{\beta/(\alpha+\beta)}$$ and $$D_{\text{opt}} \propto C^{\alpha/(\alpha+\beta)}$$. The answer: both exponents are about **0.5**, so parameters and tokens should grow *equally*, at roughly

$$
D_{\text{opt}} \approx 20\, N_{\text{opt}} \quad \text{(about 20 tokens per parameter)}.
$$

To test it they trained Chinchilla, 70B parameters on 1.4T tokens, with the same compute as their 280B-parameter Gopher trained on 300B tokens, and Chinchilla was better on nearly every benchmark. Many earlier large models had been heavily undertrained.

**Why did Kaplan get a different answer?** Mainly the learning-rate schedule: Kaplan used one schedule length for all runs, so models trained on fewer tokens were evaluated mid-schedule and looked worse than they should, which biased the fit toward big models. Later re-analyses also point to counting only non-embedding parameters and fitting mostly on small models.

<figure class="nb-fig">
<svg viewBox="0 0 520 250" width="520" role="img" aria-label="With 100 times more compute, Kaplan scaling grows parameters about 29 times and tokens 3.5 times; Chinchilla grows both 10 times">
<text class="tb" x="20" y="22">Spend 100× more compute (C = 6ND): how much bigger N and D?</text>
<text class="t" x="130" y="48">Kaplan et al. 2020: N ∝ C^0.73, D ∝ C^0.27</text>
<text class="ts" x="122" y="69" text-anchor="end">parameters N</text>
<rect class="f2" x="130" y="56" width="204.4" height="18" fill-opacity="0.8"/>
<text class="t" x="340.4" y="70">×29</text>
<text class="ts" x="122" y="93" text-anchor="end">tokens D</text>
<rect class="f2" x="130" y="80" width="75.6" height="18" fill-opacity="0.8"/>
<text class="t" x="211.6" y="94">×3.5</text>
<text class="t" x="130" y="136">Chinchilla 2022: N ∝ C^0.5, D ∝ C^0.5</text>
<text class="ts" x="122" y="157" text-anchor="end">parameters N</text>
<rect class="f1" x="130" y="144" width="140.0" height="18" fill-opacity="0.8"/>
<text class="t" x="276.0" y="158">×10</text>
<text class="ts" x="122" y="181" text-anchor="end">tokens D</text>
<rect class="f1" x="130" y="168" width="140.0" height="18" fill-opacity="0.8"/>
<text class="t" x="276.0" y="182">×10</text>
<line class="grid" x1="130" y1="52" x2="130" y2="102"/><line class="grid" x1="130" y1="140" x2="130" y2="216"/><text class="ts tc" x="130" y="232">×1</text>
<line class="grid" x1="270" y1="52" x2="270" y2="102"/><line class="grid" x1="270" y1="140" x2="270" y2="216"/><text class="ts tc" x="270" y="232">×10</text>
<line class="grid" x1="410" y1="52" x2="410" y2="102"/><line class="grid" x1="410" y1="140" x2="410" y2="216"/><text class="ts tc" x="410" y="232">×100</text>
<text class="ts" x="434" y="232">(log scale)</text>
</svg><figcaption>Figure 1. How each prescription splits a 100× larger compute budget. Kaplan's puts it mostly into parameters (×29 model, ×3.5 data); Chinchilla's splits it evenly (×10 each), which keeps tokens per parameter constant at about 20.</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="scaling" data-config='{"log_c":21}'></div>
<figcaption>Try it: each compute budget C fixes a curve of possible (N, D = C / 6N) splits. Too small a model (left) or too big (right) both lose; the marked minimum is the compute-optimal model. Notice how flat the bottom is, and how the optimum moves right by about √10 for every 10× in compute.</figcaption>
</figure>

## Worked example
The widget and this example use Chinchilla's fitted loss as refitted by Besiroglu et al. (2024): $$E = 1.82$$, $$A = 482.0$$, $$B = 2085.4$$, $$\alpha = 0.348$$, $$\beta = 0.366$$. Then $$\beta/(\alpha+\beta) = 0.51$$, consistent with "grow N and D equally".

**1. Size a model for a budget.** With $$C = 10^{21}$$ FLOPs and $$D = 20N$$: $$C = 6 \cdot N \cdot 20N = 120 N^2$$, so

$$
N = \sqrt{10^{21} / 120} = 2.9 \times 10^{9}, \qquad D = 20N = 5.8 \times 10^{10} .
$$

A 2.9B model on 58B tokens. Numerically minimizing the fitted $$L$$ along $$6ND = 10^{21}$$ gives 2.8B parameters and 60B tokens (22 tokens per parameter), predicted loss 2.31 nats per token.

**2. Cost a training run.** A 7B model at 20 tokens per parameter needs $$D = 140$$B tokens and

$$
C = 6 \times 7 \times 10^{9} \times 1.4 \times 10^{11} = 5.9 \times 10^{21} \ \text{FLOPs}.
$$

An A100 delivers roughly 312 TFLOP/s in bf16 at peak; at a realistic 40% utilization that is about $$1.25 \times 10^{14}$$ FLOP/s, so the run takes $$5.9 \times 10^{21} / 1.25 \times 10^{14} \approx 4.7 \times 10^{7}$$ GPU-seconds $$\approx 13{,}000$$ GPU-hours, i.e. about 13 hours on 1,024 GPUs.

**3. Chinchilla vs Gopher.** Plugging into the fitted law: Chinchilla (70B, 1.4T tokens, $$C \approx 5.9 \times 10^{23}$$) gets $$L = 1.976$$; Gopher (280B, 300B tokens, $$C \approx 5.0 \times 10^{23}$$) gets $$L = 2.001$$. Four times fewer parameters, lower loss, and 4× cheaper to run afterwards.

**4. Over-training on purpose.** Training a 7B model on 15T tokens (about 2,100 tokens per parameter) costs $$C = 6.3 \times 10^{23}$$, Chinchilla's budget. The compute-optimal model for that budget (about 76B on 1.4T tokens) reaches $$L = 1.974$$; the 7B model reaches 2.032, only 0.06 nats worse, yet every generated token costs about 10× less. Since a deployed model serves far more tokens than it was trained on, modern open models (e.g. Llama 3 8B on over 15T tokens) are deliberately trained far past the 20:1 point.

## Where it shows up
- [[FLOPs and Memory of a Transformer]] derives $$6ND$$ and the memory a run needs; [[Data Parallelism]] and [[Mixed Precision]] are how you actually spend $$10^{21}$$+ FLOPs.
- [[Tokenization]]: "tokens" in $$D$$ depend on the tokenizer, so token counts from different models are not directly comparable.
- [[Fine-Tuning and LoRA]] starts from the pretrained model; fine-tuning compute is tiny next to pretraining.
- [[In-Context Learning]] and other abilities appear as pretraining loss falls; scaling laws predict loss well, but specific downstream skills less reliably.

## Pitfalls
- **Compute-optimal is not deployment-optimal.** Chinchilla minimizes *training* compute for a given loss; when inference dominates the cost, a smaller model trained longer is better.
- **The printed Chinchilla constants are inconsistent.** The values in Hoffmann et al. (E = 1.69, A = 406.4, B = 410.7, α = 0.34, β = 0.28) imply about 90 tokens per parameter at Chinchilla's budget, contradicting the paper's own ~20. The Besiroglu et al. replication refits the data and recovers ~18–20; use its constants (as here) if you plug numbers into the formula.
- **Extrapolating too far.** The laws hold for a fixed architecture, data mix and well-tuned hyperparameters; changing any of these (or running out of unique data and repeating epochs) shifts the curves.

## Learn more
- [Kaplan et al., Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361): the power-law plots and the original compute-allocation rule.
- [Hoffmann et al., Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556): the three estimation approaches, iso-FLOP curves and the 70B vs 280B comparison.
- [Besiroglu et al., Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102): the refitted constants used above and why the originals disagree with the 20:1 rule.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the scaling-laws lectures and assignment.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): turning FLOP counts into wall-clock time on real accelerators.
