---
title: Pretraining and Scaling Laws
updated: 2027-01-01
order: 3
tags: [llms, scaling]
aliases: [Scaling Laws, Pretraining, Chinchilla]
---

> **Why it matters.** Pretraining a large model costs millions of GPU-hours, so you get one shot. Scaling laws are the empirical finding that the loss of a [[Language Model]] falls as a smooth, predictable power law in model size, data and compute. That lets you run small experiments, fit a curve, and decide *before* the big run how large the model should be and how many tokens to feed it.

**Builds on:** [[Language Models]] · [[Tokenization]] · [[Transformer]] · [[Stochastic Gradient Descent]] · [[Overfitting and Generalization]] · [[Lagrange Multipliers]]<br>**Leads to:** [[Fine-Tuning and LoRA]] · [[In-Context Learning]] · [[FLOPs and Memory of a Transformer]] · [[Data Parallelism]] · [[Mixed Precision]] · [[Long Context]]
{: .nb-path}

## One budget, two ways to spend it

**Pretraining** is plain next-token prediction on a huge, mostly unlabelled corpus (web pages, books, code, papers), typically trillions of tokens, for a single pass or close to it. The objective is nothing special; the scale is, and so is the work that goes into the corpus.

**Making the corpus.** Raw web text is not used as it comes. Pages are stripped down to their text, near-duplicates are removed ([[Data Quality]]), poor pages are filtered out by rules or by a small classifier, and the sources are mixed in chosen proportions. At a fixed budget this changes the result a lot. In one controlled test, the same 7B model was trained twice on 138B tokens with the same settings. Keeping only the 10% of web pages that a small classifier scored best raised its accuracy on MMLU, a set of four-option exam questions, from 25.5% (chance is 25%) to 38.3% (DCLM, Li et al., 2024). At a lower learning rate the same filter gained less, reaching 29.2%. The scaling laws below hold for one fixed corpus.

With a fixed compute budget you face a trade-off: a bigger model learns more per token but sees fewer tokens; a smaller model sees more tokens but saturates sooner. Too big and you stop while it is still badly undertrained; too small and extra data stops helping. Scaling laws tell you which size is best for your budget. The curves are very *regular*: straight lines on log-log plots over many orders of magnitude.

## Where C ≈ 6ND comes from

Training a dense Transformer with $$N$$ parameters on $$D$$ tokens costs about

$$
C \approx 6 N D \ \text{FLOPs}.
$$

Almost all parameters sit in weight matrices, and almost all work is matrix multiplication. Count one linear layer $$y = x W$$ with $$W \in \mathbb{R}^{m \times n}$$, so it has $$mn$$ parameters, applied to one token $$x \in \mathbb{R}^{m}$$:

- **Forward:** each output is a sum of $$m$$ products, so $$mn$$ multiplies and $$mn$$ adds: $$2mn$$ FLOPs, i.e. **2 FLOPs per parameter**.
- **Backward, gradient for the input:** $$\partial L / \partial x = (\partial L / \partial y)\, W^\top$$, another matrix product of the same size: 2 FLOPs per parameter. This is what lets the gradient flow to earlier layers ([[Backpropagation]]).
- **Backward, gradient for the weights:** $$\partial L / \partial W = x^\top (\partial L / \partial y)$$, an outer product of the same size: 2 more FLOPs per parameter.

Total $$2 + 2 + 2 = 6$$ FLOPs per parameter per token; multiply by $$N$$ parameters and $$D$$ tokens. Two things are left out: the attention scores $$QK^\top$$ and their product with $$V$$ have no parameters, and they are small unless the context is very long; the optimizer update costs a few FLOPs per parameter per *step*, not per token, so it is negligible. For a [[Mixture of Experts]] model, $$N$$ is the number of parameters active for each token, not the total. See [[FLOPs and Memory of a Transformer]] for the full count.

## Kaplan's power laws

**Kaplan et al. (2020).** Fitting many runs, OpenAI found power laws such as $$L(N) \propto N^{-0.076}$$ (enough data), $$L(D) \propto D^{-0.095}$$ (big enough model) and, along the best runs, $$L(C) \propto C^{-0.050}$$. A power law is a straight line on a log-log plot: $$\log L = \text{const} - 0.076 \log N$$. Read the exponent as "10× more parameters multiplies the loss by $$10^{-0.076} = 0.84$$". Their recommendation for spending compute was

$$
N_{\text{opt}} \propto C^{0.73}, \qquad D_{\text{opt}} \propto C^{0.27},
$$

i.e. put most of a bigger budget into a bigger model. GPT-3 (175B parameters, 300B tokens, under 2 tokens per parameter) followed this recipe.

<figure class="nb-fig">
<img src="/assets/img/notebook/pretraining-scaling-kaplan-power-laws.png" alt="Three log-log panels of test loss. Left: test loss against compute in PF-days from 1e-9 to 10, with many faint blue learning curves whose lower envelope follows an orange line L = (C_min / 2.3e8)^-0.050. Middle: loss against dataset size in tokens from about 2e7 to 2e9, points on a straight line L = (D / 5.4e13)^-0.095. Right: loss against non-embedding parameters from about 1e4 to 1e9, points on a straight line L = (N / 8.8e13)^-0.076." width="680" loading="lazy">
<figcaption>Figure 1. Kaplan's three power laws: language-model test loss against compute, dataset size and parameters, each on log-log axes, where a power law is a straight line. On the left every faint curve is one training run; the black lower envelope is the best loss reachable at each compute budget. In the middle and right panels the other two resources are made large enough not to limit the loss.
<span class="nb-credit">Source: Kaplan et al. (2020), <a href="https://arxiv.org/abs/2001.08361">Scaling Laws for Neural Language Models</a>, Fig. 1.</span></figcaption>
</figure>

## Chinchilla's loss surface

**Chinchilla (Hoffmann et al., 2022).** DeepMind redid the analysis with three methods. The most direct is the **iso-FLOP** method, which compares models that all cost the same to train:

1. Fix a budget $$C$$.
2. Train several model sizes $$N$$, each on the number of tokens that the budget allows, $$D = C / 6N$$.
3. Plot the final loss against $$N$$. The curve is U-shaped: too small a model underfits, too big a model sees too few tokens. Its minimum is the best $$N$$ for that budget.
4. Repeat for several budgets and fit a line through the minima on a log-log plot (Figure 2).

The third method fits one formula to all runs:

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}} .
$$

Each term has a meaning: $$E$$ is the irreducible loss (the entropy of text itself), $$A / N^\alpha$$ is the penalty for a finite model, $$B / D^\beta$$ the penalty for finite data. With infinite parameters and data both penalties vanish and the loss tends to $$E$$.

<figure class="nb-fig">
<img src="/assets/img/notebook/pretraining-scaling-chinchilla-isoflop.svg" alt="Three panels. Left: training loss against parameters from about 50M to 30B on a log axis, one U-shaped curve of points for each of nine compute budgets from 6e18 to 3e21 FLOPs; higher budgets give lower curves whose minimum moves to larger models. Centre: the optimal parameter count at each budget, black dots on a straight orange line on log-log axes, extrapolated to 63B parameters at about 5.8e23 FLOPs. Right: the optimal number of tokens, also on a straight line, extrapolated to 1.4T tokens at the same budget." width="680" loading="lazy">
<figcaption>Figure 2. The iso-FLOP method on Chinchilla's own runs. Left: at each fixed budget (one colour per budget, from 6 × 10¹⁸ to 3 × 10²¹ FLOPs) final loss against model size has a clear valley. Centre and right: the valley positions lie on straight lines in log-log space, for the optimal parameter count and for the optimal token count. Extrapolated to Gopher's budget, the lines give 63B parameters and 1.4T tokens, which led to the 70B Chinchilla model.
<span class="nb-credit">Source: Hoffmann et al. (2022), <a href="https://arxiv.org/abs/2203.15556">Training Compute-Optimal Large Language Models</a>, Fig. 3.</span></figcaption>
</figure>

The numbers in this note and in the widget below use Chinchilla's fitted loss as refitted by Besiroglu et al. (2024): $$E = 1.82$$, $$A = 482.0$$, $$B = 2085.4$$, $$\alpha = 0.348$$, $$\beta = 0.366$$. Then $$\beta/(\alpha+\beta) = 0.51$$, consistent with "grow N and D equally".

Why not the constants printed in the Chinchilla paper? They imply many more tokens per parameter than the paper's own 20 (Figure 3). The optimizer that fitted them had stopped before it converged, as the authors later confirmed.

## Deriving the compute-optimal model size

For a fixed budget, which $$N$$ and $$D$$ give the lowest loss?

Try a few sizes first. With $$C = 10^{21}$$ FLOPs, each choice of $$N$$ fixes $$D = C / 6N$$, and the fitted formula gives both penalties:

| $$N$$ | $$D$$ | model penalty $$A / N^\alpha$$ | data penalty $$B / D^\beta$$ | loss |
|---|---|---|---|---|
| 0.7B | 238B | 0.403 | 0.143 | 2.366 |
| 2.8B | 60B | 0.249 | 0.237 | 2.306 |
| 11B | 15B | 0.154 | 0.392 | 2.366 |

A bigger model lowers the first penalty and raises the second. The loss is lowest in the middle row, where the two penalties are almost equal. To find the exact point, and for any budget, solve

$$
\min_{N, D}\ E + A N^{-\alpha} + B D^{-\beta} \quad \text{subject to} \quad 6 N D = C .
$$

Use a [[Lagrange Multipliers|Lagrange multiplier]] $$\lambda$$: at the optimum the gradient of the loss is parallel to the gradient of the constraint.

$$
\frac{\partial L}{\partial N} = -\alpha A N^{-\alpha - 1} = \lambda \cdot 6 D, \qquad \frac{\partial L}{\partial D} = -\beta B D^{-\beta - 1} = \lambda \cdot 6 N .
$$

Multiply the first equation by $$N$$ and the second by $$D$$. Both right-hand sides become $$6 \lambda N D$$, so the left-hand sides are equal:

$$
\alpha \cdot \frac{A}{N^{\alpha}} = \beta \cdot \frac{B}{D^{\beta}} .
$$

In words: **at the best split, the two penalties, each multiplied by its exponent, are equal.** If the model term were larger, moving a little compute from tokens to parameters would lower the loss, and vice versa. (Substituting $$D = C / 6N$$ and setting $$dL/dN = 0$$ gives the same condition.)

Solving this condition together with the budget gives two power laws, in which $$G$$ is a constant built from the fitted numbers:

$$
N_{\text{opt}} = G \left(\tfrac{C}{6}\right)^{\beta / (\alpha + \beta)}, \qquad D_{\text{opt}} = \frac{C/6}{N_{\text{opt}}} = G^{-1} \left(\tfrac{C}{6}\right)^{\alpha / (\alpha + \beta)}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{1/(\alpha + \beta)} .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Solving for N</summary>

Substitute $$D = C / (6N)$$, so $$D^{-\beta} = (C/6)^{-\beta} N^{\beta}$$:

$$
\alpha A N^{-\alpha} = \beta B \left(\tfrac{C}{6}\right)^{-\beta} N^{\beta}
$$

$$
N^{\alpha + \beta} = \frac{\alpha A}{\beta B} \left(\tfrac{C}{6}\right)^{\beta}
$$

Take the $$(\alpha + \beta)$$-th root to get $$N_{\text{opt}}$$; the budget then gives $$D_{\text{opt}}$$.

</details>

The exponents add up to 1, as they must since $$N D = C/6$$. Chinchilla's fits gave both exponents about **0.5**, so parameters and tokens should grow *equally*, at roughly

$$
D_{\text{opt}} \approx 20\, N_{\text{opt}} \quad \text{(about 20 tokens per parameter)}.
$$

The ratio is not exactly constant: $$D_{\text{opt}} / N_{\text{opt}} = G^{-2} (C/6)^{(\alpha - \beta)/(\alpha + \beta)}$$, and with the refitted $$\alpha = 0.348$$, $$\beta = 0.366$$ (above) the exponent is $$-0.025$$, so it drifts slowly from about 22 tokens per parameter at $$10^{21}$$ FLOPs to 18 at $$10^{24}$$.

## Sizing a model for 10²¹ FLOPs

With $$C = 10^{21}$$ FLOPs and the rule of thumb $$D = 20N$$: $$C = 6 \cdot N \cdot 20N = 120 N^2$$, so

$$
N = \sqrt{10^{21} / 120} = 2.9 \times 10^{9}, \qquad D = 20N = 5.8 \times 10^{10} .
$$

A 2.9B model on 58B tokens. Numerically minimizing the fitted $$L$$ along $$6ND = 10^{21}$$ gives 2.8B parameters and 60B tokens (22 tokens per parameter), predicted loss 2.31 nats per token. At the optimum the two penalties are 0.249 (model) and 0.237 (data), and indeed $$0.348 \times 0.249 = 0.366 \times 0.237 = 0.087$$.

**How flat is the bottom?** At the same budget, a model 2× too small or 2× too big loses only 0.015 nats; 4× off loses 0.06; 10× off loses 0.17. Being roughly right matters, being exactly right does not.

<figure class="nb-fig">
<div class="nb-widget" data-widget="scaling" data-config='{"log_c":21}'></div>
<figcaption>Try it: each compute budget C fixes a curve of possible (N, D = C / 6N) splits. Too small a model (left) or too big (right) both lose; the marked minimum is the compute-optimal model. Notice how flat the bottom is, and how the optimum moves right by about √10 for every 10× in compute.</figcaption>
</figure>

## Why Kaplan got a different answer

The two prescriptions differ sharply. With a 100× larger budget, Kaplan's rule gives a model 29× larger trained on only 3.5× more tokens. Chinchilla's grows both 10×, which keeps tokens per parameter at about 20.

Why the difference? The Chinchilla authors blamed the learning-rate schedule: Kaplan used one long cosine schedule for all runs, so shorter runs were stopped before their learning rate had decayed and looked worse than they should. Later experiments found that this is the smallest part of the answer. Porian et al. (2024) reproduced Kaplan's steep exponent and then corrected the set-up one step at a time:

| set-up | exponent $$a$$ in $$N_{\text{opt}} \propto C^{a}$$ |
|---|---|
| as in Kaplan et al. | 0.84 |
| also count the output layer in $$N$$ and in the FLOPs | 0.71 |
| also shorten the learning-rate warmup for small models | 0.60 |
| also match the cosine decay to the length of each run | 0.57 |
| instead of the decay, tune batch size, learning rate and Adam's $$\beta_2$$ for each model size | 0.50 |

(Kaplan's raw fit gave 0.88; the published 0.73 already includes a correction for the batch size.)

The fixes that matter most all concern the small runs. The output layer is a large share of a small model, so leaving it out made small models look cheaper than they are. One long warmup and one large batch size for every run made small models need more tokens than they should. Either way, the best model at a small budget came out too small, while the large budgets were hardly affected, so the fitted line was too steep. The lesson holds for any scaling study: tune the small runs as carefully as the large ones, and count all of their compute.

## Chinchilla versus Gopher

To test the 20:1 rule, DeepMind trained Chinchilla, 70B parameters on 1.4T tokens, with the same compute as their 280B-parameter Gopher trained on 300B tokens, and Chinchilla was better on nearly every benchmark. Many earlier large models had been heavily undertrained.

Plugging both into the fitted law: Chinchilla (70B, 1.4T tokens, $$C \approx 5.9 \times 10^{23}$$) gets $$L = 1.976$$; Gopher (280B, 300B tokens, $$C \approx 5.0 \times 10^{23}$$) gets $$L = 2.001$$. Four times fewer parameters, lower loss, and 4× cheaper to run afterwards.

## Costing a training run in GPU-hours

A 7B model at 20 tokens per parameter needs $$D = 140$$B tokens and

$$
C = 6 \times 7 \times 10^{9} \times 1.4 \times 10^{11} = 5.9 \times 10^{21} \ \text{FLOPs}.
$$

An A100 delivers roughly 312 TFLOP/s in bf16 at peak; at a realistic 40% utilization that is about $$1.25 \times 10^{14}$$ FLOP/s, so the run takes $$5.9 \times 10^{21} / 1.25 \times 10^{14} \approx 4.7 \times 10^{7}$$ GPU-seconds $$\approx 13{,}000$$ GPU-hours, i.e. about 13 hours on 1,024 GPUs.

[[FLOPs and Memory of a Transformer]] refines this count and adds the memory a run needs; [[Data Parallelism]] and [[Mixed Precision]] are how you actually spend $$10^{21}$$+ FLOPs on a cluster.

## Over-training for cheaper inference

Chinchilla minimizes *training* compute for a given loss. But a deployed model also pays for every token it generates, and a smaller model is cheaper per token. Training a 7B model on 15T tokens (about 2,100 tokens per parameter) costs $$C = 6.3 \times 10^{23}$$, Chinchilla's budget. The compute-optimal model for that budget (about 76B on 1.4T tokens) reaches $$L = 1.974$$; the 7B model reaches 2.032, only 0.06 nats worse, yet every generated token costs about 10× less. Since a deployed model serves far more tokens than it was trained on, modern open models (e.g. Llama 3 8B on over 15T tokens) are deliberately trained far past the 20:1 point.

## What scaling laws do not tell you

The laws hold for a fixed architecture, data mix and well-tuned hyperparameters; changing any of these (or running out of unique data and repeating epochs) shifts the curves, so extrapolating far beyond the fitted range is risky. Repeating data is nearly harmless at first: in one study, up to about four passes over the same text were almost as good as new text, and further passes were worth less and less (Muennighoff et al., 2023).

Even within the fitted range, the constants are uncertain. Chinchilla's own published fit implies a tokens-per-parameter ratio that keeps rising with compute, at odds with the 20:1 that its other two methods give. The refit used in this note agrees with 20:1, but with a wide confidence band (Figure 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/pretraining-scaling-tokens-per-parameter.svg" alt="Log-log plot of the compute-optimal ratio of training tokens to parameters, from 5 to 200, against training compute from 10^18 to 10^28 FLOP. A grey horizontal line marks the D/N = 20 rule of thumb, and a black dot marks the Chinchilla model on it at about 6 times 10^23 FLOP. The green line from Hoffmann et al.'s published parametric fit rises from about 22 to about 180. The blue line from the replication's refit falls slowly from about 26 to 14, inside a shaded 80% confidence band that widens from about 20 to 30 at the left to about 5 to 40 at the right." width="560" loading="lazy">
<figcaption>Figure 3. The compute-optimal number of training tokens per parameter implied by two fits of the same loss law L(N, D), against the training budget. Green: the published fit. Blue: the refit, on data points read off the paper's plots, with an 80% confidence band; at large budgets the ratio could be anywhere from about 5 to 40. Black dot: Chinchilla itself, trained at 20:1.
<span class="nb-credit">Source: Besiroglu et al. (2024), <a href="https://arxiv.org/abs/2404.10102">Chinchilla Scaling: A replication attempt</a>, Fig. 5. CC BY 4.0.</span></figcaption>
</figure>

"Tokens" in $$D$$ depend on the [[Tokenization|tokenizer]], so token counts from different models are not directly comparable.

Finally, scaling laws predict *loss*, not abilities. [[In-Context Learning]] and other skills appear as pretraining loss falls, but when a specific downstream skill appears is much harder to predict than the loss itself. They also leave out compute spent at inference time: letting a model think longer is a second axis (see [[Reasoning and Chain-of-Thought#Test-time compute as a scaling axis|test-time compute]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">You have $$1.2 \times 10^{20}$$ FLOPs and follow the rule of about 20 tokens per parameter. How large a model, and how many tokens?</summary>

With $$D = 20N$$, $$C = 6 \cdot N \cdot 20N = 120 N^2$$, so $$N^2 = 1.2 \times 10^{20} / 120 = 10^{18}$$. That gives $$N = 10^9$$ (a 1B model) and $$D = 2 \times 10^{10}$$ (20B tokens).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Where does the 6 in $$C \approx 6ND$$ come from?</summary>

Each parameter takes part in one multiply and one add per token in each of three matrix products: the forward pass, the backward product that gives the gradient for the input, and the backward product that gives the gradient for the weights. That is $$2 + 2 + 2 = 6$$ FLOPs per parameter per token; attention scores and the optimizer step are small extras.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A team will serve its model to millions of users, so it picks the Chinchilla-optimal size for its training budget. Why may that be the wrong choice?</summary>

Chinchilla minimizes training compute for a given loss and ignores the cost of inference. A smaller model trained on many more tokens than 20 per parameter loses only a little loss but is much cheaper per generated token, and when the model serves far more tokens than it was trained on, that saving dominates (see [Over-training for cheaper inference](#over-training-for-cheaper-inference)).

</details>

## Learn more

- [Kaplan et al., Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361): the power-law plots and the original compute-allocation rule.
- [Hoffmann et al., Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556): the three estimation approaches, iso-FLOP curves and the 70B vs 280B comparison.
- [Besiroglu et al., Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102): the refitted constants used above and why the originals disagree with the 20:1 rule.
- [Porian et al., Resolving Discrepancies in Compute-Optimal Scaling of Language Models](https://arxiv.org/abs/2406.19146): the experiments behind the table that takes Kaplan's exponent to Chinchilla's.
- [Li et al., DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794): what filtering, deduplicating and mixing the corpus do to the result at a fixed budget.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the scaling-laws lectures and assignment.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): turning FLOP counts into wall-clock time on real accelerators.
