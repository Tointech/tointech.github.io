---
title: Pretraining and Scaling Laws
updated: 2027-01-02
order: 3
tags: [llms, scaling]
aliases: [Scaling Laws, Pretraining, Chinchilla]
---

> **Why it matters.** Pretraining a large model can cost millions of GPU-hours (one GPU running for one hour is one GPU-hour), too much to try several sizes and keep the best. Scaling laws are formulas, found by experiment, that say how the loss of a [[Language Model]] falls as the model, the data and the amount of computation grow. With them you can train several small models, fit a curve to their losses, and decide *before* the big run how large the model should be and how many tokens it should see.

**Builds on:** [[Language Models]] · [[Tokenization]] · [[Transformer]] · [[Stochastic Gradient Descent]] · [[Overfitting and Generalization]] · [[Lagrange Multipliers]]<br>**Leads to:** [[Fine-Tuning and LoRA]] · [[In-Context Learning]] · [[FLOPs and Memory of a Transformer]] · [[Data Parallelism]] · [[Mixed Precision]] · [[Long Context]]
{: .nb-path}

## One budget, two ways to spend it

**Pretraining** is the first and longest stage of training a language model: next-token prediction on a very large corpus (a collection of web pages, books, code and papers), typically trillions of tokens. Nobody has to label this text, because the next token is the target. The model reads each text once or only a few times.

**Making the corpus.** Raw web text is not used as it comes. Pages are stripped down to their text, near-duplicates are removed ([[Data Quality]]), poor pages are filtered out by rules or by a small classifier, and the sources are mixed in chosen proportions. This work changes the result even when the amount of training stays the same. In one controlled test, the same 7B model (B means billion, so 7 billion parameters) was trained twice on 138B tokens with the same settings. Keeping only the 10% of web pages that a small classifier scored best raised its accuracy on MMLU, a set of four-option exam questions, from 25.5% (chance is 25%) to 38.3% (DCLM, Li et al., 2024). The size of the gain depends on the settings: with a lower learning rate (smaller training steps) the same filter reached only 29.2%. Because the corpus matters this much, each scaling law below holds only for the corpus it was measured on.

Now fix the **compute budget**, the total number of calculations you can afford. Each token costs more in a bigger model, so a bigger model can read fewer tokens with the same budget. If the model is too big, the budget runs out while its loss is still falling fast. If it is too small, it has read so much text that more text hardly lowers its loss. The best size lies in between, and scaling laws tell you where. This works because the measured losses follow simple curves. On a **log-log plot**, where each step along either axis multiplies the value by 10, they are straight lines, and they stay straight while the compute grows by a factor of a million and more (Figure 1).

## Where C ≈ 6ND comes from

One addition or one multiplication of two numbers is a **FLOP** (floating-point operation). Take a dense Transformer, one that uses all its parameters for every token. Training one with $$N$$ parameters on $$D$$ tokens costs in total about

$$
C \approx 6 N D \ \text{FLOPs}.
$$

Almost all parameters sit in weight matrices, and almost all work is matrix multiplication. Count one linear layer $$y = x W$$ with $$W \in \mathbb{R}^{m \times n}$$, so it has $$mn$$ parameters, applied to one token, a row vector $$x$$ of $$m$$ numbers. The output $$y$$ has $$n$$ numbers, and $$L$$ is the training loss:

- **Forward:** each of the $$n$$ outputs is a sum of $$m$$ products, so there are $$mn$$ multiplications and about $$mn$$ additions: $$2mn$$ FLOPs, i.e. **2 FLOPs per parameter**.
- **Backward, gradient for the input:** $$\partial L / \partial x = (\partial L / \partial y)\, W^\top$$, another matrix product of the same size: 2 FLOPs per parameter. This is what lets the gradient flow to earlier layers ([[Backpropagation]]).
- **Backward, gradient for the weights:** $$\partial L / \partial W = x^\top (\partial L / \partial y)$$, every entry of $$x$$ times every entry of $$\partial L / \partial y$$. That is one multiplication per weight, and one addition to add the result to the gradients of the other tokens: 2 more FLOPs per parameter.

The total is $$2 + 2 + 2 = 6$$ FLOPs per parameter per token. Multiplying by $$N$$ parameters and $$D$$ tokens gives $$6ND$$. Two things are left out. First, the [[Attention]] scores $$QK^\top$$ (queries times keys) and their product with the values $$V$$ use no parameters, so the count misses them; they are a small part unless the context is very long. Second, the optimizer update costs a few FLOPs per parameter, but only once per training *step*. A step processes many thousands of tokens, so this is negligible. For a [[Mixture of Experts]] model, which sends each token through only some of its parameters, $$N$$ is the number of parameters active for each token, not the total. See [[FLOPs and Memory of a Transformer]] for the full count.

## Kaplan's power laws

**Kaplan et al. (2020).** A team at OpenAI trained many models and measured their loss $$L$$ on held-out text. When there is enough data, the loss depends on the number of parameters as $$L(N) \propto N^{-0.076}$$ ($$\propto$$ means "is proportional to"). When the model is big enough, it depends on the data as $$L(D) \propto D^{-0.095}$$. And the lowest loss reached with compute $$C$$ follows $$L(C) \propto C^{-0.050}$$. A relation of this form, one quantity equal to a constant times a power of another, is called a **power law**. Taking logarithms gives $$\log L = \text{const} - 0.076 \log N$$, which is why it is a straight line on a log-log plot. The exponent says how fast the loss falls: with 10 times more parameters, the loss is multiplied by $$10^{-0.076} = 0.84$$. From these laws they worked out the best model size $$N_{\text{opt}}$$ and the best number of tokens $$D_{\text{opt}}$$ for each compute budget:

$$
N_{\text{opt}} \propto C^{0.73}, \qquad D_{\text{opt}} \propto C^{0.27}.
$$

So most of a bigger budget should go into a bigger model. The two exponents add up to 1, because $$6 N D$$ must equal $$C$$. OpenAI's GPT-3 (2020) is in line with this advice: it has 175B parameters and was trained on 300B tokens, only $$300 / 175 \approx 1.7$$ tokens per parameter.

<figure class="nb-fig">
<img src="/assets/img/notebook/pretraining-scaling-kaplan-power-laws.png" alt="Three log-log panels of test loss. Left: test loss against compute in PF-days from 1e-9 to 10, with many faint blue learning curves whose lower edge, drawn as a black line, follows a dashed orange line L = (C_min / 2.3e8)^-0.050. Middle: loss against dataset size in tokens from about 2e7 to 2e9, points on a straight line L = (D / 5.4e13)^-0.095. Right: loss against non-embedding parameters from about 1e4 to 1e9, points on a straight line L = (N / 8.8e13)^-0.076." width="680" loading="lazy">
<figcaption>Figure 1. Kaplan's three power laws: language-model test loss against compute, dataset size and parameters, each on log-log axes, where a power law is a straight line. On the left every faint curve is one training run; the black line along their lower edge is the best loss reached at each compute budget, and the dashed orange line is the power law fitted to it. Compute is in PF-days: one PF-day is 10¹⁵ operations per second for a whole day, about 8.6 × 10¹⁹ FLOPs. In the middle and right panels the other two resources are made large enough not to limit the loss.
<span class="nb-credit">Source: Kaplan et al. (2020), <a href="https://arxiv.org/abs/2001.08361">Scaling Laws for Neural Language Models</a>, Fig. 1.</span></figcaption>
</figure>

## Chinchilla's loss surface

**Chinchilla (Hoffmann et al., 2022).** DeepMind asked the same question again and answered it with three methods. This section describes two of them. (Chinchilla is the name of the model they then trained.) The most direct is the **iso-FLOP** method ("same FLOPs"), which compares models that all cost the same to train:

1. Fix a budget $$C$$.
2. Train several model sizes $$N$$, each on the number of tokens that the budget allows, $$D = C / 6N$$.
3. Plot the final loss against $$N$$. The curve is U-shaped: too small a model underfits, too big a model sees too few tokens. Its minimum is the best $$N$$ for that budget.
4. Repeat for several budgets and fit a line through the minima on a log-log plot (Figure 2).

Another of the three methods, the third in the paper, fits one formula to the losses of all runs:

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}} .
$$

$$E$$, $$A$$, $$B$$, $$\alpha$$ and $$\beta$$ are five positive numbers, chosen so that the formula comes as close as possible to the measured losses. Each term has a meaning:

- $$E$$ is the loss that no model can avoid, because text is not fully predictable (its entropy, see [[Language Models]]).
- $$A / N^\alpha$$ is the extra loss because the model has only $$N$$ parameters. It shrinks as $$N$$ grows.
- $$B / D^\beta$$ is the extra loss because the model saw only $$D$$ tokens. It shrinks as $$D$$ grows.

<figure class="nb-fig">
<img src="/assets/img/notebook/pretraining-scaling-chinchilla-isoflop.svg" alt="Three panels. Left: training loss against parameters from about 50M to 30B on a log axis, one U-shaped curve of points for each of nine compute budgets from 6e18 to 3e21 FLOPs; higher budgets give lower curves whose minimum moves to larger models. Centre: the optimal parameter count at each budget, black dots on a straight orange line on log-log axes, extrapolated to 63B parameters at about 5.8e23 FLOPs. Right: the optimal number of tokens, also on a straight line, extrapolated to 1.4T tokens at the same budget." width="680" loading="lazy">
<figcaption>Figure 2. The iso-FLOP method on Chinchilla's own runs. Left: at each fixed budget (one colour per budget, from 6 × 10¹⁸ to 3 × 10²¹ FLOPs) final loss against model size has a clear valley. Centre and right: the valley positions lie on straight lines in log-log space, for the optimal parameter count and for the optimal token count. Gopher is DeepMind's earlier model with 280B parameters. Extended to Gopher's compute budget, the lines give 63B parameters and 1.4T tokens (T means trillion), which led to the 70B Chinchilla model.
<span class="nb-credit">Source: Hoffmann et al. (2022), <a href="https://arxiv.org/abs/2203.15556">Training Compute-Optimal Large Language Models</a>, Fig. 3.</span></figcaption>
</figure>

The numbers in this note and in the widget below use Chinchilla's fitted loss as refitted by Besiroglu et al. (2024): $$E = 1.82$$, $$A = 482.0$$, $$B = 2085.4$$, $$\alpha = 0.348$$, $$\beta = 0.366$$. With these values the best model size grows like $$C^{0.51}$$, where $$0.51 = \beta/(\alpha+\beta)$$; the next section derives this. The rest of the budget, $$C^{0.49}$$, goes to tokens, so model and data should grow at almost the same rate.

Why not the constants printed in the Chinchilla paper? The paper's main conclusion is about 20 training tokens per parameter, but at large budgets its printed constants imply far more (the green line in Figure 3). The reason is that the program that fitted them had stopped before it found the best fit, as the authors later confirmed.

## Deriving the compute-optimal model size

For a fixed budget, which $$N$$ and $$D$$ give the lowest loss?

Try a few sizes first. With $$C = 10^{21}$$ FLOPs, each choice of $$N$$ fixes $$D = C / 6N$$. For $$N = 2.8 \times 10^9$$ that is $$D = 10^{21} / (6 \cdot 2.8 \times 10^9) = 6.0 \times 10^{10}$$, or 60B tokens. The formula then gives the two extra losses, which we call penalties: $$482.0 / (2.8 \times 10^9)^{0.348} = 0.249$$ and $$2085.4 / (6.0 \times 10^{10})^{0.366} = 0.237$$. The loss is $$E$$ plus both, $$1.82 + 0.249 + 0.237 = 2.306$$ nats per token. The same for three sizes:

| $$N$$ | $$D$$ | model penalty $$A / N^\alpha$$ | data penalty $$B / D^\beta$$ | loss |
|---|---|---|---|---|
| 0.7B | 238B | 0.403 | 0.143 | 2.366 |
| 2.8B | 60B | 0.249 | 0.237 | 2.306 |
| 11B | 15B | 0.154 | 0.392 | 2.366 |

A bigger model lowers the first penalty and raises the second. The loss is lowest in the middle row, where the two penalties are almost equal. To find the exact point, and for any budget, solve

$$
\min_{N, D}\ E + A N^{-\alpha} + B D^{-\beta} \quad \text{subject to} \quad 6 N D = C .
$$

Use a [[Lagrange Multipliers|Lagrange multiplier]] $$\lambda$$: at the optimum the gradient of the loss is $$\lambda$$ times the gradient of the constraint $$6ND$$. The derivative of $$6ND$$ is $$6D$$ with respect to $$N$$ and $$6N$$ with respect to $$D$$:

$$
\frac{\partial L}{\partial N} = -\alpha A N^{-\alpha - 1} = \lambda \cdot 6 D, \qquad \frac{\partial L}{\partial D} = -\beta B D^{-\beta - 1} = \lambda \cdot 6 N .
$$

Multiply the first equation by $$N$$ and the second by $$D$$. Both right-hand sides become $$6 \lambda N D$$, so the left-hand sides are equal. Dropping the minus signs:

$$
\alpha \cdot \frac{A}{N^{\alpha}} = \beta \cdot \frac{B}{D^{\beta}} .
$$

In words: **at the best split, the two penalties, each multiplied by its exponent, are equal.** If the left side were larger, a slightly bigger model trained on slightly fewer tokens would have a lower loss. If the right side were larger, a slightly smaller model with more tokens would. (Substituting $$D = C / 6N$$ and setting $$dL/dN = 0$$ gives the same condition.)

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

The exponents add up to 1, as they must since $$N D = C/6$$. Chinchilla's fits gave both exponents about **0.5**. So with 100 times more compute, both the parameters and the tokens should grow by $$100^{0.5} = 10$$ times, and their ratio stays the same, at roughly

$$
D_{\text{opt}} \approx 20\, N_{\text{opt}} \quad \text{(about 20 tokens per parameter)}.
$$

The ratio is not exactly constant: $$D_{\text{opt}} / N_{\text{opt}} = G^{-2} (C/6)^{(\alpha - \beta)/(\alpha + \beta)}$$, and with the refitted $$\alpha = 0.348$$, $$\beta = 0.366$$ (above) the exponent is $$-0.025$$, so it drifts slowly from about 22 tokens per parameter at $$10^{21}$$ FLOPs to 18 at $$10^{24}$$.

## Sizing a model for 10²¹ FLOPs

With $$C = 10^{21}$$ FLOPs and the rule of thumb $$D = 20N$$: $$C = 6 \cdot N \cdot 20N = 120 N^2$$, so

$$
N = \sqrt{10^{21} / 120} = 2.9 \times 10^{9}, \qquad D = 20N = 5.8 \times 10^{10} .
$$

A 2.9B model on 58B tokens. The fitted formula, with the exact condition above, gives nearly the same: 2.8B parameters and 60B tokens (22 tokens per parameter), predicted loss 2.31 nats per token. At the optimum the two penalties are 0.249 (model) and 0.237 (data), and indeed $$0.348 \times 0.249 = 0.366 \times 0.237 = 0.087$$.

**How flat is the bottom?** At the same budget, a model that is 2 times too small or too big ends with a loss only 0.015 nats above the best. At 4 times off it is 0.06 above (the first and last rows of the table: $$2.366 - 2.306 = 0.06$$), and at 10 times off 0.17. So the size only has to be right to within a factor of about 2.

<figure class="nb-fig">
<div class="nb-widget" data-widget="scaling" data-config='{"log_c":21}'></div>
<figcaption>Try it: each compute budget C fixes a curve of possible (N, D = C / 6N) splits. Too small a model (left) or too big (right) both lose; the marked minimum is the compute-optimal model. Notice how flat the bottom is, and how the optimum moves right by about √10 for every 10× in compute.</figcaption>
</figure>

## Why Kaplan got a different answer

With a 100× larger budget, Kaplan's rule gives a model $$100^{0.73} \approx 29$$ times larger, trained on only $$100^{0.27} \approx 3.5$$ times more tokens. Chinchilla's rule makes both 10 times larger.

Why the difference? The Chinchilla authors blamed the learning-rate schedule, the plan for how the step size changes during training. A cosine schedule lowers it smoothly to almost zero by the end, and the loss usually drops in this last phase. Kaplan used one long cosine schedule for all runs, so shorter runs were stopped while their learning rate was still high, and their loss looked worse than it should. Later experiments found that this is the smallest part of the answer. Porian et al. (2024) first repeated Kaplan's set-up and got a similar, high exponent. Then they corrected the set-up one step at a time. (Warmup is the short phase at the start in which the learning rate rises from near zero; $$\beta_2$$ is a setting of the optimizer [[Momentum and Adam|Adam]].)

| set-up | exponent $$a$$ in $$N_{\text{opt}} \propto C^{a}$$ |
|---|---|
| as in Kaplan et al. | 0.84 |
| also count the output layer in $$N$$ and in the FLOPs | 0.71 |
| also shorten the learning-rate warmup for small models | 0.60 |
| also match the cosine decay to the length of each run | 0.57 |
| instead of the decay, tune batch size, learning rate and Adam's $$\beta_2$$ for each model size | 0.50 |

(Kaplan's raw fit gave 0.88; the published 0.73 already includes a correction for the batch size.)

The fixes that matter most all concern the small runs. The output layer is a large share of a small model, so leaving it out made small models look cheaper than they are. One long warmup and one large batch size for every run made small models need more tokens than they should. Cheap-looking small models, and small models that need many tokens, both make the best size at a small budget come out too small. At large budgets the best size hardly changed. So the fitted line of best size against budget rose too steeply, and its exponent was too high. The lesson holds for any scaling study: tune the small runs as carefully as the large ones, and count all of their compute.

## Chinchilla versus Gopher

To test the 20:1 rule, DeepMind trained Chinchilla, 70B parameters on 1.4T tokens, with the same compute as their 280B-parameter Gopher trained on 300B tokens, and Chinchilla was better on nearly every benchmark (standard test set) they tried. Gopher had seen only $$300 / 280 \approx 1.1$$ tokens per parameter, far below 20, and GPT-3 only 1.7. In this sense the large models of that time were **undertrained**: a smaller model with more tokens would have been better for the same compute.

The fitted formula $$L(N, D)$$ agrees. For Chinchilla (70B, 1.4T tokens, $$C = 6ND \approx 5.9 \times 10^{23}$$) it predicts $$L = 1.976$$; for Gopher (280B, 300B tokens, $$C \approx 5.0 \times 10^{23}$$) it predicts $$L = 2.001$$. Chinchilla also has four times fewer parameters, so each token it generates afterwards costs about 4 times less compute.

## Costing a training run in GPU-hours

A 7B model at 20 tokens per parameter needs $$D = 20 \times 7\text{B} = 140$$B tokens and

$$
C = 6 \times 7 \times 10^{9} \times 1.4 \times 10^{11} = 5.9 \times 10^{21} \ \text{FLOPs}.
$$

An A100, an NVIDIA data-centre GPU from 2020, can do at most about 312 TFLOP/s, which is $$312 \times 10^{12}$$ operations per second, when numbers are stored in the 16-bit format bf16. Real training also waits for memory and for other GPUs. We assume that it reaches 40% of the peak, $$0.4 \times 312 \times 10^{12} \approx 1.25 \times 10^{14}$$ FLOP/s. Then the run takes $$5.9 \times 10^{21} / (1.25 \times 10^{14}) \approx 4.7 \times 10^{7}$$ GPU-seconds. Dividing by 3,600 gives about 13,000 GPU-hours, or about 13 hours on 1,024 GPUs.

[[FLOPs and Memory of a Transformer]] refines this count and adds the memory a run needs; [[Data Parallelism]] shows how many GPUs share one training run, and [[Mixed Precision]] explains formats such as bf16.

## Over-training for cheaper inference

Chinchilla minimizes *training* compute for a given loss. But once a model is in use, every token it generates also costs compute (this use is called **inference**), and a smaller model needs less per token. So it can pay to train a small model on many more tokens than the 20 per parameter that are optimal for training. This is called over-training here; it has nothing to do with overfitting. Training a 7B model on 15T tokens ($$15{,}000 / 7 \approx 2{,}100$$ tokens per parameter) costs $$C = 6ND = 6.3 \times 10^{23}$$, about the same as Chinchilla. The compute-optimal model for that budget (about 76B on 1.4T tokens) reaches a predicted loss of $$L = 1.974$$. The 7B model reaches 2.032, only 0.06 nats worse, but it has about 11 times fewer parameters, so every generated token costs about 11 times less. If the model will generate far more tokens than it was trained on, this saving is worth more than the small loss in quality. That is why, for example, Meta trained Llama 3 8B on over 15T tokens, far past 20 tokens per parameter.

## What scaling laws do not tell you

Each law was measured for one architecture, one mix of data and well-chosen training settings. Changing any of these shifts the curves. So does running out of new text and reading the same text several times. Using a law far outside the sizes and budgets it was fitted on is therefore risky. Repeating data is nearly harmless at first: in one study, up to about four passes over the same text were almost as good as new text, and further passes were worth less and less (Muennighoff et al., 2023).

Even within the fitted range, the constants are uncertain. Chinchilla's own published fit implies a tokens-per-parameter ratio that keeps rising with compute, although its other two methods give about 20 at every budget. The refit used in this note agrees with 20, but it is not precise: an 80% confidence band, a range computed so that it covers the true value in 80% of such studies, is wide (Figure 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/pretraining-scaling-tokens-per-parameter.svg" alt="Log-log plot of the compute-optimal ratio of training tokens to parameters, from 5 to 200, against training compute from 10^18 to 10^28 FLOP. A grey horizontal line marks the D/N = 20 rule of thumb, and a black dot marks the Chinchilla model on it at about 6 times 10^23 FLOP. The green line from Hoffmann et al.'s published parametric fit rises from about 22 to about 180. The blue line from the replication's refit falls slowly from about 26 to 14, inside a shaded 80% confidence band that widens from about 20 to 30 at the left to about 5 to 40 at the right." width="560" loading="lazy">
<figcaption>Figure 3. The compute-optimal number of training tokens per parameter implied by two fits of the same loss law L(N, D), against the training budget. Green: the published fit. Blue: the refit, on data points read off the paper's plots, with an 80% confidence band; at large budgets the ratio could be anywhere from about 5 to 40. Black dot: Chinchilla itself, trained at 20:1.
<span class="nb-credit">Source: Besiroglu et al. (2024), <a href="https://arxiv.org/abs/2404.10102">Chinchilla Scaling: A replication attempt</a>, Fig. 5. CC BY 4.0.</span></figcaption>
</figure>

"Tokens" in $$D$$ depend on the [[Tokenization|tokenizer]], so token counts from different models are not directly comparable.

Finally, scaling laws predict the *loss*, not what the model can do. Skills such as learning a task from examples in the prompt ([[In-Context Learning]]) appear as the loss falls, but at which loss a given skill appears is much harder to predict. The laws also count only training compute. A finished model can give better answers if it spends more compute on each one, for example by writing out its reasoning first (see [[Reasoning and Chain-of-Thought#Test-time compute as a scaling axis|test-time compute]]).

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
