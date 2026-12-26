---
title: Mixture of Experts
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 7
tags: [architectures, scaling]
aliases: [MoE, Sparse MoE, Expert Routing]
---
> **Why it matters.** In a dense [[Transformer]] every parameter works on every token, so a model with twice the parameters costs twice the compute per token. A mixture-of-experts (MoE) layer replaces the single MLP of a block with many expert MLPs and a small router that sends each token to only a few of them. The model gets many more parameters (more knowledge) for the compute of a much smaller one. Mixtral, DeepSeek-V3 and most of the largest open models since then are MoE models, and the idea shapes how they are trained and served.

**Builds on:** [[Transformer]] · [[Softmax]] · [[Neural Networks]] · [[Gaussian Mixture Models and EM]]<br>**Leads to:** [[Pretraining and Scaling Laws]] · [[Tensor and Pipeline Parallelism]] · [[Collective Communication]] · [[Inference Serving]]
{: .nb-path}

## More parameters without more compute
Count where a Transformer's parameters live. A block has about $$4d^2$$ parameters in attention and $$8d^2$$ in the MLP ([[Transformer]]), so two thirds of the model sits in the MLPs. In a dense model each of those parameters is used once per token: the forward pass costs about $$2N$$ FLOPs per token for $$N$$ parameters ([[FLOPs and Memory of a Transformer]]). Parameters and compute are locked together.

Is that necessary? A token in a Python file and a token in a French poem probably need different knowledge. If the MLP could be split into specialists and each token visited only the relevant ones, we could store many more parameters while spending the compute of a few. This is **conditional computation**, and the mixture of experts is its most successful form.

The idea is old. Jacobs, Jordan, Nowlan and Hinton (1991) trained several "local experts" and a gating network that weighted their outputs, a learned version of the mixture models in [[Gaussian Mixture Models and EM]]. Their gate was soft: every expert ran on every input, so nothing was saved. The modern version makes the gate **sparse**. Shazeer and colleagues (2017) put a layer with thousands of experts, of which only a few run per token, between LSTM layers; GShard (2020) and the Switch Transformer (2021) brought it into Transformers, where it replaces the MLP sublayer.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixture-of-experts-shazeer-scaling.png" alt="Two log-scale line plots of test perplexity. Left, against model parameters from 10 million to 10 billion at fixed compute: a baseline marker near 45, flat MoE models falling from 45 to about 36, hierarchical MoE models continuing down to about 34. Right, against computational budget from about 2 million to 150 million operations per timestep: LSTM models fall from about 54 to 35, MoE models lie well below them, from about 34 to 28." width="680" loading="lazy">
<figcaption>Figure 1. The first large sparse MoE, on a 1-billion-word language-modelling benchmark (lower perplexity is better). Left: at a fixed cost of about 8 million operations per token, going from 4 to 4,096 experts multiplies the parameter count by several hundred and lowers test perplexity from about 45 to 34. Right: at every compute budget, 4-billion-parameter MoE models (green) beat dense LSTMs (blue) of the same cost.
<span class="nb-credit">Source: Shazeer et al. (2017), <a href="https://arxiv.org/abs/1701.06538">Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer</a>, Fig. 2.</span></figcaption>
</figure>

## The MoE layer
An MoE layer holds $$E$$ expert networks $$\mathrm{FFN}_1, \dots, \mathrm{FFN}_E$$, each an ordinary Transformer MLP with its own weights, and a **router** (or gate), a single matrix $$W_r \in \mathbb{R}^{E \times d}$$. For a token with hidden vector $$x \in \mathbb{R}^d$$:

1. router logits $$s = W_r x \in \mathbb{R}^E$$, one score per expert;
2. router probabilities $$p = \mathrm{softmax}(s)$$ ([[Softmax]]);
3. the set $$\mathcal{T}$$ of the $$k$$ experts with the largest $$p_i$$ (top-$$k$$: $$k = 1$$ or $$2$$ when the experts are few and large, typically 4 to 10 when there are 100 or more small ones);
4. output

$$
y = \sum_{i \in \mathcal{T}} g_i \, \mathrm{FFN}_i(x), \qquad g_i = \frac{p_i}{\sum_{j \in \mathcal{T}} p_j} .
$$

Only the $$k$$ chosen experts are evaluated; the other $$E - k$$ cost nothing for this token. The gate weights $$g_i$$ are the router probabilities renormalized over the chosen experts, so they sum to 1. (Renormalizing after the top-$$k$$ is the same as taking a softmax over only the $$k$$ selected logits, which is how Mixtral writes it.) The layer sits where the MLP was, inside the residual branch, so the block computes $$h + y$$. Some models use an MoE layer in every block (Mixtral), others in every other block (GShard, Switch) or in all but the first few (DeepSeek-V3).

<figure class="nb-fig">
<svg viewBox="0 0 580 330" width="580" role="img" aria-label="A mixture-of-experts layer: a router scores eight expert MLPs for one token, the top two are run and their outputs are added with weights 0.62 and 0.38">
<defs><marker id="moe-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="f1"/></marker></defs>
<rect class="fm" x="10" y="140" width="70" height="40" rx="6"/><text class="t tc" x="45" y="158">token</text><text class="ts tc" x="45" y="172">xₜ ∈ ℝᵈ</text>
<rect class="cm" x="105" y="40" width="150" height="250" rx="6"/><text class="tb tc" x="180" y="60">router</text><text class="ts tc" x="180" y="76">softmax(W_r xₜ)</text>
<text class="ts" x="113" y="104">E1</text>
<rect class="fm" x="135" y="94" width="14.0" height="14"/>
<text class="ts" x="153.0" y="105">0.07</text>
<text class="ts" x="113" y="128">E2</text>
<rect class="f1" x="135" y="118" width="84.4" height="14" fill-opacity="0.8"/>
<text class="ts" x="223.4" y="129">0.42</text>
<text class="ts" x="113" y="152">E3</text>
<rect class="fm" x="135" y="142" width="7.0" height="14"/>
<text class="ts" x="146.0" y="153">0.03</text>
<text class="ts" x="113" y="176">E4</text>
<rect class="fm" x="135" y="166" width="12.6" height="14"/>
<text class="ts" x="151.6" y="177">0.06</text>
<text class="ts" x="113" y="200">E5</text>
<rect class="f1" x="135" y="190" width="51.2" height="14" fill-opacity="0.8"/>
<text class="ts" x="190.2" y="201">0.26</text>
<text class="ts" x="113" y="224">E6</text>
<rect class="fm" x="135" y="214" width="4.2" height="14"/>
<text class="ts" x="143.2" y="225">0.02</text>
<text class="ts" x="113" y="248">E7</text>
<rect class="fm" x="135" y="238" width="15.4" height="14"/>
<text class="ts" x="154.4" y="249">0.08</text>
<text class="ts" x="113" y="272">E8</text>
<rect class="fm" x="135" y="262" width="11.4" height="14"/>
<text class="ts" x="150.4" y="273">0.06</text>
<line class="ax" x1="80" y1="160" x2="105" y2="160"/>
<rect class="cm" x="330" y="90" width="90" height="20" rx="4"/>
<text class="ts tc" x="375" y="104">expert 1</text>
<rect class="c1 thick" x="330" y="114" width="90" height="20" rx="4"/>
<text class="t tc" x="375" y="128">expert 2</text>
<rect class="cm" x="330" y="138" width="90" height="20" rx="4"/>
<text class="ts tc" x="375" y="152">expert 3</text>
<rect class="cm" x="330" y="162" width="90" height="20" rx="4"/>
<text class="ts tc" x="375" y="176">expert 4</text>
<rect class="c1 thick" x="330" y="186" width="90" height="20" rx="4"/>
<text class="t tc" x="375" y="200">expert 5</text>
<rect class="cm" x="330" y="210" width="90" height="20" rx="4"/>
<text class="ts tc" x="375" y="224">expert 6</text>
<rect class="cm" x="330" y="234" width="90" height="20" rx="4"/>
<text class="ts tc" x="375" y="248">expert 7</text>
<rect class="cm" x="330" y="258" width="90" height="20" rx="4"/>
<text class="ts tc" x="375" y="272">expert 8</text>
<text class="ts tc" x="292" y="118">send xₜ</text>
<text class="ts tc" x="375" y="290">6 of 8 experts idle for this token</text>
<line class="c1" x1="255" y1="124" x2="328" y2="124" marker-end="url(#moe-arrow)"/>
<line class="c1" x1="255" y1="196" x2="328" y2="196" marker-end="url(#moe-arrow)"/>
<circle class="cm" cx="490" cy="160" r="16"/><text class="t tc" x="490" y="165">Σ</text>
<line class="c1" x1="420" y1="124" x2="475" y2="150" marker-end="url(#moe-arrow)"/>
<text class="ts" x="428" y="118">× 0.62</text>
<line class="c1" x1="420" y1="196" x2="475" y2="170" marker-end="url(#moe-arrow)"/>
<text class="ts" x="428" y="210">× 0.38</text>
<line class="ax" x1="506" y1="160" x2="535" y2="160"/><text class="t" x="540" y="165">yₜ</text>
<text class="ts" x="262" y="30">top-2, renormalized: 0.422/(0.422+0.256) = 0.62</text>
</svg>
<figcaption>Figure 2. One token through a top-2 MoE layer with 8 experts. The router turns the token into 8 probabilities; only the two largest experts (2 and 5) run, and their outputs are mixed with the renormalized weights 0.62 and 0.38. The layer holds 8 MLPs of parameters but spends the compute of 2.</figcaption>
</figure>

### Routing one token by hand
Take $$E = 8$$, $$k = 2$$ and router logits $$s = (0.2, 2.0, -0.5, 0.1, 1.5, -1.0, 0.3, 0.0)$$. The exponentials sum to 17.52, so

$$
p = (0.070,\ 0.422,\ 0.035,\ 0.063,\ 0.256,\ 0.021,\ 0.077,\ 0.057) .
$$

The top two are experts 2 and 5, with $$p_2 + p_5 = 0.678$$. Renormalizing,

$$
g_2 = \frac{0.422}{0.678} = 0.622, \qquad g_5 = \frac{0.256}{0.678} = 0.378,
$$

and the output is $$y = 0.622 \, \mathrm{FFN}_2(x) + 0.378 \, \mathrm{FFN}_5(x)$$. Since $$g_2 = e^{2.0} / (e^{2.0} + e^{1.5}) = 1 / (1 + e^{-0.5})$$, only the *difference* of the two chosen logits matters for the mix.

### How the router learns
The choice of $$\mathcal{T}$$ is a discrete argmax and has no gradient. The router learns only through the gate values: $$y$$ depends on $$g_i$$ smoothly, so the loss gradient tells the router whether to give the chosen experts more or less weight relative to each other. An expert that helps gets its logit raised and wins more often; one that hurts gets lowered and eventually drops out of the top $$k$$ for such tokens. Routing is learned indirectly, by reweighting the experts that were tried.

This has a consequence for $$k = 1$$. With renormalization, a single chosen expert always gets $$g = 1$$, a constant, and the router would receive no gradient at all. The Switch Transformer therefore uses the raw probability, $$y = p_i \, \mathrm{FFN}_i(x)$$: if expert $$i$$'s output is useful, the gradient raises $$p_i$$. With $$k \ge 2$$ either form works, and the router also learns from comparing the experts it ran. Shazeer et al. added tunable Gaussian noise to the logits before the top-$$k$$ ("noisy top-$$k$$ gating") so that near-ties are explored; later models mostly rely on the balancing losses below.

## Load balancing
Left alone, routing collapses. Early in training some expert happens to be slightly better, so the router sends it more tokens, so it trains faster and gets better still. Soon a few experts take most tokens and the rest are wasted parameters. It is the rich-get-richer dynamic of k-means with a bad initialization ([[k-Means Clustering]]), and it also wrecks hardware efficiency, since experts live on different GPUs and the busiest one sets the pace.

### The auxiliary balancing loss
The standard fix (Switch Transformer, building on GShard) adds a loss that is smallest when the load is uniform. Over a batch of $$T$$ tokens define, for each expert $$i$$,

- $$f_i$$, the fraction of tokens whose top choice is expert $$i$$ (for top-$$k$$: the fraction of routing slots), a count with no gradient;
- $$P_i = \frac{1}{T} \sum_{t} p_i(x_t)$$, the mean router probability for expert $$i$$, which is differentiable.

The loss is

$$
L_{\text{aux}} = \alpha \, E \sum_{i=1}^{E} f_i \, P_i ,
$$

with a small coefficient ($$\alpha = 10^{-2}$$ in the Switch Transformer).

**Why it works.** Suppose the router were self-consistent, $$f_i = P_i$$. Then $$\sum_i f_i P_i = \sum_i P_i^2$$, and with $$\sum_i P_i = 1$$ the sum of squares is minimized by the uniform vector. By Cauchy–Schwarz,

$$
1 = \Big( \sum_{i=1}^{E} P_i \cdot 1 \Big)^2 \le E \sum_{i=1}^{E} P_i^2 ,
$$

so $$E \sum_i P_i^2 \ge 1$$, with equality exactly when every $$P_i = 1/E$$. The factor $$E$$ makes the balanced value equal to 1 whatever the number of experts, so $$\alpha$$ need not be retuned when $$E$$ changes.

**Where the gradient goes.** Only $$P_i$$ carries a gradient, and

$$
\frac{\partial L_{\text{aux}}}{\partial P_i} = \alpha \, E \, f_i .
$$

The push to lower expert $$i$$'s probability is proportional to how many tokens it currently receives. Overloaded experts are pushed down hardest, idle ones barely at all, and the push acts through the softmax on every token's router output.

**A number.** With $$E = 4$$, loads $$f = (0.50, 0.25, 0.15, 0.10)$$ and mean probabilities $$P = (0.40, 0.30, 0.20, 0.10)$$,

$$
E \sum_i f_i P_i = 4 \times (0.200 + 0.075 + 0.030 + 0.010) = 4 \times 0.315 = 1.26,
$$

26% above the balanced value of 1, and the largest gradient goes to expert 1.

### Other balancing schemes
- **Router z-loss** (ST-MoE): a penalty on the squared log-sum-exp of the router logits, which keeps logits small. Large logits make the router softmax brittle in low precision ([[Numerical Stability]]); for the same reason the Switch Transformer computes the router in fp32 even when the rest runs in bf16 ([[Mixed-Precision Training]]).
- **Expert-choice routing**: invert the selection, so each expert picks its top tokens from the batch. Load is balanced by construction, but a token may get zero or many experts, and the choice depends on other tokens in the batch, which is awkward for autoregressive decoding.
- **Bias-based balancing** (DeepSeek-V3): add a per-expert bias to the scores used *only for choosing* the top $$k$$, nudged up for underloaded experts and down for overloaded ones after each step. The gate values still come from the unbiased scores, so balancing does not fight the language-modeling loss through a gradient. DeepSeek-V3 also scores each expert with its own sigmoid instead of one softmax over all experts, so one expert's score does not depend on the others; the chosen scores are then renormalized as above. Most models that adopted the scheme do the same, but DeepSeek-V4 uses the square root of a softplus and ERNIE 4.5 a softmax.

## Capacity factor and dropped tokens
Accelerators want static shapes: each expert processes a fixed-size buffer of tokens. With $$T$$ tokens, top-$$k$$ and $$E$$ experts, the average load is $$kT/E$$ routing slots per expert, and the buffer size is set to

$$
C = \mathrm{CF} \cdot \frac{k T}{E},
$$

where the **capacity factor** CF is a little above 1. A token routed to an expert whose buffer is full is **dropped** by that expert: it skips the MLP and continues through the residual connection unchanged, which is harmless now and then but loses information if it happens often.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixture-of-experts-capacity-factor.svg" alt="Left, a terminology panel defining experts, expert capacity as tokens per batch divided by number of experts times capacity factor, and capacity factor. Middle, capacity factor 1.0: six coloured tokens on device 0 are routed by arrows to three experts on devices 0 to 2, each with two slots; three tokens choose expert 1, so one arrow is drawn red and dashed. Right, capacity factor 1.5: each expert has three slots, all tokens fit, and several slots are empty." width="680" loading="lazy">
<figcaption>Figure 3. Capacity factor with top-1 routing: six tokens, three experts on three devices. With CF = 1.0 (middle) each expert has 6/3 = 2 slots; three tokens pick expert 1, so one overflows (red dashed line) and is dropped. With CF = 1.5 (right) each expert has 3 slots and nothing is dropped, but the empty slots (white) are padding that still costs memory and compute.
<span class="nb-credit">Source: Fedus, Zoph and Shazeer (2021), <a href="https://arxiv.org/abs/2101.03961">Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity</a>, Fig. 3.</span></figcaption>
</figure>

**How big must CF be?** Take $$T = 4096$$ tokens, $$E = 64$$, $$k = 2$$. The mean load is $$8192 / 64 = 128$$ slots, and CF = 1.25 gives $$C = 160$$. Even with *perfectly* uniform random routing, loads fluctuate: each expert's load is roughly binomial with standard deviation $$\sqrt{8192 \cdot \tfrac{1}{64} \cdot \tfrac{63}{64}} \approx 11.2$$, and the busiest of 64 experts sits near the mean plus about $$\sqrt{2 \ln 64} \approx 2.9$$ standard deviations. A simulation of this case gives a busiest expert of about 155 slots on average (5th–95th percentile 148–164), so even ideal routing needs CF ≈ 1.2 to avoid most drops; real routers are less even. A larger CF wastes compute and memory on padding; a smaller one drops tokens. Training commonly uses CF between 1 and 2, and evaluation a larger value.

"Dropless" implementations avoid the trade-off by giving each expert a variable number of tokens, using grouped or block-sparse matrix multiplications instead of fixed buffers (MegaBlocks is one such design). Dropless training with good balancing is now common.

## Active versus total parameters
An MoE model has two parameter counts:

- **total** parameters: everything stored, all experts included, which sets memory;
- **active** parameters: the parameters a single token touches (attention, embeddings, the router and $$k$$ experts per layer), which sets FLOPs per token, about $$2 \times$$ active in the forward pass.

### Mixtral 8x7B by hand
Mixtral uses Llama-style blocks with $$d = 4096$$, 32 layers, a SwiGLU MLP with hidden width 14,336, grouped-query attention with 8 key/value heads of size 128, a 32,000-token vocabulary, and $$E = 8$$ experts with $$k = 2$$ in every layer.

- one expert (SwiGLU, three matrices): $$3 \cdot 4096 \cdot 14{,}336 = 176{,}160{,}768$$;
- attention per layer: $$2 \cdot 4096^2 + 2 \cdot 4096 \cdot 1024 = 41{,}943{,}040$$ (queries and output full size, keys and values for 8 heads of 128);
- embeddings and output matrix: $$2 \cdot 32{,}000 \cdot 4096 \approx 0.26$$B.

Then

$$
\text{total} \approx 32 \, (8 \cdot 176.2\text{M} + 41.9\text{M}) + 0.26\text{B} \approx 46.7\text{B},
$$

$$
\text{active} \approx 32 \, (2 \cdot 176.2\text{M} + 41.9\text{M}) + 0.26\text{B} \approx 12.9\text{B} .
$$

The name "8x7B" suggests 56B, but attention and embeddings are shared, so the total is 46.7B. Each token costs roughly what a 13B dense model costs, while the weights take the memory of a 47B one (about 93 GB in bf16). DeepSeek-V3 pushes the ratio further: 671B total parameters, 37B active per token (5.5%, against 28% for Mixtral). Most large open models since then activate roughly 3 to 10% of their parameters per token.

### Fine-grained and shared experts
How should a fixed budget of expert parameters be cut? DeepSeekMoE argued for **many small experts**. Split each of 16 experts into 4 quarter-width experts and route each token to 8 of the 64 instead of 2 of the 16: parameters and FLOPs are unchanged, but the number of possible expert combinations grows from $$\binom{16}{2} = 120$$ to $$\binom{64}{8} \approx 4.4 \times 10^9$$, so the experts can specialize more finely. A **shared expert** that every token always uses can hold the common knowledge (syntax, frequent words) that every routed expert would otherwise duplicate. This is now the usual layout: a hundred or more small experts per layer, a few of them chosen per token, often with one shared expert added.

### What experts learn
"Expert" suggests topics. In Mixtral the specialization is mostly shallow: routing correlates with token type, syntax and position more than with subject areas, and in the paper's own analysis the expert assignments looked broadly similar across domains such as arXiv papers, biology and philosophy texts. Models with many small experts specialize more. In OLMoE (64 experts per layer, trained from scratch) some experts are used far above or below chance on arXiv papers or GitHub code, and DeepSeek-V3 reports clearer domain patterns when the load is balanced with a bias instead of an auxiliary loss. Even so, the experts are a way to add capacity cheaply, not interpretable specialists.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixture-of-experts-mixtral-routing.png" alt="Three text samples, Python code for an MoE layer, maths questions with answers, and an English multiple-choice physics question, with each token's background coloured by the expert it was routed to in layer 31. In the code, the indentation at the start of each line is almost all the same yellow." width="400" loading="lazy">
<figcaption>Figure 4. What a router does in practice: the tokens of three texts (Python code, maths problems, English prose) coloured by the first expert they were sent to, in the last layer of Mixtral 8x7B. The assignment follows token type more than topic: the indentation at the start of each code line goes to the same expert almost every time, and repeated words such as “Question” tend to be routed alike, whatever the subject.
<span class="nb-credit">Source: adapted from Jiang et al. (2024), <a href="https://arxiv.org/abs/2401.04088">Mixtral of Experts</a>, Fig. 8 (layer-31 column only). CC BY 4.0.</span></figcaption>
</figure>

### Quality per FLOP, not per parameter
At equal training compute, MoE models reach a lower loss than dense ones, and adding experts helps with diminishing returns; this is why most very large models are sparse ([[Pretraining and Scaling Laws]]). Compared at equal *total* parameters, a dense model is usually better, since every parameter sees every token. The fair comparison depends on what is scarce: FLOPs favour MoE, memory favours dense.

## Expert parallelism
With dozens of experts per layer, the experts do not fit on one GPU, and it would waste the sparsity to replicate them. **Expert parallelism** places different experts on different GPUs. Each MoE layer then runs in four steps:

1. route: every GPU computes router outputs for its own tokens;
2. **dispatch**: an all-to-all sends each token's hidden vector to the GPUs holding its chosen experts ([[Collective Communication]]);
3. compute: each GPU runs its experts on the tokens it received;
4. **combine**: a second all-to-all returns the outputs, which are weighted by $$g_i$$ and summed.

Each token's $$d$$-dimensional vector travels to $$k$$ experts and back. With $$d = 4096$$, $$k = 2$$ and bf16 that is $$2 \cdot 2 \cdot 4096 \cdot 2 = 32{,}768$$ bytes, 32 KiB per token per MoE layer, through all-to-all, the collective that stresses the network most because every GPU talks to every other. Expert parallelism is therefore often kept within a fast NVLink domain, and good implementations overlap the all-to-alls with computation. Load imbalance hurts twice here: the GPU with the busiest experts finishes last, and everyone waits.

The attention layers, which are dense, are parallelized as usual with data, tensor and pipeline parallelism ([[Data Parallelism]], [[Tensor and Pipeline Parallelism]]); expert parallelism is a fourth dimension, applied only to the MoE layers.

## Serving an MoE model
At inference, the sparsity saves FLOPs but not memory: all experts must be resident, because the next token may need any of them. During decoding the work is usually memory-bound ([[Inference Serving]]): the time per step is the time to read the weights that are touched. A single token reads only its $$k$$ experts, which is the MoE's advantage. A batch of $$B$$ tokens, however, touches the union of their experts. If each picks $$k$$ of $$E$$ roughly at random, the expected number of distinct experts touched is

$$
E \left( 1 - \Big( 1 - \frac{k}{E} \Big)^{B} \right) .
$$

For Mixtral ($$E = 8$$, $$k = 2$$) that is 2 experts at $$B = 1$$, 5.5 at $$B = 4$$ and 7.9 at $$B = 16$$: beyond a small batch nearly every expert is read at every step, and the decode step costs about as much memory traffic as a dense model of the total size. MoE serving is therefore at its best at large batch with expert parallelism, where every expert has enough tokens to be compute-bound, which is how large MoE models are deployed.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A top-2 router over 4 experts outputs logits $$s = (0.0, 2.0, 1.0, -1.0)$$. Which experts run, and with what gate weights?</summary>

Experts 2 and 3 have the two largest logits. Renormalized over them, $$g_2 = e^{2}/(e^{2} + e^{1}) = 1/(1 + e^{-1}) \approx 0.731$$ and $$g_3 \approx 0.269$$. Only the difference of the two chosen logits matters.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Without a balancing loss, why does routing tend to collapse onto a few experts?</summary>

It is a rich-get-richer loop: an expert that is slightly better early gets more tokens, so it trains faster, gets better still and attracts even more tokens. The other experts become wasted parameters, and the GPU holding the busy experts sets the pace for everyone (see [Load balancing](#load-balancing)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mixtral 8x7B costs about as much compute per token as a 13B dense model. Will it fit on a GPU that can just hold a 13B dense model?</summary>

No. All experts must be in memory, because the next token may be routed to any of them, so memory follows the total of about 46.7B parameters, roughly 93 GB in bf16. Sparsity saves FLOPs, not memory (see [Active versus total parameters](#active-versus-total-parameters)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A batch of 2,048 tokens goes through an MoE layer with 16 experts, top-2 routing and capacity factor 1.25. How many token slots does each expert's buffer hold?</summary>

The average load is $$kT/E = 2 \cdot 2048 / 16 = 256$$ slots, so $$C = 1.25 \cdot 256 = 320$$. A token routed to an expert whose 320 slots are full is dropped and passes through the residual connection only.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With top-1 routing, why does the Switch Transformer multiply the expert output by the raw router probability $$p_i$$ instead of a renormalized gate?</summary>

Renormalizing over a single expert always gives $$g = 1$$, a constant, so the router would get no gradient at all. With $$y = p_i \, \mathrm{FFN}_i(x)$$, the loss can raise or lower $$p_i$$ according to whether the chosen expert helped.

</details>

## Learn more
- Shazeer et al., [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538): top-$$k$$ gating, noisy gating and the first balancing losses.
- Fedus, Zoph and Shazeer, [Switch Transformers](https://arxiv.org/abs/2101.03961): top-1 routing, the $$f_i P_i$$ balancing loss, capacity factor and selective fp32 router.
- Lepikhin et al., [GShard](https://arxiv.org/abs/2006.16668): top-2 MoE Transformers trained with expert parallelism.
- Jiang et al., [Mixtral of Experts](https://arxiv.org/abs/2401.04088): the architecture computed above and the routing analysis.
- Dai et al., [DeepSeekMoE](https://arxiv.org/abs/2401.06066): fine-grained and shared experts. The sigmoid scores and the bias-based balancing are in the [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437).
- Muennighoff et al., [OLMoE](https://arxiv.org/abs/2409.02060): a fully open MoE, with ablations of these design choices and an analysis of what its experts specialize in.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the expert-parallelism section, with how it combines with the other parallelism dimensions.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lecture on mixtures of experts.
