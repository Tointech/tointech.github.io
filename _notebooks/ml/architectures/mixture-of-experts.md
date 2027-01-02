---
title: Mixture of Experts
updated: 2027-01-02
order: 7
tags: [architectures, scaling]
aliases: [MoE, Sparse MoE, Expert Routing]
---
> **Why it matters.** In the usual [[Transformer]], called **dense**, every parameter is used for every token, so a model with twice the parameters needs twice the calculations per token. A mixture-of-experts (MoE) layer replaces the single MLP of a block by many MLPs, called experts, and a small router that sends each token to only a few of them. The model can store many more parameters, and with them more of what it has learned, without more calculations per token. The open language models Mixtral and DeepSeek-V3, and most of the largest open models since then, are built this way.

**Builds on:** [[Transformer]] · [[Softmax]] · [[Neural Networks]] · [[Gaussian Mixture Models and EM]]<br>**Leads to:** [[Pretraining and Scaling Laws]] · [[Tensor and Pipeline Parallelism]] · [[Collective Communication]] · [[Inference Serving]]
{: .nb-path}

## More parameters without more compute
Where are the parameters of a Transformer? With token vectors of $$d$$ numbers, a block has about $$4d^2$$ parameters in attention and $$8d^2$$ in the MLP ([[Transformer]]), so two thirds of them are in the MLPs. In a dense model each parameter is used once per token, for one multiplication and one addition. With $$N$$ parameters, computing the output for one token therefore costs about $$2N$$ FLOPs, that is, additions and multiplications ([[FLOPs and Memory of a Transformer]]). More parameters always mean more calculations.

Is that necessary? A token in a Python file and a token in a French poem probably need different knowledge. If the MLP could be split into specialists and each token visited only the relevant ones, we could store many more parameters while spending the compute of a few. Running only the parts of a network that an input needs is called **conditional computation**. The mixture of experts is the form of it that is used most in large language models.

The idea is old. Jacobs, Jordan, Nowlan and Hinton (1991) trained several "local experts" and a gating network that weighted their outputs, a learned version of the mixture models in [[Gaussian Mixture Models and EM]]. Their gate was soft: every expert ran on every input and got a weight above 0, so no calculations were saved. Today's version makes the gate **sparse**: most experts get the weight 0 and are not run at all. Shazeer and colleagues (2017) put such a layer, with thousands of experts of which only a few run per token, between the layers of an LSTM ([[RNN]]). Two Google models, GShard (2020) and the Switch Transformer (2021), brought it into Transformers, where it replaces the MLP.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixture-of-experts-shazeer-scaling.png" alt="Two log-scale line plots of test perplexity. Left, against model parameters from 10 million to 10 billion at fixed compute: a baseline marker near 45, flat MoE models falling from 45 to about 36, hierarchical MoE models continuing down to about 34. Right, against computational budget from about 2 million to 150 million operations per timestep: LSTM models fall from about 54 to 35, MoE models lie well below them, from about 34 to 28." width="680" loading="lazy">
<figcaption>Figure 1. The first large sparse MoE, tested on a benchmark text of 1 billion words. Perplexity says among how many equally likely words the model is hesitating on average, so lower is better. Left: at a fixed cost of about 8 million operations per token, going from 4 to 4,096 experts multiplies the parameter count by several hundred and lowers test perplexity from about 45 to 34. Right: at every compute budget, 4-billion-parameter MoE models (green) beat dense LSTMs (blue) of the same cost.
<span class="nb-credit">Source: Shazeer et al. (2017), <a href="https://arxiv.org/abs/1701.06538">Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer</a>, Fig. 2.</span></figcaption>
</figure>

## The MoE layer
An MoE layer has $$E$$ experts $$\mathrm{FFN}_1, \dots, \mathrm{FFN}_E$$ (FFN stands for feedforward network). Each is an ordinary Transformer MLP with its own weights. The **router**, also called the gate, is a single learned matrix $$W_r$$ with one row of $$d$$ numbers per expert. Let $$x$$ be the vector of one token, with $$d$$ numbers. The layer computes:

1. the router scores (logits) $$s = W_r x$$, one per expert;
2. the router probabilities $$p = \mathrm{softmax}(s)$$ ([[Softmax]]);
3. the set $$\mathcal{T}$$ of the $$k$$ experts with the largest $$p_i$$ (top-$$k$$: $$k = 1$$ or $$2$$ when the experts are few and large, typically 4 to 10 when there are 100 or more small ones);
4. the output, a weighted sum over the chosen experts

$$
y = \sum_{i \in \mathcal{T}} g_i \, \mathrm{FFN}_i(x), \qquad g_i = \frac{p_i}{\sum_{j \in \mathcal{T}} p_j} .
$$

Only the $$k$$ chosen experts are computed; the other $$E - k$$ cost nothing for this token. The gate weights $$g_i$$ are the probabilities of the chosen experts divided by their sum, so they sum to 1. This is called renormalizing. (Renormalizing after the top-$$k$$ is the same as taking a softmax over only the $$k$$ selected logits, which is how Mixtral writes it.) The layer takes the place of the MLP in the block, so its output $$y$$ is added to the token's vector by the residual connection, as the MLP's output was. Some models use an MoE layer in every block (Mixtral), others in every other block (GShard, Switch) or in all but the first few (DeepSeek-V3).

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
<figcaption>Figure 2. One token through a top-2 MoE layer with 8 experts. The router turns the token into 8 probabilities; only the two experts with the largest probabilities (2 and 5) run, and their outputs are mixed with the renormalized weights 0.62 and 0.38. The layer stores the parameters of 8 MLPs but does the calculations of 2.</figcaption>
</figure>

### Routing one token by hand
Take $$E = 8$$, $$k = 2$$ and router logits $$s = (0.2, 2.0, -0.5, 0.1, 1.5, -1.0, 0.3, 0.0)$$. The numbers are chosen for this example. To apply the softmax, compute $$e^{s_i}$$ for each, for example $$e^{2.0} = 7.389$$ for expert 2 and $$e^{1.5} = 4.482$$ for expert 5. All eight sum to 17.52. Dividing by this sum gives $$p_2 = 7.389/17.52 = 0.422$$, and altogether

$$
p = (0.070,\ 0.422,\ 0.035,\ 0.063,\ 0.256,\ 0.021,\ 0.077,\ 0.057) .
$$

The top two are experts 2 and 5, with $$p_2 + p_5 = 0.678$$. Renormalizing,

$$
g_2 = \frac{0.422}{0.678} = 0.622, \qquad g_5 = \frac{0.256}{0.678} = 0.378,
$$

and the output is $$y = 0.622 \, \mathrm{FFN}_2(x) + 0.378 \, \mathrm{FFN}_5(x)$$. Since $$g_2 = e^{2.0} / (e^{2.0} + e^{1.5}) = 1 / (1 + e^{-0.5})$$, only the *difference* of the two chosen logits, $$2.0 - 1.5 = 0.5$$, matters for the mix. Logits of 3.0 and 2.5 would give the same weights.

### How the router learns
An expert is either in the set $$\mathcal{T}$$ or not. A tiny change of the logits usually changes nothing about this, so the choice itself has no useful gradient. The router learns through the gate weights. The output $$y$$ changes a little when $$g_i$$ changes a little, so the gradient of the loss tells the router which of the chosen experts should count more and which less. An expert that helps gets a higher logit and is chosen more often. One that hurts gets a lower logit and, after enough updates, is no longer chosen for such tokens. So the router learns only from the experts it has tried.

This has a consequence for $$k = 1$$. With renormalization, a single chosen expert always gets $$g = 1$$, a constant, and the router would receive no gradient at all. The Switch Transformer, which uses $$k = 1$$, therefore multiplies by the probability itself, without renormalizing, $$y = p_i \, \mathrm{FFN}_i(x)$$. If the output of expert $$i$$ is useful, the gradient raises $$p_i$$. With $$k \ge 2$$ both forms work, because the router can compare the experts it ran.

Shazeer et al. also added random Gaussian noise to the logits before choosing the top $$k$$ ("noisy top-$$k$$ gating"). When two experts have almost the same logit, the noise lets sometimes one and sometimes the other win, so both are tried. Later models mostly use the balancing losses below instead.

## Load balancing
Without a countermeasure, the router ends up using only a few experts. Early in training one expert happens to be slightly better. The router sends it more tokens, so it gets more training and becomes better still. Soon a few experts take most tokens, and the parameters of the others are wasted. (Something similar happens in [[k-Means Clustering]] when a badly placed centre never gets any points.) It also slows the hardware down. The experts are spread over several GPUs, and all of them have to wait for the one whose experts got the most tokens.

### The auxiliary balancing loss
The standard remedy comes from the Switch Transformer, building on GShard. It adds a second term to the training loss, called an **auxiliary loss**, which grows when a few experts get most of the tokens. Take a batch of $$T$$ tokens and compute for each expert $$i$$

- $$f_i$$, the fraction of tokens sent to expert $$i$$. With top-$$k$$ every token makes $$k$$ choices, and $$f_i$$ is the fraction of all $$kT$$ choices. This is a count, so it has no gradient.
- $$P_i = \frac{1}{T} \sum_{t} p_i(x_t)$$, the router probability of expert $$i$$ averaged over the tokens $$x_t$$ of the batch. This has a gradient.

The auxiliary loss is

$$
L_{\text{aux}} = \alpha \, E \sum_{i=1}^{E} f_i \, P_i ,
$$

where the small factor $$\alpha$$ sets how much balance counts compared with the prediction error ($$\alpha = 10^{-2}$$ in the Switch Transformer).

**Three cases in numbers.** Take $$E = 4$$ experts and look at $$E \sum_i f_i P_i$$, the loss without $$\alpha$$.

- Perfect balance: every $$f_i$$ and every $$P_i$$ is 0.25, so the sum has 4 terms of $$0.25 \times 0.25$$, and with the factor $$E = 4$$ the result is $$4 \times 4 \times 0.0625 = 1$$.
- Complete collapse: one expert has $$f_i = P_i = 1$$ and the others 0, which gives $$4 \times 1 = 4$$.
- In between: loads $$f = (0.50, 0.25, 0.15, 0.10)$$ and mean probabilities $$P = (0.40, 0.30, 0.20, 0.10)$$ give

$$
E \sum_i f_i P_i = 4 \times (0.200 + 0.075 + 0.030 + 0.010) = 4 \times 0.315 = 1.26,
$$

26% above the balanced value.

**Where the gradient goes.** Only $$P_i$$ carries a gradient, and

$$
\frac{\partial L_{\text{aux}}}{\partial P_i} = \alpha \, E \, f_i .
$$

The push to lower expert $$i$$'s probability is proportional to how many tokens it currently receives. In the last case above, expert 1 is pushed down five times as hard as expert 4 (0.50 against 0.10). Since $$P_i$$ is an average of softmax probabilities, the gradient goes on through the softmax and changes the logits of every token in the batch.

**Why balance gives the smallest value.** Assume for simplicity that each expert gets tokens in proportion to its mean probability, $$f_i = P_i$$. Then $$\sum_i f_i P_i = \sum_i P_i^2$$. The $$P_i$$ add up to 1. The Cauchy–Schwarz inequality says that a dot product is at most the product of the two lengths. Apply it to the vectors $$(P_1, \dots, P_E)$$ and $$(1, \dots, 1)$$, and square both sides:

$$
1 = \Big( \sum_{i=1}^{E} P_i \cdot 1 \Big)^2 \le E \sum_{i=1}^{E} P_i^2 ,
$$

so $$E \sum_i P_i^2 \ge 1$$, with equality exactly when every $$P_i = 1/E$$. The factor $$E$$ makes the balanced value equal to 1 whatever the number of experts, so $$\alpha$$ need not be retuned when $$E$$ changes.

### Other balancing schemes
- **Router z-loss** (from the model ST-MoE): a penalty on $$\big(\log \sum_i e^{s_i}\big)^2$$, which keeps the router logits small. Models are usually computed with 16-bit numbers, which have only 2 or 3 correct digits. In large logits the rounding error is large too, and the exponential in the softmax magnifies it ([[Numerical Stability]]). For the same reason the Switch Transformer computes the router with 32-bit numbers (fp32) even when the rest uses 16 bits (bf16, see [[Mixed-Precision Training]]).
- **Expert-choice routing**: here the experts choose. Each expert takes the same number of tokens from the batch, those with the highest scores for it. The load is then always equal, but a token may be chosen by no expert or by many. The choice also depends on the other tokens of the batch, including later ones. That is a problem when a model writes text one token at a time, because the later tokens do not exist yet.
- **Bias-based balancing** (DeepSeek-V3): each expert has an extra number, its bias, which is added to its score *only for choosing* the top $$k$$. After each training step the bias is raised a little for experts that got too few tokens and lowered for those that got too many. The gate weights are still computed from the scores without the bias. So there is no second loss term whose gradient could pull the weights away from good predictions. DeepSeek-V3 also replaces the softmax: each score goes through a [[Sigmoid]] of its own, so the score of one expert does not depend on the others. The chosen scores are then renormalized as above. Most models that took over this scheme do the same. Two exceptions are DeepSeek-V4, which uses $$\sqrt{\log(1 + e^{s_i})}$$ (the square root of the softplus function), and ERNIE 4.5, which uses a softmax.

## Capacity factor and dropped tokens
GPUs and similar chips calculate fastest when the sizes of all matrices are known in advance. Many implementations therefore give each expert a **buffer**, a table with a fixed number of slots, one token per slot. $$T$$ tokens that choose $$k$$ experts each need $$kT$$ slots in total, which is $$kT/E$$ per expert on average. The size of each buffer is set to

$$
C = \mathrm{CF} \cdot \frac{k T}{E},
$$

where the **capacity factor** CF is a little above 1. A token routed to an expert whose buffer is full is **dropped** by that expert: that expert adds nothing to the token's vector. If all of its $$k$$ experts are full, the token passes the layer unchanged, through the residual connection. If this happens to only a few tokens, it does little harm. If it happens often, many tokens miss the processing they need, and the predictions get worse.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixture-of-experts-capacity-factor.svg" alt="Left, a terminology panel defining experts, expert capacity as tokens per batch divided by number of experts times capacity factor, and capacity factor. Middle, capacity factor 1.0: six coloured tokens on device 0 are routed by arrows to three experts on devices 0 to 2, each with two slots; three tokens choose expert 1, so one arrow is drawn red and dashed. Right, capacity factor 1.5: each expert has three slots, all tokens fit, and several slots are empty." width="680" loading="lazy">
<figcaption>Figure 3. Capacity factor with top-1 routing: six tokens, three experts on three devices. With CF = 1.0 (middle) each expert has 6/3 = 2 slots; three tokens pick expert 1, so one overflows (red dashed line) and is dropped. With CF = 1.5 (right) each expert has 3 slots and nothing is dropped, but the empty slots (white) are padding that still costs memory and compute.
<span class="nb-credit">Source: Fedus, Zoph and Shazeer (2021), <a href="https://arxiv.org/abs/2101.03961">Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity</a>, Fig. 3.</span></figcaption>
</figure>

**How big must CF be?** Take $$T = 4096$$ tokens, $$E = 64$$, $$k = 2$$.

1. The tokens make $$2 \cdot 4096 = 8192$$ choices, so the mean load is $$8192 / 64 = 128$$ slots per expert. With CF = 1 the buffer would hold exactly 128.
2. Loads are never exactly equal. Suppose each choice falls on any expert with the same probability 1/64. The load of one expert is then like the number of successes in 8192 tries with success probability 1/64 (a binomial distribution). Its standard deviation is $$\sqrt{8192 \cdot \tfrac{1}{64} \cdot \tfrac{63}{64}} \approx 11.2$$.
3. What matters is the busiest of the 64 experts. A rule of thumb for the largest of $$m$$ such random numbers is the mean plus about $$\sqrt{2 \ln m}$$ standard deviations, here $$\sqrt{2 \ln 64} \approx 2.9$$. That gives $$128 + 2.9 \cdot 11.2 \approx 160$$. A simulation of this case gives about 155 slots on average, and between 148 and 164 in 90% of the runs.
4. So even with purely random choices, the busiest expert needs about $$155/128 \approx 1.2$$ times the mean load. CF = 1.25 gives $$C = 1.25 \cdot 128 = 160$$ slots, which avoids most drops.

Real routers are less even than this. A larger CF wastes compute and memory on padding; a smaller one drops tokens. Training commonly uses CF between 1 and 2, and evaluation a larger value.

"Dropless" implementations, such as MegaBlocks, avoid this choice. They have no fixed buffers. Special matrix multiplications let each expert work on exactly the tokens it received, however many there are. Training without drops, together with one of the balancing methods above, is now common.

## Active versus total parameters
An MoE model has two parameter counts:

- **total** parameters: everything stored, all experts included, which sets memory;
- **active** parameters: the parameters a single token touches (attention, embeddings, the router and $$k$$ experts per layer), which sets the calculations per token, about 2 FLOPs per active parameter.

### Mixtral 8x7B by hand
Mixtral 8x7B has 32 layers, token vectors with $$d = 4096$$ numbers, and a vocabulary of 32,000 tokens. Every layer has $$E = 8$$ experts and uses $$k = 2$$ of them per token. Each expert is a SwiGLU, an MLP with three matrices ([[Transformer]]), with hidden width 14,336. In attention, several query heads share one key/value head; there are 8 key/value heads of size 128, so keys and values have $$8 \cdot 128 = 1024$$ numbers per token ([[Attention]]).

- one expert (SwiGLU, three matrices): $$3 \cdot 4096 \cdot 14{,}336 = 176{,}160{,}768$$;
- attention per layer: $$2 \cdot 4096^2 + 2 \cdot 4096 \cdot 1024 = 41{,}943{,}040$$ ($$W_Q$$ and $$W_O$$ are $$4096 \times 4096$$, $$W_K$$ and $$W_V$$ are $$4096 \times 1024$$);
- embeddings and output matrix: $$2 \cdot 32{,}000 \cdot 4096 \approx 0.26$$B.

In millions (M) and billions (B), the total counts all 8 experts per layer and the active count only 2:

$$
\text{total} \approx 32 \, (8 \cdot 176.2\text{M} + 41.9\text{M}) + 0.26\text{B} \approx 46.7\text{B},
$$

$$
\text{active} \approx 32 \, (2 \cdot 176.2\text{M} + 41.9\text{M}) + 0.26\text{B} \approx 12.9\text{B} .
$$

The name "8x7B" suggests 56 billion. But only the MLPs exist 8 times; attention and embeddings exist once, so the total is 46.7 billion. Each token needs about as many calculations as in a dense model with 13 billion parameters. The weights, however, take as much memory as those of a 47-billion model, about 93 GB at 2 bytes per number. DeepSeek-V3 pushes the ratio further: 671B total parameters, 37B active per token (5.5%, against 28% for Mixtral). Most large open models since then activate roughly 3 to 10% of their parameters per token.

### Fine-grained and shared experts
For the same number of parameters, is it better to have a few large experts or many small ones? The authors of DeepSeekMoE argued for **many small experts**. Take 16 experts of which each token uses 2. Split each into 4 experts with a quarter of the hidden width, and let each token use 8 of the 64. The number of parameters and the calculations stay the same. But 2 experts out of 16 can be chosen in $$\binom{16}{2} = \frac{16 \cdot 15}{2} = 120$$ ways, and 8 out of 64 in $$\binom{64}{8} \approx 4.4 \times 10^9$$ ways. So the model can put together a much better fitting set of experts for each token. A **shared expert** that every token always uses can hold the common knowledge (syntax, frequent words) that every routed expert would otherwise duplicate. This is now the usual layout: a hundred or more small experts per layer, a few of them chosen per token, often with one shared expert added.

### What experts learn
"Expert" suggests topics. In Mixtral this is mostly not what happens. Which expert a token goes to depends more on the kind of token, the grammar and the position than on the subject. In the analysis of the Mixtral paper, scientific papers, biology texts and philosophy texts used the experts in broadly similar proportions. Models with many small experts specialize more. In OLMoE, an open model with 64 experts per layer, some experts are used much more or much less often on scientific papers or on program code than they would be with random routing. The report on DeepSeek-V3 finds clearer differences between subjects when the load is balanced with a bias instead of an auxiliary loss. Still, most experts cannot be given a name such as "the biology expert". Their purpose is to add parameters without adding calculations.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixture-of-experts-mixtral-routing.png" alt="Three text samples, Python code for an MoE layer, maths questions with answers, and an English multiple-choice physics question, with each token's background coloured by the expert it was routed to in layer 31. In the code, the indentation at the start of each line is almost all the same yellow." width="400" loading="lazy">
<figcaption>Figure 4. What a router does in practice: the tokens of three texts (Python code, maths problems, English prose) coloured by the first expert they were sent to, in the last layer of Mixtral 8x7B. The assignment follows token type more than topic: the indentation at the start of each code line goes to the same expert almost every time, and repeated words such as “Question” tend to be routed alike, whatever the subject.
<span class="nb-credit">Source: adapted from Jiang et al. (2024), <a href="https://arxiv.org/abs/2401.04088">Mixtral of Experts</a>, Fig. 8 (layer-31 column only). CC BY 4.0.</span></figcaption>
</figure>

### Quality per FLOP
When an MoE model and a dense model are trained with the same number of calculations, the MoE model reaches a lower loss. Adding more experts lowers it further, but each doubling brings less than the one before. This is why most very large models are MoE models ([[Pretraining and Scaling Laws]]). When both have the same *total* number of parameters, the dense model is usually better, since every parameter is trained on every token. So an MoE model is the better choice if calculations are the limit, and a dense one if memory is.

## Expert parallelism
With dozens of experts per layer, the experts of a large model do not fit on one GPU. Storing a copy of all experts on every GPU would not help either, since each GPU would need the memory for all of them. **Expert parallelism** places different experts on different GPUs. Each MoE layer then runs in four steps:

1. route: every GPU computes router outputs for its own tokens;
2. **dispatch**: each token's vector is sent to the GPUs that hold its chosen experts. Every GPU may have something for every other GPU; this kind of exchange is called an **all-to-all** ([[Collective Communication]]);
3. compute: each GPU runs its experts on the tokens it received;
4. **combine**: a second all-to-all returns the outputs, which are weighted by $$g_i$$ and summed.

How much data is that? Each token's vector travels to $$k$$ experts and back. With $$k = 2$$, $$d = 4096$$ and 2 bytes per number, that is 2 directions × 2 experts × 4096 numbers × 2 bytes = 32,768 bytes, or 32 KiB per token and MoE layer. Since every GPU sends to every other, this puts a heavy load on the network. The experts of a layer are therefore often kept on GPUs that are joined by NVLink, a fast direct connection inside one machine or rack. Good implementations also let the GPUs calculate while the data is on its way. An unequal load costs time here too: the GPU with the busiest experts finishes last, and all others wait.

The attention layers are the same as in a dense model and are spread over GPUs with the usual methods: data, tensor and pipeline parallelism ([[Data Parallelism]], [[Tensor and Pipeline Parallelism]]). Expert parallelism is combined with them and applies only to the MoE layers.

## Serving an MoE model
When a trained MoE model is used, it saves calculations but not memory. All experts must be in memory, because the next token may need any of them. While a model generates text, reading the weights from memory usually takes longer than the calculations ([[Inference Serving]]). So the time per step depends on how many weights have to be read. For a single token only its $$k$$ experts are read, which is an advantage over a dense model of the same total size.

In practice a server works on the texts of several users at once, one new token for each per step. Such a batch weakens the advantage, because different tokens choose different experts and every chosen expert must be read. How many is that? Suppose each of $$B$$ tokens picks $$k$$ of the $$E$$ experts roughly at random. For Mixtral ($$E = 8$$, $$k = 2$$):

1. One token misses a given expert with probability $$1 - 2/8 = 0.75$$.
2. All 4 tokens of a small batch miss it with probability $$0.75^4 \approx 0.32$$, so it is read with probability $$1 - 0.32 = 0.68$$.
3. Over the 8 experts, that is $$8 \times 0.68 \approx 5.5$$ experts read.

In general the expected number of distinct experts touched is

$$
E \left( 1 - \Big( 1 - \frac{k}{E} \Big)^{B} \right) .
$$

For Mixtral that is 2 experts at $$B = 1$$, 5.5 at $$B = 4$$ and 7.9 at $$B = 16$$. So from about 16 tokens on, nearly every expert is read at every step, and a step reads about as much from memory as with a dense model of the same total size.

With a large batch this does not matter much. Each expert is read once but then used for many tokens, so the calculations take longer than the reading, and there the MoE model saves time. Large MoE models are therefore run with large batches and with their experts spread over many GPUs.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A top-2 router over 4 experts outputs logits $$s = (0.0, 2.0, 1.0, -1.0)$$. Which experts run, and with what gate weights?</summary>

Experts 2 and 3 have the two largest logits. Renormalized over them, $$g_2 = e^{2}/(e^{2} + e^{1}) = 1/(1 + e^{-1}) \approx 0.731$$ and $$g_3 \approx 0.269$$. Only the difference of the two chosen logits matters.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mixtral 8x7B costs about as much compute per token as a 13B dense model. Will it fit on a GPU that can just hold a 13B dense model?</summary>

No. All experts must be in memory, because the next token may be routed to any of them, so memory follows the total of about 46.7B parameters, roughly 93 GB in bf16. Using only 2 experts per token saves calculations, not memory (see [Active versus total parameters](#active-versus-total-parameters)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A batch of 2,048 tokens goes through an MoE layer with 16 experts, top-2 routing and capacity factor 1.25. How many token slots does each expert's buffer hold?</summary>

The average load is $$kT/E = 2 \cdot 2048 / 16 = 256$$ slots, so $$C = 1.25 \cdot 256 = 320$$. A token routed to an expert whose 320 slots are full is dropped and passes through the residual connection only.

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
