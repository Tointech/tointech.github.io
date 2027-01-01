---
title: Inference Serving
updated: 2027-01-01
order: 11
tags: [scaling, inference]
aliases: [Continuous Batching, Speculative Decoding]
---

> **Why it matters.** A trained model is only useful if it answers quickly and cheaply. LLM serving has to balance latency for each user against throughput for the GPU: decoding is memory-bound, requests arrive at random and have very different lengths, and the [[KV Cache]] fills memory. Batching, continuous scheduling, paged caches and speculative decoding can raise a GPU from 140 tokens per second to thousands, which makes chat models affordable.

**Builds on:** [[Decoding and Sampling]] · [[Quantization]] · [[Arithmetic Intensity and the Roofline Model]] · [[FLOPs and Memory of a Transformer]] · [[KV Cache]]<br>**Leads to:** [[Collective Communication]]
{: .nb-path}

## What a server is judged on

A user sends a prompt and watches the answer stream in. Four numbers describe the experience and the bill:

- **Time to first token (TTFT):** from the request's arrival to the first output token. It is queueing time plus the **prefill** of the prompt ([[KV Cache#Prefill and decode|Prefill and decode]]), which is compute-bound and grows with prompt length.
- **Time per output token (TPOT)**, or inter-token latency: the gap between streamed tokens, set by the duration of one **decode** step. Reading speed is a few tokens per second, so TPOT well under 100 ms feels fluent.
- **Throughput:** output tokens per second per GPU, summed over all users.
- **Cost per million tokens:** GPU price per hour divided by tokens per hour.

Latency and throughput pull against each other, and the art of serving is choosing where to sit between them. The cost line makes the stakes concrete. At an assumed price of 2 dollars per GPU-hour, a GPU producing 140 tokens/s makes about 0.5 M tokens per hour, about 4 dollars per million tokens; at 3,000 tokens/s it makes 10.8 M tokens per hour, under 20 cents per million. The 20× gap is almost entirely batching.

Figure 1 shows the trade-off measured for real models.

<figure class="nb-fig">
<img src="/assets/img/notebook/inference-serving-latency-cost.svg" alt="Log-log plot of cost in chip-milliseconds per token against latency per generated token in milliseconds for PaLM 8B, 62B and 540B, each in bf16 and int8. Each model traces a curve from low latency and high cost at the upper left to high latency and low cost at the lower right; points are labelled with chip count C and batch size B, such as C:16, B:32 and C:8, B:1024 for PaLM 8B." width="520" loading="lazy">
<figcaption>Figure 1. Cost against latency when decoding with PaLM models of 8B, 62B and 540B parameters on TPU v4 chips. Each point is a configuration of chip count C and batch size B, and each curve is the frontier of the best ones. Moving right along a curve, larger batches cut the cost per token several-fold at the price of a slower stream; more chips move left at higher cost. The int8 versions (lighter colours) reach lower latency because they read half the weight bytes.
<span class="nb-credit">Source: Pope et al. (2022), <a href="https://arxiv.org/abs/2211.05102">Efficiently Scaling Transformer Inference</a>, Fig. 1 (left). CC BY 4.0.</span></figcaption>
</figure>

## Why batching is nearly free in decode

At batch size 1 a decode step reads all weights from HBM to produce one token: for a 7B model in bf16, 14 GB at about 2.0 TB/s on an A100 80GB, about 7 ms ([[Memory Hierarchy and Bandwidth#How fast can a 7B model talk?|How fast can a 7B model talk?]]). The Tensor Cores are idle more than 99% of the time.

Now decode $$B$$ sequences in the same step. Each weight matrix multiplies a $$B \times d$$ block instead of a single vector: the weights are read once and used $$B$$ times. Only the KV caches are read separately for each sequence. Suppose each cache is 0.27 GB:

- **One sequence** reads $$14 + 0.27 = 14.27$$ GB, which takes 7.1 ms.
- **32 sequences** read $$14 + 32 \cdot 0.27 \approx 22.6$$ GB, which takes 11.3 ms.

The step takes 1.6 times as long and produces 32 times as many tokens.

In general, a step needs time to compute and time to read memory, and the two overlap. By the [[Arithmetic Intensity and the Roofline Model|roofline]], the step time is the larger of them:

$$
T_{\text{step}}(B) \approx \max\!\left( \frac{2NB}{\pi},\ \frac{2N + B \cdot c}{\beta} \right) ,
$$

where $$N$$ is the number of parameters, $$\pi$$ the peak FLOP/s, $$\beta$$ the HBM bandwidth, $$2N$$ the bytes of bf16 weights and $$c$$ the KV-cache bytes of one sequence. While the memory term dominates and the weights dominate the memory term, $$T_{\text{step}}$$ hardly changes with $$B$$, and throughput $$B / T_{\text{step}}$$ grows almost linearly.

### A 7B model at batch 1 to 128

Take the 7B model on an A100 (about 312 TFLOP/s, 2.0 TB/s), with full multi-head attention (0.5 MiB of cache per token) and every sequence at 512 tokens of context, so $$c \approx 0.27$$ GB:

| batch $$B$$ | cache read | memory time | compute time | tokens/s |
|---|---|---|---|---|
| 1 | 0.3 GB | 7.1 ms | 0.04 ms | 140 |
| 8 | 2.1 GB | 8.1 ms | 0.36 ms | 990 |
| 32 | 8.6 GB | 11.3 ms | 1.4 ms | 2,830 |
| 64 | 17.2 GB | 15.6 ms | 2.9 ms | 4,100 |
| 128 | 34.4 GB | 24.2 ms | 5.7 ms | 5,290 |

Read the table in three ways:

- **Batch 32 gives 20× the throughput of batch 1**, while each user's TPOT rises only from 7 to 11 ms.
- **The cache term catches up.** Weights are shared across the batch, the cache is not. By batch 64 the cache is as large as the weights, and throughput grows sub-linearly. With longer contexts this happens sooner; this is where [[Attention#Sharing keys and values with MQA and GQA|GQA]] and fp8 caches pay off.
- **Compute never catches up.** With weights alone, the step would become compute-bound near $$B \approx 156$$, the A100's ridge point. With the cache it never does: each extra sequence adds 0.13 ms of cache reads but only 0.045 ms of compute. What ends the growth is memory capacity. The 66 GB beside the weights hold about 245 sequences of 512 tokens, but only 30 of 4096 tokens.

Figure 2 shows the weights-only case measured on TPUs, for a test layer of just two matmuls (about 600M parameters; no attention, so no cache to read): throughput grows almost linearly with the batch, then flattens once the step becomes compute-bound. The knee sits near batch 240, the ridge point of that chip; on an A100 the corresponding point is near 156.

<figure class="nb-fig">
<img src="/assets/img/notebook/inference-serving-batch-throughput.png" alt="Line plot titled per-layer throughput for a 600M parameter Transformer layer: layer throughput in tokens per microsecond against batch size from 0 to 1000. Throughput rises steeply and almost linearly from about 0.03 at batch 16 to about 0.26 at batch 256, then stays flat at about 0.265 up to batch 1024." width="520" loading="lazy">
<figcaption>Figure 2. Measured throughput of one Transformer layer without attention (two matmuls, about 600M parameters, sharded over 4 TPU chips) against batch size. Below about 240 sequences the step time barely changes, so each extra sequence adds throughput almost for free; above it the layer is compute-bound and the step time grows in proportion to the batch, so throughput stays flat.
<span class="nb-credit">Source: Austin et al. (2025), <a href="https://jax-ml.github.io/scaling-book/inference/">How to Scale Your Model</a>, "All About Transformer Inference", Appendix A. MIT.</span></figcaption>
</figure>

So the server's goal is simple to state: keep as many sequences in each decode step as memory allows, without letting any user wait too long.

## Static versus continuous batching

Requests do not arrive in tidy groups, and their outputs have very different lengths: one answer is 20 tokens, another 2,000. The simplest server, **static batching**, collects a batch, runs it until *every* sequence has finished, then takes the next batch. Short requests finish early and their slots sit idle, padded, until the longest one ends; new arrivals wait outside even though there is room.

**Continuous batching** (iteration-level scheduling, introduced by the Orca system) makes the scheduling decision at every decode step instead. A finished sequence leaves the batch immediately, freeing its slot and its cache, and a waiting request joins at the next step. The batch is a flowing set of sequences at different positions, not a block.

<figure class="nb-fig">
<svg viewBox="0 0 640 290" width="640" role="img" aria-label="Eight requests on four batch slots: static batching waits for the longest request, continuous batching refills a slot as soon as it frees">
<text class="tb" x="10" y="22">Static batching: a batch runs until its longest request ends</text>
<text class="ts" x="10" y="45">slot 1</text>
<rect class="fm" x="70" y="30" width="338" height="20"/>
<text class="ts" x="10" y="69">slot 2</text>
<rect class="fm" x="70" y="54" width="338" height="20"/>
<text class="ts" x="10" y="93">slot 3</text>
<rect class="fm" x="70" y="78" width="338" height="20"/>
<text class="ts" x="10" y="117">slot 4</text>
<rect class="fm" x="70" y="102" width="338" height="20"/>
<rect class="f1" fill-opacity="0.5" x="71" y="30" width="154" height="20"/><text class="ts tc" x="148.0" y="45">A</text>
<rect class="f1" fill-opacity="0.5" x="71" y="54" width="76" height="20"/><text class="ts tc" x="109.0" y="69">B</text>
<rect class="f1" fill-opacity="0.5" x="71" y="78" width="206" height="20"/><text class="ts tc" x="174.0" y="93">C</text>
<rect class="f1" fill-opacity="0.5" x="71" y="102" width="102" height="20"/><text class="ts tc" x="122.0" y="117">D</text>
<rect class="f3" fill-opacity="0.5" x="279" y="30" width="128" height="20"/><text class="ts tc" x="343.0" y="45">E</text>
<rect class="f3" fill-opacity="0.5" x="279" y="54" width="76" height="20"/><text class="ts tc" x="317.0" y="69">F</text>
<rect class="f3" fill-opacity="0.5" x="279" y="78" width="102" height="20"/><text class="ts tc" x="330.0" y="93">G</text>
<rect class="f3" fill-opacity="0.5" x="279" y="102" width="50" height="20"/><text class="ts tc" x="304.0" y="117">H</text>
<text class="ts" x="414" y="82">13 steps</text>
<text class="tb" x="10" y="158">Continuous batching: a finished request leaves, a waiting one joins</text>
<text class="ts" x="10" y="181">slot 1</text>
<rect class="fm" x="70" y="166" width="260" height="20"/>
<text class="ts" x="10" y="205">slot 2</text>
<rect class="fm" x="70" y="190" width="260" height="20"/>
<text class="ts" x="10" y="229">slot 3</text>
<rect class="fm" x="70" y="214" width="260" height="20"/>
<text class="ts" x="10" y="253">slot 4</text>
<rect class="fm" x="70" y="238" width="260" height="20"/>
<rect class="f1" fill-opacity="0.5" x="71" y="166" width="154" height="20"/><text class="ts tc" x="148.0" y="181">A</text>
<rect class="f1" fill-opacity="0.5" x="71" y="190" width="76" height="20"/><text class="ts tc" x="109.0" y="205">B</text>
<rect class="f1" fill-opacity="0.5" x="71" y="214" width="206" height="20"/><text class="ts tc" x="174.0" y="229">C</text>
<rect class="f1" fill-opacity="0.5" x="71" y="238" width="102" height="20"/><text class="ts tc" x="122.0" y="253">D</text>
<rect class="f3" fill-opacity="0.5" x="149" y="190" width="128" height="20"/><text class="ts tc" x="213.0" y="205">E</text>
<rect class="f3" fill-opacity="0.5" x="175" y="238" width="76" height="20"/><text class="ts tc" x="213.0" y="253">F</text>
<rect class="f3" fill-opacity="0.5" x="227" y="166" width="102" height="20"/><text class="ts tc" x="278.0" y="181">G</text>
<rect class="f3" fill-opacity="0.5" x="253" y="238" width="50" height="20"/><text class="ts tc" x="278.0" y="253">H</text>
<text class="ts" x="336" y="218">10 steps</text>
<text class="ts" x="70" y="282">grey = an idle slot (wasted decode work); each step = one forward pass of the whole batch</text>
</svg>
<figcaption>Figure 3. Eight requests (lengths 6, 3, 8, 4, 5, 3, 4, 2 decode steps) on four batch slots. Static batching needs 13 steps, because the first batch waits for C (8 steps) and the second for E; only 35 of its 52 slot-steps do work. Continuous batching starts E as soon as B finishes, and so on: 10 steps, 35 of 40 slot-steps busy, and every waiting request starts earlier.</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="batching" data-config='{"slots":4,"lengths":[6,3,8,4,5,3,4,2],"gap":0}'></div>
<figcaption>Try it: the eight requests of Figure 3 on four slots, 13 steps static against 10 continuous. Raise the number of requests and the longest output: the more the lengths vary, the more slot-steps static batching wastes waiting for the longest request of each batch. Give the requests a gap between arrivals to see waiting times: a static batch keeps newcomers outside until it has finished, continuous batching takes them in at the next step. Lengths are counted in decode steps and drawn uniformly at random; prefill is left out (simulation).</figcaption>
</figure>

Three things make continuous batching work in practice:

- **Ragged batches.** The sequences in one step have different lengths, so attention cannot be one rectangular matmul. Kernels such as PagedAttention take a list of sequences, each with its own cache length; the weight matmuls just stack the $$B$$ current tokens, whatever their positions.
- **Paged KV memory.** Sequences come and go every step, so their caches are allocated in small fixed-size blocks ([[KV Cache#Paged memory|Paged memory]]) rather than as contiguous maximum-length buffers. Waste stays below one block per sequence, which directly raises the batch that fits. When memory runs out, the scheduler preempts a sequence, swapping its blocks to host memory or dropping them to recompute later (vLLM's default).
- **Mixing prefill and decode.** A new request needs a prefill, which is long and compute-bound, while the running ones need decode steps, short and memory-bound. Running a long prefill alone stalls every user's stream (a TPOT spike). **Chunked prefill** splits a prompt into pieces and adds one piece to each decode step, filling the compute that decode leaves idle; vLLM does this by default. Large deployments go further and **disaggregate**: separate GPUs do prefill and decode, and the KV cache is shipped from one to the other.

## Speculative decoding

Batching raises throughput, but one user's tokens still come one forward pass at a time. Since a decode step is memory-bound, verifying several tokens in one pass costs about the same as generating one: the weights are read once either way. **Speculative decoding** exploits this. A small, fast model guesses the next few tokens, and the large model checks all the guesses in a single pass.

**An example.** The text so far is "The cat sat", and the small model guesses "on the red mat". The large model reads these four words at once and says, for each position, what it would have written there itself. It agrees with "on" and "the", but in the third place it would have written "warm". So we keep "on the", replace "red" by "warm" and throw "mat" away, because it was a guess about what follows "red". One pass of the large model gave three words instead of one.

**With sampling,** the large model does not have one fixed answer, only a probability for each token. Suppose the small model proposes some token with probability 0.6, but the large model gives it only 0.3. Then the small model proposes it twice as often as it should, so we accept it half of the time. If the large model gives the token at least as much probability as the small one does, we always accept it.

The full procedure:

1. A cheap **draft model** $$q$$ (a much smaller model of the same family, or extra prediction heads) proposes $$k$$ tokens autoregressively: $$\tilde x_1, \dots, \tilde x_k$$.
2. The large **target model** $$p$$ runs one forward pass over the prefix plus all $$k$$ drafts, giving its own distribution $$p(\cdot)$$ at each of the $$k + 1$$ positions.
3. Go through the drafts in order. Accept $$\tilde x_i$$ with probability $$\min\!\big(1, p(\tilde x_i) / q(\tilde x_i)\big)$$. At the first rejection, sample a replacement from the residual distribution

$$
r(x) = \frac{\max\big(0,\ p(x) - q(x)\big)}{\sum_y \max\big(0,\ p(y) - q(y)\big)}
$$

and stop. If all $$k$$ are accepted, sample one bonus token from the target's distribution at position $$k + 1$$.

Each target pass yields between 1 and $$k + 1$$ tokens.

### Why the output distribution is exactly the target's

Speculative decoding is not an approximation: the text has exactly the distribution the large model alone would produce, and the draft only affects speed. The reason is that the replacement distribution $$r$$ puts back precisely the probability that the draft model gave too little of.

<details class="nb-more" markdown="1">
<summary markdown="span">Proof, for one token</summary>

Fix one position, with draft distribution $$q$$ and target distribution $$p$$ (both already reflecting temperature and other [[Decoding and Sampling|sampling]] settings). The probability that the procedure outputs token $$x$$ has two parts: draft $$x$$ and accept it, or reject whatever was drafted and then sample $$x$$ from $$r$$.

**Accept path.** $$q(x) \min\!\big(1, p(x) / q(x)\big) = \min\big(q(x), p(x)\big)$$.

**Rejection probability.** Summing the accept probabilities over all drafts:

$$
P(\text{reject}) = 1 - \sum_y \min\big(q(y), p(y)\big) = \sum_y \big(p(y) - \min(q(y), p(y))\big) = \sum_y \max\big(0,\ p(y) - q(y)\big) ,
$$

using $$\sum_y p(y) = 1$$ and $$p - \min(p, q) = \max(0, p - q)$$.

**Reject path.** $$P(\text{reject}) \cdot r(x) = \max\big(0,\ p(x) - q(x)\big)$$, because the normalizer of $$r$$ is exactly $$P(\text{reject})$$.

**Total.**

$$
P(\text{output } x) = \min\big(q(x), p(x)\big) + \max\big(0,\ p(x) - q(x)\big) = p(x) .
$$

The last step holds whichever of $$p(x), q(x)$$ is larger.

</details>

**A three-token check.** Let $$p = (0.5, 0.3, 0.2)$$ and $$q = (0.2, 0.6, 0.2)$$. Acceptance probabilities are $$1$$, $$0.3/0.6 = 0.5$$ and $$1$$. Rejection happens only when token 2 is drafted and refused: $$0.6 \cdot 0.5 = 0.3$$. The residual is $$\max(0, p - q) = (0.3, 0, 0)$$, normalized $$(1, 0, 0)$$. Output probabilities: token 1, $$0.2 + 0.3 = 0.5$$; token 2, $$0.6 \cdot 0.5 = 0.3$$; token 3, $$0.2$$. That is $$p$$.

### How much faster

Suppose each draft token is accepted with probability $$\alpha$$, independently (a simplification; $$\alpha$$ is high when the draft model agrees with the target). The pass yields $$j + 1$$ tokens if the first $$j$$ drafts are accepted, so the expected number of tokens per target pass is

$$
1 + \alpha + \alpha^2 + \dots + \alpha^k = \frac{1 - \alpha^{k+1}}{1 - \alpha} .
$$

With $$\alpha = 0.8$$ and $$k = 4$$: $$(1 - 0.8^5)/0.2 \approx 3.36$$ tokens per pass. If the draft costs 10% of a target step per token, a round costs $$1 + 4 \cdot 0.1 = 1.4$$ target steps, for a speedup of about $$3.36 / 1.4 \approx 2.4\times$$. With a poorly matched draft, $$\alpha = 0.6$$, the yield drops to about 2.3 tokens and the speedup to about 1.6×. Speculative decoding helps most at small batch sizes, where the target's step is deep in the memory-bound regime; in a large batch the extra verified positions start to cost real compute.

Figure 4 shows these effects measured on a 70B target model with a 4B draft model.

<figure class="nb-fig">
<img src="/assets/img/notebook/inference-serving-speculative-k.svg" alt="Three panels against the number of draft tokens K from 0 to 7. Left: mean time to sample 128 tokens starts at 1800 ms for K = 0; XSum reaches its lowest value, about 940 ms, at K = 3 and then rises slightly, while HumanEval keeps falling, to about 680 ms at K = 7. Middle: acceptance rate falls from 1.0 to about 0.68 for HumanEval and 0.46 for XSum at K = 7. Right: time per loop grows linearly from 14 to 28 ms." width="680" loading="lazy">
<figcaption>Figure 4. Speculative sampling with a 70B target (Chinchilla) and a 4B draft model, against the number of draft tokens k. Left: time to generate 128 tokens, with its spread shaded. Middle: the tokens kept per round divided by the most a round can give, k + 1; this falls as k grows and is lower for summarization (XSum) than for code (HumanEval). Right: each round costs more as k grows. The best k is where these balance: about 3 for XSum, while code, whose drafts are accepted more often, keeps gaining up to k = 7.
<span class="nb-credit">Source: Chen et al. (2023), <a href="https://arxiv.org/abs/2302.01318">Accelerating Large Language Model Decoding with Speculative Sampling</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

## Other levers

- **[[Quantization]].** Weight-only int4 cuts the 14 GB of a 7B model to about 3.5 GB, so a batch-1 step reads a quarter of the bytes and runs up to about 4× faster; int8 or fp8 caches double the batch that fits. Since decode is memory-bound, fewer bytes is nearly proportional speed.
- **Tensor parallelism** ([[Tensor and Pipeline Parallelism]]). A 70B model's 140 GB of bf16 weights do not fit on one 80 GB GPU. Splitting every layer over 8 GPUs in one server divides the bytes each GPU reads per step by 8, which cuts TPOT, at the cost of two small, latency-bound all-reduces per layer per token ([[Collective Communication#Which strategy uses which collective|Collective Communication]]).
- **Prefix caching.** Many requests share a long system prompt or document. Keeping its KV blocks lets later requests skip that part of the prefill, cutting TTFT and compute.
- **Admission and scheduling policy.** What to run when memory is full (preempt the newest request, or the longest?), and how to trade TTFT for TPOT with service-level targets, are where production servers such as vLLM, SGLang and TensorRT-LLM differ most.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Take the note's 7B model on an A100, but with every sequence at 4096 tokens of context (2 GiB of cache each). What are the step time and throughput at batch 16?</summary>

The cache read is $$16 \times 2.15 \approx 34.4$$ GB on top of 14 GB of weights, so the memory time is $$48.4 / 2000$$ s $$\approx 24$$ ms, while compute is only $$2 \cdot 7 \times 10^9 \cdot 16 / 312 \times 10^{12} \approx 0.7$$ ms. Throughput is $$16 / 24.2\ \text{ms} \approx 660$$ tokens/s, against about 1,750 at 512 tokens of context: at long context the cache, not the weights, sets the step time.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does going from batch 1 to batch 32 raise a decode server's throughput about 20× while each user's stream slows only from 7 to 11 ms per token?</summary>

A decode step is memory-bound: its time is mostly reading the weights, and those are read once per step whatever the batch, then used for every sequence in it. Adding sequences adds only their own cache reads and a little compute, so the step time grows slowly while the tokens per step grow linearly ([Why batching is nearly free in decode](#why-batching-is-nearly-free-in-decode)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A draft model is accepted with probability $$\alpha = 0.9$$ per token, proposes $$k = 4$$ tokens, and costs 10% of a target step per token. What speedup should you expect?</summary>

The expected tokens per target pass are $$(1 - 0.9^5)/(1 - 0.9) \approx 4.1$$, and a round costs $$1 + 4 \cdot 0.1 = 1.4$$ target steps, so the speedup is about $$4.1 / 1.4 \approx 2.9\times$$, against 2.4× at $$\alpha = 0.8$$ ([How much faster](#how-much-faster)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague worries that a weak draft model will make speculative decoding produce worse answers. Is that right?</summary>

No. Accepting with probability $$\min(1, p/q)$$ and resampling rejected positions from the residual $$\max(0, p - q)$$ makes every output token follow the target's distribution $$p$$ exactly. A weak draft only lowers the acceptance rate, and with it the speedup ([Why the output distribution is exactly the target's](#why-the-output-distribution-is-exactly-the-targets)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On a continuous-batching server, every user's stream freezes for a moment whenever someone submits a long document. What is happening, and what fixes it?</summary>

The new request's prefill is long and compute-bound, and run as one piece it occupies the GPU while the running sequences wait for their next decode step, a TPOT spike. Chunked prefill splits the prompt and adds one chunk to each decode step, using the compute decode leaves idle; large deployments put prefill and decode on separate GPUs.

</details>

## Learn more

- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): latency and throughput of prefill and decode, and how batch size moves you along the roofline.
- [Efficiently Scaling Transformer Inference (Pope et al.)](https://arxiv.org/abs/2211.05102): the latency/throughput/cost trade-offs of serving large models across many chips.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on Transformer inference and serving.
- [Fast Inference from Transformers via Speculative Decoding (Leviathan et al.)](https://arxiv.org/abs/2211.17192): the same idea as in Chen et al. (Figure 4), found independently at about the same time.
- [Lilian Weng, Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/): a survey of ways to make the model itself cheaper to run: distillation, quantization, pruning, sparsity and efficient attention.
