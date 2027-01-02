---
title: Inference Serving
updated: 2027-01-02
order: 11
tags: [scaling, inference]
aliases: [Continuous Batching, Speculative Decoding]
---

> **Why it matters.** A trained model is only useful if it answers quickly and cheaply. Serving means running the model for many users at once. Each user wants a fast answer (low latency), and the operator wants as many tokens per second as possible from each GPU (high throughput). This is difficult: when the model writes, the GPU mostly waits for memory, requests arrive at random and have very different lengths, and the [[KV Cache]] fills the memory. Working on many requests together, in the ways this note explains, raises a GPU from 140 tokens per second to thousands for a 7-billion-parameter model, and makes each token about 20 times cheaper.

**Builds on:** [[Decoding and Sampling]] · [[Quantization]] · [[Arithmetic Intensity and the Roofline Model]] · [[FLOPs and Memory of a Transformer]] · [[KV Cache]]<br>**Leads to:** [[Collective Communication]]
{: .nb-path}

## What a server is judged on

A user sends a prompt and watches the answer appear token by token. The server first runs the whole prompt through the model and stores its keys and values (**prefill**), then writes the answer one token per step (**decode**). Four numbers describe how fast this is for the user and what it costs:

- **Time to first token (TTFT):** from the request's arrival to the first output token. It is the time spent waiting in the queue plus the time for the prefill ([[KV Cache#Prefill and decode|Prefill and decode]]). Prefill is compute-bound (limited by arithmetic, not by memory), and it takes longer for longer prompts.
- **Time per output token (TPOT)**, or inter-token latency: the gap between two tokens of the answer, which is the duration of one decode step. People read a few tokens per second. At 100 ms per token the answer already comes at 10 tokens per second, so a TPOT below that feels fluent.
- **Throughput:** output tokens per second per GPU, summed over all users.
- **Cost per million tokens:** GPU price per hour divided by tokens per hour.

Latency and throughput cannot both be as good as possible. If the GPU works on more requests at once (a larger batch), it produces more tokens per second, but each user waits longer for the next token. The cost shows how much this matters. Assume a GPU costs 2 dollars per hour. At 140 tokens/s it makes $$140 \times 3600 \approx 0.5$$ million tokens per hour, which is about 4 dollars per million tokens. At 3,000 tokens/s it makes 10.8 million per hour, under 20 cents per million. Later in this note, a larger batch alone gives this factor of about 20.

Figure 1 shows cost against latency, measured for real models.

<figure class="nb-fig">
<img src="/assets/img/notebook/inference-serving-latency-cost.svg" alt="Log-log plot of cost in chip-milliseconds per token against latency per generated token in milliseconds for PaLM 8B, 62B and 540B, each in bf16 and int8. Each model traces a curve from low latency and high cost at the upper left to high latency and low cost at the lower right; points are labelled with chip count C and batch size B, such as C:16, B:32 and C:8, B:1024 for PaLM 8B." width="520" loading="lazy">
<figcaption>Figure 1. Cost against latency when decoding with Google's PaLM models of 8, 62 and 540 billion parameters on Google's TPU v4 chips. The cost is the chip time used per token (number of chips times milliseconds). Each point is one choice of chip count C and batch size B, and each curve joins the best choices. Further right on a curve, larger batches make each token several times cheaper, but each user's tokens come more slowly. With more chips the points lie further left (faster) but higher (more expensive). The int8 versions (lighter colours) reach lower latency because their weights take 1 byte each instead of the 2 of bf16, so there are half as many bytes to read.
<span class="nb-credit">Source: Pope et al. (2022), <a href="https://arxiv.org/abs/2211.05102">Efficiently Scaling Transformer Inference</a>, Fig. 1 (left). CC BY 4.0.</span></figcaption>
</figure>

## Why batching is nearly free in decode

At batch size 1, a decode step reads all weights from the GPU's main memory (HBM) to produce one token. A model with 7 billion parameters (7B) in bf16 has 14 GB of weights. An A100 80GB reads about 2.0 TB/s, so this takes about 7 ms ([[Memory Hierarchy and Bandwidth#How fast can a 7B model talk?|How fast can a 7B model talk?]]). The arithmetic, 2 FLOPs per weight, takes only about 0.04 ms at the A100's peak of 312 TFLOP/s. So the units that do it, the Tensor Cores, are idle more than 99% of the time.

Now decode $$B$$ sequences in the same step, one new token for each. The weights are read once and used $$B$$ times. Only the KV caches are read separately for each sequence. Suppose each cache is 0.27 GB, which is 512 tokens at 0.5 MiB per token:

- **One sequence** reads $$14 + 0.27 = 14.27$$ GB, which takes 7.1 ms.
- **32 sequences** read $$14 + 32 \cdot 0.27 \approx 22.6$$ GB, which takes 11.3 ms.

The step takes 1.6 times as long and produces 32 times as many tokens.

In general, a step needs time to compute and time to read memory, and the GPU does both at once. So, as in the [[Arithmetic Intensity and the Roofline Model|Roofline Model]], the step takes as long as the slower of the two:

$$
T_{\text{step}}(B) \approx \max\!\left( \frac{2NB}{\pi},\ \frac{2N + B \cdot c}{\beta} \right) .
$$

Here $$N$$ is the number of parameters, $$\pi$$ the peak FLOP/s of the GPU (not the number 3.14), $$\beta$$ the HBM bandwidth and $$c$$ the KV-cache bytes of one sequence. The first term is the compute time: 2 FLOPs per weight for each of $$B$$ tokens. The second is the memory time: $$2N$$ bytes of bf16 weights plus $$B$$ caches. As long as reading the weights takes most of the time, $$T_{\text{step}}$$ hardly changes with $$B$$, and the throughput $$B / T_{\text{step}}$$ grows almost in proportion to $$B$$. With no cache at all ($$c = 0$$), the two terms are equal at $$B = \pi / \beta = 312 / 2.0 = 156$$, the ridge point of the A100.

### A 7B model at batch 1 to 128

Take the 7B model on an A100 (about 312 TFLOP/s, 2.0 TB/s), with full multi-head attention, in which every head has its own keys and values (0.5 MiB of cache per token). Every sequence has 512 tokens, so $$c \approx 0.27$$ GB. For batch 32, the memory time is the 11.3 ms found above, longer than the compute time of 1.4 ms, so the throughput is $$32 / 0.0113 \approx 2{,}830$$ tokens/s. The other rows follow in the same way:

| batch $$B$$ | cache read | memory time | compute time | tokens/s |
|---|---|---|---|---|
| 1 | 0.3 GB | 7.1 ms | 0.04 ms | 140 |
| 8 | 2.1 GB | 8.1 ms | 0.36 ms | 990 |
| 32 | 8.6 GB | 11.3 ms | 1.4 ms | 2,830 |
| 64 | 17.2 GB | 15.6 ms | 2.9 ms | 4,100 |
| 128 | 34.4 GB | 24.2 ms | 5.7 ms | 5,290 |

The table shows three things:

- **Batch 32 gives 20× the throughput of batch 1**, while each user's TPOT rises only from 7 to 11 ms.
- **The cache takes a growing share of the time.** All sequences share the weights, but each has its own cache. At batch 64 the caches are already larger than the weights (17.2 against 14 GB), and doubling the batch to 128 raises the throughput only from 4,100 to 5,290. With longer contexts this happens at smaller batches. A smaller cache then helps: grouped-query attention ([[Attention#Sharing keys and values with MQA and GQA|GQA]]), in which several heads share keys and values, or a cache stored in fp8, 1 byte per number.
- **With this cache, compute never catches up.** With weights alone, the step would become compute-bound near $$B \approx 156$$, the A100's ridge point. With the full multi-head cache it never does: each extra sequence adds 0.13 ms of cache reads but only 0.045 ms of compute. What ends the growth is memory capacity. The 66 GB beside the weights hold about 245 sequences of 512 tokens, but only 30 of 4096 tokens. A smaller cache changes the answer: [[Attention#Sharing keys and values with MQA and GQA|GQA]] with 8 key-value heads instead of 32 cuts the reads to about 0.034 ms per sequence, so compute does catch up, near batch 620, and about 980 such sequences fit.

Figure 2 shows the case without a cache, measured on TPUs. The test layer has only two matrix multiplications (about 600 million parameters) and no attention, so there is no cache to read. Throughput grows almost in proportion to the batch, then stays flat once the arithmetic takes longer than reading the weights. This happens near batch 240, the ridge point of that chip; on an A100 it would be near 156.

<figure class="nb-fig">
<img src="/assets/img/notebook/inference-serving-batch-throughput.png" alt="Line plot titled per-layer throughput for a 600M parameter Transformer layer: layer throughput in tokens per microsecond against batch size from 0 to 1000. Throughput rises steeply and almost linearly from about 0.03 at batch 16 to about 0.26 at batch 256, then stays flat at about 0.265 up to batch 1024." width="520" loading="lazy">
<figcaption>Figure 2. Measured throughput of one Transformer layer without attention (two matrix multiplications, about 600M parameters, split over 4 TPU chips) against batch size. Below about 240 sequences the step time barely changes, so each extra sequence adds throughput almost for free; above it the layer is compute-bound and the step time grows in proportion to the batch, so throughput stays flat.
<span class="nb-credit">Source: Austin et al. (2025), <a href="https://jax-ml.github.io/scaling-book/inference/">How to Scale Your Model</a>, "All About Transformer Inference", Appendix A. MIT.</span></figcaption>
</figure>

So the server should keep as many sequences in each decode step as memory allows, as long as no user has to wait too long.

## Static versus continuous batching

Requests arrive at different times, and their answers have very different lengths: one has 20 tokens, another 2,000. The simplest method, **static batching**, collects a batch, runs it until *every* sequence has finished, then takes the next batch. Each sequence has a place in the batch, called a slot. A short answer finishes early, and its slot then does no useful work until the longest answer is done. New requests have to wait during this time, although slots are free.

**Continuous batching**, introduced by the serving system Orca under the name iteration-level scheduling, decides at every decode step which sequences are in the batch. A finished sequence leaves at once and frees its slot and its cache, and a waiting request takes the slot at the next step. So the sequences in a batch are usually at different points of their answers: one at its third token, another at its hundredth.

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
<figcaption>Figure 3. Eight requests (lengths 6, 3, 8, 4, 5, 3, 4, 2 decode steps) on four batch slots. Static batching needs 13 steps, because the first batch waits for C (8 steps) and the second for E (5 steps). One slot during one step is a slot-step; of the 4 × 13 = 52, only 35 do work, the sum of the eight lengths. Continuous batching starts E as soon as B finishes, F as soon as D finishes, and so on. It needs 10 steps, 35 of its 40 slot-steps do work, and every waiting request starts earlier.</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="batching" data-config='{"slots":4,"lengths":[6,3,8,4,5,3,4,2],"gap":0}'></div>
<figcaption>Try it: the eight requests of Figure 3 on four slots, 13 steps static against 10 continuous. Raise the number of requests and the longest output: the more the lengths vary, the more slot-steps static batching wastes waiting for the longest request of each batch. Give the requests a gap between arrivals to see waiting times: a static batch keeps newcomers outside until it has finished, continuous batching takes them in at the next step. Lengths are counted in decode steps and drawn uniformly at random; prefill is left out (simulation).</figcaption>
</figure>

Three things make continuous batching work in practice:

- **Sequences of different lengths.** In one step, one sequence may have 50 tokens in its cache and another 3,000, so their attention cannot be computed as one matrix multiplication of a single size. GPU programs such as PagedAttention take a list of sequences, each with its own cache length. Multiplying by the weights is no problem: there, each sequence has just one token, and the $$B$$ tokens form one matrix, whatever their positions.
- **Paged KV memory.** Sequences come and go every step, so their caches are allocated in small fixed-size blocks ([[KV Cache#Paged memory|Paged memory]]) rather than as one long piece for the maximum length. Each sequence wastes less than one block, so more sequences fit in memory. If memory runs out, the server pauses a sequence (preemption). It either moves its blocks to CPU memory or deletes them and recomputes them later, which is the default in the serving program vLLM.
- **Mixing prefill and decode.** A new request needs a prefill, which is long and limited by arithmetic, while the running ones need decode steps, which are short and limited by memory. If a long prefill runs alone, all other users get no tokens until it is done, and their TPOT jumps. **Chunked prefill** splits a prompt into pieces and adds one piece to each decode step. The piece uses the Tensor Cores, which decode leaves almost idle; vLLM does this by default. Large services often use separate GPUs for prefill and for decode (**disaggregation**) and send the KV cache from one to the other.

## Speculative decoding

Batching raises throughput, but one user's tokens still come one forward pass at a time. A decode step spends most of its time reading the weights. If several tokens go through the model in one pass, the weights are still read only once, so the pass takes about as long as for one token. But the next tokens are not known yet. **Speculative decoding** therefore lets a small, fast model guess the next few tokens, and the large model checks all the guesses in a single pass.

**An example.** The text so far is "The cat sat", and the small model guesses "on the red mat". The large model reads these four words at once and says, for each position, what it would have written there itself. It agrees with "on" and "the", but in the third place it would have written "warm". So we keep "on the", replace "red" by "warm" and throw "mat" away, because it was a guess about what follows "red". One pass of the large model gave three words instead of one.

**With sampling,** the large model does not have one fixed answer, only a probability for each token. Suppose the small model proposes some token with probability 0.6, but the large model gives it only 0.3. Then the small model proposes it twice as often as it should, so we accept it half of the time. If the large model gives the token at least as much probability as the small one does, we always accept it.

The full procedure:

1. A cheap **draft model** $$q$$ (a much smaller model of the same family, or a few extra output layers on the large model that predict later tokens) proposes $$k$$ tokens, $$\tilde x_1, \dots, \tilde x_k$$, one after another. Write $$q(x)$$ for the probability it gives to token $$x$$ at a position.
2. The large **target model** $$p$$ runs one forward pass over the text so far plus all $$k$$ drafts. This gives its own probabilities $$p(x)$$ at $$k + 1$$ positions: one for each draft, and one for the token after the last draft.
3. Go through the drafts in order. Accept $$\tilde x_i$$ with probability $$\min\!\big(1, p(\tilde x_i) / q(\tilde x_i)\big)$$. At the first rejection, sample a replacement from the residual distribution, which contains only the tokens that the draft model gave too little probability, each in proportion to what was missing (the sum over all tokens $$y$$ makes the total 1):

$$
r(x) = \frac{\max\big(0,\ p(x) - q(x)\big)}{\sum_y \max\big(0,\ p(y) - q(y)\big)}
$$

Then stop: the later drafts were guesses about a text that has now changed. If all $$k$$ are accepted, sample one more token from the target's probabilities at position $$k + 1$$.

So each pass of the target model gives at least 1 token (the replacement for the first draft) and at most $$k + 1$$.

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

**A three-token check.** Take a vocabulary of three tokens, with target probabilities $$p = (0.5, 0.3, 0.2)$$ and draft probabilities $$q = (0.2, 0.6, 0.2)$$. The three tokens are accepted with probabilities $$1$$ (since $$0.5 > 0.2$$), $$0.3/0.6 = 0.5$$ and $$1$$. So a rejection happens only when token 2 is drafted and refused, with probability $$0.6 \cdot 0.5 = 0.3$$. The differences $$p - q$$ are $$(0.3, -0.3, 0)$$, so $$\max(0, p - q) = (0.3, 0, 0)$$, and dividing by the sum 0.3 gives $$r = (1, 0, 0)$$: the replacement is always token 1. Output probabilities: token 1, $$0.2 + 0.3 = 0.5$$; token 2, $$0.6 \cdot 0.5 = 0.3$$; token 3, $$0.2$$. These are exactly the target's probabilities $$p$$.

### How much faster

Suppose each draft token is accepted with probability $$\alpha$$, independently (a simplification; $$\alpha$$ is high when the draft model agrees with the target). Every pass gives 1 token for certain: the replacement or the extra token. It gives a second one if the first draft is accepted, with probability $$\alpha$$, a third if the second is accepted too, with probability $$\alpha^2$$, and so on up to $$\alpha^k$$. The expected number of tokens per target pass is the sum of these:

$$
1 + \alpha + \alpha^2 + \dots + \alpha^k = \frac{1 - \alpha^{k+1}}{1 - \alpha} .
$$

With $$\alpha = 0.8$$ and $$k = 4$$: $$(1 - 0.8^5)/0.2 \approx 3.36$$ tokens per pass. Suppose the draft model needs 10% of the time of a target step for each token it proposes. Then one round, 4 drafts and one target pass, takes $$1 + 4 \cdot 0.1 = 1.4$$ target steps. Without drafts, 1.4 steps would give 1.4 tokens, so the speedup is about $$3.36 / 1.4 \approx 2.4\times$$. If the draft model agrees less often, $$\alpha = 0.6$$, a round gives about 2.3 tokens and the speedup is about 1.6×. Speculative decoding helps most at small batch sizes, where the Tensor Cores are almost idle and checking extra tokens takes almost no extra time. In a large batch they are busier, so the extra tokens take time from other users.

Figure 4 shows measurements with a target model of 70 billion parameters and a draft model of 4 billion.

<figure class="nb-fig">
<img src="/assets/img/notebook/inference-serving-speculative-k.svg" alt="Three panels against the number of draft tokens K from 0 to 7. Left: mean time to sample 128 tokens starts at 1800 ms for K = 0; XSum reaches its lowest value, about 940 ms, at K = 3 and then rises slightly, while HumanEval keeps falling, to about 680 ms at K = 7. Middle: acceptance rate falls from 1.0 to about 0.68 for HumanEval and 0.46 for XSum at K = 7. Right: time per loop grows linearly from 14 to 28 ms." width="680" loading="lazy">
<figcaption>Figure 4. Speculative sampling with a 70B target (Chinchilla) and a 4B draft model, against the number of draft tokens k. Left: time to generate 128 tokens, with its spread shaded. Middle: the tokens kept per round divided by the most a round can give, k + 1; this falls as k grows and is lower for summarization (XSum) than for code (HumanEval). Right: each round costs more as k grows. The best k is where these balance: about 3 for XSum, while code, whose drafts are accepted more often, keeps gaining up to k = 7.
<span class="nb-credit">Source: Chen et al. (2023), <a href="https://arxiv.org/abs/2302.01318">Accelerating Large Language Model Decoding with Speculative Sampling</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

## Other levers

- **[[Quantization]]**, storing numbers with fewer bits. With the weights in int4 (half a byte instead of 2 bytes), the 14 GB of a 7B model become about 3.5 GB. A step at batch 1 then reads about a quarter of the bytes and runs up to about 4× faster, because in decode the time goes into reading. With the KV cache in int8 or fp8 (1 byte instead of 2), twice as many sequences fit.
- **Tensor parallelism** ([[Tensor and Pipeline Parallelism]]). A 70B model's 140 GB of bf16 weights do not fit on one 80 GB GPU. If every layer is split over 8 GPUs in one server, each GPU reads only an eighth of the bytes per step, which makes TPOT shorter. In return, the GPUs must add up their partial results twice per layer in every step (two all-reduces). These messages are small, so most of their time is the fixed delay of starting a message, not the sending of bytes ([[Collective Communication#Which strategy uses which collective|Collective Communication]]).
- **Prefix caching.** Many requests begin with the same long text, such as a document or the instructions a service puts before every message (the system prompt). If the server keeps the KV blocks of this text, later requests skip that part of the prefill, which saves compute and makes TTFT shorter.
- **Rules for who runs when.** When memory is full, should the server pause the newest request or the longest one? Should it start new requests quickly (short TTFT) or keep the running ones fast (short TPOT)? Services often promise limits for both. Serving programs such as vLLM, SGLang and TensorRT-LLM differ most in these rules.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Take the note's 7B model on an A100, but with every sequence at 4096 tokens of context (2 GiB of cache each). What are the step time and throughput at batch 16?</summary>

2 GiB is 2.15 GB, so the cache read is $$16 \times 2.15 \approx 34.4$$ GB on top of 14 GB of weights, so the memory time is $$48.4 / 2000$$ s $$\approx 24$$ ms, while compute is only $$2 \cdot 7 \times 10^9 \cdot 16 / 312 \times 10^{12} \approx 0.7$$ ms. Throughput is $$16 / 24.2\ \text{ms} \approx 660$$ tokens/s, against about 1,750 at 512 tokens of context: at long context the cache, not the weights, sets the step time.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does going from batch 1 to batch 32 raise a decode server's throughput about 20× while each user's stream slows only from 7 to 11 ms per token?</summary>

A decode step is memory-bound: its time is mostly reading the weights, and those are read once per step whatever the batch, then used for every sequence in it. Adding sequences adds only their own cache reads and a little compute, so with 32 times as many tokens per step, the step takes only 1.6 times as long ([Why batching is nearly free in decode](#why-batching-is-nearly-free-in-decode)).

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

The new request's prefill is long and compute-bound, and run as one piece it occupies the GPU while the running sequences wait for their next decode step. Chunked prefill splits the prompt and adds one piece to each decode step, where the Tensor Cores are almost idle; large services often put prefill and decode on separate GPUs.

</details>

## Learn more

- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): latency and throughput of prefill and decode, and how batch size moves you along the roofline.
- [Efficiently Scaling Transformer Inference (Pope et al.)](https://arxiv.org/abs/2211.05102): the latency/throughput/cost trade-offs of serving large models across many chips.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on Transformer inference and serving.
- [Fast Inference from Transformers via Speculative Decoding (Leviathan et al.)](https://arxiv.org/abs/2211.17192): the same idea as in Chen et al. (Figure 4), found independently at about the same time.
- [Lilian Weng, Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/): a survey of ways to make the model itself cheaper to run: training a smaller model to copy a larger one (distillation), quantization, removing weights (pruning and sparsity) and cheaper forms of attention.
