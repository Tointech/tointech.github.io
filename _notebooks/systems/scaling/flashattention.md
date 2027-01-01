---
title: FlashAttention
updated: 2027-01-01
order: 9
tags: [scaling, attention]
---
> **Why it matters.** Standard attention writes the full $$n \times n$$ score matrix to slow GPU memory and reads it back, so for long sequences it is limited by memory traffic, not arithmetic, and its activations grow quadratically. FlashAttention computes exactly the same result in tiles that stay in fast on-chip SRAM, cutting extra memory from $$O(n^2)$$ to $$O(n)$$ and HBM traffic by an order of magnitude. It is the default attention kernel in modern training and inference, and the reason long contexts are practical.

**Builds on:** [[Attention]] · [[Softmax]] · [[Numerical Stability]] · [[Memory Hierarchy and Bandwidth]] · [[Roofline Model]] · [[FLOPs and Memory of a Transformer]]<br>**Leads to:** [[KV Cache]]
{: .nb-path}

## Where standard attention spends its time
One attention head computes, for $$n$$ tokens and head size $$d$$ ([[Attention#Scaled dot-product attention|scaled dot-product attention]]),

$$
S = \frac{QK^\top}{\sqrt{d}}, \qquad P = \mathrm{softmax}(S), \qquad O = PV ,
$$

with $$Q, K, V, O \in \mathbb{R}^{n \times d}$$ and $$S, P \in \mathbb{R}^{n \times n}$$, the softmax taken over each row. Written in PyTorch as three operations, this runs as (at least) three kernels, and each kernel starts and ends in HBM:

1. read $$Q$$ and $$K$$, compute $$S$$, **write $$S$$** ($$n^2$$ numbers);
2. **read $$S$$**, compute the row softmax, **write $$P$$** ($$n^2$$);
3. **read $$P$$** and $$V$$, compute $$O$$, write $$O$$.

Count the bytes for $$n = 4096$$, $$d = 128$$, one head, 2 bytes per number. The four $$n \times n$$ passes move $$4 \cdot 2n^2 = 8n^2$$ bytes, and reading $$Q, K, V$$ and writing $$O$$ adds $$4 \cdot 2nd = 8nd$$:

$$
8n^2 + 8nd = 134.2 + 4.2 \approx 138\ \text{MB}.
$$

The FLOPs are the two matmuls, $$2 \cdot 2n^2 d \approx 8.6 \times 10^9$$. On an A100 (about 312 TFLOP/s bf16, about 2.0 TB/s HBM) that is 28 µs of math against 69 µs of memory traffic. The arithmetic intensity is $$8.6 \times 10^9 / 1.38 \times 10^8 \approx 62$$ FLOPs per byte, well below the ridge point of about 156: the kernel is **memory-bound** on the [[Arithmetic Intensity and the Roofline Model|Roofline Model]], and the culprit is the $$n \times n$$ matrices, not $$Q$$, $$K$$, $$V$$. Real implementations are worse still, because scaling, masking and dropout each add another pass over an $$n \times n$$ matrix.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"attention","size":4096}'></div>
<figcaption>Try it: naive attention for one head (d = 128) at sequence length 4096 sits on the bandwidth slope, left of the ridge. Switch the operation to FlashAttention at the same length: the FLOPs are identical, but the point jumps far to the right because the scores never touch HBM. Then vary the sequence length: naive attention never escapes the slope.</figcaption>
</figure>

There is a second problem, capacity. For training, $$P$$ must be kept for the backward pass. Summed over the heads, that is $$2as^2b$$ bytes per layer ($$a$$ heads, sequence length $$s$$, called $$n$$ above, batch size $$b$$); over all layers, about 34 GB for one 4096-token sequence of a 7B model. With dropout on the attention weights, the mask and the dropped-out copy are kept too: the $$5as^2b$$ term of [[FLOPs and Memory of a Transformer#Activation memory|activation memory]], about 86 GB. Quadratic memory, not quadratic FLOPs, is what first limits context length.

The fix is to never write $$S$$ or $$P$$ to HBM at all: fuse the three steps into one kernel that keeps each piece of the score matrix in on-chip SRAM, uses it immediately, and throws it away. Two obstacles stand in the way. The scores must be computed in tiles small enough for SRAM, and the softmax of a row needs the *whole* row (its max and its sum) before any output can be formed. Online softmax removes the second obstacle.

## Tiling the computation
Cut $$Q$$ into row blocks of $$B_r$$ queries, and $$K$$, $$V$$ into blocks of $$B_c$$ keys. One thread block handles one $$Q$$ block:

1. load the $$Q$$ block ($$B_r \times d$$) into SRAM;
2. for each $$K/V$$ block in turn: load it ($$2 \times B_c \times d$$), compute the $$B_r \times B_c$$ tile of scores $$S_{ij} = Q_i K_j^\top / \sqrt{d}$$ in SRAM, fold it into the running softmax and output (next section), discard it;
3. after the last $$K/V$$ block, normalize the output rows and write them to HBM, together with one number per row (the log-sum-exp, used by the backward pass).

Different $$Q$$ blocks are independent, so the 108 SMs of an A100 work on different blocks, heads and sequences in parallel. The sizes must fit in SRAM. For $$d = 128$$ with $$B_r = 128$$ and $$B_c = 64$$, in bytes: the $$Q$$ block is $$128 \cdot 128 \cdot 2 = 32$$ KB, the $$K$$ and $$V$$ blocks $$2 \cdot 64 \cdot 128 \cdot 2 = 32$$ KB, the fp32 score tile $$128 \cdot 64 \cdot 4 = 32$$ KB and the fp32 output accumulator $$128 \cdot 128 \cdot 4 = 64$$ KB: 160 KB, within the 192 KB of one SM.

<figure class="nb-fig">
<img src="/assets/img/notebook/flashattention-tiling-speedup.svg" alt="Three panels. Left: a memory pyramid with GPU SRAM at 19 TB/s and 20 MB on top, GPU HBM at 1.5 TB/s and 40 GB in the middle, and CPU DRAM at 12.8 GB/s and over 1 TB at the bottom. Middle: the tiling scheme, with blocks of K transposed and V copied to SRAM in an outer loop, blocks of Q copied in an inner loop, a block of QK transposed computed on SRAM, and the output written to HBM. Right: bar chart of attention time on GPT-2, about 17 ms for PyTorch split into matmul, dropout, softmax, mask and matmul, against about 2 ms for one fused FlashAttention kernel." width="680" loading="lazy">
<figcaption>Figure 1. FlashAttention at a glance. Left: the memory levels of an A100, with on-chip SRAM more than ten times faster than HBM but about two thousand times smaller (A100 40GB). Middle: the tiling; blocks of Q, K and V are copied into SRAM, a tile of scores is computed there, and only the output goes back to HBM (the original paper loops over K/V blocks outside and Q blocks inside; later versions swap the loops as described above). Right: attention time for GPT-2 in PyTorch, where dropout, softmax and masking, all memory-bound, take most of the time, against one fused kernel that is about 7.6× faster.
<span class="nb-credit">Source: Dao et al. (2022), <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>, Fig. 1.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="flash-tiling" data-config='{"n":1024,"d":64,"block":128}'></div>
<figcaption>Try it: one attention head with N = 1024 and d = 64, computed tile by tile. Press Step to load one K/V block and fill one tile of scores for the current Q block; the N × N matrix is never written to HBM. Change the block size: bigger blocks cut the K/V re-reads, until the tiles no longer fit in the SM’s fast memory.</figcaption>
</figure>

## Online softmax
For one query row with scores $$s_1, \dots, s_n$$ and value vectors $$v_1, \dots, v_n$$, attention wants

$$
o = \frac{\sum_j e^{s_j - m} v_j}{\sum_j e^{s_j - m}}, \qquad m = \max_j s_j ,
$$

where subtracting the max is the usual guard against overflow ([[Numerical Stability#Softmax without overflow|the max-shift]]) and changes nothing, because it cancels between numerator and denominator. The trouble is that $$m$$ depends on all $$n$$ scores, and the tiles arrive one block at a time.

**What to do when the max changes.** Suppose the scores of a row arrive in two blocks, first 1 and 2, then 3 and 0. After the first block the largest score is 2, so we have stored the sum $$e^{1-2} + e^{2-2} = 1.3679$$. Then the 3 arrives, and it turns out that we should have subtracted 3 all along: $$e^{1-3} + e^{2-3} = 0.5032$$. We do not need the old scores again to fix this. Every old term is too large by the same factor, so one multiplication corrects the whole sum: $$e^{2-3} \cdot 1.3679 = 0.5032$$.

That is **online softmax** ([[Numerical Stability#Online softmax|Numerical Stability]]). It keeps three running quantities per row and fixes them up when the max changes:

- $$m$$: the max of the scores seen so far;
- $$\ell = \sum_{\text{seen}} e^{s_j - m}$$: the shifted denominator so far;
- $$\tilde o = \sum_{\text{seen}} e^{s_j - m} v_j$$: the shifted, unnormalized numerator so far.

When a new block $$\mathcal{B}$$ arrives with block max $$m_{\mathcal{B}}$$:

$$
m' = \max(m, m_{\mathcal{B}}) ,
$$

$$
\ell' = e^{m - m'}\, \ell + \sum_{j \in \mathcal{B}} e^{s_j - m'} ,
$$

$$
\tilde o' = e^{m - m'}\, \tilde o + \sum_{j \in \mathcal{B}} e^{s_j - m'} v_j .
$$

**Why the correction is exact.** Every old term was computed relative to the old max. Multiplying it by $$e^{m - m'}$$ moves it to the new max:

$$
e^{m - m'} \sum_{\text{seen}} e^{s_j - m} v_j = \sum_{\text{seen}} e^{s_j - m + m - m'} v_j = \sum_{\text{seen}} e^{s_j - m'} v_j .
$$

So after the last block, $$\tilde o$$ and $$\ell$$ are exactly the numerator and denominator of the formula above, and $$o = \tilde o / \ell$$. Nothing is approximated; the only difference from standard attention is the order of floating-point additions. Since $$m' \ge m$$, the factor $$e^{m - m'}$$ is at most 1, so nothing overflows. In matrix form for a whole block, $$\sum_{j \in \mathcal{B}} e^{s_j - m'} v_j$$ is the tile of exponentiated scores times the $$V$$ block: a small matmul on the Tensor Cores.

### One row in two blocks, by hand
Take one query with scores $$s = (1, 2 \mid 3, 0)$$ against four keys, scalar values $$v = (10, 20 \mid 30, 40)$$, in two blocks of two.

**Block 1** (scores 1, 2):

$$
m = 2, \qquad \ell = e^{-1} + e^{0} = 1.3679, \qquad \tilde o = 10\, e^{-1} + 20 = 23.679 .
$$

If we stopped here, $$\tilde o / \ell = 17.31$$ would be attention over the first two keys only.

**Block 2** (scores 3, 0): the new max is $$m' = 3$$, so the correction factor is $$e^{2 - 3} = 0.3679$$:

$$
\ell' = 0.3679 \cdot 1.3679 + e^{0} + e^{-3} = 0.5032 + 1 + 0.0498 = 1.5530 ,
$$

$$
\tilde o' = 0.3679 \cdot 23.679 + 30 \cdot e^{0} + 40\, e^{-3} = 8.711 + 30 + 1.991 = 40.702 .
$$

**Result:** $$o = 40.702 / 1.5530 = 26.209$$. The ordinary softmax of all four scores gives weights $$(0.087, 0.237, 0.644, 0.032)$$ and $$0.087 \cdot 10 + 0.237 \cdot 20 + 0.644 \cdot 30 + 0.032 \cdot 40 = 26.209$$: the same number.

## How much traffic is left
Count HBM bytes for the tiled kernel, for one head in bf16:

- **compulsory:** read $$Q$$, $$K$$, $$V$$ once and write $$O$$ once: $$8nd$$ bytes, 4.2 MB for $$n = 4096$$, $$d = 128$$;
- **re-reads:** each of the $$n / B_r$$ $$Q$$ blocks streams all of $$K$$ and $$V$$ ($$4nd$$ bytes), so $$4n^2 d / B_r$$ in total, minus the first pass already counted.

With $$B_r = 128$$ the re-reads are $$4 \cdot 4096^2 \cdot 128 / 128 \approx 67$$ MB *if every one came from HBM*. But they are repeated reads of the same $$K$$ and $$V$$, which for one head occupy only $$2 \cdot 2nd = 2.1$$ MB, and the 40 MB L2 cache catches most of them. In practice the traffic is close to the compulsory 4.2 MB, about 30× less than the 138 MB of the naive version, and the intensity rises from 62 to well above the ridge point. The same FLOPs now run near the compute roof.

The FlashAttention paper states the general result: with SRAM of size $$M$$, the tiled algorithm needs $$\Theta(n^2 d^2 / M)$$ HBM accesses against $$\Theta(nd + n^2)$$ for standard attention. ($$\Theta$$ means "grows in proportion to", leaving out constant factors.) The bound follows from the count above:

1. A $$Q$$ block holds $$B_r \times d$$ numbers and must fit in SRAM, so the largest possible $$B_r$$ is proportional to $$M / d$$.
2. Put this into the re-reads: $$n^2 d / B_r$$ becomes $$n^2 d^2 / M$$.
3. Compare with the $$n^2$$ of standard attention. For $$d = 128$$ and $$M$$ around 100,000, $$d^2 / M \approx 0.16$$; for $$d = 64$$ it is about 0.04. So for typical head sizes the tiled version always moves fewer bytes.

It also never stores anything of size $$n^2$$. The extra memory is just $$m$$ and $$\ell$$ per row: $$O(n)$$.

Figure 2 shows both effects measured on an A100. FlashAttention does slightly more FLOPs than standard attention (it recomputes in the backward pass), yet it reads and writes about 9× fewer bytes and runs about 6× faster. (That is less than the 30× above, because $$n/d$$ is 16 here instead of 32 and because the paper's loop order re-reads $$Q$$ and the partial outputs from HBM for every $$K/V$$ block.) Larger blocks cut the HBM traffic further, roughly in inverse proportion to the block size like the re-reads counted above, until at a block size of around 256 the runtime stops improving: memory traffic is no longer what limits the kernel.

<figure class="nb-fig">
<img src="/assets/img/notebook/flashattention-hbm-traffic.png" alt="Left: a table comparing standard attention and FlashAttention: GFLOPs 66.6 versus 75.2, HBM reads and writes 40.3 GB versus 4.4 GB, runtime 41.7 ms versus 7.3 ms. Right: a plot titled Effect of Block Size, with block size 64, 128, 256 and 512 on the x-axis; HBM accesses (green, left axis) fall from about 6.5 GB to about 1 GB, and forward runtime (blue, right axis) falls from about 8 ms to about 3 ms at block size 256 and then stays flat." width="640" loading="lazy">
<figcaption>Figure 2. Left: forward plus backward pass of attention for GPT-2 medium (sequence length 1024, head dimension 64, 16 heads, batch 64) on an A100. FlashAttention does more FLOPs but moves far fewer bytes, and the bytes set the runtime. Right: FlashAttention's forward pass for the same shape against block size. Fewer HBM accesses mean a faster kernel, up to the point where something other than memory traffic becomes the limit.
<span class="nb-credit">Source: Dao et al. (2022), <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>, Fig. 2 (left and middle panels).</span></figcaption>
</figure>

## Recomputing in the backward pass
In training, the backward pass needs the attention weights $$P$$, the $$n \times n$$ matrix that the forward pass refused to store. FlashAttention computes it a second time, tile by tile. This section first shows where $$P$$ is needed, then how to recompute it cheaply.

**Where the weights are needed.** The backward pass receives $$dO = \partial L / \partial O$$ and must produce the gradients with respect to $$Q$$, $$K$$ and $$V$$. The other names follow the same pattern: $$dP = \partial L / \partial P$$, and so on. It works backwards through the three steps of attention: first the product $$PV$$, then the softmax, then the scores:

$$
dV = P^\top dO , \qquad dP = dO\, V^\top ,
$$

$$
dS_{ij} = P_{ij} \big( dP_{ij} - D_i \big), \qquad D_i = \sum_j P_{ij}\, dP_{ij} ,
$$

$$
dQ = \frac{dS\, K}{\sqrt{d}} , \qquad dK = \frac{dS^\top Q}{\sqrt{d}} .
$$

The $$dS$$ line is the softmax Jacobian $$\partial P_{ij} / \partial S_{ik} = P_{ij} (\mathbb{1}[j = k] - P_{ik})$$ applied to each row:

$$
dS_{ik} = \sum_j dP_{ij}\, P_{ij} (\mathbb{1}[j = k] - P_{ik}) = P_{ik}\, dP_{ik} - P_{ik} \sum_j P_{ij}\, dP_{ij} = P_{ik} (dP_{ik} - D_i) .
$$

The first two lines use $$P$$ directly, and the third uses $$dS$$, which was made from it.

**Recomputing the weights.** $$Q$$ and $$K$$ are in HBM anyway, so each tile of scores $$s_{ij}$$ can be computed again. Turning a score into a weight means dividing $$e^{s_{ij}}$$ by the sum of the exponentials over the whole row. The forward pass saved that sum as one number per row, its logarithm $$L_i = m_i + \log \ell_i$$ (the log-sum-exp). Dividing by the sum is the same as subtracting $$L_i$$ in the exponent, so no running max is needed this time:

$$
P_{ij} = e^{s_{ij} - L_i} .
$$

**The sum over a row.** The term $$D_i$$ adds up a whole row, which a single tile does not contain. It has a cheap form that avoids the $$n \times n$$ matrices. Substitute $$dP_{ij} = dO_i \cdot v_j$$:

$$
D_i = \sum_j P_{ij}\, (dO_i \cdot v_j) = dO_i \cdot \sum_j P_{ij} v_j = dO_i \cdot o_i ,
$$

a dot product of two length-$$d$$ vectors that are both stored. So the backward pass, like the forward, streams over tiles, holding only blocks of $$Q, K, V, dO$$ and per-row numbers in SRAM.

**More FLOPs, less time.** The forward pass does 2 matmuls of size $$n \times n \times d$$; a standard backward pass does 4 ($$dV$$, $$dP$$, $$dQ$$, $$dK$$); recomputing $$S$$ adds a fifth. Total attention FLOPs grow from 6 to 7 such matmuls, about 17%. But the step was memory-bound, so trading a few FLOPs for many bytes makes it faster overall. This is the same logic as [[Activation Checkpointing|activation checkpointing]], applied inside one kernel.

**Far less memory.** Activation memory per layer drops from $$O(n^2)$$ per head to $$O(n)$$. For the 7B model at 4096 tokens, the 34 GB of stored scores (without dropout), 1.1 GB per layer, become $$32 \cdot 4096 \cdot 4$$ bytes $$\approx 0.5$$ MB of log-sum-exps per layer.

## In practice
- **Exact, and a drop-in.** The output equals standard attention up to floating-point rounding, so FlashAttention replaced the standard kernel without any change to models. PyTorch's `scaled_dot_product_attention` picks a fused kernel of this kind when shapes and dtypes allow: FlashAttention-2 or, on H100-class and Blackwell datacenter GPUs, the similar kernel in NVIDIA's cuDNN. An explicit `attn_mask` rules the FlashAttention kernel out, so for a causal model pass `is_causal=True` instead of a mask. To be sure which kernel runs, wrap the call in `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` from `torch.nn.attention`: if that kernel cannot run, PyTorch says why and stops.
- **Faster training.** The paper reports end-to-end speedups, for example about 3× for GPT-2 at sequence length 1K over the HuggingFace version and up to 1.7× over the already optimized Megatron-LM, and longer feasible contexts because memory is linear.
- **Causal masks skip work.** With a causal mask, tiles entirely above the diagonal are all $$-\infty$$ and are skipped, about halving the FLOPs; only diagonal tiles need explicit masking.
- **FLOPs are still quadratic.** FlashAttention removes the memory problem, not the $$O(n^2 d)$$ compute. At very long contexts the attention matmuls dominate the step ([[FLOPs and Memory of a Transformer#Attention FLOPs|Attention FLOPs]]), and approaches that change the attention pattern itself are needed.
- **Later versions** keep the algorithm and improve the mapping to hardware. FlashAttention-2 reorganizes the loops for better parallelism across thread blocks and warps. FlashAttention-3 exploits the asynchronous units and fp8 Tensor Cores of H100-class GPUs. [FlashAttention-4](https://arxiv.org/abs/2603.05451) (2026) is rewritten for Blackwell GPUs such as the B200: their Tensor Cores are twice as fast, but shared-memory bandwidth and the units that compute the softmax exponentials did not keep up, so those became the new bottlenecks.
- **Decoding is different.** At inference, one new query attends to a long [[KV Cache]]. There is no $$n \times n$$ matrix to avoid; the cost is reading the cache, and kernels for this case split the keys over many thread blocks and combine the partial results with the same rescaling rule as online softmax.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Naive three-kernel attention runs one head with $$n = 16{,}384$$ and $$d = 128$$ in bf16 on an A100. Roughly how many bytes does it move, how long do memory and math take, and what is its intensity?</summary>

$$8n^2 + 8nd \approx 2.15 + 0.02 \approx 2.16$$ GB, about 1.1 ms at 2.0 TB/s, against $$4n^2 d \approx 1.4 \times 10^{11}$$ FLOPs, about 0.44 ms at 312 TFLOP/s. The intensity is about 64 FLOPs per byte, almost the same as the 62 at $$n = 4096$$: both FLOPs and bytes grow as $$n^2$$, so it tends to $$d/2$$ and a longer sequence never lifts naive attention past the ridge.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The backward pass needs the full $$n \times n$$ matrix $$P$$ that the forward pass never stored. What does FlashAttention keep instead, and why is it enough?</summary>

One number per row, the log-sum-exp $$L_i = m_i + \log \ell_i$$. With it each weight is recomputed tile by tile as $$P_{ij} = e^{s_{ij} - L_i}$$ from $$Q$$ and $$K$$, which are in HBM anyway, and the row term of the softmax gradient is $$D_i = dO_i \cdot o_i$$, a dot product of stored vectors ([The backward pass](#recomputing-in-the-backward-pass)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague says FlashAttention is faster because it approximates attention with fewer FLOPs. What is wrong with that?</summary>

Both halves. The output is exact up to the order of floating-point additions, because the online-softmax rescaling is an identity, not an approximation. And it does more FLOPs, not fewer: in training, recomputing the scores raises attention FLOPs from 6 to 7 matmuls. It is faster because it moves far fewer bytes through HBM in a step that was memory-bound.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With head size $$d = 256$$, do the tiles $$B_r = 128$$, $$B_c = 64$$ still fit in an A100 SM's 192 KB of SRAM? If not, what would you change?</summary>

No: the $$Q$$ block is $$128 \cdot 256 \cdot 2 = 64$$ KB, the $$K$$ and $$V$$ blocks $$2 \cdot 64 \cdot 256 \cdot 2 = 64$$ KB, the fp32 score tile 32 KB and the fp32 output accumulator $$128 \cdot 256 \cdot 4 = 128$$ KB, 288 KB in all. Halving $$B_r$$ to 64 gives $$32 + 64 + 16 + 64 = 176$$ KB, which fits, at the cost of more re-reads of $$K$$ and $$V$$ ([Tiling the computation](#tiling-the-computation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Does FlashAttention speed up batch-1 decoding over a 32k-token KV cache in the same way it speeds up training?</summary>

Not in the same way. In decoding one new query attends to the cache, so there is no $$n \times n$$ score matrix to keep out of HBM; the cost is reading the cached keys and values once. Decoding kernels instead split the keys over many thread blocks to use all SMs and merge the partial results with the online-softmax rescaling ([In practice](#in-practice)).

</details>

## Learn more
- [FlashAttention paper (Dao et al.)](https://arxiv.org/abs/2205.14135): the IO-aware analysis, the tiled algorithm with online softmax (Algorithm 1), the recomputation in the backward pass, and the IO complexity theorem.
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): why memory bandwidth, not FLOPs, limits most operations, and why kernel fusion helps.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lectures on GPUs and kernels, where you implement a FlashAttention-style kernel yourself.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): its chapters on Transformer math and inference, for where attention cost sits relative to the matmuls.
