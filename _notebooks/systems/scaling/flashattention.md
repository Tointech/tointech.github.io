---
title: FlashAttention
updated: 2027-01-02
order: 9
tags: [scaling, attention]
---
> **Why it matters.** For a sequence of $$n$$ tokens, standard attention writes $$n \times n$$ scores to the GPU's main memory (HBM) and reads them back. For long sequences these reads and writes take longer than the arithmetic, and a sequence twice as long needs four times the memory. FlashAttention computes the same result in small pieces (tiles) that stay in the fast memory on the chip (SRAM). The extra memory then grows with $$n$$ instead of $$n^2$$, and about ten times fewer bytes go through HBM. It is the default way to compute attention in modern training and inference, and one reason why long contexts are practical.

**Builds on:** [[Attention]] · [[Softmax]] · [[Numerical Stability]] · [[Memory Hierarchy and Bandwidth]] · [[Roofline Model]] · [[FLOPs and Memory of a Transformer]]<br>**Leads to:** [[KV Cache]]
{: .nb-path}

## Where standard attention spends its time
One attention head computes, for $$n$$ tokens and head size $$d$$ ([[Attention#Scaled dot-product attention|scaled dot-product attention]]),

$$
S = \frac{QK^\top}{\sqrt{d}}, \qquad P = \mathrm{softmax}(S), \qquad O = PV .
$$

The queries $$Q$$, keys $$K$$, values $$V$$ and outputs $$O$$ have shape $$n \times d$$, one row per token. The scores $$S$$ and the attention weights $$P$$ have shape $$n \times n$$, and the softmax is taken over each row. Written in PyTorch as three operations, this runs as (at least) three kernels (GPU programs). Each kernel reads its inputs from HBM and writes its result back:

1. read $$Q$$ and $$K$$, compute $$S$$, **write $$S$$** ($$n^2$$ numbers);
2. **read $$S$$**, compute the row softmax, **write $$P$$** ($$n^2$$);
3. **read $$P$$** and $$V$$, compute $$O$$, write $$O$$.

Count the bytes for $$n = 4096$$, $$d = 128$$, one head, 2 bytes per number. The four reads and writes of an $$n \times n$$ matrix (bold above) move $$4 \cdot 2n^2 = 8n^2$$ bytes, and reading $$Q, K, V$$ and writing $$O$$ adds $$4 \cdot 2nd = 8nd$$:

$$
8n^2 + 8nd = 134.2 + 4.2 \approx 138\ \text{MB}.
$$

The FLOPs are in the two matrix multiplications (matmuls), $$QK^\top$$ and $$PV$$, each $$2n^2 d$$: together $$2 \cdot 2n^2 d \approx 8.6 \times 10^9$$. An A100 does at most about 312 TFLOP/s in bf16 and reads about 2.0 TB/s from HBM. So the arithmetic takes 28 µs, but moving the bytes takes 69 µs. The arithmetic intensity is $$8.6 \times 10^9 / 1.38 \times 10^8 \approx 62$$ FLOPs per byte. The GPU needs about $$312 / 2.0 = 156$$ (the ridge point of the [[Arithmetic Intensity and the Roofline Model|Roofline Model]]) to be kept busy, so attention is **memory-bound**: it waits for memory. Almost all of the bytes, 134 of the 138 MB, belong to the $$n \times n$$ matrices, not to $$Q$$, $$K$$, $$V$$ and $$O$$. Real implementations are slower still, because dividing by $$\sqrt{d}$$, masking and dropout each read and write an $$n \times n$$ matrix once more.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"attention","size":4096}'></div>
<figcaption>Try it: the three-kernel attention above ("naive") for one head (d = 128) at sequence length 4096 lies on the slope, left of the ridge, where memory bandwidth sets the speed. Switch the operation to FlashAttention at the same length: the FLOPs are the same, but the point moves far to the right because the scores never go to HBM. Then vary the sequence length: naive attention stays on the slope at every length.</figcaption>
</figure>

The second problem is the amount of memory. For training, $$P$$ must be kept for the backward pass. With $$a$$ heads, sequence length $$s$$ (called $$n$$ above) and $$b$$ sequences, that is $$2as^2b$$ bytes per layer. For one 4096-token sequence in a 7B model with 32 heads, $$2 \cdot 32 \cdot 4096^2 \approx 1.07$$ GB per layer, or about 34 GB over its 32 layers. With dropout on the attention weights, the mask (1 byte per weight) and the weights after dropout (2 bytes) are kept too, 5 bytes instead of 2: the $$5as^2b$$ term of [[FLOPs and Memory of a Transformer#Activation memory|activation memory]], about 86 GB. An 80 GB GPU cannot hold that. As sequences get longer, the GPU runs out of memory long before the FLOPs of attention become the problem.

The solution is never to write $$S$$ or $$P$$ to HBM. Instead, one kernel does all three steps: it computes a piece of the score matrix in SRAM, uses it immediately, and throws it away. Two things make this difficult. First, the SRAM is small, so the scores must be computed in small tiles. Second, the softmax of a row needs the *whole* row (its max and its sum), but a tile holds only a part of it. Tiling, the next section, deals with the first; online softmax, after that, deals with the second.

## Tiling the computation
Cut $$Q$$ into row blocks of $$B_r$$ queries, and $$K$$, $$V$$ into blocks of $$B_c$$ keys with their values. Write $$Q_i$$ for the $$i$$-th block of $$Q$$ and $$K_j$$ for the $$j$$-th block of $$K$$. One thread block (a group of GPU threads that share SRAM) handles one $$Q$$ block:

1. load the $$Q$$ block ($$B_r \times d$$) into SRAM;
2. for each $$K/V$$ block in turn: load it ($$2 \times B_c \times d$$), compute the $$B_r \times B_c$$ tile of scores $$S_{ij} = Q_i K_j^\top / \sqrt{d}$$ in SRAM, use it to update the softmax and the output collected so far (next section), and discard it;
3. after the last $$K/V$$ block, normalize the output rows and write them to HBM, together with one number per row that the backward pass will use (the logarithm of the row's softmax sum, called the log-sum-exp).

Different $$Q$$ blocks are independent, so the 108 SMs of an A100 (its separate processors, each with its own SRAM) work on different blocks, heads and sequences in parallel. Everything a thread block holds must fit in the SRAM of one SM. Take $$d = 128$$, $$B_r = 128$$ and $$B_c = 64$$. The inputs are in bf16, 2 bytes per number; the scores and the output sums are kept in fp32, 4 bytes, so that adding many terms stays accurate: the $$Q$$ block is $$128 \cdot 128 \cdot 2 = 32$$ KB, the $$K$$ and $$V$$ blocks $$2 \cdot 64 \cdot 128 \cdot 2 = 32$$ KB, the fp32 score tile $$128 \cdot 64 \cdot 4 = 32$$ KB and the fp32 output accumulator $$128 \cdot 128 \cdot 4 = 64$$ KB: 160 KB, within the 192 KB of one SM.

<figure class="nb-fig">
<img src="/assets/img/notebook/flashattention-tiling-speedup.svg" alt="Three panels. Left: a memory pyramid with GPU SRAM at 19 TB/s and 20 MB on top, GPU HBM at 1.5 TB/s and 40 GB in the middle, and CPU DRAM at 12.8 GB/s and over 1 TB at the bottom. Middle: the tiling scheme, with blocks of K transposed and V copied to SRAM in an outer loop, blocks of Q copied in an inner loop, a block of QK transposed computed on SRAM, and the output written to HBM. Right: bar chart of attention time on GPT-2, about 17 ms for PyTorch split into matmul, dropout, softmax, mask and matmul, against about 2 ms for one fused FlashAttention kernel." width="680" loading="lazy">
<figcaption>Figure 1. FlashAttention at a glance. Left: the memory levels of an A100, with on-chip SRAM more than ten times faster than HBM but about two thousand times smaller (A100 40GB). Middle: the tiling; blocks of Q, K and V are copied into SRAM, a tile of scores is computed there, and only the output goes back to HBM (the original paper loops over K/V blocks outside and Q blocks inside; later versions swap the loops as described above). Right: attention time for the language model GPT-2 in PyTorch, where dropout, softmax and masking, which all wait for memory, take most of the time, against one kernel that does all steps and is about 7.6× faster.
<span class="nb-credit">Source: Dao et al. (2022), <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>, Fig. 1.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="flash-tiling" data-config='{"n":1024,"d":64,"block":128}'></div>
<figcaption>Try it: one attention head with N = 1024 and d = 64, computed tile by tile. Press Step to load one K/V block and fill one tile of scores for the current Q block; the N × N matrix is never written to HBM. Change the block size: with bigger blocks, K and V are read fewer times, until the tiles no longer fit in the SM’s fast memory.</figcaption>
</figure>

## Online softmax
For one query row with scores $$s_1, \dots, s_n$$ and value vectors $$v_1, \dots, v_n$$, the output of attention is the average of the values, weighted by the softmax of the scores:

$$
o = \frac{\sum_j e^{s_j - m} v_j}{\sum_j e^{s_j - m}}, \qquad m = \max_j s_j .
$$

Subtracting the max $$m$$ is the usual guard against overflow ([[Numerical Stability#Softmax without overflow|the max-shift]]). It changes nothing, because the factor $$e^{-m}$$ appears in both the numerator and the denominator. The difficulty is that $$m$$ depends on all $$n$$ scores, while the kernel sees only one block of them at a time.

**What to do when the max changes.** Suppose the scores of a row arrive in two blocks, first 1 and 2, then 3 and 0. After the first block the largest score is 2, so we have stored the sum $$e^{1-2} + e^{2-2} = 1.3679$$. Then the 3 arrives, and it turns out that we should have subtracted 3 all along: $$e^{1-3} + e^{2-3} = 0.5032$$. We do not need the old scores again to fix this. Every old term is too large by the same factor, so one multiplication corrects the whole sum: $$e^{2-3} \cdot 1.3679 = 0.5032$$.

That is **online softmax** ([[Numerical Stability#Online softmax|Numerical Stability]]). It keeps three numbers or vectors per row and corrects them when the max changes ("seen" means the scores that have arrived so far):

- $$m$$: the max of the scores seen so far;
- $$\ell = \sum_{\text{seen}} e^{s_j - m}$$: the denominator so far;
- $$\tilde o = \sum_{\text{seen}} e^{s_j - m} v_j$$: the numerator so far.

When a new block $$\mathcal{B}$$ arrives, whose largest score is $$m_{\mathcal{B}}$$, the new values (with a prime) are the corrected old ones plus the terms of the block:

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

So after the last block, $$\tilde o$$ and $$\ell$$ are exactly the numerator and denominator of the formula above, and $$o = \tilde o / \ell$$. Nothing is approximated; the only difference from standard attention is the order of floating-point additions. Since $$m' \ge m$$, the factor $$e^{m - m'}$$ is at most 1, so nothing overflows. In matrix form for a whole block, $$\sum_{j \in \mathcal{B}} e^{s_j - m'} v_j$$ is the tile of exponentiated scores times the $$V$$ block: a small matmul, which the GPU's Tensor Cores do fast.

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
- **re-reads:** there are $$n / B_r$$ blocks of $$Q$$, and each needs all of $$K$$ and $$V$$ ($$2 \cdot 2nd = 4nd$$ bytes), so $$4n^2 d / B_r$$ in total, minus the first time, already counted.

With $$B_r = 128$$ this is $$4 \cdot 4096^2 \cdot 128 / 128 \approx 67$$ MB *if every one came from HBM*. But they are repeated reads of the same $$K$$ and $$V$$, which for one head occupy only $$2 \cdot 2nd = 2.1$$ MB, so they fit in the 40 MB L2 cache, the memory on the chip that all SMs share, and most reads are served from there. In practice the traffic is close to the compulsory 4.2 MB, about 30× less than the 138 MB of the three-kernel version. The intensity rises from 62 to as much as $$8.6 \times 10^9 / 4.2 \times 10^6 \approx 2{,}000$$ FLOPs per byte, far above the 156 that the GPU needs. Memory no longer holds the arithmetic back, and it can run near the GPU's peak.

The FlashAttention paper states the general result: with SRAM for $$M$$ numbers, the tiled algorithm needs $$\Theta(n^2 d^2 / M)$$ HBM accesses against $$\Theta(nd + n^2)$$ for standard attention. ($$\Theta$$ means "grows in proportion to", leaving out constant factors.) The bound follows from the count above:

1. A $$Q$$ block holds $$B_r \times d$$ numbers and must fit in SRAM, so the largest possible $$B_r$$ is proportional to $$M / d$$.
2. Put this into the re-reads: $$n^2 d / B_r$$ becomes $$n^2 d^2 / M$$.
3. Compare with the $$n^2$$ of standard attention. The 192 KB of an SM hold about 100,000 numbers of 2 bytes. For $$d = 128$$ and $$M = 100{,}000$$, $$d^2 / M \approx 0.16$$; for $$d = 64$$ it is about 0.04. So for typical head sizes the tiled version always moves fewer bytes.

The tiled algorithm also never stores anything of size $$n^2$$ in HBM. The only extra memory is the two numbers $$m$$ and $$\ell$$ for each row, so it grows with $$n$$.

Figure 2 shows the FLOPs, the traffic and the time measured on an A100. FlashAttention does slightly more FLOPs than standard attention (it recomputes in the backward pass), yet it reads and writes about 9× fewer bytes and runs about 6× faster. (That is less than the 30× above, for two reasons. The saving $$8n^2 / 8nd$$ is about $$n/d$$, which is $$1024/64 = 16$$ here instead of $$4096/128 = 32$$. And the paper's loop order re-reads $$Q$$ and the partial outputs from HBM for every $$K/V$$ block.) Larger blocks cut the HBM traffic further, roughly in inverse proportion to the block size like the re-reads counted above, until at a block size of around 256 the runtime stops improving: memory traffic is no longer what limits the kernel.

<figure class="nb-fig">
<img src="/assets/img/notebook/flashattention-hbm-traffic.png" alt="Left: a table comparing standard attention and FlashAttention: GFLOPs 66.6 versus 75.2, HBM reads and writes 40.3 GB versus 4.4 GB, runtime 41.7 ms versus 7.3 ms. Right: a plot titled Effect of Block Size, with block size 64, 128, 256 and 512 on the x-axis; HBM accesses (green, left axis) fall from about 6.5 GB to about 1 GB, and forward runtime (blue, right axis) falls from about 8 ms to about 3 ms at block size 256 and then stays flat." width="640" loading="lazy">
<figcaption>Figure 2. Left: forward plus backward pass of attention for GPT-2 medium (sequence length 1024, head dimension 64, 16 heads, batch 64) on an A100. FlashAttention does more FLOPs but moves far fewer bytes, and the bytes set the runtime. Right: FlashAttention's forward pass for the same shape against block size. Fewer HBM accesses mean a faster kernel, up to the point where something other than memory traffic becomes the limit.
<span class="nb-credit">Source: Dao et al. (2022), <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>, Fig. 2 (left and middle panels).</span></figcaption>
</figure>

## Recomputing in the backward pass
In training, the backward pass needs the attention weights $$P$$, the $$n \times n$$ matrix that the forward pass did not store. FlashAttention computes it a second time, tile by tile. This section first shows where $$P$$ is needed, then how to recompute it with little work.

**Where the weights are needed.** Call the loss $$\mathcal{L}$$, and write $$dO = \partial \mathcal{L} / \partial O$$ for its gradient with respect to $$O$$, $$dP = \partial \mathcal{L} / \partial P$$, and so on. The backward pass receives $$dO$$ and must produce $$dQ$$, $$dK$$ and $$dV$$. It works backwards through the three steps of attention: first the product $$PV$$, then the softmax, then the scores:

$$
dV = P^\top dO , \qquad dP = dO\, V^\top ,
$$

$$
dS_{ij} = P_{ij} \big( dP_{ij} - D_i \big), \qquad D_i = \sum_j P_{ij}\, dP_{ij} ,
$$

$$
dQ = \frac{dS\, K}{\sqrt{d}} , \qquad dK = \frac{dS^\top Q}{\sqrt{d}} .
$$

Here $$i$$ is the row and $$j$$ the column. The line for $$dS$$ is the softmax Jacobian $$\partial P_{ij} / \partial S_{ik} = P_{ij} (\mathbb{1}[j = k] - P_{ik})$$ applied to each row, where $$\mathbb{1}[j = k]$$ is 1 if $$j = k$$ and 0 otherwise:

$$
dS_{ik} = \sum_j dP_{ij}\, P_{ij} (\mathbb{1}[j = k] - P_{ik}) = P_{ik}\, dP_{ik} - P_{ik} \sum_j P_{ij}\, dP_{ij} = P_{ik} (dP_{ik} - D_i) .
$$

The first two lines use $$P$$ directly, and the third uses $$dS$$, which was made from it.

**Recomputing the weights.** $$Q$$ and $$K$$ are in HBM anyway, so each tile of scores $$s_{ij}$$ (the entries of $$S$$) can be computed again. Turning a score into a weight means dividing $$e^{s_{ij}}$$ by the sum of the exponentials over the whole row. The forward pass saved that sum as one number per row, its logarithm $$L_i = m_i + \log \ell_i$$ (the log-sum-exp; $$m_i$$ is added because the max was subtracted from every score in $$\ell_i$$). Dividing by the sum is the same as subtracting $$L_i$$ in the exponent, so no running max is needed this time:

$$
P_{ij} = e^{s_{ij} - L_i} .
$$

**The sum over a row.** The term $$D_i$$ adds up a whole row, which a single tile does not contain. But it can be computed without the $$n \times n$$ matrices. The formula $$dP = dO\, V^\top$$ above says $$dP_{ij} = dO_i \cdot v_j$$, the dot product of row $$i$$ of $$dO$$ with value $$j$$. Put this in:

$$
D_i = \sum_j P_{ij}\, (dO_i \cdot v_j) = dO_i \cdot \sum_j P_{ij} v_j = dO_i \cdot o_i ,
$$

a dot product of two length-$$d$$ vectors that are both stored. So the backward pass, like the forward pass, goes through the tiles one at a time and holds only blocks of $$Q, K, V, dO$$ and per-row numbers in SRAM.

**More FLOPs, less time.** The forward pass does 2 matmuls of size $$n \times n \times d$$; a standard backward pass does 4 ($$dV$$, $$dP$$, $$dQ$$, $$dK$$); recomputing $$S$$ adds a fifth. Total attention FLOPs grow from 6 to 7 such matmuls, $$1/6 \approx 17\%$$ more. But the time was spent on memory traffic, not on FLOPs, so a few more FLOPs and far fewer bytes make it faster overall. [[Activation Checkpointing|Activation checkpointing]] has the same idea, to recompute instead of store; here it happens inside one kernel.

**Far less memory.** For the backward pass, each head now keeps one number per row instead of $$n$$. For the 7B model at 4096 tokens, the stored attention weights were 34 GB (without dropout), 1.1 GB per layer. What remains is one log-sum-exp of 4 bytes for each of 32 heads and 4096 rows: $$32 \cdot 4096 \cdot 4$$ bytes $$\approx 0.5$$ MB per layer.

## In practice
- **The same output.** The output equals standard attention up to floating-point rounding, so FlashAttention can replace the standard kernels without any change to a model. PyTorch's function `scaled_dot_product_attention` uses a kernel of this kind when the shapes and number formats allow it: FlashAttention-2 or, on datacenter GPUs of the H100 and Blackwell generations, the similar kernel in cuDNN, NVIDIA's library for neural networks. The FlashAttention kernel cannot be used if you pass a mask as `attn_mask`. So for a causal model, in which each token attends only to itself and earlier tokens, pass `is_causal=True` instead. To be sure which kernel runs, wrap the call in `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` from `torch.nn.attention`: if that kernel cannot run, PyTorch says why and stops.
- **Faster training.** The paper measures the whole training run, not only attention. GPT-2 with sequences of 1K tokens trains about 3× faster than in the HuggingFace library, and up to 1.7× faster than in Megatron-LM, a training library that NVIDIA had already optimized. Longer contexts also become possible, because the memory for attention grows only in proportion to the length.
- **Causal masks skip work.** With a causal mask, all scores above the diagonal of the $$n \times n$$ matrix are $$-\infty$$ and get weight 0. Tiles that lie entirely there are skipped, which saves about half of the FLOPs. Only the tiles on the diagonal still need the mask.
- **FLOPs are still quadratic.** FlashAttention removes the memory problem, but the $$4n^2 d$$ FLOPs remain. At very long contexts they take most of the time of a step ([[FLOPs and Memory of a Transformer#Attention FLOPs|Attention FLOPs]]). To avoid them, attention itself must change, for example so that a token attends only to some of the others.
- **Later versions** keep the algorithm and use the hardware better. FlashAttention-2 reorders the loops so that the work is divided better among thread blocks and, inside them, warps (groups of 32 threads). FlashAttention-3 is written for the H100 generation: it copies data and computes at the same time, and it can use the 8-bit format fp8 on the Tensor Cores. [FlashAttention-4](https://arxiv.org/abs/2603.05451) (2026) is rewritten for Blackwell GPUs such as the B200: their Tensor Cores are twice as fast as those of the H100, but the bandwidth of the SRAM and the units that compute the exponentials of the softmax did not grow as much, so these now limit the speed.
- **Generating text is different.** When a trained model writes text, it produces one token at a time (decoding). Only the newest token has a query, and it attends to the keys and values of all earlier tokens, which were saved in the [[KV Cache]], the subject of the next note. The scores are then one row, not an $$n \times n$$ matrix, and the time goes into reading the cache. Kernels for this case split the keys over many thread blocks. Each computes its own $$m$$, $$\ell$$ and $$\tilde o$$, and these are combined with the same correction as in online softmax.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Naive three-kernel attention runs one head with $$n = 16{,}384$$ and $$d = 128$$ in bf16 on an A100. Roughly how many bytes does it move, how long do memory and math take, and what is its intensity?</summary>

$$8n^2 + 8nd \approx 2.15 + 0.02 \approx 2.16$$ GB, about 1.1 ms at 2.0 TB/s, against $$4n^2 d \approx 1.4 \times 10^{11}$$ FLOPs, about 0.44 ms at 312 TFLOP/s. The intensity is about 64 FLOPs per byte, almost the same as the 62 at $$n = 4096$$: both FLOPs and bytes grow as $$n^2$$, so the intensity tends to $$4n^2 d / 8n^2 = d/2 = 64$$. However long the sequence, it stays below the 156 that an A100 needs.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The backward pass needs the full $$n \times n$$ matrix $$P$$ that the forward pass never stored. What does FlashAttention keep instead, and why is it enough?</summary>

One number per row, the log-sum-exp $$L_i = m_i + \log \ell_i$$. With it each weight is recomputed tile by tile as $$P_{ij} = e^{s_{ij} - L_i}$$ from $$Q$$ and $$K$$, which are in HBM anyway, and the row term of the softmax gradient is $$D_i = dO_i \cdot o_i$$, a dot product of stored vectors ([The backward pass](#recomputing-in-the-backward-pass)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague says FlashAttention is faster because it approximates attention with fewer FLOPs. What is wrong with that?</summary>

It does not approximate, and it does not do fewer FLOPs. The output is the same up to floating-point rounding, because the correction in online softmax is an exact equation. And it does more FLOPs, not fewer: in training, recomputing the scores raises attention FLOPs from 6 to 7 matmuls. It is faster because it moves far fewer bytes through HBM in a step that was memory-bound.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With head size $$d = 256$$, do the tiles $$B_r = 128$$, $$B_c = 64$$ still fit in an A100 SM's 192 KB of SRAM? If not, what would you change?</summary>

No: the $$Q$$ block is $$128 \cdot 256 \cdot 2 = 64$$ KB, the $$K$$ and $$V$$ blocks $$2 \cdot 64 \cdot 256 \cdot 2 = 64$$ KB, the fp32 score tile 32 KB and the fp32 output accumulator $$128 \cdot 256 \cdot 4 = 128$$ KB, 288 KB in all. Halving $$B_r$$ to 64 gives $$32 + 64 + 16 + 64 = 176$$ KB, which fits, at the cost of more re-reads of $$K$$ and $$V$$ ([Tiling the computation](#tiling-the-computation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model generates text for a single user, one token at a time, with the keys and values of 32k earlier tokens saved in the KV cache. Does FlashAttention speed this up in the same way as training?</summary>

Not in the same way. In decoding one new query attends to the cache, so there is no $$n \times n$$ score matrix to keep out of HBM; the cost is reading the cached keys and values once. Decoding kernels instead split the keys over many thread blocks to use all SMs and merge the partial results with the correction from online softmax ([In practice](#in-practice)).

</details>

## Learn more
- [FlashAttention paper (Dao et al.)](https://arxiv.org/abs/2205.14135): the count of memory reads and writes (IO), the tiled algorithm with online softmax (Algorithm 1), the recomputation in the backward pass, and the proof of the bound on memory accesses.
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): why memory bandwidth, not FLOPs, limits most operations, and why it helps to merge several operations into one kernel.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lectures on GPUs and kernels, where you implement a FlashAttention-style kernel yourself.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): its chapters on Transformer math and inference, for where attention cost sits relative to the matmuls.
