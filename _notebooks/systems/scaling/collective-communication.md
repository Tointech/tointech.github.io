---
title: Collective Communication
updated: 2027-01-02
order: 4
tags: [scaling, distributed]
aliases: [All-Reduce, NCCL]
---
> **Why it matters.** As soon as a model trains or serves on more than one GPU, the GPUs must exchange gradients, activations or weight shards at every step. Four standard group operations, explained below (all-reduce, all-gather, reduce-scatter, all-to-all), cover almost all of it. How long each takes can be estimated from two numbers of the connection, its start-up time and its bandwidth. The estimate tells you whether a setup with several GPUs will be limited by compute or by the wires between the GPUs, and which GPUs should sit in the same server.

**Builds on:** [[Memory Hierarchy and Bandwidth]] · [[NVLink, PCIe and Interconnects]]<br>**Leads to:** [[Data Parallelism]] · [[ZeRO and FSDP]] · [[Tensor and Pipeline Parallelism]] · [[Inference Serving]]
{: .nb-path}

## Eight GPUs, one gradient
In [[Data Parallelism|data-parallel]] training, each of $$p$$ GPUs has a full copy of the model and computes the gradient on its own part of the batch. Let $$g_k$$ be the gradient vector of GPU $$k$$, and $$N$$ its size in bytes. To make the same update everywhere, every GPU needs the average of all gradients, that is, the sum $$\sum_k g_k$$ divided by $$p$$. How should they get the sum?

The obvious plan: everyone sends their gradient to GPU 0, GPU 0 adds them up and sends the sum back. GPU 0 then receives $$(p-1)N$$ bytes and sends $$(p-1)N$$ bytes, while the other GPUs sit idle. A model with 7 billion parameters has a gradient of 7 billion numbers, 2 bytes each in bf16, so $$N = 14$$ GB. On 8 GPUs, GPU 0 alone must receive $$7 \times 14 = 98$$ GB. Its link is the bottleneck, and the time grows linearly with $$p$$.

In a better plan, all GPUs send and receive at the same time, and no GPU handles all the data. Each GPU then sends at most $$2N$$ bytes, here less than 28 GB, *whatever* $$p$$ is. This plan is called the ring all-reduce. NVIDIA's library **NCCL** implements it and related ones, and `torch.distributed`, the part of PyTorch for training on several GPUs, calls NCCL.

## The primitives
**Collectives** are operations that all $$p$$ GPUs call together. In this setting a GPU is often called a *rank*, and its number is its rank, here 0 to $$p - 1$$. In the table, $$x_k$$ is the data that rank $$k$$ holds in its memory (its buffer), for example its gradient. When a buffer is cut into $$p$$ equal chunks of $$N/p$$ bytes, $$c_{k,j}$$ is the chunk that rank $$k$$ holds for rank $$j$$.

| collective | before | after |
|---|---|---|
| broadcast | rank 0 has $$x$$ | every rank has $$x$$ |
| reduce | rank $$k$$ has $$x_k$$ | rank 0 has $$\sum_k x_k$$ |
| all-reduce | rank $$k$$ has $$x_k$$ | every rank has $$\sum_k x_k$$ |
| reduce-scatter | rank $$k$$ has $$x_k$$ | rank $$k$$ has chunk $$k$$ of $$\sum_j x_j$$ |
| all-gather | rank $$k$$ has chunk $$k$$ | every rank has all $$p$$ chunks |
| all-to-all | rank $$k$$ has chunks $$c_{k,0}, \dots, c_{k,p-1}$$ | rank $$j$$ has $$c_{0,j}, \dots, c_{p-1,j}$$ |

"Reduce" means combining the values of all ranks into one, entry by entry. Usually they are added, but the maximum or minimum works too. In an all-to-all, every rank sends a different chunk to every other rank. If you write the chunks as a table with one row per sender, rank $$k$$ starts with row $$k$$ and ends with column $$k$$, so the table is transposed. Mixture-of-experts models need this operation: their layers contain many small networks (experts) spread over the GPUs, and each token must travel to the GPU that holds its expert and back.

<figure class="nb-fig">
<img src="/assets/img/notebook/collective-communication-primitives.png" alt="Three diagrams on GPUs 0, 1 and 2. AllGather: each GPU starts with one coloured block and ends with all three. ReduceScatter: each GPU starts with chunks 1, 2, 3, they pass through a reduction box, and GPU k ends with the reduced chunk k. AllToAll: each GPU starts with chunks 1, 2, 3 and GPU k ends with chunk k from every GPU." width="600" loading="lazy">
<figcaption>Figure 1. Three of the primitives on 3 GPUs. All-gather: each rank contributes one chunk and every rank ends with all of them. Reduce-scatter: chunk k of every rank is reduced, and only rank k keeps the result. All-to-all: rank k receives chunk k from every rank, a transpose with no arithmetic.
<span class="nb-credit">Source: Austin et al. (2025), <a href="https://jax-ml.github.io/scaling-book/sharding/">How to Scale Your Model</a>, "Sharded Matrices and How to Multiply Them". MIT.</span></figcaption>
</figure>

Two of these are halves of a third:

$$
\text{all-reduce} = \text{reduce-scatter} + \text{all-gather} .
$$

After the reduce-scatter, rank $$k$$ owns the finished sum of chunk $$k$$; the all-gather hands every finished chunk to everyone. The fast all-reduce of the next section works in these two halves. The split is also useful on its own: the two halves need not follow each other directly. The training method ZeRO, two notes from now, puts the optimizer step between them and pays no extra communication ([[Data Parallelism#ZeRO|ZeRO]]).

## The ring all-reduce
Arrange the $$p$$ GPUs in a ring, $$0 \to 1 \to \dots \to p-1 \to 0$$, each sending only to its right-hand neighbour.

**Three GPUs by hand.** Each GPU holds three chunks a, b, c, here just one number each, and every GPU needs the three sums 111, 222 and 333. In step 1, GPU 0 sends its a, GPU 1 its b and GPU 2 its c. The receiver adds what arrives to its own copy. GPU 1, for example, receives a = 1, adds it to its own 10 and now has 11. In step 2 each GPU passes on the chunk it has just added to, so GPU 1 sends the 11 to GPU 2:

| | start (a, b, c) | after step 1 | after step 2 |
|---|---|---|---|
| GPU 0 | 1, 2, 3 | 1, 2, 303 | 1, **222**, 303 |
| GPU 1 | 10, 20, 30 | 11, 20, 30 | 11, 20, **333** |
| GPU 2 | 100, 200, 300 | 100, 220, 300 | **111**, 220, 300 |

After two steps each GPU owns one complete sum (bold), which is a reduce-scatter. Two more steps pass the bold numbers around the ring, and then every GPU has all three. All three links were busy in every step.

**Reduce-scatter in $$p - 1$$ steps.** The same works for any $$p$$. A chunk travelling around the ring picks up one more GPU's contribution at each hop. After $$p - 1$$ hops it has visited every GPU, so its sum is complete. In symbols, number the chunks 0 to $$p - 1$$ and let "mod $$p$$" mean that counting starts again at 0 after $$p - 1$$. At step $$s = 0, 1, \dots, p-2$$, GPU $$i$$ sends chunk $$(i - s) \bmod p$$ of its current buffer to GPU $$i+1$$, which adds it into its own copy of that chunk. At the end, GPU $$i$$ holds the complete sum of chunk $$(i + 1) \bmod p$$. In the example above, GPU 0 holds chunk 1, which is b.

**All-gather in $$p - 1$$ more steps.** Now each finished chunk is passed around the ring once more, this time copied instead of added, until every GPU has all of them.

<figure class="nb-fig">
<svg viewBox="0 0 640 210" width="640" role="img" aria-label="Ring all-reduce on 4 GPUs: reduce-scatter then all-gather, shown as how many GPUs contributions each chunk holds">
<text class="tb" x="60" y="18" font-size="12">reduce-scatter</text>
<text class="ts" x="60" y="32">after step 1</text>
<text class="ts tc" x="74.0" y="42">a</text>
<text class="ts tc" x="102.0" y="42">b</text>
<text class="ts tc" x="130.0" y="42">c</text>
<text class="ts tc" x="158.0" y="42">d</text>
<text class="ts" x="10" y="63">GPU 0</text>
<rect class="f1" fill-opacity="0.35" x="60" y="46" width="26" height="24"/>
<text class="ts tc" x="73.0" y="62">1</text>
<rect class="f1" fill-opacity="0.35" x="88" y="46" width="26" height="24"/>
<text class="ts tc" x="101.0" y="62">1</text>
<rect class="f1" fill-opacity="0.35" x="116" y="46" width="26" height="24"/>
<text class="ts tc" x="129.0" y="62">1</text>
<rect class="f1" fill-opacity="0.55" x="144" y="46" width="26" height="24"/>
<text class="ts tc" x="157.0" y="62">2</text>
<text class="ts" x="10" y="89">GPU 1</text>
<rect class="f1" fill-opacity="0.55" x="60" y="72" width="26" height="24"/>
<text class="ts tc" x="73.0" y="88">2</text>
<rect class="f1" fill-opacity="0.35" x="88" y="72" width="26" height="24"/>
<text class="ts tc" x="101.0" y="88">1</text>
<rect class="f1" fill-opacity="0.35" x="116" y="72" width="26" height="24"/>
<text class="ts tc" x="129.0" y="88">1</text>
<rect class="f1" fill-opacity="0.35" x="144" y="72" width="26" height="24"/>
<text class="ts tc" x="157.0" y="88">1</text>
<text class="ts" x="10" y="115">GPU 2</text>
<rect class="f1" fill-opacity="0.35" x="60" y="98" width="26" height="24"/>
<text class="ts tc" x="73.0" y="114">1</text>
<rect class="f1" fill-opacity="0.55" x="88" y="98" width="26" height="24"/>
<text class="ts tc" x="101.0" y="114">2</text>
<rect class="f1" fill-opacity="0.35" x="116" y="98" width="26" height="24"/>
<text class="ts tc" x="129.0" y="114">1</text>
<rect class="f1" fill-opacity="0.35" x="144" y="98" width="26" height="24"/>
<text class="ts tc" x="157.0" y="114">1</text>
<text class="ts" x="10" y="141">GPU 3</text>
<rect class="f1" fill-opacity="0.35" x="60" y="124" width="26" height="24"/>
<text class="ts tc" x="73.0" y="140">1</text>
<rect class="f1" fill-opacity="0.35" x="88" y="124" width="26" height="24"/>
<text class="ts tc" x="101.0" y="140">1</text>
<rect class="f1" fill-opacity="0.55" x="116" y="124" width="26" height="24"/>
<text class="ts tc" x="129.0" y="140">2</text>
<rect class="f1" fill-opacity="0.35" x="144" y="124" width="26" height="24"/>
<text class="ts tc" x="157.0" y="140">1</text>
<text class="t tc" x="212" y="102">→</text>
<text class="tb" x="260" y="18" font-size="12">reduce-scatter, 3 steps</text>
<text class="ts" x="260" y="32">one full chunk each</text>
<text class="ts tc" x="274.0" y="42">a</text>
<text class="ts tc" x="302.0" y="42">b</text>
<text class="ts tc" x="330.0" y="42">c</text>
<text class="ts tc" x="358.0" y="42">d</text>
<rect class="f1" fill-opacity="0.35" x="260" y="46" width="26" height="24"/>
<text class="ts tc" x="273.0" y="62">1</text>
<rect class="f3" fill-opacity="0.85" x="288" y="46" width="26" height="24"/>
<text class="ts tc" x="301.0" y="62">4</text>
<rect class="f1" fill-opacity="0.75" x="316" y="46" width="26" height="24"/>
<text class="ts tc" x="329.0" y="62">3</text>
<rect class="f1" fill-opacity="0.55" x="344" y="46" width="26" height="24"/>
<text class="ts tc" x="357.0" y="62">2</text>
<rect class="f1" fill-opacity="0.55" x="260" y="72" width="26" height="24"/>
<text class="ts tc" x="273.0" y="88">2</text>
<rect class="f1" fill-opacity="0.35" x="288" y="72" width="26" height="24"/>
<text class="ts tc" x="301.0" y="88">1</text>
<rect class="f3" fill-opacity="0.85" x="316" y="72" width="26" height="24"/>
<text class="ts tc" x="329.0" y="88">4</text>
<rect class="f1" fill-opacity="0.75" x="344" y="72" width="26" height="24"/>
<text class="ts tc" x="357.0" y="88">3</text>
<rect class="f1" fill-opacity="0.75" x="260" y="98" width="26" height="24"/>
<text class="ts tc" x="273.0" y="114">3</text>
<rect class="f1" fill-opacity="0.55" x="288" y="98" width="26" height="24"/>
<text class="ts tc" x="301.0" y="114">2</text>
<rect class="f1" fill-opacity="0.35" x="316" y="98" width="26" height="24"/>
<text class="ts tc" x="329.0" y="114">1</text>
<rect class="f3" fill-opacity="0.85" x="344" y="98" width="26" height="24"/>
<text class="ts tc" x="357.0" y="114">4</text>
<rect class="f3" fill-opacity="0.85" x="260" y="124" width="26" height="24"/>
<text class="ts tc" x="273.0" y="140">4</text>
<rect class="f1" fill-opacity="0.75" x="288" y="124" width="26" height="24"/>
<text class="ts tc" x="301.0" y="140">3</text>
<rect class="f1" fill-opacity="0.55" x="316" y="124" width="26" height="24"/>
<text class="ts tc" x="329.0" y="140">2</text>
<rect class="f1" fill-opacity="0.35" x="344" y="124" width="26" height="24"/>
<text class="ts tc" x="357.0" y="140">1</text>
<text class="t tc" x="412" y="102">→</text>
<text class="tb" x="460" y="18" font-size="12">all-gather, 3 steps</text>
<text class="ts" x="460" y="32">all-reduce done</text>
<text class="ts tc" x="474.0" y="42">a</text>
<text class="ts tc" x="502.0" y="42">b</text>
<text class="ts tc" x="530.0" y="42">c</text>
<text class="ts tc" x="558.0" y="42">d</text>
<rect class="f3" fill-opacity="0.85" x="460" y="46" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="488" y="46" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="516" y="46" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="544" y="46" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="460" y="72" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="488" y="72" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="516" y="72" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="544" y="72" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="460" y="98" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="488" y="98" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="516" y="98" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="544" y="98" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="460" y="124" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="488" y="124" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="516" y="124" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="544" y="124" width="26" height="24"/>
<text class="ts" x="10" y="176">number = how many GPUs’ values are summed in that chunk (green = all 4)</text>
<text class="ts" x="10" y="194">each step, every GPU sends one chunk (N/4 bytes) to its right-hand neighbour in the ring 0 → 1 → 2 → 3 → 0</text>
</svg>
<figcaption>Figure 2. Ring all-reduce on 4 GPUs with the buffer cut into chunks a–d. Each cell counts how many GPUs' values are summed in that GPU's copy of the chunk. After one reduce-scatter step, four chunks hold two contributions; after three steps each GPU owns one complete sum (green), e.g. GPU 0 owns b; three all-gather steps then copy the complete chunks to everyone.</figcaption>
</figure>

### Counting the bytes
In each of the $$2(p-1)$$ steps every GPU sends one chunk of $$N/p$$ bytes and receives one. So each GPU sends

$$
2(p - 1) \cdot \frac{N}{p} = 2 \, \frac{p - 1}{p} \, N
$$

bytes, and receives the same. For $$p = 2$$ that is $$N$$; for $$p = 8$$, $$1.75N$$; for $$p = 1024$$, $$1.998N$$. It never exceeds $$2N$$. All links are busy at every step, so if each link carries $$\beta$$ bytes per second, sending the data takes $$2\frac{p-1}{p} N / \beta$$ seconds. From 8 GPUs to 1024 this grows only from $$1.75N/\beta$$ to $$1.998N/\beta$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="ring-allreduce" data-config='{"gpus":4,"gb":14,"link":"nvlink3"}'></div>
<figcaption>Try it: a ring all-reduce of the bf16 gradients of a 7B model (N = 14 GB) on 4 GPUs. Press Step to watch the reduce-scatter add one more GPU's values at every hop until each GPU owns one complete chunk (green), then the all-gather copy the finished chunks around. Each GPU sends 2(p − 1)/p · N in total, 21 GB here; raise the ring to 8 GPUs and it only grows to 24.5 GB, while the naive way through GPU 0 grows in proportion to p. Times are bandwidth-only estimates at the link's peak (NVLink, the direct connection between the GPUs of a server, on an A100: about 300 GB/s per direction). The start-up time of each send, explained below, is left out.</figcaption>
</figure>

### Why you cannot do better
Is $$2\frac{p-1}{p}N$$ just a good algorithm, or optimal? Follow a single number of the buffer. Each of the $$p$$ GPUs starts with its own value for it, and in the end every GPU must have the sum. Take the first GPU that knows the sum (break ties as you like). By then each of the other $$p - 1$$ GPUs has sent at least once, so this number has already cost at least $$p - 1$$ transfers. Those $$p - 1$$ GPUs still have to receive the sum: at least $$p - 1$$ transfers more. So every number of the buffer costs at least $$2(p - 1)$$ transfers, however the work is arranged. Spread evenly over the $$p$$ GPUs, that is $$2\frac{p-1}{p}N$$ bytes sent by each. The ring does exactly this, so it is bandwidth-optimal.

The count assumes that only GPUs can add. Since the H100 generation, NVSwitch, the chip that connects the GPUs of a server to each other, can add too (NVIDIA calls this SHARP): each GPU sends its buffer once, the switch sums, and each GPU receives the result once, about $$N$$ bytes instead of $$2N$$. The gain in practice is smaller, about 30% more bandwidth on an 8×H100 server (same source as Figure 3).

## A cost model with latency and bandwidth
Real messages do not only take bytes / bandwidth. Each send also pays a fixed start-up cost: software overhead, synchronization, the time for the first byte to cross the link. The standard **alpha-beta model** charges a message of $$n$$ bytes

$$
T(n) = \alpha + \frac{n}{\beta} ,
$$

with latency $$\alpha$$ (seconds) and bandwidth $$\beta$$ (bytes per second), the same split as for memory in [[Memory Hierarchy and Bandwidth#Bandwidth and latency are different limits|Memory Hierarchy and Bandwidth]]. The ring all-reduce has $$2(p-1)$$ steps, one after another, each sending $$n = N/p$$ bytes. So its time is $$2(p-1) \cdot T(N/p)$$, a latency term plus a bandwidth term:

$$
T_{\text{ring}} = 2(p - 1)\, \alpha + 2 \, \frac{p - 1}{p} \, \frac{N}{\beta} .
$$

The bandwidth term stays flat as $$p$$ grows; the **latency term grows linearly** in $$p$$. Which one matters depends on the size of the message. For 8 GPUs, with $$\beta = 300$$ GB/s and an assumed $$\alpha = 5\ \mu\text{s}$$, the latency term is $$2 \cdot 7 \cdot 5 = 70$$ µs for every size, and the bandwidth term is $$1.75\, N / \beta$$:

| message $$N$$ | latency term | bandwidth term |
|---|---|---|
| 16 KB | 70 µs | 0.1 µs |
| 25 MB | 70 µs | 146 µs |
| 14 GB | 70 µs | 81,667 µs |

For big gradients nearly all the time is in the second term, and no method sends fewer bytes than the ring. For small messages on many GPUs the first term takes over, and libraries switch to **tree** algorithms. In a tree, the GPUs add in pairs, then the pairs add in pairs, and so on. The number of GPUs still holding a partial sum halves each time, so about $$\log_2 p$$ steps are enough to reach the sum, 10 for 1024 GPUs. In exchange the links are not all busy all the time, so large messages take longer. For each call, NCCL picks the algorithm from the message size and the way the GPUs are connected.

Figure 3 shows both cases in a measurement on one **node**, which is another word for a server in a cluster.

<figure class="nb-fig">
<img src="/assets/img/notebook/collective-communication-allreduce-bandwidth.png" alt="Line plot of all-reduce bandwidth in bytes per second against message size from 10 kilobytes to 10 gigabytes on a log axis, on an 8xH100 node. Bus bandwidth (blue) and algorithm bandwidth (orange) are near zero below 1 megabyte, rise steeply between 1 and 100 megabytes, and level off near 370 and 210 gigabytes per second; a horizontal line marks 450 gigabytes per second." width="600" loading="lazy">
<figcaption>Figure 3. Measured all-reduce throughput on an 8×H100 node against message size, with addition inside the switch (SHARP) turned off. Algorithm bandwidth (orange) is N divided by the time; bus bandwidth (blue) multiplies it by 2(p − 1)/p, the bytes each GPU actually sends, so it can be compared with the link speed (horizontal line, 450 GB/s). Below about 1 MB the α term dominates and almost no bandwidth is achieved; only messages of hundreds of MB come close to the β limit, and even they stop at about 80% of it.
<span class="nb-credit">Source: Austin et al. (2025), <a href="https://jax-ml.github.io/scaling-book/gpus/">How to Scale Your Model</a>, "How to Think About GPUs". MIT.</span></figcaption>
</figure>

### Where the links are fast and slow
$$\beta$$ is not one number. A typical A100 cluster has two very different links:

- **NVLink inside a server**: about 300 GB/s in each direction per GPU (600 GB/s total) among the 8 GPUs of one node, through NVSwitch so every pair is directly connected.
- **The network between servers**: InfiniBand or Ethernet, two kinds of network cables and cards. Commonly there is one link of 200 Gb/s per GPU. Network speeds are given in gigabits, and 8 bits are a byte, so that is 25 GB/s, 12× slower than NVLink's 300.

In a ring, every GPU sends one chunk per step, and the step ends when the slowest link is done. If the ring spans several servers, every step therefore waits for the 25 GB/s network, and the NVLink connections stand idle most of the time. Libraries therefore use **hierarchical** algorithms, which do as much as possible inside each server first:

1. Reduce-scatter inside each node over NVLink. Each of the 8 GPUs now holds one chunk, 8× smaller than the full buffer.
2. All-reduce these chunks across nodes, each GPU using its own network link in parallel with the others.
3. All-gather inside each node over NVLink.

NCCL gets the same effect by running several rings or trees at once, each leaving the server through a different network card. Either way, what counts between servers is the total network bandwidth of a server, here $$8 \times 25 = 200$$ GB/s, not that of a single link. The worked example [All-reducing a 7B model's gradients](#all-reducing-a-7b-models-gradients) puts times on the three steps.

There are several ways to split the work of a model over GPUs, and some exchange data far more often than others. Because of the gap between NVLink and the network, the ones that exchange the most must stay inside a server. For one of them, tensor parallelism, this is worked out in [[Tensor and Pipeline Parallelism#Why tensor parallelism stays inside a node|Why tensor parallelism stays inside a node]].

## Which strategy uses which collective
Each parallelism strategy is, from the network's point of view, a pattern of collectives. The strategies themselves are taught in the next notes, so on a first reading take this list as a preview and come back to it later. In it, $$\Psi$$ (psi) is the size of the weights in bytes: $$\Psi = 2N_{\text{params}}$$, because each of the $$N_{\text{params}}$$ parameters takes 2 bytes in bf16. The gradients have the same size, so an all-reduce of them sends about $$2\Psi$$ per GPU. A micro-batch is the part of the batch that one GPU processes at a time. It has $$b$$ sequences of $$s$$ tokens, and $$d$$ is the model width, the length of the vector for each token.

- **[[Data Parallelism|DDP]]**: every GPU has a full copy of the model and its own part of the batch. (DDP, DistributedDataParallel, is PyTorch's name for data parallelism.) One all-reduce of the gradients per step, about $$2\Psi$$ per GPU. It is done in pieces called buckets, sent while the backward pass is still running.
- **[[ZeRO and FSDP|ZeRO]]-1/2**: like DDP, but the GPUs divide the optimizer state among them, and in stage 2 the gradients too. Reduce-scatter the gradients, all-gather the updated weights; the same $$2\Psi$$.
- **[[ZeRO and FSDP|FSDP]] / ZeRO-3**: the GPUs divide the weights as well. All-gather each layer's weights in the forward pass and again in the backward pass, reduce-scatter its gradients. Each of these three sends about $$\Psi$$, together $$3\Psi$$. A layer cannot start before its weights arrive, so the gathers are started early (prefetched).
- **[[Tensor and Pipeline Parallelism|Tensor parallelism]]**: every weight matrix is cut into pieces, one per GPU. Two all-reduces of a $$b \cdot s \cdot d$$ activation per layer in the forward pass and two in the backward pass (a variant called sequence parallelism replaces each all-reduce by a reduce-scatter and an all-gather). The GPUs cannot continue until each of these is finished, and there are several per layer, so this method stays on NVLink.
- **[[Tensor and Pipeline Parallelism|Pipeline parallelism]]**: each GPU holds some of the layers. No collectives at all. Each GPU only sends the output of its last layer to the one GPU that holds the next layers. This is little enough data to cross servers.
- **Expert parallelism** (mixture of experts): an all-to-all to send tokens to their experts and another to bring the results back, in every MoE layer.
- **Inference with tensor parallelism**: the same two all-reduces per layer. But during decoding, when the model writes one token at a time, each one carries only $$b \cdot d$$ numbers. For $$b = 1$$ and $$d = 8192$$ in bf16 that is $$8192 \times 2$$ bytes, 16 KB. The table above shows that for 16 KB nearly all the time is latency. A 70B model with 80 layers does $$2 \times 80 = 160$$ of them per token; at an assumed 20 µs each that is about 3 ms per token, added to every token the user waits for ([[Inference Serving]]).

## All-reducing a 7B model's gradients
Take the bf16 gradients of a 7B model, $$N = 14$$ GB, on one server of 8 A100s.

**Bytes.** With $$p = 8$$, each GPU sends and receives

$$
2 \cdot \frac{7}{8} \cdot 14\ \text{GB} = 24.5\ \text{GB}.
$$

**Time over NVLink.** At about 300 GB/s per direction, the bandwidth term is $$24.5 / 300 \approx 82$$ ms per step. A training step that processes 16K tokens per GPU takes several seconds of compute ([[Data Parallelism#The cost of the all-reduce|The cost of the all-reduce]]), so this adds only a few percent, even if the GPUs did nothing else while sending.

**Buckets.** DDP does not send 14 GB at once; it all-reduces 25 MB buckets as soon as their gradients are ready, so communication overlaps with the rest of the backward pass. That is at most about $$14\ \text{GB} / 25\ \text{MB} = 560$$ all-reduces per step. (DDP never splits a tensor, and almost every matrix of a 7B model is larger than 25 MB, so the real number is closer to 230.) A 25 MB bucket pays the latency term $$2(p-1)\alpha = 14\alpha$$; with an assumed $$\alpha = 5\ \mu\text{s}$$ that is 70 µs, next to a bandwidth term of $$1.75 \cdot 25\ \text{MB} / 300\ \text{GB/s} \approx 146\ \mu\text{s}$$. Smaller buckets could leave earlier, so more of the sending would happen during the backward pass, but each would still pay the 70 µs. With bigger buckets it is the other way round. The default size of 25 MB is a compromise between the two.

**Across 8 servers (64 GPUs).** One ring through all 64 GPUs (a flat ring) runs at the speed of the 25 GB/s network hops. With $$p = 64$$ it takes $$2 \cdot \frac{63}{64} \cdot 14 / 25 \approx 1.1$$ s. The hierarchical version:

1. reduce-scatter inside each node over NVLink: $$\frac{7}{8} \cdot 14 / 300 \approx 41$$ ms, leaving each GPU with a chunk of $$14/8 = 1.75$$ GB;
2. all-reduce that chunk across the 8 nodes, the 8 GPUs of a node working in parallel on their own network links: $$2 \cdot \frac{7}{8} \cdot 1.75 / 25 \approx 123$$ ms;
3. all-gather inside each node: another 41 ms.

About 0.2 s in total, roughly 5× faster than the flat ring. The bytes leaving each server are about the same ($$8 \times 2 \cdot \frac{7}{8} \cdot 1.75 = 24.5$$ GB against $$2 \cdot \frac{63}{64} \cdot 14 \approx 27.6$$ GB), but now eight network links carry them instead of one. (These are bandwidth-only estimates; real throughput is lower than the link peaks.)

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Sixteen GPUs must all-reduce a 2 GB gradient over 300 GB/s links. How many bytes does the busiest GPU send with the "everyone sends to GPU 0" plan, and with the ring?</summary>

With the root plan GPU 0 receives $$15 \times 2 = 30$$ GB and sends 30 GB back, about 100 ms each way at 300 GB/s. With the ring every GPU sends $$2 \cdot \tfrac{15}{16} \cdot 2 = 3.75$$ GB, about 12.5 ms, and all links work at once.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does the bandwidth time of a ring all-reduce hardly change between 8 and 1024 GPUs?</summary>

Each GPU sends $$2\tfrac{p-1}{p}N$$ bytes, which stays just under $$2N$$ whatever $$p$$ is, and every link carries one chunk at every step, so no link becomes a hot spot. That amount is also the lower bound when only GPUs add: each number needs $$p - 1$$ transfers to be summed and $$p - 1$$ more to reach every GPU ([Why you cannot do better](#why-you-cannot-do-better)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Since the ring's bandwidth term is flat in $$p$$, is scaling a DDP job from 8 to 512 GPUs free as far as communication goes?</summary>

No. The latency term $$2(p-1)\alpha$$ grows linearly: at an assumed $$\alpha = 5\ \mu\text{s}$$ a flat ring over 512 GPUs pays $$2 \cdot 511 \cdot 5\ \mu\text{s} \approx 5$$ ms per all-reduce, so the 230 or so buckets of a 7B model would spend more than a second per step in latency alone. The ring would also cross slow network links. That is why libraries switch to tree and hierarchical algorithms at scale ([A cost model](#a-cost-model-with-latency-and-bandwidth)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On one server of 8 A100s (300 GB/s NVLink), how much does each GPU send per step for a 7B model under FSDP / ZeRO-3, compared with DDP?</summary>

FSDP gathers the weights twice and reduce-scatters the gradients once, about $$3 \cdot \tfrac{7}{8} \cdot 14 \approx 37$$ GB per GPU, against $$2 \cdot \tfrac{7}{8} \cdot 14 = 24.5$$ GB for DDP: about 0.12 s against 82 ms of bandwidth time. The layer also cannot start before its weights arrive, so the gathers must be started ahead of time (prefetched).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A 13B model ($$d = 5120$$, 40 layers) is served with tensor parallelism at batch size 1. How big is each all-reduce during decoding, and what do they cost per token at an assumed 20 µs each?</summary>

Each carries $$b \cdot d = 5120$$ bf16 numbers, about 10 KB, so its time is pure latency. With two all-reduces per layer that is 80 per token, about $$80 \times 20\ \mu\text{s} = 1.6$$ ms per token, whatever the link's bandwidth.

</details>

## Learn more
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapter on collectives and their costs, and how they appear in each parallelism strategy.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the data-parallel, ZeRO and tensor-parallel sections, with the communication each one needs.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): the lectures on communication and synchronization costs in parallel programs.
- [ZeRO paper (Rajbhandari et al.)](https://arxiv.org/abs/1910.02054): the communication analysis showing that ZeRO-1/2 cost the same as DDP and ZeRO-3 1.5×.
