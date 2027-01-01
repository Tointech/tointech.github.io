---
title: NVLink, PCIe and Interconnects
updated: 2027-01-01
order: 6
tags: [hardware, distributed]
aliases: [NVLink, NVSwitch, PCIe, InfiniBand, GPU Interconnect]
---
> **Why it matters.** As soon as a job uses more than one GPU, the GPUs must exchange gradients, activations or weight shards at every step, and the wires between them become part of the computer. Those wires differ by a factor of 100: from a few GB/s over a shared PCIe path to 450 GB/s each way over NVLink. Knowing which link your GPUs actually share explains why the same multi-GPU script scales well on one machine and crawls on another, why tensor parallelism stays inside a server, and what `nvidia-smi topo -m` and `NCCL_DEBUG=INFO` are telling you.

**Builds on:** [[Comparing GPUs]] · [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]]<br>**Leads to:** [[Data Parallelism]] · [[ZeRO and FSDP]] · [[Tensor and Pipeline Parallelism]] · [[Collective Communication]] · [[Monitoring GPUs]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## What the wires carry
A single GPU reads its own memory at 0.8–3.35 TB/s on the cards used in this note, and at 8 TB/s or more on the newest ones ([[Comparing GPUs]]). Everything that leaves the GPU goes over a much slower link.

Much of this traffic consists of **collective operations**, in which all GPUs of a job take part. [[Collective Communication]] explains how they work; here it is enough to know what they do:

- **All-reduce**: add up one tensor over all GPUs and give every GPU the sum.
- **All-gather**: each GPU holds one piece, and afterwards every GPU has all the pieces.
- **Reduce-scatter**: add up over all GPUs, but leave each GPU with only one piece of the sum.
- **All-to-all**: every GPU sends a different piece to every other GPU.

Which traffic is there, and how much?

- **Input batches**, from CPU memory to the GPU, every step. Small: a batch of 256 images of 224 × 224 × 3 in fp32 is 154 MB.
- **Gradients** in [[Data Parallelism|data-parallel]] training: one all-reduce of all gradients per step, about $$2N$$ bytes sent per GPU for $$N$$ bytes of gradients ([[Collective Communication]]). For a 7B model in bf16, $$N = 14$$ GB.
- **Weight shards** in [[ZeRO and FSDP|FSDP]]: every layer's weights are all-gathered before use, about 1.5 times the data-parallel traffic.
- **Activations** in [[Tensor and Pipeline Parallelism|tensor parallelism]]: several all-reduces of a (tokens × width) activation in every layer, on the critical path, so they cannot hide behind compute.
- **Tokens** in mixture-of-experts layers (all-to-all), and **KV caches** or activations between servers in large [[Inference Serving|inference]] deployments.

So the question "is my link fast enough?" has no single answer. It depends on the bytes per step of the parallelism you use, compared with the compute time of that step. The worked example at the end puts numbers on it.

## A ladder of bandwidths
The links from fastest to slowest, as approximate peak numbers per GPU and per direction (a link carries the same amount in both directions at once; datasheets often add the two and quote "total" or "bidirectional" bandwidth):

| link | per direction | notes |
|---|---|---|
| HBM on an H100 SXM (for comparison) | 3.35 TB/s | memory, not a link |
| NVLink 6 (Rubin) | 1.5 TB/s | 3 TB/s total, 36 links |
| NVLink 5 (B200) | 900 GB/s | 1.8 TB/s total, 18 links |
| NVLink 4 (H100 SXM) | 450 GB/s | 900 GB/s total, 18 links |
| NVLink 3 (A100 SXM) | 300 GB/s | 600 GB/s total, 12 links |
| PCIe 6.0 x16 | ≈ 128 GB/s | newest servers (B300, Rubin) |
| InfiniBand XDR, 800 Gb/s | 100 GB/s | between servers |
| PCIe 5.0 x16 | ≈ 64 GB/s | H100 PCIe, newer servers |
| NVLink bridge (RTX A6000 / A5000) | ≈ 56 GB/s | 112.5 GB/s total, two GPUs only |
| InfiniBand NDR, 400 Gb/s | 50 GB/s | between servers |
| PCIe 4.0 x16 | ≈ 32 GB/s | A100, A6000, most workstations |
| InfiniBand HDR, 200 Gb/s | 25 GB/s | between servers |
| 100 Gb Ethernet | 12.5 GB/s | between servers |
| 10 Gb Ethernet | 1.25 GB/s | a typical office or lab network |

Network speeds are quoted in gigabits (Gb) per second; divide by 8 for gigabytes. And these are peaks: in practice a collective reaches perhaps 70–90% of them on a good link.

## PCIe
**PCIe** (PCI Express) is the general-purpose bus that connects the CPU to GPUs, network cards and NVMe drives. A link is made of **lanes**, each a pair of serial wires in each direction; a GPU slot has 16 lanes, written **x16**. Each generation doubles the speed per lane: about 1 GB/s per lane per direction for PCIe 3.0, 2 GB/s for 4.0, 4 GB/s for 5.0, 8 GB/s for 6.0. Hence the rule of thumb: x16 at Gen 4 is about 32 GB/s each way.

Lanes come from the CPU (its *root complex*) and are a limited budget. Desktop CPUs provide around 20–24 lanes, so a desktop with two GPUs typically runs each at x8, half speed. Workstation and server CPUs provide 64–128 lanes, enough for several GPUs at x16 plus network cards. Servers with many GPUs also use **PCIe switches**, chips that fan one upstream x16 link out to several devices; GPUs under the same switch can talk to each other without going through the CPU, but share the switch's upstream link to everything else.

You can check what each GPU actually negotiated:

```bash
nvidia-smi --query-gpu=index,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
```

An idle GPU drops to a lower PCIe generation to save power, so read `gen.current` while a job is running. A `width.current` of 8 where `width.max` is 16 means the slot (or a riser cable) gives only half the lanes.

### Host-to-device copies and pinned memory
Copies between CPU memory and the GPU are done by the GPU's **copy engines** using DMA (direct memory access): the engine reads host memory by physical address while the GPU and CPU do other work. DMA needs memory that the operating system promises not to move or swap out, called **pinned** (page-locked) memory. Ordinary *pageable* memory can be moved by the OS at any time, so a copy from it is done in two hops: the driver first copies the data into a pinned staging buffer with the CPU, then DMAs it to the GPU. That extra copy costs CPU time and makes the transfer synchronous.

In PyTorch the fix is two flags that belong together:

```python
loader = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=8, pin_memory=True)
for x, y in loader:
    x = x.to("cuda", non_blocking=True)   # async DMA from pinned memory
    y = y.to("cuda", non_blocking=True)
    loss = model(x, y)                     # queued on the same CUDA stream, runs after the copy
```

`pin_memory=True` makes the loader put each batch in pinned memory; `non_blocking=True` lets the CPU return immediately and queue the next work instead of waiting for the copy. The 154 MB image batch above takes about 6 ms at 25 GB/s, small next to a training step of hundreds of milliseconds, but it is pure waiting time if it is not overlapped, and much slower from pageable memory. For a model whose steps are a few milliseconds, the input copy can become the bottleneck ([[Monitoring GPUs]] shows how to spot that). Do not pin huge amounts of memory: pinned pages cannot be swapped, and pinning tens of GB can starve the rest of the machine.

### GPU to GPU over PCIe
Two GPUs on PCIe can copy directly into each other's memory (**peer-to-peer**, P2P) when the platform allows it, ideally under the same PCIe switch. When P2P is not possible, for example across CPU sockets or when the driver disables it on some consumer cards, the data goes GPU → host memory → GPU, at well under the PCIe peak. You can ask PyTorch:

```python
import torch
print(torch.cuda.can_device_access_peer(0, 1))   # True if GPU 0 can read/write GPU 1 directly
```

## NVLink
**NVLink** is NVIDIA's point-to-point link between GPUs, separate from PCIe. Each GPU has a number of NVLink ports, each carrying 25 GB/s each way in NVLink 3 and 4; their sum is the GPU's NVLink bandwidth: 12 links (300 GB/s each way) on an A100, 18 links (450 GB/s each way) on an H100. Blackwell's NVLink 5 doubles that, to about 1.8 TB/s total per GPU, and Rubin's NVLink 6 reaches 3 TB/s.

How the links are wired decides who can talk fast to whom:

- **Bridges on workstation cards.** The RTX A5000 and A6000 (and the GeForce RTX 3090) have an NVLink connector on top. A bridge joins exactly **two** cards at about 56 GB/s each way: fast for that pair, while every other pair in the box still uses PCIe. NVLink was dropped from the following generation of consumer and workstation cards (the RTX 40 series and the RTX 6000 Ada have none).
- **NVLink + NVSwitch in HGX/DGX servers.** In an 8-GPU A100 or H100 server, each GPU's links go to **NVSwitch** chips on the baseboard, a crossbar that connects every GPU to every other. Any pair, or all eight at once, talk at the full 300 or 450 GB/s each way. These 8 GPUs form one **NVLink domain**.
- **Rack-scale domains.** With Blackwell, NVLink switches moved into their own trays so that a whole rack forms one domain: the GB200 NVL72 connects 72 GPUs at full NVLink speed. Larger domains let tensor or expert parallelism span more GPUs before falling back to the network.

<figure class="nb-fig">
<svg viewBox="0 0 640 300" width="640" role="img" aria-label="An 8-GPU server where every GPU connects to an NVSwitch fabric, next to a 4-GPU workstation where GPUs connect to the CPU over PCIe and pairs share an NVLink bridge">
<text class="tb" x="20" y="18" font-size="12">8-GPU HGX server (A100 / H100)</text>
<line class="c2 thick" x1="50" y1="72" x2="50" y2="120"/>
<line class="c2 thick" x1="50" y1="150" x2="50" y2="198"/>
<line class="c2 thick" x1="125" y1="72" x2="125" y2="120"/>
<line class="c2 thick" x1="125" y1="150" x2="125" y2="198"/>
<line class="c2 thick" x1="200" y1="72" x2="200" y2="120"/>
<line class="c2 thick" x1="200" y1="150" x2="200" y2="198"/>
<line class="c2 thick" x1="275" y1="72" x2="275" y2="120"/>
<line class="c2 thick" x1="275" y1="150" x2="275" y2="198"/>
<rect class="f1" fill-opacity="0.25" x="20" y="38" width="60" height="34" rx="3"/>
<text class="t tc" x="50" y="60">GPU 0</text>
<rect class="f1" fill-opacity="0.25" x="20" y="198" width="60" height="34" rx="3"/>
<text class="t tc" x="50" y="220">GPU 4</text>
<rect class="f1" fill-opacity="0.25" x="95" y="38" width="60" height="34" rx="3"/>
<text class="t tc" x="125" y="60">GPU 1</text>
<rect class="f1" fill-opacity="0.25" x="95" y="198" width="60" height="34" rx="3"/>
<text class="t tc" x="125" y="220">GPU 5</text>
<rect class="f1" fill-opacity="0.25" x="170" y="38" width="60" height="34" rx="3"/>
<text class="t tc" x="200" y="60">GPU 2</text>
<rect class="f1" fill-opacity="0.25" x="170" y="198" width="60" height="34" rx="3"/>
<text class="t tc" x="200" y="220">GPU 6</text>
<rect class="f1" fill-opacity="0.25" x="245" y="38" width="60" height="34" rx="3"/>
<text class="t tc" x="275" y="60">GPU 3</text>
<rect class="f1" fill-opacity="0.25" x="245" y="198" width="60" height="34" rx="3"/>
<text class="t tc" x="275" y="220">GPU 7</text>
<rect class="f2" fill-opacity="0.3" x="20" y="120" width="285" height="30" rx="3"/>
<text class="t tc" x="162.5" y="140">NVSwitch fabric</text>
<text class="ts" x="20" y="252">every pair talks at full NVLink speed:</text>
<text class="ts" x="20" y="266">≈ 300 GB/s each way per GPU (A100), ≈ 450 (H100)</text>
<text class="ts" x="20" y="280">+ one 200–400 Gb/s NIC per GPU to other servers</text>
<line class="cm" x1="325" y1="10" x2="325" y2="290"/>
<text class="tb" x="345" y="18" font-size="12">4-GPU workstation (A6000 / A5000)</text>
<rect class="fm" x="420" y="38" width="140" height="34" rx="3"/>
<text class="t tc" x="490" y="60">CPU (PCIe root)</text>
<line class="cm thick" x1="430" y1="72" x2="375" y2="170"/>
<line class="cm thick" x1="450" y1="72" x2="450" y2="170"/>
<line class="cm thick" x1="470" y1="72" x2="525" y2="170"/>
<line class="cm thick" x1="490" y1="72" x2="600" y2="170"/>
<rect class="f1" fill-opacity="0.25" x="345" y="170" width="60" height="34" rx="3"/>
<text class="t tc" x="375" y="192">GPU 0</text>
<rect class="f1" fill-opacity="0.25" x="420" y="170" width="60" height="34" rx="3"/>
<text class="t tc" x="450" y="192">GPU 1</text>
<rect class="f1" fill-opacity="0.25" x="495" y="170" width="60" height="34" rx="3"/>
<text class="t tc" x="525" y="192">GPU 2</text>
<rect class="f1" fill-opacity="0.25" x="570" y="170" width="60" height="34" rx="3"/>
<text class="t tc" x="600" y="192">GPU 3</text>
<path class="c2 thick" d="M375,204 L375,222 L450,222 L450,204"/>
<text class="ts tc" x="412.5" y="236">bridge</text>
<path class="c2 thick" d="M525,204 L525,222 L600,222 L600,204"/>
<text class="ts tc" x="562.5" y="236">bridge</text>
<rect class="fb" x="378" y="111" width="192" height="15"/>
<text class="ts tc" x="474" y="122">PCIe 4.0 x16: ≈ 32 GB/s each way</text>
<text class="ts" x="345" y="252">bridges pair GPUs 0–1, 2–3: ≈ 56 GB/s each way</text>
<text class="ts" x="345" y="266">GPU 0 ↔ GPU 2 crosses PCIe through the CPU</text>
<text class="ts" x="345" y="280">network: often one shared Ethernet port</text>
</svg>
<figcaption>Figure 1. Left: in an 8-GPU HGX server every GPU connects to the NVSwitch fabric, so all pairs communicate at full NVLink speed, and each GPU has its own network card. Right: in a 4-GPU workstation each GPU hangs off the CPU over PCIe; NVLink bridges make two fast pairs, but traffic between the pairs crosses PCIe, so a ring over all four GPUs runs at PCIe speed.</figcaption>
</figure>

The right-hand picture is why bridged workstation cards help less than one might hope for 4-GPU jobs. A collective over all four GPUs is only as fast as its slowest hop, and two of the hops are PCIe. Bridges pay off for 2-GPU jobs, or when you pin the most chatty traffic (a tensor-parallel pair) to a bridged pair.

## Links between servers
Once a job spans servers, the GPUs talk through **network interface cards** (NICs). Large training clusters use **InfiniBand** (200 Gb/s HDR or 400 Gb/s NDR per port is common, 800 Gb/s XDR on the newest) or **RoCE** (RDMA over Converged Ethernet). Both offer **RDMA**, remote direct memory access: the NIC writes into the other machine's memory without its CPU or operating system touching the data, which keeps latency in the microseconds and CPU load near zero.

Two refinements make the network usable for GPUs:

- **GPUDirect RDMA.** The NIC reads and writes GPU memory directly over PCIe, instead of the data being copied to host memory first and then sent. It needs the NIC and GPU close in the PCIe tree, ideally under the same PCIe switch.
- **One NIC per GPU.** HGX servers pair each GPU with its own NIC (eight per server), so the eight GPUs can each send at full network speed in parallel. A server with 8 × 400 Gb/s ports has 400 GB/s of total network bandwidth, still several times less than NVLink inside the box.

Figure 2 shows how these pieces form a cluster: NVLink domains of 8 GPUs, joined by a switched InfiniBand fabric.

<figure class="nb-fig">
<img src="/assets/img/notebook/interconnects-h100-cluster.png" alt="Diagram of an H100 cluster: two nodes, each with eight H100 GPUs fully connected to four NVLink switches, linked upward to InfiniBand leaf switches, which connect to InfiniBand spine switches, with annotations explaining nodes, NVLink switches, leaf and spine switches and the fat-tree topology." width="680" loading="lazy">
<figcaption>Figure 2. A typical H100 cluster. Inside each node (an NVLink domain), eight GPUs reach each other through NVLink switches (NVLS, green). Between nodes, each node connects to InfiniBand leaf switches, which connect to spine switches above them (IBS); this fat tree is sized for full bisection bandwidth, so any half of the nodes can send to the other half at full network speed. Two switch levels are enough for one or two thousand GPUs; larger clusters add a third. Every hop that leaves the node runs at network speed, several times slower than NVLink.
<span class="nb-credit">Source: Austin et al. (2025), <a href="https://jax-ml.github.io/scaling-book/gpus/">How to Scale Your Model</a>, "How to Think About GPUs". MIT.</span></figcaption>
</figure>

A lab server with one 10 or 25 Gb Ethernet port is in a different world: multi-node training over it works, but only for jobs that communicate rarely.

## Reading the topology with nvidia-smi
To see how the GPUs in a machine are connected, run

```bash
nvidia-smi topo -m
```

It prints a matrix with one row and one column per GPU (and per NIC, if present), plus each GPU's CPU and NUMA affinity. Each cell names the path between the two devices, from best to worst:

| code | path between the two devices |
|---|---|
| NV# | a bonded set of # NVLinks (direct, or through NVSwitch) |
| PIX | at most one PCIe bridge (for example the same PCIe switch) |
| PXB | several PCIe bridges, without going through the CPU |
| PHB | through a PCIe host bridge, typically the CPU |
| NODE | through the interconnect between PCIe host bridges within one NUMA node |
| SYS | across CPU sockets (the link between NUMA nodes) |
| X | the device itself |

An 8-GPU H100 HGX server shows NV18 between every pair of GPUs (NV12 on an A100 server): all 18 (or 12) links reach every peer through NVSwitch. A 4-GPU workstation with two bridged pairs might look like this (illustrative, columns trimmed; the number after NV depends on the card):

```text
        GPU0    GPU1    GPU2    GPU3    CPU Affinity    NUMA Affinity
GPU0     X      NV4     NODE    NODE    0-31            0
GPU1    NV4      X      NODE    NODE    0-31            0
GPU2    NODE    NODE     X      NV4     0-31            0
GPU3    NODE    NODE    NV4      X      0-31            0
```

Read it as: GPUs 0–1 and 2–3 are bridged pairs; any other pair goes through the CPU's PCIe host bridges. On a two-socket server you will also see SYS, meaning traffic crosses between CPUs, the slowest path inside a machine. The affinity columns say which CPU cores are closest to each GPU; data loader workers pinned to the far socket pay an extra hop for every batch.

Two practical consequences. If you use two GPUs from such a box, pick a bridged pair (`CUDA_VISIBLE_DEVICES=0,1`, not `0,2`). And for NICs, look for GPU-NIC pairs marked PIX or PXB: those are the ones GPUDirect RDMA works well for.

## How NCCL picks the path
PyTorch's `torch.distributed` sends collectives through **NCCL** (NVIDIA Collective Communications Library). At start-up NCCL reads the topology, as `nvidia-smi topo -m` does, and builds **rings** and **trees** over the fastest paths it finds: NVLink where present, then PCIe P2P, shared host memory, and finally the network (InfiniBand with GPUDirect RDMA if available, TCP sockets otherwise). Per call it chooses an algorithm and protocol from the message size: rings for large messages (bandwidth-optimal), trees for small ones or many nodes (fewer sequential steps), the trade-off derived in [[Collective Communication#A cost model with latency and bandwidth|Collective Communication]].

To see what it chose, set an environment variable before launching:

```bash
NCCL_DEBUG=INFO torchrun --nproc_per_node=4 train.py 2>&1 | tee nccl.log
grep -E "via|NET/" nccl.log | head      # which transport each channel uses
```

Lines such as `via P2P/IPC` or `via P2P/direct pointer` mean direct GPU-to-GPU copies (NVLink or PCIe P2P), `via SHM` means staging through host memory, and `NET/IB` versus `NET/Socket` tells you whether multi-node traffic uses InfiniBand or plain TCP. A multi-node job that unexpectedly shows `NET/Socket` is the classic cause of "training is 10× slower on two nodes". A few other variables are useful for diagnosis (not for everyday use): `NCCL_P2P_DISABLE=1` and `NCCL_IB_DISABLE=1` turn off a transport to test whether it is broken, and `NCCL_SOCKET_IFNAME` picks the network interface for sockets.

To measure a link instead of guessing, NVIDIA's `nccl-tests` time a collective over a range of message sizes:

```bash
./build/all_reduce_perf -b 8M -e 4G -f 2 -g 4     # all-reduce from 8 MB to 4 GB, doubling, on 4 GPUs
```

It reports two bandwidths. *algbw* is message size divided by time. *busbw* multiplies algbw by $$2(p-1)/p$$ for an all-reduce, which is exactly the ring's bytes-per-GPU factor, so busbw is the per-link bandwidth actually achieved and can be compared directly with the ladder above.

## All-reducing 7B gradients on four kinds of machine
How long does one all-reduce of a 7B model's bf16 gradients take ($$N = 14$$ GB), and does it matter? Use the ring all-reduce. The $$p$$ GPUs pass data around a circle, and the gradients are cut into $$p$$ pieces of size $$N/p$$. The pieces go around twice: once to be added up, and once to hand out the finished sums. In each round every GPU sends $$p - 1$$ pieces, so in total it sends

$$
2 \, \frac{p - 1}{p} \, N
$$

bytes ([[Collective Communication#Counting the bytes|derived here]]). The slowest link on the circle sets the pace. The time is therefore the number of bytes divided by that link's per-direction bandwidth $$\beta$$; we ignore the latency term, which is small for 14 GB.

**Two GPUs over PCIe 4.0** ($$p = 2$$, $$\beta \approx 32$$ GB/s): each GPU sends $$2 \cdot \tfrac{1}{2} \cdot 14 = 14$$ GB, so

$$
\frac{14\ \text{GB}}{32\ \text{GB/s}} \approx 0.44 \text{ s}.
$$

**Two RTX A6000s with an NVLink bridge** ($$\beta \approx 56$$ GB/s): $$14 / 56.25 \approx 0.25$$ s.

**Four GPUs over PCIe 4.0** ($$p = 4$$): $$2 \cdot \tfrac{3}{4} \cdot 14 = 21$$ GB per GPU, $$21 / 32 \approx 0.66$$ s, and in practice slower, because the four GPUs share the CPU's PCIe paths.

**Eight A100s with NVLink and NVSwitch** ($$p = 8$$, $$\beta \approx 300$$ GB/s): $$2 \cdot \tfrac{7}{8} \cdot 14 = 24.5$$ GB, $$24.5 / 300 \approx 82$$ ms.

**Two servers of 8 A100s over 200 Gb/s InfiniBand**, one NIC per GPU ($$\beta \approx 25$$ GB/s between servers). A flat ring through all 16 GPUs would run at the speed of the network and cost $$2 \cdot \tfrac{15}{16} \cdot 14 / 25 \approx 1.05$$ s. NCCL gets the effect of a hierarchical all-reduce, which sends less over the network:

1. **Inside each server**, a reduce-scatter over NVLink adds up the gradients of the eight GPUs and leaves each GPU with one eighth of the sum, $$14/8 = 1.75$$ GB. This takes $$\tfrac{7}{8} \cdot 14 / 300 \approx 41$$ ms.
2. **Between the servers**, each GPU all-reduces its 1.75 GB with its partner in the other server. The eight NICs work in parallel, so this takes $$2 \cdot \tfrac{1}{2} \cdot 1.75 / 25 = 70$$ ms.
3. **Inside each server**, an all-gather over NVLink gives every GPU all eight finished pieces. This takes another 41 ms.

Together that is about 150 ms, about seven times faster than the flat ring.

Now compare with compute. With 16K tokens per GPU per step, a step costs $$6 \cdot 7 \times 10^9 \cdot 16{,}384 \approx 6.9 \times 10^{14}$$ FLOPs per GPU, about 5.5 s on an A100 and 11 s on an A6000 at 40% MFU. So:

| setup | all-reduce | compute per step | communication share (no overlap) |
|---|---|---|---|
| 2 × A6000, PCIe 4.0 | ≈ 0.44 s | ≈ 11 s | ≈ 4% |
| 2 × A6000, NVLink bridge | ≈ 0.25 s | ≈ 11 s | ≈ 2% |
| 8 × A100, NVSwitch | ≈ 0.08 s | ≈ 5.5 s | ≈ 1.5% |
| 2 × 8 A100, 200 Gb/s IB | ≈ 0.15 s | ≈ 5.5 s | ≈ 3% |

(The full training state of a 7B model is 112 GB, more than any one of these cards holds. [[ZeRO and FSDP|Sharded]] over eight A100s it is 14 GB per card, but over two A6000s still 56 GB, more than their 48, so read the first two rows as a comparison of links. Sharding the optimizer state and gradients sends the same bytes, as a reduce-scatter plus an all-gather, so the times carry over; sharding the weights as well sends about 1.5 times as many.)

The lesson is not "PCIe is fine" but "data parallelism with large per-GPU batches is forgiving". DDP also overlaps the all-reduce with the backward pass. The picture changes in three cases:

- **Small per-GPU batches or small, fast models**: the compute shrinks and the same gradient bytes become a large share of the step.
- **Tensor parallelism**: activations are exchanged several times per layer and the compute cannot proceed until they arrive, so it needs NVLink-class bandwidth ([[Tensor and Pipeline Parallelism#Why tensor parallelism stays inside a node|Why tensor parallelism stays inside a node]]). Over PCIe, splitting one model across GPUs this way can end up slower than a single GPU.
- **Slow networks between nodes**: a 10 Gb/s link takes $$14 / 1.25 \approx 11$$ s for one flat 2-GPU all-reduce, as long as the compute itself.

So the rule for planning a job: put the most frequent, blocking communication (tensor parallelism) on the fastest links, data parallelism and pipeline stages on the slower ones, and check with `nvidia-smi topo -m` and `NCCL_DEBUG=INFO` that the links you think you have are the ones in use.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">How long does a ring all-reduce of a 7B model's bf16 gradients ($$N = 14$$ GB) take on eight H100s with NVLink 4 and NVSwitch (450 GB/s each way)?</summary>

Each GPU sends $$2 \cdot \tfrac{7}{8} \cdot 14 = 24.5$$ GB, and $$24.5 / 450 \approx 54$$ ms. A step with 16K tokens per GPU takes about $$6.9 \times 10^{14} / (0.4 \times 989 \times 10^{12}) \approx 1.7$$ s on an H100 at 40% MFU, so communication is about 3% of the step before any overlap.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Data parallelism over PCIe costs only a few percent of a 7B step. Why does tensor parallelism over the same PCIe link often end up slower than one GPU?</summary>

Data parallelism exchanges gradients once per step and can overlap that with the backward pass. Tensor parallelism all-reduces activations several times in every layer, and the next matmul cannot start until they arrive, so the communication sits on the critical path. It needs NVLink-class bandwidth, which is why it stays inside a server.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague compares 400 Gb/s InfiniBand with the "900 GB/s" NVLink figure of an H100 and concludes that NVLink is only about twice as fast. What two mistakes are in that comparison?</summary>

Network speeds are in gigabits, so 400 Gb/s is 50 GB/s. And 900 GB/s is the total of both directions; NVLink 4 carries 450 GB/s each way. Per direction and in the same units, NVLink is $$450 / 50 = 9$$ times faster.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On a 4-GPU workstation, `nvidia-smi topo -m` shows NV4 between GPUs 0 and 1 and between GPUs 2 and 3, and NODE elsewhere. Which GPUs should a 2-GPU job use, and how fast is a 4-GPU all-reduce?</summary>

Use a bridged pair, `CUDA_VISIBLE_DEVICES=0,1`, so the two GPUs talk at about 56 GB/s each way instead of over PCIe. A ring over all four GPUs must cross PCIe between the pairs, and a collective is only as fast as its slowest hop, so it runs at PCIe speed, about 32 GB/s or less ([Reading the topology](#reading-the-topology-with-nvidia-smi)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A job that was fast on one 8-GPU server is about ten times slower on two such servers with InfiniBand. What would you check first?</summary>

Run with `NCCL_DEBUG=INFO` and look at the transport lines. `NET/Socket` instead of `NET/IB` means NCCL fell back to plain TCP over Ethernet rather than InfiniBand with RDMA, the classic cause of this slowdown ([How NCCL picks the path](#how-nccl-picks-the-path)).

</details>

## Learn more
- [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/): the environment variables section explains `NCCL_DEBUG`, `NCCL_P2P_DISABLE`, `NCCL_IB_DISABLE` and `NCCL_SOCKET_IFNAME`.
- [nccl-tests](https://github.com/NVIDIA/nccl-tests): the benchmark suite; its performance notes define algbw and busbw.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on collectives and on GPU networking, with NVLink and InfiniBand costs worked into parallelism choices.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): how data, tensor and pipeline parallelism use intra-node and inter-node bandwidth, with measurements.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): the sections on page-locked host memory, asynchronous copies and peer-to-peer memory access.
