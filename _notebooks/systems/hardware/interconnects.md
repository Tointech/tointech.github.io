---
title: NVLink, PCIe and Interconnects
updated: 2027-01-02
order: 6
tags: [hardware, distributed]
aliases: [NVLink, NVSwitch, PCIe, InfiniBand, GPU Interconnect]
---
> **Why it matters.** As soon as a job uses more than one GPU, the GPUs must exchange gradients, activations or weight shards at every step, and the wires between them become part of the computer. Those links differ in speed by a factor of 100: from a few GB/s when several devices share one PCIe connection to 450 GB/s in each direction over NVLink, NVIDIA's own link between GPUs. Once you know which link your GPUs use, you can explain why the same multi-GPU script runs well on one machine and very slowly on another, and why tensor parallelism (splitting every matrix multiplication over several GPUs) is kept among GPUs joined by NVLink, which usually means inside one server. You can also read the output of `nvidia-smi topo -m` and `NCCL_DEBUG=INFO`, which show the links that exist and the ones in use.

**Builds on:** [[Comparing GPUs]] · [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]]<br>**Leads to:** [[Data Parallelism]] · [[ZeRO and FSDP]] · [[Tensor and Pipeline Parallelism]] · [[Collective Communication]] · [[Monitoring GPUs]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## What the wires carry
A single GPU reads its own memory at 0.8–3.35 TB/s on the cards used in this note, and at 8 TB/s or more on the newest ones ([[Comparing GPUs]]). Everything that leaves the GPU goes over a slower link: at most 0.45 TB/s in each direction on an H100, 7 times less than its memory, and 0.032 TB/s over PCIe 4.0.

Much of this traffic consists of **collective operations**, in which all GPUs of a job take part. [[Collective Communication]] explains how they work; here it is enough to know what they do:

- **All-reduce**: add up one tensor over all GPUs and give every GPU the sum.
- **All-gather**: each GPU holds one piece, and afterwards every GPU has all the pieces.
- **Reduce-scatter**: add up over all GPUs, but leave each GPU with only one piece of the sum.
- **All-to-all**: every GPU sends a different piece to every other GPU.

These are the kinds of data that move, and how much of each:

- **Input batches**, from CPU memory to the GPU, every step. The amount is small: a batch of 256 images of 224 × 224 pixels and 3 colours in fp32 is 256 × 224 × 224 × 3 × 4 bytes ≈ 154 MB.
- **Gradients** in [[Data Parallelism|data-parallel]] training, where every GPU has a full copy of the model and its own part of the batch. The copies must stay equal, so each step has one all-reduce of all gradients. For $$N$$ bytes of gradients each GPU sends about $$2N$$ bytes, as the example at the end of this note shows. A 7B model in bf16 has $$N = 7 \times 10^9 \times 2 = 14 \times 10^9$$ bytes, or 14 GB.
- **Weight shards** in [[ZeRO and FSDP|FSDP]], where each GPU stores only a part (a shard) of the weights. Every layer's weights are all-gathered before the forward pass and again before the backward pass, and the gradients are reduce-scattered. Each of the three sends about $$N$$ bytes, $$3N$$ in all, 1.5 times the $$2N$$ of data parallelism.
- **Activations** in [[Tensor and Pipeline Parallelism|tensor parallelism]]: each GPU computes a part of every matrix multiplication, so the partial results must be added up by several all-reduces in every layer. Each one carries an activation with one vector of the model's width per token. The next multiplication needs the sum, so the GPUs wait during these transfers; gradients, in contrast, can travel while other layers are being computed.
- **Token vectors** in [[Mixture of Experts|mixture-of-experts]] layers: each token is sent to the GPU that holds the expert chosen for it, and the result is sent back (two all-to-alls). In large [[Inference Serving|inference]] systems, **KV caches** also move between servers, when one server reads the prompt and another writes the answer.

So the question "is my link fast enough?" has no single answer. Compare two times: how long the link needs for the bytes of one step, and how long the GPUs compute in that step. The example at the end does this for four machines.

## A ladder of bandwidths
The links from fastest to slowest, as approximate peak numbers per GPU and per direction (a link carries the same amount in both directions at once; datasheets often add the two and call it "total" or "bidirectional" bandwidth). PCIe and NVLink connect devices inside a server. InfiniBand and Ethernet are networks between servers, and XDR, NDR and HDR are generations of InfiniBand, from new to old. The sections below explain each of them.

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

Network speeds are quoted in gigabits (Gb) per second. A byte has 8 bits, so divide by 8 for gigabytes: 400 Gb/s is 50 GB/s. All numbers in the table are peaks; in practice a collective reaches perhaps 70–90% of them when the link works as it should.

## PCIe
**PCIe** (PCI Express) is the standard connection between the CPU and the devices plugged into the computer: GPUs, network cards and fast solid-state disks (NVMe drives). A link is made of **lanes**. Each lane has one pair of wires for each direction and sends its bits one after another; a GPU slot has 16 lanes, written **x16**. Each generation doubles the speed per lane: about 1 GB/s per lane per direction for PCIe 3.0, 2 GB/s for 4.0, 4 GB/s for 5.0, 8 GB/s for 6.0. So an x16 slot of generation 4 carries 16 × 2 = 32 GB/s each way.

The lanes start at the CPU, in a part called the *root complex*, and their number is fixed. Desktop CPUs provide around 20–24 lanes, too few for two GPUs at x16 (32 lanes), so a desktop with two GPUs typically runs each at x8, half speed. Workstation and server CPUs provide 64–128 lanes, enough for several GPUs at x16 plus network cards. Servers with many GPUs also use **PCIe switches**, chips that connect several devices to one x16 link toward the CPU. GPUs under the same switch can send data to each other without going through the CPU, but they share that one link when they send to anything else. If four GPUs under one switch read from CPU memory at the same time over PCIe 4.0, each gets about 32 / 4 = 8 GB/s.

When the computer starts, the card and the slot agree on the highest generation and width that both support. You can check what each GPU got:

```bash
nvidia-smi --query-gpu=index,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
```

An idle GPU drops to a lower PCIe generation to save power, so read `gen.current` while a job is running. A `width.current` of 8 where `width.max` is 16 means that only half the lanes are in use, because of the slot or of a riser cable (an extension cable between slot and card).

### Host-to-device copies and pinned memory
In CUDA's language the computer around the GPU is the *host*, with the CPU and its memory, and the GPU is the *device*. Copies between the two memories are done by special units of the GPU, its **copy engines**, using DMA (direct memory access): the engine reads host memory by itself while the GPU's cores and the CPU do other work. For this the data must stay at a fixed place in the memory chips. The operating system normally may move a program's memory in small blocks called pages, or write them out to disk when memory runs short (*swapping*); such memory is called *pageable*. **Pinned** (page-locked) memory is memory that the operating system has promised to leave in place.

A copy from pageable memory therefore takes two steps: the CPU first copies the data into a pinned buffer that belongs to the driver, and from there the copy engine moves it to the GPU. The first step costs CPU time, and the program has to wait for it (the copy is *synchronous*).

In PyTorch the fix is two flags that belong together:

```python
loader = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=8, pin_memory=True)
for x, y in loader:
    x = x.to("cuda", non_blocking=True)   # async DMA from pinned memory
    y = y.to("cuda", non_blocking=True)
    loss = model(x, y)                     # queued on the same CUDA stream, runs after the copy
```

`pin_memory=True` makes the loader put each batch in pinned memory; `non_blocking=True` lets the CPU go on and queue the next work instead of waiting for the copy. This is safe here because copy and model run on the same *stream*, a queue whose jobs the GPU executes in order. The 154 MB image batch above takes $$0.154 / 25 \approx 0.006$$ s, or 6 ms, at 25 GB/s, a realistic speed for PCIe 4.0. That is small next to a training step of hundreds of milliseconds, but the GPU only waits during it, unless the next batch is copied while the current one is still being computed. From pageable memory it takes longer because of the extra step. For a model whose steps are a few milliseconds, the input copy can become the bottleneck ([[Monitoring GPUs]] shows how to spot that). Do not pin tens of GB: pinned pages cannot be written out to disk, so other programs on the machine may run out of memory.

### GPU to GPU over PCIe
Two GPUs on PCIe can copy directly into each other's memory (**peer-to-peer**, P2P) when the board and the driver allow it; the best case is two GPUs under the same PCIe switch. P2P may be impossible when the GPUs belong to different CPUs of a server with two CPU chips (two *sockets*), and the driver disables it on some consumer cards. The data then goes GPU → host memory → GPU. That is two copies instead of one, so the transfer runs well under the PCIe peak. You can ask PyTorch:

```python
import torch
print(torch.cuda.can_device_access_peer(0, 1))   # True if GPU 0 can read/write GPU 1 directly
```

## NVLink
**NVLink** is NVIDIA's own link between GPUs, separate from PCIe. Each GPU has several NVLink ports, and the bandwidth of the GPU is their sum. In NVLink 3 and 4 one link carries 25 GB/s each way, so an A100 with 12 links has 12 × 25 = 300 GB/s each way and an H100 with 18 links has 18 × 25 = 450 GB/s. Blackwell's NVLink 5 doubles the speed of each link to 50 GB/s: 18 links give 900 GB/s each way, the 1.8 TB/s in total of the table. Rubin's NVLink 6 doubles the number of links to 36, and the rack sold today reaches 3 TB/s in total.

How the links are wired decides which GPUs can exchange data fast:

- **Bridges on workstation cards.** The RTX A5000 and A6000 (and the GeForce RTX 3090) have an NVLink connector on top. A bridge, a small connector plugged onto two neighbouring cards, joins exactly **two** cards at about 56 GB/s each way. That pair has 1.8 times the bandwidth of PCIe 4.0, while every other pair in the computer still uses PCIe. NVLink was dropped from the following generation of consumer and workstation cards (the RTX 40 series and the RTX 6000 Ada have none).
- **NVLink + NVSwitch in HGX/DGX servers.** HGX is NVIDIA's board with 8 GPUs, which other companies build into servers; DGX is NVIDIA's own complete server. There, each GPU's links go to **NVSwitch** chips on the board, which pass data from any GPU to any other. One pair can use the full 300 (A100) or 450 (H100) GB/s each way, and so can all eight GPUs at the same time. These 8 GPUs form one **NVLink domain**.
- **Rack-scale domains.** With Blackwell, the NVLink switches can also sit in separate boxes inside the rack, the cabinet that holds the servers, so that the whole rack forms one domain: the GB200 NVL72 connects 72 GPUs at full NVLink speed. In such a domain tensor parallelism, or the experts of a mixture-of-experts model, can be spread over up to 72 GPUs instead of 8 before any of this traffic has to use the slower network.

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
<figcaption>Figure 1. Left: in an 8-GPU HGX server every GPU connects to the NVSwitch chips, so all pairs communicate at full NVLink speed, and each GPU has its own network card. Right: in a 4-GPU workstation each GPU is connected to the CPU over PCIe; NVLink bridges make two fast pairs, but traffic between the pairs crosses PCIe, so a ring over all four GPUs (each passing data to the next) runs at PCIe speed.</figcaption>
</figure>

The right-hand picture shows why bridges do not speed up a collective over all four GPUs. Data that goes around the ring 0 → 1 → 2 → 3 → 0 takes the bridge from 0 to 1 and from 2 to 3, but PCIe from 1 to 2 and from 3 to 0, and the slowest of these hops sets the speed. Bridges help jobs on 2 GPUs. They also help when a 4-GPU job puts its heaviest traffic, such as tensor parallelism between two GPUs, on a bridged pair.

## Links between servers
Once a job runs on several servers, the GPUs exchange data through **network interface cards** (NICs), the cards that connect a server to a network. Large training clusters use **InfiniBand**, a network made for clusters (200 Gb/s HDR or 400 Gb/s NDR per port is common, 800 Gb/s XDR on the newest), or **RoCE** (RDMA over Converged Ethernet), which gives ordinary Ethernet hardware the same ability. That ability is **RDMA**, remote direct memory access: the NIC writes straight into the other machine's memory, and neither the CPU nor the operating system there handles the data. Starting a transfer then takes only a few microseconds, and the CPUs have almost no work with it.

Two further steps let GPUs use this network at full speed:

- **GPUDirect RDMA.** The NIC reads and writes GPU memory directly over PCIe, instead of the data being copied to host memory first and then sent. It works best when the NIC and the GPU are under the same PCIe switch, because the data then does not have to pass through the CPU.
- **One NIC per GPU.** HGX servers pair each GPU with its own NIC (eight per server), so the eight GPUs can each send at full network speed in parallel. With 400 Gb/s ports each GPU gets 50 GB/s and the server 8 × 50 = 400 GB/s in total. That is still 9 times less than NVLink inside an H100 server, where each GPU gets 450 GB/s.

Figure 2 shows how these pieces form a cluster: NVLink domains of 8 GPUs, joined by InfiniBand switches. A *node* is one server of the cluster.

<figure class="nb-fig">
<img src="/assets/img/notebook/interconnects-h100-cluster.png" alt="Diagram of an H100 cluster: two nodes, each with eight H100 GPUs fully connected to four NVLink switches, linked upward to InfiniBand leaf switches, which connect to InfiniBand spine switches, with annotations explaining nodes, NVLink switches, leaf and spine switches and the fat-tree topology." width="680" loading="lazy">
<figcaption>Figure 2. A typical H100 cluster. Inside each node (an NVLink domain), eight GPUs reach each other through NVLink switches (NVLS, green). Between nodes, the data goes through two levels of InfiniBand switches (IBS): each node connects to leaf switches, and these connect to spine switches above them. This arrangement is called a fat tree. It has as much bandwidth at the top as at the bottom, so any half of the nodes can send to the other half at full network speed (full bisection bandwidth). Two switch levels are enough for one or two thousand GPUs; larger clusters add a third. Everything that leaves the node moves at network speed, 9 times slower than NVLink with 400 Gb/s ports.
<span class="nb-credit">Source: Austin et al. (2025), <a href="https://jax-ml.github.io/scaling-book/gpus/">How to Scale Your Model</a>, "How to Think About GPUs". MIT.</span></figcaption>
</figure>

A lab server often has just one Ethernet port of 10 or 25 Gb/s, which is 1.25 or about 3 GB/s for all its GPUs together. Training on several such servers is practical only for jobs that exchange data rarely.

## Reading the topology with nvidia-smi
To see how the GPUs in a machine are connected, run

```bash
nvidia-smi topo -m
```

It prints a matrix with one row and one column per GPU (and per NIC, if present), and two more columns about the CPU. In a server with two CPU chips, each chip has its own part of the main memory; a chip together with its memory is called a *NUMA node* (NUMA: non-uniform memory access), and reaching the other chip's memory takes longer. The two columns name the CPU cores and the NUMA node closest to each GPU, its *affinity*. Each cell names the path between two devices. The table lists the codes from best to worst; a *PCIe bridge* in it is a junction inside a PCIe switch, and a *host bridge* is the point where PCIe lanes enter the CPU:

| code | path between the two devices |
|---|---|
| NV# | a bonded set of # NVLinks (direct, or through NVSwitch) |
| PIX | at most one PCIe bridge (for example the same PCIe switch) |
| PXB | several PCIe bridges, without going through the CPU |
| PHB | through a PCIe host bridge, typically the CPU |
| NODE | through the interconnect between PCIe host bridges within one NUMA node |
| SYS | across CPU sockets (the link between NUMA nodes) |
| X | the device itself |

An 8-GPU H100 HGX server shows NV18 between every pair of GPUs (NV12 on an A100 server): each GPU can use all its 18 (or 12) links to reach any other GPU through NVSwitch. A 4-GPU workstation with two bridged pairs might look like this (an illustration, with fewer columns than the real output; the number after NV depends on the card, and NV4 means that the bridge carries 4 links):

```text
        GPU0    GPU1    GPU2    GPU3    CPU Affinity    NUMA Affinity
GPU0     X      NV4     NODE    NODE    0-31            0
GPU1    NV4      X      NODE    NODE    0-31            0
GPU2    NODE    NODE     X      NV4     0-31            0
GPU3    NODE    NODE    NV4      X      0-31            0
```

GPUs 0 and 1 are a bridged pair, and so are GPUs 2 and 3; any other pair goes through the CPU's PCIe host bridges. On a server with two CPU chips you will also see SYS: the data crosses from one CPU to the other, the slowest path inside a machine. The affinity columns say that CPU cores 0 to 31 are closest to these GPUs. If the data loader's worker processes run on the other CPU instead, every batch takes an extra hop from one CPU to the other.

This tells you two things in practice. If you use two GPUs of such a machine, pick a bridged pair with the environment variable `CUDA_VISIBLE_DEVICES=0,1` (not `0,2`), which decides which GPUs a program sees. Also set `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so that these numbers mean the same GPUs as in `nvidia-smi`: by default CUDA puts the fastest GPU first, and on a machine with different cards the two orders can differ. And if the machine has NICs, look for GPU-NIC pairs marked PIX or PXB: their path does not go through the CPU, which is what GPUDirect RDMA needs to be fast.

## How NCCL picks the path
PyTorch's `torch.distributed` sends collectives through **NCCL** (NVIDIA Collective Communications Library). At start-up NCCL reads the topology (which devices are connected, and how), as `nvidia-smi topo -m` does. It then looks for the fastest path between the GPUs. Inside a server that is NVLink where present, then PCIe P2P, then copies through a part of host memory that the processes share. Between servers it is InfiniBand with GPUDirect RDMA if available, and otherwise TCP, the ordinary network protocol of the internet, which the operating system handles.

Over these paths NCCL builds **rings**, in which each GPU passes data to the next, and **trees**, in which the data is combined from many GPUs toward one and then sent back. For each collective it chooses between them, mainly by the size of the message. With a ring, every GPU sends the smallest possible number of bytes, which is best for large messages. With a tree, fewer steps have to follow one another, which is best for small messages or many nodes, where the delay of each step counts more than the bytes. The comparison is derived in [[Collective Communication#A cost model with latency and bandwidth|Collective Communication]].

To see what it chose, set an environment variable when you start the job. Here `torchrun`, PyTorch's launcher, starts `train.py` with one process for each of 4 GPUs; `tee` also saves the output to a file, and `grep` prints the lines about the paths:

```bash
NCCL_DEBUG=INFO torchrun --nproc_per_node=4 train.py 2>&1 | tee nccl.log
grep -E "via|NET/" nccl.log | head      # which transport each channel uses
```

Lines such as `via P2P/IPC` or `via P2P/direct pointer` mean direct GPU-to-GPU copies (NVLink or PCIe P2P), and `via SHM` means copies through shared host memory. `NET/IB` means that traffic between nodes uses InfiniBand, and `NET/Socket` that it uses TCP. When training becomes ten times slower on two nodes, an unexpected `NET/Socket` is a common cause: if the traffic falls from a 200 Gb/s InfiniBand port to a 10 Gb/s Ethernet port, each transfer takes 20 times longer. A few other variables are useful for finding faults (not for everyday use). `NCCL_P2P_DISABLE=1` and `NCCL_IB_DISABLE=1` turn off P2P or InfiniBand; if the job works without it, you know where the fault is. `NCCL_SOCKET_IFNAME` names the network card that TCP should use.

To measure a link instead of guessing, use NVIDIA's `nccl-tests`, small programs that time a collective for a range of message sizes:

```bash
./build/all_reduce_perf -b 8M -e 4G -f 2 -g 4     # all-reduce from 8 MB to 4 GB, doubling, on 4 GPUs
```

It reports two bandwidths. *algbw* is the message size divided by the time. But in a ring all-reduce over $$p$$ GPUs each GPU sends more than the message size, $$2(p-1)/p$$ times as much (the next section shows why), and *busbw* is algbw multiplied by this factor. For example, if 4 GPUs need 0.1 s for a 2 GB message, algbw is 2 / 0.1 = 20 GB/s, the factor is 2 · 3/4 = 1.5, and busbw is 30 GB/s. So busbw is the bandwidth that the links really reached, and you can compare it with the table of bandwidths above: 30 GB/s is close to the 32 of PCIe 4.0.

## All-reducing 7B gradients on four kinds of machine
How long does one all-reduce of a 7B model's bf16 gradients take ($$N = 14$$ GB), and does it matter? Use the ring all-reduce. The $$p$$ GPUs pass data around a circle, and the gradients are cut into $$p$$ pieces of size $$N/p$$. The pieces go around twice: once to be added up, and once to hand out the finished sums. On each of the two trips a piece makes $$p - 1$$ hops to reach all $$p$$ GPUs, and all GPUs send at the same time, so every GPU sends $$p - 1$$ pieces per trip. In total it sends $$2 \, (p - 1)$$ pieces of $$N/p$$ bytes, which is

$$
2 \, \frac{p - 1}{p} \, N
$$

bytes ([[Collective Communication#Counting the bytes|derived here]]). The slowest link on the circle sets the pace. The time is therefore the number of bytes divided by that link's per-direction bandwidth $$\beta$$; we ignore the latency, the fixed delay of microseconds at the start of each transfer, because moving 14 GB takes far longer.

**Two GPUs over PCIe 4.0** ($$p = 2$$, $$\beta \approx 32$$ GB/s): each GPU sends $$2 \cdot \tfrac{1}{2} \cdot 14 = 14$$ GB, so

$$
\frac{14\ \text{GB}}{32\ \text{GB/s}} \approx 0.44 \text{ s}.
$$

**Two RTX A6000s with an NVLink bridge** ($$\beta \approx 56$$ GB/s): the same 14 GB over the faster link, $$14 / 56.25 \approx 0.25$$ s.

**Four GPUs over PCIe 4.0** ($$p = 4$$): $$2 \cdot \tfrac{3}{4} \cdot 14 = 21$$ GB per GPU, $$21 / 32 \approx 0.66$$ s, and in practice slower, because the four GPUs share the CPU's PCIe paths.

**Eight A100s with NVLink and NVSwitch** ($$p = 8$$, $$\beta \approx 300$$ GB/s): $$2 \cdot \tfrac{7}{8} \cdot 14 = 24.5$$ GB, $$24.5 / 300 \approx 82$$ ms.

**Two servers of 8 A100s over 200 Gb/s InfiniBand**, one NIC per GPU ($$\beta \approx 25$$ GB/s between servers). One ring through all 16 GPUs (a flat ring, which treats all of them alike) would run at the speed of its slowest link, the network, and take $$2 \cdot \tfrac{15}{16} \cdot 14 / 25 \approx 1.05$$ s. A hierarchical all-reduce first works inside each server and so sends less over the network; NCCL reaches the same effect. The hierarchical version has three steps:

1. **Inside each server**, a reduce-scatter over NVLink adds up the gradients of the eight GPUs and leaves each GPU with one eighth of the sum, $$14/8 = 1.75$$ GB. This takes $$\tfrac{7}{8} \cdot 14 / 300 \approx 41$$ ms.
2. **Between the servers**, each GPU all-reduces its 1.75 GB with its partner in the other server. The eight NICs work in parallel, so this takes $$2 \cdot \tfrac{1}{2} \cdot 1.75 / 25 = 70$$ ms.
3. **Inside each server**, an all-gather over NVLink gives every GPU all eight finished pieces. This takes another 41 ms.

Together that is about 150 ms, about seven times faster than the flat ring.

Now compare this with the time for the compute. Training costs about 6 FLOPs per parameter and token ([[Comparing GPUs#Training time from FLOPs and MFU|explained here]]). With 16K = 16,384 tokens per GPU per step, a step costs $$6 \cdot 7 \times 10^9 \cdot 16{,}384 \approx 6.9 \times 10^{14}$$ FLOPs per GPU. At 40% MFU, that is, at 40% of the peak rate, an A100 does 125 TFLOP/s and needs about 5.5 s, and an A6000 does 62 TFLOP/s and needs about 11 s. The last column divides the all-reduce time by the time of the whole step, if the all-reduce starts only after the compute has finished (no overlap):

| setup | all-reduce | compute per step | communication share (no overlap) |
|---|---|---|---|
| 2 × A6000, PCIe 4.0 | ≈ 0.44 s | ≈ 11 s | ≈ 4% |
| 2 × A6000, NVLink bridge | ≈ 0.25 s | ≈ 11 s | ≈ 2% |
| 8 × A100, NVSwitch | ≈ 0.08 s | ≈ 5.5 s | ≈ 1.5% |
| 2 × 8 A100, 200 Gb/s IB | ≈ 0.15 s | ≈ 5.5 s | ≈ 3% |

(The full training state of a 7B model is 112 GB, at 16 bytes per parameter, more than any one of these cards holds. [[ZeRO and FSDP|Sharded]] over eight A100s it is 14 GB per card, but over two A6000s still 56 GB, more than their 48, so read the first two rows as a comparison of links. Sharding the optimizer state and gradients sends the same bytes, as a reduce-scatter plus an all-gather, so the times carry over; sharding the weights as well sends about 1.5 times as many.)

So for data parallelism with this many tokens per GPU, even PCIe costs only a few percent of the step. And DDP, PyTorch's data-parallel training, hides part of that time, because it sends the gradients of the last layers while the backward pass still computes those of the earlier ones. This is not true of every job. The share of communication grows in three cases:

- **Small per-GPU batches or small, fast models**: the compute per step shrinks, but the gradient bytes do not depend on the batch. With 1,024 tokens per GPU instead of 16,384, the A6000 computes for only 0.7 s, and the 0.44 s over PCIe are 39% of the step.
- **Tensor parallelism**: activations are exchanged several times per layer and the compute cannot go on until they arrive, so it needs the hundreds of GB/s of NVLink ([[Tensor and Pipeline Parallelism#Why tensor parallelism stays inside a node|Why tensor parallelism stays inside a node]]). Over PCIe, splitting one model across GPUs this way can end up slower than a single GPU.
- **Slow networks between nodes**: a 10 Gb/s link takes $$14 / 1.25 \approx 11$$ s for an all-reduce between 2 GPUs in different servers, as long as the 11 s of compute on an A6000, so the step takes twice as long.

To plan a job, put the communication that the compute has to wait for most often (tensor parallelism) on the fastest links. Put data parallelism, and pipeline parallelism, where each GPU holds a few consecutive layers and passes its activations on, on the slower ones. Then check with `nvidia-smi topo -m` and `NCCL_DEBUG=INFO` that the links you think you have are the ones in use.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">How long does a ring all-reduce of a 7B model's bf16 gradients ($$N = 14$$ GB) take on eight H100s with NVLink 4 and NVSwitch (450 GB/s each way)?</summary>

Each GPU sends $$2 \cdot \tfrac{7}{8} \cdot 14 = 24.5$$ GB, and $$24.5 / 450 \approx 54$$ ms. A step with 16K tokens per GPU takes about $$6.9 \times 10^{14} / (0.4 \times 989 \times 10^{12}) \approx 1.7$$ s on an H100 at 40% MFU, so communication is about 3% of the step before any overlap.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Data parallelism over PCIe costs only a few percent of a 7B step. Why does tensor parallelism over the same PCIe link often end up slower than one GPU?</summary>

Data parallelism exchanges gradients once per step and can overlap that with the backward pass. Tensor parallelism all-reduces activations several times in every layer, and the next matmul cannot start until they arrive, so every transfer makes the step longer. Each GPU also has less to compute, because the multiplications are split. Only hundreds of GB/s, as with NVLink, keep the transfers short enough. So tensor parallelism is kept among GPUs joined by NVLink: usually one server, or one rack such as the NVL72.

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

Run with `NCCL_DEBUG=INFO` and look at the lines that contain `NET/`. `NET/Socket` instead of `NET/IB` means that NCCL did not find a working InfiniBand connection and uses TCP over Ethernet instead, a common cause of this slowdown ([How NCCL picks the path](#how-nccl-picks-the-path)).

</details>

## Learn more
- [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/): the environment variables section explains `NCCL_DEBUG`, `NCCL_P2P_DISABLE`, `NCCL_IB_DISABLE` and `NCCL_SOCKET_IFNAME`.
- [nccl-tests](https://github.com/NVIDIA/nccl-tests): the benchmark suite; its performance notes define algbw and busbw.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on collectives and on GPU networking, with NVLink and InfiniBand costs worked into parallelism choices.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): how data, tensor and pipeline parallelism use intra-node and inter-node bandwidth, with measurements.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): the sections on page-locked host memory, asynchronous copies and peer-to-peer memory access.
