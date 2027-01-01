---
title: Comparing GPUs
updated: 2027-01-01
order: 5
tags: [hardware, gpu]
aliases: [GPU Generations, A100, H100, A6000, A5000, Which GPU, VRAM, GPU Memory]
---
> **Why it matters.** The same training script can run five times faster on one GPU than on another, or not start at all because the model does not fit. Three numbers on a spec sheet decide almost all of it: how much memory the card has (VRAM), how fast that memory is (bandwidth), and how many matrix FLOPs it can do in the precision you use. Learn to read them and you can predict, before renting anything, whether a job fits, how long it will take, and which card is worth its price. New products come out every year, but you can compare them in the same way.

**Builds on:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]] · [[Floating-Point Numbers]] · [[Mixed-Precision Training]]<br>**Leads to:** [[NVLink, PCIe and Interconnects]] · [[FLOPs and Memory of a Transformer]] · [[Fine-Tuning and LoRA]] · [[Inference Serving]] · [[Monitoring GPUs]]
{: .nb-path}

## Same script, different speeds
Suppose you fine-tune a model on an RTX A5000 at your lab, then on an A100 in the cluster, then on an H100 in the cloud. The epoch time drops each time, by a lot. Why?

A GPU is not one speed. A training step mixes large matrix multiplications, which are limited by arithmetic, with elementwise operations and small-batch work, which are limited by how fast bytes come out of memory ([[Arithmetic Intensity and the Roofline Model|the roofline]]). On top of that, the job either fits in the card's memory or it does not. So to compare cards, ask a few questions:

1. **Does it fit?** Memory capacity, the VRAM.
2. **How fast are the matmuls?** Tensor Core throughput in your precision (bf16, fp8, ...).
3. **How fast is memory?** Bandwidth, which rules decoding, normalization, attention without fusion, and small batches.
4. **How fast can several cards talk?** The interconnect, which rules multi-GPU training ([[NVLink, PCIe and Interconnects]]).
5. **Does the software run well on it?** CUDA, cuDNN, NCCL and kernel libraries such as [[FlashAttention]] are tuned first for NVIDIA's newest datacenter chips.

The rest of this note goes through these in order and then works out concrete numbers for real cards.

## What VRAM is
**VRAM** (video RAM, the name survives from graphics) is the GPU's own memory, soldered on the card next to the chip. It is separate from the computer's main memory (system RAM, attached to the CPU). The GPU's compute units can only work on data that is in VRAM; anything in system RAM must first be copied over the PCIe bus, which is about 60 times slower than the VRAM itself (32 GB/s for PCIe 4.0 x16 against about 2 TB/s for an A100's memory). That is why `model.to("cuda")` and `batch.to("cuda")` exist: they are explicit copies from one memory to the other.

Two kinds of VRAM exist:

- **GDDR** (GDDR6, GDDR6X, GDDR7) on consumer and workstation cards: chips placed around the GPU on the circuit board, connected by a bus a few hundred bits wide (384 bits on the RTX A6000). Cheap and large, moderate bandwidth: about 0.77 TB/s on an RTX A6000, about 1 TB/s on an RTX 4090.
- **HBM** (high-bandwidth memory: HBM2e, HBM3, HBM3e, HBM4) on datacenter cards: stacks of DRAM dies placed right beside the GPU die on the same package, connected by thousands of wires (a 5120-bit interface on the A100). Expensive, and the reason a datacenter card has 2–8 TB/s, or about 20 TB/s with HBM4 in 2026.

`nvidia-smi` shows VRAM as "Memory-Usage", for example `30512MiB / 81920MiB` ([[Monitoring GPUs]] reads every field).

### What fills it during training
For [[Mixed-Precision Training|mixed-precision]] training with Adam, a model with $$N$$ parameters needs, per parameter:

- bf16 weights: 2 bytes;
- bf16 gradients: 2 bytes;
- fp32 master weights: 4 bytes;
- Adam's first and second moments in fp32: 4 + 4 bytes.

Total:

$$
2 + 2 + 4 + 4 + 4 = 16 \text{ bytes per parameter},
$$

so a 7B model needs $$7 \times 10^9 \times 16 = 112$$ GB before anything else. On top of that come

- **activations** saved for the backward pass, which grow with batch size times sequence length (for a Transformer, see [[FLOPs and Memory of a Transformer]]); often the largest item for big batches or long sequences;
- **the CUDA context**: a few hundred MB per process for the driver, kernels and libraries, taken as soon as the process touches the GPU;
- **the allocator's cache**: PyTorch keeps freed blocks reserved for reuse instead of returning them to the driver, so `nvidia-smi` shows more memory in use than `torch.cuda.memory_allocated()` reports; `torch.cuda.memory_reserved()` gives the cached total. Fragmentation can leave free memory in pieces too small for a big tensor.

### What fills it during inference
Serving needs the weights (2 bytes per parameter in bf16, about 0.5 in 4-bit [[Quantization|int4]]) plus the [[KV Cache]]. This cache exists because every new token looks back at all earlier tokens: for each token of the conversation, every attention head in every layer stores two vectors, a key and a value, so that they need not be computed again.

Count this for a 7B model with 32 layers and 32 KV heads of size 128 in bf16. The factors below are 2 vectors (key and value), 32 layers, 32 heads, 128 numbers per vector and 2 bytes per number:

$$
2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 \text{ bytes} = 524{,}288 \text{ bytes} = 0.5 \text{ MiB per token}.
$$

One 4096-token conversation therefore holds 2 GiB of cache, and the cache grows with batch size and context length. No optimizer state, no gradients, small activations: inference needs roughly one eighth of the memory of training the same model.

### "CUDA out of memory"
The error means one allocation could not be satisfied: the sum of everything above, at its peak (usually during the backward pass), exceeded the card. The first fixes, in the order to try them:

1. **Smaller micro-batch** with gradient accumulation to keep the effective batch size: activations shrink linearly, the math stays the same.
2. **bf16 autocast** if you train in fp32: halves activations and speeds up the matmuls.
3. **[[Activation Checkpointing]]**: store a few activations and recompute the rest, at the cost of about one extra forward pass, a third more compute per step.
4. **Fewer trainable parameters**: [[Fine-Tuning and LoRA|LoRA]] removes most of the 14 bytes per parameter that are not the weights; QLoRA also shrinks the weights to 4 bits.
5. **Shard across GPUs**: [[ZeRO and FSDP]] split weights, gradients and optimizer state over the cards.
6. **Fragmentation**: if reported free memory is large but allocation still fails, setting `PYTORCH_ALLOC_CONF=expandable_segments:True` often helps (before PyTorch 2.10 the variable was called `PYTORCH_CUDA_ALLOC_CONF`, a name that still works).

Also check that no other process holds the card (`nvidia-smi` lists them) and that you did not keep references to tensors across steps, such as accumulating `loss` instead of `loss.item()` for logging, which keeps every step's graph alive.

## Tensor Cores and precision
Almost all the FLOPs on a modern GPU come from [[How a GPU Works#Tensor Cores|Tensor Cores]], which multiply small matrix tiles in one instruction. Their speed depends on the input precision, and each generation added a faster, narrower format:

- **fp32 without Tensor Cores** is the slow baseline: an A100 does about 19.5 TFLOP/s on its ordinary cores, against 312 in bf16.
- **TF32** (Ampere onward) keeps fp32's 8-bit exponent but only 10 mantissa bits, so fp32 code can use Tensor Cores at half the bf16 rate (about 156 TFLOP/s dense on an A100). PyTorch uses it for fp32 matmuls after `torch.set_float32_matmul_precision("high")`.
- **bf16 / fp16** (bf16 from Ampere onward): the standard training precision, full Tensor Core rate. [[Floating-Point Numbers|bf16]] has fp32's range, so no loss scaling is needed.
- **fp8** (Hopper onward, also on consumer Ada cards): twice the bf16 rate. Two formats, E4M3 for weights and activations and E5M2 for gradients, with per-tensor scale factors managed by NVIDIA's Transformer Engine library.
- **fp6 / fp4** (Blackwell onward): fp6 runs at the fp8 rate and only saves memory; fp4 is two to three times as fast as fp8. Both are used mainly for inference; NVIDIA has also published a recipe for training in 4 bits (NVFP4).

A precision only helps if your code uses it. A model trained in plain fp32 on an H100 without TF32 runs on the slow fp32 path and wastes most of the chip. On cards older than Ampere (V100, RTX 20xx) there is no bf16 at all; fp16 needs loss scaling there.

### Reading a peak number
A spec sheet's peak is just a product:

$$
\text{peak} = (\text{number of SMs}) \times (\text{multiply-adds per SM per clock}) \times 2 \times (\text{clock rate}),
$$

where the 2 counts a multiply-add as two FLOPs. For dense bf16:

| GPU | SMs | bf16 multiply-adds per SM per clock | boost clock | peak |
|---|---|---|---|---|
| RTX A5000 | 64 | 512 | 1.695 GHz | ≈ 111 TFLOP/s |
| RTX A6000 | 84 | 512 | 1.80 GHz | ≈ 155 TFLOP/s |
| A100 SXM | 108 | 1024 | 1.41 GHz | ≈ 312 TFLOP/s |
| H100 SXM | 132 | 2048 | 1.83 GHz | ≈ 989 TFLOP/s |

Check one row: $$108 \times 1024 \times 2 \times 1.41 \times 10^9 \approx 3.12 \times 10^{14}$$. The table shows where the gaps come from. The A6000 and A100 are both Ampere, but an A100 SM (the GA100 datacenter design) has twice the Tensor Core throughput of an A6000 SM (the GA102 design shared with GeForce cards). Hopper doubles it again per SM and adds more SMs.

Three caveats when reading any datasheet:

- **Dense versus sparse.** NVIDIA's tables often print a number "with sparsity" that is twice the dense one: it assumes 2:4 structured sparsity (two of every four weights are zero), which ordinary training does not use. An A100's "624 TFLOP/s bf16" is 312 dense. Always compare dense numbers.
- **Boost clocks.** The peak assumes the maximum boost clock. Under sustained load the card may clock lower when it hits its power or temperature limit, especially in a hot workstation.
- **Peak is not achieved.** Real training reaches some fraction of it, the model FLOPs utilization (MFU, [[FLOPs and Memory of a Transformer#Utilization (MFU)|MFU]]), often 30–50% for well-tuned large runs.

The fp32 numbers without Tensor Cores do not follow the same pattern: an RTX A6000 does about 38.7 TFLOP/s fp32 there, twice an A100's 19.5. Code that cannot use Tensor Cores can run faster on a workstation card.

## Why decoding depends on memory bandwidth
Bandwidth is how many bytes per second move between VRAM and the chip. It matters whenever a kernel does little arithmetic per byte: elementwise ops, normalization, small matrix-vector products. The clearest case is LLM decoding at batch size 1, where every weight is read once per generated token and used for about one multiply-add ([[Memory Hierarchy and Bandwidth#How fast can a 7B model talk?|How fast can a 7B model talk?]]). Then

$$
\text{tokens per second} \le \frac{\text{memory bandwidth}}{\text{bytes of weights}} ,
$$

and the FLOP rate does not appear at all.

The ratio of the two speeds is the **ridge point** of the roofline, the arithmetic intensity (FLOPs per byte) a kernel needs to be compute-bound: about 145 for an A5000, 202 for an A6000, 156 for an A100 and 295 for an H100. The H100's high ridge means that compute grew faster than bandwidth, so more of a typical workload is memory-bound there, and fusion and larger batches matter more.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a6000","op":"matvec","size":4096}'></div>
<figcaption>Try it: batch-1 decoding (matrix × vector) on an RTX A6000 sits far left of the ridge, so its time is set by the 0.77 TB/s of GDDR6. Switch the GPU to the A100 or H100: the point rises in proportion to bandwidth, not to the much larger jump in peak FLOP/s. Then pick "matmul" with a large size to see the compute roofs instead.</figcaption>
</figure>

## Consumer, workstation and datacenter cards
NVIDIA sells the same generation in three tiers.

- **Consumer GeForce** (RTX 3090, 4090, 5090): cheapest FLOPs, 24 GB of GDDR on the 3090 and 4090 and 32 GB on the 5090, gaming coolers. The RTX 4090 does about 165 TFLOP/s dense bf16 and 1 TB/s, which is more compute than an A6000. The 3090 could take an NVLink bridge; the 40-series dropped NVLink. Driver licensing restricts use in datacenters.
- **Workstation RTX** (RTX A5000, A6000; later RTX 6000 Ada and the Blackwell RTX PRO cards): the same chip family as GeForce, but more memory (48 GB on the A6000, 96 GB on the RTX PRO 6000 Blackwell), optional ECC on the GDDR, blower coolers that push heat out of the case so four cards can sit side by side, lower power (230 W for the A5000, 300 W for the A6000 and the Max-Q version of the RTX PRO 6000), and certified drivers. The full RTX PRO 6000 is an exception: 600 W, with a flow-through cooler like a gaming card.
- **Datacenter** (A100, H100, H200, B200): a different chip design with more Tensor Core throughput per SM, HBM, ECC always on, passive heatsinks that rely on server fans (or liquid cooling), NVLink, and **MIG** (multi-instance GPU), which splits one card into up to 7 isolated smaller GPUs, useful for sharing a card among small jobs. No video outputs.

Datacenter cards come in two form factors. **SXM** modules sit on a baseboard (NVIDIA's HGX board holds 8) that wires every GPU into an NVLink switch fabric, and they get a higher power budget: about 400 W for the A100 SXM and up to 700 W for the H100 SXM. **PCIe** cards plug into ordinary server slots, run at lower power and clocks, and talk mostly over PCIe; the H100 PCIe has about 2 TB/s instead of 3.35 TB/s. "A100" or "H100" alone does not say which one you have; `nvidia-smi` prints the full name, for example "NVIDIA H100 80GB HBM3" for the SXM part.

## GPU generations
Each NVIDIA datacenter generation, roughly every two years, brought one or two new features that changed how models are trained.

- **Ampere (2020)**: A100 and the RTX 30 / RTX A-series. bf16 and TF32 on Tensor Cores (so mixed precision no longer needed loss scaling), 2:4 structured sparsity, MIG, NVLink 3 (600 GB/s total per A100).
- **Hopper (2022)**: H100 and H200. fp8 Tensor Cores with the Transformer Engine, about 3× the A100's dense bf16 rate, HBM3, NVLink 4 (900 GB/s total per GPU), and hardware for asynchronous data movement that kernels such as FlashAttention-3 use.
- **Blackwell (2024–25)**: B200, GB200, B300. fp4 and fp6 Tensor Cores, two dies in one package, larger HBM3e, NVLink 5 (about 1.8 TB/s per GPU), and rack-scale NVLink domains: a GB200 NVL72 rack connects 72 GPUs in one NVLink domain, where an HGX server connects 8.
- **Rubin (2026)**: HBM4 with more than twice Blackwell's memory bandwidth, NVLink 6 (3 TB/s per GPU), and extra compute that is mostly in low precision: about 1.8× a B200's dense bf16 rate, but 3.9× its fp8 rate. Like Blackwell, it is also sold as a 72-GPU rack, the Vera Rubin NVL72.

The consumer and workstation lines follow the same architectures a little later (Ada Lovelace for the RTX 40 series sits between Ampere and Blackwell and has fp8 but no NVLink).

## Four GPUs side by side
The cards you are most likely to meet, with dense numbers (all approximate):

| GPU | tier, architecture | VRAM | bandwidth | bf16 dense | fp32 (no Tensor Cores) | power | multi-GPU link |
|---|---|---|---|---|---|---|---|
| RTX A5000 | workstation, Ampere | 24 GB GDDR6 | 0.77 TB/s | 111 TFLOP/s | 27.8 TFLOP/s | 230 W | NVLink bridge, 2 GPUs |
| RTX A6000 | workstation, Ampere | 48 GB GDDR6 | 0.77 TB/s | 155 TFLOP/s | 38.7 TFLOP/s | 300 W | NVLink bridge, 2 GPUs |
| A100 80GB SXM | datacenter, Ampere | 80 GB HBM2e | 2.0 TB/s | 312 TFLOP/s | 19.5 TFLOP/s | 400 W | NVLink 3 + NVSwitch, 8 GPUs |
| H100 SXM | datacenter, Hopper | 80 GB HBM3 | 3.35 TB/s | 989 TFLOP/s (fp8 ≈ 1979) | 67 TFLOP/s | 700 W | NVLink 4 + NVSwitch, 8 GPUs |

From A5000 to H100, compute grows about 9× and bandwidth about 4.4×. Which ratio you see depends on your workload, which the next two examples make concrete. (The A100 40GB has 1.6 TB/s; the A100 80GB PCIe about 1.9 TB/s.)

### Decoding a 7B model, token-rate ceiling on each card
A 7B model in bf16 is 14 GB of weights. At batch size 1, each token reads all of them once:

| GPU | time to read 14 GB | tokens/s ceiling | with int4 weights (3.5 GB) |
|---|---|---|---|
| RTX A5000 | 18 ms | ≈ 55 | ≈ 220 |
| RTX A6000 | 18 ms | ≈ 55 | ≈ 220 |
| A100 80GB | 7 ms | ≈ 140 | ≈ 570 |
| H100 SXM | 4.2 ms | ≈ 240 | ≈ 960 |

For example, $$0.768 \times 10^{12} / (14 \times 10^9) \approx 55$$. The A6000 is no faster than the A5000 here, despite 40% more compute, because they have the same memory. The H100 is 4.4× faster than the A5000, not 9×. Real systems reach perhaps 60–80% of these ceilings. At larger batch sizes the weights are reused across requests and compute starts to matter ([[Inference Serving]]).

### Training time from FLOPs and MFU
Training cost is about $$6ND$$ FLOPs for $$N$$ parameters and $$D$$ tokens ([[FLOPs and Memory of a Transformer]]). Take a 1B-parameter model trained on 20B tokens (about the compute-optimal ratio of 20 tokens per parameter, [[Pretraining and Scaling Laws]]):

$$
6 \cdot 10^9 \cdot 2 \times 10^{10} = 1.2 \times 10^{20} \text{ FLOPs}.
$$

At 40% MFU, an A100 delivers $$0.4 \times 312 = 125$$ TFLOP/s, so

$$
\frac{1.2 \times 10^{20}}{1.25 \times 10^{14}\ \text{FLOP/s}} \approx 9.6 \times 10^5 \text{ s} \approx 11 \text{ days}.
$$

The same calculation for each card, assuming the same 40% MFU:

| GPU | one GPU | eight GPUs (ideal scaling) |
|---|---|---|
| RTX A5000 | ≈ 31 days | ≈ 3.9 days |
| RTX A6000 | ≈ 22 days | ≈ 2.8 days |
| A100 80GB | ≈ 11 days | ≈ 1.4 days |
| H100 SXM | ≈ 3.5 days | ≈ 0.44 days |

Here compute dominates, so the ratios follow the bf16 column. Two honest caveats: reaching 40% MFU on an H100 takes large matmuls and good kernels (smaller models often land lower), and "ideal scaling" over eight workstation cards depends on PCIe ([[NVLink, PCIe and Interconnects]]). With fp8 the H100 can go faster still.

## Will it fit? 7B, 13B and 70B on 24, 48 and 80 GB
The table counts only weights and training state (bytes per parameter from the VRAM section above); activations, the CUDA context and, for inference, the KV cache come on top, so leave 10–30% headroom.

| task | bytes per parameter | 7B | 13B | 70B |
|---|---|---|---|---|
| inference, bf16 | 2 | 14 GB: 24 GB card, little room for KV cache | 26 GB: 48 GB card | 140 GB: two 80 GB cards |
| inference, int4 | about 0.5 | 3.5 GB: any 24 GB card | 6.5 GB: 24 GB card | 35 GB: 48 GB card |
| LoRA on a bf16 base | about 2 + adapters | 14+ GB: tight on 24, easy on 48 | 26+ GB: 48 GB card | 140+ GB: several 80 GB cards |
| QLoRA (4-bit base) | about 0.5 + adapters | about 7 GB: 24 GB card | about 11 GB: 24 GB card | about 40–48 GB: one 48 GB card, barely |
| full fine-tuning, mixed-precision Adam | 16 | 112 GB: two 80 GB cards with ZeRO, or more | 208 GB: four 80 GB cards, sharded | 1120 GB: 16 or more 80 GB cards, sharded |

How to read it: a 7B model can be served on an A5000, LoRA-tuned comfortably on an A6000, and fully fine-tuned only across several cards with [[ZeRO and FSDP|FSDP or ZeRO]] sharding: eight A6000s give 384 GB, and with full sharding each card holds only 14 GB of state. The QLoRA row follows the totals reported in the QLoRA paper for one sequence of 512 tokens: 6.9 GB for 7B, 11.3 GB for 13B and 45.0 GB for 65B. The 4-bit weights are 5.0, 8.5 and 37 GB of that; most of the rest is the adapters with their gradients and optimizer state. So a 70B model on one 48 GB card is at the limit: keep the adapters small and the sequences short. A 70B model is the scale where datacenter hardware stops being optional for full training.

Figure 1 shows why the LoRA and QLoRA rows are so much smaller than full fine-tuning: the large optimizer state exists only for the small adapters, and QLoRA also stores the frozen base model in 4 bits.

<figure class="nb-fig">
<img src="/assets/img/notebook/comparing-gpus-qlora-memory.png" alt="Three columns, Full Finetuning, LoRA and QLoRA, each with rows for optimizer state (32 bit), adapters (16 bit) and base model. Full fine-tuning has one large optimizer-state block updating a 16-bit Transformer directly. LoRA has three small optimizer-state blocks updating three small adapters on a frozen 16-bit Transformer. QLoRA has the same small blocks on a smaller 4-bit Transformer, with a curved arrow paging optimizer state to and from a CPU box." width="640" loading="lazy">
<figcaption>Figure 1. Where the memory goes in three ways of fine-tuning. Full fine-tuning keeps 32-bit optimizer state for every weight of the 16-bit model. LoRA freezes the base model and keeps optimizer state only for small 16-bit adapters, so the base weights (2 bytes per parameter) dominate. QLoRA shrinks the frozen base to 4 bits (about 0.5 bytes per parameter) and pages optimizer state to CPU memory when a memory spike would otherwise cause an out-of-memory error.
<span class="nb-credit">Source: Dettmers et al. (2023), <a href="https://arxiv.org/abs/2305.14314">QLoRA: Efficient Finetuning of Quantized LLMs</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

## Current top training GPUs (as of late 2026)
The lineup changes every year; check vendor pages before buying or renting, and compare dense numbers in the precision you will use. As of late 2026 the main options are:

- **NVIDIA H200**: the H100 chip with 141 GB of HBM3e at about 4.8 TB/s. Same compute as the H100, so it helps memory-bound work (decoding, long contexts) and lets bigger models fit per GPU.
- **NVIDIA B200** (Blackwell): about 180–192 GB of HBM3e depending on the system, about 8 TB/s, NVLink 5 at about 1.8 TB/s per GPU, and roughly 2.25 PFLOP/s dense bf16 and 4.5 PFLOP/s dense fp8 (all approximate). The GB200 pairs two of them with an NVIDIA Grace CPU, and the NVL72 rack puts 72 in one NVLink domain.
- **NVIDIA B300** (Blackwell Ultra): up to 288 GB of HBM3e per GPU at about 8 TB/s, with the bf16 and fp8 rates of the B200, aimed especially at large-model inference and reasoning workloads.
- **NVIDIA Rubin**: 288 GB of HBM4 at about 19 TB/s per GPU in the NVL72 rack (about 250 GB and 16 TB/s on the 8-GPU HGX board), NVLink 6 at 3 TB/s per GPU, and roughly 4 PFLOP/s dense bf16 and 17.5 PFLOP/s dense fp8. The first NVL72 racks were running at cloud providers by July 2026; regular shipments followed in the autumn.
- **AMD Instinct**: the MI355X (2025) has 288 GB of HBM3e at 8 TB/s and about 2.5 PFLOP/s dense bf16, on paper close to a B200 and with more memory; the older MI300X and MI325X carry 192 and 256 GB. The MI455X (2026) has 432 GB of HBM4 at about 23 TB/s and about 5 PFLOP/s dense bf16, and is built for AMD's 72-GPU Helios rack. The caveat is software: AMD's ROCm stack runs PyTorch, but custom CUDA kernels, some libraries and multi-node tooling need porting or lag behind, so check that your stack runs before committing.
- **Google TPUs** (v5p, Trillium v6e, Ironwood; the eighth generation, TPU 8t for training and 8i for inference, was announced in 2026): not GPUs but matrix accelerators, rented in Google Cloud and, since 2026, also sold to some customers for their own data centres. They are programmed mainly through JAX, or from PyTorch through TorchTPU (which replaces PyTorch/XLA), and connected in large pods by Google's own interconnect. A strong option if your code is in JAX.

Whatever comes next, compare it on the same axes: VRAM, bandwidth, dense FLOP/s in your precision, interconnect, and whether your software runs on it. And use the numbers of the product that ships, not of the launch: Rubin was announced with 22 TB/s of memory bandwidth and 3.6 TB/s of NVLink per GPU, and the NVL72 rack shipped with 19.2 and 3.0.

## When a slower card is the right choice
The fastest GPU is not always the best one for the job.

- **When the job does not use the extra compute.** A small CNN, a data-loading-bound pipeline or an fp32 scientific code will not run 9× faster on an H100. Measure GPU utilization first ([[Monitoring GPUs]]).
- **When memory per dollar matters more than speed.** A 48 GB workstation card can hold a QLoRA 70B run or a 13B model for inference; the cost of the card is a fraction of an 80 GB datacenter card.
- **For many independent small jobs.** A hyperparameter sweep of fifty runs that each fit on one card finishes sooner on fifty cheap GPUs than queued on eight fast ones; total throughput, not single-job speed, is what counts.
- **For development and debugging.** Iterating on a workstation you control, then running the final job on the cluster, wastes no expensive GPU hours on crashes.
- **When the queue decides.** The real time to result is waiting time plus run time; an A100 free now beats an H100 free next week.

Compare cost per result, not cost per hour: an H100 at three times the hourly price of an A100 is cheaper if it finishes a compute-bound job more than three times faster, and more expensive if your job is memory- or input-bound.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">What is the batch-1 token-rate ceiling for a 13B model in bf16 on an A100 80GB (2.0 TB/s) and on an H100 SXM (3.35 TB/s)?</summary>

The weights are $$13 \times 10^9 \times 2 = 26$$ GB, read once per token. The A100 manages $$2.0 \times 10^{12} / (26 \times 10^9) \approx 77$$ tokens/s and the H100 $$3.35 \times 10^{12} / (26 \times 10^9) \approx 129$$ tokens/s, a ratio of 1.7, set by bandwidth alone.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The RTX A6000 has 40% more bf16 compute than the RTX A5000. Why does it decode a 7B model at batch size 1 no faster?</summary>

At batch size 1 each weight is read once per token and used for about one multiply-add, so decoding is memory-bound and its speed is bandwidth divided by the bytes of weights. Both cards have the same 0.77 TB/s of GDDR6, so both top out near 55 tokens/s; the extra Tensor Cores sit idle (see [Bandwidth](#why-decoding-depends-on-memory-bandwidth)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague estimates training time on an A100 using the datasheet's "624 TFLOP/s bf16". What two corrections does the estimate need?</summary>

First, 624 is the number "with sparsity", which assumes 2:4 structured sparsity that ordinary training does not use; the dense peak is 312. Second, real training reaches only a fraction of peak, the MFU, often 30–50%. At 40% MFU the A100 delivers about 125 TFLOP/s, five times less than the colleague assumed.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An H200 is an H100 chip with 141 GB of HBM3e at 4.8 TB/s. How long does the note's 1B-parameter, 20B-token training run take on one H200, and what does the H200 speed up instead?</summary>

The run is compute-bound and the H200 has the H100's 989 TFLOP/s, so at 40% MFU it still takes $$1.2 \times 10^{20} / (0.4 \times 989 \times 10^{12}) \approx 3.0 \times 10^5$$ s, about 3.5 days. The extra memory and bandwidth help memory-bound work: decoding gets about $$4.8 / 3.35 \approx 1.4$$ times faster, and larger models or KV caches fit on one card.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An H100 rents for three times the hourly price of an A100. Is it the cheaper choice for compute-bound training, and for batch-1 decoding?</summary>

For compute-bound training at equal MFU it is about $$989 / 312 \approx 3.2$$ times faster, so slightly cheaper per result (and only if it really reaches that MFU). For batch-1 decoding it is only $$3.35 / 2.0 \approx 1.7$$ times faster, so each token costs almost twice as much. Compare cost per result, not per hour ([When a slower card is the right choice](#when-a-slower-card-is-the-right-choice)).

</details>

## Learn more
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on rooflines and on the hardware (TPUs and GPUs), with the same "count FLOPs and bytes" reasoning applied to whole models.
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): compute-, memory- and overhead-bound regimes, the lens for reading any spec sheet.
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): memory and latency estimates for decoding on specific GPUs.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lectures on GPUs and on resource accounting for training runs.
- [QLoRA paper (Dettmers et al.)](https://arxiv.org/abs/2305.14314): fine-tuning a 65B model on a single 48 GB GPU.
