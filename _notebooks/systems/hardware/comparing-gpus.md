---
title: Comparing GPUs
updated: 2027-01-02
order: 5
tags: [hardware, gpu]
aliases: [GPU Generations, A100, H100, A6000, A5000, Which GPU, VRAM, GPU Memory]
---
> **Why it matters.** The same training script can run five times faster on one GPU than on another, or not start at all because the model does not fit. Three numbers on a spec sheet (the maker's list of a product's figures) decide almost all of it: how much memory the card has (VRAM), how many bytes per second that memory delivers (bandwidth), and how many FLOPs per second the card does in matrix multiplications, in the number format (precision) you use. Learn to read them and you can predict, before renting anything, whether a job fits, how long it will take, and which card is worth its price. New products come out every year, but you can compare them in the same way.

**Builds on:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]] · [[Floating-Point Numbers]] · [[Mixed-Precision Training]]<br>**Leads to:** [[NVLink, PCIe and Interconnects]] · [[FLOPs and Memory of a Transformer]] · [[Fine-Tuning and LoRA]] · [[Inference Serving]] · [[Monitoring GPUs]]
{: .nb-path}

## Same script, different speeds
Suppose you fine-tune a model on an RTX A5000 at your lab, then on an A100 in the cluster, then on an H100 in the cloud. These are three NVIDIA cards: the A5000 is made for workstations (powerful desktop computers), and the A100 and the newer H100 for servers in datacenters. The epoch time drops with each change of card. Why, and by how much?

A GPU does not have one single speed. A training step mixes large matrix multiplications (matmuls), which do many FLOPs on each byte they read and are limited by arithmetic, with elementwise operations and work on small batches, which do few FLOPs per byte and are limited by how fast bytes come out of memory ([[Arithmetic Intensity and the Roofline Model|the roofline]]). On top of that, the job either fits in the card's memory or it does not. So to compare cards, ask five questions:

1. **Does it fit?** Memory capacity, the VRAM, in GB.
2. **How fast are the matmuls?** The peak rate of the Tensor Cores, the units that multiply matrices, in your precision (bf16, or fp8 with 8 bits per number, ...). It is given in TFLOP/s: one TFLOP/s is $$10^{12}$$ FLOPs per second.
3. **How fast is memory?** Bandwidth, in TB/s. It decides the speed of work with few FLOPs per byte: decoding (an LLM writing its answer token by token), normalization, small batches, and attention computed as several separate kernels (GPU programs) that each write their result to memory for the next one to read.
4. **How fast can several cards talk?** The interconnect, the links between the cards, which limits training on several GPUs because the cards must exchange data at every step ([[NVLink, PCIe and Interconnects]]).
5. **Does the software run well on it?** CUDA (NVIDIA's platform for programming its GPUs), cuDNN (its library of neural-network kernels), NCCL (its library for communication between GPUs) and kernel libraries such as [[FlashAttention]] are tuned first for NVIDIA's newest datacenter chips.

The rest of this note goes through these in order and then works out concrete numbers for real cards.

## What VRAM is
**VRAM** (video RAM, the name survives from graphics) is the GPU's own memory, soldered on the card next to the chip. It is separate from the computer's main memory (system RAM, attached to the CPU). The GPU's compute units can only work on data that is in VRAM; anything in system RAM must first be copied over the PCIe bus, the connection between plug-in cards and the rest of the computer. That bus is about 60 times slower than the VRAM itself: 32 GB/s for PCIe 4.0 x16 against about 2 TB/s, or 2000 GB/s, for an A100's memory, and 2000 / 32 ≈ 60. That is why `model.to("cuda")` and `batch.to("cuda")` exist: they are explicit copies from one memory to the other.

Two kinds of VRAM exist:

- **GDDR** (GDDR6, GDDR6X, GDDR7) on consumer and workstation cards: chips placed around the GPU on the circuit board, connected by a bus a few hundred bits wide. A 384-bit bus, as on the RTX A6000, has 384 data wires that each carry one bit at a time; at 16 billion bits per second per wire they move $$384 \times 16 \times 10^9 / 8 = 768 \times 10^9$$ bytes per second, the 0.77 TB/s (0.768 before rounding) of this card. An RTX 4090, a card for gaming computers, has about 1 TB/s. GDDR costs less per GB than the second kind, HBM, but it is slower.
- **HBM** (high-bandwidth memory: HBM2e, HBM3, HBM3e, HBM4) on datacenter cards: stacks of memory dies placed right beside the GPU die in the same package (a die is one piece of silicon, and the package is the housing that holds it). Because the distance is so short, thousands of wires fit between them: 5120 on the A100. HBM is more expensive, and it is the reason a datacenter card has 2–8 TB/s, or about 20 TB/s with HBM4 in 2026. The numbers after HBM and GDDR are versions; a higher one is newer and faster.

The command `nvidia-smi` shows VRAM as "Memory-Usage", for example `30512MiB / 81920MiB`: memory in use, then the total, here 81920 / 1024 = 80 GiB. One MiB is $$2^{20} = 1{,}048{,}576$$ bytes, a little more than one million, and one GiB is 1024 MiB ([[Monitoring GPUs]] reads every field).

### What fills it during training
In [[Mixed-Precision Training|mixed-precision]] training the forward and backward passes use 16-bit numbers while the optimizer keeps 32-bit copies. With the Adam optimizer, every parameter of the model then needs:

- bf16 weights: 2 bytes;
- bf16 gradients: 2 bytes;
- fp32 master weights, the more exact copy that receives the updates, because many updates are too small to change a bf16 number: 4 bytes;
- Adam's first and second moments in fp32, its running averages of the gradient and of the squared gradient: 4 + 4 bytes.

Total:

$$
2 + 2 + 4 + 4 + 4 = 16 \text{ bytes per parameter},
$$

so a 7B model, with 7 billion parameters, needs $$7 \times 10^9 \times 16 = 112 \times 10^9$$ bytes, or 112 GB, before anything else. On top of that come

- **activations**, the outputs of the layers, saved because the backward pass needs them to compute gradients. They grow with batch size times sequence length, so with a big enough batch or long enough sequences they become the largest item (for a Transformer, see [[FLOPs and Memory of a Transformer]]);
- **the CUDA context**: a few hundred MB for each running program (process), which hold the kernels, the libraries and the bookkeeping of the driver (the system software that controls the GPU). They are taken as soon as the process first uses the GPU;
- **the allocator's cache**: the allocator is the part of PyTorch that hands out memory to tensors. It keeps freed blocks for reuse instead of returning them to the driver, because asking the driver each time is slow, so `nvidia-smi` shows more memory in use than `torch.cuda.memory_allocated()` reports; `torch.cuda.memory_reserved()` gives the total that PyTorch holds, used and unused together. Free memory can also be split into separate pieces, which is called **fragmentation**: 1 GB free in ten pieces of 0.1 GB cannot hold one tensor of 0.5 GB, because a tensor needs one unbroken piece.

### What fills it during inference
Serving a model, that is, running it to answer requests, needs the weights plus the [[KV Cache]]. The weights take 2 bytes per parameter in bf16 and about 0.5 in [[Quantization|int4]], since 4 bits are half a byte. The KV cache exists because every new token looks back at all earlier tokens: for each token of the conversation, every attention head in every layer stores two vectors, a key and a value, so that they need not be computed again.

Count this for a 7B model with 32 layers and 32 KV heads (attention heads that have their own keys and values) of size 128 in bf16. The factors below are 2 vectors (key and value), 32 layers, 32 heads, 128 numbers per vector and 2 bytes per number:

$$
2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 \text{ bytes} = 524{,}288 \text{ bytes} = 0.5 \text{ MiB per token}.
$$

One conversation of 4096 tokens therefore holds $$4096 \times 0.5 = 2048$$ MiB, or 2 GiB, of cache, and the cache grows with the number of conversations in the batch and with their length. Inference has no gradients and no optimizer state, and it does not save activations for a backward pass. For the weights alone this is 2 bytes per parameter instead of 16, one eighth of what training the same model needs.

### "CUDA out of memory"
The error means that the program asked for memory for one more tensor (an allocation) and there was not enough left: the sum of everything above, at its highest moment (usually during the backward pass), exceeded the card. The first fixes, in the order to try them:

1. **Smaller micro-batch** with gradient accumulation: split a batch of 32 into four micro-batches of 8, add up their gradients, and update once. The activations then take a quarter of the memory, and the gradient is the same as for the batch of 32 (unless the model uses batch normalization, which depends on the batch).
2. **bf16 autocast** if you train in fp32: PyTorch then runs the matmuls in bf16, which halves most activations (2 bytes per number instead of 4) and uses the faster rate of the Tensor Cores.
3. **[[Activation Checkpointing]]**: store a few activations and recompute the rest during the backward pass, at the cost of about one extra forward pass. A backward pass costs about two forward passes, so a step grows from 3 units of compute to 4, a third more.
4. **Fewer trainable parameters**: [[Fine-Tuning and LoRA|LoRA]] freezes the model and trains only small added matrices (adapters). Of the 16 bytes per parameter, 2 are the bf16 weights; the other 14 (gradients, master weights, moments) are then needed only for the adapters. QLoRA also shrinks the frozen weights to 4 bits.
5. **Shard across GPUs**: [[ZeRO and FSDP]] split weights, gradients and optimizer state over the cards, so that each card stores only its own part (its shard).
6. **Fragmentation**: if the error message reports more free memory than the tensor needs but the allocation still fails, set the environment variable `PYTORCH_ALLOC_CONF=expandable_segments:True`. PyTorch can then grow a block it already holds instead of searching for a new unbroken one (before PyTorch 2.10 the variable was called `PYTORCH_CUDA_ALLOC_CONF`, a name that still works).

Also check that no other process holds the card (`nvidia-smi` lists them) and that you did not keep references to tensors across steps, such as adding up `loss` instead of `loss.item()` for logging. `loss` is a tensor that still points to the computation graph of its step, with the saved activations, so adding it up keeps every step's graph in memory; `loss.item()` is only a Python number.

## Tensor Cores and precision
Almost all the FLOPs on a modern GPU come from [[How a GPU Works#Tensor Cores|Tensor Cores]], which multiply small matrix tiles in one instruction. Their speed depends on the input precision, and most new generations of GPUs added a narrower format with a higher rate. The generations have names; in order of age, those used here are Ampere (2020, the A100), Hopper (2022, the H100), Ada (2022, consumer cards) and Blackwell (2024, the B200):

- **fp32 without Tensor Cores** is the slow baseline: an A100 does about 19.5 TFLOP/s on its ordinary cores, which do one multiply-add at a time, against 312 in bf16 on its Tensor Cores, 16 times more.
- **TF32** (Ampere onward) keeps fp32's 8-bit exponent, which sets the range, but only 10 of its 23 mantissa bits, which set the precision. The Tensor Cores accept it, so fp32 code can use them at half the bf16 rate (about 156 TFLOP/s on an A100). PyTorch uses it for fp32 matmuls after `torch.set_float32_matmul_precision("high")`.
- **bf16 / fp16** (bf16 from Ampere onward): the standard training precision, full Tensor Core rate. [[Floating-Point Numbers|bf16]] has fp32's range, so it does not need loss scaling, the trick of multiplying the loss by a large number so that small gradients do not become zero in fp16.
- **fp8** (Hopper onward, also on consumer Ada cards): twice the bf16 rate. There are two formats: E4M3 (4 exponent bits, 3 mantissa bits) for weights and activations, and E5M2 (5 and 2, more range and less precision) for gradients. With so few bits the range is small, so each tensor is multiplied by a scale factor that moves its values into the range; NVIDIA's Transformer Engine library chooses these factors.
- **fp6 / fp4** (Blackwell onward): floating-point numbers of 6 and 4 bits. fp6 runs at the fp8 rate, so it only saves memory; fp4 is two to three times as fast as fp8. Both are used mainly for inference; NVIDIA has also published a recipe for training with its own 4-bit format, NVFP4.

A precision only helps if your code uses it. A model trained in plain fp32 on an H100 without TF32 runs its matmuls on the ordinary cores, at 67 TFLOP/s at most instead of 989 in bf16, and leaves the Tensor Cores idle. On cards older than Ampere, such as the datacenter card V100 (2017) and the consumer RTX 20 series (2018), the Tensor Cores do not support bf16; they take fp16, which needs loss scaling.

### Reading a peak number
The peak rate on a spec sheet assumes that every unit works in every clock cycle. A GPU is built from many equal processors, its streaming multiprocessors (SMs), so the peak is a product:

$$
\text{peak} = (\text{number of SMs}) \times (\text{multiply-adds per SM per clock}) \times 2 \times (\text{clock rate}),
$$

where the 2 counts a multiply-add as two FLOPs, and the clock rate is the number of cycles per second. The table uses the boost clock, the highest rate the card reaches, and dense bf16, meaning matrices in which no zeros are skipped:

| GPU | SMs | bf16 multiply-adds per SM per clock | boost clock | peak |
|---|---|---|---|---|
| RTX A5000 | 64 | 512 | 1.695 GHz | ≈ 111 TFLOP/s |
| RTX A6000 | 84 | 512 | 1.80 GHz | ≈ 155 TFLOP/s |
| A100 SXM | 108 | 1024 | 1.41 GHz | ≈ 312 TFLOP/s |
| H100 SXM | 132 | 2048 | 1.83 GHz | ≈ 989 TFLOP/s |

Check the A100 row: $$108 \times 1024 \times 2 \times 1.41 \times 10^9 \approx 3.12 \times 10^{14}$$ FLOPs per second, or 312 TFLOP/s. The table shows where the gaps come from. The A6000 and A100 are both Ampere, but an A100 SM (the GA100 datacenter design) has twice the Tensor Core throughput of an A6000 SM (the GA102 design shared with GeForce cards). An H100 SM doubles it again, and the H100 has more SMs (132 against 108) at a higher clock. Together that is $$2 \times 1.22 \times 1.30 \approx 3.2$$ times the A100's peak.

Three caveats when reading any datasheet:

- **Dense versus sparse.** NVIDIA's tables often print a number "with sparsity" that is twice the dense one: it assumes 2:4 structured sparsity, in which two of every four neighbouring weights are zero, so the hardware can skip half of the multiplications. Ordinary training does not make weights zero in this pattern. An A100's "624 TFLOP/s bf16" is 312 dense. Always compare dense numbers.
- **Boost clocks.** The peak assumes the maximum boost clock. When a job runs for hours, the card may lower its clock because it reaches its power or temperature limit, for example in a workstation with poor cooling.
- **Peak is not achieved.** Real training reaches only a fraction of it, because part of each step goes to memory-bound work, to communication and to waiting. That fraction is called the model FLOPs utilization ([[FLOPs and Memory of a Transformer#Utilization (MFU)|MFU]]), often 30–50% for well-tuned large runs.

The fp32 rates without Tensor Cores rank the cards differently: on its ordinary cores an RTX A6000 does about 38.7 TFLOP/s, twice an A100's 19.5. So code that does arithmetic other than matmuls in fp32, such as many physics simulations, can run faster on the workstation card, as long as it is not limited by memory.

## Why decoding depends on memory bandwidth
Bandwidth is how many bytes per second move between VRAM and the chip. It sets the speed whenever a kernel does little arithmetic per byte: elementwise operations, normalization, products of a matrix and a vector. The clearest case is LLM decoding at batch size 1 (one conversation at a time), where every weight is read once per generated token and used for about one multiply-add ([[Memory Hierarchy and Bandwidth#How fast can a 7B model talk?|How fast can a 7B model talk?]]). Then

$$
\text{tokens per second} \le \frac{\text{memory bandwidth}}{\text{bytes of weights}} ,
$$

and the FLOP rate does not appear, because the arithmetic is finished long before the next weights arrive.

The peak rate divided by the bandwidth is the **ridge point** of the roofline, the arithmetic intensity (FLOPs per byte) from which a kernel is limited by compute instead of memory. For an A5000 it is $$111 / 0.768 \approx 145$$; in the same way it is 202 for an A6000, 156 for an A100 and 295 for an H100. The H100's ridge is almost twice the A100's because compute grew 3.2 times and bandwidth only 1.7 times. A kernel with an intensity of 200, for example, is compute-bound on an A100 and memory-bound on an H100. So on an H100 there is more to gain from fusion (merging kernels so that results stay on the chip) and from larger batches, which both raise the intensity.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a6000","op":"matvec","size":4096}'></div>
<figcaption>Try it: batch-1 decoding (matrix × vector) on an RTX A6000 sits far left of the ridge, at an intensity of about 1 against a ridge of 202, so its time is set by the 0.77 TB/s of GDDR6. Switch the GPU to the H100: the point rises 4.4 times, in proportion to bandwidth, although the peak FLOP/s grows 6.4 times. Then pick "matmul" with a large size to see the compute roofs instead.</figcaption>
</figure>

## Consumer, workstation and datacenter cards
NVIDIA sells each generation in three groups, for three kinds of computers.

- **Consumer GeForce** (RTX 3090, 4090, 5090): made for gaming computers, with the lowest price per FLOP/s, and with 24 GB of GDDR on the 3090 and 4090 and 32 GB on the 5090. The RTX 4090 does about 165 TFLOP/s dense bf16 and 1 TB/s, a little more than an A6000 (155 and 0.77). The 3090 could take an NVLink bridge, a small connector that joins two cards by NVIDIA's own fast link; the 40 series no longer has NVLink. The licence of NVIDIA's driver restricts using these cards in datacenters.
- **Workstation RTX** (RTX A5000, A6000; later RTX 6000 Ada and the Blackwell RTX PRO cards): the same chip family as GeForce, but more memory (48 GB on the A6000, 96 GB on the RTX PRO 6000 Blackwell), optional ECC (error-correcting code: extra bits that let the memory find and repair a bit that flipped by accident) and drivers tested for professional programs such as design software. They draw less power than large gaming cards: 230 W for the A5000, and 300 W for the A6000 and the Max-Q version of the RTX PRO 6000. Their blower coolers push the hot air out of the case, so four cards can sit side by side. The full RTX PRO 6000 is an exception: it draws 600 W, and its cooler blows the air through the card into the case, like a gaming card.
- **Datacenter** (A100, H100, H200, B200): a different chip design with more Tensor Core throughput per SM, HBM, ECC always on, NVLink, and **MIG** (multi-instance GPU), which splits one card into up to 7 smaller GPUs, each with its own SMs and memory, so that several small jobs can share a card without slowing each other down. These cards have no fans of their own: the fans of the server, or liquid, cool them. They have no video outputs.

Datacenter GPUs come in two physical shapes. **SXM** modules sit flat on a special board (NVIDIA's HGX board holds 8) whose NVLink switch chips let every GPU send data directly to every other one. They may also draw more power and can therefore run faster: about 400 W for the A100 SXM and up to 700 W for the H100 SXM. **PCIe** cards plug into ordinary server slots, run at lower power and clocks, and exchange data mostly over PCIe; the H100 PCIe also has slower memory, about 2 TB/s instead of 3.35 TB/s. "A100" or "H100" alone does not say which one you have; `nvidia-smi` prints the full name, for example "NVIDIA H100 80GB HBM3" for the SXM part.

## GPU generations
Each NVIDIA datacenter generation, roughly every two years, brought new features that changed how models are trained. The NVLink numbers below add up both directions, sending and receiving.

- **Ampere (2020)**: A100 and the RTX 30 / RTX A-series. bf16 and TF32 on Tensor Cores (so mixed precision no longer needed loss scaling), 2:4 structured sparsity, MIG, NVLink 3 (600 GB/s total per A100).
- **Hopper (2022)**: H100 and H200. fp8 Tensor Cores with the Transformer Engine, about 3× the A100's dense bf16 rate (989 against 312 TFLOP/s), HBM3, NVLink 4 (900 GB/s total per GPU), and hardware that copies data while the cores keep computing (asynchronous data movement), which kernels such as FlashAttention-3 use.
- **Blackwell (2024–25)**: B200, GB200, B300. fp4 and fp6 Tensor Cores, two dies in one package that act as one GPU, more HBM (HBM3e), NVLink 5 (about 1.8 TB/s per GPU), and larger NVLink domains, groups of GPUs that reach each other over NVLink. An HGX server connects 8 GPUs in one domain; a GB200 NVL72, a whole cabinet (rack) of servers, connects 72.
- **Rubin (2026)**: HBM4 with more than twice Blackwell's memory bandwidth, NVLink 6 (3 TB/s per GPU), and extra compute that is mostly in low precision: about 1.8× a B200's dense bf16 rate (4 against 2.25 thousand TFLOP/s), but 3.9× its fp8 rate (17.5 against 4.5). Like Blackwell, it is also sold as a 72-GPU rack, the Vera Rubin NVL72.

The consumer and workstation lines follow the same architectures a little later (Ada Lovelace for the RTX 40 series sits between Ampere and Blackwell and has fp8 but no NVLink).

## Four GPUs side by side
The cards you are most likely to meet, with dense numbers (all approximate):

| GPU | tier, architecture | VRAM | bandwidth | bf16 dense | fp32 (no Tensor Cores) | power | multi-GPU link |
|---|---|---|---|---|---|---|---|
| RTX A5000 | workstation, Ampere | 24 GB GDDR6 | 0.77 TB/s | 111 TFLOP/s | 27.8 TFLOP/s | 230 W | NVLink bridge, 2 GPUs |
| RTX A6000 | workstation, Ampere | 48 GB GDDR6 | 0.77 TB/s | 155 TFLOP/s | 38.7 TFLOP/s | 300 W | NVLink bridge, 2 GPUs |
| A100 80GB SXM | datacenter, Ampere | 80 GB HBM2e | 2.0 TB/s | 312 TFLOP/s | 19.5 TFLOP/s | 400 W | NVLink 3 + NVSwitch, 8 GPUs |
| H100 SXM | datacenter, Hopper | 80 GB HBM3 | 3.35 TB/s | 989 TFLOP/s (fp8 ≈ 1979) | 67 TFLOP/s | 700 W | NVLink 4 + NVSwitch, 8 GPUs |

In the last column, NVSwitch is the switch chip on the SXM board that connects all 8 GPUs. From A5000 to H100, compute grows about 9× (989 / 111) and bandwidth about 4.4× (3.35 / 0.768). Memory-bound work speeds up by the second ratio and compute-bound work by the first, as the next two examples show. (The A100 40GB has 1.6 TB/s; the A100 80GB PCIe about 1.9 TB/s.)

### Decoding a 7B model, token-rate ceiling on each card
A 7B model in bf16 is 14 GB of weights (7 billion × 2 bytes). At batch size 1, each token reads all of them once, so the reading time per token is 14 GB divided by the bandwidth, and the ceiling is how many such reads fit in one second:

| GPU | time to read 14 GB | tokens/s ceiling | with int4 weights (3.5 GB) |
|---|---|---|---|
| RTX A5000 | 18 ms | ≈ 55 | ≈ 220 |
| RTX A6000 | 18 ms | ≈ 55 | ≈ 220 |
| A100 80GB | 7 ms | ≈ 140 | ≈ 570 |
| H100 SXM | 4.2 ms | ≈ 240 | ≈ 960 |

For the A5000, for example, $$0.768 \times 10^{12} / (14 \times 10^9) \approx 55$$ tokens per second. The int4 weights are four times smaller, so the last column is four times larger. The A6000 is no faster than the A5000 here, despite 40% more compute, because their memory has the same bandwidth. The H100 is 4.4× faster than the A5000, not 9×. Real systems stay below these ceilings, at perhaps 60–80% of them, a rough guess. With a larger batch, one read of the weights serves every request in the batch, so the FLOPs per byte grow until compute becomes the limit ([[Inference Serving]]).

### Training time from FLOPs and MFU
Training costs about $$6ND$$ FLOPs for $$N$$ parameters and $$D$$ tokens: for each token, every weight is used in one multiply-add (2 FLOPs) in the forward pass, and the backward pass costs about twice as much (4 more) ([[FLOPs and Memory of a Transformer]]). Take a 1B-parameter model trained on 20B tokens. That is 20 tokens per parameter, about the ratio that gives the lowest loss for a fixed number of FLOPs ([[Pretraining and Scaling Laws]]):

$$
6 \cdot 10^9 \cdot 2 \times 10^{10} = 1.2 \times 10^{20} \text{ FLOPs}.
$$

At 40% MFU, in the middle of the 30–50% above, an A100 delivers $$0.4 \times 312 = 125$$ TFLOP/s. A day has 86,400 seconds, so the run takes

$$
\frac{1.2 \times 10^{20}}{1.25 \times 10^{14}\ \text{FLOP/s}} \approx 9.6 \times 10^5 \text{ s} \approx 11 \text{ days}.
$$

The same calculation for each card, assuming the same 40% MFU. Ideal scaling means that eight GPUs finish in exactly one eighth of the time:

| GPU | one GPU | eight GPUs (ideal scaling) |
|---|---|---|
| RTX A5000 | ≈ 31 days | ≈ 3.9 days |
| RTX A6000 | ≈ 22 days | ≈ 2.8 days |
| A100 80GB | ≈ 11 days | ≈ 1.4 days |
| H100 SXM | ≈ 3.5 days | ≈ 0.44 days |

Here compute is the limit, so the ratios follow the bf16 column of the card table: the H100 is 9 times faster than the A5000. Two assumptions may fail in practice. Reaching 40% MFU on an H100 takes large matmuls and kernels written for it, because its ridge point is higher, so smaller models often reach less. And eight workstation cards fall short of ideal scaling when PCIe is too slow for the gradients they exchange at every step ([[NVLink, PCIe and Interconnects]]). With fp8, whose peak is twice as high, the H100 can take less time still.

## Will it fit? 7B, 13B and 70B on 24, 48 and 80 GB
The table counts only weights and training state (bytes per parameter from the VRAM section above); activations, the CUDA context and, for inference, the KV cache come on top, so leave 10–30% of the card free for them. Each size is the number of parameters times the bytes per parameter, for example 13 billion × 2 bytes = 26 GB.

| task | bytes per parameter | 7B | 13B | 70B |
|---|---|---|---|---|
| inference, bf16 | 2 | 14 GB: 24 GB card, little room for KV cache | 26 GB: 48 GB card | 140 GB: two 80 GB cards |
| inference, int4 | about 0.5 | 3.5 GB: any 24 GB card | 6.5 GB: 24 GB card | 35 GB: 48 GB card |
| LoRA on a bf16 base | about 2 + adapters | 14+ GB: tight on 24, easy on 48 | 26+ GB: 48 GB card | 140+ GB: several 80 GB cards |
| QLoRA (4-bit base) | about 0.5 + adapters | about 7 GB: 24 GB card | about 11 GB: 24 GB card | about 40–48 GB: one 48 GB card, barely |
| full fine-tuning, mixed-precision Adam | 16 | 112 GB: two 80 GB cards with ZeRO, or more | 208 GB: four 80 GB cards, sharded | 1120 GB: 16 or more 80 GB cards, sharded |

How to read it: a 7B model can be served on an A5000, tuned with LoRA on an A6000 with more than 30 GB to spare, and fully fine-tuned only across several cards with [[ZeRO and FSDP|FSDP or ZeRO]] sharding. Eight A6000s, for example, give 8 × 48 = 384 GB, and when all 112 GB of state are sharded each card holds only 112 / 8 = 14 GB of it. The QLoRA row follows the totals reported in the QLoRA paper for one sequence of 512 tokens: 6.9 GB for 7B, 11.3 GB for 13B and 45.0 GB for 65B. The 4-bit weights are 5.0, 8.5 and 37 GB of that; most of the rest is the adapters with their gradients and optimizer state. So a 70B model on one 48 GB card is at the limit: keep the adapters small and the sequences short. Full training of a 70B model needs datacenter hardware: 1120 GB would take at least 24 cards of 48 GB, before counting activations, and they would need fast links between them.

Figure 1 shows why the LoRA and QLoRA rows are so much smaller than full fine-tuning: the large optimizer state exists only for the small adapters, and QLoRA also stores the frozen base model in 4 bits.

<figure class="nb-fig">
<img src="/assets/img/notebook/comparing-gpus-qlora-memory.png" alt="Three columns, Full Finetuning, LoRA and QLoRA, each with rows for optimizer state (32 bit), adapters (16 bit) and base model. Full fine-tuning has one large optimizer-state block updating a 16-bit Transformer directly. LoRA has three small optimizer-state blocks updating three small adapters on a frozen 16-bit Transformer. QLoRA has the same small blocks on a smaller 4-bit Transformer, with a curved arrow paging optimizer state to and from a CPU box." width="640" loading="lazy">
<figcaption>Figure 1. Where the memory goes in three ways of fine-tuning. Full fine-tuning keeps 32-bit optimizer state for every weight of the 16-bit model. LoRA freezes the base model and keeps optimizer state only for small 16-bit adapters, so the base weights (2 bytes per parameter) dominate. QLoRA shrinks the frozen base to 4 bits (about 0.5 bytes per parameter) and moves (pages) optimizer state to CPU memory when a short peak in memory use would otherwise cause an out-of-memory error.
<span class="nb-credit">Source: Dettmers et al. (2023), <a href="https://arxiv.org/abs/2305.14314">QLoRA: Efficient Finetuning of Quantized LLMs</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

## Current top training GPUs (as of late 2026)
The lineup changes every year; check vendor pages before buying or renting, and compare dense numbers in the precision you will use. One PFLOP/s is 1000 TFLOP/s, so an H100's 989 TFLOP/s in bf16 is about 1 PFLOP/s. As of late 2026 the main options are:

- **NVIDIA H200**: the H100 chip with 141 GB of HBM3e at about 4.8 TB/s. Its compute is the same as the H100's, so it is faster only for memory-bound work such as decoding, by up to 4.8 / 3.35 ≈ 1.4 times, and its larger memory holds bigger models and longer contexts.
- **NVIDIA B200** (Blackwell): about 180–192 GB of HBM3e depending on the system, about 8 TB/s, NVLink 5 at about 1.8 TB/s per GPU, and roughly 2.25 PFLOP/s dense bf16 and 4.5 PFLOP/s dense fp8 (all approximate). The GB200 joins two Blackwell GPUs with one Grace, NVIDIA's own CPU, and the NVL72 rack puts 72 of these GPUs in one NVLink domain.
- **NVIDIA B300** (Blackwell Ultra): up to 288 GB of HBM3e per GPU at about 8 TB/s, with the bf16 and fp8 rates of the B200, aimed especially at inference with large models and with reasoning models, which write long answers and so need room for a large KV cache.
- **NVIDIA Rubin**: 288 GB of HBM4 at about 19 TB/s per GPU in the NVL72 rack (about 250 GB and 16 TB/s on the 8-GPU HGX board), NVLink 6 at 3 TB/s per GPU, and roughly 4 PFLOP/s dense bf16 and 17.5 PFLOP/s dense fp8. The first NVL72 racks were running at cloud providers by July 2026; regular shipments followed in the autumn.
- **AMD Instinct**, the datacenter GPUs of NVIDIA's competitor AMD: the MI355X (2025) has 288 GB of HBM3e at 8 TB/s and about 2.5 PFLOP/s dense bf16, on paper close to a B200 and with more memory; the older MI300X and MI325X carry 192 and 256 GB. The MI455X (2026) has 432 GB of HBM4 at about 23 TB/s and about 5 PFLOP/s dense bf16, and is built for AMD's 72-GPU Helios rack. Check the software first. ROCm, AMD's counterpart to CUDA, runs PyTorch, but kernels written in CUDA must be rewritten or converted, and some libraries and tools for training on several servers support AMD later or less completely. So try your own programs before you decide.
- **Google TPUs** (v5p, Trillium v6e, Ironwood; the eighth generation, TPU 8t for training and 8i for inference, was announced in 2026): not GPUs but chips that Google designed mainly for matrix multiplication, rented in Google Cloud and, since 2026, also sold to some customers for their own data centres. They are programmed mainly through JAX, Google's Python library for numerical computing, or from PyTorch through the add-on TorchTPU (which replaces an older one, PyTorch/XLA). Google's own interconnect joins them into large groups called pods. They are worth comparing above all if your code is already in JAX.

Whatever comes next, compare it on the same five points: VRAM, bandwidth, dense FLOP/s in your precision, interconnect, and whether your software runs on it. And use the numbers of the product that ships, not of the launch: Rubin was announced with 22 TB/s of memory bandwidth and 3.6 TB/s of NVLink per GPU, and the NVL72 rack that customers received has 19.2 and 3.0.

## When a slower card is the right choice
The fastest GPU is not always the best one for the job.

- **When the job does not use the extra compute.** A small CNN, a training job that mostly waits for data to be loaded from disk, or a scientific program in fp32 will not run 9× faster on an H100 than on an A5000. First measure how busy the GPU you have is ([[Monitoring GPUs]]).
- **When memory per dollar matters more than speed.** A 48 GB workstation card can hold a QLoRA 70B run or a 13B model for inference; the cost of the card is a fraction of an 80 GB datacenter card.
- **For many independent small jobs.** A hyperparameter sweep of fifty runs that each fit on one card finishes sooner on fifty cheap GPUs, all at once, than on eight fast ones. Eight GPUs need seven rounds for fifty runs, so they win only if each run is more than seven times faster there.
- **For development and debugging.** Find the errors on a workstation of your own and run only the final job on the cluster; then you do not pay for expensive GPU hours in which the program crashes.
- **When the queue decides.** The real time to result is waiting time plus run time; an A100 free now beats an H100 free next week.

Compare cost per result, not cost per hour: an H100 at three times the hourly price of an A100 is cheaper if it finishes a compute-bound job more than three times faster, and more expensive if the job is limited by memory (1.7 times faster) or by loading data (no faster at all).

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

For compute-bound training at equal MFU it is about $$989 / 312 \approx 3.2$$ times faster, so a result costs $$3 / 3.2 \approx 0.94$$ of the A100's price, slightly less (and only if the H100 really reaches that MFU). For batch-1 decoding it is only $$3.35 / 2.0 \approx 1.7$$ times faster, so each token costs $$3 / 1.7 \approx 1.8$$ times as much. Compare cost per result, not per hour ([When a slower card is the right choice](#when-a-slower-card-is-the-right-choice)).

</details>

## Learn more
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the chapters on rooflines and on the hardware (TPUs and GPUs), with the same "count FLOPs and bytes" reasoning applied to whole models.
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): how to tell whether a program is limited by compute, by memory or by overhead, which is what you need to read any spec sheet.
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): memory and latency estimates for decoding on specific GPUs.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): the lectures on GPUs and on resource accounting for training runs.
- [QLoRA paper (Dettmers et al.)](https://arxiv.org/abs/2305.14314): fine-tuning a 65B model on a single 48 GB GPU.
