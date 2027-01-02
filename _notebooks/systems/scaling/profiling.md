---
title: Profiling and Speeding Up Training
updated: 2027-01-02
order: 3
tags: [scaling, performance]
aliases: [Profiling, Performance Profiling, PyTorch Profiler, Amdahl's Law]
---
> **Why it matters.** A training step is one batch: forward pass, backward pass and weight update. The same model on the same GPU can take 1000 ms per step or 90 ms, with almost no change to the mathematics (the example of Figure 4 below). That factor of eleven is the difference between one experiment a week and one or two a day. But most speed tricks do nothing for most jobs, because each one speeds up a single slow part (the bottleneck), and yours may be another. This note is about finding the bottleneck first: how to time a GPU correctly, how to know how far from the limit you are, how to read a trace (a timeline of what the CPU and GPU did), which fix belongs to which symptom, and when to stop.

**Builds on:** [[Arithmetic Intensity and the Roofline Model]] · [[Monitoring GPUs]] · [[Kernels and Compilers]] · [[FLOPs and Memory of a Transformer]] · [[Mixed-Precision Training]]<br>**Leads to:** [[Data Loading and Storage]] · [[Data Parallelism]] · [[Activation Checkpointing]] · [[Reimplementing a Paper]]
{: .nb-path}

## Diagnose before you treat

A training step can be slow for three reasons on the GPU itself. It is **compute-bound** when the arithmetic units are the limit, **memory-bound** when moving data between GPU memory and the chip is the limit, and **overhead-bound** when the GPU waits for the CPU to launch the next piece of work. He (2022) made this split popular, and [[Kernels and Compilers#Three ways to be slow|Kernels and Compilers]] derives it. In a real job two more waits sit outside the model: waiting for the next batch (a **data stall**) and waiting for other GPUs (**communication**, the time to exchange data between GPUs, or another GPU that finishes its own part late).

The distinction matters because the cures do not transfer. A GPU with twice the FLOP/s does not help a job that waits for Python. More data-loader workers do not help a job whose attention runs in the wrong precision. So the work has a fixed order: measure the step, compare it with what the hardware could do, find the largest wait, fix that one thing, and measure again. Figure 1 is the procedure on one page. It goes from outside to inside, because the first questions are cheap and rule out the most.

<figure class="nb-fig">
<svg viewBox="0 0 680 390" width="680" role="img" aria-label="Flow chart with four questions in order: data stall, communication, overhead, kernel efficiency; if all answers are no the job is compute-bound">
<rect class="f1" fill-opacity="0.18" x="10" y="8" width="300" height="40"/>
<rect class="ax thin" x="10" y="8" width="300" height="40"/>
<text class="t tc" x="160" y="25">Baseline: steady step time,</text>
<text class="t tc" x="160" y="41">tokens or images per second, MFU</text>
<line class="ax" x1="160" y1="48" x2="160" y2="70"/>
<path class="ax" d="M156.0,64L160.0,70L164.0,64"/>
<rect class="ax thin" x="10" y="70" width="300" height="44"/>
<text class="t tc" x="160" y="88">1. Train on one cached batch:</text>
<text class="t tc" x="160" y="105">does the step get much faster?</text>
<line class="ax" x1="310" y1="92" x2="370" y2="92"/>
<path class="ax" d="M364,88L370,92L364,96"/>
<text class="ts tc" x="340" y="86">yes</text>
<rect class="f2" fill-opacity="0.18" x="370" y="70" width="300" height="44"/>
<rect class="ax thin" x="370" y="70" width="300" height="44"/>
<text class="tb tc" x="520" y="88">Data stall</text>
<text class="ts tc" x="520" y="105">decoding, augmentation, storage, workers</text>
<line class="ax" x1="160" y1="114" x2="160" y2="138"/>
<path class="ax" d="M156.0,132L160.0,138L164.0,132"/>
<text class="ts" x="168" y="130">no</text>
<rect class="ax thin" x="10" y="138" width="300" height="44"/>
<text class="t tc" x="160" y="156">2. One GPU, same batch per GPU:</text>
<text class="t tc" x="160" y="173">does the step get much faster?</text>
<line class="ax" x1="310" y1="160" x2="370" y2="160"/>
<path class="ax" d="M364,156L370,160L364,164"/>
<text class="ts tc" x="340" y="154">yes</text>
<rect class="f2" fill-opacity="0.18" x="370" y="138" width="300" height="44"/>
<rect class="ax thin" x="370" y="138" width="300" height="44"/>
<text class="tb tc" x="520" y="156">Communication or a straggler</text>
<text class="ts tc" x="520" y="173">overlap, imbalance, one slow rank</text>
<line class="ax" x1="160" y1="182" x2="160" y2="206"/>
<path class="ax" d="M156.0,200L160.0,206L164.0,200"/>
<text class="ts" x="168" y="198">no</text>
<rect class="ax thin" x="10" y="206" width="300" height="44"/>
<text class="t tc" x="160" y="224">3. Open a trace: are there</text>
<text class="t tc" x="160" y="241">gaps on the GPU row?</text>
<line class="ax" x1="310" y1="228" x2="370" y2="228"/>
<path class="ax" d="M364,224L370,228L364,232"/>
<text class="ts tc" x="340" y="222">yes</text>
<rect class="f2" fill-opacity="0.18" x="370" y="206" width="300" height="44"/>
<rect class="ax thin" x="370" y="206" width="300" height="44"/>
<text class="tb tc" x="520" y="224">Overhead or a hidden sync</text>
<text class="ts tc" x="520" y="241">tiny kernels, .item(), graph breaks</text>
<line class="ax" x1="160" y1="250" x2="160" y2="274"/>
<path class="ax" d="M156.0,268L160.0,274L164.0,268"/>
<text class="ts" x="168" y="266">no</text>
<rect class="ax thin" x="10" y="274" width="300" height="44"/>
<text class="t tc" x="160" y="292">4. GPU row full: is much of it</text>
<text class="t tc" x="160" y="309">not matmul, or slow matmul?</text>
<line class="ax" x1="310" y1="296" x2="370" y2="296"/>
<path class="ax" d="M364,292L370,296L364,300"/>
<text class="ts tc" x="340" y="290">yes</text>
<rect class="f2" fill-opacity="0.18" x="370" y="274" width="300" height="44"/>
<rect class="ax thin" x="370" y="274" width="300" height="44"/>
<text class="tb tc" x="520" y="292">Kernel efficiency</text>
<text class="ts tc" x="520" y="309">precision, fused attention, fusion, shapes</text>
<line class="ax" x1="160" y1="318" x2="160" y2="342"/>
<path class="ax" d="M156.0,336L160.0,342L164.0,336"/>
<text class="ts" x="168" y="334">no</text>
<rect class="f3" fill-opacity="0.2" x="10" y="342" width="300" height="40"/>
<rect class="ax thin" x="10" y="342" width="300" height="40"/>
<text class="t tc" x="160" y="359">Compute-bound: fewer FLOPs, lower</text>
<text class="t tc" x="160" y="375">precision, more GPUs, or stop here</text>
<text class="ts" x="370" y="359">After every fix: measure again and start from</text>
<text class="ts" x="370" y="375">question 1. The bottleneck has moved.</text>
</svg>
<figcaption>Figure 1. A decision procedure for a slow training job. The first two questions are experiments that take minutes and need no profiler, the tool that records which operation ran when. Only then is it worth recording and opening a trace. After each fix, start again: removing one bottleneck exposes the next. (schematic)</figcaption>
</figure>

**Question 1** needs one change: keep a real batch in GPU memory and train on it repeatedly. The model only learns this one batch, so the loss means nothing, but the step time tells you how fast training runs when data never has to be fetched. If the step drops from 200 to 120 ms, the other 80 ms of every step were spent waiting for data, and nothing you do to the model will win it back. [[Data Loading and Storage]] has the cures.

**Overhead has a quick test too.** Launching a kernel, one function that runs on the GPU, costs the CPU the same time whether the kernel processes 8 examples or 16. So overhead does not grow with the batch, while compute and memory traffic do. Double the batch: if the step takes only 10% longer, you were probably overhead-bound (He, 2022).

## Measure correctly

**Wait for the GPU before you read the clock.** When Python calls a PyTorch operation on a GPU tensor, the CPU only puts the kernel in a queue and returns at once. A clock read right afterwards measures how fast you can *queue* work, not how fast it runs. Call `torch.cuda.synchronize()` before every clock read, so that the CPU waits until the queue is empty.

The mistake is easy to miss. `loss.item()` copies the value of the loss from the GPU into an ordinary Python number. Time the forward pass, the backward pass and `loss.item()` separately, without synchronizing, in a step that keeps the GPU busy for about 80 ms: the first two look nearly free, and `.item()` seems to take 80 ms. Nothing is wrong with `.item()`. It is the first call that needs a result, so the whole wait lands on it.

**The first steps are not typical.** Memory is allocated for the first time, libraries load, and `torch.compile`, which translates the model into faster GPU code when it first runs, may spend minutes on that. Skip them.

**Later steps vary.** A Hugging Face tutorial timed one identical matrix multiplication repeatedly: it usually took about 580 µs, yet the mean of five was 1,084 µs because of a few slow ones (Gosthipaty et al., 2026). Report the median, the time that half of the steps stay under, and the 95th percentile, the time that 95% of them stay under. Suppose the median is 100 ms and the 95th percentile 400 ms. Then most steps are fine and a few wait for something, such as the data loader. If every step takes 160 ms, the cause is in the normal work of each step.

The function below runs 20 steps without recording them, then times 100 steps.

```python
import time, torch

def time_steps(step_fn, warmup=20, steps=100):
    ms = []
    for i in range(warmup + steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        step_fn()                      # next batch, forward, backward, optimizer
        torch.cuda.synchronize()
        if i >= warmup:
            ms.append(1000 * (time.perf_counter() - t0))
    q = torch.tensor(ms).quantile(torch.tensor([0.5, 0.95]))
    return q[0].item(), q[1].item()    # median and 95th percentile, in ms
```

Use this for diagnosis only: the synchronizations stop the CPU from working ahead, so the loop can be a little slower than the real one.

## How far from the limit are you?

### Why 100% utilization proves little

`nvidia-smi`, the command that shows the state of NVIDIA GPUs, reports a number called GPU utilization. It is defined as the percentage of time during which *one or more kernels* was executing. It says nothing about how much of the chip that kernel used. One small kernel that uses a single core counts as 100%. So a low value tells you for certain that the GPU is waiting, but a high value does not tell you that it is used well ([[Monitoring GPUs]]).

It can even point the wrong way. Hao et al. (2023) profiled the models of TorchBench, a suite of 84 models used to test PyTorch. One text model kept the GPU active 98.0% of the time in training and 44.7% in inference on the same input. The authors traced this to precision: training used 32-bit numbers and inference 16-bit ones. The 16-bit kernels finished earlier, and the GPU then sat idle until the CPU launched the next one. So the setting with the *slower* kernels, 32-bit, showed the higher utilization.

Figure 2 shows all the models of the suite. Data loading was excluded, so the grey part is mostly overhead: the GPU waiting for Python, the framework, or work done on the CPU. On average the GPU was active only 56.8% of the training time.

<figure class="nb-fig">
<img src="/assets/img/notebook/profiling-torchbench-breakdown.png" alt="Stacked bars for about 70 models sorted by the share of time the GPU is active. The leftmost models, mostly large Transformers and vgg16, are above 90 percent; the middle ones such as resnet50 are near 50 percent; reinforcement-learning and very small models on the right are near 10 percent. A thin red band for data movement appears in a few bars and the rest is grey idle time." width="680" loading="lazy">
<figcaption>Figure 2. Share of training time in which the GPU is active (blue), copying between CPU and GPU (red) or idle (grey), for the TorchBench models on one A100 with PyTorch in eager mode (the default, in which each operation is launched on its own as Python reaches it). Data loading is excluded. Most language models keep the GPU busy; many detection models and the small reinforcement-learning models do not.
<span class="nb-credit">Source: Hao et al. (2023), <a href="https://arxiv.org/abs/2304.14226">TorchBench: Benchmarking PyTorch with High API Surface Coverage</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

### Measuring with MFU

**Model FLOPs utilization** (MFU), introduced with Google's language model PaLM (Chowdhery et al., 2022), divides the FLOPs per second your model needs at its current speed by the peak of the hardware:

$$
\text{MFU} = \frac{\text{FLOPs per token} \times \text{tokens per second}}{\text{number of GPUs} \times \text{peak FLOP/s}} .
$$

**Example.** Training a Transformer costs about 6 FLOPs per parameter per token, plus a term for attention ([[FLOPs and Memory of a Transformer]]). Take GPT-2 small, a language model from 2019 with 124 million parameters, 12 layers of width 768, and 1024 tokens of context. The parameters cost $$6 \times 0.124 = 0.74$$ billion FLOPs (GFLOP) per token. The attention term, 12 × layers × context × width, adds $$12 \cdot 12 \cdot 1024 \cdot 768 \approx 0.11$$ GFLOP. Together that is about 0.86 GFLOP. A batch of 16 sequences has $$16 \times 1024 = 16{,}384$$ tokens and costs $$16{,}384 \times 0.86$$ GFLOP, about 14.1 TFLOP. An A100 peaks at 312 TFLOP/s in bf16, so no step can take less than $$14.1/312 = 0.045$$ s, 45 ms. If you measure 300 ms, MFU is $$45/300 = 15\%$$. The same GPU could in theory run the step more than six times faster.

What is a good value? PaLM 540B reached 46.2% on TPUs, Google's own AI chips, and a carefully tuned 7B model reached 57% on 128 A100s, later 68% with `torch.compile`. Ordinary jobs are far lower. Across many GPUs that NVIDIA monitored, LLM training jobs averaged 17.2% on a closely related number that the GPU measures itself (NVIDIA, 2026). So a value below 50% does not mean that something is broken.

Two cautions. Use the *dense* peak for your precision. Data sheets also print a "with sparsity" figure, twice as high, which holds only when half of the weights are zero in a special pattern. And a high MFU is not the goal itself. A wider model has larger matrix multiplications, which use the chip better, so MFU rises, but each step also has more work and may take longer. What counts is the time to reach a given result.

## Read a trace

A **trace** is a timeline of everything the CPU and the GPU did during a few steps. [[Monitoring GPUs]] has a ready recipe for recording one with `torch.profiler`; open the file at ui.perfetto.dev, a free trace viewer that runs in the browser. Each row is one worker, such as the CPU or the GPU, and each box on it is one operation, as wide as the time it took. Look at the GPU row first, and only at its gaps, because in a gap the GPU is waiting. Figure 3 shows what the common problems look like.

<figure class="nb-fig">
<svg viewBox="0 0 660 384" width="660" role="img" aria-label="Five schematic traces of one training step: healthy, data stall, overhead, hidden synchronization, straggler">
<text class="tb" x="8" y="14">healthy</text>
<text class="ts" x="650" y="14" text-anchor="end">CPU runs ahead, GPU row full</text>
<text class="ts" x="142" y="35" text-anchor="end">CPU</text>
<rect class="f1" fill-opacity="0.45" x="150" y="22" width="110" height="18"/>
<rect class="ax thin" x="150" y="22" width="110" height="18"/>
<text class="ts tc" x="205" y="35">launch</text>
<rect class="ax thin" x="260" y="22" width="390" height="18"/>
<text class="ts tc" x="455" y="35">wait</text>
<text class="ts" x="142" y="57" text-anchor="end">GPU</text>
<rect class="f1" fill-opacity="0.45" x="160" y="44" width="200" height="18"/>
<rect class="ax thin" x="160" y="44" width="200" height="18"/>
<text class="ts tc" x="260" y="57">forward</text>
<rect class="f2" fill-opacity="0.45" x="360" y="44" width="240" height="18"/>
<rect class="ax thin" x="360" y="44" width="240" height="18"/>
<text class="ts tc" x="480" y="57">backward</text>
<rect class="f3" fill-opacity="0.45" x="600" y="44" width="50" height="18"/>
<rect class="ax thin" x="600" y="44" width="50" height="18"/>
<text class="ts tc" x="625" y="57">opt</text>
<text class="tb" x="8" y="88">data stall</text>
<text class="ts" x="650" y="88" text-anchor="end">one long gap per step, under the loader</text>
<text class="ts" x="142" y="109" text-anchor="end">CPU</text>
<rect class="ax thin" x="150" y="96" width="225" height="18"/>
<text class="ts tc" x="262.5" y="109">DataLoader __next__</text>
<rect class="f1" fill-opacity="0.45" x="375" y="96" width="60" height="18"/>
<rect class="ax thin" x="375" y="96" width="60" height="18"/>
<rect class="ax thin" x="435" y="96" width="215" height="18"/>
<text class="ts tc" x="542.5" y="109">wait</text>
<text class="ts" x="142" y="131" text-anchor="end">GPU</text>
<rect class="f1" fill-opacity="0.45" x="385" y="118" width="100" height="18"/>
<rect class="ax thin" x="385" y="118" width="100" height="18"/>
<text class="ts tc" x="435" y="131">forward</text>
<rect class="f2" fill-opacity="0.45" x="485" y="118" width="130" height="18"/>
<rect class="ax thin" x="485" y="118" width="130" height="18"/>
<text class="ts tc" x="550" y="131">backward</text>
<rect class="f3" fill-opacity="0.45" x="615" y="118" width="35" height="18"/>
<rect class="ax thin" x="615" y="118" width="35" height="18"/>
<text class="ts tc" x="632.5" y="131">opt</text>
<text class="tb" x="8" y="162">overhead</text>
<text class="ts" x="650" y="162" text-anchor="end">many short kernels, a gap after each</text>
<text class="ts" x="142" y="183" text-anchor="end">CPU</text>
<rect class="f1" fill-opacity="0.45" x="150" y="170" width="35" height="18"/>
<rect class="ax thin" x="150" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="185" y="170" width="35" height="18"/>
<rect class="ax thin" x="185" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="220" y="170" width="35" height="18"/>
<rect class="ax thin" x="220" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="255" y="170" width="35" height="18"/>
<rect class="ax thin" x="255" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="290" y="170" width="35" height="18"/>
<rect class="ax thin" x="290" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="325" y="170" width="35" height="18"/>
<rect class="ax thin" x="325" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="360" y="170" width="35" height="18"/>
<rect class="ax thin" x="360" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="395" y="170" width="35" height="18"/>
<rect class="ax thin" x="395" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="430" y="170" width="35" height="18"/>
<rect class="ax thin" x="430" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="465" y="170" width="35" height="18"/>
<rect class="ax thin" x="465" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="500" y="170" width="35" height="18"/>
<rect class="ax thin" x="500" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="535" y="170" width="35" height="18"/>
<rect class="ax thin" x="535" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="570" y="170" width="35" height="18"/>
<rect class="ax thin" x="570" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="605" y="170" width="35" height="18"/>
<rect class="ax thin" x="605" y="170" width="35" height="18"/>
<text class="ts" x="142" y="205" text-anchor="end">GPU</text>
<rect class="f1" fill-opacity="0.45" x="176" y="192" width="9" height="18"/>
<rect class="ax thin" x="176" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="211" y="192" width="9" height="18"/>
<rect class="ax thin" x="211" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="246" y="192" width="9" height="18"/>
<rect class="ax thin" x="246" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="281" y="192" width="9" height="18"/>
<rect class="ax thin" x="281" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="316" y="192" width="9" height="18"/>
<rect class="ax thin" x="316" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="351" y="192" width="9" height="18"/>
<rect class="ax thin" x="351" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="386" y="192" width="9" height="18"/>
<rect class="ax thin" x="386" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="421" y="192" width="9" height="18"/>
<rect class="ax thin" x="421" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="456" y="192" width="9" height="18"/>
<rect class="ax thin" x="456" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="491" y="192" width="9" height="18"/>
<rect class="ax thin" x="491" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="526" y="192" width="9" height="18"/>
<rect class="ax thin" x="526" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="561" y="192" width="9" height="18"/>
<rect class="ax thin" x="561" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="596" y="192" width="9" height="18"/>
<rect class="ax thin" x="596" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="631" y="192" width="9" height="18"/>
<rect class="ax thin" x="631" y="192" width="9" height="18"/>
<text class="tb" x="8" y="236">hidden sync</text>
<text class="ts" x="650" y="236" text-anchor="end">the queue drains at the same line every step</text>
<text class="ts" x="142" y="257" text-anchor="end">CPU</text>
<rect class="f1" fill-opacity="0.45" x="150" y="244" width="40" height="18"/>
<rect class="ax thin" x="150" y="244" width="40" height="18"/>
<rect class="ax thin" x="190" y="244" width="160" height="18"/>
<text class="ts tc" x="270" y="257">.item(): wait</text>
<rect class="f2" fill-opacity="0.45" x="350" y="244" width="70" height="18"/>
<rect class="ax thin" x="350" y="244" width="70" height="18"/>
<text class="ts tc" x="385" y="257">launch</text>
<rect class="ax thin" x="420" y="244" width="230" height="18"/>
<text class="ts tc" x="535" y="257">wait</text>
<text class="ts" x="142" y="279" text-anchor="end">GPU</text>
<rect class="f1" fill-opacity="0.45" x="160" y="266" width="190" height="18"/>
<rect class="ax thin" x="160" y="266" width="190" height="18"/>
<text class="ts tc" x="255" y="279">forward</text>
<rect class="f2" fill-opacity="0.45" x="380" y="266" width="220" height="18"/>
<rect class="ax thin" x="380" y="266" width="220" height="18"/>
<text class="ts tc" x="490" y="279">backward</text>
<rect class="f3" fill-opacity="0.45" x="600" y="266" width="50" height="18"/>
<rect class="ax thin" x="600" y="266" width="50" height="18"/>
<text class="ts tc" x="625" y="279">opt</text>
<text class="tb" x="8" y="310">straggler</text>
<text class="ts" x="650" y="310" text-anchor="end">the slow rank waits least in the all-reduce</text>
<text class="ts" x="142" y="331" text-anchor="end">GPU rank 0</text>
<rect class="f1" fill-opacity="0.45" x="150" y="318" width="300" height="18"/>
<rect class="ax thin" x="150" y="318" width="300" height="18"/>
<text class="ts tc" x="300" y="331">compute</text>
<rect class="ax thin" x="450" y="318" width="175" height="18"/>
<text class="ts tc" x="537.5" y="331">all-reduce (mostly waiting)</text>
<rect class="f3" fill-opacity="0.45" x="625" y="318" width="25" height="18"/>
<rect class="ax thin" x="625" y="318" width="25" height="18"/>
<text class="ts" x="142" y="353" text-anchor="end">GPU rank 1</text>
<rect class="f1" fill-opacity="0.45" x="150" y="340" width="425" height="18"/>
<rect class="ax thin" x="150" y="340" width="425" height="18"/>
<text class="ts tc" x="362.5" y="353">compute</text>
<rect class="ax thin" x="575" y="340" width="50" height="18"/>
<text class="ts tc" x="600" y="353">all-r.</text>
<rect class="f3" fill-opacity="0.45" x="625" y="340" width="25" height="18"/>
<rect class="ax thin" x="625" y="340" width="25" height="18"/>
<text class="ts" x="150" y="380">time →</text>
</svg>
<figcaption>Figure 3. What the usual problems look like in a trace of one step. White boxes are waiting. In the healthy step the CPU finishes launching early and the GPU row has no gaps. In the last pair the two GPUs (called <strong>ranks</strong>) take the same total time, and the slow one is rank 1, the one that waits least: it arrives last at the point where the two must meet, so the other has to wait for it. (schematic)</figcaption>
</figure>

A long `cudaDeviceSynchronize` box on the CPU row is not work: the CPU is waiting for the GPU. At the end of a step that is good: the CPU has launched everything early, and the GPU has work left. In the middle of a step it marks a **hidden synchronization**, some line that needs a tensor's value on the CPU: `.item()`, `.cpu()`, `print(loss)`, or an `if` on a tensor. Once per step is harmless. Once per layer is not, because the CPU must then stop at every layer and cannot launch the next kernels while the GPU works. If you log numbers such as the loss, keep them as GPU tensors and read them every 50 steps.

If the GPU row is full, read the kernel names. On an A100, `s16816gemm` is a 16-bit matrix multiplication on the Tensor Cores, the units built for it; a plain `sgemm` is a 32-bit one on the ordinary cores, many times slower. This catches a wrong precision that no utilization graph shows.

The profiler is the first choice, not the only one. Nsight Systems is NVIDIA's own profiler, and py-spy looks into a running Python program (`PID` is the number of its process). The fourth command prints where `torch.compile` had to stop and hand control back to Python (graph breaks), and when it compiled again:

| Question | Tool |
|---|---|
| Which operation is slow, and where are the gaps? | `torch.profiler`, 3 to 5 steps |
| What do the CPU, the data workers and the GPU do together? | Nsight Systems: `nsys profile` |
| Where is Python spending its time, or stuck? | `py-spy dump --pid PID`, `py-spy record -o cpu.svg --pid PID` |
| Why does `torch.compile` gain little? | `TORCH_LOGS="graph_breaks,recompiles" python train.py` |
| What fills the GPU memory? | [memory snapshot](https://pytorch.org/blog/understanding-gpu-memory-1/), viewed at pytorch.org/memory_viz |

## The usual fixes, with measured evidence

The best-documented sequence is Karpathy's 2024 lecture that reproduces GPT-2 small on an A100. It is the model and the batch of the MFU example above, 14.1 TFLOP per step. Figure 4 lists the step times he reports and the MFU they imply. For example, 1000 ms per step is 14.1 TFLOP/s, and $$14.1/312 = 4.5\%$$.

<figure class="nb-fig">
<svg viewBox="0 0 650 212" width="650" role="img" aria-label="Bar chart: step time falls from 1000 ms to 90 ms over six changes while MFU rises from 4.5 to 50.2 percent">
<text class="tb" x="190" y="16">time per step</text>
<text class="tb" x="640" y="16" text-anchor="end">MFU</text>
<text class="t" x="182" y="40" text-anchor="end">FP32 baseline</text>
<rect class="f2" fill-opacity="0.5" x="190" y="26" width="330" height="19"/>
<rect class="ax thin" x="190" y="26" width="330" height="19"/>
<text class="t" x="526" y="40">1000 ms</text>
<text class="t" x="640" y="40" text-anchor="end">4.5%</text>
<text class="t" x="182" y="66" text-anchor="end">TF32 matmuls</text>
<rect class="f1" fill-opacity="0.5" x="190" y="52" width="109.89" height="19"/>
<rect class="ax thin" x="190" y="52" width="109.89" height="19"/>
<text class="t" x="305.89" y="66">333 ms</text>
<text class="t" x="640" y="66" text-anchor="end">13.6%</text>
<text class="t" x="182" y="92" text-anchor="end">bf16 autocast</text>
<rect class="f1" fill-opacity="0.5" x="190" y="78" width="99" height="19"/>
<rect class="ax thin" x="190" y="78" width="99" height="19"/>
<text class="t" x="295" y="92">300 ms</text>
<text class="t" x="640" y="92" text-anchor="end">15.1%</text>
<text class="t" x="182" y="118" text-anchor="end">torch.compile</text>
<rect class="f1" fill-opacity="0.5" x="190" y="104" width="42.9" height="19"/>
<rect class="ax thin" x="190" y="104" width="42.9" height="19"/>
<text class="t" x="238.9" y="118">130 ms</text>
<text class="t" x="640" y="118" text-anchor="end">34.7%</text>
<text class="t" x="182" y="144" text-anchor="end">fused attention</text>
<rect class="f1" fill-opacity="0.5" x="190" y="130" width="31.68" height="19"/>
<rect class="ax thin" x="190" y="130" width="31.68" height="19"/>
<text class="t" x="227.68" y="144">96 ms</text>
<text class="t" x="640" y="144" text-anchor="end">47.0%</text>
<text class="t" x="182" y="170" text-anchor="end">vocab 50257 → 50304</text>
<rect class="f1" fill-opacity="0.5" x="190" y="156" width="30.69" height="19"/>
<rect class="ax thin" x="190" y="156" width="30.69" height="19"/>
<text class="t" x="226.69" y="170">93 ms</text>
<text class="t" x="640" y="170" text-anchor="end">48.6%</text>
<text class="t" x="182" y="196" text-anchor="end">fused AdamW</text>
<rect class="f1" fill-opacity="0.5" x="190" y="182" width="29.7" height="19"/>
<rect class="ax thin" x="190" y="182" width="29.7" height="19"/>
<text class="t" x="225.7" y="196">90 ms</text>
<text class="t" x="640" y="196" text-anchor="end">50.2%</text>
</svg>
<figcaption>Figure 4. Training step time of GPT-2 small (124M) on one A100 as six changes are added one after another, and the implied MFU against the 312 TFLOP/s bf16 peak. <span class="nb-credit">Data: step times from the chapter list of A. Karpathy (2024), <a href="https://youtu.be/l8pRSuU81PU">Let's reproduce GPT-2 (124M)</a>; MFU computed here. Figure drawn for this notebook.</span></figcaption>
</figure>

Each change helped as much as it did because of the limit it removed.

- **FP32 to TF32: 3.0×.** FP32 is the ordinary 32-bit format. TF32 is a mode in which the Tensor Cores take 32-bit inputs but round them to fewer digits before multiplying. The baseline reaches 14.1 TFLOP/s. That is only 4.5% of the bf16 peak, but 72% of the 19.5 TFLOP/s an A100 offers for 32-bit arithmetic without Tensor Cores. The job was compute-bound *on the wrong units*. One line, `torch.set_float32_matmul_precision("high")`, moves the matrix multiplications to the right ones.
- **TF32 to bf16: 1.1×.** The peak doubles, from 156 TFLOP/s in TF32 to 312 in bf16, but the step gets only 10% faster. So the matrix multiplications are no longer the bottleneck, and something else now takes most of the step. See [[Mixed-Precision Training]].
- **`torch.compile`: 2.3×.** Now the time sits in memory traffic and kernel launches. The compiler fuses chains of small operations, that is, it turns several kernels into one. So there are fewer launches and data crosses GPU memory fewer times.
- **Fused attention: 1.35×.** `F.scaled_dot_product_attention` replaces several kernels that write the matrix of attention scores (1024 × 1024 per head here) to memory and read it again ([[FlashAttention]]).
- **Vocabulary 50,257 to 50,304, and a fused optimizer: 3% each.** The new size adds 47 tokens that are never used, but it is a multiple of 128 ($$393 \times 128$$). Kernels split matrices into blocks whose sides are powers of 2, and now no incomplete block is left over; `AdamW(..., fused=True)` updates many tensors in one kernel.

Do not expect the same factors elsewhere. Across more than 180 models, `torch.compile` made training 1.41× faster on average (a geometric mean, the usual average for ratios; Ansel et al., 2024). For 7B to 70B models, the PyTorch and IBM teams measured gains of 10% to 23%.

Two more fixes matter often.

- **Variable-length sequences.** A batch is a rectangular tensor, so shorter sequences are filled up with empty tokens (**padding**) to the length of the longest. With lengths 100, 120, 130 and 900, padding to 900 means $$4 \times 900 = 3{,}600$$ positions for 1,250 real tokens, so the other 2,350 positions, 65% of the work, are wasted. Batch similar lengths together (**bucketing**) or put several sequences in one row (**packing**), which doubled the speed of one BERT pretraining phase (Krell et al., 2021).
- **A larger batch.** It raises throughput, the examples processed per second, until the matrices are large enough to keep the Tensor Cores busy. But with larger batches the model gets fewer weight updates per epoch, so it may need more epochs. If you process 30% more images per second but need 40% more epochs, training takes $$1.4/1.3 \approx 1.08$$ times as long as before.

If the fast configuration does not fit in memory, [[Activation Checkpointing]] saves memory by throwing intermediate results away and computing them again later, which costs extra time. Apply it to only as many layers as you need to fit your batch.

## Profiling several GPUs

In the usual way to train on several GPUs, each GPU computes gradients on its own part of the batch. Then the gradients are averaged, and all GPUs make the same update. The averaging must wait until all GPUs have finished, so the step time is that of the *slowest* GPU, not the average. A GPU that holds up the others is a **straggler**.

Rare pauses add up quickly. Suppose each of 128 GPUs pauses once every 500 steps, at its own moment:

1. One GPU gets through a given step without a pause with probability $$1 - 1/500 = 0.998$$.
2. All 128 get through it with probability $$0.998^{128} \approx 0.77$$.
3. So at least one GPU pauses, and holds up all the others, in $$1 - 0.77 = 23\%$$ of the steps.

Lin et al. (2025) studied 3,079 LLM training jobs at ByteDance, each with at least 128 GPUs. In 42.5% of them stragglers made training at least 10% slower. Broken hardware was rarely the reason. The common causes were work split unevenly, sequences of unequal length, and Python's garbage collector, which pauses a program from time to time to free unused memory, at a different time in each process. Running the collector at the same step everywhere made one job 12.6% faster.

To find the straggler, do not compare step times: they are the same everywhere, because everyone waits for the last. Compare the time spent waiting in the all-reduce, the operation that averages the gradients. The GPU with the *shortest* wait is the slow one, because it arrives last. If all wait equally long and adding GPUs still brings little speed, communication itself is the limit; see [[Data Parallelism]].

## Amdahl's law

How much you gain by making one part of a step faster depends on how much of the step that part takes. Take a 200 ms step (invented numbers): 40 ms waiting for data, 100 ms of matrix multiplications, 40 ms of elementwise operations and 20 ms in the optimizer. A GPU with twice the matmul speed halves the 100 ms, and the other 100 ms stay as they are. The table compares this with other fixes.

| Fix | New step | Speed-up |
|---|---|---|
| a GPU with twice the matmul speed | 40 + 50 + 40 + 20 = 150 ms | 1.33× |
| more loader workers: the wait disappears | 0 + 100 + 40 + 20 = 160 ms | 1.25× |
| fusion: elementwise 4× faster | 40 + 100 + 10 + 20 = 170 ms | 1.18× |
| both of the last two | 0 + 100 + 10 + 20 = 130 ms | 1.54× |

The speed-up is the old time divided by the new one, 200/150 = 1.33 in the first row. The two software fixes together (1.54×) beat the new GPU (1.33×), which costs far more. Make this table before you spend a day on anything.

The general rule is **Amdahl's law**. Call the old step time 1. A fraction $$p$$ of it becomes $$s$$ times faster and now takes $$p/s$$. The rest, $$1 - p$$, is unchanged. The speed-up $$S$$ is the old time divided by the new one:

$$
S = \frac{1}{(1-p) + p/s} \;\le\; \frac{1}{1-p} .
$$

In the first row, $$p = 100/200 = 0.5$$ and $$s = 2$$, so $$S = 1/(0.5 + 0.25) = 1.33$$. The bound on the right is the speed-up when the improved part takes no time at all. However fast the matrix multiplications become, this step can never be more than $$1/(1 - 0.5) = 2$$ times faster.

The law assumes that the parts run one after another. Often they overlap. Suppose the data workers need 150 ms per batch in the background and the GPU needs 200 ms. Each batch is ready before the GPU asks for it, so the profile shows no waiting. Halve the GPU time to 100 ms, and the step becomes 150 ms, not 100, because the next batch is not ready earlier. The loader is the new bottleneck. This is why Figure 1 sends you back to question 1 after every fix.

## Check the result, then stop

**A faster run that learns less is not a speed-up.** Compilation, fused kernels and loader settings should give the same numbers up to rounding: run a few hundred steps with the same random seed, so that both runs see the same data and starting weights, and compare the losses. If one curve jumps, or stays above the other by a fixed amount, there is a bug. This also happens to experienced teams: the PyTorch and IBM teams found that compiled and uncompiled training did not match, and needed days of joint debugging. Changes to batch size, sequence length or data order alter the learning problem itself, so judge them only by the *time to a fixed quality*, over several seeds.

**Know the realistic ceiling.** The team that trained BLOOM, an open language model with 176 billion parameters, tuned its 384-GPU setup from under 100 to 150 TFLOP/s per GPU in a few weeks. They knew that about 155 was the best anyone sustained on such hardware at the time, so they stopped and started training (Bekman, 2023).

**Do the arithmetic.** Making a 4-day run 10% shorter saves $$0.1 \times 96 = 9.6$$ hours, once. If the work takes you two days, it pays only if you repeat the run several times. The first hour of profiling nearly always pays, because it finds the big mistakes: in Figure 4 the wrong precision alone made training 3 times slower. Later hours find smaller things and rarely pay.

A routine for a new project:

1. Time 100 steady steps and estimate MFU.
2. Repeat with one batch kept in GPU memory (does data loading cost time?), then with one GPU (does communication?).
3. Turn on mixed precision, fused attention, `torch.compile` and the fused optimizer. Time each separately.
4. Take one trace and explain every large gap.
5. Check that the loss curve did not change, write the numbers down, and train.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">You time the forward pass at 3 ms, the backward pass at 5 ms and `loss.item()` at 110 ms. A colleague suggests removing `loss.item()`: the step would then take 8 ms instead of 118, more than 14 times faster. What will happen?</summary>

Almost nothing. The first two numbers are the time to *queue* the kernels; `.item()` is the first call that must wait for them, so the GPU time of the whole step lands on it. Without it the wait moves to the next synchronization, and the step still takes about as long. Put `torch.cuda.synchronize()` before each clock read to get the true split ([Measure correctly](#measure-correctly)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">GPT-2 small (0.86 GFLOP per token) trains at 90,000 tokens/s on one H100 with a dense bf16 peak of 989 TFLOP/s. What is the MFU, and `nvidia-smi` shows 99%: is there room for improvement?</summary>

The job does $$0.86 \times 10^9 \times 9 \times 10^4 = 77$$ TFLOP/s, so MFU is $$77/989 \approx 8\%$$. There is a lot of room. The 99% only says that some kernel was running nearly all the time. Since the GPU row is full, look at which kernels run: a wrong precision, unfused attention, or many memory-bound elementwise operations are the likely causes.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On 4 GPUs, the traces show all-reduce times of 45, 44, 6 and 46 ms. All ranks report the same step time. Which rank do you investigate?</summary>

The third, with 6 ms. All-reduce is a collective, an operation that all ranks do together. It cannot finish before the last rank arrives, so the ranks that arrive early wait and show long all-reduces, while the straggler finds everyone ready. It loses about 40 ms before the collective: compare its data loading, sequence lengths, clock speed and CPU load with the others.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Attention takes 30% of a step. A new kernel makes it 3 times faster, but the step only gets 8% shorter. What did Amdahl's law predict, and what could explain the difference?</summary>

With $$p = 0.3$$ and $$s = 3$$, attention shrinks from 30% of the old step to 10%, and the rest stays 70%. So Amdahl predicts $$1/(0.7 + 0.1) = 1.25$$×, a step 20% shorter. Possible reasons: something that ran in parallel, such as the data loader or communication, is now the longest path; the new kernel applies only in some layers, or falls back to the slow version for some inputs; or the 30% came from a run with profiler overhead. Measure again with a cached batch and look at the kernel names.

</details>

## Learn more

- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) (2022): the three regimes; the best first read.
- [Hugging Face, Profiling in PyTorch](https://huggingface.co/blog/torch-profiler) (2026): reads real traces question by question, with a cheat sheet.
- [Karpathy, Let's reproduce GPT-2 (124M)](https://youtu.be/l8pRSuU81PU), from 1:22:18: every speed-up of Figure 4, live.
- [Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu/) (Spring 2026): lectures on resource accounting, GPUs and kernels; assignment 2 makes you profile your own Transformer.
- [Bekman, Machine Learning Engineering](https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md): a practitioner's handbook, with the BLOOM story.
- [PyTorch Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html): the official checklist.
- [Maximizing Training Throughput with FSDP](https://pytorch.org/blog/maximizing-training/) and its [sequel with torch.compile](https://pytorch.org/blog/maximizing-training-throughput/) (2024): MFU tables for 7B to 70B models.
- Measurements quoted here: [TorchBench](https://arxiv.org/abs/2304.14226) (Hao et al., 2023), [PyTorch 2](https://pytorch.org/assets/pytorch2-2.pdf) (Ansel et al., 2024), [stragglers at ByteDance](https://arxiv.org/abs/2505.05713) (Lin et al., 2025), [sequence packing](https://arxiv.org/abs/2107.02027) (Krell et al., 2021), [PaLM](https://arxiv.org/abs/2204.02311) (Chowdhery et al., 2022), [utilization across a fleet](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/) (NVIDIA, 2026).
