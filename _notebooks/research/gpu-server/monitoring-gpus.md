---
title: Monitoring GPUs
updated: 2027-01-01
order: 3
tags: [gpu-server, monitoring]
aliases: [nvidia-smi, nvtop, CUDA_VISIBLE_DEVICES, GPU Utilization]
---
> **Why it matters.** A GPU hour is the most expensive thing in your research budget, and a GPU can be busy without doing useful work. Reading nvidia-smi properly tells you whether a card is free, who holds it, whether your job is using it well, and why memory did not come back after a crash. A few minutes of monitoring often finds a 2–3× speed-up hiding in the data loader.

**Builds on:** [[How a GPU Works]] · [[Processes and Resources]] · [[tmux and Long-Running Jobs]] · [[Comparing GPUs]]<br>**Leads to:** [[CUDA, Drivers and Python Environments]] · [[Job Schedulers and Slurm]] · [[Kernels and Compilers]] · [[Debugging Training]]
{: .nb-path}

## Where the numbers come from

Every number in this note comes from the **NVIDIA driver**. The driver keeps counters for each GPU: how much memory is allocated, how often a kernel was running, how much power the board draws. A library called **NVML** (NVIDIA Management Library) reads those counters, and `nvidia-smi` ("system management interface") is a small command-line program on top of NVML. nvtop, gpustat, DCGM and the GPU panels of Weights & Biases all read the same NVML counters. So once you understand nvidia-smi's fields, you understand all of these tools.

Two consequences follow. First, nvidia-smi knows about **devices and processes**, not about your model: it cannot tell you which layer is slow. For that you need a profiler (last section). Second, nvidia-smi talks to the driver directly, so it ignores the `CUDA_VISIBLE_DEVICES` variable that your Python program obeys. That mismatch causes a lot of confusion, and has its own section below.

## Reading nvidia-smi, field by field

Open a terminal on the server and run it with no arguments:

```bash
nvidia-smi
```

The output below is an example from a server with two A100 80GB SXM cards, one busy and one idle (your numbers will differ):

```text
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.54.15              Driver Version: 550.54.15      CUDA Version: 12.4     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA A100-SXM4-80GB          On  |   00000000:07:00.0 Off |                    0 |
| N/A   61C    P0            352W /  400W |   71234MiB /  81920MiB |     98%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
|   1  NVIDIA A100-SXM4-80GB          On  |   00000000:0F:00.0 Off |                    0 |
| N/A   33C    P0             62W /  400W |       4MiB /  81920MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A    123456      C   python                                      71224MiB |
+-----------------------------------------------------------------------------------------+
```

### The header line

- **Driver Version** is the version of the NVIDIA kernel driver installed on the machine. Only an administrator can change it.
- **CUDA Version** is *not* the CUDA you are using. It is the newest CUDA version this driver fully supports. Your PyTorch may bundle an older CUDA, and that is fine; [[CUDA, Drivers and Python Environments]] explains the rule.
- Drivers from the 610 branch (2026) on label these two **KMD Version** (kernel-mode driver) and **CUDA UMD Version** (user-mode driver). The meaning is the same.

### The per-GPU block

Each GPU gets three lines. Going left to right, top to bottom:

- **GPU** is the index (0, 1, ...) in PCI bus order. **Name** is the model. **Bus-Id** is its PCI address. It belongs to the slot, which helps when indices get renumbered. The card itself has a permanent ID, the UUID that `nvidia-smi -L` prints.
- **Persistence-M** (persistence mode). Normally the driver unloads its state when no program uses the GPU, and the next program waits a second or more while it is set up again. With persistence mode **On** the driver keeps the GPU initialized. Servers usually turn it on at boot (via the `nvidia-persistenced` daemon); you do not need to touch it.
- **Disp.A** (display active) says whether a display is set up on the GPU. On a server it is Off.
- **Volatile Uncorr. ECC** counts *uncorrectable* memory errors since the driver was loaded. ECC (error-correcting code) memory detects and fixes single-bit flips; uncorrectable ones mean data was corrupted. Datacenter cards (A100, H100) have ECC on; workstation cards often show Off or N/A. Anything other than 0 here means hardware trouble: tell the admin and do not trust results computed on that card.
- **Fan** is N/A on passively cooled datacenter cards (the server's fans cool them). **Temp** is the GPU die temperature. When a card gets too hot it lowers its clocks to protect itself, and your job slows down without any error message. `nvidia-smi -q -d TEMPERATURE` prints your card's own slowdown and shutdown thresholds.
- **Perf** is the performance state, from P0 (maximum performance) to P8 or P12 (idle, low clocks). A working datacenter card sits in P0, while a GeForce card usually runs CUDA programs in P2. Both are normal, and so is an idle GPU in P8.
- **Pwr:Usage/Cap** is the current power draw and the limit. This is a better "is it really working" signal than GPU-Util: dense matrix multiplications on Tensor Cores make a card draw close to its cap (the A100 SXM is a 400 W card), while a GPU that is "100% utilized" by small or memory-bound kernels draws much less.
- **Memory-Usage** is device memory in use out of the total, in MiB (1 MiB = 2²⁰ bytes, so 81920 MiB = 80 GiB). It counts everything every process has reserved, including PyTorch's cache (see below), so it is an upper bound on what your tensors need.
- **GPU-Util** is explained in its own section, because it is the most misread number on the screen.
- **Compute M.** (compute mode). *Default* lets several processes share the GPU. *Exclusive_Process* allows only one process at a time; some clusters set it so jobs cannot collide.
- **MIG M.** is Multi-Instance GPU mode. A100 and H100 can be split in hardware into up to seven smaller, isolated GPUs, each with its own memory and SMs. If MIG is *Enabled*, `nvidia-smi -L` lists the instances, each with an ID that starts with `MIG-`, and you select one with `CUDA_VISIBLE_DEVICES=MIG-...`. Older workstation cards (A5000, A6000) do not support MIG; some newer ones, such as the RTX PRO 6000 Blackwell, do.

### The process table

The bottom table lists every process that holds memory on a GPU: the GPU index, the **PID** (process ID, see [[Processes and Resources]]), the type (**C** = compute, i.e. CUDA; **G** = graphics), the program name and how much memory it holds. GI and CI are MIG instance IDs (N/A without MIG). It does *not* show the user. Inside a container, this table is often empty or shows PIDs from the host, because the container has its own process namespace.

## GPU-Util is not "percent of FLOPs"

NVIDIA defines GPU-Util as the percentage of time, over the last sample period (between 1/6 s and 1 s depending on the card), during which **at least one kernel was running** on the GPU. That is all. It does not ask how many of the GPU's SMs (streaming multiprocessors, the GPU's cores; see [[How a GPU Works]]) that kernel used, or whether it was doing arithmetic or waiting for memory.

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="Three GPU timelines: healthy, starved by the data loader, and tiny kernels; GPU-Util reads 100 percent for both the healthy and the tiny-kernel case">
<text class="ts" x="170" y="16">fraction of SMs busy over one second →</text>
<text class="tb" x="470" y="16">nvidia-smi</text>
<text class="tb" x="565" y="16">SMs busy</text>
<text class="tb" x="10" y="50">Healthy training</text>
<text class="ts" x="10" y="66">big kernels back to back</text>
<rect class="fm" x="170" y="30" width="280" height="44"/>
<rect class="f1" fill-opacity="0.7" x="170.0" y="34.4" width="86.8" height="39.6"/>
<rect class="f1" fill-opacity="0.7" x="259.6" y="34.4" width="92.4" height="39.6"/>
<rect class="f1" fill-opacity="0.7" x="354.8" y="34.4" width="92.4" height="39.6"/>
<line class="ax" x1="170" y1="74" x2="450" y2="74"/>
<text class="t" x="470" y="56">≈ 100%</text>
<text class="t" x="565" y="56">≈ 90%</text>
<text class="tb" x="10" y="122">Starved by data</text>
<text class="ts" x="10" y="138">GPU waits for each batch</text>
<rect class="fm" x="170" y="102" width="280" height="44"/>
<rect class="f1" fill-opacity="0.7" x="170.0" y="106.4" width="28.0" height="39.6"/>
<rect class="f1" fill-opacity="0.7" x="268.0" y="106.4" width="28.0" height="39.6"/>
<rect class="f1" fill-opacity="0.7" x="366.0" y="106.4" width="28.0" height="39.6"/>
<line class="ax" x1="170" y1="146" x2="450" y2="146"/>
<text class="t" x="470" y="128">≈ 30%</text>
<text class="t" x="565" y="128">≈ 27%</text>
<text class="tb" x="10" y="194">Tiny kernels</text>
<text class="ts" x="10" y="210">one small kernel at a time</text>
<rect class="fm" x="170" y="174" width="280" height="44"/>
<rect class="f1" fill-opacity="0.7" x="170.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="184.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="198.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="212.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="226.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="240.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="254.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="268.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="282.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="296.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="310.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="324.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="338.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="352.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="366.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="380.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="394.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="408.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="422.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="436.6" y="212.7" width="12.9" height="5.3"/>
<line class="ax" x1="170" y1="218" x2="450" y2="218"/>
<text class="t" x="470" y="200">≈ 100%</text>
<text class="t" x="565" y="200">≈ 12%</text>
<text class="ts" x="170" y="234">0 s</text>
<text class="ts" x="436" y="234">1 s</text>
</svg>
<figcaption>Figure 1. GPU-Util only asks "was any kernel running?" during each sample. A starved GPU shows gaps and a low reading, which is easy to spot. A GPU that runs one small kernel after another reads 100% while most of its SMs sit idle (blue height = share of SMs in use).</figcaption>
</figure>

So read GPU-Util in one direction only:

- **Low GPU-Util is a reliable alarm.** If it sits at 30%, the GPU is idle 70% of the time, almost always waiting for data or for the CPU. This is the most common problem and the easiest to fix (see "Low utilization" below).
- **High GPU-Util is not proof of efficiency.** A batch-size-1 inference loop, a model with many tiny layers, or a memory-bound kernel can all show 100%. The top and bottom rows of Figure 1 look identical to someone who reads only the percentage.

The honest measure of how well training uses the hardware is **MFU** (model FLOPs utilization): the FLOPs your model needs per second divided by the GPU's peak. For a Transformer, training costs about 6 FLOPs per parameter per token ([[FLOPs and Memory of a Transformer]]). Say your 1.3B-parameter model trains at 12,000 tokens/s on one A100 (peak about 312 TFLOP/s in dense bf16):

$$
6 \times 1.3 \times 10^{9} \times 12{,}000 = 9.36 \times 10^{13} \text{ FLOP/s} = 93.6 \text{ TFLOP/s}
$$

$$
\text{MFU} = 93.6 / 312 = 30\%
$$

nvidia-smi would show close to 100% for this run. Well-tuned large-model training often reaches 30–50% MFU; [[Comparing GPUs]] has the peak numbers for other cards. Between GPU-Util and MFU sit two cheap signals: **power draw** near the cap, and **SM clocks** at their normal boost value (not lowered by heat or a power limit).

If your cluster runs NVIDIA **DCGM** (Data Center GPU Manager), it exposes finer counters, such as the fraction of SMs active and the fraction of cycles the Tensor Cores are busy. Ask the admins whether a dashboard exists; it answers "is my job using the Tensor Cores?" directly.

## Watching over time

A single snapshot says little. Three ways to watch:

```bash
watch -n 1 nvidia-smi          # rerun nvidia-smi every second, full screen; Ctrl-C to quit
nvidia-smi -l 1                # nvidia-smi's own loop: prints a new table every second
nvidia-smi dmon                # one compact line per GPU per second: power, temp, SM %, memory %, clocks
```

`watch` is a general tool: it reruns any command every *n* seconds and redraws the screen, so `watch -n 2 'df -h /data'` works too. `dmon` ("device monitor") is the best of the three for spotting patterns, because each second is a new line and you see the history scroll by. `nvidia-smi pmon` is the same per process.

Optional, more pleasant tools: **nvtop** draws htop-like live graphs of utilization and memory per GPU and lists processes *with their user*; on recent Ubuntu it is in the standard repositories (`sudo apt install nvtop`, or ask the admin). **gpustat** (`pip install gpustat`, then `gpustat -i 1`) prints one colourful line per GPU with the user and memory of each process. Both read NVML, so they show the same numbers.

### Logging GPU metrics to a CSV

For a long run you want a log you can plot later next to your loss curve. `--query-gpu` picks fields and `--format=csv` makes the output machine-readable:

```bash
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm \
           --format=csv -l 5 > gpu_log.csv &
# -l 5         sample every 5 seconds
# > file &     write to a file and run in the background (see Processes and Resources)
kill %1        # later: stop the background logger (job number 1 in this shell)
```

The file looks like this:

```text
timestamp, index, utilization.gpu [%], utilization.memory [%], memory.used [MiB], power.draw [W], temperature.gpu, clocks.current.sm [MHz]
2026/12/06 10:15:02.511, 0, 97 %, 41 %, 71234 MiB, 351.84 W, 61, 1410 MHz
```

`utilization.memory` is the share of time device memory was being read or written, not how full it is (that is `memory.used`). Add `noheader,nounits` to the format (`--format=csv,noheader,nounits`) when a script will parse the numbers. `nvidia-smi --help-query-gpu` lists every field with a one-line meaning; it is worth reading once.

When a run is mysteriously slow, check whether the GPU lowered its clocks and why:

```bash
nvidia-smi -q -d PERFORMANCE   # "clocks event reasons" (older drivers: "throttle reasons"): power cap, thermal, idle...
nvidia-smi -q -d CLOCK         # current vs maximum clocks
```

An *Active* thermal or power slowdown on one card of a server, while its neighbours are fine, usually means a cooling problem; report it.

## Who is using this GPU?

Before you start anything on a shared server, look. nvidia-smi gives PIDs, not users, so join the two with `ps`:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
# 123456, 71224 MiB

ps -o user=,pid=,etime=,args= -p 123456
# bob   123456   2-03:14:07 python train.py --config big.yaml
```

`ps -o` chooses columns: `user`, `pid`, `etime` (elapsed time since the process started, here 2 days 3 hours) and `args` (the full command line). The `=` after each name drops the header. A loop does it for every GPU process at once:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits \
  | while IFS=', ' read -r pid mem; do
      echo "$mem MiB  $(ps -o user=,etime=,args= -p "$pid")"
    done
```

The loop works like this:

1. `nvidia-smi` prints one line per GPU process, such as `123456, 71224`, and the pipe passes these lines to the loop ([[Pipes and Text Processing]] explains pipes).
2. `while ... read -r pid mem` takes one line at a time and stores its two columns in `pid` and `mem` ([[Users, Permissions and Scripts]] has more on loops). `IFS=', '` tells `read` to split the line at commas and spaces.
3. `$(ps ... -p "$pid")` looks up the user, the running time and the command of that PID, and `echo` prints them after the memory.

Two more ways to find GPU users:

```bash
nvtop                          # shows the USER column directly
fuser -v /dev/nvidia*          # every process that has a GPU device file open
```

Every CUDA program opens the device files `/dev/nvidia0`, `/dev/nvidia1`, ... and `/dev/nvidiactl`. `fuser -v` lists who holds them, which also catches processes that nvidia-smi does not show (for example, from a container). Without root you see only your own processes this way, because other users' open files are private.

## Choosing GPUs with CUDA_VISIBLE_DEVICES

A CUDA program sees every GPU on the machine by default, and PyTorch puts your tensors on GPU 0 unless told otherwise. On a shared server GPU 0 is often someone else's. The environment variable `CUDA_VISIBLE_DEVICES` restricts which GPUs the CUDA runtime lets your process see:

```bash
CUDA_VISIBLE_DEVICES=2 python train.py          # only physical GPU 2 is visible
CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 train.py
export CUDA_VISIBLE_DEVICES=1                   # for every later command in this shell
CUDA_VISIBLE_DEVICES= python eval.py            # empty: no GPU at all (forces CPU)
```

(An environment variable is a name=value setting that a process passes on to the programs it starts; [[Users, Permissions and Scripts]] covers them.) Four facts about it save hours:

1. **Visible GPUs are renumbered from 0.** With `CUDA_VISIBLE_DEVICES=2,3`, your program's `cuda:0` is physical GPU 2 and `cuda:1` is physical GPU 3. Code that hard-codes `cuda:2` will now fail with "invalid device ordinal". Write `cuda` or `cuda:0` and choose GPUs from outside.
2. **nvidia-smi ignores it.** nvidia-smi always shows physical indices. Your process on "cuda:0" appears under GPU 2.
3. **The default order may not match nvidia-smi.** CUDA numbers GPUs fastest first by default, while nvidia-smi numbers them in PCI bus order. On a server with mixed cards they can disagree. Set `export CUDA_DEVICE_ORDER=PCI_BUS_ID` (for example in your `~/.bashrc`) so both use the same numbers.
4. **It must be set before CUDA starts.** Setting `os.environ["CUDA_VISIBLE_DEVICES"]` inside Python works only if it happens before the first CUDA call (before anything touches `torch.cuda`). Setting it on the command line is safer.

A small habit picks the emptiest GPU automatically:

```bash
gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | sort -t, -k2 -n | head -n 1 | cut -d, -f1)
echo "using GPU $gpu"
CUDA_VISIBLE_DEVICES=$gpu python train.py
```

`sort -t, -k2 -n` sorts the lines numerically by the second comma-separated field (memory used), `head -n 1` keeps the least-used GPU, and `cut -d, -f1` keeps its index. On a cluster with a scheduler you never do this: Slurm sets `CUDA_VISIBLE_DEVICES` for you to the GPUs it gave your job ([[Job Schedulers and Slurm]]).

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"tasks":[{"prompt":"Show the GPUs and the processes running on them.","hint":"nvidia-smi","check":[{"type":"command_matches","regex":"^\\s*nvidia-smi\\s*$"},{"type":"output_contains","text":"48213"}]},{"prompt":"GPU 1 is busy. Find out who owns its process and how long it has been running.","hint":"ps -o user,pid,etime,cmd -p 48213","check":[{"type":"command_matches","regex":"^\\s*ps\\b"},{"type":"output_contains","text":"bob"}]},{"prompt":"Print index, memory used and utilization of every GPU as CSV.","hint":"nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv","check":[{"type":"command_matches","regex":"--query-gpu=\\S*memory\\.used"},{"type":"command_matches","regex":"--query-gpu=\\S*utilization\\.gpu"},{"type":"command_matches","regex":"--format=csv"}]},{"prompt":"Make only the free GPU visible to programs you start from this shell.","hint":"export CUDA_VISIBLE_DEVICES=0","check":{"type":"env","name":"CUDA_VISIBLE_DEVICES","value":"0"}},{"prompt":"Check with PyTorch how many GPUs it now sees, and which.","hint":"python -c \"import torch; print(torch.cuda.device_count(), torch.cuda.get_device_name(0))\"","check":[{"type":"command_matches","regex":"^\\s*python3?\\s+-c"},{"type":"output_contains","text":"1 NVIDIA"}]},{"prompt":"Try to stop the process on GPU 1.","hint":"kill 48213","check":[{"type":"command_matches","regex":"^\\s*kill\\b.*48213"},{"type":"output_contains","text":"Operation not permitted"}]}]}'></div>
<figcaption>Try it: a simulated shared server with two GPUs, one of them taken by another user. Watch it with nvidia-smi, gpustat or watch -n 1 nvidia-smi (Ctrl-C stops it), then pick the free GPU for your own work.</figcaption>
</figure>

## Memory that does not come back

### PyTorch's caching allocator

Asking the driver for GPU memory (`cudaMalloc`) is slow and can force the GPU to synchronize. So PyTorch keeps memory it has used in a **cache**: when a tensor is freed, its block stays reserved by your process and is reused for the next tensor of a similar size. That is why nvidia-smi shows your process holding, say, 60 GB even when your live tensors need 35 GB. On top of that, each process pays a fixed cost for its **CUDA context** (the driver's state for that process, plus loaded kernels), typically a few hundred MB per GPU it touches.

PyTorch tells you the real split:

```python
import torch
print(torch.cuda.memory_allocated() / 2**30, "GiB in live tensors")
print(torch.cuda.memory_reserved() / 2**30, "GiB reserved by the cache (what nvidia-smi sees, minus the context)")
print(torch.cuda.max_memory_allocated() / 2**30, "GiB peak of live tensors so far")
print(torch.cuda.memory_summary())   # a long table: allocations, cache, fragmentation
torch.cuda.empty_cache()             # give unused cached blocks back to the driver
```

`empty_cache()` frees only blocks that no tensor uses. It does not free tensors you still reference, and it makes the next allocations slower, so do not call it in a training loop. Its real use is in a Jupyter notebook: after `del model` and `import gc; gc.collect()`, it returns the memory so another process can use it. A Jupyter kernel that has touched CUDA holds its context and cache until you restart the kernel, which is the most common way to "lose" a GPU on a shared server.

When you hit `CUDA out of memory`, read the whole message. It reports how much memory PyTorch has allocated to tensors, and how much is *reserved but unallocated*, which means held in the cache but not used by any tensor. This second number tells you what to do.

**If it is large**, the memory is fragmented: enough is free in total, but not in one piece. For example, two separate free blocks of 3 GiB cannot hold one tensor of 4 GiB, although 6 GiB are free. Setting `PYTORCH_ALLOC_CONF=expandable_segments:True` before starting often helps (before PyTorch 2.10 the variable was called `PYTORCH_CUDA_ALLOC_CONF`, a name that still works).

**If it is small**, you really need less memory: a smaller batch with gradient accumulation, [[Mixed-Precision Training]], [[Activation Checkpointing]], or sharding with [[ZeRO and FSDP]].

### Leftover processes

You pressed Ctrl-C on a multi-GPU job, the terminal returned, and nvidia-smi still shows memory in use. Usually some **child processes are still running**: one rank of a `torchrun` job that did not get the signal, or a process stuck waiting on a collective. Find and stop them:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader   # which PIDs still hold memory
ps -o pid,ppid,stat,etime,args -u "$USER" | grep -i python             # your python processes, with parent PID and state
kill 123456                    # SIGTERM: ask politely, lets the process clean up
kill -9 123456                 # SIGKILL: only if it ignores SIGTERM; cannot clean up
pkill -u "$USER" -f train.py   # every process of yours whose command line contains train.py
```

Check the `pkill` pattern with `pgrep -u "$USER" -af train.py` first: `-f` matches anywhere in the command line, so a short pattern can match more than you meant. Never `kill` other users' processes, even if you could; write to them or to the admin. [[Processes and Resources]] explains signals and the `stat` column.

A true **zombie** (state `Z` in `ps`) has already exited and released its GPU memory; only its entry in the process table remains, waiting for the parent to read its exit code. If memory stays allocated with no process listed anywhere, the culprit is usually a process in another container or a process stuck in the kernel (state `D`). The last resort is `nvidia-smi --gpu-reset -i 2` (root only, and only when nothing uses that GPU) or a reboot: that is a job for the admin.

## Sharing a server politely

A shared GPU server works on trust. A few habits keep it working:

- **Look before you launch**: nvidia-smi or nvtop, then pick GPUs that are free and pin them with `CUDA_VISIBLE_DEVICES`. Never launch on "all GPUs" by default.
- **Take only what you use.** JAX preallocates 75% of each visible GPU's memory by default (set `XLA_PYTHON_CLIENT_PREALLOCATE=false`), and TensorFlow by default grabs nearly all of it, so a small test can block a whole card. In PyTorch, `torch.cuda.set_per_process_memory_fraction(0.5)` caps your share if you must co-locate.
- **Release what you finish with.** Shut down idle Jupyter kernels; do not keep an interactive session holding a GPU overnight.
- **Mind the CPU and disk too.** Data loaders with 32 workers each on four jobs starve everyone's CPUs; use `nice` for CPU-heavy preprocessing; keep datasets out of `/tmp` and the shared home disk unless that is the agreed place.
- **Follow the local rules**: a booking sheet, a chat channel, or a scheduler. If a cluster uses Slurm, never run jobs on the nodes outside it.

## Finding the cause of low utilization

GPU-Util low or jumping between 0% and 100%? The GPU is waiting, usually for one of three things:

- the files of the next batch are read too slowly;
- the CPU takes too long to decode and prepare the batch;
- copying the batch to the GPU takes too long.

The first two make the training loop wait for its next batch. So start by timing the **data** and the **compute** of each step separately. The code below counts the copy as compute.

```python
import time, torch

t0 = time.perf_counter()
for step, (x, y) in enumerate(loader):
    t1 = time.perf_counter()                       # the batch has arrived
    x = x.cuda(non_blocking=True); y = y.cuda(non_blocking=True)
    loss = train_step(model, x, y)                 # forward, backward, optimizer step
    torch.cuda.synchronize()                       # wait for the GPU, or the time below is meaningless
    t2 = time.perf_counter()
    if step % 20 == 0:
        print(f"step {step}: waiting for data {t1 - t0:.3f}s, compute {t2 - t1:.3f}s")
    t0 = t2
```

The `synchronize` matters because CUDA calls are *asynchronous*: Python queues the kernels and moves on immediately, so without it you would time only the queuing. (Use this only for diagnosis; the synchronization itself costs a little.) If "waiting for data" is comparable to "compute", the input pipeline is the bottleneck. Two more checks narrow it down:

- **Feed the model a fixed batch** (load one batch, then train on it repeatedly). If the step time and GPU-Util jump up, the model is fine and the data path is slow.
- **Watch `htop` while training.** If the data loader worker processes sit at 100% CPU each, you are **CPU bound**: decoding JPEGs, resizing, augmenting. If the CPUs are mostly idle but the step still waits, you are **I/O bound**: reading files is slow. Processes in state `D` and a high `wa` (I/O wait) value in `top` confirm it. `iostat -x 1` (package `sysstat`) shows how busy each disk is.

The fixes, in the order to try them:

```python
loader = torch.utils.data.DataLoader(
    dataset, batch_size=256, shuffle=True,
    num_workers=8,            # parallel worker processes; start near the CPU cores per GPU, then tune
    pin_memory=True,          # page-locked host memory: faster, asynchronous copies to the GPU
    persistent_workers=True,  # keep workers alive between epochs instead of restarting them
    prefetch_factor=4,        # batches each worker prepares ahead (needs num_workers > 0)
)
```

- **CPU bound**: more `num_workers` (up to the cores you are allowed; `nproc` prints the count), cheaper augmentation, decode at lower resolution, move augmentation to the GPU, or preprocess once and store the result (e.g. resized images, pre-extracted features, or tiles cut from a very large image instead of reading all of it each time).
- **I/O bound**: many small files on a network filesystem are slow; pack them into a few large files (WebDataset tar shards, HDF5, LMDB), or copy the dataset to the node's local SSD at the start of the job.
- **Copy overhead**: `pin_memory=True` with `.cuda(non_blocking=True)` overlaps the host-to-device copy with compute ([[NVLink, PCIe and Interconnects]] explains why pinned memory is faster).
- **Small kernels** (GPU-Util high, but slow): a bigger batch, [[Mixed-Precision Training]], `torch.compile` and CUDA graphs ([[Kernels and Compilers]]).

## A first look at the PyTorch profiler

When the simple timing is not enough, the **PyTorch profiler** records every operator on the CPU and every kernel on the GPU for a few steps:

```python
from torch.profiler import profile, schedule, ProfilerActivity

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=schedule(wait=1, warmup=1, active=3, repeat=1),   # skip 1 step, warm up 1, record 3, then stop
    on_trace_ready=lambda p: p.export_chrome_trace("trace.json"),
) as prof:
    for step, (x, y) in enumerate(loader):
        train_step(model, x.cuda(), y.cuda())
        prof.step()                                        # tell the profiler a step ended
        if step >= 5:
            break

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
```

Keep the `repeat=1`. Without it a second cycle starts right away, its warm-up clears the recorded events, and the table at the end comes out empty.

The table lists the operators that took the most GPU time: in a healthy Transformer the top rows are matrix multiplications (`aten::mm`, `aten::addmm`, `aten::bmm`) and attention. The file `trace.json` is a timeline: copy it to your laptop (`scp` or `rsync`, [[SSH and Remote Servers]]) and open it at ui.perfetto.dev or `chrome://tracing`. Look for three things:

- **Gaps on the GPU row**: the GPU is idle. If the CPU row shows `enumerate(DataLoader)...__next__` during the gap, the data loader is the cause.
- **A long row of tiny kernels**: overhead-bound; fusion and compilation help.
- **Unexpected `cudaStreamSynchronize` or memcpy calls**: something forces the CPU to wait for the GPU, often a `.item()`, `.cpu()` or `print(loss)` inside the loop. Log the loss every *n* steps instead of every step.

Figure 2 is a real trace of one training step on several GPUs, annotated.

<figure class="nb-fig">
<img src="/assets/img/notebook/monitoring-gpus-profiler-trace.png" alt="A PyTorch profiler trace opened in a timeline viewer. Top: two CPU threads, one running the forward pass and one the backward pass, launching kernels. Bottom: GPU 0 rows with SM efficiency, utilization, a compute stream and two communication streams. Arrows show the CPU launching kernels ahead of the GPU. The first communication stream is busy at the same time as the compute stream; after the backward pass the compute stream sits idle while a long NCCL all-reduce kernel runs on the second one. During that gap the utilization row stays high and the SM efficiency row drops to nearly zero." width="680" loading="lazy">
<figcaption>Figure 2. One training step of a multi-GPU run in the trace viewer. The CPU threads (top) run ahead and queue kernels asynchronously; the GPU rows (bottom) show when the work actually executes. The communication on stream 32 overlaps the computation on stream 7. The all-reduce on stream 40 does not: it starts only when the backward pass is done, and the compute stream then sits idle for almost a second. This gap on the GPU row is caused by communication, not by the data loader. The utilization row stays high during the gap, because the all-reduce is a kernel too; only the SM efficiency row, the estimated share of SMs in use, drops to nearly zero.
<span class="nb-credit">Source: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Profiling GPU compute and communication". Apache-2.0.</span></figcaption>
</figure>

For deeper work, NVIDIA's **Nsight Systems** (`nsys profile python train.py`) records a similar timeline for the whole process, including NCCL communication.

## Cheat sheet

These are the commands from this note you will use most often.

| Command | What it does |
|---|---|
| `nvidia-smi` | snapshot of every GPU and every process holding GPU memory |
| `watch -n 1 nvidia-smi` | refresh that snapshot every second |
| `nvidia-smi dmon` | one line per GPU per second: power, temperature, SM and memory activity |
| `nvidia-smi -L` | list GPUs (and MIG instances) with their UUIDs |
| `nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv -l 5` | log chosen fields as CSV every 5 s |
| `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` | PIDs and memory of GPU processes |
| `nvidia-smi --help-query-gpu` | every queryable field and what it means |
| `nvidia-smi -q -d PERFORMANCE` | why the clocks are lowered (power, heat) |
| `nvidia-smi topo -m` | how the GPUs are connected (NVLink, PCIe) |
| `ps -o user=,etime=,args= -p PID` | who owns a process, how long it has run, its command |
| `fuser -v /dev/nvidia*` | your processes that have a GPU open |
| `nvtop` | live per-GPU graphs with users (optional install) |
| `CUDA_VISIBLE_DEVICES=2 python train.py` | run on physical GPU 2 only (seen as cuda:0) |
| `export CUDA_DEVICE_ORDER=PCI_BUS_ID` | make CUDA's numbering match nvidia-smi |
| `torch.cuda.memory_summary()` | PyTorch's own view: live tensors vs cache |
| `torch.cuda.max_memory_allocated()` | peak memory of live tensors (for choosing a batch size) |
| `PYTORCH_ALLOC_CONF=expandable_segments:True` | reduce fragmentation-induced out-of-memory errors |
| `pgrep -u "$USER" -af train.py` | list your matching processes before you kill them |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">nvidia-smi shows GPU 1 busy, but its process table has no user column. What would you type to find out who owns that process and how long it has run?</summary>

Get the PID with `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader`, then `ps -o user=,etime=,args= -p PID`. `etime` is the elapsed time and `args` the full command line. `nvtop`, if installed, shows the user directly.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You launch with `CUDA_VISIBLE_DEVICES=2,3` and your code calls `.to("cuda:2")`. It fails with "invalid device ordinal". Why?</summary>

Visible GPUs are renumbered from 0, so your process sees only `cuda:0` (physical GPU 2) and `cuda:1` (physical GPU 3). Write `cuda` or `cuda:0` in the code and choose the GPUs from outside (see [Choosing GPUs with CUDA_VISIBLE_DEVICES](#choosing-gpus-with-cuda_visible_devices)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A 7B-parameter model trains at 1,500 tokens/s on one A100 (peak 312 TFLOP/s in dense bf16). What is its MFU?</summary>

About 6 FLOPs per parameter per token: $$6 \times 7 \times 10^{9} \times 1{,}500 = 6.3 \times 10^{13}$$ FLOP/s = 63 TFLOP/s, and $$63 / 312 \approx 20\%$$. nvidia-smi could still show a GPU-Util near 100% for this run.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">GPU-Util keeps jumping between 0% and 100% during training. What do you measure first?</summary>

Time each step's wait for data and its compute separately, with `torch.cuda.synchronize()` before reading the clock. If the wait is comparable to the compute, the input pipeline is the bottleneck; `htop` then tells CPU bound (workers at 100%) from I/O bound (idle CPUs, processes in state `D`). See [Low utilization](#finding-the-cause-of-low-utilization).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your live tensors need 35 GB, yet nvidia-smi shows your process holding 60 GB. Why?</summary>

PyTorch's caching allocator keeps freed blocks reserved for reuse, because asking the driver for memory is slow, and each process also pays for its CUDA context. nvidia-smi sees the reserved memory; `torch.cuda.memory_allocated()` and `memory_reserved()` show the split.

</details>

## Learn more

- [nvidia-smi documentation (NVIDIA)](https://docs.nvidia.com/deploy/nvidia-smi/index.html): the official description of every field, including the exact definition of GPU-Util and the query options.
- [PyTorch CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html): the sections on asynchronous execution, memory management and the caching allocator, and `PYTORCH_ALLOC_CONF`.
- [PyTorch profiler recipe](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html): a short tutorial on `torch.profiler`, the key averages table and exporting traces.
- [PyTorch data loading (torch.utils.data)](https://pytorch.org/docs/stable/data.html): what `num_workers`, `pin_memory`, `persistent_workers` and `prefetch_factor` do.
- [nvtop on GitHub](https://github.com/Syllo/nvtop): installation and the meaning of its graphs.
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): why a GPU can be busy but slow (memory-bound and overhead-bound work), which is what GPU-Util cannot show.
