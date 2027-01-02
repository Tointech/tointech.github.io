---
title: Monitoring GPUs
updated: 2027-01-02
order: 3
tags: [gpu-server, monitoring]
aliases: [nvidia-smi, nvtop, CUDA_VISIBLE_DEVICES, GPU Utilization]
---
> **Why it matters.** GPU time is expensive, and a GPU can look busy while it does little useful work. The command `nvidia-smi` shows the state of every GPU on a server. If you can read it, you know whether a card is free, whose program is on it, whether your own job keeps it working, and why memory is still taken after a crash. This can save a lot of time. If a GPU waits half of the time for the next batch of data, for example, then repairing the data loading makes training up to twice as fast.

**Builds on:** [[How a GPU Works]] · [[Processes and Resources]] · [[tmux and Long-Running Jobs]] · [[Comparing GPUs]]<br>**Leads to:** [[CUDA, Drivers and Python Environments]] · [[Job Schedulers and Slurm]] · [[Kernels and Compilers]] · [[Debugging Training]]
{: .nb-path}

## Where the numbers come from

Almost every number in this note comes from the **NVIDIA driver**, the software through which the operating system controls the GPU. The driver keeps counters for each GPU: how much memory is allocated, how often a kernel was running, how much power the card draws. (A GPU *kernel* is a function that runs on the GPU, such as one matrix multiplication. It has nothing to do with the Linux kernel.) A library called **NVML** (NVIDIA Management Library) reads those counters, and `nvidia-smi` ("system management interface") is a small command-line program on top of NVML. Other tools show the same counters in another form: nvtop and gpustat in the terminal, and the GPU charts of Weights & Biases, a website for tracking training runs. So once you understand nvidia-smi's fields, you can read all of these tools.

Two consequences follow. First, nvidia-smi knows about **devices and processes**, not about your model: it cannot tell you which layer is slow. For that you need a profiler, a tool that records how long each operation takes ([last section](#a-first-look-at-the-pytorch-profiler)). Second, nvidia-smi talks to the driver directly, so it ignores the variable `CUDA_VISIBLE_DEVICES`, which limits the GPUs your Python program can see. The same GPU can therefore have one number in nvidia-smi and another in your program. This is explained [below](#choosing-gpus-with-cuda_visible_devices).

## Reading nvidia-smi, field by field

Open a terminal on the server and run it with no arguments:

```bash
nvidia-smi
```

The output below is an example from a server with two NVIDIA A100 cards, one busy and one idle. Each has 80 GB of memory. SXM means that the GPU sits directly on the server's board instead of in a plug-in card. Your numbers will differ.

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

- **Driver Version** is the version of the NVIDIA driver installed on the machine. Only an administrator can change it.
- **CUDA Version** is *not* the CUDA you are using. It is the newest CUDA version this driver fully supports. PyTorch brings its own CUDA libraries, and they may be older than the version shown here. That is fine; [[CUDA, Drivers and Python Environments]] explains the rule.
- Drivers from the 610 branch (2026) on label these two **KMD Version** (kernel-mode driver) and **CUDA UMD Version** (user-mode driver). The meaning is the same.

### The per-GPU block

Each GPU gets three lines. Going left to right, top to bottom:

- **GPU** is the index (0, 1, ...). **Name** is the model. **Bus-Id** is the address of the slot in which the card sits, on the PCI bus that connects cards to the CPU, and nvidia-smi numbers the GPUs in the order of these addresses. The index can change, for example when a broken card is taken out, but the address of a slot stays. The card itself has a permanent ID, the UUID, a long code that `nvidia-smi -L` prints.
- **Persistence-M** (persistence mode). Normally the driver shuts the GPU down when no program uses it, and the next program waits a second or more while it is set up again. With persistence mode **On** the driver keeps the GPU initialized. Servers usually turn it on at boot (via the `nvidia-persistenced` daemon); you do not need to touch it.
- **Disp.A** (display active) says whether a display is set up on the GPU. On a server it is Off.
- **Volatile Uncorr. ECC** counts *uncorrectable* memory errors since the driver was loaded ("volatile" means that the count starts again at 0 then). Now and then a bit in memory changes by accident from 0 to 1 or back. ECC (error-correcting code) memory stores some extra bits, with which it finds and repairs one wrong bit. If several bits are wrong at once it cannot repair them, and the data is lost. Datacenter cards (A100, H100) have ECC on; workstation cards often show Off or N/A. Anything other than 0 here means hardware trouble: tell the admin and do not trust results computed on that card.
- **Fan** is N/A on datacenter cards without a fan of their own (the server's fans cool them). **Temp** is the temperature of the GPU chip in °C. When a card gets too hot it lowers its clock speed, the number of steps it does per second, to protect itself, and your job slows down without any error message. `nvidia-smi -q -d TEMPERATURE` prints your card's own slowdown and shutdown thresholds.
- **Perf** is the performance state, from P0 (maximum performance) to P8 or P12 (idle, low clock speed). A working datacenter card is in P0, while a GeForce card, NVIDIA's line for gaming PCs, usually runs CUDA programs in P2. Both are normal, and so is an idle GPU in P8.
- **Pwr:Usage/Cap** is the current power draw and the limit, here 352 W of 400 W on GPU 0 and 62 W on the idle GPU 1. Power shows how hard the card works, because every calculation costs energy. Large matrix multiplications keep most of the chip busy and bring the card close to its limit. A GPU that runs only small kernels, or kernels that mostly wait for memory, draws clearly less, even if its GPU-Util shows 100%.
- **Memory-Usage** is the GPU memory in use out of the total, in MiB (1 MiB = 2²⁰ bytes, and 1,024 MiB = 1 GiB, so 81920 MiB = 80 GiB). It counts everything that programs have reserved. PyTorch reserves more than your tensors need at the moment (see [below](#pytorchs-caching-allocator)), so your tensors usually need less than the number shown.
- **GPU-Util** is explained in its own section, because it does not mean what most people expect.
- **Compute M.** (compute mode). *Default* lets several processes share the GPU. *Exclusive_Process* allows only one process at a time; some clusters set it so that two jobs cannot end up on the same GPU.
- **MIG M.** is Multi-Instance GPU mode. A100 and H100 can be split in hardware into up to seven smaller, isolated GPUs, each with its own part of the memory and of the SMs, the GPU's cores. If MIG is *Enabled*, `nvidia-smi -L` lists the instances, each with an ID that starts with `MIG-`, and you select one with `CUDA_VISIBLE_DEVICES=MIG-...`. Older workstation cards, made for desktop computers in offices (A5000, A6000), do not support MIG; some newer ones, such as the RTX PRO 6000 Blackwell, do.

### The process table

The bottom table lists every process that holds memory on a GPU: the GPU index, the **PID** (process ID, see [[Processes and Resources]]), the type (**C** = compute, i.e. CUDA; **G** = graphics), the program name and how much memory it holds. GI and CI are MIG instance IDs (N/A without MIG). It does *not* show the user. Inside a container (a closed-off environment for a program, see [[Containers and Docker]]), this table is often empty or shows PIDs that you cannot find there. The reason is that a container has its own list of processes with its own numbering, while the driver uses the numbers of the machine around it.

## GPU-Util is not "percent of FLOPs"

NVIDIA defines GPU-Util as the percentage of time, over the last sample period (between 1/6 s and 1 s depending on the card), during which **at least one kernel was running** on the GPU. It does not say how many of the GPU's SMs (streaming multiprocessors, the GPU's cores; see [[How a GPU Works]]) that kernel used. It also does not say whether the kernel was calculating or waiting for data from memory. FLOPs, the additions and multiplications your model needs, do not appear in the definition at all.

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
<figcaption>Figure 1. Three made-up GPUs over one second. The height of the blue bars is the share of SMs in use, and the gaps are times without any kernel. GPU-Util looks only at the gaps. In the top row there are almost none, and about 90% of the SMs work. In the middle row kernels run 30% of the time, so GPU-Util is low; averaged over the second, 30% × 90% = 27% of the SMs are busy. In the bottom row small kernels follow each other without a gap, so GPU-Util shows 100%, although only about 12% of the SMs work.</figcaption>
</figure>

So read GPU-Util in one direction only:

- **Low GPU-Util is a reliable alarm.** If it sits at 30%, the GPU is idle 70% of the time, almost always waiting for data or for the CPU. [Finding the cause of low utilization](#finding-the-cause-of-low-utilization) shows how to find out which.
- **High GPU-Util is not proof of efficiency.** A program that runs a model on one input at a time, or a model with many tiny layers, starts one small kernel after another and can show 100%. So can a memory-bound kernel, one that spends most of its time waiting for data from memory. The top and bottom rows of Figure 1 look identical to someone who reads only the percentage.

A number that does measure how much of the hardware your training uses is **MFU** (model FLOPs utilization): the FLOPs your model needs per second, divided by the most the GPU can do per second. For a Transformer, training costs about 6 FLOPs per parameter per token: 2 in the forward pass and 4 in the backward pass ([[FLOPs and Memory of a Transformer]]). Take as an example a model with 1.3 billion parameters that trains at 12,000 tokens per second on one A100. The A100 can do at most about 312 TFLOP/s (312 × 10¹² operations per second) when it multiplies matrices in bf16, a 16-bit number format. Parameters times tokens per second times 6 gives the FLOPs the model needs:

$$
6 \times 1.3 \times 10^{9} \times 12{,}000 = 9.36 \times 10^{13} \text{ FLOP/s} = 93.6 \text{ TFLOP/s}
$$

$$
\text{MFU} = 93.6 / 312 = 30\%
$$

nvidia-smi would show close to 100% for this run. Well-tuned training of large models often reaches 30–50% MFU; [[Comparing GPUs]] has the peak numbers for other cards. If you do not want to compute the MFU, two numbers from nvidia-smi already say more than GPU-Util: a **power draw** near the limit, and an **SM clock** at its normal speed, not lowered by heat or by the power limit.

If your cluster runs NVIDIA **DCGM** (Data Center GPU Manager), it can show more detail, such as the share of SMs that are active and the share of time in which the Tensor Cores, the units for matrix multiplication, are busy. Ask the admins whether there is a web page with these charts.

## Watching over time

One call of nvidia-smi shows a single moment, and a second later the GPU may be idle. There are three ways to keep watching:

```bash
watch -n 1 nvidia-smi          # rerun nvidia-smi every second, full screen; Ctrl-C to quit
nvidia-smi -l 1                # nvidia-smi's own loop: prints a new table every second
nvidia-smi dmon                # one compact line per GPU per second: power, temp, SM %, memory %, clocks
```

`watch` is a general tool: it reruns any command every *n* seconds and redraws the screen, so `watch -n 2 'df -h /data'` works too. `dmon` ("device monitor") is the best of the three for seeing how the numbers change, because each second adds a new line and the earlier ones stay on the screen. A GPU that waits for data, for example, shows SM % values that go up and down. `nvidia-smi pmon` prints the same kind of lines per process.

Two optional tools are easier to read: **nvtop** draws live graphs of utilization and memory per GPU, similar to what `htop` does for the CPU, and lists processes *with their user*. On recent Ubuntu it is in the standard repositories (`sudo apt install nvtop`, or ask the admin). **gpustat** (`pip install gpustat`, then `gpustat -i 1`) prints one colourful line per GPU with the user and memory of each process. Both read NVML, so they show the same numbers.

### Logging GPU metrics to a CSV

For a long run you can write the numbers to a file and plot them later. `--query-gpu` picks the fields, and `--format=csv` prints them as a table with commas between the columns, which Python or a spreadsheet can read:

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

The second line says that at 10:15:02 GPU 0 had a GPU-Util of 97%, used 71,234 MiB of memory, drew 351.84 W, was 61 °C warm and ran at 1410 MHz. The 41% needs care: `utilization.memory` is the share of time in which the GPU memory was being read or written, not how full it is (that is `memory.used`). Add `noheader,nounits` to the format (`--format=csv,noheader,nounits`) when a script will read the numbers; this leaves out the header line and the units. `nvidia-smi --help-query-gpu` lists every field with a one-line meaning; it is worth reading once.

When a run is mysteriously slow, check whether the GPU lowered its clocks and why:

```bash
nvidia-smi -q -d PERFORMANCE   # "clocks event reasons" (older drivers: "throttle reasons"): power cap, thermal, idle...
nvidia-smi -q -d CLOCK         # current vs maximum clocks
```

The first command lists possible reasons for a lower clock speed and writes *Active* or *Not Active* after each. If a slowdown because of heat is *Active* on one card of a server while the other cards are fine, this usually means a cooling problem; report it to the admin.

## Who is using this GPU?

Before you start anything on a shared server, check whether the GPU is taken. nvidia-smi gives the PID of each process but not its user, so look up the PID with `ps`:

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

In Linux, programs reach a device through a special file in `/dev`. Every CUDA program opens the files `/dev/nvidia0`, `/dev/nvidia1`, ... (one per GPU) and `/dev/nvidiactl`. `fuser -v` lists who has them open, which also catches processes that nvidia-smi does not show (for example, from a container). Without root you see only your own processes this way, because other users' open files are private.

## Choosing GPUs with CUDA_VISIBLE_DEVICES

A CUDA program sees every GPU on the machine by default, and PyTorch puts your tensors on GPU 0 unless told otherwise. On a shared server GPU 0 is often someone else's. The environment variable `CUDA_VISIBLE_DEVICES` restricts which GPUs your process can see. CUDA reads it when your program starts to use the GPU:

```bash
CUDA_VISIBLE_DEVICES=2 python train.py          # only physical GPU 2 is visible
CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 train.py   # two processes, one for each of the GPUs 2 and 3
export CUDA_VISIBLE_DEVICES=1                   # for every later command in this shell
CUDA_VISIBLE_DEVICES= python eval.py            # empty: no GPU at all (forces CPU)
```

(An environment variable is a name=value setting that a process passes on to the programs it starts; [[Users, Permissions and Scripts]] covers them.) Four things about this variable often cause errors:

1. **Visible GPUs are renumbered from 0.** With `CUDA_VISIBLE_DEVICES=2,3`, your program's `cuda:0` is physical GPU 2 and `cuda:1` is physical GPU 3. If `cuda:2` is written in the code, it will now fail with "invalid device ordinal", which means that there is no GPU with this number: the process sees only 0 and 1. Write `cuda` or `cuda:0` in the code, and choose the GPU with the variable when you start the program.
2. **nvidia-smi ignores it.** nvidia-smi always shows physical indices. Your process on "cuda:0" appears under GPU 2.
3. **The default order may not match nvidia-smi.** CUDA numbers GPUs fastest first by default, while nvidia-smi numbers them in PCI bus order. On a server with mixed cards they can disagree. Set `export CUDA_DEVICE_ORDER=PCI_BUS_ID` (for example in your `~/.bashrc`) so both use the same numbers.
4. **It must be set before CUDA starts.** Setting `os.environ["CUDA_VISIBLE_DEVICES"]` inside Python works only if it happens before the first CUDA call (before anything touches `torch.cuda`). Setting it on the command line is safer.

These lines pick the GPU with the least memory in use:

```bash
gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | sort -t, -k2 -n | head -n 1 | cut -d, -f1)
echo "using GPU $gpu"
CUDA_VISIBLE_DEVICES=$gpu python train.py
```

For the server above, nvidia-smi prints the lines `0, 71234` and `1, 4`. `sort -t, -k2 -n` sorts them numerically by the second comma-separated field (memory used), so `1, 4` comes first. `head -n 1` keeps only this line, and `cut -d, -f1` keeps its first field, the index 1. On a cluster with a scheduler you never do this: Slurm sets `CUDA_VISIBLE_DEVICES` for you to the GPUs it gave your job ([[Job Schedulers and Slurm]]).

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"tasks":[{"prompt":"Show the GPUs and the processes running on them.","hint":"nvidia-smi","check":[{"type":"command_matches","regex":"^\\s*nvidia-smi\\s*$"},{"type":"output_contains","text":"48213"}]},{"prompt":"GPU 1 is busy. Find out who owns its process and how long it has been running.","hint":"ps -o user,pid,etime,cmd -p 48213","check":[{"type":"command_matches","regex":"^\\s*ps\\b"},{"type":"output_contains","text":"bob"}]},{"prompt":"Print index, memory used and utilization of every GPU as CSV.","hint":"nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv","check":[{"type":"command_matches","regex":"--query-gpu=\\S*memory\\.used"},{"type":"command_matches","regex":"--query-gpu=\\S*utilization\\.gpu"},{"type":"command_matches","regex":"--format=csv"}]},{"prompt":"Make only the free GPU visible to programs you start from this shell.","hint":"export CUDA_VISIBLE_DEVICES=0","check":{"type":"env","name":"CUDA_VISIBLE_DEVICES","value":"0"}},{"prompt":"Check with PyTorch how many GPUs it now sees, and which.","hint":"python -c \"import torch; print(torch.cuda.device_count(), torch.cuda.get_device_name(0))\"","check":[{"type":"command_matches","regex":"^\\s*python3?\\s+-c"},{"type":"output_contains","text":"1 NVIDIA"}]},{"prompt":"Try to stop the process on GPU 1.","hint":"kill 48213","check":[{"type":"command_matches","regex":"^\\s*kill\\b.*48213"},{"type":"output_contains","text":"Operation not permitted"}]}]}'></div>
<figcaption>Try it: a simulated shared server with two GPUs, one of them taken by another user. Watch it with nvidia-smi, gpustat or watch -n 1 nvidia-smi (Ctrl-C stops it), then pick the free GPU for your own work.</figcaption>
</figure>

## Memory that does not come back

### PyTorch's caching allocator

Training creates and deletes many tensors in every step. Asking the driver for memory each time would be slow, and giving memory back can force the program to wait until the GPU has finished its work. So PyTorch keeps memory it has used in a **cache**: when a tensor is deleted, its block stays reserved by your process and is reused for the next tensor of a similar size. Suppose the tensors that exist at the moment, the *live* tensors, need 35 GB, and another 25 GB lie unused in the cache. nvidia-smi then shows about 35 + 25 = 60 GB for your process. On top of that, each process needs memory for its **CUDA context**, the data the driver keeps for that process together with the loaded kernels. This is typically a few hundred MB on each GPU that the process uses.

PyTorch tells you how much is live and how much is cache. It counts in bytes, and dividing by `2**30` gives GiB:

```python
import torch
print(torch.cuda.memory_allocated() / 2**30, "GiB in live tensors")
print(torch.cuda.memory_reserved() / 2**30, "GiB reserved by the cache (what nvidia-smi sees, minus the context)")
print(torch.cuda.max_memory_allocated() / 2**30, "GiB peak of live tensors so far")
print(torch.cuda.memory_summary())   # a long table: allocations, cache, fragmentation
torch.cuda.empty_cache()             # give unused cached blocks back to the driver
```

`empty_cache()` frees only blocks that no tensor uses. It does not free a tensor that one of your variables still points to. It also makes the next allocations slower, because PyTorch has to ask the driver again, so do not call it in a training loop. It is useful in a Jupyter notebook: `del model` deletes the variable, `import gc; gc.collect()` makes Python clean up objects that nothing uses any more, and `empty_cache()` then returns the memory so that another process can use it. The context stays. A Jupyter kernel, the Python process behind a notebook, holds its context and its cache until you restart or shut it down, even if you only closed the browser tab.

When you hit `CUDA out of memory`, read the whole message. It reports how much memory PyTorch has allocated to tensors, and how much is *reserved but unallocated*, which means held in the cache but not used by any tensor. This second number tells you what to do.

**If it is larger than the amount you asked for**, the memory is fragmented: enough is free in total, but not in one piece. For example, two separate free blocks of 3 GiB cannot hold one tensor of 4 GiB, although 6 GiB are free. Setting `PYTORCH_ALLOC_CONF=expandable_segments:True` before starting often helps, because PyTorch can then make a reserved block larger instead of having to find a new one (before PyTorch 2.10 the variable was called `PYTORCH_CUDA_ALLOC_CONF`, a name that still works).

**If it is smaller**, your tensors really fill the card, and the program has to need less memory. You can use a smaller batch and add up the gradients of several batches before each update (gradient accumulation), store numbers in 16 bits ([[Mixed-Precision Training]]), recompute activations instead of storing them ([[Activation Checkpointing]]), or split the model's data over several GPUs ([[ZeRO and FSDP]]).

### Leftover processes

You pressed Ctrl-C on a multi-GPU job, the terminal returned, and nvidia-smi still shows memory in use. Usually some **child processes are still running**. A multi-GPU job started with `torchrun` has one process per GPU, and each is called a *rank*. One rank may not have received the signal, or it may be stuck in a collective operation, in which it waits for data from the other ranks that have already stopped. Find and stop them:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader   # which PIDs still hold memory
ps -o pid,ppid,stat,etime,args -u "$USER" | grep -i python             # your python processes, with parent PID and state
kill 123456                    # SIGTERM: ask politely, lets the process clean up
kill -9 123456                 # SIGKILL: only if it ignores SIGTERM; cannot clean up
pkill -u "$USER" -f train.py   # every process of yours whose command line contains train.py
```

Check the `pkill` pattern with `pgrep -u "$USER" -af train.py` first: `-f` matches anywhere in the command line, so a short pattern can match more than you meant. Never `kill` other users' processes, even if you could; write to them or to the admin. [[Processes and Resources]] explains signals and the `stat` column.

A **zombie** (state `Z` in `ps`) is not the cause. It has already exited and released its GPU memory, and only its entry in the process table remains until its parent has read its exit code. If memory stays in use and you find no process at all, the cause is usually a process in another container, or one in state `D`, which waits inside the Linux kernel and does not react to signals. If nothing else works, what remains is `nvidia-smi --gpu-reset -i 2` (root only, and only when nothing uses that GPU) or a reboot: that is a job for the admin.

## Sharing a server politely

Without a scheduler, nothing stops two people from using the same GPU, so everyone has to pay attention:

- **Look before you launch**: nvidia-smi or nvtop, then pick GPUs that are free and name them in `CUDA_VISIBLE_DEVICES`. Without this variable, a multi-GPU program may take every GPU on the server.
- **Take only what you use.** JAX and TensorFlow, two other deep learning libraries, reserve memory before they need it. JAX takes 75% of each visible GPU's memory by default (`XLA_PYTHON_CLIENT_PREALLOCATE=false` turns this off), and TensorFlow nearly all of it, so a small test can block a whole card. In PyTorch, `torch.cuda.set_per_process_memory_fraction(0.5)` limits your process to half of the GPU's memory, for the case that two people must share one card.
- **Release what you finish with.** Shut down idle Jupyter kernels; do not keep an interactive session holding a GPU overnight.
- **Mind the CPU and disk too.** Four jobs with 32 data loader workers each start 4 × 32 = 128 processes, more than many servers have CPU cores, and everybody's programs slow down. Start CPU-heavy preprocessing with `nice`, which lets other processes go first. Keep datasets out of `/tmp` and the shared home disk unless that is the agreed place.
- **Follow the local rules**: a booking sheet, a chat channel, or a scheduler. If a cluster uses Slurm, start every job through Slurm, never directly on a node.

## Finding the cause of low utilization

If GPU-Util is low, or jumps between 0% and 100%, the GPU is waiting, usually for one of three things:

- the files of the next batch are read too slowly;
- the CPU takes too long to decode and prepare the batch;
- copying the batch to the GPU takes too long.

The first two make the training loop wait for its next batch. So start by timing the **data** and the **compute** of each step separately. In the code below, `time.perf_counter()` reads a precise clock. `t1 - t0` is the time the loop waited for the batch, and `t2 - t1` is the time for copying it to the GPU and computing, so the copy counts as compute.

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

The `synchronize` matters because CUDA calls are *asynchronous*: Python queues the kernels and moves on immediately, so without it you would time only the queuing. (Use this only for diagnosis; the synchronization itself costs a little.) Suppose it prints "waiting for data 0.200s, compute 0.200s". Then each step takes 0.4 s, and the GPU has nothing to do for half of it. Loading the data is the bottleneck. If the wait is close to 0, the data arrives in time, and the time is lost in the copy or in the kernels. Two more checks narrow it down:

- **Feed the model a fixed batch** (load one batch, then train on it repeatedly). If the steps become clearly faster and GPU-Util goes up, the model is fine and loading the data is slow.
- **Watch `htop` while training.** If the data loader worker processes sit at 100% CPU each, the loading is **CPU bound**: the CPU cannot keep up with decoding JPEGs, resizing or augmenting (changing the images at random). If the CPUs are mostly idle but the step still waits, it is **I/O bound** (I/O stands for input and output): reading the files is slow. Processes in state `D`, which are waiting for the disk, and a high `wa` value in `top`, the share of time the CPU waits for input and output, confirm it. `iostat -x 1` (package `sysstat`) shows how busy each disk is.

The settings of PyTorch's data loader are the first thing to try. With the values below, 8 processes prepare batches at the same time, and each keeps 4 batches ready, so up to 8 × 4 = 32 batches wait in memory:

```python
loader = torch.utils.data.DataLoader(
    dataset, batch_size=256, shuffle=True,
    num_workers=8,            # parallel worker processes; start near the CPU cores per GPU, then tune
    pin_memory=True,          # keep batches in RAM that the system never moves: faster copies to the GPU
    persistent_workers=True,  # keep workers alive between epochs instead of restarting them
    prefetch_factor=4,        # batches each worker prepares ahead (needs num_workers > 0)
)
```

What else helps depends on the cause:

- **CPU bound**: more `num_workers` (up to the cores you are allowed; `nproc` prints the count), cheaper augmentation, decode at lower resolution, move augmentation to the GPU, or preprocess once and store the result (e.g. resized images, pre-extracted features, or tiles cut from a very large image instead of reading all of it each time).
- **I/O bound**: many small files on a network filesystem are slow, because each one has to be opened over the network. Pack them into a few large files (WebDataset, HDF5 and LMDB are common formats for this), or copy the dataset to an SSD inside the machine at the start of the job.
- **Copy overhead**: `pin_memory=True` with `.cuda(non_blocking=True)` lets the copy from the CPU's memory to the GPU run while the GPU is still computing ([[NVLink, PCIe and Interconnects]] explains why pinned memory is faster).
- **Small kernels** (GPU-Util high, but training is slow): use a bigger batch, so that each kernel has more to do, or reduce the cost of starting kernels. `torch.compile` merges several small kernels into one, and CUDA graphs start a whole list of kernels at once ([[Kernels and Compilers]]).

## A first look at the PyTorch profiler

When the simple timing is not enough, the **PyTorch profiler** records every PyTorch operation (*operator*) on the CPU and every kernel on the GPU for a few steps. The code below skips step 0 (`wait`), starts the profiler in step 1 but throws the result away (`warmup`, because the first measured step is distorted by the start), and records steps 2, 3 and 4 (`active`):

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

The table lists the operators that took the most GPU time. `aten` is the name of PyTorch's library of operators. In a Transformer that runs well, the top rows are attention and the matrix multiplications `aten::mm`, `aten::addmm` (with an addition) and `aten::bmm` (for a batch of matrices), because that is where most of its FLOPs are. The file `trace.json` is a timeline: copy it to your laptop (`scp` or `rsync`, [[SSH and Remote Servers]]) and open it at ui.perfetto.dev or `chrome://tracing`. Look for three things:

- **Gaps on the GPU row**: the GPU is idle. If the CPU row shows `enumerate(DataLoader)...__next__` during the gap, the data loader is the cause.
- **A long row of tiny kernels**: starting the kernels takes a large part of the time. This is called overhead-bound; `torch.compile` helps, as above.
- **Unexpected `cudaStreamSynchronize` or memcpy calls**: the first means "wait until the GPU has finished", the second copies memory. Something forces the CPU to wait for the GPU, often a `.item()`, `.cpu()` or `print(loss)` inside the loop, because each of them needs a value that the GPU is still computing. Log the loss every *n* steps instead of every step.

Figure 2 is a real trace of one training step on several GPUs, annotated. On several GPUs, each GPU computes its own gradients, and an *all-reduce* then adds them up across all GPUs ([[Collective Communication]]). A *stream* is a queue of kernels that the GPU works through in order; different streams can run at the same time.

<figure class="nb-fig">
<img src="/assets/img/notebook/monitoring-gpus-profiler-trace.png" alt="A PyTorch profiler trace opened in a timeline viewer. Top: two CPU threads, one running the forward pass and one the backward pass, launching kernels. Bottom: GPU 0 rows with SM efficiency, utilization, a compute stream and two communication streams. Arrows show the CPU launching kernels ahead of the GPU. The first communication stream is busy at the same time as the compute stream; after the backward pass the compute stream sits idle while a long NCCL all-reduce kernel runs on the second one. During that gap the utilization row stays high and the SM efficiency row drops to nearly zero." width="680" loading="lazy">
<figcaption>Figure 2. One training step of a multi-GPU run in the trace viewer. The CPU threads (top) run ahead: they put kernels in the queue and do not wait for them. The GPU rows (bottom) show when the work actually executes. The communication on stream 32 overlaps the computation on stream 7. The all-reduce on stream 40 does not: it starts only when the backward pass is done, and the compute stream then sits idle for almost a second. This gap on the GPU row is caused by communication, not by the data loader. The utilization row stays high during the gap, because the all-reduce is a kernel too; only the SM efficiency row, the estimated share of SMs in use, drops to nearly zero.
<span class="nb-credit">Source: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Profiling GPU compute and communication". Apache-2.0.</span></figcaption>
</figure>

For deeper work, NVIDIA's **Nsight Systems** (`nsys profile python train.py`) records a similar timeline for the whole process, including the communication between GPUs, which goes through NVIDIA's library NCCL.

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
| `PYTORCH_ALLOC_CONF=expandable_segments:True` | fewer out-of-memory errors caused by fragmented memory |
| `pgrep -u "$USER" -af train.py` | list your matching processes before you kill them |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">nvidia-smi shows GPU 1 busy, but its process table has no user column. What would you type to find out who owns that process and how long it has run?</summary>

Get the PID with `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader`, then `ps -o user=,etime=,args= -p PID`. `etime` is the elapsed time and `args` the full command line. `nvtop`, if installed, shows the user directly.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You launch with `CUDA_VISIBLE_DEVICES=2,3` and your code calls `.to("cuda:2")`. It fails with "invalid device ordinal". Why?</summary>

Visible GPUs are renumbered from 0, so your process sees only `cuda:0` (physical GPU 2) and `cuda:1` (physical GPU 3). There is no `cuda:2`. Write `cuda` or `cuda:0` in the code and choose the GPUs with the variable (see [Choosing GPUs with CUDA_VISIBLE_DEVICES](#choosing-gpus-with-cuda_visible_devices)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A 7B-parameter model trains at 1,500 tokens/s on one A100 (peak 312 TFLOP/s in dense bf16). What is its MFU?</summary>

About 6 FLOPs per parameter per token: $$6 \times 7 \times 10^{9} \times 1{,}500 = 6.3 \times 10^{13}$$ FLOP/s = 63 TFLOP/s, and $$63 / 312 \approx 20\%$$. nvidia-smi could still show a GPU-Util near 100% for this run.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">GPU-Util keeps jumping between 0% and 100% during training. What do you measure first?</summary>

Time each step's wait for data and its compute separately, with `torch.cuda.synchronize()` before reading the clock. If the wait is about as long as the compute, the GPU is idle for half of each step, and loading the data is the bottleneck. `htop` then tells you whether the loading is CPU bound (workers at 100%) or I/O bound (idle CPUs, processes in state `D`). See [Low utilization](#finding-the-cause-of-low-utilization).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your live tensors need 35 GB, yet nvidia-smi shows your process holding 60 GB. Why?</summary>

PyTorch's caching allocator keeps the blocks of deleted tensors reserved for reuse, because asking the driver for memory is slow. Here that is up to 60 − 35 = 25 GB, minus a few hundred MB for the process's CUDA context. nvidia-smi sees the reserved memory; `torch.cuda.memory_allocated()` and `memory_reserved()` show the split.

</details>

## Learn more

- [nvidia-smi documentation (NVIDIA)](https://docs.nvidia.com/deploy/nvidia-smi/index.html): the official description of every field, including the exact definition of GPU-Util and the query options.
- [PyTorch CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html): the sections on asynchronous execution, memory management and the caching allocator, and `PYTORCH_ALLOC_CONF`.
- [PyTorch profiler recipe](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html): a short tutorial on `torch.profiler`, the key averages table and exporting traces.
- [PyTorch data loading (torch.utils.data)](https://pytorch.org/docs/stable/data.html): what `num_workers`, `pin_memory`, `persistent_workers` and `prefetch_factor` do.
- [nvtop on GitHub](https://github.com/Syllo/nvtop): installation and the meaning of its graphs.
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): why a GPU can be busy but slow, because it waits for memory or because starting the kernels takes most of the time. GPU-Util cannot show this.
