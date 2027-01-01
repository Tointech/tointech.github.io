---
title: Job Schedulers and Slurm
updated: 2027-01-01
order: 5
tags: [gpu-server, slurm]
aliases: [Slurm, sbatch, srun, Cluster]
---

> **Why it matters.** On a university or company cluster, hundreds of people share a few hundred GPUs. You do not log into a GPU machine and start Python; you describe the job (how many GPUs, CPUs, how much memory, for how long) and a scheduler decides when and where it runs. Slurm is the scheduler on most academic clusters. Knowing it well means your jobs start sooner, sweeps of 50 runs take one command, multi-node training launches correctly, and a 24-hour time limit no longer kills a 3-day run.

**Builds on:** [[tmux and Long-Running Jobs]] · [[Users, Permissions and Scripts]] · [[CUDA, Drivers and Python Environments]] · [[Data Parallelism]] · [[Collective Communication]]<br>**Leads to:** [[Hyperparameter Tuning]] · [[Experiments and Statistics]] · [[Git on the Command Line]] · [[Containers and Docker]]
{: .nb-path}

## Why clusters use a scheduler

Imagine a lab server with 8 GPUs and five students, with no rules. Two students start jobs on GPU 0 at the same time and both run out of memory. One student starts 8 runs on Friday and holds every GPU over the weekend. Somebody's job uses GPU 3 while `nvidia-smi` shows it as free because the job is between epochs. On a cluster with hundreds of users this does not work at all.

A **scheduler** replaces the free-for-all with a queue:

- **Reservation.** A job states what it needs. While it runs, those GPUs, CPU cores and memory are its alone. Slurm enforces this: your job sees only its own GPUs (it sets `CUDA_VISIBLE_DEVICES`, and on most clusters cgroups, a feature of the Linux kernel that limits what a process may use, hide the others), and a job that exceeds its memory is killed instead of slowing down its neighbours.
- **Queueing.** If the resources are busy, the job waits instead of failing. You can submit work at midnight and sleep.
- **Fair share.** Priority falls for users and groups who have used a lot recently and rises for those who have not, so nobody monopolises the cluster for long.
- **Limits.** Partitions have maximum run times (often 24 to 72 hours) so that the queue keeps moving, plus per-user caps on GPUs or running jobs.

The price is that you must say in advance what you need, and you wait in a queue. The rest of this note is about paying that price efficiently.

## The pieces of a Slurm cluster

<figure class="nb-fig">
<svg viewBox="0 0 640 270" width="640" role="img" aria-label="A Slurm cluster: users log into a login node, submit jobs to the controller's queue, and the controller starts them on compute nodes in partitions">
<defs><marker id="slurm-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<rect class="fm" x="20" y="40" width="130" height="90" rx="6"/><rect class="c1" x="20" y="40" width="130" height="90" rx="6"/>
<text class="tb tc" x="85" y="62">login node</text>
<text class="ts tc" x="85" y="82">edit, git, sbatch,</text>
<text class="ts tc" x="85" y="98">squeue; no training</text>
<text class="ts tc" x="85" y="114">ssh from your laptop</text>
<rect class="fm" x="200" y="40" width="160" height="150" rx="6"/><rect class="cm" x="200" y="40" width="160" height="150" rx="6"/>
<text class="tb tc" x="280" y="62">controller (slurmctld)</text>
<text class="ts tc" x="280" y="80">queue, by priority</text>
<rect class="f2" x="215" y="90" width="130" height="18" rx="3" fill-opacity="0.35"/><text class="ts" x="221" y="103">101 bob 2×gpu:8 PD</text>
<rect class="f2" x="215" y="112" width="130" height="18" rx="3" fill-opacity="0.35"/><text class="ts" x="221" y="125">102 alice gpu:2 PD</text>
<rect class="f3" x="215" y="134" width="130" height="18" rx="3" fill-opacity="0.35"/><text class="ts" x="221" y="147">97 carol gpu:4 R</text>
<rect class="f3" x="215" y="156" width="130" height="18" rx="3" fill-opacity="0.35"/><text class="ts" x="221" y="169">99 alice gpu:1 R</text>
<line class="c1 thick" x1="150" y1="85" x2="198" y2="85" marker-end="url(#slurm-arrow)"/>
<text class="ts tc" x="174" y="76">sbatch</text>
<rect class="fm" x="410" y="20" width="210" height="110" rx="6"/><rect class="c3" x="410" y="20" width="210" height="110" rx="6"/>
<text class="tb" x="420" y="38">partition gpu (24 h limit)</text>
<rect class="fb" x="420" y="48" width="90" height="34" rx="4"/><rect class="cm" x="420" y="48" width="90" height="34" rx="4"/><text class="ts tc" x="465" y="62">gpu01 8 GPUs</text><text class="ts tc" x="465" y="76">job 97 + free</text>
<rect class="fb" x="520" y="48" width="90" height="34" rx="4"/><rect class="cm" x="520" y="48" width="90" height="34" rx="4"/><text class="ts tc" x="565" y="62">gpu02 8 GPUs</text><text class="ts tc" x="565" y="76">job 99 + free</text>
<rect class="fb" x="420" y="88" width="90" height="34" rx="4"/><rect class="cm" x="420" y="88" width="90" height="34" rx="4"/><text class="ts tc" x="465" y="102">gpu03 8 GPUs</text><text class="ts tc" x="465" y="116">down</text>
<rect class="fb" x="520" y="88" width="90" height="34" rx="4"/><rect class="cm" x="520" y="88" width="90" height="34" rx="4"/><text class="ts tc" x="565" y="102">gpu04 8 GPUs</text><text class="ts tc" x="565" y="116">idle</text>
<rect class="fm" x="410" y="150" width="210" height="70" rx="6"/><rect class="c3" x="410" y="150" width="210" height="70" rx="6"/>
<text class="tb" x="420" y="168">partition debug (1 h limit)</text>
<rect class="fb" x="420" y="178" width="90" height="34" rx="4"/><rect class="cm" x="420" y="178" width="90" height="34" rx="4"/><text class="ts tc" x="465" y="199">dbg01 2 GPUs</text>
<line class="c1 thick" x1="360" y1="100" x2="408" y2="80" marker-end="url(#slurm-arrow)"/>
<line class="c1 thick" x1="360" y1="150" x2="408" y2="180" marker-end="url(#slurm-arrow)"/>
<text class="ts tc" x="384" y="140">starts</text>
<text class="ts" x="20" y="240">PD = pending (waiting in the queue), R = running.</text>
<text class="ts" x="20" y="256">The controller starts a job when its resources are free and nothing with higher priority is waiting for them.</text>
</svg>
<figcaption>Figure 1. You work on the login node and submit jobs; the controller keeps a priority queue and starts each job on compute nodes of the partition it asked for, reserving exactly the GPUs, cores and memory it requested. Here job 101 asks for two whole nodes, so it waits although <code>gpu04</code> is idle. Job 102 needs only two GPUs, so backfill (below) can start it first, on a node that job 101 is not waiting for.</figcaption>
</figure>

The vocabulary:

- **Login node**: the machine you SSH into ([[SSH and Remote Servers]]). Shared by everyone. Edit code, run git, submit jobs, look at logs. Never train or preprocess big data here: it slows down every other user, and admins kill such processes.
- **Compute nodes**: the machines with GPUs (`gpu01`, `gpu02`, ...). You normally reach them only through Slurm.
- **Partition**: a named group of nodes with its own limits, a queue in all but name. Typical names: `gpu`, `debug` (short limit, starts fast), `long`, or one per GPU type (`a100`, `h100`).
- **Job**: one submission, with an ID such as `4815162`. It holds an **allocation**: a set of nodes, GPUs, cores and memory for a time.
- **Job step**: each `srun` inside a job is a step. A job can run several steps one after another in the same allocation.
- **Task**: one process launched by `srun`. A multi-GPU job often runs one task per GPU or one task per node.
- **GRES** (generic resource): how Slurm counts GPUs. `--gres=gpu:2` asks for two GPUs per node; `--gres=gpu:a100:2` asks for two of a specific type (type names are set by your cluster).
- **Account and QOS**: who is billed for the usage (often your lab), and a quality-of-service class with its own limits. Your cluster's documentation says which you must pass.

## Checking the cluster with sinfo, squeue and sacct

Before submitting anything, look at the cluster:

```bash
sinfo                                  # partitions, time limits, node states (idle, mix, alloc, down, drain)
sinfo -p gpu -N -o "%N %G %t %C"       # per node in partition gpu: name, GPUs (GRES), state, CPUs alloc/idle/other/total
squeue -u $USER                        # your jobs
squeue -p gpu                          # everyone's jobs in partition gpu
squeue -u $USER --start                # Slurm's estimate of when your pending jobs will start
```

`squeue` shows columns `JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)`. `ST` is the state: `PD` pending, `R` running, `CG` completing. For a pending job, the last column gives the reason it waits:

- `(Priority)`: other jobs are ahead of you in the queue.
- `(Resources)`: you are next, but the resources are not free yet.
- `(QOSMaxGRESPerUser)` or similar `...Limit` reasons: you have hit a per-user cap; the job starts when one of your others ends.
- `(ReqNodeNotAvail)`: a requested node is down or reserved, often for maintenance.

After a job ends, `squeue` forgets it; the accounting database remembers:

```bash
sacct -j 4815162 --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode   # what happened and how much memory it used
sacct -u $USER -S 2026-12-01 --format=JobID,JobName,State,Elapsed     # all your jobs since a date
seff 4815162                                                           # CPU and memory efficiency (if installed)
scontrol show job 4815162                                              # every detail of a pending or running job
scancel 4815162                                                        # cancel one job
```

`State` tells you how a job ended: `COMPLETED` (exit code 0), `FAILED` (non-zero exit, read the log), `TIMEOUT` (hit the time limit), `OUT_OF_MEMORY` (exceeded `--mem`), `CANCELLED`, `NODE_FAIL`. `MaxRSS` is the peak resident memory, the number to use when sizing `--mem` next time.

`scancel -u $USER` cancels *all* your jobs, running and pending, with no confirmation. Use it only when you mean it; to cancel just the pending ones, add `--state=PENDING`.

## Writing an sbatch script

A batch script is an ordinary bash script ([[Users, Permissions and Scripts]]) with `#SBATCH` lines at the top. To bash they are comments; `sbatch` reads them as options. They must come before the first real command; `#SBATCH` lines after it are ignored.

```bash
#!/bin/bash
#SBATCH --job-name=vit-base            # shown in squeue; %x in file names below
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1                     # one process (it uses both GPUs itself, or launches torchrun)
#SBATCH --gres=gpu:2                   # two GPUs on this node
#SBATCH --cpus-per-task=16             # CPU cores for data loading
#SBATCH --mem=64G                      # host RAM for the whole job on this node (not GPU memory)
#SBATCH --time=12:00:00                # wall-clock limit HH:MM:SS (D-HH:MM:SS for days)
#SBATCH --output=logs/%x-%j.out        # %x = job name, %j = job ID; stdout goes here
#SBATCH --error=logs/%x-%j.err         # stderr here (omit to merge it into --output)

set -euo pipefail                      # stop at the first error (explained in the scripts note)

source ~/projects/vit/.venv/bin/activate   # the same environment you tested interactively
cd ~/projects/vit

echo "job $SLURM_JOB_ID on $(hostname), GPUs: $CUDA_VISIBLE_DEVICES"
echo "git commit: $(git rev-parse HEAD)"   # record exactly which code ran
nvidia-smi                                  # record the hardware in the log

python -u train.py --config configs/vit_base.yaml --num-workers "$SLURM_CPUS_PER_TASK"
```

Submit it from the login node and watch it:

```bash
mkdir -p logs                   # before version 23.02 Slurm does not create it, and the job fails with no log
sbatch train.sbatch             # prints "Submitted batch job 4815162"
squeue -u $USER                 # PD, then R
tail -f logs/vit-base-4815162.out
```

The job starts in the directory you submitted from, with a copy of your environment variables from submission time (by default). Command-line options override the `#SBATCH` lines: `sbatch --time=1:00:00 --partition=debug train.sbatch` is a quick test of the same script.

### Choosing the numbers

Each request is a trade-off between your job's needs and how soon it starts:

- **`--gres=gpu:N`**: only what the code will really use. A job asking for 8 GPUs waits until one node has 8 free; a job asking for 1 often starts at once. Measure scaling first ([[Data Parallelism]]): two GPUs at 60% utilization each is worse for everyone than one GPU at 100%.
- **`--cpus-per-task`**: data loading runs on CPU. A common starting point is 4 to 8 cores per GPU, and the same number for `num_workers` in the DataLoader. Reading `SLURM_CPUS_PER_TASK` in the script, as above, keeps the two in sync. If [[Monitoring GPUs]] shows low GPU utilization, more cores is one of the first things to try.
- **`--mem`**: host RAM per node (use `--mem-per-cpu` for a per-core amount). Look at `MaxRSS` of a previous run and add a margin of about 20%. Too low and the job dies with `OUT_OF_MEMORY`; too high and it waits for a node with that much free RAM. Note this is not GPU memory; the GPU's memory comes with the GPU.
- **`--time`**: a realistic estimate plus a margin, never "the maximum just in case". The reason is **backfill**: when the scheduler is holding nodes free for a big job that will start in 3 hours, it lets smaller jobs run on those nodes now *if they promise to finish within 3 hours*. A job with an honest 2-hour limit gets backfilled and starts immediately; the same job with a 72-hour limit waits its turn.

Figure 2 shows both effects in a small simulated cluster: what backfill does to the queue, and how over-asking for time undoes it.

<figure class="nb-fig">
<img src="/assets/img/notebook/slurm-backfill-simulation.png" alt="Three panels. a and b: Gantt charts of the same 60 jobs on 16 GPUs over 80 hours, one row per GPU, each job a bar coloured by how many GPUs it uses (1, 2, 4, 8 or 16). Under FIFO (a) there are long white gaps while the queue waits for a large job, and the last job ends at 78 hours, with a mean wait of 22.9 hours. Under backfill (b) small jobs fill the gaps and everything is done at 64 hours, with a mean wait of 8.9 hours. c: mean wait against the percentage of jobs that ask for the 72-hour maximum instead of an honest limit; FIFO stays at 20.5 hours, backfill rises from 7.1 hours at 0% to 17.4 hours at 100%, and for 1 to 2 GPU jobs from 4.8 to 15.6 hours." loading="lazy">
<figcaption>Figure 2. Sixty simulated jobs on 16 GPUs; white is idle. (a) First in, first out: when the first job in the queue needs more GPUs than are free, everyone behind it waits (22.9 h on average). (b) Backfill: small jobs run in the gaps while the big one keeps its reservation (8.9 h). (c) Backfill needs honest time limits: the more jobs ask for the 72-hour maximum, the longer everyone waits, small jobs most of all. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Figure drawn for this notebook (simulation with fixed random seeds; a simplified scheduler, not Slurm itself).</span></figcaption>
</figure>

## Job arrays for seeds and sweeps

To run the same script with five seeds, or over a grid of learning rates, submit one **job array** instead of fifty separate jobs. Each element is a normal job with its own index in `SLURM_ARRAY_TASK_ID`:

```bash
#!/bin/bash
#SBATCH --job-name=lr-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-8%4                  # 9 tasks, indices 0..8, at most 4 running at once
#SBATCH --output=logs/%x-%A_%a.out     # %A = array job ID, %a = task index

set -euo pipefail
source ~/projects/vit/.venv/bin/activate

LRS=(1e-4 3e-4 1e-3)                   # bash arrays
SEEDS=(0 1 2)
i=$SLURM_ARRAY_TASK_ID
LR=${LRS[$(( i / 3 ))]}                # index 0..8 -> lr index 0,0,0,1,1,1,2,2,2
SEED=${SEEDS[$(( i % 3 ))]}            #            -> seed      0,1,2,0,1,2,0,1,2

python -u train.py --lr "$LR" --seed "$SEED" --run-name "lr${LR}-s${SEED}"
```

Work through the index arithmetic once by hand: task 5 has `5 / 3 = 1` (integer division) and `5 % 3 = 2`, so it runs `lr=3e-4, seed=2`. Every (lr, seed) pair appears exactly once.

For an irregular set of configurations, put one argument line per run in a text file and pick line number `i + 1`:

```bash
ARGS=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" sweep.txt)   # line i+1 of sweep.txt
python -u train.py $ARGS                                       # unquoted on purpose: split into separate arguments
```

The `%4` throttle is the polite part: the sweep never takes more than 4 GPUs, and the rest of the array waits in the queue. `scancel 4815170` cancels the whole array; `scancel 4815170_3` only task 3. Seeds, the number of runs you need and how to compare them are in [[Experiments and Statistics]]; how to choose a search grid in [[Hyperparameter Tuning]].

Jobs can also depend on each other: `sbatch --dependency=afterok:4815162 eval.sbatch` starts the evaluation only after job 4815162 completed successfully (`afterany` waits for any ending, success or not).

## Interactive sessions with srun

For debugging you want a shell on a GPU node, not a batch job:

```bash
srun --partition=debug --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=1:00:00 --pty bash
# the prompt changes to the compute node; nvidia-smi shows your one GPU
python train.py --max-steps 50        # try things
exit                                  # release the allocation at once
```

`--pty` attaches a terminal so the shell is interactive. The allocation lasts until you exit or the time runs out, and it counts against your fair share the whole time, whether you type or not. An idle interactive GPU for a whole afternoon is the most common way to waste a cluster. Run the `srun` inside tmux on the login node, so a dropped connection does not end the session, and exit as soon as you are done. (`salloc` is the related command: it allocates resources and gives you a shell from which `srun` launches steps on the allocation. That shell runs on the login node by default; some clusters configure it to open on the compute node.)

Many clusters also let you SSH to a compute node *while you have a job on it*, which is handy for running `nvidia-smi` or `py-spy` next to a batch job. Access ends with the job.

## Multi-node training with torchrun

Distributed training ([[Data Parallelism]], [[Collective Communication]]) needs one process per GPU. On 2 nodes with 8 GPUs each, that makes 16 processes. Every process must know four things:

- the **world size**, which is the total number of processes: 2 × 8 = 16;
- its **local rank**, which is its number on its own node, from 0 to 7. It decides which GPU the process uses;
- its **global rank**, which is its number among all processes, from 0 to 15. For example, local rank 3 on the second node is global rank 8 + 3 = 11;
- the address of a **rendezvous** point, where the processes meet when they start.

Slurm knows which nodes belong to the job; you only have to hand this information over to PyTorch. The common pattern runs **one `torchrun` per node**, and each `torchrun` starts one process per GPU:

```bash
#!/bin/bash
#SBATCH --job-name=vit-large-2n
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1            # one torchrun launcher per node
#SBATCH --gres=gpu:8                   # 8 GPUs on each node
#SBATCH --cpus-per-task=64             # all cores for the launcher and its 8 workers
#SBATCH --mem=0                        # on many clusters: all memory of the node
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source ~/projects/vit/.venv/bin/activate

HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)   # first node hosts the rendezvous
export NCCL_DEBUG=WARN                                              # INFO when debugging the network

srun --cpus-per-task="$SLURM_CPUS_PER_TASK" torchrun \
    --nnodes="$SLURM_NNODES" \
    --nproc_per_node=8 \
    --rdzv_id="$SLURM_JOB_ID" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$HEAD:29500" \
    train.py --config configs/vit_large.yaml
```

What each piece does:

- `SLURM_JOB_NODELIST` is a compressed list like `gpu[01-02]`; `scontrol show hostnames` expands it one name per line, and `head -n 1` picks the first.
- `srun` starts the command once per task, so with `--ntasks-per-node=1` once on each node. Depending on the Slurm version, `srun` may not inherit `--cpus-per-task` from the batch script; passing it explicitly is always safe.
- Each `torchrun` meets the others at `HEAD:29500` (any free port), they agree on ranks, and each starts 8 workers with `RANK`, `LOCAL_RANK` and `WORLD_SIZE` set in their environment, which `torch.distributed.init_process_group()` reads. Here the world size is 2 × 8 = 16.

The alternative is to let Slurm start every process: `--ntasks-per-node=8` with `--gres=gpu:8`, `srun python train.py`, and in Python set the rank from `SLURM_PROCID`, the local rank from `SLURM_LOCALID`, the world size from `SLURM_NTASKS`, plus `MASTER_ADDR` and `MASTER_PORT`. (Do not combine this with `--gpus-per-task=1`: each process then sees only its own GPU, as `cuda:0`, and using the local rank as the device number fails with "invalid device ordinal".) Libraries such as PyTorch Lightning detect these variables automatically. Both patterns are fine; do not mix them (`srun` with 8 tasks per node each running `torchrun --nproc_per_node=8` starts 64 processes per node).

When a multi-node job hangs at startup, the cause is almost always the network between nodes, not your model: set `NCCL_DEBUG=INFO` and read which interface NCCL picked (see [[NVLink, PCIe and Interconnects]]), and check that the first node's name resolves from the others.

## Time limits and requeueing

The partition allows 24 hours; your run needs 70. The answer is never to ask for an exception but to make training **resumable** and let it run as a chain of jobs:

1. Save a checkpoint (model, optimizer, LR scheduler, step counter, RNG states, data loader position) every N minutes. Write it to a temporary file and rename it over the old one, so a job killed mid-write never leaves a corrupt "latest" checkpoint: renaming is atomic on the same filesystem.
2. At startup, if a checkpoint exists, load it and continue from its step. Then running the same command again is always correct, whether it is the first start or the fifth.

How much do you lose? If the job dies at a random moment, on average half a checkpoint interval; at most one interval. With a checkpoint every 30 minutes, at most 30 minutes of a 24-hour job, about 2%.

You can avoid even that loss: Slurm can warn the job before the limit. `--signal=B:USR1@300` sends signal SIGUSR1 to the batch script 300 seconds before the time runs out. The script catches it, tells Python to save, and puts the job back in the queue with `scontrol requeue`:

```bash
#!/bin/bash
#SBATCH --job-name=vit-long
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300            # SIGUSR1 to the batch shell 5 min before the limit
#SBATCH --requeue                      # allow this job to be requeued
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append             # keep appending to the same log after a requeue

source ~/projects/vit/.venv/bin/activate

python -u train.py --resume auto &     # run in the background so the shell can react to signals
PID=$!

on_usr1() {
    echo "time limit close: checkpoint and requeue"
    kill -USR1 "$PID"                  # train.py catches SIGUSR1, saves a checkpoint, exits
    wait "$PID"
    scontrol requeue "$SLURM_JOB_ID"   # same job ID goes back into the queue
}
trap on_usr1 USR1

wait "$PID"                            # returns early when the signal arrives, then the trap runs
```

Five minutes before the limit, this happens: the signal arrives, the last `wait` returns, the trap runs `on_usr1`, Python saves and exits, and the job goes back into the queue. Two details make this work:

1. Python must run in the background. Bash runs a trap only between commands, so if Python ran in the foreground, the trap would wait until Python finished, which is too late. With `&`, Python runs in the background, `$!` gives its PID, and bash itself sits in `wait`. A signal interrupts `wait` immediately.
2. `train.py` must handle SIGUSR1 itself. For example, a `signal.signal(signal.SIGUSR1, handler)` callback sets a flag. The training loop checks the flag after each step, and if it is set, saves and exits cleanly ([[Processes and Resources]] has such a handler in code).

Five minutes is a margin for writing a large checkpoint; increase it for big models on slow filesystems.

If you start the training with `torchrun` on one node, `$PID` is the launcher, and SIGUSR1 kills it before any worker has saved. Signal its child processes, the workers, instead: `pkill -USR1 -P "$PID"`. The workers must also stop at the same step, so let them agree on the flag with an all-reduce; otherwise some of them hang in a collective that the others have already left.

If your cluster disallows requeueing, chain jobs instead: `sbatch --dependency=afterany:<previous job ID> train.sbatch` submits the next part to start when the previous one ends, and `--resume auto` picks up the latest checkpoint.

## Being a good citizen on a shared cluster

Most cluster etiquette follows from the fact that every resource you hold is one someone else is waiting for:

- **Nothing heavy on the login node.** No training, no large `pip install` builds, no preprocessing of a whole dataset. Use an interactive job.
- **Request what you use.** Check with `seff` or `sacct` after the first run and shrink memory, cores and time to the real numbers plus a margin. Over-asking does not make your job faster; it makes everyone's wait longer, including your own.
- **Test small before submitting big.** Run one short job on the `debug` partition with `--time=0:15:00` before a 50-task array, so a typo fails in two minutes instead of fifty times after hours in the queue.
- **Throttle arrays** with `%N`, and do not submit thousands of tiny jobs; group many short runs into one job.
- **Mind the filesystems.** Home directories are usually small and backed up; a scratch or project filesystem is large and not backed up; nodes often have a fast local disk (sometimes given to the job as `$TMPDIR` or under `/scratch`). Copy a dataset of many small files to local disk at job start instead of reading millions of files over the network filesystem, which slows it down for everybody. Delete what you do not need; the names and policies are site-specific, so read your cluster's documentation.
- **Release interactive sessions** the moment you stop working, and cancel jobs you know are broken.

## Cheat sheet

The commands below cover daily work with Slurm; replace 4815162 with your job ID.

| command | what it does |
|---|---|
| `sinfo` | partitions, limits and node states |
| `squeue -u $USER` | your pending and running jobs, with reasons |
| `squeue -u $USER --start` | estimated start times of pending jobs |
| `sbatch train.sbatch` | submit a batch script |
| `sbatch --partition=debug --time=0:15:00 train.sbatch` | quick test run of the same script |
| `scancel 4815162` | cancel one job (or a whole array) |
| `scancel -u $USER --state=PENDING` | cancel all your pending jobs |
| `scontrol show job 4815162` | full details of a job |
| `sacct -j 4815162 --format=JobID,State,Elapsed,MaxRSS` | how a finished job ended and its peak memory |
| `seff 4815162` | CPU and memory efficiency of a finished job |
| `srun --gres=gpu:1 --time=1:00:00 --pty bash` | interactive shell on a GPU node |
| `#SBATCH --array=0-9%4` | 10 array tasks, 4 at a time; index in SLURM_ARRAY_TASK_ID |
| `sbatch --dependency=afterok:4815162 eval.sbatch` | start after another job succeeds |
| `scontrol show hostnames "$SLURM_JOB_NODELIST"` | expand the node list of a job |
| `#SBATCH --signal=B:USR1@300` | warn the script 5 minutes before the time limit |
| `scontrol requeue 4815162` | put a job back in the queue |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Your evaluation script must start only after training job 4815162 has finished successfully. What do you type?</summary>

`sbatch --dependency=afterok:4815162 eval.sbatch`. The evaluation waits in the queue and starts only if the training job completed with exit code 0; `afterany` would start it however the training ended.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the learning-rate sweep of this note, with `LRS=(1e-4 3e-4 1e-3)` and `SEEDS=(0 1 2)`, which configuration does array task 7 run?</summary>

`7 / 3 = 2` (integer division) and `7 % 3 = 1`, so it runs `lr=1e-3` with `seed=1` (see [Job arrays for seeds and sweeps](#job-arrays-for-seeds-and-sweeps)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`squeue -u $USER` shows your job as `PD` with the reason `(QOSMaxGRESPerUser)`. What does that mean, and will waiting help?</summary>

You have reached a per-user cap on GPUs, so the job is held back by your own running jobs, not by a lack of free GPUs. It starts by itself when one of your other jobs ends; cancelling or finishing one of those is the only way to speed it up.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You submit a new script, it disappears from `squeue` within seconds, and there is no log file at all. What do you check first?</summary>

Whether the directory in `--output` exists and is writable. Before version 23.02 Slurm does not create it, and a job that cannot open its log file fails without writing any log. Run `mkdir -p logs` before `sbatch`, and use `sacct -j JOBID` to see the state the job ended in.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a job with an honest 2-hour `--time` often start sooner than the same job asking for 72 hours?</summary>

Backfill. While the scheduler holds nodes free for a big job that will start later, it lets smaller jobs run there now if their time limit says they will finish before that reservation. A 2-hour limit fits into such a gap; a 72-hour limit does not, so that job waits its turn (Figure 2).

</details>

## Learn more

- [Slurm documentation](https://slurm.schedmd.com/): the "Quick Start User Guide" for concepts, and the man pages for `sbatch`, `srun`, `squeue` and `sacct`, which list every option and output format used here (also `man sbatch` on the cluster).
- [Slurm job arrays](https://slurm.schedmd.com/job_array.html): array syntax, throttling, file name patterns and cancelling single tasks.
- [PyTorch: torchrun (Elastic Launch)](https://pytorch.org/docs/stable/elastic/run.html): the rendezvous options and the environment variables each worker receives.
- Your own cluster's user guide: partition names, accounts, GPU types, scratch paths and policies differ everywhere, and it is the only authoritative source for them.
- [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): the introduction to the shell covers the bash you need for batch scripts.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** FIFO against backfill on a simulated 16-GPU partition. Sixty jobs arrive at random over 36 hours, ask for 1 to 16 GPUs (mostly 1 or 2), run between 15 minutes and 24 hours (median 3 hours) and set <code>--time</code> to 1.3 times their real runtime.

(a) Strict first-in, first-out: when the job at the head of the queue needs more GPUs than are free, everything behind it waits, and GPUs sit idle (white). Mean wait 22.9 h; the last job ends at 78 h; the GPUs are busy 63% of the time.

(b) Backfill on the same jobs: the scheduler still reserves GPUs for the head job, but starts later jobs in the gaps when their time limit says they will be finished before that reservation. Mean wait 8.9 h; done at 64 h; GPUs busy 75% of the time.

(c) The same comparison averaged over 200 random job mixes, while more and more jobs ask for the 72-hour partition maximum. Backfill can only use a gap if a job's limit fits into it, so its mean wait rises from 7.1 h (FIFO: 20.5 h) to 17.4 h when every job over-asks, and the mean wait of 1 to 2 GPU jobs, the ones backfill helps most, grows from 4.8 h to 15.6 h.

</div>
