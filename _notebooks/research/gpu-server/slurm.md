---
title: Job Schedulers and Slurm
updated: 2027-01-02
order: 5
tags: [gpu-server, slurm]
aliases: [Slurm, sbatch, srun, Cluster]
---

> **Why it matters.** A cluster is a group of servers that many people share, for example everyone at a university. You do not log into one of its GPU machines and start Python. Instead you write down what your program needs (how many GPUs and CPU cores, how much memory, for how long) and hand it in as a **job**. A program called a scheduler decides when and where the job runs. Slurm is the scheduler on most university clusters. This note shows how to write a job, how to choose the numbers so that it starts soon, how to start 50 runs with different settings with a single command, how to train on several machines at once, and how to finish a 3-day run when each job may last only 24 hours.

**Builds on:** [[tmux and Long-Running Jobs]] · [[Users, Permissions and Scripts]] · [[CUDA, Drivers and Python Environments]] · [[Data Parallelism]] · [[Collective Communication]]<br>**Leads to:** [[Hyperparameter Tuning]] · [[Experiments and Statistics]] · [[Git on the Command Line]] · [[Containers and Docker]]
{: .nb-path}

## Why clusters use a scheduler

Imagine a lab server with 8 GPUs and five students, with no rules. Two students start jobs on GPU 0 at the same time and both run out of memory. One student starts 8 runs on Friday and holds every GPU over the weekend. One job pauses between two epochs to write a checkpoint, `nvidia-smi` shows its GPU at 0%, and another student takes the GPU for free and starts a job on it. With five people you can settle this by talking. With hundreds of users, who do not know each other, you cannot.

A **scheduler** prevents this. All jobs go through it, and it hands out the GPUs:

- **Reservation.** A job states what it needs. While it runs, those GPUs, CPU cores and memory are its alone. Slurm enforces this: your job sees only its own GPUs (it sets `CUDA_VISIBLE_DEVICES`, and on most clusters cgroups, a feature of the Linux kernel that limits what a process may use, hide the others). A job that uses more memory than it asked for is killed, so that it cannot slow down the other jobs on the same machine.
- **Queueing.** If the resources are busy, the job waits instead of failing. You can submit work at midnight and sleep.
- **Fair share.** Each waiting job has a priority, and jobs with a higher priority start first. The priority falls for users and groups who have used a lot recently and rises for those who have not, so nobody can occupy the cluster for long.
- **Limits.** A job may run only for a maximum time, often 24 to 72 hours, so that GPUs become free again and again. There is often also a limit on how many GPUs or running jobs one user may have.

In return you have to say in advance what you need, and you may have to wait.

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
<figcaption>Figure 1. You work on the login node and submit jobs; the controller, the part of Slurm that makes the decisions, sorts them by priority and starts each one on compute nodes of the partition it asked for. (A node is one machine; a partition is a group of nodes.) Here job 101 is first in the queue. It asks for 2 nodes with 8 GPUs each, but only <code>gpu04</code> has 8 free GPUs, so it waits. Job 102 needs only 2 GPUs. <code>gpu01</code> has 4 free ones (job 97 uses the other 4). Slurm can start job 102 there before job 101, as long as this does not delay job 101. This is called backfill and is explained <a href="#choosing-the-numbers">below</a>.</figcaption>
</figure>

These words appear in every Slurm guide and error message:

- **Login node**: the machine you SSH into ([[SSH and Remote Servers]]). Shared by everyone. Edit code, run git, submit jobs, look at logs. Never train or preprocess big data here: it slows down every other user, and admins kill such processes.
- **Compute nodes**: the machines with GPUs (`gpu01`, `gpu02`, ...). You normally reach them only through Slurm.
- **Partition**: a named group of nodes with its own limits. You choose the partition when you submit a job. Typical names: `gpu`, `debug` (short limit, starts fast), `long`, or one per GPU type (`a100`, `h100`).
- **Job**: one submission, with an ID such as `4815162`. While it runs it holds an **allocation**: the nodes, GPUs, CPU cores and memory that Slurm has reserved for it, for a limited time.
- **Job step**: `srun` is the Slurm command that starts a program inside an allocation, and each `srun` inside a job is a step. A job can run several steps one after another in the same allocation.
- **Task**: one process started by `srun`. A multi-GPU job often runs one task per GPU or one task per node.
- **GRES** (generic resource): how Slurm counts GPUs. `--gres=gpu:2` asks for two GPUs per node; `--gres=gpu:a100:2` asks for two of a specific type (type names are set by your cluster).
- **Account and QOS**: the account says whose share of the cluster the job uses up, often that of your lab. QOS (quality of service) is a class of jobs with its own limits and priority. Your cluster's documentation says whether you have to name them when you submit a job.

## Checking the cluster with sinfo, squeue and sacct

Before submitting anything, look at the cluster:

```bash
sinfo                                  # partitions, time limits, node states (idle, mix, alloc, down, drain)
sinfo -p gpu -N -o "%N %G %t %C"       # per node in partition gpu: name, GPUs (GRES), state, CPUs alloc/idle/other/total
squeue -u $USER                        # your jobs
squeue -p gpu                          # everyone's jobs in partition gpu
squeue -u $USER --start                # Slurm's estimate of when your pending jobs will start
```

In the output of `sinfo`, an `idle` node is free, an `alloc` node is full, and a `mix` node is partly used. A `down` node is broken, and a `drain` node takes no new jobs, usually because the admins want to work on it.

`squeue` shows columns `JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)`. `ST` is the state: `PD` pending (waiting), `R` running, `CG` completing (finished, and Slurm is cleaning up). For a pending job, the last column gives the reason it waits:

- `(Priority)`: other jobs are ahead of you in the queue.
- `(Resources)`: you are next, but the resources are not free yet.
- `(QOSMaxGRESPerUser)` or similar `...Limit` reasons: your running jobs already use as many GPUs (GRES) as one user may have; the job starts when one of them ends.
- `(ReqNodeNotAvail)`: a requested node is down or reserved, often for maintenance.

After a job ends, `squeue` no longer shows it. Slurm keeps a record of finished jobs in a database, and `sacct` reads it. `seff` compares what a job asked for with what it used:

```bash
sacct -j 4815162 --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode   # what happened and how much memory it used
sacct -u $USER -S 2026-12-01 --format=JobID,JobName,State,Elapsed     # all your jobs since a date
seff 4815162                                                           # CPU and memory efficiency (if installed)
scontrol show job 4815162                                              # every detail of a pending or running job
scancel 4815162                                                        # cancel one job
```

`State` tells you how a job ended: `COMPLETED` (exit code 0, the program reported no error), `FAILED` (another exit code; read the log), `TIMEOUT` (it reached the time limit), `OUT_OF_MEMORY` (it used more RAM than its `--mem`), `CANCELLED` (by you or an admin) or `NODE_FAIL` (the machine broke down). `MaxRSS` is the largest amount of RAM the job used at any moment. It tells you how much memory to ask for next time.

`scancel -u $USER` cancels *all* your jobs, running and pending, without asking you to confirm. To cancel only the pending ones, add `--state=PENDING`.

## Writing an sbatch script

A batch script is an ordinary bash script ([[Users, Permissions and Scripts]]) with `#SBATCH` lines at the top. To bash they are comments; `sbatch` reads them as options. They must come before the first real command; `#SBATCH` lines after it are ignored. This example asks for two GPUs, 16 CPU cores and 64 GB of RAM on one node, for at most 12 hours:

```bash
#!/bin/bash
#SBATCH --job-name=vit-base            # shown in squeue; %x in file names below
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1                     # one process (it uses both GPUs itself, or launches torchrun)
#SBATCH --gres=gpu:2                   # two GPUs on this node
#SBATCH --cpus-per-task=16             # CPU cores for data loading
#SBATCH --mem=64G                      # host RAM for the whole job on this node (not GPU memory)
#SBATCH --time=12:00:00                # time limit HH:MM:SS, real time since the start (D-HH:MM:SS for days)
#SBATCH --output=logs/%x-%j.out        # %x = job name, %j = job ID; stdout goes here
#SBATCH --error=logs/%x-%j.err         # stderr here (omit to merge it into --output)

set -euo pipefail                      # stop at the first error (explained in the scripts note)

source ~/projects/vit/.venv/bin/activate   # the Python environment in which you tested the code
cd ~/projects/vit

echo "job $SLURM_JOB_ID on $(hostname), GPUs: $CUDA_VISIBLE_DEVICES"
echo "git commit: $(git rev-parse HEAD)"   # record exactly which code ran
nvidia-smi                                  # record the hardware in the log

python -u train.py --config configs/vit_base.yaml --num-workers "$SLURM_CPUS_PER_TASK"
```

Save the script as `train.sbatch`, submit it from the login node and watch it:

```bash
mkdir -p logs                   # before version 23.02 Slurm does not create it, and the job fails with no log
sbatch train.sbatch             # prints "Submitted batch job 4815162"
squeue -u $USER                 # PD, then R
tail -f logs/vit-base-4815162.out
```

The job starts in the directory you submitted from, with a copy of your environment variables from submission time (by default). Command-line options override the `#SBATCH` lines: `sbatch --time=1:00:00 --partition=debug train.sbatch` runs the same script as a test, with 1 hour instead of 12 and in the partition `debug`.

### Choosing the numbers

If you ask for too little, the job fails or runs slowly. If you ask for too much, it waits longer, because the scheduler has to find all of it free at the same time:

- **`--gres=gpu:N`**: only what the code will really use. A job asking for 8 GPUs waits until one node has 8 free; a job asking for 1 often starts at once. First measure how much faster your training gets with more GPUs ([[Data Parallelism]]). Suppose a run takes 10 hours on one GPU and 8 hours on two. Then the second GPU saves you 2 hours, but the run uses 2 × 8 = 16 GPU hours instead of 10.
- **`--cpus-per-task`**: data loading runs on CPU. A common starting point is 4 to 8 cores per GPU, and the same number for `num_workers` in the DataLoader. The script above passes `SLURM_CPUS_PER_TASK`, the number of cores Slurm gave the job, to `--num-workers`, so the two are always equal. If the GPU often waits for data ([[Monitoring GPUs]]), try more cores.
- **`--mem`**: host RAM per node (use `--mem-per-cpu` for a per-core amount). Look at `MaxRSS` of a previous run and add about 20%: if it was 50 GB, ask for 60 GB. With too little, the job dies with `OUT_OF_MEMORY`. With too much, it waits for a node with that much free RAM. This is not GPU memory; the GPU's memory comes with the GPU, and you do not ask for it.
- **`--time`**: a realistic estimate plus a margin, never "the maximum just in case". The reason is **backfill**. Suppose the first job in the queue needs two whole nodes. One is free now, and the other will be free in 3 hours. Slurm reserves both, so the first node would stand empty for 3 hours. Slurm therefore lets a smaller job run on it now, *if its time limit says that it will be finished within these 3 hours*. Say your job really needs about 1.5 hours. With `--time=2:00:00` it can start at once. With `--time=72:00:00` it has to wait, because Slurm cannot know that it will end early.

Figure 2 shows this in a small simulated cluster: how much backfill shortens the waiting, and how this gain shrinks when jobs ask for far more time than they need.

<figure class="nb-fig">
<img src="/assets/img/notebook/slurm-backfill-simulation.png" alt="Three panels. a and b: Gantt charts of the same 60 jobs on 16 GPUs over 80 hours, one row per GPU, each job a bar coloured by how many GPUs it uses (1, 2, 4, 8 or 16). Under FIFO (a) there are long white gaps while the queue waits for a large job, and the last job ends at 78 hours, with a mean wait of 22.9 hours. Under backfill (b) small jobs fill the gaps and everything is done at 64 hours, with a mean wait of 8.9 hours. c: mean wait against the percentage of jobs that ask for the 72-hour maximum instead of an honest limit; FIFO stays at 20.5 hours, backfill rises from 7.1 hours at 0% to 17.4 hours at 100%, and for 1 to 2 GPU jobs from 4.8 to 15.6 hours." loading="lazy">
<figcaption>Figure 2. Sixty simulated jobs on 16 GPUs. In (a) and (b) each row is a GPU, each bar a job, and white means idle. (a) First in, first out (FIFO), without backfill: when the first job in the queue needs more GPUs than are free, everyone behind it waits (22.9 h on average). (b) Backfill: small jobs run in the gaps while the big one keeps its reservation (8.9 h). (c) The average wait over 200 such random sets of jobs. The more jobs ask for the 72-hour maximum instead of a realistic time, the less backfill can do: the wait rises from 7.1 h to 17.4 h, close to the 20.5 h without backfill. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Figure drawn for this notebook (simulation with fixed random seeds; a simplified scheduler, not Slurm itself).</span></figcaption>
</figure>

## Job arrays for seeds and sweeps

Often you want to run the same script many times with different settings (a *sweep*), for example with several learning rates, and each of them with several random seeds, the numbers that fix the random choices of a run. Instead of submitting every run by hand, submit one **job array**. Slurm then starts the script once for each index of the array, as a separate job, and the script finds its own index in the variable `SLURM_ARRAY_TASK_ID`. The script below runs 3 learning rates × 3 seeds = 9 runs, with the indices 0 to 8:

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

The two lines with `LR=` and `SEED=` turn the index into a pair. In bash, `5 / 3` is 1, because only the whole part is kept, and `5 % 3` is 2, the remainder. Lists are counted from 0. So task 5 takes the learning rate number 1, which is 3e-4, and the seed number 2, which is 2. Every pair appears exactly once.

If your runs are not all combinations of a few values, as here, write the arguments of each run on one line of a text file, here `sweep.txt`. Task 0 takes the first line, task 1 the second, and so on. `sed -n "3p"` prints line 3 of a file, so task `i` asks for line `i + 1`:

```bash
ARGS=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" sweep.txt)   # line i+1 of sweep.txt
python -u train.py $ARGS                                       # unquoted on purpose: split into separate arguments
```

The `%4` in `--array=0-8%4` is for the other users: at most 4 tasks run at once, so the sweep never takes more than 4 GPUs, and its other tasks wait. In the output of `sbatch`, the array has one job ID, say 4815170. `scancel 4815170` cancels the whole array; `scancel 4815170_3` only task 3. [[Experiments and Statistics]] explains how many seeds you need and how to compare the runs, and [[Hyperparameter Tuning]] which values to try.

Jobs can also depend on each other: `sbatch --dependency=afterok:4815162 eval.sbatch` starts the evaluation only after job 4815162 completed successfully (`afterany` waits for any ending, success or not).

## Interactive sessions with srun

To find an error you often want to type commands on a GPU node yourself instead of submitting a script and waiting for its log. `srun` can give you a shell there:

```bash
srun --partition=debug --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=1:00:00 --pty bash
# the prompt changes to the compute node; nvidia-smi shows your one GPU
python train.py --max-steps 50        # try things
exit                                  # release the allocation at once
```

`--pty` connects the shell to your terminal, so that you can type into it. You hold the GPU until you exit or the time runs out. All of this time counts as your usage and lowers the priority of your next jobs, whether you type or not, and nobody else can use the GPU. Run the `srun` inside tmux on the login node, so a dropped connection does not end the session, and exit as soon as you are done. (A related command is `salloc`. It reserves the resources and gives you a shell, and each `srun` you type there runs on the reserved nodes. That shell runs on the login node by default; some clusters configure it to open on the compute node.)

Many clusters also let you SSH to a compute node *while you have a job on it*, so that you can look at a running batch job with `nvidia-smi`, or with `py-spy`, a tool that shows which line a running Python program is at. When the job ends, you are logged out.

## Multi-node training with torchrun

Distributed training ([[Data Parallelism]], [[Collective Communication]]) needs one process per GPU. On 2 nodes with 8 GPUs each, that makes 16 processes. Every process must know four things:

- the **world size**, which is the total number of processes: 2 × 8 = 16;
- its **local rank**, which is its number on its own node, from 0 to 7. It decides which GPU the process uses;
- its **global rank**, which is its number among all processes, from 0 to 15. For example, local rank 3 on the second node is global rank 8 + 3 = 11;
- the address of a **rendezvous** point (French for "meeting"): one machine and a port on it, where all processes connect when they start and find each other.

Slurm knows which nodes belong to the job; you only have to pass this on to PyTorch. This is usually done with `torchrun`, PyTorch's program for starting distributed training. You start **one `torchrun` per node**, and each `torchrun` starts one process per GPU on its node:

```bash
#!/bin/bash
#SBATCH --job-name=vit-large-2n
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1            # one torchrun per node
#SBATCH --gres=gpu:8                   # 8 GPUs on each node
#SBATCH --cpus-per-task=64             # CPU cores for torchrun and the 8 processes it starts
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

- `SLURM_JOB_NODELIST` is a short form like `gpu[01-02]`. `scontrol show hostnames` writes it out with one name per line, `gpu01` and `gpu02`, and `head -n 1` picks the first. So `HEAD` is `gpu01`.
- `srun` starts the command once per task, so with `--ntasks-per-node=1` once on each node. Depending on the Slurm version, `srun` may ignore the `--cpus-per-task` at the top of the script, and then your processes get fewer cores. Repeating it after `srun` works in every version.
- The `--rdzv` options describe the rendezvous. The meeting point is port 29500 on the first node (any free port would do). `--rdzv_id` is a name for this meeting, here the job ID, so that two jobs cannot be mixed up, and `c10d` is the method built into PyTorch.
- At the meeting point the two `torchrun` programs agree on the ranks. Each then starts 8 training processes, called *workers*, and gives them their numbers in the environment variables `RANK` (the global rank), `LOCAL_RANK` and `WORLD_SIZE`, here 16. In `train.py`, the call `torch.distributed.init_process_group()` reads them.

You can also do without `torchrun` and let Slurm start every process, with `--ntasks-per-node=8`, `--gres=gpu:8` and `srun python train.py`. Slurm gives each process its numbers under other names. Your Python code then takes the global rank from `SLURM_PROCID`, the local rank from `SLURM_LOCALID` and the world size from `SLURM_NTASKS`, and you set the meeting point yourself in `MASTER_ADDR` (the first node) and `MASTER_PORT`. (Do not combine this with `--gpus-per-task=1`: each process then sees only its own GPU, as `cuda:0`, and using the local rank as the device number fails with "invalid device ordinal".) PyTorch Lightning, a library that takes over the training loop, reads these variables by itself. Both ways work, but do not mix them: 8 tasks per node that each run `torchrun --nproc_per_node=8` start 8 × 8 = 64 processes on a node with 8 GPUs.

When a multi-node job hangs at startup, the cause is almost always the network between the nodes, not your model. NCCL is the library that sends data between the GPUs. Set `NCCL_DEBUG=INFO` and read in the log which network connection of the machine it picked (see [[NVLink, PCIe and Interconnects]]). Also check that the other nodes can find the first node by its name, for example with `ping gpu01`.

## Time limits and requeueing

Suppose the partition allows 24 hours and your run needs 70. Then split the run over three jobs, 24 + 24 + 22 hours, each of which continues where the previous one stopped. For this, training must be **resumable**:

1. Save a checkpoint regularly, for example every 30 minutes. It must contain everything the training needs to continue: the weights, the state of the optimizer, the learning rate schedule, the step number, the state of the random number generators (RNG) and the position in the dataset. Write it to a temporary file first and then rename this file to the name of the old checkpoint. If the job is killed while it writes, only the temporary file is damaged. The renaming itself cannot stop halfway, as long as both names are on the same filesystem; it is called *atomic* for this reason.
2. At startup, if a checkpoint exists, load it and continue from its step. Then you can use the same command for the first job and for every later one.

When a job is killed, the work since the last checkpoint is lost. With a checkpoint every 30 minutes that is at most 30 minutes, and 15 minutes on average. 30 minutes of a 24-hour job are 0.5 / 24, about 2%.

You can avoid even that loss, because Slurm can warn the job before the limit. `--signal=B:USR1@300` sends the signal SIGUSR1 300 seconds (5 minutes) before the time runs out. The `B` means that the signal goes to the batch script itself. SIGUSR1 has no fixed meaning; it is there for programs to use as they like. The script catches it, tells Python to save, and puts the job back in the queue with `scontrol requeue`:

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

Five minutes before the limit, this happens: the signal arrives, the last `wait` returns, the trap runs `on_usr1`, Python saves and exits, and the job goes back into the queue. `trap on_usr1 USR1` tells bash to run the function `on_usr1` when SIGUSR1 arrives. Two details make this work:

1. Python must run in the background. Bash runs a trap only between commands, so if Python ran in the foreground, the trap would wait until Python finished, which is too late. With `&`, Python runs in the background, `$!` gives its PID, and bash itself sits in `wait`. A signal interrupts `wait` immediately.
2. `train.py` must handle SIGUSR1 itself. For example, a `signal.signal(signal.SIGUSR1, handler)` callback sets a flag. The training loop checks the flag after each step, and if it is set, saves and exits cleanly ([[Processes and Resources]] has such a handler in code).

The five minutes must be enough to finish the current step and write the checkpoint. Measure how long your checkpoint takes, and increase the 300 seconds if necessary.

If you start the training with `torchrun` on one node, `$PID` is `torchrun` itself and not your training code. SIGUSR1 ends `torchrun` before any worker has saved. Signal its child processes, the workers, instead: `pkill -USR1 -P "$PID"`. The workers must also stop at the same step. If one worker sees the signal a step earlier than the others and exits, the others wait forever for its gradients. So after each step, let the workers combine their flags with an all-reduce, an operation that gives all of them the same result ([[Collective Communication]]): if any flag is set, all of them save and stop.

If your cluster disallows requeueing, chain jobs instead: `sbatch --dependency=afterany:<previous job ID> train.sbatch` submits the next part to start when the previous one ends, and `--resume auto` picks up the latest checkpoint.

## Being a good citizen on a shared cluster

While you hold a GPU, somebody else may be waiting for it. Most of the rules follow from this:

- **Nothing heavy on the login node.** No training, no packages that compile for a long time during `pip install`, no preprocessing of a whole dataset. Use an interactive job for these.
- **Request what you use.** Check with `seff` or `sacct` after the first run and shrink memory, cores and time to the real numbers plus a margin. Memory and cores that you reserve and do not use make your job no faster, and everybody waits longer, including you.
- **Test small before submitting big.** Run one short job on the `debug` partition with `--time=0:15:00` before a 50-task array, so a typo fails in two minutes instead of fifty times after hours in the queue.
- **Throttle arrays** with `%N`, and do not submit thousands of very short jobs. The scheduler has to handle each one, which slows it down for everybody. Put many short runs into one job.
- **Mind the filesystems.** Home directories are usually small and backed up; a scratch or project filesystem, meant for datasets and checkpoints, is large and not backed up. Both are reached over the network. The nodes themselves often have a fast local disk (sometimes given to the job as `$TMPDIR` or under `/scratch`). Copy a dataset of many small files to local disk at job start instead of reading millions of files over the network filesystem, which slows it down for everybody. Delete what you do not need. The names and rules differ from cluster to cluster, so read the documentation of yours.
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

**Figure 2: all the numbers.** FIFO against backfill on a simulated 16-GPU partition. Sixty jobs arrive at random over 36 hours, ask for 1 to 16 GPUs (mostly 1 or 2), run between 15 minutes and 24 hours (half of them less than about 3 hours) and set <code>--time</code> to 1.3 times their real runtime, so a 10-hour job asks for 13 hours.

All averages in (a) and (b) are for this one set of jobs.

(a) Strict first-in, first-out: when the job at the head of the queue needs more GPUs than are free, everything behind it waits, and GPUs sit idle (white). Mean wait 22.9 h; the last job ends at 78 h; the GPUs are busy 63% of the time.

(b) Backfill on the same jobs: the scheduler still reserves GPUs for the head job, but starts later jobs in the gaps when their time limit says they will be finished before that reservation. Mean wait 8.9 h; done at 64 h; GPUs busy 75% of the time.

(c) The same comparison averaged over 200 random job mixes, while more and more jobs ask for the 72-hour partition maximum. Backfill can only use a gap if a job's limit fits into it, so its mean wait rises from 7.1 h when no job asks for too much (FIFO: 20.5 h) to 17.4 h when every job asks for 72 hours, and the mean wait of 1 to 2 GPU jobs, the ones backfill helps most, grows from 4.8 h to 15.6 h.

</div>
