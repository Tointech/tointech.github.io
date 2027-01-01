---
title: Processes and Resources
updated: 2027-01-01
order: 3
tags: [linux, processes]
aliases: [Processes, Signals, kill, htop]
---

> **Why it matters.** Your training job is a process, its data loader workers are processes, and so is everything else competing for the server's CPUs, RAM, disk and GPUs. Many confusing failures on a GPU server come from processes: the job that died when your laptop slept (a hang-up signal), the run that vanished without a traceback (the out-of-memory killer, exit code 137), the GPU memory still taken after you pressed Ctrl-C (an orphaned worker). Once you know what a process is and how the kernel talks to it, you can find the cause of these failures quickly.

**Builds on:** [[The Shell and the Filesystem]] · [[Pipes and Text Processing]]<br>**Leads to:** [[Users, Permissions and Scripts]] · [[tmux and Long-Running Jobs]] · [[Monitoring GPUs]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## What a process is

A program is a file on disk (`/usr/bin/python3`). A **process** is one running instance of it: the kernel's record of a program in execution. Start `python train.py` in three terminals and you have one program and three processes. The kernel keeps, for each process:

- a **PID**, a number that identifies it while it runs;
- a **parent** (its PPID): the process that started it. Your shell is the parent of every command you type;
- an **owner**: the user it runs as, which decides what files it may touch;
- its own **memory**: code, data, the heap where tensors on the CPU live;
- an **environment**: a copy of the environment variables of its parent at the time it started ([[Users, Permissions and Scripts]]);
- a **current working directory** and a table of **open file descriptors** (stdin, stdout, stderr, open files, sockets; see [[Pipes and Text Processing]]);
- a **state**: running, sleeping (waiting for something), stopped, or finished.

New processes are made in two steps. The parent calls `fork()`, which creates a near-identical copy of itself, and the child then calls `exec()` to replace its program with the new one. That is why a child inherits its parent's environment, working directory and open files, and why a child can never change its parent's environment: it only ever had a copy.

All of this is visible in `/proc/<PID>/`:

```bash
echo "$BASHPID"             # PID of the current shell
ls -l /proc/self/cwd         # working directory of the process that reads it
tr '\0' '\n' < /proc/12345/environ   # environment of process 12345 (if it is yours)
ls -l /proc/12345/fd         # its open files, e.g. the log it is writing to
```

### The process tree

Every process except the first has a parent, so they form a tree rooted at PID 1 (`systemd` on Ubuntu). Figure 1 shows the part of the tree you create when you log in and start training.

<figure class="nb-fig">
<svg viewBox="0 0 600 250" width="600" role="img" aria-label="Process tree: systemd, sshd, your bash, python train.py and its data loader workers; a tmux server hangs directly under systemd">
<rect class="fm" x="230" y="10" width="140" height="32" rx="5"/>
<text class="t tc" x="300" y="31">systemd (PID 1)</text>
<rect class="fm" x="60" y="70" width="150" height="32" rx="5"/>
<text class="t tc" x="135" y="91">sshd (your login)</text>
<rect class="fb" x="390" y="70" width="150" height="32" rx="5"/>
<rect class="c3" x="390" y="70" width="150" height="32" rx="5"/>
<text class="t tc" x="465" y="91">tmux server</text>
<rect class="fb" x="60" y="125" width="150" height="32" rx="5"/>
<rect class="c2" x="60" y="125" width="150" height="32" rx="5"/>
<text class="t tc" x="135" y="146">bash (TTY /dev/pts/3)</text>
<rect class="fb" x="390" y="125" width="150" height="32" rx="5"/>
<rect class="c3" x="390" y="125" width="150" height="32" rx="5"/>
<text class="t tc" x="465" y="146">bash (tmux pane)</text>
<rect class="fb" x="60" y="180" width="150" height="32" rx="5"/>
<rect class="c1" x="60" y="180" width="150" height="32" rx="5"/>
<text class="t tc" x="135" y="201">python train.py</text>
<rect class="fb" x="390" y="180" width="150" height="32" rx="5"/>
<rect class="c1" x="390" y="180" width="150" height="32" rx="5"/>
<text class="t tc" x="465" y="201">python train.py</text>
<line class="ax" x1="300" y1="42" x2="135" y2="70"/>
<line class="ax" x1="300" y1="42" x2="465" y2="70"/>
<line class="ax" x1="135" y1="102" x2="135" y2="125"/>
<line class="ax" x1="465" y1="102" x2="465" y2="125"/>
<line class="ax" x1="135" y1="157" x2="135" y2="180"/>
<line class="ax" x1="465" y1="157" x2="465" y2="180"/>
<line class="ax" x1="100" y1="212" x2="80" y2="232"/>
<line class="ax" x1="135" y1="212" x2="135" y2="232"/>
<line class="ax" x1="170" y1="212" x2="190" y2="232"/>
<text class="ts tc" x="135" y="246">data loader workers</text>
<text class="ts" x="222" y="118">network drops: SIGHUP</text>
<text class="ts" x="222" y="132">to bash, which passes it</text>
<text class="ts" x="222" y="146">on to its jobs</text>
<line class="c2 dash" x1="215" y1="141" x2="215" y2="196"/>
<text class="ts tc" x="465" y="229">survives logout</text>
</svg>
<figcaption>Figure 1. The process tree after logging in. A job started from the login shell (left) belongs to that SSH session and receives its hang-up signal when the connection drops. A job started inside tmux (right) belongs to the tmux server, which is not attached to the SSH session, so it keeps running.</figcaption>
</figure>

```bash
pstree -p alice           # your processes as a tree, with PIDs
ps -ef --forest           # every process, indented by parent
```

## Seeing processes

`ps` takes a snapshot. The two classic forms:

```bash
ps aux                    # every process on the machine, BSD-style columns
ps -u alice -o pid,ppid,stat,etime,%cpu,%mem,rss,cmd   # your processes, columns you choose
pgrep -a -u alice python  # PIDs and command lines of your python processes
```

The columns of `ps aux` mean:

| Column | Meaning |
|---|---|
| USER, PID | owner and process ID |
| %CPU | CPU use, averaged since the process started (`top` shows the current value); can exceed 100 for a multi-threaded process (400 means four cores busy) |
| %MEM, RSS | share and amount (in KiB) of physical RAM it uses |
| VSZ | virtual memory size: address space reserved, mostly not real memory |
| TTY | the terminal it is attached to; `?` means none (a daemon, or a job in a detached session) |
| STAT | state: R running, S sleeping, D uninterruptible wait (usually disk or network I/O), T stopped, Z zombie |
| START, TIME | when it started; total CPU time used |
| COMMAND | the command line |

`top` is the live version, refreshed every few seconds. Inside it, `P` sorts by CPU, `M` by memory, `1` shows each core separately, `u` filters by user, `c` shows full command lines, and `q` quits. The header shows uptime, load average, task counts by state, CPU time split into user, system, I/O wait (`wa`) and idle, and memory. **htop** (optional, usually installed) shows the same with per-core bars, a tree view (F5), mouse support and search (F3); **btop** is a prettier alternative. For GPUs the analogues are `nvidia-smi` and `nvtop` ([[Monitoring GPUs]]).

## Foreground, background and job control

When you run a command, the shell waits until it finishes: the command is in the **foreground** and owns the keyboard. Add `&` and the shell starts it in the **background** and gives you the prompt back at once. The shell numbers the commands it started as **jobs**.

```bash
python preprocess.py > prep.log 2>&1 &   # start in the background; prints e.g. [1] 48213 (job 1, PID 48213)
jobs -l                                   # list this shell's jobs with PIDs
fg %1                                     # bring job 1 to the foreground
# press Ctrl-Z                            # suspend the foreground job (it stops, it does not die)
bg %1                                     # let the stopped job continue in the background
kill %1                                   # send SIGTERM to job 1
wait                                      # wait until all background jobs have finished
```

Redirect the output of background jobs, or their prints will appear in the middle of whatever you are typing. Jobs belong to the shell that started them: another terminal's `jobs` does not see them, and they are tied to that shell's session, which leads straight to signals.

## Stopping processes with signals

A **signal** is a short notification the kernel delivers to a process: a number with a name. The process can catch most signals and run a handler, ignore them, or let the default action happen (usually: terminate). The ones you will meet (numbers as on x86 and ARM Linux):

| Signal | No. | Sent by | Default | Can be caught? |
|---|---|---|---|---|
| SIGHUP | 1 | the terminal going away (closed window, dropped SSH) | terminate | yes |
| SIGINT | 2 | Ctrl-C in the terminal | terminate | yes (Python raises `KeyboardInterrupt`) |
| SIGKILL | 9 | `kill -9`, the OOM killer | terminate at once | **no** |
| SIGTERM | 15 | `kill` without options, `scancel`, `docker stop`, shutdown | terminate | yes |
| SIGTSTP | 20 | Ctrl-Z | stop (suspend) | yes |
| SIGSTOP / SIGCONT | 19 / 18 | `kill -STOP`, `kill -CONT` | pause / resume | no / yes |
| SIGUSR1 | 10 | whoever chooses; schedulers use it as a warning | terminate | yes |

```bash
kill 48213          # SIGTERM: "please exit"; the polite default
kill -INT 48213     # the signal Ctrl-C sends, but to this process only (Ctrl-C reaches the whole job)
kill -9 48213       # SIGKILL: no handler runs, no cleanup, immediate death
pkill -u alice -f 'train.py --exp a3'   # signal every process of yours whose command line matches
kill -0 48213 && echo alive             # signal 0 only checks whether the process exists
```

**`kill -9` is the last resort, not the first.** With SIGTERM or SIGINT, a well-written training script can save a checkpoint, flush its logs, close its `wandb` run and shut down its data loader workers. SIGKILL skips all of that: a checkpoint being written is left half-written and corrupt, buffered log lines are lost, and child processes may be left behind (see orphans below). The safe habit is: `kill PID`, wait ten seconds, check with `ps`, and only then `kill -9 PID`. Treat `pkill -f` with care too: the pattern is matched against whole command lines, so `pkill -f python` kills every Python process you own, including your Jupyter server and an unrelated run in another tmux window (a normal user can only signal their own processes, so other people's jobs are safe). Preview the match with `pgrep -a -f pattern` first.

In Python, SIGINT becomes a `KeyboardInterrupt` exception, so `finally` blocks run. SIGTERM, by default, kills Python immediately without running `finally` or `atexit`. Schedulers send SIGTERM before they kill a job at its time limit, so it is worth handling:

```python
import signal
stop = False
def on_term(signum, frame):        # runs when SIGTERM or SIGUSR1 arrives
    global stop
    stop = True                    # only set a flag; act on it at a safe point
signal.signal(signal.SIGTERM, on_term)
signal.signal(signal.SIGUSR1, on_term)   # the early warning a scheduler can send

for step in range(start_step, total_steps):
    train_step()
    if stop:
        save_checkpoint(step)      # leave cleanly; resume later from here
        break
```

[[Job Schedulers and Slurm]] builds the checkpoint-and-requeue pattern on this.

### Why your job dies when you log out

Suppose you start a three-day training run with `python train.py &`, and then your SSH connection is cut: the Wi-Fi dropped, the laptop slept, or you closed the terminal window. On the server, this happens:

1. `sshd` closes the pseudo-terminal.
2. The kernel sends **SIGHUP** ("hang-up", a name from modem days) to the session's controlling process, which is your login shell.
3. Before it exits, bash resends SIGHUP to all of its jobs, running or stopped.
4. The default action of SIGHUP is to terminate, so your training run dies with the connection.

If you leave with `exit` instead, bash does not send SIGHUP to running jobs unless its `huponexit` option is set. The next problem still applies.

Even a job that survives SIGHUP can die later: its stdout and stderr still point at the closed terminal, and the next `print` fails with an I/O error. The fixes, from weakest to best:

```bash
nohup python train.py > train.log 2>&1 &   # nohup: ignore SIGHUP; redirect output yourself
python train.py > train.log 2>&1 &         # start normally ...
disown %1                                  # ... then remove job 1 from the shell's job table: no SIGHUP sent
setsid python train.py > train.log 2>&1 < /dev/null &   # run in a brand-new session, detached from the terminal
```

Each of these keeps the job alive but leaves you with no terminal to look at; you follow it with `tail -f train.log`. The better tool is a terminal multiplexer: [[tmux and Long-Running Jobs]] keeps the terminal itself alive on the server, so you can detach, log out and reattach later to the same screen. On a cluster, a scheduler runs jobs with no terminal at all ([[Job Schedulers and Slurm]]). A few systems are configured (through systemd's `KillUserProcesses` setting) to kill all of a user's processes at logout, which defeats every method above; Ubuntu's default does not do this, and if your jobs die anyway, ask the admin.

## Exit codes

Every process ends with an **exit status**, a number from 0 to 255. Zero means success; anything else is a failure whose meaning depends on the program. The shell stores the status of the last command in the variable `$?`:

```bash
python -c 'import torch'; echo $?     # 0 if the import worked, 1 if it raised an exception
ls /nonexistent; echo $?              # 2: ls's code for a serious error
```

Some values have a standard meaning:

| Status | Meaning |
|---|---|
| 0 | success |
| 1 | general error (an uncaught Python exception gives 1) |
| 2 | usage error in many tools |
| 126 / 127 | found but not executable / command not found |
| 128 + n | killed by signal n: 130 = SIGINT (Ctrl-C), 137 = SIGKILL, 143 = SIGTERM |

**137 with no traceback almost always means the process was killed by SIGKILL**, and if you did not send it, the out-of-memory killer probably did (next section). Exit codes are what the shell's `&&` (and) and its double-bar "or" operator test:

```bash
python train.py && python eval.py       # evaluate only if training exited with 0
./make_data.sh || echo 'data step failed'   # run the right side only if the left side failed
```
 In a pipeline, `$?` is the status of the last command only; [[Users, Permissions and Scripts]] shows `set -o pipefail`, which fixes that in scripts.

## RAM, the page cache and the OOM killer

```bash
free -h
```

```text
               total        used        free      shared  buff/cache   available
Mem:           503Gi        61Gi       180Gi        12Gi       262Gi       430Gi
Swap:          8.0Gi       512Mi       7.5Gi
```

Read the **available** column, not "free". Linux uses otherwise idle RAM as a **page cache** for files you read recently (`buff/cache`): the second epoch over a dataset that fits in RAM reads from memory, not from disk. That cache is given back the moment programs need memory, so "free" is low on any healthy server and "available" is the real headroom. **Swap** is disk space used as overflow memory; a machine that is actively swapping becomes very slow for everyone.

Per process, two numbers are reported:

- **RSS** (resident set size) is the physical RAM the process is using now. This is the number that matters. It counts memory shared with other processes in full, so do not add up the RSS of data loader workers.
- **VSZ** or VIRT is the virtual address space it has reserved. It can be enormous without meaning anything: a PyTorch process with CUDA initialized typically shows tens or hundreds of GB of virtual memory, because the CUDA driver reserves a large address range. Ignore it.

When RAM and swap are exhausted, the kernel's **OOM killer** picks a process (usually the largest) and sends it SIGKILL. There is no Python traceback, because Python never gets to run again. The only evidence is the exit status 137 and a line in the kernel log:

```bash
dmesg -T | grep -i -E 'out of memory|killed process'   # may need sudo on recent Ubuntu
journalctl -k --since '1 hour ago' | grep -i oom       # the same kernel log through systemd
```

If the victim is a data loader worker, the main process survives and raises an error: `DataLoader worker (pid 12345) is killed by signal: Killed` up to Python 3.13, but only `DataLoader worker (pid(s) 12345) exited unexpectedly` since Python 3.14. In a Slurm job or a container the limit is the memory given to the job, so this can happen while `free -h` still shows plenty ([[Job Schedulers and Slurm]]).

Common causes in training: too many data loader workers, each holding its own copy of a big Python list of file names or annotations; a dataset cached in RAM per worker; an evaluation loop that keeps every prediction tensor on the CPU. Watch the `available` column of `free -h` shrink.

Copies of a list add up quickly. If the list takes 4 GB and there are 8 workers, full copies bring the total to 4 + 8 × 4 = 36 GB. How the list gets copied depends on the Python version:

- **Since Python 3.14**, a worker on Linux by default receives the dataset by pickling, which turns an object into bytes and rebuilds it in the other process ([[PyTorch Essentials]]). The worker has a full copy from the start.
- **Up to Python 3.13**, a worker starts as a fork of the main process and shares the list with it. But Python stores in every object a count of the references to it, and updates this count whenever the object is used. Each update is a write, and when a process writes to shared memory, the kernel gives it its own copy of that block of memory (a *page*). So the list is gradually copied, even if your code only reads it.

The RSS of the workers does not show the gradual copying, because it counted the shared pages in full from the start. The `Pss` line in `/proc/12345/smaps_rollup` does: it splits each shared page among the processes that use it.

The remedy is the same in both cases: store large metadata in a few large PyTorch tensors rather than in a list of Python objects, because the workers share the memory of a tensor. For file names, that means one `uint8` tensor with all the bytes and one with the position where each name starts. A NumPy array is shared only up to Python 3.13.

A related failure is the shared memory area `/dev/shm`, where PyTorch keeps tensors that several processes share, such as the batches that workers pass to the main process: inside Docker it defaults to 64 MB, which gives "bus error" or shared-memory errors from the data loader until you start the container with a larger `--shm-size` ([[CUDA, Drivers and Python Environments]]).

## CPU cores, load and nice

```bash
nproc                     # logical CPU cores available to you, e.g. 64
uptime                    # ... load average: 23.10, 18.52, 12.07
```

The **load average** is the average number of processes that are running or waiting to run (on Linux, also those in uninterruptible I/O wait) over the last 1, 5 and 15 minutes. Compare it to `nproc`: a load of 23 on 64 cores means spare capacity; a load of 130 on 64 cores means every process is waiting for a turn, and data loading in everyone's training will slow down.

Two causes of CPU overload are specific to ML:

- **Thread oversubscription.** A *thread* is one stream of work inside a process, and a process can run several at once on different cores. PyTorch, NumPy and OpenCV each start a group of threads, one per core of the machine. On a 64-core machine, eight data loader workers that each start 64 threads make 8 × 64 = 512 threads. They fight over the 64 cores and run slower than with one thread each. Set `OMP_NUM_THREADS` (and `torch.set_num_threads`) to a small number per process; `torchrun` sets `OMP_NUM_THREADS=1` when it starts several processes and you have not set it, for this reason. Inside a data loader worker PyTorch already limits itself to one thread, but OpenCV from pip has its own thread pool, which `OMP_NUM_THREADS` does not control: call `cv2.setNumThreads(1)` in the worker.
- **Too many workers on a shared box.** `num_workers=32` per GPU on an eight-GPU machine is 256 worker processes, four for every core of a 64-core server.

To be considerate with background work such as preprocessing, lower its priority:

```bash
nice -n 19 python preprocess.py         # start with the lowest CPU priority (niceness 0 to 19 for normal users)
renice -n 10 -p 48213                   # make a running process nicer
ionice -c 3 rsync -a src/ dst/          # disk I/O only when the disk is otherwise idle (depends on the I/O scheduler)
```

Nice processes still use idle CPUs fully; they just yield when others need them. Normal users can raise niceness but not lower it again.

Both effects are easy to measure with a few short-lived processes pinned to chosen cores with `taskset` (Figure 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/processes-nice-threads.png" alt="Two panels. a: the share of one core that a busy loop at niceness n gets while competing with a loop at niceness 0, for n from 0 to 19; the measured points fall on the curve predicted by the Linux scheduler's weights, from 50% at n = 0 through 24.5% at n = 5 and 9.7% at n = 10 to 1.5% at n = 19; alone on the core the nice-19 loop gets 98%. b: time for 4 NumPy processes on 4 cores to finish the same matrix products, against BLAS threads per process from 1 to 32; 0.54 s with one thread each, 1.7 s with two, then about 19 to 21 s from four threads per process (16 threads in total) upwards." loading="lazy">
<figcaption>Figure 2. Sharing CPU cores, measured. (a) Two busy loops on one core: the nicer the second one, the smaller its share, down to 1.5% at nice 19. Alone on the core it still gets 98%. (b) Four processes doing the same matrix products on four cores: with one thread each they take 0.54 s; with four threads each they get in each other's way and take up to 40× longer. This is why <code>OMP_NUM_THREADS</code> should be set per process. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Figure drawn for this notebook (measured on a server CPU).</span></figcaption>
</figure>

## Disk space and inodes

```bash
df -h                     # free space per file system
df -i                     # free inodes per file system
du -sh ~/runs             # total size of a directory
du -sh -- * | sort -h     # size of each visible entry here, smallest to largest
ncdu ~                    # optional: interactive browser of disk usage
```

`du -sh -- *` lists each entry of the current directory except the hidden ones, because `*` skips names that start with a dot; `sort -h` understands the K, M and G suffixes. `du -ah -d 1 ~ | sort -h` includes the hidden ones. In a home directory that matters: `~/.cache`, where Hugging Face, PyTorch and pip keep their downloads by default, is often the largest. A full disk makes training crash at the next checkpoint, often with a confusing error, and on a shared disk it breaks everyone's jobs. Two less obvious ways to run out:

- **Inodes.** An inode is the record in which the file system keeps the owner, the size and the disk location of a file. Each file uses one, and many file systems, ext4 among them, have a fixed number of inodes, set when they are created. Extracting millions of small image crops or video frames as separate PNGs can exhaust the inodes while `df -h` still shows free space; writes then fail with "No space left on device". Packing them into a few large files (HDF5, WebDataset tar shards, LMDB, or Zarr with sharding, since plain Zarr writes one file per chunk) avoids this and is also much faster to read.
- **Deleted but open.** Deleting a 200 GB log that a running process is still writing to does not free the space until the process closes it. `lsof +L1` lists such files.

Clean up `/tmp` and scratch space after your jobs, and keep checkpoints from failed runs only as long as you need them.

## Zombies, orphans and GPU memory that will not go away

A **zombie** (state `Z`) is a process that has exited but whose parent has not yet collected its exit status. It uses no memory or CPU, only an entry in the process table, and it cannot be killed because it is already dead; it disappears when its parent collects it or exits. A handful of zombies is harmless.

An **orphan** is a live process whose parent died. The kernel re-parents it to PID 1 (or another designated process), and it keeps running. This is the important case on a GPU server: if the main training process is killed with `kill -9`, its data loader workers, or the extra processes of a multi-GPU launcher, can survive as orphans and keep holding GPU memory. `nvidia-smi` then shows memory in use and maybe no process you recognize.

Find what holds the GPU and kill it:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv   # PIDs using a GPU, and the GPU memory of each
ps -o pid,ppid,user,etime,cmd -p 48213                         # who owns that PID and what it is
fuser -v /dev/nvidia*                                          # every process with a GPU device open (other users' only with sudo)
lsof /dev/nvidia0                                              # the same for GPU 0
pkill -u alice -f train.py                                     # then SIGTERM your leftovers; -9 only if needed
```

`fuser` and `lsof` catch processes that `nvidia-smi` does not list, such as orphaned workers that opened the device, and inside containers where `nvidia-smi` cannot map PIDs. Without `sudo` they list only your own processes. You can only signal your own processes; if another user's orphan holds a GPU, write to them or the admin. A process stuck in state `D` (uninterruptible wait, for example on a hung network file system) ignores even SIGKILL until the I/O returns. [[Monitoring GPUs]] continues with the GPU side.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"tasks":[{"prompt":"List every process on the machine, with owner and resource use.","hint":"ps aux","check":[{"type":"command_matches","regex":"^\\s*ps\\s+(aux|-ef|-e)"},{"type":"output_contains","text":"48213"}]},{"prompt":"Show the GPUs. Which PID is using GPU 1?","hint":"nvidia-smi, then read the Processes table at the bottom","check":[{"type":"command_matches","regex":"^\\s*nvidia-smi"},{"type":"output_contains","text":"48213"}]},{"prompt":"Who owns that process? Filter ps aux for its PID.","hint":"ps aux | grep 48213","check":[{"type":"command_matches","regex":"^\\s*ps\\b.*\\|\\s*grep"},{"type":"output_contains","text":"bob "}]},{"prompt":"How much memory is available? Show it in human-readable units.","hint":"free -h (look at the available column)","check":{"type":"command_matches","regex":"^\\s*free\\s+-h"}},{"prompt":"Which file system is closest to full?","hint":"df -h (look at Use%)","check":{"type":"command_matches","regex":"^\\s*df\\s+-h"}}]}'></div>
<figcaption>Try it: a simulated shared GPU server. Find out who is using GPU 1 and how much memory and disk are left.</figcaption>
</figure>

## Cheat sheet

The commands from this note, for quick lookup.

| Command | Meaning |
|---|---|
| `ps -u alice -o pid,stat,etime,rss,cmd` | your processes with state, runtime and memory |
| `pgrep -a -f pattern` | PIDs and command lines that match (preview before pkill) |
| `pstree -p alice` | your processes as a tree |
| `top`, `htop` | live view; sort by CPU (P) or memory (M) |
| `cmd &`, `jobs`, `fg`, `bg`, Ctrl-Z | job control in one shell |
| `kill PID` | SIGTERM: ask to exit cleanly |
| `kill -9 PID` | SIGKILL: no cleanup; last resort |
| `nohup cmd > log 2>&1 &` | survive logout without a terminal (tmux is better) |
| `echo $?` | exit status of the last command (137 = killed by SIGKILL) |
| `free -h` | RAM; read the available column |
| `dmesg -T` then grep for killed process | find OOM-killer victims |
| `nproc`, `uptime` | cores and load average |
| `nice -n 19 cmd`, `ionice -c 3 cmd` | run politely at low priority |
| `df -h`, `df -i` | disk space and inodes |
| `du -sh -- *` piped to `sort -h` | what is using the space here (hidden entries not included) |
| `lsof +L1` | deleted files still held open |
| `fuser -v /dev/nvidia*` | your processes that have a GPU open (everyone's with `sudo`) |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A training run disappeared overnight with no Python traceback, and the shell reports exit status 137. What most likely happened, and what do you run to confirm it?</summary>

137 is 128 + 9, so the process was killed by SIGKILL, which no handler can catch; if you did not send it, the out-of-memory killer probably did. Look for it in the kernel log with `dmesg -T | grep -i -E 'out of memory|killed process'` (see [Memory](#ram-the-page-cache-and-the-oom-killer)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You need to stop your own training run with PID 48213. Should you start with `kill 48213` or `kill -9 48213`, and why?</summary>

`kill 48213`. It sends SIGTERM, which a training script can handle to save a checkpoint, flush its logs and stop its data loader workers. `kill -9` sends SIGKILL, which skips all cleanup and can leave a half-written checkpoint and orphaned workers; use it only if the process is still there after a few seconds.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You started `python train.py &` in an SSH session, your laptop went to sleep, and the run is gone. Why did it die, and how should you start it next time?</summary>

When the connection dropped, the login shell received SIGHUP and passed it on to its jobs, and SIGHUP terminates a process by default. Start long runs inside tmux, whose server is not attached to the SSH session, or at least with `nohup ... > train.log 2>&1 &` (see [Why your job dies when you log out](#why-your-job-dies-when-you-log-out)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`free -h` on a 503 GiB server shows 180 GiB free and 430 GiB available. How much memory can a new job use, and where did the rest go?</summary>

About 430 GiB: read the available column. Most of the difference is the page cache (`buff/cache`), files read recently that the kernel keeps in RAM and gives back as soon as programs need memory.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After you killed a training run with `kill -9`, `nvidia-smi` still shows GPU memory in use. What is the likely cause and what do you check?</summary>

Orphaned children, such as data loader workers or a multi-GPU launcher's processes, outlived the main process and still hold the GPU. `fuser -v /dev/nvidia*` (or `lsof /dev/nvidia0`) lists every process of yours with a GPU device open, including ones `nvidia-smi` does not show; check them with `ps`, then send them SIGTERM.

</details>

## Learn more

- [The Missing Semester of Your CS Education (MIT)](https://missing.csail.mit.edu/): the lecture "Command-line Environment" covers job control, signals and terminal multiplexers.
- [William Shotts, The Linux Command Line](https://linuxcommand.org/tlcl.php): the chapter "Processes" (ps, top, jobs, signals, kill).
- `man 7 signal` lists every signal with its number and default action on your system; `man ps` documents all the STAT codes.
- `man proc` explains every file under `/proc`, including `status`, `fd` and `environ`.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Niceness and thread counts, measured on a server CPU with processes pinned to one core

(a) or four cores (b).

(a) Two busy loops share one core for 3 s, the second at niceness n. Linux's scheduler gives each process a weight that falls by about 1.25× per nice level, and the measured shares sit on the curve those weights predict: 24.5% at nice 5, 9.7% at nice 10, 1.5% at nice 19. Alone on the core, the nice-19 loop still got 98% of it: niceness only matters when there is competition.

(b) Four processes do identical NumPy matrix products on four cores. With one BLAS thread each (one thread per core) they finish in 0.54 s; with two threads each, 1.7 s; from four threads each (16 threads on 4 cores) about 19 to 21 s, up to 40× slower, and the CPU time grows from 2.2 s to 75 to 85 s because the surplus threads spin while they wait for each other. This is why <code>OMP\_NUM\_THREADS</code> should be set per process.

</div>
