---
title: Processes and Resources
updated: 2027-01-02
order: 3
tags: [linux, processes]
aliases: [Processes, Signals, kill, htop]
---

> **Why it matters.** A process is a running program. Your training job is a process, the data loader workers that prepare its data are processes, and so is everything else that uses the server's CPUs, RAM, disk and GPUs. Many confusing failures on a GPU server come from processes. A job dies when your laptop goes to sleep, because the server tells it that your terminal is gone. A run vanishes without an error message, because the kernel stopped it when the RAM was full. GPU memory stays in use after you stopped your job, because one of its worker processes is still alive. This note explains what a process is, how to see it and how to stop it, and then the cause of each of these failures.

**Builds on:** [[The Shell and the Filesystem]] · [[Pipes and Text Processing]]<br>**Leads to:** [[Users, Permissions and Scripts]] · [[tmux and Long-Running Jobs]] · [[Monitoring GPUs]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## What a process is

A program is a file on disk (`/usr/bin/python3`). A **process** is one running instance of it: the kernel's record of a program in execution. Start `python train.py` in three terminals and you have one program and three processes. The kernel keeps, for each process:

- a **PID**, a number that identifies it while it runs;
- a **parent** (its PPID): the process that started it. Your shell is the parent of every command you type;
- an **owner**: the user it runs as, which decides what files it may touch;
- its own **memory**, which holds the program's code and its data, such as tensors on the CPU;
- an **environment**: named settings such as `PATH`, copied from its parent when it started ([[Users, Permissions and Scripts]]);
- a **current working directory** and a table of **open file descriptors**, the numbers that stand for stdin, stdout, stderr, open files and network connections ([[Pipes and Text Processing]]);
- a **state**: running, sleeping (waiting for something), stopped, or finished.

New processes are made in two steps. When you type `ls`, the shell first asks the kernel to make a copy of the shell itself (`fork`). The copy is the child, with its own PID. Then the child asks the kernel to replace the program it is running by `ls` (`exec`). Because the child starts as a copy, it has the same environment, working directory and open files as the shell. Because it is only a copy, nothing the child changes in them reaches the shell.

All of this is visible in the directory `/proc/<PID>/`, where `<PID>` stands for the number of a process (12345 in the examples):

```bash
echo "$BASHPID"             # PID of the current shell
ls -l /proc/self/cwd         # working directory of the process that reads it
tr '\0' '\n' < /proc/12345/environ   # environment of process 12345 (if it is yours)
ls -l /proc/12345/fd         # its open files, e.g. the log it is writing to
```

### The process tree

Every process except the first has a parent, so they form a tree. At the root is PID 1, the first process the kernel starts; on Ubuntu this is `systemd`, which then starts all other services. Figure 1 shows the part of the tree you create when you log in and start training, once directly and once inside tmux, a program that keeps terminals open on the server while you are away.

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

`ps` lists the processes at this moment, and `pgrep` searches them by name:

```bash
ps aux                    # every process on the machine, with its owner
ps -u alice -o pid,ppid,stat,etime,%cpu,%mem,rss,cmd   # your processes, columns you choose
pgrep -a -u alice python  # PIDs and command lines of your python processes
```

The columns of `ps aux` mean:

| Column | Meaning |
|---|---|
| USER, PID | owner and process ID |
| %CPU | CPU use, averaged since the process started (`top` shows the current value); 100 means one core fully busy, so a process that works on four cores at once shows 400 |
| %MEM, RSS | share and amount (in KiB) of physical RAM it uses |
| VSZ | virtual memory size: the memory addresses the process has reserved, most of them without real RAM behind them |
| TTY | the terminal it is attached to; `?` means none, as for system services that run in the background |
| STAT | state: R running, S sleeping (waiting), D waiting for a disk or the network in a way that cannot be interrupted, T stopped, Z zombie (finished, see [below](#zombies-orphans-and-gpu-memory-that-will-not-go-away)) |
| START, TIME | when it started; total CPU time used |
| COMMAND | the command line |

`top` is the live version, refreshed every few seconds. Inside it, `P` sorts by CPU, `M` by memory, `1` shows each core separately, `u` filters by user, `c` shows full command lines, and `q` quits. The lines at the top show how long the machine has been running, the load average ([below](#cpu-cores-load-and-nice)), the number of processes in each state, and the memory in use. They also split the CPU time into work for programs (`us`), work of the kernel (`sy`), waiting for disks (`wa`) and idle time (`id`). **htop** (optional, usually installed) shows the same with a bar for each core, a tree view (F5) and search (F3). **btop** is similar and also draws graphs over time. For GPUs, `nvidia-smi` gives a snapshot like `ps` and `nvtop` a live view like `top` ([[Monitoring GPUs]]).

## Foreground, background and job control

When you run a command, the shell waits until it finishes: the command is in the **foreground**, and what you type goes to it. Add `&` and the shell starts it in the **background** and gives you the prompt back at once. The shell numbers the commands it started as **jobs**.

```bash
python preprocess.py > prep.log 2>&1 &   # start in the background; prints e.g. [1] 48213 (job 1, PID 48213)
jobs -l                                   # list this shell's jobs with PIDs
fg %1                                     # bring job 1 to the foreground
# press Ctrl-Z                            # suspend the foreground job (it stops, it does not die)
bg %1                                     # let the stopped job continue in the background
kill %1                                   # send SIGTERM to job 1
wait                                      # wait until all background jobs have finished
```

Redirect the output of background jobs, or their prints will appear in the middle of whatever you are typing. Jobs belong to the shell that started them: `jobs` in another terminal does not list them. They can also be stopped when that shell ends, and the signals in the next section explain how.

## Stopping processes with signals

A **signal** is a short notification the kernel delivers to a process: a number with a name. For most signals, the process can choose what happens: run a function of its own, called a *handler* (it "catches" the signal), ignore the signal, or do nothing special, and then the default action happens, which is usually that the process ends. These are the ones you will meet. The numbers are those of Linux on the usual processors, x86 (Intel, AMD) and ARM. `scancel` stops a job on a cluster, and `docker stop` a container.

| Signal | No. | Sent by | Default | Can be caught? |
|---|---|---|---|---|
| SIGHUP | 1 | the terminal going away (closed window, dropped SSH) | terminate | yes |
| SIGINT | 2 | Ctrl-C in the terminal | terminate | yes (Python raises `KeyboardInterrupt`) |
| SIGKILL | 9 | `kill -9`, the kernel when RAM is full | terminate at once | **no** |
| SIGTERM | 15 | `kill` without options, `scancel`, `docker stop`, shutdown | terminate | yes |
| SIGTSTP | 20 | Ctrl-Z | stop (suspend) | yes |
| SIGSTOP / SIGCONT | 19 / 18 | `kill -STOP`, `kill -CONT` | pause / resume | no / yes |
| SIGUSR1 | 10 | free for any use; cluster schedulers can send it as a warning | terminate | yes |

```bash
kill 48213          # SIGTERM: "please exit"; the polite default
kill -INT 48213     # the signal Ctrl-C sends, but to this process only (Ctrl-C reaches the whole job)
kill -9 48213       # SIGKILL: no handler runs, no cleanup, immediate death
pkill -u alice -f 'train.py --exp a3'   # signal every process of yours whose command line matches
kill -0 48213 && echo alive             # signal 0 only checks whether the process exists
```

**`kill -9` is the last resort, not the first.** After SIGTERM or SIGINT, a training script that has a handler can save a checkpoint, write out the log lines still waiting in memory and stop its data loader workers. SIGKILL skips all of that. A checkpoint that is being written stays half-written and cannot be loaded, the waiting log lines are lost, and child processes may keep running (the orphans [below](#zombies-orphans-and-gpu-memory-that-will-not-go-away)). The safe habit is: `kill PID`, wait ten seconds, check with `ps`, and only then `kill -9 PID`. Treat `pkill -f` with care too: the pattern is matched against whole command lines, so `pkill -f python` kills every Python process you own, including your Jupyter server and an unrelated run in another tmux window (a normal user can only signal their own processes, so other people's jobs are safe). Preview the match with `pgrep -a -f pattern` first.

In Python, SIGINT becomes a `KeyboardInterrupt` exception, so `finally` blocks run. (Python runs a `finally` block even when an error stops the code before it, so that is where clean-up code goes.) SIGTERM, by default, ends Python immediately without running these blocks. This matters on a cluster, a group of servers shared through a *scheduler*, a program that decides whose job runs where and for how long. When a job reaches its time limit, the scheduler sends SIGTERM first and SIGKILL a little later. The script below uses that time to save a checkpoint:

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

The signal can arrive at any moment, even in the middle of an update of the weights. So the handler `on_term` only sets `stop` to `True`, and the loop checks it after each finished step. `start_step` is 0 for a new run, or the step of the last checkpoint. [[Job Schedulers and Slurm]] uses this to let a long run stop at its time limit, go back into the queue and continue where it stopped.

### Why your job dies when you log out

Suppose you start a three-day training run with `python train.py &`, and then your SSH connection is cut: the Wi-Fi dropped, the laptop slept, or you closed the terminal window. On the server, this happens:

1. `sshd` closes the pseudo-terminal.
2. The kernel sends **SIGHUP** ("hang-up", a name from the time when terminals were connected by telephone) to your login shell, because the terminal belonged to it.
3. Before it exits, bash resends SIGHUP to all of its jobs, running or stopped.
4. The default action of SIGHUP is to terminate, so your training run dies with the connection.

If you leave with `exit` instead, bash does not send SIGHUP to running jobs unless its `huponexit` option is set. But even a job that did not get SIGHUP can die later. Its stdout and stderr still point at the closed terminal, so its next `print` fails with an input/output error, which stops the script. Any fix must therefore do two things: protect the job from SIGHUP and send its output to a file. Here are three ways to do both:

```bash
nohup python train.py > train.log 2>&1 &   # nohup: ignore SIGHUP; redirect output yourself
python train.py > train.log 2>&1 &         # start normally ...
disown %1                                  # ... then remove job 1 from the shell's job table: no SIGHUP sent
setsid python train.py > train.log 2>&1 < /dev/null &   # run in a brand-new session, detached from the terminal
```

Each of these keeps the job alive but leaves you with no terminal to look at; you follow it with `tail -f train.log`. tmux avoids this, because it keeps the terminal itself alive on the server: you can disconnect, log out and come back later to the same screen ([[tmux and Long-Running Jobs]]). On a cluster, the scheduler runs your job without any terminal ([[Job Schedulers and Slurm]]). A few systems are set up to stop all processes of a user at logout (the setting `KillUserProcesses` of systemd), and then none of the methods above helps. Ubuntu does not do this by default. If your jobs die anyway, ask the admin.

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

**If you see 137 and no traceback, the process was most likely killed by SIGKILL**, because 137 = 128 + 9. If you did not send it, the kernel probably did, because the RAM was full (next section). The shell can also act on the exit status. `&&` ("and") runs the second command only if the first succeeded, and the double bar ("or") only if it failed:

```bash
python train.py && python eval.py       # evaluate only if training exited with 0
./make_data.sh || echo 'data step failed'   # run the right side only if the left side failed
```

In a pipeline, `$?` is the status of the last command only. After `python train.py | tee train.log` it is 0 even if the training crashed, because `tee` succeeded. [[Users, Permissions and Scripts]] shows `set -o pipefail`, which reports the failure.

## RAM, the page cache and the OOM killer

```bash
free -h
```

```text
               total        used        free      shared  buff/cache   available
Mem:           503Gi        61Gi       180Gi        12Gi       262Gi       430Gi
Swap:          8.0Gi       512Mi       7.5Gi
```

This server has 503 GiB of RAM (`Gi` is GiB, 1,024 MiB). To see how much a new program can use, read the **available** column, here 430 GiB, and not `free`, here 180 GiB. The difference comes from the **page cache** (`buff/cache`, 262 GiB): Linux uses RAM that no program needs to keep copies of files you read recently. If a dataset fits in RAM, the second epoch therefore reads it from memory and not from the disk. When programs need the memory, the kernel gives most of this cache back. So a low `free` value is normal on a server that has been running for a while.

**Swap** is disk space that the kernel uses when the RAM is full: it moves parts of the programs' memory there. A disk is far slower than RAM, so a machine that does this all the time becomes slow for everyone on it.

Per process, two numbers are reported:

- **RSS** (resident set size) is the physical RAM the process is using now. Use this number to see how big a process is. Memory that several processes share is counted in full for each of them. If eight workers share the same 4 GB, each RSS includes the 4 GB, and the sum would show 32 GB where only 4 are used. So do not add up the RSS of data loader workers.
- **VSZ** or VIRT is the range of memory addresses it has reserved. Reserving addresses uses no RAM until something is stored there. A PyTorch process that uses a GPU typically shows tens or hundreds of GB here, because CUDA, NVIDIA's software for computing on GPUs, reserves a large range of addresses. You can ignore this number.

When RAM and swap are both full, a part of the kernel called the **OOM killer** (out-of-memory killer) picks a process (usually the largest) and sends it SIGKILL. There is no Python traceback, because Python never gets to run again. The only evidence is the exit status 137 and a line in the kernel log:

```bash
dmesg -T | grep -i -E 'out of memory|killed process'   # may need sudo on recent Ubuntu
journalctl -k --since '1 hour ago' | grep -i oom       # the same kernel log through systemd
```

If the victim is a data loader worker, the main process survives and raises an error: `DataLoader worker (pid 12345) is killed by signal: Killed` up to Python 3.13, but only `DataLoader worker (pid(s) 12345) exited unexpectedly` since Python 3.14. On a cluster (Slurm is a common scheduler) or in a container, a closed-off environment such as Docker provides, your job gets its own memory limit. The OOM killer then acts when the job reaches that limit, even if `free -h` shows that the machine has plenty left ([[Job Schedulers and Slurm]]).

Common causes in training: too many data loader workers, each holding its own copy of a big Python list of file names or annotations; a dataset cached in RAM per worker; an evaluation loop that keeps every prediction tensor on the CPU. To catch it early, run `free -h` a few times during the first epoch and see whether `available` keeps falling.

The first cause needs an example. If the list takes 4 GB and there are 8 workers, there is one copy in the main process and one in each worker, in total 4 + 8 × 4 = 36 GB. How the list gets copied depends on the Python version:

- **Since Python 3.14**, a worker on Linux by default receives the dataset by pickling, which turns an object into bytes and rebuilds it in the other process ([[PyTorch Essentials]]). The worker has a full copy from the start.
- **Up to Python 3.13**, a worker starts as a copy of the main process made by `fork`. The kernel does not really copy the memory at that moment; both processes use the same list. But Python stores in every object a count of the references to it, and updates this count whenever the object is used. Each update is a write, and when a process writes to shared memory, the kernel gives it its own copy of that block of memory (a *page*). So the list is gradually copied, even if your code only reads it.

The RSS of the workers does not show the gradual copying, because it counted the shared pages in full from the start. The `Pss` line in `/proc/12345/smaps_rollup` does: it divides each shared page by the number of processes that use it. With nine processes (the main one and 8 workers) sharing 4 GB, each has 4 / 9 ≈ 0.44 GB of it in `Pss`, and this number grows as real copies are made.

The remedy is the same in both cases: store long lists, such as file names and labels, in a few large PyTorch tensors rather than in a list of Python objects, because the workers share the memory of a tensor. File names need two tensors: one with the bytes of all names one after another (type `uint8`, whole numbers from 0 to 255), and one with the position where each name starts. For `a.png` and `bc.png` the first holds 11 bytes and the second the positions 0 and 5. A NumPy array is shared only up to Python 3.13.

A related failure comes from `/dev/shm`, a directory whose files are kept in RAM. PyTorch puts tensors there that several processes share, such as the batches (groups of training examples) that workers pass to the main process. Inside a Docker container this area has only 64 MB by default. When the batches do not fit, the data loader stops with "bus error" or a message about shared memory. Start the container with a larger `--shm-size`, for example `--shm-size=16g` ([[CUDA, Drivers and Python Environments]]).

## CPU cores, load and nice

```bash
nproc                     # logical CPU cores available to you, e.g. 64
uptime                    # ... load average: 23.10, 18.52, 12.07
```

The **load average** is the average number of processes that are running or waiting for a core (on Linux, also those in state `D`, waiting for a disk or the network). The three values are averages over the last 1, 5 and 15 minutes, so here the load has been rising, from 12 to 23. Compare it to `nproc`. A load of 23 on 64 cores leaves about 41 cores free. With a load of 130 on 64 cores, about two processes compete for each core, so each gets about half of it, and data loading in everyone's training slows down.

Two causes of CPU overload are specific to ML:

- **Thread oversubscription.** A *thread* is one stream of work inside a process, and a process can run several at once on different cores. PyTorch, NumPy and the image library OpenCV (`cv2`) each start a group of threads, one per core of the machine. On a 64-core machine, eight data loader workers that each start 64 threads make 8 × 64 = 512 threads. They fight over the 64 cores and run slower than with one thread each. Set `OMP_NUM_THREADS` (and `torch.set_num_threads`) to a small number per process. `OMP_NUM_THREADS` is the environment variable from which many numerical libraries read how many threads to start. `torchrun`, PyTorch's program for starting a training on several GPUs, sets `OMP_NUM_THREADS=1` when it starts several processes and you have not set it, for this reason. Inside a data loader worker PyTorch already limits itself to one thread, but OpenCV from pip has its own thread pool, which `OMP_NUM_THREADS` does not control: call `cv2.setNumThreads(1)` in the worker.
- **Too many workers on a shared box.** `num_workers` is the number of worker processes a data loader starts. With `num_workers=32` for each GPU, a machine with eight GPUs runs 8 × 32 = 256 workers, four for every core of a 64-core server.

Work that is not urgent, such as preprocessing, should not slow down other people. Lower its priority with `nice`. The **niceness** goes from 0, the normal value, to 19, and a higher number means that the process gives way to others more:

```bash
nice -n 19 python preprocess.py         # start with the lowest CPU priority (niceness 0 to 19 for normal users)
renice -n 10 -p 48213                   # make a running process nicer
ionice -c 3 rsync -a src/ dst/          # use the disk only when nobody else does (not every system supports it)
```

`rsync`, in the last line, copies directories. A process with niceness 19 still uses a free core fully; it only gives way when others need the core. Normal users can raise the niceness of a process but not lower it again.

Figure 2 measures both effects, niceness and too many threads. A few short processes were allowed to run only on chosen cores (the command `taskset` does this), so that they had to share them.

<figure class="nb-fig">
<img src="/assets/img/notebook/processes-nice-threads.png" alt="Two panels. a: the share of one core that a busy loop at niceness n gets while competing with a loop at niceness 0, for n from 0 to 19; the measured points fall on the curve predicted by the Linux scheduler's weights, from 50% at n = 0 through 24.5% at n = 5 and 9.7% at n = 10 to 1.5% at n = 19; alone on the core the nice-19 loop gets 98%. b: time for 4 NumPy processes on 4 cores to finish the same matrix products, against BLAS threads per process from 1 to 32; 0.54 s with one thread each, 1.7 s with two, then about 19 to 21 s from four threads per process (16 threads in total) upwards." loading="lazy">
<figcaption>Figure 2. Sharing CPU cores, measured. (a) Two programs that compute without a pause share one core. The higher the niceness of the second, the smaller its share of the core, from 50% at niceness 0 down to 1.5% at 19. Alone on the core it still gets 98%. (b) Four processes doing the same matrix products on four cores: with one thread each they take 0.54 s; with four or more threads each they get in each other's way and take 19 to 21 s, up to 40× longer. This is why <code>OMP_NUM_THREADS</code> should be set per process. <a href="#figure-2-numbers">All the numbers</a>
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

`du -sh -- *` lists each entry of the current directory except the hidden ones, because `*` skips names that start with a dot; `sort -h` understands the K, M and G suffixes. `du -ah -d 1 ~ | sort -h` includes the hidden ones. In a home directory that matters: `~/.cache`, where Hugging Face, PyTorch and pip keep their downloads by default, is often the largest. When the disk is full, training crashes the next time it writes a checkpoint, and on a shared disk this happens to everyone's jobs. Two ways to run out of space are easy to miss:

- **Inodes.** An inode is the record in which the file system keeps the owner, the size and the disk location of a file. Each file uses one, and many file systems, ext4 among them, have a fixed number of inodes, set when they are created. Extracting millions of small image crops or video frames as separate PNGs can exhaust the inodes while `df -h` still shows free space; writes then fail with "No space left on device". To avoid this, pack the images into a few large files, which are also faster to read because fewer files have to be opened. Common formats for this are HDF5, LMDB and WebDataset, which stores many images in each `tar` file. Zarr also works if you turn on its *sharding*; without it, Zarr writes every small block of data (a chunk) as a separate file.
- **Deleted but open.** Deleting a 200 GB log that a running process is still writing to does not free the space until the process closes it. `lsof +L1` lists such files.

Clean up `/tmp` and scratch space after your jobs, and keep checkpoints from failed runs only as long as you need them.

## Zombies, orphans and GPU memory that will not go away

A **zombie** (state `Z`) is a process that has ended but whose parent has not yet asked for its exit status. The kernel keeps the status until the parent reads it. A zombie uses no memory or CPU, only an entry in the process table, and it cannot be killed because it is already dead; it disappears when its parent reads the status or exits. A handful of zombies is harmless.

An **orphan** is a live process whose parent died. The kernel makes PID 1 (or another process chosen for this) its new parent, and it keeps running. On a GPU server this can cost you a GPU. Training on several GPUs runs one process per GPU, and a launcher such as `torchrun` starts them. If the launcher or the main training process is killed with `kill -9`, the other processes or the data loader workers can survive as orphans and keep holding GPU memory. `nvidia-smi` then shows memory in use and maybe no process you recognize.

Find what holds the GPU and kill it:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv   # PIDs using a GPU, and the GPU memory of each
ps -o pid,ppid,user,etime,cmd -p 48213                         # who owns that PID and what it is
fuser -v /dev/nvidia*                                          # every process with a GPU device open (other users' only with sudo)
lsof /dev/nvidia0                                              # the same for GPU 0
pkill -u alice -f train.py                                     # then SIGTERM your leftovers; -9 only if needed
```

`fuser` and `lsof` ask a different question from `nvidia-smi`: which processes have the GPU's file `/dev/nvidia0` open? So they also find processes that `nvidia-smi` does not list, such as orphaned workers. They help inside containers too, where processes have different PIDs than on the machine itself and `nvidia-smi` often cannot show them. Without `sudo` they list only your own processes. You can only signal your own processes; if another user's orphan holds a GPU, write to them or the admin. A process stuck in state `D` (for example, one that waits for a network file system that no longer answers) does not react even to SIGKILL until the answer comes. [[Monitoring GPUs]] shows how to read `nvidia-smi` and how to see whether a GPU is really working.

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
| `nice -n 19 cmd`, `ionice -c 3 cmd` | run at low priority, so that other jobs go first |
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

**Figure 2: all the numbers.** Niceness and thread counts, measured on a server CPU with processes allowed to run only on one core (a) or on four cores (b).

(a) Two loops that compute without a pause share one core for 3 s, the first at niceness 0, the second at niceness n. The part of the Linux kernel that hands out CPU time gives each process a weight, which falls by a factor of about 1.25 per nice level, and each process gets its weight divided by the sum of both. At nice 5 the second weight is 1 / 1.25⁵ ≈ 0.33 of the first, so its share should be 0.33 / (1 + 0.33) ≈ 25%. The measured shares agree with this rule: 24.5% at nice 5, 9.7% at nice 10, 1.5% at nice 19. Alone on the core, the nice-19 loop still got 98% of it: niceness only matters when there is competition.

(b) Four processes do identical NumPy matrix products on four cores. BLAS is the library that does the matrix products for NumPy and starts the threads. With one BLAS thread each (one thread per core) they finish in 0.54 s; with two threads each, 1.7 s; from four threads each (16 threads on 4 cores) about 19 to 21 s, up to 40× slower, and the CPU time, added over all cores, grows from 2.2 s to between 75 and 85 s, because the extra threads keep a core busy while they only wait for each other. This is why <code>OMP\_NUM\_THREADS</code> should be set per process.

</div>
