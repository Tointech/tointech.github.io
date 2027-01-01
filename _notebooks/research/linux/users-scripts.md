---
title: Users, Permissions and Scripts
updated: 2027-01-01
order: 4
tags: [linux, scripting]
aliases: [Permissions, chmod, Bash Scripts, Environment Variables]
---
> **Why it matters.** A GPU server is shared, and Linux decides who may read, change or run every file through a small permission system that is worth understanding once: it explains "Permission denied", why your labmate cannot open the dataset you prepared, and why `sudo` is not the answer. The same note covers environment variables (how `CUDA_VISIBLE_DEVICES` actually works) and bash scripts, which turn a sequence of commands you typed by hand into a repeatable experiment: a sweep over seeds that runs the same way every time and records which code produced it.

**Builds on:** [[The Shell and the Filesystem]] · [[Pipes and Text Processing]] · [[Processes and Resources]]<br>**Leads to:** [[SSH and Remote Servers]] · [[Job Schedulers and Slurm]] · [[CUDA, Drivers and Python Environments]] · [[Experiments and Statistics]]
{: .nb-path}

## Users and groups

Every process runs as a **user**, and every file belongs to one user and one **group**. A group is a named set of users, such as everyone in a lab. Internally users and groups are numbers (UID and GID); names are looked up in `/etc/passwd` and `/etc/group` or, on many institutional servers, in a central directory (LDAP).

```bash
whoami                 # your user name: alice
id                     # uid=1001(alice) gid=1001(alice) groups=1001(alice),1005(mil-lab)
groups bob             # the groups another user belongs to
getent passwd alice    # alice:x:1001:1001:Alice:/home/alice:/bin/bash
getent group mil-lab   # mil-lab:x:1005:alice,bob,carol
```

The `getent passwd` line has seven fields separated by colons: name, a placeholder for the password (stored elsewhere), UID, primary GID, a comment, the home directory and the login shell. UID 0 is **root**, the administrator, for whom permission checks are skipped. When an admin adds you to a group, the change applies to new login sessions only: log out and back in (or open a new SSH connection) before `id` shows it.

## Permission bits

`ls -l` shows who may do what:

```text
-rwxr-x--- 1 alice mil-lab 2154 Dec  6 11:02 sweep.sh
drwxrwsr-x 4 alice mil-lab 4096 Dec  6 09:40 shared_data
```

After the type character (`-` file, `d` directory) come nine bits in three groups of three. The first triple applies to the file's owner, the second to members of the file's group, the third to everyone else ("others"). Linux checks only one triple: if you are the owner it uses the first, else if you are in the group the second, else the third.

<figure class="nb-fig">
<svg viewBox="0 0 560 190" width="560" role="img" aria-label="The permission string rwxr-x--- split into owner, group and others, each converted to an octal digit: 7, 5, 0">
<text class="tb tc" x="120" y="24">owner</text>
<text class="tb tc" x="280" y="24">group</text>
<text class="tb tc" x="440" y="24">others</text>
<rect class="f1" fill-opacity="0.25" x="45" y="36" width="50" height="40"/>
<rect class="f1" fill-opacity="0.25" x="95" y="36" width="50" height="40"/>
<rect class="f1" fill-opacity="0.25" x="145" y="36" width="50" height="40"/>
<rect class="f2" fill-opacity="0.25" x="205" y="36" width="50" height="40"/>
<rect class="fm" x="255" y="36" width="50" height="40"/>
<rect class="f2" fill-opacity="0.25" x="305" y="36" width="50" height="40"/>
<rect class="fm" x="365" y="36" width="50" height="40"/>
<rect class="fm" x="415" y="36" width="50" height="40"/>
<rect class="fm" x="465" y="36" width="50" height="40"/>
<text class="tb tc" x="70" y="62">r</text>
<text class="tb tc" x="120" y="62">w</text>
<text class="tb tc" x="170" y="62">x</text>
<text class="tb tc" x="230" y="62">r</text>
<text class="tb tc" x="280" y="62">-</text>
<text class="tb tc" x="330" y="62">x</text>
<text class="tb tc" x="390" y="62">-</text>
<text class="tb tc" x="440" y="62">-</text>
<text class="tb tc" x="490" y="62">-</text>
<text class="ts tc" x="70" y="94">4</text>
<text class="ts tc" x="120" y="94">2</text>
<text class="ts tc" x="170" y="94">1</text>
<text class="ts tc" x="230" y="94">4</text>
<text class="ts tc" x="280" y="94">2</text>
<text class="ts tc" x="330" y="94">1</text>
<text class="ts tc" x="390" y="94">4</text>
<text class="ts tc" x="440" y="94">2</text>
<text class="ts tc" x="490" y="94">1</text>
<text class="t tc" x="120" y="124">4+2+1 = 7</text>
<text class="t tc" x="280" y="124">4+0+1 = 5</text>
<text class="t tc" x="440" y="124">0+0+0 = 0</text>
<text class="tb tc" x="280" y="160">chmod 750 sweep.sh</text>
<text class="ts tc" x="280" y="180">owner: read, write, run · group: read, run · others: nothing</text>
</svg>
<figcaption>Figure 1. Each triple of permission bits is a binary number: read = 4, write = 2, execute = 1. Adding the bits that are set gives one octal digit per triple, so rwxr-x--- is 750.</figcaption>
</figure>

### What r, w and x mean for files and directories

The same letters mean different things on a directory, and the directory meanings explain most surprises:

| Bit | On a file | On a directory |
|---|---|---|
| r | read the contents | list the names inside (`ls`) |
| w | change the contents | create, delete and rename entries inside |
| x | run it as a program | enter it (`cd`) and reach files inside by name |

Two consequences. First, **deleting a file is a write to its directory**, not to the file: you can delete a read-only file in your own directory, and you cannot delete a file you own if it sits in a directory you cannot write. Second, to read `/data/shared/images/img1.jpg` you need `x` on every directory along the path and `r` on the file; one directory without `x` for your group blocks everything below it.

### chmod, chown and chgrp

```bash
chmod 750 sweep.sh          # set all bits at once in octal
chmod u+x sweep.sh          # symbolic: add execute for the user (owner)
chmod g+w,o-rwx notes.md    # group may write; others lose everything
chmod 600 ~/.ssh/id_ed25519 # private key: only you may read or write it
chgrp mil-lab results/      # change the group (to a group you belong to)
sudo chown bob file         # change the owner: only root may do this
```

The common octal values are 644 (files: you write, everyone reads), 755 (programs and directories: everyone may read and enter), 600 and 700 (private), 664 and 775 (shared with your group).

**`chmod -R` is a sharp tool.** `chmod -R 777 project/` (often suggested online to "fix" a permission error) makes every file writable by every user on the machine, and marks every data file executable. `chmod -R 755` does the second too. To open a tree to your group safely, use capital `X`, which adds execute only to directories (and to files that are already executable):

```bash
chmod -R g+rwX,o-rwx project/   # group may read and write everything and enter every directory
```

### Why not just use sudo

`sudo cmd` runs `cmd` as root, if the admin has allowed it for you (`sudo -l` lists what you may run). It is logged, and on a shared server most users do not have it at all. Even where you do, using it to get past an error usually creates a bigger problem:

- `sudo pip install` writes into the system Python that the operating system's own tools use, and can break them. Install into an environment instead ([[CUDA, Drivers and Python Environments]]).
- Files created with `sudo` belong to root. Run a training script once with `sudo` and its output directory, caches and checkpoints are root's; your next normal run fails with "Permission denied" when it tries to write there.
- A mistake made as root has no limits: `sudo rm -rf` in the wrong directory deletes other users' work and the system itself.

The right fix for "Permission denied" is almost always to find out which bit is missing (`ls -ld` on the file and each parent directory, `id` for your groups) and fix that bit, or ask the owner.

### Default permissions of new files

New files do not get the permissions from nowhere. Programs ask for 666 (read and write for all) on files and 777 on directories, and the kernel removes the bits set in your **umask**:

```bash
umask          # typically 0022 or 0002
umask 002      # set it for this shell (put it in ~/.bashrc to keep it)
```

The last three digits of the umask say which bits to take away from the owner, the group and the others. (The leading 0 is for the special bits of the next section.)

With umask 022, a new file starts from 666. The owner's digit is 0, so the owner keeps 6 (read and write). The group's digit is 2, which takes away write and leaves 4 (read). The same happens for the others, so the file gets 644. In the same way, a directory goes from 777 to 755. Your group can read but not write.

With umask 002, only the others lose the write bit. Files are 664 and directories 775, so your group can also write.

### A shared project directory for the lab

Suppose the lab shares a preprocessed dataset and a results folder. The goal: everyone in `mil-lab` can read and add files, others cannot see them, and new files stay shared without anyone running `chmod` again.

Two defaults stand in the way:

1. A new file belongs to its creator's primary group. A file that Bob creates belongs to group `bob`, so nobody else in the lab can change it.
2. With umask 022, the group may not write to new files at all.

The **setgid bit** solves the first problem. On a directory, it makes new files and subdirectories inherit the directory's group instead of the creator's primary group. `ls -l` shows it as `s` in the group triple, as in `drwxrwsr-x` (octal 2775). A umask of 002 solves the second problem.

One person sets up the directory:

```bash
mkdir -p /data/projects/mil
chgrp -R mil-lab /data/projects/mil         # the lab's group owns the tree
chmod -R g+rwX,o-rwx /data/projects/mil     # group may read, write and enter; others nothing
find /data/projects/mil -type d -exec chmod g+s {} +   # setgid on every directory
```

The last line uses `find` to list every directory in the tree (`-type d`) and runs `chmod g+s` on all of them.

Then every member puts `umask 002` in their `~/.bashrc`.

For finer control, access control lists (`setfacl -m u:bob:rx file`, `getfacl file`) grant rights to individual users, where the file system supports them.

`/tmp` shows one more bit: `ls -ld /tmp` prints `drwxrwxrwt`. Everyone may create files there, and the **sticky bit** (`t`) means only a file's owner may delete or rename it, so users cannot delete each other's temporary files.

## Environment variables

Every process carries a list of `NAME=value` strings, its **environment**, which it received as a copy from its parent. Programs read it for configuration that is not on the command line: where to find things, how many threads to use, which GPUs to see.

```bash
echo "$HOME"                  # read one variable
printenv PATH                 # same, for an environment variable
env                           # the whole environment of a new process
export WANDB_MODE=offline     # set a variable and mark it for export to child processes
unset WANDB_MODE              # remove it
OMP_NUM_THREADS=4 python train.py   # set it for this one command only
```

A plain assignment such as `RUN=a3` creates a *shell variable*, visible only inside the current shell. `export` marks it to be copied into the environment of every program the shell starts afterwards. Because each child gets a copy, a child can never change its parent's environment: a script that runs `export CUDA_VISIBLE_DEVICES=1` affects only itself and its own children. To change the current shell, `source` the file instead of running it.

### CUDA_VISIBLE_DEVICES

The CUDA runtime reads `CUDA_VISIBLE_DEVICES` when a process first initializes CUDA, and hides every GPU not listed. The visible GPUs are **renumbered from 0**:

```bash
CUDA_VISIBLE_DEVICES=2,3 python train.py   # the process sees two GPUs, as cuda:0 and cuda:1
CUDA_VISIBLE_DEVICES= python train.py      # empty: no GPU visible at all (useful for CPU-only tests)
export CUDA_DEVICE_ORDER=PCI_BUS_ID        # number GPUs in the same order as nvidia-smi
```

Inside that first process, `torch.cuda.device_count()` returns 2 and `cuda:0` is physical GPU 2. This is the simplest way to share a machine: pick free GPUs with `nvidia-smi`, and pin each run to them. By default CUDA may order GPUs "fastest first", which on a machine with mixed GPU models can differ from the PCI order that `nvidia-smi` uses; `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes the two numberings agree. Setting the variable inside Python works only before CUDA is initialized (before the first `torch.cuda` call), so set it on the command line. [[Monitoring GPUs]] shows how to find free GPUs.

Other variables worth setting in `~/.bashrc` on a server:

```bash
export HF_HOME=/scratch/alice/hf          # Hugging Face models and datasets cache (example path)
export TORCH_HOME=/scratch/alice/torch    # torchvision and torch.hub weights
export PIP_CACHE_DIR=/scratch/alice/pip   # pip's download cache
```

These caches grow to hundreds of gigabytes and, by default, live under your home directory, which on many servers is a small network disk with a quota. Secrets such as API tokens belong in a file only you can read (`chmod 600 ~/.env`), loaded by your code or with `source`, never in a script you commit to Git ([[Git on the Command Line]]).

## Writing a bash script

A script is a text file of shell commands. Here is the smallest useful one, `hello.sh`:

```bash
#!/usr/bin/env bash
# hello.sh: print a greeting and the GPUs on this machine
echo "hello from $(hostname)"
nvidia-smi --query-gpu=index,name,memory.used --format=csv
```

```bash
chmod +x hello.sh      # mark it executable
./hello.sh             # run it (./ because the current directory is not on PATH)
bash hello.sh          # also works without the x bit: bash reads the file
```

The first line, the **shebang** `#!`, tells the kernel which interpreter runs the file. `#!/usr/bin/env bash` finds `bash` on `PATH`, which is more portable than a fixed path. Without a shebang, or when run as `sh script.sh`, the file may be run by `sh`, which on Ubuntu is `dash`, a smaller shell where arrays and other bash features fail with confusing errors. A script runs in a new child process: its `cd` and its variables vanish when it ends.

### Arguments

```bash
#!/usr/bin/env bash
echo "script name: $0"
echo "first argument: $1, second: $2"
echo "number of arguments: $#"
echo "all arguments: $@"
OUT=${1:-runs/default}         # $1 if given, otherwise a default
EXP=${2:?need an experiment name}   # stop with this message if $2 is missing or empty
```

To pass all arguments on to another program unchanged, write `"$@"` with the quotes: `python train.py "$@"` keeps an argument like `--name "my run"` as one argument.

### Stopping on errors with set -euo pipefail

By default bash keeps going after a command fails. A script that fails to create the output directory then trains for a day and crashes when it saves, or worse, a failed `cd` leaves you in the wrong directory and the next `rm` deletes the wrong files. Start every script with:

```bash
set -euo pipefail
```

- `-e`: exit as soon as a command fails (non-zero status). Commands tested by `if`, `while`, `&&` or the double-bar "or" are exempt, since their failure is expected.
- `-u`: using an unset variable is an error instead of an empty string. This catches typos like `$OTUDIR`.
- `-o pipefail`: a pipeline fails if any stage fails, not only the last one ([[Processes and Resources]] explains exit codes).

Two gotchas. `grep` exits with 1 when nothing matches, which under `-e` stops the script, and arithmetic like `((i++))`, which adds 1 to `i`, returns status 1 when the old value was 0, which stops it too:

```bash
n=$(grep -c nan train.log || true)   # no match is fine here: || true turns the failure into success
i=$(( i + 1 ))                       # instead of ((i++))
```

### Quote your variables

Every variable that holds a path or a name goes in double quotes: `"$OUT"`, not `$OUT`. Unquoted, bash splits the value at spaces and expands any `*` in it ([[The Shell and the Filesystem]]). Combine quoting with a guard for destructive commands:

```bash
rm -rf "${OUT:?}/checkpoints"    # if OUT is unset or empty, stop instead of deleting /checkpoints
```

### Conditions and loops

```bash
if [ -f "$OUT/done.txt" ]; then          # -f: file exists; -d: directory exists; -z "$x": empty string
  echo "already finished, skipping"
  exit 0
fi

for seed in 0 1 2 3 4; do                # loop over a list
  python train.py --seed "$seed"
done

for cfg in configs/*.yaml; do            # loop over files matching a glob
  echo "$cfg"
done

while read -r f; do                      # loop over the lines of a file
  python preprocess.py "$f"
done < files.txt
```

Spaces inside `[ ]` are required: `[ -f "$f" ]`, not `[-f "$f"]`, because `[` is a command and its parts are arguments. Check a script without running it with `bash -n script.sh` (syntax only); **shellcheck** (optional, package `shellcheck`) finds unquoted variables and most of the gotchas above.

## A script that launches a sweep

Put the pieces together: train every combination of learning rate and seed, one run per GPU, a few GPUs at a time, each run with its own log, and a record of the exact code. The script below does this in four steps:

1. It checks that the output directory does not exist yet, creates it, and saves the Git commit there.
2. It makes sure that its training runs are stopped if the script itself is stopped early.
3. It loops over all 3 × 3 = 9 pairs of learning rate and seed. Each run starts in the background, on the next GPU, with its own log file.
4. After every `NGPU` runs, it waits until they have finished before it starts the next group.

```bash
#!/usr/bin/env bash
# sweep.sh: train every (lr, seed) pair, NGPU runs at a time, one GPU per run.
set -euo pipefail

NGPU=${NGPU:-4}                    # GPUs to use; override with NGPU=2 ./sweep.sh runs/x
OUT=${1:?usage: sweep.sh OUTDIR}   # first argument; stop with this message if missing
[ ! -e "$OUT" ] || { echo "$OUT already exists" >&2; exit 1; }   # never overwrite old runs
LRS=(1e-4 3e-4 1e-3)
SEEDS=(0 1 2)

mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/git_commit.txt"   # which code produced these runs
git diff HEAD > "$OUT/uncommitted.diff"      # plus any uncommitted changes, staged or not

trap 'kill $(jobs -p) 2>/dev/null || true' EXIT   # if the script stops early, stop its runs too
i=0
for lr in "${LRS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    gpu=$(( i % NGPU ))
    name="lr${lr}_seed${seed}"
    echo "starting $name on GPU $gpu"
    CUDA_VISIBLE_DEVICES=$gpu python train.py --lr "$lr" --seed "$seed" \
      --out "$OUT/$name" > "$OUT/$name.log" 2>&1 &
    i=$(( i + 1 ))
    if (( i % NGPU == 0 )); then
      wait                                   # let this group finish before starting the next
    fi
  done
done
wait
echo "all $i runs ended; check the logs for failures"
```

Run it inside tmux, so it survives logout ([[tmux and Long-Running Jobs]]): `NGPU=4 ./sweep.sh runs/2026-12-06_lr`. How it works:

- The line with `[ ! -e "$OUT" ]` tests that `$OUT` does not exist. If it does exist, the part in braces runs instead: it prints a message to stderr (`>&2`) and stops the script with status 1.
- `LRS=(...)` is a bash array, and `"${LRS[@]}"` expands to its elements, each as one word.
- `gpu=$(( i % NGPU ))` is shell arithmetic: runs 0, 1, 2, 3 go to GPUs 0, 1, 2, 3, then run 4 to GPU 0 again.
- The trailing `&` starts each run in the background; `wait` pauses until all background runs have finished. So the script starts four runs, waits for all four, then starts the next four. If runs differ in length, `wait -n` (wait for any one to finish) keeps the GPUs busier, at the cost of slightly more bookkeeping.
- `wait` without arguments always returns 0, so `set -e` does not notice a run that crashed, and the last line is printed even if all nine failed. Look for runs that never reached the last epoch with `grep -L`, as in [[Pipes and Text Processing]].
- `trap '...' EXIT` runs a command when the script ends: normally, after an error, or by Ctrl-C or `kill` (only `kill -9` skips it). Here the command is `kill $(jobs -p)`, where `jobs -p` prints the PIDs of the background runs. It matters because a script starts its `&` commands with Ctrl-C (SIGINT) ignored: without this line, Ctrl-C would stop the script and leave four runs training on the GPUs.
- `\` at the end of a line continues the command on the next line; nothing may follow it, not even a space.
- The Git hash and the uncommitted diff make every result traceable to its code, which is what [[Experiments and Statistics]] asks of every number you report. The diff leaves out new files that Git has never seen, so run `git add -N` on them first ([[Git on the Command Line]]).

The script assumes GPUs 0 to `NGPU`-1 are free. On a shared server, check first, or use a list of free GPUs instead of `i % NGPU`. Beyond a single machine, or when many people share the GPUs, a scheduler does this bookkeeping for you with job arrays ([[Job Schedulers and Slurm]]).

## Periodic jobs with cron

`cron` runs commands on a schedule: every 30 minutes, every night at 3:00. Each user has a crontab, edited with:

```bash
crontab -e      # edit your crontab (opens $EDITOR, often nano or vim)
crontab -l      # print it
```

Each line is five time fields (minute, hour, day of month, month, day of week) followed by a command:

```text
# m    h  dom mon dow  command
*/30   *  *   *   *    df -h /scratch > /home/alice/logs/disk.txt 2>&1
0      3  *   *   *    /home/alice/bin/backup_ckpts.sh >> /home/alice/logs/backup.log 2>&1
0      9  *   *   1    /home/alice/bin/cleanup_tmp.sh
```

`*` means every value, `*/30` every 30th, and day of week 1 is Monday. The first line records disk usage every half hour, the second runs a backup script nightly at 3:00, the third cleans up every Monday at 9:00. Three facts save hours of confusion:

- cron runs commands with a minimal environment: it does not read `~/.bashrc`, `PATH` is short, and your conda environment is not active. Use absolute paths for scripts and for the Python interpreter, or set variables at the top of the script.
- Output that is not redirected is mailed to you or lost. Always redirect to a log file.
- `%` has a special meaning in crontab lines (it ends the command); write `date +\%F` instead of `date +%F`.

Many clusters disable cron for users and expect periodic work to go through the scheduler; ask before relying on it.

## Cheat sheet

The commands from this note, for quick lookup.

| Command | Meaning |
|---|---|
| `id`, `groups` | your user, groups and their numbers |
| `ls -ld dir` | permissions of a directory itself |
| `chmod 750 f`, `chmod u+x f` | set permissions, octal or symbolic |
| `chmod -R g+rwX,o-rwx dir` | share a tree with your group safely (capital X) |
| `chgrp -R lab dir` | give a tree to a group |
| `chmod g+s dir` | new files inherit the directory's group |
| `umask 002` | new files writable by your group |
| `sudo -l` | what you are allowed to run as root |
| `export VAR=value` | set an environment variable for child processes |
| `VAR=value cmd` | set it for one command only |
| `env`, `printenv VAR` | show the environment |
| `CUDA_VISIBLE_DEVICES=2,3 cmd` | show the process only GPUs 2 and 3, renumbered 0 and 1 |
| `source file` | run a file in the current shell (to change its variables) |
| `#!/usr/bin/env bash` | first line of a bash script |
| `set -euo pipefail` | stop a script at the first error, unset variable or failed pipe stage |
| `"$var"`, `"$@"`, `"${OUT:?}"` | quote variables; guard against empty ones |
| `bash -n script.sh`, `shellcheck script.sh` | check a script before running it |
| `crontab -e` | schedule periodic commands |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">You want `results.csv` readable and writable by you, readable by your group, and invisible to everyone else. Which octal mode do you pass to `chmod`?</summary>

**640.** Owner rw is 4 + 2 = 6, group r is 4, others get 0, so `chmod 640 results.csv`, and `ls -l` then shows `-rw-r-----`.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You start `CUDA_VISIBLE_DEVICES=2,3 python train.py`. What does `torch.cuda.device_count()` return inside it, and which physical GPU is `cuda:0`?</summary>

It returns 2, and `cuda:0` is physical GPU 2 (`cuda:1` is GPU 3): the visible GPUs are renumbered from 0. If the machine mixes GPU models, set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so that the physical numbers match those of `nvidia-smi`.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A labmate in your group gets "Permission denied" opening `/data/shared/images/img1.jpg`, although the file itself is `-rw-r--r--`. What do you check?</summary>

The directories on the path. Reaching a file by name needs `x` on every directory along it, so run `ls -ld` on `/data`, `/data/shared` and `/data/shared/images`, and `id` on their side to see their groups. One directory without `x` for them blocks everything below it (see [What r, w and x mean](#what-r-w-and-x-mean-for-files-and-directories)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A cleanup script runs fine when you start it by hand but fails from cron with "python: command not found". Why, and how do you fix it?</summary>

cron starts commands with a minimal environment: it does not read `~/.bashrc`, `PATH` is short and no conda environment is active. Use absolute paths, including the full path of the environment's `python`, or set the variables at the top of the script, and redirect its output to a log file.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A script contains `rm -rf "$OUTDIR"/checkpoints`, and a typo elsewhere left `OUTDIR` unset. What happens without and with `set -u`?</summary>

Without it, `$OUTDIR` expands to an empty string and the command becomes `rm -rf /checkpoints`. With `set -u`, using the unset variable is an error and the script stops before `rm` runs. Writing `"${OUTDIR:?}"` adds the same guard to that one line.

</details>

## Learn more

- [The Missing Semester of Your CS Education (MIT)](https://missing.csail.mit.edu/): the lecture "Command-line Environment" for environment variables and dotfiles, and ["Shell Tools and Scripting"](https://missing.csail.mit.edu/2020/shell-tools/) from the 2020 edition for scripts.
- [William Shotts, The Linux Command Line](https://linuxcommand.org/tlcl.php): the chapters "Permissions" and "The Environment", and Part 4 ("Writing Shell Scripts"), which builds a script step by step.
- `man bash`, sections "Parameter Expansion" (the `${var:-default}` and `${var:?message}` forms) and "SHELL BUILTIN COMMANDS" (`set`, `export`, `wait`).
- `man 5 crontab` for the crontab format, including the special strings such as `@reboot` and `@daily`.
