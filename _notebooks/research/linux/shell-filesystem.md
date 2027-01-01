---
title: The Shell and the Filesystem
updated: 2027-01-01
order: 1
tags: [linux, shell]
aliases: [Shell, Bash, Terminal, Filesystem]
---

> **Why it matters.** Every GPU server you will train on is reached through a text prompt. If you learned the commands one Stack Overflow answer at a time, the shell can feel random: some commands work and some fail for reasons you cannot see. A small number of ideas (a shell is a program that starts other programs, a path is an address in one big tree, the shell rewrites your line before running it, PATH decides which program runs) explain almost every surprise, from "command not found" to a file you cannot delete because its name has a space.

**Builds on:** nothing, this is the start of [[Practice]]<br>**Leads to:** [[Pipes and Text Processing]] · [[Processes and Resources]] · [[Users, Permissions and Scripts]] · [[SSH and Remote Servers]] · [[Vim]]
{: .nb-path}

Open a terminal now and type along. Everything here works in bash on a typical Ubuntu server; the few places where macOS (which uses zsh by default) differs are pointed out.

## Terminal, shell and TTY

Three different pieces are involved when you type `ls` and see a list of files, and the words for them are often mixed up.

- The **terminal emulator** is the window: GNOME Terminal, iTerm2, Windows Terminal, the terminal panel in VS Code. It draws characters and turns your key presses into bytes. It knows nothing about files or commands.
- The **TTY** (from "teletypewriter") is a device inside the kernel that connects the terminal to the programs. Today it is almost always a *pseudo-terminal*, a pair of virtual devices; the program side appears as a file such as `/dev/pts/3`. The TTY does a little work of its own: it echoes what you type, lets you erase with Backspace before you press Enter, and turns Ctrl-C into a signal that stops the running program (signals are the subject of [[Processes and Resources]]).
- The **shell** is an ordinary program, usually `bash` (`zsh` on macOS), that reads a line from the TTY, works out what you meant, starts the programs you asked for, waits for them, and prints a new prompt.

When you log in to a server with SSH, the chain gets longer but has the same shape: your local terminal talks to the `ssh` client, the encrypted connection reaches the `sshd` server, which creates a pseudo-terminal on the server and starts your shell attached to it (Figure 1).

<figure class="nb-fig">
<svg viewBox="0 0 620 200" width="620" role="img" aria-label="Keyboard to terminal emulator to ssh, over the network to sshd, a pseudo-terminal and bash, which starts programs such as python and ls">
<rect class="fm" x="10" y="20" width="250" height="170" rx="8"/>
<text class="ts" x="20" y="38">your laptop</text>
<rect class="fm" x="300" y="20" width="310" height="170" rx="8"/>
<text class="ts" x="310" y="38">gpu-server</text>
<rect class="fb" x="25" y="55" width="105" height="44" rx="5"/>
<rect class="c1" x="25" y="55" width="105" height="44" rx="5"/>
<text class="t tc" x="77.5" y="75">terminal</text>
<text class="ts tc" x="77.5" y="90">window, keys</text>
<rect class="fb" x="150" y="55" width="95" height="44" rx="5"/>
<rect class="c1" x="150" y="55" width="95" height="44" rx="5"/>
<text class="t tc" x="197.5" y="75">ssh</text>
<text class="ts tc" x="197.5" y="90">client</text>
<line class="ax" x1="130" y1="77" x2="150" y2="77"/>
<line class="c2 thick dash" x1="245" y1="77" x2="315" y2="77"/>
<text class="ts tc" x="280" y="70">network</text>
<rect class="fb" x="315" y="55" width="80" height="44" rx="5"/>
<rect class="c1" x="315" y="55" width="80" height="44" rx="5"/>
<text class="t tc" x="355" y="75">sshd</text>
<text class="ts tc" x="355" y="90">server</text>
<rect class="fb" x="415" y="55" width="85" height="44" rx="5"/>
<rect class="c3" x="415" y="55" width="85" height="44" rx="5"/>
<text class="t tc" x="457.5" y="75">TTY</text>
<text class="ts tc" x="457.5" y="90">/dev/pts/3</text>
<rect class="fb" x="520" y="55" width="80" height="44" rx="5"/>
<rect class="c2" x="520" y="55" width="80" height="44" rx="5"/>
<text class="t tc" x="560" y="75">bash</text>
<text class="ts tc" x="560" y="90">the shell</text>
<line class="ax" x1="395" y1="77" x2="415" y2="77"/>
<line class="ax" x1="500" y1="77" x2="520" y2="77"/>
<line class="ax" x1="545" y1="99" x2="470" y2="135"/>
<line class="ax" x1="575" y1="99" x2="575" y2="135"/>
<rect class="fb" x="420" y="135" width="100" height="36" rx="5"/>
<rect class="cm" x="420" y="135" width="100" height="36" rx="5"/>
<text class="t tc" x="470" y="158">python train.py</text>
<rect class="fb" x="540" y="135" width="60" height="36" rx="5"/>
<rect class="cm" x="540" y="135" width="60" height="36" rx="5"/>
<text class="t tc" x="570" y="158">ls</text>
<text class="ts" x="25" y="130">Locally the chain is just</text>
<text class="ts" x="25" y="146">terminal → TTY → shell.</text>
<text class="ts" x="25" y="170">Over SSH the TTY lives on the server.</text>
</svg>
<figcaption>Figure 1. What sits between your keyboard and a running program. The shell starts each command as a child process connected to the same TTY. If the network drops, sshd closes the TTY and the shell and its children get a hang-up signal, which is why [[tmux and Long-Running Jobs]] exists.</figcaption>
</figure>

You can see these pieces from the prompt:

```bash
tty              # which TTY this shell is attached to, e.g. /dev/pts/3
echo "$SHELL"    # your login shell, e.g. /bin/bash
echo "$0"        # the shell you are actually running now (bash, -bash or zsh)
```

A leading dash, as in `-bash`, means a *login shell*, the first shell of a session. That distinction decides which startup file is read (see the section on startup files below).

## The prompt and the anatomy of a command

A typical Ubuntu prompt looks like `alice@gpu01:~/projects/mil$`. It shows the user (`alice`), the host (`gpu01`), the current directory (`~/projects/mil`, where `~` means your home directory) and a `$` that becomes `#` when you are root, the administrator. Reading it before you press Enter avoids the classic mistake of running a command on your laptop that you meant for the server, or the reverse.

A command line has a fixed grammar:

```bash
ls -l -h --sort=time /data/runs
# ls            the program
# -l -h         two short options
# --sort=time   a long option with its value
# /data/runs    the argument
```

- The first word is the **program** (or a shell builtin, see below).
- **Options** (also called flags) change what it does. Short options are one dash and one letter and can be bundled: `ls -l -h -a` is the same as `ls -lha`. Long options have two dashes and a word: `--human-readable`. Some take a value: `--sort=time`, or `-n 20` for `head`.
- **Arguments** are what the program works on, usually files.
- A lone `--` means "end of options". `rm -- -weird-name` removes a file whose name starts with a dash instead of reading it as an option.

Options are a convention, not a law: each program parses its own. That is why `tar xzf archive.tgz` works without a dash and `find . -name x` uses single-dash long words. When in doubt, ask the program.

## Getting help without leaving the terminal

```bash
man ls            # the manual page; scroll with space and b, search with /word, quit with q
ls --help         # a shorter summary printed by most GNU programs
man -k partition  # search all manual page titles for a keyword (same as apropos)
type cd           # is it a program, an alias, a function or a shell builtin?
help cd           # documentation for bash builtins such as cd, export, history
tldr tar          # optional extra: community examples for common tasks
```

`type` matters more than it looks. `cd` cannot be a separate program, because a child process cannot change the working directory of its parent, so it is built into the shell, and `man cd` finds nothing useful on many systems; `help cd` does. Manual pages have numbered sections: section 1 is commands, 5 is file formats, and `man 5 crontab` gives the file format rather than the command. `tldr` is not installed by default; it is a quick way to get the three examples you actually need.

## The Linux directory layout

Linux has no drive letters. Every file on every disk, and many things that are not files on disk at all, live in one tree that starts at `/` (the *root* directory). The top level has a standard layout, worth knowing because error messages and install instructions assume you do. The most useful directories are listed here.

| Directory | What lives there |
|---|---|
| `/home/alice` | your home directory, also written `~`; your code, configs and dotfiles |
| `/etc` | system configuration as text files (for example `/etc/hosts`, `/etc/ssh/sshd_config`) |
| `/usr/bin`, `/usr/lib` | installed programs and libraries; `/usr/local` for software built by the admin |
| `/opt` | large third-party packages; often where conda or vendor tools are installed |
| `/var/log` | system logs |
| `/tmp` | scratch space for everyone, often cleared at reboot |
| `/dev` | devices as files: disks (`/dev/nvme0n1`), GPUs (`/dev/nvidia0`), `/dev/null` |
| `/dev/shm` | shared memory in RAM; PyTorch data loader workers pass tensors through it |
| `/proc`, `/sys` | windows into the running kernel, generated on the fly, not stored on disk |
| `/mnt`, `/media` | where extra disks and network shares are often attached |

`/proc` deserves a look. Nothing in it is stored anywhere: when you read a file there, the kernel writes the answer at that moment.

```bash
head -5 /proc/meminfo     # memory totals, the source for free and top
grep -c processor /proc/cpuinfo   # number of logical CPU cores
ls /proc/self/            # information about the process reading it (here: ls itself)
```

### Mounts

A disk joins the tree by being *mounted* on a directory. On a GPU server the tree usually combines a small system disk, a fast local NVMe drive for scratch data, and a network file system (NFS or similar) for home directories that every server in the lab shares.

```bash
df -h            # each mounted file system, its size, used and free space, and mount point
findmnt          # the mounts as a tree, with their type (ext4, xfs, nfs, tmpfs ...)
lsblk            # the physical disks and their partitions
df -h .          # which disk the current directory is on
```

This is practical knowledge. Reading a million small image files from an NFS home directory can starve the GPU, because every file open is a round trip over the network; copying the dataset once to the local NVMe disk (often mounted somewhere like `/scratch` or `/mnt/nvme`, ask your admin) can make an epoch several times faster. [[Monitoring GPUs]] shows how to recognize a job that is waiting for its data.

Even on a local disk, the cost of a file is paid per file, not per byte. Figure 2 shows how lopsided real file trees are and what that costs.

<figure class="nb-fig">
<img src="/assets/img/notebook/shell-filesystem-file-sizes.png" alt="Three panels. a: histogram of file sizes on a log scale for the 5,792 files of a CPython checkout, peaking just above 4 KiB, with a dashed line at the 4 KiB block size; median 4.7 KiB, 47% of files under 4 KiB. b: cumulative share of files and of bytes against file size; the curve for files rises far to the left of the curve for bytes, so the smallest half of the files hold 3.0% of the bytes; apparent size 130 MB, 144 MB when every file is rounded up to whole 4 KiB blocks. c: read and write throughput on a log scale for 64 MiB of data split into files of 1 KiB to 64 MiB; reading rises from 48 MiB/s for 65,536 files of 1 KiB to about 7,700 to 9,800 MiB/s for files of 1 MiB and more, writing from 14 MiB/s to about 1,050 MiB/s." loading="lazy">
<figcaption>Figure 2. File sizes, and what small files cost. (a) The 5,792 files of the CPython source tree: most are tiny, with a median of 4.7 KiB. (b) The smallest half hold only 3% of the bytes, the largest 1% hold 26%. (c) Reading the same 64 MiB as files of different sizes: 48 MiB/s in 1 KiB files, 7,700 MiB/s or more in files of at least 1 MiB. Opening and closing each file is the cost. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: the CPython source tree (github.com/python/cpython, PSF licence), commit c76d734c1d of 5 December 2026. Figure drawn for this notebook (file sizes computed; panel c measured on a server CPU).</span></figcaption>
</figure>

## Paths

Every process has a *current working directory*. A path that starts with `/` is **absolute** and means the same file wherever you are. Any other path is **relative** to the current directory.

```bash
pwd                      # print the working directory, e.g. /home/alice/projects/mil
cd /data/datasets        # absolute path
cd ../runs               # relative: .. is the parent directory, . is this one
cd ~                     # home; plain cd does the same
cd -                     # back to the previous directory (great for toggling between two)
ls ~/projects/mil/configs   # ~ expands to /home/alice before ls runs
```

Scripts that use relative paths depend on where they are started from. `python train.py --data data/train` works in the project root and fails from anywhere else; use absolute paths in configs and job scripts, or build paths from the script's own location.

## Listing files with ls

```bash
ls -la ~/projects/mil
```

```text
total 28
drwxr-xr-x  4 alice alice 4096 Dec  6 10:15 .
drwxr-xr-x 12 alice alice 4096 Dec  1 09:03 ..
drwxr-xr-x  8 alice alice 4096 Dec  6 10:15 .git
-rw-r--r--  1 alice alice  418 Dec  6 10:12 .gitignore
drwxr-xr-x  2 alice alice 4096 Dec  5 18:40 configs
lrwxrwxrwx  1 alice alice   29 Dec  6 10:15 data -> /mnt/shared/datasets/imagenet
-rw-r--r--  1 alice alice 7311 Dec  6 10:11 train.py
```

`-l` gives the long format, `-a` includes hidden files (names starting with a dot). Each line reads, from left to right:

1. The type (`d` directory, `-` regular file, `l` symbolic link) and nine permission bits `rwxr-xr-x` for owner, group and others ([[Users, Permissions and Scripts]] decodes them).
2. The number of hard links, rarely important.
3. Owner and group.
4. Size in bytes (`ls -lh` prints `7.2K`; for a directory this is the size of its listing, not of its contents; use `du -sh dir` for that).
5. Last modification time, then the name.

Useful variants: `ls -lt` sorts newest first (which checkpoint was written last?), `ls -ltr` puts the newest at the bottom where you see it, `ls -lS` sorts by size.

### Symbolic links

The line `data -> /mnt/shared/datasets/imagenet` is a **symbolic link**: a tiny file that holds a path. Programs that open `data/train/img_0001.jpg` are sent to the real location. This is the standard way to keep a large shared dataset in one place and still have `data/` inside each project:

```bash
ln -s /mnt/shared/datasets/imagenet data   # create link "data" pointing to the dataset (target first, link name second)
readlink -f data                       # where it really points
```

Deleting the link (`rm data`, no trailing slash) removes only the link, not the dataset. With the slash, `rm -r data/` goes through the link and deletes the files of the dataset itself.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"tasks":[{"prompt":"Print the directory you are in.","hint":"pwd (print working directory)","check":{"type":"command_matches","regex":"^\\s*pwd\\s*$"}},{"prompt":"List everything in your home directory, hidden files included, in long format.","hint":"ls -la","check":[{"type":"command_matches","regex":"^\\s*ls\\s+(-la|-al|-l\\s+-a|-a\\s+-l)\\b"},{"type":"output_contains","text":".bashrc"}]},{"prompt":"Go into the vit project, which is inside projects.","hint":"cd projects/vit (Tab completes names)","check":{"type":"cwd","path":"~/projects/vit"}},{"prompt":"Your home directory has a link called data. Find out where it points.","hint":"ls -l ~/data or readlink ~/data","check":{"type":"output_contains","text":"/mnt/shared/datasets/cifar10"}},{"prompt":"In the vit project, create runs/exp1 with one command (runs does not exist yet).","hint":"mkdir -p runs/exp1 (-p creates the missing parent too)","check":{"type":"exists","path":"~/projects/vit/runs/exp1","kind":"dir"}},{"prompt":"Find every .py file under your home directory.","hint":"find ~ -name \"*.py\" (quote the pattern so the shell does not expand it)","check":[{"type":"command_matches","regex":"^\\s*find\\b"},{"type":"output_contains","text":"train.py"}]}]}'></div>
<figcaption>Try it: a practice shell on a simulated machine, with nothing real behind it. Work through the tasks, or type help to see the commands. Up/Down recall earlier lines and Tab completes names.</figcaption>
</figure>

## Creating, copying, moving and deleting

```bash
mkdir -p runs/2026-12-06/seed0   # create a directory and any missing parents; no error if it exists
cp config.yaml runs/2026-12-06/  # copy a file into a directory
cp -r configs/ backup_configs/   # copy a directory recursively
mv old_name.py new_name.py       # rename (or move) a file; overwrites the target without asking
rm notes.txt                     # delete a file
rm -r old_run/                   # delete a directory and everything inside it
```

**There is no trash can.** `rm` unlinks the file at once, and on a shared server nobody can bring it back unless there are backups (home directories on NFS sometimes have snapshots; scratch disks almost never do). `rm -rf` adds "force": no questions, no errors for missing files. The dangerous pattern is a variable, or a pattern such as `*` (called a glob, explained [below](#globbing)), that expands to something you did not expect, such as `rm -rf "$OUTDIR"/*` when `OUTDIR` happens to be empty, which becomes `rm -rf /*`. (GNU `rm` refuses a bare `/`, but here the glob has already turned `/*` into `/bin`, `/home` and the rest.) Safe habits:

- Run `ls` with the exact same arguments first, then press the up arrow and replace `ls` with `rm`.
- Use `rm -i` (ask for each file) or `rm -I` (ask once if more than three files) when deleting by pattern.
- Never put `rm -rf` with an unchecked variable in a script; [[Users, Permissions and Scripts]] shows `set -u` and the `"${OUTDIR:?}"` guard.
- `mv` and `cp` overwrite silently too; `-i` makes them ask, `-n` makes them never overwrite.

## Finding files

`find` walks a directory tree and tests every entry against conditions:

```bash
find . -name '*.py'                       # all Python files below here (quote the pattern!)
find ~/runs -name '*.ckpt' -size +1G      # checkpoints larger than 1 GiB
find ~/runs -name '*.ckpt' -mtime +30     # checkpoints last modified more than 30 days ago
find . -maxdepth 2 -type d -name 'wandb'  # directories only, at most two levels deep
find . -name '*.pyc' -delete              # delete matches (destructive: run without -delete first)
find /data/crops -type f -name '*.png' -exec du -ch {} + # run a command on all matches at once
```

In the last command, `-exec` runs another program on the files that `find` found. `{}` marks where their names go, and `+` puts as many names as possible into one call. The program here is `du -ch`, which prints the size of each file and a total (`-c`) in readable units (`-h`).

The quotes around `'*.py'` matter: without them the shell would expand `*.py` to the Python files in the current directory before `find` ever sees the pattern (the next section explains why). Order matters too: `find` evaluates left to right, so put `-delete` last. If you want something faster and friendlier, `fd` (optional, packaged as `fd-find` on Ubuntu, where the command is `fdfind`) respects `.gitignore` and uses regular expressions by default. `locate name` searches a prebuilt index and is instant but may be out of date.

## What the shell does to your line before running it

When you press Enter, bash does not hand your text to the program as it is. It first rewrites the line, in this order:

1. It expands brace patterns: `seed{0,1}` becomes `seed0 seed1`.
2. It replaces `~`, variables such as `$HOME`, and command substitutions. A command substitution such as `$(date)` runs the command in the parentheses and puts its output in the line.
3. It splits the values that came from variables and substitutions into words, at the spaces.
4. It expands globs, which are patterns such as `*.py`, into the names of the matching files.
5. It removes the quotes.

Only then does it start the program, with the final list of words as its arguments.

For example, take a directory that holds `a.py` and `b.py`, and a variable `d` with the value `out`. You type `cp *.py "$d"`. Step 2 turns `"$d"` into `"out"`, step 4 turns `*.py` into `a.py b.py`, and step 5 removes the quotes. So `cp` starts with three arguments, `a.py`, `b.py` and `out`. It never sees the `*` or the `$`.

Most surprises in the shell come from this rewriting. To preview it, put `echo` in front of the line: `echo cp *.py "$d"` prints `cp a.py b.py out` and copies nothing.

### Globbing

```bash
echo *.py             # every name in this directory ending in .py
echo seed?.log        # ? matches exactly one character: seed0.log ... seed9.log
echo run_[0-3].txt    # [ ] matches one character from a set or range
echo ckpt_{best,last}.pt   # brace expansion: ckpt_best.pt ckpt_last.pt (whether or not they exist)
echo seed{0..4}       # seed0 seed1 seed2 seed3 seed4
```

The program never sees the `*`: `rm *.log` receives a list of file names. Three consequences:

- `*` does not match names that start with a dot, so `rm *` leaves `.env` and `.git` alone (a good default).
- If nothing matches, bash passes the pattern unchanged, so `ls *.xyz` complains that a file literally named `*.xyz` does not exist. (zsh reports "no matches found" instead.)
- In bash, `**` matches across directories only after `shopt -s globstar`; zsh has this on by default.

Brace expansion is different from globbing: it generates words even if no such files exist, which makes it handy for creating things, as in `mkdir -p runs/seed{0..4}`.

### Quoting, and why spaces in names hurt

Bash splits your line into words at spaces, and splits the value of an unquoted variable the same way (zsh leaves the value whole). A file named `my run.log` is therefore two arguments, `my` and `run.log`, unless you quote it. Names that come from a glob are safe, because globs are expanded after the splitting: `rm *.log` passes `my run.log` as one argument.

```bash
f="my run.log"
rm $f          # WRONG: tries to delete "my" and "run.log"
rm "$f"        # right: one argument, the whole name
echo '$HOME'   # single quotes: everything literal, prints $HOME
echo "$HOME"   # double quotes: variables and $(...) expand, spaces are kept
echo "it\"s"   # backslash escapes one character
```

The rule of thumb: **put double quotes around every variable** (`"$f"`, `"$@"`), and use single quotes for patterns and programs that contain `$` or `*` meant for another tool (`awk '{print $3}'`, `find -name '*.py'`). The best fix is upstream: never create names with spaces, parentheses or other shell characters. Use `seed0_lr3e-4.log`, not `seed 0 (lr=3e-4).log`.

## How the shell finds a program

`PATH` is an *environment variable*, a named piece of text that the shell keeps and passes on to the programs it starts ([[Users, Permissions and Scripts]]). It holds a list of directories, separated by colons.

When you type `python`, the shell first looks for a builtin, an alias or a function with that name. If there is none, it searches the directories in `PATH`, in order, and runs the first executable file called `python` it finds.

```bash
echo "$PATH"        # e.g. /home/alice/.local/bin:/usr/local/bin:/usr/bin:/bin
which python        # the first python on PATH
type -a python      # every python on PATH, in search order, plus aliases
command -v nvcc     # prints the path if nvcc exists, nothing if not (good in scripts)
```

The order matters. Activating a conda environment or a virtual environment works by putting that environment's `bin` directory at the *front* of `PATH`, so its `python` and `pip` win ([[CUDA, Drivers and Python Environments]]). When `pip install` puts a package somewhere and `python` cannot import it, `which python` and `which pip` usually point to two different places. To add your own tools:

```bash
mkdir -p ~/.local/bin
export PATH="$HOME/.local/bin:$PATH"   # prepend; put this line in ~/.bashrc to keep it
```

The second line sets `PATH` to your directory, a colon, and then the old value `$PATH`, so your directory is searched first. `export` makes the new value reach the programs that this shell starts.

The current directory is not on `PATH` (on purpose: a malicious file named `ls` in a shared directory would otherwise run as you). That is why you start a script in the current directory with `./run.sh`. After installing a new program into a directory already searched, bash may still remember the old location; `hash -r` clears that memory.

## Startup files

Files whose names start with a dot (dotfiles) in your home directory configure your tools. Bash reads two kinds of startup files, and which one runs depends on the kind of shell:

- A **login shell** (the first shell after SSH login and, by default, the shell in every new tmux window, shown as `-bash`) reads `~/.bash_profile`, or if that does not exist `~/.bash_login`, or else `~/.profile`. Ubuntu creates `~/.profile`.
- An **interactive non-login shell** (a new terminal tab on a desktop, typing `bash`) reads `~/.bashrc`.

On Ubuntu, `~/.profile` also loads `~/.bashrc`, so in practice you put everything in `~/.bashrc`.

This stops working if you create a `~/.bash_profile` yourself. Bash then no longer reads `~/.profile`, so your `~/.bashrc` silently stops loading at login. The fix is to add one line to `~/.bash_profile`:

```bash
[ -f ~/.bashrc ] && . ~/.bashrc   # load .bashrc from login shells too
```

Read the line from left to right. `[ -f ~/.bashrc ]` tests whether the file exists. `&&` runs the next command only if the test succeeded. The single dot, which can also be written `source`, runs the file inside the current shell.

On macOS the default shell is zsh, which reads `~/.zshrc` for interactive shells.

A few lines that are worth having in `~/.bashrc`:

```bash
alias ll='ls -lh'                     # an alias is a text shortcut for a command
alias gpus='nvidia-smi'
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME=/scratch/alice/hf_cache   # keep large caches off a small home quota (example path)
```

Changes take effect in new shells; to apply them to the current one, run `source ~/.bashrc` (or `. ~/.bashrc`). `source` runs the file inside the current shell instead of in a child, which is the only way a file can change your current shell's variables.

One trap: Ubuntu's `~/.bashrc` begins with a test that stops reading the file when the shell is not interactive. A command sent over SSH, such as `ssh gpu01 nvcc --version`, therefore never reaches the lines you add at the end. Put the exports such commands need above that test, or give the full path of the program.

## History, completion and keyboard shortcuts

You will type the same long commands many times. The shell remembers them.

```bash
history | tail -20     # the last 20 commands, numbered
!!                     # repeat the last command (sudo !! reruns it as root)
!$                     # the last argument of the previous command, e.g. cd !$ after mkdir
!512                   # rerun command number 512 from history
```

In the first line, the vertical bar passes the output of `history` to `tail`, which keeps only the last 20 lines ([[Pipes and Text Processing]]).

**Ctrl-R** is the single most useful shortcut: press it, type any fragment (`torchrun`), and bash shows the latest matching command; press Ctrl-R again for older matches, Enter to run, or an arrow key to edit first. History is saved to `~/.bash_history` when the shell exits. Ubuntu's default `~/.bashrc` sets `HISTCONTROL=ignoreboth`, which also means a command that starts with a space is not saved, a simple way to keep a token you pasted out of the history file.

**Tab** completes command names, file names and, for many programs, options and subcommands (`git chec` then Tab gives `git checkout`). Press Tab twice to list all completions. Typing a few letters and Tab is faster than typing and avoids typos in long checkpoint names.

The line-editing shortcuts come from Emacs and work in bash, zsh, the Python prompt and many other programs. The most useful ones are listed here.

| Keys | Effect |
|---|---|
| Ctrl-A / Ctrl-E | jump to the start / end of the line |
| Alt-B / Alt-F | move one word back / forward |
| Ctrl-W | delete the word before the cursor |
| Ctrl-U / Ctrl-K | cut from the cursor to the start / end of the line |
| Ctrl-Y | paste what you last cut |
| Alt-. | insert the last argument of the previous command (press again for older ones) |
| Ctrl-L | clear the screen (keeps the current line) |
| Ctrl-C | interrupt the running program, or abandon the current line |
| Ctrl-D | end of input; on an empty prompt, exit the shell |
| Ctrl-S / Ctrl-Q | freeze / unfreeze terminal output (if the screen seems hung, try Ctrl-Q) |

On macOS terminals the Alt shortcuts need "Use Option as Meta key" switched on in the terminal's settings. In zsh, Ctrl-U cuts the whole line.

## Cheat sheet

The commands from this note that you will use every day.

| Command | Meaning |
|---|---|
| `pwd` | print the current directory |
| `cd dir`, `cd ..`, `cd -`, `cd` | change directory; parent; previous; home |
| `ls -lah` | list everything, long format, human-readable sizes |
| `ls -ltr` | list by modification time, newest last |
| `mkdir -p a/b/c` | create nested directories |
| `cp -r src dst` | copy a directory recursively |
| `mv a b` | rename or move (overwrites silently) |
| `rm -r dir` | delete a directory tree for good (check with `ls` first) |
| `ln -s target name` | create a symbolic link |
| `find . -name '*.pt' -size +1G` | find files by name and size |
| `df -h`, `findmnt` | mounted disks and free space |
| `man cmd`, `cmd --help`, `help builtin` | documentation |
| `type -a cmd`, `which cmd` | what runs when you type `cmd` |
| `echo "$PATH"` | the program search path |
| `source ~/.bashrc` | reload your shell configuration |
| Ctrl-R | search command history |
| Tab, Tab Tab | complete, list completions |
| `echo *.log` | preview what a glob expands to |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">What single command lists the `.ckpt` files under `~/runs` that are larger than 1 GiB and were last modified more than 30 days ago?</summary>

`find ~/runs -name '*.ckpt' -size +1G -mtime +30`. The tests are combined with "and", and the quotes stop the shell from expanding `*.ckpt` before `find` sees it.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With `f="my run.log"`, what does `rm $f` try to delete, and how do you fix it?</summary>

Two files, `my` and `run.log`: after expanding `$f`, bash splits the result into words at the space. Write `rm "$f"`, and put double quotes around every variable (see [Quoting](#quoting-and-why-spaces-in-names-hurt)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`pip install` reports success, but `python -c 'import foo'` then fails with "No module named foo". What do you check first?</summary>

Whether `pip` and `python` are from the same place: `which python` and `which pip` (or `type -a python`). They usually point to two different environments, because a different `bin` directory comes first on `PATH` for each (see [PATH](#how-the-shell-finds-a-program)). `python -m pip install foo` installs for exactly the `python` you run.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You created a `~/.bash_profile` to set one variable, and since then the aliases in your `~/.bashrc` are missing whenever you log in over SSH. Why?</summary>

A login shell reads `~/.bash_profile` if it exists and then no longer reads `~/.profile`, which on Ubuntu is the file that loads `~/.bashrc`. Add `[ -f ~/.bashrc ] && . ~/.bashrc` to `~/.bash_profile`.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is `cd` built into the shell instead of being a program like `ls`, and why must you `source ~/.bashrc` rather than run it as `bash ~/.bashrc`?</summary>

Both come from the same rule: a child process gets a copy of its parent's working directory and variables and cannot change the parent's. A separate `cd` program would change only its own directory and then exit; running `bash ~/.bashrc` sets everything in a child shell that exits at once, while `source` runs the file inside the current shell.

</details>

## Learn more

- [The Missing Semester of Your CS Education (MIT)](https://missing.csail.mit.edu/): the lecture "Course Overview + Introduction to the Shell" (2026) and, from the 2020 edition, ["Shell Tools and Scripting"](https://missing.csail.mit.edu/2020/shell-tools/); short and practical, with exercises.
- [William Shotts, The Linux Command Line](https://linuxcommand.org/tlcl.php): a free book; Part 1 ("Learning the Shell") covers navigation, the file tree, expansion and quoting in depth.
- `man bash`: long, but the sections EXPANSION and QUOTING are the definitive reference for everything in "What the shell does to your line".
- `man hier`: the standard meaning of each top-level directory on your own system.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** File sizes in a real source tree, and what small files cost.

(a) Every file in a checkout of the CPython repository (5,792 files; the 35 empty ones are not drawn): the sizes span six orders of magnitude, with a median of 4.7 KiB.

(b) The same files sorted by size: the smallest half hold only 3.0% of the bytes, and the largest 1% hold 26%. Because each file occupies whole 4 KiB blocks, the 130 MB that <code>ls -l</code> adds up take 144 MB of whole blocks; <code>du</code> counts blocks, so it reports more than the sizes add up to.

(c) Writing and reading back 64 MiB as files of one size, measured on a server's local file system with the data in the page cache. As 65,536 files of 1 KiB, reading runs at 48 MiB/s; as files of 1 MiB or more, at 7,700 to 9,800 MiB/s, 160 to 200 times faster for the same bytes. Opening, closing and looking up each file is the cost, and on a network file system every one of those steps is a round trip, which is why datasets of millions of small files are packed into a few large shards.

</div>
