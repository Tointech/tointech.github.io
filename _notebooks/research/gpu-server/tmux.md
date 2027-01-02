---
title: tmux and Long-Running Jobs
updated: 2027-01-02
order: 2
tags: [gpu-server, tmux]
aliases: [tmux, screen, Long-Running Jobs]
---
> **Why it matters.** You start a training run over SSH, close the laptop, and the next morning the run is gone: it stopped when the connection dropped. Terminals on Linux are designed to work this way. tmux is a program that avoids it. It runs your shells inside a background process on the remote machine, and that process keeps running whether you are connected or not. It also shows several terminals in one window, lets you search the output that has scrolled off the screen, and keeps the terminals of each project together, so that you find them as you left them when you log in again.

**Builds on:** [[SSH and Remote Servers]] · [[Processes and Resources]] · [[Pipes and Text Processing]]<br>**Leads to:** [[Monitoring GPUs]] · [[Job Schedulers and Slurm]] · [[Vim]]
{: .nb-path}

## Why your job dies when the connection drops

Start with what happens on the server when you log in (see [[Processes and Resources]] for processes and signals in general):

1. `sshd` accepts your connection and creates a **pseudo-terminal** (pty): two connected devices inside the kernel, which together behave like a real screen and keyboard. One end is held by `sshd`, which passes the bytes to and from your laptop. The other end becomes the terminal of your login shell.
2. Your login shell, say bash, is started as a child of `sshd`. It is the *controlling process* of that terminal, which means that the kernel informs it when the terminal goes away.
3. When you type `python train.py`, bash starts python as **its** child, attached to the same terminal. Python's `print` writes to that terminal.

Now the Wi-Fi drops or you close the laptop:

1. `sshd` notices that the connection is gone and closes its end of the pty.
2. The kernel sends the signal **SIGHUP** (hang-up) to the terminal's controlling process, bash. The name comes from the dial-up modems of the 1970s, where a lost connection meant that the line "hung up".
3. Bash sends SIGHUP to every job it started.
4. The default action of SIGHUP is to terminate the process, so your training run is killed. No exception is raised, nothing is logged, and no checkpoint is written.

Even a process that ignored SIGHUP would be in trouble: its terminal no longer exists, so its next write to stdout fails.

So there are two separate problems: the process must not receive (or must ignore) the hang-up, and its output must go somewhere that still exists. `nohup` ([below](#nohup-tmux-or-a-scheduler)) makes the process ignore the hang-up and sends its output to a file, but you cannot return to the running program. With tmux the job gets a terminal that does not close when you disconnect, so no hang-up is sent, the output has a place to go, and you can come back to it.

<figure class="nb-fig">
<svg viewBox="0 0 640 260" width="640" role="img" aria-label="Process trees: without tmux python is a child of the ssh session and dies on disconnect; with tmux python is a child of the tmux server, which survives">
<text class="tb" x="20" y="24">without tmux</text>
<rect class="fm" x="20" y="40" width="120" height="34" rx="5"/><rect class="cm" x="20" y="40" width="120" height="34" rx="5"/>
<text class="t tc" x="80" y="62">sshd (session)</text>
<rect class="fm" x="20" y="104" width="120" height="34" rx="5"/><rect class="cm" x="20" y="104" width="120" height="34" rx="5"/>
<text class="t tc" x="80" y="126">bash</text>
<rect class="fm" x="20" y="168" width="120" height="34" rx="5"/><rect class="c2 thick" x="20" y="168" width="120" height="34" rx="5"/>
<text class="t tc" x="80" y="190">python train.py</text>
<line class="ax" x1="80" y1="74" x2="80" y2="104"/><line class="ax" x1="80" y1="138" x2="80" y2="168"/>
<text class="ts" x="150" y="92">connection drops:</text>
<text class="ts" x="150" y="108">SIGHUP to bash,</text>
<text class="ts" x="150" y="124">bash forwards it</text>
<text class="ts" x="150" y="190">killed</text>
<text class="ts" x="20" y="232">the job lives inside the SSH session</text>
<line class="cm dash" x1="290" y1="14" x2="290" y2="246"/>
<text class="tb" x="310" y="24">with tmux</text>
<rect class="fm" x="310" y="40" width="120" height="34" rx="5"/><rect class="cm" x="310" y="40" width="120" height="34" rx="5"/>
<text class="t tc" x="370" y="62">sshd (session)</text>
<rect class="fm" x="310" y="104" width="120" height="34" rx="5"/><rect class="cm" x="310" y="104" width="120" height="34" rx="5"/>
<text class="t tc" x="370" y="126">bash</text>
<rect class="fm" x="310" y="168" width="120" height="34" rx="5"/><rect class="cm dash" x="310" y="168" width="120" height="34" rx="5"/>
<text class="t tc" x="370" y="190">tmux client</text>
<line class="ax" x1="370" y1="74" x2="370" y2="104"/><line class="ax" x1="370" y1="138" x2="370" y2="168"/>
<rect class="fm" x="490" y="40" width="130" height="34" rx="5"/><rect class="c3" x="490" y="40" width="130" height="34" rx="5"/>
<text class="t tc" x="555" y="62">tmux server</text>
<rect class="fm" x="490" y="104" width="130" height="34" rx="5"/><rect class="c3" x="490" y="104" width="130" height="34" rx="5"/>
<text class="t tc" x="555" y="126">bash (in a pane)</text>
<rect class="fm" x="490" y="168" width="130" height="34" rx="5"/><rect class="c3 thick" x="490" y="168" width="130" height="34" rx="5"/>
<text class="t tc" x="555" y="190">python train.py</text>
<line class="ax" x1="555" y1="74" x2="555" y2="104"/><line class="ax" x1="555" y1="138" x2="555" y2="168"/>
<line class="c1 dash" x1="430" y1="185" x2="490" y2="72"/>
<text class="ts" x="436" y="112">socket</text>
<text class="ts" x="310" y="232">only the client dies on disconnect; the server,</text>
<text class="ts" x="310" y="248">its shells and the job keep running</text>
</svg>
<figcaption>Figure 1. Each solid line leads from a process down to the process it started. Left: the SSH session started bash, and bash started the training job, so the hang-up reaches the job. Right: the job runs below the tmux server, which does not depend on the SSH terminal. The SSH session only runs a tmux client (dashed box). The client talks to the server over a socket, a channel between two programs on the same machine (dashed line).</figcaption>
</figure>

## What tmux is

tmux is short for "terminal multiplexer": one terminal on your screen gives access to many. The single command `tmux` contains two programs:

- The **tmux server** runs in the background on the remote machine. When it starts, it disconnects itself from the terminal of your SSH session and belongs to no terminal at all. So when that terminal closes, the server gets no hang-up. The server creates its own pseudo-terminals and starts a shell in each one. Those shells and everything they launch are children of the server.
- A **tmux client** is what runs in your SSH terminal when you type `tmux`. It draws what the server sends and passes your key presses back. The two find each other through a socket file in the directory `/tmp/tmux-<your uid>/`, where `<your uid>` is your user number, the one that `id -u` prints.

When the connection drops, only the client dies. The server, its shells and your training job do not notice. Later you log in again, start a new client, and attach it to the same server: the screen is exactly as you left it, including output printed while you were away.

The things a tmux server holds are organized in three levels:

- A **session** is a named workspace, typically one per project. You choose the name, for example `vit` for a project that trains a [[Vision Transformer|ViT]] or `paper-figs` for the figures of a paper. You attach to and detach from sessions.
- A session has **windows**, like browser tabs, listed in the status bar at the bottom. You could use one for the editor, one for training and one to watch the GPUs.
- A window is split into **panes**, several terminals visible side by side.

Figure 2 shows what this looks like in a terminal.

<figure class="nb-fig">
<img src="/assets/img/notebook/tmux-window-with-panes.png" alt="Screenshot of a terminal window running tmux. The window is split into three panes: the top half runs the Emacs editor, the bottom left pane shows an empty shell prompt, and the bottom right pane shows the start of the tmux manual page. A green status line along the bottom shows [0] and 0:emacs-26.3* on the left and the host name, time and date on the right." width="640" loading="lazy">
<figcaption>Figure 2. One tmux window split into three panes: an editor on top, a shell at the bottom left and a manual page at the bottom right, each its own terminal running under the tmux server. The status line at the bottom shows the session name in brackets ([0]), then the window list, where the asterisk marks the current window (0:emacs-26.3), and on the right the host name and time.
<span class="nb-credit">Source: the tmux project documentation, <a href="https://github.com/tmux/tmux/wiki/Getting-Started">tmux wiki: Getting Started</a>.</span></figcaption>
</figure>

`screen` is an older program built on the same idea. If a server has only screen: `screen -S name` to start, Ctrl-a then d to detach, `screen -r name` to reattach. Everything below uses tmux.

## Starting, detaching and attaching sessions

Try this now on a server. If tmux is missing, ask the admin to install it, or on your own Ubuntu machine run `sudo apt install tmux`. The loop in the second line stands in for a training run: it prints `step 1`, `step 2` and so on up to 1000, one line per second, so it runs for about 17 minutes.

```bash
tmux new -s vit          # new session named "vit"; a green status bar appears at the bottom
for i in $(seq 1000); do echo "step $i"; sleep 1; done   # a stand-in for a training run
```

Now press **Ctrl-b**, release, then press **d**. You are back in your normal shell; tmux prints `[detached (from session vit)]`. The counter is still running.

```bash
tmux ls                  # list sessions: "vit: 1 windows (created ...)"
tmux attach -t vit       # reattach; the counter has advanced
tmux new -A -s vit       # attach to "vit" if it exists, otherwise create it (handy in scripts and aliases)
tmux kill-session -t vit # end the session and everything running in it
```

Close your SSH connection while attached (or kill the terminal window), log in again, and `tmux attach -t vit`: still running. This is the main reason to use tmux.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"host":"laptop","files":{"~/.ssh/id_ed25519":"-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW\n-----END OPENSSH PRIVATE KEY-----\n","~/.ssh/id_ed25519.pub":"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIK7v2mQ9xLr4TfWb8nYc3DpHs6EaZu1gJo5NkVqRw0Ti alice@laptop\n","~/.ssh/known_hosts":"gpu01 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIHq8w1Zr2b5nQ0k9pVtY3cUe7LxJm4sFhD6oRaGiN2Bw\n"},"remote_files":{"~/.ssh/authorized_keys":"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIK7v2mQ9xLr4TfWb8nYc3DpHs6EaZu1gJo5NkVqRw0Ti alice@laptop\n"},"tasks":[{"prompt":"Log in to gpu01 and start the training directly, without tmux.","hint":"ssh gpu01, then cd projects/vit and python train.py","check":{"type":"job_running","in_tmux":false}},{"prompt":"While it runs, close the connection (as if the laptop went to sleep).","hint":"type exit while the epochs are printing","check":[{"type":"host","value":"laptop"},{"type":"job_running","value":false}]},{"prompt":"Log in again. Is your train.py still running?","hint":"ssh gpu01, then ps aux | grep train.py (only bob jobs are left)","check":[{"type":"host","value":"gpu01"},{"type":"command_matches","regex":"^\\s*ps\\b"}]},{"prompt":"Start a tmux session named train and run the training inside it.","hint":"tmux new -s train, then cd projects/vit and python train.py","check":[{"type":"tmux","name":"train"},{"type":"job_running","in_tmux":true}]},{"prompt":"Detach with Ctrl-b then d, and list the sessions.","hint":"press Ctrl-b, release, press d; then tmux ls","check":[{"type":"tmux","name":"train","attached":false},{"type":"command_matches","regex":"^\\s*tmux\\s+(ls|list-sessions)\\s*$"}]},{"prompt":"Log out of gpu01, log back in and reattach: the training kept going.","hint":"exit, ssh gpu01, then tmux attach -t train","check":[{"type":"tmux","name":"train","attached":true},{"type":"command_matches","regex":"^\\s*tmux\\s+(a|at|attach|attach-session)\\b"}]}]}'></div>
<figcaption>Try it: a simulated laptop and GPU server. The key is already installed, so ssh gpu01 logs straight in. See a job die with the connection, then survive it inside tmux. A new epoch line appears every few seconds; Ctrl-C stops the job.</figcaption>
</figure>

## The prefix key and the commands you need

All tmux keyboard commands start with the **prefix**, Ctrl-b by default: press Ctrl-b, release both keys, then press the command key. The prefix exists so tmux can share the keyboard with the programs inside it; any key you press without it goes to the program in the active pane, the one your cursor is in.

Windows:

- `Ctrl-b c`: create a new window.
- `Ctrl-b n` and `Ctrl-b p`: next and previous window; `Ctrl-b 0` to `Ctrl-b 9` jump to a window by number.
- `Ctrl-b ,`: rename the current window (name them `train`, `gpu`, `edit`).
- `Ctrl-b w`: an interactive tree of all sessions and windows; pick one with the arrows and Enter.

Panes:

- `Ctrl-b %`: split left and right. `Ctrl-b "`: split top and bottom.
- `Ctrl-b` followed by an arrow key: move to the pane in that direction.
- `Ctrl-b z`: zoom the current pane to full window and back (good for reading a long traceback, Python's error report).
- `Ctrl-b x`: kill the current pane (asks for confirmation; this kills what runs in it).

Sessions and help:

- `Ctrl-b d`: detach. `Ctrl-b s`: choose a session. `Ctrl-b $`: rename the session.
- `Ctrl-b ?`: list every key binding (press q to leave).
- `Ctrl-b :` opens a prompt for any tmux command, e.g. `kill-window`, which closes the current window and everything in it.

To end a pane normally, exit its shell (`exit` or Ctrl-d). When the last pane of the last window closes, the session ends.

## Scrollback and copy mode

Your terminal's scroll bar does not work inside tmux. The terminal on your laptop only receives the current picture of the screen, which tmux draws, and not the lines that have scrolled away. tmux keeps those lines itself, in a separate history for each pane, which you browse in **copy mode**:

- `Ctrl-b [` enters copy mode. Scroll with the arrow keys, Page Up and Page Down. Press q to leave.
- tmux can use the same keys as the editor Vim ([[Vim]]) here, if you set this in the [config file below](#a-minimal-tmuxconf). Then `/` searches forward and `?` backward, `n` repeats; `g` and `G` jump to the top and bottom of the history. Space starts a selection, and Enter copies it. The copy is stored inside tmux, not in your laptop's clipboard, and `Ctrl-b ]` pastes it into a pane.

Search is the most useful part: among thousands of lines of training output you can jump to a `Traceback` or a `nan` (a loss that is no longer a number). tmux also has a mouse mode, turned on by the first line of the config file below. With it, the scroll wheel enters copy mode directly. To select text with the mouse for your laptop's clipboard while mouse mode is on, hold Shift while dragging (on macOS iTerm2, hold Option).

By default a pane remembers only 2,000 lines; the config file below raises this to 50,000. To save a pane's history to a file:

```bash
tmux capture-pane -p -S -50000 > pane-history.txt   # -p: print to stdout, -S -50000: start 50000 lines back
```

## A minimal ~/.tmux.conf

tmux reads `~/.tmux.conf` when the server starts. This small configuration changes the defaults that get in the way most: no mouse, a short history and a slow Esc key.

```bash
# ~/.tmux.conf
set -g mouse on                  # scroll with the wheel, click to select panes, drag borders to resize
set -g history-limit 50000       # scrollback lines per pane (default 2000)
set -g base-index 1              # number windows from 1, matching the keyboard row
setw -g pane-base-index 1        # the same for panes
setw -g mode-keys vi             # vi keys in copy mode (/ to search, Space and Enter to copy)
set -s escape-time 10            # wait only 10 ms after Esc; before tmux 3.5 the default was 500 ms, which makes Vim feel laggy
bind '"' split-window -v -c "#{pane_current_path}"   # new panes open in the current directory
bind % split-window -h -c "#{pane_current_path}"
bind r source-file ~/.tmux.conf \; display "config reloaded"   # Ctrl-b r reloads this file
```

How to read the commands in this file:

- `set -g` sets an option for all sessions, `setw -g` for all windows, and `set -s` for the server as a whole.
- `bind` decides what a key does after the prefix. The two `split-window` lines keep the usual keys and add `-c`, the directory in which the new pane starts. `-v` puts the new pane below the current one, and `-h` puts it to the right. tmux replaces `#{pane_current_path}` by the directory you are in.
- `escape-time` is needed because special keys such as the arrows are sent as an Esc followed by more characters. After an Esc, tmux therefore waits a moment to see whether more characters follow. In Vim you press the Esc key itself all the time, and each time you would feel this wait.
- In the last line, `source-file` reads the file again, `\;` separates two tmux commands, and `display` shows a short message in the status bar.

After editing, reload it inside a running server with `Ctrl-b :` then `source-file ~/.tmux.conf` (or `Ctrl-b r` once the binding exists). Some people move the prefix to Ctrl-a (`set -g prefix C-a`, `unbind C-b`, `bind C-a send-prefix`); it is a matter of taste.

If you run tmux on your laptop *and* on the server, one tmux runs inside the other. The outer one, on your laptop, takes every Ctrl-b. Press Ctrl-b twice to pass the prefix on to the inner one, on the server.

## Logging output with tee

tmux keeps your job alive, but a pane's scrollback is not a log: it is lost when the pane closes and has a size limit. Always write the output of a real run to a file as well. `tee` copies its input both to the screen and to a file:

```bash
mkdir -p logs
python -u train.py --config configs/vit.yaml 2>&1 | tee -a logs/vit-$(date +%Y%m%d-%H%M).log
```

Read it piece by piece:

- `2>&1` sends error output (stderr, where Python writes tracebacks and many libraries write warnings) into the same stream as normal output, so the crash message also lands in the log. See [[Pipes and Text Processing]] for file descriptors and redirection.
- `tee -a` appends to the file and still prints to the pane, so you can watch live.
- `-u` makes Python unbuffered. When stdout is a pipe instead of a terminal, Python collects output in a buffer in memory (8 KiB, and 128 KiB since Python 3.14) and writes it only when the buffer is full. Take a run that prints one line of 80 characters every 10 seconds. 8 KiB are 8,192 characters, which is about 102 such lines, so the log would show nothing new for about 17 minutes. If the process is killed in that time, the lines still in the buffer are lost. Setting `export PYTHONUNBUFFERED=1` does the same.
- `$(date ...)` puts the current date and time in the file name, for example `vit-20270102-0930.log`, so that each run gets its own file.

From another pane or another login you can now follow the run with `tail -f logs/vit-*.log`, and you can search it with grep long after the session is gone. Many training programs also record metrics such as the loss in a separate file or in a tracker, a tool that collects and plots the results of many runs. The error message of a crash is in the text log, so keep both.

A script can also start a job in a new session without attaching to it. First create the session, then let tmux type the command into it with `send-keys`. The session here is called `run-lr3e4` because the run uses the learning rate 3e-4, and `Enter` at the end presses the Enter key:

```bash
tmux new -d -s run-lr3e4                     # -d: create detached
tmux send-keys -t run-lr3e4 'python -u train.py --lr 3e-4 2>&1 | tee -a logs/lr3e4.log' Enter
```

This is better than `tmux new -d -s name 'python train.py'`, where the window closes the moment python exits, taking the error message with it. With `send-keys` the shell stays and the traceback stays on screen.

## nohup, tmux or a scheduler?

There are three ways to make a job outlive your connection, and they solve different problems.

**nohup** starts a command with SIGHUP ignored and, if output is a terminal, redirects it to `nohup.out`:

```bash
nohup python -u train.py > logs/run.log 2>&1 &    # & runs it in the background; prints the PID
```

The job survives disconnects, but you cannot come back to it. You can read the log file and stop the job with `kill <PID>`, but you cannot press Ctrl-c or type into it, for example to use a debugger. This is enough for a command that needs no input and that you will not watch. (`disown` does a similar thing for a job you already started with `&`; see [[Processes and Resources]].)

**tmux** survives disconnects and keeps the job interactive: you can watch it, press Ctrl-c, or work in `pdb`, Python's debugger, in which you look at the variables of a stopped program. After the job ends, its shell is still there, in the same directory and with the same settings. It is the right tool on a lab GPU machine you log into directly. It does not survive a reboot of the machine, and it does not reserve anything: nothing stops someone else from starting a job on the same GPU (see [[Monitoring GPUs]] for checking first).

**A scheduler** is a program that decides which job runs on which machine of a cluster, and when. Slurm is a widely used one. You hand it your job and say what it needs, for example one GPU for 10 hours. It reserves these resources for you and then starts the job. Nobody else gets the GPU during that time. If all GPUs are busy, the job waits in a queue. The output goes to a file automatically, and you can hand in a hundred runs at once. On a shared cluster this is the only correct way. Do not train inside tmux on the login node: that machine is shared by everyone for logging in, editing and submitting jobs, and a training run would slow them all down. See [[Job Schedulers and Slurm]].

A practical rule: tmux for interactive work and runs on machines without a scheduler; the scheduler for everything on a cluster; nohup for a background command when tmux is not installed.

One caveat: some systems are configured (by the `KillUserProcesses` setting of systemd-logind, the system service that manages logins) to kill *all* of a user's processes when the last login session ends, tmux included. It is off by default on Ubuntu. If your tmux sessions vanish after logout although the machine did not reboot, ask the administrator about it.

## One session per project

Here is one way to arrange a project, with a window for each kind of work. `nvidia-smi` and `nvtop` show how busy the GPUs are and are explained in [[Monitoring GPUs]].

```bash
tmux new -A -s vit        # one session per project; -A reattaches if it already exists
# window 1 "edit":  vim or a shell in the repository
# window 2 "train": the running job, logging with tee
# window 3 "gpu":   watch -n 1 nvidia-smi   (or nvtop)
# window 4 "sh":    a free shell for git, ls, quick checks
```

Rename each window with `Ctrl-b ,` so the status bar reads `1:edit 2:train 3:gpu 4:sh`. When you log in, `tmux ls` shows your projects and `tmux attach -t vit` puts you back where you were. A shell alias in `~/.bashrc` such as `alias tv='tmux new -A -s vit'` shortens this to typing `tv`.

Clean up on shared machines. A program that you forgot in an old session keeps its GPU memory for as long as it runs, and other users cannot use that memory. Typical cases are a Python program waiting in the debugger and a Jupyter kernel, the Python process behind an open notebook. Run `tmux ls` now and then and kill the sessions you no longer need.

## Cheat sheet

These are the commands and keys used above; "C-b" means press Ctrl-b, release, then the next key.

| command or key | what it does |
|---|---|
| `tmux new -s name` | start a new named session |
| `tmux new -A -s name` | attach if it exists, otherwise create |
| `tmux ls` | list sessions |
| `tmux attach -t name` | reattach to a session |
| `tmux kill-session -t name` | end a session and all its processes |
| `C-b d` | detach (everything keeps running) |
| `C-b c`, `C-b n`, `C-b p` | new window, next window, previous window |
| `C-b ,` | rename the window |
| `C-b %`, `C-b "` | split side by side, split top and bottom |
| `C-b arrow` | move between panes |
| `C-b z` | zoom the pane in and out |
| `C-b [` | copy mode: scroll and search history, q to leave |
| `C-b w` | tree of sessions and windows |
| `C-b ?` | list all key bindings |
| `tmux capture-pane -p -S -50000 > out.txt` | save a pane's history to a file |
| `tee -a run.log` | after a pipe: show output and append it to a log |
| `tmux send-keys -t name 'cmd' Enter` | type a command into a detached session |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Your Wi-Fi dropped while you were attached to the tmux session `vit`. After logging in again, what do you type to get back to it?</summary>

`tmux ls` to see the sessions, then `tmux attach -t vit`. `tmux new -A -s vit` does both in one command: it attaches if `vit` exists and creates it otherwise.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A run started with plain `python train.py` in an SSH shell dies when the connection drops, while the same run inside tmux survives. Why?</summary>

When the connection closes, the kernel sends SIGHUP to the login shell, which passes it to every job it started, and SIGHUP terminates them by default. Inside tmux, the job is a child of the tmux server, which has no controlling terminal and never gets the hang-up; only the tmux client in the SSH session dies (see [Why your job dies when the connection drops](#why-your-job-dies-when-the-connection-drops)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You log with `python train.py 2>&1 | tee -a run.log`. The log lags minutes behind the run, and after a crash its last lines are missing. What do you change?</summary>

Add `-u` (or `export PYTHONUNBUFFERED=1`). When stdout is a pipe, Python buffers output in large chunks (8 KiB, and 128 KiB since Python 3.14), so lines reach `tee` late, and what is still in the buffer is lost when the process is killed.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In `python -u train.py 2>&1 | tee -a run.log`, what would the log lack if you left out `2>&1`?</summary>

Everything written to stderr: Python's tracebacks and most library warnings. Without `2>&1` only stdout goes through the pipe into `tee`, so the log would end without saying why the run crashed.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You started a run with `tmux new -d -s run 'python train.py'`. When you attach later, the session is gone and so is any error message. What happened, and what should you do instead?</summary>

A session started with a command closes the moment that command exits, taking its output with it. Create the session empty and type the command into its shell: `tmux new -d -s run`, then `tmux send-keys -t run 'python -u train.py 2>&1 | tee -a logs/run.log' Enter`. The shell stays, and so does the traceback.

</details>

## Learn more

- [tmux wiki: Getting Started](https://github.com/tmux/tmux/wiki/Getting-Started): the official introduction to sessions, windows, panes, copy mode and the configuration file.
- `man tmux`: the full reference; search it for "copy mode" and for any option in the config above.
- [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): the "Command-line Environment" lecture covers stopping and resuming jobs, signals, terminal multiplexers such as tmux, and dotfiles, which are configuration files like `~/.tmux.conf` whose names start with a dot.
- [The Linux Command Line (William Shotts)](https://linuxcommand.org/tlcl.php): the chapter on processes explains signals, background jobs and `kill` with examples.
