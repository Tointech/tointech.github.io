---
title: tmux and Long-Running Jobs
updated: 2027-01-01
order: 2
tags: [gpu-server, tmux]
aliases: [tmux, screen, Long-Running Jobs]
---
> **Why it matters.** You start a training run over SSH, close the laptop, and the next morning the run is gone: it died the moment the connection dropped. Unix terminals are designed to work this way. tmux fixes it by moving your shells into a server process on the remote machine that does not care whether you are connected. It also gives you several terminals in one window, scrollback you can search, and a workspace per project that is waiting for you every time you log in.

**Builds on:** [[SSH and Remote Servers]] · [[Processes and Resources]] · [[Pipes and Text Processing]]<br>**Leads to:** [[Monitoring GPUs]] · [[Job Schedulers and Slurm]] · [[Vim]]
{: .nb-path}

## Why your job dies when the connection drops

Start with what happens on the server when you log in (see [[Processes and Resources]] for processes and signals in general):

1. `sshd` accepts your connection and creates a **pseudo-terminal** (pty): a pair of kernel devices that pretend to be a physical terminal. One end is held by `sshd`, which shuttles bytes to and from your laptop. The other end becomes the terminal of your login shell.
2. Your login shell, say bash, is started as a child of `sshd`. It is the *controlling process* of that terminal.
3. When you type `python train.py`, bash starts python as **its** child, attached to the same terminal. Python's `print` writes to that terminal.

Now the Wi-Fi drops or you close the laptop:

1. `sshd` notices that the connection is gone and closes its end of the pty.
2. The kernel sends the signal **SIGHUP** (hang-up) to the terminal's controlling process, bash. The name comes from the dial-up modems of the 1970s, where a lost connection meant that the line "hung up".
3. Bash sends SIGHUP to every job it started.
4. The default action of SIGHUP is to terminate the process, so your training run is killed. No exception is raised, nothing is logged, and no checkpoint is written.

Even a process that ignored SIGHUP would be in trouble: its terminal no longer exists, so its next write to stdout fails.

So there are two separate problems: the process must not receive (or must ignore) the hang-up, and its output must go somewhere that still exists. `nohup` handles both crudely (below). tmux handles both properly.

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
<figcaption>Figure 1. Left: the training job is a grandchild of the SSH session and receives its hang-up. Right: the job is a child of the tmux server, which detached itself from any terminal; the SSH session only runs a tmux client that talks to the server over a socket.</figcaption>
</figure>

## What tmux is

tmux (terminal multiplexer) is two programs in one binary:

- The **tmux server** runs in the background on the remote machine. When it starts, it detaches itself from your SSH session (it becomes its own session leader with no controlling terminal), so no hang-up ever reaches it. The server creates its own pseudo-terminals and starts a shell in each one. Those shells and everything they launch are children of the server.
- A **tmux client** is what runs in your SSH terminal when you type `tmux`. It only draws what the server tells it and sends your keystrokes back, over a Unix socket file (under `/tmp/tmux-<your uid>/`).

When the connection drops, only the client dies. The server, its shells and your training job do not notice. Later you log in again, start a new client, and attach it to the same server: the screen is exactly as you left it, including output printed while you were away.

The things a tmux server holds are organized in three levels:

- A **session** is a named workspace, typically one per project (`vit`, `paper-figs`). You attach to and detach from sessions.
- A session has **windows**, like browser tabs, listed in the status bar at the bottom. One for the editor, one for training, one for monitoring.
- A window is split into **panes**, several terminals visible side by side.

Figure 2 shows what this looks like in a terminal.

<figure class="nb-fig">
<img src="/assets/img/notebook/tmux-window-with-panes.png" alt="Screenshot of a terminal window running tmux. The window is split into three panes: the top half runs the Emacs editor, the bottom left pane shows an empty shell prompt, and the bottom right pane shows the start of the tmux manual page. A green status line along the bottom shows [0] and 0:emacs-26.3* on the left and the host name, time and date on the right." width="640" loading="lazy">
<figcaption>Figure 2. One tmux window split into three panes: an editor on top, a shell at the bottom left and a manual page at the bottom right, each its own terminal running under the tmux server. The status line at the bottom shows the session name in brackets ([0]), then the window list, where the asterisk marks the current window (0:emacs-26.3), and on the right the host name and time.
<span class="nb-credit">Source: the tmux project documentation, <a href="https://github.com/tmux/tmux/wiki/Getting-Started">tmux wiki: Getting Started</a>.</span></figcaption>
</figure>

`screen` is an older program built on the same idea. If a server has only screen: `screen -S name` to start, Ctrl-a then d to detach, `screen -r name` to reattach. Everything below uses tmux.

## Starting, detaching and attaching sessions

Try this now on a server (install with `sudo apt install tmux` on Ubuntu if missing, or ask the admin):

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

All tmux keyboard commands start with the **prefix**, Ctrl-b by default: press Ctrl-b, release both keys, then press the command key. The prefix exists so tmux can share the keyboard with the programs inside it; without it, every key goes to the program in the active pane.

Windows:

- `Ctrl-b c`: create a new window.
- `Ctrl-b n` and `Ctrl-b p`: next and previous window; `Ctrl-b 0` to `Ctrl-b 9` jump to a window by number.
- `Ctrl-b ,`: rename the current window (name them `train`, `gpu`, `edit`).
- `Ctrl-b w`: an interactive tree of all sessions and windows; pick one with the arrows and Enter.

Panes:

- `Ctrl-b %`: split left and right. `Ctrl-b "`: split top and bottom.
- `Ctrl-b` followed by an arrow key: move to the pane in that direction.
- `Ctrl-b z`: zoom the current pane to full window and back (good for reading a long traceback).
- `Ctrl-b x`: kill the current pane (asks for confirmation; this kills what runs in it).

Sessions and help:

- `Ctrl-b d`: detach. `Ctrl-b s`: choose a session. `Ctrl-b $`: rename the session.
- `Ctrl-b ?`: list every key binding (press q to leave).
- `Ctrl-b :` opens a prompt for any tmux command, e.g. `kill-window`.

To end a pane normally, exit its shell (`exit` or Ctrl-d). When the last pane of the last window closes, the session ends.

## Scrollback and copy mode

Your terminal's scroll bar does not work inside tmux, because tmux redraws the screen itself. tmux keeps its own history per pane, which you browse in **copy mode**:

- `Ctrl-b [` enters copy mode. Scroll with the arrow keys, Page Up and Page Down. Press q to leave.
- With vi keys (set in the config below): `/` searches forward and `?` backward, `n` repeats; `g` and `G` jump to the top and bottom of the history. Space starts a selection, Enter copies it into tmux's buffer, and `Ctrl-b ]` pastes it.

Search is the useful part: jump to the first `Traceback` or `nan` in thousands of lines of training output. With mouse mode on, the scroll wheel enters copy mode directly. To select text with the mouse for your laptop's clipboard while mouse mode is on, hold Shift while dragging (on macOS iTerm2, hold Option).

By default a pane remembers only 2,000 lines; raise it in the config. To save a pane's history to a file:

```bash
tmux capture-pane -p -S -50000 > pane-history.txt   # -p: print to stdout, -S -50000: start 50000 lines back
```

## A minimal ~/.tmux.conf

tmux reads `~/.tmux.conf` when the server starts. A small configuration that fixes the annoying defaults:

```bash
# ~/.tmux.conf
set -g mouse on                  # scroll with the wheel, click to select panes, drag borders to resize
set -g history-limit 50000       # scrollback lines per pane (default 2000)
set -g base-index 1              # number windows from 1, matching the keyboard row
setw -g pane-base-index 1
setw -g mode-keys vi             # vi keys in copy mode (/ to search, Space and Enter to copy)
set -s escape-time 10            # wait only 10 ms after Esc; before tmux 3.5 the default was 500 ms, which makes Vim feel laggy
bind '"' split-window -v -c "#{pane_current_path}"   # new panes open in the current directory
bind % split-window -h -c "#{pane_current_path}"
bind r source-file ~/.tmux.conf \; display "config reloaded"   # Ctrl-b r reloads this file
```

How to read the commands in this file:

- `set -g` sets an option for all sessions, `setw -g` for all windows, and `set -s` for the server as a whole.
- `bind` decides what a key does after the prefix. The two `split-window` lines keep the usual keys and add `-c`, the directory in which the new pane starts. `-v` puts the new pane below the current one, and `-h` puts it to the right.

After editing, reload it inside a running server with `Ctrl-b :` then `source-file ~/.tmux.conf` (or `Ctrl-b r` once the binding exists). Some people move the prefix to Ctrl-a (`set -g prefix C-a`, `unbind C-b`, `bind C-a send-prefix`); it is a matter of taste.

If you run tmux on your laptop *and* on the server, you get nested tmux: Ctrl-b goes to the outer one. Press Ctrl-b twice to send the prefix to the inner one.

## Logging output with tee

tmux keeps your job alive, but a pane's scrollback is not a log: it is lost when the pane closes and has a size limit. Always write the output of a real run to a file as well. `tee` copies its input both to the screen and to a file:

```bash
mkdir -p logs
python -u train.py --config configs/vit.yaml 2>&1 | tee -a logs/vit-$(date +%Y%m%d-%H%M).log
```

Read it piece by piece:

- `2>&1` sends error output (stderr, where Python writes tracebacks and many libraries write warnings) into the same stream as normal output, so the crash message also lands in the log. See [[Pipes and Text Processing]] for file descriptors and redirection.
- `tee -a` appends to the file and still prints to the pane, so you can watch live.
- `-u` makes Python unbuffered. When stdout is a pipe instead of a terminal, Python collects output in a buffer (8 KiB, and 128 KiB since Python 3.14) and writes it in chunks, so without `-u` the log lags behind by minutes or more and the last lines before a crash can be lost. Setting `export PYTHONUNBUFFERED=1` does the same.
- `$(date ...)` puts a timestamp in the file name so runs do not overwrite each other.

From another pane or another login you can now follow the run with `tail -f logs/vit-*.log`, and you can search it with grep long after the session is gone. Most training frameworks also log metrics to files or to a tracker; the text log is still what you read when something crashes.

To start a job in a fresh detached session from a script, create the session and type into it with `send-keys`:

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

It survives disconnects, but you cannot come back to it: no interactive debugger, no Ctrl-c, only the log file and `kill <PID>`. It is fine for a fire-and-forget command. (`disown` does a similar thing for a job you already started with `&`; see [[Processes and Resources]].)

**tmux** survives disconnects and keeps the job interactive: you can watch it, press Ctrl-c, drop into `pdb` after a crash, and keep a shell in the same environment. It is the right tool on a lab GPU machine you log into directly. It does not survive a reboot of the machine, and it does not reserve anything: nothing stops someone else from starting a job on the same GPU (see [[Monitoring GPUs]] for checking first).

**A scheduler** such as Slurm runs the job in an allocation that the cluster reserves for you: the GPUs are yours alone for the duration, the job is queued if they are busy, logs go to files automatically, and you can submit a hundred runs at once. On a shared cluster this is the only correct way; running training inside tmux on a cluster's login node is not. See [[Job Schedulers and Slurm]].

A practical rule: tmux for interactive work and runs on machines without a scheduler; the scheduler for everything on a cluster; nohup for a quick background command when tmux is not available.

One caveat: some systems are configured (by systemd-logind's `KillUserProcesses` setting) to kill *all* of a user's processes when the last login session ends, tmux included. It is off by default on Ubuntu. If your tmux sessions vanish after logout although the machine did not reboot, ask the administrator about it.

## One session per project

A layout that works well for a research project:

```bash
tmux new -A -s vit        # one session per project; -A reattaches if it already exists
# window 1 "edit":  vim or a shell in the repository
# window 2 "train": the running job, logging with tee
# window 3 "gpu":   watch -n 1 nvidia-smi   (or nvtop)
# window 4 "sh":    a free shell for git, ls, quick checks
```

Rename each window with `Ctrl-b ,` so the status bar reads `1:edit 2:train 3:gpu 4:sh`. When you log in, `tmux ls` shows your projects and `tmux attach -t vit` puts you back exactly where you were. A shell alias in `~/.bashrc` such as `alias tv='tmux new -A -s vit'` makes this one word.

Be tidy on shared machines. Old sessions with a crashed Python still holding GPU memory, or a forgotten Jupyter kernel, block other users. Run `tmux ls` now and then and kill the sessions you no longer need.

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

Add `-u` (or `export PYTHONUNBUFFERED=1`). When stdout is a pipe, Python buffers output in large chunks (8 KiB, and 128 KiB since Python 3.14), so lines reach `tee` late and the buffer is lost when the process dies.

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
- [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): the "Command-line Environment" lecture covers job control, signals, terminal multiplexers and dotfiles together.
- [The Linux Command Line (William Shotts)](https://linuxcommand.org/tlcl.php): the chapter on processes explains signals, background jobs and `kill` with examples.
