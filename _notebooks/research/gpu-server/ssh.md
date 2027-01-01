---
title: SSH and Remote Servers
updated: 2027-01-01
order: 1
tags: [gpu-server, ssh]
aliases: [SSH, Port Forwarding, rsync, scp]
---
> **Why it matters.** The GPUs you train on are almost never under your desk. Every interaction with them, from typing a command to opening Jupyter to copying a dataset, goes through one encrypted connection: SSH. Set it up well once (keys instead of passwords, a config file with short host names, a jump through the gateway, a tunnel for Jupyter and TensorBoard, rsync for files) and the remote server feels local. Set it up badly and you type passwords twenty times a day and lose work to dropped connections.

**Builds on:** [[The Shell and the Filesystem]] · [[Users, Permissions and Scripts]] · [[Processes and Resources]]<br>**Leads to:** [[tmux and Long-Running Jobs]] · [[Monitoring GPUs]] · [[CUDA, Drivers and Python Environments]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## What SSH actually is

When you type `ssh alice@gpu-server`, two programs talk. On your laptop the **client** `ssh` opens a TCP connection to port 22 on the server. (A *port* is a number that tells a machine which of its programs a network connection is for.) On the server a long-running program, the **daemon** `sshd`, is listening on that port. The two agree on a fresh encryption key (a Diffie-Hellman key exchange: both sides compute the same secret without ever sending it), and from then on every byte between them is encrypted and checked for tampering.

Two questions must be answered before anything useful happens:

1. **Is this really the server I meant?** The server proves its identity with its *host key*. The first time you connect, your client has never seen that key and asks you:

   ```text
   The authenticity of host 'gpu-server (10.0.0.5)' can't be established.
   ED25519 key fingerprint is SHA256:3f9k...
   Are you sure you want to continue connecting (yes/no/[fingerprint])?
   ```

   Answering `yes` stores the key in `~/.ssh/known_hosts`. Every later connection checks the server against that stored key. This is "trust on first use": if your admin publishes the fingerprint, compare it.

2. **Are you allowed in?** You prove who you are with a password or, much better, with a **key pair**.

Once both are settled, `sshd` starts a process for your session on the server: your login shell (usually bash), attached to a *pseudo-terminal*, a fake terminal device that `sshd` connects to the encrypted channel. What you type travels to that shell; what programs print travels back. That shell is a child process of `sshd`, a detail that will matter a lot in [[tmux and Long-Running Jobs]]: when the connection dies, the shell and everything started from it are told to hang up.

The same encrypted channel can carry more than a terminal: file transfers (scp, rsync, sftp), forwarded network ports (Jupyter in your laptop browser), and VS Code's remote server. All of it is the same SSH connection underneath.

## Keys instead of passwords

### How key authentication works

The goal is to prove who you are without sending a secret over the network. A key pair makes this possible. It is two files:

- The **private key** stays on your laptop and never leaves it.
- The **public key** can be shown to anyone. You put it on the server, in `~/.ssh/authorized_keys`.

When you connect, they are used like this:

1. The key exchange gives both sides an identifier that is unique to this connection.
2. Your client signs the identifier with the private key and sends the signature.
3. The server checks the signature with the public key. Only someone holding the private key can produce a valid signature.

The private key itself is never sent. That is why keys are safer than passwords (nothing to steal by watching the network, nothing to guess). They are also more convenient (no typing).

### Making a key and installing it

Run these on your **laptop**, not on the server:

```bash
ssh-keygen -t ed25519 -C "alice laptop"      # make a key pair; ed25519 is the modern default type
ls -l ~/.ssh/                                # id_ed25519 (private) and id_ed25519.pub (public)
ssh-copy-id -i ~/.ssh/id_ed25519.pub alice@gpu-server   # append the public key to the server's authorized_keys
ssh alice@gpu-server                         # should now log in without the account password
```

`ssh-keygen` asks for a **passphrase**. Use one. The passphrase encrypts the private key file, so a stolen laptop backup does not give away access to every server you use. The `-C` text is only a comment that helps you recognize the key later in `authorized_keys`.

If `ssh-copy-id` is missing (Windows, older macOS), do the same by hand: copy the one line in `id_ed25519.pub` and append it to `~/.ssh/authorized_keys` on the server.

One key per laptop is the usual habit. If a laptop is lost, you delete that one line from `authorized_keys` on each server and the other machines keep working.

### The SSH agent

A passphrase would be annoying if you typed it at every connection. The **ssh-agent** is a small background program that holds your decrypted key in memory for the session and makes these signatures on your behalf.

```bash
eval "$(ssh-agent -s)"        # start an agent (most desktops already run one; this is for bare shells)
ssh-add ~/.ssh/id_ed25519     # unlock the key once; asks for the passphrase
ssh-add -l                    # list keys the agent holds
```

In the first line, `ssh-agent -s` starts the agent and prints the settings that other programs need to find it. `eval` applies these settings to the current shell, so that `ssh-add` and `ssh` can reach the agent.

On macOS the system agent can remember the passphrase in the keychain (`ssh-add --apple-use-keychain ~/.ssh/id_ed25519` on recent macOS, plus `UseKeychain yes` in the config below).

There is also **agent forwarding** (`ssh -A`), which lets the server use your laptop's agent, for example to `git pull` from GitHub on the server with your laptop key. It is convenient but risky on a shared machine: anyone with root on that server can use your forwarded agent while you are connected. Prefer `ProxyJump` (below) for hopping between servers, and a separate deploy key on the server for Git if you can.

### Permissions that sshd insists on

`sshd` refuses keys whose files other users could change, because then someone else could add their own key to your account. The safe settings, on the server (and the private key on your laptop):

```bash
chmod 700 ~/.ssh                    # only you can enter the directory
chmod 600 ~/.ssh/authorized_keys    # only you can read and write
chmod 600 ~/.ssh/id_ed25519         # private key: only you (on the laptop)
chmod 644 ~/.ssh/id_ed25519.pub     # public key may be readable
```

Your home directory itself must not be writable by group or others either (`chmod go-w ~`). These numbers are explained in [[Users, Permissions and Scripts]].

## The config file

Typing `ssh -p 2222 -i ~/.ssh/id_ed25519 alice@10.0.0.5` every time is error-prone. `~/.ssh/config` on your laptop gives each server a short name and remembers the options. Every SSH-based tool (scp, rsync, VS Code, git) reads it.

In the example below, the laptop cannot reach the two GPU machines directly. It has to go through a third machine, the gateway, and the `ProxyJump` lines say so ([explained below](#why-proxyjump)).

```bash
# ~/.ssh/config on the laptop
Host gateway
    HostName gateway.example.edu
    User alice

Host gpu01
    # the address as seen from the gateway
    HostName 10.0.0.5
    User alice
    # first connect to gateway, then hop to gpu01 through it
    ProxyJump gateway

Host gpu02
    HostName 10.0.0.6
    User alice
    ProxyJump gateway

Host *
    IdentityFile ~/.ssh/id_ed25519
    # add the key to the agent the first time you use it
    AddKeysToAgent yes
    # send a keep-alive every 60 s, and give up after 3 unanswered ones
    ServerAliveInterval 60
    ServerAliveCountMax 3
```

Now `ssh gpu01` does everything. Two rules about this file:

- **First match wins** for each option, reading top to bottom. Put specific `Host` blocks first and the catch-all `Host *` last.
- `HostName` is the real address; `Host` is only your nickname.

### Why ProxyJump

Many labs and clusters expose a single **gateway** (also called bastion or login host) to the internet; the GPU machines live on a private network (addresses like `10.0.0.x`) that your laptop cannot reach directly. You could log into the gateway and then run `ssh gpu01` from there, but then your private key would have to live on the gateway, and file copies would need two steps.

`ProxyJump gateway` (or `ssh -J alice@gateway alice@10.0.0.5` on the command line) asks the gateway only to forward a raw TCP stream to `gpu01`. Your laptop then runs a second, end-to-end encrypted SSH session to `gpu01` *through* that stream. The gateway never sees your key or your traffic in the clear, and `scp file gpu01:` works in one step.

### Reusing one connection (optional)

If the gateway asks for a one-time code (two-factor login), every new terminal, scp and rsync would ask again. Connection sharing lets later sessions ride on the first one:

```bash
# add inside "Host gateway" (or Host *)
    ControlMaster auto
    # a socket file per user@host:port
    ControlPath ~/.ssh/cm-%r@%h:%p
    # keep the master open 10 min after the last session closes
    ControlPersist 10m
```

`ControlMaster auto` makes the first session the master. Later sessions find it through the socket file named in `ControlPath` and reuse its connection, so they do not log in again. In the file name, `%r` is the user, `%h` the host and `%p` the port.

## Port forwarding for Jupyter and TensorBoard

Jupyter on the server listens on a network **port** (8888 by default), usually only on the server's own loopback address `localhost`, which is invisible from outside. Opening that port to the network would expose a code-execution service to everyone on it. Instead, SSH can carry the port through the encrypted connection.

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="SSH from a laptop through a gateway to a GPU server, with a local port forward carrying the browser's traffic to Jupyter">
<defs><marker id="ssh-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<rect class="fm" x="20" y="40" width="170" height="100" rx="6"/>
<rect class="c1" x="20" y="40" width="170" height="100" rx="6"/>
<text class="tb tc" x="105" y="62">laptop</text>
<text class="ts tc" x="105" y="84">browser opens</text>
<text class="ts tc" x="105" y="100">localhost:8888</text>
<text class="ts tc" x="105" y="124">ssh client</text>
<rect class="fm" x="245" y="40" width="150" height="100" rx="6"/>
<rect class="cm" x="245" y="40" width="150" height="100" rx="6"/>
<text class="tb tc" x="320" y="62">gateway</text>
<text class="ts tc" x="320" y="84">public address</text>
<text class="ts tc" x="320" y="100">forwards a TCP</text>
<text class="ts tc" x="320" y="116">stream only</text>
<rect class="fm" x="450" y="40" width="170" height="100" rx="6"/>
<rect class="c3" x="450" y="40" width="170" height="100" rx="6"/>
<text class="tb tc" x="535" y="62">gpu01 (10.0.0.5)</text>
<text class="ts tc" x="535" y="84">sshd</text>
<text class="ts tc" x="535" y="100">jupyter lab on</text>
<text class="ts tc" x="535" y="116">localhost:8888</text>
<line class="c1 thick" x1="190" y1="90" x2="243" y2="90" marker-end="url(#ssh-arrow)"/>
<line class="c1 thick" x1="395" y1="90" x2="448" y2="90" marker-end="url(#ssh-arrow)"/>
<text class="ts tc" x="217" y="32">port 22</text>
<text class="ts tc" x="422" y="32">port 22</text>
<path class="c2 thick dash" d="M105,140 L105,180 L535,180 L535,140"/>
<text class="t tc" x="320" y="200">ssh -L 8888:localhost:8888 gpu01</text>
<text class="ts tc" x="320" y="220">the browser’s requests travel inside the encrypted session</text>
<text class="ts tc" x="320" y="236">and come out on gpu01, where “localhost” means gpu01 itself</text>
</svg>
<figcaption>Figure 1. ProxyJump hops through the gateway with one end-to-end encrypted session; a local port forward (orange) carries traffic for port 8888 on the laptop to port 8888 on the GPU server.</figcaption>
</figure>

### Local forwarding with -L

The pattern is `-L local_port:target_host:target_port`. The two port numbers may differ, which makes it easier to see what each part does. Suppose Jupyter listens on port 8888 of `gpu01`, and on your laptop you run `ssh -L 8899:localhost:8888 gpu01`:

1. `ssh` listens on port 8899 of your laptop.
2. You open `http://localhost:8899` in the browser. Here `localhost` is the laptop, so the browser connects to `ssh`.
3. `ssh` carries the browser's traffic through the encrypted connection to `gpu01`.
4. On `gpu01`, `sshd` connects to `localhost:8888`. The target is looked up on the server, so this `localhost` is `gpu01` itself, and the traffic reaches Jupyter.

Most of the time you can use the same number on both sides:

```bash
# on gpu01 (inside tmux, so it survives disconnects)
jupyter lab --no-browser --port 8888        # prints a URL with ?token=...

# on the laptop, in a second terminal
ssh -N -L 8888:localhost:8888 gpu01         # -N: no remote shell, only the tunnel
# now open http://localhost:8888 in the laptop browser and paste the token
```

TensorBoard works the same way on its default port 6006:

```bash
tensorboard --logdir runs --port 6006       # on gpu01
ssh -N -L 6006:localhost:6006 gpu01         # on the laptop; open http://localhost:6006
```

You can put forwards in the config so `ssh gpu01` always brings them up:

```bash
Host gpu01
    LocalForward 8888 localhost:8888
    LocalForward 6006 localhost:6006
```

Common problems:

- `bind [127.0.0.1]:8888: Address already in use` means something on your laptop already uses 8888 (often a local Jupyter or an old tunnel). Pick another local port: `-L 8899:localhost:8888`, then browse to `localhost:8899`.
- On a shared server, another user's Jupyter may already hold 8888, so yours starts on 8889 (Jupyter prints the port it chose). Forward the port it actually printed. Choosing a personal port number (say 8800 plus a number of your own) avoids the collision.
- On a cluster the job runs on a compute node, say `gpu07`, that only the login node can reach. There are two ways to get there:
  1. If you may SSH to the node of your own job (many clusters allow it), hop through the login node: `ssh -N -J login -L 8888:localhost:8888 alice@gpu07`.
  2. If not, let the login node connect to the compute node: `ssh -N -L 8888:gpu07:8888 login`. The target is now another host, and the name `gpu07` is looked up by the login node. This fails with "Connection refused" while Jupyter listens only on `localhost`, so start Jupyter with `--ip=0.0.0.0`, which makes it accept connections from other machines. Other users of the cluster can then reach the port too, and only the token protects it.

There is also **remote forwarding** (`-R`), the mirror image: a port on the server is carried back to your laptop. You rarely need it for ML work.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"host":"laptop","tasks":[{"prompt":"You are on your laptop. Make an ed25519 key pair.","hint":"ssh-keygen -t ed25519 (then ls -l ~/.ssh to see both files)","check":{"type":"exists","path":"~/.ssh/id_ed25519.pub","kind":"file","host":"laptop"}},{"prompt":"Install the public key on gpu01 for the user alice.","hint":"ssh-copy-id alice@gpu01, and answer yes when ssh asks about the host key","check":{"type":"file_contains","path":"~/.ssh/authorized_keys","text":"ssh-ed25519","host":"gpu01"}},{"prompt":"Log in to gpu01 and check which machine you are on.","hint":"ssh alice@gpu01, then hostname","check":[{"type":"host","value":"gpu01"},{"type":"command_matches","regex":"^\\s*hostname\\s*$"}]},{"prompt":"Log out and return to the laptop.","hint":"exit (or Ctrl-D on an empty line)","check":[{"type":"host","value":"laptop"},{"type":"command_matches","regex":"^\\s*(exit|logout)\\s*$"}]},{"prompt":"Add a Host block named gpu to ~/.ssh/config (HostName gpu01, User alice), then log in with just ssh gpu.","hint":"printf \"Host gpu\\n    HostName gpu01\\n    User alice\\n\" >> ~/.ssh/config, then ssh gpu (or write the file with vim ~/.ssh/config)","check":[{"type":"host","value":"gpu01"},{"type":"command_matches","regex":"^\\s*ssh\\s+gpu\\s*$"}]},{"prompt":"Back on the laptop, open a tunnel for Jupyter: local port 8888 to port 8888 on gpu01.","hint":"exit, then ssh -N -L 8888:localhost:8888 gpu (Ctrl-C closes the tunnel)","check":{"type":"forward","port":8888}}]}'></div>
<figcaption>Try it: a simulated laptop and GPU server, with no network behind them. Make a key, install it, log in, give the server a short name in ~/.ssh/config and forward a port. Type help for the commands; scp and rsync work too.</figcaption>
</figure>

## Copying files

### scp for one-off copies

`scp` copies over SSH with `cp`-like syntax. A colon marks a remote path; a path after the colon without a leading `/` is relative to your remote home.

```bash
scp results.csv gpu01:~/project/          # laptop -> server
scp gpu01:~/project/plots/loss.png .      # server -> current directory on the laptop
scp -r configs/ gpu01:~/project/          # -r copies a directory recursively
```

### rsync for anything bigger

`rsync` is the tool to reach for by default. It compares source and destination and only sends what differs: files with the same size and modification time are skipped, and changed files can be sent as differences. If a 50 GB copy dies at 80%, running the same command again continues instead of restarting.

```bash
rsync -avP data/ gpu01:~/project/data/        # copy contents of data/ into project/data/
rsync -avP --dry-run data/ gpu01:~/project/data/   # -n / --dry-run: show what would happen, change nothing
rsync -avP --exclude 'checkpoints/' --exclude '*.pt' ./ gpu01:~/project/   # skip big files
rsync -avP gpu01:~/project/runs/ ./runs/      # pull results back
```

The flags: `-a` (archive) recurses and keeps permissions, timestamps and symbolic links; `-v` lists files; `-P` shows progress and keeps partially transferred files so a restart can resume. Add `-z` to compress on slow links (it wastes CPU on already-compressed images or checkpoints).

**The trailing slash matters.** `rsync -a data/ dest/` copies the *contents* of `data` into `dest`. `rsync -a data dest/` creates `dest/data`. When in doubt, add `--dry-run` first.

**A plain copy can overwrite newer work.** If you edited a file on both sides, rsync replaces the destination's version with the source's, even when the destination's is newer. Add `-u` to skip files that are newer at the destination, or look at a `--dry-run` first.

**`--delete` is destructive.** It removes files in the destination that are not in the source, which makes it a mirror. Swap source and destination by mistake and it deletes your results. Always run it with `--dry-run` once and read the list.

### Mounting a remote directory with sshfs

`sshfs` (install it first; on macOS it needs macFUSE) makes a remote directory appear as a local folder, so a local editor or image viewer can open remote files:

```bash
mkdir -p ~/mnt/gpu01
sshfs gpu01:/home/alice/project ~/mnt/gpu01   # mount
fusermount -u ~/mnt/gpu01                     # unmount on Linux (use umount on macOS)
```

Every file access becomes a network round trip, so it is fine for browsing plots and logs and terrible for training data or `git status` on a big repository. Never point a training job at an sshfs mount.

## VS Code Remote-SSH

The VS Code **Remote-SSH** extension reads your `~/.ssh/config`, connects to a host, installs a small VS Code server in `~/.vscode-server` on the remote machine, and runs the language server, Python extension and terminals *there*. The editor window on your laptop is only the display. You edit remote files at local speed and the Python interpreter, linting and debugging use the server's environment.

<figure class="nb-fig">
<img src="/assets/img/notebook/ssh-vscode-remote-architecture.png" alt="Two boxes. Left, Local OS: VS Code containing two Theme/UI Extension blocks. Right, Remote Machine / VM: VS Code Server containing two Workspace Extension blocks, with arrows to Source Code, Terminal Processes, Running Application and Debugger. An arrow labelled SSH Tunnel connects the local VS Code to the VS Code Server." width="600" loading="lazy">
<figcaption>Figure 2. Where the pieces of Remote-SSH run. Only the window and UI-only extensions (themes, keymaps) stay on the laptop; the VS Code server, the workspace extensions (Python, linters, debuggers), the files, the terminals and the running program all live on the remote machine, reached through one SSH tunnel.
<span class="nb-credit">Source: Microsoft, <a href="https://code.visualstudio.com/docs/remote/ssh">Remote Development using SSH</a>, Visual Studio Code documentation. CC BY 3.0 US.</span></figcaption>
</figure>

Things to know:

- It needs the same working SSH setup as above (keys, ProxyJump), so get `ssh gpu01` working in a terminal first. The server's Linux must also be recent enough: since March 2025 the VS Code server needs glibc 2.28 or newer (Ubuntu 20.04, RHEL 8 or later), which CentOS 7 does not have.
- The VS Code server and its extensions take a few hundred MB in your home directory and can hit a small home quota. They also keep running processes on the server; on a shared login node, close the window when you are done.
- VS Code terminals are not a safe place for a 3-day training run: they end when the window or connection closes for long enough. Start long jobs in tmux or through the scheduler, then watch them from VS Code.

## Keeping connections alive and recovering from errors

### Dropped connections

Wi-Fi changes, laptop sleep and NAT routers that forget idle connections all kill SSH sessions. `ServerAliveInterval 60` in the config makes the client send a small keep-alive every minute, which keeps routers from dropping an idle connection and detects a dead one within about three minutes instead of hanging forever. For a truly mobile connection (trains, roaming), `mosh` is an optional alternative that survives IP changes.

A frozen session (the network died, the terminal no longer reacts) can be killed from the client side with the escape sequence: press Enter, then `~` then `.`. This closes the client immediately.

Whatever you were running in that shell got a hangup signal. The cure is not a better connection but running work inside tmux: see [[tmux and Long-Running Jobs]].

### Reading SSH errors

Most problems become clear with verbose output: `ssh -v gpu01` prints each step (which config applied, which keys were offered, what the server answered). The common messages:

- **`Permission denied (publickey)`**: the server did not accept any key offered. Check that the public key is in the server's `authorized_keys`, that permissions are as above, and in `ssh -v` output which key file was actually offered.
- **`WARNING: UNPROTECTED PRIVATE KEY FILE!`**: your private key is readable by others; ssh refuses to use it. Fix with `chmod 600 ~/.ssh/id_ed25519`.
- **`WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!`**: the server's host key differs from the one in `known_hosts`. Usually the machine was reinstalled; rarely, someone is intercepting the connection. Ask the admin to confirm, then remove the old entry with `ssh-keygen -R 10.0.0.5` and connect again. Use the server's real address (its `HostName`), as the warning prints it: `known_hosts` does not know the nickname `gpu01`. Do not just delete the whole `known_hosts` file.
- **`Too many authentication failures`**: the agent offered many keys and the server stopped after its limit. Add `IdentitiesOnly yes` to the host's config block so only the listed `IdentityFile` is tried.
- **`Connection timed out`** versus **`Connection refused`**: a timeout means nothing answered at all (wrong address, a firewall, or you need the gateway or VPN); refused means the machine answered but nothing listens on that port (sshd down or a different port).
- **`WARNING: connection is not using a post-quantum key exchange algorithm`**: OpenSSH 10.1 and later print this when the server offers none of the newer key exchanges, usually because it runs an OpenSSH older than 8.9. The login works and is encrypted as before. The warning is about traffic that someone records today to decrypt later with a quantum computer. The fix is a newer OpenSSH on the server; until then, `WarnWeakCrypto no-pq-kex` in the host's config block silences it.

## Cheat sheet

The commands below cover nearly all daily SSH work; host names refer to the config file above.

| command | what it does |
|---|---|
| `ssh-keygen -t ed25519` | make a key pair (set a passphrase) |
| `ssh-copy-id gpu01` | install your public key on the server |
| `ssh-add ~/.ssh/id_ed25519` | unlock the key in the agent once per session |
| `ssh gpu01` | log in using the config entry |
| `ssh -J alice@gateway alice@10.0.0.5` | hop through a gateway without a config file |
| `ssh -v gpu01` | verbose: see why a login fails |
| `ssh -N -L 8888:localhost:8888 gpu01` | tunnel only: remote port 8888 to laptop port 8888 |
| Enter then `~.` | kill a frozen session from the client |
| `scp file gpu01:~/dir/` | copy one file to the server |
| `rsync -avP src/ gpu01:~/dst/` | resumable, incremental copy of a directory |
| `rsync -avP --dry-run ...` | preview what rsync would change |
| `sshfs gpu01:/path ~/mnt/gpu01` | mount a remote directory locally |
| `fusermount -u ~/mnt/gpu01` | unmount it (Linux) |
| `ssh-keygen -R 10.0.0.5` | forget a changed host key (after confirming); takes the `HostName`, not the nickname |
| `chmod 700 ~/.ssh` | fix directory permissions sshd requires |
| `ssh gpu01 nvidia-smi` | run one command remotely and return |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Jupyter runs on `gpu01` at port 8888. What do you type on your laptop so that `http://localhost:8888` in your browser reaches it?</summary>

`ssh -N -L 8888:localhost:8888 gpu01`. `-L` forwards laptop port 8888 through SSH to `localhost:8888` as seen from the server, and `-N` opens only the tunnel, no remote shell (see [Local forwarding with -L](#local-forwarding-with--l)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Starting that tunnel prints `bind [127.0.0.1]:8888: Address already in use`. What is wrong, and how do you get around it?</summary>

Something on your laptop already listens on 8888, often a local Jupyter or an old tunnel. Pick another local port, `ssh -N -L 8899:localhost:8888 gpu01`, and browse to `localhost:8899`; the server side stays 8888.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`ssh gpu01` answers `Permission denied (publickey)`. What do you run first, and what are you looking for?</summary>

`ssh -v gpu01`. The verbose output shows which config block applied and which key files were offered, so you see whether the right key was tried at all. Then check that its public key is in the server's `~/.ssh/authorized_keys` and that `~/.ssh` is 700 and `authorized_keys` 600.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">What is the difference between `rsync -a data/ gpu01:~/dst/` and `rsync -a data gpu01:~/dst/`?</summary>

With the trailing slash, the contents of `data` go into `dst`; without it, rsync creates `dst/data`. When unsure, run the command with `--dry-run` first and read the list.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The GPU machines sit behind a gateway. Why is `ProxyJump` better than logging into the gateway and running `ssh` again from there?</summary>

With `ProxyJump` the gateway only forwards a TCP stream, and your laptop runs an end-to-end encrypted session to the GPU machine through it. Your private key never has to live on the gateway, the gateway never sees your traffic in the clear, and `scp` or `rsync` reach the GPU machine in one step.

</details>

## Learn more

- [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): the "Command-line Environment" lecture covers SSH keys, the config file and file copying, with exercises.
- [OpenSSH manual pages](https://www.openssh.com/manual.html): the reference for `ssh`, `ssh_config` (every config option above), `ssh-keygen` and `sshd`. Locally: `man ssh_config`.
- [VS Code: Remote Development using SSH](https://code.visualstudio.com/docs/remote/ssh): setup and troubleshooting for Remote-SSH.
- `man rsync`: the sections on the trailing slash and on `--delete` are worth reading once.
- [The Linux Command Line (William Shotts)](https://linuxcommand.org/tlcl.php): free book; the networking chapter introduces ssh, scp and sftp.
