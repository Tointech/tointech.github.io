---
title: SSH and Remote Servers
updated: 2027-01-02
order: 1
tags: [gpu-server, ssh]
aliases: [SSH, Port Forwarding, rsync, scp]
---
> **Why it matters.** The GPUs you train on are almost never under your desk. They sit in another room or another city, in a **server**, a computer that you use over the network. Every interaction with it, from typing a command to opening a notebook to copying a dataset, goes through one encrypted connection: SSH, short for "secure shell". Without any setup, you type your password for every new terminal and every file copy, and a dropped connection can stop the program you were running. This note shows the setup that avoids this. It covers logging in without a password, giving servers short names, reaching a server that is not directly on the internet, opening a web page that runs on the server in your laptop's browser, and copying files.

**Builds on:** [[The Shell and the Filesystem]] · [[Users, Permissions and Scripts]] · [[Processes and Resources]]<br>**Leads to:** [[tmux and Long-Running Jobs]] · [[Monitoring GPUs]] · [[CUDA, Drivers and Python Environments]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## What SSH actually is

When you type `ssh alice@gpu-server`, you ask to log in as the user `alice` on the machine named `gpu-server`. Two programs then talk to each other. On your laptop the **client** `ssh` opens a TCP connection to port 22 on the server. (*TCP* is the usual way two programs exchange a stream of bytes over a network, in order and without losses. A *port* is a number that tells a machine which of its programs a network connection is for; 22 is the number reserved for SSH.) On the server a program that runs all the time in the background, the **daemon** `sshd`, is waiting for connections on that port. We say it is *listening* there.

The two first agree on a new encryption key that is used for this connection only. They do it with a Diffie-Hellman key exchange, a method by which both sides compute the same secret without ever sending it. From then on every byte between them is encrypted, and each side can detect whether somebody changed the data on the way.

Two questions must be answered before anything useful happens:

1. **Is this really the server I meant?** The server proves its identity with its *host key*, a key that belongs to this one machine. The first time you connect, your client has never seen that key and asks you:

   ```text
   The authenticity of host 'gpu-server (10.0.0.5)' can't be established.
   ED25519 key fingerprint is SHA256:3f9k...
   Are you sure you want to continue connecting (yes/no/[fingerprint])?
   ```

   Here `10.0.0.5` is the network address (IP address) of the server, `ED25519` is the type of key, and the **fingerprint** is a short code computed from the key, so that a person can compare it. Answering `yes` stores the key in `~/.ssh/known_hosts`. Every later connection checks the server against that stored key. This is called "trust on first use", because nothing checks the very first connection except you. If your admin publishes the fingerprint, compare it with the one on the screen before you answer.

2. **Are you allowed in?** You prove who you are with a password or with a **key pair**, which is safer and saves typing (next section).

Once both are settled, `sshd` starts a process for your session on the server: your login shell (usually bash), attached to a *pseudo-terminal*, a fake terminal device that `sshd` connects to the encrypted channel. What you type travels to that shell; what programs print travels back. That shell is a child process of `sshd`, which means that `sshd` started it. So when the connection dies, the shell loses its terminal and receives the signal SIGHUP ("hang up"). It passes the signal on to the programs you started from it, and by default they stop. [[tmux and Long-Running Jobs]] shows how to avoid this.

An SSH connection can carry more than a terminal. Programs such as `scp`, `rsync` and `sftp` copy files through it. It can carry the traffic of another port, so that your laptop's browser can open a page served on the server. The editor VS Code uses it to work on remote files. All three are explained below.

## Keys instead of passwords

### How key authentication works

The goal is to prove who you are without sending a secret over the network. A key pair makes this possible. It is two files:

- The **private key** stays on your laptop and never leaves it.
- The **public key** can be shown to anyone. You put it on the server, in `~/.ssh/authorized_keys`.

When you connect, they are used like this:

1. The Diffie-Hellman exchange at the start gives both sides an identifier, a number that is different for every connection.
2. Your client *signs* the identifier: from the identifier and the private key it computes another number, the **signature**, and sends it.
3. The server checks the signature with the public key. Only someone holding the private key can produce a signature that passes this check.

The private key itself is never sent. That is why keys are safer than passwords. A password is sent to the server at every login, so a fake server could collect it, and a short one can be guessed. A signature is valid for one connection only, and the private key is far too long to guess. Keys also save you the typing.

### Making a key and installing it

`ssh-keygen` makes the key pair and `ssh-copy-id` puts the public key on the server. Run these on your **laptop**, not on the server:

```bash
ssh-keygen -t ed25519 -C "alice laptop"      # make a key pair; -t: type of key, ed25519 is the current default
ls -l ~/.ssh/                                # id_ed25519 (private) and id_ed25519.pub (public)
ssh-copy-id -i ~/.ssh/id_ed25519.pub alice@gpu-server   # append the public key to the server's authorized_keys
ssh alice@gpu-server                         # should now log in without the account password
```

`ssh-copy-id` asks for your account password one last time, because the key is not on the server yet.

`ssh-keygen` asks for a **passphrase**, a password for the key file itself. Use one. The private key file is encrypted with it, so somebody who steals the file, for example from a backup of your laptop, cannot use it to log in to your servers. The `-C` text is only a comment that helps you recognize the key later in `authorized_keys`.

If `ssh-copy-id` is missing (Windows, older macOS), do the same by hand: copy the one line in `id_ed25519.pub` and append it to `~/.ssh/authorized_keys` on the server.

It is usual to make one key pair on each computer you work from. If a laptop is lost, you delete the line with its public key from `authorized_keys` on each server, and you can still log in from your other computers.

### The SSH agent

With a passphrase on the key, you would have to type it at every connection. The **ssh-agent** saves you this. It is a small background program on your laptop. You type the passphrase once, the agent keeps the decrypted key in memory until you log out of the laptop, and it computes the signatures whenever `ssh` needs one.

```bash
eval "$(ssh-agent -s)"        # start an agent (most desktop systems already run one; then skip this line)
ssh-add ~/.ssh/id_ed25519     # unlock the key once; asks for the passphrase
ssh-add -l                    # list keys the agent holds
```

In the first line, `ssh-agent -s` starts the agent and prints the settings that other programs need to find it. `eval` applies these settings to the current shell, so that `ssh-add` and `ssh` can reach the agent.

On macOS the agent can also store the passphrase in the keychain, the system's own password store, so that you do not type it again after a restart (`ssh-add --apple-use-keychain ~/.ssh/id_ed25519` on recent macOS, plus `UseKeychain yes` in the config below).

There is also **agent forwarding** (`ssh -A`), which lets the server use your laptop's agent. You could then run `git pull` on the server and log in to GitHub with your laptop key. This is risky on a shared machine: anyone with root (administrator) rights on that server can use your forwarded agent, and so log in as you elsewhere, while you are connected. Two safer ways exist. To reach one server through another, use `ProxyJump` ([below](#why-proxyjump)), which does not need the agent on the middle machine. For Git, make a **deploy key** if you can: a separate key pair that is stored on the server and opens only one repository.

### Permissions that sshd insists on

`sshd` refuses keys whose files other users could change, because then someone else could add their own key to your account. The safe settings are listed here. The three digits are the rights of the owner, the group and everyone else, where 4 means read, 2 write and 1 execute (for a directory: enter), added together. So 700 gives you everything and others nothing.

```bash
chmod 700 ~/.ssh                    # only you can enter the directory
chmod 600 ~/.ssh/authorized_keys    # only you can read and write
chmod 600 ~/.ssh/id_ed25519         # private key: only you (on the laptop)
chmod 644 ~/.ssh/id_ed25519.pub     # public key may be readable
```

Your home directory itself must not be writable by group or others either (`chmod go-w ~` takes the write right `w` from group `g` and others `o`). [[Users, Permissions and Scripts]] explains these rights in full.

## The config file

A full SSH command can be long. In `ssh -p 2222 -i ~/.ssh/id_ed25519 alice@10.0.0.5`, `-p 2222` is the port, needed when `sshd` does not use the normal port 22, `-i` names the private key file, and `10.0.0.5` is the server's address. It is easy to mistype one of these. The file `~/.ssh/config` on your laptop gives each server a short name and remembers the options. Tools that use SSH (`scp`, `rsync`, VS Code, `git`) read it too, so the short names work there as well.

The example below describes three machines: two GPU servers, which we call `gpu01` and `gpu02`, and a **gateway**. The laptop cannot reach the two GPU servers directly. It has to go through the gateway, and the `ProxyJump` lines say so ([explained below](#why-proxyjump)). Your admin gives you the real addresses. The last block, `Host *`, applies to every server, because `*` matches any name.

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
    # the private key to log in with
    IdentityFile ~/.ssh/id_ed25519
    # add the key to the agent the first time you use it
    AddKeysToAgent yes
    # send a keep-alive every 60 s, and give up after 3 unanswered ones
    ServerAliveInterval 60
    ServerAliveCountMax 3
```

A *keep-alive* is a small message that only shows that the connection still works; [the section on dropped connections](#dropped-connections) says why it is useful.

Now `ssh gpu01` is enough: the address, the user, the key and the way through the gateway all come from the file. Two rules about this file:

- **The first value wins.** `ssh` reads from top to bottom, and for each option it keeps the first value it finds. If `Host *` with `User bob` stood at the top, you would log in to `gpu01` as `bob`, and the later `User alice` would be ignored. So put the blocks for single servers first and `Host *` last.
- `HostName` is the real address; `Host` is only your own short name for it.

### Why ProxyJump

In many labs only one machine, the gateway (also called bastion or login host), can be reached from the internet. This leaves one machine to protect against attacks from outside. The GPU machines are on a private network, with addresses like `10.0.0.5` that only work inside that network, so your laptop cannot reach them directly. You could log into the gateway and then run `ssh gpu01` from there, but then your private key would have to live on the gateway, and file copies would need two steps.

`ProxyJump gateway` (or `ssh -J alice@gateway alice@10.0.0.5` on the command line) asks the gateway only to open a TCP connection to `gpu01` and to pass the bytes along. (In the `-J` form, `gateway` is again the short name from the config file; without that file, write the full address, here `gateway.example.edu`.) Your laptop then starts a second SSH session with `gpu01` *through* that connection. This session is encrypted on your laptop and decrypted only on `gpu01`, which is called **end-to-end** encryption. So the gateway sees only encrypted bytes, your private key stays on the laptop, and `scp file gpu01:` copies a file to `gpu01` in one step.

### Reusing one connection (optional)

Some gateways also ask for a one-time code, for example from an app on your phone (two-factor login). Then every new terminal and every file copy asks for a new code. To avoid this, let later sessions use the connection that the first one has already opened:

```bash
# add inside "Host gateway" (or Host *)
    ControlMaster auto
    # a socket file per user@host:port
    ControlPath ~/.ssh/cm-%r@%h:%p
    # keep the master open 10 min after the last session closes
    ControlPersist 10m
```

`ControlMaster auto` makes the first session the *master*, the one that owns the connection. `ControlPath` names a **socket file**, a special file through which two programs on the same machine can talk. Later sessions find the master through this file and send their data over its connection, so they do not log in again. In the file name, `%r` is the user, `%h` the host and `%p` the port.

## Port forwarding for Jupyter and TensorBoard

**Jupyter** is a program for writing and running code in a web page, called a notebook. **TensorBoard** shows the loss curves and other logs of training runs, also in a web page. On a GPU server both run on the server, but you want to see their pages in the browser on your laptop.

Jupyter waits for browsers on a network port, 8888 by default. Normally it accepts connections only on the address `localhost`. This name always means "this machine itself", so only programs on the server can connect. This is a good default: whoever can open the Jupyter page and log in to it can run any code under your account. Instead of opening the port to the whole network, you can let SSH carry its traffic through the encrypted connection. This is called **port forwarding**, or an SSH tunnel.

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
<figcaption>Figure 1. The two arrows at the top are the SSH session: it starts on the laptop, passes through the gateway with ProxyJump, and ends on the GPU server. The dashed line is the port forward: what the browser sends to port 8888 on the laptop comes out at port 8888 on the GPU server.</figcaption>
</figure>

### Local forwarding with -L

The option `-L` (for "local") opens a port on your own machine and forwards it. The pattern is `-L local_port:target_host:target_port`. The two port numbers may differ, which makes it easier to see what each part does. Suppose Jupyter listens on port 8888 of `gpu01`, and on your laptop you run `ssh -L 8899:localhost:8888 gpu01`:

1. `ssh` listens on port 8899 of your laptop.
2. You open `http://localhost:8899` in the browser. Here `localhost` is the laptop, so the browser connects to `ssh`.
3. `ssh` carries the browser's traffic through the encrypted connection to `gpu01`.
4. On `gpu01`, `sshd` connects to `localhost:8888`. The target is looked up on the server, so this `localhost` is `gpu01` itself, and the traffic reaches Jupyter.

Most of the time you can use the same number on both sides. `--no-browser` tells Jupyter not to open a browser on the server. When it starts, it prints a **token**, a long random password that the web page asks for. Start Jupyter inside tmux, a program that keeps your shell running when the connection drops ([[tmux and Long-Running Jobs]]):

```bash
# on gpu01 (inside tmux, so it survives disconnects)
jupyter lab --no-browser --port 8888        # prints a URL with ?token=...

# on the laptop, in a second terminal
ssh -N -L 8888:localhost:8888 gpu01         # -N: no remote shell, only the tunnel
# now open http://localhost:8888 in the laptop browser and paste the token
```

TensorBoard works the same way. Its default port is 6006, and `--logdir` names the directory with the logs, here `runs`:

```bash
tensorboard --logdir runs --port 6006       # on gpu01
ssh -N -L 6006:localhost:6006 gpu01         # on the laptop; open http://localhost:6006
```

You can also write the forwards into `~/.ssh/config`, so that `ssh gpu01` always opens them. Add the two `LocalForward` lines to the `Host gpu01` block that is already there:

```bash
Host gpu01
    LocalForward 8888 localhost:8888
    LocalForward 6006 localhost:6006
```

Common problems:

- `bind [127.0.0.1]:8888: Address already in use` means that `ssh` could not open port 8888 on your laptop (`127.0.0.1` is the numeric address of `localhost`), because another program already uses it, often a local Jupyter or an old tunnel. Pick another local port: `-L 8899:localhost:8888`, then browse to `localhost:8899`.
- On a shared server, another user's Jupyter may already hold 8888, so yours starts on 8889 (Jupyter prints the port it chose). Forward the port it actually printed. To avoid this, agree on a different port for each person, such as 8801 for one and 8802 for another.
- A **cluster** is a group of servers (*nodes*) shared by many users ([[Job Schedulers and Slurm]]). You log in to the *login node*, and your program runs as a *job* on another machine, a *compute node*, say `gpu07`, that only the login node can reach. Suppose `login` is your short name for the login node in `~/.ssh/config`. There are two ways to reach Jupyter on `gpu07`:
  1. If you may SSH to the node of your own job (many clusters allow it), go through the login node, as with the gateway before: `ssh -N -J login -L 8888:localhost:8888 alice@gpu07`.
  2. If not, let the login node connect to the compute node: `ssh -N -L 8888:gpu07:8888 login`. The SSH session now ends on the login node, and from there the traffic goes on to port 8888 of `gpu07`. For Jupyter, this connection comes from another machine. If Jupyter listens only on `localhost`, the connection fails with "Connection refused", so start Jupyter with `--ip=0.0.0.0`, which makes it accept connections from other machines. Other users of the cluster can then reach the port too, and only the token protects it.

There is also **remote forwarding** (`-R`), which works in the other direction: it opens a port on the server, and programs there that connect to it reach a program on your laptop. You rarely need it for ML work.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"host":"laptop","tasks":[{"prompt":"You are on your laptop. Make an ed25519 key pair.","hint":"ssh-keygen -t ed25519 (then ls -l ~/.ssh to see both files)","check":{"type":"exists","path":"~/.ssh/id_ed25519.pub","kind":"file","host":"laptop"}},{"prompt":"Install the public key on gpu01 for the user alice.","hint":"ssh-copy-id alice@gpu01, and answer yes when ssh asks about the host key","check":{"type":"file_contains","path":"~/.ssh/authorized_keys","text":"ssh-ed25519","host":"gpu01"}},{"prompt":"Log in to gpu01 and check which machine you are on.","hint":"ssh alice@gpu01, then hostname","check":[{"type":"host","value":"gpu01"},{"type":"command_matches","regex":"^\\s*hostname\\s*$"}]},{"prompt":"Log out and return to the laptop.","hint":"exit (or Ctrl-D on an empty line)","check":[{"type":"host","value":"laptop"},{"type":"command_matches","regex":"^\\s*(exit|logout)\\s*$"}]},{"prompt":"Add a Host block named gpu to ~/.ssh/config (HostName gpu01, User alice), then log in with just ssh gpu.","hint":"printf \"Host gpu\\n    HostName gpu01\\n    User alice\\n\" >> ~/.ssh/config, then ssh gpu (or write the file with vim ~/.ssh/config)","check":[{"type":"host","value":"gpu01"},{"type":"command_matches","regex":"^\\s*ssh\\s+gpu\\s*$"}]},{"prompt":"Back on the laptop, open a tunnel for Jupyter: local port 8888 to port 8888 on gpu01.","hint":"exit, then ssh -N -L 8888:localhost:8888 gpu (Ctrl-C closes the tunnel)","check":{"type":"forward","port":8888}}]}'></div>
<figcaption>Try it: a simulated laptop and GPU server, with no network behind them. Make a key, install it, log in, give the server a short name in ~/.ssh/config and forward a port. Type help for the commands; scp and rsync work too.</figcaption>
</figure>

## Copying files

### scp for one-off copies

`scp` copies files over SSH. You write it like `cp`: first the source, then the destination. A colon marks a path on the server, as in `gpu01:~/project/`; a path after the colon without a leading `/` is relative to your remote home.

```bash
scp results.csv gpu01:~/project/          # laptop -> server
scp gpu01:~/project/plots/loss.png .      # server -> current directory on the laptop
scp -r configs/ gpu01:~/project/          # -r copies a directory with everything in it
```

### rsync for anything bigger

For a whole directory, or for a copy that you will repeat, use `rsync`. `scp` sends everything again each time. `rsync` first compares source and destination and sends only what differs. It skips files that have the same size and modification time on both sides. For a file that changed, it can send only the changed parts. Suppose a 50 GB copy breaks off at 80%, after 40 GB. Run the same command again, and `rsync` skips the files that have arrived and sends the remaining 10 GB.

```bash
rsync -avP data/ gpu01:~/project/data/        # copy contents of data/ into project/data/
rsync -avP --dry-run data/ gpu01:~/project/data/   # -n / --dry-run: show what would happen, change nothing
rsync -avP --exclude 'checkpoints/' --exclude '*.pt' ./ gpu01:~/project/   # skip big files
rsync -avP gpu01:~/project/runs/ ./runs/      # pull results back
```

The flags: `-a` (archive) copies the directory with all its subdirectories and keeps permissions, modification times and symbolic links; `-v` lists the files as they are sent; `-P` shows progress and keeps a file that was only partly sent, so that the next run can continue it. `--exclude` leaves out everything that matches a pattern. Add `-z` to compress on slow links (for images, which are already compressed, and for checkpoints, whose numbers hardly compress, it only costs CPU time).

**The trailing slash matters.** `rsync -a data/ dest/` copies the *contents* of `data` into `dest`. `rsync -a data dest/` creates `dest/data`. When in doubt, add `--dry-run` first.

**A plain copy can overwrite newer work.** If you edited a file on both sides, rsync replaces the destination's version with the source's, even when the destination's is newer. Add `-u` to skip files that are newer at the destination, or look at a `--dry-run` first.

**`--delete` is destructive.** It removes files in the destination that are not in the source, so that the destination becomes an exact copy. Suppose `runs/` on the server holds new results and `runs/` on your laptop is still empty. If you swap source and destination by mistake, `rsync` makes the server's directory empty too, and the results are gone. Always run it with `--dry-run` once and read the list.

### Mounting a remote directory with sshfs

`sshfs` makes a remote directory appear as a folder on your laptop, so that a program there, such as an image viewer, can open remote files without copying them first. Attaching a directory in this way is called *mounting* it, and detaching it *unmounting*. You have to install `sshfs` first; on macOS it also needs macFUSE, an extension that lets programs add such folders.

```bash
mkdir -p ~/mnt/gpu01
sshfs gpu01:/home/alice/project ~/mnt/gpu01   # mount
fusermount -u ~/mnt/gpu01                     # unmount on Linux (use umount on macOS)
```

Every time a program opens or reads a file, a request goes over the network to the server and the answer comes back. This is fine when you look at a few plots and logs. It is very slow for anything that touches thousands of files one after the other, such as reading training data or running `git status` in a big repository. Never let a training job read its data through an sshfs mount.

## VS Code Remote-SSH

VS Code is a widely used code editor. Its **Remote-SSH** extension lets the window on your laptop work on files that are on the server. It reads your `~/.ssh/config`, connects to a host, and installs a helper program, the VS Code server, in `~/.vscode-server` on the remote machine. The terminals, the Python interpreter, the debugger and the tools that check your code for errors then run *there*, with the packages installed on the server. The laptop only shows the window. Typing does not lag, because the text you are editing is held on the laptop and only the changes are sent.

<figure class="nb-fig">
<img src="/assets/img/notebook/ssh-vscode-remote-architecture.png" alt="Two boxes. Left, Local OS: VS Code containing two Theme/UI Extension blocks. Right, Remote Machine / VM: VS Code Server containing two Workspace Extension blocks, with arrows to Source Code, Terminal Processes, Running Application and Debugger. An arrow labelled SSH Tunnel connects the local VS Code to the VS Code Server." width="600" loading="lazy">
<figcaption>Figure 2. Where the pieces of Remote-SSH run. Only the window and the extensions that change its look or its keys (themes, keymaps) stay on the laptop. The VS Code server, the extensions that work with your code (Python, debuggers, and linters, which point out likely mistakes), the files, the terminals and the running program all live on the remote machine, reached through one SSH tunnel.
<span class="nb-credit">Source: Microsoft, <a href="https://code.visualstudio.com/docs/remote/ssh">Remote Development using SSH</a>, Visual Studio Code documentation. CC BY 3.0 US.</span></figcaption>
</figure>

Things to know:

- It uses the keys and the config file from the sections above, so get `ssh gpu01` working in a terminal first. The server's Linux must also be recent enough: since March 2025 the VS Code server needs version 2.28 or newer of glibc, the basic C library that nearly every Linux program uses. Ubuntu 20.04, RHEL 8 and later versions have it; the older CentOS 7 does not.
- The VS Code server and its extensions take a few hundred MB in your home directory. Many servers give each user a **quota**, a limit on the disk space in the home directory, and a small one can fill up this way. They also keep running processes on the server; on a shared login node, close the window when you are done.
- VS Code terminals are not a safe place for a 3-day training run: after you close the window or lose the connection, the server keeps them only for a limited time and then ends them. Start long jobs in tmux or, on a cluster, through the scheduler ([[Job Schedulers and Slurm]]), then watch them from VS Code.

## Keeping connections alive and recovering from errors

### Dropped connections

An SSH session ends when the laptop changes to another Wi-Fi network, when it sleeps too long, or when a router on the way drops the connection. Home and office routers keep a list of open connections, and they often remove one that has been silent for a while.

The two `ServerAlive` lines in the config help with such silent connections. `ServerAliveInterval 60` makes the client send a keep-alive message whenever it has heard nothing from the server for 60 seconds, so the router never sees a long silence. `ServerAliveCountMax 3` makes the client give up after 3 messages without an answer. So a dead connection is noticed after about 3 × 60 s = 3 minutes, and the terminal does not hang forever.

If you often change networks, for example on a train, you can try `mosh`, a separate program to install on both machines. It keeps the session open when your laptop gets a new IP address, which ends a normal SSH session.

A frozen session (the network died, the terminal no longer reacts) can be closed from the laptop: press Enter, then `~`, then `.`. At the start of a line, `ssh` does not send `~.` to the server but takes it as a command to itself: disconnect now.

Programs that you were running in that shell stop, because they receive the hang-up signal when the server notices that the connection is gone. To keep them alive, run them inside tmux: see [[tmux and Long-Running Jobs]].

### Reading SSH errors

When a login fails, run it again with `-v` ("verbose"). `ssh -v gpu01` prints each step: which config lines it used, which keys it offered to the server, and what the server answered. The common messages:

- **`Permission denied (publickey)`**: the server did not accept any key offered. Check that the public key is in the server's `authorized_keys`, that the permissions there are 700 for `~/.ssh` and 600 for `authorized_keys`, and in the `ssh -v` output which key file was actually offered.
- **`WARNING: UNPROTECTED PRIVATE KEY FILE!`**: your private key is readable by others; ssh refuses to use it. Fix with `chmod 600 ~/.ssh/id_ed25519`.
- **`WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!`**: the server's host key differs from the one in `known_hosts`. Usually the machine was reinstalled; rarely, another machine is pretending to be your server. Ask the admin to confirm, then remove the old entry with `ssh-keygen -R 10.0.0.5` and connect again. Use the server's real address (its `HostName`), as the warning prints it: `known_hosts` does not know the nickname `gpu01`. Do not just delete the whole `known_hosts` file.
- **`Too many authentication failures`**: the server allows only a few attempts per connection, and each key your agent offers counts as one. With many keys in the agent, the limit is reached before the right key is tried. Add `IdentitiesOnly yes` to the host's config block, so that only the key named in `IdentityFile` is offered.
- **`Connection timed out`** versus **`Connection refused`**: a timeout means nothing answered at all. The address may be wrong, a firewall (a filter that drops unwanted connections) may block you, or you may first have to go through the gateway or a VPN, a program that connects your laptop to the lab's private network. Refused means the machine answered but no program listens on that port: `sshd` is not running, or it uses a different port.
- **`WARNING: connection is not using a post-quantum key exchange algorithm`**: OpenSSH is the usual implementation of `ssh` and `sshd`. Its versions from 10.1 on print this when the server offers none of the *post-quantum* key exchanges, newer methods designed to resist quantum computers. Usually the server then runs an OpenSSH older than 8.9. The login works and is encrypted as before. The warning is about the future: someone could record your traffic today and decrypt it later, if quantum computers become powerful enough to break the older key exchange. The fix is a newer OpenSSH on the server; until then, `WarnWeakCrypto no-pq-kex` in the host's config block silences it.

## Cheat sheet

The commands below cover nearly all daily SSH work; host names refer to the config file above.

| command | what it does |
|---|---|
| `ssh-keygen -t ed25519` | make a key pair (set a passphrase) |
| `ssh-copy-id gpu01` | install your public key on the server |
| `ssh-add ~/.ssh/id_ed25519` | unlock the key in the agent once per session |
| `ssh gpu01` | log in using the config entry |
| `ssh -J alice@gateway alice@10.0.0.5` | go through a gateway without a `ProxyJump` line in the config |
| `ssh -v gpu01` | verbose: see why a login fails |
| `ssh -N -L 8888:localhost:8888 gpu01` | only a tunnel, no shell: laptop port 8888 leads to port 8888 on `gpu01` |
| Enter then `~.` | kill a frozen session from the client |
| `scp file gpu01:~/dir/` | copy one file to the server |
| `rsync -avP src/ gpu01:~/dst/` | copy a directory; a second run sends only what is missing or changed |
| `rsync -avP --dry-run ...` | preview what rsync would change |
| `sshfs gpu01:/path ~/mnt/gpu01` | mount a remote directory locally |
| `fusermount -u ~/mnt/gpu01` | unmount it (Linux) |
| `ssh-keygen -R 10.0.0.5` | forget a changed host key (after confirming); takes the `HostName`, not the nickname |
| `chmod 700 ~/.ssh` | let only you enter the directory, as `sshd` requires |
| `ssh gpu01 nvidia-smi` | run one command remotely and return |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Jupyter runs on `gpu01` at port 8888. What do you type on your laptop so that `http://localhost:8888` in your browser reaches it?</summary>

`ssh -N -L 8888:localhost:8888 gpu01`. `-L` forwards laptop port 8888 through SSH to `localhost:8888` as seen from the server, and `-N` opens only the tunnel, no remote shell (see [Local forwarding with -L](#local-forwarding-with--l)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Starting that tunnel prints `bind [127.0.0.1]:8888: Address already in use`. What is wrong, and how do you get around it?</summary>

Something on your laptop already listens on 8888, often a local Jupyter or an old tunnel. Pick another local port, such as 8899: run `ssh -N -L 8899:localhost:8888 gpu01` and open `localhost:8899`. The second number stays 8888, because Jupyter on the server has not moved.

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

With `ProxyJump` the gateway only passes bytes along, and your laptop runs its own encrypted session with the GPU machine through it. Your private key never has to be on the gateway, the gateway sees only encrypted bytes, and `scp` or `rsync` reach the GPU machine in one step.

</details>

## Learn more

- [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): the "Command-line Environment" lecture covers SSH keys, the config file and file copying, with exercises.
- [OpenSSH manual pages](https://www.openssh.com/manual.html): the reference for `ssh`, `ssh_config` (every config option above), `ssh-keygen` and `sshd`. Locally: `man ssh_config`.
- [VS Code: Remote Development using SSH](https://code.visualstudio.com/docs/remote/ssh): setup and troubleshooting for Remote-SSH.
- `man rsync`: the sections on the trailing slash and on `--delete` are worth reading once.
- [The Linux Command Line (William Shotts)](https://linuxcommand.org/tlcl.php): free book; the networking chapter introduces ssh, scp and sftp.
