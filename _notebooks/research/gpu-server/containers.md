---
title: Containers and Docker
updated: 2027-01-02
order: 6
tags: [gpu-server, containers]
aliases: [Container, Docker, Docker Image, Dockerfile, Apptainer, Singularity]
---
> **Why it matters.** A Python environment fixes the versions of your Python packages, but not the rest your program needs: the libraries of the operating system and programs such as `git`. So the same code can work on your workstation and fail on a server. An *image* is a package that holds all of it: the files of a small Linux system, Python, the CUDA libraries, your packages and your code. A *container* is a program that runs from such an image, and it finds the same files on your workstation, on a rented cloud machine and on a cluster. This note shows how to build an image and run it on a GPU, and how to avoid the usual troubles: images of 20 GB, slow rebuilds, checkpoints that you cannot delete because they belong to root, and GPUs the container cannot see.

**Builds on:** [[CUDA, Drivers and Python Environments]] · [[Processes and Resources]] · [[Users, Permissions and Scripts]] · [[Job Schedulers and Slurm]]<br>**Leads to:** [[Inference Serving]] · [[Experiments and Statistics]] · [[Git on the Command Line]]
{: .nb-path}

## What a container is

A **container** is an ordinary Linux process (or a group of processes) that the kernel, the core of the operating system, keeps separate from the other processes. Two kernel features do this:

- **Namespaces** give the process its own view of the system: its own filesystem tree (mount namespace), its own process numbers, in which your program is the first process, PID 1 (PID namespace), its own machine name (hostname), network connections and, optionally, its own user IDs.
- **Control groups** (cgroups) limit what it may use: how many CPU cores, how much memory, and which devices, such as GPUs.

The filesystem the process sees comes from an **image**: a packed directory tree with the *userland* of Ubuntu or another Linux (everything except the kernel: the shell, commands such as `ls`, the system libraries), Python, the CUDA runtime libraries, your packages and your code. Inside the container `ls /` shows that tree, and not the one of the **host**, the machine on which the container runs.

From the host, a container is still a process. `ps aux` on the host lists it (with a different PID), `nvidia-smi` shows its GPU memory, and `docker stop` stops it with the two signals of [[Processes and Resources]]: first SIGTERM, which asks it to stop, and after 10 seconds SIGKILL, which ends it by force. No hardware is imitated in software and no operating system has to boot. So code inside runs about as fast as outside, and a container starts in about a second.

### Not a virtual machine

A **virtual machine** (VM) is a different idea. A program called a hypervisor imitates the hardware of a whole computer, and on this virtual hardware each VM boots its own full operating system, kernel included. Figure 1 puts the two side by side.

<figure class="nb-fig">
<svg viewBox="0 0 640 306" width="640" role="img" aria-label="Virtual machines each run their own guest kernel on a hypervisor; containers are isolated processes that share the host kernel">
<text class="tb tc" x="160" y="20">Virtual machines</text>
<text class="ts tc" x="160" y="40">virtual hardware, a full OS in each</text>
<text class="tb tc" x="480" y="20">Containers</text>
<text class="ts tc" x="480" y="40">isolated processes: namespaces + cgroups</text>
<rect class="cm dash" x="20" y="64" width="135" height="142" rx="4"/>
<text class="ts tc" x="87.5" y="80">VM 1</text>
<rect class="f3" fill-opacity="0.25" x="28" y="90" width="119" height="32" rx="4"/>
<text class="t tc" x="87.5" y="110">Your app</text>
<rect class="f3" fill-opacity="0.25" x="28" y="128" width="119" height="32" rx="4"/>
<text class="t tc" x="87.5" y="148">OS libs, Python</text>
<rect class="f1" fill-opacity="0.25" x="28" y="166" width="119" height="32" rx="4"/>
<text class="t tc" x="87.5" y="186">Guest kernel</text>
<rect class="cm dash" x="165" y="64" width="135" height="142" rx="4"/>
<text class="ts tc" x="232.5" y="80">VM 2</text>
<rect class="f3" fill-opacity="0.25" x="173" y="90" width="119" height="32" rx="4"/>
<text class="t tc" x="232.5" y="110">Your app</text>
<rect class="f3" fill-opacity="0.25" x="173" y="128" width="119" height="32" rx="4"/>
<text class="t tc" x="232.5" y="148">OS libs, Python</text>
<rect class="f1" fill-opacity="0.25" x="173" y="166" width="119" height="32" rx="4"/>
<text class="t tc" x="232.5" y="186">Guest kernel</text>
<rect class="f2" fill-opacity="0.25" x="20" y="212" width="280" height="32" rx="4"/>
<text class="t tc" x="160" y="232">Host OS kernel + hypervisor</text>
<rect class="fm" x="20" y="250" width="280" height="32" rx="4"/>
<text class="t tc" x="160" y="270">Hardware: CPU, RAM, GPU</text>
<rect class="cm dash" x="340" y="104" width="135" height="102" rx="4"/>
<text class="ts tc" x="407.5" y="120">container 1</text>
<rect class="f3" fill-opacity="0.25" x="348" y="128" width="119" height="32" rx="4"/>
<text class="t tc" x="407.5" y="148">Your app</text>
<rect class="f3" fill-opacity="0.25" x="348" y="166" width="119" height="32" rx="4"/>
<text class="t tc" x="407.5" y="186">OS libs, Python</text>
<rect class="cm dash" x="485" y="104" width="135" height="102" rx="4"/>
<text class="ts tc" x="552.5" y="120">container 2</text>
<rect class="f3" fill-opacity="0.25" x="493" y="128" width="119" height="32" rx="4"/>
<text class="t tc" x="552.5" y="148">Your app</text>
<rect class="f3" fill-opacity="0.25" x="493" y="166" width="119" height="32" rx="4"/>
<text class="t tc" x="552.5" y="186">OS libs, Python</text>
<rect class="f2" fill-opacity="0.25" x="340" y="212" width="280" height="32" rx="4"/>
<text class="t tc" x="480" y="232">Host Linux kernel + GPU driver</text>
<rect class="fm" x="340" y="250" width="280" height="32" rx="4"/>
<text class="t tc" x="480" y="270">Hardware: CPU, RAM, GPU</text>
<text class="ts tc" x="160" y="300">each VM boots its own kernel</text>
<text class="ts tc" x="480" y="300">all containers share the host kernel</text>
</svg>
<figcaption>Figure 1. Virtual machines and containers. A VM carries a whole operating system, kernel included, on virtual hardware. A container carries only the userland (libraries, Python, your code) and runs as an isolated process on the host's kernel. For GPUs this means the host's kernel driver is the one every container uses.</figcaption>
</figure>

Sharing the kernel has three consequences:

- **Linux only, same kernel.** A Linux container runs on a Linux kernel. macOS and Windows have other kernels, so Docker Desktop starts a small Linux VM there and runs the containers inside it.
- **Weaker isolation than a VM.** All containers use the same kernel, so a bug in it can let a process get out of its container and reach the host. Do not rely on a container alone to run code you do not trust.
- **The GPU driver comes from the host.** The image can carry the CUDA runtime, but not the kernel driver, which is a part of the running kernel. This is why the host driver must be new enough for the image (see [GPUs in containers](#gpus-in-containers)).

## Images and containers

The two words are easy to mix up:

- An **image** is a set of read-only files from which containers are started. It consists of **layers**, explained below, and a few settings, called metadata (environment variables, working directory, default command). It has a name and, after a colon, a **tag** that says which version it is. In `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` the tag names the versions of PyTorch, CUDA and cuDNN. Images are stored in a **registry**, a server from which you download ("pull") them. Examples are Docker Hub, NVIDIA's NGC at `nvcr.io`, GitHub's `ghcr.io`, or your institution's own registry.
- A **container** is one running (or stopped) instance of an image: the image's layers, a thin **writable layer** on top, and a process. Ten containers can run from one image at once; each gets its own writable layer.

In Python terms, an image is like a class and a container like an object made from it. A container can also be given a directory of the host, which is called *mounting* it. Everything a container writes outside such a mounted directory goes into its writable layer and disappears when the container is removed. So every new container starts from the same clean state. But a checkpoint written there disappears too, which is why [data and checkpoints](#bind-mounts-and-volumes) go into mounted directories.

### Layers and the build cache

An image is built from a text file with instructions, the **Dockerfile**. It starts from an existing image, the **base image**. Each instruction that changes files (`RUN` runs a command, `COPY` and `ADD` copy files in) produces one new layer that records only the difference from the layer below. A layer is identified by a *hash* of its content, a short code computed from all its bytes, so equal layers have equal hashes. Two images built on the same base therefore share its layers: they are downloaded and stored only once.

Figure 2 shows the layers of the image built in the next section. The bottom three come from the base image; their sizes are those Docker Hub lists for `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`.

<figure class="nb-fig">
<svg viewBox="0 0 640 316" width="640" role="img" aria-label="The layers of a project image: three base image layers, four layers from the project's Dockerfile, and a writable container layer on top">
<rect class="cm dash" x="110" y="30" width="330" height="30" rx="4"/>
<text class="t" x="120" y="50">Writable container layer</text>
<text class="ts" x="450" y="49">deleted with the container</text>
<rect class="f3" fill-opacity="0.25" x="110" y="64" width="330" height="30" rx="4"/>
<text class="t" x="120" y="84">COPY . .   (your code)</text>
<text class="ts" x="450" y="83">rebuilt when any code changes</text>
<rect class="f3" fill-opacity="0.25" x="110" y="98" width="330" height="30" rx="4"/>
<text class="t" x="120" y="118">RUN pip install -r requirements.txt</text>
<text class="ts" x="450" y="117">cached until requirements change</text>
<rect class="f3" fill-opacity="0.25" x="110" y="132" width="330" height="30" rx="4"/>
<text class="t" x="120" y="152">COPY requirements.txt .</text>
<text class="ts" x="450" y="151">keyed on the file's checksum</text>
<rect class="f3" fill-opacity="0.25" x="110" y="166" width="330" height="30" rx="4"/>
<text class="t" x="120" y="186">RUN apt-get install git</text>
<text class="ts" x="450" y="185">cached unless this line changes</text>
<rect class="f1" fill-opacity="0.25" x="110" y="208" width="330" height="30" rx="4"/>
<text class="t" x="120" y="228">/opt/conda: Python, PyTorch, CUDA libraries</text>
<text class="ts" x="450" y="227">3,300 MB compressed</text>
<rect class="f1" fill-opacity="0.25" x="110" y="242" width="330" height="30" rx="4"/>
<text class="t" x="120" y="262">apt packages of the base image</text>
<text class="ts" x="450" y="261">7 MB</text>
<rect class="f1" fill-opacity="0.25" x="110" y="276" width="330" height="30" rx="4"/>
<text class="t" x="120" y="296">Ubuntu 22.04 base</text>
<text class="ts" x="450" y="295">30 MB</text>
<line class="ax" x1="100" y1="64" x2="100" y2="196"/>
<line class="ax" x1="100" y1="208" x2="100" y2="306"/>
<text class="tb" x="92" y="126" text-anchor="end">your</text>
<text class="tb" x="92" y="142" text-anchor="end">Dockerfile</text>
<text class="tb" x="92" y="254" text-anchor="end">base</text>
<text class="tb" x="92" y="270" text-anchor="end">image</text>
</svg>
<figcaption>Figure 2. An image is a stack of read-only layers; a running container adds one writable layer on top. Metadata instructions (<code>ENV</code>, <code>WORKDIR</code>, <code>CMD</code>) add no files and are not drawn. The base image layers are downloaded once and shared by every image built <code>FROM</code> it. A change to one layer forces a rebuild of every layer above it, so the layers that change most often go on top.
<span class="nb-credit">Data: layer list and compressed sizes of <code>pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime</code> (linux/amd64) from the Docker Hub API, retrieved 8 December 2026. Figure drawn for this notebook.</span></figcaption>
</figure>

When you build again, Docker walks the Dockerfile from the top and reuses (marks `CACHED`) each layer whose instruction and inputs are unchanged. For `COPY` it compares the checksum of the copied files, a hash that changes when any file changes; for `RUN` it compares only the text of the command. At the **first** step that differs, the cache stops: that step and every step after it run again, even if they did not change.

Two consequences follow from the layered design. First, **order matters**: put slow steps that rarely change (system packages, `pip install`) before fast steps that change often (your code). Second, **deleting a file in a later layer does not shrink the image**: the file is still in the layer below and only hidden. So remove temporary files in the *same* `RUN` that created them.

**By hand.** Take the Dockerfile of the next section, in the order of Figure 2, and suppose `pip install` takes 6 minutes and everything else a few seconds.

1. You edit `train.py`. The steps up to `RUN pip install` are cached, because neither their text nor `requirements.txt` changed. Only `COPY . .` runs: the build takes seconds.
2. You add `einops` to `requirements.txt`. The `COPY requirements.txt .` checksum changes, so that step, `pip install` and `COPY . .` all rerun: 6 minutes.
3. Now suppose the Dockerfile does `COPY . .` *before* `pip install`. Every code edit changes the checksum of the copied files, the cache stops at that step, and `pip install` reruns. Ten small edits in a day cost 10 × 6 = 60 minutes of waiting, for an image with the same content.

## A Dockerfile for a PyTorch project

A project directory with `train.py`, `configs/` and `requirements.txt` needs only a few lines. Start from an image that already contains PyTorch and the CUDA libraries, so you do not install about 3 GB of packages yourself:

```dockerfile
# Base image: Ubuntu 22.04, Python, PyTorch 2.5.1 and the CUDA 12.4 runtime libraries
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

# Print Python output at once, so docker logs shows it
ENV PYTHONUNBUFFERED=1

# System packages in one RUN; apt's package lists are removed in the same layer
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Dependencies before code, so this slow layer stays cached while the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The code itself, last
COPY . .

CMD ["python", "train.py", "--config", "configs/base.yaml"]
```

Line by line:

- `FROM` names the base image, with an exact version tag. The `-runtime` variant has the CUDA libraries needed to run PyTorch; the `-devel` variant adds the CUDA compiler `nvcc` and the files it needs. You need it only if a package has CUDA code that must be compiled during the installation. On Docker Hub it is 7.4 GB compressed, and the `-runtime` variant 3.3 GB. NVIDIA's NGC images (`nvcr.io/nvidia/pytorch:YY.MM-py3`, with year and month as the version) and the plain CUDA images (`nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04`, on which you install PyTorch yourself) are the common alternatives.
- `ENV` sets an environment variable for the build and for every container. When Python does not write to a terminal, it first collects its output in memory (a buffer) and writes it out only when the buffer is full. So without `PYTHONUNBUFFERED=1` your log lines can appear minutes late.
- `RUN` executes a shell command during the build. `apt-get update` downloads lists of the available packages, which nobody needs after the installation. The download, the installation and the removal of the lists form one command and therefore one layer, so the lists are not stored in the image.
- `WORKDIR` sets (and creates) the directory that the following instructions and the container's process start in.
- `COPY src dest` copies files from the **build context** (the directory you pass to `docker build`) into the image. In `COPY . .` the first dot is the whole build context and the second the current directory in the image, here `/workspace`.
- `--no-cache-dir` tells pip not to keep the packages it downloaded, which would only make the layer larger.
- `CMD` is the default command when the container starts. Any command given to `docker run` replaces it. The list form (`["python", ...]`) runs Python directly as PID 1, so Python receives the signal that `docker stop` sends.

`docker stop` first sends SIGTERM, and after 10 seconds it kills the container. What `train.py` does in those 10 seconds depends on whether it has a handler for SIGTERM, a function of your program that runs when the signal arrives. Normally SIGTERM ends a program without a handler, but for PID 1 Linux ignores the signal in this case:

- Without a handler, the program keeps running until it is killed. If you start the container with `docker run --init`, a small helper program becomes PID 1 and passes the signal on to yours. Your program is then not PID 1, so it stops at once even without a handler.
- With a handler, `train.py` can save a checkpoint before it exits ([[Processes and Resources]] has the code). If saving takes longer than 10 seconds, allow more time: `docker stop -t 300 NAME`.

Leave `torch` out of `requirements.txt`: the base image already has a CUDA build of it. A plain `torch` line changes nothing, but a line with another version, such as `torch==2.6.0`, makes pip replace that build with the one from PyPI, pip's default package source. Such a line gets in easily when you copy the output of `pip freeze`, which lists all packages of an environment with their versions. Comments in a Dockerfile must be on their own lines; a `#` after an instruction is passed to it as an argument.

Next to the Dockerfile, put a `.dockerignore` file. It lists what Docker should leave out of the build context. `COPY . .` copies everything in the build context, so without this file a 50 GB `data/` folder ends up inside your image:

```text
.git
data/
runs/
checkpoints/
**/*.pt
**/__pycache__
.env
```

`**/` means "in any subdirectory". Unlike in `.gitignore`, a pattern without it matches only at the top of the build context: with a plain `*.pt`, the file `models/old.pt` would still be copied into the image.

## Building and running

```bash
docker build -t proj:v1 .        # build from the Dockerfile in . and name the image proj:v1
docker images proj               # list local images named proj, with sizes
docker history proj:v1           # the layers, the instruction that made each, and its size
```

Choose a tag that identifies the code, such as a version or the Git commit. `docker build -t proj:$(git rev-parse --short HEAD) .` uses the short ID of the current commit as the tag. Then you can later find the exact image that produced a result.

The first command below tests whether PyTorch in the container sees the GPUs. The last one starts a real training run in the background, on GPU 0:

```bash
docker run --rm --gpus all proj:v1 \
    python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"

mkdir -p runs   # if it is missing, Docker creates it, owned by root
docker run -d --name exp42 --gpus '"device=0"' --shm-size=16g \
    -v /data/cifar10:/data:ro \
    -v "$PWD/runs:/workspace/runs" \
    proj:v1 python train.py --data /data --out runs/exp42
```

- `--rm` removes the container when it exits; `-d` (detach) runs it in the background; `--name` gives it a name instead of a random one; `-it` (not used here) attaches your terminal for an interactive shell.
- `--gpus` says which GPUs the container may use ([below](#gpus-in-containers)).
- `--shm-size=16g` sets the size of the shared memory, through which the DataLoader workers pass their batches to the training process. Docker's default is 64 MB. One batch of 256 images of 3 × 224 × 224 numbers of 4 bytes is already 154 MB, and when the space runs out, loading crashes with "bus error".
- `-v host:container` mounts a host path into the container (next section). Here the program finds the dataset `/data/cifar10` of the host under `/data`.
- The words after the image name, `python train.py ...`, replace the `CMD`.

Then you watch and stop it with these commands:

```bash
docker ps                        # running containers (add -a to include stopped ones)
docker logs -f exp42             # follow its stdout and stderr, like tail -f
docker exec -it exp42 bash       # open a second shell inside the running container
docker stop exp42                # SIGTERM, then SIGKILL after 10 s
docker rm exp42                  # delete the stopped container and its writable layer
```

A stopped container that was not started with `--rm` keeps its writable layer until `docker rm`, so you can still copy out a file it wrote outside a mount, with `docker cp exp42:/workspace/out.pt .`.

## Bind mounts and volumes

Datasets do not belong in images: they are large, and their license may not allow you to pass them on with the image. Outputs must still be there when the container is gone. Both are therefore kept outside the container and mounted into it:

- A **bind mount**, `-v /host/path:/container/path`, makes a host directory appear inside the container. The container reads and writes the real host files. Add `:ro` (read-only) for datasets, so that a bug in your program cannot delete or change your data. Use an absolute host path; the longer `--mount type=bind,source=...,target=...` form does the same, but if the host directory does not exist, for example because of a typing error, it stops with an error message. `-v` creates an empty directory instead.
- A **named volume**, `-v hfcache:/cache`, is storage that Docker manages itself (under `/var/lib/docker/volumes` on the host). Here the volume is called `hfcache` and appears in the container as `/cache`. It stays when the container is removed. It suits files such as downloaded model weights, which every new container can use again and which you rarely need to see from the host.

A typical split: dataset as a read-only bind mount, run outputs (checkpoints, logs, metrics) as a writable bind mount into your project directory, and caches as a named volume or a bind mount on a large disk.

### User IDs and file ownership

Linux checks permissions by the user's number, the UID, and not by the name ([[Users, Permissions and Scripts]]). Unless the image says otherwise, the process in a Docker container runs as **root, UID 0**. Files it writes into a bind mount therefore belong to UID 0 on the host too, and without `sudo` you cannot delete your own checkpoints.

The usual fix is to run the container with your own user number (UID) and group number (GID), which `id -u` and `id -g` print:

```bash
mkdir -p runs   # must exist and be yours, or the container cannot write to it
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
    -e HOME=/workspace/runs \
    -v "$PWD/runs:/workspace/runs" \
    proj:v1 python train.py --out runs/exp43
```

Now the files on the host belong to you. Your UID is usually missing from the image's `/etc/passwd`, the file that lists the users. So a shell in the container may greet you with "I have no name!", and there is no home directory you can write to. pip and other libraries store downloaded files there. `-e HOME=/workspace/runs` therefore sets the home directory to a mounted one. The alternative is to create a user with your UID in the Dockerfile and switch to it with `USER`. Then the image fits only people with this UID.

## GPUs in containers

A container sees no GPU by default. The **NVIDIA Container Toolkit**, installed once on the host by an admin, connects the two: when a container starts with `--gpus`, it adds the files through which programs reach the GPUs (`/dev/nvidia0`, ...) to the container. It also mounts the host's `libcuda.so`, the part of the driver that programs call, and tools such as `nvidia-smi` into it.

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi   # all GPUs
docker run --rm --gpus 2 proj:v1 nvidia-smi                                 # always GPUs 0 and 1, busy or not
docker run --rm --gpus '"device=2,3"' proj:v1 nvidia-smi                    # GPUs 2 and 3 only
```

The double quotes inside the single quotes in the last line are needed because of the comma: without them Docker reads `3` as a separate option. Inside that container the two GPUs are numbered 0 and 1, so the code uses `cuda:0` and `cuda:1` whatever their host numbers are.

The image brings the CUDA runtime and libraries (cuBLAS for matrix products, cuDNN for neural network layers, NCCL for communication between GPUs), but the driver is the host's. The rule from [[CUDA, Drivers and Python Environments]] therefore still holds: **the host driver must be new enough for the CUDA version inside the image**. Two examples:

- An image with CUDA 12.4 runs on a host whose `nvidia-smi` reports 12.4 or newer. It usually also runs on one that reports 12.2, because the major version is the same.
- An image with CUDA 13 does not run on either of these CUDA 12 drivers: it needs driver 580 or newer. (On datacenter GPUs the `cuda-compat` package, which the `nvidia/cuda` images include, can lift this limit.)

What you see when the driver is too old depends on the versions of Docker and of the NVIDIA toolkit:

- With an older Docker or toolkit, an image built on `nvidia/cuda` can refuse to start, for example on a GeForce card (a consumer GPU), with a message such as `unsatisfied condition: cuda>=13.0`.
- With Docker 29.2 and toolkit 1.18 or later this check is usually skipped. The container starts, as other images do, and then fails when PyTorch first touches the GPU, with a warning that the driver is too old.

The fix is the same in both cases: an image with an older CUDA (for example a `cuda12.6` tag) or a driver upgrade on the host. Installing a driver inside the image does not help.

## Apptainer on shared clusters

Docker has a problem on shared machines. The `docker` command only passes your request to the Docker daemon, a program that runs all the time in the background, as root. Anyone who may use it (the members of the `docker` group) can start a container that mounts the whole disk of the host, `/`, and can then change any file as root. So whoever may use Docker has the power of root, and most clusters do not offer it.

**Apptainer** (called Singularity until the end of 2021; some clusters still have the old `singularity` command) was designed for this case. It has no root daemon, runs the container as **you**, with your own UID, and stores an image as a single read-only `.sif` file. It reads Docker images directly:

```bash
apptainer pull proj.sif docker://pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime   # Docker image -> one .sif file
apptainer exec --nv proj.sif python -c "import torch; print(torch.cuda.is_available())"
apptainer exec --nv --bind /scratch/$USER/data:/data proj.sif python train.py --data /data
apptainer shell --nv proj.sif                                                    # an interactive shell inside
```

The differences from Docker:

- `--nv` plays the role of `--gpus`: it binds the host's NVIDIA libraries and the GPUs the process may use into the container.
- Your home directory, the current directory and `/tmp` are mounted automatically; other paths need `--bind`. Files you write are owned by you, so the root-owned-checkpoint problem does not arise.
- The image is read-only. You cannot `pip install` into a running container; change the image instead.
- Your host environment variables pass into the container by default. For `CUDA_VISIBLE_DEVICES` this is what you want, but other variables can cause errors, as described next.

The errors come from Python packages on the host. If `PYTHONPATH`, a list of extra directories where Python looks for packages, is set there, or if you have packages in `~/.local` (from `pip install --user`), Python inside the container can load those instead of the packages in the image. When you suspect this:

1. Run with `--cleanenv`, which drops nearly all host variables.
2. Set the ones you still need with the prefix `APPTAINERENV_`. For example, `export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"` keeps your GPU selection. Use this line only if the variable is set on the host. If it is not, the line sets it to an empty value, which hides all GPUs.
3. Make Python ignore `~/.local` with `export APPTAINERENV_PYTHONNOUSERSITE=1`.

Apptainer can also build an image from its own kind of Dockerfile, a definition file (`apptainer build proj.sif proj.def`). The build installs system packages, which normally needs root. Without root, Apptainer uses its `--fakeroot` mode, in which the build only appears to run as root. This normally needs user namespaces (the separate user IDs from the beginning of this note), and not every cluster allows them. If it fails, build with Docker on a machine where you have it, save the image to a file, copy it to the cluster and convert it there.

```bash
docker save proj:v1 -o proj-v1.tar                              # on your workstation
apptainer build proj-v1.sif docker-archive://proj-v1.tar         # on the cluster
```

Pulling and converting take several minutes and a lot of temporary space; set the variables `APPTAINER_CACHEDIR` and `APPTAINER_TMPDIR` to directories on a large disk, so that these files do not fill your home directory. Some clusters, especially those built by NVIDIA, use another program, enroot, together with Pyxis, an extension of Slurm. There you name the image in the Slurm command, `srun --container-image=...`.

### With Slurm

Inside a batch job ([[Job Schedulers and Slurm]]) you start the container with `apptainer exec`, like any other command. This job asks for one GPU, 8 CPU cores and 32 GB of RAM for 12 hours:

```bash
#!/bin/bash
#SBATCH --job-name=exp42
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

srun apptainer exec --nv \
    --bind /scratch/$USER/data:/data \
    $HOME/images/proj-v1.sif \
    python train.py --data /data --out runs/$SLURM_JOB_ID
```

Slurm reserves the GPU and sets `CUDA_VISIBLE_DEVICES`; Apptainer passes that variable through, so the code sees exactly the GPUs the job was given. If you keep the `.sif` file together with your results, you can run the same software again later, because the file contains all of it except the driver.

## Pitfalls

- **Huge images.** A 20 GB image takes minutes to pull on every new machine and fills disks. Use the `-runtime` base unless you compile CUDA code, keep data and checkpoints out with `.dockerignore`, use `--no-cache-dir` for pip and clean apt lists in the same `RUN`. If you need a compiler only during the build, use a multi-stage build. Such a Dockerfile has two `FROM` lines: the first image compiles the code, and `COPY --from=` copies only the results into the second one, so the compiler is not in the final image. The PyTorch image itself is built this way, which is why its `/opt/conda` is a single layer in Figure 2.
- **Secrets in images.** Passwords and access keys do not belong in an image, because anyone who pulls the image can read them. A value set with `ENV WANDB_API_KEY=...` (the key of an experiment tracking service) or with `ARG`, a variable for the build, is stored in the image metadata, and `docker history` shows it. A key file that is copied in and deleted in a later layer is still in the earlier layer. Pass secrets when you start the container instead: `-e WANDB_API_KEY` copies the value from your shell, and `--env-file` reads a file that is not in Git. If the build itself needs a secret, for example the password of a private package server, use `docker build --secret` together with `RUN --mount=type=secret`, which does not store it in the image.
- **`latest` tags.** `FROM pytorch/pytorch:latest` means a different PyTorch after every new release, because the tag `latest` is then moved to the new image. The same Dockerfile can build a different image next month. Write an exact tag. To be fully certain, write the digest (`image@sha256:...`), the hash of the image itself, because even an exact tag can be moved to another image. Do not call your own images `latest` either, since the name does not tell you which code is inside.
- **Running as root.** The files in your project then belong to root, and an attacker who takes over the program is root inside the container. Use `--user` or a `USER` line, and remember that a member of the `docker` group has the power of root on the host.
- **Writes outside mounts.** A checkpoint written to `/workspace/ckpt.pt` when only `/workspace/runs` is mounted is lost with `--rm`, because it is in the writable layer. Print the output path at startup and check that it is under a mount.
- **Disk space.** Images, stopped containers and the build cache live under `/var/lib/docker`, usually on the system disk. (On a fresh install of Docker 29 or later, images and containers are under `/var/lib/containerd` instead.) `docker system df` shows how much. On a shared server remove only what is yours (`docker rm`, `docker rmi`). `docker builder prune` clears the build cache of every user on the machine, which makes their next builds slower, and `docker system prune` also deletes other users' stopped containers.

## Cheat sheet

| Command | What it does |
|---|---|
| `docker build -t NAME:TAG .` | build an image from `./Dockerfile` |
| `docker images` / `docker history IMAGE` | list images / show the layers of one |
| `docker run --rm -it IMAGE bash` | interactive shell in a fresh container |
| `docker run -d --name N --gpus '"device=0"' IMAGE CMD` | background run on GPU 0 |
| `-v /host:/ctr:ro`, `--shm-size=16g`, `--user "$(id -u):$(id -g)"` | read-only mount, DataLoader shared memory, your UID |
| `docker ps -a` | running and stopped containers |
| `docker logs -f N` | follow a container's output |
| `docker exec -it N bash` | second shell in a running container |
| `docker stop N` / `docker rm N` | stop / delete a container |
| `docker cp N:/path .` | copy a file out of a container |
| `docker system df` | disk used by images, containers, cache |
| `apptainer pull X.sif docker://IMAGE` | Docker image to Apptainer file |
| `apptainer exec --nv --bind /a:/b X.sif CMD` | run with GPUs and an extra mount |
| `apptainer build X.sif docker-archive://X.tar` | convert a `docker save` file |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague says a container is "a lightweight VM". What is right and what is wrong about that?</summary>

Right: it gives an isolated environment with its own filesystem, processes and network. "Lightweight" is also right, since no operating system has to boot and it starts in about a second. Wrong: there is no virtual hardware and no guest kernel. A container is a process on the host's kernel, isolated with namespaces and limited with cgroups, so it must be a Linux userland on a Linux kernel and it uses the host's GPU driver.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your Dockerfile runs `COPY . .` and then `RUN pip install -r requirements.txt`. Every small code change makes the build take 8 minutes. Why, and what is the fix?</summary>

Any code change alters the checksum of the files in `COPY . .`, so the cache stops at that step and every later step, including `pip install`, runs again. Copy `requirements.txt` alone and install from it first, then `COPY . .` last (see [Layers and the build cache](#layers-and-the-build-cache)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The host's `nvidia-smi` reports "CUDA Version: 12.2". Will an image built `FROM pytorch/pytorch:2.11.0-cuda13.0-cudnn9-runtime` use the GPUs?</summary>

No. The image brings the CUDA 13.0 runtime, but the driver comes from the host, and CUDA 13 needs driver 580 or newer. Use an image with CUDA 12, or have the admin upgrade the driver. (The `2.5.1-cuda12.4` image of this note usually works there, because the major version is the same.) Installing a driver inside the image does not help, because the kernel driver is the host's.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After a Docker run, `rm runs/exp42/ckpt.pt` fails with "Permission denied", although `runs/` is in your home directory. What happened?</summary>

The container ran as root (UID 0), so the directory `runs/exp42` that it created and the files in it belong to root on the host, and deleting a file needs write permission on its directory. Run containers with `--user "$(id -u):$(id -g)"` (or a `USER` line in the Dockerfile). To get the existing files back, somebody with root has to change their owner with `chown`. A container that runs as root can do this too.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You add `ENV HF_TOKEN=hf_...` to a Dockerfile, build, then remove the line and rebuild. Is the token safe?</summary>

In the new image, yes, but the old image still contains it in its metadata, and anyone who pulled or received the old image can read it with `docker history` or `docker inspect`. Cancel (revoke) the token on the website that issued it and create a new one. Pass secrets at run time with `-e` or `--env-file`, or at build time with `docker build --secret`, never with `ENV`, `ARG` or `COPY`.

</details>

## Learn more

- [Dockerfile reference](https://docs.docker.com/reference/dockerfile/): every instruction, including `RUN --mount=type=secret` and multi-stage builds.
- [Docker build cache](https://docs.docker.com/build/cache/): how cache keys are computed and how to order a Dockerfile to make use of them.
- [Docker documentation, Get started](https://docs.docker.com/get-started/): images, containers, volumes and bind mounts, with exercises.
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html): installation, the `--gpus` option and the environment variables that control GPU access.
- [Apptainer user documentation](https://apptainer.org/docs/user/latest/): running Docker images on clusters, `--nv`, bind paths, environment handling and building `.sif` files.
