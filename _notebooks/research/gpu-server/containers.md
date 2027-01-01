---
title: Containers and Docker
updated: 2027-01-01
order: 6
tags: [gpu-server, containers]
aliases: [Container, Docker, Docker Image, Dockerfile, Apptainer, Singularity]
---
> **Why it matters.** A Python environment pins your packages, but not the system libraries, the CUDA runtime or the operating system below them. A container packs all of that into one image that runs the same on your workstation, on a cloud machine and on a cluster, so "it works on my machine" becomes "it works in this image". Containers are also how most clusters and inference services expect software to arrive. A little understanding of images, layers, mounts and user IDs saves the usual first-week troubles: 20 GB images, rebuilds that take an hour, checkpoints owned by root and GPUs the container cannot see.

**Builds on:** [[CUDA, Drivers and Python Environments]] · [[Processes and Resources]] · [[Users, Permissions and Scripts]] · [[Job Schedulers and Slurm]]<br>**Leads to:** [[Inference Serving]] · [[Experiments and Statistics]] · [[Git on the Command Line]]
{: .nb-path}

## What a container is

A **container** is an ordinary Linux process (or a group of processes) that the kernel has put in a box. Two kernel features build the box:

- **Namespaces** give the process its own view of the system: its own filesystem tree (mount namespace), its own process numbers, in which your program is PID 1 (PID namespace), its own hostname, network interfaces and, optionally, its own user IDs.
- **Control groups** (cgroups) limit what it may use: CPU cores, memory, which devices it may open.

The filesystem the process sees comes from an **image**: a packed directory tree with an Ubuntu (or other) userland, Python, the CUDA runtime libraries, your packages and your code. Inside the box `ls /` shows that tree, not the host's.

From the host, a container is still a process. `ps aux` on the host lists it (with a different PID), `nvidia-smi` shows its GPU memory, and `docker stop` sends it SIGTERM and, after 10 seconds, SIGKILL, exactly as in [[Processes and Resources]]. Nothing is emulated, so code inside runs at full speed and a container starts in about a second.

### Not a virtual machine

A **virtual machine** (VM) is a different idea. A hypervisor presents virtual hardware, and each VM boots its own full operating system, kernel included. Figure 1 puts the two side by side.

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

Sharing the kernel has three consequences worth remembering:

- **Linux only, same kernel.** A Linux container runs on a Linux kernel. Docker Desktop on macOS and Windows quietly starts a small Linux VM and runs the containers inside it.
- **Weaker isolation than a VM.** A kernel bug can let a process escape its box, so a container is a packaging tool first and a security boundary second.
- **The GPU driver comes from the host.** The image can carry the CUDA runtime, but not the kernel driver. This is why the host driver must be new enough for the image (see [GPUs in containers](#gpus-in-containers)).

## Images and containers

The two words are easy to mix up:

- An **image** is a read-only template: a stack of filesystem **layers** plus a little metadata (environment variables, working directory, default command). It has a name and a **tag**, such as `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`, and is stored in a **registry** (Docker Hub, NVIDIA's NGC at `nvcr.io`, GitHub's `ghcr.io`, or your institution's own).
- A **container** is one running (or stopped) instance of an image: the image's layers, a thin **writable layer** on top, and a process. Ten containers can run from one image at once; each gets its own writable layer.

The analogy from programming fits: an image is a class, a container is an object. Everything a container writes outside a mounted directory goes into its writable layer and disappears when the container is removed. This is a feature: every run starts from the same clean state. It is also the classic way to lose a checkpoint, which is why [data and checkpoints](#bind-mounts-and-volumes) go on mounts.

### Layers and the build cache

An image is built from a recipe, the **Dockerfile**. Each instruction that changes files (`RUN`, `COPY`, `ADD`) produces one new layer that records only the difference from the layer below. Layers are identified by a hash of their content, so two images built on the same base share its layers on disk and in downloads.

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

When you build again, Docker walks the Dockerfile from the top and reuses (marks `CACHED`) each layer whose instruction and inputs are unchanged. For `COPY` the input is the checksum of the copied files; for `RUN` it is the command text. At the **first** step that differs, the cache stops: that step and every step after it run again, even if they did not change.

Two consequences follow from the layered design. First, **order matters**: put slow steps that rarely change (system packages, `pip install`) before fast steps that change often (your code). Second, **deleting a file in a later layer does not shrink the image**: the file still sits in the layer below, merely hidden. Clean up in the *same* `RUN` that created the mess.

**By hand.** Take the Dockerfile of the next section, in the order of Figure 2, and suppose `pip install` takes 6 minutes and everything else a few seconds.

1. You edit `train.py`. The steps up to `RUN pip install` are cached, because neither their text nor `requirements.txt` changed. Only `COPY . .` runs: the build takes seconds.
2. You add `einops` to `requirements.txt`. The `COPY requirements.txt .` checksum changes, so that step, `pip install` and `COPY . .` all rerun: 6 minutes.
3. Now imagine a careless Dockerfile that does `COPY . .` *before* `pip install`. Every code edit changes the checksum of the copied files, the cache breaks at that step, and `pip install` reruns. Ten small edits in a day cost an hour of waiting, for the same final image.

## A Dockerfile for a PyTorch project

A project directory with `train.py`, `configs/` and `requirements.txt` needs only a few lines. Start from an image that already contains PyTorch and the CUDA libraries, so you do not rebuild 3 GB of wheels yourself:

```dockerfile
# Base image: Ubuntu 22.04, Python, PyTorch 2.5.1 and the CUDA 12.4 runtime libraries
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

# Print Python output at once, so docker logs shows it
ENV PYTHONUNBUFFERED=1

# System packages in one RUN, with the apt lists removed in the same layer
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

- `FROM` names the base image, with an exact version tag. The `-runtime` variant has the CUDA libraries needed to run PyTorch; the `-devel` variant adds the compiler `nvcc` and headers, needed only to compile CUDA extensions, and on Docker Hub it is 7.4 GB compressed against 3.3 GB. NVIDIA's NGC images (`nvcr.io/nvidia/pytorch:YY.MM-py3`) and the plain CUDA images (`nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04`, on which you install PyTorch yourself) are the common alternatives.
- `ENV` sets an environment variable for the build and for every container. Python buffers its output when it is not writing to a terminal, so without `PYTHONUNBUFFERED=1` your log lines can appear minutes late.
- `RUN` executes a shell command during the build. `apt-get update`, the install and the removal of the package lists form one command, hence one layer, so the lists never enter the image.
- `WORKDIR` sets (and creates) the directory that the following instructions and the container's process start in.
- `COPY src dest` copies files from the **build context** (the directory you pass to `docker build`) into the image. `--no-cache-dir` keeps pip's download cache out of the layer.
- `CMD` is the default command when the container starts. Any command given to `docker run` replaces it. The list form (`["python", ...]`) runs Python directly as PID 1, so Python receives the signal that `docker stop` sends.

`docker stop` first sends SIGTERM, and after 10 seconds it kills the container. What `train.py` does in those 10 seconds depends on whether it has a handler for SIGTERM, because Linux ignores this signal for a PID 1 that has none:

- Without a handler, the program keeps running until it is killed. If you start the container with `docker run --init`, a small init process becomes PID 1 instead, and then a program without a handler stops at once.
- With a handler, `train.py` can save a checkpoint before it exits ([[Processes and Resources]] has the code). If saving takes longer than 10 seconds, allow more time: `docker stop -t 300 NAME`.

Leave `torch` out of `requirements.txt`: the base image already has a CUDA build of it. A plain `torch` line changes nothing, but a pinned one such as `torch==2.6.0` (easily copied in from a `pip freeze`) makes pip replace that build with the one from PyPI. Comments in a Dockerfile must be on their own lines; a `#` after an instruction is passed to it as an argument.

Next to the Dockerfile, put a `.dockerignore` file. Everything in the build context is sent to the builder and `COPY . .` copies all of it, so without this file a 50 GB `data/` folder ends up inside your image:

```text
.git
data/
runs/
checkpoints/
**/*.pt
**/__pycache__
.env
```

Unlike in `.gitignore`, a pattern without `**/` in front matches only at the top of the build context: a plain `*.pt` would let `models/old.pt` through.

## Building and running

```bash
docker build -t proj:v1 .        # build from the Dockerfile in . and name the image proj:v1
docker images proj               # list local images named proj, with sizes
docker history proj:v1           # the layers, the instruction that made each, and its size
```

Tag images with something that identifies the code, such as a version or the Git commit (`docker build -t proj:$(git rev-parse --short HEAD) .`), so a result can be traced to the exact image that produced it.

A first test, then a real training run in the background:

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
- `--shm-size=16g` enlarges the shared memory that DataLoader workers use; Docker's default of 64 MB can make multi-worker loading crash with "bus error".
- `-v host:container` mounts a host path into the container (next section).
- The words after the image name replace the `CMD`.

Then you manage it like any process:

```bash
docker ps                        # running containers (add -a to include stopped ones)
docker logs -f exp42             # follow its stdout and stderr, like tail -f
docker exec -it exp42 bash       # open a second shell inside the running container
docker stop exp42                # SIGTERM, then SIGKILL after 10 s
docker rm exp42                  # delete the stopped container and its writable layer
```

A stopped container that was not started with `--rm` keeps its writable layer until `docker rm`, so a file it wrote outside a mount can still be rescued with `docker cp exp42:/workspace/out.pt .`.

## Bind mounts and volumes

Datasets do not belong in images (they are large, change on their own schedule and may be licensed), and outputs must outlive the container. Both go through mounts:

- A **bind mount**, `-v /host/path:/container/path`, makes a host directory appear inside the container. The container reads and writes the real host files. Add `:ro` for read-only, which is the right default for datasets: a bug cannot delete your data. Use an absolute host path; the longer `--mount type=bind,source=...,target=...` form does the same and fails loudly if the source does not exist, instead of creating an empty directory.
- A **named volume**, `-v hfcache:/cache`, is storage that Docker manages itself (under `/var/lib/docker/volumes` on the host). It survives containers and suits caches such as downloaded model weights, which you rarely need to see from the host.

A typical split: dataset as a read-only bind mount, run outputs (checkpoints, logs, metrics) as a writable bind mount into your project directory, and caches as a named volume or a bind mount on a large disk.

### User IDs and file ownership

Linux checks permissions by number, not by name ([[Users, Permissions and Scripts]]). Unless the image says otherwise, the process in a Docker container runs as **root, UID 0**. Files it writes into a bind mount therefore belong to root on the host, and you cannot delete your own checkpoints without `sudo`.

The usual fix is to run the container as your own UID and GID:

```bash
mkdir -p runs   # must exist and be yours, or the container cannot write to it
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
    -e HOME=/workspace/runs \
    -v "$PWD/runs:/workspace/runs" \
    proj:v1 python train.py --out runs/exp43
```

Now files appear on the host owned by you. Your UID usually has no entry in the image's `/etc/passwd`, so the shell prompt may say "I have no name!" and there is no writable home directory; pointing `HOME` (or cache variables such as `HF_HOME`) at a mounted directory gives pip and other libraries somewhere to write. The alternative is to create a user with your UID in the Dockerfile and switch to it with `USER`, which bakes the UID into the image.

## GPUs in containers

A container sees no GPU by default. The **NVIDIA Container Toolkit**, installed once on the host by an admin, connects the two: when a container starts with `--gpus`, it adds the GPU device files (`/dev/nvidia0`, ...) to the container and mounts the host's user-mode driver library `libcuda.so` and tools such as `nvidia-smi` into it.

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi   # all GPUs
docker run --rm --gpus 2 proj:v1 nvidia-smi                                 # always GPUs 0 and 1, busy or not
docker run --rm --gpus '"device=2,3"' proj:v1 nvidia-smi                    # GPUs 2 and 3 only
```

The quoting in the last line is needed because of the comma. Inside that container the two GPUs are numbered 0 and 1, so the code uses `cuda:0` and `cuda:1` whatever their host numbers are.

The image brings the CUDA runtime and libraries (cuBLAS, cuDNN, NCCL), but the driver is the host's. The rule from [[CUDA, Drivers and Python Environments]] therefore still holds: **the host driver must be new enough for the CUDA version inside the image**. Two examples:

- An image with CUDA 12.4 runs on a host whose `nvidia-smi` reports 12.4 or newer. It usually also runs on one that reports 12.2, because the major version is the same.
- An image with CUDA 13 does not run on either of these CUDA 12 drivers: it needs driver 580 or newer. (On datacenter GPUs the `cuda-compat` package, which the `nvidia/cuda` images include, can lift this limit.)

What you see when the driver is too old depends on your Docker version:

- With an older Docker or toolkit, an image built on `nvidia/cuda` can refuse to start, for example on a GeForce card, with a message such as `unsatisfied condition: cuda>=13.0`.
- With Docker 29.2 and toolkit 1.18 or later this check is usually skipped. The container starts, as other images do, and then fails when PyTorch first touches the GPU, with a warning that the driver is too old.

The fix is the same in both cases: an image with an older CUDA (for example a `cuda12.6` tag) or a driver upgrade on the host. Installing a driver inside the image does not help.

## Apptainer on shared clusters

Docker has a weak spot on shared machines: the Docker daemon runs as root, and anyone in the `docker` group can start a container that mounts `/` from the host and edits any file as root. Being allowed to use Docker is equivalent to having root, so most clusters do not offer it.

**Apptainer** (called Singularity until the end of 2021; some clusters still have the old `singularity` command) was designed for this case. It has no root daemon, runs the container as **you**, with your own UID, and stores an image as a single read-only `.sif` file. It reads Docker images directly:

```bash
apptainer pull proj.sif docker://pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime   # Docker image -> one .sif file
apptainer exec --nv proj.sif python -c "import torch; print(torch.cuda.is_available())"
apptainer exec --nv --bind /scratch/$USER/data:/data proj.sif python train.py --data /data
apptainer shell --nv proj.sif                                                    # an interactive shell inside
```

The differences from Docker are mostly convenient:

- `--nv` plays the role of `--gpus`: it binds the host's NVIDIA libraries and the GPUs the process may use into the container.
- Your home directory, the current directory and `/tmp` are mounted automatically; other paths need `--bind`. Files you write are owned by you, so the root-owned-checkpoint problem does not arise.
- The image is read-only. You cannot `pip install` into a running container; change the image instead.
- Your host environment variables pass into the container by default. That is handy for `CUDA_VISIBLE_DEVICES`, but it can also cause errors, as described next.

The errors come from Python packages on the host. If `PYTHONPATH` is set there, or if you have packages in `~/.local` (from `pip install --user`), Python inside the container can load those instead of the packages in the image. When you suspect this:

1. Run with `--cleanenv`, which drops nearly all host variables.
2. Set the ones you still need with the prefix `APPTAINERENV_`. For example, `export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"` keeps your GPU selection. Use this line only if the variable is set on the host: if it is not, the line hides all GPUs.
3. Make Python ignore `~/.local` with `export APPTAINERENV_PYTHONNOUSERSITE=1`.

Building your own image from a definition file (`apptainer build proj.sif proj.def`) can work without root: Apptainer then uses its `--fakeroot` mode by itself, which normally needs Linux user namespaces. Not every cluster allows them. A route that always works: build with Docker on a machine where you have it, save the image to a file, copy it over and convert it.

```bash
docker save proj:v1 -o proj-v1.tar                              # on your workstation
apptainer build proj-v1.sif docker-archive://proj-v1.tar         # on the cluster
```

Pulling and converting take several minutes and a lot of temporary space; `APPTAINER_CACHEDIR` and `APPTAINER_TMPDIR` move them off a small home directory. Some clusters, especially those built by NVIDIA, use enroot with the Pyxis plugin instead, where `srun --container-image=...` plays the same role.

### With Slurm

Inside a batch job ([[Job Schedulers and Slurm]]) the container is just the command you run:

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

Slurm reserves the GPU and sets `CUDA_VISIBLE_DEVICES`; Apptainer passes that variable through, so the code sees exactly the GPUs the job was given. Keeping the `.sif` file next to the results of a paper freezes its whole software environment in one file.

## Pitfalls

- **Huge images.** A 20 GB image takes minutes to pull on every new machine and fills disks. Use the `-runtime` base unless you compile CUDA code, keep data and checkpoints out with `.dockerignore`, use `--no-cache-dir` for pip and clean apt lists in the same `RUN`. A multi-stage build (build in one `FROM` stage, `COPY --from=` only the results into a slim final stage) removes compilers from the final image; the PyTorch image itself is built this way, which is why its `/opt/conda` arrives as one copied layer.
- **Secrets in images.** An `ENV WANDB_API_KEY=...` or `ARG` value is stored in the image metadata, and `docker history` shows it; a token file copied in and deleted in a later layer is still in the earlier layer. Anyone who pulls the image gets the secret. Pass secrets at run time instead (`-e WANDB_API_KEY` copies the value from your shell, `--env-file` reads a file that is not in Git), and for build-time secrets such as a private package index use BuildKit's `--secret` flag with `RUN --mount=type=secret`.
- **`latest` tags.** `FROM pytorch/pytorch:latest` means a different PyTorch every time the tag moves, so the same Dockerfile builds a different image next month. Pin exact tags; for full certainty, pin the digest (`image@sha256:...`), which can never change. Do not call your own images `latest` either.
- **Running as root.** Root-owned files in your project, and a process that, if compromised, is root in the container. Use `--user` or a `USER` line, and remember that the `docker` group is root on the host.
- **Writes outside mounts.** A checkpoint written to `/workspace/ckpt.pt` when only `/workspace/runs` is mounted is lost with `--rm`. Print the output path at startup and check that it is under a mount.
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

Right: it gives an isolated environment with its own filesystem, processes and network, and it is much cheaper to start. Wrong: there is no virtual hardware and no guest kernel. A container is a process on the host's kernel, isolated with namespaces and limited with cgroups, so it must be a Linux userland on a Linux kernel and it uses the host's GPU driver.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your Dockerfile runs `COPY . .` and then `RUN pip install -r requirements.txt`. Every small code change makes the build take 8 minutes. Why, and what is the fix?</summary>

Any code change alters the checksum of the files in `COPY . .`, so the cache breaks at that step and every later step, including `pip install`, runs again. Copy `requirements.txt` alone and install from it first, then `COPY . .` last (see [Layers and the build cache](#layers-and-the-build-cache)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The host's `nvidia-smi` reports "CUDA Version: 12.2". Will an image built `FROM pytorch/pytorch:2.11.0-cuda13.0-cudnn9-runtime` use the GPUs?</summary>

No. The image brings the CUDA 13.0 runtime, but the driver comes from the host, and CUDA 13 needs driver 580 or newer. Use an image with CUDA 12, or have the admin upgrade the driver. (The `2.5.1-cuda12.4` image of this note usually works there, because the major version is the same.) Installing a driver inside the image does not help, because the kernel driver is the host's.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After a Docker run, `rm runs/exp42/ckpt.pt` fails with "Permission denied", although `runs/` is in your home directory. What happened?</summary>

The container ran as root (UID 0), so the directory `runs/exp42` that it created and the files in it belong to root on the host, and deleting a file needs write permission on its directory. Run containers with `--user "$(id -u):$(id -g)"` (or a `USER` line in the Dockerfile). The existing files need someone with root, for example a container that runs `chown` on them.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You add `ENV HF_TOKEN=hf_...` to a Dockerfile, build, then remove the line and rebuild. Is the token safe?</summary>

In the new image, yes, but the old image still contains it in its metadata, and anyone who pulled or received the old image can read it with `docker history` or `docker inspect`. Revoke the token. Pass secrets at run time with `-e` or `--env-file`, or at build time with BuildKit secret mounts, never with `ENV`, `ARG` or `COPY`.

</details>

## Learn more

- [Dockerfile reference](https://docs.docker.com/reference/dockerfile/): every instruction, including `RUN --mount=type=secret` and multi-stage builds.
- [Docker build cache](https://docs.docker.com/build/cache/): how cache keys are computed and how to order a Dockerfile to make use of them.
- [Docker documentation, Get started](https://docs.docker.com/get-started/): images, containers, volumes and bind mounts, with exercises.
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html): installation, the `--gpus` option and the environment variables that control GPU access.
- [Apptainer user documentation](https://apptainer.org/docs/user/latest/): running Docker images on clusters, `--nv`, bind paths, environment handling and building `.sif` files.
