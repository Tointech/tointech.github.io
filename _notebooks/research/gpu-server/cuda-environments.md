---
title: CUDA, Drivers and Python Environments
updated: 2027-01-01
order: 4
tags: [gpu-server, environments]
aliases: [CUDA Version, conda, venv, uv, Driver]
---

> **Why it matters.** "It worked yesterday", "it works on my laptop", "`torch.cuda.is_available()` is False": most lost days on a new server are version problems, not ML problems. They become easy once you see the CUDA stack as layers with different owners: the driver belongs to the machine, everything above it belongs to your project environment. With one environment per project, pinned versions and a container when needed, a result from last year can be rerun next year.

**Builds on:** [[Monitoring GPUs]] · [[The Shell and the Filesystem]] · [[Users, Permissions and Scripts]] · [[How a GPU Works]]<br>**Leads to:** [[Job Schedulers and Slurm]] · [[Collective Communication]] · [[Git on the Command Line]] · [[Containers and Docker]] · [[PyTorch Essentials]]
{: .nb-path}

## The layers of the CUDA stack

When `model.cuda()` runs, your request passes down through several pieces of software before it reaches the GPU. Each piece has a version, and each comes from a different place:

- **The GPU** has a *compute capability*, a version number for its instruction set: 7.0 for V100, 8.0 for A100, 8.6 for the RTX A5000/A6000 and RTX 3090, 8.9 for RTX 4090 and L40, 9.0 for H100. Compiled GPU code is written for specific compute capabilities (named `sm_80`, `sm_86`, `sm_90`, ...).
- **The kernel driver** (`nvidia.ko`) is a module of the Linux kernel. It talks to the hardware, manages GPU memory and schedules work from different processes.
- **The user-mode driver** (`libcuda.so`) is the library programs call; its interface is the **CUDA driver API**. It is installed together with the kernel driver, as one *driver package*, and the two must have exactly the same version.
- **The CUDA runtime** (`libcudart.so`) is a friendlier layer over the driver API, and the **CUDA libraries** sit beside it: cuBLAS (matrix multiplication), cuDNN (convolutions, attention and other neural-network kernels), NCCL (communication between GPUs, see [[Collective Communication]]). These are the "CUDA 12.1" or "CUDA 11.8" that people talk about.
- **The CUDA toolkit** is the developer kit: the runtime and libraries plus the compiler `nvcc` and headers. You need `nvcc` only to *compile* CUDA code: a custom CUDA extension, or a package such as flash-attn built from source.
- **PyTorch** is compiled against one specific CUDA version, and the PyTorch wheels (ready-built package files) you install with pip **bring their own copy** of the runtime, cuBLAS, cuDNN and NCCL as Python packages (named like `nvidia-cublas-cu12`).

<figure class="nb-fig">
<svg viewBox="0 0 600 324" width="600" role="img" aria-label="The CUDA software stack from GPU hardware up to your code, with who installs each layer">
<text class="tb" x="20" y="18">layer</text>
<text class="tb" x="370" y="18">who provides it</text>
<rect class="f3" fill-opacity="0.25" x="20" y="30" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="44">Your code</text>
<text class="ts" x="28" y="58">train.py, notebooks</text>
<text class="t" x="370" y="52">you</text>
<rect class="f3" fill-opacity="0.25" x="20" y="70" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="84">PyTorch</text>
<text class="ts" x="28" y="98">torch.__version__, e.g. 2.5.1+cu121</text>
<text class="t" x="370" y="92">your env (venv, conda, uv)</text>
<rect class="f3" fill-opacity="0.25" x="20" y="110" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="124">CUDA runtime + libraries</text>
<text class="ts" x="28" y="138">libcudart, cuBLAS, cuDNN, NCCL</text>
<text class="t" x="370" y="132">your env (wheel or container)</text>
<rect class="fm" fill-opacity="0.25" x="20" y="150" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="164">CUDA toolkit compiler (optional)</text>
<text class="ts" x="28" y="178">nvcc: only to build CUDA code</text>
<text class="t" x="370" y="172">system, module or conda</text>
<rect class="f2" fill-opacity="0.25" x="20" y="190" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="204">User-mode driver</text>
<text class="ts" x="28" y="218">libcuda.so: the CUDA driver API</text>
<text class="t" x="370" y="212">admin (driver package)</text>
<rect class="f2" fill-opacity="0.25" x="20" y="230" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="244">Kernel driver</text>
<text class="ts" x="28" y="258">nvidia.ko kernel module</text>
<text class="t" x="370" y="252">admin (driver package)</text>
<rect class="f1" fill-opacity="0.25" x="20" y="270" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="284">GPU hardware</text>
<text class="ts" x="28" y="298">compute capability, e.g. sm_80 for A100</text>
<text class="t" x="370" y="292">the machine</text>
<path class="c2 thick" d="M358,192 L358,262"/>
<path class="c3 thick" d="M358,72 L358,142"/>
</svg>
<figcaption>Figure 1. The CUDA stack. Green layers live in your project environment and you can change them freely; orange layers belong to the machine and only an admin can change them. nvidia-smi reports the orange layers; torch.version.cuda reports the runtime bundled in the green ones.</figcaption>
</figure>

The consequence is the most useful fact in this note: **to train with PyTorch you need only the driver on the machine.** You do not need a system-wide CUDA toolkit, and if one is installed, PyTorch ignores it. Everything green in Figure 1 lives in your project environment and you can change it without asking anyone.

The price is size: those bundled libraries are large, and every environment that installs PyTorch gets its own copy. Figure 2 adds up what `pip install torch` downloads on Linux, from the package metadata on PyPI.

<figure class="nb-fig">
<img src="/assets/img/notebook/cuda-environments-wheel-sizes.png" alt="Two panels. a: horizontal bars of the download size of each wheel that pip install torch==2.5.1 fetches on Linux x86_64: torch itself 906 MB, then the nvidia CUDA libraries cudnn 665 MB, cublas 363, cufft 211, cusparse 207, nccl 189, cusolver 128, curand 56 and several small ones, plus triton 210 MB; 3.00 GB in total, 1.88 GB of it nvidia libraries. b: stacked bars of the same total for every release from 2.0 to 2.15, split into the torch wheel, the nvidia libraries and triton, each bar labelled with the CUDA version it bundles; totals rise from 2.3 GB for 2.0 (CUDA 11.7) to between 3.9 and 4.1 GB for 2.8 to 2.10 (CUDA 12.8), drop to 2.7 GB with the CUDA 13.0 builds of 2.11 and reach 3.0 GB for 2.15 (CUDA 13.2)." loading="lazy">
<figcaption>Figure 2. What <code>pip install torch</code> downloads on Linux. (a) Version 2.5.1: PyTorch itself is 906 MB, and the CUDA libraries that come with it add 1.88 GB. These are the green layers of Figure 1, so no CUDA toolkit is needed on the machine. (b) The same total for every release from 2.0 on: between 2.3 and 4.1 GB for each new environment, which is one reason to delete old ones. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: PyPI package metadata for torch, nvidia-* and triton (public JSON API and wheel metadata files), retrieved 6 December 2026. Figure drawn for this notebook (computed).</span></figcaption>
</figure>

### Three version numbers that are not the same

Three commands each print a "CUDA version", and they answer different questions:

```bash
nvidia-smi              # header: "CUDA Version: 12.4" = the NEWEST CUDA this driver fully supports
                        # (drivers from the 610 branch on print it as "CUDA UMD Version")
nvcc --version          # the toolkit compiler on your PATH, if any ("command not found" is fine)
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# 2.5.1+cu121 12.1 True   = PyTorch version, the CUDA it was built with and bundles, and whether it found a GPU
```

On a healthy server these often disagree, for example driver "12.4", nvcc "11.8" (an old toolkit nobody removed) and PyTorch "12.1". That is fine. What matters is that the driver is new enough for the CUDA your PyTorch uses. The driver is always new enough when PyTorch's number is not above the driver's, as here: 12.1 ≤ 12.4. (A newer minor version usually works too; the next section has the exact rule.) nvcc matters only when you compile something, and then it should match PyTorch's CUDA major version (12 with 12), because PyTorch's extension builder refuses to mix major versions.

## The compatibility rule

NVIDIA keeps the driver **backward compatible**: a newer driver runs programs built with any older CUDA. A driver whose nvidia-smi says 12.4 runs PyTorch built for CUDA 12.1, 11.8 or 11.3. The reverse does not hold in general: a CUDA 12 driver cannot run PyTorch built for CUDA 13.

Within one major version NVIDIA adds **minor version compatibility**: software built with any CUDA 12.x runs on any driver at or above the first 12.x driver (version 525.60.13 on Linux), with some features unavailable. For 11.x the floor is 450.80.02, and for 13.x it is 580.65.06.

Take a server whose nvidia-smi says 12.2. The two rules give:

| PyTorch built for | Does it run? | Why |
|---|---|---|
| CUDA 11.8 | yes | older than 12.2 |
| CUDA 12.1 | yes | older than 12.2 |
| CUDA 12.4 | usually | newer than 12.2, but the same major version |
| CUDA 13.0 | no | newer major version |

In the third row, two things can still fail: a call that needs a newer driver feature, or an extension that ships its code as PTX, an intermediate form that the driver must first compile for the GPU. The table also shows why "driver too old" errors are now mostly about the *major* version: CUDA 13 software on a CUDA 12 driver.

There is also a **forward compatibility** package (`cuda-compat`) that lets a newer CUDA run on an older driver, but it works only on datacenter GPUs and needs to be set up by an admin or a container. In practice:

- **The driver is the admin's decision**, and on shared servers it is upgraded rarely, because an upgrade needs a reboot and stops everyone's jobs.
- **You pick the PyTorch build to match the driver.** The safe choice is the newest CUDA variant that is not above the version nvidia-smi prints. If nvidia-smi says 12.2, that is `cu121`, PyTorch's name for its CUDA 12.1 build. A later 12.x build such as `cu126` usually works as well; `cu130` does not.
- **A plain `pip install torch` may be too new for your server.** On Linux it has installed a CUDA 13 build since PyTorch 2.11 (March 2026), and that needs driver 580 or newer. If your driver is a CUDA 12 one, install from the `cu126` index (for a Blackwell card, from `cu128`). PyTorch 2.14 is the last release that has it.
- **New GPUs need new builds, and old GPUs need old ones.** Software must contain code compiled for the GPU's compute capability. An old PyTorch built before H100 existed has no `sm_90` code, and Blackwell GPUs need wheels built with CUDA 12.8 or newer. In the other direction, the CUDA 13 wheels have no code for Volta (V100) and older cards.

You can ask PyTorch which GPUs its build supports and what it sees:

```python
import torch
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))  # e.g. NVIDIA A100-SXM4-80GB (8, 0)
print(torch.cuda.get_arch_list())        # compute capabilities compiled in, e.g. ['sm_50', ..., 'sm_80', 'sm_86', 'sm_90']
print(torch.backends.cudnn.version())    # cuDNN bundled with this PyTorch
print(torch.cuda.nccl.version())         # NCCL bundled with this PyTorch
```

When you report a problem (to an admin, in a GitHub issue), paste the output of PyTorch's own report, which collects all of this plus the OS, driver and pip packages:

```bash
python -m torch.utils.collect_env
```

## Why one environment per project

A Python **environment** is a directory with its own Python interpreter and its own installed packages. Activating it puts its `bin/` directory first in your `PATH`, the list of directories the shell searches for commands ([[The Shell and the Filesystem]]), so `python` and `pip` now mean the ones inside it:

```bash
which python      # before activation: /usr/bin/python, or nothing (Ubuntu comes with python3 only)
source .venv/bin/activate
which python      # after: /home/alice/proj/.venv/bin/python
```

Why not install everything into one place? Because projects disagree. Project A needs `transformers` 4.40 and PyTorch 2.1 (the version its paper used); project B needs the latest of both. With a single environment, upgrading for B silently changes the numbers A produces, or breaks it. One environment per project (often one per paper) isolates them, and deleting an environment cannot hurt anything else. Never `sudo pip install`: it writes into the system Python that Ubuntu's own tools depend on (recent Ubuntu releases refuse it with an "externally-managed-environment" error for exactly this reason).

There are three common tools. They all solve isolation; they differ in speed and in what they can install.

### venv

```bash
python3 -m venv .venv                 # create an environment in the folder .venv (Ubuntu: needs the python3-venv package)
source .venv/bin/activate             # activate it in this shell; the prompt shows (.venv)
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121   # use the index URL the PyTorch Get Started page gives you
python -m pip install -r requirements.txt
deactivate                            # leave the environment
```

In the `torch` line, `--index-url` tells pip which server to download from. PyTorch keeps a separate index for each CUDA version, and the end of the URL names it: `cu121` is CUDA 12.1. Choose it with the compatibility rule above.

`python -m pip` instead of plain `pip` guarantees that pip installs into the Python you are running, not into another one that happens to be earlier on the `PATH`. venv uses whatever Python version the system has; it cannot install a different one.

### conda and mamba

conda manages environments that contain **their own Python version and non-Python libraries** (compilers, the CUDA toolkit, FFmpeg, GDAL...). Install it as **Miniforge**, which uses the community channel conda-forge by default and includes `mamba`, a drop-in replacement for the `conda` command. (`mamba` used to be much faster; since version 23.10 conda has a fast solver too.)

```bash
conda create -n proj python=3.11      # a new environment named proj with Python 3.11
conda activate proj
conda install -c conda-forge ffmpeg   # a non-Python library: conda's strength
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
conda env list                        # all environments and where they live
conda env remove -n proj              # delete one
```

Two habits avoid most conda trouble. Never install into the `base` environment; keep it for conda itself. And install PyTorch with pip inside the conda environment, as the PyTorch Get Started page recommends: PyTorch stopped publishing its own conda packages after version 2.5. Mixing conda and pip is fine if you install the conda packages first and pip packages after.

### uv

**uv** is a newer tool (written in Rust) that replaces pip, venv and the version-pinning tools at once, and is usually much faster than pip. It can also download Python versions itself.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv for your user (no sudo); or: pip install uv
uv venv --python 3.11                 # create .venv with Python 3.11 (downloaded if needed)
source .venv/bin/activate
uv pip install -r requirements.txt    # pip-compatible interface, much faster

# or the project workflow:
uv init myproject && cd myproject     # creates pyproject.toml
uv add numpy einops                   # adds to pyproject.toml, updates uv.lock, installs
uv run python train.py                # runs inside the project's environment, syncing it first
```

On Linux, `uv add torch` installs the default PyPI build, which is a CUDA 13 build now. For another CUDA variant the project workflow needs the PyTorch index configured in `pyproject.toml`; the uv documentation has a page on PyTorch that shows exactly how. With the pip-style interface, `uv pip install torch --torch-backend=auto` picks the build that fits the driver. Run it on a machine that has the GPU, because without one it installs the CPU build.

Which to choose? For a new pure-Python project, uv. When you need non-Python libraries, conda (Miniforge). venv when nothing else is installed. Whatever you choose, put the environment's **name or folder in your project's README**.

## Pinning versions so results can be rerun

An environment you built by hand last spring is a mystery today. Record it in a file kept in Git ([[Git on the Command Line]]):

```bash
python -m pip freeze > requirements.txt          # every installed package with its exact version
python -m pip install -r requirements.txt        # rebuild it elsewhere
conda env export --from-history > environment.yml   # conda: only the conda packages you asked for, NOT pip ones such as torch
conda env create -f environment.yml
```

`pip freeze` pins *everything*, which is exact but brittle across operating systems. The short conda file carries over better, but it leaves out whatever you installed with pip, so keep both files.

If the file contains a CUDA build such as `torch==2.5.1+cu121`, add `--extra-index-url https://download.pytorch.org/whl/cu121` to the install command, because PyPI does not have that build.

A **lock file** is the better tool. You write down only the few packages you depend on directly (`pyproject.toml` or `requirements.in`). A tool then works out every other package they need and records the exact version of each, often with a hash of the file so that a later install can check it got the same one. `uv.lock` (from `uv add` / `uv lock`), `pip-compile` from pip-tools and `conda-lock` do this.

Also save the environment with each **run**, not just with the code. At the start of training, write the git commit, `pip freeze` and the GPU/driver info into the run's output directory:

```bash
mkdir -p runs/exp42
git rev-parse HEAD                  > runs/exp42/git_commit.txt
python -m pip freeze                > runs/exp42/requirements.txt
nvidia-smi --query-gpu=name,driver_version --format=csv > runs/exp42/gpu.txt
```

Then a number in a paper table can always be traced back to the exact code and software that produced it.

Environments and caches are large (a PyTorch environment is several GB). On a server with a small home quota, put environments and caches on a larger disk: conda's `envs_dirs` setting, `UV_CACHE_DIR`, `PIP_CACHE_DIR` and `HF_HOME` (the Hugging Face model cache) all accept a path. Clean caches with `pip cache purge`, `conda clean --all` or `uv cache clean`.

## Containers

An environment isolates Python packages, but not the operating system libraries below them. A **container** packs everything above the kernel: an Ubuntu userland, the CUDA runtime and libraries, Python and your packages, into one **image** file. It runs the same on any machine with a compatible driver. The GPU driver is the one thing that stays outside: the host's kernel driver is shared, and the **NVIDIA Container Toolkit** mounts the host's `libcuda.so` into the container when it starts. So the compatibility rule still applies: the host driver must be new enough for the CUDA inside the image.

### Docker

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi   # does the container see the GPUs?

docker run --rm -it --gpus '"device=0,1"' \
    --shm-size=16g \
    -v "$HOME/proj:/workspace" -w /workspace \
    nvcr.io/nvidia/pytorch:24.05-py3 \
    python train.py
```

- `--gpus all` exposes every GPU; `--gpus '"device=0,1"'` only GPUs 0 and 1 (the odd quoting is needed because of the comma).
- `--shm-size=16g` enlarges the shared memory that DataLoader workers use to pass batches; Docker's default of 64 MB causes "bus error" or "DataLoader worker killed" crashes. (`--ipc=host` is the alternative.)
- `-v host:container` mounts a host directory into the container; anything written elsewhere inside the container is lost when it exits (`--rm` deletes the container).
- `nvcr.io/nvidia/pytorch:YY.MM-py3` are NVIDIA's monthly PyTorch images (NGC), with tuned versions of everything; the `pytorch/pytorch` images on Docker Hub are the official lighter alternative.

Being in the `docker` group is equivalent to having root on the machine (a container can mount any host directory as root), so many shared servers do not give it out. That is why clusters use Apptainer.

### Apptainer (Singularity) on clusters

**Apptainer**, formerly Singularity, runs containers as *your* user, with no root daemon, and reads Docker images directly:

```bash
apptainer pull pytorch.sif docker://nvcr.io/nvidia/pytorch:24.05-py3   # convert a Docker image into one .sif file
apptainer exec --nv pytorch.sif python -c "import torch; print(torch.cuda.is_available())"
apptainer exec --nv --bind /data:/data pytorch.sif python train.py
```

`--nv` makes the host's NVIDIA driver and GPUs available inside, like `--gpus` in Docker. Your home directory and current directory are mounted automatically; other paths need `--bind`. The `.sif` file is an ordinary file: copy it next to your code and the environment of a paper is frozen in one file. On older clusters the command is still called `singularity`.

### Environment modules

Many clusters also provide software through **environment modules**, which edit your `PATH` and `LD_LIBRARY_PATH` on request:

```bash
module avail cuda          # which CUDA toolkits the cluster offers
module load cuda/12.1      # put that toolkit's nvcc and libraries on your paths
module list                # what is loaded now
```

You need this mainly to compile extensions with a specific `nvcc`; a PyTorch wheel brings its own CUDA anyway.

## Common errors and what they mean

Most CUDA setup errors fall into a few families. Find the message, then the cause.

**`torch.cuda.is_available()` returns False.** Check, in order: does `nvidia-smi` work (if not, it is the driver, ask the admin)? Is `CUDA_VISIBLE_DEVICES` set to an empty or wrong value ([[Monitoring GPUs]])? Did pip install a CPU-only build (`torch.__version__` ends in `+cpu`, or `torch.version.cuda` is `None`)? Is the driver too old for PyTorch's CUDA? PyTorch usually prints a warning saying which.

**`The NVIDIA driver on your system is too old (found version 12020)`.** The number is the CUDA version the driver supports: 12020 means 12.2. Your PyTorch was built for a newer major version, typically CUDA 13 after a plain `pip install torch`. Install a build for the driver's major version (`cu126` for a 12.x driver, or `cu128` for a Blackwell card; `cu118` for 11.x), or ask for a driver upgrade.

**`Failed to initialize NVML: Driver/library version mismatch`** from nvidia-smi. The driver package was upgraded (often by automatic updates) but the old kernel module is still loaded, so the user-mode library and the kernel module disagree. Nothing in your environment can fix it; the machine needs a reboot (or the admin reloads the module).

**`CUDA error: no kernel image is available for execution on the device`.** The binary contains no code for this GPU's compute capability: an old PyTorch on a new GPU, a CUDA 13 build on an old one such as a V100, or a custom extension compiled for a different card. Install a PyTorch build whose `torch.cuda.get_arch_list()` includes your card, or rebuild the extension for it, e.g. `TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0" pip install --no-build-isolation .` so it includes A100, A6000 and H100 code.

**`ImportError: libcudart.so.11.0: cannot open shared object file`.** A compiled package expects a CUDA runtime library of a version that is not installed or not on the library search path. Usually the package was built for a different CUDA than your PyTorch; install the variant built for your CUDA. To see which libraries a compiled file wants and which are missing:

```bash
ldd path/to/extension.so | grep "not found"
```

**`undefined symbol: ...` when importing an extension** (flash-attn, xformers, a custom op). The extension was compiled against a different PyTorch version than the one installed. Reinstall it after PyTorch, matching the versions its documentation lists.

**`CUDA error: device-side assert triggered`.** A check failed inside a GPU kernel, most often an index out of range: a class label ≥ the number of classes in cross-entropy, or a token ID ≥ the embedding size. Because kernels run asynchronously, the Python traceback points to a later, innocent line. Rerun with `CUDA_LAUNCH_BLOCKING=1 python train.py` (every kernel waits for the previous one, slow but the traceback is now correct), or run the same batch on the CPU, which gives a readable error. After a device-side assert the CUDA context is broken; restart the process.

**Multi-GPU jobs that hang** at the first collective (or after a few steps). A collective is an operation that all training processes, called ranks, must call together, such as the all-reduce that adds up their gradients ([[Collective Communication]]). NCCL, the library that carries it out, is waiting for a rank that never comes, and PyTorch stops the job only after a timeout (10 minutes by default). Turn on logging first:

```bash
NCCL_DEBUG=INFO torchrun --nproc_per_node=4 train.py 2>&1 | tee nccl.log
```

The log shows which transport NCCL chose (NVLink/P2P, shared memory, sockets, InfiniBand; see [[NVLink, PCIe and Interconnects]]) and where it stops. Common causes:

- One rank skipped a collective that the others called, because a code path depends on the rank. For example, only rank 0 evaluates and calls an all-reduce. `TORCH_DISTRIBUTED_DEBUG=DETAIL` makes PyTorch check that all ranks call the same collectives.
- Direct copies between GPUs (peer-to-peer) are broken, as on some PCIe workstations. Test with `NCCL_P2P_DISABLE=1`, which turns them off.
- On a multi-node job, NCCL picked the wrong network interface. Name the right one with `NCCL_SOCKET_IFNAME=eth0`, using the name that `ip addr` shows.
- On a multi-node job, a firewall blocks the traffic between the nodes.

## Cheat sheet

These are the checks and commands from this note you will use most often.

| Command | What it does |
|---|---|
| `nvidia-smi` | driver version and the newest CUDA it supports |
| `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` | PyTorch version, its bundled CUDA, GPU found? |
| `python -m torch.utils.collect_env` | full environment report for bug reports |
| `nvcc --version` | CUDA compiler on your PATH (only needed to build CUDA code) |
| `python3 -m venv .venv` then `source .venv/bin/activate` | create and enter a venv |
| `conda create -n NAME python=3.11` | new conda environment with its own Python |
| `uv venv --python 3.11` | fast venv with a chosen Python version |
| `which python` | which Python the shell will run |
| `python -m pip install torch --index-url URL` | PyTorch for a chosen CUDA (URL from the Get Started page) |
| `python -m pip freeze > requirements.txt` | record exact package versions |
| `uv lock` | write a lock file of all resolved dependencies |
| `docker run --rm --gpus all IMAGE nvidia-smi` | test GPU access from a container |
| `apptainer exec --nv image.sif python train.py` | run in a container on a cluster, with GPUs |
| `module load cuda/12.1` | load a cluster-provided CUDA toolkit |
| `CUDA_LAUNCH_BLOCKING=1 python train.py` | get the true line of a CUDA error |
| `NCCL_DEBUG=INFO` | make NCCL explain its setup and where it hangs |
| `ldd FILE.so` | shared libraries a compiled file needs, and missing ones |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">The header of `nvidia-smi` says "CUDA Version: 12.2". Which of these PyTorch builds run on this server: `cu121`, `cu126`, `cu130`?</summary>

`cu121` runs for certain: 12.1 ≤ 12.2, so the driver supports everything in it. `cu126` usually runs too, because a driver of the same major version runs any CUDA 12.x software, with some newer features missing. `cu130` does not: CUDA 13 needs driver 580 or newer (see [The compatibility rule](#the-compatibility-rule)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`torch.cuda.is_available()` returns False on a GPU server. What do you check first, and why that?</summary>

Run `nvidia-smi`. If it fails, the problem is the driver, which nothing in your environment can fix, so you ask the admin. If it works, look next at `CUDA_VISIBLE_DEVICES`, at whether `torch.__version__` ends in `+cpu`, and at whether the driver is too old for PyTorch's CUDA.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`nvidia-smi` prints `Failed to initialize NVML: Driver/library version mismatch`. What happened, and can reinstalling your environment fix it?</summary>

The driver package was upgraded but the old kernel module is still loaded, so the user-mode library and the kernel module have different versions. No: it is below your environment. The machine needs a reboot, or the admin reloads the module.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Training stops with `CUDA error: device-side assert triggered`, and the traceback points to a line that looks harmless. What do you run to find the real line?</summary>

`CUDA_LAUNCH_BLOCKING=1 python train.py`. Kernels run asynchronously, so the error surfaces at a later call; with this variable each kernel waits for the previous one and the traceback is correct. The usual cause is an index out of range, such as a label ≥ the number of classes.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can you train with a pip-installed PyTorch on a server that has no CUDA toolkit installed?</summary>

The PyTorch wheels bring their own CUDA runtime, cuBLAS, cuDNN and NCCL as `nvidia-*` packages, so the only CUDA piece the machine must provide is the driver. The toolkit's `nvcc` is needed only to compile CUDA code, such as a custom extension.

</details>

## Learn more

- [CUDA Compatibility (NVIDIA)](https://docs.nvidia.com/deploy/cuda-compatibility/index.html): the official rules on backward, minor version and forward compatibility, with the table of minimum driver versions.
- [PyTorch Get Started](https://pytorch.org/get-started/locally/): the install selector that gives the exact pip command and index URL for each CUDA variant.
- [uv documentation](https://docs.astral.sh/uv/): projects and lock files, Python version management, and the guide on using uv with PyTorch.
- [Python venv documentation](https://docs.python.org/3/library/venv.html): how virtual environments work and what activation changes.
- [conda documentation](https://docs.conda.io/): managing environments and channels.
- [NVIDIA Container Toolkit install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html): how Docker gets GPU access, and the `--gpus` options.
- [Apptainer](https://apptainer.org/): the user guide for building and running containers on clusters, including `--nv` and bind mounts.
- [MIT, The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): the lecture on the shell environment and `PATH`, background for how activation works.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** What <code>pip install torch</code> downloads on Linux x86\_64 (Python 3.11 wheels, compressed sizes as PyPI lists them; installed sizes are larger).

(a) For 2.5.1, the version in this note's examples: the torch wheel is 906 MB, and the CUDA runtime and libraries it depends on as separate <code>nvidia-\*</code> packages add 1.88 GB, led by cuDNN (665 MB) and cuBLAS (363 MB); with the Triton compiler the total is 3.00 GB. These are the green layers of Figure 1, and none of them needs a CUDA toolkit on the machine. The default PyPI build of 2.5.1 bundles CUDA 12.4; the <code>+cu121</code> build in the examples above comes from PyTorch's own package index and bundles CUDA 12.1 instead.

(b) The same lookup for every 2.y.0 release. A fresh environment cost 2.3 GB for 2.0 (CUDA 11.7) and 3.9 to 4.1 GB for the CUDA 12.8 builds of 2.8 to 2.10, then 2.7 GB when 2.11 moved to CUDA 13.0, and 3.0 GB for 2.15. With one environment per project, this is multiplied by the number of projects, which is one reason to keep caches and environments on a large disk and to delete old ones.

</div>
