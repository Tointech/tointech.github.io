---
title: CUDA, Drivers and Python Environments
updated: 2027-01-02
order: 4
tags: [gpu-server, environments]
aliases: [CUDA Version, conda, venv, uv, Driver]
---

> **Why it matters.** "It worked yesterday", "it works on my laptop", "`torch.cuda.is_available()` is False": sentences like these usually point to software versions that do not fit together, not to a mistake in your model. CUDA is NVIDIA's software for running programs on its GPUs. It consists of several layers, and the problems are easier to solve once you know who installs each one. The lowest layer, the driver, belongs to the machine, and only an admin can change it. The layers above it are installed separately for each project, and you can change them yourself. This note explains which versions fit together, how to give each project its own set of packages, and how to write the versions down so that you can run an experiment again a year later.

**Builds on:** [[Monitoring GPUs]] · [[The Shell and the Filesystem]] · [[Users, Permissions and Scripts]] · [[How a GPU Works]]<br>**Leads to:** [[Job Schedulers and Slurm]] · [[Collective Communication]] · [[Git on the Command Line]] · [[Containers and Docker]] · [[PyTorch Essentials]]
{: .nb-path}

## The layers of the CUDA stack

When PyTorch runs `model.cuda()`, which copies a model to the GPU, the request passes down through several pieces of software before it reaches the GPU. Each piece has a version, and each comes from a different place:

- **The GPU** has a *compute capability*, a version number that says which instructions the chip understands: 7.0 for V100, 8.0 for A100, 8.6 for the RTX A5000/A6000 and RTX 3090, 8.9 for RTX 4090 and L40, 9.0 for H100. GPU code is compiled, that is, translated into instructions, for particular compute capabilities. In file and option names they are written without the dot: `sm_80` stands for 8.0.
- **The kernel driver** (`nvidia.ko`) is a part that is added to the Linux kernel, the core of the operating system. It controls the hardware, manages GPU memory and schedules work from different processes.
- **The user-mode driver** (`libcuda.so`) is the library that programs call when they want something from the GPU; the set of functions it offers is the **CUDA driver API**. It is installed together with the kernel driver, as one *driver package*, and the two must have exactly the same version.
- **The CUDA runtime** (`libcudart.so`) is a library on top of the driver API whose functions are easier to program with. The **CUDA libraries** contain ready-made GPU code: cuBLAS (matrix multiplication), cuDNN (convolutions, attention and other neural-network kernels), NCCL (communication between GPUs, see [[Collective Communication]]). When people say "CUDA 12.1" or "CUDA 11.8", they mean the version of this layer.
- **The CUDA toolkit** is the kit for developers: the runtime and the libraries, plus the compiler `nvcc` and the files it needs. You need `nvcc` only to *compile* CUDA code yourself. This happens when you write your own GPU code for PyTorch (a CUDA *extension*), or when you install a package such as flash-attn, a fast version of attention, from its source code.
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
<figcaption>Figure 1. The CUDA stack. Green layers live in your project environment and you can change them freely; orange layers belong to the machine and only an admin can change them. nvidia-smi reports the orange layers; torch.version.cuda reports the version of the runtime that comes with PyTorch, in the green ones.</figcaption>
</figure>

The consequence is the most useful fact in this note: **to train with PyTorch you need only the driver on the machine.** You do not need a system-wide CUDA toolkit, and if one is installed, PyTorch ignores it. Everything green in Figure 1 lives in your project environment and you can change it without asking anyone.

The price is size: those bundled libraries are large, and every environment that installs PyTorch gets its own copy. Figure 2 adds up what `pip install torch` downloads on Linux. The sizes come from PyPI, the website from which pip gets its packages by default.

<figure class="nb-fig">
<img src="/assets/img/notebook/cuda-environments-wheel-sizes.png" alt="Two panels. a: horizontal bars of the download size of each wheel that pip install torch==2.5.1 fetches on Linux x86_64: torch itself 906 MB, then the nvidia CUDA libraries cudnn 665 MB, cublas 363, cufft 211, cusparse 207, nccl 189, cusolver 128, curand 56 and several small ones, plus triton 210 MB; 3.00 GB in total, 1.88 GB of it nvidia libraries. b: stacked bars of the same total for every release from 2.0 to 2.15, split into the torch wheel, the nvidia libraries and triton, each bar labelled with the CUDA version it bundles; totals rise from 2.3 GB for 2.0 (CUDA 11.7) to between 3.9 and 4.1 GB for 2.8 to 2.10 (CUDA 12.8), drop to 2.7 GB with the CUDA 13.0 builds of 2.11 and reach 3.0 GB for 2.15 (CUDA 13.2)." loading="lazy">
<figcaption>Figure 2. What <code>pip install torch</code> downloads on Linux. (a) Version 2.5.1: PyTorch itself is 906 MB, and the CUDA libraries that come with it add 1.88 GB. Triton, a compiler that PyTorch uses for GPU code, adds 0.21 GB. These are the green layers of Figure 1, so no CUDA toolkit is needed on the machine. (b) The same total for every release from 2.0 on: between 2.3 and 4.1 GB for each new environment, which is one reason to delete old ones. <a href="#figure-2-numbers">All the numbers</a>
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

On a server where everything works, these three often differ, for example driver "12.4", nvcc "11.8" (an old toolkit nobody removed) and PyTorch "12.1". That is fine. What matters is that the driver is new enough for the CUDA your PyTorch uses. The driver is always new enough when PyTorch's number is not above the driver's, as here: 12.1 ≤ 12.4. (In a version such as 12.4, 12 is the *major* version and 4 the *minor* version. A PyTorch with a newer minor version than the driver usually works too; the next section has the exact rule.) nvcc matters only when you compile something. Then its major version should be the same as that of PyTorch's CUDA (12 with 12), because PyTorch refuses to build an extension with two different ones.

## The compatibility rule

NVIDIA keeps the driver **backward compatible**: a newer driver runs programs built with any older CUDA. A driver whose nvidia-smi says 12.4 runs PyTorch built for CUDA 12.1, 11.8 or 11.3. The reverse does not hold in general: a CUDA 12 driver cannot run PyTorch built for CUDA 13.

Within one major version NVIDIA adds **minor version compatibility**: software built with any CUDA 12.x runs on every driver that supports CUDA 12, although some newer features may be missing. Drivers have their own version numbers, shown as "Driver Version" by nvidia-smi. On Linux, the first driver for CUDA 12 is 525.60.13, so any driver from this one on is enough. For CUDA 11 the oldest possible driver is 450.80.02, and for CUDA 13 it is 580.65.06.

Take a server whose nvidia-smi says 12.2. The two rules give:

| PyTorch built for | Does it run? | Why |
|---|---|---|
| CUDA 11.8 | yes | older than 12.2 |
| CUDA 12.1 | yes | older than 12.2 |
| CUDA 12.4 | usually | newer than 12.2, but the same major version |
| CUDA 13.0 | no | newer major version |

In the third row, two things can still fail: a program may use a feature that only a newer driver has, or an extension may contain its GPU code only as PTX, a half-compiled form that the driver must finish compiling for the GPU. An older driver may not be able to read newer PTX. The table also shows why "driver too old" errors are now mostly about the *major* version: CUDA 13 software on a CUDA 12 driver.

There is also a **forward compatibility** package (`cuda-compat`) that lets a newer CUDA run on an older driver, but it works only on datacenter GPUs such as the A100 and needs to be set up by an admin or come inside a container. In practice:

- **The admin decides about the driver**, and on shared servers it is upgraded rarely, because an upgrade needs a reboot and stops everyone's jobs.
- **You pick the PyTorch build to match the driver.** Each PyTorch release comes in several builds, one for each of a few CUDA versions, with names such as `cu121` for CUDA 12.1. The safe choice is the newest one that is not above the version nvidia-smi prints. If nvidia-smi says 12.2, that is `cu121`. A later 12.x build such as `cu126` usually works as well; `cu130` does not.
- **A plain `pip install torch` may be too new for your server.** On Linux it has installed a CUDA 13 build since PyTorch 2.11 (March 2026), and that needs driver 580 or newer. If your driver is a CUDA 12 one, install the `cu126` build, as shown [below](#venv). PyTorch 2.14 is the last release that has a `cu126` build. That build does not support cards of the Blackwell generation. For them take `cu128`, which exists up to PyTorch 2.11, or `cu129`, up to 2.13.
- **New GPUs need new builds, and old GPUs need old ones.** Software must contain code compiled for the GPU's compute capability. A PyTorch built before the H100 existed has no `sm_90` code, and GPUs of the Blackwell generation, which came after the H100, need wheels built with CUDA 12.8 or newer. In the other direction, the CUDA 13 wheels have no code for the V100 (generation Volta) and older cards.

You can ask PyTorch which GPUs its build supports and what it sees:

```python
import torch
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))  # e.g. NVIDIA A100-SXM4-80GB (8, 0)
print(torch.cuda.get_arch_list())        # compute capabilities compiled in, e.g. ['sm_50', ..., 'sm_80', 'sm_86', 'sm_90']
print(torch.backends.cudnn.version())    # cuDNN bundled with this PyTorch
print(torch.cuda.nccl.version())         # NCCL bundled with this PyTorch
```

When you report a problem, to an admin or to the developers of a package on GitHub, paste the output of PyTorch's own report, which collects all of this plus the OS, driver and pip packages:

```bash
python -m torch.utils.collect_env
```

## Why one environment per project

A Python **environment** is a directory with its own Python interpreter (the program `python`) and its own installed packages. Activating it puts its `bin/` directory first in your `PATH`, the list of directories the shell searches for commands ([[The Shell and the Filesystem]]), so `python` and `pip` now mean the ones inside it:

```bash
which python      # before activation: /usr/bin/python, or nothing (Ubuntu comes with python3 only)
source .venv/bin/activate
which python      # after: /home/alice/proj/.venv/bin/python
```

Why not install everything into one place? Because two projects can need different versions of the same package. Suppose project A needs version 4.40 of `transformers`, a library with ready-made language models, and PyTorch 2.1, because its paper used these. Project B needs the latest version of both. One environment can hold only one version of each package. If you upgrade for B, project A may stop working, or it may still run and give slightly different results, because a default setting or a calculation has changed between the versions. With one environment per project, each keeps its own versions, and you can delete an environment without damage to the others. Never `sudo pip install`: it changes the packages of the system's own Python, which some of Ubuntu's tools use and which may stop working then (recent Ubuntu releases refuse it with an "externally-managed-environment" error for exactly this reason).

There are three common tools. All of them keep the projects apart. They differ in speed and in what they can install.

### venv

```bash
python3 -m venv .venv                 # create an environment in the folder .venv (Ubuntu: needs the python3-venv package)
source .venv/bin/activate             # activate it in this shell; the prompt shows (.venv)
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121   # use the index URL the PyTorch Get Started page gives you
python -m pip install -r requirements.txt
deactivate                            # leave the environment
```

In the `torch` line, `--index-url` gives pip another address to download from instead of PyPI. Such a list of packages is called an *index*. PyTorch keeps a separate index for each CUDA version, and the end of the URL names it: `cu121` is CUDA 12.1. Choose it with the compatibility rule above. The file `requirements.txt` in the next line is a list of packages, one per line, which most projects contain.

`python -m pip` instead of plain `pip` guarantees that pip installs into the Python you are running, not into another one that happens to be earlier on the `PATH`. venv uses whatever Python version the system has; it cannot install a different one.

### conda and mamba

conda manages environments that contain **their own Python version and software that is not written in Python**, such as compilers, the CUDA toolkit, FFmpeg (for video) or GDAL (for maps). It gets its packages from *channels*, which are collections like PyPI. Install it as **Miniforge**, which by default uses conda-forge, a channel run by volunteers. Miniforge also includes `mamba`, a program that understands the same commands as `conda`. (`mamba` used to be much faster at finding package versions that fit together. Since version 23.10, conda uses the same fast method.)

```bash
conda create -n proj python=3.11      # a new environment named proj with Python 3.11
conda activate proj
conda install -c conda-forge ffmpeg   # a non-Python library: conda's strength
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
conda env list                        # all environments and where they live
conda env remove -n proj              # delete one
```

Two habits avoid most conda trouble. Never install into `base`, the environment that conda creates for itself, because a broken package there can break conda. And install PyTorch with pip inside the conda environment, as the PyTorch Get Started page recommends: PyTorch stopped publishing its own conda packages after version 2.5. You can mix conda and pip if you install the conda packages first and the pip packages after. conda does not keep track of what pip has installed, so a later `conda install` can overwrite it.

### uv

**uv** is a newer tool that does the work of pip and venv and also records exact package versions ([below](#pinning-versions-so-results-can-be-rerun)). It is usually much faster than pip, and it can download Python versions itself.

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

The second half of the block is a different way of working. `pyproject.toml` is a file in which you list the packages your project needs. `uv add` adds a package to this list, writes the exact versions into the file `uv.lock`, and installs them. `uv run` first makes the environment match these files ("syncing") and then runs your command in it.

On Linux, `uv add torch` installs the default PyPI build, which is a CUDA 13 build now. For another CUDA version you have to write the address of the PyTorch index into `pyproject.toml`; the uv documentation has a page on PyTorch that shows exactly how. If you use `uv pip` instead, `uv pip install torch --torch-backend=auto` picks the build that fits the driver. Run it on a machine that has the GPU, because without one it installs the CPU build.

Which to choose? For a new project that only needs Python packages, take uv. If you need other software as well, take conda (Miniforge). If you cannot install a tool, take venv, which comes with Python. Whatever you choose, write the environment's **name or folder in your project's README**.

## Pinning versions so results can be rerun

After a few months you will not remember which versions you installed. Write them into a file, and keep this file together with the code in Git, the tool that stores the versions of your code ([[Git on the Command Line]]). Writing down an exact version is called *pinning* it:

```bash
python -m pip freeze > requirements.txt          # every installed package with its exact version
python -m pip install -r requirements.txt        # rebuild it elsewhere
conda env export --from-history > environment.yml   # conda: only the conda packages you asked for, NOT pip ones such as torch
conda env create -f environment.yml
```

`pip freeze` pins *every* package, also those that were installed only because another package needed them. This is exact, but the installation can fail on another operating system, where some of these packages do not exist. The short conda file lists only what you asked for, so it works on more systems, but it leaves out whatever you installed with pip, so keep both files.

If the file contains a CUDA build such as `torch==2.5.1+cu121`, add `--extra-index-url https://download.pytorch.org/whl/cu121` to the install command, because PyPI does not have that build.

A **lock file** has both advantages. You write down only the few packages that your code imports itself (`pyproject.toml` or `requirements.in`). A tool then works out every other package they need and records the exact version of each in the lock file. Often it also records a hash, a short code computed from the contents of the package file, so that a later install can check that it got the same file. `uv.lock` (from `uv add` / `uv lock`), `pip-compile` from pip-tools and `conda-lock` do this.

Also save the versions with each **run**, because the environment may change between two runs. At the start of training, write three things into the run's output directory (here `runs/exp42`): the git commit, which is the ID of the exact version of your code, the output of `pip freeze`, and the GPU and driver:

```bash
mkdir -p runs/exp42
git rev-parse HEAD                  > runs/exp42/git_commit.txt
python -m pip freeze                > runs/exp42/requirements.txt
nvidia-smi --query-gpu=name,driver_version --format=csv > runs/exp42/gpu.txt
```

Then you can later find out which code and which software produced a number in a table.

Environments are large (one with PyTorch takes several GB), and so are caches, the directories in which pip, conda and uv keep downloaded files for the next time. If the disk space in your home directory is limited, put both on a larger disk: conda's `envs_dirs` setting, `UV_CACHE_DIR`, `PIP_CACHE_DIR` and `HF_HOME` (the Hugging Face model cache) all accept a path. Clean caches with `pip cache purge`, `conda clean --all` or `uv cache clean`.

## Containers

An environment keeps Python packages apart, but all environments still use the same libraries of the operating system. A **container** goes further. It packs everything except the Linux kernel into one **image**: the files and libraries of a system such as Ubuntu, the CUDA runtime and libraries, Python and your packages. Your program then finds the same software on every machine, as long as the driver is new enough. The GPU driver is not in the image. It belongs to the machine on which the container runs, the *host*. A tool called **NVIDIA Container Toolkit** makes the host's `libcuda.so` visible inside the container when it starts. ([[Containers and Docker]] explains containers from the beginning; here we only look at the GPU side.) So the compatibility rule still applies: the host driver must be new enough for the CUDA inside the image.

### Docker

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi   # does the container see the GPUs?

docker run --rm -it --gpus '"device=0,1"' \
    --shm-size=16g \
    -v "$HOME/proj:/workspace" -w /workspace \
    nvcr.io/nvidia/pytorch:24.05-py3 \
    python train.py
```

- `docker run` starts a container from an image and runs the command that stands after the image name, here `nvidia-smi` and `python train.py`. `-it` connects it to your terminal, and `-w` sets the directory in which the command starts.
- `--gpus all` makes every GPU visible in the container; `--gpus '"device=0,1"'` only GPUs 0 and 1 (the odd quoting is needed because of the comma).
- `--shm-size=16g` gives the container 16 GB of shared memory, an area of RAM that several processes can use together. DataLoader workers pass their batches to the training process through it. Docker's default is 64 MB. One batch of 256 images with 3 × 224 × 224 numbers of 4 bytes already takes 154 MB, so the default is too small, and training crashes with "bus error" or "DataLoader worker killed". (With `--ipc=host` the container uses the host's shared memory instead.)
- `-v host:container` makes a directory of the host appear inside the container, here `$HOME/proj` as `/workspace`. Save your results there. Anything written elsewhere inside the container is lost when it exits, because `--rm` deletes the container.
- `nvcr.io/nvidia/pytorch:YY.MM-py3` are PyTorch images that NVIDIA publishes every month (YY.MM is the year and month, so 24.05 is May 2024), with versions of PyTorch and the CUDA libraries that NVIDIA has tuned for its GPUs. The PyTorch project publishes its own, smaller images under the name `pytorch/pytorch` on Docker Hub, a public collection of images.

To use Docker you normally have to be in the user group `docker`. Members of this group can do anything on the machine, like the administrator root, because they can start a container as root and give it access to any directory of the host. So many shared servers do not put normal users in this group, and clusters use Apptainer instead.

### Apptainer (Singularity) on clusters

**Apptainer**, formerly Singularity, runs a container under *your* account, so inside it you have the same rights as outside. It can also use Docker images:

```bash
apptainer pull pytorch.sif docker://nvcr.io/nvidia/pytorch:24.05-py3   # convert a Docker image into one .sif file
apptainer exec --nv pytorch.sif python -c "import torch; print(torch.cuda.is_available())"
apptainer exec --nv --bind /data:/data pytorch.sif python train.py
```

`--nv` makes the host's NVIDIA driver and GPUs available inside, like `--gpus` in Docker. Your home directory and the current directory are available inside automatically; for other paths, such as `/data` in the last line, you need `--bind`. The image is an ordinary file, here `pytorch.sif`. Keep a copy of it with your code, and you have the complete software of an experiment in one file. On older clusters the command is still called `singularity`.

### Environment modules

Many clusters also provide software through **environment modules**. The cluster has several versions of a program installed side by side, and the command `module load` selects one. It does this by changing `PATH`, the list of directories searched for commands, and `LD_LIBRARY_PATH`, the list of directories searched for libraries:

```bash
module avail cuda          # which CUDA toolkits the cluster offers
module load cuda/12.1      # put that toolkit's nvcc and libraries on your paths
module list                # what is loaded now
```

You need this mainly to compile extensions with a specific `nvcc`; a PyTorch wheel brings its own CUDA anyway.

## Common errors and what they mean

Look for the message you got; each paragraph gives the cause and what to do.

**`torch.cuda.is_available()` returns False.** Check, in order: does `nvidia-smi` work (if not, it is the driver, ask the admin)? Is `CUDA_VISIBLE_DEVICES` set to an empty or wrong value ([[Monitoring GPUs]])? Did pip install a CPU-only build (`torch.__version__` ends in `+cpu`, or `torch.version.cuda` is `None`)? Is the driver too old for PyTorch's CUDA? PyTorch usually prints a warning saying which.

**`The NVIDIA driver on your system is too old (found version 12020)`.** The number is the CUDA version the driver supports: 12020 means 12.2. Your PyTorch was built for a newer major version, typically CUDA 13 after a plain `pip install torch`. Install a build for the driver's major version (`cu126` for a 12.x driver, or `cu128` for a Blackwell card; `cu118` for 11.x), or ask for a driver upgrade.

**`Failed to initialize NVML: Driver/library version mismatch`** from nvidia-smi. (NVML is the library through which nvidia-smi reads the GPU's state.) The driver package was upgraded, often by automatic updates, but the old kernel driver is still running. So the two parts of the driver, `libcuda.so` with the other libraries and `nvidia.ko`, have different versions. Nothing in your environment can fix it; the machine needs a restart, or the admin has to load the new kernel driver by hand.

**`CUDA error: no kernel image is available for execution on the device`.** A "kernel image" is the compiled code of a GPU function. The program contains none for this GPU's compute capability: an old PyTorch on a new GPU, a CUDA 13 build on an old one such as a V100, or a custom extension compiled for a different card. Install a PyTorch build whose `torch.cuda.get_arch_list()` includes your card, or rebuild the extension for it, e.g. `TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0" pip install --no-build-isolation .` run in the extension's source directory. The list names the compute capabilities to compile for, here those of the A100, A6000 and H100, and `--no-build-isolation` makes the build use the PyTorch you have installed.

**`ImportError: libcudart.so.11.0: cannot open shared object file`.** A compiled package looks for the CUDA 11 runtime (the `11.0` in the file name) and does not find it. Either it is not installed, or it lies in a directory where the system does not look for libraries. Usually the package was built for a different CUDA version than your PyTorch; install the version built for yours. To see which libraries a compiled file wants and which are missing:

```bash
ldd path/to/extension.so | grep "not found"
```

**`undefined symbol: ...` when importing an extension** (flash-attn, xformers, or your own CUDA code). The extension calls a function that it cannot find in the installed PyTorch, because it was compiled against a different PyTorch version than the one installed. Reinstall it after PyTorch, matching the versions its documentation lists.

**`CUDA error: device-side assert triggered`.** An *assert* is a check in the code that stops the program when it fails. Here a check inside a GPU kernel failed, most often because an index was out of range. With 10 classes, for example, the labels must be 0 to 9, and a label 10 causes this error in the cross-entropy. A token ID that is not smaller than the number of rows in the embedding table does the same. Python does not wait for the GPU: it starts a kernel and goes on. So when the error arrives, the traceback points to a later line that has nothing to do with it. Rerun with `CUDA_LAUNCH_BLOCKING=1 python train.py` (every kernel waits for the previous one, slow but the traceback is now correct), or run the same batch on the CPU, which gives a readable error. After such an error the process can no longer use the GPU; restart it (in a notebook, restart the kernel).

**Multi-GPU jobs that hang** at the first collective (or after a few steps). A collective is an operation that all training processes, called ranks, must call together, such as the all-reduce that adds up their gradients ([[Collective Communication]]). NCCL, the library that carries it out, is waiting for a rank that never comes, and PyTorch stops the job only after a timeout (10 minutes by default). Turn on logging first:

```bash
NCCL_DEBUG=INFO torchrun --nproc_per_node=4 train.py 2>&1 | tee nccl.log
```

The log shows how NCCL sends the data between the GPUs and where it stops. Within a machine the data goes directly from GPU to GPU (P2P, for peer-to-peer, for example over NVLink) or through the CPU's shared memory. Between machines it goes over the normal network (sockets) or over InfiniBand, a faster network ([[NVLink, PCIe and Interconnects]]). Common causes:

- One rank skipped a collective that the others called, because part of the code runs only on some ranks. For example, only rank 0 evaluates the model and calls an all-reduce there, and then waits forever for the others. `TORCH_DISTRIBUTED_DEBUG=DETAIL` makes PyTorch check that all ranks call the same collectives.
- Direct copies between GPUs (peer-to-peer) are broken, as on some PCIe workstations. Test with `NCCL_P2P_DISABLE=1`, which turns them off.
- On a multi-node job (one that runs on several machines), NCCL picked the wrong network interface, that is, the wrong one of the machine's network connections. Name the right one with `NCCL_SOCKET_IFNAME=eth0`, using the name that `ip addr` shows.
- On a multi-node job, a firewall, a filter for network connections, blocks the traffic between the nodes.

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
| `uv lock` | write the exact versions of all needed packages into a lock file |
| `docker run --rm --gpus all IMAGE nvidia-smi` | test GPU access from a container |
| `apptainer exec --nv image.sif python train.py` | run in a container on a cluster, with GPUs |
| `module load cuda/12.1` | load a cluster-provided CUDA toolkit |
| `CUDA_LAUNCH_BLOCKING=1 python train.py` | get the true line of a CUDA error |
| `NCCL_DEBUG=INFO` | make NCCL print how it connects the GPUs and where it stops |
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

`CUDA_LAUNCH_BLOCKING=1 python train.py`. Python does not wait for the GPU, so the error appears at a later line; with this variable each kernel waits for the previous one and the traceback is correct. The usual cause is an index out of range, such as a label ≥ the number of classes.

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

(a) For 2.5.1, the version in this note's examples: the torch wheel is 906 MB, and the CUDA runtime and libraries it depends on as separate <code>nvidia-\*</code> packages add 1.88 GB, the largest being cuDNN (665 MB) and cuBLAS (363 MB); with the Triton compiler (210 MB) the total is 3.00 GB. These are the green layers of Figure 1, and none of them needs a CUDA toolkit on the machine. The default PyPI build of 2.5.1 bundles CUDA 12.4; the <code>+cu121</code> build in the examples above comes from PyTorch's own package index and bundles CUDA 12.1 instead.

(b) The same sum for the first version of every release, 2.0.0, 2.1.0 and so on up to 2.15.0. A fresh environment cost 2.3 GB for 2.0 (CUDA 11.7) and 3.9 to 4.1 GB for the CUDA 12.8 builds of 2.8 to 2.10, then 2.7 GB when 2.11 moved to CUDA 13.0, and 3.0 GB for 2.15. With one environment per project, this is multiplied by the number of projects, which is one reason to keep caches and environments on a large disk and to delete old ones.

</div>
