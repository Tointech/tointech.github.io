---
title: Experiment Tracking and Reproducibility
updated: 2027-01-01
order: 4
tags: [experiments, reproducibility, tools]
aliases: [Reproducibility, Experiment Tracking, Seeding, Determinism]
---

> **Why it matters.** Three months after a run you will need to answer: which code, which data, which settings and which software produced this number, and can I get it again? Without records the honest answer is "no", and a result you cannot rerun cannot be built on, debugged or defended. Reproducibility is mostly cheap habits: seed what can be seeded, keep the configuration in a file, log metrics and artifacts, and write the code version, data version and environment into every run. This note covers why runs differ at all, what seeding can and cannot guarantee, and how to organize experiments so that every number can be traced back to its source.

**Builds on:** [[Experiments and Statistics]] · [[Git on the Command Line]] · [[CUDA, Drivers and Python Environments]] · [[PyTorch Essentials]]<br>**Leads to:** [[Hyperparameter Tuning]] · [[Debugging Training]] · [[Job Schedulers and Slurm]] · [[tmux and Long-Running Jobs]]
{: .nb-path}

## Why two runs differ

Run the same training script twice and the final accuracy often differs. The reasons fall into a few groups, from the easiest to control to the hardest.

- **Random choices in the code.** The weight initialization, the order in which the data loader shuffles examples, random augmentations (crops, flips, token masking), dropout masks, and random sampling of negatives or subsets. Each comes from a pseudo-random number generator, and each generator starts from a **seed**. Same seed, same sequence of "random" numbers.
- **Nondeterministic kernels.** A kernel is a small program that runs on the GPU. Some kernels add the same numbers in a different order in each run, and the order changes the rounding, as explained below the list.
- **Software versions.** A new PyTorch, CUDA or cuDNN release can change a kernel, a default argument or the random stream behind a function. A new version of a data-processing library can change how images are resized or text is tokenized.
- **Hardware and parallelism.** A different GPU model, a different number of GPUs (which changes the per-device batch and the order of the gradient all-reduce), or even a different number of CPU threads changes how sums are split, and with them the rounding.
- **Silent changes to the inputs.** The dataset gained or lost files, a preprocessing cache was rebuilt, a config default changed in the code. These are not randomness at all, but they are the most common reason a number cannot be reproduced months later.

**Why the order of a sum matters.** On paper, the order of additions changes nothing. A computer keeps only a limited number of digits and rounds after every addition ([[Floating-Point Numbers]] explains how), so a different order gives different rounding. Two examples:

- In float64, $$(0.1 + 0.2) + 0.3 = 0.6000000000000001$$ but $$0.1 + (0.2 + 0.3) = 0.6$$.
- In float32 the effect is larger. $$((10^8 + 1) - 10^8) + 1 = 1$$, because $$10^8 + 1$$ rounds back to $$10^8$$ and the first 1 is lost. In another order, $$(10^8 - 10^8) + (1 + 1) = 2$$.

A GPU often computes a sum with thousands of threads, and each adds its number whenever it finishes ("atomic additions"). The order depends on timing, so the last bits of a gradient can change from run to run even with a fixed seed. cuDNN, the library PyTorch uses for convolutions on NVIDIA GPUs, is a second source. Its autotuner (`torch.backends.cudnn.benchmark = True`) may pick a different convolution algorithm in each run, with a different summation order.

Figure 1 measures the first groups on a small problem: a two-layer network trained 30 times on the scikit-learn digits, on a CPU. The test accuracy has a standard deviation of 0.31 points across seeds (panel a), and varying only the initialization (0.34) or only the data order (0.30) gives about the same spread as varying both (panel b): either source alone is enough to produce the full run-to-run variation. With the same seeds, 30 reruns gave bitwise identical weights. Running the same seeds with 2 or 8 CPU threads instead of 1 changed the final weights by up to $$6 \times 10^{-7}$$: a real, measured instance of summation order at work. Here it changed no prediction.

How much such a tiny difference matters depends on the training dynamics. Panel c starts two runs from identical weights except one, nudged by $$10^{-7}$$, about the size of a float32 rounding error. At learning rate 0.05 the gap stays near $$10^{-6}$$. At learning rate 0.2 it grows five-million-fold within 500 steps, to a distance of 0.5 between the weight vectors, a twentieth of the distance caused by a different data order. In deeper networks, from small ResNets on CIFAR-10 to a recurrent language model, changing a single bit at initialization gave about as much variation in the final model as a new random seed (Summers and Dinneen, 2021). That is why "same seed" on a GPU does not mean "same result" unless the kernels are deterministic too.

<figure class="nb-fig">
<img src="/assets/img/notebook/reproducibility-seed-spread.png" alt="Three panels. a: test accuracy against epoch for 30 seeds of the same training script, one thin blue line per seed with the mean in black; the lines rise from about 82% to between 97.1% and 98.3% after 30 epochs. b: final test accuracy of 30 runs in each of four conditions: both seeds vary (standard deviation 0.31 points), only the initialization seed varies (0.34), only the data-order seed varies (0.30), and the same seeds for all 30 runs (0, all at 97.36%). c: L2 distance between two runs' parameter vectors against training step, log scale. With another data order the distance rises quickly to about 2.3 at learning rate 0.05 and about 11.6 at learning rate 0.2. With one weight nudged by 1e-7 the distance stays below 1e-5 at learning rate 0.05, but at learning rate 0.2 it jumps after 150 to 250 steps and levels off near 0.5." width="680" loading="lazy">
<figcaption>Figure 1. The same small network trained many times on digit images. (a) 30 seeds: the curves spread out and end between 97.1% and 98.3%. (b) Changing only the initialization, or only the data order, already gives the whole spread; fixing both gives identical runs. (c) How far two runs drift apart, at a small learning rate (dashed) and a large one (solid): with another data order (green), or after changing one weight by 10⁻⁷ (red). <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, as bundled with scikit-learn. Figure drawn for this notebook (models trained on a server CPU).</span></figcaption>
</figure>

There are two different goals hidden in the word "reproducible", and it helps to separate them:

- **Bitwise reproducibility**: the same code, data, environment and hardware give exactly the same weights. Useful for debugging (a bug that appears at step 31,415 appears there every time) and for checking that a refactor changed nothing.
- **Statistical reproducibility**: someone reruns your method, with their own seeds and perhaps other hardware, and gets results within the spread you reported. This is what a scientific claim needs, and it requires reporting that spread over several seeds, as [[Experiments and Statistics]] explains. A claim that only holds for seed 42 is not a result.

## Seeding everything

A training script uses several independent random number generators, and each must be seeded: Python's `random`, NumPy's global generator, PyTorch's CPU generator and one per GPU. A small function does it once at the start:

```python
import os, random
import numpy as np
import torch

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)              # seeds the CPU generator and every GPU's generator
    os.environ["PYTHONHASHSEED"] = str(seed)   # only affects subprocesses started after this line

seed_everything(config["seed"])
```

`PYTHONHASHSEED` controls the randomized hashing of strings, and with it the iteration order of sets of strings. It only takes effect when a Python interpreter starts, so set it in the shell (`PYTHONHASHSEED=0 python train.py`) if your code iterates over sets, for example to build a vocabulary.

The data loader needs two more things. Its shuffling uses PyTorch's generator, and its worker processes ([[PyTorch Essentials]]) each get their own seed derived from it. PyTorch seeds `torch` and Python's `random` in each worker, and recent versions NumPy too; the PyTorch reproducibility notes recommend seeding them explicitly:

```python
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32     # differs per worker, derived from the loader's seed
    np.random.seed(worker_seed)
    random.seed(worker_seed)

g = torch.Generator()
g.manual_seed(config["seed"])
loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=8,
                    worker_init_fn=seed_worker, generator=g)
```

Passing a dedicated `generator` also decouples the data order from the initialization: adding a layer to the model, which draws more random numbers from the global generator, then no longer changes the order of the batches. Separate generators for separate purposes (initialization, data order, augmentation) make ablations cleaner, because changing one part of the system does not reshuffle the randomness of the others. This is how Figure 1b varies one source at a time.

**What seeding guarantees.** On the same machine, with the same software, same data and same number of workers and threads, the random draws are the same. On a CPU, that usually makes the whole run bitwise identical, as in Figure 1.

**What it does not guarantee.** Identical results with nondeterministic GPU kernels, on other hardware, with other library versions, with a different number of workers or GPUs, or after resuming from a checkpoint without restoring the random states. And it says nothing about whether the result generalizes beyond that one seed.

### Deterministic mode on GPUs

To make GPU runs bitwise repeatable, PyTorch has a switch that selects deterministic implementations and raises an error where none exists:

```python
torch.use_deterministic_algorithms(True)       # error on any op without a deterministic version
torch.backends.cudnn.benchmark = False         # do not autotune: the chosen algorithm could change
torch.backends.cudnn.deterministic = True      # deterministic cuDNN convolutions only
# cuBLAS also needs this environment variable, set before CUDA is initialized:
#   export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

The cost varies. Some operations get slower (the deterministic version of a scatter-add or an embedding backward may serialize work that was parallel), turning off `cudnn.benchmark` can slow convolutional networks, and a few operations have no deterministic version at all, so the switch stops the program with an error naming them. You can pass `warn_only=True` to get warnings instead, but then the run is no longer guaranteed to repeat: PyTorch's fused attention kernels, for example, warn once and keep their nondeterministic backward pass. A common compromise: develop and debug in deterministic mode on a small configuration, train the large runs with the fast kernels, and rely on several seeds for the statistics.

Even deterministic mode only promises the same result on the same hardware and software. Change the GPU model, the CUDA version or the number of GPUs, and the bits change again. Long-term reproducibility therefore rests on the records described below, not on bits.

## Configs as files

Every number that affects a run belongs in a configuration, and the configuration belongs in a file: **one source of truth** for the learning rate, the batch size, the model width, the data paths, the seed. Constants scattered through the code ("I changed the dropout to 0.3 in `model.py` for that run") are the most common reason a result cannot be rerun.

```yaml
# configs/text_cls_base.yaml
seed: 0
data:
  name: ag_news
  max_length: 256
model:
  dim: 256
  layers: 4
  dropout: 0.1
train:
  lr: 3.0e-4 # PyYAML reads 3e-4, without the dot, as a string
  batch_size: 64
  epochs: 10
  warmup_steps: 500
```

A few rules make configs reliable:

- **Load the file, allow overrides from the command line** (`python train.py --config configs/text_cls_base.yaml train.lr=1.0e-4`), and then **save the fully resolved config**, with every default filled in and every override applied, into the run's directory. The file you started from is not enough: defaults in the code change over time.
- **Fail on unknown keys.** A typo such as `learnig_rate` should stop the run, not be silently ignored while the default is used.
- **Derive, do not duplicate.** If the number of steps follows from the epochs and the dataset size, compute it; do not store both.
- **Keep the base configs in Git** next to the code. Libraries such as Hydra or OmegaConf handle composition and overrides, but a YAML file, `argparse` and a dictionary go a long way.

## Logging metrics and artifacts

A run should leave behind enough to answer questions you have not thought of yet. What to log:

- **The config** (resolved) and the run's identity: name, start time, host, GPU type.
- **Scalars over time**: training loss every few steps, the learning rate (schedules have bugs), the gradient norm, validation metrics every evaluation, throughput (examples per second) and GPU memory. [[Debugging Training]] explains which of these reveal which problems.
- **Artifacts**: checkpoints, the predictions on the validation and test sets (so new metrics can be computed later without rerunning), confusion matrices and example outputs, and the console output (`python train.py 2>&1 | tee runs/<name>/train.log`, as in [[tmux and Long-Running Jobs]]).

Log the **step** with every scalar, not only the epoch, so curves from runs with different batch sizes or dataset sizes can be aligned. And log to disk even when you use a tracker, so a run's directory is self-contained.

An **experiment tracker** collects all this across runs and lets you compare curves and tables. Three widely used ones, described neutrally:

- **TensorBoard** writes event files into a local directory; a small web server plots them. It needs no account and no remote server, and works offline, but comparing many runs and their configs is limited.
- **Weights & Biases** is a hosted service (with a self-hosted option) that stores configs, metrics, system statistics and artifacts, records the Git commit automatically, and offers tables, reports and sweeps. Data leaves your machine unless you self-host, which matters for sensitive projects.
- **MLflow** is open-source; it logs parameters, metrics and artifacts to your own disk (by default a local SQLite file, `mlflow.db`, and an artifact folder) or to a server you run, and adds a model registry.

The code is similar in all of them:

```python
# TensorBoard
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter(log_dir=run_dir)
writer.add_scalar("train/loss", loss.item(), global_step=step)

# Weights & Biases
import wandb
wandb.init(project="text-cls", name=run_name, config=config)
wandb.log({"train/loss": loss.item()}, step=step)

# MLflow
import mlflow
mlflow.log_params(flat_config)
mlflow.log_metric("train/loss", loss.item(), step=step)
```

Which one matters less than using one consistently. Delete or mark failed and buggy runs so that the comparison table only contains runs you trust.

## Versioning code, data and environment

A config says *what you asked for*. To rerun it you also need the exact **code**, **data** and **software** it ran with.

**Code.** Record the Git commit and whether the working tree had uncommitted changes, and if so save the diff ([[Git on the Command Line]] shows the commands). `git diff HEAD` leaves out files that Git does not track yet, so run `git add -N` on new files first. Better: commit before launching, so the hash alone identifies the code. Tag the commits behind published tables.

**Data.** Datasets change: files are added, labels are corrected, preprocessing is rerun. Record a version for each dataset the run touches: a release name, or a **content hash**. Hashing a large dataset file by file is slow, so hash a **manifest** instead: a sorted list of relative paths with their sizes (or their own hashes), plus the split files. Sizes reveal files that were added, removed or cut short, but not a corrected label that leaves the file as long as before, so hash small files such as labels and splits by their content. Save the exact lists of training, validation and test examples with the run; if the split is computed by code, its seed is part of the config. Tools such as DVC or lakeFS version large data alongside Git; for many projects a manifest hash is enough.

**Environment.** Save the package versions (`pip freeze` or `conda env export`), the Python, PyTorch, CUDA and cuDNN versions, the driver and GPU model. A container image, identified by its digest, pins everything above the kernel driver ([[CUDA, Drivers and Python Environments]] covers environments and containers).

A few lines at the start of training write all of it into the run's directory:

```python
import hashlib, json, platform, subprocess, sys, torch

def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()

def manifest_hash(root, paths):              # root: a pathlib.Path; paths: files relative to it
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(f"{p}\t{(root / p).stat().st_size}\n".encode())
    return h.hexdigest()[:16]

def file_hash(path):                         # hashes the content: for small files
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]

meta = {
    "git_commit": sh("git", "rev-parse", "HEAD"),
    "git_dirty": sh("git", "status", "--porcelain") != "",
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "host": platform.node(),
    "data_manifest": manifest_hash(data_root, train_files + val_files + test_files),
    "labels": file_hash(data_root / "labels.csv"), "splits": file_hash(data_root / "splits.json"),
    "command": " ".join(sys.argv),
}
(run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
(run_dir / "requirements.txt").write_text(sh(sys.executable, "-m", "pip", "freeze"))
if meta["git_dirty"]:
    # raw bytes and --binary: a lost newline, a changed line ending or an image would make "git apply" reject the patch
    diff = subprocess.run(["git", "diff", "--binary", "HEAD"], capture_output=True).stdout
    (run_dir / "uncommitted.diff").write_bytes(diff)
```

## Checkpoints for resuming

Long jobs are interrupted: time limits on a cluster ([[Job Schedulers and Slurm]]), preemption, a crashed node. A run that can resume loses minutes instead of days. To continue *as if nothing happened*, a checkpoint must hold the full training state, not just the weights:

- model weights and the **optimizer state** (Adam's moment estimates; without them the first steps after a resume are badly scaled);
- the **learning-rate scheduler** and, for [[Mixed-Precision Training]] in float16, the gradient scaler;
- the **step and epoch** counters, and the best validation score so far if you keep a "best" checkpoint;
- the **random states** of Python, NumPy, PyTorch (CPU and GPU) and the data loader's generator, plus the position within the epoch if you resume mid-epoch.

```python
state = {
    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(), "step": step, "epoch": epoch,
    "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "loader": g.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
}
tmp = run_dir / "last.pt.tmp"
torch.save(state, tmp)
tmp.replace(run_dir / "last.pt")       # atomic rename: a crash mid-save leaves the old file intact
```

On start, the script looks for `last.pt` in its run directory and, if it exists, loads everything and continues from the saved step:

```python
# Since PyTorch 2.6, torch.load accepts only tensors and plain Python values by default.
# NumPy's state is neither, so this needs weights_only=False: only for files you wrote yourself.
state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
model.load_state_dict(state["model"])
optimizer.load_state_dict(state["optimizer"])
scheduler.load_state_dict(state["scheduler"])
step, epoch, rng = state["step"], state["epoch"], state["rng"]
random.setstate(rng["python"])
np.random.set_state(rng["numpy"])
torch.set_rng_state(rng["torch"])      # must be a CPU tensor, hence map_location="cpu"
g.set_state(rng["loader"])
if rng["cuda"] is not None:
    torch.cuda.set_rng_state_all(rng["cuda"])
```

Restoring the random states makes a run resumed at an epoch boundary follow the same data order as an uninterrupted one. In the middle of an epoch that is not enough: the loader draws the whole order when the epoch starts, so save the generator's state from that moment and skip the batches already seen. Most projects resume at an epoch boundary, which is simpler and usually enough. Keep the last checkpoint and the best one (by validation score), and delete the rest, or keep one every N steps if you may need to study training dynamics later. [[PyTorch Essentials]] covers `state_dict` and loading across devices.

## Naming and organizing runs

When you have hundreds of runs, the hardest question becomes "which run was that?". A few conventions answer it:

- **One run, one directory, never reused.** Everything the run produces goes into it: config, metadata, logs, metrics, checkpoints, predictions. A rerun gets a new directory.
- **Names that sort and say something**: a date and time, a short experiment name and the key differences, e.g. `2026-03-14_1532_textcls_lr3e-4_drop0.1_s0`. Put the full detail in the config, not the name, and keep the seed at the end so the seeds of one setting group together.
- **Group runs by experiment.** An experiment (a question, such as "does label smoothing help?") is a set of runs: a baseline and variants, several seeds each. Trackers have groups and tags for this; on disk, a folder per experiment works.
- **Write the question down before running**, and the answer after, in a short note per experiment: what was compared, which runs, what was concluded. Months later this is the most valuable file you have.
- **Keep a results table** (a CSV or a tracker report) that points to run directories, and make every number in a paper or report traceable to a row of it.

A layout that works:

```text
runs/
  label-smoothing/                       # one experiment = one question
    NOTES.md                             # hypothesis, runs, conclusion
    2026-03-14_1532_base_s0/
      config.yaml   meta.json   requirements.txt   train.log
      metrics.jsonl   last.pt   best.pt   val_predictions.csv
    2026-03-14_1533_ls0.1_s0/
    ...
```

## A reproducibility checklist

Before a run:

- the code is committed (or the diff is saved), and the config is a file in the repository;
- every random source is seeded from the config's seed, with separate generators where it helps;
- the data version and the split files are fixed and recorded;
- the environment is pinned (lock file, `environment.yml` or container image).

During and after a run:

- the resolved config, Git commit, data manifest hash, package versions, hardware and command line are saved in the run directory;
- metrics are logged with their step, to disk and to the tracker;
- checkpoints hold the full training state and are written atomically;
- predictions on the evaluation sets are saved.

For a result you report:

- several seeds, with the spread reported (mean ± standard deviation over $$n$$ seeds, or a confidence interval), as in [[Experiments and Statistics]];
- baselines tuned with the same budget ([[Hyperparameter Tuning]]);
- the commit is tagged, and the command that regenerates each table or figure is written down;
- a fresh clone, with the recorded environment, reruns one configuration end to end and lands within the reported spread.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">You set `torch.manual_seed(0)` and train the same model twice on the same GPU. The losses agree for the first 200 steps and then slowly drift apart. What is the likely cause, and how would you confirm it?</summary>

Nondeterministic GPU kernels: some reduction (atomic additions, or an autotuned cuDNN algorithm) adds in a different order in each run, and the tiny rounding differences grow during training (Figure 1c). Confirm by setting `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark = False` and `CUBLAS_WORKSPACE_CONFIG`, and rerunning: the two runs should now agree exactly, or the switch will name the operation that has no deterministic version.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You add one layer to a model, and the data order of your runs changes even though the seed is the same. Why, and how do you prevent it?</summary>

Both the initialization and the data loader's shuffling draw from PyTorch's global generator. The new layer consumes more random numbers at initialization, so the shuffling starts from a different point in the stream. Give the data loader its own `torch.Generator` seeded from the config, so the data order no longer depends on the model.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why save the fully resolved config into the run directory, when the config file you started from is already in Git?</summary>

Because the run's settings are the file *plus* the command-line overrides *plus* the defaults in the code at that moment. Overrides are not in the file, and defaults change in later commits. Only the resolved config, written at launch, says exactly what the run used.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A job is killed after 30 of 90 epochs and resumed from a checkpoint containing only the model weights and the epoch number. Name two things that will differ from an uninterrupted run.</summary>

The optimizer restarts with empty state (for Adam, zero moment estimates, so the first updates are badly scaled), and the learning-rate scheduler restarts from step 0 (repeating the warm-up or using the wrong learning rate). The random states are also lost, so the data order and augmentations of the remaining epochs differ. Save optimizer, scheduler, step and random states too.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your colleague's paper reports 91.4% from one seed with deterministic kernels, and says the result is "fully reproducible". In what sense is it, and what is missing?</summary>

It is bitwise reproducible: on the same hardware and software the same run gives 91.4% again. But it is one draw from the distribution over seeds; another seed might give 90.9% or 91.8%. To claim the method reaches about 91.4%, or beats a baseline, the paper needs several seeds and the spread, as in [[Experiments and Statistics]].

</details>

## Learn more

- [PyTorch: Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html): the official notes on seeding, `use_deterministic_algorithms`, cuDNN flags, `CUBLAS_WORKSPACE_CONFIG` and data loader workers.
- Pineau et al., [Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program)](https://arxiv.org/abs/2003.12206) (JMLR 2021): the machine learning reproducibility checklist and what was learned from applying it at a large conference.
- Summers and Dinneen, [Nondeterminism and Instability in Neural Network Optimization](https://arxiv.org/abs/2103.04514) (ICML 2021): every source of nondeterminism, down to a single bit flip at initialization, produces similar run-to-run variance.
- Bouthillier et al., [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098) (MLSys 2021): how much data sampling, initialization and data order each contribute to benchmark variance, and how to compare methods under it.
- [The Turing Way](https://book.the-turing-way.org/): an open handbook on reproducible research, with chapters on version control, data management, computational environments and containers.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** Run-to-run spread, measured. A PyTorch MLP (64 inputs, 128 hidden units, 10 classes; SGD with momentum 0.9, learning rate 0.05, batch 32, 30 epochs) on 1,078 training and 719 test images of handwritten digits, CPU only, one thread. The initialization and the shuffling order have separate seeds.

(a) 30 seeds: the curves spread out and end between 97.1% and 98.3% (mean 97.7%).

(b) Final accuracy when both seeds vary, when only one of them does, and when both are fixed: either source alone gives the whole spread, and fixed seeds give identical runs. One test image is 0.14 points, hence the discrete levels.

(c) How far apart two runs drift: the same initialization with another data order (green), or with one weight changed by 10⁻⁷ (red), at the learning rate of panels a and b (dashed) and at 0.2 (solid).

</div>
