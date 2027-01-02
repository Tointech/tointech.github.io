---
title: Experiment Tracking and Reproducibility
updated: 2027-01-02
order: 4
tags: [experiments, reproducibility, tools]
aliases: [Reproducibility, Experiment Tracking, Seeding, Determinism]
---

> **Why it matters.** Three months after a run you will need to answer: which code, which data, which settings and which software produced this number, and can I get it again? Without records the answer is often "no", and then you cannot build on the result, find a bug in it or defend it when someone asks. Most of the remedy is a few habits that take little time: fix the starting points of the random number generators (seeding), keep all settings in a file, log the scores and save the files a run produces, and record the version of the code, the data and the installed software with every run. This note covers why runs differ at all, what seeding can and cannot guarantee, and how to organize experiments so that every number can be traced back to its source.

**Builds on:** [[Experiments and Statistics]] · [[Git on the Command Line]] · [[CUDA, Drivers and Python Environments]] · [[PyTorch Essentials]]<br>**Leads to:** [[Hyperparameter Tuning]] · [[Debugging Training]] · [[Job Schedulers and Slurm]] · [[tmux and Long-Running Jobs]]
{: .nb-path}

## Why two runs differ

Run the same training script twice and the final accuracy often differs. The reasons fall into a few groups, from the easiest to control to the hardest.

- **Random choices in the code.** The weight initialization, the order in which the data loader shuffles examples, random changes to the examples (augmentation, such as crops, flips or hidden words), which units dropout switches off, and any random choice of a subset of the data. Each choice comes from a pseudo-random number generator, a function that computes a list of numbers that look random. The list is fully determined by its starting number, the **seed**: the same seed gives the same list.
- **Nondeterministic kernels.** A kernel is a small program that runs on the GPU, for example one that multiplies two matrices. It is deterministic if the same input always gives exactly the same output. Some kernels are not: they add the same numbers in a different order in each run, and the order changes the rounding, as explained below the list.
- **Software versions.** PyTorch runs on top of CUDA, NVIDIA's software for computing on its GPUs, and of cuDNN, NVIDIA's library of neural-network operations. A new release of any of them can change a kernel, a default setting or the way a function draws its random numbers. A new version of a data-processing library can change how images are resized or text is tokenized.
- **Hardware and parallelism.** Big sums are split into parts that are computed at the same time and then added up. A different GPU model or a different number of CPU threads (parallel workers of the processor) changes the split, and with it the rounding. So does a different number of GPUs, because each GPU then computes the gradient for a different share of the batch before the gradients are added together.
- **Silent changes to the inputs.** The dataset gained or lost files, the saved preprocessed data was computed again with newer code, or a default setting changed in the code. None of this is random, and no seed protects against it. The records described later in this note do.

**Why the order of a sum matters.** On paper, the order of additions changes nothing. A computer keeps only a limited number of digits and rounds after every addition ([[Floating-Point Numbers]] explains how), so a different order gives different rounding. Two examples:

- In float64, the 64-bit format with about 16 digits, $$(0.1 + 0.2) + 0.3 = 0.6000000000000001$$ but $$0.1 + (0.2 + 0.3) = 0.6$$.
- In float32, the 32-bit format with about 7 digits that most training uses, the effect is larger. Near $$10^8$$ neighbouring float32 numbers are 8 apart, so $$10^8 + 1$$ rounds back to $$10^8$$ and the 1 is lost. Hence $$((10^8 + 1) - 10^8) + 1 = 0 + 1 = 1$$. In another order, $$(10^8 - 10^8) + (1 + 1) = 2$$.

A GPU often computes a sum with thousands of threads, small workers that run at the same time, and each adds its number to the total whenever it finishes ("atomic additions"). Which one finishes first depends on timing. So the last digits of a gradient can change from run to run even with a fixed seed. Convolutions are a second source. With the setting `torch.backends.cudnn.benchmark = True`, cuDNN times several convolution algorithms at the start and keeps the fastest. Another one may win in the next run, and it adds the numbers in a different order.

Figure 1 measures the effect of random choices and of rounding on a small problem: a two-layer network that classifies the small images of handwritten digits that come with the Python library scikit-learn, trained on a CPU. Over 30 seeds the test accuracy has a standard deviation of 0.31 points (percentage points, panel a). Panel b varies one source at a time. Changing only the initialization gives 0.34 points and changing only the data order gives 0.30, about as much as changing both. So either source alone is enough to produce the whole variation.

With the same seeds, 30 reruns gave weights that were identical in every bit. Running the same seeds with 2 or 8 CPU threads instead of 1 changed the final weights by up to $$6 \times 10^{-7}$$. Only the order of the additions differed between these runs. Here the change was too small to alter any prediction.

Such a tiny difference can stay tiny or grow during training. Panel c starts two runs from the same weights, except that one weight is changed by $$10^{-7}$$, about the rounding error of a float32 number near 1. It then measures the distance between the two runs: the length of the difference between their weight vectors. At learning rate 0.05 the distance stays near $$10^{-6}$$. At learning rate 0.2 it reaches 0.5 within 500 steps, which is five million times $$10^{-7}$$. For comparison, two runs with a different data order end up 11.6 apart at this learning rate, about 20 times as far. The effect can be larger in deeper networks. Summers and Dinneen (2021) changed a single bit of the initial weights of several networks, from small convolutional networks for the CIFAR-10 images to a recurrent language model. The final models then varied about as much as with a new random seed. That is why "same seed" on a GPU does not mean "same result" unless the kernels are deterministic too.

<figure class="nb-fig">
<img src="/assets/img/notebook/reproducibility-seed-spread.png" alt="Three panels. a: test accuracy against epoch for 30 seeds of the same training script, one thin blue line per seed with the mean in black; the lines rise from about 82% to between 97.1% and 98.3% after 30 epochs. b: final test accuracy of 30 runs in each of four conditions: both seeds vary (standard deviation 0.31 points), only the initialization seed varies (0.34), only the data-order seed varies (0.30), and the same seeds for all 30 runs (0, all at 97.36%). c: L2 distance between two runs' parameter vectors against training step, log scale. With another data order the distance rises quickly to about 2.3 at learning rate 0.05 and about 11.6 at learning rate 0.2. With one weight nudged by 1e-7 the distance stays below 1e-5 at learning rate 0.05, but at learning rate 0.2 it jumps after 150 to 250 steps and levels off near 0.5." width="680" loading="lazy">
<figcaption>Figure 1. The same small network trained many times on digit images. (a) 30 seeds: the curves spread out and end between 97.1% and 98.3%. (b) Changing only the initialization, or only the data order, already gives the whole spread; fixing both gives identical runs. (c) How far two runs drift apart, at learning rate 0.05 (dashed) and 0.2 (solid): with another data order (green), or after changing one weight by 10⁻⁷ (red). <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, as bundled with scikit-learn. Figure drawn for this notebook (models trained on a server CPU).</span></figcaption>
</figure>

The word "reproducible" is used for two different goals:

- **Bitwise reproducibility**: the same code, data, environment and hardware give exactly the same weights, down to the last bit. This is useful for debugging, because an error that appears at step 31,415, say, appears there every time. It also lets you check that reorganizing the code changed nothing.
- **Statistical reproducibility**: someone reruns your method, with their own seeds and perhaps other hardware, and gets results within the spread you reported. A scientific claim is about the method, not about one run, so this is the kind it needs. You have to report the spread over several seeds, as [[Experiments and Statistics]] explains. If the method wins only with seed 42, the seed made the difference, not the method.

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

The global generator of a library is the one its functions use when you do not pass another.

`PYTHONHASHSEED` is needed because of Python sets. Python turns each string into a number, its hash, and a loop over a set of strings visits them in an order that depends on these hashes. By default the hashes are different each time Python starts, so the order of the loop changes too. Setting `PYTHONHASHSEED` fixes them. It only takes effect when a Python interpreter starts, so set it in the shell (`PYTHONHASHSEED=0 python train.py`) if your code loops over sets, for example to give each word of a vocabulary its number.

The data loader needs two more things. Its shuffling uses PyTorch's generator, and its workers, separate processes that load examples in parallel ([[PyTorch Essentials]]), each get their own seed computed from it. PyTorch sets the seed of `torch` and of Python's `random` in each worker. Only recent versions also do this for NumPy, so the PyTorch reproducibility notes recommend setting both yourself. In the code below, `% 2**32` keeps the seed below $$2^{32}$$, because NumPy accepts no larger seeds:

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

The loader now has its own `generator`, and this has a second advantage. Suppose you add a layer to the model. Its initial weights take more random numbers from the global generator. If the loader used that generator too, its shuffling would now start from a later point in the list, and the batches would come in a different order. With its own generator the order stays the same. So use one generator for each purpose (initialization, data order, augmentation). When you then change one part of the system, the random choices of the other parts stay as they were, and the comparison shows only the effect of your change. Figure 1b varies one source at a time in this way.

**What seeding guarantees.** On the same machine, with the same software, same data and same number of workers and threads, the random draws are the same. On a CPU, that usually makes the whole run bitwise identical, as in Figure 1.

**What it does not guarantee.** Identical results with nondeterministic GPU kernels, on other hardware, with other library versions, with a different number of workers or GPUs, or after continuing from a saved checkpoint without restoring the state of the random generators (see [below](#checkpoints-for-resuming)). And it does not tell you whether another seed would give a similar result.

### Deterministic mode on GPUs

To make GPU runs bitwise repeatable, PyTorch has a switch that selects the deterministic version of each operation and raises an error where none exists. cuBLAS, which appears in the last comment, is NVIDIA's library for matrix multiplication:

```python
torch.use_deterministic_algorithms(True)       # error on any op without a deterministic version
torch.backends.cudnn.benchmark = False         # do not autotune: the chosen algorithm could change
torch.backends.cudnn.deterministic = True      # deterministic cuDNN convolutions only
# cuBLAS also needs this environment variable, set before CUDA is initialized:
#   export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

How much this costs depends on the model. Some operations get slower. An example is the gradient of an embedding table: many tokens may add to the same row, and the deterministic version may have to do these additions one after the other instead of in parallel. Turning off `cudnn.benchmark` can slow convolutional networks, because the fastest algorithm is no longer searched for. A few operations have no deterministic version at all, and the switch then stops the program with an error that names them. You can pass `warn_only=True` to get warnings instead, but then the run is no longer guaranteed to repeat. For example, PyTorch's fast attention kernels, which compute the whole attention step in one kernel, warn once and still compute their gradient in a nondeterministic way.

A common compromise is to develop and debug a small configuration in deterministic mode, and to train the large runs with the fast kernels. For the large runs you then repeat the training with several seeds and report the spread.

Even deterministic mode only promises the same result on the same hardware and software. Change the GPU model, the CUDA version or the number of GPUs, and the last digits change again. In a few years you will probably not have the same machine and software. What you can keep are the records described below, which let you rerun the method and check that the result falls within the reported spread.

## Configs as files

Put every setting that affects a run into one file, the configuration or **config**: the learning rate, the batch size, the model width, the data paths, the seed. There is then a single place to look up what a run used. If settings are spread through the code, this knowledge gets lost. Suppose you changed the dropout to 0.3 in `model.py` for one run and then changed it back: nothing records that this run used 0.3. Here is a config for a small text classifier, in the YAML format (AG News is a dataset of news articles in four topics):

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

- **Load the file, allow overrides from the command line** (`python train.py --config configs/text_cls_base.yaml train.lr=1.0e-4`), and then **save the fully resolved config** into the run's directory: the final list of settings, with every default filled in and every command-line change applied. In this example the saved file must say `lr: 1.0e-4`, although the original file says `3.0e-4`. Settings that the file does not mention take their default from the code, and these defaults change over time.
- **Fail on unknown keys.** A typo such as `learnig_rate` should stop the run, not be silently ignored while the default is used.
- **Store each fact once.** The number of steps follows from the number of epochs, the dataset size and the batch size. With 120,000 examples and batches of 64, one epoch has 1,875 steps and 10 epochs have 18,750. Let the code compute this. If you also write 18,750 into the config, it becomes wrong as soon as someone changes the batch size.
- **Keep the base configs in Git** next to the code. Libraries such as Hydra or OmegaConf combine several config files and apply changes from the command line. For a small project you do not need them: read one YAML file into a dictionary and take changes with `argparse`, Python's built-in module for command-line options.

## Logging metrics and artifacts

Rerunning a model only to get one more number is expensive, so save more than you need today. What to log:

- **The config** (resolved) and what identifies the run: name, start time, the machine it ran on, GPU type.
- **Single numbers over time**, called scalars: the training loss every few steps, the learning rate (so you can see that its schedule does what you intended), the gradient norm (the overall size of the gradient), the validation scores at every evaluation, the speed in examples per second, and the GPU memory in use. [[Debugging Training]] explains which of these reveal which problems.
- **Artifacts**, the files a run produces: checkpoints (saved copies of the model during training), the predictions on the validation and test sets (so new metrics can be computed later without rerunning), confusion matrices (how often each class was predicted as each other class) and example outputs, and everything printed on the screen. The command `python train.py 2>&1 | tee runs/<name>/train.log` shows this text and writes it to a file, error messages included ([[tmux and Long-Running Jobs]]).

Log the **step** with every scalar, not only the epoch. An epoch means a different number of steps when the batch size or the dataset changes, and with the step (and the batch size in the config) you can draw the curves of such runs on a common axis. Also write the numbers to disk, even when you use one of the tools below. The run's directory then holds everything, also if you later lose access to the tool.

An **experiment tracker** collects all this across runs and lets you compare curves and tables. Three widely used ones:

- **TensorBoard** writes the logged numbers to files on your own disk, and a small program on your machine plots them in the browser. It needs no account and works offline. It is made for looking at curves and offers less for comparing the configs of many runs.
- **Weights & Biases** is a web service that stores configs, metrics, hardware use and artifacts. It records the Git commit automatically and offers tables, reports and automatic hyperparameter searches ("sweeps"). Your data goes to the company's servers, unless you run the service on a server of your own. Check whether this is allowed if your project has confidential data.
- **MLflow** is open-source; it logs parameters, metrics and artifacts to your own disk (by default a small database file, `mlflow.db`, and an artifact folder) or to a server you run. It also has a model registry, a list of trained models with their versions.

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

Any of them will do, as long as all runs of a project are in the same one, since you can only compare runs that are in one place. Delete or mark failed and buggy runs so that the comparison table only contains runs you trust.

## Versioning code, data and environment

A config says *what you asked for*. To rerun it you also need the exact **code**, **data** and **software** it ran with.

**Code.** A Git commit is a saved version of the code, and its hash is the long string of letters and digits that identifies it. Record the hash of the current commit. Also record whether some files had changes that were not committed yet, and if so save these changes, the output of `git diff HEAD` ([[Git on the Command Line]] shows the commands). That output leaves out new files that Git does not track yet, so run `git add -N` on them first. It is simpler to commit before starting a run, because the hash alone then identifies the code. When a table is published, give the commit behind it a name with a Git tag, so that you find it again.

**Data.** Datasets change: files are added, labels are corrected, preprocessing is rerun. Record a version for each dataset the run uses: a release name, or a **content hash**. A hash function such as SHA-256 turns the whole content of a file into a short string, and if one byte of the file changes, the string changes completely. So equal hashes mean equal files.

Computing the hash of every file in a large dataset is slow, because every byte has to be read. Hash a **manifest** instead: a sorted list of all file names with their sizes. This shows when files were added, removed or cut short. It does not show a change that leaves the size the same, such as a label corrected from 3 to 5. So hash small files by their content, above all the labels and the lists that say which example belongs to the training, validation and test set. Save the exact lists of training, validation and test examples with the run; if the split is computed by code, its seed is part of the config. Tools such as DVC or lakeFS keep old versions of large datasets, as Git does for code. A manifest hash only tells you that the data changed; it cannot bring the old version back. If your data hardly ever changes, that is enough.

**Environment.** Save the package versions (`pip freeze` or `conda env export`), the Python, PyTorch, CUDA and cuDNN versions, the driver and GPU model. A container image goes further. It is a file that holds the whole software installation, from the system libraries to the Python packages, and its digest (again a hash) identifies it exactly. Only the GPU driver stays outside, because it belongs to the machine ([[CUDA, Drivers and Python Environments]] covers environments and containers).

A few lines at the start of training write all of it into the run's directory. In the code, `data_root` is the folder of the dataset, `run_dir` the folder of this run, and `train_files`, `val_files` and `test_files` are the lists of files in each split:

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

Long jobs get interrupted. A shared cluster stops a job at its time limit ([[Job Schedulers and Slurm]]) or to make room for a more urgent one (preemption), and machines crash. If the run saves a **checkpoint**, a file with its current state, every half hour, say, an interruption costs at most the last half hour and not the whole run. To continue *as if nothing happened*, a checkpoint must hold the full training state, not just the weights:

- model weights and the **optimizer state** (for [[Momentum and Adam|Adam]], the running averages of the gradients and of their squares, which set the size of each step; without them Adam has to build these averages up again from a few noisy batches);
- the **learning-rate scheduler**, which knows how far along its schedule the run is, and, for [[Mixed-Precision Training]] in float16, the gradient scaler with its current scaling factor;
- the **step and epoch** counters, and the best validation score so far if you keep a "best" checkpoint;
- the **random states** of Python, NumPy, PyTorch (CPU and GPU) and the data loader's generator, plus the position within the epoch if you resume in the middle of one.

In the code, `state_dict()` returns the current state of each object, `g` is the data loader's generator from above, and "rng" stands for random number generator. The checkpoint is first written to a temporary file and then renamed. Renaming either happens completely or not at all (it is **atomic**), so a crash during the save cannot leave you with half a checkpoint:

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

If the checkpoint was saved between two epochs, restoring the random states gives the remaining epochs the same data order as in an uninterrupted run. In the middle of an epoch that is not enough, because the loader draws the order for the whole epoch when the epoch starts. You then have to save the generator's state from that moment, draw the same order again and skip the batches already seen. It is simpler to save and resume only between epochs, if an epoch is short enough that you can afford to repeat one.

Checkpoints are big files. Keep the last one, to resume from, and the best one by validation score, to use afterwards, and delete the rest. Keep one every few thousand steps only if you want to study later how the model changed during training. [[PyTorch Essentials]] covers `state_dict` and loading a checkpoint on another device, for example a GPU checkpoint on a CPU.

## Naming and organizing runs

With hundreds of runs it becomes hard to find the one you mean. A few conventions help:

- **One run, one directory, never reused.** Everything the run produces goes into it: config, metadata, logs, metrics, checkpoints, predictions. A rerun gets a new directory.
- **Names that sort and say something**: a date and time, a short experiment name and the key differences, e.g. `2026-03-14_1532_textcls_lr3e-4_drop0.1_s0`. This run started on 14 March 2026 at 15:32, and it is the text classifier with learning rate 0.0003, dropout 0.1 and seed 0. With the date first, an alphabetical list is also in order of time. Put the full detail in the config, not the name, and keep the seed at the end, so that names which differ only in the seed are easy to recognize.
- **Group runs by experiment.** An experiment (a question, such as "does label smoothing help?") is a set of runs: a baseline and variants, several seeds each. Trackers have groups and tags for this; on disk, a folder per experiment works.
- **Write the question down before running**, and the answer after, in a short note per experiment: what was compared, which runs, what was concluded. The logs show what happened, but only this note says why you ran the experiment and what you learned.
- **Keep a results table** (a CSV or a tracker report) that points to run directories, and make every number in a paper or report traceable to a row of it.

An example layout, where `base` is the baseline and `ls0.1` the variant with label smoothing 0.1:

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
- every random source is seeded from the config's seed, with a separate generator for each purpose, such as initialization and data order;
- the data version and the split files are fixed and recorded;
- the environment is pinned: a file lists the exact version of every package (a lock file or `environment.yml`), or a container image holds them.

During and after a run:

- the resolved config, Git commit, data manifest hash, package versions, hardware and command line are saved in the run directory;
- metrics are logged with their step, to disk and to the tracker;
- checkpoints hold the full training state and are written atomically (to a temporary file, then renamed);
- predictions on the evaluation sets are saved.

For a result you report:

- several seeds, with the spread reported (mean ± standard deviation over $$n$$ seeds, or a confidence interval), as in [[Experiments and Statistics]];
- baselines tuned with the same budget ([[Hyperparameter Tuning]]);
- the commit is tagged, and the command that regenerates each table or figure is written down;
- you have tested it: a new copy of the repository, with the recorded environment, reruns one configuration from start to end and gives a result within the reported spread.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">You set `torch.manual_seed(0)` and train the same model twice on the same GPU. The losses agree for the first 200 steps and then slowly drift apart. What is the likely cause, and how would you confirm it?</summary>

Nondeterministic GPU kernels. Some sum is added up in a different order in each run, either because parallel threads finish in a different order or because cuDNN picked another convolution algorithm. This changes the rounding, and the tiny differences grow during training (Figure 1c). Confirm by setting `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark = False` and `CUBLAS_WORKSPACE_CONFIG`, and rerunning: the two runs should now agree exactly, or the switch will name the operation that has no deterministic version.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You add one layer to a model, and the data order of your runs changes even though the seed is the same. Why, and how do you prevent it?</summary>

Both the initialization and the data loader's shuffling draw from PyTorch's global generator. The new layer consumes more random numbers at initialization, so the shuffling starts from a later point in the generator's list of numbers. Give the data loader its own `torch.Generator` seeded from the config, so the data order no longer depends on the model.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why save the fully resolved config into the run directory, when the config file you started from is already in Git?</summary>

Because the run's settings are the file *plus* the command-line overrides *plus* the defaults in the code at that moment. Overrides are not in the file, and defaults change in later commits. Only the resolved config, the final list of settings written when the run starts, says exactly what the run used.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A job is killed after 30 of 90 epochs and resumed from a checkpoint containing only the model weights and the epoch number. Name two things that will differ from an uninterrupted run.</summary>

The optimizer restarts with empty state: Adam loses its running averages of past gradients, so its first updates rest on only a few noisy batches. And the learning-rate scheduler restarts from step 0 (repeating the warm-up or using the wrong learning rate). The random states are also lost, so the data order and augmentations of the remaining epochs differ. Save optimizer, scheduler, step and random states too.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your colleague's paper reports 91.4% from one seed with deterministic kernels, and says the result is "fully reproducible". In what sense is it, and what is missing?</summary>

It is bitwise reproducible: on the same hardware and software the same run gives 91.4% again. But this is the result of one seed; another might give 90.9% or 91.8%, say. To claim the method reaches about 91.4%, or beats a baseline, the paper needs several seeds and the spread of their results, as in [[Experiments and Statistics]].

</details>

## Learn more

- [PyTorch: Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html): the official notes on seeding, `use_deterministic_algorithms`, cuDNN flags, `CUBLAS_WORKSPACE_CONFIG` and data loader workers.
- Pineau et al., [Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program)](https://arxiv.org/abs/2003.12206) (JMLR 2021): the machine learning reproducibility checklist and what was learned from applying it at a large conference.
- Summers and Dinneen, [Nondeterminism and Instability in Neural Network Optimization](https://arxiv.org/abs/2103.04514) (ICML 2021): every source of nondeterminism, down to a single bit flip at initialization, produces similar run-to-run variance.
- Bouthillier et al., [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098) (MLSys 2021): how much data sampling, initialization and data order each contribute to benchmark variance, and how to compare methods under it.
- [The Turing Way](https://book.the-turing-way.org/): an open handbook on reproducible research, with chapters on version control, data management, computational environments and containers.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** Run-to-run spread, measured. A PyTorch MLP, a network of fully connected layers (64 inputs, one per pixel, 128 hidden units, 10 classes; SGD with momentum 0.9, learning rate 0.05, batch 32, 30 epochs) on 1,078 training and 719 test images of handwritten digits, CPU only, one thread. The initialization and the shuffling order have separate seeds.

(a) 30 seeds: the curves spread out and end between 97.1% and 98.3% (mean 97.7%).

(b) Final accuracy when both seeds vary, when only one of them does, and when both are fixed: either source alone gives the whole spread, and fixed seeds give identical runs. One of the 719 test images is worth 100/719 = 0.14 points, so the accuracies lie on separate levels 0.14 points apart.

(c) How far apart two runs drift: the same initialization with another data order (green), or with one weight changed by 10⁻⁷ (red), at the learning rate of panels a and b (dashed) and at 0.2 (solid).

</div>
