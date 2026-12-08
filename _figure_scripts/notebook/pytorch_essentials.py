"""PyTorch Essentials note: DataLoader throughput against num_workers, and the memory kept alive by summing losses.

Two steps, because the plotting Python (nbstyle, matplotlib) and the PyTorch Python are different environments:

    # 1. measure, on CPU only, with any Python that has torch + torchvision + psutil (writes data/pytorch_essentials_cpu.json)
    CUDA_VISIBLE_DEVICES="" /path/to/torch/python pytorch_essentials.py --measure
    # 2. plot, with the notebook's Python
    python pytorch_essentials.py

(a) A Dataset of 2,000 JPEG images (256 x 256, synthetic smooth textures plus noise, encoded once in memory). Each
__getitem__ decodes one JPEG, takes a RandomResizedCrop to 224 x 224, flips at random and normalises: a typical image
pipeline. Batches of 64. For each num_workers we time 1,280 images after the first batch (so worker start-up is not
counted), three repeats, median. "loader alone": the loop does nothing with the batch. "with a 50 ms step": the loop
sleeps 50 ms per batch, standing in for a GPU training step (the main process waits, as it does on a GPU).
The main process uses one intra-op thread, like each worker does.
(b) A validation loop over 60 batches of 512 through an MLP 1024-4096-4096-10, in a fresh process per variant; resident
memory (RSS) after each batch, minus RSS before the loop.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "data" / "pytorch_essentials_cpu.json"
WORKERS = [0, 1, 2, 4, 8, 16]


# ----------------------------------------------------------------------------------------------- measurement (torch)
def make_jpegs(n=2000, size=256, seed=0):
    import torch
    import torch.nn.functional as F
    from torchvision.io import encode_jpeg

    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        low = torch.rand(3, 16, 16, generator=g)
        img = F.interpolate(low[None], size=(size, size), mode="bicubic", align_corners=False)[0]
        img = img + 0.08 * torch.randn(3, size, size, generator=g)
        out.append(encode_jpeg((img.clamp(0, 1) * 255).to(torch.uint8), quality=90))
    return out


class JpegDataset:  # a map-style dataset: __len__ and __getitem__
    def __init__(self, blobs):
        from torchvision.transforms import v2

        self.blobs = blobs
        self.tf = v2.Compose([v2.RandomResizedCrop(224, antialias=True), v2.RandomHorizontalFlip(),
                              v2.ToDtype(__import__("torch").float32, scale=True),
                              v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.blobs)

    def __getitem__(self, i):
        from torchvision.io import decode_jpeg

        return self.tf(decode_jpeg(self.blobs[i])), i % 10


def time_loader(ds, workers, step_s, n_images=1280, bs=64):
    from torch.utils.data import DataLoader

    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=workers, persistent_workers=False,
                    prefetch_factor=4 if workers else None)
    it = iter(dl)
    next(it)  # first batch includes worker start-up
    t0 = time.perf_counter()
    seen = 0
    while seen < n_images:
        x, _ = next(it)
        if step_s:
            time.sleep(step_s)
        seen += x.shape[0]
    dt = time.perf_counter() - t0
    del it
    return seen / dt


def leak_child(variant):
    import gc

    import psutil
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    torch.set_num_threads(4)
    model = nn.Sequential(nn.Linear(1024, 4096), nn.ReLU(), nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 10))
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    batches = [(torch.randn(512, 1024), torch.randint(0, 10, (512,))) for _ in range(4)]
    proc = psutil.Process()
    gc.collect()
    base = proc.memory_info().rss
    total, mem = 0.0, []
    for step in range(60):
        x, y = batches[step % 4]
        if variant == "no_grad":
            with torch.no_grad():
                loss = loss_fn(model(x), y)
            total += loss.item()
        else:
            loss = loss_fn(model(x), y)
            total += loss if variant == "tensor" else loss.item()
        mem.append((proc.memory_info().rss - base) / 2**20)
    print(json.dumps(mem))


def measure():
    import os
    import subprocess

    import torch

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run with CUDA_VISIBLE_DEVICES=\"\" (CPU only)"
    torch.set_num_threads(1)
    blobs = make_jpegs()
    ds = JpegDataset(blobs)
    res = {"workers": WORKERS, "alone": [], "step50": [], "cpus": os.cpu_count(), "torch": torch.__version__,
           "jpeg_kb": sum(b.numel() for b in blobs) / len(blobs) / 1024}
    for w in WORKERS:
        for key, step in [("alone", 0.0), ("step50", 0.05)]:
            runs = sorted(time_loader(ds, w, step) for _ in range(3))
            res[key].append(runs[1])
            print(w, key, [round(r) for r in runs], flush=True)
    res["leak"] = {}
    for v in ["tensor", "item", "no_grad"]:
        out = subprocess.run([sys.executable, __file__, "--leak-child", v], capture_output=True, text=True, check=True)
        res["leak"][v] = json.loads(out.stdout.strip().splitlines()[-1])
        print(v, round(res["leak"][v][-1]), "MiB", flush=True)
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------------------- plotting
def plot():
    from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

    r = json.loads(CACHE.read_text())
    w = np.array(r["workers"])
    fig, axes = new_figure(1, 2, height=3.3)

    ax = axes[0]
    alone, step = np.array(r["alone"]), np.array(r["step50"])
    ideal = alone[1] * w[1:]
    xs = np.arange(len(w))
    ax.plot(xs[1:], ideal, color=LIGHT, ls="--", lw=1)
    ax.plot(xs, alone, "o-", color=C["blue"], label="loader alone")
    ax.plot(xs, step, "s-", color=C["orange"], label="with a 50 ms training step")
    cap = 64 / 0.05
    ax.axhline(cap, color=C["orange"], lw=0.8, ls=":")
    ax.text(2.45, cap * 1.06, "ceiling of a 50 ms step: 1,280 img/s", color=GREY, fontsize=8, va="bottom")
    ax.text(xs[-1] + 0.1, ideal[-1], "linear\nscaling", color=GREY, fontsize=8, ha="left", va="center")
    ax.set_xticks(xs, [str(v) for v in w])
    ax.set_yscale("log")
    ax.set_xlim(-0.4, len(w) - 0.2)
    ax.set_ylim(alone.min() * 0.6, ideal[-1] * 1.5)
    ax.set_xlabel("num_workers")
    ax.set_ylabel("images per second (log scale)")
    for i in [0, 1, len(w) - 1]:
        ax.text(xs[i], alone[i] / 1.15, f"{alone[i]:,.0f}", ha="center", va="top", fontsize=7.5, color=C["blue"])
    ax.legend(loc="lower right")
    panel(ax, "a", "DataLoader throughput", "JPEG decode + random crop + flip per image, batches of 64, CPU", x=-0.12)

    ax = axes[1]
    steps = np.arange(1, 61)
    lab = {"tensor": "total += loss", "item": "total += loss.item()", "no_grad": "torch.no_grad() + .item()"}
    col = {"tensor": C["red"], "item": C["blue"], "no_grad": C["green"]}
    for v in ["tensor", "item", "no_grad"]:
        m = np.array(r["leak"][v])
        ax.plot(steps, m, color=col[v], label=lab[v])
        if v != "item":
            ax.text(61.5, m[-1], f"{m[-1]:,.0f} MiB", color=col[v] if v == "tensor" else GREY, fontsize=7.5, va="center")
    ax.set_xlim(0, 70)
    ax.set_xlabel("validation batch")
    ax.set_ylabel("extra process memory (MiB)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.95))
    panel(ax, "b", "Summing loss tensors keeps every graph", "validation loop, MLP 1024-4096-4096-10, batches of 512", x=-0.12)
    print(save(fig, "pytorch-essentials-dataloader-memory"))


if __name__ == "__main__":
    if "--leak-child" in sys.argv:
        leak_child(sys.argv[sys.argv.index("--leak-child") + 1])
    elif "--measure" in sys.argv:
        measure()
    else:
        plot()
