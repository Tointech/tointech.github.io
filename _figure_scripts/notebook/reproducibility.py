"""Experiment Tracking and Reproducibility note: where run-to-run spread comes from, measured on CPU.

A small PyTorch MLP (64-128-10, SGD with momentum, batch 32, 30 epochs) on scikit-learn's digits
(1,078 training and 719 test images, the split of the Experiments and Statistics note). The weight initialisation and
the shuffling order have separate seeds, so each can be varied alone. 30 runs per condition.

Two steps, because the plotting Python (nbstyle, matplotlib) and the PyTorch Python are different environments:

    CUDA_VISIBLE_DEVICES="" /path/to/torch/python reproducibility.py --measure   # writes data/reproducibility_runs.json
    python reproducibility.py                                                   # draws the figure
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "data" / "reproducibility_runs.json"
N = 30
EPOCHS = 30
LR = 0.05
SNAP = 10  # record the parameter vector every SNAP steps


# ----------------------------------------------------------------------------------------------- measurement (torch)
def train(job):
    """job = (init_seed, data_seed, threads, nudge, snapshots[, lr]). Returns test accuracy per epoch, predictions, snapshots."""
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, TensorDataset

    init_seed, data_seed, threads, nudge, want_snaps = job[:5]
    lr = job[5] if len(job) > 5 else LR
    torch.set_num_threads(threads)
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
    Xtr, Xte = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xte, dtype=torch.float32)
    ytr, yte = torch.tensor(ytr), torch.tensor(yte)

    torch.manual_seed(init_seed)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    if nudge:
        with torch.no_grad():
            model[0].weight[0, 28] += nudge  # pixel 28 lies in the middle of the digit (pixel 0 is always blank)
    g = torch.Generator().manual_seed(data_seed)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=32, shuffle=True, generator=g)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    flat = lambda: torch.cat([p.detach().flatten() for p in model.parameters()]).numpy().copy()
    snaps, accs, step = [flat()] if want_snaps else [], [], 0
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if want_snaps and step % SNAP == 0:
                snaps.append(flat())
        model.eval()
        with torch.no_grad():
            pred = model(Xte).argmax(1)
        accs.append((pred == yte).float().mean().item() * 100)
    return {"acc": accs, "pred": pred.tolist(), "snaps": np.array(snaps).tolist() if want_snaps else None,
            "final": flat().tolist()}


def measure():
    import os
    from multiprocessing import get_context

    import numpy as np

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run with CUDA_VISIBLE_DEVICES=\"\" (CPU only)"
    seeds = range(1, N + 1)
    jobs = {
        "all": [(s, s + 1000, 1, 0.0, False) for s in seeds],
        "order": [(0, s + 1000, 1, 0.0, False) for s in seeds],
        "init": [(s, 1000, 1, 0.0, False) for s in seeds],
        "same": [(0, 1000, 1, 0.0, False) for _ in seeds],
        "pair": [(0, 1000, 1, 0.0, True), (0, 1000, 1, 1e-7, True), (0, 1001, 1, 0.0, True), (1, 1000, 1, 0.0, True)],
        "pair_hi": [(0, 1000, 1, 0.0, True, 0.2), (0, 1000, 1, 1e-7, True, 0.2), (0, 1001, 1, 0.0, True, 0.2)],
        "threads": [(0, 1000, t, 0.0, False) for t in (1, 2, 4, 8)],
    }
    out = {}
    with get_context("spawn").Pool(16) as pool:
        for k, js in jobs.items():
            out[k] = pool.map(train, js)
            print(k, [round(r["acc"][-1], 2) for r in out[k]][:8], flush=True)
    same = np.array([r["final"] for r in out["same"]])
    th = np.array([r["final"] for r in out["threads"]])
    res = {k: [r["acc"] for r in v] for k, v in out.items() if not k.startswith("pair")}
    res["same_bitwise_identical"] = bool((same == same[0]).all())
    res["threads_max_abs_diff"] = [float(np.abs(t - th[0]).max()) for t in th]
    snaps = [np.array(r["snaps"]) for r in out["pair"]]
    res["dist_nudge"] = np.linalg.norm(snaps[1] - snaps[0], axis=1).tolist()
    res["dist_order"] = np.linalg.norm(snaps[2] - snaps[0], axis=1).tolist()
    res["dist_init"] = np.linalg.norm(snaps[3] - snaps[0], axis=1).tolist()
    res["norm_ref"] = np.linalg.norm(snaps[0], axis=1).tolist()
    hi = [np.array(r["snaps"]) for r in out["pair_hi"]]
    res["dist_nudge_hi"] = np.linalg.norm(hi[1] - hi[0], axis=1).tolist()
    res["dist_order_hi"] = np.linalg.norm(hi[2] - hi[0], axis=1).tolist()
    ph = [np.array(r["pred"]) for r in out["pair_hi"]]
    res["pred_diff_nudge_hi"] = int((ph[1] != ph[0]).sum())
    res["pred_diff_order_hi"] = int((ph[2] != ph[0]).sum())
    res["acc_pair_hi"] = [r["acc"][-1] for r in out["pair_hi"]]
    p = [np.array(r["pred"]) for r in out["pair"]]
    res["pred_diff_nudge"] = int((p[1] != p[0]).sum())
    res["pred_diff_order"] = int((p[2] != p[0]).sum())
    res["acc_pair"] = [r["acc"][-1] for r in out["pair"]]
    print({k: v for k, v in res.items() if not isinstance(v, list) or k.startswith(("threads", "acc_pair", "pred_diff"))})
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(res))


# ---------------------------------------------------------------------------------------------------------- plotting
def plot():
    from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

    r = json.loads(CACHE.read_text())
    fig, axes = new_figure(1, 3, height=3.3)

    ax = axes[0]
    A = np.array(r["all"])
    ep = np.arange(1, A.shape[1] + 1)
    for a in A:
        ax.plot(ep, a, color=C["blue"], lw=0.6, alpha=0.35)
    ax.plot(ep, A.mean(0), color="black", lw=1.4, label="mean of 30 seeds")
    ax.fill_between(ep, A.min(0), A.max(0), color=C["blue"], alpha=0.10, lw=0)
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(94, 99.2)
    ax.legend(loc="lower right")
    panel(ax, "a", "Same code, 30 seeds", "one line per seed; shaded: min to max", x=-0.14)

    ax = axes[1]
    conds = [("all", "both\nvary", C["blue"]), ("init", "init\nonly", C["orange"]),
             ("order", "order\nonly", C["green"]), ("same", "same\nseeds", C["black"])]
    rng = np.random.default_rng(0)
    for i, (k, lab, col) in enumerate(conds):
        f = np.array(r[k])[:, -1]
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(f)), f, s=10, color=col, alpha=0.8, lw=0)
        sd = f.std(ddof=1)
        ax.hlines(f.mean(), i - 0.3, i + 0.3, color="black", lw=1.2)
        ax.text(i, f.max() + 0.08, f"s.d. {sd:.2f}" if sd > 0 else "s.d. 0", ha="center", va="bottom", fontsize=7.5, color=GREY)
    ax.set_xticks(range(len(conds)), [c[1] for c in conds], fontsize=8)
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_ylim(96.8, 98.65)
    ax.set_ylabel("final test accuracy (%)")
    panel(ax, "b", "Where the spread comes from", "what the seed changes; each dot one run", x=-0.14)

    ax = axes[2]
    steps = np.arange(len(r["dist_nudge"])) * SNAP
    for key, col, lab in [("dist_order", C["green"], "other data order"),
                          ("dist_nudge", C["red"], "one weight + 1e-7")]:
        ax.plot(steps[1:], np.array(r[key + "_hi"])[1:], color=col, label=lab + ", lr 0.2")
        ax.plot(steps[1:], np.array(r[key])[1:], color=col, ls="--", lw=1.1, label=lab + ", lr 0.05")
    ax.set_yscale("log")
    ax.set_ylim(3e-8, 200)
    ax.set_xlabel("training step")
    ax.set_ylabel("distance to reference weights")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=7.5)
    panel(ax, "c", "A tiny difference can grow", "L2 distance between parameter vectors, same init", x=-0.14)
    print(save(fig, "reproducibility-seed-spread"))


if __name__ == "__main__":
    if "--measure" in sys.argv:
        measure()
    else:
        plot()
