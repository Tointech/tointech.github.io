"""Experiments and Statistics note: seed noise vs test-set noise, power against the number of seeds, and A/A tests.

Trains 400 small MLPs on scikit-learn's digits (CPU, about a minute with 16 processes).
"""
import os

os.environ["PYTHONWARNINGS"] = "ignore"  # silence convergence warnings, also in worker processes
import warnings

from joblib import Parallel, delayed
from scipy import stats
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

warnings.filterwarnings("ignore")
X, y = load_digits(return_X_y=True)
X = X / 16.0
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
S = 200


def run(seed, hidden):
    import warnings as w

    w.filterwarnings("ignore")
    m = MLPClassifier((hidden,), alpha=1e-4, max_iter=300, random_state=seed).fit(Xtr, ytr)
    return m.predict(Xte) == yte


right = {h: np.array(Parallel(n_jobs=16)(delayed(run)(s, h) for s in range(S))) for h in (16, 32)}
accA = 100 * right[16].mean(1)  # method A: 16 hidden units
accB = 100 * right[32].mean(1)  # method B: 32 hidden units
n_test = len(yte)

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: training noise (seeds) vs test-set noise (bootstrap of the test cases for one trained model)
rng = np.random.default_rng(0)
boot = 100 * np.array([right[16][0][rng.integers(0, n_test, n_test)].mean() for _ in range(S)])
bins = 100 * (np.arange(675, 720, 2) + 0.5) / n_test  # two test cases per bin: accuracies come in steps of 1/719
a.hist(boot, bins=bins, color=C["orange"], alpha=0.55, lw=0, label=f"test cases resampled: s.d. {boot.std(ddof=1):.2f}")
a.hist(accA, bins=bins, histtype="step", color=C["blue"], lw=1.5, label=f"seeds: s.d. {accA.std(ddof=1):.2f}")
a.set_xlabel("test accuracy of method A (%)")
a.set_xlim(94.3, 99.2)
a.set_ylabel(f"count (of {S})")
a.set_ylim(0, a.get_ylim()[1] * 1.35)
a.legend(loc="upper left", fontsize=7.5)
panel(a, "a", "Two kinds of noise", f"{S} seeds; {S} bootstrap test sets of {n_test}")

# b: power of an unpaired t-test (B better than A) against seeds per method
delta = accB.mean() - accA.mean()
sd = np.sqrt((accA.var(ddof=1) + accB.var(ddof=1)) / 2)
ns = np.array([2, 3, 4, 5, 6, 8, 10, 12, 15, 20])
power = []
for n in ns:
    hits = 0
    for t in range(2000):
        r = np.random.default_rng(t)
        ia, ib = r.choice(S, n, replace=False), r.choice(S, n, replace=False)
        p = stats.ttest_ind(accB[ib], accA[ia], equal_var=False).pvalue
        hits += (p < 0.05) and accB[ib].mean() > accA[ia].mean()
    power.append(hits / 2000)
power = np.array(power)
g = np.linspace(2, 20, 200)
z = delta / (sd * np.sqrt(2 / g))
b.plot(g, stats.norm.cdf(z - 1.96), color="black", lw=1.1, label="normal approximation")
b.plot(ns, power, "o", color=C["blue"], ms=4.5, label="measured, 2,000 experiments")
b.axhline(0.8, color=LIGHT, lw=0.8, ls="--")
n80 = 15.7 * sd**2 / delta**2
b.text(19.8, 0.81, "80% power", ha="right", va="bottom", fontsize=8, color=GREY)
b.set_xlabel("seeds per method n")
b.set_ylabel("chance of p < 0.05")
b.set_ylim(0, 1.05)
b.legend(loc="lower right")
b.set_xticks([2, 5, 10, 15, 20])
panel(b, "b", "How many seeds?", f"B − A = {delta:.2f} points, seed s.d. {sd:.2f}")

# c: A/A tests: two groups of 5 seeds of the SAME method
pv = []
for t in range(5000):
    r = np.random.default_rng(10_000 + t)
    i = r.choice(S, 10, replace=False)
    pv.append(stats.ttest_ind(accA[i[:5]], accA[i[5:]], equal_var=False).pvalue)
pv = np.array(pv)
c.hist(pv, bins=np.arange(0, 1.0001, 0.05), color=C["blue"], alpha=0.7, lw=0)
c.hist(pv[pv < 0.05], bins=[0, 0.05], color=C["red"], alpha=0.9, lw=0)
frac = (pv < 0.05).mean()
min20 = pv[: (len(pv) // 20) * 20].reshape(-1, 20).min(1)
c.set_xlabel("p-value, 5 seeds vs 5 seeds")
c.set_ylabel("number of comparisons")
c.set_ylim(0, c.get_ylim()[1] * 1.45)
c.text(0.98, 0.97, f"p < 0.05 in {frac:.1%} of comparisons\nin {(min20 < 0.05).mean():.0%} of batches of 20, at least one",
       transform=c.transAxes, ha="right", va="top", fontsize=8)
panel(c, "c", "A versus A", f"{len(pv):,} comparisons, same method on both sides")

save(fig, "experiments-statistics-seeds")
print("n_test", n_test, "A mean", accA.mean(), "sd", accA.std(ddof=1), "B mean", accB.mean(), "sd", accB.std(ddof=1))
print("bootstrap sd", boot.std(ddof=1), "binomial", 100 * np.sqrt(accA[0] / 100 * (1 - accA[0] / 100) / n_test), "A seed0", accA[0])
print("delta", delta, "pooled sd", sd, "n80 formula", n80, "power", dict(zip(ns.tolist(), power)))
print("corr A,B by seed", np.corrcoef(accA, accB)[0, 1])
print("A/A frac p<.05", frac, "batches of 20 with a hit", (min20 < 0.05).mean(), "theory", 1 - 0.95**20)
