"""Distance Measures note: the same real data under different distances (wine; Palmer penguins)."""
import csv

from sklearn.datasets import load_wine

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

wine = load_wine()
Xr, y = wine.data, wine.target
n = len(y)
Xs = (Xr - Xr.mean(0)) / Xr.std(0)


def dist(X, metric):
    D = X[:, None, :] - X[None, :, :]
    if metric == "L1":
        return np.abs(D).sum(-1)
    if metric == "L2":
        return np.sqrt((D**2).sum(-1))
    if metric == "L∞":
        return np.abs(D).max(-1)
    if metric == "cosine":
        U = X / np.linalg.norm(X, axis=1, keepdims=True)
        return 1 - U @ U.T


def loo_knn(D, k=5):
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    nb = np.argsort(D, 1)[:, :k]
    votes = np.array([np.bincount(y[r], minlength=3) for r in nb])
    return np.mean(votes.argmax(1) == y), nb[:, 0]


metrics = ["L1", "L2", "L∞", "cosine"]
res = {}
for nm, X in [("raw", Xr), ("std", Xs)]:
    for mt in metrics:
        res[nm, mt] = loo_knn(dist(X, mt))

fig, (a, b, c) = new_figure(1, 3, height=3.4, gridspec_kw=dict(width_ratios=[1.05, 1.15, 0.9]))

# a: kNN accuracy, raw vs standardized
xx = np.arange(4)
a.bar(xx - 0.19, [100 * res["raw", m][0] for m in metrics], width=0.36, color=LIGHT, label="raw units")
a.bar(xx + 0.19, [100 * res["std", m][0] for m in metrics], width=0.36, color=C["blue"], label="standardized")
for i, m in enumerate(metrics):
    a.text(i - 0.19, 100 * res["raw", m][0] + 1, f"{100 * res['raw', m][0]:.0f}", ha="center", fontsize=7.5)
    a.text(i + 0.19, 100 * res["std", m][0] + 1, f"{100 * res['std', m][0]:.0f}", ha="center", fontsize=7.5)
a.set_xticks(xx)
a.set_xticklabels(["L1", "L2", "L∞", "cosine"])
a.set_xlabel("distance used by the 5 nearest neighbours")
a.set_ylim(0, 115)
a.set_yticks([0, 20, 40, 60, 80, 100])
a.set_ylabel("5-NN accuracy, leave-one-out (%)")
a.legend(loc="upper left", ncol=2, handlelength=1, columnspacing=1)
panel(a, "a", "Scale first, then the metric", f"{n} wines, 13 measurements, 3 cultivars")

# b: Mahalanobis vs Euclidean on correlated features
rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["species"] == "Gentoo" and r["body_mass_g"]]
P = np.array([[float(r["flipper_length_mm"]), float(r["body_mass_g"]) / 1000] for r in rows])
Z = (P - P.mean(0)) / P.std(0)
S = np.cov(Z.T)
Si = np.linalg.inv(S)
dE = np.sqrt((Z**2).sum(1))
dM = np.sqrt(np.einsum("ij,jk,ik->i", Z, Si, Z))
iE, iM = np.argmax(dE), np.argmax(dM)
b.scatter(Z[:, 0], Z[:, 1], s=9, color=C["blue"], alpha=0.6, lw=0)
t = np.linspace(0, 2 * np.pi, 300)
circ = np.c_[np.cos(t), np.sin(t)]
Lc = np.linalg.cholesky(S)
for r in [1, 2, 3]:
    b.plot(*(r * circ).T, color=LIGHT, lw=0.9, ls="--")
    b.plot(*(r * circ @ Lc.T).T, color=C["orange"], lw=1.0)
b.plot(*Z[iE], "o", ms=9, mfc="none", mec="black", mew=1.2)
b.annotate("farthest by\nEuclidean", Z[iE], xytext=(8, -4), textcoords="offset points", fontsize=8, va="top")
b.plot(*Z[iM], "s", ms=9, mfc="none", mec=C["orange"], mew=1.4)
b.annotate("farthest by\nMahalanobis", Z[iM], xytext=(-12, 2), textcoords="offset points", fontsize=8, ha="right",
           color=C["orange"])
b.set_aspect("equal", adjustable="datalim")
b.set_xlim(-3.6, 3.6)
b.set_ylim(-3.6, 3.6)
b.set_xlabel("flipper length (standardized)")
b.set_ylabel("body mass (standardized)")
panel(b, "b", "Mahalanobis follows the cloud", f"{len(Z)} Gentoo penguins; rings at distance 1, 2, 3")

# c: how often two metrics agree on the nearest neighbour (standardized wine)
A = np.array([[np.mean(res["std", m1][1] == res["std", m2][1]) for m2 in metrics] for m1 in metrics])
c.imshow(100 * A, cmap="Blues", vmin=0, vmax=100)
for i in range(4):
    for j in range(4):
        c.text(j, i, f"{100 * A[i, j]:.0f}", ha="center", va="center", fontsize=8.5, color="white" if A[i, j] > 0.7 else "black")
lab4 = ["L1", "L2", "L∞", "cos"]
c.set_xticks(range(4))
c.set_yticks(range(4))
c.set_xticklabels(lab4)
c.set_yticklabels(lab4)
c.tick_params(length=0)
c.set_anchor("N")
for sp in c.spines.values():
    sp.set_visible(False)
panel(c, "c", "Same data, other neighbours", "% of wines whose nearest wine agrees")

print({k: round(v[0], 3) for k, v in res.items()})
print("agreement", np.round(100 * A))
print("gentoo n", len(Z), "corr", np.corrcoef(Z.T)[0, 1], "iE", P[iE], dE[iE], dM[iE], "iM", P[iM], dE[iM], dM[iM],
      "rank of iM by E", (dE > dE[iM]).sum() + 1, "rank of iE by M", (dM > dM[iE]).sum() + 1)
save(fig, "distance-measures-wine-penguins")
