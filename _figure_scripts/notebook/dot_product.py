"""Dot Product and Norms note: L2 vs L1 penalties on a real regression (wine data), and the size of dot
products of random vectors as the dimension grows (simulated)."""
from sklearn.datasets import load_wine
from sklearn.linear_model import lasso_path

from nbstyle import C, CYCLE, GREY, LIGHT, new_figure, np, panel, save

wine = load_wine()
names = list(wine.feature_names)
j = names.index("alcohol")
y = wine.data[:, j]
X = np.delete(wine.data, j, axis=1)
feat = [nm for i, nm in enumerate(names) if i != j]
n, d = X.shape
X = (X - X.mean(0)) / X.std(0)
yc = y - y.mean()

# ridge: minimize (1/2n)||y - Xw||^2 + (lam/2)||w||_2^2  ->  (X'X/n + lam I) w = X'y/n
lams = np.geomspace(1e-3, 1e3, 200)
R = np.array([np.linalg.solve(X.T @ X / n + l * np.eye(d), X.T @ yc / n) for l in lams])
# lasso: minimize (1/2n)||y - Xw||^2 + alpha ||w||_1
alphas, coefs, _ = lasso_path(X, yc, alphas=np.geomspace(1e-3, 1, 200)[::-1], max_iter=100000, tol=1e-10)
L = coefs.T  # rows follow alphas (descending)

fig, (a, b, c) = new_figure(1, 3, height=3.3)
# colour the four largest unpenalized weights, grey for the rest
w_ols = R[0]
top = np.argsort(-np.abs(w_ols))[:4]
cols = {k: col for k, col in zip(top, [C["blue"], C["orange"], C["green"], C["red"]])}
short = {"malic_acid": "malic acid", "color_intensity": "colour intensity", "proline": "proline", "ash": "ash",
         "magnesium": "magnesium", "alcalinity_of_ash": "alkalinity of ash", "hue": "hue", "flavanoids": "flavanoids",
         "total_phenols": "total phenols", "nonflavanoid_phenols": "non-flav. phenols", "proanthocyanins": "proanthocyanins",
         "od280/od315_of_diluted_wines": "OD280/OD315"}
for k in range(d):
    kw = dict(color=cols.get(k, LIGHT), lw=1.3 if k in cols else 0.9, zorder=3 if k in cols else 2)
    a.semilogx(lams, R[:, k], **kw, label=short[feat[k]] if k in cols else None)
    b.semilogx(alphas, L[:, k], **kw)
for ax in (a, b):
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("weight wᵢ (% alcohol per s.d.)")
a.set_xlabel("L2 penalty strength λ")
b.set_xlabel("L1 penalty strength λ")
a.set_ylim(-0.25, 0.45)
b.set_ylim(-0.25, 0.45)
a.legend(loc="upper right", handlelength=1.2, fontsize=7.5)
nz = (np.abs(L) > 0).sum(1)
for av in [0.002, 0.01, 0.05, 0.2, 0.6]:
    i = np.argmin(np.abs(alphas - av))
    b.annotate(f"{nz[i]}", (alphas[i], -0.205), ha="center", fontsize=8, color=GREY)
b.text(0.02, 0.135, "number of non-zero weights:", transform=b.transAxes, fontsize=8, color=GREY, va="bottom")
panel(a, "a", "L2 penalty: weights shrink", "ridge path, wine data (12 features)")
panel(b, "b", "L1 penalty: weights hit zero", "lasso path, same data")

# c: simulated dot products of random vectors
rng = np.random.default_rng(0)
ds = 2 ** np.arange(1, 12)
sd_raw, sd_scaled = [], []
for dd in ds:
    q = rng.standard_normal((20000, dd))
    k = rng.standard_normal((20000, dd))
    dot = (q * k).sum(1)
    sd_raw.append(dot.std())
    sd_scaled.append((dot / np.sqrt(dd)).std())
c.loglog(ds, np.sqrt(ds), color=LIGHT, lw=2.5, zorder=1, label="√d")
c.loglog(ds, sd_raw, "o-", color=C["blue"], ms=4, lw=1, label="q·k")
c.loglog(ds, sd_scaled, "s-", color=C["orange"], ms=4, lw=1, label="q·k / √d")
c.set_xlabel("dimension d")
c.set_ylabel("standard deviation over 20,000 pairs")
c.legend(loc="upper left", handlelength=1.6)
panel(c, "c", "Why attention divides by √d", "q, k with independent N(0, 1) entries (simulated)")

print("ols", dict(zip([feat[t] for t in top], w_ols[top].round(3))), "ridge at lam=1", R[np.argmin(np.abs(lams - 1))].round(3),
      "min |ridge| at lam=1e3", np.abs(R[-1]).min(), "nz path", nz[::20], "alphas", alphas[::20].round(4),
      "sd raw", np.round(sd_raw, 2), "scaled", np.round(sd_scaled, 3))
for av in [0.002, 0.01, 0.05, 0.2, 0.6]:
    i = np.argmin(np.abs(alphas - av))
    print("alpha", alphas[i], "nz", nz[i], [feat[t] for t in np.nonzero(L[i])[0]])
save(fig, "dot-product-penalties-and-scaling")
