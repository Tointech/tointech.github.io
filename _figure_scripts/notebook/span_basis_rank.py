"""Span, Basis and Rank note: rank of real data matrices, exact and approximate collinearity
(scikit-learn digits; Palmer penguins)."""
import csv

from sklearn.datasets import load_digits

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: singular values of the digits data matrix
Xd = load_digits().data  # 1797 x 64
sv = np.linalg.svd(Xd, compute_uv=False)
tol = sv[0] * max(Xd.shape) * np.finfo(float).eps
rank = int((sv > tol).sum())
dead = int((Xd.std(0) == 0).sum())
idx = np.arange(1, 65)
a.semilogy(idx[sv > tol], sv[sv > tol], "o", color=C["blue"], ms=3.5)
a.semilogy(idx[sv <= tol], np.maximum(sv[sv <= tol], 1e-16), "o", color=C["red"], ms=4, clip_on=False)  # exact zeros drawn at 1e-16
a.axhline(tol, color=GREY, lw=0.8, ls="--")
a.text(2, tol / 4, "rounding-error level", color=GREY, fontsize=8, va="top")
a.set_xlabel("index i")
a.set_ylabel("singular value σᵢ")
a.set_ylim(3e-17, 1e5)
a.set_yticks([1e-15, 1e-10, 1e-5, 1, 1e5])
a.text(0.95, 0.40, f"rank {rank} of 64:\n{64 - rank} pixels are blank\nin every image", transform=a.transAxes, ha="right",
       fontsize=8.5, color=C["red"])
panel(a, "a", "Rank of a data matrix", "1797 digit images × 64 pixels")

# b: exact collinearity: intercept + one-hot species columns
rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["flipper_length_mm"] and r["body_mass_g"]]
sp = np.array([r["species"] for r in rows])
fl = np.array([float(r["flipper_length_mm"]) for r in rows])
y = np.array([float(r["body_mass_g"]) for r in rows]) / 1000
n = len(y)
oh = np.stack([(sp == s).astype(float) for s in ["Adelie", "Chinstrap", "Gentoo"]], 1)
X = np.c_[np.ones(n), oh, (fl - fl.mean()) / fl.std()]
rX = np.linalg.matrix_rank(X)
_, s5, Vt = np.linalg.svd(X)
z = Vt[-1] / np.abs(Vt[-1]).max()  # null-space direction: intercept minus the three species columns
z = z * np.sign(z[0])
w0 = np.linalg.pinv(X) @ y  # minimum-norm least-squares solution
loss = lambda w: np.mean((X @ w - y) ** 2)
tt = np.linspace(-3, 3, 201)
other = np.array([0, 0, 0, 0, 1.0])  # the flipper weight
b.plot(tt, [loss(w0 + t * z) for t in tt], color=C["blue"], lw=1.6, label="along the null direction z")
b.plot(tt, [loss(w0 + t * 0.15 * other) for t in tt], color=C["orange"], lw=1.4, label="along the flipper weight (0.15 t)")
b.set_xlabel("step t away from the minimum-norm solution")
b.set_ylabel("mean squared error (kg²)")
b.set_ylim(0, 0.4)
b.legend(loc="upper center", handlelength=1.4, fontsize=7.5)
b.text(0.5, 0.06, "z = (1, −1, −1, −1, 0): the intercept column\nequals Adelie + Chinstrap + Gentoo", transform=b.transAxes, ha="center", fontsize=8)
panel(b, "b", "Exact collinearity", f"intercept + 3 one-hot columns + flipper; rank {rX} of 5")

# c: near collinearity: bootstrap the weights of two correlated features
F = np.c_[fl, y]  # flipper length and body mass, both used to predict bill length
bl = np.array([float(r["bill_length_mm"]) for r in rows])
Fs = (F - F.mean(0)) / F.std(0)
blc = bl - bl.mean()
rng = np.random.default_rng(0)
B = 1000
wo, wr = [], []
lam = 0.1 * n
for _ in range(B):
    i = rng.integers(0, n, n)
    A_ = Fs[i] - Fs[i].mean(0)
    t_ = blc[i] - blc[i].mean()
    wo.append(np.linalg.solve(A_.T @ A_, A_.T @ t_))
    wr.append(np.linalg.solve(A_.T @ A_ + lam * np.eye(2), A_.T @ t_))
wo, wr = np.array(wo), np.array(wr)
c.scatter(wo[:, 0], wo[:, 1], s=4, color=C["blue"], alpha=0.35, lw=0, label="least squares")
c.scatter(wr[:, 0], wr[:, 1], s=4, color=C["orange"], alpha=0.35, lw=0, label="ridge, λ = 0.1 n")
c.set_xlabel("weight on flipper length (mm per s.d.)")
c.set_ylabel("weight on body mass (mm per s.d.)")
c.set_aspect("equal", adjustable="datalim")
c.legend(loc="upper right", markerscale=3, handletextpad=0.2)
corr = np.corrcoef(Fs.T)[0, 1]
panel(c, "c", "Near collinearity", f"{B} bootstrap fits; features correlated at {corr:.2f}")
ev = np.linalg.eigvalsh(Fs.T @ Fs / n)

print("digits rank", rank, "dead pixels", dead, "sv tail", sv[-5:], "tol", tol, "sv first", sv[:3])
print("penguins rank", rX, "s5", s5, "z", z, "w0", w0, "loss", loss(w0), "loss at t=3", loss(w0 + 3 * z))
print("boot sd ols", wo.std(0), "ridge", wr.std(0), "corr", corr, "eig", ev, "kappa", ev.max() / ev.min(),
      "sd along (1,-1)", (wo @ np.array([1, -1]) / np.sqrt(2)).std(), "along (1,1)", (wo @ np.array([1, 1]) / np.sqrt(2)).std(),
      "ols full", np.linalg.solve(Fs.T @ Fs, Fs.T @ blc))
save(fig, "span-basis-rank-collinearity")
