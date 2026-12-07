"""Constrained Optimization note: a norm-constrained least-squares fit on real data (Palmer penguins).
minimize L(w) = mean((Xw - y)^2) subject to h(w) = ||w||^2 - c <= 0."""
import csv

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["flipper_length_mm"] and r["body_mass_g"]]
F = np.array([[float(r["flipper_length_mm"]), float(r["bill_length_mm"])] for r in rows])
y = np.array([float(r["body_mass_g"]) for r in rows]) / 1000
n = len(y)
X = (F - F.mean(0)) / F.std(0)
yc = y - y.mean()
A = X.T @ X / n
bvec = X.T @ yc / n


def loss(w):
    return np.mean((X @ w - yc) ** 2)


def w_of(mu):  # stationarity: 2Aw - 2b + 2 mu w = 0
    return np.linalg.solve(A + mu * np.eye(2), bvec)


w_ols = w_of(0.0)
mus = np.concatenate([[0], np.geomspace(1e-3, 50, 400)])
W = np.array([w_of(m) for m in mus])
cs = (W**2).sum(1)
fs = np.array([loss(w) for w in W])

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: geometry at one budget
c0 = 0.16  # budget ||w||^2 <= 0.16, i.e. radius 0.4
# refine mu0 by bisection so that ||w||^2 = c0 exactly
lo, hi = 0.0, 50.0
for _ in range(100):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if (w_of(mid) ** 2).sum() > c0 else (lo, mid)
mu0 = (lo + hi) / 2
w0 = w_of(mu0)
g1 = np.linspace(-0.8, 1.4, 400)
g2 = np.linspace(-0.8, 1.0, 400)
G1, G2 = np.meshgrid(g1, g2)
P = np.stack([G1.ravel(), G2.ravel()], 1)
Lg = np.mean((P @ X.T - yc) ** 2, 1).reshape(G1.shape)
L0 = loss(w0)
levels = sorted(set([loss(w_ols) + d for d in [0.02, 0.06]] + [L0, L0 + 0.08, L0 + 0.2, L0 + 0.4]))
a.contour(G1, G2, Lg, levels=levels, colors=LIGHT, linewidths=0.7)
a.contour(G1, G2, Lg, levels=[L0], colors=[C["blue"]], linewidths=1.1)
t = np.linspace(0, 2 * np.pi, 300)
r0 = np.sqrt(c0)
a.fill(r0 * np.cos(t), r0 * np.sin(t), color=C["orange"], alpha=0.12, lw=0)
a.plot(r0 * np.cos(t), r0 * np.sin(t), color=C["orange"], lw=1.2)
a.plot(W[:, 0], W[:, 1], color="black", lw=0.8, ls="--")
a.plot(*w_ols, "x", color="black", ms=6, mew=1.5)
a.annotate("unconstrained\nminimum", w_ols, xytext=(-8, -8), textcoords="offset points", fontsize=8, ha="center", va="top")
a.plot(*w0, "o", color="black", ms=4, zorder=5)
gL = 2 * (A @ w0 - bvec)
gh = 2 * w0
s = 0.25
for v, col, lab, off in [(gL / np.linalg.norm(gL), C["blue"], "∇L", (-14, -14)), (gh / np.linalg.norm(gh), C["orange"], "∇h", (0, 4))]:
    a.annotate("", xy=w0 + s * v, xytext=w0, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2, mutation_scale=9))
    a.annotate(lab, w0 + s * v, xytext=off, textcoords="offset points", color=col, fontsize=9)
a.set_xlim(-0.25, 0.85)
a.set_ylim(-0.45, 0.6)
a.set_aspect("equal", adjustable="datalim")
a.set_xlabel("w₁ (kg per s.d. of flipper length)")
a.set_ylabel("w₂ (kg per s.d. of bill length)")
panel(a, "a", "Tangency at the optimum", "‖w‖² ≤ 0.16 (orange); dashed: optima for all budgets")

# b: best loss as a function of the budget, with the tangent of slope -mu at c0
b.plot(cs, fs, color="black", lw=1.4)
cc = np.linspace(c0 - 0.1, c0 + 0.1, 10)
b.plot(cc, L0 - mu0 * (cc - c0), color=C["orange"], lw=1.2, ls="--")
b.plot(c0, L0, "o", color="black", ms=4)
b.annotate(f"slope −μ = −{mu0:.2f}", (c0, L0), xytext=(10, 4), textcoords="offset points", fontsize=8, color=C["orange"])
b.axvline((w_ols**2).sum(), color=LIGHT, lw=0.8, ls=":")
b.text((w_ols**2).sum() + 0.01, fs.max() * 0.9, "constraint\ninactive\nbeyond", fontsize=8, color=GREY, va="top")
b.plot([(w_ols**2).sum(), 0.6], [loss(w_ols)] * 2, color="black", lw=1.4)
b.set_xlim(0, 0.6)
b.set_xlabel("budget c in ‖w‖² ≤ c")
b.set_ylabel("best loss f*(c) (kg²)")
panel(b, "b", "The multiplier is a price", "f*(c) and its tangent at c = 0.16")

# c: multiplier from the KKT conditions vs measured -df*/dc
cgrid = np.linspace(0.02, 0.5, 15)
mu_kkt, slope = [], []
for cv in cgrid:
    if cv >= (w_ols**2).sum():
        mu_kkt.append(0.0)
    else:
        lo, hi = 0.0, 50.0
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if (w_of(mid) ** 2).sum() > cv else (lo, mid)
        mu_kkt.append((lo + hi) / 2)


def fstar(cv):
    if cv >= (w_ols**2).sum():
        return loss(w_ols)
    lo, hi = 0.0, 50.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (w_of(mid) ** 2).sum() > cv else (lo, mid)
    return loss(w_of((lo + hi) / 2))


eps = 1e-5
slope = [-(fstar(cv + eps) - fstar(cv - eps)) / (2 * eps) for cv in cgrid]
cfine = np.linspace(0.005, 0.6, 300)
mu_fine = []
for cv in cfine:
    if cv >= (w_ols**2).sum():
        mu_fine.append(0.0)
        continue
    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (w_of(mid) ** 2).sum() > cv else (lo, mid)
    mu_fine.append((lo + hi) / 2)
c.plot(cfine, mu_fine, color="black", lw=1.4, label="μ from the KKT conditions")
c.plot(cgrid, slope, "o", color=C["orange"], ms=4, label="measured −df*/dc")
c.axvline((w_ols**2).sum(), color=LIGHT, lw=0.8, ls=":")
c.set_xlim(0, 0.6)
c.set_ylim(bottom=0)
c.set_xlabel("budget c")
c.set_ylabel("multiplier μ")
c.legend(loc="upper right", handlelength=1.4)
panel(c, "c", "μ = −df*/dc, and 0 when slack", "complementary slackness past the dotted line")

print("n", n, "corr", np.corrcoef(X.T)[0, 1], "w_ols", w_ols, "||w_ols||^2", (w_ols**2).sum(), "L_ols", loss(w_ols),
      "mu0", mu0, "w0", w0, "L0", L0, "gL", gL, "gh", gh, "ratio", gL / gh, "fstar(0.16+0.01)-f*", fstar(0.17) - L0,
      "maxerr", np.max(np.abs(np.array(slope) - np.array(mu_kkt))))
save(fig, "constrained-optimization-penguins")
