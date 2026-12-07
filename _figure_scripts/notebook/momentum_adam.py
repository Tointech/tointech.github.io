"""Momentum and Adam note: GD, heavy-ball momentum and Adam on a real ill-conditioned problem.

Logistic regression predicting penguin sex from four measurements, once with the features as recorded
(mm and g, plus an intercept) and once standardized. Each optimizer gets its best learning rate from a
half-decade grid (lowest average log loss gap over the run).
"""
import csv

from nbstyle import C, DATA, GREY, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["sex"] in ("MALE", "FEMALE")]
F = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
raw = np.array([[float(r[f]) for f in F] for r in rows])
y = np.array([r["sex"] == "MALE" for r in rows], float)
n = len(y)
Xr = np.c_[np.ones(n), raw]
Xs = np.c_[np.ones(n), (raw - raw.mean(0)) / raw.std(0)]


def loss(X, th):
    z = X @ th
    return np.mean(np.logaddexp(0, z) - y * z)


def grad(X, th):
    z = np.clip(X @ th, -500, 500)
    return X.T @ (1 / (1 + np.exp(-z)) - y) / n


# optimum by Newton's method on the standardized problem (same minimum loss for both parametrizations)
th = np.zeros(5)
for _ in range(50):
    p = 1 / (1 + np.exp(-(Xs @ th)))
    H = Xs.T @ (Xs * (p * (1 - p))[:, None]) / n
    th -= np.linalg.solve(H, grad(Xs, th))
L_star = loss(Xs, th)


def kappa(X):
    ev = np.linalg.eigvalsh(X.T @ X / n)  # curvature at theta = 0 is this matrix / 4
    return ev[-1] / ev[0]


def run(X, method, eta, T, beta=0.9):
    th = np.zeros(X.shape[1])
    v = np.zeros_like(th)
    m = np.zeros_like(th)
    s = np.zeros_like(th)
    out = [loss(X, th)]
    for t in range(1, T + 1):
        g = grad(X, th)
        if method == "gd":
            th = th - eta * g
        elif method == "momentum":
            v = beta * v + g
            th = th - eta * v
        else:  # adam, default betas
            m = 0.9 * m + 0.1 * g
            s = 0.999 * s + 0.001 * g * g
            th = th - eta * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)
        L = loss(X, th)
        if not np.isfinite(L) or L > 1e3:
            out += [np.nan] * (T - t + 1)
            break
        out.append(L)
    return np.array(out) - L_star


etas = 10.0 ** np.arange(-9, 2.01, 0.5)
betas = {"gd": [0.0], "momentum": [0.5, 0.7, 0.9], "adam": [0.9]}
methods = [("gd", "gradient descent", C["blue"]), ("momentum", "momentum", C["green"]),
           ("adam", "Adam", C["orange"])]
T = 2000
best, sweep = {}, {}
for name, X in [("raw", Xr), ("std", Xs)]:
    for meth, _, _ in methods:
        cand, finals = [], []
        for beta in betas[meth]:
            for eta in etas:
                g = run(X, meth, eta, T, beta)
                # best setting: lowest average log loss gap over the run (rewards getting low early)
                sc = np.mean(np.log10(np.maximum(g, 1e-15))) if np.all(np.isfinite(g)) else np.inf
                cand.append((sc, eta, beta))
                if beta == betas[meth][-1]:
                    finals.append(g[-1] if np.isfinite(g[-1]) else np.nan)
        finals = np.array(finals)  # sweep for beta = 0.9 (momentum's usual default)
        _, eta_b, beta_b = min(cand)
        best[name, meth] = (eta_b, beta_b, run(X, meth, eta_b, T, beta_b))
        sweep[name, meth] = finals


def fmt_eta(e):
    k = int(np.floor(np.log10(e) + 1e-9))
    mant = e / 10**k
    return f"$10^{{{k}}}$" if abs(mant - 1) < 1e-6 else f"{mant:.1f}×$10^{{{k}}}$"


fig, (a, b, c) = new_figure(1, 3, height=3.3)
for ax, name, letter, title, desc in [
    (a, "raw", "a", "Features as recorded", "mm and g, plus an intercept"),
    (b, "std", "b", "Standardized features", "same data, each feature scaled to s.d. 1"),
]:
    for meth, lab, col in methods:
        eta, beta, g = best[name, meth]
        extra = f", β = {beta}" if meth == "momentum" else ""
        ax.semilogy(np.arange(len(g)), np.maximum(g, 1e-16), color=col, label=f"{lab}{extra}, η = {fmt_eta(eta)}")
    ax.set_xlabel("step t")
    ax.set_ylabel("loss gap L(θ) − L*")
    panel(ax, letter, title, desc)
a.set_ylim(0.05, 1)
a.set_xlim(0, T)
a.legend(loc="lower left", fontsize=7.5, handlelength=1.4)
b.set_xlim(0, 300)
b.set_ylim(1e-15, 1)
b.legend(loc="upper right", fontsize=7.5, handlelength=1.4)

for meth, lab, col in methods:
    c.loglog(etas, sweep["raw", meth], "-o", color=col, ms=3, label=lab + (", β = 0.9" if meth == "momentum" else ""))
start = best["raw", "gd"][2][0]
c.axhline(start, color=GREY, lw=0.8, ls=":")
c.text(1.2e-9, start * 1.08, "start", fontsize=8, color=GREY)
c.set_xlabel("learning rate η")
c.set_ylabel(f"loss gap after {T} steps")
c.set_ylim(0.08, 1.2)
c.legend(loc="lower left", fontsize=7.5)
panel(c, "c", "Learning-rate sweep", "features as recorded; off the top: worse than the start")

save(fig, "momentum-adam-penguins")
print("n", n, "L*", L_star, "start gap", start, "kappa raw", kappa(Xr), "kappa std", kappa(Xs))
for k, (eta, beta, g) in best.items():
    print(k, "eta", eta, "beta", beta, "gap@100", g[100], "gap@300", g[300], "final", g[-1], "steps to 1e-6",
          int(np.argmax(g < 1e-6)) if np.any(g < 1e-6) else None)
for k, f in sweep.items():
    if k[0] == "raw":
        fin = np.isfinite(f)
        good = etas[fin & (f < 0.3)]
        print(k, "eta range with gap<0.3:", (good.min(), good.max()) if len(good) else None,
              "largest non-divergent", etas[fin].max(), "finals", np.round(f, 3))
