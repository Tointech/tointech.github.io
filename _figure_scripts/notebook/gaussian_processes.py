"""Gaussian Processes note: GP regression with an RBF kernel, computed exactly with numpy (seeded simulation).

Figure 1: prior samples; posterior after the note's two by-hand points; posterior on 12 noisy points with
hyperparameters fitted by maximizing the log marginal likelihood.
Figure 2: the same 12 points with a short and a long length-scale, and the log marginal likelihood as a function of
the length-scale (signal and noise variance re-optimized for each length-scale).
"""
from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save


def rbf(a, b, ell, sf):
    return sf**2 * np.exp(-((a[:, None] - b[None, :]) ** 2) / (2 * ell**2))


def posterior(x, y, xs, ell, sf, sn):
    K = rbf(x, x, ell, sf) + (sn**2 + 1e-10) * np.eye(len(x))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    Ks = rbf(x, xs, ell, sf)
    mu = Ks.T @ alpha
    V = np.linalg.solve(L, Ks)
    cov = rbf(xs, xs, ell, sf) - V.T @ V
    return mu, cov


def log_ml(x, y, ell, sf, sn):
    K = rbf(x, x, ell, sf) + sn**2 * np.eye(len(x))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return -0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * len(x) * np.log(2 * np.pi)


def best_given_ell(x, y, ell):
    best = (-np.inf, None, None)
    for sf in np.geomspace(0.1, 5, 60):
        for sn in np.geomspace(0.01, 2, 60):
            v = log_ml(x, y, ell, sf, sn)
            if v > best[0]:
                best = (v, sf, sn)
    return best


def band(ax, xs, mu, cov, color):
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    ax.fill_between(xs, mu - 2 * sd, mu + 2 * sd, color=color, alpha=0.18, lw=0)
    ax.plot(xs, mu, color=color, lw=1.6)


def true_f(x):
    return np.sin(x) + 0.4 * np.sin(2.5 * x)


rng = np.random.default_rng(0)
xs = np.linspace(-5, 5, 300)
xd = np.sort(rng.uniform(-4.5, 2.0, 12))
SN_TRUE = 0.15
yd = true_f(xd) + SN_TRUE * rng.normal(size=12)

ells = np.geomspace(0.1, 5, 120)
prof = [best_given_ell(xd, yd, e) for e in ells]
lml = np.array([p[0] for p in prof])
i_best = int(np.argmax(lml))
ell_hat, sf_hat, sn_hat = ells[i_best], prof[i_best][1], prof[i_best][2]
print(f"fitted: ell={ell_hat:.2f} sf={sf_hat:.2f} sn={sn_hat:.3f} logML={lml[i_best]:.2f}")

# ---------------- Figure 1 ----------------
fig, (a, b, c) = new_figure(1, 3, height=3.2)
K0 = rbf(xs, xs, 1.0, 1.0) + 1e-8 * np.eye(len(xs))
samples = np.random.default_rng(1).multivariate_normal(np.zeros(len(xs)), K0, size=5, method="cholesky")
a.fill_between(xs, -2, 2, color=LIGHT, alpha=0.35, lw=0)
for s, col in zip(samples, [C["blue"], C["orange"], C["green"], C["red"], C["purple"]]):
    a.plot(xs, s, color=col, lw=1.1)
a.axhline(0, color="black", lw=0.8)
a.set_ylim(-3, 3)
a.set_xlabel("x")
a.set_ylabel("f(x)")
panel(a, "a", "Prior samples", "RBF kernel, ℓ = 1, $\\sigma_f$ = 1; grey: mean ± 2 sd")

x2, y2 = np.array([0.0, 2.0]), np.array([1.0, -1.0])
mu, cov = posterior(x2, y2, xs, 1.0, 1.0, 0.0)
band(b, xs, mu, cov, C["blue"])
for s in np.random.default_rng(2).multivariate_normal(mu, cov + 1e-8 * np.eye(len(xs)), size=3, method="cholesky"):
    b.plot(xs, s, color=GREY, lw=0.7)
b.plot(x2, y2, "o", color="black", ms=5, zorder=5)
m1, v1 = posterior(x2, y2, np.array([1.0]), 1.0, 1.0, 0.0)
b.errorbar([1.0], m1, yerr=2 * np.sqrt(v1[0]), fmt="s", color=C["orange"], ms=4, capsize=3, zorder=6)
b.annotate(f"x* = 1: {abs(m1[0]):.2f} ± 2 × {np.sqrt(v1[0, 0]):.3f}", (1.0, m1[0] + 2 * np.sqrt(v1[0, 0])),
           xytext=(8, 6), textcoords="offset points", fontsize=7.5)
b.set_ylim(-3, 3)
b.set_xlabel("x")
panel(b, "b", "Posterior after two points", "the by-hand example; grey: 3 posterior samples")

mu, cov = posterior(xd, yd, xs, ell_hat, sf_hat, sn_hat)
band(c, xs, mu, cov, C["blue"])
c.plot(xs, true_f(xs), color="black", lw=0.9, ls="--")
c.plot(xd, yd, "o", color="black", ms=4, zorder=5)
c.set_ylim(-3, 3)
c.set_xlabel("x")
c.text(0.97, 0.03, f"fitted ℓ = {ell_hat:.2f}, $\\sigma_f$ = {sf_hat:.2f}, $\\sigma_n$ = {sn_hat:.2f}", transform=c.transAxes,
       ha="right", fontsize=7.5)
panel(c, "c", "Twelve noisy points", "dashed: true function; band: mean ± 2 sd")
save(fig, "gaussian-processes-prior-posterior")

# ---------------- Figure 2 ----------------
fig, (a, b, c) = new_figure(1, 3, height=3.2)
for ax, ell, letter, title in [(a, 0.3, "a", "Short length-scale"), (b, 3.0, "b", "Long length-scale")]:
    v, sf, sn = best_given_ell(xd, yd, ell)
    mu, cov = posterior(xd, yd, xs, ell, sf, sn)
    band(ax, xs, mu, cov, C["orange"] if ell < 1 else C["green"])
    ax.plot(xs, true_f(xs), color="black", lw=0.9, ls="--")
    ax.plot(xd, yd, "o", color="black", ms=4, zorder=5)
    ax.set_ylim(-3, 3)
    ax.set_xlabel("x")
    ax.text(0.97, 0.03, f"$\\sigma_f$ = {sf:.2f}, $\\sigma_n$ = {sn:.2f}, log ML = {v:.1f}", transform=ax.transAxes, ha="right",
            fontsize=7.5)
    panel(ax, letter, title, f"ℓ = {ell:g}; $\\sigma_f$, $\\sigma_n$ fitted for this ℓ")
    print(f"ell={ell}: sf={sf:.2f} sn={sn:.3f} logML={v:.2f}")
a.set_ylabel("f(x)")

c.plot(ells, lml, color="black")
for ell, col in [(0.3, C["orange"]), (ell_hat, C["blue"]), (3.0, C["green"])]:
    c.plot(ell, best_given_ell(xd, yd, ell)[0], "o", color=col, ms=6, zorder=5)
c.annotate(f"best ℓ = {ell_hat:.2f}", (ell_hat, lml[i_best]), xytext=(8, 4), textcoords="offset points", fontsize=7.5)
c.set_xscale("log")
c.set_xlabel("length-scale ℓ")
c.set_ylabel("log marginal likelihood")
c.set_xticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
c.set_ylim(lml.min() - 0.5, lml[i_best] + 1.5)
panel(c, "c", "Choosing ℓ", "log p(y | X, ℓ), $\\sigma_f$ and $\\sigma_n$ re-fitted at each ℓ")
save(fig, "gaussian-processes-length-scale")
