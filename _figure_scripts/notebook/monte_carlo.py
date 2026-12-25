"""Monte Carlo note: the 1/sqrt(n) law measured, importance sampling for a rare event, Metropolis-Hastings (simulated)."""
from scipy import stats

from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

rng = np.random.default_rng(0)
fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: RMSE of the dart estimate of pi over many independent runs, against n
R = 2000
ns = np.unique(np.round(np.logspace(1, 5, 17)).astype(int))
p = np.pi / 4
rmse = []
for n in ns:
    k = rng.binomial(n, p, size=R)  # same distribution as counting n darts inside the quarter circle
    est = 4 * k / n
    rmse.append(np.sqrt(((est - np.pi) ** 2).mean()))
rmse = np.array(rmse)
sd1 = 4 * np.sqrt(p * (1 - p))
# check the binomial shortcut against real darts at one n
xy = rng.random((R, 1000, 2))
darts = 4 * ((xy ** 2).sum(-1) <= 1).mean(1)
rmse_darts = np.sqrt(((darts - np.pi) ** 2).mean())
g = np.logspace(0.9, 5.1, 50)
a.plot(g, sd1 / np.sqrt(g), color="black", lw=1.1, label=f"theory {sd1:.2f}/√n")
a.plot(ns, rmse, "o", color=C["blue"], ms=4, label=f"measured, {R} runs each")
a.set_xscale("log")
a.set_yscale("log")
a.set_xlabel("number of darts n")
a.set_ylabel("RMS error of π estimate")
a.legend(loc="upper right")
slope = np.polyfit(np.log(ns), np.log(rmse), 1)[0]
a.text(0.04, 0.05, f"fitted slope −{-slope:.3f}", transform=a.transAxes, fontsize=8)
panel(a, "a", "The 1/√n law", "error over independent runs, log-log")

# b: P(X > 4) for X ~ N(0,1), plain MC vs importance sampling from N(4,1), n = 10,000, 2000 runs
true = stats.norm.sf(4)
n = 10_000
plain, imp = [], []
for _ in range(R):
    x = rng.standard_normal(n)
    plain.append((x > 4).mean())
    y = rng.standard_normal(n) + 4
    imp.append(((y > 4) * np.exp(-4 * y + 8)).mean())
plain, imp = np.array(plain), np.array(imp)
rel_plain = plain.std() / true
rel_imp = imp.std() / true
vals, counts = np.unique(plain, return_counts=True)
scale = 1e5
b.bar(vals * scale, counts / R, width=1.0, color=C["orange"], label="plain MC")
h, edges = np.histogram(imp * scale, bins=[2.5, 3.9])
b.bar(edges[:-1], h / R, width=edges[1] - edges[0], align="edge", color=C["blue"], label="importance sampling")
b.set_xlim(-1.5, 42)
b.set_ylim(0, 1.08)
b.set_xlabel("estimate of P(X > 4)  (×10⁻⁵)")
b.set_ylabel("fraction of runs")
b.legend(loc="upper right")
b.annotate(f"importance sampling: every run\nwithin ±{np.abs(imp - true).max() * scale:.2f} of the true {true * scale:.2f}", (true * scale + 0.6, 0.6),
           xytext=(14, 0.55), fontsize=8, va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7))
for v, cnt in zip(vals, counts):
    b.text(v * scale, cnt / R + 0.015, f"{cnt / R:.0%}" if cnt / R >= 0.01 else f"{cnt / R:.2%}", ha="center", fontsize=7.5, color=C["orange"])
panel(b, "b", "A rare event", f"n = 10,000 per run; relative s.d. {rel_plain:.0%} vs {rel_imp:.1%}")

# c: Metropolis-Hastings on an unnormalized bimodal density, two step sizes
def logp(x):
    return np.logaddexp(np.log(0.3) + stats.norm.logpdf(x, -2, 0.5), np.log(0.7) + stats.norm.logpdf(x, 2, 0.7)) + 5.0


def mh(step, T=5000, x0=-2.0):
    xs, x, acc = np.empty(T), x0, 0
    for t in range(T):
        prop = x + step * rng.standard_normal()
        if np.log(rng.random()) < logp(prop) - logp(x):
            x, acc = prop, acc + 1
        xs[t] = x
    return xs, acc / T


def ess(xs):
    x = xs - xs.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:] / (x @ x)
    s = 0
    for k in range(1, len(ac)):  # initial positive sequence
        if ac[k] < 0.05:
            break
        s += ac[k]
    return len(xs) / (1 + 2 * s)


T = 5000
res = {}
for step, col in [(2.5, C["sky"]), (0.2, C["red"])]:
    xs, acc = mh(step, T)
    res[step] = (acc, ess(xs), (xs > 0).mean())
    show = 1500
    c.plot(np.arange(show), xs[:show], color=col, lw=0.9 if step < 1 else 0.5, zorder=3 if step < 1 else 2,
           label=f"step {step}: accept {acc:.0%}, ESS ≈ {res[step][1]:.0f}")
c.axhline(0, color=LIGHT, lw=0.8)
c.set_xlim(0, 1500)
c.set_ylim(-4.5, 6.2)
c.set_xlabel("step t")
c.set_ylabel("x")
c.legend(loc="upper left", handlelength=1.2, borderaxespad=0.1)
panel(c, "c", "Metropolis–Hastings", "30% of the mass near −2, 70% near +2")

save(fig, "monte-carlo-error-and-sampling")
print("slope", slope, "sd1", sd1, "rmse at 1000 binomial", rmse[np.argmin(abs(ns - 1000))], "darts", rmse_darts)
print("true", true, "plain mean", plain.mean(), "rel sd", rel_plain, "frac zero", (plain == 0).mean())
print("IS max dev", np.abs(imp - true).max(), "plain counts", vals, counts)
print("IS mean", imp.mean(), "rel sd", rel_imp, "variance ratio", plain.var() / imp.var())
for s_, r_ in res.items():
    print("step", s_, "accept", r_[0], "ESS", r_[1], "frac >0", r_[2])
# effective sample size of the weights in the rare-event example, without and with f (quoted in the text)
y = rng.standard_normal((500, n)) + 4
w = np.exp(-4 * y + 8)
wf = w * (y > 4)
print("ESS of w: median", np.median(w.sum(1) ** 2 / (w**2).sum(1)), " of w*f: median", np.median(wf.sum(1) ** 2 / (wf**2).sum(1)))
