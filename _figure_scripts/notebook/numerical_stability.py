"""Numerical Stability note: three stable rewrites against their naive versions (computed; panel b on Palmer penguins)."""
import csv
from decimal import Decimal, getcontext

from nbstyle import C, DATA, GREY, new_figure, np, panel, save

getcontext().prec = 60
fig, (a, b, c) = new_figure(1, 3, height=3.3)

# a: log(1 + x) for small x, naive vs log1p, in fp32 and fp64; reference in 60-digit decimal arithmetic
xs = np.logspace(-18, 0, 181)


def rel_err(vals, dtype):
    out = []
    for x, v in zip(xs, vals):
        xd = Decimal(float(dtype(x)))  # the input as actually stored
        ref = (1 + xd).ln()
        out.append(abs((Decimal(float(v)) - ref) / ref))
    return np.array([float(e) for e in out])


curves = {
    "log(1 + x), fp32": (rel_err([np.log(np.float32(1) + np.float32(x)) for x in xs], np.float32), C["red"], "-"),
    "log(1 + x), fp64": (rel_err([np.log(1.0 + x) for x in xs], np.float64), C["orange"], "-"),
    "log1p(x), fp32": (rel_err([np.log1p(np.float32(x)) for x in xs], np.float32), C["blue"], "-"),
    "log1p(x), fp64": (rel_err([np.log1p(x) for x in xs], np.float64), C["sky"], "-"),
}
FLOOR = 1e-19
for lab, (e, col, ls) in curves.items():
    a.loglog(xs, np.clip(e, FLOOR, None), color=col, ls=ls, label=lab, lw=1.3)
for u, nm, x0 in [(2.0 ** -24, "fp32", 2e-18), (2.0 ** -53, "fp64", 3e-12)]:
    a.axhline(u, color=GREY, lw=0.6, ls=":")
    a.text(x0, u * 2.5, f"u ({nm})", fontsize=7.5, color=GREY, va="bottom", ha="left")
for txt, (x0, y0), col, ha in [("log(1 + x)\nfp32", (1.0, 1e-2), C["red"], "right"),
                               ("log(1 + x)\nfp64", (1e-11, 1e-13), C["orange"], "left"),
                               ("log1p(x), fp32", (3e-11, 3e-10), C["blue"], "right"),
                               ("log1p(x), fp64", (1e-7, 1e-19), C["sky"], "center")]:
    a.text(x0, y0, txt, color=col, fontsize=8, ha=ha, va="center")
a.set_ylim(1e-20, 30)
a.set_xlabel("x")
a.set_ylabel("relative error")
a.set_xticks([1e-18, 1e-12, 1e-6, 1])
a.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1])
a.axhline(1, color=GREY, lw=0.6, ls=":")
a.text(1e-18, 1.6, "100% wrong (returns 0)", fontsize=7.5, color=GREY, va="bottom")
panel(a, "a", "log(1 + x) for small x", "relative error against a 60-digit reference")
print("exact zeros:", {k: int((v[0] == 0).sum()) for k, v in curves.items()})
cross = {}
for lab, (e, _, _) in curves.items():
    if lab.startswith("log(1"):
        cross[lab] = xs[np.argmax(e < 1)]  # smallest x at which the naive result is not 100% wrong

# b: variance of real measurements shifted by an offset, three algorithms in fp32
rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["body_mass_g"]]
mass = np.array([float(r["body_mass_g"]) for r in rows])
offsets = np.logspace(0, 7, 57)


def one_pass(x):
    n = np.float32(len(x))
    return np.sum(x * x, dtype=np.float32) / n - (np.sum(x, dtype=np.float32) / n) ** 2


def two_pass(x):
    m = np.sum(x, dtype=np.float32) / np.float32(len(x))
    d = x - m
    return np.sum(d * d, dtype=np.float32) / np.float32(len(x))


def welford(x):
    mean, m2 = np.float32(0), np.float32(0)
    for k, v in enumerate(x, 1):
        delta = v - mean
        mean = mean + delta / np.float32(k)
        m2 = m2 + delta * (v - mean)
    return m2 / np.float32(len(x))


errs = {"one pass  E[x²] − E[x]²": [], "two pass  E[(x − x̄)²]": [], "Welford (one streaming pass)": []}
for off in offsets:
    x32 = (mass + off).astype(np.float32)
    true = np.var(x32.astype(np.float64))  # exact variance of the stored fp32 data
    for (k, f) in zip(errs, [one_pass, two_pass, welford]):
        errs[k].append(abs(float(f(x32)) - true) / true)
cols = [C["red"], C["blue"], C["green"]]
for (k, e), col in zip(errs.items(), cols):
    b.loglog(offsets, np.clip(e, 1e-9, None), "-", color=col, label=k)
mu, s2 = mass.mean(), mass.var()
kappa = ((mass.mean() + offsets) ** 2 + s2) / s2
b.loglog(offsets, 2 ** -24 * kappa, color="black", lw=0.8, ls=(0, (3, 2)), label="u · (x̄² + s²)/s²")
b.set_ylim(1e-9, 1e3)
b.set_xlabel("offset added to every mass (g)")
b.set_ylabel("relative error of the variance")
b.legend(loc="upper left", fontsize=7.5)
panel(b, "b", "Cancellation in the variance", f"{len(mass)} penguin body masses (g), fp32")
first_bad = offsets[np.argmax(np.array(errs["one pass  E[x²] − E[x]²"]) > 0.1)]

# c: cross-entropy for two logits z = (0, m), true class 0: loss = log(1 + e^m), in fp32
ms = np.linspace(0, 120, 1201).astype(np.float32)
f32 = np.float32
with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
    naive = -np.log(np.exp(f32(0)) / (np.exp(f32(0)) + np.exp(ms)))
    shifted_p = np.exp(-ms) / (np.exp(-ms) + f32(1))  # softmax with the max shift, then log
    shifted = -np.log(shifted_p)
    clamped = -np.log(shifted_p + f32(1e-8))
    lse = ms + np.log1p(np.exp(-ms))  # LSE(z) - z_y, stable form
exact = ms.astype(np.float64) + np.log1p(np.exp(-ms.astype(np.float64)))
TOP = 135
for vals, col, lab, ls, lw in [(lse, "black", r"$\mathrm{LSE}(z) - z_y$", "-", 2.2),
                               (naive, C["red"], "naive softmax → −log", "-", 1.3),
                               (shifted, C["blue"], "shifted softmax → −log", (0, (4, 2)), 1.3),
                               (clamped, C["orange"], "−log(p + 10⁻⁸)", "-", 1.3)]:
    v = np.where(np.isfinite(vals), vals, np.nan)
    c.plot(ms, v, color=col, ls=ls, lw=lw, label=lab)
    bad = ~np.isfinite(vals)
    if bad.any():
        m0 = ms[np.argmax(bad)]
        c.plot([m0], [TOP - 5], marker="^", color=col, ms=5, clip_on=False)
        c.text(m0, TOP - 11, f"{m0:.1f}" if m0 % 1 else f"{m0:.0f}", color=col, fontsize=7.5, ha="center", va="top")
c.set_ylim(0, TOP)
c.set_xlim(0, 120)
c.text(1, TOP - 5, "▲ = loss becomes inf", fontsize=7.5, color=GREY, va="center")
c.set_xlabel("logit gap m  (z = (0, m), true class 0)")
c.set_ylabel("cross-entropy loss (fp32)")
c.legend(loc="upper left", fontsize=7.5, bbox_to_anchor=(0.0, 0.92))
panel(c, "c", "Cross-entropy from logits", "the loss is ≈ m; which formulas get it?")

save(fig, "numerical-stability-naive-vs-stable")
print("naive log(1+x) is 100% wrong below:", cross)
print("max rel err log1p fp32:", curves["log1p(x), fp32"][0].max(), "fp64:", curves["log1p(x), fp64"][0].max())
print("one-pass error > 10% from offset", first_bad, "mean mass", mu, "sd", np.sqrt(s2))
for k, e in errs.items():
    print(k, "max err", max(e), "err at 1e4:", e[np.argmin(abs(offsets - 1e4))], "at 1e6:", e[np.argmin(abs(offsets - 1e6))])
for name, vals in [("naive", naive), ("shifted", shifted)]:
    print(name, "first inf at m =", ms[np.argmax(~np.isfinite(vals))])
print("clamped saturates at", np.nanmax(clamped), "LSE max abs err", np.max(np.abs(lse - exact)))
