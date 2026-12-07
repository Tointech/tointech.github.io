"""Gaussian Distribution note: how Gaussian are real measurements? (Palmer penguins)."""
import csv

from scipy import stats

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["flipper_length_mm"]]
sp = np.array([r["species"] for r in rows])
flip = np.array([float(r["flipper_length_mm"]) for r in rows])
bl = np.array([float(r["bill_length_mm"]) for r in rows])
bd = np.array([float(r["bill_depth_mm"]) for r in rows])

ad = sp == "Adelie"
x = flip[ad]
mu, sd = x.mean(), x.std(ddof=1)
z = (x - mu) / sd
within = [(np.abs(z) <= k).mean() for k in (1, 2, 3)]

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: histogram + fitted Gaussian, with the sigma bands
for k, alpha in [(3, 0.06), (2, 0.10), (1, 0.16)]:
    a.axvspan(mu - k * sd, mu + k * sd, color=C["blue"], alpha=alpha, lw=0)
bins = np.arange(170.5, 212, 2)
a.hist(x, bins=bins, density=True, color="white", edgecolor=C["blue"], lw=0.8)
g = np.linspace(168, 214, 300)
a.plot(g, stats.norm.pdf(g, mu, sd), color="black", lw=1.4)
a.set_xlim(168, 214)
a.set_xlabel("flipper length (mm)")
a.set_ylabel("density")
txt = "\n".join(f"±{k}σ: {w:.1%} (bell {t})" for k, w, t in zip((1, 2, 3), within, ("68.3%", "95.4%", "99.7%")))
a.text(0.02, 0.97, txt, transform=a.transAxes, va="top", fontsize=7.5)
a.set_ylim(0, 0.105)
panel(a, "a", "One species", f"{len(x)} Adelie; N({mu:.1f}, {sd:.1f}²) fitted")

# b: Q-Q plots, one species versus all three pooled
def qq(v):
    v = np.sort(v)
    p = (np.arange(1, len(v) + 1) - 0.5) / len(v)
    return stats.norm.ppf(p), (v - v.mean()) / v.std(ddof=1)

t1, s1 = qq(x)
t2, s2 = qq(flip)
b.plot([-3.2, 3.2], [-3.2, 3.2], color=LIGHT, lw=1)
b.plot(t2, s2, "o", ms=2.5, color=C["orange"], alpha=0.8, mew=0, label=f"all three species ({len(flip)})")
b.plot(t1, s1, "o", ms=2.5, color=C["blue"], alpha=0.8, mew=0, label=f"Adelie only ({len(x)})")
b.set_xlim(-3.2, 3.2)
b.set_ylim(-3.2, 3.2)
b.set_xlabel("Gaussian quantile")
b.set_ylabel("observed z-score")
b.legend(loc="upper left", handletextpad=0.2, markerscale=1.6)
panel(b, "b", "Q-Q plot", "on the diagonal = Gaussian; pooled data form an S")

# c: 2D Gaussian fit to bill length and depth of Adelie, Mahalanobis ellipses
X = np.c_[bl[ad], bd[ad]]
m = X.mean(0)
S = np.cov(X.T)
Si = np.linalg.inv(S)
d2 = np.einsum("ij,jk,ik->i", X - m, Si, X - m)
lam, U = np.linalg.eigh(S)
th = np.linspace(0, 2 * np.pi, 300)
frac = []
for r, ls in [(1, "-"), (2, "--"), (3, ":")]:
    e = m[:, None] + (U * np.sqrt(lam)) @ np.vstack([r * np.cos(th), r * np.sin(th)])
    c.plot(*e, color="black", lw=1, ls=ls)
    frac.append((d2 <= r**2).mean())
c.scatter(X[:, 0], X[:, 1], s=7, color=C["blue"], alpha=0.7, lw=0)
c.set_xlabel("bill length (mm)")
c.set_ylim(12.6, 22.6)
c.set_xlim(29.5, 48.5)
c.set_ylabel("bill depth (mm)")
th_frac = [1 - np.exp(-r**2 / 2) for r in (1, 2, 3)]
txt = "\n".join(f"r ≤ {r}: {f:.0%} (theory {t:.0%})" for r, f, t in zip((1, 2, 3), frac, th_frac))
c.text(0.98, 0.03, txt, transform=c.transAxes, ha="right", va="bottom", fontsize=7.5)
panel(c, "c", "In two dimensions", "Adelie bills; ellipses at Mahalanobis r = 1, 2, 3")

save(fig, "gaussian-distribution-penguins")
print("n", len(x), "mu", mu, "sd", sd, "within", within)
print("skew adelie", stats.skew(x), "pooled", stats.skew(flip), "n pooled", len(flip))
print("shapiro adelie", stats.shapiro(x).pvalue, "pooled", stats.shapiro(flip).pvalue)
print("2D mean", m, "cov", S, "corr", S[0, 1] / np.sqrt(S[0, 0] * S[1, 1]), "frac", frac, th_frac, "n", len(X))
