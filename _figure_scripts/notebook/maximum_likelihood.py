"""Maximum Likelihood note: fitting a Gaussian to Gentoo penguin body masses by MLE and MAP (Palmer penguins)."""
import csv

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["body_mass_g"]]
sp = np.array([r["species"] for r in rows])
mass = np.array([float(r["body_mass_g"]) for r in rows]) / 1000  # kg
x = mass[sp == "Gentoo"]
n = len(x)
mu_hat = x.mean()
v_hat = ((x - mu_hat) ** 2).mean()  # MLE divides by n
s_hat = np.sqrt(v_hat)


def nll(mu, sigma, data):
    v = sigma**2
    return ((data[:, None, None] - mu) ** 2).sum(0) / (2 * v) + len(data) / 2 * np.log(2 * np.pi * v)


fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: NLL surface over (mu, sigma)
mus = np.linspace(4.85, 5.30, 220)
sig = np.linspace(0.38, 0.70, 220)
M, S = np.meshgrid(mus, sig)
J = nll(M, S, x)
J -= J.min()
cs = a.contour(M, S, J, levels=[0.5, 2, 4.5, 8, 12.5, 18, 24.5], colors=LIGHT, linewidths=0.8)
a.clabel(cs, levels=[2, 8, 18], fmt=lambda v: f"{v:g}", fontsize=8, colors=GREY, inline_spacing=2)
a.plot(mu_hat, s_hat, "x", color="black", ms=7, mew=1.6)
a.annotate(f"MLE ({mu_hat:.3f}, {s_hat:.3f})", (mu_hat, s_hat), xytext=(10, 0), textcoords="offset points", va="center", fontsize=8,
           bbox=dict(fc="white", ec="none", pad=1))
a.set_xlabel("mean μ (kg)")
a.set_ylabel("standard deviation σ (kg)")
panel(a, "a", "The NLL surface", f"{n} Gentoo body masses; NLL above its minimum")

# b: likelihood of mu for growing n, with sigma held at the full-sample estimate so that only n changes the width
rng = np.random.default_rng(1)
order = rng.permutation(n)
g = np.linspace(4.4, 5.8, 600)
for k, col in [(5, C["sky"]), (20, C["blue"]), (n, "black")]:
    d = x[order[:k]]
    ll = -(((d[:, None] - g) ** 2).sum(0) / (2 * s_hat**2))
    ll -= ll.max()
    se = s_hat / np.sqrt(k)
    b.plot(g, np.exp(ll), color=col, lw=1.4, label=f"n = {k}: σ/√n = {se:.3f}")
    print(f"n={k}: mean {d.mean():.3f}, SE {se:.3f} (own sd {d.std():.3f})")
b.set_ylim(0, 1.3)
b.set_xlim(4.4, 5.8)
b.legend(loc="upper left", handlelength=1.6)
b.set_xlabel("mean μ (kg)")
b.set_ylabel("likelihood L(μ) / max L")
panel(b, "b", "More data, sharper peak", f"first n birds, random order; σ = {s_hat:.3f} kg")

# c: MLE vs MAP as data arrive; prior from the other two species
other = mass[sp != "Gentoo"]
mu0, tau = other.mean(), other.std(ddof=1)
ks = np.arange(1, n + 1)
cum = np.cumsum(x[order]) / ks
prec = ks / s_hat**2 + 1 / tau**2
map_ = (ks * cum / s_hat**2 + mu0 / tau**2) / prec
c.fill_between(ks, mu_hat - 2 * s_hat / np.sqrt(ks), mu_hat + 2 * s_hat / np.sqrt(ks), color=C["blue"], alpha=0.12, lw=0)
c.axhline(mu_hat, color=GREY, lw=0.8, ls="--")
c.axhline(mu0, color=C["green"], lw=1, ls=":")
c.plot(ks, cum, color=C["blue"], lw=1.3, label="MLE (sample mean)")
c.plot(ks, map_, color=C["orange"], lw=1.3, label="MAP")
c.plot(0.75, mu0, ">", color=C["green"], ms=5, clip_on=False)
c.text(n, mu0 + 0.03, f"prior mean {mu0:.2f} (other two species)", ha="right", fontsize=8, color=C["green"])
c.set_xscale("log")
c.set_xticks([1, 10, 100], ["1", "10", "100"])
c.set_xlim(0.75, n * 1.05)
c.set_ylim(3.5, 6.0)
c.set_xlabel("number of birds n")
c.set_ylabel("estimate of μ (kg)")
c.legend(loc="upper right")
panel(c, "c", "MAP → MLE", f"prior N({mu0:.2f}, {tau:.2f}²); band: ±2 standard errors")

save(fig, "maximum-likelihood-penguins")
print("n", n, "mu_hat", mu_hat, "sigma_mle", s_hat, "sigma_unbiased", x.std(ddof=1))
print("prior", mu0, tau)
for k in (1, 2, 5, 20, n):
    print(k, "MLE", cum[k - 1], "MAP", map_[k - 1])
