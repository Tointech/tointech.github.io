"""Bayes' Theorem note: telling male from female Adelie penguins by Bayes' rule (Palmer penguins)."""
import csv

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv"))
        if r["species"] == "Adelie" and r["sex"] in ("MALE", "FEMALE")]
male = np.array([r["sex"] == "MALE" for r in rows])
mass = np.array([float(r["body_mass_g"]) for r in rows]) / 1000  # kg
depth = np.array([float(r["bill_depth_mm"]) for r in rows])
n, n_m = len(rows), male.sum()
prior = n_m / n


def gauss_logpdf(x, m, s):
    return -0.5 * ((x - m) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi))


def fit(v):
    return v[male].mean(), v[male].std(ddof=1), v[~male].mean(), v[~male].std(ddof=1)


pm, pd = fit(mass), fit(depth)


def llr(x, p):  # log likelihood ratio  log p(x | male) / p(x | female)
    return gauss_logpdf(x, p[0], p[1]) - gauss_logpdf(x, p[2], p[3])


def post(x, p, pi):
    lo = np.log(pi / (1 - pi)) + llr(x, p)
    return 1 / (1 + np.exp(-lo))


fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: the two likelihoods p(mass | sex)
bins = np.arange(2.8, 4.9, 0.1)
a.hist(mass[~male], bins=bins, density=True, color=C["orange"], alpha=0.45, lw=0)
a.hist(mass[male], bins=bins, density=True, color=C["blue"], alpha=0.45, lw=0)
g = np.linspace(2.75, 4.85, 300)
a.plot(g, np.exp(gauss_logpdf(g, pm[2], pm[3])), color=C["orange"], lw=1.5)
a.plot(g, np.exp(gauss_logpdf(g, pm[0], pm[1])), color=C["blue"], lw=1.5)
a.text(2.78, 1.52, "female", color=C["orange"], fontsize=9)
a.text(4.45, 0.95, "male", color=C["blue"], fontsize=9)
x0 = 3.9
l_m, l_f = np.exp(gauss_logpdf(x0, *pm[:2])), np.exp(gauss_logpdf(x0, *pm[2:]))
a.axvline(x0, color=GREY, lw=0.8, ls="--")
a.plot([x0, x0], [l_f, l_m], "o", color="black", ms=3.5)
a.text(3.96, 1.7, f"likelihood ratio\n{l_m / l_f:.1f} : 1 at {x0:.1f} kg", fontsize=8, va="top")
a.set_xlabel("body mass x (kg)")
a.set_ylabel("likelihood p(x | sex)")
a.set_ylim(0, 1.75)
panel(a, "a", "Likelihoods", f"{n} Adelie penguins; Gaussian fit per sex")

# b: posterior P(male | mass) for three priors; dots: observed fraction of males (prior = sample's 0.5)
for pi, col, ls in [(0.9, GREY, "--"), (prior, "black", "-"), (0.1, GREY, ":")]:
    b.plot(g, post(g, pm, pi), color=col, ls=ls, lw=1.4, label=f"prior {pi:.1f}")
b.legend(loc="upper left", handlelength=2.2, borderaxespad=0.2)
edges = np.quantile(mass, np.linspace(0, 1, 9))
idx = np.clip(np.searchsorted(edges, mass, side="right") - 1, 0, 7)
for k in range(8):
    sel = idx == k
    f, m_ = male[sel].mean(), mass[sel].mean()
    k_, z = sel.sum(), 1.96  # Wilson 95% interval
    mid = (f + z**2 / (2 * k_)) / (1 + z**2 / k_)
    hw = z * np.sqrt(f * (1 - f) / k_ + z**2 / (4 * k_**2)) / (1 + z**2 / k_)
    b.errorbar(m_, f, yerr=[[f - (mid - hw)], [mid + hw - f]], fmt="o", color=C["blue"], ms=3.5, lw=0.9, capsize=0)
b.set_xlim(2.75, 4.85)
b.set_ylim(-0.03, 1.03)
b.set_xlabel("body mass x (kg)")
b.set_ylabel("posterior P(male | x)")
panel(b, "b", "Posteriors", "same likelihoods, three priors; dots: observed")

# c: two pieces of evidence add in log-odds
lm, ld = llr(mass, pm), llr(depth, pd)
acc1 = ((lm > 0) == male).mean()
acc2 = ((lm + ld > 0) == male).mean()


def joint_logpdf(m):  # both measurements in one Gaussian per sex, correlation included (only for the caption)
    z = np.c_[mass, depth] - [mass[m].mean(), depth[m].mean()]
    S = np.cov(mass[m], depth[m])
    return -0.5 * np.einsum("ij,ij->i", z @ np.linalg.inv(S), z) - 0.5 * np.log(np.linalg.det(S))


lj = joint_logpdf(male) - joint_logpdf(~male)
c.scatter(lm[~male], ld[~male], s=9, color=C["orange"], alpha=0.75, lw=0, label="female")
c.scatter(lm[male], ld[male], s=9, color=C["blue"], alpha=0.75, lw=0, label="male")
lim = (-9, 6)
c.plot(lim, [-lim[0], -lim[1]], color="black", lw=1)
c.axvline(0, color=LIGHT, lw=0.8, ls="--")
c.set_xlim(*lim)
c.set_ylim(-7, 6)
c.text(1.2, 5.3, "male", fontsize=8, color=C["blue"])
c.text(-8.0, -1.0, "female", fontsize=8, color=C["orange"])
c.text(2.4, -2.1, "posterior odds 1 : 1", fontsize=8, rotation=-43, rotation_mode="anchor", ha="center", va="bottom",
       transform_rotates_text=True)
c.text(-8.7, -6.7, f"correct: mass alone {acc1:.0%}\nmass + bill depth {acc2:.0%}", fontsize=8, va="bottom")
c.set_xlabel("log likelihood ratio from body mass")
c.set_ylabel("log likelihood ratio from bill depth")
panel(c, "c", "Evidence adds", "each dot a penguin; the two ratios add")

save(fig, "bayes-theorem-penguin-sex")
print("n", n, "males", n_m, "prior", prior)
print("mass fits", pm, "depth fits", pd)
print("LR at", x0, l_m / l_f, "post", post(x0, pm, prior), post(x0, pm, 0.1), post(x0, pm, 0.9))
print("acc mass", acc1, "acc both", acc2, "corr within male", np.corrcoef(mass[male], depth[male])[0, 1],
      "within female", np.corrcoef(mass[~male], depth[~male])[0, 1])
print("with the correlation modelled: acc", ((lj > 0) == male).mean(), "mean |log ratio|", np.abs(lj).mean(),
      "against", np.abs(lm + ld).mean(), "for the sum")
