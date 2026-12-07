"""What Is Machine Learning note: empirical risk vs risk, treating all 342 Palmer penguins as the population."""
import csv

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["body_mass_g"]]
x = np.array([float(r["flipper_length_mm"]) for r in rows])
y = np.array([float(r["body_mass_g"]) for r in rows]) / 1000  # kg
N = len(x)
xs = (x - x.mean()) / x.std()  # standardized flipper length
Xp = np.c_[np.ones(N), xs]
theta_H = np.linalg.lstsq(Xp, y, rcond=None)[0]  # best line for the population


def risk(th):  # true risk R(theta): mean squared error over the whole population
    return ((Xp @ th - y) ** 2).mean()


R_H = risk(theta_H)
rng = np.random.default_rng(0)
ns = np.array([5, 10, 20, 50, 100, 200, 500, 1000])
T = 3000

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: empirical risk of the FIXED line theta_H on samples of size n
loss_H = (Xp @ theta_H - y) ** 2
sd_l = loss_H.std()
mean_fixed, lo, hi = [], [], []
for n in ns:
    Rhat = loss_H[rng.integers(0, N, (T, n))].mean(1)
    mean_fixed.append(Rhat.mean())
    lo.append(np.percentile(Rhat, 10))
    hi.append(np.percentile(Rhat, 90))
a.fill_between(ns, lo, hi, color=C["blue"], alpha=0.18, lw=0, label="10th–90th percentile")
a.plot(ns, mean_fixed, "o-", color=C["blue"], ms=3.5, label="mean of R̂(θ) over samples")
a.axhline(R_H, color="black", lw=0.9, ls="--")
a.text(1000, R_H + 0.004, "R(θ)", ha="right", va="bottom", fontsize=8)
a.set_xscale("log")
a.set_xticks([5, 10, 100, 1000], ["5", "10", "100", "1000"])
a.set_ylim(0, 0.4)
a.set_xlabel("sample size n")
a.set_ylabel("squared error (kg²)")
a.legend(loc="upper right")
panel(a, "a", "A fixed line", "θ chosen before seeing the sample")

# b: the TRAINED line: training error vs its true risk
train_err, true_risk = [], []
for n in ns:
    tr, te = [], []
    for _ in range(T):
        i = rng.integers(0, N, n)
        th = np.linalg.lstsq(Xp[i], y[i], rcond=None)[0]
        tr.append(((Xp[i] @ th - y[i]) ** 2).mean())
        te.append(risk(th))
    train_err.append(np.mean(tr))
    true_risk.append(np.mean(te))
train_err, true_risk = np.array(train_err), np.array(true_risk)
b.plot(ns, true_risk, "o-", color=C["orange"], ms=3.5, label=r"true risk $R(\hat{\theta})$")
b.plot(ns, train_err, "o-", color=C["blue"], ms=3.5, label=r"training error $\hat{R}(\hat{\theta})$")
b.axhline(R_H, color="black", lw=0.9, ls="--")
b.text(1000, R_H + 0.004, "best line's risk", ha="right", va="bottom", fontsize=8)
b.set_xscale("log")
b.set_xticks([5, 10, 100, 1000], ["5", "10", "100", "1000"])
b.set_ylim(0, 0.4)
b.set_xlabel("training-set size n")
b.set_ylabel("squared error (kg²)")
b.legend(loc="upper right")
panel(b, "b", "A trained line", f"least squares; mean over {T:,} samples")

# c: where the trained parameters land: estimation error in parameter space
t0 = np.linspace(theta_H[0] - 0.75, theta_H[0] + 0.75, 200)
t1 = np.linspace(theta_H[1] - 0.75, theta_H[1] + 0.75, 200)
G0, G1 = np.meshgrid(t0, t1)
Rg = ((G0[..., None] + G1[..., None] * xs - y) ** 2).mean(-1)
c.contour(G0, G1, Rg, levels=R_H + np.array([0.02, 0.08, 0.18, 0.32, 0.5]), colors=LIGHT, linewidths=0.8)
for n, col, ms in [(10, C["orange"], 6), (100, C["blue"], 6)]:
    th = np.array([np.linalg.lstsq(Xp[i], y[i], rcond=None)[0] for i in rng.integers(0, N, (300, n))])
    c.scatter(th[:, 0], th[:, 1], s=ms, color=col, alpha=0.6, lw=0, label=f"n = {n}")
c.plot(*theta_H, "x", color="black", ms=7, mew=1.6)
c.annotate("best line in the family", theta_H, xytext=(theta_H[0] + 0.12, theta_H[1] - 0.5), fontsize=8,
           arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7))
c.set_xlim(t0[0], t0[-1])
c.set_ylim(t1[0], t1[-1])
c.set_xlabel("intercept θ₀ (kg)")
c.set_ylabel("slope θ₁ (kg per s.d. of flipper)")
c.legend(loc="upper left", markerscale=2)
panel(c, "c", "Estimation error", "300 trained lines each; contours of R(θ)")

save(fig, "what-is-machine-learning-erm")
print("N", N, "theta_H", theta_H, "R_H", R_H, "sd of loss", sd_l)
print("fixed: mean", np.round(mean_fixed, 4), "\n p10", np.round(lo, 4), "\n p90", np.round(hi, 4))
print("trained: train", np.round(train_err, 4), "\n true", np.round(true_risk, 4))
print("theory 1-d/n, 1+d/n at n=10:", R_H * (1 - 2 / 10), R_H * (1 + 2 / 10))
