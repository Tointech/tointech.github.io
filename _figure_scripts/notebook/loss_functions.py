"""Loss Functions note: robustness of squared, absolute and Huber loss (penguins with simulated entry errors),
and cross-entropy vs squared error from a confidently wrong start (digits 3 vs 8)."""
import csv

from scipy.optimize import minimize
from sklearn.datasets import load_digits

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["body_mass_g"]]
x = np.array([float(r["flipper_length_mm"]) for r in rows])
y_clean = np.array([float(r["body_mass_g"]) for r in rows]) / 1000  # kg
n = len(x)
xs = (x - x.mean()) / x.std()
DELTA = 0.5  # Huber threshold (kg)


def fit(y, loss):
    def obj(t):
        r = t[0] + t[1] * xs - y
        if loss == "L2":
            return (r**2).mean()
        if loss == "L1":
            return np.abs(r).mean()
        a = np.abs(r)
        return np.where(a <= DELTA, 0.5 * r**2, DELTA * a - 0.5 * DELTA**2).mean()

    t0 = np.array([np.median(y), 0.0])
    res = minimize(obj, t0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=20000))
    return res.x


def to_raw(t):  # intercept/slope in kg and kg per mm
    return t[0] - t[1] * x.mean() / x.std(), t[1] / x.std()


def corrupt(frac, seed=0):
    """Simulated data-entry error: a fraction of the masses recorded in pounds instead of kilograms."""
    y = y_clean.copy()
    k = int(round(frac * n))
    idx = np.random.default_rng(seed).choice(n, k, replace=False)
    y[idx] *= 2.20462
    return y, idx


fig, (a, b, c) = new_figure(1, 3, height=3.4)
cols = {"L2": C["red"], "L1": C["blue"], "Huber": C["green"]}
names = {"L2": "squared", "L1": "absolute", "Huber": f"Huber, δ = {DELTA}"}

# a: the three fits on data with 5% of the masses in pounds
y5, bad = corrupt(0.05)
ok = np.ones(n, bool)
ok[bad] = False
a.scatter(x[ok], y5[ok], s=6, color=GREY, alpha=0.5, lw=0)
a.scatter(x[bad], y5[bad], s=14, color="black", marker="x", lw=0.9, label=f"{bad.size} masses in pounds")
g = np.array([170, 232])
t_clean = to_raw(fit(y_clean, "L2"))
a.plot(g, t_clean[0] + t_clean[1] * g, color=LIGHT, lw=3, label="squared, clean data", zorder=1)
fits5 = {}
for k in ("L2", "L1", "Huber"):
    t = to_raw(fit(y5, k))
    fits5[k] = t
    a.plot(g, t[0] + t[1] * g, color=cols[k], lw=1.3, label=names[k])
a.set_xlabel("flipper length (mm)")
a.set_ylabel("recorded body mass (kg, or lb if wrong)")
a.set_ylim(2.3, 14.5)
a.legend(loc="upper left", fontsize=7.5)
panel(a, "a", "Three fits, 5% bad rows", f"{n} penguins; entry errors simulated")

# b: slope against the fraction of corrupted rows (mean over 20 random choices of rows)
fracs = np.array([0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3])
slopes = {k: [] for k in cols}
for f in fracs:
    for k in cols:
        e_ = []
        for seed in range(20):
            t = to_raw(fit(corrupt(f, seed)[0], k))
            e_.append(np.sqrt(((t[0] + t[1] * x - y_clean) ** 2).mean()))
        slopes[k].append(np.mean(e_))
for k in cols:
    b.plot(100 * fracs, slopes[k], "-o", color=cols[k], ms=3.5, label=names[k])
rmse_clean = np.sqrt(((t_clean[0] + t_clean[1] * x - y_clean) ** 2).mean())
b.axhline(rmse_clean, color=LIGHT, lw=3, zorder=0)
b.text(0, rmse_clean - 0.035, "least squares on clean data", ha="left", va="top", fontsize=8, color=GREY)
b.set_xlabel("rows recorded in pounds (%)")
b.set_ylabel("RMSE on the true masses (kg)")
b.legend(loc="upper left")
b.set_ylim(0.3, 1.7)
panel(b, "b", "Breaking the fit", "mean of 20 random choices of the bad rows")

# c: logistic regression on digits 3 vs 8 from a confidently wrong start: cross-entropy vs squared error
Xd, yd = load_digits(return_X_y=True)
sel = (yd == 3) | (yd == 8)
Xb = Xd[sel] / 16.0
Xb = np.c_[np.ones(len(Xb)), (Xb - Xb.mean(0)) / (Xb.std(0) + 1e-9)]
yb = (yd[sel] == 8).astype(float)
w_ref = np.linalg.lstsq(Xb, 2 * yb - 1, rcond=None)[0]
w0 = -w_ref / np.abs(Xb @ w_ref).mean() * 8  # logits on average 8 on the wrong side


def run(loss, lr, steps=300):
    w, acc = w0.copy(), []
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Xb @ w)))
        acc.append(((p > 0.5) == yb).mean())
        dz = (p - yb) if loss == "CE" else 2 * (p - yb) * p * (1 - p)
        w -= lr * Xb.T @ dz / len(yb)
    return np.array(acc)


p0 = 1 / (1 + np.exp(-(Xb @ w0)))
curves = {}
for lr, ls in [(1.0, "-"), (10.0, "--")]:
    for loss, col, lab in [("CE", C["blue"], "cross-entropy"), ("MSE", C["orange"], "squared")]:
        curves[(loss, lr)] = run(loss, lr)
        c.plot(np.arange(1, 301), curves[(loss, lr)], color=col, ls=ls, lw=1.4, label=f"{lab}, lr {lr:g}")

c.set_xscale("log")
c.set_xticks([1, 10, 100], ["1", "10", "100"])
c.set_ylim(-0.02, 1.3)
c.set_yticks(np.arange(0, 1.01, 0.2))
c.spines["left"].set_bounds(0, 1)
c.set_xlabel("gradient step")
c.set_ylabel("training accuracy")
c.legend(loc="upper center", ncol=2, fontsize=7.5, columnspacing=0.8, handlelength=1.8, borderaxespad=0.1)
panel(c, "c", "A confidently wrong start", f"logistic regression, {len(yb)} digits: 3 or 8?")

save(fig, "loss-functions-robustness")
print("n", n, "bad", bad.size, "clean slope g/mm", t_clean[1] * 1000, "clean fit", t_clean)
print("5% fits slope g/mm", {k: v[1] * 1000 for k, v in fits5.items()})
print("rmse clean", rmse_clean)
print("rmse vs frac", {k: np.round(v, 3).tolist() for k, v in slopes.items()})
print("init mean p(true)", np.where(yb == 1, p0, 1 - p0).mean(), "init acc", ((p0 > 0.5) == yb).mean())
for (loss, lr), acc in curves.items():
    print(loss, "lr", lr, "acc at steps 1,5,10,30,100,300", acc[[0, 4, 9, 29, 99, 299]].round(3),
          "first step >=0.9", int(np.argmax(acc >= 0.9)) + 1 if (acc >= 0.9).any() else None)
