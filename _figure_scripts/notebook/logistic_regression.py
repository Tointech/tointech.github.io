"""Logistic Regression note: probabilities, calibration and the separable case on real data (Palmer penguins)."""
import csv

from sklearn.model_selection import StratifiedKFold

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

rows = list(csv.DictReader(open(DATA / "penguins.csv")))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit(X, y, lam=0.0, eta=1.0, steps=3000, record=None):
    """Gradient descent on the mean log-loss (+ lam/2 |w|^2, bias not penalized). X has a leading 1 column."""
    th = np.zeros(X.shape[1])
    hist = []
    for t in range(1, steps + 1):
        p = sigmoid(X @ th)
        g = X.T @ (p - y) / len(y)
        g[1:] += lam * th[1:]
        th -= eta * g
        if record is not None and t in record:
            z = X @ th
            loss = np.mean(np.logaddexp(0, z) - y * z)
            hist.append((t, np.linalg.norm(th[1:]), loss))
    return th, hist


# ---- sex from body mass and bill depth, all three species
R = [r for r in rows if r["sex"] in ("MALE", "FEMALE") and r["body_mass_g"]]
raw = np.array([[float(r["body_mass_g"]) / 1000, float(r["bill_depth_mm"])] for r in R])
y = np.array([r["sex"] == "MALE" for r in R], float)
mu, sd = raw.mean(0), raw.std(0)
X = np.c_[np.ones(len(y)), (raw - mu) / sd]
th, _ = fit(X, y)
acc = ((sigmoid(X @ th) > 0.5) == y).mean()

# held-out probabilities by 10-fold cross-validation
pcv = np.zeros(len(y))
for tr, te in StratifiedKFold(10, shuffle=True, random_state=0).split(X, y):
    t, _ = fit(X[tr], y[tr])
    pcv[te] = sigmoid(X[te] @ t)
cv_acc = ((pcv > 0.5) == y).mean()
edges = np.linspace(0, 1, 11)
idx = np.clip(np.digitize(pcv, edges) - 1, 0, 9)
mp, fr, cnt = [], [], []
for b in range(10):
    m = idx == b
    if m.sum() >= 5:
        mp.append(pcv[m].mean())
        fr.append(y[m].mean())
        cnt.append(m.sum())
mp, fr, cnt = map(np.array, (mp, fr, cnt))
se = np.sqrt(fr * (1 - fr) / cnt)
ece = np.sum(cnt * np.abs(mp - fr)) / len(y)

# ---- separable pair: Adelie vs Gentoo from bill length and depth
S = [r for r in rows if r["species"] in ("Adelie", "Gentoo") and r["bill_length_mm"]]
rs = np.array([[float(r["bill_length_mm"]), float(r["bill_depth_mm"])] for r in S])
ys = np.array([r["species"] == "Gentoo" for r in S], float)
Xs = np.c_[np.ones(len(ys)), (rs - rs.mean(0)) / rs.std(0)]
rec = set(np.unique(np.geomspace(1, 100000, 60).astype(int)))
_, h0 = fit(Xs, ys, 0.0, steps=100000, record=rec)
_, h1 = fit(Xs, ys, 0.01, steps=100000, record=rec)
h0, h1 = np.array(h0), np.array(h1)

fig, (a, b, c) = new_figure(1, 3, height=3.3)

# a: probability surface
g1 = np.linspace(2.5, 6.5, 300)
g2 = np.linspace(12.8, 22, 300)
G1, G2 = np.meshgrid(g1, g2)
Z = sigmoid(th[0] + th[1] * (G1 - mu[0]) / sd[0] + th[2] * (G2 - mu[1]) / sd[1])
cs = a.contour(G1, G2, Z, levels=[0.1, 0.5, 0.9], colors="black", linewidths=[0.7, 1.3, 0.7], linestyles=["--", "-", "--"])
a.scatter(*raw[y == 0].T, s=6, color=C["orange"], lw=0, alpha=0.8, label="female")
a.scatter(*raw[y == 1].T, s=6, color=C["blue"], lw=0, alpha=0.8, label="male")
a.set_xlim(g1[0], g1[-1])
a.set_ylim(g2[0], g2[-1])
a.set_xlabel("body mass (kg)")
a.set_ylabel("bill depth (mm)")
a.legend(loc="upper right", markerscale=1.8, handletextpad=0.1, borderaxespad=0.1)
panel(a, "a", "P(male | x)", f"{len(y)} penguins; lines: p = 0.1, 0.5, 0.9")

# b: reliability diagram
b.plot([0, 1], [0, 1], color=LIGHT, lw=1)
b.errorbar(mp, fr, yerr=se, fmt="o", color=C["blue"], ms=4, capsize=2, lw=0.9)
for xm, f, n_ in zip(mp, fr, cnt):
    b.annotate(str(n_), (xm, f), xytext=(6, 0), textcoords="offset points", fontsize=8, color=GREY, va="center")
b.set_xlim(0, 1)
b.set_ylim(-0.05, 1.05)
b.set_xlabel("predicted probability p (held out)")
b.set_ylabel("fraction actually male")
b.text(0.03, 0.97, "grey numbers: penguins per bin", transform=b.transAxes, fontsize=8, color=GREY, va="top")
panel(b, "b", "Calibration", "10-fold cross-validation, 10 bins")

# c: separable data, weight norm keeps growing
c.plot(h0[:, 0], h0[:, 1], color=C["red"], label="no penalty")
c.plot(h1[:, 0], h1[:, 1], color=C["blue"], label="L2 penalty, λ = 0.01")
c.set_xscale("log")
c.set_xlabel("gradient-descent step (η = 1)")
c.set_ylabel("L2 norm of the weights w")
c.legend(loc="upper left")
panel(c, "c", "Separable classes", f"Adelie vs Gentoo by bill shape, n = {len(ys)}")

save(fig, "logistic-regression-penguins")
print("n", len(y), "theta", th, "acc", acc, "cv acc", cv_acc, "ece", ece)
print("bins", np.round(mp, 2), np.round(fr, 2), cnt)
print("sep n", len(ys))
for t in (100, 1000, 10000, 100000):
    i0 = np.where(h0[:, 0] == t)[0]
    print(t, h0[i0], h1[np.where(h1[:, 0] == t)[0]])
