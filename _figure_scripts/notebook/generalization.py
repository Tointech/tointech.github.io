"""Overfitting and Generalization note: U-curve, measured bias-variance and double descent on real data."""
import csv

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

# Penguins: predict body mass (kg) from bill length, bill depth and flipper length
rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["sex"] in ("MALE", "FEMALE")]
X = np.array([[float(r[k]) for k in ("bill_length_mm", "bill_depth_mm", "flipper_length_mm")] for r in rows])
y = np.array([float(r["body_mass_g"]) for r in rows]) / 1000
depths = np.arange(1, 13)

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: train and test MSE against tree depth, averaged over 50 random half/half splits
tr_mse, te_mse = np.zeros(len(depths)), np.zeros(len(depths))
S = 50
for s in range(S):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.5, random_state=s)
    for j, d in enumerate(depths):
        m = DecisionTreeRegressor(max_depth=d, random_state=0).fit(Xa, ya)
        tr_mse[j] += ((m.predict(Xa) - ya) ** 2).mean() / S
        te_mse[j] += ((m.predict(Xb) - yb) ** 2).mean() / S
a.plot(depths, tr_mse, "-o", color=C["blue"], ms=3.5, label="training")
a.plot(depths, te_mse, "-o", color=C["orange"], ms=3.5, label="held-out")
best = depths[np.argmin(te_mse)]
a.axvline(best, color=LIGHT, lw=0.8, ls="--")
a.set_xlabel("tree depth (capacity)")
a.set_ylabel("MSE (kg²)")
a.set_ylim(0, 0.27)
a.set_xticks([1, 3, 5, 7, 9, 11])
a.legend(loc="center right")
panel(a, "a", "The U on real data", f"{len(y)} penguins; body mass from 3 measurements")

# b: bias-variance measured: fixed test third, many training sets drawn from the rest
Xp, Xt, yp, yt = train_test_split(X, y, test_size=1 / 3, random_state=0)
B, m_sub = 200, len(yp) // 2
rng = np.random.default_rng(0)
subs = [rng.choice(len(yp), m_sub, replace=False) for _ in range(B)]
tot, var, avg = [], [], []
for d in depths:
    P = np.array([DecisionTreeRegressor(max_depth=d, random_state=0).fit(Xp[i], yp[i]).predict(Xt) for i in subs])
    tot.append(((P - yt) ** 2).mean())  # expected test MSE of one tree
    var.append(P.var(0).mean())  # variance across training sets
    avg.append(((P.mean(0) - yt) ** 2).mean())  # MSE of the averaged model = bias^2 + noise
tot, var, avg = map(np.array, (tot, var, avg))
b.plot(depths, tot, "-o", color="black", ms=3.5, label="one tree: test MSE")
b.plot(depths, avg, "-o", color=C["green"], ms=3.5, label=f"average of {B} trees ≈ bias² + noise")
b.plot(depths, var, "-o", color=C["purple"], ms=3.5, label="variance")
b.set_xlabel("tree depth")
b.set_ylabel("kg²")
b.set_ylim(0, 0.34)
b.set_yticks(np.arange(0, 0.251, 0.05))
b.spines["left"].set_bounds(0, 0.25)
b.set_xticks([1, 3, 5, 7, 9, 11])
b.legend(loc="upper right", borderaxespad=0.1)
panel(b, "b", "Bias and variance, measured", f"{B} training sets of {m_sub}; test set of {len(yt)}")

# c: double descent with minimum-norm least squares on random ReLU features (digits)
Xd, yd = load_digits(return_X_y=True)
Xd = Xd / 16.0
Y = np.eye(10)[yd]
idx = np.random.default_rng(0).permutation(len(Xd))
n = 150
tr, te = idx[:n], idx[n:]
mu = Xd[tr].mean(0)
ps = np.array([10, 20, 40, 60, 80, 100, 120, 135, 145, 150, 155, 165, 180, 200, 250, 300, 400, 600, 1000, 1500, 2500, 4000])
err_te, err_tr = [], []
for p in ps:
    e_te, e_tr = [], []
    for s in range(10):
        W = np.random.default_rng(100 + s).standard_normal((64, p)) * 3 / np.sqrt(64)
        Ftr, Fte = np.maximum((Xd[tr] - mu) @ W, 0), np.maximum((Xd[te] - mu) @ W, 0)
        Bw = np.linalg.pinv(Ftr) @ Y[tr]  # minimum-norm least-squares solution
        e_te.append((np.argmax(Fte @ Bw, 1) != yd[te]).mean())
        e_tr.append((np.argmax(Ftr @ Bw, 1) != yd[tr]).mean())
    err_te.append(np.mean(e_te))
    err_tr.append(np.mean(e_tr))
err_te, err_tr = np.array(err_te), np.array(err_tr)
c.axvline(n, color=LIGHT, lw=0.8, ls="--")
c.plot(ps, err_te, "-o", color=C["orange"], ms=3, label="test error")
c.text(n * 1.25, 0.97, "p = n: the fit\nfirst interpolates", fontsize=8, color=GREY, va="top")
c.set_xscale("log")
c.set_xticks([10, 100, 1000], ["10", "100", "1000"])
c.set_ylim(-0.02, 1.0)
c.set_xlabel("number of random features p")
c.set_ylabel("classification error")
panel(c, "c", "Double descent", f"digits, n = {n}; minimum-norm least squares")

save(fig, "generalization-real-data")
print("a: train", tr_mse.round(3), "test", te_mse.round(3), "best depth", best)
print("b: total", tot.round(3), "\n   avg", avg.round(3), "\n   var", var.round(3))
print("c:", dict(zip(ps.tolist(), err_te.round(3))), "train", dict(zip(ps.tolist(), err_tr.round(3))))
print("U min (p<n):", err_te[ps < n].min(), "at", ps[ps < n][np.argmin(err_te[ps < n])])
