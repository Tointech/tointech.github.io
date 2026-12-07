"""Support Vector Machines note: soft margin with C varied, and an RBF kernel, on real data (Palmer penguins)."""
import csv

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC

from nbstyle import C, DATA, GREY, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["bill_length_mm"] and r["bill_depth_mm"]]
raw = np.array([[float(r["bill_length_mm"]), float(r["bill_depth_mm"])] for r in rows])
sp = np.array([r["species"] for r in rows])
mu, sd = raw.mean(0), raw.std(0)
Z = (raw - mu) / sd  # standardized features (SVMs are not scale invariant)
cv = StratifiedKFold(10, shuffle=True, random_state=0)

g1 = np.linspace(31, 61, 400)
g2 = np.linspace(12.6, 22.5, 300)
G1, G2 = np.meshgrid(g1, g2)
grid = (np.c_[G1.ravel(), G2.ravel()] - mu) / sd


def draw(ax, X, y, model, neg_label, pos_label):
    F = model.decision_function(grid).reshape(G1.shape)
    ax.contourf(G1, G2, F, levels=[-1e9, 0, 1e9], colors=[C["orange"], C["blue"]], alpha=0.08)
    ax.contour(G1, G2, F, levels=[-1, 0, 1], colors="black", linewidths=[0.7, 1.3, 0.7], linestyles=["--", "-", "--"])
    pts = X * sd + mu
    ax.scatter(*pts[y < 0].T, s=6, color=C["orange"], lw=0, alpha=0.85, label=neg_label)
    ax.scatter(*pts[y > 0].T, s=6, color=C["blue"], lw=0, alpha=0.85, label=pos_label)
    sv = pts[model.support_]
    ax.scatter(*sv.T, s=26, facecolors="none", edgecolors="black", linewidths=0.6)
    ax.set_xlim(g1[0], g1[-1])
    ax.set_ylim(g2[0], g2[-1])
    ax.set_xlabel("bill length (mm)")


fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a, b: Adelie (-1) vs Chinstrap (+1), linear kernel, small and large C
m = sp != "Gentoo"
Xa, ya = Z[m], np.where(sp[m] == "Chinstrap", 1, -1)
res = {}
for ax, Cv, letter in [(a, 0.03, "a"), (b, 100.0, "b")]:
    s = SVC(kernel="linear", C=Cv).fit(Xa, ya)
    width = 2 / np.linalg.norm(s.coef_)
    acc = cross_val_score(SVC(kernel="linear", C=Cv), Xa, ya, cv=cv).mean()
    res[Cv] = (len(s.support_), width, acc, s.score(Xa, ya))
    draw(ax, Xa, ya, s, "Adelie (−1)", "Chinstrap (+1)")
    panel(ax, letter, f"Linear, C = {Cv:g}", f"{len(s.support_)} support vectors, corridor {width:.2f} s.d. wide")
a.set_ylabel("bill depth (mm)")
a.legend(loc="lower right", markerscale=1.8, handletextpad=0.1, borderaxespad=0.1)

# c: Chinstrap (+1) vs the other two species, RBF kernel
yc = np.where(sp == "Chinstrap", 1, -1)
r = SVC(kernel="rbf", C=1.0, gamma=1.0).fit(Z, yc)
acc_rbf = cross_val_score(SVC(kernel="rbf", C=1.0, gamma=1.0), Z, yc, cv=cv).mean()
acc_lin = cross_val_score(SVC(kernel="linear", C=1.0), Z, yc, cv=cv).mean()
draw(c, Z, yc, r, "Adelie or Gentoo (−1)", "Chinstrap (+1)")
panel(c, "c", "RBF kernel, γ = 1, C = 1", f"Chinstrap vs the rest; {len(r.support_)} support vectors")

save(fig, "support-vector-machines-penguins")
print("n AvC", len(ya), "res (nSV, width, cv acc, train acc)", res)
print("n all", len(yc), "rbf nSV", len(r.support_), "cv rbf", acc_rbf, "cv lin", acc_lin)
