"""k-means note: clusters, the elbow and initialization on real data (Palmer penguins, 4 standardized measurements)."""
import csv

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from nbstyle import C, DATA, GREY, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["body_mass_g"]]
F = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
raw = np.array([[float(r[f]) for f in F] for r in rows])
X = (raw - raw.mean(0)) / raw.std(0)
species = ["Adelie", "Chinstrap", "Gentoo"]
sp = np.array([species.index(r["species"]) for r in rows])
n = len(X)

# a: k = 3, best of 50 k-means++ starts
km = KMeans(3, n_init=50, random_state=0).fit(X)
lab = km.labels_
# name each cluster by its majority species
major = [np.bincount(sp[lab == j], minlength=3).argmax() for j in range(3)]
agree = np.mean([major[l] == s for l, s in zip(lab, sp)])
table = np.array([[np.sum((lab == j) & (sp == s)) for s in range(3)] for j in range(3)])

# b: elbow and silhouette
ks = np.arange(1, 11)
J = []
sil = []
for k in ks:
    m = KMeans(k, n_init=50, random_state=0).fit(X)
    J.append(m.inertia_)
    sil.append(silhouette_score(X, m.labels_) if k > 1 else np.nan)
J, sil = np.array(J), np.array(sil)

# c: one run of Lloyd's algorithm from 300 different starts, k = 8
K = 8
runs = {}
for init in ["random", "k-means++"]:
    runs[init] = np.sort([KMeans(K, init=init, n_init=1, random_state=s).fit(X).inertia_ for s in range(300)])
best = min(r.min() for r in runs.values())

fig, (a, b, c) = new_figure(1, 3, height=3.3)
fig.subplots_adjust(wspace=0.62)

cols = [C["orange"], C["purple"], C["green"]]
marks = ["o", "^", "s"]
for j in range(3):
    for s in range(3):
        m = (lab == j) & (sp == s)
        if m.any():
            a.scatter(raw[m, 0], raw[m, 1], s=9 if s != 2 else 7, marker=marks[s], color=cols[major[j]], lw=0, alpha=0.85)
cen = km.cluster_centers_ * raw.std(0) + raw.mean(0)
a.scatter(cen[:, 0], cen[:, 1], marker="x", s=60, color="black", lw=1.8, zorder=5)
for s in range(3):
    a.scatter([], [], marker=marks[s], s=14, color=GREY, lw=0, label=species[s])
a.legend(loc="upper center", ncol=3, handletextpad=0.05, columnspacing=0.8, borderaxespad=0.1)
a.set_xlim(31, 61)
a.set_ylim(12.6, 23.4)
a.set_xlabel("bill length (mm)")
a.set_ylabel("bill depth (mm)")
panel(a, "a", "k = 3 clusters", "colour: cluster; shape: species")

b.plot(ks, J, "-o", color=C["blue"], ms=3.5)
b.set_xlabel("number of clusters k")
b.set_ylabel("distortion J", color=C["blue"])
b.set_xticks(ks)
b2 = b.twinx()
b2.spines["right"].set_visible(True)
b2.plot(ks[1:], sil[1:], "-s", color=C["red"], ms=3.5)
b2.set_ylabel("mean silhouette", color=C["red"])
b2.set_ylim(0.2, 0.6)
b.set_ylim(0, J[0] * 1.05)
panel(b, "b", "Elbow and silhouette", "best of 50 starts for each k")

for init, col in [("random", C["red"]), ("k-means++", C["blue"])]:
    r = runs[init]
    c.step(r, np.arange(1, len(r) + 1) / len(r), where="post", color=col, label=init + " init")
c.axvline(best, color=GREY, lw=0.8, ls=":")
c.set_xlabel(f"final J after Lloyd's algorithm (k = {K})")
c.set_ylabel("fraction of runs ≤ J")
c.legend(loc="lower right")
panel(c, "c", "Random vs k-means++ starts", "300 single runs each; dotted: best J found")

save(fig, "k-means-penguins")
print("n", n, "agree", agree, "major", major)
print(table)
print("J", np.round(J, 1))
print("sil", np.round(sil, 3))
for init, r in runs.items():
    print(init, "min", r.min().round(1), "median", np.median(r).round(1), "max", r.max().round(1),
          "frac within 1% of best", np.mean(r <= best * 1.01).round(3))
