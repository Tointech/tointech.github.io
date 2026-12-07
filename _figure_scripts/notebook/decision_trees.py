"""Decision Trees note: a shallow tree, a fully grown tree and a random forest on real data (Palmer penguins)."""
import csv

from matplotlib.colors import ListedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from nbstyle import C, DATA, GREY, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["bill_length_mm"] and r["bill_depth_mm"]]
species = ["Adelie", "Chinstrap", "Gentoo"]
X = np.array([[float(r["bill_length_mm"]), float(r["bill_depth_mm"])] for r in rows])
y = np.array([species.index(r["species"]) for r in rows])
n = len(y)
cols = [C["orange"], C["purple"], C["green"]]
cmap = ListedColormap(cols)

# cross-validated accuracy against depth (5-fold, repeated 10 times)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
depths = list(range(1, 13))
tr, te = [], []
for d in depths:
    s = cross_validate(DecisionTreeClassifier(max_depth=d, random_state=0), X, y, cv=cv, return_train_score=True)
    tr.append(s["train_score"].mean())
    te.append(s["test_score"].mean())
full = cross_validate(DecisionTreeClassifier(random_state=0), X, y, cv=cv, return_train_score=True)
rf = cross_validate(RandomForestClassifier(n_estimators=300, random_state=0), X, y, cv=cv, return_train_score=True)
best = depths[int(np.argmax(te))]

# fitted models on all data for the maps
t2 = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
tfull = DecisionTreeClassifier(random_state=0).fit(X, y)
forest = RandomForestClassifier(n_estimators=300, random_state=0).fit(X, y)

g1 = np.linspace(31, 61, 500)
g2 = np.linspace(12.6, 23, 400)
G1, G2 = np.meshgrid(g1, g2)
grid = np.c_[G1.ravel(), G2.ravel()]

fig, axes = new_figure(1, 4, height=3.1, width=10.0)
fig.subplots_adjust(wspace=0.36)
maps = [
    (t2, "a", "Depth-2 tree", f"{t2.get_n_leaves()} leaves, training acc. {t2.score(X, y):.2f}"),
    (tfull, "b", "Fully grown tree", f"{tfull.get_n_leaves()} leaves, training acc. {tfull.score(X, y):.2f}"),
    (forest, "c", "Random forest", f"300 trees, training acc. {forest.score(X, y):.2f}"),
]
for ax, (m, letter, title, desc) in zip(axes[:3], maps):
    Z = m.predict(grid).reshape(G1.shape)
    ax.contourf(G1, G2, Z, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap, alpha=0.22, antialiased=True)
    ax.contour(G1, G2, Z, levels=[0.5, 1.5], colors="black", linewidths=0.5)
    for k in range(3):
        ax.scatter(*X[y == k].T, s=5, color=cols[k], lw=0, alpha=0.9, label=species[k])
    ax.set_xlim(g1[0], g1[-1])
    ax.set_ylim(g2[0], g2[-1])
    ax.set_xlabel("bill length (mm)")
    panel(ax, letter, title, desc)
axes[0].set_ylabel("bill depth (mm)")
for ax in axes[1:3]:
    ax.set_yticklabels([])
for (xx, yy, k) in [(36.5, 22.4, 0), (50, 22.4, 1), (55, 13.3, 2)]:
    axes[0].text(xx, yy, species[k], color=cols[k], fontsize=8, ha="center", va="center", fontweight="bold")

d = axes[3]
d.plot(depths, tr, "-o", color=C["blue"], ms=3, label="tree, training")
d.plot(depths, te, "-o", color=C["red"], ms=3, label="tree, held out")
d.axhline(rf["test_score"].mean(), color="black", lw=1, ls="--")
d.text(12, rf["test_score"].mean() + 0.004, "forest, held out", ha="right", va="bottom", fontsize=8)
d.set_xlabel("maximum depth D")
d.set_ylabel("accuracy")
d.set_ylim(0.70, 1.01)
d.set_xticks([1, 4, 8, 12])
d.legend(loc="lower right", handlelength=1.5)
panel(d, "d", "Depth vs accuracy", "5-fold CV, 10 repeats")

save(fig, "decision-trees-penguins")
print("n", n, "best depth", best, "te", np.round(te, 3))
print("tr", np.round(tr, 3))
print("full tree test", full["test_score"].mean(), "rf test", rf["test_score"].mean(), "rf train", rf["train_score"].mean())
print("t2 leaves", t2.get_n_leaves(), t2.score(X, y), "full", tfull.get_n_leaves(), tfull.get_depth())
