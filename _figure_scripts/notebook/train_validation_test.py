"""Train, Validation and Test Sets note: held-out noise, the winner's curse (digits) and selection leakage (simulated)."""
import warnings

from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

warnings.filterwarnings("ignore")
X, y = load_digits(return_X_y=True)
idx = np.random.default_rng(0).permutation(len(X))
tr, ho = idx[:500], idx[500:]
N = len(ho)

# 40 candidate models: logistic regression on 40 random sets of 20 pixels, trained once on the same 500 digits
M = 40
correct = []
for m in range(M):
    f = np.random.default_rng(m).choice(64, 20, replace=False)
    clf = LogisticRegression(max_iter=3000).fit(X[tr][:, f], y[tr])
    correct.append(clf.predict(X[ho][:, f]) == y[ho])
correct = np.array(correct, float)  # M x N: is candidate m right on held-out digit i
true_acc = correct.mean(1)

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: spread of one model's held-out accuracy against the size of the held-out set
best = np.argmax(true_acc)
p = true_acc[best]
sizes = np.array([25, 50, 100, 200, 400, 800])
rng = np.random.default_rng(1)
sd_meas = []
for n in sizes:
    accs = [correct[best, rng.choice(N, n, replace=False)].mean() for _ in range(4000)]
    sd_meas.append(np.std(accs))
sd_meas = np.array(sd_meas)
g = np.linspace(20, 900, 200)
a.plot(g, np.sqrt(p * (1 - p) / g) * np.sqrt((N - g) / (N - 1)), color="black", lw=1.1, label="√(p(1−p)/n), finite pool")
a.plot(g, np.sqrt(p * (1 - p) / g), color=LIGHT, lw=1.1, ls="--", label="√(p(1−p)/n)")
a.plot(sizes, sd_meas, "o", color=C["blue"], ms=4.5, label="measured, 4,000 draws")
a.set_xscale("log")
a.set_xticks([25, 50, 100, 200, 400, 800], ["25", "50", "100", "200", "400", "800"])
a.set_xlabel("held-out examples n")
a.set_ylabel("s.d. of measured accuracy")
a.legend(loc="upper right")
panel(a, "a", "Held-out noise", f"one model, true accuracy {p:.3f} on {N:,} digits")

# b: winner's curse: validation accuracy of the selected model minus its accuracy on the rest
Ms = [1, 2, 3, 5, 10, 20, 40]
res = {}
for nv, col in [(100, C["orange"]), (400, C["blue"])]:
    opt = []
    for Mk in Ms:
        o = []
        for s in range(1000):
            r = np.random.default_rng(s)
            perm = r.permutation(N)
            v, t = perm[:nv], perm[nv:]
            cand = r.choice(M, Mk, replace=False)
            va = correct[cand][:, v].mean(1)
            w = cand[np.argmax(va)]
            o.append(va.max() - correct[w, t].mean())
        opt.append(100 * np.mean(o))
    res[nv] = opt
    b.plot(Ms, opt, "-o", color=col, ms=3.5, label=f"validation set of {nv}")
b.axhline(0, color=LIGHT, lw=0.8)
b.set_xscale("log")
b.set_xticks(Ms, [str(m) for m in Ms])
b.set_xlabel("number of candidate models")
b.set_ylabel("winner's optimism (accuracy points)")
b.legend(loc="upper left")
panel(b, "b", "The winner's curse", f"{M} real classifiers; mean over 1,000 splits")

# c: leakage: feature selection on all the data vs inside the CV loop, labels are pure noise (simulated)
n, d, keep, R = 50, 10_000, 100, 200
out_acc, in_acc = [], []
for rep in range(R):
    r = np.random.default_rng(1000 + rep)
    Z = r.standard_normal((n, d))
    lab = r.permutation(np.r_[np.zeros(n // 2), np.ones(n // 2)]).astype(int)

    def top(Zs, ls):
        zc = (Zs - Zs.mean(0)) / Zs.std(0)
        corr = np.abs(zc.T @ (ls - ls.mean())) / len(ls)
        return np.argsort(-corr)[:keep]

    f_all = top(Z, lab)
    acc_out, acc_in = [], []
    for trn, tst in StratifiedKFold(5, shuffle=True, random_state=rep).split(Z, lab):
        m1 = LogisticRegression(max_iter=2000).fit(Z[trn][:, f_all], lab[trn])
        acc_out.append((m1.predict(Z[tst][:, f_all]) == lab[tst]).mean())
        f_in = top(Z[trn], lab[trn])
        m2 = LogisticRegression(max_iter=2000).fit(Z[trn][:, f_in], lab[trn])
        acc_in.append((m2.predict(Z[tst][:, f_in]) == lab[tst]).mean())
    out_acc.append(np.mean(acc_out))
    in_acc.append(np.mean(acc_in))
out_acc, in_acc = np.array(out_acc), np.array(in_acc)
bins = np.arange(0.19, 1.04, 0.04)
c.hist(in_acc, bins=bins, color=C["blue"], alpha=0.7, lw=0, label=f"selection inside CV: mean {in_acc.mean():.2f}")
c.hist(out_acc, bins=bins, color=C["red"], alpha=0.7, lw=0, label=f"selection on all data: mean {out_acc.mean():.2f}")
c.axvline(0.5, ymax=0.6, color="black", lw=0.8, ls="--")
c.text(0.5, 0.61, "chance", transform=c.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
c.set_xlabel("5-fold CV accuracy")
c.set_ylabel("number of datasets")
c.set_ylim(0, c.get_ylim()[1] * 1.35)
c.legend(loc="upper left", fontsize=7.5)
panel(c, "c", "Leakage", f"{n} samples, {d:,} noise features, keep {keep}")

save(fig, "train-validation-test-holdout")
print("held-out N", N, "candidate acc range", true_acc.min(), true_acc.max(), "best", p)
print("sd measured", dict(zip(sizes.tolist(), sd_meas.round(4))), "formula", np.sqrt(p * (1 - p) / sizes).round(4))
for nv, o in res.items():
    print("val", nv, dict(zip(Ms, np.round(o, 2))))
print("leak: out", out_acc.mean(), out_acc.min(), "in", in_acc.mean(), in_acc.std(), "R", R)
