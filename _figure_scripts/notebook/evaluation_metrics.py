"""Evaluation Metrics note: ROC, precision-recall and calibration of two real classifiers ("is this digit an 8?")."""
import warnings

from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

warnings.filterwarnings("ignore")
X, digit = load_digits(return_X_y=True)
y = (digit == 8).astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)
models = {
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
    "random forest": RandomForestClassifier(n_estimators=200, random_state=0),
}
probs = {k: m.fit(Xtr, ytr).predict_proba(Xte)[:, 1] for k, m in models.items()}
cols = {"logistic regression": C["blue"], "random forest": C["orange"]}
short = {"logistic regression": "logistic", "random forest": "forest"}
pi_test = yte.mean()

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: ROC curves
a.plot([0, 1], [0, 1], color=LIGHT, lw=1, ls="--")
aucs = {}
for k, p in probs.items():
    fpr, tpr, _ = roc_curve(yte, p)
    aucs[k] = auc(fpr, tpr)
    a.plot(fpr, tpr, color=cols[k], lw=1.4, label=f"{short[k]}: AUC {aucs[k]:.3f}")
p = probs["logistic regression"]
flag = p >= 0.5
tp, fp = (flag & (yte == 1)).sum(), (flag & (yte == 0)).sum()
fn, tn = (~flag & (yte == 1)).sum(), (~flag & (yte == 0)).sum()
tpr05, fpr05 = tp / (tp + fn), fp / (fp + tn)
a.plot(fpr05, tpr05, "o", color="black", ms=4.5, zorder=4)
a.annotate("t = 0.5", (fpr05, tpr05), xytext=(10, -10), textcoords="offset points", fontsize=8)
a.set_xlabel("false-positive rate")
a.set_ylabel("true-positive rate (recall)")
a.set_xlim(-0.01, 1)
a.set_ylim(0, 1.01)
a.legend(loc="lower right")
panel(a, "a", "ROC", f"{len(yte)} test digits, {yte.sum()} of them 8s")


# b: precision-recall for logistic regression at the test prevalence and at 1 % (Bayes' rule on TPR, FPR)
def pr_at(prev, p):
    order = np.argsort(-p)
    ys = yte[order]
    tpr = np.cumsum(ys) / ys.sum()
    fpr = np.cumsum(1 - ys) / (1 - ys).sum()
    prec = tpr * prev / (tpr * prev + fpr * (1 - prev))
    ap = np.sum(np.diff(np.r_[0, tpr]) * prec)  # step-wise average precision
    return tpr, prec, ap


aps = {}
for prev, ls, col in [(pi_test, "-", C["blue"]), (0.01, "-", C["sky"])]:
    rec, prec, ap = pr_at(prev, p)
    aps[prev] = ap
    b.plot(rec, prec, color=col, lw=1.4, label=f"{prev:.1%} positive: AP {ap:.2f}")
    b.axhline(prev, color=col, lw=0.8, ls=":")
prec05 = tp / (tp + fp)
prec05_1 = tpr05 * 0.01 / (tpr05 * 0.01 + fpr05 * 0.99)
b.plot([tpr05, tpr05], [prec05, prec05_1], "o", color="black", ms=4.5, zorder=4)
b.annotate(f"t = 0.5:\nprecision {prec05:.2f}", (tpr05, prec05), xytext=(7, 4), textcoords="offset points", ha="left", va="bottom", fontsize=8)
b.annotate(f"{prec05_1:.2f} at 1%", (tpr05, prec05_1), xytext=(-8, 3), textcoords="offset points", ha="right", va="bottom", fontsize=8)
b.set_xlabel("recall")
b.set_ylabel("precision")
b.set_ylim(0, 1.3)
b.set_yticks(np.arange(0, 1.01, 0.2))
b.spines["left"].set_bounds(0, 1)
b.set_xlim(0, 1.01)
b.legend(loc="upper right", borderaxespad=0.1)
panel(b, "b", "Precision-recall", "logistic regression; dotted: a random scorer")


# c: reliability diagrams
def reliability(p, nb=10):
    edges = np.linspace(0, 1, nb + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, nb - 1)
    conf, acc, cnt = [], [], []
    for k in range(nb):
        s = idx == k
        if s.sum():
            conf.append(p[s].mean())
            acc.append(yte[s].mean())
            cnt.append(s.sum())
    conf, acc, cnt = map(np.array, (conf, acc, cnt))
    return conf, acc, cnt, np.sum(cnt / len(p) * np.abs(acc - conf))


c.plot([0, 1], [0, 1], color=LIGHT, lw=1, ls="--")
eces = {}
for k, pk in probs.items():
    conf, acc, cnt, ece = reliability(pk)
    eces[k] = ece
    c.plot(conf, acc, "-o", color=cols[k], ms=3.5, lw=1.2,
           label=f"{short[k]}: ECE {ece:.3f}")
c.set_xlabel("predicted probability of 8 (bin mean)")
c.set_ylabel("observed fraction of 8s")
c.set_xlim(0, 1)
c.set_ylim(0, 1.01)
c.legend(loc="lower right")
panel(c, "c", "Calibration", "ten probability bins; diagonal = calibrated")

save(fig, "evaluation-metrics-digits")
print("test n", len(yte), "pos", yte.sum(), "prev", pi_test)
print("AUC", aucs, "AP(test prev, 1%)", aps)
print("t=0.5 LR: TP FP FN TN", tp, fp, fn, tn, "TPR", tpr05, "FPR", fpr05, "prec", prec05, "prec at 1%", prec05_1,
      "acc", (tp + tn) / len(yte))
print("ECE", eces)
pr = probs["random forest"]
print("RF acc", ((pr >= 0.5) == yte).mean())
for k, pk in probs.items():
    print(k, reliability(pk)[:3])
