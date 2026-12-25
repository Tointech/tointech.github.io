"""Cross-Entropy and KL Divergence note: a softmax classifier's cross-entropy on digits, and forward vs reverse KL
fits of one Gaussian to a two-mode real distribution (iris petal lengths)."""
from scipy.optimize import minimize
from sklearn.datasets import load_digits, load_iris

from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

# ---------- softmax regression on digits ----------
dg = load_digits()
X = dg.data / 16.0
y = dg.target
rng = np.random.default_rng(0)
perm = rng.permutation(len(y))
tr, te = perm[:300], perm[300:]
Xtr, ytr, Xte, yte = np.c_[np.ones(300), X[tr]], y[tr], np.c_[np.ones(len(te)), X[te]], y[te]
K = 10


def probs(W, A):
    z = A @ W
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ce(W, A, t):
    P = probs(W, A)
    return -np.mean(np.log(P[np.arange(len(t)), t])), np.mean(P.argmax(1) == t)


W = np.zeros((65, K))
Y = np.eye(K)[ytr]
lr = 0.5
steps = 20000
rec = sorted(set(np.unique(np.geomspace(1, steps, 60).astype(int))) | {0})
hist = []
for s in range(steps + 1):
    if s in rec:
        hist.append((s, *ce(W, Xtr, ytr), *ce(W, Xte, yte)))
    W -= lr * Xtr.T @ (probs(W, Xtr) - Y) / len(ytr)
hist = np.array(hist)
best = int(np.argmin(hist[:, 3]))
# re-run to the best-test-loss step to show per-example losses there
W = np.zeros((65, K))
for s in range(int(hist[best, 0])):
    W -= lr * Xtr.T @ (probs(W, Xtr) - Y) / len(ytr)
Pte = probs(W, Xte)
qy = Pte[np.arange(len(yte)), yte]
loss_i = -np.log(qy)
wrong = Pte.argmax(1) != yte

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: per-example loss -ln q(y): a few confident mistakes carry most of it
bins = np.geomspace(1e-4, 20, 36)  # losses below 1e-4 are counted in the first bin
a.hist([np.maximum(loss_i[~wrong], 1.01e-4), loss_i[wrong]], bins=bins, stacked=True, color=[C["blue"], C["red"]],
       label=[f"correct ({(~wrong).sum()})", f"wrong ({wrong.sum()})"], lw=0)
a.set_xscale("log")
a.axvline(np.log(10), ymax=0.72, color=GREY, lw=0.8, ls="--")
a.text(np.log(10) * 1.2, 0.62, "ln 10:\nuniform\nguess", color=GREY, fontsize=8, va="top", transform=a.get_xaxis_transform())
a.set_xlabel("loss of one test digit, −ln q(y) (nats)")
a.set_ylabel("number of test digits")
a.legend(loc="upper right", borderaxespad=0.1)
panel(a, "a", "Each test digit's loss", f"softmax regression; {len(yte)} held-out digits")
share_wrong = loss_i[wrong].sum() / loss_i.sum()

# b: loss keeps changing while the error rate does not
st = np.maximum(hist[:, 0], 0.7)
b.semilogx(st, hist[:, 1], color=C["blue"], lw=1.3, label="train cross-entropy")
b.semilogx(st, hist[:, 3], color=C["red"], lw=1.3, label="test cross-entropy")
b.semilogx(st, 1 - hist[:, 4], color=C["green"], lw=1.3, ls="--", label="test error rate")
b.plot(st[best], hist[best, 3], "o", color=C["red"], ms=4)
b.set_xlabel("gradient-descent step")
b.set_ylabel("nats, or fraction misclassified")
b.set_ylim(0, 2.45)
b.set_xlim(0.7, steps)
b.legend(loc="upper right", handlelength=1.6)
panel(b, "b", "Loss is not accuracy", "trained on 300 digits, no regularization")

# ---------- forward vs reverse KL on iris petal lengths ----------
f = load_iris().data[:, 2]  # petal length (cm), 150 flowers: setosa short, the other two species long
grid = np.linspace(-8, 16, 4801)  # wide enough for the tails of every fit
dx = grid[1] - grid[0]
bw = 0.5 * 1.06 * f.std() * len(f) ** -0.2  # Gaussian KDE (half Silverman's bandwidth) as the target density p
p = np.exp(-0.5 * ((grid[:, None] - f[None]) / bw) ** 2).sum(1)
p /= p.sum() * dx


def gauss(m, s):
    return np.exp(-0.5 * ((grid - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def kl(a_, b_):
    m = a_ > 1e-300
    return np.sum(a_[m] * np.log(a_[m] / np.maximum(b_[m], 1e-300))) * dx


def fit(loss):
    """Mean and sd of the Gaussian with the smallest loss: a coarse grid, then a local search from its best point."""
    start = min(((m, s) for m in np.linspace(0.5, 7.5, 71) for s in np.linspace(0.05, 3, 60)), key=lambda v: loss(*v))
    return minimize(lambda v: loss(*v), start, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-10}).x


mf, sf = fit(lambda m, s: kl(p, gauss(m, s)))
mr, sr = fit(lambda m, s: kl(gauss(m, s), p))

c.hist(f, bins=np.arange(0.8, 7.2, 0.2), density=True, color=LIGHT, lw=0, label="data")
c.plot(grid, gauss(mf, sf), color=C["blue"], lw=1.5, label="min KL(p ‖ q)")
c.plot(grid, gauss(mr, sr), color=C["orange"], lw=1.5, label="min KL(q ‖ p)")
c.set_xlim(0, 8)
c.set_xlabel("petal length (cm)")
c.set_ylabel("density")
c.legend(loc="upper right", handlelength=1.4)
panel(c, "c", "Forward vs reverse KL", f"one Gaussian q fitted to {len(f)} iris flowers")

print("acc best", hist[best], "share loss wrong", share_wrong, "n wrong", wrong.sum(), "max loss", loss_i.max(),
      "final", hist[-1], "init", hist[0], "argbest step", hist[best, 0])
print("fwd", mf, sf, "mean/sd", f.mean(), f.std(), "KLf", kl(p, gauss(mf, sf)), "rev", mr, sr, kl(gauss(mr, sr), p), "bw", bw,
      "mass of q_fwd in gap 2-3cm", (gauss(mf, sf) * ((grid > 2) & (grid < 3))).sum() * dx, "data in gap", ((f > 2) & (f < 3)).sum(),
      "fwd of rev fit", kl(p, gauss(mr, sr)), "rev of fwd fit", kl(gauss(mf, sf), p))
save(fig, "cross-entropy-digits-iris")
