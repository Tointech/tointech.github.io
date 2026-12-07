"""Stochastic Gradient Descent note: mini-batch gradient noise and the noise ball, measured on real data.

Softmax (multinomial logistic) regression on scikit-learn's handwritten digits (1797 images, 8x8 pixels),
pixels scaled to [0, 1], plus a bias, with an L2 penalty lam/2 |W|^2. Everything runs on the CPU with numpy.
"""
from scipy.optimize import minimize
from sklearn.datasets import load_digits

from nbstyle import C, GREY, new_figure, np, panel, save

d = load_digits()
X = np.c_[d.data / 16.0, np.ones(len(d.target))]
Y = np.eye(10)[d.target]
N, D = X.shape
K = 10
lam = 0.01


def probs(W, Xb):
    Z = Xb @ W
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def loss(W):
    Z = X @ W
    Z -= Z.max(1, keepdims=True)
    lse = np.log(np.exp(Z).sum(1))
    return np.mean(lse - (Z * Y).sum(1)) + 0.5 * lam * np.sum(W * W)


def grad(W, idx=None):
    Xb, Yb = (X, Y) if idx is None else (X[idx], Y[idx])
    return Xb.T @ (probs(W, Xb) - Yb) / len(Xb) + lam * W


res = minimize(lambda w: loss(w.reshape(D, K)), np.zeros(D * K), jac=lambda w: grad(w.reshape(D, K)).ravel(),
               method="L-BFGS-B", options=dict(maxiter=5000, gtol=1e-12, ftol=1e-16))
W_star = res.x.reshape(D, K)
L_star = loss(W_star)

# per-example gradients at W*, their spread sigma^2 (total variance over all coordinates)
G = np.einsum("nd,nk->ndk", X, probs(W_star, X) - Y)  # N x D x K, penalty term is the same for all
gbar = G.mean(0)
sigma2 = np.mean(np.sum((G - gbar) ** 2, axis=(1, 2)))

rng = np.random.default_rng(0)

# a: measured Var[g_hat] against b at W*, with and without replacement
bs = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1797])
var_with, var_wo = [], []
for b in bs:
    vw, vo = [], []
    for _ in range(400):
        iw = rng.integers(0, N, b)
        io = rng.permutation(N)[:b]
        vw.append(np.sum((G[iw].mean(0) - gbar) ** 2))
        vo.append(np.sum((G[io].mean(0) - gbar) ** 2))
    var_with.append(np.mean(vw))
    var_wo.append(np.mean(vo))
var_with, var_wo = np.array(var_with), np.array(var_wo)


# b: training curves from W = 0, same eta, different batch sizes, against epochs
def train(b, eta, epochs, W0=None, record_every=None, seed=1):
    r = np.random.default_rng(seed)
    W = np.zeros((D, K)) if W0 is None else W0.copy()
    steps = int(epochs * N / b)
    record_every = record_every or max(1, steps // 400)
    xs, ls = [0.0], [loss(W) - L_star]
    tail = []
    for t in range(1, steps + 1):
        idx = r.integers(0, N, b)
        W -= eta * grad(W, idx)
        if t % record_every == 0:
            xs.append(t * b / N)
            ls.append(loss(W) - L_star)
            if t > steps // 2:
                tail.append(ls[-1])
    return np.array(xs), np.array(ls), np.mean(tail) if tail else np.nan


ETA_B = 0.2
curves = {}
for b in [1, 16, N]:
    curves[b] = train(b, ETA_B, 30)

# c: stationary excess loss against eta / b, starting at W*; long runs so the noise ball fills in
combos = [(eta, b) for eta in (0.05, 0.1, 0.2, 0.4) for b in (1, 4, 16, 64)]
stat = []
for eta, b in combos:
    steps_needed = 60000
    _, ls, tail = train(b, eta, steps_needed * b / N, W0=W_star, record_every=50, seed=2)
    stat.append(tail)
stat = np.array(stat)
ratio = np.array([e / b for e, b in combos])

fig, (a, bb, c) = new_figure(1, 3, height=3.3)

a.loglog(bs, var_with, "o", color=C["blue"], ms=4, label="with replacement")
a.loglog(bs, var_wo, "s", color=C["orange"], ms=3.5, mfc="none", mew=1, label="without replacement")
bline = np.geomspace(1, N, 200)
a.loglog(bline, sigma2 / bline, color="black", lw=1, label="σ²/b")
a.loglog(bline[:-1], sigma2 / bline[:-1] * (N - bline[:-1]) / (N - 1), color=GREY, lw=1, ls="--",
         label="σ²/b · (N − b)/(N − 1)")
a.set_xlabel("batch size b")
a.set_ylabel("E |ĝ − ∇L|²")
a.set_ylim(1e-4, sigma2 * 3)
a.legend(loc="lower left", fontsize=7.5, handlelength=1.6, title="measured at W*:", title_fontsize=7.5, alignment="left")
panel(a, "a", "Gradient noise", f"at the optimum; σ² = {sigma2:.2f}, N = {N}")

for b, col, lab in [(1, C["orange"], "b = 1"), (16, C["green"], "b = 16"), (N, C["blue"], f"full batch, b = {N}")]:
    xs, ls, _ = curves[b]
    bb.semilogy(xs, ls, color=col, lw=1.0 if b == 1 else 1.4, label=lab)
bb.set_xlabel("epochs (examples seen / N)")
bb.set_ylabel("L(W) − L*")
bb.text(30, 1.0, f"full batch (b = {N})", color=C["blue"], ha="right", va="bottom", fontsize=8)
bb.text(30, 0.062, "b = 1", color=C["orange"], ha="right", va="top", fontsize=8)
bb.text(30, 2.2e-3, "b = 16", color=C["green"], ha="right", va="bottom", fontsize=8)
bb.set_ylim(1.5e-3, 3)
panel(bb, "b", f"Same η = {ETA_B}, three batch sizes", "training loss gap from W = 0")

cols = {1: C["orange"], 4: C["purple"], 16: C["green"], 64: C["blue"]}
for (eta, b), s in zip(combos, stat):
    c.loglog(eta / b, s, "o", color=cols[b], ms=4.5, mew=1)
for b in cols:
    c.plot([], [], "o", color=cols[b], ms=4.5, label=f"b = {b}")
rr = np.geomspace(ratio.min() * 0.7, ratio.max() * 1.4, 50)
c.loglog(rr, sigma2 * rr / 4, color="black", lw=1, label="ησ²/(4b)")
c.set_xlabel("η / b")
c.set_ylabel("stationary L(W) − L*")
c.legend(loc="upper left", fontsize=7.5)
panel(c, "c", "The noise ball", "16 runs with η from 0.05 to 0.4, started at W*")

save(fig, "stochastic-gradient-descent-digits")
print("N", N, "L*", L_star, "sigma2", sigma2, "lbfgs grad norm", np.linalg.norm(grad(W_star)))
print("var_with/(sigma2/b)", np.round(var_with / (sigma2 / bs), 3))
print("var_wo/(theory)", np.round(var_wo[:-1] / (sigma2 / bs[:-1] * (N - bs[:-1]) / (N - 1)), 3), "full", var_wo[-1])
for b in curves:
    xs, ls, tail = curves[b]
    print("curve b", b, "gap@1ep", ls[np.argmin(abs(xs - 1))], "gap@5ep", ls[np.argmin(abs(xs - 5))], "final", ls[-1], "tail mean", tail)
for (eta, b), s in zip(combos, stat):
    print(f"eta {eta} b {b} ratio {eta / b:.4f} stat {s:.5f} predicted {sigma2 * eta / b / 4:.5f} ratio {s / (sigma2 * eta / b / 4):.2f}")
