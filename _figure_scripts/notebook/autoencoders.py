"""Autoencoders and VAEs note: the 2-D code space of a plain autoencoder and of a VAE, and what random codes decode to.

Both models are the same numpy MLP (64-128-64-2 encoder, 2-64-128-64 decoder, tanh, sigmoid output) trained with Adam
on scikit-learn's 1797 digits (8 x 8 pixels in [0, 1]). The VAE's encoder also outputs log-variances and its loss is
the negative ELBO with a Gaussian decoder of variance s^2 = 0.05. A sample is called "far" when its distance to the
nearest real digit is larger than that of 99% of the same model's reconstructions. About 10 s of CPU time per seed.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import matplotlib.patheffects as pe  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402

from nbstyle import C, GREY, np, panel, plt, save  # noqa: E402

X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
N, D = X.shape
K, H = 2, (128, 64)


def init(sizes, r):
    return [(r.normal(0, np.sqrt(1 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32))
            for a, b in zip(sizes[:-1], sizes[1:])]


def forward(net, h, sigmoid=False):
    hs = [h]
    for i, (W, b) in enumerate(net):
        a = h @ W + b
        h = np.tanh(a) if i < len(net) - 1 else (1 / (1 + np.exp(-a)) if sigmoid else a)
        hs.append(h)
    return hs


def backward(net, hs, g, sigmoid=False):
    grads = []
    for i in range(len(net) - 1, -1, -1):
        h = hs[i + 1]
        ga = g * (1 - h * h) if i < len(net) - 1 else (g * h * (1 - h) if sigmoid else g)
        grads = [hs[i].T @ ga, ga.sum(0)] + grads
        g = ga @ net[i][0].T
    return grads, g


def train(s2, seed, epochs=400, batch=256, lr=4e-3):
    """s2 = None: plain autoencoder (squared error). Otherwise a VAE with decoder variance s2."""
    vae = s2 is not None
    r = np.random.default_rng(seed)
    enc = init([D, *H, 2 * K if vae else K], r)
    dec = init([K, *H[::-1], D], r)
    P = [p for layer in enc + dec for p in layer]
    m, v = [0 * p for p in P], [0 * p for p in P]
    steps, t = epochs * -(-N // batch), 0
    for _ in range(epochs):
        order = r.permutation(N)
        for i in range(0, N, batch):
            x = X[order[i:i + batch]]
            n = len(x)
            he = forward(enc, x)
            mu, logvar = he[-1][:, :K], he[-1][:, K:]
            if vae:
                sd = np.exp(0.5 * logvar)
                eps = r.normal(size=mu.shape).astype(np.float32)
                z = mu + sd * eps
            else:
                z = mu
            hd = forward(dec, z, True)
            gd, gz = backward(dec, hd, (hd[-1] - x) / n / (s2 if vae else 1), True)
            ge, _ = backward(enc, he, np.hstack([gz + mu / n, 0.5 * (gz * eps * sd + (sd * sd - 1) / n)]) if vae else gz)
            a = lr * 0.5 * (1 + np.cos(np.pi * t / steps))
            t += 1
            for j, (p, g) in enumerate(zip(P, ge + gd)):
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                p -= (a * (m[j] / (1 - 0.9**t)) / (np.sqrt(v[j] / (1 - 0.999**t)) + 1e-8)).astype(np.float32)
    return dec, forward(enc, X)[-1][:, :K]


def decode(dec, z):
    return forward(dec, z.astype(np.float32), True)[-1]


def to_nearest_digit(A):
    return np.sqrt(((A[:, None] - X[None]) ** 2).sum(2).min(1))


clf = MLPClassifier((128,), alpha=1e-3, max_iter=400, random_state=0).fit(X, y)  # only names the digits in the printout
noise = np.random.default_rng(1).normal(size=(1000, K))
res = {}
for seed in range(4):
    for name, s2 in (("autoencoder", None), ("VAE", 0.05)):
        dec, mu = train(s2, seed)
        rec = decode(dec, mu)
        limit = np.quantile(to_nearest_digit(rec), 0.99)
        out = decode(dec, noise)
        far = to_nearest_digit(out) > limit
        share = np.bincount(clf.predict(out), minlength=10) / len(out)
        res[name, seed] = (mu, out, far)
        print(f"seed {seed} {name:12s} mse/pixel {np.mean((rec - X) ** 2):.4f}  code mean {mu.mean(0).round(1)} sd "
              f"{mu.std(0).round(1)}  far {far.mean():.3f}  digits with >= 2% of samples {np.sum(share >= 0.02)}  "
              f"largest share {share.max():.2f}")

COL = [C["blue"], C["orange"], C["green"], C["red"], C["purple"], C["sky"], "#8c6d31", GREY, "#7b3294", "#1a1a1a"]
fig = plt.figure(figsize=(10, 3.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.18], wspace=0.24, top=0.82)
th = np.linspace(0, 2 * np.pi, 200)
for i, (letter, name, title) in enumerate([("a", "autoencoder", "Autoencoder codes"), ("b", "VAE", "VAE codes (means)")]):
    ax = fig.add_subplot(gs[i])
    mu = res[name, 0][0]
    for d in range(10):
        q = mu[y == d]
        ax.scatter(q[:, 0], q[:, 1], s=3.5, color=COL[d], lw=0, alpha=0.8)
    for d in range(10):  # label each digit where its own codes are densest
        q = mu[y == d]
        w = 0.25 * mu.std()
        k = np.exp(-((q[:, None] - q[None]) ** 2).sum(2) / (2 * w * w)).sum(1).argmax()
        ax.text(*q[k], str(d), fontsize=11, fontweight="bold", color=COL[d], ha="center", va="center",
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    for rad in (1, 2):
        ax.plot(rad * np.cos(th), rad * np.sin(th), color="black", lw=1.0, ls="--")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("code $z_1$")
    ax.set_ylabel("code $z_2$", labelpad=1)
    panel(ax, letter, title, "dashed: 1 and 2 s.d. of N(0, I)")

ax = fig.add_subplot(gs[2])
rows, cols, gap = 3, 8, 2
top = 0
for name in ("autoencoder", "VAE"):
    _, out, far = res[name, 0]
    ax.text(0, top + 4, name, fontsize=9, va="center")
    top += 9
    for j in range(rows * cols):
        x0, y0 = (j % cols) * (8 + gap), top + (j // cols) * (8 + gap)
        ax.imshow(out[j].reshape(8, 8), cmap="gray_r", vmin=0, vmax=1, extent=(x0, x0 + 8, y0 + 8, y0), interpolation="nearest")
        ax.add_patch(plt.Rectangle((x0, y0), 8, 8, fill=False, lw=1.6 if far[j] else 0.4, ec=C["red"] if far[j] else "#bbbbbb"))
    top += rows * (8 + gap) + 1
box = ax.get_position()
ax.set_aspect("auto")  # the limits below make the pixels square, so the panel title lines up with a and b
ax.set_ylim(top, -1)
ax.set_xlim(-1, -1 + (top + 1) * (box.width * fig.get_figwidth()) / (box.height * fig.get_figheight()))
ax.axis("off")
panel(ax, "c", "Decoding z ~ N(0, I)", "same 24 codes; thick frame: far from any digit")

save(fig, "autoencoders-latent-space")
for name in ("autoencoder", "VAE"):
    f = [res[name, s][2].mean() for s in range(4)]
    print(name, "far over 4 seeds", np.round(f, 3), "shown:", int(res[name, 0][2][:24].sum()), "of 24")
