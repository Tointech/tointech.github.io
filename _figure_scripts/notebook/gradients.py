"""Partial Derivatives and Gradients note: the least-squares gradient on real data (Palmer penguins)."""
import csv

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["flipper_length_mm"] and r["body_mass_g"]]
F = np.array([[float(r["flipper_length_mm"]), float(r["bill_depth_mm"])] for r in rows])
y = np.array([float(r["body_mass_g"]) for r in rows]) / 1000  # kg
n = len(y)
Xraw = F - F.mean(0)  # centred, so no intercept is needed
yc = y - y.mean()
Xstd = Xraw / Xraw.std(0)


def loss(X, w):
    r = X @ w - yc
    return np.mean(r**2)


def grad(X, w):
    return 2 / n * X.T @ (X @ w - yc)


def gd(X, w0, eta, steps):
    path = [np.array(w0, float)]
    for _ in range(steps):
        path.append(path[-1] - eta * grad(X, path[-1]))
    return np.array(path)


fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: contours in raw units with gradient arrows and a gradient-descent path
Hr = 2 / n * Xraw.T @ Xraw
lr = np.linalg.eigvalsh(Hr)
wr = np.linalg.solve(Xraw.T @ Xraw, Xraw.T @ yc)
half = 0.16
g1 = np.linspace(wr[0] - 2 * half, wr[0] + 2 * half, 400)  # computed wider than shown
g2 = np.linspace(wr[1] - 2 * half, wr[1] + 2 * half, 400)
G1, G2 = np.meshgrid(g1, g2)
W = np.stack([G1.ravel(), G2.ravel()], 1)
Lg = np.mean((W @ Xraw.T - yc) ** 2, 1).reshape(G1.shape)
Lmin = loss(Xraw, wr)
levels = Lmin + np.array([0.05, 0.2, 0.6, 1.5, 3, 5])
a.contour(G1, G2, Lg, levels=levels, colors=LIGHT, linewidths=0.7)
for p in [(wr[0] + 0.05, wr[1] + 0.1), (wr[0] - 0.07, wr[1] - 0.05), (wr[0] + 0.03, wr[1] - 0.11),
          (wr[0] - 0.035, wr[1] + 0.03)]:
    gv = grad(Xraw, np.array(p))
    s = 0.035 / np.linalg.norm(gv)  # direction only: every arrow drawn the same length
    a.annotate("", xy=(p[0] + s * gv[0], p[1] + s * gv[1]), xytext=p,
               arrowprops=dict(arrowstyle="-|>", color=C["orange"], lw=1.1, mutation_scale=8))
    a.plot(*p, "o", color=C["orange"], ms=3)
eta_raw = 1.9 / lr.max()
w0 = np.array([wr[0] - 0.04, wr[1] + 0.14])
pr = gd(Xraw, w0, eta_raw, 40)
a.plot(pr[:, 0], pr[:, 1], "-", color=C["blue"], lw=0.9)
a.plot(pr[:, 0], pr[:, 1], "o", color=C["blue"], ms=2)
a.plot(*wr, "x", color="black", ms=6, mew=1.5)
a.set_xlim(wr[0] - half, wr[0] + half)
a.set_ylim(wr[1] - half, wr[1] + half)
a.set_aspect("equal", adjustable="datalim")
a.set_xlabel("w₁ (kg per mm of flipper)")
a.set_ylabel("w₂ (kg per mm of bill depth)")
panel(a, "a", "Raw units: a narrow valley", "orange: direction of ∇L; blue: 40 descent steps")

# b: directional derivative measured by finite differences vs |grad| cos(theta)
wp = np.array([wr[0] + 0.05, wr[1] + 0.1])
gv = grad(Xraw, wp)
ang = np.linspace(0, 2 * np.pi, 400)
th_g = np.arctan2(gv[1], gv[0])
b.plot(np.degrees(ang), np.linalg.norm(gv) * np.cos(ang), color="black", lw=1.2, label="‖∇L‖ cos θ")
angs = np.radians(np.arange(0, 360, 15))
eps = 1e-6
fd = []
for t in angs:
    u = np.array([np.cos(th_g + t), np.sin(th_g + t)])
    fd.append((loss(Xraw, wp + eps * u) - loss(Xraw, wp - eps * u)) / (2 * eps))
fd = np.array(fd)
b.plot(np.degrees(angs), fd, "o", color=C["orange"], ms=4, label="measured slope")
b.axhline(0, color=LIGHT, lw=0.7, zorder=0)
b.set_xticks([0, 90, 180, 270, 360])
b.set_xlabel("angle θ between u and ∇L (degrees)")
b.set_ylabel("slope of L along u (kg² per unit w)")
b.legend(loc="upper center", handlelength=1.4)
panel(b, "b", "Steepest along the gradient", "finite differences at the orange point (top arrow in a)")
print("grad at wp", gv, "norm", np.linalg.norm(gv), "max fd", fd.max(), "err", np.abs(fd - np.linalg.norm(gv) * np.cos(angs)).max())

# c: loss vs steps, raw vs standardized features
Hs = 2 / n * Xstd.T @ Xstd
ls_ = np.linalg.eigvalsh(Hs)
ws = np.linalg.solve(Xstd.T @ Xstd, Xstd.T @ yc)
steps = 300
ps = gd(Xstd, np.zeros(2), 2 / (ls_.max() + ls_.min()), steps)
pr2 = gd(Xraw, np.zeros(2), 2 / (lr.max() + lr.min()), steps)
Ls = np.array([loss(Xstd, w) for w in ps]) - loss(Xstd, ws)
Lr = np.array([loss(Xraw, w) for w in pr2]) - Lmin
c.semilogy(Lr, color=C["blue"], label=f"raw mm (κ = {lr.max() / lr.min():.0f})")
c.semilogy(Ls, color=C["green"], label=f"standardized (κ = {ls_.max() / ls_.min():.1f})")
c.set_ylim(1e-8, 2)
c.set_xlim(0, steps)
c.set_xlabel("gradient-descent step")
c.set_ylabel(r"$L - L_{\min}$ (kg²)")
c.legend(loc="upper right", handlelength=1.4)
panel(c, "c", "Rescaling the features", "loss above its minimum; best fixed η for each")


def first_below(Lc, tol):
    return int(np.argmax(Lc < tol)) if (Lc < tol).any() else None


print("n", n, "sd", Xraw.std(0), "corr", np.corrcoef(Xraw.T)[0, 1], "wr", wr, "Lmin", Lmin, "kappa raw", lr.max() / lr.min(),
      "kappa std", ls_.max() / ls_.min(), "eta raw", eta_raw, "steps<1e-6 raw", first_below(Lr, 1e-6), "rates", (lr.max()-lr.min())/(lr.max()+lr.min()), (ls_.max()-ls_.min())/(ls_.max()+ls_.min()), "wp", wp, "L after 40 a", loss(Xraw, pr[-1]) - Lmin, pr[-1],
      "std", first_below(Ls, 1e-6), "L0", Lr[0], Ls[0])
save(fig, "gradients-penguins")
