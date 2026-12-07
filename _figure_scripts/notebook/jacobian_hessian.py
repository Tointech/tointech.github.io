"""Jacobian, Hessian and Matrix Calculus note: Hessian eigenvalues of a real least-squares loss (wine data)
and gradient descent read in eigen-coordinates."""
from sklearn.datasets import load_wine

from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

wine = load_wine()
names = list(wine.feature_names)
j = names.index("alcohol")
y = wine.data[:, j]
Xraw = np.delete(wine.data, j, axis=1)
feat = [nm for i, nm in enumerate(names) if i != j]
n, d = Xraw.shape
yc = y - y.mean()
Xc = Xraw - Xraw.mean(0)
Xs = Xc / Xc.std(0)

H_raw = 2 / n * Xc.T @ Xc
H = 2 / n * Xs.T @ Xs
lam_raw = np.sort(np.linalg.eigvalsh(H_raw))[::-1]
lam, Q = np.linalg.eigh(H)
order = np.argsort(lam)[::-1]
lam, Q = lam[order], Q[:, order]
kappa = lam[0] / lam[-1]
w_star = np.linalg.solve(Xs.T @ Xs, Xs.T @ yc)


def loss(w):
    return np.mean((Xs @ w - yc) ** 2)


fig, (a, b, c) = new_figure(1, 3, height=3.3)

# a: the spectrum, raw units vs standardized
idx = np.arange(1, d + 1)
a.semilogy(idx, lam_raw, "o-", color=C["blue"], ms=4, lw=1, label="raw units (κ = %.1f·10⁷)" % (lam_raw[0] / lam_raw[-1] / 1e7))
a.semilogy(idx, lam, "o-", color=C["green"], ms=4, lw=1, label=f"standardized (κ = {kappa:.0f})")
a.set_xlabel("eigenvalue index i")
a.set_ylabel("eigenvalue λᵢ of H")
a.set_xticks([1, 4, 8, 12])
a.legend(loc="upper right", handlelength=1.4)
panel(a, "a", "Curvature in 12 directions", "H = (2/n) XᵀX for 178 wines")

# b: GD error in eigen-coordinates follows (1 - eta lambda_i)^t
eta = 2 / (lam[0] + lam[-1])
T = 60
w = np.zeros(d)
ys = []
losses = [loss(w)]
for t in range(T + 1):
    ys.append(Q.T @ (w - w_star))
    w = w - eta * 2 / n * Xs.T @ (Xs @ w - yc)
    losses.append(loss(w))
ys = np.array(ys)
tt = np.arange(T + 1)
for i, col, lab in [(0, C["red"], "λ₁ (largest)"), (5, C["orange"], "λ₆"), (d - 1, C["blue"], "λ₁₂ (smallest)")]:
    pred = ys[0, i] * (1 - eta * lam[i]) ** tt
    b.semilogy(tt[::3], np.abs(ys[::3, i]), "o", color=col, ms=3, mfc="white", mew=0.9)
    b.semilogy(tt, np.abs(pred), color=col, lw=1.1, label=f"{lab}: factor {1 - eta * lam[i]:+.2f}".replace("-", "−"))
b.set_xlabel("gradient-descent step t")
b.set_ylabel("|error along eigenvector i|")
b.set_ylim(1e-10, 2)
b.legend(loc="lower left", handlelength=1, borderaxespad=0.1)
panel(b, "b", "One factor per direction", "circles: measured every 3rd step; lines: (1 − ηλᵢ)ᵗ")

# c: loss: gradient descent vs Newton
L_star = loss(w_star)
gap = np.array(losses[: T + 1]) - L_star
c.semilogy(tt, gap, "-", color=C["green"], lw=1.4, label="gradient descent, best fixed η")
rate = (kappa - 1) / (kappa + 1)
c.semilogy(tt, gap[0] * rate ** (2 * tt), "--", color=GREY, lw=1, label="worst case ((κ − 1)/(κ + 1))²ᵗ")
w_newton = np.zeros(d) - np.linalg.solve(H, 2 / n * Xs.T @ (Xs @ np.zeros(d) - yc))
gap_newton = max(loss(w_newton) - L_star, 1e-17)
c.plot(0, gap[0], "o", color="black", ms=4)
c.annotate("Newton's method: exact\nminimum after 1 step", xy=(1, 2e-6), xytext=(5, 3e-5), fontsize=8,
           arrowprops=dict(arrowstyle="-|>", color=C["purple"], lw=1.1, mutation_scale=8), color=C["purple"])
c.set_ylim(2e-6, 2)
c.set_xlabel("step")
c.set_ylabel("L − L* (squared % alcohol)")
c.legend(loc="upper right", handlelength=1.6)
panel(c, "c", "Gradient descent vs Newton", "loss above its minimum")

print("n,d", n, d, "lam_raw", lam_raw[0], lam_raw[-1], lam_raw[0] / lam_raw[-1], "lam", lam.round(3), "kappa", kappa,
      "eta", eta, "factors", 1 - eta * lam[[0, 5, d - 1]], "gap0", gap[0], "gap60", gap[T], "newton gap", loss(w_newton) - L_star,
      "steps to 1% gap", int(np.argmax(gap < 0.01 * gap[0])), "rate", rate, "Lstar", L_star, "R2", 1 - L_star / np.var(yc))
save(fig, "jacobian-hessian-wine-curvature")
