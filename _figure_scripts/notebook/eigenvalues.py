"""Eigenvalues and Eigenvectors note: eigenvectors of real covariance matrices (Palmer penguins; wine)."""
import csv

from sklearn.datasets import load_wine

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["flipper_length_mm"] and r["body_mass_g"]]
P = np.array([[float(r["flipper_length_mm"]), float(r["body_mass_g"])] for r in rows])
Z = (P - P.mean(0)) / P.std(0)
n = len(Z)
S = np.cov(Z.T)
lam, Q = np.linalg.eigh(S)
lam, Q = lam[::-1], Q[:, ::-1]
if Q[0, 0] < 0:
    Q[:, 0] *= -1
if Q[1, 1] < 0:
    Q[:, 1] *= -1

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: data with the covariance's eigenvectors
a.scatter(Z[:, 0], Z[:, 1], s=7, color=GREY, alpha=0.45, lw=0)
t = np.linspace(0, 2 * np.pi, 300)
ell = (Q @ (np.sqrt(lam)[:, None] * np.stack([np.cos(t), np.sin(t)])))
a.plot(*(2 * ell), color=LIGHT, lw=0.9)
for i, col in enumerate([C["orange"], C["green"]]):
    v = 2 * np.sqrt(lam[i]) * Q[:, i]
    a.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, mutation_scale=10))
    a.annotate(f"v{'₁₂'[i]}, λ{'₁₂'[i]} = {lam[i]:.2f}", v, xytext=(-8, 6) if i == 0 else (-6, 2), textcoords="offset points",
               color=col, fontsize=8.5, ha="right")
a.set_aspect("equal", adjustable="datalim")
a.set_xlim(-3, 3)
a.set_ylim(-3, 3)
a.set_xlabel("flipper length (standardized)")
a.set_ylabel("body mass (standardized)")
panel(a, "a", "Eigenvectors of a covariance", f"{n} penguins; arrows 2√λ long")

# b: variance along a unit direction u(theta) is a weighted average of the eigenvalues
th = np.linspace(-90, 90, 361)
U = np.stack([np.cos(np.radians(th)), np.sin(np.radians(th))])
quad = np.einsum("ik,ij,jk->k", U, S, U)
b.plot(th, quad, color="black", lw=1.3, label="uᵀΣu")
ths = np.arange(-90, 91, 10)
Us = np.stack([np.cos(np.radians(ths)), np.sin(np.radians(ths))])
var_meas = (Z @ Us).var(0, ddof=1)
b.plot(ths, var_meas, "o", color=C["blue"], ms=4, label="variance of the projected data")
ang1 = np.degrees(np.arctan2(Q[1, 0], Q[0, 0]))
ang2 = np.degrees(np.arctan2(Q[1, 1], Q[0, 1]))
ang2 = ang2 - 180 if ang2 > 90 else ang2
b.axhline(lam[0], color=C["orange"], lw=0.9, ls="--")
b.axhline(lam[1], color=C["green"], lw=0.9, ls="--")
b.text(-88, lam[0] + 0.05, f"λ₁ = {lam[0]:.2f}", color=C["orange"], fontsize=8)
b.text(88, lam[1] + 0.05, f"λ₂ = {lam[1]:.2f}", color=C["green"], fontsize=8, ha="right")
b.set_xticks([-90, -45, 0, 45, 90])
b.set_xlabel("direction of u (degrees from the x axis)")
b.set_ylabel("variance along u")
b.set_ylim(0, 2.6)
b.set_yticks([0, 0.5, 1, 1.5, 2, 2.5])
b.legend(loc="upper left", handlelength=1.4, fontsize=7.5, ncol=1, borderaxespad=0.1)
panel(b, "b", "Between λ₂ and λ₁", "the quadratic form over all unit vectors u")

# c: power iteration on the 13x13 correlation matrix of the wine data
W = load_wine().data
R = np.corrcoef(W.T)
lw_, Vw = np.linalg.eigh(R)
lw_, Vw = lw_[::-1], Vw[:, ::-1]
x = np.ones(13) / np.sqrt(13)
errs = []
for k in range(26):
    errs.append(np.degrees(np.arccos(min(1.0, abs(x @ Vw[:, 0])))))
    x = R @ x
    x /= np.linalg.norm(x)
errs = np.array(errs)
kk = np.arange(26)
c.semilogy(kk, errs, "o", color=C["blue"], ms=4, label="angle to the top eigenvector")
ratio = lw_[1] / lw_[0]
c.semilogy(kk, errs[2] * ratio ** (kk - 2), color=GREY, lw=1, ls="--", label=f"slope (λ₂/λ₁)ᵗ = {ratio:.2f}ᵗ")
c.set_xlabel("multiplications by the matrix, t")
c.set_ylabel("angle (degrees)")
c.legend(loc="upper right", handlelength=1.6)
panel(c, "c", "Power iteration", "wine: 13 × 13 correlation matrix")

print("n", n, "lam", lam, "Q", Q, "trace", np.trace(S), "angles", ang1, ang2, "max meas", var_meas.max(), "wine eig", lw_[:4],
      "ratio", ratio, "errs", errs[[0, 1, 2, 5, 10, 20, 25]], "corr", S[0, 1])
save(fig, "eigenvalues-covariance")
