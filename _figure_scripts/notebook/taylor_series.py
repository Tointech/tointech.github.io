"""Taylor Series note: partial sums inside/outside the radius, error slopes, and the quadratic model of a real loss."""
import csv
from math import factorial

from nbstyle import C, CYCLE, DATA, GREY, LIGHT, new_figure, np, panel, save

fig, (a, b, c) = new_figure(1, 3, height=3.3)

# a: partial sums of ln(1+x) around 0, radius of convergence 1
x = np.linspace(-0.95, 2.0, 600)
a.plot(x, np.log1p(x), color="black", lw=1.8, zorder=5, label="ln(1 + x)")
for col, n in zip([C["sky"], C["blue"], C["orange"], C["red"]], [2, 5, 10, 25]):
    k = np.arange(1, n + 1)
    p = ((-1.0) ** (k + 1) * x[:, None] ** k / k).sum(1)
    a.plot(x, p, color=col, lw=1.1, label=f"order {n}")
a.axvline(1, color=GREY, lw=0.8, ls="--")
a.text(1.07, -1.85, "radius 1", color=GREY, fontsize=8)
a.set_ylim(-2.0, 2.0)
a.set_xlim(-1, 2)
a.set_xlabel("x")
a.set_ylabel("value")
a.legend(loc="upper left", handlelength=1.4, borderaxespad=0.2)
panel(a, "a", "Inside and outside the radius", "Taylor polynomials of ln(1 + x) around 0")
# partial sums at 1.5 for the caption
k = np.arange(1, 8)
ps = np.cumsum((-1.0) ** (k + 1) * 1.5**k / k)
print("partial sums at 1.5:", np.round(ps, 3), "ln2.5", np.log(2.5))
print("order 25 at x=0.5 err", abs(sum((-1.0) ** (j + 1) * 0.5**j / j for j in range(1, 26)) - np.log(1.5)))

# b: error of e^h's order-n polynomial vs h: slope n+1 on log-log axes
h = np.geomspace(1e-3, 1, 200)
for col, n in zip(CYCLE, [1, 2, 3, 4]):
    # e^h - p_n(h) is the tail of the series; summing the tail avoids cancellation at tiny h
    err = sum(h**j / factorial(j) for j in range(n + 1, n + 25))
    b.loglog(h, err, color=col, label=f"order {n}")
    e01 = sum(0.1**j / factorial(j) for j in range(n + 1, n + 25))
    b.plot(0.1, e01, "o", color=col, ms=3.5)
    print("e^0.1 order", n, "err", e01)
b.axvline(0.1, color=LIGHT, lw=0.8, zorder=0)
b.set_xlabel("step h")
b.set_ylabel("error |eʰ − pₙ(h)|")
b.set_ylim(1e-16, 2)
b.legend(loc="lower right", handlelength=1.4)
b.text(0.085, 1e-15, "h = 0.1\n(the table)", fontsize=8, color=GREY, ha="right")
panel(b, "b", "Error shrinks like hⁿ⁺¹", "log–log: slope n + 1 for order n")

# c: logistic loss on penguins along -g, with its order-1 and order-2 Taylor models
rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["sex"] and r["body_mass_g"]]
Xr = np.array([[float(r["body_mass_g"]), float(r["bill_depth_mm"])] for r in rows])
y = np.array([r["sex"] == "MALE" for r in rows], float)
X = np.c_[np.ones(len(y)), (Xr - Xr.mean(0)) / Xr.std(0)]
n = len(y)


def loss(t):
    z = X @ t
    return np.mean(np.logaddexp(0, z) - y * z)




def grad_hess(t):
    pr = 1 / (1 + np.exp(-X @ t))
    return X.T @ (pr - y) / n, (X * (pr * (1 - pr))[:, None]).T @ X / n


opt = np.zeros(3)
for _ in range(30):  # Newton's method to the minimum
    g, H = grad_hess(opt)
    opt = opt - np.linalg.solve(H, g)
th = opt + np.array([1.0, -2.0, 1.0])  # a start away from the optimum
pr = 1 / (1 + np.exp(-X @ th))
g = X.T @ (pr - y) / n
H = (X * (pr * (1 - pr))[:, None]).T @ X / n
gg, gHg = g @ g, g @ H @ g
eta_star = gg / gHg
lam_max = np.linalg.eigvalsh(H).max()
eta = np.linspace(0, 2.5 * eta_star, 300)
Lx = np.array([loss(th - e * g) for e in eta])
c.plot(eta, Lx, color="black", lw=1.8, label="true loss L(θ − ηg)")
c.plot(eta, loss(th) - eta * gg, color=C["sky"], lw=1.2, ls="--", label="order 1")
c.plot(eta, loss(th) - eta * gg + eta**2 / 2 * gHg, color=C["orange"], lw=1.3, label="order 2")
best = eta[np.argmin(Lx)]
c.axvline(eta_star, ymin=0.33, color=GREY, lw=0.8, ls=":")
c.axvline(2 * eta_star, ymin=0.33, color=GREY, lw=0.8, ls=":")
c.text(eta_star, 0.80, " η*", color=GREY, fontsize=8, va="top")
c.text(2 * eta_star, 0.80, " 2η*", color=GREY, fontsize=8, va="top")
c.set_ylim(0.0, 0.8)
c.set_xlim(0, eta[-1])
c.set_xlabel("learning rate η")
c.set_ylabel("mean log-loss")
c.legend(loc="lower right", handlelength=1.6, borderaxespad=0.1)
panel(c, "c", "One gradient step on real data", f"logistic regression on {n} penguins")
print("n", n, "L0", loss(th), "|g|", np.sqrt(gg), "eta*", eta_star, "true best eta", best, "Lmin", Lx.min(),
      "quad min", loss(th) - gg**2 / (2 * gHg), "2/lam_max", 2 / lam_max, "L at 2eta*", loss(th - 2 * eta_star * g), "L(eta*)", loss(th - eta_star * g), "opt", opt, "Lopt", loss(opt))
save(fig, "taylor-series-convergence")
