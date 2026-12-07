"""Gradient Descent note: condition number and feature scaling on a real least-squares problem (Palmer penguins).

Predict body mass (kg) from flipper length and bill depth. The squared loss is an exact quadratic, so the
eigen-analysis in the note applies exactly: L(w) = 1/(2n) |Xw - y|^2, Hessian A = X^T X / n.
"""
import csv

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["body_mass_g"]]
raw = np.array([[float(r["flipper_length_mm"]), float(r["bill_depth_mm"])] for r in rows])
y = np.array([float(r["body_mass_g"]) for r in rows]) / 1000
n = len(y)
yc = y - y.mean()


def setup(X):
    A = X.T @ X / n
    w_star = np.linalg.solve(A, X.T @ yc / n)
    lam = np.linalg.eigvalsh(A)
    L_star = 0.5 * np.mean((X @ w_star - yc) ** 2)
    return A, w_star, lam, L_star


def run(X, w0, eta, steps):
    w = np.array(w0, float)
    path = [w.copy()]
    for _ in range(steps):
        w = w - eta * X.T @ (X @ w - yc) / n
        path.append(w.copy())
    return np.array(path)


def gap(X, path, L_star):
    return np.array([0.5 * np.mean((X @ w - yc) ** 2) for w in path]) - L_star


Xr = raw - raw.mean(0)  # centred, original units (mm)
Xs = Xr / Xr.std(0)  # standardized
cases = {}
for name, X in [("raw", Xr), ("std", Xs)]:
    A, w_star, lam, L_star = setup(X)
    eta = 1 / lam[-1]  # steep direction solved in one step; shallow one shrinks by 1 - 1/kappa per step
    cases[name] = dict(X=X, A=A, w=w_star, lam=lam, L=L_star, eta=eta, kappa=lam[-1] / lam[0],
                       rho=1 - lam[0] / lam[-1])

steps = 300
fig, (a, b, c) = new_figure(1, 3, height=3.4)


def bowl(ax, case, w0, nsteps, half, xlabel, ylabel):
    X, w_star = case["X"], case["w"]
    path = run(X, w0, case["eta"], nsteps)
    u = np.linspace(w_star[0] - half[0], w_star[0] + half[0], 300)
    v = np.linspace(w_star[1] - half[1], w_star[1] + half[1], 300)
    U, V = np.meshgrid(u, v)
    D = np.stack([U - w_star[0], V - w_star[1]], -1)
    Lg = 0.5 * np.einsum("...i,ij,...j->...", D, case["A"], D)
    ax.contour(U, V, Lg, levels=np.geomspace(Lg.max() * 1e-3, Lg.max() * 0.5, 9), colors=LIGHT, linewidths=0.7)
    ax.plot(path[:, 0], path[:, 1], "-o", color=C["orange"], ms=2, lw=0.8)
    ax.plot(*w_star, "x", color="black", ms=7, mew=1.6)
    ax.set_xlim(u[0], u[-1])
    ax.set_ylim(v[0], v[-1])
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return path


cr, cs = cases["raw"], cases["std"]
# a: original units; start at w = 0, 40 steps
bowl(a, cr, [0.0, 0.0], 40, (0.06, 0.06), "w₁, flipper length (kg per mm)", "w₂, bill depth (kg per mm)")
panel(a, "a", "Original units", f"κ = {cr['kappa']:.0f}; 40 steps, η = 1/λmax = {cr['eta']:.4f}")
# b: standardized; start at w = 0, 40 steps
bowl(b, cs, [0.0, 0.0], 40, (0.85, 0.85), "w₁, flipper length (kg per s.d.)", "w₂, bill depth (kg per s.d.)")
panel(b, "b", "Standardized", f"κ = {cs['kappa']:.1f}; 40 steps, η = 1/λmax = {cs['eta']:.2f}")

# c: loss gap against steps, with the predicted rate rho^(2t)
t = np.arange(steps + 1)
res = {}
for name, case, col, lab in [("raw", cr, C["red"], "original units"), ("std", cs, C["blue"], "standardized")]:
    g = gap(case["X"], run(case["X"], [0.0, 0.0], case["eta"], steps), case["L"])
    c.semilogy(t, g / g[0], color=col, label=f"{lab}, κ = {case['kappa']:.1f}" if name == "std" else f"{lab}, κ = {case['kappa']:.0f}")
    c.semilogy(t, case["rho"] ** (2 * t), color=col, lw=0.8, ls="--")
    res[name] = g
c.set_ylim(1e-12, 1)
c.set_xlabel("step t")
c.set_ylabel("loss gap L(w) − L(w*)")
c.legend(loc="lower right", bbox_to_anchor=(1, 0.1))
c.text(0.97, 0.05, "dashed: predicted (1 − 1/κ)²ᵗ", transform=c.transAxes, ha="right", fontsize=8, color=GREY)
panel(c, "c", "Loss gap", "relative to the start, η = 1/λmax")

save(fig, "gradient-descent-penguins")
for name, case in cases.items():
    g = res[name]
    hit = int(np.argmax(g / g[0] <= 1e-6)) if np.any(g / g[0] <= 1e-6) else None
    print(name, "lam", case["lam"], "kappa", case["kappa"], "eta*", case["eta"], "rho", case["rho"], "w*", case["w"],
          "steps to 1e-6 of initial gap", hit, "gap@1", g[1] / g[0], "gap@40", g[40] / g[0], "gap@300", g[300] / g[0], "w40", run(case["X"], [0, 0], case["eta"], 40)[-1])
