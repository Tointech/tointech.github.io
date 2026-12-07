"""Linear Regression note: least squares on real data (Palmer penguins)."""
import csv

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["flipper_length_mm"] and r["body_mass_g"]]
x = np.array([float(r["flipper_length_mm"]) for r in rows])
y = np.array([float(r["body_mass_g"]) for r in rows]) / 1000  # kg
n = len(x)

X = np.c_[np.ones(n), x]
theta = np.linalg.solve(X.T @ X, X.T @ y)  # normal equations
yhat = X @ theta
r = y - yhat
sigma = r.std(ddof=2)

fig, (a, b, c) = new_figure(1, 3, height=3.3)

# a: data, fitted line, a few residuals
order = np.argsort(x)
show = np.random.default_rng(0).choice(n, 25, replace=False)
for i in show:
    a.plot([x[i], x[i]], [y[i], yhat[i]], color=C["orange"], lw=0.8, zorder=1)
a.scatter(x, y, s=7, color=C["blue"], alpha=0.55, lw=0, zorder=2)
a.plot(x[order], yhat[order], color="black", lw=1.4, zorder=3)
a.set_xlabel("flipper length (mm)")
a.set_ylabel("body mass (kg)")
a.text(0.03, 0.95, f"ŷ = −{-theta[0]:.2f} + {theta[1]:.4f} x", transform=a.transAxes, va="top", fontsize=8)
panel(a, "a", "The fitted line", f"{n} penguins; orange: residuals of 25 of them")

# b: residuals look Gaussian
bins = np.linspace(-1.4, 1.4, 29)
b.hist(r, bins=bins, color=C["blue"], alpha=0.6, density=True, lw=0)
g = np.linspace(-1.4, 1.4, 200)
b.plot(g, np.exp(-g**2 / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi)), color="black", lw=1.2)
b.set_xlabel("residual y − ŷ (kg)")
b.set_ylabel("density")
b.text(0.97, 0.95, f"N(0, {sigma:.2f}²)", transform=b.transAxes, ha="right", va="top", fontsize=8)
panel(b, "b", "Residuals", "histogram and the Gaussian the fit implies")

# c: loss surface over (intercept, slope) with gradient descent on standardized x
xs = (x - x.mean()) / x.std()
Xs = np.c_[np.ones(n), xs]
ts = np.linalg.solve(Xs.T @ Xs, Xs.T @ y)
t0 = np.linspace(ts[0] - 2.5, ts[0] + 2.5, 200)
t1 = np.linspace(ts[1] - 2.5, ts[1] + 2.5, 200)
T0, T1 = np.meshgrid(t0, t1)
J = ((T0[..., None] + T1[..., None] * xs - y) ** 2).mean(-1)
c.contour(T0, T1, J, levels=np.geomspace(J.min() * 1.05, J.max(), 12), colors=LIGHT, linewidths=0.7)
path = [np.array([ts[0] - 2.2, ts[1] - 1.8])]
for _ in range(25):
    th = path[-1]
    grad = 2 * Xs.T @ (Xs @ th - y) / n
    path.append(th - 0.15 * grad)
path = np.array(path)
c.plot(path[:, 0], path[:, 1], "-o", color=C["orange"], ms=2.5, lw=1)
c.plot(*ts, "x", color="black", ms=7, mew=1.6)
c.annotate("normal equations", ts, xytext=(8, -12), textcoords="offset points", fontsize=8)
c.annotate("gradient descent", path[0], xytext=(8, -3), textcoords="offset points", fontsize=8, color=GREY, va="top")
c.set_xlabel("intercept θ₀ (kg)")
c.set_ylabel("slope θ₁ (kg per s.d. of x)")
panel(c, "c", "The loss bowl", "contours of J(θ); x standardized")

save(fig, "linear-regression-penguins")
print(theta, sigma, ts)
