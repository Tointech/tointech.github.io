"""Floating-Point Numbers note: what rounding does to sums and to training (computed; panel c on Palmer penguins)."""
import csv

from nbstyle import C, DATA, GREY, new_figure, np, panel, save


def bf16(x):
    """Round float32 values to the nearest bfloat16 (ties to even), returned as float32."""
    x = np.asarray(x, np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


FMT = {"fp32": (lambda v: np.float32(v), C["blue"]),
       "fp16": (lambda v: np.float32(np.float16(v)), C["orange"]),
       "bf16": (lambda v: bf16(v), C["red"])}

fig, (a, b, c) = new_figure(1, 3, height=3.3)

# a: add 0.01 to a running sum n times, rounding the sum to the format after every addition
N = 10 ** 6
checkpoints = np.unique(np.round(np.logspace(0, 6, 121)).astype(int))
plateau = {}
for name, (rnd, col) in FMT.items():
    step = rnd(0.01)
    s = np.float32(0)
    out = []
    j = 0
    for i in range(1, N + 1):
        new = rnd(np.float32(s) + step)
        if new == s and name != "fp32":  # stuck for good: every later addition rounds away too
            plateau[name] = (float(s), i)
            out += [float(s)] * (len(checkpoints) - j)
            break
        s = new
        if i == checkpoints[j]:
            out.append(float(s))
            j += 1
            if j == len(checkpoints):
                break
    a.plot(checkpoints, out, color=col, label=name)
    if name == "fp32":
        fp32_final = out[-1]
a.plot(checkpoints, 0.01 * checkpoints, color="black", lw=0.9, ls=(0, (3, 2)), label="exact, 0.01 n")
a.set_xscale("log")
a.set_yscale("log")
for nm, (val, at_) in plateau.items():
    a.annotate(f"{nm}: stuck at {val:g}\nafter {at_:,} additions", (1e6, val), xytext=(0, -5), textcoords="offset points",
               ha="right", va="top", fontsize=7.5, color=FMT[nm][1])
a.annotate(f"fp32: {fp32_final:,.0f}\n(exact 10,000)", (1e6, fp32_final), xytext=(-6, 0), textcoords="offset points",
           ha="right", va="center", fontsize=7.5, color=FMT["fp32"][1])
a.set_xlabel("number of additions n")
a.set_ylabel("running sum")
a.legend(loc="upper left")
panel(a, "a", "Adding 0.01 again and again", "the sum is rounded after every addition")

# b: dot products of length n with bf16 inputs, accumulated in different formats
rng = np.random.default_rng(0)
T, NMAX = 30, 2 ** 14
x = bf16(rng.standard_normal((T, NMAX)).astype(np.float32))
w = bf16(rng.standard_normal((T, NMAX)).astype(np.float32))
prod = x.astype(np.float64) * w.astype(np.float64)  # exact products of bf16 numbers
ns = 2 ** np.arange(4, 15)
exact_ = np.cumsum(prod, axis=1)
scale = np.sqrt(np.cumsum(prod ** 2, axis=1))  # typical size of a partial sum, to normalise the error
errs = {}
for name, (rnd, col) in FMT.items():
    acc = np.zeros(T, np.float32)
    keep = {}
    for i in range(NMAX):
        acc = rnd(acc + rnd(prod[:, i].astype(np.float32)))
        if (i + 1) in ns:
            keep[i + 1] = np.mean(np.abs(acc - exact_[:, i]) / scale[:, i])
    errs[name] = np.array([keep[n] for n in ns])
    b.loglog(ns, errs[name], "-o", color=col, ms=3, label=f"{name} accumulator")
b.set_xscale("log", base=2)
b.set_xticks([16, 128, 1024, 8192])
b.set_xticklabels(["16", "128", "1024", "8192"])
b.set_xlabel("length n of the dot product")
b.set_ylabel("relative error of the result")
b.legend(loc="center right", bbox_to_anchor=(1.0, 0.42))
panel(b, "b", "Why Tensor Cores add in fp32", f"bf16 inputs; mean over {T} random dot products")

# c: gradient descent on a real regression, weights stored in bf16 vs fp32 (master copy)
rows = [r for r in csv.DictReader(open(DATA / "penguins.csv")) if r["body_mass_g"] and r["flipper_length_mm"]]
F = np.array([[float(r[k]) for k in ["flipper_length_mm", "bill_length_mm", "bill_depth_mm"]] for r in rows])
y = np.array([float(r["body_mass_g"]) for r in rows]) / 1000  # kg
X = np.c_[np.ones(len(y)), (F - F.mean(0)) / F.std(0)]
theta_star = np.linalg.lstsq(X, y, rcond=None)[0]
L_star = np.mean((X @ theta_star - y) ** 2)
LR, STEPS = 0.01, 3000


def train(mode):
    th = np.zeros(4, np.float32)
    Xf, yf = X.astype(np.float32), y.astype(np.float32)
    losses = []
    for _ in range(STEPS):
        if mode == "fp32":
            pred = Xf @ th
        else:  # bf16 forward: weights and inputs rounded to bf16, products accumulated in fp32
            pred = bf16(Xf) @ bf16(th)
        err = pred - yf
        losses.append(np.mean((X @ th.astype(np.float64) - y) ** 2) - L_star)
        upd = (LR * 2 * Xf.T @ err / len(y)).astype(np.float32)
        th = bf16(th - upd) if mode == "bf16" else (th - upd).astype(np.float32)
    return np.array(losses), th


runs = {"fp32": ("fp32 weights", C["blue"]),
        "mixed": ("bf16 compute, fp32 master weights", C["green"]),
        "bf16": ("weights stored in bf16", C["red"])}
finals = {}
for mode, (lab, col) in runs.items():
    l, th = train(mode)
    finals[mode] = (l[-1], th)
    c.semilogy(np.arange(STEPS), np.maximum(l, 1e-12), color=col, label=lab)
c.set_xlabel("gradient step")
c.set_ylabel("loss − optimal loss (kg²)")
c.set_ylim(1e-8, 30)
c.legend(loc="upper right", fontsize=7.5)
panel(c, "c", "Lost updates", f"linear regression, {len(y)} penguins, η = {LR}")

save(fig, "floating-point-rounding-at-work")
print("plateaus (value, at addition #):", plateau, "fp32 after 1e6:", fp32_final, "exact 10000")
for k, v in errs.items():
    print(k, dict(zip(ns.tolist(), np.round(v, 6).tolist())))
print("theta*", theta_star, "L*", L_star)
for k, (l, th) in finals.items():
    print(k, "excess loss", l, "theta", th)
