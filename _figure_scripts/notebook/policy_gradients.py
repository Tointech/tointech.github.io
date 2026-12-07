"""Policy Gradients note: sampled REINFORCE on the note's three-armed bandit, with and without a baseline (simulated)."""
from nbstyle import C, GREY, new_figure, np, panel, save

r = np.array([1.0, 2.0, 4.0])  # the note's bandit
BASES = {"$b = 0$": ("zero", C["blue"]), r"$b = \bar{r}$ (value baseline)": ("mean", C["green"]), "$b = 10$": ("ten", C["red"])}


def softmax(t):
    e = np.exp(t - t.max())
    return e / e.sum()


def baseline(kind, p):
    return {"zero": 0.0, "mean": p @ r, "ten": 10.0}[kind]


def reinforce(eta, kind, steps, seed):
    """One sampled action per update: theta += eta * (r_a - b) * (e_a - pi)."""
    rng = np.random.default_rng(seed)
    th = np.zeros(3)
    J = np.empty(steps + 1)
    for t in range(steps):
        p = softmax(th)
        J[t] = p @ r
        a = rng.choice(3, p=p)
        g = -(r[a] - baseline(kind, p)) * p
        g[a] += r[a] - baseline(kind, p)
        th += eta * g
    J[steps] = softmax(th) @ r
    return J


def exact(eta, steps):
    th = np.zeros(3)
    J = [softmax(th) @ r]
    for _ in range(steps):
        p = softmax(th)
        th += eta * p * (r - p @ r)
        J.append(softmax(th) @ r)
    return np.array(J)


def grad_variance(b, p):
    """Total variance (trace of covariance) of the single-sample estimate (r_a - b)(e_a - p)."""
    E = np.eye(3)
    gs = np.array([(r[a] - b) * (E[a] - p) for a in range(3)])
    mean = p @ gs
    return float(p @ ((gs - mean) ** 2).sum(1))


fig, (a, b, c) = new_figure(1, 3, height=3.3)

# a: expected reward J(theta_t) during sampled REINFORCE, eta = 0.5, many seeds
ETA, STEPS, SEEDS = 0.5, 60, 500
x = np.arange(STEPS + 1)
finals = {}
for lab, (kind, col) in BASES.items():
    Js = np.array([reinforce(ETA, kind, STEPS, s) for s in range(SEEDS)])
    a.plot(x, Js.mean(0), color=col, label=lab)
    a.plot(x, np.percentile(Js, 10, axis=0), color=col, lw=0.9, ls=(0, (1, 1.5)))
    finals[kind] = (Js[:, -1].mean(), np.percentile(Js[:, -1], 10))
a.plot(x, exact(ETA, STEPS), color="black", lw=1.0, ls=(0, (3, 2)), label="exact gradient (Fig. 1)")
a.set_xlabel("update")
a.set_ylabel("expected reward J(θ)")
a.set_ylim(1, 4.1)
a.set_xlim(0, STEPS)
a.legend(loc="lower right", fontsize=7.5)
panel(a, "a", "Sampled REINFORCE", f"η = {ETA}; {SEEDS} runs: mean, dotted worst 10%")

# b: variance of the single-sample gradient as a function of the baseline, at pi = (1/3, 1/3, 1/3)
p0 = np.ones(3) / 3
bs = np.linspace(-2, 11, 400)
v = np.array([grad_variance(bb, p0) for bb in bs])
b.plot(bs, v, color="black", lw=1.2)
b.set_yscale("log")
marks = {}
for lab, (kind, col) in BASES.items():
    bb = baseline(kind, p0)
    marks[kind] = grad_variance(bb, p0)
    b.plot(bb, marks[kind], "o", color=col, ms=6, zorder=3)
    b.annotate(f"{marks[kind]:.2f}" if marks[kind] < 10 else f"{marks[kind]:.1f}", (bb, marks[kind]),
               xytext=(7, -3) if kind != "ten" else (-7, 2), textcoords="offset points", fontsize=8,
               ha="left" if kind != "ten" else "right", va="center")
bmin = bs[np.argmin(v)]
b.set_xlabel("baseline b")
b.set_ylabel("variance of one-sample gradient")
b.set_xticks([0, 2, 4, 6, 8, 10])
b.set_yticks([0.5, 1, 2, 5, 10, 20, 40])
b.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "40"])
panel(b, "b", "Same mean, different noise", "total variance at π = (⅓, ⅓, ⅓), exact")

# c: how often a run ends stuck on a worse action, as a function of step size
etas = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
stuck = {}
for lab, (kind, col) in BASES.items():
    fr = []
    for eta in etas:
        Jend = np.array([reinforce(eta, kind, 100, 10_000 + s)[-1] for s in range(300)])
        fr.append((Jend < 3).mean())  # pi(best action) below about 1/2
    stuck[kind] = fr
    c.plot(etas, 100 * np.array(fr), "-o", color=col, ms=3.5, label=lab)
c.set_xscale("log", base=2)
c.set_xticks(etas)
c.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4"])
c.minorticks_off()
c.set_ylim(-3, 100)
c.set_xlabel("step size η")
c.set_ylabel("runs stuck (%)")
c.legend(loc="upper left", fontsize=7.5)
panel(c, "c", "Big steps lock in mistakes", "share of 300 runs with J < 3 at update 100")

save(fig, "policy-gradients-reinforce-baselines")
print("finals (mean, p10) at eta 0.5 after", STEPS, finals)
print("variance marks", marks, "argmin b", bmin, "rbar", p0 @ r)
print("etas", etas)
print({k: np.round(v, 3) for k, v in stuck.items()})
