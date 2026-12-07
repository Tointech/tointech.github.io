"""Q-Learning note: Q-learning vs SARSA on Sutton & Barto's cliff-walking gridworld (simulated, fixed seeds)."""
from matplotlib.patches import Rectangle

from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

H, W = 4, 12
START, GOAL = (3, 0), (3, 11)
ACTS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right


def step(r, c, a):
    dr, dc = ACTS[a]
    r, c = min(max(r + dr, 0), H - 1), min(max(c + dc, 0), W - 1)
    if r == 3 and 0 < c < 11:  # the cliff: -100 and back to the start
        return START, -100.0, False
    return (r, c), -1.0, (r, c) == GOAL


def run(method, eps, episodes, seed, alpha=0.5, gamma=1.0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((H, W, 4))

    def act(s):
        if rng.random() < eps:
            return int(rng.integers(4))
        q = Q[s]
        return int(rng.choice(np.flatnonzero(q == q.max())))  # random tie-break

    returns = np.zeros(episodes)
    for ep in range(episodes):
        s, a, G = START, None, 0.0
        a = act(s)
        for _ in range(10_000):
            s2, r, done = step(*s, a)
            G += r
            a2 = act(s2)
            if method == "q":
                target = r + (0 if done else gamma * Q[s2].max())
            else:  # SARSA
                target = r + (0 if done else gamma * Q[s2][a2])
            Q[s][a] += alpha * (target - Q[s][a])
            s, a = s2, a2
            if done:
                break
        returns[ep] = G
    return Q, returns


def greedy_path(Q):
    s, path = START, [START]
    for _ in range(100):
        s, r, done = step(*s, int(np.argmax(Q[s])))
        path.append(s)
        if done:
            break
    return path


EPS, EPISODES, SEEDS = 0.1, 500, 50
res = {m: [run(m, EPS, EPISODES, seed) for seed in range(SEEDS)] for m in ["q", "sarsa"]}
col = {"q": C["blue"], "sarsa": C["orange"]}
name = {"q": "Q-learning", "sarsa": "SARSA"}

fig, (a, b, c) = new_figure(1, 3, height=3.3, gridspec_kw=dict(width_ratios=[1, 1.25, 1]))

# a: online return per episode, smoothed over 10 episodes, mean and 10-90% band over seeds
k = 10
for m in ["q", "sarsa"]:
    R = np.array([r for _, r in res[m]])
    Rs = np.array([np.convolve(r, np.ones(k) / k, mode="valid") for r in R])
    x = np.arange(k, EPISODES + 1)
    lo, hi = np.percentile(Rs, [25, 75], axis=0)
    a.fill_between(x, lo, hi, color=col[m], alpha=0.2, lw=0)
    a.plot(x, Rs.mean(0), color=col[m], label=name[m])
a.set_ylim(-110, 0)
a.set_xlim(0, EPISODES)
a.set_xlabel("episode")
a.set_ylabel("return per episode")
a.legend(loc="lower right")
panel(a, "a", "Learning while exploring", f"ε = {EPS}; mean of {SEEDS} runs, band 25–75%", pad=13)

# b: greedy paths learned, one grid per method; shading = share of the runs whose greedy path visits the cell
pos = b.get_subplotspec()
fig.delaxes(b)
gs = pos.subgridspec(2, 1, hspace=0.55)
lens, share = {}, {}
for row, m in enumerate(["q", "sarsa"]):
    ax = fig.add_subplot(gs[row])
    visits = np.zeros((H, W))
    lens[m] = []
    for Q, _ in res[m]:
        p = greedy_path(Q)
        lens[m].append(len(p) - 1)
        for cell in set(p):
            visits[cell] += 1
    visits /= SEEDS
    from matplotlib.colors import LinearSegmentedColormap

    ax.imshow(visits, cmap=LinearSegmentedColormap.from_list("v", ["#ffffff", col[m]]), vmin=0, vmax=1.6)
    for r in range(H):
        for cc in range(W):
            ax.add_patch(Rectangle((cc - 0.5, r - 0.5), 1, 1, fill=False, ec=LIGHT, lw=0.5))
    ax.add_patch(Rectangle((0.5, 2.5), 10, 1, color="#444444", lw=0))
    ax.text(5.5, 3, "cliff (−100)", ha="center", va="center", color="white", fontsize=7.5)
    ax.text(-0.3, 3.3, "S", ha="left", va="bottom", fontsize=8, fontweight="bold")
    ax.text(11.3, 3.3, "G", ha="right", va="bottom", fontsize=8, fontweight="bold")
    pth = np.array(greedy_path(res[m][0][0]), float)
    ax.plot(pth[:, 1], pth[:, 0], "-", color="black", lw=1.1)
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    counts = np.bincount(lens[m])
    L = counts.argmax()
    ax.text(0, 1.03, f"{name[m]}: {L}-step path in {counts[L]} of {SEEDS} runs", transform=ax.transAxes,
            fontsize=8, color="black", va="bottom")
    if row == 0:
        panel(ax, "b", "Greedy paths after training", "shade: share of runs whose path visits a cell; line: run 1",
              pad=16)

# c: average online return over the last 100 episodes as a function of epsilon
eps_grid = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
tail = {}
for m in ["q", "sarsa"]:
    vals = []
    for e in eps_grid:
        vals.append([run(m, e, EPISODES, 1000 + seed)[1][-100:].mean() for seed in range(20)])
    vals = np.array(vals)
    tail[m] = vals.mean(1)
    sd = vals.std(1) / np.sqrt(vals.shape[1])
    c.errorbar(eps_grid, vals.mean(1), yerr=sd, color=col[m], marker="o", ms=3.5, capsize=0, label=name[m])
c.axhline(-13, color=GREY, lw=0.8, ls="--")
c.text(0.3, -12, "optimal path, −13", ha="right", va="bottom", fontsize=8, color=GREY)
c.set_xlabel("exploration rate ε")
c.set_ylabel("return, last 100 episodes")
c.set_ylim(top=-5)
c.legend(loc="lower left")
panel(c, "c", "The price of exploring", "online return vs. ε; 20 runs each", pad=13)

save(fig, "q-learning-cliff-walking")
for m in ["q", "sarsa"]:
    R = np.array([r for _, r in res[m]])
    print(name[m], "mean return last 100 eps:", R[:, -100:].mean().round(1), "greedy lengths:",
          np.bincount(lens[m]).nonzero()[0], np.bincount(lens[m])[np.bincount(lens[m]).nonzero()[0]],
          "first 50 eps mean", R[:, :50].mean().round(1))
print("eps grid", eps_grid)
print({m: np.round(v, 1) for m, v in tail.items()})
