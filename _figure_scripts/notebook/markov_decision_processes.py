"""Markov Decision Processes note: value iteration run end to end on a slippery gridworld (computed)."""
from matplotlib.colors import LinearSegmentedColormap

from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

# 5 x 7 grid. '#' wall, 'G' goal (+1, terminal), 'X' pit (-1, terminal), 'S' start (only marked).
MAP = [
    ".......",
    ".#.#..G",
    ".#...#X",
    ".#.#...",
    "S..#...",
]
H, W = len(MAP), len(MAP[0])
cells = [(r, c) for r in range(H) for c in range(W) if MAP[r][c] != "#"]
idx = {rc: i for i, rc in enumerate(cells)}
n = len(cells)
ACTS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
SUCCESS = 0.8  # otherwise the agent stays where it is, as in the note's 2x2 example
terminal = np.array([MAP[r][c] in "GX" for r, c in cells])

# P[a, s, s'] and R[s, a]: entering G pays +1, entering X pays -1; terminal states absorb with value 0
P = np.zeros((4, n, n))
R = np.zeros((n, 4))
for (r, c), s in idx.items():
    for a, (dr, dc) in enumerate(ACTS):
        if terminal[s]:
            P[a, s, s] = 1
            continue
        nr, nc = r + dr, c + dc
        ok = 0 <= nr < H and 0 <= nc < W and MAP[nr][nc] != "#"
        s2 = idx[(nr, nc)] if ok else s
        P[a, s, s2] += SUCCESS
        P[a, s, s] += 1 - SUCCESS
        if s2 != s:
            R[s, a] = SUCCESS * {"G": 1.0, "X": -1.0}.get(MAP[nr][nc], 0.0)


def bellman(V, gamma):
    Q = R + gamma * np.einsum("asn,n->sa", P, V)
    Q[terminal] = 0
    return Q.max(1), Q.argmax(1)


def value_iteration(gamma, k_max):
    V = np.zeros(n)
    Vs, pis = [V], []
    for _ in range(k_max):
        V, pi = bellman(V, gamma)
        Vs.append(V)
        pis.append(pi)
    return np.array(Vs), np.array(pis)


GAMMA = 0.9
Vs, pis = value_iteration(GAMMA, 3000)
Vstar, pistar = Vs[-1], pis[-1]
cmap = LinearSegmentedColormap.from_list("v", ["#ffffff", C["blue"]])


def draw_grid(ax, V, pi, title_k):
    img = np.full((H, W), np.nan)
    for (r, c), s in idx.items():
        img[r, c] = V[s]
    ax.imshow(np.clip(img, 0, None), cmap=cmap, vmin=0, vmax=1, origin="upper")
    for r in range(H):
        for c in range(W):
            ch = MAP[r][c]
            if ch == "#":
                ax.add_patch(plt_rect(c, r, "#444444"))
                continue
            s = idx[(r, c)]
            if ch in "GX":
                ax.add_patch(plt_rect(c, r, C["green"] if ch == "G" else C["red"]))
                ax.text(c, r, "+1" if ch == "G" else "−1", ha="center", va="center", fontsize=8, color="white",
                        fontweight="bold")
                continue
            dark = V[s] > 0.6
            ax.text(c, r + 0.25, f"{V[s]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if dark else "black")
            if V[s] > 1e-9:  # greedy action only where some value has arrived
                dr, dc = ACTS[pi[s]]
                ay = r - 0.17
                ax.annotate("", (c + 0.24 * dc, ay + 0.17 * dr), (c - 0.24 * dc, ay - 0.17 * dr),
                            arrowprops=dict(arrowstyle="-|>", lw=0.9, color="white" if dark else "black",
                                            mutation_scale=7, shrinkA=0, shrinkB=0))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.7)
    ax.set_xticks(np.arange(-0.5, W), minor=True)
    ax.set_yticks(np.arange(-0.5, H), minor=True)
    ax.grid(which="minor", color=LIGHT, lw=0.5)
    ax.tick_params(which="both", length=0)


def plt_rect(c, r, color):
    from matplotlib.patches import Rectangle

    return Rectangle((c - 0.5, r - 0.5), 1, 1, color=color, lw=0)


fig, (a, b, c) = new_figure(1, 3, height=3.0, gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
K = 4
draw_grid(a, Vs[K], pis[K - 1], K)
panel(a, "a", f"After {K} sweeps", f"$V_{K}$ from $V_0 = 0$; arrows: greedy action")
draw_grid(b, Vstar, pistar, None)
panel(b, "b", "Converged", "$V^*$ and the optimal policy $\\pi^*$")

# c: max-norm error against the contraction bound, on the two-state MDP of Figure 1 (a continuing task)
# states A=0, B=1; actions stay=0, go=1
P2 = np.zeros((2, 2, 2))
P2[0, 0] = [1, 0]          # A, stay
P2[1, 0] = [0.2, 0.8]      # A, go
P2[0, 1] = [0.1, 0.9]      # B, stay
P2[1, 1] = [1, 0]          # B, go
R2 = np.array([[0.0, -1.0], [2.0, 0.0]])


def vi2(gamma, k_max):
    V = np.zeros(2)
    out, pol = [V], []
    for _ in range(k_max):
        Q = R2 + gamma * np.einsum("asn,n->sa", P2, V)
        V = Q.max(1)
        out.append(V)
        pol.append(Q.argmax(1))
    return np.array(out), np.array(pol)


rows = []
KMAX = 700
for g, col in [(0.9, C["blue"]), (0.99, C["orange"])]:
    Vg, pig = vi2(g, 20000)
    err = np.abs(Vg - Vg[-1]).max(1)
    k = np.arange(KMAX + 1)
    c.semilogy(k, err[: KMAX + 1], color=col, label=f"γ = {g}")
    c.semilogy(k, g ** k * err[0], color="black", lw=0.8, ls=(0, (3, 3)), zorder=3)
    k01 = int(np.argmax(err < 0.01 * err[0]))
    c.plot(k01, err[k01], "o", color=col, ms=4.5, mfc="white", mew=1.2)
    same = np.all(pig == pig[-1], axis=1)
    k_pol = int(np.where(~same)[0].max() + 2)
    rows.append((g, k01, k_pol, Vg[-1], Vg[1:4]))
# the gridworld of (a, b) for comparison: its episodes end, so it converges much faster than the bound
err_g = np.abs(Vs - Vstar).max(1)
c.semilogy(np.arange(KMAX + 1), err_g[: KMAX + 1], color=GREY, lw=1.0, label="gridworld (a, b), γ = 0.9")
k01_grid = int(np.argmax(err_g < 0.01 * err_g[0]))
c.set_ylim(1e-6, 1e3)
c.set_xlim(0, KMAX)
c.set_xlabel("sweep k")
c.set_ylabel(r"$\|V_k - V^*\|_\infty$")
c.plot([], [], color="black", lw=0.8, ls=(0, (3, 3)), label=r"bound $\gamma^k\|V_0 - V^*\|_\infty$")
c.plot([], [], "o", color="black", ms=4.5, mfc="white", mew=1.2, label="error down to 1%")
c.legend(loc="lower right", fontsize=7.5, borderaxespad=0.2)
c.set_box_aspect(H / W)
panel(c, "c", "Convergence", "two-state MDP of Figure 1, two discounts")

save(fig, "markov-decision-processes-value-iteration")
print("n states", n, "V*(start)", Vstar[idx[(4, 0)]], "V4(start)", Vs[K][idx[(4, 0)]])
for g, k01, k_pol, vstar, first in rows:
    print(f"two-state gamma {g}: V* {vstar}; 1% after {k01} sweeps; policy final from sweep {k_pol}; V1..3 {first}")
print("gridworld 1% after", k01_grid)
pol_same = np.all(pis[:, ~terminal] == pistar[~terminal], axis=1)
print("gridworld greedy policy final from sweep", int(np.where(~pol_same)[0].max() + 2))
print("cells with nonzero V_4:", int((Vs[K][~terminal] > 1e-9).sum()), "of", int((~terminal).sum()))
