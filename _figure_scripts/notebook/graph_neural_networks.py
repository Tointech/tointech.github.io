"""Graph Neural Networks note: Zachary's karate club (shipped with networkx).

a: the graph, coloured by the club each member joined after the split.
b: output of an untrained 3-layer GCN with random weights and one-hot inputs (as in Kipf & Welling, App. A).
c: over-smoothing: repeated propagation with the normalized adjacency makes all node vectors parallel.
"""
import networkx as nx

from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

G = nx.karate_club_graph()
n = G.number_of_nodes()
club = np.array([G.nodes[i]["club"] == "Officer" for i in G]).astype(int)  # 0: Mr. Hi, 1: Officer
cols = np.where(club == 1, C["orange"], C["blue"])

A = nx.to_numpy_array(G, weight=None)  # unweighted adjacency
At = A + np.eye(n)
d = At.sum(1)
Ah = At / np.sqrt(np.outer(d, d))  # D^-1/2 (A + I) D^-1/2


def glorot(rng, a, b):
    r = np.sqrt(6 / (a + b))
    return rng.uniform(-r, r, (a, b))


def random_gcn(seed):
    rng = np.random.default_rng(seed)
    H = np.eye(n)  # one-hot node identities as input features
    for a, b in [(n, 4), (4, 4), (4, 2)]:
        H = np.tanh(Ah @ H @ glorot(rng, a, b))
    return H


def linear_sep(Z):
    """Fraction of nodes a least-squares linear classifier on Z puts in the right club."""
    Zb = np.c_[Z, np.ones(len(Z))]
    w = np.linalg.lstsq(Zb, 2 * club - 1, rcond=None)[0]
    return ((Zb @ w > 0) == club).mean()


seeds = range(200)
acc = np.array([linear_sep(random_gcn(s)) for s in seeds])
acc_rand = np.array([linear_sep(np.random.default_rng(s).normal(size=(n, 2))) for s in seeds])
SHOW = 1
Z = random_gcn(SHOW)

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: the graph
pos = nx.spring_layout(G, seed=3)
P = np.array([pos[i] for i in G])
for u, v in G.edges():
    a.plot(*P[[u, v]].T, color=LIGHT, lw=0.6, zorder=1)
a.scatter(*P.T, s=36, c=cols, edgecolor="white", lw=0.5, zorder=2)
a.scatter(*P[[0, 33]].T, s=110, facecolor="none", edgecolor="black", lw=0.9, zorder=3)  # the two leaders
a.set_axis_off()
a.set_aspect("equal")
panel(a, "a", "A real small graph", f"{n} members, {G.number_of_edges()} friendships; ringed: leaders")

# b: random GCN embedding
for u, v in G.edges():
    b.plot(*Z[[u, v]].T, color=LIGHT, lw=0.4, zorder=1)
b.scatter(*Z.T, s=30, c=cols, edgecolor="white", lw=0.5, zorder=2)
b.set_xlabel("output 1")
b.set_ylabel("output 2")
b.text(0.03, 0.03, f"linearly separated: {acc[SHOW]:.0%} (this seed)\nmedian of 200 seeds: {np.median(acc):.0%}\n"
       f"random 2D points: {np.median(acc_rand):.0%}", transform=b.transAxes, va="bottom", fontsize=7.5,
       bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=3)
panel(b, "b", "Untrained 3-layer GCN", "random weights, one-hot inputs, 2 outputs")

# c: over-smoothing
ks = np.unique(np.round(np.geomspace(1, 128, 40)).astype(int))
same = (club[:, None] == club[None, :]) & ~np.eye(n, dtype=bool)
diff = club[:, None] != club[None, :]
win, btw = [], []
H = np.eye(n)
Hk = {}
M = np.eye(n)
for k in range(1, ks.max() + 1):
    M = Ah @ M
    if k in ks:
        Hn = M / np.linalg.norm(M, axis=1, keepdims=True)
        S = Hn @ Hn.T
        win.append(S[same].mean())
        btw.append(S[diff].mean())
win, btw = np.array(win), np.array(btw)
c.fill_between(ks, btw, win, color=C["green"], alpha=0.15, lw=0)
c.plot(ks, win, color="black", label="same club")
c.plot(ks, btw, color=GREY, ls="--", label="different clubs")
kbest = ks[np.argmax(win - btw)]
c.axvline(kbest, color=LIGHT, lw=0.8)
c.text(kbest * 1.1, 0.04, f"largest gap\nat k = {kbest}", fontsize=7.5)
c.set_xscale("log")
c.set_xticks([1, 2, 4, 8, 16, 32, 64, 128], ["1", "2", "4", "8", "16", "32", "64", "128"])
c.set_ylim(0, 1.03)
c.set_xlabel("propagation steps k")
c.set_ylabel("mean cosine similarity")
c.legend(loc="center right")
panel(c, "c", "Over-smoothing", "rows of Âᵏ: pairs of members, by club")

save(fig, "graph-neural-networks-karate")
print("acc show", acc[SHOW], "median", np.median(acc), "rand", np.median(acc_rand), "kbest", kbest)
print(dict(zip(ks.tolist(), np.round(win - btw, 3).tolist())))
