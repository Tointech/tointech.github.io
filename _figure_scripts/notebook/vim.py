"""Vim note: how many keystrokes it takes to reach a word, with and without Vim's motions (computed).

Text: train.py of karpathy/nanoGPT (MIT licence), commit pinned below, a real 336-line training script.
For 600 random (cursor, target) pairs, the target being the start of a word within 30 lines of the cursor, the
fewest keystrokes that move the cursor onto the target are found by a shortest-path search (Dijkstra; every key
costs 1). Three keyboards:
  arrows:  h j k l only
  motions: also counts (5j, 3w; one key per digit), w b e, 0 ^ $, and f/F/t/T{char} on the current line
  search:  also /pattern<Enter>: the shortest prefix of the text at the target whose first match after the
           cursor (wrapping at the end) is the target; cost = keys typed for the prefix + 2
As in Vim, j and k remember the column they started from: a shorter line on the way shows the cursor at its end but
does not change that column, and after $ they stay at the line ends. So the search runs over states (line, wanted
column) next to the screen positions. The key sequences found for the 600 trips, with each keyboard, were replayed in
Vim 9.1, and every one ended on its target.
Simplifications: WORD motions, H/M/L, gg/G and marks are left out, so the motion counts are upper bounds for a fluent
user.
"""
import bisect
import subprocess

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from nbstyle import C, DATA, new_figure, np, panel, save

SRC = DATA / "nanogpt_train.py"
URL = "https://raw.githubusercontent.com/karpathy/nanoGPT/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py"
if not SRC.exists():
    subprocess.run(["curl", "-sSfL", "-o", str(SRC), URL], check=True)
lines = SRC.read_text().split("\n")
if lines and lines[-1] == "":
    lines.pop()
NL = len(lines)
MAXD = 30


def cls(ch):
    return 0 if ch.isspace() else (1 if (ch.isalnum() or ch == "_") else 2)


# cursor positions in file order; an empty line has one position (col 0)
pos = [(l, c) for l in range(NL) for c in range(max(1, len(lines[l])))]
index = {p: i for i, p in enumerate(pos)}
lens = [len(s) for s in lines]
END = max(lens)  # the wanted column after $: stay at the end of every line
WIDTH = END + 1  # wanted columns per line, 0 .. END

starts, ends = [], []
for i, (l, c) in enumerate(pos):
    if lens[l] == 0:
        starts.append(i)  # an empty line counts as a word for w and b, but e does not stop there
        continue
    k = cls(lines[l][c])
    if k == 0:
        continue
    prev = cls(lines[l][c - 1]) if c > 0 else 0
    nxt = cls(lines[l][c + 1]) if c + 1 < lens[l] else 0
    if prev != k:
        starts.append(i)
    if nxt != k:
        ends.append(i)


def word_moves(i, n):
    """Positions after n presses of w, b, e from flat index i."""
    out = []
    k = bisect.bisect_right(starts, i)
    if k + n - 1 < len(starts):
        out.append(starts[k + n - 1])
    k = bisect.bisect_left(starts, i)
    if k - n >= 0:
        out.append(starts[k - n])
    k = bisect.bisect_right(ends, i)
    if k + n - 1 < len(ends):
        out.append(ends[k + n - 1])
    return out


def ndig(n):
    return 0 if n == 1 else len(str(n))


def state(l, want):
    """Graph node of the state (line, wanted column); nodes 0 .. len(pos) - 1 are the screen positions."""
    return len(pos) + l * WIDTH + want


def moves(i, full):
    """{state: keys} for every motion except j and k, from screen position i. Each one resets the wanted column."""
    l, c = pos[i]
    L = lens[l]
    out = {}

    def add(l2, want, cost):
        node = state(l2, want)
        out[node] = min(cost, out.get(node, cost))

    if c > 0:
        add(l, c - 1, 1)
    if c + 1 < L:
        add(l, c + 1, 1)
    if not full:
        return out
    for n in range(1, 10):
        for j in word_moves(i, n):
            add(*pos[j], 1 + ndig(n))
    if L:
        first = len(lines[l]) - len(lines[l].lstrip()) if lines[l].strip() else 0
        add(l, 0, 1)
        add(l, min(first, L - 1), 1)
        add(l, END, 1)
        seen_r, seen_l = set(), set()
        for c2 in range(c + 1, L):  # f{x} and t{x}: first occurrence to the right
            x = lines[l][c2]
            if x not in seen_r:
                seen_r.add(x)
                add(l, c2, 2)
                if c2 - 1 > c:
                    add(l, c2 - 1, 2)
        for c2 in range(c - 1, -1, -1):  # F{x} and T{x}
            x = lines[l][c2]
            if x not in seen_l:
                seen_l.add(x)
                add(l, c2, 2)
                if c2 + 1 < c:
                    add(l, c2 + 1, 2)
    return out


EPS = 1e-4  # cost of the edge from a state to the screen position it shows; rounded away at the end


def graph(full):
    """Edges: screen position -> state (moves), state -> state (j and k, which keep the wanted column),
    state -> the screen position it shows (the wanted column, or the last one if the line is shorter)."""
    edges = np.array([(i, j, w) for i in range(len(pos)) for j, w in moves(i, full).items()])
    I, J, V = [edges[:, 0]], [edges[:, 1]], [edges[:, 2].astype(float)]
    st = np.arange(NL * WIDTH)
    l, want = st // WIDTH, st % WIDTH
    first_col = np.array([index[(k, 0)] for k in range(NL)])
    I.append(len(pos) + st)
    J.append(first_col[l] + np.minimum(want, np.maximum(np.array(lens)[l], 1) - 1))
    V.append(np.full(len(st), EPS))
    for n in range(1, MAXD + 6 if full else 2):  # counted j and k
        for d in (n, -n):
            ok = (l + d >= 0) & (l + d < NL)
            I.append(len(pos) + st[ok])
            J.append(len(pos) + st[ok] + d * WIDTH)
            V.append(np.full(ok.sum(), 1.0 + ndig(n)))
    size = len(pos) + len(st)
    return csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(size, size))


def shortest(pairs, full, limit):
    """Fewest keys for every (cursor, target) pair; paths longer than limit are not explored."""
    g = graph(full)
    out = []
    for k in range(0, len(pairs), 50):
        s, t = np.array(pairs[k:k + 50]).T
        d = dijkstra(g, indices=[state(*pos[i]) for i in s], limit=limit)[np.arange(len(s)), t]
        assert np.isfinite(d).all(), "raise the limit"
        out.append(np.rint(d))
    return np.concatenate(out).astype(int)


flat = "\n".join(lines)
offset = np.cumsum([0] + [n + 1 for n in lens])  # char offset of each line start in `flat`


def typed(text):
    """The keys to type after / to find this literal text: characters with a special meaning need a backslash."""
    out = ""
    for j, x in enumerate(text):
        special = (x in ".~\\/" or (x == "*" and j > 0) or (x == "[" and "]" in text[j + 1:])
                   or (x == "^" and j == 0) or (x == "$" and j == len(text) - 1))
        out += "\\" + x if special else x
    return out


def search_cost(src, dst):
    a = offset[pos[src][0]] + pos[src][1]
    b = offset[pos[dst][0]] + pos[dst][1]
    for k in range(1, lens[pos[dst][0]] - pos[dst][1] + 1):  # prefixes that stay on the target's line
        pat = flat[b:b + k]
        hit = flat.find(pat, a + 1)
        if hit == -1:
            hit = flat.find(pat)  # wrap around
        if hit == b:
            return len(typed(pat)) + 2
    return None


rng = np.random.default_rng(0)
pairs = []
while len(pairs) < 600:
    s = int(rng.integers(len(pos)))
    tl = pos[s][0] + int(rng.integers(-MAXD, MAXD + 1))
    cand = [t for t in starts if pos[t][0] == tl and lens[tl]]
    if not cand:
        continue
    t = int(rng.choice(cand))
    if t != s:
        pairs.append((s, t))

res = {"arrows": shortest(pairs, False, 200), "motions": shortest(pairs, True, 9)}
found = [search_cost(s, t) or 99 for s, t in pairs]
res["search"] = np.minimum(res["motions"], found)
res["dist"] = np.array([abs(pos[t][0] - pos[s][0]) for s, t in pairs])

fig, (a, b) = new_figure(1, 2, height=3.4)
fig.subplots_adjust(wspace=0.3)
sty = {"arrows": (C["red"], "h j k l only"), "motions": (C["blue"], "+ counts, w b e, 0 ^ $, f t")}
# (the /search keyboard is computed and printed below; it shortens few of these short trips, so it is not drawn)

# a: distribution of keystrokes
for k, (col, lab) in sty.items():
    v = np.sort(res[k])
    a.step(v, np.arange(1, len(v) + 1) / len(v) * 100, where="post", color=col)
a.set_xscale("log")
a.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
a.set_xlabel("keystrokes to put the cursor on the target word")
a.set_ylabel("share of the 600 trips (%)")
a.text(6.5, 90, f"with motions\nmedian {np.median(res['motions']):.0f}", color=C["blue"], fontsize=8, va="top")
a.text(38, 30, f"h j k l only\nmedian {np.median(res['arrows']):.0f}", color=C["red"], fontsize=8, va="top")
panel(a, "a", "Keystrokes per trip", "cursor to a random word start up to 30 lines away")

# b: median vs line distance
bins = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30)]
xc = np.array([(lo + hi) / 2 for lo, hi in bins])
for k, (col, lab) in sty.items():
    med = [np.median(res[k][(res["dist"] >= lo) & (res["dist"] <= hi)]) for lo, hi in bins]
    b.plot(xc, med, "o-", color=col, ms=4, label=lab)
b.set_xlabel("lines between cursor and target")
b.set_ylabel("median keystrokes")
b.set_ylim(0, None)
b.legend(loc="upper left")
panel(b, "b", "Distance costs arrows, not motions", "medians in bins of line distance")

save(fig, "vim-keystrokes")
for k in res:
    if k == "dist":
        continue
    print(k, "median", np.median(res[k]), "mean", res[k].mean().round(1), "p90", np.percentile(res[k], 90))
print("search used (strictly better than motions):", np.mean(res["search"] < res["motions"]).round(3))
print("lines", NL, "positions", len(pos), "word starts", len(starts))
for (lo, hi) in bins:
    msk = (res["dist"] >= lo) & (res["dist"] <= hi)
    print(lo, hi, msk.sum(), [np.median(res[k][msk]) for k in ("arrows", "motions", "search")])
print("range arrows", res["arrows"].min(), res["arrows"].max(), "motions", res["motions"].min(), res["motions"].max(),
      "share arrows >= 54:", np.mean(res["arrows"] >= 54).round(3))
