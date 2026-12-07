"""Vim note: how many keystrokes it takes to reach a word, with and without Vim's motions (computed).

Text: train.py of karpathy/nanoGPT (MIT licence), commit pinned below, a real 336-line training script.
For 600 random (cursor, target) pairs, the target being the start of a word within 30 lines of the cursor, the
fewest keystrokes that move the cursor onto the target are found by a shortest-path search over all cursor positions
(Dijkstra with a bucket queue; every key costs 1). Three keyboards:
  arrows:  h j k l only (j/k keep the column, clamped to the line length)
  motions: also counts (5j, 3w; one key per digit), w b e, 0 ^ $, and f/F/t/T{char} on the current line
  search:  also /pattern<Enter>: the shortest prefix of the text at the target whose first match after the
           cursor (wrapping at the end) is the target; cost = len(prefix) + 2
Simplifications: Vim's remembered column for j/k, WORD motions, H/M/L, gg/G and marks are left out, so the motion
counts are upper bounds for a fluent user.
"""
import bisect
import subprocess

from nbstyle import C, DATA, GREY, new_figure, np, panel, save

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


def ch(p):
    l, c = p
    return lines[l][c] if lens[l] else "\n"


starts, ends = [], []
for i, p in enumerate(pos):
    l, c = p
    if lens[l] == 0:
        starts.append(i)
        ends.append(i)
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


def neighbours(i, full):
    l, c = pos[i]
    L = lens[l]
    out = []
    if c > 0:
        out.append((i - 1, 1))
    if c + 1 < L:
        out.append((i + 1, 1))
    for n in range(1, MAXD + 6 if full else 2):  # counted j and k
        cost = 1 + ndig(n)
        for l2 in (l + n, l - n):
            if 0 <= l2 < NL:
                out.append((index[(l2, min(c, max(0, lens[l2] - 1)))], cost))
    if not full:
        return out
    for n in range(1, 10):
        for j in word_moves(i, n):
            out.append((j, 1 + ndig(n)))
    if L:
        first = len(lines[l]) - len(lines[l].lstrip()) if lines[l].strip() else 0
        out += [(index[(l, 0)], 1), (index[(l, min(first, L - 1))], 1), (index[(l, L - 1)], 1)]
        seen_r, seen_l = set(), set()
        for c2 in range(c + 1, L):  # f{x} and t{x}: first occurrence to the right
            x = lines[l][c2]
            if x not in seen_r:
                seen_r.add(x)
                out.append((i + (c2 - c), 2))
                if c2 - 1 > c:
                    out.append((i + (c2 - c) - 1, 2))
        for c2 in range(c - 1, -1, -1):  # F{x} and T{x}
            x = lines[l][c2]
            if x not in seen_l:
                seen_l.add(x)
                out.append((i - (c - c2), 2))
                if c2 + 1 < c:
                    out.append((i - (c - c2) + 1, 2))
    return out


def shortest(src, dst, full):
    """Fewest keys from src to dst (bucket-queue Dijkstra, integer costs)."""
    if src == dst:
        return 0
    best = {src: 0}
    buckets = [[src]]
    d = 0
    while d < len(buckets):
        for i in buckets[d]:
            if best.get(i) != d:
                continue
            if i == dst:
                return d
            for j, w in neighbours(i, full):
                nd = d + w
                if nd < best.get(j, 1 << 30):
                    best[j] = nd
                    while len(buckets) <= nd:
                        buckets.append([])
                    buckets[nd].append(j)
        d += 1
    return None


flat = "\n".join(lines)
offset = np.cumsum([0] + [n + 1 for n in lens])  # char offset of each line start in `flat`


def search_cost(src, dst):
    a = offset[pos[src][0]] + pos[src][1]
    b = offset[pos[dst][0]] + pos[dst][1]
    for k in range(1, 40):
        pat = flat[b:b + k]
        hit = flat.find(pat, a + 1)
        if hit == -1:
            hit = flat.find(pat)  # wrap around
        if hit == b:
            return k + 2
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

res = {"arrows": [], "motions": [], "search": [], "dist": []}
for s, t in pairs:
    a = shortest(s, t, False)
    m = shortest(s, t, True)
    q = search_cost(s, t)
    res["arrows"].append(a)
    res["motions"].append(m)
    res["search"].append(min(m, q) if q else m)
    res["dist"].append(abs(pos[t][0] - pos[s][0]))
for k in res:
    res[k] = np.array(res[k])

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
      "share arrows > 71:", np.mean(res["arrows"] > 71).round(3))
