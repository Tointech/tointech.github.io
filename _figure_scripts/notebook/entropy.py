"""Entropy note: letter statistics of real English text (tiny-shakespeare)."""
import heapq
import re
from collections import Counter

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

# data: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt (cached)
raw = open(DATA / "tinyshakespeare.txt", encoding="utf-8").read().lower()
text = re.sub(r"[^a-z]+", " ", raw).strip()  # 27 symbols: a-z and one space between words
N = len(text)
alphabet = " abcdefghijklmnopqrstuvwxyz"
cnt = Counter(text)
p = np.array([cnt[ch] / N for ch in alphabet])
H = -(p * np.log2(p)).sum()
Hmax = np.log2(27)

# Huffman code lengths
heap = [(cnt[ch], i, (ch,)) for i, ch in enumerate(alphabet)]
heapq.heapify(heap)
length = {ch: 0 for ch in alphabet}
k = len(heap)
while len(heap) > 1:
    c1, _, s1 = heapq.heappop(heap)
    c2, _, s2 = heapq.heappop(heap)
    for ch in s1 + s2:
        length[ch] += 1
    heapq.heappush(heap, (c1 + c2, k, s1 + s2))
    k += 1
Lh = np.array([length[ch] for ch in alphabet])
avg_len = (p * Lh).sum()

fig, (a, b, c) = new_figure(1, 3, height=3.4, gridspec_kw=dict(width_ratios=[1.35, 1, 1]))

# a: frequencies sorted
order = np.argsort(p)[::-1]
labels = ["␣" if alphabet[i] == " " else alphabet[i] for i in order]
a.bar(np.arange(27), p[order], color=C["blue"], width=0.75)
a.axhline(1 / 27, color=C["orange"], lw=1.2, ls="--")
a.text(26.4, 1 / 27 + 0.004, "uniform, 1/27", color=C["orange"], fontsize=8, ha="right")
a.set_xticks(np.arange(27))
a.set_xticklabels(labels, fontsize=7.5)
a.tick_params(axis="x", length=0, pad=2)
a.set_xlim(-0.7, 26.7)
a.set_ylabel("probability p(x)")
a.set_xlabel("symbol (␣ = space)")
a.text(0.97, 0.80, f"H(p) = {H:.2f} bits\nuniform: log₂ 27 = {Hmax:.2f} bits", transform=a.transAxes, ha="right", va="top", fontsize=8.5)
panel(a, "a", "Letters are not uniform", f"{N / 1e6:.2f} million characters of Shakespeare")

# b: Huffman length vs surprise
s = -np.log2(p)
b.plot([1.5, 13], [1.5, 13], color=LIGHT, lw=0.9)
b.scatter(s, Lh, s=14, color=C["blue"], zorder=3)

def lab(chars, dx, dy, ha="left"):
    i = alphabet.index(chars[0])
    txt = ", ".join("␣" if ch == " " else ch for ch in chars)
    b.annotate(txt, (s[i], Lh[i]), xytext=(dx, dy), textcoords="offset points", fontsize=8, ha=ha, va="center")


lab(" ", 7, 0)
lab("e", -7, 0, "right")
lab("v", 6, 0)
lab("k", 6, 0)
lab("jqxz", -7, 0, "right")
b.set_xlabel("surprise −log₂ p(x) (bits)")
b.set_ylabel("Huffman codeword length (bits)")
b.text(0.04, 0.96, f"average length {avg_len:.2f} bits\nentropy {H:.2f} bits", transform=b.transAxes, va="top", fontsize=8.5)
panel(b, "b", "Code length ≈ surprise", "one optimal prefix code for these 27 symbols")

# c: conditional entropy given the previous k characters
split = int(0.9 * N)
train, test = text[:split], text[split:]
ks = np.arange(0, 7)
h_in, h_out = [], []
for kk in ks:
    ctx = Counter(text[i - kk:i + 1] for i in range(kk, N))
    ctx_marg = Counter()
    for gram, v in ctx.items():
        ctx_marg[gram[:-1]] += v
    tot = sum(ctx.values())
    h = -sum(v / tot * np.log2(v / ctx_marg[g[:-1]]) for g, v in ctx.items())
    h_in.append(h)
    # held out: model trained on the first 90%, add-alpha smoothing, scored on the last 10%
    tr = Counter(train[i - kk:i + 1] for i in range(kk, len(train)))
    trm = Counter()
    for gram, v in tr.items():
        trm[gram[:-1]] += v
    alpha = 0.05
    ll = 0.0
    for i in range(kk, len(test)):
        g = test[i - kk:i + 1]
        ll += np.log2((tr.get(g, 0) + alpha) / (trm.get(g[:-1], 0) + 27 * alpha))
    h_out.append(-ll / (len(test) - kk))
c.plot(ks, h_in, "o-", color=C["blue"], ms=4, label="H(Xₜ | previous k), in-sample")
c.plot(ks, h_out, "s--", color=C["orange"], ms=4, label="held-out cross-entropy")
c.axhline(Hmax, color=LIGHT, lw=0.9)
c.text(6, Hmax - 0.08, "log₂ 27", color=GREY, fontsize=8, ha="right", va="top")
c.set_ylim(0, 5)
c.set_xlabel("characters of context k")
c.set_ylabel("bits per character")
c.legend(loc="lower left", handlelength=1.6)
panel(c, "c", "Context removes uncertainty", "conditional entropy of the next character")

print("N", N, "H", H, "Hmax", Hmax, "avg huffman", avg_len, "p space", p[0], "p e", p[alphabet.index("e")],
      "z", p[alphabet.index("z")], "len space", length[" "], "len e", length["e"], "len z", length["z"],
      "h_in", np.round(h_in, 3), "h_out", np.round(h_out, 3))
save(fig, "entropy-shakespeare-letters")
