"""Cosine Similarity note: word-count vectors of real text excerpts (Shakespeare, via tiny-shakespeare).
Each document is an excerpt of one character's lines with a random length; which documents count as neighbours?"""
import re
from collections import Counter

from matplotlib.ticker import NullFormatter, NullLocator

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

raw = open(DATA / "tinyshakespeare.txt", encoding="utf-8").read()
chars = ["ROMEO", "MENENIUS", "DUKE VINCENTIO", "LEONTES", "PETRUCHIO", "KING RICHARD II", "GLOUCESTER", "PROSPERO", "WARWICK"]
words = {c: [] for c in chars}
for blk in raw.split("\n\n"):
    ls = blk.split("\n")
    if ls[0].endswith(":") and ls[0][:-1] in words:
        words[ls[0][:-1]] += re.findall(r"[a-z']+", " ".join(ls[1:]).lower())

rng = np.random.default_rng(0)
docs, lab = [], []
for k, ch in enumerate(chars):  # cut each character's lines into consecutive excerpts of 20-600 words
    w, i = words[ch], 0
    while True:
        L = int(np.exp(rng.uniform(np.log(20), np.log(600))))
        if i + L > len(w):
            break
        docs.append(w[i:i + L])
        lab.append(k)
        i += L
lab = np.array(lab)
m = len(docs)
vocab = {x: i for i, x in enumerate(sorted({x for d in docs for x in d}))}
X = np.zeros((m, len(vocab)))
for r, d in enumerate(docs):
    for x in d:
        X[r, vocab[x]] += 1
length = X.sum(1)

sq = (X**2).sum(1)
G = X @ X.T
E = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * G, 0))
nrm = np.sqrt(sq)
Cs = G / np.outer(nrm, nrm)
En = np.sqrt(np.maximum(2 - 2 * Cs, 0))  # Euclidean distance between unit vectors


def nearest(S, larger):
    S = S.copy()
    np.fill_diagonal(S, -np.inf if larger else np.inf)
    return S.argmax(1) if larger else S.argmin(1)


nnE, nnC, nnEn = nearest(E, False), nearest(Cs, True), nearest(En, False)
acc = {k: np.mean(lab[v] == lab) for k, v in [("E", nnE), ("C", nnC), ("En", nnEn)]}
chance = np.mean([(np.sum(lab == l) - 1) / (m - 1) for l in lab])

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: length of the nearest neighbour vs length of the query
a.loglog([15, 800], [15, 800], color=LIGHT, lw=0.9, zorder=0)
a.scatter(length, length[nnE], s=10, color=C["orange"], alpha=0.8, lw=0, label="Euclidean neighbour")
a.scatter(length, length[nnC], s=10, color=C["blue"], alpha=0.8, lw=0, label="cosine neighbour")
a.set_xlabel("length of the excerpt (words)")
a.set_ylabel("length of its nearest neighbour")
rE = np.corrcoef(np.log(length), np.log(length[nnE]))[0, 1]
rC = np.corrcoef(np.log(length), np.log(length[nnC]))[0, 1]
a.text(0.97, 0.30, "Euclidean", color=C["orange"], transform=a.transAxes, ha="right", fontsize=9)
a.text(0.30, 0.50, "cosine", color=C["blue"], transform=a.transAxes, ha="left", fontsize=9)
panel(a, "a", "Neighbours by length", f"each of {m} excerpts and its nearest one")

# b: one query against every other excerpt
qi = 0  # the first Romeo excerpt
others = np.arange(m) != qi
sm = others & (lab == lab[qi])
b.scatter(length[others & ~sm], Cs[qi][others & ~sm], s=10, color=LIGHT, lw=0, label="other characters")
b.scatter(length[sm], Cs[qi][sm], s=12, color=C["blue"], lw=0, label="other Romeo excerpts")
b.plot(length[nnE[qi]], Cs[qi][nnE[qi]], "o", ms=8, mfc="none", mec=C["orange"], mew=1.4, label="Euclidean nearest")
b.plot(length[nnC[qi]], Cs[qi][nnC[qi]], "o", ms=8, mfc="none", mec=C["blue"], mew=1.4, label="cosine nearest")
b.set_xscale("log")
b.set_xlabel("length of the other excerpt (words)")
b.set_ylabel(f"cosine with the query")
b.legend(loc="lower right", fontsize=7.5, handletextpad=0.2, borderaxespad=0.1)
panel(b, "b", "One query, every candidate", f"query: {int(length[qi])} words of Romeo")

for ax in (a, b):
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([20, 50, 100, 200, 500])
    ax.set_xticklabels(["20", "50", "100", "200", "500"])
a.yaxis.set_minor_locator(NullLocator())
a.yaxis.set_minor_formatter(NullFormatter())
a.set_yticks([20, 50, 100, 200, 500])
a.set_yticklabels(["20", "50", "100", "200", "500"])

# c: nearest neighbour is by the same character
labels = ["Euclidean,\nraw counts", "cosine", "Euclidean,\nunit vectors"]
vals = [acc["E"], acc["C"], acc["En"]]
cols = [C["orange"], C["blue"], C["sky"]]
c.bar(range(3), [100 * v for v in vals], color=cols, width=0.6)
for i, v in enumerate(vals):
    c.text(i, 100 * v + 1.5, f"{100 * v:.0f}%", ha="center", fontsize=8.5)
c.axhline(100 * chance, color=GREY, lw=0.8, ls="--")
c.text(2.35, 100 * chance + 1.5, "chance", color=GREY, fontsize=8, ha="right")
c.set_xticks(range(3))
c.set_xticklabels(labels, fontsize=8)
c.set_ylim(0, 60)
c.set_ylabel("nearest neighbour by same speaker (%)")
panel(c, "c", "Who said it?", f"{len(chars)} characters from different plays")

print("m", m, "per char", np.bincount(lab), "vocab", len(vocab), "acc", acc, "chance", chance, "rE rC", rE, rC,
      "query len", length[qi], "nnE len", length[nnE[qi]], "cos", Cs[qi][nnE[qi]], lab[nnE[qi]], "nnC len", length[nnC[qi]], Cs[qi][nnC[qi]], lab[nnC[qi]],
      "identical nn", np.mean(nnC == nnEn))
save(fig, "cosine-similarity-shakespeare")
