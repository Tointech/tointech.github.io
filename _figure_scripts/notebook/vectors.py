"""Vectors note: an image is a vector of 64 numbers (scikit-learn's 8x8 handwritten digits)."""
from sklearn.datasets import load_digits

from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

dg = load_digits()
X, y = dg.data, dg.target  # 1797 x 64, pixel values 0..16
n = len(y)

fig, (a, b, c) = new_figure(1, 3, height=3.3, gridspec_kw=dict(width_ratios=[1.2, 1.15, 1]))

# a: one image and the same numbers as a list
q = 3  # index of the query digit
xq = X[q]
a.bar(np.arange(1, 65), xq, color=C["blue"], width=0.8)
for r in range(1, 8):
    a.axvline(8 * r + 0.5, color=LIGHT, lw=0.6, zorder=0)
a.set_xlim(0.3, 64.7)
a.set_ylim(0, 27)
a.set_yticks([0, 4, 8, 12, 16])
a.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
a.set_xlabel("component i (row by row through the image)")
a.set_ylabel("xᵢ (ink, 0 to 16)")
ins = a.inset_axes([0.02, 0.58, 0.26, 0.42])
ins.imshow(xq.reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
ins.set_xticks([])
ins.set_yticks([])
for sp in ins.spines.values():
    sp.set_visible(True)
    sp.set_linewidth(0.6)
a.text(0.31, 0.93, f"x ∈ ℝ⁶⁴, a handwritten {y[q]}\n‖x‖ = {np.linalg.norm(xq):.1f}", transform=a.transAxes, va="top", fontsize=8.5)
panel(a, "a", "An image is a vector", "8 × 8 pixels read out as 64 numbers")

# b: linear combinations: class means and the difference of two means
means = np.array([X[y == k].mean(0) for k in range(10)])
canvas = np.full((32, 44), np.nan)
for k in range(10):
    r, cc = divmod(k, 5)
    canvas[r * 10:r * 10 + 8, cc * 9:cc * 9 + 8] = means[k].reshape(8, 8)
cmap = __import__("matplotlib").cm.gray_r.copy()
cmap.set_bad("white")
b.set_anchor("N")
b.set_xticks([])
b.set_yticks([])
for k in range(10):
    r, cc = divmod(k, 5)
    b.text(cc * 9 + 3.5, r * 10 + 7.8, f"n = {np.sum(y == k)}", ha="center", va="top", fontsize=7.5, color=GREY)
combos = [(xq, "x"), (0.5 * xq + 0.5 * means[3], "½x+½m₃"), (means[3], "m₃"),
          (0.5 * means[3] + 0.5 * means[8], "½m₃+½m₈"), (means[8], "m₈")]
for cc, (img, lab) in enumerate(combos):
    canvas[22:30, cc * 9:cc * 9 + 8] = img.reshape(8, 8)
    b.text(cc * 9 + 3.5, 29.8, lab, ha="center", va="top", fontsize=7.5)
b.axhline(20.4, color=LIGHT, lw=0.6)
b.imshow(canvas, cmap=cmap, vmin=0, vmax=16)
b.set_ylim(32, -0.5)
for sp in b.spines.values():
    sp.set_visible(False)
counts = np.bincount(y)
panel(b, "b", "Linear combinations", "class means mₖ = (1/n)(x₁ + … + xₙ), and mixes")

# c: nearby vectors are similar digits
D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
np.fill_diagonal(D, np.inf)
nn = D.argmin(1)
acc = np.mean(y[nn] == y)
d_same = D[q][(y == y[q]) & (np.arange(n) != q)]
d_other = D[q][y != y[q]]
bins = np.linspace(0, 75, 38)
c.hist(d_other, bins=bins, color=LIGHT, lw=0, label=f"other digits ({len(d_other)})")
c.hist(d_same, bins=bins, color=C["blue"], lw=0, alpha=0.85, label=f"other {y[q]}s ({len(d_same)})")
c.set_xlabel(f"distance ‖x − x′‖ from the {y[q]} in a")
c.set_ylabel("number of images")
c.set_ylim(0, 245)
c.legend(loc="upper left")
c.text(0.03, 0.74, f"nearest neighbour\nhas the same label\nfor {100 * acc:.1f}% of all\n{n} images", transform=c.transAxes,
       ha="left", va="top", fontsize=8.5)
panel(c, "c", "Similar means nearby", "Euclidean distances in ℝ⁶⁴")

print("query label", y[q], "norm", np.linalg.norm(xq), "counts", counts, "1nn acc", acc, "median same", np.median(d_same),
      "median other", np.median(d_other), "frac same among 20 nearest", np.mean(y[np.argsort(D[q])[:20]] == y[q]))
save(fig, "vectors-digits")
