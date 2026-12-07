"""Matrices note: the running example's matrices applied to a real photograph (scikit-learn sample image)."""
from sklearn.datasets import load_sample_image

from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

img = load_sample_image("china.jpg").astype(float) / 255  # 427 x 640 x 3
h, w, _ = img.shape
s = min(h, w)
img = img[:s, (w - s) // 2:(w - s) // 2 + s][::-1]  # square crop; flip rows so row index grows with y

A = np.array([[2.0, -1.0], [1.0, 1.0]])
B = np.array([[0.0, -1.0], [1.0, 0.0]])  # rotate by 90 degrees


def warp(M, lim, res=700):
    """Image of the unit square [0,1]^2 (holding the photo) under M, sampled on a grid by inverting M."""
    g = np.linspace(-lim, lim, res)
    X, Y = np.meshgrid(g, g)
    P = np.linalg.solve(M, np.stack([X.ravel(), Y.ravel()]))
    u, v = P
    inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    out = np.ones((res * res, 3))
    iu = np.clip((u * s).astype(int), 0, s - 1)
    iv = np.clip((v * s).astype(int), 0, s - 1)
    out[inside] = img[iv[inside], iu[inside]]
    return out.reshape(res, res, 3)


XL, YL = (-3.15, 2.15), (-1.15, 2.15)  # same scale in every panel
fig, axes = new_figure(1, 4, height=2.6, gridspec_kw=dict(width_ratios=[1.7, 5.3, 5.3, 5.3]))
fig.subplots_adjust(wspace=0.12)
lim = 3.2
square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]).T
cases = [
    (np.eye(2), "a", "x", "the photo"),
    (A, "b", "Ax", "e₁ → (2, 1), e₂ → (−1, 1)"),
    (A @ B, "c", "ABx", "first rotate by 90° (B), then A"),
    (B @ A, "d", "BAx", "first A, then rotate by 90° (B)"),
]
for ax, (M, letter, title, desc) in zip(axes, cases):
    ax.imshow(warp(M, lim), extent=[-lim, lim, -lim, lim], origin="lower", interpolation="bilinear")
    ax.axhline(0, color=LIGHT, lw=0.6, zorder=0)
    ax.axvline(0, color=LIGHT, lw=0.6, zorder=0)
    q = M @ square
    ax.plot(q[0], q[1], color="black", lw=0.8)
    for e, col, nm in [(M[:, 0], C["orange"], "e₁"), (M[:, 1], C["blue"], "e₂")]:
        ax.annotate("", xy=e, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, mutation_scale=9))
    if letter == "a":
        ax.text(0.04, 0.03, "area 1", transform=ax.transAxes, fontsize=8, color=GREY)
    else:
        M_str = {"b": "A = [2 −1; 1 1]", "c": "AB = [−1 −2; 1 −1]", "d": "BA = [−1 −1; 2 −1]"}[letter]
        right = letter != "b"
        ax.text(0.97 if right else 0.03, 0.03, f"{M_str}\narea × {np.linalg.det(M):.0f}", transform=ax.transAxes,
                fontsize=8, ha="right" if right else "left", va="bottom")
    ax.set_xlim(*((-0.35, 1.35) if letter == "a" else XL))
    ax.set_ylim(*YL)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1] if letter == "a" else [-3, -2, -1, 0, 1, 2])
    ax.set_yticks([-1, 0, 1, 2])
    if letter != "a":
        ax.set_yticklabels([])
        ax.plot(square[0], square[1], color=GREY, lw=0.7, ls="--")
    panel(ax, letter, title, desc)
print("AB", A @ B, "BA", B @ A, "dets", np.linalg.det(A), np.linalg.det(A @ B), np.linalg.det(B @ A))
save(fig, "matrices-photo-transforms")
