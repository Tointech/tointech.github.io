"""SVD note: rank-k approximations of a real photograph (scikit-learn sample image) and its singular-value spectrum,
compared with simulated noise."""
from sklearn.datasets import load_sample_image

from nbstyle import C, GREY, new_figure, np, panel, save

rgb = load_sample_image("china.jpg").astype(float) / 255  # 427 x 640 x 3
h, w, _ = rgb.shape
s = min(h, w)
A = (rgb[:, (w - s) // 2:(w - s) // 2 + s] @ np.array([0.299, 0.587, 0.114]))  # 427 x 427 grayscale in [0, 1]
m, n = A.shape
U, sig, Vt = np.linalg.svd(A, full_matrices=False)
normA = np.linalg.norm(A)

rng = np.random.default_rng(0)
noise_sd = 0.1
N = rng.normal(0, noise_sd, A.shape)  # simulated noise
sigN = np.linalg.svd(N, compute_uv=False)
An = A + N
Un, sn, Vtn = np.linalg.svd(An, full_matrices=False)

ks = np.arange(1, n + 1)
# relative error of A_k, directly from the reconstruction and from Eckart-Young (tail of the spectrum)
tail = np.sqrt(np.maximum(np.cumsum((sig ** 2)[::-1])[::-1] - sig ** 2, 0))  # sqrt(sum_{i>k} sigma_i^2) for k = 1..n
ey = tail / normA
check_k = [1, 2, 5, 10, 20, 50, 100, 200, 300, 400]
direct = []
for k in check_k:
    Ak = (U[:, :k] * sig[:k]) @ Vt[:k]
    direct.append(np.linalg.norm(A - Ak) / normA)
print("max |direct - EY|", max(abs(d - ey[k - 1]) for d, k in zip(direct, check_k)))
# denoising: error of the rank-k approximation of the noisy photo, measured against the clean one
den = []
for k in ks:
    Ak = (Un[:, :k] * sn[:k]) @ Vtn[:k]
    den.append(np.linalg.norm(A - Ak) / normA)
den = np.array(den)
kbest = int(ks[den.argmin()])
print("noisy photo rel err vs clean:", np.linalg.norm(N) / normA, "best k", kbest, "err", den.min())
print("sigma1 photo", sig[0], "sigma_n", sig[-1], "noise sigma1", sigN[0], "sigma_n", sigN[-1],
      "MP edge", noise_sd * (np.sqrt(m) + np.sqrt(n)))
energy = np.cumsum(sig ** 2) / np.sum(sig ** 2)
for k in [1, 5, 20, 50]:
    print(f"k={k}: stored {k * (m + n + 1)} of {m * n} = {k * (m + n + 1) / (m * n):.3f}, rel err {ey[k - 1]:.4f}, "
          f"energy {energy[k - 1]:.4f}, sigma_k {sig[k - 1]:.2f}")
print("k where photo sigma below noise sigma1:", int(np.argmax(sig < sigN[0])) + 1)
print("photo sigma_50/sigma_1", sig[49] / sig[0], "noise sigma_50/sigma_1", sigN[49] / sigN[0],
      "noise sigma at n/2 / sigma1", sigN[n // 2 - 1] / sigN[0], "photo", sig[n // 2 - 1] / sig[0])
print("noise energy in top 50:", np.sum(sigN[:50] ** 2) / np.sum(sigN ** 2))

fig, axes = new_figure(1, 5, height=3.3)
W, H = fig.get_size_inches()
bot, top = 0.62 / H, 2.62 / H  # axes bottom/top in figure fractions
def place(ax, x0, wd):
    ax.set_position([x0 / W, bot, wd / W, top - bot])
place(axes[0], 0.6, 1.85)
place(axes[1], 3.2, 1.85)
for i, ax in enumerate(axes[2:]):
    place(ax, 5.35 + i * 1.6, 1.5)

ax = axes[0]
ax.semilogy(ks, sig, color=C["blue"], lw=1.4, label="photo")
ax.semilogy(ks, sigN, color=C["orange"], lw=1.4, label=f"noise, sd {noise_sd}")
ax.set_xlabel("index i")
ax.set_ylabel("singular value σᵢ")
ax.set_xlim(0, n)
ax.legend(frameon=False, fontsize=8, loc="lower left")
panel(ax, "a", "Spectrum", "photo falls steeply, noise slowly")

ax = axes[1]
ax.plot(ks, ey, color=C["blue"], lw=1.4, label="photo (Eckart–Young)")
ax.plot(check_k, direct, "o", ms=3.5, mfc="none", mec="black", mew=0.8, label="photo, measured")
ax.plot(ks, den, color=C["orange"], lw=1.4, label="noisy photo vs clean")
ax.axvline(kbest, color=GREY, lw=0.7, ls="--", ymax=0.5)
ax.text(kbest / 1.12, 0.012, f"best k = {kbest}", fontsize=8, color=GREY, ha="right")
ax.set_xscale("log")
ax.set_xlim(1, n)
ax.set_ylim(0, 0.32)
ax.set_xlabel("rank k")
ax.set_ylabel("relative error ‖A − Aₖ‖ / ‖A‖")
ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.04, 1.04))
panel(ax, "b", "Error of rank k", "photo and noisy photo")

for ax, k, letter in zip(axes[2:], [5, 20, 50], "cde"):
    Ak = (U[:, :k] * sig[:k]) @ Vt[:k]
    ax.imshow(np.clip(Ak, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_anchor("N")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel(f"{k * (m + n + 1) / (m * n):.1%} of the numbers,\nerror {ey[k - 1]:.1%}", fontsize=8)
    panel(ax, letter, f"Rank {k}", None)
save(fig, "svd-photo-low-rank")
