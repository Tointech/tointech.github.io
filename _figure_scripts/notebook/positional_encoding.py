"""Positional Encoding note: GPT-2's learned position table next to the sinusoidal encoding.

Downloads only the 1024 x 768 position-embedding tensor (wpe.weight, 3 MB) of the original GPT-2 small
(openai-community/gpt2 on Hugging Face, MIT licence) with an HTTP range request into the safetensors file,
and caches it as data/gpt2_wpe.npy (gitignored).
"""
import json
import struct
import urllib.request

from nbstyle import C, DATA, GREY, new_figure, np, panel, save

URL = "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors"
CACHE = DATA / "gpt2_wpe.npy"


def fetch(start, end):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": "notebook-figure"})
    with urllib.request.urlopen(req) as r:
        return r.read()


if not CACHE.exists():
    n = struct.unpack("<Q", fetch(0, 7))[0]
    header = json.loads(fetch(8, 8 + n - 1))
    info = header["wpe.weight"]
    a0, a1 = info["data_offsets"]
    raw = fetch(8 + n + a0, 8 + n + a1 - 1)
    np.save(CACHE, np.frombuffer(raw, dtype="<f4").reshape(info["shape"]))
P = np.load(CACHE).astype(np.float64)  # 1024 x 768
T, d = P.shape


def cos_sim(M):
    U = M / np.linalg.norm(M, axis=1, keepdims=True)
    return U @ U.T


# sinusoidal encoding with the same size, interleaved sin/cos
pos = np.arange(T)[:, None]
omega = 1.0 / 10000 ** (np.arange(0, d, 2) / d)
S = np.zeros((T, d))
S[:, 0::2] = np.sin(pos * omega)
S[:, 1::2] = np.cos(pos * omega)

A_gpt, A_sin = cos_sim(P), cos_sim(S)

# principal components of the learned table (positions as samples)
Pc = P - P.mean(0)
U, sv, Vt = np.linalg.svd(Pc, full_matrices=False)
ev = sv**2 / np.sum(sv**2)
pcs = U[:, :3] * sv[:3]

fig, (a, b, c) = new_figure(1, 3, height=3.3)
fig.subplots_adjust(wspace=0.6, right=0.98)
for ax, A, letter, title, desc in [
    (a, A_gpt, "a", "GPT-2, learned", "cosine similarity of position vectors"),
    (b, A_sin, "b", "Sinusoidal, d = 768", "same, for the fixed formula"),
]:
    im = ax.imshow(A, cmap="RdBu_r", vmin=-1, vmax=1, origin="upper", interpolation="nearest", aspect="auto")
    ax.set_xticks([0, 256, 512, 768, 1023])
    ax.set_yticks([0, 256, 512, 768, 1023])
    ax.set_xlabel("position n")
    ax.set_ylabel("position m")
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    panel(ax, letter, title, desc)
bp = b.get_position()
cax = fig.add_axes([bp.x1 + 0.012, bp.y0, 0.009, bp.height])
cb = fig.colorbar(im, cax=cax)
cb.outline.set_linewidth(0.5)

for k, col in zip(range(3), [C["blue"], C["orange"], C["green"]]):
    c.plot(np.arange(T), pcs[:, k], color=col, lw=1.1, label=f"PC {k + 1} ({100 * ev[k]:.0f}% of variance)")
c.set_xlabel("position")
c.set_ylabel("projection")
c.set_xlim(0, T - 1)
c.set_xticks([0, 256, 512, 768, 1023])
c.set_ylim(-5.6, 3.6)
c.legend(loc="lower left", fontsize=7.5, handlelength=1.4, ncol=1)
panel(c, "c", "Top 3 directions of GPT-2's table", "principal components over the 1024 positions")

save(fig, "positional-encoding-gpt2")
print("T, d", T, d, "explained", np.round(ev[:6], 3), "cum3", ev[:3].sum())
for k in (1, 10, 100, 500):
    print("mean cos sim at offset", k, "gpt2", np.mean(np.diag(A_gpt, k)).round(3), "sin", np.mean(np.diag(A_sin, k)).round(3))
print("first rows norms", np.linalg.norm(P[:3], axis=1), "median norm", np.median(np.linalg.norm(P, axis=1)))
print("pos0 mean sim to others", A_gpt[0, 1:].mean())
# zero crossings of PCs
for k in range(3):
    zc = np.sum(np.diff(np.sign(pcs[:, k])) != 0)
    print("PC", k + 1, "zero crossings", zc)
