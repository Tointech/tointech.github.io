"""Distillation note: dark knowledge and temperature, measured on real data (scikit-learn digits).

Teacher: scikit-learn MLP (64-256-10) trained on 1203 labelled images. Student: a numpy MLP (64-16-10, about
1/16 of the teacher's parameters) trained with Adam on n of the same images, either on the one-hot labels or
on the teacher's softened outputs p^(T) (loss T^2 KL(p^(T) || q^(T)), alpha = 0). Test set: 594 held-out images.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from sklearn.datasets import load_digits  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402

from nbstyle import C, GREY, new_figure, np, panel, save  # noqa: E402

dg = load_digits()
X, y = dg.data / 16.0, dg.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.33, random_state=0, stratify=y)

teacher = MLPClassifier((256,), alpha=1e-3, max_iter=2000, random_state=0).fit(Xtr, ytr)
n_teacher = sum(w.size for w in teacher.coefs_) + sum(b.size for b in teacher.intercepts_)


def t_logits(Xa):
    h = np.maximum(0, Xa @ teacher.coefs_[0] + teacher.intercepts_[0])
    return h @ teacher.coefs_[1] + teacher.intercepts_[1]


def softmax(Z, T=1.0):
    Z = Z / T
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


Ztr, Zte = t_logits(Xtr), t_logits(Xte)
teacher_acc = (Zte.argmax(1) == yte).mean()

H = 16
n_student = 64 * H + H + H * 10 + 10


def train_student(Xa, P, T, seed, epochs=600, lr=0.01, wd=1e-4):
    """Full-batch Adam on T^2 * cross-entropy(P, softmax(v / T)); P one-hot gives the ordinary label loss."""
    r = np.random.default_rng(seed)
    W1 = r.normal(0, np.sqrt(2 / 64), (64, H))
    b1 = np.zeros(H)
    W2 = r.normal(0, np.sqrt(1 / H), (H, 10))
    b2 = np.zeros(10)
    ps = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in ps]
    v = [np.zeros_like(p) for p in ps]
    for e in range(1, epochs + 1):
        h = np.maximum(0, Xa @ W1 + b1)
        Q = softmax(h @ W2 + b2, T)
        G = (Q - P) / len(Xa) * T  # d/dv of T^2 * CE = T^2 * (q - p) / T
        gh = G @ W2.T * (h > 0)
        grads = [Xa.T @ gh + wd * W1, gh.sum(0), h.T @ G + wd * W2, G.sum(0)]
        for i, (p, g) in enumerate(zip(ps, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            p -= lr * (m[i] / (1 - 0.9**e)) / (np.sqrt(v[i] / (1 - 0.999**e)) + 1e-8)
    h = np.maximum(0, Xte @ W1 + b1)
    return ((h @ W2 + b2).argmax(1) == yte).mean()


seeds = range(5)
ns = [20, 50, 100, 200, 400, len(Xtr)]
settings = {"hard": None, "T1": 1.0, "T4": 4.0}
acc = {k: np.zeros((len(ns), len(seeds))) for k in settings}
for i, n in enumerate(ns):
    for s in seeds:
        idx = np.random.default_rng(s).choice(len(Xtr), n, replace=False)
        for k, T in settings.items():
            P = np.eye(10)[ytr[idx]] if T is None else softmax(Ztr[idx], T)
            acc[k][i, s] = train_student(Xtr[idx], P, 1.0 if T is None else T, seed=s)

n_fix = 50
Ts = [1, 2, 4, 8, 16, 32]
accT = np.zeros((len(Ts), len(seeds)))
acc_hard50 = []
for s in seeds:
    idx = np.random.default_rng(s).choice(len(Xtr), n_fix, replace=False)
    for j, T in enumerate(Ts):
        accT[j, s] = train_student(Xtr[idx], softmax(Ztr[idx], T), float(T), seed=s)
    acc_hard50.append(train_student(Xtr[idx], np.eye(10)[ytr[idx]], 1.0, seed=s))
acc_hard50 = np.array(acc_hard50)

# dark knowledge: teacher's mean softened output on held-out images, by true class (T = 4)
M4 = np.array([softmax(Zte[yte == k], 4.0).mean(0) for k in range(10)])
M1 = np.array([softmax(Zte[yte == k], 1.0).mean(0) for k in range(10)])

fig, (a, b, c) = new_figure(1, 3, height=3.3)
fig.subplots_adjust(wspace=0.55)

off = M4.copy()
np.fill_diagonal(off, np.nan)
im = a.imshow(off, cmap="Blues", vmin=0, vmax=np.nanmax(off), interpolation="nearest", aspect="auto")
for k in range(10):
    a.text(k, k, f"{M4[k, k]:.2f}", ha="center", va="center", fontsize=7, color=GREY)
a.set_xticks(range(10))
a.set_yticks(range(10))
a.set_xlabel("class the teacher gives mass to")
a.set_ylabel("true digit")
a.tick_params(length=0)
for s in ("top", "right"):
    a.spines[s].set_visible(True)
ap = a.get_position()
cax = fig.add_axes([ap.x1 + 0.008, ap.y0, 0.008, ap.height])
cb = fig.colorbar(im, cax=cax)
cb.outline.set_linewidth(0.5)
cb.ax.tick_params(labelsize=7)
panel(a, "a", "Teacher's soft targets, T = 4", "mean over held-out images; diagonal in grey")

xs = np.array(ns)
for k, col, lab in [("hard", C["red"], "one-hot labels"), ("T1", C["sky"], "soft targets, T = 1"),
                    ("T4", C["blue"], "soft targets, T = 4")]:
    mu, sd = acc[k].mean(1), acc[k].std(1)
    b.errorbar(xs, mu, yerr=sd, fmt="-o", color=col, ms=3.5, capsize=2, lw=1.2, label=lab)
b.axhline(teacher_acc, color="black", lw=0.9, ls="--")
b.text(xs[0], teacher_acc + 0.004, f"teacher ({n_teacher:,} parameters)", fontsize=8, va="bottom")
b.set_xscale("log")
b.set_xticks(ns)
b.set_xticklabels([str(n) for n in ns])
b.minorticks_off()
b.set_ylim(0.6, 1.0)
b.set_xlabel("training images for the student, n")
b.set_ylabel("student test accuracy")
b.legend(loc="lower right", fontsize=7.5)
panel(b, "b", f"Student ({n_student:,} parameters)", "mean ± s.d. over 5 random subsets")

mu, sd = accT.mean(1), accT.std(1)
c.errorbar(Ts, mu, yerr=sd, fmt="-o", color=C["blue"], ms=3.5, capsize=2, lw=1.2, label="soft targets")
c.axhline(acc_hard50.mean(), color=C["red"], lw=1.2, label="one-hot labels")
c.axhline(teacher_acc, color="black", lw=0.9, ls="--", label="teacher")
c.set_xscale("log", base=2)
c.set_xticks(Ts)
c.set_xticklabels([str(t) for t in Ts])
c.minorticks_off()
c.set_ylim(0.6, 1.0)
c.set_xlabel("temperature T")
c.set_ylabel("student test accuracy")
c.legend(loc="lower right", fontsize=7.5)
panel(c, "c", f"Temperature, n = {n_fix}", "same student, 5 subsets")

save(fig, "distillation-digits")
print("train/test", len(Xtr), len(Xte), "teacher acc", teacher_acc, "teacher params", n_teacher, "student params", n_student)
print("teacher train max-prob mean T=1", softmax(Ztr).max(1).mean(), "test", softmax(Zte).max(1).mean())
for k in acc:
    print(k, dict(zip(ns, np.round(acc[k].mean(1), 3))), "sd", np.round(acc[k].std(1), 3))
print("T sweep", dict(zip(Ts, np.round(accT.mean(1), 3))), "hard50", acc_hard50.mean().round(3))
offd = M4.copy()
np.fill_diagonal(offd, 0)
top = np.dstack(np.unravel_index(np.argsort(-offd.ravel())[:6], offd.shape))[0]
print("top confusions T=4", [(int(i), int(j), round(offd[i, j], 3)) for i, j in top])
o1 = M1.copy()
np.fill_diagonal(o1, 0)
print("T=1 diag mean", np.diag(M1).mean(), "max off", o1.max(), "T=4 diag mean", np.diag(M4).mean(), "max off", offd.max())
