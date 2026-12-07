"""Language Models note: character n-gram language models trained on tiny-shakespeare.

Counts n-grams of characters in the first 90% of the text and evaluates on the last 10%. Probabilities use
Witten-Bell interpolation, so every order backs off smoothly to the one below (and finally to uniform over the
65-character vocabulary): no unseen character ever gets probability 0.
Data: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt (cached).
"""
import textwrap
import urllib.request
from collections import Counter, defaultdict

from nbstyle import C, DATA, GREY, np, panel, plt, save

SRC = DATA / "tinyshakespeare.txt"
if not SRC.exists():
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    SRC.write_bytes(urllib.request.urlopen(url).read())
text = SRC.read_text(encoding="utf-8")
vocab = sorted(set(text))
V = len(vocab)
cut = int(0.9 * len(text))
train, val = text[:cut], text[cut:]
NMAX = 8

# counts: ngram[k][s] for strings of length k; ctx[k][h] = count of h followed by anything; types[k][h] = distinct followers
ngram, ctx, types = {}, {}, {}
for k in range(1, NMAX + 1):
    c = Counter(train[i:i + k] for i in range(len(train) - k + 1))
    ngram[k] = c
    cc, tt = defaultdict(int), defaultdict(int)
    for s, v in c.items():
        cc[s[:-1]] += v
        tt[s[:-1]] += 1
    ctx[k], types[k] = cc, tt


def probs_all_orders(history, ch):
    """P_k(ch | last k-1 chars of history) for k = 1..NMAX under Witten-Bell interpolation."""
    p = 1.0 / V
    out = []
    for k in range(1, NMAX + 1):
        h = history[len(history) - (k - 1):] if k > 1 else ""
        if k > 1 and len(history) < k - 1:
            out.append(p)
            continue
        ch_count = ctx[k].get(h, 0)
        if ch_count == 0:
            out.append(p)  # unseen context: back off entirely
            continue
        t = types[k][h]
        p = (ngram[k].get(h + ch, 0) + t * p) / (ch_count + t)
        out.append(p)
    return out


def corpus_logloss(s, start=NMAX):
    tot = np.zeros(NMAX)
    for i in range(start, len(s)):
        tot -= np.log(probs_all_orders(s[i - NMAX + 1:i], s[i]))
    return tot / (len(s) - start)


rng = np.random.default_rng(0)
tr_start = int(rng.integers(0, len(train) - 120_000))
L_train = corpus_logloss(train[tr_start:tr_start + 100_000])  # a 100k-character stretch of the training text
L_val = corpus_logloss(val)
ppl_train, ppl_val = np.exp(L_train), np.exp(L_val)
best = int(np.argmin(L_val)) + 1


def dist(history, n):
    p = np.array([probs_all_orders(history[-(NMAX - 1):], c)[n - 1] for c in vocab])
    return p / p.sum()


def sample(n, length, seed, prompt="\n"):
    r = np.random.default_rng(seed)
    s = prompt
    for _ in range(length):
        s += vocab[r.choice(V, p=dist(s, n))]
    return s[len(prompt):]


samples = {n: sample(n, 150, seed=3) for n in (2, 4, 6, 8)}

# per-character surprisal (bits) on one held-out line, under the best order
line_start = val.index("\n", 2000) + 1
while True:  # find a line of reasonable length that is not a speaker label
    line_end = val.index("\n", line_start)
    line = val[line_start:line_end]
    if 45 <= len(line) <= 62 and not line.endswith(":") and line[0].isupper():
        break
    line_start = line_end + 1
hist = val[line_start - (NMAX - 1):line_start]
bits = []
for ch in line:
    bits.append(-np.log2(probs_all_orders(hist[-(NMAX - 1):], ch)[best - 1]))
    hist += ch
bits = np.array(bits)

# ---- figure: row 1 = perplexity vs n and samples; row 2 = surprisal along a line
fig = plt.figure(figsize=(10, 5.3))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.1], height_ratios=[1.1, 1], wspace=0.25, hspace=0.62,
                      left=0.07, right=0.99, top=0.9, bottom=0.1)
a = fig.add_subplot(gs[0, 0])
b = fig.add_subplot(gs[0, 1])
c = fig.add_subplot(gs[1, :])

ns = np.arange(1, NMAX + 1)
a.plot(ns, ppl_train, "-o", color=C["blue"], ms=3.5, label="training text")
a.plot(ns, ppl_val, "-o", color=C["red"], ms=3.5, label="held-out text")
a.set_yscale("log")
a.set_yticks([1, 2, 5, 10, 20])
a.set_yticklabels(["1", "2", "5", "10", "20"])
a.set_ylim(0.9, 30)
a.set_xticks(ns)
a.set_xlabel("n (context = n − 1 characters)")
a.set_ylabel("perplexity per character")
a.legend(loc="lower left")
a.annotate(f"best: n = {best}\nPPL {ppl_val[best - 1]:.2f}", (best, ppl_val[best - 1]), xytext=(0, 14),
           textcoords="offset points", ha="center", fontsize=8)
panel(a, "a", "Perplexity against n", f"{len(train) / 1e6:.2f}M characters to count, {len(val) / 1e3:.0f}k held out")

b.axis("off")
b.set_xlim(0, 1)
b.set_ylim(0, 1)
ys = [0.97, 0.72, 0.47, 0.22]
for (n, s), yy in zip(samples.items(), ys):
    shown = s.lstrip("\n").replace("\n", " ⏎ ")
    lines = textwrap.wrap(shown, 64)[:2]
    b.text(0.0, yy, f"n = {n}", fontsize=9, fontweight="bold", va="top")
    b.text(0.1, yy, "\n".join(lines), fontsize=8, family="DejaVu Sans Mono", va="top", linespacing=1.35)
panel(b, "b", "Samples", "first two lines of text sampled from each model; ⏎ marks a line break")

xs = np.arange(len(line))
c.bar(xs, bits, width=0.8, color=C["blue"], lw=0)
c.set_xticks(xs)
c.set_xticklabels([ch if ch != " " else "␣" for ch in line], family="DejaVu Sans Mono", fontsize=8)
c.tick_params(axis="x", length=0)
c.set_xlim(-0.6, len(line) - 0.4)
c.set_ylabel("surprisal −log₂ p (bits)")
c.axhline(np.log2(ppl_val[best - 1]), color=GREY, lw=0.8, ls="--")
panel(c, "c", f"Where the bits go (n = {best})",
      f"cost of each character of a held-out line (mean {bits.mean():.2f} bits); dashed: held-out average, {np.log2(ppl_val[best - 1]):.2f} bits")

save(fig, "language-models-char-ngrams")
print("chars", len(text), "train", len(train), "val", len(val), "V", V)
print("ppl train", np.round(ppl_train, 2))
print("ppl val", np.round(ppl_val, 2), "best", best, "loss nats", np.round(L_val, 3), "bits", np.round(L_val / np.log(2), 3))
for n, s in samples.items():
    print(n, repr(s))
print("line", repr(line), "mean bits", bits.mean())
top = np.argsort(-bits)[:6]
print("costliest", [(line[i], round(bits[i], 2), i) for i in top])
print("number of distinct 8-grams", len(ngram[8]))
