"""Random Variables and Distributions note: a density as the limit of probability masses in ever narrower bins (the
arrival time of a bus, an invented distribution)."""
from nbstyle import C, LIGHT, new_figure, np, panel, save


def pdf(t):  # gamma distribution with shape 3 and scale 4 minutes
    return t**2 * np.exp(-t / 4) / 128


def cdf(t):
    return 1 - np.exp(-t / 4) * (1 + t / 4 + (t / 4) ** 2 / 2)


def masses(width, end=30):
    edges = np.arange(0, end + width / 2, width)
    return edges, np.diff(cdf(edges))


lo, hi = 15, 20
fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a, b: probability mass in 5-minute and 2.5-minute bins, on the same scale
for ax, width, letter, title in [(a, 5, "a", "5-minute bins"), (b, 2.5, "b", "2.5-minute bins")]:
    e, m = masses(width)
    inside = (e[:-1] >= lo) & (e[1:] <= hi)
    ax.bar(e[:-1], m, width=width, align="edge", color=[C["orange"] if i else C["blue"] for i in inside], ec="white", lw=0.8)
    v = m[inside]
    label = f"{v[0]:.2f}" if len(v) == 1 else " + ".join(f"{x:.2f}" for x in v) + f"\n= {v.sum():.2f}"
    ax.text(lo + 0.4, v.max() + 0.006, label, ha="left", va="bottom", fontsize=8)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 0.36)
    ax.set_xlabel("arrival t (minutes after 2:00 pm)")
    ax.set_ylabel("probability mass of the bin")
    print(f"{width}-minute bins", np.round(m, 4), "sum", m.sum(), "orange", m[inside].sum())
    panel(ax, letter, title, "same distribution, same scale" if width == 2.5 else "one probability per bin")

# c: mass / width for both binnings, and the density they approach
t = np.linspace(0, 30, 601)
s = (t >= lo) & (t <= hi)
c.fill_between(t[s], pdf(t[s]), color=C["orange"], alpha=0.55, lw=0)
for width, col in [(5, LIGHT), (2.5, C["blue"])]:
    e, m = masses(width)
    c.stairs(m / width, e, baseline=None, color=col, lw=1.0, label=f"mass ÷ {width:g} min")
c.plot(t, pdf(t), color="black", lw=1.5, label="density p(t)")
c.text((lo + hi) / 2, 0.012, f"area\n{cdf(hi) - cdf(lo):.2f}", ha="center", va="center", fontsize=8)
c.set_xlim(0, 30)
c.set_ylim(0, 0.085)
c.set_xlabel("arrival t (minutes after 2:00 pm)")
c.set_ylabel("probability per minute")
c.legend(loc="upper right", handlelength=1.6)
panel(c, "c", "Bin width → 0", "mass ÷ bin width settles on one curve")

save(fig, "random-variables-discrete-to-continuous")
g = np.linspace(0, 200, 400001)
print("total area", np.trapezoid(pdf(g), g) if hasattr(np, "trapezoid") else np.trapz(pdf(g), g), "mode", t[pdf(t).argmax()],
      "peak", pdf(t).max(), "P(15<=T<=20)", cdf(hi) - cdf(lo), "after 30 min", 1 - cdf(30))
