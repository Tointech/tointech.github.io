"""Slurm note: FIFO vs EASY backfill on a synthetic job mix (simulated).

A pool of 16 GPUs. Jobs arrive at random over the first 36 hours, ask for 1, 2, 4, 8 or 16 GPUs, run for a
log-normal time, and request a time limit (--time). Two schedulers, both strictly in submission order:
  FIFO:     start the job at the head of the queue when its GPUs are free; everything behind it waits.
  backfill: (EASY backfill, what Slurm's sched/backfill does in spirit) when the head job cannot start, reserve the
            earliest time its GPUs will be free, computed from the running jobs' *time limits*, and start later jobs
            now if they fit in the idle GPUs and their limit ends before that reservation (or they use GPUs the
            head job will not need).
Panel c re-runs 200 random job mixes while a growing fraction of jobs asks for the 72 h partition maximum instead
of an honest limit (runtime x 1.3). Everything is seeded.
"""
from nbstyle import C, GREY, LIGHT, new_figure, np, panel, save

NGPU = 16
MAXT = 72.0
SIZES = np.array([1, 2, 4, 8, 16])
PSIZE = np.array([0.45, 0.2, 0.17, 0.12, 0.06])


def job_mix(rng, n=60, span=36.0, p_max=0.0):
    submit = np.sort(rng.uniform(0, span, n))
    gpus = rng.choice(SIZES, n, p=PSIZE)
    run = np.clip(rng.lognormal(np.log(3.0), 0.8, n), 0.25, 24.0)
    limit = np.minimum(np.where(rng.random(n) < p_max, MAXT, np.ceil(run * 1.3 * 4) / 4), MAXT)
    return [dict(id=i, submit=s, gpus=int(g), run=r, limit=l) for i, (s, g, r, l) in enumerate(zip(submit, gpus, run, limit))]


def simulate(jobs, backfill):
    free = list(range(NGPU))
    running = []  # (end, job, gpu_list)
    queue, t, i = [], 0.0, 0
    jobs = sorted(jobs, key=lambda j: j["submit"])
    out = {}

    def start(j, now):
        g = sorted(free)[: j["gpus"]]
        for x in g:
            free.remove(x)
        running.append((now + j["run"], j, g))
        out[j["id"]] = dict(j, start=now, end=now + j["run"], gl=g)

    while i < len(jobs) or queue or running:
        # schedule at time t
        while queue and queue[0]["gpus"] <= len(free):
            start(queue.pop(0), t)
        if backfill and queue:
            head = queue[0]
            # shadow time: when enough GPUs are free, judging by running jobs' limits
            ends = sorted((out[j["id"]]["start"] + j["limit"], len(g)) for _, j, g in running)
            avail, shadow = len(free), None
            for e, k in ends:
                avail += k
                if avail >= head["gpus"]:
                    shadow = e
                    break
            extra = avail - head["gpus"]
            for j in list(queue[1:]):
                if j["gpus"] <= len(free):
                    if t + j["limit"] <= shadow:
                        queue.remove(j)
                        start(j, t)
                    elif j["gpus"] <= extra:
                        queue.remove(j)
                        start(j, t)
                        extra -= j["gpus"]
        # next event
        nxt_sub = jobs[i]["submit"] if i < len(jobs) else np.inf
        nxt_end = min((e for e, _, _ in running), default=np.inf)
        t = min(nxt_sub, nxt_end)
        if t == np.inf:
            break
        for r in [r for r in running if r[0] <= t]:
            running.remove(r)
            free.extend(r[2])
        while i < len(jobs) and jobs[i]["submit"] <= t:
            queue.append(jobs[i])
            i += 1
    return out


def stats(res):
    w = np.array([r["start"] - r["submit"] for r in res.values()])
    w1 = np.array([r["start"] - r["submit"] for r in res.values() if r["gpus"] <= 2])
    mk = max(r["end"] for r in res.values())
    busy = sum(r["run"] * r["gpus"] for r in res.values())
    return w.mean(), w1.mean(), busy / (NGPU * mk), mk


rng = np.random.default_rng(7)
jobs = job_mix(rng)
fifo, bf = simulate(jobs, False), simulate(jobs, True)
sf, sb = stats(fifo), stats(bf)

fig, (a, b, c) = new_figure(1, 3, height=3.5)
col = {1: C["sky"], 2: C["blue"], 4: C["green"], 8: C["orange"], 16: C["red"]}
TWIN = 80


def gantt(ax, res, s, letter, title):
    for r in res.values():
        for g in r["gl"]:
            ax.barh(g, r["end"] - r["start"], left=r["start"], height=0.86, color=col[r["gpus"]], lw=0)
    ax.set_xlim(0, TWIN)
    ax.set_ylim(NGPU - 0.5, -0.5)
    ax.set_yticks([0, 3, 7, 11, 15], ["1", "4", "8", "12", "16"])
    ax.set_xticks([0, 24, 48, 72])
    ax.set_xlabel("time (hours)")
    ax.set_ylabel("GPU")
    panel(ax, letter, title, f"mean wait {s[0]:.1f} h; all {len(res)} jobs done at {s[3]:.0f} h")


gantt(a, fifo, sf, "a", "FIFO")
gantt(b, bf, sb, "b", "Backfill")
handles = [b.barh(-10, 0, color=col[k], label=f"{k}") for k in col]
b.legend(handles=handles, title="GPUs\nper job", loc="center right", ncol=1, fontsize=8, title_fontsize=8,
         handlelength=1.0, handletextpad=0.5, labelspacing=0.5, alignment="left")

# c: over-asking --time kills backfill
fracs = np.linspace(0, 1, 11)
seeds = range(200)
bf_w, bf_small, ff_w = [], [], []
for p in fracs:
    wb, ws, wf = [], [], []
    for sd in seeds:
        jm = job_mix(np.random.default_rng(1000 + sd), p_max=p)
        s1, s2 = stats(simulate(jm, True)), stats(simulate(jm, False))
        wb.append(s1[0])
        ws.append(s1[1])
        wf.append(s2[0])
    bf_w.append(np.mean(wb))
    bf_small.append(np.mean(ws))
    ff_w.append(np.mean(wf))
c.plot(100 * fracs, ff_w, color=GREY, lw=1.2, ls="--", label="FIFO, all jobs")
c.plot(100 * fracs, bf_w, "o-", color=C["blue"], ms=3.5, label="backfill, all jobs")
c.plot(100 * fracs, bf_small, "s-", color=C["sky"], ms=3.5, label="backfill, 1–2 GPU jobs")
c.set_xlabel("jobs asking for the 72 h maximum (%)")
c.set_ylabel("mean wait in queue (hours)")
c.set_ylim(0, max(ff_w) * 1.12)
c.legend(loc="lower right")
panel(c, "c", "Honest --time pays", "mean of 200 random job mixes; the rest ask 1.3 × runtime")

save(fig, "slurm-backfill-simulation")
print("FIFO", sf, "backfill", sb)
print("fracs", fracs)
print("ff", np.round(ff_w, 2))
print("bf", np.round(bf_w, 2))
print("bf_small", np.round(bf_small, 2))
print("sizes in mix", np.bincount([j["gpus"] for j in jobs]))
