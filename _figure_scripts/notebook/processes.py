"""Processes and Resources note: nice levels and thread oversubscription, measured.

a: two CPU-bound loops pinned to ONE core, one at niceness 0 and one at niceness n; each one's share of the core's
   CPU time inside a common 3 s window is measured by each loop itself. The Linux scheduler (CFS) gives each process a weight from a fixed table
   (sched_prio_to_weight, about 1.25x per nice level), so the expected share is w(n) / (w(0) + w(n)).
b: 4 processes doing the same NumPy matrix products on 4 pinned cores, with OPENBLAS/OMP_NUM_THREADS = 1 .. 32 threads
   each. Total wall time to finish all four.
Only short-lived processes started by this script are measured. Cached in data/processes_timings.json;
run with --measure to redo (about 3 minutes).
"""
import json
import os
import subprocess
import sys
import time

from nbstyle import C, DATA, GREY, new_figure, np, panel, save

CACHE = DATA / "processes_timings.json"
ONE_CORE = "104"
FOUR_CORES = "104-107"
NICES = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 19]
THREADS = [1, 2, 4, 8, 16, 32]
# kernel/sched/core.c: sched_prio_to_weight[] for nice 0..19
WEIGHT = [1024, 820, 655, 526, 423, 335, 272, 215, 172, 137, 110, 87, 70, 56, 45, 36, 29, 23, 18, 15]

# Busy loop over a common wall-clock window [t0, t1]: sleep until t0, spin until t1, print the CPU seconds used
# inside the window. Both loops of a pair share the window, so start-up and exit do not bias the shares.
BUSY = ("import time\nt0, t1 = {t0}, {t1}\ntime.sleep(max(0, t0 - time.time()))\nc = time.process_time()\n"
        "x = 0\nwhile time.time() < t1:\n    x += 1\nprint(time.process_time() - c)\n")
MATMUL = ("import numpy as np\nrng = np.random.default_rng(0)\na = rng.standard_normal((256, 256))\n"
          "for _ in range(300):\n    a = np.tanh(a @ a / 16)\n")


def cpu_seconds(ru):
    return ru.ru_utime + ru.ru_stime


def busy(nice, t0, t1):
    cmd = ["taskset", "-c", ONE_CORE, "nice", "-n", str(nice), sys.executable, "-c", BUSY.format(t0=t0, t1=t1)]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)


def nice_pair(n, secs=3.0):
    t0 = time.time() + 0.5
    p0, p1 = busy(0, t0, t0 + secs), busy(n, t0, t0 + secs)
    c0, c1 = float(p0.communicate()[0]), float(p1.communicate()[0])
    return c1 / (c0 + c1), c0 + c1


def oversubscribed(t, nproc=4):
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(t), OMP_NUM_THREADS=str(t))
    t0 = time.perf_counter()
    ps = [subprocess.Popen(["taskset", "-c", FOUR_CORES, sys.executable, "-c", MATMUL], env=env) for _ in range(nproc)]
    cpu = 0.0
    for p in ps:
        _, st, ru = os.wait4(p.pid, 0)
        assert st == 0
        cpu += cpu_seconds(ru)
    return time.perf_counter() - t0, cpu


def measure():
    res = {"nice": NICES, "share": [], "total_cpu": [], "threads": THREADS, "wall": [], "cpu": []}
    for n in NICES:
        s, tot = nice_pair(n)
        res["share"].append(s)
        res["total_cpu"].append(tot)
        print(f"nice {n:2d}: share {s:.3f} (core busy {tot:.2f} s of 3)", flush=True)
    # a nice-19 loop alone on the core: does it still get the whole core?
    t0 = time.time() + 0.5
    res["alone19"] = float(busy(19, t0, t0 + 3.0).communicate()[0]) / 3.0
    print("nice 19 alone:", res["alone19"])
    for t in THREADS:
        w, c = min((oversubscribed(t) for _ in range(2 if t <= 4 else 1)), key=lambda x: x[0])
        res["wall"].append(w)
        res["cpu"].append(c)
        print(f"threads {t:2d}: wall {w:.2f} s, cpu {c:.2f} s", flush=True)
    CACHE.write_text(json.dumps(res, indent=1))
    return res


res = measure() if ("--measure" in sys.argv or not CACHE.exists()) else json.loads(CACHE.read_text())

fig, (a, b) = new_figure(1, 2, height=3.4)
fig.subplots_adjust(wspace=0.3)

# a: nice share
nices = np.array(res["nice"])
share = 100 * np.array(res["share"])
n_all = np.arange(20)
theory = 100 * np.array([WEIGHT[n] / (WEIGHT[0] + WEIGHT[n]) for n in n_all])
a.plot(n_all, theory, color="black", lw=1.1, label="CFS weights: w(n) / (w(0) + w(n))")
a.plot(nices, share, "o", color=C["blue"], ms=5, label="measured (3 s per pair)")
a.set_xlabel("niceness n of the second loop")
a.set_ylabel("its share of the core (%)")
a.set_xticks([0, 5, 10, 15, 19])
a.set_ylim(0, 55)
a.legend(loc="upper right")
i19 = list(nices).index(19)
a.annotate(f"nice 19: {share[i19]:.1f}% while competing,\n{100 * res['alone19']:.0f}% when alone on the core",
           (19, share[i19]), xytext=(9.5, 18), fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY))
panel(a, "a", "Niceness sets a share, not a cap", "two busy loops on one pinned core, one at nice 0")

# b: oversubscription
th = np.array(res["threads"])
wall = np.array(res["wall"])
b.plot(th, wall, "o-", color=C["orange"], ms=5)
b.set_xscale("log", base=2)
b.set_xticks(th, [f"{t}\n({4 * t})" for t in th])
b.set_ylim(0, wall.max() * 1.15)
b.set_xlabel("BLAS threads per process (threads in total)")
b.set_ylabel("time to finish all 4 processes (s)")
b.text(0.97, 0.06, f"{wall[0]:.2f} s with one thread per process,\none thread per core", transform=b.transAxes,
       ha="right", va="bottom", fontsize=8)
b.text(0.97, 0.55, f"up to {wall.max() / wall[0]:.0f}x slower once\nthreads outnumber cores", transform=b.transAxes,
       ha="right", va="top", fontsize=8)
panel(b, "b", "Thread oversubscription", "4 NumPy processes on 4 pinned cores, same work in every run")

save(fig, "processes-nice-threads")
print(json.dumps({k: v for k, v in res.items()}, indent=None))
print("slowdown at 32 threads:", wall[-1] / wall[0])
