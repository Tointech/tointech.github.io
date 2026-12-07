"""Memory Hierarchy note: latency and bandwidth cliffs measured on one CPU core.

Compiles memory_hierarchy_bench.c with gcc, pins it to one core with taskset and sweeps the working-set size.
Measurements are cached in data/memory_hierarchy_cpu.json; pass --remeasure to run the benchmark again
(about a minute, one core, at most ~1.2 GB of RAM). CPU only.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

HERE = Path(__file__).resolve().parent
CACHE = DATA / "memory_hierarchy_cpu.json"
CORE = 22  # any idle core


def cache_sizes(core):
    out = {}
    for d in sorted(Path(f"/sys/devices/system/cpu/cpu{core}/cache").glob("index*")):
        if (d / "type").read_text().strip() == "Instruction":
            continue
        size = (d / "size").read_text().strip()
        out[f"L{(d / 'level').read_text().strip()}"] = int(size.rstrip("K")) * 1024
    return out


def measure():
    tmp = Path(tempfile.mkdtemp())
    exe = tmp / "mhb"
    subprocess.run(["gcc", "-O2", "-march=native", "-o", str(exe), str(HERE / "memory_hierarchy_bench.c")], check=True)

    def run(*args):
        r = subprocess.run(["taskset", "-c", str(CORE), str(exe), *map(str, args)], capture_output=True, text=True,
                           check=True)
        return float(r.stdout)

    sizes = [int(2 ** (k / 2)) // 64 * 64 for k in range(24, 61)]  # 4 KB .. 1 GB, two points per octave
    lat = [run("lat", s) for s in sizes]
    bw = [run("bw", s) for s in sizes]
    strides = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    sbw = [run("stride", 2 ** 28, st) for st in strides]
    res = dict(sizes=sizes, lat_ns=lat, bw_gbs=bw, strides=strides, stride_gbs=sbw, caches=cache_sizes(CORE))
    DATA.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(res, indent=1))
    return res


res = measure() if ("--remeasure" in sys.argv or not CACHE.exists()) else json.loads(CACHE.read_text())
sizes = np.array(res["sizes"], float)
lat, bw = np.array(res["lat_ns"]), np.array(res["bw_gbs"])
strides, sbw = np.array(res["strides"]), np.array(res["stride_gbs"])
caches = res["caches"]

fig, (a, b, c) = new_figure(1, 3, height=3.3)


def size_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks([2 ** k for k in range(12, 31, 4)])
    ax.set_xticklabels(["4 KB", "64 KB", "1 MB", "16 MB", "256 MB"])
    ax.minorticks_off()
    ax.set_xlabel("working set")
    for name, s in caches.items():
        ax.axvline(s, color=LIGHT, lw=0.8, ls="--", zorder=0)


def label_levels(ax, ys):
    edges = [sizes[0]] + list(caches.values()) + [sizes[-1]]
    names = list(caches) + ["DRAM"]
    for lo, hi, nm, y in zip(edges[:-1], edges[1:], names, ys):
        ax.text(np.sqrt(lo * hi), y, nm, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8,
                color=GREY)


# a: latency of a dependent random pointer chase
a.plot(sizes, lat, "-o", color=C["blue"], ms=3)
a.set_yscale("log")
a.set_ylabel("time per load (ns)")
size_axis(a)
a.set_yticks([1, 3, 10, 30, 100])
a.set_yticklabels(["1", "3", "10", "30", "100"])
label_levels(a, [0.98, 0.98, 0.98, 0.10])


def at(arr, s):
    return arr[np.argmin(abs(sizes - s))]


for s, fmt, dy in [(8 * 1024, "{:.1f} ns", 7), (128 * 1024, "{:.1f} ns", 7), (4 * 2 ** 20, "{:.0f} ns", 7),
                  (512 * 2 ** 20, "{:.0f} ns", -16)]:
    a.annotate(fmt.format(at(lat, s)), (s, at(lat, s)), xytext=(0, dy), textcoords="offset points", ha="center",
               fontsize=8)
panel(a, "a", "Latency", "random pointer chase: each load waits for the last")

# b: bandwidth of a streaming sum
b.plot(sizes, bw, "-o", color=C["orange"], ms=3)
b.set_ylabel("read bandwidth (GB/s)")
b.set_ylim(0, 100)
size_axis(b)
label_levels(b, [0.995] * 4)
for s in [16 * 1024, 4 * 2 ** 20, 512 * 2 ** 20]:
    b.annotate(f"{at(bw, s):.0f} GB/s", (s, at(bw, s)), xytext=(0, 7), textcoords="offset points", ha="center",
               fontsize=8)
panel(b, "b", "Bandwidth", "sequential sum: loads are independent")

# c: useful bandwidth when only one 8-byte word per stride is used (DRAM-sized array)
c.plot(strides, sbw, "-o", color=C["green"], ms=3, label="measured")
dram_bw = np.median(bw[sizes >= 2 ** 27])
model = dram_bw * 8 / np.minimum(strides, 64)
c.plot(strides, model, color=GREY, lw=0.9, ls="--", label=f"{dram_bw:.0f} GB/s × share of each line used")
c.set_xscale("log", base=2)
c.set_yscale("log")
c.set_xticks(strides[::2])
c.set_xticklabels([f"{s}" for s in strides[::2]])
c.set_yticks([1, 2, 5, 10, 20])
c.set_yticklabels(["1", "2", "5", "10", "20"])
c.axvline(64, color=LIGHT, lw=0.8, ls="--", zorder=0)
c.text(64, 0.98, " 64 B cache line", transform=c.get_xaxis_transform(), fontsize=8, color=GREY, va="top")
c.set_xlabel("stride between words read (bytes)")
c.set_ylabel("useful bandwidth (GB/s)")
c.set_ylim(0.45, 30)
c.legend(loc="lower left")
panel(c, "c", "Access pattern", "256 MB array, one 8-byte word per stride")

save(fig, "memory-hierarchy-cpu-cliffs")
for k in ["L1", "L2", "L3"]:
    print(k, caches[k])
for s, l, w in zip(sizes, lat, bw):
    print(f"{s / 1024:10.0f} KB  {l:7.2f} ns  {w:6.1f} GB/s")
print(list(zip(strides, sbw)), "dram_bw", dram_bw, "bytes in flight", dram_bw * at(lat, 2 ** 30))
