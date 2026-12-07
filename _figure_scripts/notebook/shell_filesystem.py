"""The Shell and the Filesystem note: file sizes in a real source tree, and what small files cost.

a, b: every file in a shallow checkout of the CPython repository (github.com/python/cpython, commit pinned below),
      .git excluded. Sizes are apparent sizes (what ls -l prints); the space a file takes on disk is rounded up
      to whole 4 KiB blocks, which is what du counts.
c:    measured on this machine's local disk with a warm page cache: write, then read back, 64 MiB of data split
      into files of one size, from 1 KiB (65,536 files) to one 64 MiB file. Python open/write/close and
      open/readinto/close per file (reads in chunks of at most 1 MiB); best of 3, pinned to one core.
File sizes are cached in data/cpython_file_sizes.txt and timings in data/shell_filesystem_timings.json;
run with --measure to redo both.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

REPO = "https://github.com/python/cpython.git"
COMMIT = "c76d734c1dbcce724cb570a541688406c28ad347"  # main on 2026-12-05
WORK = Path(tempfile.gettempdir()) / "nb_figures" / "fs"  # scratch: clone and test files
SIZES_TXT = DATA / "cpython_file_sizes.txt"
CACHE = DATA / "shell_filesystem_timings.json"
TOTAL = 64 * 2**20
FILE_SIZES = [2**10, 2**12, 2**14, 2**16, 2**18, 2**20, 2**22, 2**26]
BLOCK = 4096
CHUNK = 2**20


def file_sizes():
    src = WORK / "cpython"
    if not src.exists():
        WORK.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(src)], check=True)
        subprocess.run(["git", "-C", str(src), "fetch", "-q", "--depth", "1", REPO, COMMIT], check=True)
        subprocess.run(["git", "-C", str(src), "checkout", "-q", "FETCH_HEAD"], check=True)
    sizes = []
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d != ".git"]
        for f in files:
            p = os.path.join(root, f)
            if not os.path.islink(p):
                sizes.append(os.stat(p).st_size)
    SIZES_TXT.write_text("\n".join(map(str, sorted(sizes))) + "\n")


def timings():
    os.sched_setaffinity(0, {108})
    d = WORK / "many"
    res = {"size": FILE_SIZES, "write": [], "read": [], "n": []}
    for s in FILE_SIZES:
        n = TOTAL // s
        buf = os.urandom(s)
        bw, br = [], []
        for _ in range(3):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
            t0 = time.perf_counter()
            for i in range(n):
                with open(d / f"f{i:06d}", "wb") as fh:
                    fh.write(buf)
            bw.append(time.perf_counter() - t0)
            dst = bytearray(min(s, CHUNK))  # one reused buffer of at most 1 MiB, as real readers use
            t0 = time.perf_counter()
            for i in range(n):
                with open(d / f"f{i:06d}", "rb", buffering=0) as fh:
                    while fh.readinto(dst):
                        pass
            br.append(time.perf_counter() - t0)
        res["n"].append(n)
        res["write"].append(min(bw))
        res["read"].append(min(br))
        print(f"{s:>9d} B x {n:6d}: write {min(bw):.3f} s, read {min(br):.3f} s", flush=True)
    shutil.rmtree(d, ignore_errors=True)
    CACHE.write_text(json.dumps(res, indent=1))


if "--measure" in sys.argv or not SIZES_TXT.exists():
    file_sizes()
if "--measure" in sys.argv or not CACHE.exists():
    timings()

sz = np.loadtxt(SIZES_TXT, dtype=np.int64)
tm = json.loads(CACHE.read_text())
n = len(sz)
ondisk = np.ceil(sz / BLOCK) * BLOCK
small = sz < BLOCK
print(f"{n} files, apparent {sz.sum() / 1e6:.1f} MB, in 4 KiB blocks {ondisk.sum() / 1e6:.1f} MB, median {np.median(sz):.0f} B")
print(f"files < 4 KiB: {small.mean():.1%} of files, {sz[small].sum() / sz.sum():.1%} of bytes")
order = np.sort(sz)[::-1]
top1 = order[: max(1, n // 100)].sum() / sz.sum()
print(f"largest 1% of files hold {top1:.1%} of bytes; largest file {order[0] / 1e6:.2f} MB")
half = np.sort(sz)[: n // 2].sum() / sz.sum()
print(f"smallest half of files hold {half:.1%} of bytes")

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: histogram of sizes, log bins
bins = 2.0 ** np.arange(0, 25)
pos = sz[sz > 0]
a.hist(pos, bins=bins, color=C["blue"], alpha=0.75, lw=0)
a.set_xscale("log", base=2)
a.axvline(BLOCK, color="black", lw=0.8, ls="--")
a.text(BLOCK / 1.2, a.get_ylim()[1] * 0.99, "one 4 KiB\nblock", fontsize=8, va="top", ha="right")
ticks = [1, 2**5, 2**10, 2**15, 2**20]
a.set_xticks(ticks, ["1 B", "32 B", "1 KiB", "32 KiB", "1 MiB"])
a.set_xlabel("file size (apparent, as ls -l prints it)")
a.set_ylabel("number of files")
a.text(0.98, 0.97, f"{n:,} files\nmedian {np.median(sz) / 1024:.1f} KiB\n{small.mean():.0%} under 4 KiB",
       transform=a.transAxes, ha="right", va="top", fontsize=8)
panel(a, "a", "A real source tree", "every file in a checkout of CPython (.git excluded)")

# b: share of files vs share of bytes
srt = np.sort(sz)
cf = np.arange(1, n + 1) / n
cb = np.cumsum(srt) / srt.sum()
b.plot(srt, 100 * cf, color=C["blue"], label="share of files")
b.plot(srt, 100 * cb, color=C["orange"], label="share of bytes")
b.set_xscale("log", base=2)
b.set_xticks(ticks, ["1 B", "32 B", "1 KiB", "32 KiB", "1 MiB"])
b.set_xlabel("file size")
b.set_ylabel("cumulative share, smallest first (%)")
b.legend(loc="upper left")
b.text(0.03, 0.80, f"apparent size {sz.sum() / 1e6:.0f} MB\nin 4 KiB blocks {ondisk.sum() / 1e6:.0f} MB",
       transform=b.transAxes, ha="left", va="top", fontsize=8)
panel(b, "b", "Many files, few bytes", f"the smallest half of the files hold {half:.1%} of the bytes")

# c: throughput vs file size for the same 64 MiB
fs = np.array(tm["size"])
wr = TOTAL / np.array(tm["write"]) / 2**20
rd = TOTAL / np.array(tm["read"]) / 2**20
c.plot(fs, rd, "o-", color=C["green"], label="read back")
c.plot(fs, wr, "s-", color=C["red"], label="write")
c.set_xscale("log", base=2)
c.set_yscale("log")
c.set_xticks([2**10, 2**14, 2**18, 2**22, 2**26], ["1 KiB", "16 KiB", "256 KiB", "4 MiB", "64 MiB"])
c.set_xlabel("size of each file (64 MiB in total)")
c.set_ylabel("throughput (MiB/s)")
c.annotate(f"{tm['n'][0]:,} files", (fs[0], wr[0]), xytext=(7, 0), textcoords="offset points", ha="left",
           va="center", fontsize=8, color=GREY)
c.annotate("1 file", (fs[-1], wr[-1]), xytext=(0, -9), textcoords="offset points", ha="center", va="top",
           fontsize=8, color=GREY)
c.legend(loc="lower right")
panel(c, "c", "Cost per file", "same bytes, local disk, warm page cache")

save(fig, "shell-filesystem-file-sizes")
print("read MiB/s", np.round(rd, 0), "write MiB/s", np.round(wr, 0))
