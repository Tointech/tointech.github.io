"""Pipes and Text Processing note: word frequencies with a pipeline, awk and Python, measured.

The same task (count every word of tiny-shakespeare, repeated to larger sizes) is run three ways:
  pipeline:  tr -cs A-Za-z '\\n' | tr A-Z a-z | sort | uniq -c | sort -rn
  awk:       one awk program with an associative array (mawk, Ubuntu's default awk)
  python:    collections.Counter over re.findall
plus a pure streaming baseline, grep -c, that only reads the input, and the sort stage alone given a file
(one word per line) instead of a pipe. Peak size of sort's temporary files is polled every 50 ms.
Wall time and peak resident memory (max over the processes of the pipeline) come from os.wait4.
Everything is pinned to 4 CPU cores with taskset. Measurements are cached in data/pipes_text_timings.json;
run with --measure to redo them (about 4 minutes).
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from nbstyle import C, DATA, GREY, new_figure, np, panel, save

SRC = DATA / "tinyshakespeare.txt"
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
CACHE = DATA / "pipes_text_timings.json"
WORK = Path(tempfile.gettempdir()) / "nb_figures" / "pipes"  # scratch: big test files
CORES = "100-103"
REPEATS = [5, 10, 20, 40, 80, 160]  # copies of the 1.1 MB corpus

CMDS = {
    "pipeline": "tr -cs 'A-Za-z' '\\n' < {f} | tr 'A-Z' 'a-z' | sort -T {t} | uniq -c | sort -rn > {o}",
    "awk": ("awk '{{ n = split(tolower($0), a, /[^a-z]+/); for (i = 1; i <= n; i++) if (a[i] != \"\") c[a[i]]++ }}"
            " END {{ for (w in c) print c[w], w }}' {f} | sort -rn > {o}"),
    "python": sys.executable + " " + str(WORK / "wordcount.py") + " {f} {o}",
    "grep -c": "grep -c thee {f} > {o}",
}
WORDCOUNT_PY = """import collections, re, sys
c = collections.Counter()
for line in open(sys.argv[1]):
    c.update(re.findall("[a-z]+", line.lower()))
with open(sys.argv[2], "w") as out:
    out.writelines(f"{n} {w}\\n" for w, n in c.most_common())
"""
# the same sort, but given the one-word-per-line file as an argument instead of a pipe
SORT_FILE = "sort -T {t} {w} > {o}"
TOKENIZE = "tr -cs 'A-Za-z' '\\n' < {f} | tr 'A-Z' 'a-z' > {w}"


# Peak RSS is read by a tiny C launcher: a child forked straight from this Python process would inherit
# Python's own memory high-water mark in ru_maxrss, hiding the small tools' real footprint.
LAUNCHER_C = r"""
#include <stdio.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
int main(int argc, char **argv) {
  pid_t p = fork();
  if (p == 0) { execvp(argv[1], argv + 1); return 127; }
  int st; struct rusage ru; wait4(p, &st, 0, &ru);
  fprintf(stderr, "%ld\n", ru.ru_maxrss);
  return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}
"""


def launcher():
    exe = WORK / "rss_run"
    if not exe.exists():
        (WORK / "rss_run.c").write_text(LAUNCHER_C)
        subprocess.run(["gcc", "-O2", "-o", str(exe), str(WORK / "rss_run.c")], check=True)
    return str(exe)


def run(cmd, tmp=None):
    """Wall time, peak RSS (MiB, max over bash and every stage) and peak size of sort's temp files (MB)."""
    peak = [0]
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            peak[0] = max(peak[0], sum(x.stat().st_size for x in tmp.iterdir() if x.exists()) if tmp else 0)
            time.sleep(0.05)

    th = threading.Thread(target=poll)
    th.start()
    t0 = time.perf_counter()
    p = subprocess.run([launcher(), "taskset", "-c", CORES, "bash", "-c", cmd], stderr=subprocess.PIPE, text=True)
    wall = time.perf_counter() - t0
    stop.set()
    th.join()
    assert p.returncode == 0, cmd
    return wall, int(p.stderr.strip().splitlines()[-1]) / 1024, peak[0] / 1e6


def measure():
    if not SRC.exists():
        subprocess.run(["curl", "-sSfL", "-o", str(SRC), URL], check=True)
    WORK.mkdir(parents=True, exist_ok=True)
    text = SRC.read_bytes()
    (WORK / "wordcount.py").write_text(WORDCOUNT_PY)
    tmp = WORK / "sort_tmp"
    tmp.mkdir(exist_ok=True)
    keys = list(CMDS) + ["sort file"]
    res = {"src_bytes": len(text), "sizes_mb": [], "wall": {k: [] for k in keys}, "rss": {k: [] for k in keys},
           "spill_mb": {k: [] for k in keys}}
    for r in REPEATS:
        f = WORK / f"shakespeare_x{r}.txt"
        f.write_bytes(text * r)
        subprocess.run(["cat", str(f)], stdout=subprocess.DEVNULL)  # warm the page cache
        res["sizes_mb"].append(len(text) * r / 1e6)
        wf = WORK / f"words_x{r}.txt"
        subprocess.run(["bash", "-c", TOKENIZE.format(f=f, w=wf)], check=True)
        for k in keys:
            cmd = SORT_FILE if k == "sort file" else CMDS[k]
            o = WORK / f"out_{k.split()[0]}_{r}.txt"
            walls, rss, spill = [], [], []
            for _ in range(3 if r <= 40 else 1):
                w, m, sp = run(cmd.format(f=f, o=o, t=tmp, w=wf), tmp)
                walls.append(w)
                rss.append(m)
                spill.append(sp)
            res["wall"][k].append(min(walls))
            res["rss"][k].append(max(rss))
            res["spill_mb"][k].append(max(spill))
            print(f"x{r:4d} {k:9s} {min(walls):7.2f} s {max(rss):8.1f} MiB  temp files {max(spill):7.1f} MB", flush=True)
        f.unlink()
        wf.unlink()
    # top words on the original corpus, from the pipeline itself
    o = WORK / "top.txt"
    subprocess.run(["bash", "-c", CMDS["pipeline"].format(f=SRC, o=o, t=tmp)], check=True)
    res["top"] = [(int(n), w) for n, w in (line.split() for line in o.read_text().splitlines()[:15])]
    res["vocab"] = sum(1 for _ in o.read_text().splitlines())
    res["words"] = sum(int(line.split()[0]) for line in o.read_text().splitlines())
    CACHE.write_text(json.dumps(res, indent=1))
    return res


res = measure() if ("--measure" in sys.argv or not CACHE.exists()) else json.loads(CACHE.read_text())
mb = np.array(res["sizes_mb"])

fig, (a, b, c) = new_figure(1, 3, height=3.4)

# a: the answer the pipeline gives
top = res["top"][:12][::-1]
a.barh(range(len(top)), [n / 1000 for n, _ in top], color=C["blue"], height=0.7)
a.set_yticks(range(len(top)), [w for _, w in top])
a.tick_params(axis="y", length=0)
a.set_xlabel("occurrences (thousands)")
panel(a, "a", "What the pipeline prints", f"top words of tiny-shakespeare ({res['src_bytes'] / 1e6:.1f} MB)")
a.text(0.97, 0.04, f"{res['words']:,} words\n{res['vocab']:,} distinct", transform=a.transAxes, ha="right",
       va="bottom", fontsize=8, color=GREY)

style = {"pipeline": (C["blue"], "o"), "awk": (C["orange"], "s"), "python": (C["green"], "^"),
         "grep -c": (C["black"], "x")}
labels = {"pipeline": "tr | sort | uniq -c | sort", "awk": "awk (hash table)", "python": "Python Counter",
          "grep -c": "grep -c (just reads)"}

# b: wall time vs input size
for k, (col, m) in style.items():
    b.plot(mb, res["wall"][k], marker=m, color=col, label=labels[k], ms=4)
b.set_xscale("log")
b.set_yscale("log")
b.set_xlabel("input size (MB)")
b.set_ylabel("wall time (s)")
b.set_xticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
b.set_ylim(0.007, 150)
b.legend(loc="upper left", handlelength=1.6)
panel(b, "b", "Time", "same word count, 4 cores, warm page cache")

# c: peak memory vs input size
for k, (col, m) in style.items():
    c.plot(mb, res["rss"][k], marker=m, color=col, ms=4)
c.plot(mb, res["rss"]["sort file"], marker="o", mfc="white", color=C["blue"], ls="--", ms=4)
c.set_xscale("log")
c.set_yscale("log")
c.set_xlabel("input size (MB)")
c.set_ylabel("peak memory, largest process (MiB)")
c.set_xticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
c.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
c.set_ylim(1, 2e4)
spill = res["spill_mb"]["pipeline"][-1]
c.text(0.03, 0.97, "dashed: sort words.txt, the sort stage\ngiven a file: its buffer grows with the file",
       transform=c.transAxes, ha="left", va="top", fontsize=8, color=C["blue"])
c.text(0.97, 0.47, f"pipeline: sort reads a pipe, keeps\n~8 MiB and spills {spill:.0f} MB to temp files",
       transform=c.transAxes, ha="right", va="top", fontsize=8, color=C["blue"])
panel(c, "c", "Memory", "streaming stays flat; sort depends on its input")

save(fig, "pipes-text-word-count")
for k in res["wall"]:
    print(k, "wall", [round(x, 2) for x in res["wall"][k]], "rss", [round(x, 1) for x in res["rss"][k]],
          "spill", [round(x, 1) for x in res["spill_mb"][k]])
print("sizes", mb, "top", res["top"][:5], res["words"], res["vocab"])
