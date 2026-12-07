"""CUDA, Drivers and Python Environments note: what `pip install torch` downloads on Linux, from PyPI metadata.

For each PyTorch release x.y.0 on PyPI, read its dependency list (requires_dist), keep the requirements that apply
on Linux x86_64 (the nvidia-* CUDA libraries and triton; from 2.11 on, partly through the cuda-toolkit[...] meta
package, whose "13.0.*"-style pins are resolved to the newest matching release as pip would), and look up the size of
the Linux x86_64 wheel of every one of them, plus torch's own wheel (CPython 3.11 build). Small pure-Python
dependencies (sympy, networkx, cuda-bindings, ...) are left out.
Sizes are compressed download sizes as PyPI reports them; installed sizes are larger.
Metadata is cached in data/cuda_environments_wheels.json; run with --fetch to refresh it from pypi.org.
"""
import json
import re
import subprocess
import sys
import time

from packaging.requirements import Requirement
from packaging.version import Version

from nbstyle import C, DATA, GREY, LIGHT, new_figure, np, panel, save

CACHE = DATA / "cuda_environments_wheels.json"
DETAIL = "2.5.1"  # the version the note uses in its examples


_http = {}


def get(url):
    if url not in _http:
        for attempt in range(5):
            p = subprocess.run(["curl", "-sSf", "--max-time", "60", url], capture_output=True)
            if p.returncode == 0:
                break
            time.sleep(2 + 3 * attempt)
        else:
            raise RuntimeError(f"failed: {url}")
        _http[url] = p.stdout
    return _http[url]


def pypi(name, version=None):
    url = f"https://pypi.org/pypi/{name}/{version}/json" if version else f"https://pypi.org/pypi/{name}/json"
    return json.loads(get(url))


def wheel_requires(url):
    """Requires-Dist of one wheel, from the metadata file PyPI serves next to it (PEP 658). PyPI's JSON
    'requires_dist' comes from just one of a release's wheels, which for some releases is not the Linux one."""
    meta = get(url + ".metadata").decode()
    return [line.split(":", 1)[1].strip() for line in meta.splitlines() if line.startswith("Requires-Dist:")]


def linux_wheel(files, prefer=("cp311", "cp312", "py3")):
    whl = [f for f in files if f["filename"].endswith(".whl") and "x86_64" in f["filename"]]
    for tag in prefer:
        hit = sorted((f for f in whl if f"-{tag}-" in f["filename"]), key=lambda f: f["filename"])
        if hit:
            return hit[0]["filename"], hit[0]["size"], hit[0]["url"]
    return None


def any_wheel(files):
    return linux_wheel(files) or any(f["filename"].endswith("-none-any.whl") for f in files)


ENV = dict(platform_system="Linux", platform_machine="x86_64", sys_platform="linux", os_name="posix",
           python_version="3.11", python_full_version="3.11.9", implementation_name="cpython",
           platform_python_implementation="CPython")
_releases = {}


def resolve(req):
    """Pick the version pip would install for a requirement: the newest release that satisfies it and has a wheel."""
    if req.name not in _releases:
        _releases[req.name] = pypi(req.name)["releases"]
    ok = [v for v in _releases[req.name] if not Version(v).is_prerelease and req.specifier.contains(v)
          and any_wheel(_releases[req.name][v])]
    return max(ok, key=Version) if ok else None


def linux_deps(requires, extras=()):
    """nvidia-* and triton wheels that a list of requirements pulls in on Linux x86_64 (through cuda-toolkit too)."""
    out = []
    for line in requires or []:
        req = Requirement(line)
        if req.marker and not any(req.marker.evaluate(dict(ENV, extra=e)) for e in (extras or ("",))):
            continue
        if req.name.startswith("nvidia-") or req.name in ("triton", "pytorch-triton"):
            ver = resolve(req)
            fn, size, _ = linux_wheel(pypi(req.name, ver)["urls"])
            out.append(dict(name=req.name, version=ver, file=fn, size=size))
        elif req.name == "cuda-toolkit" and req.extras:
            ver = resolve(req)
            out += linux_deps(pypi(req.name, ver)["info"]["requires_dist"], tuple(req.extras))
    return out


def fetch():
    releases = sorted((v for v in pypi("torch")["releases"] if re.fullmatch(r"2\.\d+\.0", v)),
                      key=lambda v: int(v.split(".")[1]))
    if DETAIL not in releases:
        releases.append(DETAIL)
    out = {}
    for v in releases:
        d = pypi("torch", v)
        fn, size, url = linux_wheel(d["urls"])
        deps = list({x["name"]: x for x in reversed(linux_deps(wheel_requires(url)))}.values())[::-1]  # one per name
        out[v] = dict(file=fn, size=size, upload=d["urls"][0]["upload_time"][:10], deps=deps)
        print(v, fn, size / 1e6, "MB +", sum(x["size"] for x in deps) / 1e6, "MB in", len(deps), "deps", flush=True)
    CACHE.write_text(json.dumps(out, indent=1))


if "--fetch" in sys.argv or not CACHE.exists():
    fetch()
data = json.loads(CACHE.read_text())


def short(name):
    return re.sub(r"^nvidia-|-cu1[123]$", "", name)


fig, (a, b) = new_figure(1, 2, height=3.6, gridspec_kw=dict(width_ratios=[1, 1.25]))
fig.subplots_adjust(wspace=0.42)

# a: one release in detail
r = data[DETAIL]
items = [("torch itself", r["size"], "torch")] + [(short(x["name"]), x["size"],
         "triton" if "triton" in x["name"] else "nvidia") for x in r["deps"]]
items.sort(key=lambda t: t[1])
colors = {"torch": C["blue"], "nvidia": C["green"], "triton": C["orange"]}
y = np.arange(len(items))
a.barh(y, [s / 1e6 for _, s, _ in items], color=[colors[k] for *_, k in items], height=0.7)
a.set_yticks(y, [n for n, *_ in items])
a.tick_params(axis="y", length=0, labelsize=7.5)
a.set_xlabel("download size (MB, compressed wheel)")
tot = sum(s for _, s, _ in items)
nv = sum(s for _, s, k in items if k == "nvidia")
for yi, (_, s, _) in zip(y, items):
    if s > 50e6:
        a.text(s / 1e6 + 10, yi, f"{s / 1e6:.0f}", va="center", fontsize=7.5)
a.text(0.97, 0.04, f"total {tot / 1e9:.2f} GB\nnvidia-* CUDA libraries {nv / 1e9:.2f} GB", transform=a.transAxes,
       ha="right", va="bottom", fontsize=8)
panel(a, "a", f"pip install torch=={DETAIL}", "Linux x86_64 wheels it downloads, from PyPI metadata")

# b: over releases
vers = [v for v in data if v.endswith(".0")]
vers.sort(key=lambda v: int(v.split(".")[1]))
x = np.arange(len(vers))
tw = np.array([data[v]["size"] for v in vers]) / 1e9
nw = np.array([sum(d["size"] for d in data[v]["deps"] if d["name"].startswith("nvidia-")) for v in vers]) / 1e9
trw = np.array([sum(d["size"] for d in data[v]["deps"] if "triton" in d["name"]) for v in vers]) / 1e9
b.bar(x, tw, color=C["blue"], width=0.7, label="torch wheel")
b.bar(x, nw, bottom=tw, color=C["green"], width=0.7, label="nvidia-* CUDA libraries")
b.bar(x, trw, bottom=tw + nw, color=C["orange"], width=0.7, label="triton")
def cuda_of(v):
    rt = [d["version"] for d in data[v]["deps"] if d["name"].startswith("nvidia-cuda-runtime")]
    return ".".join(rt[0].split(".")[:2]) if rt else "?"


b.set_xticks(x, [v.split(".")[1] for v in vers], fontsize=8)
for xi, v in zip(x, vers):
    b.text(xi, 0.06, f"cu {cuda_of(v)}", rotation=90, ha="center", va="bottom", fontsize=7.5, color="white")
b.set_xlabel("PyTorch release 2.y.0, by y (white: the CUDA version it bundles)")
b.set_ylabel("download size (GB)")
b.set_xlim(-0.6, len(vers) - 0.4)
b.legend(loc="upper left")
for xi, v in zip(x, vers):
    if v in (vers[0], vers[-1]):
        b.text(xi, tw[xi] + nw[xi] + trw[xi] + 0.04, f"{tw[xi] + nw[xi] + trw[xi]:.1f}", ha="center", fontsize=7.5)
panel(b, "b", "Releases over time", "same lookup for every x.y.0 release")

save(fig, "cuda-environments-wheel-sizes")
for v in vers:
    d = data[v]
    print(v, d["upload"], d["file"], round(d["size"] / 1e6), "MB; deps",
          ", ".join(f"{short(x['name'])}={x['version']}:{x['size'] / 1e6:.0f}" for x in d["deps"]))
print("cuda", [cuda_of(v) for v in vers])
print(DETAIL, "total", tot / 1e9, "nvidia", nv / 1e9, "torch", r["size"] / 1e9)
