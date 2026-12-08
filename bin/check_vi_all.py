#!/usr/bin/env python3
"""Check that the Vietnamese notebook still matches the English one.

    python3 bin/check_vi_all.py

Fails (exit 1) when an English note in _notebooks/ has no Vietnamese twin in _notebooks_vi/, when a Vietnamese note
has no English original, or when a twin fails bin/check_vi_note.py (math, links, headings, code, figures, widgets
that differ from the English note). Run it after changing an English note; CI runs it on every push
(.github/workflows/notebook-vi.yml).
"""
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)

en = {os.path.relpath(p, "_notebooks") for p in glob.glob("_notebooks/**/*.md", recursive=True)}
vi = {os.path.relpath(p, "_notebooks_vi") for p in glob.glob("_notebooks_vi/**/*.md", recursive=True)}
problems = []
for rel in sorted(en - vi):
    problems.append(f"no Vietnamese twin: _notebooks_vi/{rel} (translate _notebooks/{rel})")
for rel in sorted(vi - en):
    problems.append(f"no English original for _notebooks_vi/{rel}")
for rel in sorted(en & vi):
    r = subprocess.run([sys.executable, os.path.join(HERE, "check_vi_note.py"), f"_notebooks/{rel}"], capture_output=True, text=True)
    if r.returncode != 0:
        errors = [line for line in r.stdout.splitlines() if line.startswith("ERROR")]
        problems.append(f"_notebooks_vi/{rel} differs from the English note:\n    " + "\n    ".join(errors or [r.stdout.strip() or r.stderr.strip()]))
for p in problems:
    print(p)
print(f"{len(en & vi)} notes in both languages; {len(problems)} problem(s)")
sys.exit(1 if problems else 0)
