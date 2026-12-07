#!/usr/bin/env python3
"""Give the ## and ### headings of each Vietnamese note the ids of the English headings.

    python3 bin/vi_heading_ids.py <built-site-dir> [_notebooks_vi/<path>.md ...]

Section links ([[Note#Heading]], #anchors) and the EN/VI switch then land on the same section in both languages.
Reads the English ids from the built site (<built-site-dir>/notebooks/<path>/index.html) and writes them as kramdown
`{#id}` after each Vietnamese heading, in order. A note whose heading count differs from the English one is skipped
and reported. Run it after building the site, then build again.
"""
import glob
import os
import re
import sys

site = sys.argv[1]
files = sys.argv[2:] or sorted(glob.glob("_notebooks_vi/**/*.md", recursive=True))
bad = 0
for vi_path in files:
    rel = os.path.relpath(vi_path, "_notebooks_vi")[: -len(".md")]
    html_path = os.path.join(site, "notebooks", rel, "index.html")
    if not os.path.exists(html_path):
        print(f"skip {vi_path}: no English page at {html_path}")
        bad += 1
        continue
    html = open(html_path, encoding="utf-8").read()
    a = html.find('<article class="post-content">')
    b = html.find("</article>", a)
    ids = re.findall(r'<h[23] id="([^"]+)"', html[a:b])

    lines = open(vi_path, encoding="utf-8").read().split("\n")
    fence = None
    in_front = 0
    heads = []
    for i, line in enumerate(lines):
        if i == 0 and line == "---":
            in_front = 1
            continue
        if in_front == 1:
            if line == "---":
                in_front = 2
            continue
        m = re.match(r"^(`{3,}|~{3,})", line)
        if m:
            if fence is None:
                fence = m.group(1)
            elif line.startswith(fence):
                fence = None
            continue
        if fence is None and re.match(r"^(#{2,3} |<h[23][ >])", line):
            heads.append(i)
    if len(heads) != len(ids):
        print(f"skip {vi_path}: {len(heads)} headings, English page has {len(ids)}")
        bad += 1
        continue
    for i, hid in zip(heads, ids):
        line = lines[i]
        if line.startswith("<h"):
            lines[i] = re.sub(r'^<h([23])[^>]*>', lambda m: f'<h{m.group(1)} id="{hid}">', line)
            continue
        text = re.sub(r"\s*\{#[^}]*\}\s*$", "", line)
        if hid[0].isalpha():
            lines[i] = f"{text} {{#{hid}}}"
        else:
            # kramdown ignores {#id} when the id starts with a digit: write the heading as HTML instead.
            level = len(text) - len(text.lstrip("#"))
            lines[i] = f'<h{level} id="{hid}">{text[level:].strip()}</h{level}>'
    open(vi_path, "w", encoding="utf-8").write("\n".join(lines))
print(f"{len(files) - bad} notes updated, {bad} skipped")
sys.exit(1 if bad else 0)
