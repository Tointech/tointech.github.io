#!/usr/bin/env python3
"""Check a Vietnamese notebook note against its English source.

    python3 bin/check_vi_note.py _notebooks/<path>.md [_notebooks_vi/<path>.md]

Verifies that the translation kept everything that must not change: front matter (except title), math, wikilink
targets, headings (count and level), code blocks, figures, images, links, SVGs, widgets and their non-text config.
Also warns about paragraphs that still look English. Exit code 1 on any error.
"""
import json
import re
import sys
from collections import Counter

import yaml

VI_CHARS = re.compile(r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]", re.I)
TEXT_KEYS = {"prompt", "hint", "label", "title", "caption", "text", "desc", "description", "message", "note", "name", "done", "intro", "success", "explain", "question", "answer", "help", "legend", "xlabel", "ylabel"}


def split(path):
    src = open(path, encoding="utf-8").read()
    m = re.match(r"---\n(.*?)\n---\n(.*)", src, re.S)
    if not m:
        raise SystemExit(f"{path}: no front matter")
    return yaml.safe_load(m.group(1)) or {}, m.group(2)


def fences(body):
    return re.findall(r"^(`{3,}|~{3,})[^\n]*\n(.*?)^\1", body, re.S | re.M)


def strip_code(body):
    return re.sub(r"^(`{3,}|~{3,})[^\n]*\n.*?^\1", "", body, flags=re.S | re.M)


def code_lines(code):
    # Code must stay the same; comments may be translated, so drop "# ..." / "// ..." comment text.
    out = []
    for line in code.split("\n"):
        line = re.sub(r"(^|\s)(#|//)\s.*$", r"\1\2", line)
        out.append(line.rstrip())
    return out


def configs(body):
    return re.findall(r"data-config='([^']*)'", body)


def skeleton(obj):
    """JSON with human-readable strings blanked, so everything else can be compared."""
    if isinstance(obj, dict):
        return {k: ("<text>" if k in TEXT_KEYS and isinstance(v, str) else skeleton(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [skeleton(v) for v in obj]
    return obj


def main():
    en_path = sys.argv[1]
    vi_path = sys.argv[2] if len(sys.argv) > 2 else en_path.replace("_notebooks/", "_notebooks_vi/", 1)
    en_fm, en = split(en_path)
    try:
        vi_fm, vi = split(vi_path)
    except FileNotFoundError:
        raise SystemExit(f"missing: {vi_path}")
    errors, warns = [], []

    for k in set(en_fm) | set(vi_fm):
        if k in ("title", "subtitle"):  # subtitle: optional Vietnamese gloss under the English title
            continue
        if en_fm.get(k) != vi_fm.get(k):
            errors.append(f"front matter '{k}' differs: {en_fm.get(k)!r} -> {vi_fm.get(k)!r}")
    if not vi_fm.get("title"):
        errors.append("front matter: no title")

    en_nc, vi_nc = strip_code(en), strip_code(vi)

    def same(name, a, b, show=3):
        ca, cb = Counter(a), Counter(b)
        if ca != cb:
            lost = list((ca - cb).elements())[:show]
            extra = list((cb - ca).elements())[:show]
            errors.append(f"{name}: {len(a)} in English, {len(b)} in Vietnamese; missing {lost} extra {extra}")

    same("math", re.findall(r"\$\$(.+?)\$\$", en_nc, re.S), re.findall(r"\$\$(.+?)\$\$", vi_nc, re.S))
    same("wikilink targets", [t.strip() for t in re.findall(r"\[\[([^\]|]+)", en_nc)], [t.strip() for t in re.findall(r"\[\[([^\]|]+)", vi_nc)])
    # Markdown headings, or <h2>/<h3> (used where the English id starts with a digit, which kramdown's {#id} refuses).
    def levels(body):
        return [len(m[0]) if m[0] else int(m[1]) for m in re.findall(r"^(?:(#{2,3}) |<h([23])[ >])", body, re.M)]

    en_h, vi_h = levels(en_nc), levels(vi_nc)
    if en_h != vi_h:
        errors.append(f"headings: English {en_h} vs Vietnamese {vi_h}")
    ef, vf = fences(en), fences(vi)
    if len(ef) != len(vf):
        errors.append(f"code blocks: {len(ef)} in English, {len(vf)} in Vietnamese")
    else:
        for i, ((_, a), (_, b)) in enumerate(zip(ef, vf)):
            if code_lines(a) != code_lines(b):
                errors.append(f"code block {i + 1} changed (only # comments may be translated)")
    same("URLs", re.findall(r"https?://[^\s)\"'<>]+", en_nc), re.findall(r"https?://[^\s)\"'<>]+", vi_nc))
    same("in-page anchors", re.findall(r"\]\((#[^)]*)\)|href=\"(#[^\"]*)\"", en_nc), re.findall(r"\]\((#[^)]*)\)|href=\"(#[^\"]*)\"", vi_nc))
    same("images", re.findall(r"<img[^>]*src=\"([^\"]+)\"|!\[[^\]]*\]\(([^)]+)\)", en_nc), re.findall(r"<img[^>]*src=\"([^\"]+)\"|!\[[^\]]*\]\(([^)]+)\)", vi_nc))
    for tag in ["<svg", "<figure", "<figcaption", "<table", "<details", "<text", "<line", "<path", "<rect", "<circle"]:
        a, b = en_nc.count(tag), vi_nc.count(tag)
        if a != b:
            errors.append(f"{tag}>: {a} in English, {b} in Vietnamese")
    same("kramdown attribute lines", re.findall(r"^\{:[^}]*\}", en_nc, re.M), re.findall(r"^\{:[^}]*\}", vi_nc, re.M))
    same("widgets", re.findall(r'data-widget="([^"]+)"', en_nc), re.findall(r'data-widget="([^"]+)"', vi_nc))
    same("classes", re.findall(r'class="([^"]+)"', en_nc), re.findall(r'class="([^"]+)"', vi_nc), show=5)
    same("svg geometry", re.findall(r'\b(?:x|y|x1|y1|x2|y2|cx|cy|r|d|points|viewBox|width|height)="[^"]*"', en_nc), re.findall(r'\b(?:x|y|x1|y1|x2|y2|cx|cy|r|d|points|viewBox|width|height)="[^"]*"', vi_nc), show=3)

    ec, vc = configs(en_nc), configs(vi_nc)
    if len(ec) != len(vc):
        errors.append(f"data-config: {len(ec)} in English, {len(vc)} in Vietnamese (a ' inside the JSON ends the attribute)")
    else:
        for i, (a, b) in enumerate(zip(ec, vc)):
            try:
                ja, jb = json.loads(a), json.loads(b)
            except json.JSONDecodeError as e:
                errors.append(f"data-config {i + 1}: invalid JSON in Vietnamese ({e})")
                continue
            if skeleton(ja) != skeleton(jb):
                errors.append(f"data-config {i + 1}: something other than the readable text changed")

    # Paragraphs that still read as English: long prose lines with no Vietnamese letters.
    for line in vi_nc.split("\n"):
        prose = re.sub(r"\$\$.*?\$\$|\[\[[^\]]*\]\]|<[^>]+>|`[^`]*`|\([^)]*https?://[^)]*\)|\{:[^}]*\}", " ", line)
        words = re.findall(r"[A-Za-z]{3,}", prose)
        if len(words) >= 12 and not VI_CHARS.search(prose):
            warns.append("looks untranslated: " + line.strip()[:100])

    for e in errors:
        print("ERROR", e)
    for w in warns[:15]:
        print("WARN ", w)
    print(f"{vi_path}: {'OK' if not errors else str(len(errors)) + ' error(s)'}" + (f", {len(warns)} warning(s)" if warns else ""))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
