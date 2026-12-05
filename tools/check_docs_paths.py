#!/usr/bin/env python3
"""Repository paths the documentation names, checked against the files on disk.

A page that tells a reader to run a script which has since moved fails for them on their first
command and for nobody here, because the file is still on this machine under its old name in
some other checkout. This reads every markdown file the release ships and checks that each
repo-relative path it mentions exists.

It cannot tell a path you are recommending from one you are describing: a note explaining that
`docs/OLD_NAME.md` was renamed reads the same to a text scan as a page telling you to open it.
When you need to name a path that is gone, do not write it as a path.

Deliberately narrow, because a loose rule would drown in false positives: only paths beginning
with one of this repository's own top-level directories are checked. Output paths (`runs/...`),
anything holding a placeholder, and paths inside a capture are not this repository's to
guarantee.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Directories where a path can only mean a file of ours, so a miss is unambiguous.
#
# ★ bin/, scripts/ and third_party/ are DELIBERATELY NOT HERE, and the calibration is why.
#   Including them produced seven false positives against two real findings: `bin/nvcc` is
#   inside CUDA_HOME, `scripts/train.py` is the training repo's own file named in a table
#   about that repo, and `third_party/vggt-object-reconstruction` appears in a commented-out
#   line that says DROPPED. Each is a correct document. A checker that fires four times as
#   often on correct pages as on broken ones does not get run twice.
OWNED = ("momasplat/", "tools/", "configs/", "env/", "docs/", "notes/", "patches/")

# `foo/bar.py`, `foo/bar/`, with or without backticks or a markdown link around it.
PATH_RE = re.compile(r"[\w./-]+/[\w.-]+")

SKIP = re.compile(r"[<>${}*]|\.\.\.")


def candidates(text):
    stripped = text.lstrip()
    # A commented-out command is documentation of something NOT done; its paths need not exist.
    if stripped.startswith("#") and "/" in stripped:
        return
    for m in PATH_RE.finditer(text):
        p = m.group(0).rstrip(".,;:)")
        # A glob: `configs/recon_*.yaml` matches as `configs/recon_` because the regex stops at
        # the star, so look at what follows rather than at the match.
        nxt = text[m.end():m.end() + 1]
        if nxt in ("*", "?"):
            continue
        if SKIP.search(p):
            continue
        if p.startswith(OWNED):
            yield p


def md_files():
    out = [os.path.join(HERE, f) for f in ("README.md", "INSTALL.md", "AGENTS_REF.md")]
    for d in ("docs", "notes"):
        root = os.path.join(HERE, d)
        for dirpath, _dirs, names in os.walk(root):
            out += [os.path.join(dirpath, n) for n in names if n.endswith(".md")]
    return [p for p in out if os.path.isfile(p)]


def main():
    missing, checked = [], 0
    for path in md_files():
        rel = os.path.relpath(path, HERE)
        for i, line in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
            for cand in candidates(line):
                checked += 1
                if not os.path.exists(os.path.join(HERE, cand)):
                    missing.append((rel, i, cand))
    # One path can be named on many lines; report each distinct path once, with a first sighting.
    seen, uniq = set(), []
    for rel, i, cand in missing:
        if cand not in seen:
            seen.add(cand)
            uniq.append((rel, i, cand))
    if not uniq:
        print(f"every repository path the docs name exists "
              f"({checked} references across {len(md_files())} files)")
        return 0
    print(f"{len(uniq)} path(s) the docs name and this checkout does not have:\n")
    for rel, i, cand in uniq:
        print(f"  {rel}:{i}  {cand}")
    print("\nEither the file moved and the page did not, or the page is describing something\n"
          "that was never committed. Both have shipped here before.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
