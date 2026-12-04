#!/usr/bin/env python3
"""Every `momasplat ...` command the documentation shows, checked against the real parser.

Documentation drifts away from a CLI silently: the command keeps working, the page keeps
rendering, and the first person to notice is a reader following it. This walks every fenced
`momasplat ...` line in the docs and asks the argument parser whether that command and those
flags exist.

It found the quickstart telling a reader to reconstruct their own capture and then generate
with `--domain sim`, which is this project's own live-tree config -- the `--variant` layer that
connects the two appeared in one line of the docs. That is a different kind of error from the
ones here (a real flag with the wrong value), so this does not replace reading the page; it
catches the mechanical half.

Placeholders are expected and skipped: `<config>`, `<name>`, `<N>`, `<u/m>` and friends.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

# Files a reader follows. notes/ is included: it is linked from the site and carries commands.
DOC_DIRS = ["docs", "notes"]
DOC_FILES = ["README.md", "INSTALL.md", "AGENTS_REF.md"]

PLACEHOLDER = re.compile(r"^<.*>$|^\$\{.*\}$|^N$|^X$")


def parser_map():
    """``{command: set of accepted option strings}`` from the CLI's own parser."""
    from momasplat.cli import build_parser

    p = build_parser()
    subs = [a for a in p._actions if getattr(a, "choices", None)]
    if not subs:
        raise SystemExit("check_docs_commands: no subparsers found on the CLI parser")
    out = {}
    for name, sp in subs[0].choices.items():
        flags = set()
        for act in sp._actions:
            flags.update(act.option_strings)
        out[name] = flags
    return out


def doc_paths():
    paths = [os.path.join(HERE, f) for f in DOC_FILES]
    for d in DOC_DIRS:
        root = os.path.join(HERE, d)
        for dirpath, _dirs, names in os.walk(root):
            paths += [os.path.join(dirpath, n) for n in names if n.endswith(".md")]
    return [p for p in paths if os.path.isfile(p)]


def invocations(path):
    """``(line number, command, [flags])`` for each momasplat invocation in a file."""
    out = []
    for i, line in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
        s = line.strip().lstrip("$").strip()
        # `momasplat x`, `bin/momasplat x`, `./bin/momasplat x`, `python -m momasplat x`
        m = re.match(r"^(?:\./)?(?:bin/)?momasplat\s+(.*)$", s) or \
            re.match(r"^python3?\s+-m\s+momasplat\s+(.*)$", s)
        if not m:
            continue
        rest = m.group(1)
        # Drop shell noise: comments, pipes, redirects, continuations.
        rest = re.split(r"\s+#|\||>|&&", rest)[0].replace("\\", " ").strip()
        toks = rest.split()
        if not toks:
            continue
        cmd, flags = toks[0], [t for t in toks[1:] if t.startswith("--")]
        if PLACEHOLDER.match(cmd) or cmd.startswith("-"):
            continue
        out.append((i, cmd, flags))
    return out


def main():
    pm = parser_map()
    problems = []
    seen = 0
    for path in doc_paths():
        rel = os.path.relpath(path, HERE)
        for lineno, cmd, flags in invocations(path):
            seen += 1
            if cmd not in pm:
                problems.append((rel, lineno, f"no such command: {cmd!r}",
                                 "commands are: " + ", ".join(sorted(pm))))
                continue
            for f in flags:
                base = f.split("=")[0]
                if base not in pm[cmd]:
                    problems.append((rel, lineno,
                                     f"`momasplat {cmd}` has no flag {base}",
                                     "it accepts: " + " ".join(sorted(pm[cmd]))))
    if not problems:
        print(f"every documented momasplat command is real "
              f"({seen} invocations across {len(doc_paths())} files, "
              f"{len(pm)} commands)")
        return 0
    print(f"{len(problems)} documented command(s) the CLI does not accept:\n")
    for rel, lineno, what, detail in problems:
        print(f"  {rel}:{lineno}  {what}")
        print(f"      {detail}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
