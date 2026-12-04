#!/usr/bin/env python3
"""Every `momasplat ...` command the documentation shows, checked against the real parser.

Documentation drifts away from a CLI silently: the command keeps working, the page keeps
rendering, and the first person to notice is a reader following it. This walks every fenced
`momasplat ...` line in the docs and asks the argument parser whether that command and those
flags exist.

It checks flag values as well as flag names, because the defect that prompted it was a real
flag with an impossible value: the quickstart and `notes/reproduce.md` both told a reader to
pass their own reconstruction config as `--domain`, which the generation commands reject --
`--domain` is `sim` or `real`, and the reader's own tree is the `--variant`.

It still does not replace reading the page. A command can be spelled correctly, accepted by
the parser, and point at the wrong tree.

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

# Commands whose --domain is the GENERATION domain and must be sim or real. The others
# (reconstruct, scene-up, new-variant) take a reconstruction config name there instead.
GENERATION_SIDE = {"generate", "bridge", "object-poses", "demos", "show"}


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
        # Keep flag VALUES as well, so a real flag with an impossible value is catchable.
        vals = {}
        for j, t in enumerate(toks[1:], start=1):
            if t.startswith("--"):
                if "=" in t:
                    k, v = t.split("=", 1)
                    vals[k] = v
                elif j + 1 < len(toks) and not toks[j + 1].startswith("-"):
                    vals[t] = toks[j + 1]
        out.append((i, cmd, flags, vals))
    return out


def main():
    pm = parser_map()
    problems = []
    seen = 0
    for path in doc_paths():
        rel = os.path.relpath(path, HERE)
        for lineno, cmd, flags, vals in invocations(path):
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
            # A real flag with an impossible value. This is the half the flag check misses:
            # notes/reproduce.md and the quickstart both told a reader to pass their own
            # reconstruction config as `--domain`, which these commands reject outright --
            # `--domain` is sim or real and the reader's own tree is the `--variant`.
            d = vals.get("--domain")
            if cmd in GENERATION_SIDE and d and not PLACEHOLDER.match(d) \
                    and d not in ("sim", "real"):
                problems.append((rel, lineno,
                                 f"`momasplat {cmd} --domain {d}` -- domain is 'sim' or 'real'",
                                 "a reconstruction config or your own tree goes in --variant"))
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
