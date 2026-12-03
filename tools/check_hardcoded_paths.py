#!/usr/bin/env python3
"""Author-machine paths hardcoded in SHIPPED (git-tracked) code.

Run from the repository root:   python tools/check_hardcoded_paths.py

A path like /data-local/arnavb21/pipeline-momasplat resolves on the machine it was written on
and nowhere else, so running the code HERE cannot find the bug -- which is why this is a static
check. Two real ones were on the generation path on 2026-12-03:
`subprocess.run(cwd=<that path>)` to launch compute_centroids.py, and a module-level
`sys.path.insert` followed by an import that fails outright if the path is wrong.

Only CODE counts: string literals in .py, EXCLUDING docstrings (a docstring is itself a string
constant, so an unfiltered walk reports every module whose header merely mentions a path), and
non-comment lines in .sh. Configs are excluded -- their `root:` is overridable with
MOMASPLAT_ROOT by design.

★ EACH HIT IS CLASSIFIED, and the classification is the useful part: a hit with an
  `isdir`/`exists` test just above it is a FALLBACK (the sibling is resolved from __file__
  first, the old path kept as a last resort), which is the pattern to convert bare hits into.
  Only "BARE" hits are defects.
"""
import ast, os, subprocess, sys

NEEDLES = ("/data-local/arnavb21", "/u/arnavb21", "/home/arnavb21")


def tracked(repo):
    out = subprocess.run(["git", "ls-files"], cwd=repo, capture_output=True, text=True)
    return [p for p in out.stdout.split() if p.endswith((".py", ".sh"))]


def classify(path, lineno):
    """FALLBACK when a sibling existence test sits just above the hit."""
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except Exception:
        return "BARE"
    # ★ LOOK BELOW AS WELL AS ABOVE. The fallback is often written as a loop or a ternary with
    #   the guard UNDER the literal, so an above-only window misreads correctly fixed code --
    #   it misread this repository's own render_sample_viz.py.
    ctx = "\n".join(lines[max(0, lineno - 7):lineno + 4])
    return "fallback" if ("isdir" in ctx or "os.path.exists" in ctx) else "BARE"


_TEXT_CACHE = {}


def _stem(rel):
    return os.path.basename(rel)[:-3] if rel.endswith(".py") else os.path.basename(rel)


def referenced_by(repo, rel, repos):
    """Other tracked files that mention this file's name -- shown so a human can judge."""
    out = []
    for r in repos:
        for other_rel, text in _TEXT_CACHE.get(r, []):
            if other_rel == rel and r == repo:
                continue
            if _stem(rel) in text:
                out.append(os.path.basename(other_rel))
    return sorted(set(out))


def main():
    repos = [os.path.join("third_party", d) for d in sorted(os.listdir("third_party"))
             if os.path.exists(os.path.join("third_party", d, ".git"))]
    repos.append(".")
    bare = fallback = 0
    unreached = []
    reachable = 0
    for r in repos:                       # one read per file, reused by referenced_by()
        _TEXT_CACHE[r] = []
        for rel in tracked(r):
            fp = os.path.join(r, rel)
            if os.path.isfile(fp):
                try:
                    _TEXT_CACHE[r].append((rel, open(fp, encoding="utf-8",
                                                      errors="replace").read()))
                except Exception:
                    pass
    for repo in repos:
        for rel in tracked(repo):
            full = os.path.join(repo, rel)
            if not os.path.isfile(full):
                continue
            try:
                text = open(full, encoding="utf-8", errors="replace").read()
            except Exception:
                continue
            if not any(n in text for n in NEEDLES):
                continue
            hits = []
            if rel.endswith(".py"):
                try:
                    tree = ast.parse(text)
                except SyntaxError:
                    continue
                # ★ A DOCSTRING IS A STRING CONSTANT, so an ast.Constant walk flags prose.
                #   Collect the docstring nodes and skip them, or every module that MENTIONS a
                #   path in its header reads as a defect -- which is how this tool first
                #   reported arm_fk.py and head_fk.py.
                docstrings = set()
                for holder in ast.walk(tree):
                    if isinstance(holder, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                                           ast.ClassDef)):
                        body = getattr(holder, "body", None)
                        if body and isinstance(body[0], ast.Expr) and \
                           isinstance(body[0].value, ast.Constant) and \
                           isinstance(body[0].value.value, str):
                            docstrings.add(id(body[0].value))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                       and id(node) not in docstrings:
                        if any(n in node.value for n in NEEDLES):
                            hits.append((node.lineno, node.value.strip().splitlines()[0]))
            else:
                for i, line in enumerate(text.splitlines(), 1):
                    st = line.strip()
                    if not st.startswith("#") and any(n in st for n in NEEDLES):
                        hits.append((i, st))
            for lineno, snippet in hits:
                if classify(full, lineno) != "BARE":
                    fallback += 1
                    continue
                bare += 1
                who = referenced_by(repo, rel, repos)
                if who:
                    reachable += 1
                    print(f"★ {repo}/{rel}:{lineno}  {snippet[:72]}")
                    print(f"      referenced by: {', '.join(who[:3])}")
                else:
                    unreached.append(f"{repo}/{rel}:{lineno}")
    print(f"\n{bare} bare, {fallback} fallback (sibling resolved first)")
    if unreached:
        # ★ NOISE IS WHAT KILLS A CHECK. Most bare hits live in scratch and demo scripts that
        #   nothing in the release invokes, so listing them all buries the two that matter.
        print(f"{len(unreached)} of the bare ones are in files no other tracked file "
              f"references, so nothing invokes them:")
        for u in unreached:
            print(f"      {u}")
    print("\nA bare hit in code something references is the defect; convert it to the "
          "fallback form\n(resolve the sibling from __file__, keep the old path as a "
          "last resort).")
    # ★ THIS IS A REPORT, NOT A GATE, AND IT EXITS 0 ON PURPOSE. Name-based reachability
    #   cannot separate "something invokes this" from "a cluster of scratch scripts reference
    #   each other" -- tried transitively from the release's entry points and the island still
    #   came out live. A check that always fails is as useless as one that never does, so it
    #   classifies and leaves the judgement to a human: a hit in code on a documented path is
    #   the defect, and `referenced by` is there to tell you which those are.
    return 0


if __name__ == "__main__":
    sys.exit(main())
