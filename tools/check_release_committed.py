#!/usr/bin/env python3
"""Is what works HERE the same as what a reader would CLONE?

Run from the repository root:   python tools/check_release_committed.py

★ WHY THIS EXISTS, 2026-12-03. Generation failed from a fresh clone on a hardcoded
  `/data-local/<user>/pipeline-momasplat`. That path had ALREADY been fixed in the working
  tree here -- `tools/check_hardcoded_paths.py` had found it and the fix was sitting on disk --
  but the submodule commit was never made, so the fix existed only on the author's machine.
  Every check in this repo passed. The clone still broke.

  That is the recurring shape of this project's worst defects, one level out: not "the feature
  exists in the copy that is not running" but "the FIX exists in the copy that was never
  pushed". Nothing running locally can see it, because locally the fix is right there.

What it reports, for the parent repo and every submodule:
  - tracked files modified or staged but not committed  -> a clone does not get them
  - commits not reachable from the tracked upstream      -> a clone does not get them either
  - a submodule gitlink in the parent that points at a commit the submodule has not pushed,
    which produces a clone that cannot even check out

Untracked files are NOT reported: scratch and backups live beside the code here by convention
(`.bak_*`), and listing them would bury the signal. `git status` is the tool for those.

Exit code 1 if anything would differ in a clone, so CI or a pre-release step can gate on it.
"""
import os
import subprocess
import sys


def git(args, cwd):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def submodules(root):
    rc, out, _ = git(["config", "--file", ".gitmodules", "--get-regexp", r"^submodule\..*\.path$"], root)
    if rc != 0:
        return []
    return [line.split(None, 1)[1] for line in out.splitlines() if line.strip()]


def dirty_tracked(repo, ignore_paths=()):
    """Tracked files with staged or unstaged changes. Untracked deliberately excluded.

    `ignore_paths` drops submodule entries whose only difference is a dirty worktree inside
    the submodule (captured in patches/). A submodule whose HEAD has genuinely MOVED is a
    different thing and still reported -- that one needs a parent commit.
    """
    # ★ NOT via git() above: that helper strips stdout, which eats the leading status column
    #   of the FIRST porcelain line, so a fixed `line[3:]` then chops a character off the path
    #   ('hird_party/...'). Only the first line is affected, which is exactly the kind of bug
    #   that hides until the line you care about happens to be first. It did here.
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                       cwd=repo, capture_output=True, text=True)
    if r.returncode != 0:
        return []
    keep = []
    for l in r.stdout.splitlines():
        if not l.strip():
            continue
        path = l[3:] if len(l) > 3 else ""
        if path in ignore_paths:
            continue
        keep.append(l.rstrip())
    return keep


def worktree_dirty_only(root, path):
    """True when the submodule's HEAD still equals the parent's gitlink (only files differ)."""
    rc, recorded, _ = git(["rev-parse", f"HEAD:{path}"], root)
    rc2, head, _ = git(["rev-parse", "HEAD"], os.path.join(root, path))
    return rc == 0 and rc2 == 0 and recorded == head


def unpushed(repo):
    """Commits on HEAD not reachable from its upstream. ('', n) when there is no upstream."""
    rc, upstream, _ = git(["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"], repo)
    if rc != 0 or not upstream:
        rc2, head, _ = git(["rev-parse", "--short", "HEAD"], repo)
        return None, head if rc2 == 0 else "?"
    rc3, out, _ = git(["rev-list", "--count", f"{upstream}..HEAD"], repo)
    return upstream, (out if rc3 == 0 else "?")


def gitlink_pushed(root, path):
    """Does the parent's recorded commit for this submodule exist on the submodule's remote?"""
    rc, sha, _ = git(["rev-parse", f"HEAD:{path}"], root)
    if rc != 0:
        return None, None
    sub = os.path.join(root, path)
    # Any remote branch containing it. Empty output means no pushed branch has this commit,
    # so a clone resolving the gitlink would fail.
    rc2, out, _ = git(["branch", "-r", "--contains", sha], sub)
    return sha[:12], (out.strip() if rc2 == 0 else "")


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if git(["rev-parse", "--is-inside-work-tree"], root)[0] != 0:
        print(f"not a git repository: {root}")
        return 0

    problems = 0
    subs = submodules(root)
    # Submodules whose only difference is patch-captured worktree dirt: the parent reports
    # them as modified, but a clone is unaffected because the gitlink still resolves.
    benign = {p for p in subs
              if os.path.exists(os.path.join(root, "patches", f"{os.path.basename(p)}.patch"))
              and worktree_dirty_only(root, p)}
    repos = [("(parent)", root)] + [(p, os.path.join(root, p)) for p in subs]

    for name, repo in repos:
        if not os.path.isdir(os.path.join(repo, ".git")) and not os.path.isfile(os.path.join(repo, ".git")):
            print(f"  {name}: not initialised (no .git) -- a clone would get an empty directory")
            problems += 1
            continue

        notes = []
        dirty = dirty_tracked(repo, benign if name == "(parent)" else ())
        if dirty:
            # ★ A MODIFIED VENDORED REPO IS NOT AUTOMATICALLY A DEFECT. Repos we do not fork
            #   ship their changes through patches/<name>.patch, which is the designed path;
            #   BEHAVIOR-1K is modified here on purpose and is captured there. Calibrated on
            #   that known-good case -- a check that fires on a correct setup is worse than
            #   no check, which this project has learned twice.
            patch = os.path.join(root, "patches", f"{os.path.basename(name)}.patch")
            if name != "(parent)" and os.path.exists(patch):
                print(f"  {name}: {len(dirty)} tracked file(s) modified, captured in "
                      f"patches/{os.path.basename(name)}.patch -- the designed path, not a defect.")
                print( "      (Re-export the patch if you changed these since it was written.)")
            else:
                notes.append(f"{len(dirty)} tracked file(s) changed but not committed")
                for d in dirty[:6]:
                    notes.append(f"      {d}")
                if len(dirty) > 6:
                    notes.append(f"      ... and {len(dirty) - 6} more")

        upstream, ahead = unpushed(repo)
        if upstream is None:
            # Only a problem if the commit the PARENT records is unreachable, which the
            # gitlink pass below decides. A submodule pinned at a genuine upstream commit
            # has no local branch and is perfectly cloneable.
            pass
        elif ahead not in ("0", "?"):
            notes.append(f"{ahead} commit(s) not on {upstream}")

        if notes:
            problems += 1
            print(f"★ {name}")
            for n in notes:
                print(f"    {n}")

    # The gitlink check is separate: it is the one that produces a clone that cannot check out.
    for path in submodules(root):
        sha, branches = gitlink_pushed(root, path)
        if sha is None:
            continue
        if not branches:
            problems += 1
            print(f"★ {path}: the parent records commit {sha}, which is on NO pushed branch "
                  f"of the submodule.")
            print( "    A clone of the parent will fail to check this submodule out. Push the "
                   "submodule FIRST, then the parent.")

    if problems == 0:
        print("a clone would get exactly what is here: nothing uncommitted, nothing unpushed.")
        return 0
    print(f"\n{problems} place(s) where a clone would differ from this working tree.")
    print("Push submodules before the parent -- a parent pushed first leaves a dangling gitlink.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
