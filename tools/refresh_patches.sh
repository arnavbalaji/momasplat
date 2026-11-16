#!/usr/bin/env bash
# Regenerate patches/ from the current state of third_party/, then verify each one round-trips.
#
# ★ WHY THIS EXISTS. The patches are the release: pinning submodules at their upstream commits
#   discards every fix in them, and several stages cannot run without those fixes. But a patch
#   file goes stale the moment anyone edits a third_party file, and nothing notices -- you get a
#   release that looks complete and reproduces none of your changes. Run this after any edit
#   under third_party/, and in CI if there ever is one.
#
# Usage:  tools/refresh_patches.sh            regenerate and verify
#         tools/refresh_patches.sh --check    verify only, non-zero exit if stale
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

REPOS=$(cd "$HERE/third_party" && for d in */; do
          r=${d%/}; [ -e "$r/.git" ] && [ -n "$(cd "$r" && git diff --name-only 2>/dev/null)" ] && echo "$r"
        done)

rc=0
total=0
for r in $REPOS; do
  p="$HERE/patches/$r.patch"
  if [ "$CHECK_ONLY" = 1 ]; then
    if [ ! -f "$p" ]; then
      printf 'STALE   %-30s no patch file, but the tree is modified\n' "$r"; rc=1; continue
    fi
    # ★ DO NOT TEST THIS WITH `git apply --reverse` (fixed 2026-11-09). The old comment here
    #   claimed "a patch that reverses cleanly against the working tree is exactly that tree's
    #   diff". IT IS NOT. Reverse-apply only checks the hunks the patch ALREADY HAS, so a patch
    #   that is missing an entire later edit still reverses cleanly and reports OK. Compare the
    #   patch against a freshly generated diff instead -- that is exact, and it is the same
    #   command the write branch below uses, so the two cannot disagree.
    if (cd "$HERE/third_party/$r" && git diff | diff -q - "$p" >/dev/null 2>&1); then
      n=$(grep -c '^diff --git' "$p"); total=$((total+n))
      printf 'OK      %-30s %3d files\n' "$r" "$n"
    else
      printf 'STALE   %-30s patch does not match the working tree -- rerun without --check\n' "$r"
      rc=1
    fi
  else
    (cd "$HERE/third_party/$r" && git diff > "$p")
    n=$(grep -c '^diff --git' "$p"); total=$((total+n))
    printf 'wrote   %-30s %3d files\n' "$r" "$n"
  fi
done
echo "---"
echo "$total modified files across $(echo "$REPOS" | grep -c .) repositories"

# ★ UNTRACKED FILES ARE INVISIBLE TO EVERY CHECK ABOVE, AND THAT IS THE BIGGER HOLE.
#   `git diff` reports modifications to TRACKED files only, so a file that was never `git add`ed
#   cannot appear in a patch and cannot be flagged as stale -- the release simply ships without
#   it. Found 2026-11-09: `processing_utils/episode_qc.py` (the whole episode QC, referenced in
#   five places) and `object-gsplat/examples/datasets/__init__.py` were both in this state.
#   Fix an entry here with `git add -N <file>` in that repo, which makes `git diff` include it.
untracked_total=0
for d in "$HERE"/third_party/*/; do
  r=$(basename "$d")
  [ -e "$d/.git" ] || continue
  u=$(cd "$d" && git ls-files --others --exclude-standard 2>/dev/null \
        | grep -E '\.(py|sh)$' | grep -vE '\.bak|__pycache__|/logs/|scratch' )
  n=$(echo "$u" | grep -c .)
  if [ "$n" -gt 0 ]; then
    untracked_total=$((untracked_total+n))
    printf 'UNTRACKED %-28s %3d code file(s) NO patch can carry:\n' "$r" "$n"
    echo "$u" | sed 's/^/            /'
  fi
done
if [ "$untracked_total" -gt 0 ]; then
  echo "---"
  echo "$untracked_total untracked code file(s). If the release needs one, \`git add -N\` it"
  echo "in its repo so \`git diff\` -- and therefore the patch -- can see it."
fi
[ "$rc" != 0 ] && echo "SOME PATCHES ARE STALE. docs/MODIFICATIONS.md quotes the file count; update it too."
exit $rc
