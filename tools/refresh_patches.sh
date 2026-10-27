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
    # A patch that reverses cleanly against the working tree is exactly that tree's diff.
    if (cd "$HERE/third_party/$r" && git apply --check --reverse "$p" >/dev/null 2>&1); then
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
[ "$rc" != 0 ] && echo "SOME PATCHES ARE STALE. docs/MODIFICATIONS.md quotes the file count; update it too."
exit $rc
