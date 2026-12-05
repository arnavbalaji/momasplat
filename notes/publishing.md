# Making the release cloneable

!!! success "Resolved — 2026-12-01"
    This page described a release blocker that no longer exists. All six repositories the
    pipeline needs are now public, each carrying the pipeline's own changes on a
    `momasplat-release` branch, and `vggt-object-reconstruction` was dropped because nothing
    references it. What follows is kept as the record of how it was resolved.

The pipeline is finished. What stands between it and a reader is that some of the repositories
it depends on are private, so `git clone` fails for anyone outside the project.

## What is actually needed

| repository | owner | state | action |
|---|---|---|---|
| `wild-gaussians` | Sateesh | **public** | pin a commit, nothing else |
| `imitation` | Sateesh | **public** | pin a commit, nothing else |
| `Grounded-SAM-2`, `BEHAVIOR-1K`, `curobo`, `fused-ssim` | upstream | **public** | pin a commit, nothing else |
| `pipeline-momasplat` | **you**, mirrored 2026-11-15 | private | **flip to public** |
| `3dmoma-action-generation` | Sateesh | private | mirror + publish |
| `epic-fields-code` | Sateesh | private | mirror + publish |
| `Fastvggt` | Sateesh | private | mirror + publish |
| `object-gsplat` | Sateesh | private | mirror + publish |
| `sam2-momasplat` | Sateesh | private | mirror + publish |
| `vggt-object-reconstruction` | Hraelzyr | private | **DROP — it is not used** |

**`vggt-object-reconstruction` can be removed outright.** Nothing in the release code, configs,
CLI or scripts references it, and none of the repositories the pipeline runs imports it. It is a
historical reference in the docs: an earlier manual object reconstruction was run from it, while
the pipeline calls `Fastvggt/eval/eval_custom_colmap.py` instead. Verified 2026-12-01.

## Why mirroring, not forking

A fork of a private repository is itself private, and GitHub will not let a private fork be made
public — it stays inside the upstream's network. A mirror is an independent repository, so its
owner controls its visibility. This is the same move already made for `pipeline-momasplat`.

## The commits matter, and this is the part that is easy to get wrong

All five repositories have **uncommitted changes on disk, and those changes are the pipeline**.
68 modified files across the tree, many of them the difference between a stage running and a
stage not running at all. Mirroring the current commits without them publishes code that does
not work.

**`git add -u` is the correct command and nothing else is.** It stages modifications to
already-tracked files, which is exactly what every patch in `patches/` contains — none of them
creates a new file, checked. It also leaves out, automatically:

* `Fastvggt/wandb/` — **1.8 GB** of training logs
* every `*.bak_*` backup beside an edited file
* `object-gsplat/gsplat/cuda/csrc/third_party/` — a vendored tree

Do **not** use `git add -A` here.

## The recipe, per repository

First create an **empty public repository** of the same name under your own account on GitHub —
no README, no licence, no .gitignore, or the push is rejected as a non-fast-forward.

```bash
REPO=3dmoma-action-generation          # then epic-fields-code, Fastvggt, object-gsplat, sam2-momasplat
GH=<your-github-username>

cd /data-local/arnavb21/$REPO
git checkout -b momasplat-release      # a branch, so the original history is untouched
git add -u                             # ONLY our edits -- see above
git commit -m "MoMaSplat release: pipeline fixes (see momasplat-release/docs/MODIFICATIONS.md)"
git remote add release git@github.com:$GH/$REPO.git
git push -u release momasplat-release
```

Then confirm each one is reachable without credentials — a repository that answers 404
anonymously cannot be cloned however good the instructions are:

```bash
for r in pipeline-momasplat 3dmoma-action-generation epic-fields-code \
         Fastvggt object-gsplat sam2-momasplat; do
  printf "%-32s %s\n" "$r" \
    "$(curl -s -o /dev/null -w '%{http_code}' https://api.github.com/repos/$GH/$r)"
done
# 200 = public and cloneable. 404 = still private.
```

And flip the existing mirror public:
`github.com/<you>/pipeline-momasplat` → Settings → General → Danger Zone → Change visibility.

## Current state, measured 2026-12-01

```
SateeshKumar21/wild-gaussians            PUBLIC
SateeshKumar21/imitation                 PUBLIC
<you>/pipeline-momasplat                 private  <- yours, one click
SateeshKumar21/3dmoma-action-generation  private
SateeshKumar21/epic-fields-code          private
SateeshKumar21/Fastvggt                  private
SateeshKumar21/object-gsplat             private
SateeshKumar21/sam2-momasplat            private
```

## After that

`notes/git-setup.md` step 2 onwards: replace the `third_party/` symlinks with submodules pinned at
the commits above, drop the `vggt-object-reconstruction` line, and the patches become a fallback
rather than a required step. Roughly an hour, and it is mechanical.

★ One pinned commit does not exist upstream and never did: `pipeline-momasplat` `b1ba310` is a
local merge made on this machine, which is why it was mirrored in the first place. Pin the mirror,
not Sateesh's copy. A second machine cloned all ten repositories successfully in November and
failed on exactly this one.
