# Putting this under git

!!! success "Resolved — 2026-12-01"
    This page described a release blocker that no longer exists. All six repositories the
    pipeline needs are now public, each carrying the pipeline's own changes on a
    `momasplat-release` branch, and `vggt-object-reconstruction` was dropped because nothing
    references it. What follows is kept as the record of how it was resolved.

Nothing here is under git yet, by request. `third_party/` currently holds **symlinks** to the
working copies on this machine, so paths resolve and nothing is duplicated. This file is the
recipe for turning that into a real repository.

---

## The decision you have to make first

> **DECIDED by the project owner, 2026-10-21: fork the third-party repositories.** We own the
> forks, so the 68 modified files cannot be lost and a reader gets working code from one clone.
> No git commands have been run for this yet — the repository is still a plain directory, by
> request. Everything below is the recipe for when that happens.

**Pinning submodules at the upstream commits silently discards all 65 of our modified files.**
Many of them are the difference between a stage running and a stage not running at all — see
[MODIFICATIONS.md](modifications.md).

Three options:

| | how it works | cost |
|---|---|---|
| **A. Fork each repo** *(recommended)* | Push our commits to a fork, pin the submodule at the fork | ~1 h of setup; afterwards a clone just works |
| **B. Submodule + patches** | Pin upstream, `git apply patches/*.patch` after checkout | Free now; patches rot against upstream and break silently |
| **C. Vendor the source** | Copy the code in, no submodules | Simplest to clone, loses upstream history and update path |

**A** is the right answer for a release: a reader clones and runs, with no patch step to forget.

### ★★★★★ SEVEN OF THE THIRTEEN REPOSITORIES ARE PRIVATE. THAT IS THE RELEASE BLOCKER.

Measured against the GitHub API, 2026-11-15 — a repository that answers 404 anonymously cannot be
cloned by a reader, however good the instructions are:

| visibility | repos |
|---|---|
| **private, `SateeshKumar21`** | `pipeline-momasplat`, `3dmoma-action-generation`, `epic-fields-code`, `Fastvggt`, `object-gsplat`, `sam2-momasplat` |
| **private, `Hraelzyr`** | `vggt-object-reconstruction` |
| public, `SateeshKumar21` | `wild-gaussians`, `imitation` |
| public, upstream | `Grounded-SAM-2`, `BEHAVIOR-1K`, `curobo`, `fused-ssim` |

★ **Forking does not fix this.** A fork of a private repository is itself private, and GitHub will
not let a private fork be made public — it stays inside the upstream's network. The only route to a
cloneable release is **mirroring into new, independent public repositories**, which republishes code
owned by two other people and is therefore their decision, not a mechanical step.

★ Sateesh has already made `wild-gaussians` and `imitation` public, so the question is worth
asking rather than assumed closed. `vggt-object-reconstruction` belongs to **Hraelzyr**, a second
owner to ask.

★ The four upstream repositories are public and are not ours to mirror — they need clone
instructions and a pinned commit, nothing more.

---

## Step 1 — initialise

```bash
cd momasplat-release
git init
# `git branch -M main` FAILS here -- on a fresh repo there is no ref to rename until the
# first commit ("error: refname refs/heads/master not found"). checkout -b works on an
# unborn branch. (git 2.25 on this box is also too old for `git init -b main`.)
git checkout -b main
git add README.md INSTALL.md .gitignore \
        bin/ scripts/ momasplat/ configs/ docs/ patches/ env/ tools/
git commit -m "MoMaSplat release: per-stage scripts, unified CLI, layered configs, docs"
git remote add origin git@github.com:arnavbalaji/momasplat.git
git push -u origin main
```

That is **1.1 MB** -- everything except `third_party/`, which `.gitignore` already excludes
while it holds symlinks. The push is the whole structure: the stage scripts, the CLI, every
config, all ten patch files and the docs.

**Do not `git add third_party/`** while it holds symlinks — git would store the symlinks, not
the code.

A `.gitignore` to start from:

```gitignore
__pycache__/
*.pyc
runs/
env/environment.yml      # machine-specific; keep as a reference, not a recipe
third_party/             # until submodules replace the symlinks
```

---

## Step 2 — replace the symlinks with submodules

Remove the symlinks first, then add each repository **pinned at the commit we actually ran**:

```bash
rm third_party/*

git submodule add git@github.com:arnavbalaji/pipeline-momasplat.git                 third_party/pipeline-momasplat   # see the note below
git submodule add https://github.com/SateeshKumar21/3dmoma-action-generation.git    third_party/3dmoma-action-generation
git submodule add https://github.com/SateeshKumar21/epic-fields-code.git            third_party/epic-fields-code
git submodule add https://github.com/SateeshKumar21/wild-gaussians.git              third_party/wild-gaussians
git submodule add https://github.com/SateeshKumar21/Fastvggt.git                    third_party/Fastvggt
git submodule add https://github.com/SateeshKumar21/object-gsplat.git               third_party/object-gsplat
git submodule add https://github.com/SateeshKumar21/sam2-momasplat.git              third_party/sam2-momasplat
git submodule add https://github.com/SateeshKumar21/imitation.git                   third_party/imitation   # policy learning only
# git submodule add https://github.com/Hraelzyr/vggt-object-reconstruction.git      third_party/vggt-object-reconstruction   # DROPPED -- unreferenced; see the banner above
git submodule add https://github.com/IDEA-Research/Grounded-SAM-2.git               third_party/Grounded-SAM-2
git submodule add https://github.com/StanfordVL/BEHAVIOR-1K.git                     third_party/BEHAVIOR-1K
git submodule add https://github.com/StanfordVL/curobo.git                          third_party/curobo_src
git submodule add https://github.com/rahul-goel/fused-ssim.git                      third_party/fused-ssim
```

### ★★★★★ `pipeline-momasplat` POINTS AT A MIRROR, AND IT HAS TO

**The pinned commit `b1ba310` does not exist on `SateeshKumar21/pipeline-momasplat`.** It is a local
merge commit made on this machine on the `integration-obj-pipeline` branch and was never pushed
anywhere. Its parent `084956b` *is* on `origin/third-party-pipeline-integration`; the merge itself
was not.

★ **THIS BREAKS A SECOND MACHINE EVEN WITH FULL ACCESS TO THE PRIVATE REPO.** `git checkout
b1ba310` fails after a fresh clone, so `patches/pipeline-momasplat.patch` — the largest of the ten,
**19 files** — has nothing to apply onto. Discovered 2026-11-15 when a second machine cloned all ten
repositories successfully and applied 7 of 8 patches; the one failure was this.

Pushed to a mirror the project owner controls, 2026-11-15, verified by `git ls-remote`:

```
b1ba310f6126554873b23aa1ef2f8b34f741c664    refs/heads/integration-obj-pipeline
```

```bash
# how it got there, for the record
cd pipeline-momasplat
git remote add mine git@github.com:arnavbalaji/pipeline-momasplat.git
git push mine integration-obj-pipeline
```

★ **That mirror is PRIVATE**, so it unblocks machines on this account and nobody else. It is the
short-term fix, not the release.

★ **ONLY THIS REPOSITORY NEEDED AN EXTRA PUSH.** The other six private pins already exist on their
own remotes — verified per repo with `git branch -r --contains <pin>` — so for those, access is the
only thing missing. Do not go looking for more unpushed commits; there are none.

★ **HTTPS PUSHES DO NOT WORK FROM `zakynthos`.** `/u/arnavb21/.gitconfig` sets
`credential.https://github.com.helper=!/usr/bin/gh auth git-credential` and `gh` is **not installed**
on that box — the home directory is on NFS, so the setting followed from a machine where it is.
The symptom is a bare `Repository not found`, which reads as a missing repository rather than a
missing credential. Use the SSH remote (`git@github.com:...`); the key is passphrase-protected, so
these pushes cannot be run non-interactively.

### Pin to these commits

These are the commits the working tree was on when everything below was verified:

> The **modified files** column is produced by `tools/refresh_patches.sh --check` and goes stale
> whenever anything under `third_party/` is edited. Re-run that before a release tag and copy the
> numbers across. (It drifted by four files between 2026-11-06 and 2026-11-09, which is how this
> note came to exist.) ★ It also lists untracked code files, which **no patch can carry** — a file
> that was never `git add`ed is invisible to `git diff` and simply will not reach a reader.

| repo | commit | modified files |
|---|---|---|
| `pipeline-momasplat` | `b1ba310` | **19** |
| `3dmoma-action-generation` | `45fac57` | **23** |
| `Fastvggt` | `87339af` | **6** |
| `vggt-object-reconstruction` | `9933182` | **3** |
| `wild-gaussians` | `d397e3f` | **7** |
| `epic-fields-code` | `349bc2a` | **2** |
| `sam2-momasplat` | `c06f823` | **1** |
| `object-gsplat` | `22040d6` | **2** |
| `BEHAVIOR-1K` | `88454bd0` | **1** |
| `imitation` | `25218bf` | **4** — policy learning only |
| `Grounded-SAM-2` | `b7a9c29` | — |
| `curobo_src` | `cbaf7d3` | — |
| `fused-ssim` | `a7c48d6` | — |

```bash
cd third_party/<repo> && git checkout <commit> && cd ../..
git add third_party/<repo> && git commit -m "pin <repo> at <commit>"
```

---

## Step 3 — carry the modifications

**Option A (fork).** For each modified repo:

```bash
cd third_party/<repo>
git checkout -b momasplat-release
git apply ../../patches/<repo>.patch
git commit -am "MoMaSplat: see notes/modifications.md"
git remote add fork git@github.com:<org>/<repo>.git
git push fork momasplat-release
cd ../.. && git add third_party/<repo>    # records the new commit
```

Then repoint that submodule's URL in `.gitmodules` to the fork.

**Option B (patches).** Keep `patches/` and document the apply step in INSTALL.md. Add a
convenience target:

```bash
for p in patches/*.patch; do
  r=$(basename "$p" .patch)
  (cd "third_party/$r" && git apply "../../$p") || echo "FAILED: $r"
done
```

Regenerate the patches after changing anything under `third_party/`:

```bash
tools/refresh_patches.sh            # regenerate all of them
tools/refresh_patches.sh --check    # verify only; non-zero exit if any is stale
```

Run the `--check` form before any release tag. A stale patch is invisible: the repository looks
complete and reproduces none of the change.

---

## Step 4 — before you push anything

- **Strip the showcase hacks.** `ROBOT_SHIFT_PX` and `GRIPPER_CLOSE_GAIN` are **deleted from
  source** (2026-10-19), so they cannot return via an environment variable. The hand-edited
  `real_obj_poses_*.npz` is **replaced** by `python scripts/object_poses.py`, and
  `configs/real_scratch.yaml` uses the rebuilt file. `configs/real.yaml` still names the old one
  and says so in a comment — decide whether to ship that config at all.
  See [MODIFICATIONS.md](modifications.md).
- **Replace the absolute paths.** `configs/recon_base.yaml` still has
  `conda_bin: /data-local/arnavb21/...`, and the domain configs carry data roots under
  `/data-local/arnavb21`. Everything else now goes through `${repo_root}`.
- **Decide what ships as data.** The object/VGGT artefact set is only 0.8 GB; the captures are
  hundreds of GB and belong somewhere else with a documented download.
- **`imitation` is policy learning**, not part of the capture→generation path. Add it only if the
  release covers training too.

---

## What a reader runs after this

```bash
git clone --recurse-submodules <url> momasplat
cd momasplat
# INSTALL.md
python scripts/reconstruct.py --domain real --step prep
```
