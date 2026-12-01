# Standing MoMaSplat up on a second machine

Written for the case where the machine you want to use **cannot run Isaac Sim** — a shared
cluster node, a box with the wrong driver, or one where OmniGibson simply will not install.

The short version: **that machine can still do most of the work.** Reconstruction — the slow,
GPU-hungry half — has no Isaac dependency at all. Only the final generation step does.

---

## What runs where

| stage | command | needs Isaac? |
|---|---|---|
| prep | `scripts/preprocess.py` | no |
| segmentation | `scripts/segment.py`, `scripts/track.py` | no |
| scene reconstruction | `scripts/scene_splat.py` | no |
| object reconstruction | `scripts/object_splat.py` | no |
| scene poses | `scripts/scene_poses.py` | no |
| odometry→scene bridge | `scripts/fit_bridge.py` | no |
| object trajectory | `scripts/object_poses.py` | no |
| **generation** | `scripts/generate.py` | **yes** |
| verify / export | `scripts/verify.py`, `scripts/export_video.py` | no |

Verified by inspection: `omnigibson` is imported in exactly one place in the whole pipeline,
`3dmoma-action-generation/ik_pipeline.py`, which is the inverse-kinematics step inside
generation. Nothing in reconstruction touches it.

So a no-Isaac machine can take a raw capture all the way to a finished scene splat, object
model, bridge and object trajectory. You then move those artefacts to an Isaac-capable machine
for the generation step, which is comparatively cheap.

---

## 1. Get the code

```bash
git clone git@github.com:arnavbalaji/momasplat.git
cd momasplat
```

**This does not include `third_party/`.** The thirteen upstream repositories are not yet
submodules, so you clone them yourself and apply `patches/`. The script below does both.

> ★★★★★ **SEVEN OF THE THIRTEEN ARE PRIVATE** (measured 2026-11-15). The clones below only work
> from an account with access to them — see
> [git-setup.md](git-setup.md#-seven-of-the-thirteen-repositories-are-private-that-is-the-release-blocker).
> If a clone fails with `Repository not found`, that is what happened; it is not a typo in the URL.

> ★ **`pipeline-momasplat` is cloned from a mirror, not from `SateeshKumar21`.** The pinned commit
> `b1ba310` was never pushed upstream, so the upstream clone cannot check it out and the patch — the
> largest of the ten, 19 files — has nothing to apply onto. git-setup.md explains it in full.

```bash
cd momasplat          # the repository you just cloned
mkdir -p third_party && cd third_party

clone_at () {   # clone_at <url> <dir> <commit>
  git clone --quiet "$1" "$2" || { echo "CLONE FAILED: $2"; return 1; }
  ( cd "$2" && git checkout --quiet "$3" ) || { echo "CHECKOUT FAILED: $2 $3"; return 1; }
  echo "ok  $2  $3"
}

# --- private: needs access ----------------------------------------------------
clone_at git@github.com:arnavbalaji/pipeline-momasplat.git            pipeline-momasplat         b1ba310
clone_at git@github.com:SateeshKumar21/3dmoma-action-generation.git   3dmoma-action-generation   45fac57
clone_at git@github.com:SateeshKumar21/epic-fields-code.git           epic-fields-code           349bc2a
clone_at git@github.com:SateeshKumar21/Fastvggt.git                   Fastvggt                   87339af
clone_at git@github.com:SateeshKumar21/object-gsplat.git              object-gsplat              22040d6
clone_at git@github.com:SateeshKumar21/sam2-momasplat.git             sam2-momasplat             c06f823
clone_at git@github.com:Hraelzyr/vggt-object-reconstruction.git       vggt-object-reconstruction 9933182

# --- public -------------------------------------------------------------------
clone_at https://github.com/SateeshKumar21/wild-gaussians.git         wild-gaussians             d397e3f
clone_at https://github.com/SateeshKumar21/imitation.git              imitation                  25218bf
clone_at https://github.com/IDEA-Research/Grounded-SAM-2.git          Grounded-SAM-2             b7a9c29
clone_at https://github.com/StanfordVL/BEHAVIOR-1K.git                BEHAVIOR-1K                88454bd0
clone_at https://github.com/StanfordVL/curobo.git                     curobo_src                 cbaf7d3
clone_at https://github.com/rahul-goel/fused-ssim.git                 fused-ssim                 a7c48d6

cd ..
```

Then apply our changes. **Ten of the thirteen carry patches**; `curobo_src`, `Grounded-SAM-2` and
`fused-ssim` are used unmodified.

```bash
for p in patches/*.patch; do
  r=$(basename "$p" .patch)
  if [ -d "third_party/$r" ]; then
    ( cd "third_party/$r" && git apply "../../$p" ) \
      && echo "applied  $r" || echo "** FAILED  $r"
  else
    echo "** MISSING third_party/$r"
  fi
done
```

Every line must read `applied`. A `FAILED` means that repository is not at its pinned commit, or
the patch has gone stale — `tools/refresh_patches.sh --check` on the machine that produced them
says which.

> ★ **`git apply` is not idempotent.** Running the loop twice reports `FAILED` for everything on
> the second pass, because the changes are already in place. That is not a stale patch. Check with
> `git -C third_party/<repo> diff --stat` before re-applying anything.

★ **Four files are modified but UNTRACKED upstream, so no patch can carry them.** A file that was
never `git add`ed is invisible to `git diff`. They are listed by `tools/refresh_patches.sh --check`;
none is on the reconstruction path, but check that list rather than assuming the patches are
complete.

---

## 2. Build the environment, skipping Isaac

[INSTALL.md](../INSTALL.md) builds `momasplat_gen` on top of the environment that OmniGibson
creates in **step 1**. Without Isaac, create that environment yourself and then follow the rest
unchanged:

```bash
conda create -y -n momasplat_recon python=3.10
conda activate momasplat_recon
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
    --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# expect: 2.6.0+cu124 True
```

Then run **INSTALL.md steps 2 through 7 exactly as written** — torch pinning, gsplat and
WildGaussians, COLMAP, GroundingDINO and SAM-2, VGGT, ffmpeg. None of them need Isaac.

> Keep the torch pin. Steps 2–7 assume `2.6.0+cu124` and several components are compiled
> against it.

Check it:

```bash
python scripts/list_demos.py --domain <sim|real>
colmap -h | head -1
python -c "import pycolmap; print(pycolmap.__version__, hasattr(pycolmap,'Reconstruction'))"
```

`scripts/generate.py` will not work in this environment, and that is expected.

---

## 3. Move the data

Reconstruction reads raw `demo_*.h5`. These are large — a sim demo is ~1.6 GB and a real one
~2.6 GB, so a realistic 25-clip staging is around **40 GB**. Copy only the demos you intend to
reconstruct, not the whole capture.

**Stage manipulation demos across viewpoints, not whichever ones are convenient.** This is the
single most consequential choice in a reconstruction and it is easy to get wrong: object frames
scale with the *number of demos*, and the angular baseline scales with the number of distinct
*viewpoints* those demos sit at. Two demos recorded from the same parked position give you one
viewpoint and a poor object model. Spread them — stride ~10 across the capture — and check the
staged demos really are at different camera positions before committing hours to it.

---

## 4. Run reconstruction

```bash
python scripts/reconstruct.py --domain <domain> --step all
```

It stops at the segmentation mask check, which is deliberate: SAM-2 and everything after inherit
those masks. Look at them, then continue with `--step track`.

The scene splat is the long pole — hours. Run it detached, and on a shared machine cap the
COLMAP thread count (`COLMAP_NUM_THREADS`, default 16) so the matcher does not take every core.

**Before you trust a trained splat, check it is not opacity-collapsed:**

```bash
python scripts/check_splat_health.py --scan runs/
```

Checkpoints taken while densification is still running land just after an opacity reset and
render **black**, while passing every other gate. On this project 45 of 77 checkpoints were in
that state. Use a checkpoint at or after `densify_until_iter`.

---

## 5. Hand the artefacts back

To generate on an Isaac-capable machine, move the reconstruction outputs — the scene splat
checkpoint, the scene COLMAP model, the object checkpoint and the object camera set, the scene
poses, the bridge JSON and the object-pose npz. The generation config names all of them; run
`python scripts/show_config.py --domain <domain>` to print the resolved paths and copy exactly
those.
