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
git clone --recurse-submodules https://github.com/arnavbalaji/momasplat.git
cd momasplat
```

That is all. The twelve repositories the pipeline needs are **submodules**, each pinned at the
commit this was run with, and they are all public.

> ★ **This page used to carry a 20-line `clone_at` script and a `patches/*.patch` loop, because
> seven of those repositories were private and `third_party/` was not populated by the clone.
> Both are history** — resolved 2026-12-01, see publishing.md. If you are reading an older copy:
> the private URLs in it no longer work and you do not need them.

`patches/` still exists and is still applied, but only for the repositories that are genuinely
upstream and cannot be forked. `python install.py` does it; `BEHAVIOR-1K` is the only one with a
patch today, and `curobo_src`, `Grounded-SAM-2` and `fused-ssim` are used unmodified.

---

## 2. Build the environment, skipping Isaac

[the install page](../docs/install.md) builds `momasplat_gen` on top of the environment that OmniGibson
creates in **step 1**. Without Isaac, create that environment yourself and then follow the rest
unchanged:

```bash
conda create -y -n momasplat_recon python=3.10 pip setuptools
conda activate momasplat_recon
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
    --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# expect: 2.6.0+cu124 True
```

Then run `python install.py` exactly as the install page describes — gsplat and WildGaussians,
COLMAP, GroundingDINO and SAM-2, VGGT, ffmpeg, and the three CUDA extensions. None of them need
Isaac, and `install.py --check` will report `omnigibson` as the only thing missing.

> Keep the torch pin. Everything below is constrained to `2.6.0+cu124` and several components
> are compiled against it.
> And put `pip setuptools` on the `conda create` line above — a conda-forge `python=3.10`
> environment has neither, and the pip installs then land in a different environment.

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
