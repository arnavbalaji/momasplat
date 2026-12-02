# Reviewing this release

Written for the owner, to check the pipeline rather than take my word for it. Work through it in
sittings — only step C needs a long GPU run. Each step says **what to look at**, because most of
the defects found in this codebase were silent: the command exited 0 and produced the wrong thing.

★ Two habits that caught nearly every real bug here:
  1. **Look at the output**, not only the metric. A number improving is not evidence.
  2. **Verify against the RECORDING or the RECORDED mask**, never against a prediction.

---

## The map: one script per stage, and where its files are

Every script's `--help` opens with its own INPUTS / LOOK AT / OUTPUTS, so you never have to
come back here. This is the same list in one place.

Script links are relative to this repo. **Data does not live in the repo:** every config sets
`root` (here `/data-local/arnavb21`) and all data paths hang off it, so `runs/` and the
reconstruction trees are outside the clone. `<tree>` below is the `input_dir` of whichever
`configs/recon_*.yaml` you are running -- for the sim throwaway tree,
`<root>/runs/scratch_sim/processed`. `python scripts/show_config.py --domain <d>` prints the
resolved absolute paths, which is the reliable way to find any of this on your own machine.

| # | script | reads | writes | time |
|---|---|---|---|---|
| 0 | [preprocess.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/preprocess.py) | `<tree>/../raw/demo_*.h5` + `raw/metadata.json` | `<tree>/il_frames_padded/`, `merged.mp4`, `shared_frames_merged/`, `global_start_end_frames.json` | min |
| 1a | [segment.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/segment.py) | `il_frames_padded/` | `gsam_outputs/`, `il_frames_padded/start_clicks.json` | ~10 min |
| 1b | [track.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/track.py) | `start_clicks.json` | `sam2_outputs/`, per-demo `masks_0/`, `images_rgba_0/` | ~30 min |
| 2 | [scene_splat.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/scene_splat.py) | `shared_frames_merged/` (**all of it**) | `scene_colmap/colmap/sparse/0/`, `gsplat_scene/checkpoint-*/`, `scene_poses_full_<demo>.npz` | **hours** |
| 2b | [scene_poses.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/scene_poses.py) | an existing splat + COLMAP model | `scene_poses_full_<demo>.npz` | min |
| 3 | [object_splat.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/object_splat.py) | `images_rgba_0/` (**close-ups, few demos**) | `filtered_obj_*/`, `object_gsplat_results_*/ckpts/*.pt`, `.../sim3_results/` | ~1-2 h |
| 4 | [fit_bridge.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/fit_bridge.py) | scene COLMAP + `obs/base` + head FK | `runs/sim3_<domain>_<variant>_<demo>.json` | sec |
| 5 | [object_poses.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/object_poses.py) | object splat + its Sim(3) + recorded masks | `runs/obj_poses_anchorfree_*.npz`, `*_supportscale.pt`, **`placement_*.jpg`** | ~1 min |
| 6 | [generate.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/generate.py) | all of the above | `runs/<run>/h5_saved/*.h5`, `frames/`, `rendered_robot/`, `visualizations/` | ~15 min/pose |
| 7 | [verify.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/verify.py) | `runs/<run>/frames/` | prints a verdict | sec |
| 8 | [export_video.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/export_video.py) | `runs/<run>/h5_saved/*.h5` | `runs/<run>/demo_videos/*.mp4` | ~1 min |

**Stages 2 and 3 want opposite stagings, and one line used to couple them.** The scene is
strictly better with more navigation footage (344 -> 1895 images took eval PSNR 20.58 -> 28.76).
The object is strictly worse with more demos, because they share one 400-frame budget: pooled
over 15 clips one demo came out with **1** usable frame where a 4-demo staging gave 27.
Reconstruct the scene from the whole capture and the object from close-up manipulation frames.

**Four things to open with your own eyes**, because no number in the pipeline can see them:

| when | file | what it shows |
|---|---|---|
| after stage 0 | a frame in `il_frames_padded/<demo>/rgb/` **and** one in `shared_frames_merged/` | colour. Warm wood, not blue. One writer once honoured the BGR flag and the other did not, and a whole splat trained on swapped colour. |
| after stage 1a | a few images in `gsam_outputs/` | the box is on the object. SAM2 and everything after inherits this. |
| after stage 5 | `placement_<domain>_<demo>.jpg` beside the object checkpoint | green = recorded mask, red = model as placed, outlines only. Separates "wrong size" from "right size, wrong place". |
| after stage 6 | `runs/<run>/visualizations/<demo>_centroid_vis.png`, then a video | the marker on the object; then whether the gripper holds it through the carry. |

Three read-only commands, safe at any time:
[list_demos.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/list_demos.py) (which demos can be generated at all),
[status.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/status.py) (`--run` for a generation, `--recon` for a tree -- this is the
answer to "is it still working or has it stalled"), and
[show_config.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/show_config.py) (every path a run will read, after all four config
layers are merged).

[reconstruct.py](https://github.com/arnavbalaji/momasplat/blob/main/scripts/reconstruct.py) `--step <name>` is stages 0-3 behind one script, and
`--step all` runs them in order, stopping at the mask check. Same code either way.

---

## A. Twenty minutes, no GPU — does it hang together?

```bash
conda activate momasplat_gen      # scripts/ need the env; bin/momasplat does not

python scripts/list_demos.py  --domain sim
python scripts/list_demos.py  --domain real
python scripts/show_config.py   --domain real --variant real_scratch     # what a run will actually read
python scripts/generate.py --domain real --variant real_scratch --demo demo_59 --dry-run
python scripts/generate.py --domain sim  --variant sim_scratch   --demo demo_8  --dry-run
bash tools/refresh_patches.sh --check                         # 66 files / 10 repos, all OK
```

**Look for:** every path printed exists; the head-cam offsets are *derived from head_fk*, not the
config guesses; `metric camera ON/off` matches the domain; the patch check says OK for all ten
repos. A dry-run that names a missing file is the pre-flight doing its job — that is the bug class
where you fix one path, re-run, and meet the next.

## B. The stages where the silent bugs lived (cheap, worth your own eyes)

Stage a *small* throwaway tree (see `configs/recon_scratch_*.yaml`) and run:

```bash
python scripts/preprocess.py --domain scratch_sim
python scripts/segment.py    --domain scratch_sim                    # stops at the mask gate
python scripts/track.py      --domain scratch_sim --assume-verified
```

**Look for:**
- prep prints `(nav)` / `(man)` per demo. If every demo says `man`, the metadata schema is wrong
  and everything downstream is quietly wrong. This is the single highest-value glance in the repo.
- **Colour.** Open a frame from `il_frames_padded/<demo>/rgb/` and one from
  `shared_frames_merged/`. Wood should look warm, not blue. A whole scene splat was once trained
  on R/B-swapped frames because only one of the two writers honoured the flag.
- segment: actually open a few masks. SAM2 and everything after inherit them.
- track: it should report RGBA frames. Object reconstruction consumes those and once had none.

## C. The long run (overnight)

Detach the scene stage. It is the one command here long enough that a dropped terminal costs
you the whole night:

```bash
setsid nohup bash -c 'python scripts/scene_splat.py --domain scratch_sim --gpu 3 \
    > scene.log 2>&1' < /dev/null & disown
```

```bash
python scripts/scene_splat.py  --domain scratch_sim   # COLMAP + splat, HOURS -- detach it
python scripts/scene_poses.py  --domain scratch_sim   # cheap, separate on purpose
python scripts/object_splat.py --domain scratch_sim
```

**Look for:**
- after `scene`: how many images COLMAP registered, and **whether it built several models**
  (`sparse/0 sparse/1 ...`). `sparse/0` is a symlink to the promoted winner. If a capture is
  staged as several clips, sequential matching cannot link across the joins and you get one model
  per clip — see `COLMAP_VOCAB_TREE` in `third_party/epic-fields-code/demo/reconstruct_sparse.sh`.
- `poses` prints `NO registered frame in [...]` for any demo it cannot place. That message is the
  difference between "this tree can generate" and "it cannot".
- after `object`: the 6.3 RANSAC inlier count and the line comparing the aligned object's extent
  to the scene's. A graspable object should be a few percent of the scene; 0.1% means the Sim(3)
  is unfitted, not mis-scaled.

## D. Generation and the gates

```bash
python scripts/object_poses.py --domain sim --variant sim_scratch --demo demo_8
python scripts/fit_bridge.py       --domain sim --variant sim_scratch --demo demo_8 --offset 0 --scale <u/m>
python scripts/generate.py     --domain sim --variant sim_scratch --demo demo_8 --samples 3 --gpu N
python scripts/verify.py       --run <run>
python scripts/export_video.py        --run <run>
```

**Look for:**
- `object-poses` writes `placement_<domain>_<demo>.jpg` next to the object checkpoint: the
  RECORDED mask in green, the placed model in red, outlines only. **Open it.** The IoU alone
  cannot tell "slightly too small" from "right size, wrong place" — and on the full-capture sim
  tree the overlay is what showed the model is a diffuse halo rather than badly placed.
- `bridge` prints how close the back-projected object lands to the arm's end effector. The gripper
  holds the bottle, so a few cm is right and metres means the bridge is wrong.
- `verify` compares the rendered object to the nearest robot pixel, calibrated on the origin pose.
  ★ **Its blind spot:** when the arm fills the frame the gap is small for *any* object position, so
  above 1.4x the origin's robot coverage it now says **CANNOT JUDGE** instead of a verdict. Treat
  that as "go look", not as a pass.
- The decisive check needs no ground truth: **the origin pose should reproduce the recording.**
  Extract a frame of each and compare.

---

## E. Where to distrust me — open, or thin

- **The sim object model is soft, and the cause is now measured.** Placement IoU: real 0.850,
  the 4-demo sim subset 0.759, the full-capture sim tree 0.482. The overlay shows a wide halo of
  Gaussians around the bottle, and it renders as coloured speckle in a generated video. A
  distance-based floater prune removed 0.3%, so the halo *is* the model rather than contamination.
  **Why:** the object splat trains on the same frames the 6.3 bridge aligns with, so pooling
  navigation clips to help the bridge also fills the object's training set with distant views --
  on the full capture, 169 of 253 frames. See "The scene and object stages want opposite inputs"
  in [Troubleshooting](../docs/troubleshooting.md) for the fix (`nav_all_clips: false`) and how to check the
  frame split *before* paying for the training.
  **The rebuild under that setting measured 0.482 -> 0.632**, with the model's long axis coming
  down from 73.7 deg off the scene vertical to 19.7 deg and the triangulation running on 50 rays
  at 0.0028 units. It renders as a recognisable bottle rather than coloured speckle. It did NOT
  reach the 4-demo subset's 0.759, and that residual is understood: beyond 2 core radii the model
  has **0.00%** of its Gaussians and the whole cloud is 0.98x the core's extent, so the softness
  is intrinsic to the reconstruction and there is nothing to prune. Closer capture frames are the
  only remaining lever.
  The scene half is sound but I OVERSTATED it: I told you eval PSNR 28.76 against the
  live tree's 23.57. Measured on the finished run, it is **23.28** -- i.e. the
  from-scratch full capture MATCHES the live tree (23.57), it does not beat it. The
  direction survives: 344 images scored 20.58 and 1895 scored 23.28, so more navigation
  footage is worth a real 2.7 dB. The metric scale agreeing to 3.2% across 15 nav clips
  is separately measured and stands.
- **The gripper/bottle depth flicker is OPEN by your decision.** Measured: the object is placed
  correctly to ~1 cm (triangulated, 0.3 cm ray residual), and the nearest robot surface sits
  +1.1 cm behind the bottle's near face, ranging -0.6 to +2.1 cm. The fingers close *on* the
  bottle, so the surfaces coincide and the per-pixel depth test flips. No tie-break rule was added.
  `configs/base.yaml` sets `robot_depth_offset: 0.0`, so the hand-swept
  `ROBOT_DEPTH_OFFSET_MAP` contributes nothing. (I told you it was inert because
  *nothing set it*; that was wrong — base.yaml had it at 0.02, and I had grepped for the
  env var's spelling rather than the config key's. It is 0.0 now, explicitly.)
- **Loop detection has never actually run.** The vocab tree on this box is a legacy FLANN index and
  COLMAP 4.0.4 aborts on it. It is opt-in via `COLMAP_VOCAB_TREE` and untested with a faiss tree.
- **The nav budget cap** (`MOMA_NAV_BUDGET_FRAC`, default 0.5) has been exercised once.
- **Real rests on demo_59 alone.** `demo_58` has no object frames in its manipulation window.
- **The mask-IoU gate may reward flat models.** Real's object cameras are near-collinear, so its
  model is a near-billboard, which matches its own silhouette very well. Untested: this capture has
  no viewpoint far enough off-baseline to settle it.

- **PSNR cannot see a colour swap, and here is the proof.** The 4-demo tree scored 20.58
  correct and 20.67 swapped; the full tree 23.28 correct and 23.45 swapped. Both times the
  SWAPPED splat scored marginally HIGHER, because the metric compares the render against
  the same frames the splat trained on -- so a swap that is consistent through training is
  invisible to it. This is why `verify` now checks appearance against the RECORDING, and
  why eval PSNR must never be the gate on whether a splat is usable.

- **On a shared machine, watch swap rather than RAM**, and know that
  `systemd-run --user -p MemoryMax=` silently does nothing on a cgroup v1 host. Both are in
  [Troubleshooting](../docs/troubleshooting.md) under "Running this on a shared machine", along with a
  one-line numpy mistake that cost 94 GiB.

## F. Traps that will waste your afternoon

- Bare `python` on this box is **2.7** and cannot even parse the package. **Activate the env
  first** (`conda activate momasplat_gen`), or use `bin/momasplat`, which resolves the env's
  interpreter for you and is the only form that works in a non-activated shell.
- A generation lane needs about **20 GB free**, not an idle card. (I stalled on this myself.)
- `prep` **silently skips** demos whose outputs exist and exits 0. Use `--force` after a config change.
- Two different packages are both called `pycolmap` and the pipeline needs **both**.
- Never put a `pkill` and its relaunch in one command — the pattern matches the shell's own
  command line and neither half happens.
- `scp` to zakynthos needs an interactive password here; files are delivered through the chat instead.
