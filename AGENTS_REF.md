# Notes for an agent working on this pipeline

This is the long-form reference: every failure mode we hit, what it looked like, what caused it,
and the measurement that settled it. It is **not** part of the documentation site, because most
of it is only useful once something has already gone wrong.

**If you are a person:** you probably want [the documentation](https://arnavbalaji.github.io/momasplat/)
instead. Come here when a stage behaves strangely and the short answer did not help.

**If you are an agent helping someone install or run this:** read this file first. It will save
you from re-deriving things that took days, and several entries exist specifically because a
plausible-looking conclusion was wrong. Three habits matter more than any single entry:

1. **Calibrate a check on a known-good case before trusting it.** A detector that fires on
   everything and one that fires on nothing are the same failure. More than once here, a new
   gate scored visibly broken output *better* than working output.
2. **Score the quantity that propagates, not a proxy for it.** A fit's own residual says nothing
   about whether the thing it feeds is right.
3. **Look at the output before calling it fixed.** A metric improving is not evidence the output
   is correct.

---

## Blocking

### Real novel viewpoints do not generate — **FIXED 2026-10-19**

> Resolved. The reachability probe now returns **4 of 4 poses reachable** (was 0 of 3), with the
> object projecting to the centre of frame. Run `python scripts/fit_bridge.py` (below) and point
> `sim3_json` at its output. The description that follows is kept because the failure mode is
> instructive and because the *cause* explains several other symptoms.

### What was wrong

Every candidate base pose is rejected as unreachable, so a real run produces the origin episode
and nothing else.

**Cause** (measured 2026-10-19, three ways): the object centroid handed to the sampler is
**5.19 m** from where the object physically is. The sampler picks each base pose by asking "what
heading faces the object?", gets **+111.6°** where the robot's recorded heading is **−0.8°**, and
so every candidate turns the robot ~112° away from the object. The reachability probe is then
correct to reject all of them.

Evidence:

| check | result |
|---|---|
| `centroids.json` | `centroid_sim = (−1.51, +3.84, −2.73)` — **z is 2.7 m below the floor** |
| proprioception | over the task the gripper is 0.44–0.69 m from the base at z 0.92–1.12 m |
| sim, for contrast | `(1.20, 0.58, +0.87)` — 0.58 m away, on a table |

Two independent defects in the scene→sim bridge produce it:

1. **The only real Sim(3) was fitted on `demo_20` and is applied to `demo_59`.** Its own
   provenance string says *"per-demo because odometry resets each episode"*.
2. **`delta_scale` was taken from the config, not from the fitted Sim(3).** The config said 1.0,
   the JSON said 1.0898 — about 9% of every real distance, dropped silently. Now fixed: the
   fitted value wins and a disagreement is printed.

`demo_59` cannot simply be refitted — its 158 stored scene poses are **all the identical camera
pose** (parked base, zero parallax). A correct bridge needs the navigation demos from the same
capture, which is what the from-scratch Steps 1–3 produce.

> **Do not work around this by forcing base poses or hand-setting a yaw.** That is what produced
> the showcase-video hacks. `python scripts/status.py` now flags an implausible centroid directly.

**This is now a command**, because the transform it needs was never produced by any stage:

```bash
python scripts/fit_bridge.py --domain real --demo demo_59 --offset 22821 --scale 9.71
#  -> CHECK: back-projected centroid is 0.183 m from the arm's eef (plausible)
```

> ⚠ Two different Sim(3)s exist here and they are easy to confuse. `reconstruct --step object`
> builds the **object→scene** bridge (the paper's §6.3) and that works. The broken one is
> **odometry→scene** — the file with `R_SIM_TO_COLMAP` — which maps the *robot's* frame to the
> scene and which **no stage ever produced**; on the real capture it was hand-made in September.
> `bridge` derives it from one registered scene camera plus head FK.

> ⚠ `--offset` must be supplied. Three ways of deriving it automatically were tried and
> measured wrong (see `momasplat/bridge.py`), and getting it wrong is *silent*. Find it by
> comparing `rendered_robot/<demo>/<pose>/` filenames (local) with the scene-pose npz's
> `frame_indices` (global).

**The underlying reconstruction** does not need VGGT or a cross-demo Sim(3), and it is the
cross-check to use on any bridge you fit.

The camera→centroid *ray* is already correct — 6.02 COLMAP units from the scene camera, where
proprioception puts the object 0.69–0.88 m away. So `centroid_world` is fine and only the
COLMAP→odometry transform is broken. Rebuild that per demo from what is already recorded:

```
T_odom_cam     = T_odom_base(obs/base[k]) @ head_fk.t_base_xtion_optical(h1, h2, torso)
p_cam_units    = inv(camtoworld) @ centroid_world
centroid_odom  = T_odom_cam @ (p_cam_units / scene_units_per_metre)
```

At the one registered frame this lands **0.18–0.21 m** from the arm's eef (across the scale
range), against **5.19 m** for the shipped value — and the implied base-heading error falls
from ~112° to ~20°, which should let the reachability probe pass.

Two things to get right when you repeat this:

- **Compare against `arm_fk`'s eef, not `obs/left`.** Measured `|eef − obs/left| = 0.216 m`,
  matching `TOOL_TO_EEF_TRANSLATION = 0.22058` exactly — `obs/left` is the *tool* frame.
- **The local↔global frame offset is not `demo_start`.** For real demo_59 the globals
  23207–23364 are locals **386–543** (offset 22821), not what `global_start_end_frames`'
  `demo_start` (23203) suggests. Getting this wrong put the comparison at local 161 — *before*
  the grasp — and made the result look twice as bad. Check the offset against the
  `rendered_robot/` filenames before trusting any per-frame comparison.

### Novel viewpoints can render the robot out of frame

The reachability probe can pass, the IK can succeed, and the resulting view can still be
useless — because nothing checks whether the **arm** is visible. Measured on a real run:

| pose | base yaw | rendered robot coverage (mean / max) |
|---|---|---|
| origin | 0° | 7.04% / 9.68% |
| novel | −19.6° | **1.72% / 3.37%** — unusable |
| novel | −5.7° | **9.93% / 11.70%** — good, better than the origin |

So novel viewpoints **do** work inside roughly ±6° of rendered base yaw; the head retarget is
what would widen that envelope. Note also that a `yaw_clip_deg` of 15 let the −19.6° pose
through, because the clipped quantity and the rendered `dyaw` differ by the ~8° offset
described above — fix that and the clip means what its name says.

**Cause: the head is never re-aimed.** The log shows the same head joints at both poses
(`head override: h5=(0.7964, −0.7089) → override=(0.7964, −0.7089)`), so a 19.6° base rotation
sweeps the camera off the task and the arm leaves the frame.

> Judge this by the coverage number, not by what the robot render looks like. The robot layer
> is rendered in an empty placeholder room — the real scene is composited in afterwards — so a
> render showing bare floor and wall is normal and proves nothing on its own. The *origin*
> pose, which reproduces the recording correctly, looks exactly the same.

The retargeter *exists*: `_retarget_head()` in `sample_base_deltas_ik_perturbed.py`, with
`head_retarget_mode` defaulting to `"full"`. But `SampleAndIKUnified`, which inherits from that
class, reimplements the sample loop and **never calls it**. The same file already warns that its
reimplemented loop silently dropped the torso delta once; the head retarget is the same mistake,
uncaught. When a subclass reimplements a parent's loop, audit every feature the parent applied
inside it.

Two things to do: call `_retarget_head` from the unified loop, and add a robot-visibility gate
beside the existing projection gate — the projection gate only checks where the *object* lands
(it was dead centre for the bad pose above), and its bounds in `base.yaml` are much wider than
the code's own defaults.

### The gripper renders high on real data — **FIXED AND VERIFIED 2026-10-19**

The real robot's head camera is tilted **+7.33°** from what the model assumes. Everything the
model predicts therefore projects ~9 cm too high, which is the long-standing "gripper floats
above the bottle" defect.

Measured without needing to segment the arm: the gripper holds the bottle, so the true grasp
point must project onto the bottle's own segmentation mask. Fitting a single head-tilt offset
on 4 frames and testing on the rest:

| | before | after |
|---|---|---|
| 4 fitted frames | 232 px | 37 px |
| **79 held-out frames** | **231 px** | **41 px** |

~9.2 cm → ~1.6 cm, and the hold-out matches the fit — a calibration, not a curve fit.

> **Do not "fix the URDF" for this.** Simulation uses the same URDF and is already correct;
> this is a property of the physical robot's head mounting. It is applied as
> `head2_calib_deg: 7.33` in `configs/real.yaml` and defaults to 0 everywhere else.

Ruled out along the way, with reasons: the **tool frame** (no offset along the tool axis helps —
best fit 0.246 m still leaves ~200 px), and the **torso lift** (it raises the arm and the head
camera equally, so it cancels in projection — the error is 232 px for every torso value).

**Verified by rendering, not by the metric that was fitted.** The origin pose is the honest test:
at `dx=dy=dyaw=0` a generated demo should reproduce the recording, so the recording is the
yardstick and no segmentation or ground truth is needed.

| frame | mean &#124;diff&#124; before | after | % pixels > 60, before | after |
|---|---|---|---|---|
| 20 | 12.1 | 13.8 | 4.0 | 5.2 |
| 60 | 19.1 | 16.7 | 9.6 | 7.0 |
| 100 | 22.4 | **15.3** | 11.2 | **5.7** |
| 140 | 25.2 | **17.6** | 11.8 | **6.0** |

(Frame 20 is before the grasp, where the arm is barely in frame.) By eye: before, the gripper
floats above the bottle's cap at every frame of the carry; after, the fingers straddle the
bottle at the label, matching the recording — and the difference map no longer shows two
separated arm shapes.

Two things are still visibly imperfect, and they are model fidelity rather than placement: the
rendered forearm housing sits slightly closer to the camera than the real one, and the fingers
render as two flat plates instead of closing around the bottle.

Quick check that the calibration is actually live in a run — the IK log prints

```
[demo_59] pose_idx=0 head override: h5=(0.7964, -0.5809) -> override=(0.7964, -0.5809)
```

and `-0.7089 + 7.33° = -0.5810`. If you see `-0.7089`, it is not applied.

### Historical detail: the eef frame is also wrong, by 7 cm

In the three-layer composite the TIAGo gripper appears above the object, and its fingers render
as two flat plates lying across it rather than closing around it.

**Status: not root-caused.** An earlier explanation — "`obs/left` is the tool frame but the
pipeline targets `left_eef_link`, 0.22058 m further out" — is **half right and the wrong half
matters**. `obs/left` *is* the tool frame (it matches `arm_fk`'s tool frame to 0.82 cm over 158
frames), but it is loaded and then **never read**: the IK target is the robot's own
`left_eef_link` after the recorded *joint angles* are restored. So no 22 cm enters the IK target.

`EEF_TARGET_FROM_ARM_FK=1` is therefore **not** the fix for this. It swaps OmniGibson's USD
`left_eef_link` for `arm_fk`'s — both the eef — closing a 2.81 cm model gap. Useful, different.

**MEASURED 2026-10-19 — what the error is, and what it is not.** Projecting the arm model into
the recorded frames and comparing against the bottle's own segmentation mask (the gripper holds
the bottle, so the true grasp point must project onto it):

| frame | bottle mask centre | predicted gripper | error |
|---|---|---|---|
| 470 | (588, 748) | (540, 483) | 265 px, almost all vertical |
| 490 | (587, 744) | (553, 523) | 221 px |
| 510 | (609, 660) | (576, 430) | 230 px |
| 530 | (775, 502) | (741, 299) | 203 px |

**No offset along the tool axis can fix this.** Solving for the best-fit tool→grasp distance
gives 0.246 m with a standard deviation of 0.003 — a tight, consistent fit that *still* leaves a
~200 px residual. The error is ~10.5 cm **vertical** at 0.6 m, and the tool axis is roughly
horizontal, so extending or shortening along it moves the arm sideways instead of down.

**A real modelling error was found along the way, and it is not the cause.** `arm_fk` targets
`left_eef_link` at 0.22058 m from the wrist — a frame that **does not exist in the URDF**
(its own docstring says OmniGibson adds it at runtime). The URDF's actual
`gripper_left_grasping_frame` is at **0.15057 m**, so the simulated gripper sits exactly 7.0 cm
beyond the real one. `eef_target_grasp_frame` in `configs/real.yaml` switches to the URDF frame,
but it is **off by default**: it moves the arm 7 cm sideways, does not reduce the vertical
error, and pushed part of the arm out of frame.

**Torso lift is ruled out structurally**: sweeping it over −0.15 to +0.10 m leaves the error at
exactly 232 px, because it raises the arm and the head camera equally and cancels in projection.

Still untested: an error in the arm chain's joint origins, a wrong sign or axis on the head pan
/ tilt in `head_fk` (which would tilt the camera and shift everything vertically), or a genuine
URDF-vs-real mismatch. The quickest way to split "arm is wrong" from "camera is wrong": project
any point whose image position is known independently — the robot's own base edge is visible at
the frame border in several demos. If that is also ~230 px off, the camera model is the problem.

So the remaining defect is a genuine calibration problem in the vertical direction, not a
frame-constant. Whoever picks this up should start from the table above rather than from a
constant to tune.

**The overlay test has now been run** (origin pose, real demo_59): the rendered robot mask,
outlined on the *recorded* frame, **does not overlap the real arm** — IoU **0.013–0.070** across
eight frames spanning the task. By eye the render sits above and to the left of the real arm.

That settles **which layer is wrong: the robot layer, not the object.** A misplaced object can
masquerade as a misplaced arm, and this rules that out.

> Do not quote a pixel offset from that run. The signed offset measured there (dy = −15 ± 139 px)
> used a colour-threshold "real arm" detector whose standard deviation exceeded its mean — the
> signature of a detector locking onto the shelf rather than the arm. Segment the real arm
> properly before quoting a number.

**The simplest test, and the one to repeat after any calibration change:** generate at the
*origin* pose and compare against the recording. At zero base delta the generated demo should
reproduce the recorded frames, so any disagreement is pipeline error — and it needs no
segmentation and no ground truth beyond the recording itself. Measured here: mean |diff| 24–31
with 11–16% of pixels differing by more than 60, **concentrated on the arm** (the difference map
shows the recorded arm and the generated arm as two separate bright shapes). The scene
reproduces well; the object is close mid-task but ends in front of the tray rather than on it,
which is the hand-fitted object-pose file rather than the arm.

The best account of *why* remains the gripper's **orientation** in the robot model — the fingers
render as two flat plates lying across the object — which needs arm calibration.

When you repeat this: outline only (`drawContours`), never filled. A filled overlay hides the
very thing it is meant to show.

---

## Fixed, but worth knowing about

These all behaved as "the data is bad" until someone looked:

| symptom | actual cause |
|---|---|
| `SyntaxError` running the CLI | a bare `python` is the **system** python (2.7 here). `conda activate momasplat_gen` first, or use `bin/momasplat`, which resolves the env itself |
| a config change has no effect | stages **skip** demos whose outputs exist. Use `--force` |
| segmentation dies instantly when detached | the mask-verification gate was a bare `input()` → EOFError |
| splat training: "Missing `sparse/cameras.bin`" | COLMAP never ran — a missing shared library, logged only in `scene_colmap/sparse.log` |
| COLMAP skipped, then training fails | a *failed* COLMAP run leaves a non-empty directory the "does a model exist?" test accepted |
| `ImportError: cannot import name 'SceneManager'` | two different packages are both called `pycolmap`; see [the install page](docs/install.md) |
| object reconstruction has no input | `per_object_wave()` was defined and never called, so `images_rgba_<i>` was never produced |
| real colours look wrong | real h5 frames are **BGR**; `source_bgr` must be on for real domains |
| the machine grinds to a halt | COLMAP took 57 of 64 cores; capped at 16 via `COLMAP_NUM_THREADS` |
| a finished run leaves `h5_saved/` empty, exit code 0 | an episode-QC check compared a **real** episode against the **sim** demo of the same name (157 rows vs 299) and deleted all five. `episode_qc.py` hardcoded a sim path and overrode the caller's correct value |
| splat training: `max(): Expected reduction dim ... numel() == 0` | COLMAP wrote **two** models and `sparse/0` was a 6-image / 4-point fragment while `sparse/1` had 258 images / 23,687 points. The scene stage now promotes the largest model |
| object stage: `Intrinsics JSON does not exist` | `intrinsics.json` is **required and written by no stage** — it had been hand-created. Now written from the config |
| object stage: `ModuleNotFoundError: lightglue` | missing from the merged env; see [the install page](docs/install.md) |
| object stage: `OSError ... GLIBC_2.34` from open3d | a `try/except ImportError` guard that cannot catch a failing `dlopen` |
| `bridge` says "TOO FAR — the bridge is wrong" on a correct bridge | its check read `<out_dir>/centroids.json`, written by a **previous** run — against a different scene that is a centroid from another reconstruction. It now prefers the §6.3-aligned object cloud and **prints which source it used** |
| generation dies with `torch.OutOfMemoryError` during IK mid-run | another user took the card after you picked it. Check free memory **at the moment of launch**, and remember one IK lane needs ~19 GB |
| a multi-pose run reports `N/N reachable`, renders every pose, then produces **only the origin** h5 | the COLMAP-frame cam-delta lookup missed its key and dropped the rest — `dropped N samples with no cam_pos_local`, one INFO line, exit code 0. Caused by the probe/render yaw offset. **Fixed and verified 2026-10-19**: pose 1 was probed at −12.12° and now renders at −12.1245° (it rendered at −20.38° before), so the key matches. The drop is also loud now |
| generation dies in `pycolmap_scene/scene_manager.py` with `IOError('no cameras file found')` | the object model's `sparse/` directory is missing. The object step creates it only transiently (`sparse_aligned` → `sparse`, just before training). `reconstruct --step object` now guarantees it |
| `reconstruct` refuses with "already holds a reconstruction" | **working as intended** *for a live tree.* A domain's `recon_*.yaml` writes into the tree that generation consumes; re-running stages there overwrites it and `--force` deletes stage outputs first. Copy the config, point it at a new directory (see `configs/recon_scratch_real.yaml` / `recon_scratch_sim.yaml`), or set `MOMASPLAT_ALLOW_INPLACE=1` if you really mean to rebuild. A tree **this CLI built itself** carries `.momasplat_tree.json` and is no longer refused — the first version of the guard only asked "does this look reconstructed", so it also blocked `--force` on the throwaway trees it had just created |
| `step scene FAILED rc=1` after a splat that clearly trained | the splat is fine — check for `checkpoint-50000` and `output.zip`. The failure is the post-training pose-interpolation sub-step, which needs `scene_colmap/colmap/images`; gsplat's COLMAP reader falls back to a `frames/` directory this pipeline never creates. `reconstruct --step scene` now links it to `shared_frames_merged` first. **This failed silently on both domains for days** — nothing downstream reads the interpolated file, so only the exit code showed it |
| `--force` changes nothing on the object step | `_OUTPUTS` held the literal `object_gsplat_results`, but the stage names its directory after its settings (`object_gsplat_results_iou_0.5_obj_0_`), so the pattern matched nothing — silently. Entries are globs now, `filtered_obj_*` is cleared too (`filter_frames.py` copies into `images/` without emptying it, so a re-run with a different frame selection trained on the **union** of both), and `--force` says so when it finds nothing to remove |
| generation: `scene_poses_full_<demo>.npz` does not exist, although the scene step ran | `_write_scene_poses()` runs only when the scene step exits 0, and that step was exiting 1 for an unrelated post-training reason (row above). The stage was complete and unfinishable — re-running `--step scene` retrains the splat from zero. Finish it with **`reconstruct --step poses`**, which does the post-training work alone. A failing scene step now checks for a `checkpoint-*` and tells you which half failed |
| object step: `estimate_sim3_from_cameras.py: Need at least 4 common camera poses. Got 2` | the §6.3 Sim(3) needs frames the **object BA and the scene COLMAP both registered**, and navigation frames — where the object is small and distant — are the ones the object BA drops. Measured on sim: 90 registered nav frames → 21 after the median-bbox filter → 13 submitted → **2** registered by the BA. Two reconstruction-config keys address it, and the stage prints this diagnosis itself on failure. **`nav_all_clips: true`** pools the registered nav frames of *every* clip instead of keeping only the best one (172 pooled → 25 submitted, which lifted the shared cameras 2 → 7). **`nav_from_man_approach: true`** additionally offers each manipulation demo's **own driving approach** — a moving camera watching a static object, in the same episode, already posed by the scene model — which is strictly better bridge data (264 pooled → 60 submitted, shared cameras **17**, 3D point pairs 4 → **318**, RANSAC inliers 1/7 → **12/17**). Then re-run `--step object --force` |
| `object-poses` reports a middling IoU (0.3–0.6) and no slide position helps | **check the model's rotation before touching the placement.** The support-plane placement fixes position and scale and *inherits rotation* from the §6.3 Sim(3). Measured: real's object model stands **6.46°** off the scene vertical (§6.3 fit 31/31 inliers) and scores IoU 0.846; sim's stands **33.32°** off (1/7 inliers) and is capped at 0.544. A bottle stands up — a 33° tilt cannot be slid away at any position. The fix is upstream: give §6.3 more shared cameras (`nav_all_clips`, `nav_from_man_approach`) |
| `object-poses` reports an object height that is wildly wrong (e.g. 0.92 m for a 0.2 m bottle) and IoU ≈ 0.08 | the up-direction used by the height solve was chosen by `UP @ (C - base) > 0`, which is dominated by the **horizontal** robot-to-object offset and so does not decide the vertical sign. Where it chose wrong, the projected top moved *down* the image and the bisection locked onto the singularity where the point crosses the camera plane (`v` = 1.5×10⁷). The sign is now chosen by its measured effect **in the image**, and the bisection bracket is shrunk until the whole interval stays in front of the camera |
| `object-poses` refuses: "no object-reconstruction frame falls inside demo_X's manipulation window" | **working as intended, and it is the §6.2.2 frame budget, not your data.** 400 object frames spread over the demos in a run leaves some manipulation windows with none, and without a frame in the window there is no rotation to interpolate — so the command refuses instead of writing a hollow trajectory. Measured on the 4-demo real scratch tree: demo_59 got 12 frames in its carry and **demo_58 got 0**. To generate from a particular demo, make sure the object frame selection covers *its* window and re-run `reconstruct --step object` |
| can I just flip the channels when exporting the sim video? | **no** — only the *scene* layer is swapped. The robot comes from Isaac and the object splat was trained on correct frames, so a global flip at export fixes the background and breaks the other two. Re-run prep (fixed) and retrain the scene splat |
| a from-scratch **sim** composite renders the scene blue where the recording is warm wood | `preprocess_demos_parallel.py` had two frame writers and the colour fix had been applied to only one. `_write_padded_pngs` honours `source_bgr`; `_write_video` handed the raw h5 array to `cv2.VideoWriter`, which wants BGR. Real's h5 is already BGR so its branch is accidentally right; sim's is RGB, so `merged.mp4` — and therefore `shared_frames_merged`, the scene COLMAP and the **scene splat** — were built on swapped colour. Fixed. **Repairing an existing tree** needs prep re-run and the splat retrained (~7 h); the COLMAP model can be kept. The per-demo frames, the masks and the whole object pipeline are unaffected (`images_rgba_0` measures correct), so this does **not** explain the object bloat |
| a run accepts no novel poses: `[REJ-STATS] draws=40 accepted=0 yaw_clip=40` | **the config and the bridge file disagreed about `delta_scale`, and different consumers believed different ones.** `base.yaml` carries 1.0 (correct only for a scene whose poses are already metric); a from-scratch bridge measures its own. `compute_centroids` has a guard and used the fitted 8.1, placing the centroid 0.29 m from the object; the sampler's anchor path used the config's 1.0 and landed **8 m** away — anchor (7.341, 5.955) against a true camera at (0.931, 0.749), which divided by 8.1 is (0.906, 0.735), a 2.6 cm match. Anchor and centroid 8 m apart ⇒ every candidate faces the wrong way ⇒ the yaw clip refuses all of them, with no error printed. Fixed: `generate` now takes `delta_scale` from the bridge file when the two disagree and says so. The **origin** pose does not use the probe, so it renders normally throughout |
| the from-scratch **sim** object placement scored ~0.48–0.54, not ~0.85 | **FIXED 2026-10-22, and it was a one-line placement bug — not the object reconstruction.** `_support_plane_placement` computed the model's height as its extent along the **scene vertical**, once, on the **unrotated** model (`h_model = percentile(core @ up, 99) - percentile(core @ up, 1)`), and then `scale = H / h_model`. That equals the object's height only if the long axis already points up — and the upright prior *then* rotates the long axis onto the vertical, so a tilted model was scaled to make its foreshortened projection equal `H` and stood upright at that inflated size, growing by 1/cos(tilt). Real's long axis is 7.30° off vertical, so `h_model` is within **0.6%** of the long axis and the bug was **invisible** there (scale 1.399 against a correct 1.390); sim's is 73.68° off, `h_model` under-reads by **2.541×**, and the bottle rendered **69.2 cm** instead of 27.2. The scale is now solved **per candidate rotation** (`scale_for(R)`), so the height constraint applies to the model actually placed. Result, with no change to the object step: the sim model went 41.6 × 18.7 × 11.5 cm → **16.4 × 7.4 × 4.5 cm**, the solved height 2.2056 → 1.6324 units = **20.2 cm** at 8.1 u/m (a milk bottle), and the placement IoU **0.544 → 0.759**. Real regression-tested first and **unchanged at 0.850**. ★ Everything this row previously said — that the cause was §6.2, that densification was ruled out, that the §6.2 cloud 'is the blob' — was looking at the wrong stage; the shape ratios quoted there are real measurements but they were never the cause. What settled it was converting "renders as a smear" into **centimetres**. **Still open:** 0.759 is below real's 0.850, and the slide still runs well off the support-plane base, so the base position has its own residual error |
| `momasplat verify` calls a pose **coherent** when the arm fills the frame | **Guarded 2026-10-22, after it gave a false pass.** The check measures the distance from the rendered object's centroid to the **nearest robot pixel**. That is meaningful while the robot occupies a normal share of the frame; once a base rotation swings the arm toward the camera and coverage doubles, *every* point is near the robot and the metric cannot fail. It scored two visibly broken poses at **21 px and 19 px** — better than a visibly good one at 47 px — with the bottle at the frame edge and unheld. **The tell was the inverted ranking: the two worst poses had the smallest gaps.** `verify` now prints robot coverage relative to the origin's and, above **1.4×**, returns `★ CANNOT JUDGE -- the arm fills the frame; LOOK at it` rather than a verdict. Cut calibrated on poses that were looked at: good 0.91/0.95/1.00×, broken 1.68/2.21/2.72×. ⇒ A pose can be **reachable** (IK solves, probe passes) and still be badly framed; those are different envelopes and only the first is automated |
| `object-poses` warns that the placement slide hit its bound | the search box was a hardcoded ±0.8 **scene units** — 4.7 cm at one reconstruction's scale and 9.9 cm at another's. It is now ±2× the solved object height, searched coarse-to-fine. If it still hits the bound, the support-plane **base position** is wrong, and a large slide means the placement is not to be trusted however well it scores |
| `object-poses` dies with `FileNotFoundError` on the `_supportscale` checkpoint | chicken-and-egg: this command *writes* that file and then tells you to point `object_ckpt` at it, so a config written in advance names a file that does not exist yet. It now falls back to the un-suffixed checkpoint and says so |
| `conda env create -f env/environment-il.yml` fails: `No matching distribution found for imitation==0.0.1` | `conda env export` cannot tell a locally-installed editable package from a PyPI one, so it pinned **our own training repo** as a PyPI package — and `imitation` on PyPI is an unrelated project. The pin is gone; install the vendored copy afterwards with `pip install -e third_party/imitation`. Same trap as the two different packages named `pycolmap` |
| the IL trainer dies on its second optimisation step | you installed the training repo from the GitHub URL that `pip freeze` emits, which fetches upstream and discards our four patches to it — one gates `torch.compile`'s CUDA-graph mode, which holds an output tensor across iterations and kills step two. Install `third_party/imitation` instead |
| a config names a file in `scratchpad/` and you assume it is a hack | **check it against what the stage would write first.** `configs/real.yaml`'s scene-pose file was described as hand-authored for a month. `reconstruct --step poses` on the same tree produces a **bit-identical** file — same 158 frame indices, `camtoworld` max difference `0.0000000000`. It had been written by hand only because `_write_scene_poses()` did not exist yet. "No stage produces this" and "this file is wrong" are different claims, and the first does not imply the second |
| a reconstruction stage runs for hours with no visible progress | `python scripts/status.py --recon <config>` reads the tree on disk at any moment: merged frames, masks, RGBA frames, COLMAP images/points, the newest splat checkpoint, frames submitted to and registered by the object BA, and how many cameras agree with the §6.3 Sim(3). It leads with whether the tree was built by this CLI, because the shipped domain configs point at trees that predate it and lay their artefacts out differently — a missing count there is not a missing stage |
| `generate` crashes with `KeyError: 'cam_fwd_m'` | `metric_cam: true` on any domain but **real**. The keys lived only in `real.yaml`, and the metric-camera path read them in its *success* branch purely to print what the guesses had been — so a derived value depended on the existence of the guess it replaces. They are now in `base.yaml` and read with `.get()`, and if neither head FK nor a fallback is available the run stops with an explanation rather than a KeyError |
| a `--variant` run and a plain run of the same demo overwrite each other | the run name was `<domain>_<demo>` regardless of the variant, and **all four** output paths derive from it — so a from-scratch run wrote into the live-tree run's directory (`runs/sim_demo_8` and `runs/real_demo_59` both already existed) and the two reconstructions' artefacts mixed silently. The default run name now carries the variant (`runs/sim_scratch_demo_8`) |
| `verify` says "generated with `save_frames: false`" on a sim run | `save_frames` was off in `base.yaml` and on only in `real.yaml`, so the check this project advertises for novel-pose decoupling ran on real and refused on sim. It is now **on for both domains** (~380 MB per three-pose run; `--set save_frames=false` to turn it off). Runs made before that change still land here |
| `show --domain X --variant Y` prints the config *without* the variant | it ignored `--variant` entirely — the one command whose job is to say what a run will read. Fixed |
| a sim run reads a real run's object poses, or one variant reads another's Sim(3) | the default artefact names omitted the domain and the variant (`obj_poses_anchorfree_<demo>.npz`, `sim3_<domain>_<demo>.json`). Sim and real **share demo names**, and a variant is the same domain against a *different* scene, so both collide. Both defaults now carry the domain and the variant |
| `object-poses` writes `..._supportscale_supportscale.pt` and reports `model scale 1.0000` | not idempotent: it appended the suffix to whatever checkpoint the config named, so once you had followed its own advice and pointed the config at the rescaled file, every re-run wrote another copy and left the config pointing at the previous one. It now strips the suffix before adding it, and writes nothing when the model needs no rescaling |
| the 6.3 object→scene Sim(3) "succeeds" but the object renders tiny or in the wrong place | read the inlier count. On the from-scratch sim run it was **1 of 7**, and the aligned object cloud came out 0.131% of the scene's extent where a graspable object should be a few percent. The RANSAC now warns when fewer than half the cameras agree, and `reconstruct --step object` prints an automatic size check (calibrated: the good real fit scores 6.28%, this one 0.131%). A low inlier count means the transform is **unfitted**, not mis-scaled — too few cameras shared with the scene model, or shared ones spanning too short an arc. `momasplat object-poses` re-measures the object against the recorded mask and can absorb a bad scale, so **judge it by that IoU**, never by the Sim(3)'s own residual |
| the generation pre-flight names one missing file, and there are several | the object-pose **coverage** check ran first and opens that npz, so it raised `FileNotFoundError` and reported a single line. Reordered — the path pre-flight now lists every missing input at once |
| object step: "metadata.json lists no navigation demos" | §6.2.2 needs navigation frames for scale. On sim they are **not in the manipulation capture** — all 90 entries have no `task_type`, and the nav clips live in a separate `nav_e/` capture. A sim reconstruction must stage both |
| at a novel viewpoint the gripper holds **air** — it reaches past the object — while the origin looks perfect | the novel camera rotates about a base point recovered from **guessed** head-camera offsets (see below). The error is **zero at dx=dy=dyaw=0** and grows with the move, so checking only the origin cannot see it, and neither can robot-coverage numbers. Run `python scripts/verify.py` |

---

## Defects that are invisible at the origin pose

Found 2026-10-20. All are measured the same way: **the distance from the rendered object's
centroid to the nearest rendered robot pixel** — the gripper holds the object, so in a correct
composite the object sits on the robot. Calibrated on the origin pose, which is a known positive
because it reproduces the recording; it scores 10–12 px. `python scripts/verify.py --run <name>`
does this for a finished run.

### 1. Measure it with the object layer, not a colour detector

The compositor writes the object layer for every frame as
`frames/<demo>/<pose>/<frame>_object.png` (RGBA). **Use it.** Segmenting the object by hue in the
finished composite picks up the orange fruit, a red book and the yellow floor — it reported
~82,000 "object" pixels against the bottle's ~25,000, scored the origin pose at 800 px instead of
10, and produced two wrong conclusions in one morning: that a correct delivered video was broken,
and that the head retarget below was the fix.

### 2. The head retarget is *not* the fix for novel-pose decoupling

It is tempting: the sampler retargets the head for each candidate base pose and captures
`cam_pos_local` **after** that retarget, so the camera delta describes the retargeted camera,
while `FREEZE_HEAD=1` renders the robot at the recorded head. That argument predicts freezing is
harmful. Measured, it is the other way round:

| rendered yaw | head frozen (default) | head retargeted |
|---|---|---|
| 0° (origin) | 12 px | 12 px (control) |
| +4.5° | **23 px** | 373 px |
| +6.4° | **68 px** | 307 px |
| +7.2° | **81 px** | 317 px |
| −11.3° | 434 px | **144 px** |

Freezing wins across the usable envelope and loses only at −11.3°, which is outside it, so the
default stays `1`. Note the error grows with yaw in **both** columns — that is the signature of
the camera construction below, not of the head.

### 2. The novel camera rotated about a guessed base position

`_metric_novel_pose` builds the novel view by rotating the camera **about the robot's base**, and
recovers the base by subtracting the head-camera offset. Those offsets were guesses, and one axis
had no term at all:

| | config | `head_fk` (exact) | error |
|---|---|---|---|
| forward | 0.15 m | 0.1915 m | +4.2 cm |
| height | 1.30 m | 1.1812 m | −11.9 cm |
| lateral | *no key existed* | 0.1046 m | the camera sat on the base's centre line |

`head_fk.t_base_xtion_optical()` gives all three exactly from the recorded head joints and torso,
so none of them needs to be guessed. `CAM_LAT_M` now exists and the CLI derives all three per
demo, printing them and falling back loudly if forward kinematics is unavailable. Simulation does
not use this path (`metric_cam` is off there).

### 4. The arm-visibility gate does not catch this, and should not be switched on for it

`arm_reject_enable` projects the end-effector path and rejects a pose that loses points the
source view showed. It is off by default, and it is tempting to switch on. Calibrated against
known-good and known-bad poses once the probe and rendered cameras agreed:

| rendered yaw | EEF points lost | coherence | truth |
|---|---|---|---|
| −11.3° | 10% | 3.37 | **decoupled** |
| +7.2° | 10% | 0.57 | good |
| +6.4° | 12% | 0.48 | good |
| +4.5° | **18%** | 0.16 | **best** |

The worst pose loses the fewest points and the best loses the most — no threshold separates
them. The gate asks whether the end effector is *in frame*; the failure was the layers
decoupling, which is a camera-construction error. Use `verify` for coherence.

## The same function in two places, and the fix lands in the wrong copy

Three defects found on 2026-10-19 share one shape: **the feature exists, and the code path that
runs is not the one that has it.**

| feature | where it works | where it runs |
|---|---|---|
| `(dx, dy)` fallback in the cam-delta lookup | `pipeline-momasplat/colmap_deltas_from_sampler.py` | `3dmoma-action-generation/sample_and_ik_postprocess.py` — no fallback |
| head retarget (`_retarget_head`) | computed by the parent sampler, returned as `head_1`/`head_2` | discarded by `FREEZE_HEAD`, which defaults to 1 |
| arm-visibility gate | fully implemented in `sample_base_deltas_ik_perturbed.py` | `arm_reject_enable: False` in every config |

Two of these cost ~13 minutes of inverse kinematics *per pose*, repeatedly, with the run exiting
successfully. **When a fix does not appear to take effect, grep for a second definition of the
function before re-deriving anything** — and check whether the feature is simply switched off.

## Sim and real share demo names

`demo_59` exists in both datasets — different episodes, different lengths, even a different
coloured bottle. Anything that resolves a dataset path by demo **name** will silently cross the
streams. This already destroyed one full generation run: a QC check hardcoded to the sim trim
file judged a correct 157-row real episode against sim's 299 rows and deleted it.

Before trusting a shared helper on real data, grep it for `v20_processed` and other sim paths.
Watch for defaults of the form `os.environ.get("X", "<a sim path>")` — they look configurable
and behave as hardcoded.

## Checking that the gripper is on the object, not above it

`verify`'s headline number is the distance from the rendered object's centroid to the nearest
robot pixel. **That number cannot tell you whether the gripper is above the object**, and on a
run containing both good and broken poses it ranks them backwards:

| pose | gap px | **vertical px** |
|---|---|---|
| origin (good) | 6.7 | **+6.2** |
| −2.8° (good) | 54.3 | **+4.1** |
| +12.2° (**broken**) | 34.1 | **−33.4** |
| +15.1° (**broken**) | 29.8 | **−20.0** |

The good −2.8° pose has the *largest* gap of the four. The **signed vertical offset** separates
them: negative means the nearest robot pixel is above the object's centroid — the gripper
floating over the cap — and positive means the fingers wrap under it. Good poses measure +4 to
+23 here, broken ones −20 to −119. The magnitude moves with the pose; the sign does not.

`verify` now prints this as the `vert px` column and flags anything below −12 px with
"GRIPPER ABOVE THE OBJECT — look at it".

> On this capture the underlying defect was a **+7.33° head-tilt calibration error**, not an arm
> problem — fitted on 4 frames and tested on 79 held out, projection error 231 px → 41 px. It is
> corrected by `head2_calib_deg` in the domain config. The vertical column is how you confirm
> that stayed fixed; it is not a second fix.

This is the fourth measure in this project that improved as the output got worse — the
arm-visibility gate, a colour detector, the coverage-degenerate gap, and now the gap again on a
different axis. **Calibrate any new gate on a known-good *and* a known-bad case from the same
run before trusting it.**

## `scene_up` is the most dangerous value in a generation config

`scene_up` is the scene vertical expressed in your COLMAP gauge. You derive it yourself for
your own reconstruction, and **nothing downstream can tell you that it is wrong.** The upright
prior stands the object model along it, the height solve measures along it, and the placement
slide happens on the plane normal to it, so an error here produces symptoms that all look like
a bad *reconstruction*:

* `model long axis N deg off the scene vertical`, for large N
* `the placement slide ran to the edge of its search box`
* a middling placement IoU that no amount of re-reconstructing improves

On our own `runs/scratch_sim_v2` a vector **71.6 deg** out held the placement at IoU **0.392**.
Correcting it alone gave **0.761** — better than the tree we had been treating as the good one.
The object model, the 6.3 Sim(3) (14/16 RANSAC inliers) and the mask-ray triangulation
(0.087 cm residual, projecting 4 px from the recorded mask centroid) had all been correct the
whole time. We spent a long while blaming the stage that was working.

**There is a command for it, and it refuses rather than guessing.**

```bash
momasplat scene-up --domain <your reconstruction config>
```

It fits the plane of the **navigation** camera centres: the base drives on a floor, so those
centres are coplanar and the smallest right-singular direction is the scene vertical. Positions
only, so no quaternion convention enters — which is what makes it reproducible on your capture
rather than on ours.

**Simulator captures only, for now.** The command needs the camera's own recorded pose
(`obs/cam_pose`). A simulator writes that directly; the real capture records `obs/base` and
`obs/head_joints` and derives the camera by forward kinematics, and its merged-frame padding
differs, so the nav-frame mapping measured on sim does not transfer. The command refuses on such
a capture and names both reasons. On real, fall back to the image check below — it is the
validation step in either case.

**Its precondition is that the cloud really is planar, and it checks that first.** This is the
part that matters, because the same estimator *failed badly* on `runs/scratch_sim_v2` — it
returned a vector 73 deg out and reproduced the known-bad config value. The reason was not the
estimator. That tree's COLMAP camera was wrong, and a wrong focal is a depth-dependent
distortion that bends a floor-driving robot's path out of plane:

| model | 3rd/1st singular value | out-of-plane rms | metric scale spread | estimator error |
|---|---|---|---|---|
| wrong COLMAP camera | 0.1913 | 0.6422 u | 6.38–12.32 u/m | **73 deg** |
| same images, camera corrected | 0.0217 | 0.0767 u | 9.32–9.49 u/m | 0.1 deg |
| independent reference tree | 0.0216 | 0.0723 u | 8.84–8.99 u/m | — |

So the command gates on that ratio and tells you to check your camera when it fires. A wrong
focal also made the metric scale disagree with itself by 50%; our standing complaint that "the
scale is not one number" was, on that tree, a *symptom of the camera*.

**Two things it deliberately does not do.**

*It uses nav clips only.* Manipulation frames sit at a different place and a different torso
height, which tilts the fitted plane — pooling them is exactly how that 71.6 deg vector was
produced in the first place. It identifies nav frames by the measured global-to-local frame
mapping, not by a derived one.

*It leaves the sign unresolved.* `_support_plane_placement` resolves the sign itself, from the
direction that moves the projected object top *up* the image, so `configs/real.yaml`
legitimately carries a down-pointing vector. A check that compared the direction rather than the
line fired on the best-placed tree in the project.

**An estimator we tried and could not reproduce, recorded so you do not spend the time.** An
earlier version of this page recommended deriving the vertical from *full* camera poses —
`up_colmap = R_cam->colmap @ (R_cam->world.T @ world_Z)` from `obs/cam_pose` — on the argument
that one camera's full pose fixes the rotation exactly where a hundred centres do not. The
argument is sound and the implementation did not deliver: brute-forcing quaternion order ×
inverse × axis permutation (12 combinations) over 2211 frames gave a best per-frame spread of
11.3 deg and a best error of **24.6 deg** against a vector we had independently validated, and
it was still 20.3 deg off after the frame mapping was verified by image matching. The 1.21 deg
spread this page used to quote for that method is **not reproducible** and should be treated as
unverified. Two other estimators also failed their calibration: the point cloud's dominant plane
by RANSAC (51 deg off — it finds *walls*, because the table is textureless and the floor sparse),
and the nav-centres fit pooled with manipulation frames (73 deg off).


**Then check it against the image, which is the only non-circular test.** The object stands
upright on a surface, so in a frame where it is visible the scene vertical must project along
the recorded mask's own long axis. `momasplat object-poses` now prints this and warns past
30 deg:

```
demo_8: scene_up lies 0.6 deg from the direction the RECORDED object stands in the gauge frame
```

Calibrated both ways on trees we had already judged by eye: 0.6 deg on the corrected tree
(IoU 0.761), 13.9 deg on the 4-demo tree (0.759), 3.6 deg on real (0.850), and 57.0 deg on the
value that was wrong. It compares the *line*, not the direction — `_support_plane_placement`
resolves the sign itself, so a config carrying a down-pointing vector is correct and would
otherwise read ~180 deg. `configs/real.yaml` does exactly that, and the first version of this
check called the best-placed tree in the project broken because of it.

## The scene and object stages want opposite inputs

Both stages read the same reconstruction tree, but they want different amounts of it, and the
object stage is the one that suffers if you give it everything.

**The scene is better with more footage.** Going from 344 images to 1895 took eval PSNR from
20.58 to 23.28, and the metric scale then agreed to 3.2% across all 15 navigation clips.

**The object is worse with more demos**, for a reason that is easy to miss: the object splat
trains on *the same frame set the 6.3 bridge aligns with*
(`run_object_gsplat.py --rgb <filtered_obj>/images`). Pooling navigation clips to help the
bridge therefore also fills the object's training set with distant views. Measured on a
17-demo sim staging:

| | frames submitted to VGGT | |
|---|---|---|
| the two manipulation demos | 53 | close-up, the views that matter |
| 15 pooled navigation clips | 169 | **67%**, object small and far |

Two thirds of the object's training views were distant. The resulting model is diffuse: it
renders as coloured speckle, and silhouette IoU against the recorded mask came out **0.482**
against **0.759** for the same demo in a 4-demo staging. A distance-based floater prune removed
only 0.3% of it, so the halo *is* the model rather than contamination — the cure is better
frames, not filtering.

**Measured outcome of that fix** (same tree, same demo, only the config line changed): the
frame set went 253 -> 70 with all 53 close-ups kept and all 169 distant views dropped, and
placement IoU went **0.482 -> 0.632**. The model's long axis came down from 73.7 deg off the
scene vertical to 19.7 deg, and the aligned object measured 5.25% of the scene (a graspable
object should be a few percent; 0.13% is the flagged-bad case).

It did **not** reach the 0.759 a 4-demo staging gives on the same demo. Beyond 2 core radii the
model holds **0.00%** of its Gaussians and the full cloud is **0.98x** the core's extent, so
there are no outliers to prune — the softness is the reconstruction itself.

### The remaining gap is viewpoint coverage, and it is a staging choice

Three nav stagings were measured on that tree — pooled (0.482), off (0.632), pooled-and-capped
(0.505) — and none reached 0.759. The reason is not the navigation frames at all, and it is
worth stating plainly because it is the single biggest quality lever in the object stage:

**`iou_stationary` caps each demo at roughly 13–25 usable frames, because the base is parked
during manipulation.** Consecutive frames are near-duplicates (IoU 0.97–1.00) and are correctly
dropped. So the object's frame count scales with the **number of demos staged**, and its angular
baseline scales with the number of **viewpoints** those demos sit at. You cannot buy either by
adding frames from one demo, and that is why a parked-base capture looks deceptively exhausted.

Measured against the object model this project actually ships (which is on disk, and whose frame
selection can be read back):

| staging | manipulation demos | object frames | registered cameras | view angle at the object |
|---|---|---|---|---|
| shipped sim model | **9**, spanning 3 viewpoints | 271 | **266** | **33.1 deg** |
| 17-demo tree above | 2, both one viewpoint | 70 | 70 | 22.0 deg |
| 4-demo tree | 2, both one viewpoint | 108 | 78 | 17.3 deg |

The shipped model samples manipulation demos at a **stride of 10 across every viewpoint** (three
per viewpoint), plus the navigation demos for scale. The two test trees happened to stage two
demos from the *same* viewpoint, which is the whole of that 33.1-vs-22.0 degree gap.

**What to set.** Stage manipulation demos **across viewpoints**, at a stride of about 10, rather
than a handful of adjacent ones. Nine demos over three viewpoints is the configuration behind the
shipped model. Adjacent demos are nearly the same camera and cost reconstruction time without
buying baseline.

> This is the correction of a conclusion an earlier version of this document drew. It said
> "closer capture frames are the only lever left", on the strength of three nav-staging
> experiments. The capture contains 90 manipulation demos across 3 viewpoints; the trees under
> test staged 2 from 1. A measurement that holds the wrong variable fixed is not a limit of the
> data.

Note that adding demos **shifts every global frame index**, because the merged frame sequence is
padded per demo. The scene COLMAP's image names and the splat trained on them therefore go stale,
so changing object staging on an existing tree means re-running the scene stage too (~8 h for the
splat) — not just the object stage (~40 min). Decide the staging before the first scene run.
Do **not** try to patch it in place with `--force --step prep`: that also clears
`il_frames_padded`, which holds the segmentation products the object stage consumes.

**What to set.** Turn clip pooling off (`nav_all_clips: false`) and leave
`nav_from_man_approach: true`. A manipulation demo's own driving approach is better bridge data
anyway — a moving camera watching a static object, in the same episode, already posed by the
scene model. On that staging the scene COLMAP registered 50 frames of one demo's approach and
49 of the other's, against the 4 shared cameras `estimate_sim3_from_cameras.py` requires. The
frame set went 253 -> 70 with all 53 close-ups kept and every distant view dropped.

> Check this before training, not after: list `filtered_obj_*/images/` and count how many frames
> fall inside each demo's window. It costs seconds and the object stage costs hours.

## Running this on a shared machine

Two things will make you unpopular, and neither is obvious.

**Swap, not RAM, is usually the scarce resource.** A machine with 1 TB of RAM may have only
7 GB of swap shared by every user, so one process swapping 4 GB has taken most of it and
everyone's jobs stall. Watch swap per process (`VmSwap` in `/proc/<pid>/status`), not just RSS.

**A lazy loader indexed inside a loop can cost hundreds of gigabytes.** This one is worth
stating because it looks harmless:

```python
S = np.load("poses.npz")
d = {int(f): S["camtoworld"][i] for i, f in enumerate(S["frame_indices"])}   # 269 GB
```

`S[key]` on an `.npz` decompresses the **whole array on every access**, and `[i]` is a *view*
that keeps that entire copy alive. With 45852 entries that retains 45852 x 5.9 MB. Hoisting the
member access out of the comprehension took one script from **94 GiB to 94 MB** with an
identical result:

```python
C, F = S["camtoworld"], S["frame_indices"]
d = {int(f): C[i] for i, f in enumerate(F)}
```

**Capping memory may not work the way you expect.** On a cgroup v1 host
`systemd-run --user --scope -p MemoryMax=...` applies no limit and exits 0 — verified by
allocating 3 GB under a 1 GB cap and not being killed. Check with
`stat -fc %T /sys/fs/cgroup` (`cgroup2fs` means v2 and the cap works; `tmpfs` means v1 and it
does not). For CPU-only Python, `resource.setrlimit(RLIMIT_DATA, ...)` does work, but only if
you import numpy *first* so OpenBLAS can reserve its thread pools — set it earlier and even a
200 MB allocation fails. CUDA jobs cannot be capped this way at all.

**The pipeline's own CPU caps:** `MOMASPLAT_NUM_THREADS` limits generation (one lane will
otherwise take ~28 of 64 cores) and `COLMAP_NUM_THREADS` limits COLMAP (which will otherwise
use 57 of 64). `nice` does not substitute for either — it reorders access, it does not stop you
taking the cores.

## Unverified / provisional

- **The scene has no single metric scale.** `SCENE_UNITS_PER_METRE` was a guess (9.71); measured
  2026-10-19 from nav-demo COLMAP camera centres against the robot's own camera position
  (`obs/base` + `head_fk`, proprioception only):

  | nav demo | registered frames | units / metre |
  |---|---|---|
  | demo_46 | 107 | **8.67** |
  | demo_120 | 108 | **11.31** |

  Two nav demos of the *same scene* disagree by **30%**, and head motion does not explain it
  (pan varies 0.2–0.4°). The old guess sits between them — it was not so much wrong as falsely
  precise. Quote 8.7–11.3, or derive it per demo from that demo's own anchor frame. This is the
  same "metric scale is not identifiable on this capture" result as §6.2/§6.3, now measured on
  the *scene* reconstruction rather than the object one.

  **Measured again on the from-scratch reconstruction.** Same method on `runs/scratch_real`'s
  own scene COLMAP:

  | region | method | units / metre |
  |---|---|---|
  | demo_46 (nav) | 110 paired frames, COLMAP centres vs forward kinematics | **16.00** |
  | demo_120 (nav) | 110 paired frames, COLMAP centres vs forward kinematics | **21.28** |
  | demo_59 (manip) | object height from the support plane ÷ a 0.20 m bottle | **16.97** |

  The demo_59 figure uses no navigation data at all: the support-plane placement makes the
  bottle 3.3950 scene units tall, and the bottle is about 0.20 m. It agrees with demo_46's
  navigation-derived 16.00 to **6%** — two independent methods.

  These are not noise: the scratch numbers are 1.85× and 1.88× the live tree's for the *same two
  demos*, so each reconstruction is internally consistent and both carry the same ~30%
  navigation-to-navigation spread.

  **And it is the capture, not the method — measured on sim 2026-10-21.** The same measurement on
  the from-scratch *sim* reconstruction, whose two navigation clips drive through the same scene:

  | nav clip | registered frames | Umeyama | path-length ratio | median pairwise ratio |
  |---|---|---|---|---|
  | demo_200 | 118 | **8.08** | 8.34 | 9.23 |
  | demo_201 | 132 | **7.78** | 8.63 | 9.17 |

  The two clips agree to **3.7%**, against real's 30%. On sim the robot's own camera pose is also
  recorded (`obs/cam_pose`), and forward kinematics from `obs/base` + `obs/head_joints` +
  `obs/torso` agrees with it to **3.2 cm** over 250 frames — which independently validates the FK
  chain the real path depends on and has no such check for. So quote a range on real because that
  capture earns one, not because the estimator is weak.

  **Do not try to fit the odometry→scene Sim(3) from a navigation demo's camera centres.** It is
  the obvious upgrade over the single registered camera `momasplat bridge` uses, and it is wrong:

  | fitted on | cameras | Umeyama scale | residual | reproduces the *other* clip |
  |---|---|---|---|---|
  | demo_200 | 118 | 8.078 u/m | 7.3 cm | 9.8 cm |
  | demo_201 | 132 | 7.775 u/m | 7.3 cm | 8.4 cm |

  Those two fits differ by a **154.67° rotation** and 2.58 m of translation, and each still
  reproduces the other clip's cameras to under 10 cm. A drive is nearly a straight line — the
  camera centres' singular values are 36.05 / 5.86 / 1.48 — so rotation about the drive axis is
  unconstrained, and a held-out clip driving down the same corridor cannot detect it. Constraining
  it with the cameras' *orientations* does not rescue it either: a two-sided fit (plus a constant
  87° optical-vs-ROS axis correction) only moves the per-frame rotation residual from 24.1° to
  14.1°. **One camera's full pose determines the rotation exactly; a hundred centres do not.**

  The same camera cloud does pin one thing superbly, and that is the half worth using: the base
  drives on a floor, so the centres are coplanar and the *smallest* right-singular direction is
  `scene_up` — out-of-plane rms 0.148 u (1.8 cm), and the two clips' normals agree to 4.75° and
  3.95°. Ask which directions your data constrains before choosing an estimator.

  > An earlier version of this table listed demo_59 at **11.68**, derived from the §6.3-aligned
  > object cloud's depth. That is withdrawn: the pooled §6.3 placement is itself 106–300 px off
  > (see the object-placement section), so a number derived from it measures nothing. Quote a
  > range, and measure the scale at the demo you are generating.

  **So: measure the scale at the demo you are generating.** `momasplat bridge --scale` is
  per-demo for exactly this reason. Note that the bridge's own centroid-to-eef check is *flat*
  in scale (0.321 / 0.274 / 0.270 / 0.291 / 0.348 m at 9.71 / 11.68 / 13.48 / 16.0 / 21.28), so
  it cannot choose the scale for you — use it only as a sanity gate.

  **A third estimate, from the object's own size.** The §6.3-aligned object cloud has an inlier
  extent of 2.19 units on its longest side. A milk bottle is ~0.20 m tall, which implies
  **~11.0 units/m** — agreeing with demo_120 and disfavouring demo_46 (which would make the
  bottle 0.25 m). Size is a physical invariant and does not depend on the object's position, so
  it is the better discriminator of the three. Measure the real bottle and it stops being an
  estimate at all.

  > Trim before quoting any extent: the raw VGGT cloud spans 8417 × 17179 × 49113 units because
  > of outliers. The numbers above are 90th-percentile trimmed.

  The camera height/forward offsets (1.30 m / 0.15 m) are still guesses. `head_fk` gives the
  camera pose exactly from the recorded head joints and torso; use it instead.

  > Only 2 of the 5 nav demos could be used — `demo_121`, `demo_123` and `demo_124` have **no
  > `obs/base`** at all. Check for the key before assuming a demo can contribute.
- **The real object poses are a hand-fitted file**, not pipeline output —
  `real_obj_poses_demo_59_sat.npz.bak`. This is the last remaining hack.

  **It is removable, and the obstacle is not the capture — it is pooling.** The §6.2.2 frame
  budget is 400 frames per object. Spread across 90 demos that gives ~4 frames each, which is
  why an earlier analysis found a mean of 0.81 manipulation anchors per demo with 34 of 90 at
  zero, and concluded the carry could not be reconstructed. Spread across the 4 demos of a
  focused run, the same budget put **12 registered frames inside demo_59's manipulation span** —
  ample for the SLERPed §6.4 carry.

  All three ingredients now exist:

  | piece | where it comes from |
  |---|---|
  | placement | `centroid_sim` from `python scripts/fit_bridge.py` — lands 0.183 m from the arm's eef |
  | rotation | pure VGGT over the 12 registered manipulation frames, SLERPed (§6.4) |
  | position | ray through the recorded mask centroid at depth `f·H / mask_height` |

  > One thing not to "fix" along the way: §6.3 placement triangulates mask rays from the
  > approach prefix, which needs a *moving* camera watching a static object. demo_59's base is
  > parked, so its scene poses being one camera pose repeated 158 times is **correct** — the
  > camera genuinely does not move. For a parked-base demo the placement comes from the
  > centroid above instead.

  Remaining work is porting the pose builder off its hardcoded paths, then verifying by
  rendering the object mask against the **recorded** mask (IoU plus centroid offset in pixels),
  never against a prediction.
- **Anchor-free object poses cover 24 of 90 sim demos**, and on real only `demo_59`. A demo
  outside that set used to produce nothing while exiting 0; `python scripts/list_demos.py` now lists
  what is actually covered and the pre-flight refuses the rest.
- **The reachability probe and the renderer still disagree on base yaw by ~8°.** The probe
  tests at the absolute heading that faces the object; the renderer places the base at
  `anchor_yaw + dyaw`. Measured: probed −12.14°, rendered −20.38°. It no longer blocks —
  the IK succeeds at a 15° envelope, which has slack — but it is the same class as the bug
  that used to make this 118° and will reappear if the envelope is widened.

  The fix is one line in `sample_and_ik_unified.py` — define the perturbation about the
  *recorded* anchor, `dyaw = yaw_sample − anchor_yaw_recorded`, so that
  `anchor_yaw + dyaw == yaw_sample` by construction and the two cannot drift apart. The current
  form subtracts a *camera* yaw and then corrects with a shift, which is where the slack enters.
  It is not applied because it changes the simulation path too, and simulation currently works;
  do it with an A/B on one sim demo rather than as a drive-by edit.

- **`--gpu N` did not actually pin the run to one GPU.** It set only `gsplat_cuda_device`,
  which the splat renderer honours — but Isaac/OmniGibson enumerates CUDA itself and ignores
  that key. Measured on a shared machine: a run launched with `--gpu 3` put **21.4 GB on GPU 0
  and a 134 MiB context on all eight cards**, three of them another user's. `--gpu` now also
  sets `CUDA_VISIBLE_DEVICES`, so the run sees exactly one card (as `cuda:0`). If you pin a run
  on a shared box, check with `nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid` rather
  than trusting the flag.

- **The per-pose video step used to dominate the run.** The pipeline writes its own preview
  video per pose, and it preferred **libvpx-vp9**: measured at over 15 minutes at ~345% CPU for
  one 454-frame 1080p pose — longer than the IK and compositing it follows, for a video that is
  the *simulator render*, not the generated demo. It now prefers H.264 (seconds);
  `MOMASPLAT_VIDEO_CODEC=vp9` restores the old order. Its last-resort fallback writes with
  OpenCV's `mp4v` fourcc, which plays as a green screen — that path now warns loudly.

- **A pose that fails IK partway produces nothing.** Observed on a 4-pose sim run: the two
  poses whose IK stalled (342 and 84 of 454 frames, at −31° and −13° yaw) wrote **no h5 at all**,
  while the two that completed did. So a too-wide sampling envelope does not merely degrade
  quality — it silently halves your yield. `python scripts/status.py` shows the per-pose frame
  count, which is how to spot it while the run is still going.

- **The reachable envelope and the well-framed envelope pull in opposite directions**, and
  `uniform_range` (a single isotropic number) cannot express that. Measured on real demo_59,
  five poses from one run:

  | translation | \|dxy\| | base yaw | frames done | robot coverage | IK failures |
  |---|---|---|---|---|---|
  | −0.07, **+0.16** | 17.8 cm | −5.1° | 35 of 157 | **14.8%** | 15+ |
  | −0.08, **+0.09** | 12.0 cm | −5.7° | 137 of 157 | **10.8%** | 10 |
  | origin | 0 | 0° | 157 | 7.0% | 0 |
  | −0.03, −0.07 | 7.1 cm | −3.7° | 157 | 4.1% | 0 |
  | −0.14, −0.03 | 13.9 cm | −19.6° | 157 | 1.8% | 0 |

  Moving **+y**, toward the object's side, brings the arm into frame but strains the reach
  envelope; moving away is perfectly reachable and hides the arm. Note also that failures track
  *translation direction*, not rotation — the −19.6° pose had zero IK failures and still gave
  the worst picture, while a 12 cm +y move had ten. Sample direction-aware, or score both
  reachability **and** robot visibility before committing a pose to IK.

- **Sampling envelopes.** `yaw_clip_deg` was meaningless until 2026-10-19 (it was computed from
  the delta as if it were a position, and against an absolute bearing rather than a change), so
  it had to be disabled — which let through a 24.5° turn that put the task out of frame. It now
  means what it says and is set to 15°, measured. Re-check this on any new capture.
- **Fastvggt runs on torch 2.6.0** while upstream pins 2.3.1, so that one environment covers
  everything. Smoke-test it before trusting a batch.

## A good placement IoU does not mean the object will render on the object

`momasplat object-poses` prints a placement IoU against the recorded mask. That number is
scored at **one frame** -- the gauge -- and through the **gauge camera**. It is a fit
statistic, and it can be high while the generated video puts the object somewhere else.

The object trajectory is stored relative to a camera:

    M(g) = inv(T_WO(g)) @ T_WC(g)

and the compositor applies `inv(M)` in its own camera. So the camera baked into the npz has to
be the camera generation renders from. Two different stages pick a camera "for frame g":

* the **gauge** is deliberately a pre-grasp frame from the driving approach. On a parked base
  the only frame the scene and object reconstructions share is at the *end* of the task, where
  the object has already been lifted and the support-plane constraint is meaningless.
* **generation** reads `scene_poses`, which is filled from the nearest registered frame *inside*
  the manipulation window.

Whenever the camera moves between the approach and the start of manipulation, those are two
different cameras and the object renders displaced by the difference -- with every number
upstream still looking right. On the sim capture the head turns about 6 degrees in the single
frame at manipulation start, which is 165 px at this focal length; the placement scored 0.761
and the render scored 0.12, with the bottle 130 px to the side of the gripper.

Note that the two camera *centres* were only 0.116 scene units apart, because the move is
almost pure rotation. **A small camera-centre distance does not mean two cameras see the same
thing.**

`object-poses` now composes against the camera `scene_poses` names, and says so when it differs
from the gauge. To check a trajectory yourself -- which is what the command's own closing
message asks for, and what nothing used to provide:

    python scripts/check_object_poses.py --domain sim --variant <variant> --demo <demo>

It projects the object exactly as the compositor does and scores it against the recorded mask
across the whole episode. Reading the output:

| result | meaning |
|---|---|
| high at the gauge, low elsewhere | composed against the wrong camera, or the scene poses changed after the npz was built -- re-run `object-poses` |
| uniformly low | the placement itself is wrong; check `scene_up` and the placement overlay before blaming the reconstruction |
| dips only at the end | normal, the gripper occludes the object |

Calibrated on this machine: a known-good real trajectory scores 0.83, a known-broken sim one
0.05, and the command refuses the second.

---

# Installation problems

`python install.py --check` names what is missing and what it is needed for. These are the
failures where the error does not point at the cause.

## The scene stage says `Missing sparse/cameras.bin`

Read `scene_colmap/sparse.log` first. The usual cause is that the **COLMAP binary could not
start**, which it reports only into that log — the stage prints `num_sparse_models <= 0 ...
abort` and carries on, and the failure finally surfaces in the splat trainer, three layers from
where it happened.

COLMAP needs `libfaiss` and `libopenimageio` and **neither is pulled in automatically**:

```bash
conda install -y -c conda-forge "colmap=4.0.4=cpu_h19de2b4_2" "libfaiss=1.10.0" "libopenimageio=3.1"
colmap -h | head -1        # must print a version
```

Pin `libopenimageio` to the 3.1 series rather than an exact patch: 3.1.15 wants ffmpeg ≥ 9,
which conflicts with this environment, while 3.1.14 provides the same soname.

## `ImportError: cannot import name 'SceneManager'` from pycolmap

**Two different packages are both called `pycolmap`, and the pipeline needs both.**

| | provides | used by |
|---|---|---|
| official bindings, compiled, `3.10.0` | `Reconstruction`, `Image`, `Camera` | the Sim(3) bridge, the object frame filter, ~10 scripts |
| a small pure-Python package, version string `0.0.1` | `SceneManager` | gsplat's COLMAP loader, so object splat training **and** centroid computation |

They cannot both own the import name. `install.py` installs the official one and vendors the
pure-Python one beside it as `pycolmap_scene`; the two call sites try `pycolmap` first and fall
back.

!!! danger "Do not judge this one by its version number"
    Seeing `pycolmap 0.0.1` and "fixing" it to 3.10.0 is what broke generation here. `0.0.1` is
    the correct package, not a stub.

## GroundingDINO fails to build, blaming the torch constraint

Its `setup.py` shells out to `pip install torch` at build time. Under build isolation that is a
fresh resolve, which the constraint correctly blocks — and the error points at the constraint
rather than the cause. It must be installed with `--no-build-isolation`, which reuses the
environment's torch. `install.py` does this.

## `fatal error: cusparse.h: No such file or directory`, building GroundingDINO

The same shape as the `<nv/target>` failure below, found one step later in the same clean
install, 2026-12-02. torch's own `include/ATen/cuda/CUDAContextLight.h` does
`#include <cusparse.h>`, and that header ships in torch's `nvidia-cusparse-cu12` **wheel**, at

    site-packages/nvidia/cusparse/include/cusparse.h

which no compiler searches. So it was installed and unreachable, exactly like `nv/target`.
The CUDA math-library headers (`cusparse`, `cublas`, `cusolver`, `cufft`, `curand`, `cudnn`,
`nccl`, `nvjitlink`, ...) all sit under `site-packages/nvidia/*/include`.

**Fixed by putting them on `CPATH`, not by installing conda's `libcusparse-dev`** — and the
reason matters: the pip headers are the ones torch was *built against*, so they cannot disagree
with it. The working environment has conda `libcusparse 12.8` beside a torch that wants 12.4;
reproducing that would reintroduce the mixed-minor problem this file keeps recording.

`CPATH` is ordered conda-`targets/` first, pip `nvidia/*` second, so an environment that already
resolved these headers keeps resolving them the same way and only a missing one falls through to
the wheel.

★ **TWO SEPARATE CLEAN-INSTALL FAILURES WERE "A HEADER THAT IS INSTALLED BUT NOT ON THE PATH."**
Before installing anything to fix a missing CUDA header, `find $CONDA_PREFIX -name <header>`.
Both times the answer was already on disk.

## A pip pin on a conda-owned package is metadata, not an install

The subtlest thing found on 2026-12-02, and the one most likely to be repeated.

`env/constraints.txt` pinned `numpy<2`. The install ran clean. The environment still had
**numpy 2.2.6**, and `pycolmap_scene` still raised

    OverflowError: Python integer -1 out of bounds for uint64

Naming it explicitly did not help either:

```
$ pip install -c env/constraints.txt "numpy<2"
Requirement already satisfied: numpy<2 ... (1.26.4)
```

That message is about a numpy that was **not the one importing**. site-packages held BOTH
`numpy-1.26.4.dist-info` and `numpy-2.2.6.dist-info`; conda-meta held `numpy-2.2.6`. conda had
installed numpy transitively and owned the files; pip wrote 1.26.4's metadata beside them and
reported success. `numpy.__file__` pointed into the env's own site-packages the whole time, which
is why neither the path nor the user-site was the answer.

⇒ **IN A CONDA ENVIRONMENT, PIN A CONDA-OWNED PACKAGE WITH CONDA.** `numpy<2` is now held in the
COLMAP conda solve as well as in the pip constraint. The conda step also runs *after* the pip
one, so an unpinned solve there would undo the pin regardless of order of discovery.

★ **AND BOTH TOOLS REPORTED SUCCESS.** Three separate things said the pin had taken -- the
constraint file, pip's "Requirement already satisfied", and a clean install exit -- while
`import numpy` disagreed with all of them. This file's standing rule is the only defence:
**VERIFY THE FLAG TOOK, NOT THAT YOU SET IT.** Here that means
`python -c "import numpy; print(numpy.__version__)"`, not reading the constraints file.

### The numpy pin does NOT have to precede the CUDA builds -- measured, so nobody reorders it

The obvious worry about holding numpy in the COLMAP step is that that step runs *after* the five
CUDA extensions are compiled, so they would be built against one numpy and imported beside
another. It does not matter here, and it was checked rather than argued:

- none of `fused-ssim`, `diff-gaussian-rasterization`, `simple-knn`, `curobo` or
  `grounding_dino` includes `numpy/arrayobject.h` anywhere in its sources -- they are pure
  torch/pybind11 extensions, so the numpy C ABI does not bind them;
- all five import cleanly across the downgrade.

⇒ Do not restructure the installer to move the numpy pin earlier. If an extension that *does*
use numpy headers is ever added, that changes.

## Two more core packages nothing installed: `wandb`, and `h5py` before it

`check` reported `pipeline imports` MISSING with `No module named 'h5py'`; once h5py was added it
reported `No module named 'wandb'`. Both come from omnigibson in the environment this was
developed in. `render_cam_delta_nvs.py` -- the generation entry point -- imports wandb at module
level, so it is not optional even though `MOMASPLAT_WANDB` controls whether it *logs*.

★ **A SINGLE "pipeline imports" CHECK ONLY EVER NAMES THE FIRST MISSING MODULE.** Each clean-install
round surfaced exactly one more. Expect to iterate rather than to fix it once.

## Two hardcoded author-machine paths ON THE GENERATION PATH, and one script that never existed

Found 2026-12-03 by sweeping every git-TRACKED `.py` and `.sh` in all 12 submodules plus the
parent for `/data-local/arnavb21`, counting only code (string literals and non-comment shell
lines), and then classifying each hit by whether a sibling is resolved before it.

    30 hits total
      4  already correct -- sibling resolved from __file__, hardcoded path only as a fallback
     ~14 module docstrings, or scratch scripts nothing in the release invokes
      3  BARE and on a path something invokes      <- fixed
      1  a referenced script that does not exist   <- fixed

### The three bare ones
    sample_base_deltas_ik_v2.py:309      subprocess.run(cwd="/data-local/arnavb21/pipeline-momasplat")
                                         to run compute_centroids.py, which GENERATION NEEDS.
                                         A reader gets NotADirectoryError.
    sample_base_deltas_ik_colmap.py:56   module-level sys.path.insert of the same path, then
                                         `from compute_centroids import build_pose_dict`, which
                                         fails outright if it is wrong. Imported by
                                         sample_base_deltas_ik_perturbed.py, i.e. the unified
                                         sampler's own parent chain.
    render_sample_viz.py:39-40           two inserts; lower severity because configs/base.yaml
                                         sets `auto_viz_sample: false`, and the call site treats
                                         a failure as a warning.
★ **AND THEY ARE INVISIBLE FROM THIS MACHINE BY CONSTRUCTION** -- `/data-local/arnavb21/pipeline-momasplat`
  EXISTS here, so the hardcoded path resolves and every test passes. A fresh clone on this same
  box cannot catch it either, for the same reason. This is the gsplat/`detect_outliers` lesson in
  a second form: ask what the code would resolve to ELSEWHERE, because running it here cannot
  tell you.
⇒ All three now resolve the sibling under `third_party/` first, which is the pattern four other
  files in these repos already use -- their comments record this exact defect being fixed before.
  So the fix was known and three call sites were missed. **GREP FOR THE PATTERN, NOT THE FILE.**

### And the tenth "referenced but never wired"
`_render_thumbs_and_anchored_plot` shells out to **`render_scene_obj_thumbs_merged.py`**, which
has never existed: not in the repo, not in `git log --all`, not in `CODE_BACKUP_20261018`, not in
the September deletion manifest. `auto_viz` defaults to **True** and was NOT set in any config, so
every generation run spawned a conda subprocess that cannot succeed, printed
`[VIZ WARN] thumbnail render exited 127` -- which reads as a broken install -- and then `return`ed
early, so `make_combined_plot_anchored_with_thumbs.py`, which IS shipped, never ran either.
⇒ FIXED both ways: the sampler now checks and prints what is missing, and `configs/base.yaml`
  sets `auto_viz: false` beside the `auto_viz_sample: false` that was already there. Verified on
  all four domain/variant combinations.

## BOTH ENVIRONMENTS BUILD FROM A CLONE -- 2026-12-05

The release claims "max 2 environments". Both are now verified from the dress-rehearsal clone,
in throwaway environments, with nothing on this machine reused.

**Generation (`momasplat_gen`), the documented order of docs/install.md:**

    conda create -n <env> python=3.10 pip setuptools   then BEHAVIOR-1K setup.sh   SETUP_RC=0
      -> left torch 2.14.1+cu130, cuda_available False, EVERY TIME (setup.sh installs the
         pinned torch only under --new-env, and the documented order creates the env itself)
    python install.py --fix-torch --no-checkpoints                                INSTALL_RC=0
      -> every component [ok], 22 builds
    import omnigibson, torch   ->  omnigibson imports | torch 2.6.0+cu124 cuda True
    tools/check_missing_deps.py                                                     DEPS_RC=0

  ⇒ So Isaac survives having torch replaced under it, which docs/install.md asserted and
    nothing had ever run.

**Policy learning (`momasplat_il`), the documented order of docs/policy-learning.md:**

    conda env create -f env/environment-il.yml                                    CREATE_RC=0
    python install.py --il                                                            IL_RC=0
      -> [ok] pip / torch 2.7.0 / imitation / wandb >= 0.15
      -> "Everything install.py installs is present."
    import imitation.scripts.train                                                IMPORT_RC=0
      -> torch 2.7.0+cu126 | numpy 2.2.6 | wandb 0.28.2

  ⇒ That is the combination these notes already record as the tested one, reached from the
    shipped spec rather than from an environment that happened to exist here. The spec's two
    historical traps -- `imitation==0.0.1` from `conda env export` (a DIFFERENT PyPI project)
    and the `-e git+...` line from `pip freeze` (which discards the four patched files) --
    stay fixed.

## THE DOCUMENTED INSTALL IS VERIFIED END TO END, INCLUDING ISAAC -- FOR THE FIRST TIME

2026-12-03, after the two defects below were fixed. Fresh conda environment, BEHAVIOR-1K with
`--omnigibson --bddl --dataset`, then `install.py`, all from the READER'S CLONE:

    install.py                exit 0,  "Everything install.py installs is present."
    install.py --check        exit 0,  **all 22 checks [ok], nothing missing**
                              -- CUDA visible and omnigibson included, which no previous
                                 verification on this machine has ever had
    torch 2.6.0+cu124 | cuda True | numpy 1.26.4 | omnigibson + gsplat import

And it does real work, not just imports: `scripts/check_object_poses.py --domain real --variant
real_scratch --demo demo_59` in that environment gives median IoU **0.824** and median centroid
**20.7 px** -- identical to the dev tree's recorded numbers AND to the clean no-Isaac env.

⇒ **THREE ENVIRONMENTS NOW AGREE ON A MEASURED RESULT:** the one everything was developed in, a
  clean `install.py`-only one, and a full documented one built from scratch with Isaac. That is
  the claim the release needed and could not make this morning.
⇒ KEEP THE TEST ENVIRONMENTS' ROLES STRAIGHT when reading older notes: `momasplat_clean_test`
  has NO Isaac (by design -- it is what found the eleven pip-level defects), `momasplat_isaac_test`
  is the full documented path, and `momasplat_gen` is the historical one that was layered onto an
  env which already had torch 2.6.0+cu124, which is precisely why it could never have caught the
  wrong-torch defect.

## The wrapper fix split the CLI and its stages apart, until `env_name()` matched it

`bin/momasplat` was changed 2026-12-03 to run in an ACTIVE environment whose name is not
`momasplat_gen` (before, it silently switched to that one). But `config.env_name()` -- which
fills `${env}` in every recon config and so decides the `conda run -n <env>` each stage shells
out to -- still returned the literal `"momasplat_gen"`. On a machine where the reader named their
environment `myenv`, the CLI would run in `myenv` and every stage would try to run in an
environment that does not exist.
⇒ FIXED: `env_name()` returns `$MOMASPLAT_ENV`, else the environment the interpreter is actually
  in (`basename(sys.prefix)` when it has a `conda-meta`), else `momasplat_gen`. The interpreter
  is necessarily a pipeline environment by then -- the CLI's own imports came from it.
⇒ CALIBRATED: run from `momasplat_gen` it still returns `momasplat_gen`, so the documented setup
  is unchanged; from `momasplat_isaac_test` and `momasplat_clean_test` it returns each of those;
  `MOMASPLAT_ENV=x` wins everywhere. 12 configs still load.
★ **THE LESSON IS ABOUT MY OWN FIX, NOT THE ORIGINAL CODE: CHANGING WHERE ONE ENTRY POINT RUNS
  MEANS FINDING EVERY OTHER PLACE THAT ANSWERS THE SAME QUESTION.** `env_name()` already carried
  a note about `MOMASPLAT_ENV` being honoured "by `bin/momasplat` and by nothing else" -- the
  same split, one layer along, and I reintroduced it from the other side.

## ★★★★★ AND MY OWN CPATH FIX THEN BROKE THE BUILD IN AN ISAAC ENVIRONMENT

Found 2026-12-03, immediately after the torch fix above, by running `install.py` on the env that
HAD Isaac in it: `groundingdino` died with `RuntimeError: Error compiling objects for extension`.
The clean test environment had compiled all six extensions happily. The difference is Isaac, and
the defect was in the CPATH code I added earlier the same week.

### TWO FAULTS, BOTH IN THAT CODE
1. **It added `targets/<arch>/include` and NEVER `$CUDA_HOME/include`.** cuda-cccl 12.4 ships in
   more than one VARIANT: the clean env's populated `targets/x86_64-linux/include`, the Isaac
   env's did not -- **same package, same version 12.4.127, different build string**. So in the
   Isaac env the loop found nothing and NO toolkit include path went on CPATH at all. Both
   environments do have `include/nv/target` and `include/cuda_fp16.h`. ⇒ This is the
   `libfaiss` lesson again, recorded in this file already: **A VERSION DOES NOT IDENTIFY A
   PACKAGE.** I checked that the headers existed in one env and generalised from it.
2. **The pip `nvidia/` include dirs are sorted, and `cu13` sorts FIRST.** An environment that has
   had Isaac installed carries `nvidia/cu13/include` -- CUDA 13 headers, from isaacsim's own
   dependency set -- beside the per-library `nvidia/<lib>/include` dirs torch's cu124 wheels
   provide. With no toolkit path ahead of them, `cusparse.h` and friends came from CUDA 13 while
   nvcc was 12.4.

### PROVEN AT THE COMPILER, NOT INFERRED FROM THE TRACEBACK
A three-line `.cu` that includes `cuda_fp16.h`, `nv/target` and `cusparse.h`, compiled with each
env's own nvcc:

    CPATH as the OLD code built it, Isaac env    rc=2, on nvidia/cu13/include/cusparse.h
    CPATH as the NEW code builds it, Isaac env   rc=0
    ... clean env                                rc=0
    ... momasplat_gen (the working env)          rc=0

⇒ FIXED: `$CUDA_HOME/include` goes on FIRST, `targets/<arch>/include` after it when present, and
  any pip `nvidia/cu<N>/include` whose major is not the one `env/constraints.txt` pins is SKIPPED
  with a printed line naming it. The pin is read from the constraints file rather than guessed.
- ★ **AND THIS IS WHY THE ISAAC RUN WAS WORTH AN HOUR.** Everything up to here was verified on an
  environment WITHOUT Isaac, and this defect only exists with it: the cu13 wheels arrive with
  isaacsim. A clean-room test that skips the expensive step tests a different system.

## ★★★★★ THE DOCUMENTED INSTALL PRODUCED THE WRONG TORCH, AND NOTHING COULD WORK AFTER IT

The single worst install defect found, 2026-12-03, and it is at step one. Ran the install page's
commands verbatim on a fresh environment, from the reader's clone, including Isaac:

    conda create -n <env> python=3.10 pip setuptools -c conda-forge -y
    cd third_party/BEHAVIOR-1K && ./setup.sh --omnigibson --bddl --dataset --cuda-version 12.4 \
        --accept-conda-tos --accept-nvidia-eula --accept-dataset-tos     -> exit 0
    python -c "import omnigibson, torch; print(torch.__version__, torch.cuda.is_available())"
        -> **torch 2.14.1+cu130 | cuda False**

`env/constraints.txt` pins **2.6.0+cu124**, and `install.py` correctly refused to build against
2.14.1 -- so a reader who follows the page gets an environment the installer rejects, after the
longest step in the install.

### THE MECHANISM, READ OUT OF setup.sh AND CONFIRMED IN THE LOG
`setup.sh` lines **193-233** wrap the pinned install in `if [ "$NEW_ENV" = true ]`:

    if [ "$NEW_ENV" = true ]; then
        ...
        pip install "numpy<2" "setuptools<=79"
        pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
            --index-url https://download.pytorch.org/whl/cu${CUDA_VER_SHORT}
    fi

`--new-env` is what makes it create its own `behavior` environment. The documented order creates
the environment ITSELF, so that block is skipped entirely -- **and `grep` for `torch-2.6.0` in
the full setup log finds nothing.** What installed torch was the `isaacsim` step, whose metadata
says only `Requires-Dist: torch>=2.5.1`, so pip resolved the newest build and brought the whole
`nvidia-*-cu13` wheel set with it. cu130 cannot drive this box's CUDA 12.8, hence `cuda False`.

### WHY IT WAS NEVER SEEN, AND IT IS THIS FILE'S OLDEST PATTERN
`momasplat_gen` was not built this way. It began as `gsplat_wg_og`, which **already had torch
2.6.0+cu124**, and Isaac was layered on top -- so the environment everything was developed and
verified in never ran the documented sequence. ⇒ **THE RECIPE HAD NEVER BEEN EXECUTED.** Reading
it cannot catch this; only running it can.

### THE FIX, AND THE REPAIR IS VERIFIED NOT ASSERTED
- `docs/install.md` now carries the torch install as its own step, with the `--new-env`
  explanation, and says either order works: `isaacsim` is satisfied by 2.6.0, so installing the
  pin FIRST means pip leaves it alone.
- `install.py` **installs the pin itself when torch is absent** (it no longer defers to a script
  that was never going to do it), and when the WRONG torch is present it refuses and names the
  cause, the version it found, the cu13/driver consequence, and the exact repair command.
- ★ **CORRECTING TORCH AFTER ISAAC IS SAFE -- MEASURED, because the advice would be worthless
  otherwise.** In the test env, `pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124
  --index-url .../cu124` over the 2.14.1 install gives `torch 2.6.0+cu124 | cuda True` and
  `omnigibson imports ok`.
- CALIBRATED BOTH WAYS: `momasplat_il` (torch 2.7.0+cu126) gets the refusal naming 2.7.0 and
  correctly omits the cu13 note; `momasplat_gen` (2.6.0+cu124) passes the gate silently.
- ★ A BUG I ADDED AND CAUGHT IN THE SAME MINUTE: the new install-it-ourselves branch verified
  the result with `ok(...)`, which under `--dry-run` runs after a command that was never
  executed -- so `--dry-run` ABORTED instead of listing the remaining steps. Guarded on `DRY`.
  A dry run must never fail on the consequences of its own pretending.

## ★★★★★ THE WHOLE RECONSTRUCTION PIPELINE NOW RUNS FROM A CLONE -- EVERY STAGE, 2026-12-03

A two-demo capture (1 man + 1 nav) staged in scratch, a `recon_scratch_sim.yaml` copied for it
exactly as the quickstart tells a reader to, and every stage run from the verification clone in
the environment built by the documented install:

    prep      exit 0   both demos extracted, merged.mp4 written
    segment   exit 0   bottle detected on both demos; stopped at the human gate (no tty)
    track     exit 0   images_rgba_0 (837 frames), scene_masks (1350), correct polarity
    scene     exit 0   COLMAP only (`skip: "gsplat,interpolation"`), 179 images / 12000 points
    object    exit 0   VGGT+BA, 6.3 bridge, object splat trained to 60000 steps

### SEVEN PREVIOUSLY-BROKEN THINGS CONFIRMED WORKING ON FRESH DATA, not on the trees that
### happened to be lying around when they were fixed
    `use_depth_maps`        the stage log contains "Using depth points for unprojection" --
                            GREPPED FROM THE LOG, which is the discipline this file demands
                            ("verify the flag took, not that you set it")
    sparse-model promotion  sparse/0 was a 3-image/0-point fragment, sparse/1 the real 179-image
                            model; it was rejected and promoted automatically, with a printed line
    COLMAP object masking   `Mask: Yes` on all 179 images, and **0.00%** of 83013 observations
                            land on the object (2.12% of frame area) -> the F2 ghost cannot form
    `per_object_wave`       `merged_demos_0/images_rgba_0` exists, 837 four-channel frames
    inverted scene masks    binary, 96.7-97.9% white / 2.1-3.3% black, i.e. black = the object
    `_check_object_sim3`    "aligned object extent 0.3564 units vs scene extent 9.74 = 3.661%
                            of the scene; that is a plausible size for a graspable object"
    `plot_sparse_model.py`  ran and wrote `viz_object_pre_align.html` -- the script whose five
                            undeclared argparse options meant this artefact had NEVER been
                            produced by the pipeline
  And the object splat is healthy in its own format: 104888 gaussians, alpha max 1.0000, mean
  0.557, 52.6% over 0.5 -- the profile this file records for good object models. (★
  `check_splat_health.py` reads the SCENE splat's point_cloud.ply and says "no .ply in
  checkpoint" for a gsplat `simple_trainer` .pt. That is graceful, not silent, but it means the
  object splat is NOT covered by that tool -- check `sigmoid(splats['opacities'])` directly.)
  ★ The 6.3 bridge fitted at scale 2.7913 with **11/18 inliers**, mean camera-centre error
    0.4451 -- a real fit on a two-demo capture, which is more than this staging deserves.

⇒ **WHAT THIS CHANGES: "the pipeline works" is no longer a claim about this machine.** Every
  stage has now run against code GitHub serves, in an environment built by the documented
  commands, on a capture staged the way the docs describe. The three missing-file defects above
  were all found this way and could not have been found any other way.

## ★★★★★ NOTHING FETCHED THE VGGT TRACKER, SO NO READER COULD RUN THE OBJECT STAGE

Found 2026-12-03 by running `--step object` from a clone, after prep/segment/track had all
succeeded there. `Fastvggt/eval/eval_custom_colmap.py` runs with `third_party/Fastvggt` as its
cwd and does

    ckpt = torch.load(args.ckpt_path)        # default: ./ckpt/model_tracker_fixed_e20.pt

and the stage died on `FileNotFoundError: 'ckpt/model_tracker_fixed_e20.pt'` -- **after
filter_frames had already selected its 54 frames**, with the CLI printing only
`step object FAILED rc=1`.

- The file is **4.7 GB**, so no repository carries it, `install.py` never fetched it, and
  `--check` never looked for it. It existed on this machine ONLY in
  `/data-local/arnavb21/Fastvggt` -- a SIBLING checkout outside the release. **Even
  `momasplat-release/third_party/Fastvggt` has no `ckpt/` directory at all**, so every object
  reconstruction this project has ever run used the sibling, and a reader could not run one.
  Same shape as `gsplat` and `detect_outliers.py`: the environment and the siblings carried what
  the release did not.
- THE SOURCE IS IN FASTVGGT'S OWN README:
  `https://huggingface.co/facebook/VGGT_tracker_fixed/resolve/main/model_tracker_fixed_e20.pt`.
  VERIFIED UNAUTHENTICATED, which is the reader's view: a range request answers **206** with
  `x-linked-size: 5026885758` -- byte-for-byte the size of the copy this pipeline has been using.
- ⇒ FIXED THREE WAYS: `install.py` downloads it (`curl -C -`, resumable); it is in `WEIGHTS`, so
  `--check` reports it and NAMES the missing path; and `--step object` pre-flights it and refuses
  with rc=2 rather than dying after the frame filter. The check's label is now "model weights
  (SAM-2, GroundingDINO, VGGT tracker)" and `--no-checkpoints` says ~7.5 GB, not ~2.5 GB.
- CALIBRATED: a clone without it refuses, naming the file and both ways to get it; the check
  lists it under `missing:`.
★ **AND THE PATTERN IS NOW THREE FOR THREE: EVERY STAGE THAT LOADS SOMETHING BY A PATH RELATIVE
  TO ITS OWN REPO HAS HAD A FILE MISSING FROM THE RELEASE.** segment (`checkpoints/...`), object
  (`ckpt/...`), and the scene interpolation (`detect_outliers`). ⇒ When a stage `cd`s into a
  vendored repo, ask what it opens relative to there, and whether a CLONE has it.

## The scene stage's last step died in a clone, and the cause was an UNTRACKED file

Found 2026-12-03, and it is the most expensive shape a release bug can have: it fails at the END
of the scene stage, after the splat has finished training.

`object-gsplat/interpolate_frames_with_outlier_detection.py` has, with no `sys.path` setup:

    from detect_outliers import detect_pose_outliers

so that module must sit beside it. **It never did.** `detect_outliers.py` existed only as an
UNTRACKED file in the sibling `/data-local/arnavb21/object-gsplat` checkout -- `git log --all`
in that repo has no commit touching it -- so no clone has ever contained it.

- BOTH stages run that script: `run_scene_gsplat_with_gsam.py` as the scene stage's last
  sub-step, and `run_object_gsplat.py` for object pose interpolation. `vendored_checkout()`
  resolves to `third_party/object-gsplat`, so both take the shipped copy.
- REPRODUCED ON A FRESH CLONE, which is the only reason it was believable:
  `ModuleNotFoundError: No module named 'detect_outliers'` at line 30. After shipping the file
  the script's `--help` runs through all three of its imports.
- FIXED by committing it into `third_party/object-gsplat`, where it belongs: it imports
  `examples.datasets.colmap.Parser` from THAT repo, and it is byte-identical to the copy
  `pipeline-momasplat` already ships beside its own `interpolate_poses_smooth.py`.

### ★★★★★ WHY IT HID FOR WEEKS: THE ENVIRONMENT IMPORTED A DIFFERENT COPY THAN THE RELEASE SHIPS

`import gsplat` in `momasplat_gen` resolves to `/data-local/arnavb21/object-gsplat/gsplat`, a
SIBLING of the release, not `third_party/object-gsplat`. The two trees differ, and the untracked
`detect_outliers.py` lives in the sibling. So every test of ours passed against code a reader
does not get.

    gsplat         -> /data-local/arnavb21/object-gsplat/gsplat
    wildgaussians  -> /data-local/arnavb21/wild-gaussians/wildgaussians
    groundingdino  -> /data-local/arnavb21/Grounded-SAM-2/grounding_dino/groundingdino

⇒ **`install.py --check` NOW PRINTS THIS.** `foreign_copies()` reports any vendored package that
  resolves neither inside this checkout nor in site-packages -- the signature of an editable
  install of a sibling directory. Informational, so it does not change the exit code.
  CALIBRATED BOTH WAYS: the clean test env (installed entirely from this checkout) prints
  nothing; `momasplat_gen` prints the three above.
- ★ AND A SWEEP FOR THE SAME BUG CLASS FOUND NOTHING ELSE. A script walking every TRACKED `.py`
  in all 12 submodules plus the parent, resolving each bare import against a sibling file, and
  flagging any that exists on disk but is UNTRACKED, returns zero. **CALIBRATED ON THE KNOWN
  POSITIVE** by `git rm --cached` on that one file, which it flags -- without that step the
  "0 hits" would have meant nothing. Shipped as `tools/check_untracked_imports.py`, whose
  docstring carries the two-command calibration.
- ★ A MEASUREMENT ERROR OF MINE INSIDE THE SAME HOUR, and the tell is this file's standing one:
  my first probe read `__file__` only, which is `None` for some packages, and
  `os.path.realpath('')` returns the CWD -- so TWO packages reported the IDENTICAL bogus path
  `/data-local/arnavb21`, and I nearly recorded five foreign copies instead of three. An
  identical value across rows is the measurement, not the data. The check falls back to
  `__path__`.
- ⇒ **THE REUSABLE RULE: WHAT THE ENVIRONMENT IMPORTS IS NOT WHAT THE REPOSITORY SHIPS, AND
  ONLY A CLONE CAN TELL YOU.** `git status` is clean, `--check` says everything imports, every
  stage runs -- and the clone is missing a file. Run the stage from a fresh clone, or at minimum
  check where each package resolves from.

### `frames/<demo>/<pose>/` HOLDS FOUR FILE TYPES AND ONLY ONE IS THE COMPOSITE

    000170.jpg            the COMPOSITE -- scene + object + robot. This is the output.
    000170_scene.jpg      the scene splat alone
    000170_object.png     the object layer alone, RGBA (what `verify` reads)
    000170_depth_viz.jpg  a turbo-colormapped depth map

A glob of `*.jpg` picks up the scene layer and the depth visualisation as well, and a montage
built that way silently shows you a depth map where you expected a frame -- which happened
while checking the sim run on 2026-12-05. Match `^\d+\.jpg$` for the composite.

### THE SIM TREE'S BRIDGE PUT THE OBJECT OUT OF ARM REACH, AND NOTHING SAID SO -- 2026-12-05

A sim generation from a clone drew 80 candidate poses and accepted **none**, rendered the
origin, wrote one h5 and exited 0. Chasing it found three separate blind spots and one real
defect.

**The defect.** `configs/sim_scratch_v2.yaml` pointed at a bridge that `momasplat bridge`
does not reproduce. Rebuilding it with the documented arguments changed the rotation by
max|diff| 1.12 and the translation by 15.9 units, and moved the object:

        object in odometry metres        distance from the base anchor
    OLD   [ 1.217, -0.267, 0.972]            1.237 m   OUT OF REACH
    NEW   [ 1.374,  0.435, 0.644]            0.801 m   within reach
    truth ~[1.243,  0.547, 0.846]           ~0.63 m

The 2D projection is **identical** in both (uv 949.7, 558.7, four pixels from the recorded
mask centroid), because that path does not go through the bridge. So every image-space check
passed while the object sat 0.8 m from where the robot could reach it, and candidate base
poses -- which are chosen to FACE the object -- failed the yaw clip and the projection gate
together.

    momasplat bridge --domain sim --variant sim_scratch_v2 --demo demo_8 \
        --offset 624 --scale 9.6122

**EVERY SHIPPED BRIDGE AUDITED, 2026-12-05, with `bridge --check` (which writes nothing):**

    config             object->eef      object->base
    real_scratch         0.081 m          0.669 m   within reach
    sim_scratch          0.176 m          0.821 m   within reach
    sim_scratch_full     0.017 m          0.654 m   within reach
    sim_scratch_v2       0.226 m          0.857 m   within reach   (AFTER the rebuild)
    sim_scratch_v2       0.737 m          1.288 m   OUT OF REACH   (what shipped)

So `sim_scratch_v2` was the only broken one, and it is also the weakest of the four even
after rebuilding -- 0.226 m against 0.017-0.176 m elsewhere. That tree registers exactly ONE
scene camera inside demo_8's manipulation window (g1247), so the fit has nothing else to
anchor on and there is no better frame to choose.

**Blind spot 1: the sampler writes its record only on success.** `base_delta_ik_perturbed.json`
is written when a pose is accepted, so a run that rejected everything looked like one that
never ran -- `status` said "sampler not reached". It now parses the `[REJ-STATS]` histogram
out of the subprocess log either way.

**Blind spot 2: the reach check measured from the wrong point.** It computed the object's
distance from the ORIGIN of the odometry frame, which is right on real (anchor x -0.001,
y 0.006) and wrong on sim (anchor 0.689, 0.851 at -33 deg). On sim it was measuring from an
arbitrary point and could not see an object out of reach.

**Blind spot 3 was NOT what I first wrote, and the correction is the useful part.** I recorded
that `bridge`'s object-to-hand check passed on both bridges, quoting 0.226 m. That figure is the
REBUILT bridge's -- I had already overwritten the file before measuring. Scored properly, with
`bridge --check` against each file in turn:

    OLD (shipped)   0.737 m from the eef  -> "TOO FAR"      1.288 m from base  OUT OF REACH
    NEW (rebuilt)   0.226 m from the eef  -> "plausible"    0.857 m from base  within reach

So the existing check was never blind to it. **The real gap is that nothing re-ran it**: there
was no way to score a bridge a config already names without overwriting it, which destroys the
evidence you are trying to gather. `bridge --check` does that now, and the base-reach line is
still worth having because it names the consequence for the sampler rather than leaving the
reader to infer it.

⇒ MEASURE BEFORE YOU REPLACE. I overwrote the artefact and then described the state it had
  been in from memory, and got it backwards.

★ **AND A SECOND, REAL, NON-BINDING DEFECT FOUND ON THE WAY.** `base.yaml` draws the base yaw
  from U(-20, +20) deg while `sim_scratch_v2.yaml` gates at 8, so ~60% of draws are refused
  before anything else is checked -- the measured yaw_clip=52 of 80. Matching them cut that to
  15 and the run STILL accepted nothing, which is what proved the yaw mismatch was not the
  cause. Both are now reported: `generate` warns when the two disagree, and `new-variant`
  writes them matched.

### A WALKTHROUGH THAT DROPS `--variant` POINTS THE READER AT OUR DATA

Three reader-facing pages did this -- the quickstart, `notes/reproduce.md` and
`docs/pipeline.md` -- and each was fixed separately on 2026-12-04/05 because fixing one did not
prompt a sweep of the others. The shape is always:

    momasplat reconstruct --domain <their config>   # correct, their tree
    momasplat generate    --domain sim              # OURS, pointing at our artefacts

`--domain` is the capture type and is only ever `sim` or `real`; the reader's own tree is the
`--variant`, which `momasplat new-variant` writes. `check_docs_commands.py` catches the harder
version of this (a reconstruction config passed as `--domain`, which the CLI rejects) but NOT
this one, because `sim` is a perfectly valid value. There is no mechanical check for it --
when you touch one walkthrough, grep the others:

    grep -rn "momasplat \(bridge\|object-poses\|generate\) --domain \(sim\|real\) " \
        docs/ notes/ README.md | grep -v variant

### THE SIX CHECKS TO RUN BEFORE A RELEASE PUSH, AND WHAT EACH ONE CANNOT SEE

    python tools/check_untracked_imports.py    a tracked file imports an UNTRACKED sibling
    python tools/check_hardcoded_paths.py      /data-local/<user>/... in shipped code
    python tools/check_release_committed.py    would a CLONE get what works here?
    python tools/check_missing_deps.py         a module the pipeline imports and nothing installs
    python tools/check_docs_commands.py        a command the docs show and the CLI rejects
    python tools/check_docs_paths.py           a repository path the docs name and we do not have

★ **THE LAST TWO WERE ADDED 2026-12-04 AND EACH FOUND SOMETHING THE OTHER THREE COULD NOT.**
  `check_missing_deps` exists because three dependencies shipped missing in three days (h5py,
  natsort, tyro) -- every one a direct module-level import the development environment had
  acquired transitively years ago, so invisible here and fatal in a clone-built env. It walks
  imports transitively from each entry point AND executes the one that is loaded dynamically,
  which is the only test bad third-party metadata cannot fool: `splines` is imported by
  `nerfview`, whose own packaging does not declare it, so pip reports success and the gap
  appears minutes into a generation run.
  `check_docs_commands` walks every `momasplat ...` line in the docs against the real parser.
  It needs `momasplat.cli.build_parser()`, which is why that is a function rather than inline
  in `main()`. It checks flag VALUES as well as flag names, because the defect that prompted
  it was a real flag with an impossible value: both the quickstart and `notes/reproduce.md`
  told a reader to pass their own reconstruction config as `--domain`, which the generation
  commands reject -- `--domain` is `sim` or `real` and the reader's own tree is the
  `--variant`. A name-only check passes that line.
⇒ **ALL THREE ARE CALIBRATED BOTH WAYS, by hiding a package and by appending a fake command
  and a fake path to a doc.** A checker that has only ever passed is indistinguishable from a
  broken one.
★ **`check_docs_paths` ONLY LOOKS AT DIRECTORIES WHERE A PATH CAN ONLY MEAN OURS**, and that
  narrowing was forced by its own first run: including `bin/`, `scripts/` and `third_party/`
  gave SEVEN false positives against TWO real findings -- `bin/nvcc` is inside CUDA_HOME,
  `scripts/train.py` is the training repo's own file named in a table about that repo, and
  `third_party/vggt-object-reconstruction` sits in a commented-out line that says DROPPED.
  It also skips commented-out commands and glob stems. The two real findings were the old
  `MODIFICATIONS.md` and `GIT_SETUP.md` names under the docs directory, both renamed into
  `notes/` long ago and still named by their old paths in two other notes.
★ **IT CANNOT TELL A PATH YOU ARE RECOMMENDING FROM ONE YOU ARE DESCRIBING**, which is why the
  sentence above is phrased the way it is: writing those two names as literal paths makes this
  checker flag its own documentation. That is inherent to a text scan, not a bug to fix -- when
  you need to name a path that is gone, do not write it as a path.

★ **THEY ARE NOT REDUNDANT, AND 2026-12-03 PROVED IT THE EXPENSIVE WAY.** Generation failed
  from a clone on a hardcoded `/data-local/arnavb21/pipeline-momasplat`. `check_hardcoded_paths`
  had ALREADY found it; the fix was ALREADY on disk; its own docstring names the bug. What never
  happened was the submodule commit. So the first two checks passed, `install.py --check` passed,
  every stage ran -- and the clone broke, because **nothing running locally can see a fix that is
  sitting right there locally.** That is the recurring class one level out: not "the feature
  exists in the copy that is not running" but "the FIX exists in the copy that was never pushed".
  `check_release_committed.py` is the only one that asks that question.
⇒ **PUSH SUBMODULES FIRST, THEN THE PARENT.** A parent pushed first records a gitlink no remote
  branch contains, and the clone cannot check out at all -- which has happened here. The checker
  tests exactly this and prints the order.
★ CALIBRATED BOTH WAYS, which is what makes its silence worth anything: before the 2026-12-03
  push it reported 3 items (parent 5 commits unpushed, submodule 1 unpushed, dangling gitlink);
  after, exit 0. And it does NOT fire on `third_party/BEHAVIOR-1K`, which is modified on purpose
  and ships through `patches/BEHAVIOR-1K.patch` -- a vendored repo with a matching patch file is
  the designed path, not a defect, and a checker that fires on a correct setup is worse than no
  checker.
★ A PARSING BUG IT SHIPPED WITH FOR TEN MINUTES, worth knowing because the shape recurs: its
  `git()` helper strips stdout, which eats the leading status column of the FIRST `--porcelain`
  line, so a fixed `line[3:]` chopped a character off the path (`hird_party/...`). Only the first
  line is affected, so it hid until the line that mattered happened to be first.

## Four submodules are pinned to commits that exist only on this machine

Measured 2026-12-02, `git submodule foreach` comparing each gitlink SHA against
`git branch -r --contains`:

    third_party/3dmoma-action-generation   2 unpushed   PINNED SHA ON NO REMOTE BRANCH
    third_party/object-gsplat             1 unpushed   PINNED SHA ON NO REMOTE BRANCH
    third_party/pipeline-momasplat        2 unpushed   PINNED SHA ON NO REMOTE BRANCH
    third_party/sam2-momasplat            1 unpushed   PINNED SHA ON NO REMOTE BRANCH
    the other eight                       0 unpushed   pinned SHA on a remote branch

⇒ **UNTIL THOSE FOUR ARE PUSHED, A READER'S FIRST DOCUMENTED COMMAND FAILS** --
`git clone --recurse-submodules` dies with "Server does not allow request for unadvertised
object", naming a SHA, which reads as repository corruption rather than as a missing push.
⇒ AND IT IS WHY THE PUSH ORDER IS SUBMODULES FIRST, PARENT SECOND. Pushing the parent first
publishes gitlinks pointing at objects nobody can fetch, so the window where a clone is broken is
however long the second push takes.

## The policy-learning env spec needed Anaconda's ToS, and our machine had accepted it in June

`env/environment-il.yml` is the ONE conda spec this release ships as a recipe -- `install.py --il`
refuses without torch and points the reader straight at it -- and `conda env export` had written
it with `channels: [defaults]` plus 34 exact `defaults` builds.

- **Anaconda's `defaults` channel now requires accepting its Terms of Service.** conda >= 25 with
  `conda-anaconda-tos` installed PROMPTS for it; non-interactively (CI, or the detached installs
  this project always uses) it fails outright with `CondaToSNonInteractiveError`.
- ★ **IT SOLVED HERE, AND ONLY BECAUSE OF LOCAL STATE MONTHS OLD.** `conda env create --dry-run`
  resolved every package from `defaults` without complaint, because `~/.conda/tos` holds two
  acceptance records dated 2026-06-25. So the requirement was invisible from this machine and
  would have hit the reader on their first command. ⇒ **A SPEC THAT SOLVES ON THE MACHINE THAT
  WROTE IT HAS NOT BEEN TESTED.** Check what local state it is leaning on -- an accepted ToS, a
  cached package, a `.condarc` channel -- before calling a recipe portable.
- ★ **AND THE 34 PINS WERE python's OWN RUNTIME.** The whole conda half resolved to nothing but
  python 3.10, pip, setuptools and the libraries python pulls in by itself: `libuuid`, `ncurses`,
  `xorg-libx11`, `tk`. Everything that matters -- torch 2.7.0, numpy 2.2.6 -- is in the pip
  section. So pinning exact `defaults` BUILDS of python's runtime bought nothing and was the only
  thing tying the file to that channel.
- FIXED: `channels: [conda-forge, nodefaults]` and `dependencies: python=3.10, pip, setuptools`,
  which is the same three-package base `docs/install.md` creates the generation environment with.
  The pip section is kept verbatim (78 entries, torch 2.7.0 / torchvision 0.22.0).
- `env/environment.yml` (generation) lists `defaults` third behind conda-forge, and its own header
  already says it is a RECORD and that `conda env create` on it fails. Nothing to fix there.

## `bin/momasplat` ran in a DIFFERENT environment from the one you activated

Measured 2026-12-02 by running the wrapper with an env active whose name is not `momasplat_gen`
(the default `$MOMASPLAT_ENV`). Its first case tests `basename($CONDA_PREFIX) == $ENV_NAME`, so a
differently named env failed that test, fell through, and the wrapper ran
`conda run -n momasplat_gen` instead -- **a different install, and potentially a different torch,
from the one the user had activated, with nothing printed to say so.**

- And the other half of the same defect: on a machine where `momasplat_gen` does not exist --
  which is the normal case for anyone who named their env something else -- it printed "Create it
  and run `python install.py`" to someone who had already installed, with `MOMASPLAT_ENV`
  mentioned only as a parenthetical third line.
- FIXED, case 1b: an active env that can `import gsplat` is used, and the wrapper SAYS which one.
  `gsplat` is the test because no environment has it by accident, so an active `base` still falls
  through to `$ENV_NAME` as it should. Skipped when `MOMASPLAT_ENV` is set, so an explicit name
  always wins over whatever happens to be active.
- FIXED, the not-found message: it now lists the conda environments on the machine, so the user
  sees their own name in the list and can pass it.
- CALIBRATED ON ALL FOUR PATHS: differently-named active env -> uses it and announces it;
  `MOMASPLAT_ENV` set -> wins over the active env; active `base` -> falls through to the default;
  name that does not exist -> lists the envs. Controls: the normal path (matching name) and the
  no-conda-on-PATH path are both unchanged, and all 11 subcommands still resolve.
- ⇒ THE REUSABLE POINT: **a launcher that cannot use the environment it is standing in should
  say so rather than quietly choosing another one.** Running in a different env than the active
  one is the kind of defect that surfaces later as a version mismatch nobody can place.

## A SUCCESSFUL install exited 1, and the two culprits are not install steps

Measured 2026-12-02 at the end of a clean install that completed every step and passed 19 of 21
checks: `install.py` ended `exit=1`. The two it reported are the two it does not install --
**`CUDA visible`** (a property of the machine) and **`omnigibson`** (BEHAVIOR-1K's own
`setup.sh`, which the docs tell you to run separately). So a correct install always exits 1 on a
GPU-less build host and on the documented Isaac-separately path.

- A successful install that reports failure is worse than no exit code at all: anything
  scripting it reads 1 and stops, and a reader concludes the install broke.
- FIXED: `NOT_OURS` in `tools/_install_impl.py` names those two. Only what `install.py` installs
  sets its exit code; they are printed under "things install.py does not install" instead.
- ★ **`--check` STILL COUNTS BOTH, because it answers a different question.** `momasplat check`
  means "can I run the pipeline", and you cannot generate without a GPU or without Isaac. The
  same report, two callers, two exit-code policies -- `report(..., after_install=True)` selects
  which.
- CALIBRATED BOTH WAYS, as this project requires: with only those two missing it exits **0** and
  names them as separate steps; with `gsplat` additionally broken (monkeypatched) it exits **1**
  naming gsplat ALONE. Controls: `--check` in `momasplat_gen` and `momasplat_il` both still
  exit 0 and are unchanged.
- ⇒ THE GENERAL POINT: an exit code has to answer ONE question. This one was being asked to
  answer "did the install work" and "is this machine ready to run" at once, and those differ by
  exactly the components the installer does not own.

## Checked and NOT broken, 2026-12-02 -- do not re-check these

Recorded so the next clean-install attempt does not spend time on them:

- **A reader's `git clone --recurse-submodules` can reach every submodule.** All 12 `.gitmodules`
  URLs are `https://` (not SSH, which would need keys a reader does not have), and all 12 answer
  HTTP 200 to an UNAUTHENTICATED `info/refs?service=git-upload-pack` -- including the nine
  `arnavbalaji/*` forks, so none is private. Checked with plain `curl`, deliberately not `gh`,
  because `gh` would use the owner's own token and hide exactly the failure being looked for.
- **The documented clone URL matches the remote** (`https://github.com/arnavbalaji/momasplat.git`
  against `git@github.com:arnavbalaji/momasplat.git`).
- **The one upstream-pinned submodule with a local edit carries an INERT one.** Nine submodules
  are our own forks, so their changes are committed and a reader gets them with the clone;
  `BEHAVIOR-1K`, `curobo`, `fused-ssim` and `Grounded-SAM-2` are pinned upstream, so an edit there
  can only live in `patches/`. Only BEHAVIOR-1K has one: 18 lines adding a `usd_path` override
  gated on `TIAGO_MOMASPLAT_USD`, which nothing in the release sets. So a reader who never applies
  it behaves identically, and `notes/modifications.md` documents `git apply` for anyone who wants
  it. ⇒ No load-bearing fix is stranded in a patch file.
- **`segment` and `track` RUN from a clone too, and the historically-unwired outputs exist.**
  Same staged two-demo capture, same clone, same Isaac environment, GPU chosen at launch:
    - `segment` exit 0, GroundingDINO detected the bottle on both demos (demo_8 box 188x395 px,
      matching the ~187x386 this file records for it; the nav demo 55x149, as a distant view
      should be), and it **stopped cleanly at the human gate** -- "stdin is not a terminal, so
      this gate cannot be answered here" + how to continue -- which is the detached behaviour
      working rather than the old bare `input()` EOFError.
    - ★ LOOKED AT THE MASKS, which is what that gate is for: the box is on the bottle, not the
      orange, the books, the laptop or the gripper. The colour is visibly right too, which
      corroborates the numeric BGR check from the other side.
    - `track` exit 0 and produced **`merged_demos_0/images_rgba_0` (837 frames, 4-channel,
      alpha 2.55% of frame)** -- the object stage's input, and the output of `per_object_wave`,
      which this file records as DEFINED AND NEVER CALLED. It is wired, verified on fresh data.
    - the inverted `scene_masks` (1350 frames) are binary at **96.7-97.9% white / 2.1-3.3%
      black**, i.e. black = the object, matching the figures recorded for the F2 fix. ★ POLARITY
      IS THE HALF THAT CANNOT BE CHECKED BY READING, and it is right.
- **THE SCENE COLMAP HALF RUNS FROM A CLONE, AND THREE FIXES ARE VISIBLY WORKING ON FRESH DATA.**
  `--step scene` with `scene.skip: "gsplat,interpolation"` (the two-phase trick this file
  prescribes -- COLMAP is the half that decides whether the expensive half is worth running):
    - **the mask symlink farm**: `1350 symlinks -> scene_masks`, and the extractor logged
      `Mask: Yes` for all 179 registered images.
    - **sparse-model promotion fired exactly as designed**: `sparse/0: 3 images, 0 points3D`,
      `sparse/1: 179 images, 12000 points3D`, `sparse/0 moved to 0_rejected`,
      `sparse/0 -> sparse/1`. That is the defect that once handed WildGaussians a 4-point
      fragment and died inside `compute_3D_filter` with an error naming neither COLMAP nor the
      model.
    - `scene_poses_full_demo_200.npz`, 205 frames / 79 registered.
  ★★★★★ **AND THE F2 GHOST-BOTTLE FIX IS CONFIRMED BY THE SAME MEASUREMENT THAT FOUND IT.**
    Projecting the new model's triangulated observations into 80 registered images and counting
    how many land where `scene_masks` is BLACK:
          observations 83013   landing ON the object **0.00%**   object share of frame 2.12%
          -> over-representation **0.0x**
    against the **12.98% on ~3.4% of area = 3.8x** that proved the bug in the first place. So
    COLMAP seeds NO features on the object, no Gaussians are initialised there, and the ghost
    cannot form. Previously this was only ever verified on the trees that happened to be built
    at the time; it is now verified on a fresh capture, from a clone, end to end.
- **The scene step's camera is correct for a freshly-derived capture config, checked without
  running it.** `R._env(cfg)` for the staged capture gives
  `COLMAP_CAM_PARAMS=1554.6557812894976, ...` from the config's own `intrinsics` block -- not the
  real robot's hardcoded 1507.21 that cost 4.9 dB. Worth doing this way: reading the environment
  a stage WOULD get costs one command, where the stage itself costs hours.
- **The segmentation weights are PER CHECKOUT, and the stage used to say so only in its own log.**
  Found 2026-12-03 by running `--step segment` from a second clone that `install.py` had never
  been run in: `grounded_sam2_local_multiclass.py` runs with `third_party/Grounded-SAM-2` as its
  cwd and loads `checkpoints/sam2.1_hiera_large.pt` by RELATIVE path, so it died on
  `FileNotFoundError` inside `scene_logs/segmentation/00_gsam_extraction.log` while the CLI
  printed only `step segment FAILED rc=1`. The weights live under `third_party/`, so **a working
  environment plus a fresh clone is exactly this failure** -- which is easy to walk into, since
  everything else about that clone works.
  ⇒ `_check_segment_weights()` now pre-flights the same three files `install.py`'s WEIGHTS names,
    for `--step segment` and `--step track`, and refuses with rc=2 naming each missing file and
    the fix. CALIBRATED: the un-installed clone refuses and names all three; the installed clone
    does not fire and proceeds to the stage command.
- **`--step prep` RUNS from a clone in a reader's environment, and the colour chain is intact.**
  Staged a two-demo capture (1 man + 1 nav, both schemas in `metadata.json`), copied
  `recon_scratch_sim.yaml` for it exactly as the quickstart tells a reader to, and ran
  `reconstruct --domain preptest --step prep` from the verification clone with the Isaac env:
  **exit 0**, `il_frames_padded/` for both demos, `merged.mp4` 33.6 MB. Then the BGR check this
  file demands, every hop, direct vs R<->B swapped:

        h5 frame 0 -> extracted PNG      direct **0.00**   swapped 41.75
        extracted PNG -> merged.mp4      direct **3.15**   swapped 42.74   (3.15 is h264 noise)
        extracted PNG -> processed/videos direct 3.15      swapped 42.74

  So the 2026-10-21 `_write_video` defect -- which cost a scene-splat retrain -- stays fixed in
  a fresh prep, and `source_bgr=0` is doing the right thing for sim. The method is the reusable
  part, not the script (40 lines of h5py + cv2): **compare each hop BOTH ways, because a hop that
  matches only under the swap hypothesis is the tell** -- an absolute difference alone cannot
  tell a swap from compression noise.
- **`momasplat video` exports h264, not mp4v.** All six episodes of `real_scratch_demo_59`
  exported from the clone come out `h264 / 1920x1080 / yuv420p` with no text burned in, so the
  green-screen trap (mp4v) is not in the shipped path.
- **The ffmpeg check now ENCODES rather than asking for a version.** `ffmpeg -version` proves the
  binary starts; what prep needs is an h264 mp4 (`merged.mp4`, which the scene stage then
  REQUIRES), and this project has already lost that once -- a GLIBC-broken ffmpeg meant
  merged.mp4 was never written, prep exited 0 anyway, and it surfaced hours later as a missing
  file. A one-frame lavfi encode costs ~0.2 s. CALIBRATED: a stub that answers `-version` and
  fails everything else reads `[MISSING]` with the cause; `momasplat_gen`, the clean env and the
  Isaac env all stay `[ok]`, and all three genuinely write h264.
- **A reader-built environment running a reader's clone reproduces a known result EXACTLY.**
  `scripts/check_object_poses.py --domain real --variant real_scratch --demo demo_59`, run from
  the fresh unauthenticated clone with the clean test environment (built end to end by
  `install.py`, zero foreign copies), gives median IoU **0.824** and median centroid **20.7 px**
  -- the same figures this file records from the dev tree. All 18 scripts under `scripts/` also
  pass `--help` there. ⇒ This is the strongest check short of a full generation run, and it is
  the one that was never available before: it separates "our machine works" from "the release
  works".
- **The step that was broken now RUNS on real data from a clone, bit-identically.** With the fix
  published, `interpolate_frames_with_outlier_detection.py` run from the fresh clone in the clean
  environment against `runs/scratch_sim_v2`'s scene COLMAP wrote **4105 camtoworld poses**, frames
  169..15649, and `max |diff|` against the npz already in that tree is **0.0**. So the whole chain
  that was dead in a clone -- `examples.datasets.colmap.Parser` (which needs the pure-python
  pycolmap), `interpolation_utils`, `detect_outliers` -- works, and agrees exactly with what the
  dev path produced.
- **BEHAVIOR-1K's `setup.sh` exits 1 immediately when detached, and the docs already cover it.**
  `prompt_for_terms` runs before anything is installed, does a bare `read -r`, and exits 1 on
  anything but `y`; with stdin at `/dev/null` that is an instant EOF. This is the same shape as
  the segmentation gate's bare `input()` that this project already recorded -- now in a
  third-party script, on the install's FIRST and longest step, which our own standing rule says
  to detach. `docs/install.md` does name the three accept flags, so no change was needed there;
  `docs/troubleshooting.md` now carries the message a detached run actually prints, because
  "Terms not accepted. Installation cancelled." reads like a technical failure.
- **~~The documented two-step order is internally consistent~~ -- WRONG, AND I WROTE IT HERE
  EARLIER THE SAME DAY. See "The documented install produced the wrong torch" below.** What is
  true: `setup.sh` does contain `pip install torch==2.6.0 torchvision==0.21.0` from the `cu124`
  index and `pip install "numpy<2" "setuptools<=79"` -- but ALL OF IT is inside
  `if [ "$NEW_ENV" = true ]`, so none of it runs in the documented order. I read the lines and
  missed the enclosing `if`, which is this file's recurring lesson in its cheapest form: **READ
  THE BLOCK A LINE SITS IN, NOT THE LINE.** The four flags the docs pass (`--omnigibson --bddl
  --dataset --cuda-version 12.4`) ARE real case branches, and 12.4 is the script's own default;
  that part stands.
- **`install.py`'s new core-dependency step is a no-op on the documented Isaac-first order.**
  `pip install --dry-run -c env/constraints.txt numpy<2 h5py hydra-core omegaconf wandb` in
  `momasplat_gen` (which has omnigibson) resolves with rc=0 and NOTHING to install -- numpy
  1.26.4, h5py 3.16.0, hydra-core 1.3.3, omegaconf 2.3.1, wandb 0.28.0 all already satisfy it.
  Worth knowing because that step was only ever exercised on an env WITHOUT Isaac, where every
  one of those five was missing.

- **The checkpoint URLs are live.** `sam2.1_hiera_large.pt` from
  `dl.fbaipublicfiles.com/segment_anything_2/092824` and both GroundingDINO `.pth` files from
  the `IDEA-Research/GroundingDINO` releases all answer HTTP 206 to a one-byte range request, so
  the servers honour range and the downloads work. Verified with `curl -r 0-0`, which costs
  nothing -- `install.py --no-checkpoints` means a dead URL would otherwise go unnoticed for
  weeks.
- **The COLMAP conda solve is satisfiable** in a clean environment, including with
  `cuda-cudart=12.4` held (see below).
- **`sam2-momasplat` installs correctly `--no-build-isolation`**, and doing so repoints the
  environment at the release's own submodule instead of a sibling directory outside it. The two
  trees are byte-identical, so this changes nothing but is the right source.

## A CUDA extension builds against the WRONG torch, and the error blames your CUDA

Found 2026-12-02 by building the environment the docs prescribe, in a clean env pinned to
`torch==2.6.0+cu124`:

```
RuntimeError: The detected CUDA version (12.4) mismatches the version that was used to
compile PyTorch (13.0)
```

**The 13.0 is not the environment's torch.** It is a *second* torch, in the throwaway build
environment pip created, and it is there because:

- `fused-ssim/pyproject.toml` declares `requires = ["setuptools>=61.0", "wheel", "torch"]` —
  **unpinned**;
- pip's `-c constraints.txt` constrains only the OUTER resolve. **It does not reach inside a
  build-isolation environment** (only `PIP_CONSTRAINT` in the environment does);
- so pip resolved `torch` fresh from PyPI, got whatever is newest (cu130), and `setup.py`
  imported that one. `torch.utils.cpp_extension._check_cuda_version` then compared *its* 13.0
  against `nvcc`'s 12.4 and refused.

The env's own torch was `2.6.0+cu124` the whole time, and `nvcc` was correct at 12.4. Both halves
of the error message are about packages the user never asked for.

Four local packages declare torch at build time — `fused-ssim`, `curobo_src`, `sam2-momasplat`,
`Grounded-SAM-2`. Every one must be installed `--no-build-isolation`, which is also the only
correct thing: a torch extension has to compile against the torch it will be imported beside.
Two of the four were missing it.

★ **A VERSION IN AN ERROR MESSAGE IS NOT NECESSARILY A VERSION YOU INSTALLED.** Print
`torch.__version__` and `torch.version.cuda` from the environment before believing it. Here the
two numbers in the message were 12.4 (right) and 13.0 (a package that existed for ~30 seconds).

!!! note "Why not just set `PIP_CONSTRAINT` globally"
    It propagates into build environments, which is what you want — but the constraint pins
    `torch==2.6.0+cu124`, a version that exists only on `download.pytorch.org` and not on PyPI.
    Any build environment that genuinely needed torch would then fail to find it. Loud is better
    than silent, but `--no-build-isolation` on the four packages that need it fixes the cause and
    adds no new failure mode. Tried and backed out deliberately.

## `fatal error: nv/target: No such file or directory`, on a machine where it is installed

The second defect behind the same clean-install attempt, 2026-12-02, found immediately after the
build-isolation one above stopped masking it:

```
cuda_fp16.h:4100:10: fatal error: nv/target: No such file or directory
```

`nv/target` was present the whole time — at `$CONDA_PREFIX/targets/x86_64-linux/include/nv/target`.
nvcc is handed `-I$CUDA_HOME/include` and nothing points at `targets/`.

**The cause is a mismatched pair of CUDA components, and it is a pin that was missing:**

| env | `cuda-cccl` | `nv/target` lands in |
|---|---|---|
| the working env | **12.4.127** | `include/nv/` — on the path |
| a clean install | **12.9.27** | `targets/x86_64-linux/include/` — not on the path |

`cuda_fp16.h` comes from `cuda-cudart-dev` **12.4** and does `#include <nv/target>`; the **12.9**
cccl put that header elsewhere. The toolkit step pinned `cuda-nvcc` and `cuda-cudart-dev` to 12.4
and left `cuda-cccl` unpinned, so conda resolved it to 12.9 and the two halves disagreed about
where headers live.

Fixed two ways: `cuda-cccl=12.4` is now pinned alongside the other two, **and**
`targets/<arch>/include` is added to `CPATH` when it exists, so a future layout change cannot
reproduce this. Both, because the pin fixes this case and the `CPATH` entry fixes the class.

★ **PIN EVERY COMPONENT OF A TOOLKIT TO THE SAME MINOR, NOT JUST THE ONES YOU NAMED.** A partial
pin lets the solver mix 12.4 and 12.9 packages that each work alone. The clean env had
`cuda-nvcc 12.4.131`, `cuda-cudart-dev 12.4.127`, `cuda-cccl 12.9.27` and `cuda-version 12.9` all
at once.

★ **A "missing" header that `find` locates on the same machine is a PATH problem, never an
install problem.** One `find $CONDA_PREFIX -path "*nv/target"` separated the two, and comparing
against the environment that works named the version that differed.

### A fourth instance, one step later, caught by `conda install --dry-run`

The COLMAP step — `colmap` + `libfaiss` + `libopenimageio` from conda-forge — **upgrades
`cuda-cudart` 12.4.127 → 12.9.79** as a transitive dependency, silently un-pinning what the
toolkit step had just pinned. The CPU COLMAP build needs no CUDA at all; the bump arrives through
the imaging stack.

Holding it (`cuda-cudart=12.4`) is satisfiable and does better than prevent the bump: it also
brings `cuda-version` back from 12.9 to 12.4, so it *repairs* a mixed environment rather than
only avoiding one. All three pins now come from one `CUDA_SERIES` constant.

★ **`conda install --dry-run` lists what a step will change to packages you did not name.** It
found this in one command, before the install reached that step, and it is the only way to see a
transitive version bump coming.

## The object stage dies on `GLIBC_2.34 not found`

`open3d` does not import on an older system — its `libudev.so.1` wants GLIBC 2.34.
`Fastvggt/vggt/utils/eval_utils.py` imports it at module level, so a broken open3d takes the
whole object stage down.

It is survivable: the import is guarded, and the two functions that need it
(`compute_chamfer_distance`, `load_gt_pointcloud`) are ground-truth scoring, no part of
reconstruction. An open3d *warning* is fine; an open3d *crash* means that guard is wrong.

!!! note "Why `except ImportError` is not enough"
    A failing `dlopen` raises `OSError`, not `ImportError`. Catch `Exception` whenever an import
    pulls in a native library. That exact guard was the bug.

## `ModuleNotFoundError: No module named 'lightglue'`, after the frame filter has run

It is imported by `vggt/dependency/vggsfm_utils.py`, late enough that the stage has already done
visible work. Pin the commit the pipeline was built on:

```bash
pip install -c env/constraints.txt \
  "lightglue @ git+https://github.com/jytime/LightGlue.git@2f23ca2ea9638cecad7f7220795210fc6b8353c3"
```

## `merged.mp4` is missing, hours after prep "succeeded"

Prep writes it, the scene stage requires it, and a broken ffmpeg makes prep print an error and
**still exit 0**. Check ffmpeg starts at all:

```bash
ffmpeg -version
```

If that prints a GLIBC error, the cause is usually `libsystemd0` 261, which needs GLIBC 2.32+ and
reaches ffmpeg through pulseaudio. The fix is a targeted downgrade — it is a leaf library and
nothing scientific links it:

```bash
conda install -y -c conda-forge "libsystemd0=257.13"
```

Upgrading ffmpeg instead does not work: 8.1.2 conflicts with the `aom`, `openvino` and
`python=3.10` pins.

## COLMAP takes the whole machine

Measured here: the sequential matcher used 57 of 64 cores and took the load average to 67. The
scene stage caps it at 16 threads; change it with `COLMAP_NUM_THREADS` (`-1` for all cores). It
affects wall-clock only, never the reconstruction. On a shared machine `nice` is not enough — it
reorders access, it does not stop you taking the box.

## Isaac segfaults at the end of a generation run

Benign. It happens at teardown after the last pose; the frames are already on disk and the run
succeeded.

## Reproducing our exact environment

`env/environment.yml` and `env/requirements-freeze.txt` are exports of the working environment.
They are a **reference for resolving a version disagreement**, not a recipe — they encode one
machine's CUDA and Isaac install. Build with `install.py`; use the exports to check a pin. Both
now say so in their own first lines, because neither name suggests it.

★ **Two names in those exports belong to different packages on PyPI**, so repairing a
`@ file:///...` line by deleting the path installs the wrong thing with no error:

| the export says | PyPI gives you | what we actually use |
|---|---|---|
| `nvidia_curobo` | `Nvidia-curobo 0.1` | `third_party/curobo_src` |
| `simple_knn` | `simple_kNN 2.0.1` (a KNN library) | `third_party/wild-gaussians/submodules/simple-knn` |

This is the `pycolmap` trap again — a version number and an import name say nothing about which
package you have. `install.py` builds both from the checkouts.
