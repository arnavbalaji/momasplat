# Our changes to the upstream repositories

`third_party/` holds thirteen upstream repositories — twelve for generation, plus `imitation`
for policy learning. We modified **ten** of them: **65 tracked files**, captured as patches in
`patches/`.

This matters because the changes are not cosmetic. **Several stages cannot run at all without
them** — they are not local preferences, they are defects in the code as committed. If you pin
submodules at the upstream commits and skip the patches, the pipeline will fail in ways that look
like data problems.

Apply them with:

```bash
cd third_party/<repo> && git apply ../../patches/<repo>.patch
```

**After editing anything under `third_party/`, refresh the patches** — otherwise the release
looks complete and reproduces none of your change:

```bash
tools/refresh_patches.sh            # regenerate from the working trees
tools/refresh_patches.sh --check    # verify only; non-zero exit if any patch is stale
```

---

## Changes without which a stage cannot run

### `pipeline-momasplat`

| file | why |
|---|---|
| `run_segmentation_parallel.py` | **Four referenced-but-never-defined / never-called blocks.** `_load_skip_set`, `_skip_demos_path`, `_filter_clicks_by_skip`, `_hide_skipped_demo_dirs`, `_restore_hidden_dirs` were called but never defined — `_load_skip_set` runs unconditionally, so **every** run died before segmentation started. Separately, `per_object_wave()` was **defined and never called**, so `merged_demos_<i>` and `images_rgba_<i>` were never produced — which breaks the sanity check *and* starves object reconstruction of its input. Also: the verification gate was a bare `input()`, an instant EOFError in any detached run. |
| `data/preprocess_demos_parallel.py`, `data/generate_initial_video_parallel.sh` | `--source_bgr`. Real captures store `obs/tiago_head_image` as **BGR**; without this the extracted frames have R and B swapped, which degrades GroundingDINO (text-prompted on natural images) and therefore every mask downstream. |
| `pipeline_utils.py` | wandb made optional. `wandb.init()` was unconditional, so a fresh clone could not run step 0 without a wandb account. |
| `colmap_deltas_from_sampler.py` | The camera-delta lookup key was rebuilt as `yaw - anchor_yaw` **without** the anchor-yaw shift, so the key never matched and every novel pose was silently dropped as "no cam_pos_local". Adds a `(dx, dy)` fallback. |
| `processing_utils/h5_writer.py`, `compose_utils.py` | Compositing and h5 writing fixes. |
| `render_cam_delta_nvs.py` | See **metric novel camera** below — and note this file also carries a hack. |
| `sim3_utils/plot_sparse_model.py` | **Five options the body used and argparse never declared** (`--outlier_percentile`, `--scene_label`, `--pre_align`, `--n_poses`, `--cone_color`). `args.pre_align` therefore raised `AttributeError` on any run, and the two the object stage passes were rejected as "unrecognized arguments" — so the §6.3 alignment visualisation, the one artefact that lets a human *see* whether the object→scene Sim(3) is right, had never been produced by the pipeline. Same class as `run_segmentation_parallel.py`'s undefined helpers. |
| `estimate_sim3_from_cameras.py` | The §6.3 RANSAC searched scale in a hardcoded `[0.5, 30.0]`; the real capture fits at **21.18**, so the constant was one capture away from silently truncating the search. The window is now widened to bracket the scale the shared cameras' own pairwise distances imply, and a fit that **fewer than half** the cameras agree with now says so loudly instead of being reported as a success. (Widening is a safety net, not a cure: on the from-scratch sim run the answer is unchanged — 7 cameras on a short arc cannot determine the transform at all.) |

### `Fastvggt` and `vggt-object-reconstruction`

`center_crop: false` — the paper-faithful §6.2 path — **had never been executed in this codebase**.
Four independent square-image assumptions blocked it in turn: `vggsfm_utils` hardcoded
`(1024, 1024)`; `aliked.py` and `superpoint.py` each index a score map with a mask built before
`extract()` resizes, at *different* internal sizes; and `track_predict.py` had
`assert height == width` plus a single scale factor. All four are fixed and all are inert when
`center_crop` is on. That they existed is itself evidence the paper-faithful path had not been run.

### `wild-gaussians`

Seven one-line additions: `#include <cstdint>` and `#include <float.h>` in the CUDA submodules.
They do not compile against a current toolchain without them.

### `sam2-momasplat`, `epic-fields-code`, `object-gsplat`

Small path and parallelism fixes in the runner scripts.

### `BEHAVIOR-1K`

A gated `usd_path` override on the TIAGo robot, so the camera-offset-corrected USD can be loaded.
**Off unless `TIAGO_MOMASPLAT_USD` is set**, so it changes nothing by default. Note that it is
**not set anywhere in the release path** — the head-camera offset it carries is subsumed by the
`head2_calib_deg` calibration described above.

### `imitation` (the policy-learning repo — second environment)

Four files, and two of them are the difference between training and not training:

| file | why |
|---|---|
| `scripts/train.py` | `torch.compile(..., mode='reduce-overhead')` enables CUDA graphs, which require that no output tensor is held across iterations — and `bc_transformer.forward` holds one. Under torch 2.7 the **second** optimisation step dies with *"accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run"*. `TORCHINDUCTOR_CUDAGRAPHS=0` does **not** override an explicit `mode=`, so the mode is chosen in code. `IMITATION_COMPILE_MODE` = `default` (ours, compile without CUDA graphs) / `off` / `reduce-overhead` (upstream). |
| `utils/log_utils.py` | wandb < 0.14 accepted an arbitrary string as `resume`; wandb ≥ 0.15 validates it against `{allow, must, never, auto}` and raises. The experiment name now goes to `name` and `resume='allow'`. **This is direct evidence that `requirements.txt`'s `wandb==0.13.1` pin is stale** — see [the install page](../docs/install.md). |
| `models/image_nets.py` | optional ImageNet initialisation for the ResNet-18 visual encoder. It matters on a dataset this small (~8.5k transitions). Default `False`, so existing configs are unchanged. |
| `algo/diffusion_policy.py` | per-channel action loss weighting, **off unless `DZ_WEIGHT` is set**. Actions are 7-D and `eef_dz` (index 5) carries only 1–4% of the positional variance, so plain MSE barely penalises it — yet it alone decides whether the gripper-close gate fires. |

---

## Changes that are genuine fixes, with caveats

**The metric novel camera** (`render_cam_delta_nvs.py`, `REAL_METRIC_CAM`). The analytic novel
camera added the base delta **in metres** straight onto a camera position in **COLMAP scene
units**, and rotated about the scene's **+Z** when the scene's vertical is nearly **+Y**. A 12 cm
base move therefore rendered as 1.2 cm, and an 8° yaw as a 3.2° tilt about a near-horizontal axis
— every "novel viewpoint" came out looking like the origin. On sim the splat is metric and
gravity-aligned, so both errors are no-ops, which is how this survived so long.

> ⚠ The fix is correct in principle but is currently implemented with **guessed constants**
> (`SCENE_UNITS_PER_METRE=9.71`, camera 1.30 m up / 0.15 m forward). For release these must be
> derived from the Sim(3) and the robot's kinematics. Correct idea, provisional implementation.

**`EEF_TARGET_FROM_ARM_FK`** (`ik_pipeline.py`). On the real robot `obs/left` is the **tool**
frame — it matches `arm_fk`'s tool frame to 0.82 cm over 158 frames — while the pipeline targets
`left_eef_link`, which is `TOOL_TO_EEF_TRANSLATION = 0.22058 m` further out. Sim is unaffected
because there `obs/left` *is* the eef frame. This flag targets FK from recorded joint angles —
proprioception only — sidestepping the frame question. **It currently defaults to off.**

> ⚠ This was once offered as the explanation for "gripper floats above the bottle". **It is
> not.** `obs/left` is loaded into `dsets["left"]` and then never read: the IK target is the
> robot's own `left_eef_link` after the recorded *joint angles* are restored, so no 22 cm ever
> enters it. The real cause was a head-tilt calibration — see below.

**`HEAD2_CALIB_DEG`** (`h5_utils.py`), surfaced as `head2_calib_deg` in `configs/real.yaml`.
A constant offset added to the recorded `head_2_joint` before any kinematics runs. **This is the
fix for the gripper offset**, and it is a calibration of the physical robot's head mounting, not
a model change: the measured value is **+7.33°**, fitted on 4 frames and validated on 79 held-out
frames (231 px → 41 px, roughly 9.2 cm → 1.6 cm), then confirmed by rendering against the
recording. It **defaults to 0.0**, so simulation — which uses the same URDF and was already
correct — is untouched.

> Do not "fix the URDF" for this. The URDF describes the robot; this describes how the head is
> actually mounted on *our* robot.

**`EEF_TARGET_GRASP_FRAME`** (`ik_pipeline.py`, `arm_fk.t_base_left_grasp`). OmniGibson adds
`left_eef_link` at 0.22058 m from the wrist **at runtime — it is not in the URDF**. The URDF's
own `gripper_left_grasping_frame` is at 0.15057 m. So the simulated gripper sits exactly 7.0 cm
beyond the real one, a figure read off the URDF chain rather than fitted. Off by default: turning
it on moves the arm 7 cm *sideways*, does not reduce the vertical error, and pushes part of the
arm out of frame.

---

## ⚠ Changes that were hacks, and what happened to them

These were written to make one 61.6 s showcase video look right. They are not science.

| what | where | status |
|---|---|---|
| `ROBOT_SHIFT_PX` | `render_cam_delta_nvs.py` — translated the robot layer in **image space** | **deleted from source.** It cannot be switched back on by an environment variable |
| `GRIPPER_CLOSE_GAIN` | `ik_pipeline.py` — amplified the recorded gripper closure | **deleted from source.** The recorded closure is replayed verbatim. The `*1.2` joint-limit widening above it is a real fix and was kept |
| hand-edited object poses | `real_obj_poses_*.npz` — vertical drift cancelled by hand, bottle back-projected onto the gripper's own mask pixels | **replaced** by an anchor-free rebuild; see below. `configs/real.yaml` still names the old file, `configs/real_scratch.yaml` does not |

Neither of the first two was ever set by anything in this repository — only by one-off scripts
from the showcase video — but removing the code is what makes that true by construction.

**The problem they papered over was real, and it is now fixed at the root.** The gripper rendered
above the bottle because the robot's head is tilted +7.33° from what the model assumed; see
`HEAD2_CALIB_DEG` above and [Troubleshooting](../docs/troubleshooting.md). What remains is cosmetic: the
fingers still render as two flat plates rather than closing around the bottle, which is the
gripper's shape in the robot model.

**The anchor-free object poses** (`scratchpad/real_pure_vggt_poses.py`). Rotation is pure VGGT
over the frames registered inside the grasp and carry, SLERPed (§6.4); position is the ray
through the **recorded** mask centroid at depth `f·H/mask_height`; `H` comes from the
§6.3-aligned object cloud's own depth. No gripper term — `obs/left` is never read, and neither is
`obs/target_object_pose`. The step that unblocked this was realising the object Gaussian model is
trained in the **scene** frame, not the reconstruction frame (verified by comparing the
checkpoint's Gaussian means against both point clouds), so §6.3's placement is already baked in
and no hand-set gauge is needed.

---

## When these become submodules

See GIT_SETUP.md. The short version: pinning submodules at the upstream commits
**discards all 66 files**. Either carry the patches and apply them on checkout, or fork each
repository and pin the fork.
