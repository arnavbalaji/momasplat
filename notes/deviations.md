# Where this implementation differs from the paper

The paper is the specification. Where the code disagrees with it, that is a deviation and it is
listed here. Several of these are load-bearing — the results depend on them — so they belong in
any write-up that quotes numbers from this pipeline.

---

## §6.1 — Scene reconstruction

**Scene camera poses come from FK proprioception, not SfM — on the LIVE SIM TREE ONLY.**
§6.1.1 has structure-from-motion returning the poses as well.

★ **This deviation is now confined to one config.** Checked 2026-10-26:

| config | `scene_poses` | source |
|---|---|---|
| `sim.yaml` (live sim tree) | `scene_poses_fk_colmap.npz` | **FK — the deviation** |
| `real.yaml` | `scene_poses_full_demo_59.npz` | COLMAP (SfM) |
| `sim_scratch.yaml` / `sim_scratch_full.yaml` | `scene_poses_full_demo_8.npz` | COLMAP (SfM) |
| `real_scratch.yaml` | `scene_poses_full_demo_59.npz` | COLMAP (SfM) |

`scene_poses_full_*.npz` is written by `_write_scene_poses()`, which reads the COLMAP model
directly. So **every from-scratch run — the path this release documents — is paper-faithful
here.** Only the live sim tree, built before that stage existed, still uses FK.

> **SfM is the BETTER option as well as the faithful one, and the sentence that used to sit here
> said the opposite.** Measured on the navigation scene: COLMAP poses **PSNR 27.7**, FK /
> "ground-truth" poses **24.6** — SfM wins by 3.1 dB. FK saves ~25 minutes of SfM and *costs*
> quality, which points at the FK calibration (the head-camera offset) rather than at COLMAP.
> Do not read this as an argument for the FK shortcut; it is an argument against it.

★ **Why the live sim tree cannot simply be switched over.** Its scene model,
`nave_scene_colmap`, is **1425 navigation images only** — 95 per clip across all 15 nav_e clips,
with **no manipulation frames at all**. There are therefore no COLMAP poses inside any
manipulation window for `_write_scene_poses()` to emit, and FK is the only available source.
The from-scratch sim recipe fixes this at the root by reconstructing navigation **and**
manipulation demos into one model (`configs/recon_scratch_sim*.yaml`).

---

## §6.2 — Object reconstruction

**Frame selection uses IoU 0.5; §6.2.2 says 0.8.**

**`center_crop` is not in the paper at all.** It was added in an upstream commit ("added the
option of center cropping"). Whether it is *necessary* depends entirely on the staging, and this
file used to say "functionally necessary, not cosmetic" on the strength of one of the two
measurements below.

> **On a POOLED 46-demo reconstruction**, uncropped, the masked object occupies 2.5% of a
> 1920×1080 frame. VGGT downsamples to ~518 px on the long side, leaving roughly **60×60 px** of
> object; keypoints land on white background and the pipeline's own `white_bg_mask` discards
> them — **19 of 400 frames registered, 0 navigation frames**. Cropping to 1080² gives
> ~109×109 px, about 4× the pixel area.

> ★ **MEASURED 2026-12-03 ON THE 4-DEMO TREE THE DOCS ACTUALLY DESCRIBE, and it does not
> reproduce that collapse.** One variable changed against `real_scratch`, `iou_threshold` left
> at 0.5 in both arms:
>
> | | submitted | BA-registered | view angle (median) | gauge IoU | render IoU |
> |---|---|---|---|---|---|
> | `center_crop: true` | 55 | 43 | 2.7° | 0.899 | **0.858** |
> | `center_crop: false` | 59 | **59** | **10.2°** | 0.867 | **0.823** |
>
> Uncropped registers **every frame it submits** and gives four times the angular baseline, and
> still places slightly worse — a cost of ~0.035 render IoU, not a failure. ⇒ **THE 19-of-400
> FIGURE IS ABOUT POOLING, NOT ABOUT CROPPING.** Quoting it as a blanket justification
> overstates the case and closes a door a reader is entitled to walk through.

> ★ **AND THEN MEASURED ON SIM, 2026-12-04, WHICH SETTLES IT THE OTHER WAY.** The real arm
> above made `center_crop: false` look nearly free, so the obvious next step was to close the
> deviation. It cannot be closed. One variable changed against `configs/recon_scratch_sim_v2.yaml`
> (`suffix: nocrop`, `iou_threshold` 0.5 in both), both arms scored with the same code on the
> same day:
>
> | sim, demo_8 | submitted | BA-registered | points3D | long axis off vertical | gauge IoU |
> |---|---|---|---|---|---|
> | `center_crop: true` (shipped) | 259 | **256** | **182 938** | 13.6° | **0.838** |
> | `center_crop: false` | 258 | 188 | 39 663 | **60.8°** | **0.324** |
>
> The placement collapses, and it is a *rotation* failure: 60.8° off vertical cannot be slid
> away at any position, and rotation is inherited from the 6.3 fit, which came back **4 of 8
> inliers**. The bundle adjustment registers 73% of what it submits instead of 99% and keeps a
> fifth of the points.
>
> ★ **`scene_up` is NOT the confound, which is what makes this clean**: `object-poses` reports
> it **0.2° from the direction the recorded bottle stands** in *both* arms. The scene, the
> vertical, the scale, the masks and the frame list are identical. The only thing that differs
> is the object reconstruction.

⇒ **So the deviation stays, and it is load-bearing.** Removing it costs ~0.035 render IoU on
real and **0.51 gauge IoU on sim** — the difference between a usable placement and an unusable
one. Cropping is what makes the masked object large enough in VGGT's ~518 px input for the
bundle adjustment to register the frames it is given.

Cite the measurement that matches *your* staging. The paper-faithful configuration is
`center_crop: false`, `iou_threshold: 0.8`, `use_ba: true` — and **both** of the first two
halves are now measured to fail here: `iou_threshold: 0.8` breaks the placement outright
(0.005) and `center_crop: false` breaks it on sim (0.324 against 0.838).

**14 registered frames per demo is normal.** The project's own reference working run registered
14 of 24 submitted frames for *one* demo. §6.3's Umeyama fit needs only ≥3 cameras. Do not pool
many demos into one large run and expect hundreds of registrations.

---

## §6.3 — The Sim(3) bridge

**~~Anisotropic scale~~ — NOT A DEVIATION ANY MORE. Verified absent 2026-12-03.** This entry
said we fit `k_long = 1.217`, `k_rad = 1.181` against §6.3's single uniform scale. Neither name
appears anywhere in the release — not in `momasplat/`, `configs/`, `scripts/` or any vendored
repo on the pipeline path. It lived in a scratch script that the release does not run. The
Sim(3) this code fits is uniform, as the paper specifies.

> This is the second entry on this page found to describe something the code no longer does (the
> gripper anchor was the first). **A disclosed deviation that is not real is as much a defect as
> an undisclosed one that is** — it understates the implementation in a write-up and sends the
> next reader looking for code that is not there. Re-check this page against the code before
> quoting it.

**Per-demo placement by mask triangulation**, not the Sim(3) as written. Measured 0.68 IoU versus
0.106 for the Sim(3) placement.

**An upright prior** on the object's long axis.

> ★ **RE-MEASURED BOTH WAYS ON BOTH DOMAINS, 2026-12-03**, with `MOMASPLAT_UPRIGHT_PRIOR=0`
> (added for exactly this A/B). The 0.194 → 0.468 figure further down this file was taken under
> code since fixed and should not be quoted:
>
> | | prior ON | prior OFF | |
> |---|---|---|---|
> | sim demo_8 (`scratch_sim_v2`) | **0.838** | 0.775 | load-bearing |
> | real demo_59 (`real_scratch`) | **0.899** | 0.899 | inert — identity wins anyway |
>
> So it stays ON by default: it earns its place on sim and costs nothing on real. **Neither row
> generalises** — whether the prior helps is a property of how good that tree's 6.3 rotation
> already is, which is why it is a switch rather than a removal.

> ⚠ **The bridge is per-demo and must stay per-demo** — odometry resets each episode, so using
> one demo's Sim(3) for another is wrong by construction.
>
> ★ **The release no longer does that. Verified 2026-12-03.** This paragraph used to end "the
> real configuration currently does exactly that (a bridge fitted on `demo_20` applied to
> `demo_59`)". Both real configs now name a bridge fitted for the demo they generate —
> `sim3_real_demo_59.json` and `sim3_real_scratch_demo_59.json` — each written by
> `momasplat bridge`, each carrying the provenance line "PER DEMO: odometry resets each
> episode." The rule stands; the defect it described is closed.

---

## §6.3/§6.4 — The gripper anchor is retired

This is the deviation most likely to be misremembered, because the **submitted paper's simulation
results used the gripper anchor** and the code no longer does.

> **Three things here are called an "anchor", and only one was ever a hack.** The collision is bad
> enough that it has already prompted a "wait — are you using the gripper anchor?", so, plainly:
>
> | name | what it is | status |
> |---|---|---|
> | **gripper anchor** | using the recorded gripper pose (`obs/left`) to place or carry the object | **retired** — nothing in this release reads `obs/left` |
> | **base anchor** | `obs/base[man_start_index]`, the recorded base pose that novel base poses are sampled around | required, and settled |
> | **anchor-yaw shift** | a correction inside the sampler relating the probed yaw to the rendered one | a real fix; see KNOWN_ISSUES |
>
> The config key `disable_anchor_placement` toggles only the **base** one — whether the robot base
> is placed at the recorded anchor or forced to the simulator's origin for diagnostics. Despite
> how it reads, it has nothing to do with the gripper. The object-placement code reads exactly
> four things from the h5: `obs/base`, `obs/head_joints`, `obs/torso` and `obs/left_arm_joints` —
> base odometry and joint angles, i.e. proprioception, which has always been allowed. `obs/left`
> and `obs/target_object_pose` are read nowhere.

**Placement** uses §6.3 mask-ray triangulation. The approach prefix is a moving camera watching a
static object, so the mask rays triangulate: 90 of 90 demos, 0.068 cm median residual. The anchor
existed only because an older capture had a fixed base.

**Carry** is anchor-free. Rotation is pure VGGT per registered frame, SLERPed as in §6.4.
Position is the ray through the recorded mask centroid at depth `f·H / mask_height`, with `H`
calibrated per demo from the §6.3 triangulated placement — not ground truth, and not the gripper.
`obs/left` is not read anywhere in it.

> Substituting mask depth collapsed the reconstruction-to-reconstruction scale spread from
> roughly 2000× to 2.3× on the real capture.

**On the real capture this is now a command, not a one-off script** (added 2026-10-19):

```bash
python scripts/object_poses.py --domain real --variant real_scratch --demo demo_59
```

**Placement on the real capture is a deviation, and it is the significant one.** §6.3
triangulates mask rays over the approach prefix, which needs a moving camera watching a static
object. The real base is *parked* during manipulation, so the scene reconstruction correctly
registers exactly one frame of such a demo and there is no parallax to triangulate.

The obvious substitute — the §6.3 object→scene Sim(3) itself — **does not work on this capture,
and its own score does not reveal that.** Measured 2026-10-19 by projecting the aligned object
cloud into the scene camera and comparing with the recorded segmentation mask:

| demo | frame | mask (u, v, height) | aligned cloud | error |
|---|---|---|---|---|
| 46 (nav) | 73 | (563, 462, 411) | (594, 563, 303) | 106 px |
| 46 (nav) | 409 | (622, 767, 467) | (777, 1024, 370) | 300 px |
| 59 | 1207 | (800, 522, 436) | (786, 932, 267) | 503 px |

Mask IoU **0.010**. The object lands too far down the viewing ray — too low, and 1.26–1.36×
too small — on the navigation demo that dominated the fit as well as on demo_59. Meanwhile the
fit reports 31/31 RANSAC inliers and 0.093 m mean camera-centre error.

> **Judge a bridge by object placement, never by camera residual.** The scene camera is not at
> fault either: COLMAP image 1207 carries 1633 points at 0.484 px reprojection error against a
> 0.876 px median over all 258 images.

**What we do instead — the support surface.** The bottle *stands on* the table, and the table is
reconstructed in the scene COLMAP, so the surface supplies the depth the parallax cannot:

1. RANSAC a plane through scene points projecting just below the object's mask;
2. intersect the ray through the mask's **bottom edge** with it → the object's base, per demo;
3. solve the object's height so its **top** reprojects onto the mask top;
4. rescale the Gaussian model to that height — the §6.3 scale is ~1.48× too small here;
5. slide it *on* the plane (2 DOF) to match the silhouette.

Step 5 is placement **by mask**, which is what §6.3 is; the single-view-plus-plane constraint is
the degenerate form a parked base forces. Nothing in the chain reads `obs/left` or
`obs/target_object_pose`, and nothing is pooled across demos.

> **The limitation, stated plainly: this fixes position and scale and *inherits rotation* from the
> §6.3 Sim(3).** So it rescues a capture whose §6.3 rotation is sound and only half-rescues one
> whose is not. Measured by PCA on each object model's own core Gaussians against its scene's
> vertical:
>
> | tree | §6.3 RANSAC | model long axis vs scene vertical | placement IoU |
> |---|---|---|---|
> | real scratch | 31/31 inliers | **6.46°** | **0.847** |
> | sim scratch (nav clips only) | 1/7 inliers | 33.32° | — |
> | sim scratch (+ each demo's own approach) | 12/17 inliers | **73.68°** | 0.468 |
>
> Note what that last row does *not* buy. Giving §6.3 far more and better-conditioned cameras
> (shared cameras 7 → 27, 3D point pairs 4 → 318, RANSAC inliers 1/7 → 12/17, and an aligned
> object size that goes from 0.13% of the scene to a plausible 2.8%) improved every score the fit
> reports about itself and made the **rotation worse**. Judge a bridge by object placement, never
> by its own residual — in both directions.
>
> If a placement IoU comes out middling, measure that angle before changing anything about the
> placement: it separates "badly placed" from "badly rotated", and only the first is placement's
> job.
>
> Two remedies, and only one of them worked. Giving §6.3 more and better cameras (`nav_all_clips`,
> and `nav_from_man_approach`, which offers each manipulation demo's **own** driving approach — a
> moving camera watching a static object in the same episode) fixed the fit's conditioning and did
> **not** fix the rotation. Searching orientation inside the placement did help, 0.194 → 0.468.
>
> ★ **THAT TABLE AND THE 0.194 → 0.468 ARE HISTORY, NOT CURRENT NUMBERS.** They predate the
> scene_up correction, the renderer-camera fix and the 2026-12-03 scale-screen fix. On the tree
> that superseded this one (`scratch_sim_v2`) sim demo_8 now places at **0.838**, against real's
> 0.899 — so the gap is ~0.06, not the 0.38 these rows imply. Quote the current figures from the
> upright-prior section above; these are kept only because the *reasoning* about rotation being
> inherited from §6.3 is still correct and still the thing to check first.

**Result**, IoU against the recorded mask across the task: 0.845 / 0.849 / 0.831 / 0.777 / 0.550
(the last is where the gripper occludes the bottle), silhouette centre within 10–13 px. Against
0.010 for the pooled Sim(3). Scaling alone scores 0.000 and placing alone 0.449 — both steps are
needed.

**Corroboration**: the corrected height makes a 0.20 m bottle imply 16.97 units/m, against the
navigation-derived 16.00 — two independent methods within 6%. **Measuring the physical bottle
would turn the object height from a solved quantity into a constant**, and is worth doing.

**The gauge frame must be pre-grasp.** Once the bottle is lifted, its mask's bottom edge is in
mid-air and the plane intersection is meaningless.

**Status**: the great majority of *sim* generation configs still point at the older anchor-era
object poses, so switching that default over remains a release task.

On real there are two configs and the difference is not cosmetic. `configs/real_scratch.yaml`
uses the anchor-free file and contains no hand-made input. `configs/real.yaml` still names a
hand-fitted object-pose file, and it has to: **no object reconstruction in that tree covers
demo_59's manipulation window at all.**

| object reconstruction | images | frame range | frames inside demo_59's carry [23207, 23364] |
|---|---|---|---|
| `nav122`, `nav122b` | 131 | 41133–41487 | **0** |
| `satvp2_cam`, `d46_crop` | 107 | 18477–18795 | **0** |
| `demo_20` | 17 | 44–273 | **0** |
| `demo_101` | 21 | 233–417 | **0** |

With zero reconstructed frames during the carry there is nothing for §6.4 to interpolate, so an
anchor-free trajectory is not derivable from those artefacts at any effort. The from-scratch run
fixes it by not pooling: four demos sharing the 400-frame §6.2.2 budget registered **12** frames
inside demo_59's carry, against a mean of 0.81 per demo when 400 frames were spread over 90.

---

## What the Sim(3) honestly cannot do on this capture

**Metric scale is not identifiable.** Three reconstructions of the *same* demo, differing only in
which frames were used, gave net object travel of 9.62 / 15.93 / 20.41 cm against a true
13.16 cm — a **2.47×** spread, while the shape of the trajectory was stable to 1.30×. The
magnitude is what is unknown.

A better scale estimate (recorded depth sensor ÷ reconstruction-frame *z*, median over thousands
of point–image pairs) tightens that spread to 1.16× and **still** leaves per-demo net travel at
0.38–5.42× the truth. **The residual is in the reconstruction, not the calibration** — more
scale work will not fix it.

Two root causes:

1. **Too few anchors during the carry.** The frame budget was spent navigation-dominant, giving
   a mean of 0.81 manipulation anchors per demo; 34 of 90 demos had none. With ≤1 anchor there is
   nothing to interpolate, so the "trajectory" is really placement plus a static hold.
2. **The camera barely moves during the carry, by design.** The base is parked, so there is
   little parallax to anchor scale to. Fixing (1) does not fix (2).

A smoothness check cannot catch this: a wrong scale is smoothly wrong.

---

## Reporting the object-pose numbers honestly

The headline position error of **1.46 ± 0.71 cm** is flattering, for three reasons a reviewer
will find:

1. it is the best 30 of 34 demos, and the selection uses the ground-truth error;
2. most frames are ones where the object is not moving and its position was supplied, so it
   largely measures placement rather than tracking;
3. only 34 of 54 demos produced a trajectory at all — survivorship.

The defensible versions: **1.81 ± 1.16 cm** over all 34, and **9.97 ± 6.59 cm** over the frames
where the object is actually in motion.

The raw rotation error of ~145° is **not** tracking error — it is a per-demo constant
frame-convention offset (measured 141.3° at frame 170 and still 141.3° at frame 220 of the same
demo). De-biased it is **4.01 ± 4.66°**, median 2.15°, n=30. *Which* convention causes the ~145°
has not been traced; state that caveat whenever the de-biased number is quoted.

---

## Scoring

Score the object at **`T_WO @ model_centroid`**, never at `T_WO`'s translation. The object
model's coordinate origin is 49 cm (sim) / 63 cm (real) from its own Gaussian centroid — an
arbitrary gauge point baked in when the model was fitted — so scoring the translation puts a
~50 cm lever on every rotation error.

Never score a whole-demo median. A demo that is static for 177 of 296 frames has a median that
*is* the static phase, where a "the object never moves" predictor scores 1.44 cm. Score by phase.
