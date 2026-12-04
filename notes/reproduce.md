# Reproducing a from-scratch tree

This is the path from raw `demo_*.h5` to a generated demo on **your own** capture, with the
number to read at every stage. Nothing here is optional: each gate below is one that has, at
some point, silently passed a broken result in this project, and the calibration beside it is
measured on this repository's own trees.

> **Read the gate, not the exit code.** Every stage in this pipeline reports its own quality and
> several of them exit 0 on output that cannot be used. The three defects that cost the most
> time — a wrong COLMAP camera, a wrong scene vertical, and a pose composed against the wrong
> camera — were all invisible in exit codes and all obvious in the number the stage prints.

---

## 0. Stage the capture

Reconstruction reads a directory of symlinked h5 files plus a `metadata.json` naming which are
navigation and which are manipulation. `configs/recon_scratch_sim_v2.yaml` and its
`runs/scratch_sim_v2/raw/` are a worked example.

**Stage manipulation demos across viewpoints, not several from one.** This is the single
highest-leverage choice in the whole pipeline and it is easy to get wrong:

| staging | object cameras | view angle | result |
|---|---|---|---|
| 2 demos at the **same** parked position | 70 | 22.0° | diffuse model, renders as a halo |
| 10 demos across **3** parked positions | 255 | 22.5° | compact model |

The base is parked through manipulation, so `iou_stationary` caps each demo at ~13–25 usable
object frames — consecutive frames are genuine near-duplicates at IoU 0.97–1.00. **Object frames
scale with the number of demos; angular baseline scales with the number of distinct viewpoints
those demos sit at.** You cannot buy either by adding frames from one demo. Three parked
viewpoints orbit an object better than one driving approach does.

Check where your demos actually are before trusting a label — on this capture two demos labelled
different viewpoints were at the identical camera position, and two trees carried *disagreeing*
viewpoint maps for the same demo names. `obs/cam_pose` settles it in one read.

**Stage nav clips too.** They are not optional: the object stage needs them for metric scale
(paper §6.2.2), and the nav drive is what makes `scene-up` work at all (step 3).

---

## 1–3. Frames, masks, tracking

```bash
momasplat reconstruct --domain <your_config> --step prep
momasplat reconstruct --domain <your_config> --step segment   # stops for the mask check
momasplat reconstruct --domain <your_config> --step track
```

**Gate: look at the masks.** `--step segment` deliberately stops and tells you where. SAM-2 and
everything after it inherit these masks; a bad mask here is unrecoverable later. Each mask should
be one connected component on the object alone — not the gripper, not a similarly coloured
distractor.

**Gate: colour.** If your frames come out with red and blue exchanged, every learned stage
downstream is out of distribution and the swap gets baked into the splat. Sim h5 here is RGB and
real h5 is BGR; `source_bgr` is per-domain for that reason. Check one extracted PNG against the
h5 by channel mean, not by eye.

---

## 4. Scene reconstruction

```bash
momasplat reconstruct --domain <your_config> --step scene --gpu 0   # detached; hours
```

**The camera comes from your config's `intrinsics` block, or failing that your tree's
`intrinsics.json`.** This matters more than it sounds: the shipped script once carried a
hardcoded fallback focal belonging to a *different robot*, and every sim scene built through the
CLI ran 3.1% off. Changing only that number was worth **+4.2 dB** of scene PSNR and cut splat
training from 23.8 h to 7.4 h — a wrong focal makes the optimiser fight inconsistent geometry.

**Gate: read the camera back out of the model** and compare it with your intrinsics.

```bash
python -c "import pycolmap,sys; r=pycolmap.Reconstruction(sys.argv[1]); \
print([c.params for c in r.cameras.values()])" <tree>/scene_colmap/colmap/sparse/0
```

**Gate: median reprojection error.** Here, 0.75 px is a healthy tree and 1.10 px was the tree
with the wrong camera. With a wrong focal the same scene fragments into *more* points surviving
in *fewer* views (99905 points / 25.8 mean track length, against 76572 / 36.3 once fixed),
because a point seen from two distances does not reproject consistently and the mapper creates
two points instead of merging them.

**Gate: the splat's own opacity.** `opacity_reset_interval` is 5000 and checkpoints are written
every 5000 steps, so **every checkpoint before `densify_until_iter` is captured immediately after
an opacity reset and renders black** — max alpha 0.02 across 72k Gaussians, measured. Train to the
end. `scripts/check_splat_health.py` reads the stored opacities with no GPU; generation also
refuses a collapsed checkpoint in its pre-flight.

> COLMAP writes one directory per model it finds, numbered in **discovery order, not quality**.
> `sparse/0` is routinely a degenerate fragment — on one tree it held 7 images and 0 points while
> `sparse/1` held the real 2223-image reconstruction. The scene step promotes the best model; if
> you build one by hand, pick by registered image count.

---

## 5. The scene vertical — **do not skip this**

A new scene COLMAP is a **new arbitrary gauge**. `scene_up`, `scene_units_per_metre` and the §6.3
object→scene Sim(3) are all expressed in it, so re-running the scene step makes the values in an
existing config stale *even though nothing visible changes*.

```bash
momasplat scene-up --domain <your_config>
```

It derives both values from the **nav** camera centres: the base drives on a floor, so those
centres are coplanar and the smallest right-singular direction is the scene vertical. Positions
only, so no quaternion convention enters.

**`scene_up` is the most dangerous value in a generation config**, because a reader derives their
own and nothing downstream can tell them it is wrong. On one tree here a vertical that was 71.6°
off held the object placement at **IoU 0.395** while every stage reported success; the corrected
vector took the same tree to **0.761** with no code change at all.

**The command refuses rather than guessing.** It checks that the camera cloud is actually planar
first, because a wrong focal bends a floor-driving robot's path out of plane and then the
estimator is simply invalid:

| model | 3rd/1st singular value | out-of-plane rms | estimator error |
|---|---|---|---|
| wrong COLMAP camera | 0.1913 | 0.6422 u | **73° — and it reproduced the known-bad value** |
| camera corrected | 0.0217 | 0.0767 u | 0.1° |
| reference tree | 0.0216 | 0.0723 u | — |

If it refuses, fix your camera; do not paste a vector derived from a non-planar cloud.

**It works on simulator captures, not yet on the real robot, and it says so rather than
guessing.** It needs the camera's own recorded pose (`obs/cam_pose`), which a simulator writes
directly and the real capture does not — there the camera comes from forward kinematics over
`obs/base` and `obs/head_joints`. The frame-block mapping it uses to pick out nav frames is also
measured on sim: `rng[3] - frame_count` reproduces sim's offsets exactly and misses one real
tree's by 39 frames, because the merged frames are padded differently per capture. On a real
capture, derive the vertical by the image check below and confirm it with the angle
`object-poses` prints. Do **not** guess the mapping to get past the refusal.

**The sign is deliberately unresolved.** The placement resolves it itself from the image — the
direction that moves the projected object top *up* the frame — so `configs/real.yaml`
legitimately carries a down-pointing vector. Do not "correct" it.

**Then validate it non-circularly**, which `object-poses` does for you on every run: it prints the
angle between `scene_up` and the direction the **recorded** object stands in the image, and warns
past 30°. Calibrated on known-good *and* known-bad: 0.1–3.6° on the three trees that place well,
**57.0°** on the value that produced IoU 0.392.

Three other estimators were tried and all three failed this calibration — full-pose composition
from `obs/cam_pose` (20.3° off), the point cloud's dominant plane by RANSAC (51° off; it finds
*walls*, because the table is textureless), and the nav-centres fit pooled with manipulation
frames (73° off — a different place and a different torso height tilt the plane). They are
recorded so nobody re-runs them.

---

## 6. Object reconstruction

```bash
momasplat reconstruct --domain <your_config> --step object
```

Paper §6.2.4 step 1 unprojects predicted **depth** into 3D points. `use_depth_maps: true` in
`configs/recon_base.yaml` is what selects that; without it the code takes the other branch and
uses VGGT's raw world-point head — the noisier of its two 3D heads, and not what the paper
describes. **Verify the flag took rather than that you set it:** grep the stage log for
`Using depth points for unprojection`.

**Gate: the §6.3 bridge's shared cameras.** The fit needs cameras the object BA and the scene
COLMAP both registered, and it needs ≥4. `nav_from_man_approach: true` supplies them from each
manipulation demo's own driving approach — a moving camera watching a static object in the *same*
episode, already posed by the scene model.

> **The scene and object stages contend for those same frames, for opposite reasons.** Dropping
> 369 near-duplicate approach frames was worth +0.7 dB on the splat and left the bridge with
> 1 usable shared camera instead of 16 — no placement at all. If you hit this, register those
> frames in the COLMAP and exclude them from the *splat's* training list; they are separate
> consumers of one model and only the splat is hurt by near-duplicates.

**Do not try to start this stage before the scene COLMAP finishes**, even though its first half
(VGGT + bundle adjustment) looks independent of the scene. It is not: `filter_frames.py` is given
`--scene_colmap_model` only when that model exists, and without it the nav frames skip scene-pose
validation entirely. You get a *different frame selection*, silently — and the frames it stops
validating are exactly the ones the §6.3 bridge needs. The stage supports `skip: "sim3,gsplat"`,
which is for resuming, not for racing the scene step.

**Do not judge the bridge by its own residual.** A fit here reported 31/31 RANSAC inliers and
0.093 m mean camera-centre error while its object placement was 100–300 px out. The quantity that
propagates is the placement IoU in the next step.

---

## 7. Point generation at the tree, then place the object

`reconstruct` takes a reconstruction config; everything from here takes a **generation**
config, selected by `--domain sim|real` plus `--variant`. One command writes that config from
the reconstruction one:

```bash
momasplat new-variant --recon <your_config> --demo demo_8       # -> configs/<name>.yaml
```

It resolves every tree-specific path, checks each is on disk, derives the scene vertical and
scale where it can, and picks a scene checkpoint that is not opacity-collapsed. Read its
warnings: an inherited `scene_units_per_metre` belongs to a *different* reconstruction, and
every COLMAP model has its own arbitrary gauge.

```bash
momasplat bridge       --domain sim --variant <name> --demo demo_8 --offset <N> --scale <u/m>
momasplat object-poses --domain sim --variant <name> --demo demo_8
```

`--domain` is `sim` or `real` and nothing else; your own tree is the `--variant`.

`--offset` converts a global frame index to a demo-local one and **a wrong value is silent**.
Measure it, do not derive it: for a manipulation demo it is `rng[2] - man_start_index`, and the
check costs two image reads — compare `shared_frames_merged/<global>.png` against
`il_frames_padded/<demo>/rgb/<local>.png`. Three plausible derivations were tried and all three
were wrong on at least one tree.

`object-poses` prints four things worth reading, in this order:

1. **the `scene_up` image check** (step 5) — fix this before looking at anything else;
2. **the placement IoU against the recorded mask**, with an overlay written beside the
   checkpoint: recorded mask in green, placed model in red, outlines only. 0.82–0.91 is what the
   trees here reach. **Look at the overlay** — an IoU cannot tell you the model is a spray of
   disconnected blobs, and the overlay shows it at a glance;
3. **whether the placement slide ran to the edge of its search box**, which means the
   support-plane base position is wrong independently of everything else;
4. **whether the camera it composed against differs from the camera generation will render
   from.** A pose stored relative to a camera is only as good as the agreement about *which*
   camera. Two stages here independently chose a camera "for frame g" and chose differently; the
   placement scored 0.761 and the render scored **0.12**, with the bottle 130 px off, because a
   6° head turn at manipulation start sits between the two. Nearly the same *place* says nothing
   — ask how far apart they *point*.

**Before calling an IoU bad, compute what the shape mismatch alone allows.** Split the silhouette
error along the object's own axes instead of quoting area: a silhouette 1.00 × 1.20 that is
perfectly centred scores 1/1.20 = 0.83, so 0.70 against that ceiling is a placement residual, not
a failure. Quoting area ratio hides this; quoting length and width separately names the defective
stage in one line. On this capture a flat height ratio with a constant width ratio proved the
depth law was right at every frame and the complaint ("the trajectory looks worse") was a
constant shape error present in frame 1.

```bash
python scripts/check_object_poses.py <domain> <variant> <demo>
```

scores the trajectory **the way the compositor consumes it**, against the recorded masks, over
the whole episode. The gauge-frame IoU is a *fit statistic* — it is computed in the frame the fit
was solved in. If this checker and the render disagree, suspect a diffuse model and look at the
overlay: it scores a dilated sparse point set against a filled mask, so a halo inflates the
intersection without filling the union.

---

## 8. Generate, check, export

```bash
momasplat generate --domain sim --variant <name> --demo demo_8 --samples 4 --gpu 0
momasplat verify   --run <run_name>
momasplat video    --run <run_name>
```

**A novel pose passes only if all three gates hold, and then only if it survives being looked
at.** Each one alone has passed visibly broken output here:

| gate | pass | why the others miss it |
|---|---|---|
| robot coverage | ≤ 1.4× the origin's | above that every metric goes degenerate — the arm fills the frame, so *every* point is near the robot and the gap cannot fail |
| gap | within ~3× the origin's | clean passes measure 0.2–0.6 px, failures 20–190 |
| signed vertical | ≥ −12 px | negative means the gripper floats *above* the object; the gap is blind to it, measuring only one component |

Calibrate the bands **on your own origin pose**, which is known good by construction because at
dx=dy=dyaw=0 the generated demo should reproduce the recording. The *sign* of the vertical offset
transfers between captures; the magnitudes do not — one tree's origin read −0.2 against another's
good band of +4…+23.

**Expect roughly 1 in 3 novel poses to be usable.** Six attempts to predict *which* from the
pose geometry are dead (|dxy|, |dx|, yaw sign, yaw magnitude, dy sign, and a "~6° of yaw"
envelope). Sampling more poses and scoring them is cheaper and more reliable than predicting.

**The decisive test needs no ground truth: compare the origin pose against the recording.** Trees
here reach mean |diff| 14.4–15.8 on the whole frame. If the scene reproduces and the arm does
not, the arm layer is the one at fault — overlay the rendered robot mask on the real frame,
*outlines only*, because a filled overlay hides the thing it is drawn to show.

---

## The two rules that outrank every number above

**Look at the output before saying it is fixed.** A fit here improved mask overlap 0.36 → 0.67
and shipped; the object was sliding sideways instead of falling. A median over frames where the
object is visible cannot see an object that has left the frame — one such median read a healthy
1.52 cm while the object was being flung five metres.

**When a fit's own score and an independent measurement disagree, the fit is lying.** A fit
reported IoU 0.62; rendering it and measuring gave 0.008, because it applied its offset in the
object's local frame while the pipeline applied it in world. Verify every fit by re-measuring the
rendered result.

And when a new gate is proposed, **calibrate it on a known-good and a known-bad case from the
same run before trusting it** — one of each, every time. A score that improves as the output gets
worse is degenerate, not insightful, and that inverted ranking has turned up seven times here.
