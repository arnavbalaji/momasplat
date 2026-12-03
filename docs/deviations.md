# Differences from the paper

The paper is the specification. Where this code disagrees with it, that is a deviation, and it
belongs in anything that quotes numbers from this pipeline. There are four, and two of them are
load-bearing — the results depend on them.

| § | Deviation | Why it is here |
|---|---|---|
| 6.2.2 | **Frame selection uses `iou_threshold: 0.5`**; the paper says 0.8 | A tuning choice, not a necessity. Set `iou_threshold: 0.8` in your recon config to run the paper value. |
| 6.2 | **`center_crop: true`** — centre cropping is not in the paper at all | Functionally necessary on real data, not cosmetic: uncropped, the masked object is 2.5% of a 1920×1080 frame, VGGT downsamples to ~518 px, and ~60×60 px of object leaves keypoints on white background that the pipeline's own filter discards — **19 of 400 frames registered, 0 navigation frames**. Cropping to 1080² gives ~109×109 px. |
| 6.3 | **Placement by support surface**, not the §6.3 Sim(3) as written | On a capture whose base is *parked* during manipulation there is no parallax to triangulate, and the Sim(3) placement lands the object 503 px off and 1.26–1.36× too small — **mask IoU 0.010** — while reporting 31/31 RANSAC inliers. The support-plane placement scores **0.874** on the same demo. Step 5 of it is placement *by mask*, which is what §6.3 is; the single-view-plus-plane form is what a parked base forces. |
| 6.3 | **An upright prior** on the object's long axis | A bottle stands on a surface. On sim it moves placement IoU 0.194 → 0.468; on real it is a **no-op** — it selects the identity rotation and the score is unchanged. |

Two further items that used to be listed here are **not deviations any more**, and are recorded
because a disclosure that overstates the divergence is its own kind of wrong:

- **The gripper anchor is retired.** Nothing in this release reads `obs/left`. The submitted
  paper's simulation results did use it, so this is the one most likely to be misremembered.
- **The anisotropic Sim(3) scale** (`k_long`, `k_rad`) appears nowhere in the release. The fitted
  Sim(3) is uniform, as the paper specifies.

Scene camera poses come from SfM, as §6.1.1 specifies, on **every from-scratch run** — which is
the path these docs describe. Only the pre-existing live sim tree still uses FK proprioception,
because its scene model contains navigation frames only and has no COLMAP pose inside any
manipulation window to emit.

`notes/deviations.md` carries the measurements behind each row.
