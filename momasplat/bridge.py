"""Derive the odometry -> scene-COLMAP Sim(3) for one demo.

    bin/momasplat bridge --domain real --demo demo_59

★ THERE ARE TWO DIFFERENT Sim(3)s IN THIS PIPELINE AND THEY ARE EASY TO CONFUSE.

  1. OBJECT -> SCENE. Produced by `estimate_sim3_from_cameras.py` during
     `reconstruct --step object`, by matching cameras the object VGGT run and the scene COLMAP
     run have in common. This is the paper's 6.3 bridge. It is built and it works.

  2. ODOMETRY -> SCENE  (`sim3_json` in the domain config; the file with `R_SIM_TO_COLMAP`).
     This maps the ROBOT's own frame to the scene. `compute_centroids.py` uses its inverse to
     put the detected object centroid into the frame the sampler and the IK work in.
     ★ NO STAGE OF THE PIPELINE EVER PRODUCED THIS ONE. On the real capture it was a file
     hand-made in September, fitted on demo_20 and then used for demo_59 even though its own
     provenance says it must be per demo ("odometry resets each episode"). The result: the
     object centroid landed 5.19 m from where the object physically is, every candidate base
     pose was aimed ~112 deg away from the object, the reachability probe correctly rejected
     all of them, and no real novel viewpoint could be generated.

This module builds (2) from quantities that are already recorded, with no VGGT and nothing
hand-tuned:

    T_odom_cam  = T_odom_base(obs/base[k]) @ head_fk.t_base_xtion_optical(head_1, head_2, torso)
    T_colmap_cam = the scene COLMAP camera pose for a frame of THIS demo
    scale        = scene COLMAP units per metre

Composing p_colmap = T_colmap_cam @ (scale * inv(T_odom_cam) @ p_odom) gives

    R_SIM_TO_COLMAP = R_A @ R_B
    T_SIM_TO_COLMAP = scale * R_A @ t_B + t_A          with A = T_colmap_cam, B = inv(T_odom_cam)
    delta_scale     = scale

One registered camera is enough, because the rotation and translation are fully determined by a
single pose; only the SCALE needs more, and that comes from a navigation demo (below).

★ THE ONE THING YOU MUST SUPPLY: --offset, the LOCAL = GLOBAL - offset mapping for this demo.
  The scene COLMAP and the scene-pose npz index frames GLOBALLY (position in the merged video);
  `obs/base` and the per-demo PNGs index LOCALLY. There is no reliable way to derive the offset
  automatically on this capture, and three plausible rules were tried and REJECTED by measurement
  on 2026-10-19:
      demo_start - man_start_index      works for demo_59 (22821) and nowhere else; the JSON's
                                        field order is not even consistent between demos
      cumulative extracted frames       predicts 20123 for demo_59, true value 22821; the total
                                        extracted (37135) does not match the largest global
                                        index (42558), so globals are not a dense concatenation
      content hash of the merged frame  the merged frames are re-encoded through mp4, so they
                                        are not bit-identical to the per-demo PNGs
  To find it for a demo you have already generated, compare the `rendered_robot/<demo>/<pose>/`
  filenames (LOCAL) against the scene-pose npz's `frame_indices` (GLOBAL) -- that is how 22821
  was established for real demo_59. GETTING THIS WRONG IS SILENT: an offset that lands before
  the grasp made the result look twice as bad as it is.

★ SIM DOES NOT NEED THIS COMMAND -- **ONLY BECAUSE OF HOW THE LIVE SIM TREE WAS BUILT.**
  `configs/sim.yaml` points at `v20_processed/sim3.json`, the IDENTITY with delta_scale 1.0, and
  that is correct there: those scene poses are FK cameras already expressed in the simulator's
  own metric world frame, so odometry and scene ARE the same frame. The bridge then looked like a
  real-capture problem, which is part of why it went missing for so long: every sim run exercised
  a code path where it could not be wrong.
  ★★ CORRECTED 2026-10-21 BY RECONSTRUCTING SIM FROM SCRATCH. A from-scratch run poses the scene
    with COLMAP, so the scene frame is arbitrary in gauge AND scale -- exactly like the real one --
    and sim needs this bridge too. `configs/sim_scratch.yaml` therefore sets metric_cam: true and
    names a sim3 built by this command. The identity was a property of the ARTEFACTS, not of the
    domain. Do not read "sim is metric" as a fact about sim.

★★★★★ DO NOT "IMPROVE" THIS BY FITTING THE Sim(3) OVER A NAVIGATION DEMO'S CAMERA CENTRES.
  It is the obvious upgrade -- one registered camera versus a hundred -- and it is WRONG, measured
  2026-10-21 on the from-scratch sim reconstruction:
      Umeyama over demo_200's 118 registered nav cameras   scale 8.078 u/m, residual 7.3 cm
      Umeyama over demo_201's 132 registered nav cameras   scale 7.775 u/m, residual 7.3 cm
      the two fits differ by a 154.67 deg ROTATION and 2.58 m of translation
      ...and EACH ONE reproduces the OTHER demo's cameras to 8.4-9.8 cm
  A drive is nearly a straight line, so the camera centres are near-collinear (singular values
  36.05 / 5.86 / 1.48) and rotation about the drive axis is unconstrained. This file's own rule
  predicted all of it, including that "a held-out test does NOT catch it because the held-out
  cameras lie on the same line" -- the second nav clip drives down the same corridor.
  ★ Constraining the rotation with the cameras' ORIENTATIONS does not rescue it either: a
    two-sided fit (R_A and a constant camera-axis correction, which comes out at 87.09 deg,
    i.e. an optical-vs-ROS axis permutation) only brings the per-frame rotation residual from
    24.1 deg to 14.1 deg. ONE camera's full pose determines the rotation exactly; a hundred
    centres do not. That is why this module takes a single registered camera and gets the scale
    separately, and it is the right design.

★ CAVEAT, STATED UP FRONT: the scene scale is not a single number on the REAL capture. Measured
  from two nav demos of the same scene it is 8.67 and 11.31 units/m -- a 30% disagreement.
  Everything this module produces on real inherits that uncertainty. See docs/KNOWN_ISSUES.md.
  ★ AND IT IS THE CAPTURE, NOT THE METHOD. The same measurement on the from-scratch SIM
    reconstruction gives 8.08 and 7.78 units/m from its two nav clips -- a 3.7% disagreement, on
    data where the robot's own camera position is recorded and agrees with head_fk to 3.2 cm. So
    quote a range on real because that capture earns one, not because the estimator is weak.
"""
from __future__ import annotations
import json
import os

import numpy as np


def _T_odom_base(base_row) -> np.ndarray:
    x, y, yaw = (float(base_row[0]), float(base_row[1]), float(base_row[2]))
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = [x, y, 0.0]
    return T


def scene_scale_from_nav(colmap_model: str, h5_path: str, lo_global: int, offset: int,
                         head_fk) -> float | None:
    """COLMAP units per metre, from a nav demo's camera motion against its own odometry.

    Non-circular: it compares the SfM camera centres with the camera position the robot's own
    joint angles imply, and uses pairwise distances so no rotation needs to be fitted.
    """
    import h5py
    import pycolmap
    from itertools import combinations
    rec = pycolmap.Reconstruction(colmap_model)
    cams = {}
    for im in rec.images.values():
        T = np.eye(4)
        T[:3, :3] = im.cam_from_world.rotation.matrix()
        T[:3, 3] = im.cam_from_world.translation
        cams[int(os.path.splitext(im.name)[0])] = np.linalg.inv(T)[:3, 3]
    with h5py.File(h5_path, "r") as f:
        if "base" not in f["obs"]:
            return None     # some demos have no obs/base at all
        base = np.asarray(f["obs"]["base"])
        hj = np.asarray(f["obs"]["head_joints"])
        torso = np.asarray(f["obs"]["torso"])
    pts_c, pts_h = [], []
    for g, cc in cams.items():
        loc = g - offset
        if not (0 <= loc < base.shape[0]):
            continue
        T = _T_odom_base(base[loc]) @ head_fk(float(hj[loc][0]), float(hj[loc][1]),
                                              float(torso[loc]))
        pts_c.append(cc); pts_h.append(T[:3, 3])
    if len(pts_c) < 10:
        return None
    P, H = np.array(pts_c), np.array(pts_h)
    r = [np.linalg.norm(P[i] - P[j]) / np.linalg.norm(H[i] - H[j])
         for i, j in combinations(range(len(P)), 2)
         if np.linalg.norm(H[i] - H[j]) > 0.05]
    return float(np.median(r)) if r else None


def build(camtoworld: np.ndarray, base_row, head_1: float, head_2: float, torso: float,
          scale: float, head_fk) -> dict:
    """Return the odometry -> COLMAP Sim(3) in the format sim3_io.Sim3 reads."""
    A = np.asarray(camtoworld, dtype=np.float64)          # cam -> colmap, COLMAP units
    B = np.linalg.inv(_T_odom_base(base_row) @ head_fk(head_1, head_2, torso))  # odom -> cam, m
    R = A[:3, :3] @ B[:3, :3]
    t = scale * (A[:3, :3] @ B[:3, 3]) + A[:3, 3]
    return {
        "R_SIM_TO_COLMAP": R.tolist(),
        "T_SIM_TO_COLMAP": t.tolist(),
        "delta_scale": float(scale),
        "_provenance": ("derived by momasplat bridge from one registered scene camera + "
                        "head_fk proprioception; scale from a nav demo's camera motion. "
                        "PER DEMO: odometry resets each episode."),
    }


def verify(sim3: dict, centroid_world, eef_world) -> float:
    """Distance from the back-projected centroid to the arm's eef, in metres.

    This is the honest check: the object should be where the hand is when it is being held.
    It uses arm_fk's EEF, not `obs/left` -- measured, those differ by 0.216 m, which is
    TOOL_TO_EEF_TRANSLATION exactly, because `obs/left` is the TOOL frame.
    """
    R = np.asarray(sim3["R_SIM_TO_COLMAP"]); T = np.asarray(sim3["T_SIM_TO_COLMAP"])
    s = float(sim3["delta_scale"])
    p_sim = R.T @ (np.asarray(centroid_world) - T) / s
    return float(np.linalg.norm(p_sim - np.asarray(eef_world)))
