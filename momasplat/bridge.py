"""Fit the odometry-to-scene Sim(3) for one demo.

This pipeline has two Sim(3) transforms and they are easy to confuse:

  1. object -> scene, produced by `estimate_sim3_from_cameras.py` during
     `reconstruct --step object`, from cameras the object VGGT run and the scene COLMAP run
     have in common. This is the paper's 6.3 bridge.

  2. odometry -> scene, the `sim3_json` key in a domain config -- the file holding
     `R_SIM_TO_COLMAP`. It maps the robot's own frame to the scene so `compute_centroids` can
     put the detected object centroid into the frame the sampler and the IK work in.

This module builds (2), which no reconstruction stage produces. Without it the object centroid
can land metres from the object, aiming every candidate base pose away from it so that the
reachability probe correctly rejects them all.

The fit uses one registered scene camera plus head-FK proprioception, per demo. Do not replace
it with a Umeyama fit over a navigation demo's camera centres: a drive is nearly a straight
line, so rotation about the drive axis is unconstrained, and a held-out clip driving down the
same corridor cannot detect the error. Two such fits on the same scene differed by 155 degrees
of rotation while each reproduced the other's cameras to under 10 cm. One camera's full pose
determines the rotation exactly; a hundred centres do not.

`--offset` must be supplied: it is the LOCAL = GLOBAL - offset mapping for this demo. The scene
COLMAP and the scene-pose npz index frames globally, by position in the merged video, while
`obs/base` and the per-demo PNGs index locally. No rule derives it reliably on this capture --
find it by matching `rendered_robot/<demo>/<pose>/` filenames against the npz's `frame_indices`.
A wrong offset is silent.

Sim needs this command too whenever its scene is reconstructed with COLMAP. The live sim tree
gets away with an identity transform only because its scene poses are FK cameras already in the
simulator's metric world frame; that is a property of those artefacts, not of the domain.

The scene scale is not a single number on every capture -- two navigation demos of the same real
scene gave 8.67 and 11.31 units/m. Everything produced here inherits that uncertainty; see
docs/troubleshooting.md.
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
    return float(np.linalg.norm(to_sim(sim3, centroid_world) - np.asarray(eef_world)))


def to_sim(sim3: dict, centroid_world):
    """Back-project a scene-frame point into the robot's odometry frame.

    Args:
        sim3: The odometry-to-scene transform.
        centroid_world: A point in the scene (COLMAP) frame.

    Returns:
        The same point in odometry metres.
    """
    R = np.asarray(sim3["R_SIM_TO_COLMAP"]); T = np.asarray(sim3["T_SIM_TO_COLMAP"])
    s = float(sim3["delta_scale"])
    return R.T @ (np.asarray(centroid_world) - T) / s
