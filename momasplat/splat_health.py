# -*- coding: utf-8 -*-
"""Is a trained scene splat usable, or is it opacity-collapsed?

WHY THIS EXISTS (2026-10-26; measured across the whole box 2026-11-09). A full-capture run
completed, PASSED EVERY GATE, and produced unusable video -- the scene rendered BLACK. The
cause is a schedule collision, not a training failure:

    opacity_reset_interval: 5000     densify_until_iter: 35000     iterations: 50000

and nerfbaselines writes a checkpoint every 5000 steps, so every checkpoint taken WHILE
densification is still running lands just after an opacity reset, before the model regrows.
Opacity resets stop when densification stops, so the first healthy checkpoint is the first one
at or after `densify_until_iter`.

MEASURED over all 77 scene checkpoints on this box -- 45 of them (58%) are collapsed, and the
boundary is identical in every tree this pipeline built:

    runs/scratch_real      5000..30000 DEAD      35000,40000,45000,50000 ok
    runs/scratch_sim       5000..30000 DEAD      35000,40000,45000,50000 ok
    runs/scratch_sim_full  5000..30000 DEAD      35000,40000,45000,50000 ok
    runs/scratch_sim_v2    5000..30000 DEAD      35000,40000,45000,50000 ok
    real_bottle_pipeline   5000..30000 DEAD      35000,40000,45000,50000 ok
    nave_scene_splat       -- none --            5000,10000,15000 ok   <- DIFFERENT SCHEDULE

★ The cut is 35000 = `densify_until_iter`, NOT 40000 as an earlier note in CLAUDE.md said.
★ And the ITERATION NUMBER DOES NOT TRANSFER BETWEEN RUNS. `nave_scene_splat` is healthy at
  5000 because it was trained on another schedule. What transfers is the position relative to
  the last opacity reset, which is why this reads the stored parameters instead of guessing
  from the filename.

A splat problem shows in the STORED PARAMETERS long before anything is rendered, which is what
makes this cheap and non-circular: it reads `point_cloud.ply` (~28 MB) rather than the `.pth`
(~515 MB), and only the opacity column of it.
"""
import os
import re
import glob

import numpy as np

# Calibrated 2026-11-09 on this box: healthy checkpoints measure alpha_max 0.9945-1.0000,
# collapsed ones 0.0100-0.0237. The detector therefore discriminates by a factor of ~100, and
# this cut sits an order of magnitude from both sides.
DEAD_ALPHA_MAX = 0.10


def read_opacity_logits(ply_path):
    """The opacity column of a gaussian-splat PLY, as raw (pre-sigmoid) logits."""
    with open(ply_path, "rb") as f:
        head = b""
        while b"end_header" not in head:
            chunk = f.read(4096)
            if not chunk:
                raise ValueError("no end_header -- not a PLY?")
            head += chunk
            if len(head) > (1 << 20):
                raise ValueError("PLY header unreasonably long")
        end = head.index(b"end_header")
        hdr = head[:end].decode("ascii", "replace")
        offset = end + len(b"end_header\n")

    m = re.search(r"element vertex (\d+)", hdr)
    if not m:
        raise ValueError("no vertex count in PLY header")
    if "binary_little_endian" not in hdr:
        raise ValueError("only binary_little_endian PLY is handled")
    n = int(m.group(1))
    props = re.findall(r"property float (\S+)", hdr)
    if "opacity" not in props:
        raise ValueError("PLY has no opacity property")

    col, ncol = props.index("opacity"), len(props)
    a = np.fromfile(ply_path, dtype="<f4", offset=offset, count=n * ncol)
    if a.size != n * ncol:
        raise ValueError("short read: %d of %d floats" % (a.size, n * ncol))
    return a.reshape(n, ncol)[:, col]


def health(ck_dir):
    """Alpha statistics for one checkpoint directory. Raises on an unreadable checkpoint."""
    ply = os.path.join(ck_dir, "point_cloud.ply")
    if not os.path.isfile(ply):
        cand = sorted(glob.glob(os.path.join(ck_dir, "*.ply")))
        if not cand:
            raise ValueError("no .ply in checkpoint")
        ply = cand[0]
    logit = read_opacity_logits(ply)
    alpha = 1.0 / (1.0 + np.exp(-logit.astype(np.float64)))
    return {
        "ply": ply,
        "n": int(alpha.size),
        "alpha_max": float(alpha.max()),
        "alpha_mean": float(alpha.mean()),
        "frac_gt_half": float((alpha > 0.5).mean()),
        "dead": bool(alpha.max() < DEAD_ALPHA_MAX),
    }


def describe(ck_dir):
    """(dead, message) for a checkpoint, or (False, None) when it cannot be judged.

    Never raises: a checkpoint this cannot read must not block a run, because the collapse is
    the thing being guarded against and "unreadable" is a different problem with its own
    errors downstream.
    """
    try:
        h = health(ck_dir)
    except Exception:
        return False, None
    if h["dead"]:
        return True, ("scene splat is OPACITY-COLLAPSED: max alpha %.4f over %d gaussians "
                      "(healthy is ~1.0). It will render BLACK."
                      % (h["alpha_max"], h["n"]))
    return False, ("scene splat ok: max alpha %.4f, mean %.4f, %.0f%% above 0.5, %d gaussians"
                   % (h["alpha_max"], h["alpha_mean"], 100.0 * h["frac_gt_half"], h["n"]))
