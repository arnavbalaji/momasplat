# -*- coding: utf-8 -*-
"""Decide whether a trained scene splat is usable or opacity-collapsed.

Checkpoints are written every ``opacity_reset_interval`` steps, so one taken while
densification is still running lands just after an opacity reset, before the model regrows.
Its maximum alpha is a few percent and it renders black. Only checkpoints at or after
``densify_until_iter`` are usable, and the iteration number does not transfer between runs --
what matters is the position relative to the last reset, so this reads the stored parameters
rather than guessing from the filename.

Reads the opacity column of ``point_cloud.ply`` (~28 MB), not the ``.pth`` (~515 MB), and
renders nothing. See ``notes/reproduce.md`` for the measurements behind the cut.
"""
import os
import re
import glob

import numpy as np

# Healthy checkpoints measure alpha_max 0.9945-1.0000 and collapsed ones 0.0100-0.0237, so
# this cut sits an order of magnitude from either side.
DEAD_ALPHA_MAX = 0.10


def read_opacity_logits(ply_path: str) -> np.ndarray:
    """Read the opacity column of a gaussian-splat PLY.

    Args:
        ply_path: Path to a ``binary_little_endian`` PLY written by the splat trainer.

    Returns:
        One raw (pre-sigmoid) logit per gaussian.

    Raises:
        ValueError: The file is not a PLY this can parse, or has no opacity property.
    """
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


def health(ck_dir: str) -> dict:
    """Summarise one checkpoint's opacity.

    Args:
        ck_dir: A checkpoint directory holding ``point_cloud.ply``.

    Returns:
        Dict with the ply path, gaussian count, ``alpha_max``, ``alpha_mean``,
        ``frac_gt_half`` and a ``dead`` flag.

    Raises:
        ValueError: No readable PLY in the directory.
    """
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


def describe(ck_dir: str):
    """Judge a checkpoint for the generation pre-flight.

    Never raises. A checkpoint this cannot read must not block a run: the collapse is the
    thing being guarded against, and "unreadable" is a different problem that surfaces with
    its own errors downstream.

    Args:
        ck_dir: A checkpoint directory.

    Returns:
        ``(dead, message)``, or ``(False, None)`` when the checkpoint cannot be judged.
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
