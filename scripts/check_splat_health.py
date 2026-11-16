# -*- coding: utf-8 -*-
"""Is a trained scene splat actually usable, or is it opacity-collapsed?

WHY THIS EXISTS (2026-10-26, fixed 2026-11-09). A full-capture run completed, PASSED EVERY
GATE, and produced unusable video: the scene rendered BLACK. The cause is a schedule
collision, not a training failure --

    opacity_reset_interval: 5000      iterations: 50000

and nerfbaselines writes a checkpoint every 5000 steps. So every checkpoint from 5000 to
densify_until_iter is captured IMMEDIATELY AFTER an opacity reset, before the model regrows.
A splat whose MAXIMUM alpha is 2% renders black, and nothing downstream noticed: `verify`
measures the distance from the rendered object to the nearest robot pixel, so it is blind to
appearance entirely.

A splat problem shows in the STORED PARAMETERS long before you render anything, which is what
makes this check cheap and non-circular. It reads `point_cloud.ply` (~28 MB) rather than the
`.pth` (~515 MB), and only the opacity column of it.

Usage:
    python scripts/check_splat_health.py <checkpoint-dir> [more ...]
    python scripts/check_splat_health.py --scan <root>      # every checkpoint-* beneath root
"""
import os
import re
import sys
import glob

import numpy as np

# Calibrated 2026-11-09 against every scene checkpoint on this box -- see the table the
# --scan mode prints. Healthy splats sit at alpha_max ~1.0; collapsed ones at ~0.02.
DEAD_ALPHA_MAX = 0.10


def _read_opacity(ply_path):
    """The opacity column of a gaussian-splat PLY, as raw logits."""
    with open(ply_path, "rb") as f:
        head = b""
        while b"end_header" not in head:
            chunk = f.read(4096)
            if not chunk:
                raise ValueError("no end_header -- not a PLY?")
            head += chunk
            if len(head) > 1 << 20:
                raise ValueError("header too long")
        end = head.index(b"end_header")
        hdr = head[:end].decode("ascii", "replace")
        offset = end + len(b"end_header\n")

    m = re.search(r"element vertex (\d+)", hdr)
    if not m:
        raise ValueError("no vertex count")
    n = int(m.group(1))
    props = re.findall(r"property float (\S+)", hdr)
    if "opacity" not in props:
        raise ValueError("no opacity property")
    if "binary_little_endian" not in hdr:
        raise ValueError("only binary_little_endian is handled")

    col, ncol = props.index("opacity"), len(props)
    a = np.fromfile(ply_path, dtype="<f4", offset=offset, count=n * ncol)
    if a.size != n * ncol:
        raise ValueError("short read: %d of %d floats" % (a.size, n * ncol))
    return a.reshape(n, ncol)[:, col]


def health(ck_dir):
    """-> dict of alpha statistics for one checkpoint directory."""
    ply = os.path.join(ck_dir, "point_cloud.ply")
    if not os.path.isfile(ply):
        cand = glob.glob(os.path.join(ck_dir, "*.ply"))
        if not cand:
            return {"error": "no .ply in checkpoint"}
        ply = cand[0]
    logit = _read_opacity(ply)
    alpha = 1.0 / (1.0 + np.exp(-logit.astype(np.float64)))
    return {
        "n": int(alpha.size),
        "alpha_max": float(alpha.max()),
        "alpha_mean": float(alpha.mean()),
        "frac_gt_half": float((alpha > 0.5).mean()),
        "dead": bool(alpha.max() < DEAD_ALPHA_MAX),
    }


def _iter_of(p):
    m = re.search(r"checkpoint-(\d+)", os.path.basename(p.rstrip("/")))
    return int(m.group(1)) if m else -1


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "--scan":
        root = argv[1] if len(argv) > 1 else "."
        cks = [d for d in glob.glob(os.path.join(root, "**", "checkpoint-*"), recursive=True)
               if os.path.isdir(d)]
        cks.sort(key=lambda d: (os.path.dirname(d), _iter_of(d)))
    else:
        cks = argv

    print("%-72s %9s %9s %9s %10s  %s"
          % ("checkpoint", "gaussians", "alpha_max", "alpha_avg", "frac>0.5", "verdict"))
    print("-" * 120)
    dead = 0
    for d in cks:
        try:
            h = health(d)
        except Exception as exc:
            print("%-72s  ERROR %s" % (d, exc))
            continue
        if "error" in h:
            print("%-72s  %s" % (d, h["error"]))
            continue
        verdict = "DEAD -- renders black" if h["dead"] else "ok"
        dead += int(h["dead"])
        print("%-72s %9d %9.4f %9.4f %9.1f%%  %s"
              % (d, h["n"], h["alpha_max"], h["alpha_mean"],
                 100.0 * h["frac_gt_half"], verdict))
    if dead:
        print("\n%d of %d checkpoints are opacity-collapsed and would render BLACK."
              % (dead, len(cks)))
        print("Do NOT point a generation config at one. Use a checkpoint whose alpha_max is ~1.")
    return 1 if dead else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
