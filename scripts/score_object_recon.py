#!/usr/bin/env python3
"""Score an object reconstruction, so two VGGT backends can be compared on the same frames.

    conda activate momasplat_gen
    python scripts/score_object_recon.py --model runs/scratch_real/processed/filtered_obj_0_all_0.5/sparse_ba
    python scripts/score_object_recon.py --model <new>/sparse_ba --baseline <old>/sparse_ba

INPUTS   a COLMAP sparse model directory (cameras/images/points3D .bin or .txt). That is the
         whole contract the VGGT component has to meet -- see docs/VGGT_PLUGIN.md.

OUTPUTS  numbers on stdout. Nothing is written and nothing is modified.

LOOK AT  the view-angle row first. It is the one that explains why a model renders as a flat
         billboard rather than an object, and it is not visible in the registration count.

TIME     seconds.

★ WHAT THIS CANNOT TELL YOU, and it matters more than anything printed here. A reconstruction
  that scores well on every number below can still place the object wrongly. The quantity that
  PROPAGATES into a generated demo is the placement IoU against the RECORDED mask, which
  `momasplat object-poses` reports after the Sim(3) and the object splat have run. Use this
  script to triage a backend in seconds; use the IoU to decide.
  Two measured cautions from this project's own history:
    - the REAL model has the WORST angular coverage of any tree here (43 cameras, 2.7 deg) and
      produces good video, because it is always rendered from near the direction it was built
      from. Low coverage is a risk, not a verdict.
    - more submitted frames is not better: a sim run went 70 -> 153 submitted and 70 -> 38
      REGISTERED, with track length halved. Always report submitted AND registered.
"""
import argparse
import itertools
import os
import sys

import numpy as np

try:
    import pycolmap
except ImportError:
    sys.exit("pycolmap not importable -- activate momasplat_gen first.")


def _find_model(path):
    """A model may sit at <path>, <path>/0 or <path>/sparse/0 depending on the writer."""
    for cand in (path, os.path.join(path, "0"), os.path.join(path, "sparse", "0")):
        if any(os.path.exists(os.path.join(cand, "cameras." + e)) for e in ("bin", "txt")):
            return cand
    return None


def score(path, max_pairs=200000):
    model = _find_model(path)
    if model is None:
        return None, "no COLMAP model under %s (expected cameras.bin/.txt)" % path
    rec = pycolmap.Reconstruction(model)
    if rec.num_images() == 0:
        return None, "model has zero registered images"

    centres = []
    for im in rec.images.values():
        T = im.cam_from_world
        R = np.asarray(T.rotation.matrix())
        t = np.asarray(T.translation)
        centres.append(-R.T @ t)
    centres = np.asarray(centres)
    pts = np.asarray([p.xyz for p in rec.points3D.values()])
    if len(pts) == 0:
        return None, "model has zero 3D points"

    # Angles are measured AT THE OBJECT: the median of the point cloud is a robust stand-in
    # for it, and unlike the camera-centre spread it does not change under a Sim(3).
    ctr = np.median(pts, axis=0)
    d = centres - ctr
    n = d / np.clip(np.linalg.norm(d, axis=1, keepdims=True), 1e-12, None)
    ang = np.array([np.degrees(np.arccos(np.clip(n[i] @ n[j], -1.0, 1.0)))
                    for i, j in itertools.islice(itertools.combinations(range(len(n)), 2), max_pairs)])
    sv = np.linalg.svd(d - d.mean(0), compute_uv=False)
    tracks = np.array([p.track.length() for p in rec.points3D.values()], float)

    # Extent of the point cloud, trimmed -- raw extent is meaningless with VGGT outliers.
    lo, hi = np.percentile(pts, 5, axis=0), np.percentile(pts, 95, axis=0)
    ext = np.sort(hi - lo)[::-1]
    ratio = ext / max(ext[0], 1e-12)

    return {
        "model": model,
        "cameras": rec.num_images(),
        "points": rec.num_points3D(),
        "ang_med": float(np.median(ang)) if len(ang) else float("nan"),
        "ang_p90": float(np.percentile(ang, 90)) if len(ang) else float("nan"),
        "ang_max": float(ang.max()) if len(ang) else float("nan"),
        "track_med": float(np.median(tracks)),
        "sv": sv / max(sv[0], 1e-12),
        "shape": ratio,
    }, None


def show(tag, s):
    print("%-26s %s" % (tag, s["model"]))
    print("  registered cameras       %6d" % s["cameras"])
    print("  3D points                %6d        track length (median) %6.1f" % (s["points"], s["track_med"]))
    print("  view angle at the object  %5.1f deg median   p90 %5.1f   max %5.1f"
          % (s["ang_med"], s["ang_p90"], s["ang_max"]))
    print("  camera-centre spread      %s   (1 / x / y; a small third value means a FLAT"
          % np.array2string(s["sv"], precision=3, suppress_small=True))
    print("                             camera cloud, which leaves depth poorly constrained)")
    print("  point-cloud shape         %s   (1 / x / y, 5-95%% trimmed; a bottle is ~1/0.4/0.4)"
          % np.array2string(s["shape"], precision=3, suppress_small=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="COLMAP sparse model the backend produced")
    ap.add_argument("--baseline", default=None, help="another model to compare against")
    ap.add_argument("--submitted", type=int, default=None,
                    help="how many frames were handed to the backend, so the registration "
                         "RATE can be reported (the count alone hides a collapse)")
    a = ap.parse_args()

    s, err = score(a.model)
    if err:
        sys.exit("cannot score --model: " + err)
    show("MODEL", s)
    if a.submitted:
        print("  registration rate        %5.1f%%  (%d of %d submitted)"
              % (100.0 * s["cameras"] / a.submitted, s["cameras"], a.submitted))

    if a.baseline:
        b, err = score(a.baseline)
        if err:
            sys.exit("cannot score --baseline: " + err)
        print()
        show("BASELINE", b)
        print()
        print("DELTA (model - baseline)")
        print("  cameras      %+6d" % (s["cameras"] - b["cameras"]))
        print("  points       %+6d" % (s["points"] - b["points"]))
        print("  track median %+6.1f" % (s["track_med"] - b["track_med"]))
        print("  view angle   %+6.1f deg" % (s["ang_med"] - b["ang_med"]))
        print()
        print("★ None of these decides it. Run `momasplat object-poses` on the new model and")
        print("  compare the placement IoU against the RECORDED mask -- that is the quantity")
        print("  that reaches a generated demo.")


if __name__ == "__main__":
    main()
