#!/usr/bin/env python
"""Score an object-pose trajectory the way the COMPOSITOR consumes it.

`momasplat object-poses` reports a placement IoU at ONE frame -- the gauge -- and through the
GAUGE camera. That is a fit statistic. What propagates into a generated demo is the object's
position in the camera generation actually renders from, over the whole episode, and those are
not the same thing: the npz stores

    M(g) = inv(T_WO(g)) @ T_WC(g)

i.e. the object pose RELATIVE TO A CAMERA, and the compositor applies inv(M) in its own camera.
If the camera baked into the npz is not the camera generation renders from, the object is
displaced by the whole camera difference while every number upstream still looks right. That
happened on sim demo_8, whose head turns ~6 deg at manipulation start: placement 0.761,
rendered 0.12, object 130 px off the bottle.

This script closes the loop `object-poses` asks for in its own closing message -- "VERIFY by
rendering the object mask against the RECORDED mask, never against a prediction" -- without
rendering anything: it projects the object model's core Gaussians through inv(M(g)) exactly as
the compositor does and scores the silhouette against that frame's RECORDED mask.

    python scripts/check_object_poses.py --domain sim --variant sim_scratch_v2 --demo demo_8

A healthy trajectory holds its IoU across the episode. Reading it:
  * high at the gauge and LOW everywhere else  -> the npz is composed against the wrong camera,
    or the scene poses changed after it was built. Re-run `object-poses`.
  * uniformly low                              -> the placement itself is wrong; look at the
    placement overlay and at `scene_up` before blaming the reconstruction.
  * dips only at the end                       -> normal: the gripper occludes the object.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from momasplat import config as mcfg          # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True, choices=["sim", "real"])
    ap.add_argument("--demo", required=True)
    ap.add_argument("--variant")
    ap.add_argument("--poses", help="score this npz instead of the one the config names")
    ap.add_argument("--samples", type=int, default=10, help="frames to score across the episode")
    # ★ THE PICTURE, not just the number. This script's own docstring quotes `object-poses`
    #   telling you to "VERIFY by rendering the object mask against the RECORDED mask" -- and
    #   until now it printed only scalars. On this project a scalar has passed visibly broken
    #   output at least seven times, and every one was settled by looking.
    ap.add_argument("--overlay", help="also write a montage: RECORDED mask in green, the placed "
                                      "object's projection in red, across the episode")
    args = ap.parse_args()

    cfg = mcfg.load(domain=args.domain, variant=args.variant)
    K = json.load(open(cfg["intrinsics_json"]))
    FX, FY, CX, CY = K["fx"], K["fy"], K["cx"], K["cy"]
    G = json.load(open(cfg["start_stop_json"]))[args.demo]
    MO = json.load(open(cfg["ik_start_end_json"]))[args.demo]
    g_lo, g_hi = int(G[0]), int(G[1])
    offset = g_lo - int(MO[0])
    md = os.path.join(cfg["il_frames_dir"], args.demo, "masks_0")

    src = cfg["object_sources"][0]
    npz = args.poses or src["object_poses"]
    if not os.path.isfile(npz):
        print(f"[check] no object poses at {npz} -- run `momasplat object-poses` first.")
        return 2
    d = np.load(npz)
    idx = {int(f): i for i, f in enumerate(d["frame_indices"])}
    M = d["camtoworld"]

    ck = torch.load(src["object_ckpt"], map_location="cpu")
    sp = ck["splats"] if "splats" in ck else ck
    mu = sp["means"].float().numpy()
    op = torch.sigmoid(sp["opacities"].float()).squeeze().numpy()
    core = mu[op > 0.5]
    w = op / op.sum()
    cen = (mu * w[:, None]).sum(0)

    print(f"[check] poses {npz}")
    print(f"[check] model {src['object_ckpt']}")
    print(f"[check] {len(core)} core gaussians of {len(mu)}; frames {g_lo}..{g_hi}\n")

    gs = [g for g in range(g_lo, g_hi + 1) if g in idx]
    if not gs:
        print("[check] the npz covers none of this demo's frames -- wrong demo or wrong tree.")
        return 2
    picks = sorted({gs[min(len(gs) - 1, int(len(gs) * i / max(args.samples - 1, 1)))]
                    for i in range(args.samples)})

    print(" local    IoU   centroid px   depth")
    ious, dists, tiles = [], [], []
    for g in picks:
        m = cv2.imread(os.path.join(md, f"{g - offset:06d}.png"), 0)
        if m is None or (m > 127).sum() < 300:
            continue
        inv = np.linalg.inv(M[idx[g]])
        q = (inv[:3, :3] @ core.T).T + inv[:3, 3]
        sel = q[:, 2] > 0
        uu = (FX * q[sel, 0] / q[sel, 2] + CX).astype(int)
        vv = (FY * q[sel, 1] / q[sel, 2] + CY).astype(int)
        ins = (uu >= 0) & (uu < m.shape[1]) & (vv >= 0) & (vv < m.shape[0])
        r = np.zeros(m.shape, np.uint8)
        r[vv[ins], uu[ins]] = 255
        r = cv2.dilate(r, np.ones((5, 5), np.uint8))
        mb, rb = m > 127, r > 0
        iou = float((mb & rb).sum()) / max(int((mb | rb).sum()), 1)
        pc = inv @ np.array([*cen, 1.0])
        u, v = FX * pc[0] / pc[2] + CX, FY * pc[1] / pc[2] + CY
        ys, xs = np.nonzero(mb)
        dist = float(np.hypot(u - xs.mean(), v - ys.mean()))
        ious.append(iou)
        dists.append(dist)
        print(f"{g - offset:6d}  {iou:.3f}   {dist:9.1f}  {pc[2]:7.3f}")

        if args.overlay:
            # Outlines only. A FILLED overlay hides the very thing it is drawn to show -- the
            # same rule the placement overlay follows.
            fr = cv2.imread(os.path.join(cfg["il_frames_dir"], args.demo, "rgb",
                                         f"{g - offset:06d}.png"))
            if fr is not None:
                cv2.drawContours(fr, cv2.findContours(mb.astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 0), 2)
                cv2.drawContours(fr, cv2.findContours(rb.astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 0, 255), 2)
                ys2, xs2 = np.nonzero(mb | rb)
                cx2, cy2 = int(xs2.mean()), int(ys2.mean())
                H = 300
                x0, y0 = max(0, cx2 - H), max(0, cy2 - H)
                x1, y1 = min(fr.shape[1], cx2 + H), min(fr.shape[0], cy2 + H)
                cr = fr[y0:y1, x0:x1]
                if cr.size:
                    tiles.append(cv2.resize(cr, (380, 380)))

    if not ious:
        print("\n[check] no usable recorded masks -- check `il_frames_dir` and the frame offset.")
        return 2
    if args.overlay and tiles:
        rows = [np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]
        wmin = min(r.shape[1] for r in rows)
        out = np.vstack([r[:, :wmin] for r in rows])
        cv2.imwrite(args.overlay, out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"\n[check] overlay -> {args.overlay}")
        print("[check]   GREEN = the RECORDED mask, RED = the placed object. Outlines, "
              "left-to-right through the episode.")

    mi, mdst = float(np.median(ious)), float(np.median(dists))
    print(f"\n[check] median IoU {mi:.3f}   median centroid offset {mdst:.1f} px")
    if mi < 0.35:
        print("[check] ★ THE OBJECT DOES NOT LAND ON THE RECORDED BOTTLE. Do not generate from "
              "this trajectory. If `object-poses` reported a GOOD placement IoU, the placement "
              "is fine and the trajectory is composed against the wrong camera -- re-run "
              "`object-poses` and check it prints which camera it used.")
        return 1
    if mi < 0.55:
        print("[check] the object lands on the bottle but not tightly; LOOK at a composited "
              "frame with the recorded mask drawn on it before shipping anything.")
    else:
        print("[check] the trajectory tracks the recorded object across the episode.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
