"""Anchor-free object poses for the REAL capture, in the format generation consumes.

This replaces the hand-fitted `real_obj_poses_demo_59_sat.npz.bak` -- the last showcase hack.
NO gripper anchor, no hand-authored vertical correction. `obs/left` and `obs/target_object_pose`
are not read.

  ROTATION  pure VGGT per registered frame, SLERPed between (paper 6.4):
                T_WO(l) = T_wc_scene(l) @ T_cw_vggt_aligned(l)
            `sparse_aligned` is the object reconstruction already carried into the SCENE frame by
            the 6.3 Sim(3), and the object gsplat is trained on exactly those cameras -- VERIFIED
            by comparing the checkpoint's Gaussian means (median [2.118 2.732 6.447]) against
            sparse_aligned's points (median [2.094 2.693 6.448]) and sparse_ba's ([-0.109 -0.015
            0.416]). So the model's own frame IS the scene frame and the 6.3 placement needs no
            separate gauge: T_WO is the identity at the frame where the two agree.

  POSITION  ray through the recorded mask centroid at depth f*H/mask_height. VGGT places object
            motion along the viewing axis, so its translation is not usable directly (measured on
            the sim capture: projected object size swings 1.8-2.9x where the real mask is constant
            to 1.00-1.08x).

  H         the object's height in scene units, calibrated at the ONE frame where the scene COLMAP
            and the object reconstruction share a camera -- for real demo_59 that is global 1207.
            Taken from the 6.3-aligned object cloud's own depth, so it is the pipeline's placement,
            not a measurement of the physical bottle and not ground truth.

★ THE REAL CAPTURE'S BASE IS PARKED during manipulation, so the scene COLMAP registers exactly ONE
  frame of demo_59. That is CORRECT, not a defect -- the camera really does not move -- and it is
  why 6.3 mask-ray triangulation (which needs a moving camera) cannot be used here while the single
  shared camera is still enough to fix the gauge.

Output matches obj_poses_*.npz: camtoworld[i] = inv(T_WO) @ T_WC at frame_indices[i].
"""
from __future__ import annotations
import json
import os
import sys

import numpy as np


def _c2w(im):
    T = np.eye(4)
    T[:3, :3] = im.cam_from_world.rotation.matrix()
    T[:3, 3] = im.cam_from_world.translation
    return np.linalg.inv(T)


def _cfw(im):
    T = np.eye(4)
    T[:3, :3] = im.cam_from_world.rotation.matrix()
    T[:3, 3] = im.cam_from_world.translation
    return T


def _slerp(Ra, Rb, u):
    Rr = Ra.T @ Rb
    w = np.clip((np.trace(Rr) - 1) / 2, -1, 1)
    ang = float(np.arccos(w))
    if ang < 1e-8:
        return Ra
    ax = np.array([Rr[2, 1]-Rr[1, 2], Rr[0, 2]-Rr[2, 0], Rr[1, 0]-Rr[0, 1]]) / (2*np.sin(ang))
    a = ang * u
    kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return Ra @ (np.eye(3) + np.sin(a)*kx + (1-np.cos(a))*(kx @ kx))


def _interp(table, g, blend):
    ks = sorted(table)
    gc = min(max(g, ks[0]), ks[-1])
    j = int(np.searchsorted(ks, gc))
    if j <= 0:
        return table[ks[0]]
    if j >= len(ks):
        return table[ks[-1]]
    lo, hi = ks[j-1], ks[j]
    u = 0.0 if hi == lo else (gc - lo) / (hi - lo)
    return blend(table[lo], table[hi], u)


def _triangulate_from_approach(cfg, demo, scene, offset, g_lo, intr):
    """Object centre by 6.3 MASK-RAY TRIANGULATION over the demo's own driving approach.

    ★ THIS IS THE PLACEMENT THE PAPER DESCRIBES AND THE ONE SIM HAS ALWAYS USED, and this command
      did not offer it. The object is static while the base drives in, so mask rays cast through
      the approach cameras MEET at it -- 90/90 demos at 0.068 cm median residual on the live sim
      tree. The support-plane method below is the REAL-capture WORKAROUND for a base that never
      moves, where there is no parallax to triangulate. Running the workaround on a capture that
      does have an approach was my mistake, and it is what made the from-scratch sim placement
      fail: it inherits the 6.3 ROTATION, and sim's object cloud is inflated along the viewing
      ray, so its 3D long axis is meaningless.
    ★ CHOSEN BY THE DATA, NOT BY THE DOMAIN. A demo gets triangulation when its approach actually
      supplies enough posed frames with a usable mask, and the support plane otherwise.
      ★ AND I PREDICTED THE WRONG OUTCOME FOR REAL, which is worth recording. I expected real
        demo_59 to fall back, because its base is parked -- but that is true of its MANIPULATION
        window, not its approach, and its approach supplies **25 rays at a 0.0053-unit median
        residual**, tighter than sim's 0.165 over 44. So real triangulates too, and it IMPROVES:
        IoU 0.847 -> 0.850 with a tighter height (3.3950 -> 3.2099 units, 18.9 cm). Do not
        assume "parked base" from one phase of a demo.
      VERIFIED on the from-scratch sim tree, demo_8: 44 rays, median ray residual 0.165 units
      (2.0 cm at 8.1 units/m), 42/44 inliers under 5 cm, and the point reprojects a median
      49.7 px from the RECORDED mask centroid across all 44 frames -- well inside a 187 px bottle.
    """
    import cv2
    fx, fy, cx, cy = intr
    c2w = {int(os.path.splitext(im.name)[0]): _c2w(im) for im in scene.images.values()}
    O, D = [], []
    for g in range(offset, g_lo):
        T = c2w.get(g)
        if T is None:
            continue
        m = cv2.imread(os.path.join(cfg["il_frames_dir"], demo, "masks_0",
                                   f"{g - offset:06d}.png"), 0)
        if m is None:
            continue
        ys, xs = np.nonzero(m > 127)
        if len(xs) < 800:
            continue
        r = T[:3, :3] @ np.array([(xs.mean() - cx) / fx, (ys.mean() - cy) / fy, 1.0])
        O.append(T[:3, 3]); D.append(r / np.linalg.norm(r))
    if len(O) < 8:
        return None
    O = np.array(O); D = np.array(D)

    def solve(Ow, Dw, w=None):
        w = np.ones(len(Ow)) if w is None else w
        A = np.zeros((3, 3)); b = np.zeros(3)
        for o, d, wi in zip(Ow, Dw, w):
            M = (np.eye(3) - np.outer(d, d)) * wi; A += M; b += M @ o
        return np.linalg.solve(A, b)

    def rdist(Pt):
        v = Pt - O
        return np.linalg.norm(v - (v * D).sum(1)[:, None] * D, axis=1)

    rng = np.random.default_rng(0)
    best = None
    for _ in range(400):
        j = rng.choice(len(O), 2, replace=False)
        try:
            Pt = solve(O[j], D[j])
        except np.linalg.LinAlgError:
            continue
        c = int((rdist(Pt) < 0.05).sum())
        if best is None or c > best[0]:
            best = (c, Pt)
    if best is None:
        return None
    Pt = best[1]
    I = rdist(Pt) < 0.05
    if I.sum() >= 3:
        Pt = solve(O[I], D[I])
    for _ in range(8):                       # IRLS, so a few bad masks cannot drag it
        r = rdist(Pt); sg = max(np.median(r), 1e-4) * 1.4826
        Pt = solve(O, D, 1.0 / (1.0 + (r / (2 * sg)) ** 2))
    return Pt, len(O), float(np.median(rdist(Pt)))


def _support_plane_placement(cfg, demo, scene, C2W, mref, gref, offset, g_lo):
    """Place the object per demo from the SURFACE IT STANDS ON, and rescale the model to match.

    ★ WHY NOT THE 6.3 Sim(3). The paper's 6.3 placement triangulates mask rays over the approach
      prefix, which needs a moving camera watching a static object. The real base is PARKED
      during manipulation, so there is no parallax and no per-demo triangulation. Using the
      POOLED object->scene Sim(3) instead does not work: measured on 2026-10-19 it placed the
      object 106-300 px off the recorded mask on BOTH the nav demo that dominated the fit and on
      demo_59, consistently too far down the viewing ray. Mask IoU 0.010 -- which is why
      compute_centroids reported "No valid pixels" and generation produced nothing.
      ★ The 6.3 fit's own score does not reveal this: 31/31 RANSAC inliers, 0.093 m mean
        camera-centre error. JUDGE A BRIDGE BY OBJECT PLACEMENT, NEVER BY CAMERA RESIDUAL.

    ★ WHAT THIS USES. The bottle STANDS ON the table and the table is reconstructed in the scene
      COLMAP, so the surface supplies the depth the parallax cannot:
        1. RANSAC a plane through scene points projecting just BELOW the object's mask;
        2. intersect the ray through the mask's BOTTOM edge with it -> the object's base;
        3. solve the object height so its TOP reprojects onto the mask top. (Do NOT use
           H = mask_height * depth / f here: the head camera looks down ~40 deg, so the upright
           axis is foreshortened and that formula under-reads.)
        4. rescale the Gaussian model to that height -- the 6.3 Sim(3) is ~1.48x too small on
           this capture, so without this the object renders too small AND too low;
        5. slide it ON the plane (2 DOF) to match the silhouette. This is placement BY MASK,
           which is what 6.3 is; the single-view + plane constraint is the degenerate form a
           parked base forces.
      Measured on real demo_59: IoU vs the recorded mask 0.010 -> 0.846, silhouette centre
      240 px -> 8 px. Scaling alone gives 0.000 and placing alone 0.449; both are needed.
      Corroboration: the corrected height makes a 0.20 m bottle imply 16.97 units/m against the
      navigation-derived 16.00 -- two independent methods within 6%.

    ★ THE GAUGE MUST BE A PRE-GRASP FRAME. Once the bottle is lifted, its mask bottom is in the
      air and the plane intersection is meaningless.

    Nothing here reads `obs/left` or `obs/target_object_pose`, and nothing is pooled across demos.
    """
    import cv2
    import torch

    K = json.load(open(cfg["intrinsics_json"]))
    FX, FY, CX, CY = K["fx"], K["fy"], K["cx"], K["cy"]
    up_cfg = np.asarray(cfg.get("scene_up") or [0.0, 1.0, 0.0], dtype=np.float64)
    UP = up_cfg / np.linalg.norm(up_cfg)
    C, Rwc = C2W[:3, 3], C2W[:3, :3]
    w2c = np.linalg.inv(C2W)
    u_c, _, mask_h = mref[0], mref[1], mref[2]
    m = cv2.imread(os.path.join(cfg["il_frames_dir"], demo, "masks_0",
                                f"{gref - offset:06d}.png"), 0)
    ys, xs = np.where(m > 127)
    v_bot, v_top = float(ys.max()), float(ys.min())

    pts = np.array([p.xyz for p in scene.points3D.values()])
    pc = (w2c[:3, :3] @ pts.T).T + w2c[:3, 3]
    ok = pc[:, 2] > 0
    u = FX * pc[ok, 0] / pc[ok, 2] + CX
    v = FY * pc[ok, 1] / pc[ok, 2] + CY
    band = (np.abs(u - u_c) < 320) & (v > v_bot) & (v < v_bot + 320)
    Q = pts[ok][band]
    if len(Q) < 30:
        raise SystemExit(f"momasplat: only {len(Q)} scene points under {demo}'s object -- cannot "
                         "fit the support plane. The scene reconstruction is too sparse there.")
    rng = np.random.default_rng(0)
    best_n, best = -1, None
    for _ in range(2000):
        i = rng.choice(len(Q), 3, replace=False)
        nv = np.cross(Q[i[1]] - Q[i[0]], Q[i[2]] - Q[i[0]])
        nn = np.linalg.norm(nv)
        if nn < 1e-9:
            continue
        nv = nv / nn
        inl = np.abs(Q @ nv + (-nv @ Q[i[0]])) < 0.05
        if inl.sum() > best_n:
            best_n, best = int(inl.sum()), inl
    Qi = Q[best]
    nrm = np.linalg.svd(Qi - Qi.mean(0))[2][-1]
    nrm /= np.linalg.norm(nrm)
    d_pl = -nrm @ Qi.mean(0)
    print(f"[momasplat] {demo}: support plane {best_n}/{len(Q)} inliers, rms "
          f"{float(np.sqrt(((Qi @ nrm + d_pl) ** 2).mean())):.4f} units")

    def ray(up_px, vp_px):
        r = Rwc @ np.array([(up_px - CX) / FX, (vp_px - CY) / FY, 1.0])
        return r / np.linalg.norm(r)

    r_bot = ray(u_c, v_bot)
    den = float(nrm @ r_bot)
    if abs(den) < 1e-6:
        raise SystemExit("momasplat: the mask-bottom ray is parallel to the support plane")
    base = C + (-(float(nrm @ C) + d_pl) / den) * r_bot

    def v_of(h, up):
        q = (w2c[:3, :3] @ (base + h * up)) + w2c[:3, 3]
        return FY * q[1] / q[2] + CY

    # ★ PICK THE UP SIGN BY WHAT IT DOES IN THE IMAGE, NOT BY A DOT PRODUCT IN THE WORLD.
    #   This was `up = UP if UP @ (C - base) > 0 else -UP` -- "the direction with a positive
    #   component toward the camera". That is not a test of which way is up: `C - base` is
    #   dominated by the HORIZONTAL offset from the robot to the object, so when the camera is
    #   close and tilted steeply the vertical term does not decide the sign.
    #   MEASURED on sim demo_8, where it chose wrong: moving along the chosen `up` took the
    #   projected point DOWN the image by 23 px per 0.1 unit, so the bisection could never reach
    #   the mask TOP and instead locked onto the SINGULARITY where base + h*up crosses the camera
    #   plane -- v jumped to 1.5e7 at h = 7.44 and the sign flipped beyond it. The "solved" object
    #   height came out 7.4408 units = 0.92 m for a 0.20 m bottle, and the placement scored
    #   IoU 0.081. With the sign chosen below: H = 2.2056 units = 0.27 m, which is a bottle.
    #   ★ The quantity the solve needs is "which way is up IN THIS IMAGE", so measure exactly
    #     that. It is self-calibrating: it does not care about the config's sign convention, nor
    #     about COLMAP's camera axis convention, both of which I reasoned about wrongly first.
    up = UP if v_of(0.1, UP) < v_of(0.0, UP) else -UP
    if v_of(0.1, up) >= v_of(0.0, up):
        raise SystemExit(
            "momasplat: neither sign of `scene_up` moves the object's top UP the image at the "
            "gauge frame, so the height cannot be solved. `scene_up` is probably not the scene "
            "vertical for this reconstruction.")

    # ★ BRACKET BELOW THE SINGULARITY. base + h*up leaves the camera's field of view at some h;
    #   past that the projection wraps and a bisection will happily "converge" on it. Shrink the
    #   upper bound until the whole bracket stays in front of the camera and monotonic.
    def solve_H():
        lo, hi = 0.01, 30.0
        while hi > lo * 1.01 and not (v_of(hi, up) < v_of(lo, up)):
            hi *= 0.5
        for _ in range(80):             # bisection; no scipy dependency
            mid = 0.5 * (lo + hi)
            if (v_of(lo, up) - v_top) * (v_of(mid, up) - v_top) <= 0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    H = solve_H()

    # ★ PREFER TRIANGULATION WHEN THE APPROACH SUPPLIES IT. The plane-ray intersection is the
    #   degenerate fallback for a parked base; where the base drives in, the paper's own 6.3
    #   triangulation gives the object's CENTRE directly from this demo's own frames and needs
    #   neither the support plane nor the 6.3 Sim(3).
    #   ★ H AND base ARE COUPLED, so this runs AFTER the first height solve and then re-solves:
    #     the centre becomes a base via H/2, and H is re-derived from that base. Putting the
    #     triangulation before the solve is what I did first, and it is an UnboundLocalError --
    #     `H` does not exist yet. Two passes are enough; H moves very little on the second.
    tri = _triangulate_from_approach(cfg, demo, scene, offset, g_lo, (FX, FY, CX, CY))
    if tri is not None:
        Pt, n_rays, resid = tri
        base_plane, H_plane = base, H
        for _ in range(2):
            base = Pt - 0.5 * H * up
            H = solve_H()
        print(f"[momasplat] {demo}: placement by 6.3 MASK-RAY TRIANGULATION over the approach "
              f"({n_rays} rays, median ray residual {resid:.4f} units); moved "
              f"{float(np.linalg.norm(base - base_plane)):.3f} units from the support-plane "
              f"estimate, H {H_plane:.4f} -> {H:.4f}")
    else:
        print(f"[momasplat] {demo}: no usable approach parallax, so placement falls back to the "
              "SUPPORT PLANE (correct for a parked base; see momasplat/object_poses.py)")

    # ★ RESOLVE THE CHICKEN-AND-EGG. This command WRITES `<stem>_supportscale.pt` and then tells
    #   you to point `object_ckpt` at it -- so a config written in advance (the natural thing, and
    #   what configs/sim_scratch.yaml does) names a file that does not exist until this command
    #   has run once. The documented order is `reconstruct` -> `object-poses` -> `generate`, and
    #   it has to work on a tree built from scratch, so fall back to the un-suffixed checkpoint
    #   and say so.
    src = cfg["object_sources"][0]["object_ckpt"]
    if not os.path.isfile(src) and src.endswith("_supportscale.pt"):
        raw = src[: -len("_supportscale.pt")] + ".pt"
        if os.path.isfile(raw):
            print(f"[momasplat] {demo}: {os.path.basename(src)} does not exist yet -- this "
                  f"command writes it. Reading {os.path.basename(raw)} instead.")
            src = raw
    ck = torch.load(src, map_location="cpu", weights_only=False)
    sp = ck["splats"]
    mu = sp["means"].numpy()
    op = torch.sigmoid(sp["opacities"]).numpy().ravel()
    core = mu[op > 0.5]

    # ★★★★★ THE SCALE MUST BE SOLVED FOR THE ROTATION THAT IS ACTUALLY APPLIED, AND IT WAS NOT.
    #   This was written as
    #       h_model = percentile(core @ up, 99) - percentile(core @ up, 1)
    #       scale   = H / h_model
    #   i.e. the model's extent along the SCENE VERTICAL, computed ONCE on the UNROTATED model.
    #   That equals the object's height only if the model's long axis already IS vertical. The
    #   upright prior below then rotates the long axis ONTO the vertical -- so on a tilted model
    #   the scale was chosen to make the TILTED projection equal H, and the model was then stood
    #   upright at that inflated size, growing by 1/cos(tilt).
    #   ★ MEASURED, AND IT IS WHY THE DEFECT SURVIVED: real's long axis is 7.30 deg off the
    #     vertical, so h_model is within 0.6% of the long axis and the bug changes nothing there
    #     (scale 1.399 against a correct 1.390). Sim's is 73.68 deg off, h_model under-reads by
    #     2.541x, scale came out 14.764 instead of 5.811, and the bottle rendered 69.2 cm tall
    #     instead of 27.2. That is the "object bloat" that looked like a 6.2 RECONSTRUCTION
    #     problem -- it is a placement bug, and the reconstruction was never at fault.
    #   ★ GENERAL: when a quantity is derived under one transform and consumed under another,
    #     derive it under the one that is consumed. A single `scale` could not be right for 13
    #     different candidate rotations.
    def scale_for(R):
        """The scale that makes this rotation's model exactly H tall along the scene vertical."""
        p = (R @ core.T).T @ up
        return H / float(np.percentile(p, 99) - np.percentile(p, 1))

    # ★ THE UPRIGHT PRIOR, AND WHY IT IS NEEDED HERE. This placement fixes POSITION and SCALE and
    #   inherits ROTATION from the 6.3 Sim(3), so a capture whose 6.3 rotation is wrong cannot be
    #   rescued by sliding the model: measured on the from-scratch sim tree, the object model sits
    #   **70.35 deg** off the scene vertical (real's is 6.46 deg) and no position scores above
    #   IoU 0.19. The object stands on a surface, so its long axis should be vertical -- the same
    #   upright prior docs/DEVIATIONS.md already discloses for the object's long axis.
    #   ★ IT IS SELECTED, NOT ASSUMED. The identity rotation is among the candidates and the
    #     winner is whichever scores best against the RECORDED mask, so this cannot make a
    #     capture worse and never overrides a 6.3 rotation that was already right.
    #   ★ The rotation goes into T_WO_ref, NOT into the checkpoint: the renderer applies T_WO to
    #     the whole splat, so the Gaussian orientations come along and no quaternion surgery (and
    #     no convention guess) is involved.
    def _rot(axis, ang):
        a = np.asarray(axis, float); a = a / np.linalg.norm(a)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)

    def _align(a, b):
        """Minimal rotation taking unit a to unit b."""
        a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
        v = np.cross(a, b); sn = np.linalg.norm(v); cs = float(a @ b)
        if sn < 1e-9:
            return np.eye(3) if cs > 0 else _rot(np.eye(3)[int(np.argmin(np.abs(a)))], np.pi)
        return _rot(v / sn, np.arctan2(sn, cs))

    # The long-axis DIRECTION is scale-invariant, so it is taken from the unscaled core.
    cen = core.mean(0)
    long_axis = np.linalg.svd(core - cen, full_matrices=False)[2][0]
    if long_axis @ up < 0:
        long_axis = -long_axis
    tilt = np.degrees(np.arccos(np.clip(long_axis @ up, -1, 1)))
    R_cands = [("as reconstructed", np.eye(3))]
    R_al = _align(long_axis, up)
    for k in range(12):
        R_cands.append((f"upright, yaw {k * 30:3d} deg", _rot(up, k * np.pi / 6) @ R_al))

    def iou(Pts):
        q = (w2c[:3, :3] @ Pts.T).T + w2c[:3, 3]
        g = q[:, 2] > 0
        uu = (FX * q[g, 0] / q[g, 2] + CX).astype(int)
        vv = (FY * q[g, 1] / q[g, 2] + CY).astype(int)
        ins = (uu >= 0) & (uu < m.shape[1]) & (vv >= 0) & (vv < m.shape[0])
        r = np.zeros(m.shape, np.uint8)
        r[vv[ins], uu[ins]] = 255
        r = cv2.dilate(r, np.ones((5, 5), np.uint8))
        mb, rb = m > 127, r > 0
        return float((mb & rb).sum()) / max(int((mb | rb).sum()), 1)

    e1 = np.cross(nrm, up); e1 /= np.linalg.norm(e1)
    e2 = np.cross(nrm, e1); e2 /= np.linalg.norm(e2)
    # ★ THE SLIDE BOX MUST BE IN UNITS OF THE OBJECT, NOT A HARDCODED 0.8 SCENE UNITS. Scene
    #   units differ per reconstruction -- 16.97 per metre on the real scratch tree, ~8.1 on the
    #   sim one -- so one constant is a different physical distance in each, and on sim the
    #   optimum fell OUTSIDE it: the search returned b = -0.80, exactly the bound, which is the
    #   signature of a box that is too small (IoU 0.385). ±2H is scale-free.
    #   ★ Searching a SUPERSET cannot make the answer worse: the old optimum is still in range,
    #     so it is returned unless something strictly better exists. Verified on real -- the
    #     interior optimum (-0.40, -0.05) and IoU 0.846 are unchanged.
    #   Coarse-to-fine, because a 33x33 grid over the wider box would be coarser than the old
    #   step of 0.05 units and would lose precision where it matters.
    span = max(0.8, 2.0 * H)

    def place_with(R, n_coarse=33, refines=2):
        """Best IoU for this rotation, the slide that achieves it, and the scale it implies."""
        sc = scale_for(R)
        P = (R @ (core * sc).T).T
        sh = base - P[int(np.argmin(P @ up))]
        bi_, ba_, bb_ = -1.0, 0.0, 0.0
        for a in np.linspace(-span, span, n_coarse):
            for b in np.linspace(-span, span, n_coarse):
                i = iou(P + sh + a * e1 + b * e2)
                if i > bi_:
                    bi_, ba_, bb_ = i, a, b
        st = 2.0 * span / (n_coarse - 1)
        for _ in range(refines):
            ca, cb = ba_, bb_
            for a in np.linspace(ca - st, ca + st, 17):
                for b in np.linspace(cb - st, cb + st, 17):
                    i = iou(P + sh + a * e1 + b * e2)
                    if i > bi_:
                        bi_, ba_, bb_ = i, a, b
            st = 2.0 * st / 16.0
        return bi_, ba_, bb_, sh, sc

    # Screen all candidates on a coarse slide, then FULLY refine the best few and decide on the
    # refined score.
    # ★ THE COARSE SCORE IS NOT THE FINAL SCORE, AND LETTING IT DECIDE PICKED THE WRONG
    #   ORIENTATION. On real, "upright" beat "as reconstructed" 0.753 to 0.594 on the coarse
    #   slide and then lost on the refined one, 0.844 to 0.847 -- the model was already upright
    #   to 7.30 deg there, so the two are nearly equivalent and a cheap proxy cannot separate
    #   them. Screen with the proxy, DECIDE with the quantity that propagates.
    screen = sorted(((place_with(R, n_coarse=17, refines=0)[0], name, R) for name, R in R_cands),
                    key=lambda t: -t[0])
    # ★ THE INCUMBENT IS ALWAYS REFINED, never screened out. Without this the identity rotation
    #   lost real's slot to three upright variants that scored better on the COARSE slide and
    #   worse on the refined one -- 0.844 against identity's 0.847 -- so a change advertised as
    #   "cannot make it worse" quietly did. Keeping the as-reconstructed candidate in the final
    #   comparison makes that guarantee true rather than merely intended.
    finals, chosen = [], []
    for _, name, R in screen:
        if name == "as reconstructed" or len(chosen) < 2:
            chosen.append((name, R))
        if len(chosen) >= 3:
            break
    if not any(n == "as reconstructed" for n, _ in chosen):
        chosen.append(("as reconstructed", np.eye(3)))
    for name, R in chosen:
        bi_, ba_, bb_, sh_, sc_ = place_with(R)
        finals.append((bi_, name, R, ba_, bb_, sh_, sc_))
    finals.sort(key=lambda t: -t[0])
    bi, best_name, R_obj, ba, bb, shift, scale = finals[0]
    print(f"[momasplat] {demo}: model long axis {tilt:.2f} deg off the scene vertical; chose "
          f"\"{best_name}\" from " + ", ".join(f"{n} {v:.3f}" for v, n, *_ in finals))
    # Report the size the chosen rotation implies, so an implausible one is visible rather than
    # buried in a checkpoint. Each candidate carries its OWN scale now, so this is the winner's.
    print(f"[momasplat] {demo}: model scale {scale:.4f} -> object height {H:.4f} scene units "
          f"along the scene vertical")
    # ★ SNAPSHOT THE COARSE OPTIMUM BEFORE REFINING. Written as
    #       for a in linspace(ba - step, ba + step, 17):
    #           for b in linspace(bb - step, bb + step, 17):
    #   the inner range is rebuilt each outer pass from `bb` -- which the loop body REASSIGNS --
    #   so the window re-centres on every new best and CRAWLS. Measured: it walked to -6.62 in a
    #   +/-4.41 box, i.e. ~8 steps outside the region it was supposed to search, and because the
    #   bound test compared against `span` it never fired. A loop must not read its own bounds
    #   from a variable it mutates.
    step = 2.0 * span / 32.0
    # ★ THE BOUND TEST HAS TO ALLOW FOR THE REFINEMENT STEP. The refine pass searches
    #   ba +/- step around the coarse optimum, so a coarse optimum sitting ON the edge comes back
    #   at up to span + step and an exact `abs(bb) == span` comparison NEVER FIRES. I hit exactly
    #   that: a slide of -6.62 printed with no warning. A check that cannot fire is the failure
    #   mode this project keeps meeting -- compare against the edge of the COARSE grid instead.
    edge = span - 1.5 * step
    if abs(ba) > edge or abs(bb) > edge:
        print(f"[momasplat] WARNING: the placement slide ran to the edge of its search box "
              f"(+/-{span:.2f} units; optimum {ba:+.2f}, {bb:+.2f}). The best placement is at or "
              "outside the boundary, so this is NOT a trustworthy placement -- the object's base "
              "position from the support plane is wrong, and sliding the model a long way from it "
              "only hides that.")
    shift = shift + ba * e1 + bb * e2
    print(f"[momasplat] {demo}: placement IoU vs the RECORDED mask {bi:.3f} "
          f"(slide {ba:+.2f}, {bb:+.2f} of a +/-{span:.2f} unit box)")
    if bi < 0.3:
        print(f"[momasplat] WARNING: IoU {bi:.3f} is too low to trust. LOOK at the overlay "
              "before generating -- a bad placement produces no h5 at all, silently.")

    # ★ WRITE THE OVERLAY THIS COMMAND TELLS YOU TO LOOK AT. It said "LOOK at the overlay" and
    #   then produced no overlay -- the same referenced-but-never-created shape as
    #   `per_object_wave`, the five undeclared plot_sparse_model options and the rest. An IoU is
    #   a scalar; it cannot distinguish "slightly too low" from "right size, wrong place", and
    #   this project's two standing rules are LOOK AT THE OUTPUT and verify against the RECORDED
    #   mask, neither of which a number supports on its own.
    #   ★ OUTLINE ONLY, never filled: a filled overlay hides exactly the thing it is drawn to
    #     show. Recorded mask in one colour, the placed model's silhouette in another.
    try:
        P_fin = (R_obj @ (core * scale).T).T + shift
        q = (w2c[:3, :3] @ P_fin.T).T + w2c[:3, 3]
        gg = q[:, 2] > 0
        uu = (FX * q[gg, 0] / q[gg, 2] + CX).astype(int)
        vv = (FY * q[gg, 1] / q[gg, 2] + CY).astype(int)
        ins = (uu >= 0) & (uu < m.shape[1]) & (vv >= 0) & (vv < m.shape[0])
        rend = np.zeros(m.shape, np.uint8)
        rend[vv[ins], uu[ins]] = 255
        rend = cv2.dilate(rend, np.ones((5, 5), np.uint8))
        frame = cv2.imread(os.path.join(cfg["il_frames_dir"], demo, "rgb",
                                        f"{gref - offset:06d}.png"))
        if frame is None:                        # fall back to the mask itself as a backdrop
            frame = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(frame, cv2.findContours((m > 127).astype(np.uint8),
                         cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 0), 2)
        cv2.drawContours(frame, cv2.findContours((rend > 0).astype(np.uint8),
                         cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 0, 255), 2)
        # Beside the object checkpoint, so the overlay sits with the model it describes and
        # carries the domain in its name (two domains share demo names -- see CLAUDE.md).
        ov = os.path.join(os.path.dirname(os.path.abspath(src)),
                          f"placement_{cfg.get('domain', 'x')}_{demo}.jpg")
        cv2.imwrite(ov, frame)
        print(f"[momasplat] {demo}: placement overlay -> {ov}")
        print("[momasplat]            GREEN = the RECORDED mask, RED = the placed model. "
              "Outlines, so you can see both.")
    except Exception as e:                       # an overlay must never fail the placement
        print(f"[momasplat] {demo}: could not write the placement overlay ({e})")

    # ★ THE COMMAND HAS TO BE IDEMPOTENT. Once you have pointed the config at the rescaled
    #   checkpoint -- which is what the line below tells you to do -- running this again used to
    #   append the suffix a SECOND time, so it wrote
    #   `ckpt_..._supportscale_supportscale.pt`, measured a scale of 1.0000 (correctly: the input
    #   was already scaled), and left the config pointing at the previous file. Re-run it a few
    #   times and you have a chain of near-identical multi-hundred-MB checkpoints and no way to
    #   tell which one the config means. Strip the suffix before adding it, and when the model
    #   needs no rescaling say so instead of writing a copy.
    stem = os.path.splitext(src)[0]
    if stem.endswith("_supportscale"):
        stem = stem[: -len("_supportscale")]
    dst = stem + "_supportscale.pt"
    if abs(scale - 1.0) < 1e-3 and os.path.abspath(dst) == os.path.abspath(src):
        print(f"[momasplat] {demo}: model scale {scale:.4f} -- this checkpoint is ALREADY "
              "support-plane scaled, so no new file was written.")
    else:
        sp["means"] = sp["means"] * scale
        sp["scales"] = sp["scales"] + float(np.log(scale))   # stored in log space
        torch.save(ck, dst)
        print(f"[momasplat] {demo}: wrote rescaled object model -> {dst}")
        print("[momasplat]            point `object_sources[0].object_ckpt` at it.")
    return {"base": base, "up": up, "normal": nrm, "H": H, "scale": scale, "R": R_obj,
            "shift": shift, "depth": float((base - C) @ (Rwc @ np.array([0.0, 0.0, 1.0]))),
            "iou": bi, "ckpt": dst}


def build(cfg: dict, demo: str, out: str | None = None) -> str:
    """Write anchor-free object poses for `demo`, reading every path from `cfg`."""
    import cv2
    import pycolmap

    K = json.load(open(cfg["intrinsics_json"]))
    F = float(K["fy"])
    KINV = np.linalg.inv(np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1.0]]))
    G = json.load(open(cfg["start_stop_json"]))[demo]
    MO = json.load(open(cfg["ik_start_end_json"]))[demo]
    g_lo, g_hi = int(G[0]), int(G[1])
    offset = g_lo - int(MO[0])
    print(f"[momasplat] {demo}: global [{g_lo},{g_hi}]  local [{MO[0]},{MO[1]}]  offset {offset}")

    scene = pycolmap.Reconstruction(os.path.join(cfg["scene_colmap_dir"], "sparse", "0"))
    S = {int(os.path.splitext(im.name)[0]): _c2w(im) for im in scene.images.values()}
    # object_data_dir may be the COLMAP root itself or its images/ subdirectory -- accept both,
    # rather than assuming one and failing with a path the user never wrote.
    odir = (cfg["object_sources"][0]["object_data_dir"] or "").rstrip("/")
    aligned = None
    for cand in (os.path.join(odir, "sparse_aligned"),
                 os.path.join(os.path.dirname(odir), "sparse_aligned")):
        if os.path.isdir(os.path.normpath(cand)):
            aligned = os.path.normpath(cand)
            break
    if aligned is None:
        raise SystemExit(
            f"momasplat: no sparse_aligned under {odir} or its parent. That directory is the "
            "6.3-aligned object reconstruction and is written by `reconstruct --step object`.")
    obj = pycolmap.Reconstruction(aligned)
    A = {int(os.path.splitext(im.name)[0]): _cfw(im) for im in obj.images.values()}
    Ac = {g: np.linalg.inv(T)[:3, 3] for g, T in A.items()}

    shared = sorted(set(S) & set(A) & set(range(g_lo, g_hi + 1)))
    vg = sorted(g for g in A if g_lo <= g <= g_hi)
    print(f"[momasplat] {demo}: {len(vg)} VGGT frames in span, shared with scene: {shared}")
    if not vg:
        raise SystemExit(
            f"momasplat: no object-reconstruction frame falls inside {demo}'s manipulation "
            "window, so there is no rotation to interpolate. Include more of this demo's frames "
            "in the object frame selection (6.2.2) and re-run `reconstruct --step object`.")

    md = os.path.join(cfg["il_frames_dir"], demo, "masks_0")

    def mask_at(g):
        m = cv2.imread(os.path.join(md, f"{g - offset:06d}.png"), 0)
        if m is None or (m > 127).sum() < 300:
            return None
        ys, xs = np.where(m > 127)
        return float(xs.mean()), float(ys.mean()), float(ys.max() - ys.min())

    # ★ THE GAUGE MUST BE PRE-GRASP. The placement comes from the surface the object STANDS ON,
    #   so once it has been lifted the mask's bottom edge is in mid-air and the plane
    #   intersection is meaningless. Take the latest scene-registered frame at or before the
    #   start of manipulation that still has a usable mask.
    #   ★ It does NOT need to be a scene<->object shared camera any more. It did when the
    #     placement came from the pooled 6.3 Sim(3); that placement is not used (see
    #     _support_plane_placement), and on a parked-base demo the only shared frame is at the
    #     END of the task, which is exactly the wrong frame for this.
    gref = None
    for g in reversed([g for g in sorted(S) if g <= g_lo]):
        if mask_at(g) is not None:
            gref = g
            break
    if gref is None:
        raise SystemExit(
            f"momasplat: no scene-registered frame at or before {demo}'s manipulation start "
            f"({g_lo}) has a usable object mask, so the object cannot be placed on its support "
            "surface. Check the masks and the local/global frame offset.")
    print(f"[momasplat] {demo}: gauge frame {gref} (local {gref - offset}), pre-grasp")

    # Informational: how well the 6.3 fit matches the scene cameras. NOT used for placement any
    # more -- see _support_plane_placement for why its object placement could not be trusted.
    errs = {g: float(np.linalg.norm(Ac[g] - S[g][:3, 3])) for g in set(S) & set(A)}
    if errs:
        print(f"[momasplat] {demo}: 6.3 camera residual over {len(errs)} shared frames: "
              f"median {float(np.median(list(errs.values()))):.3f} units "
              f"(a good camera fit does NOT imply a good object placement)")

    C2W = S[gref]
    C, Rwc = C2W[:3, 3], C2W[:3, :3]
    axis = Rwc @ np.array([0.0, 0.0, 1.0])

    mref = mask_at(gref)
    if mref is None:
        raise SystemExit(f"momasplat: no usable object mask at the gauge frame {gref}")
    place = _support_plane_placement(cfg, demo, scene, C2W, mref, gref, offset, g_lo)
    depth_ref = place["depth"]
    print(f"[momasplat] {demo}: support-plane base depth {depth_ref:.3f} scene units "
          f"(mask height {mref[2]:.0f} px), object height {place['H']:.4f} units, "
          f"model scale {place['scale']:.4f}")

    pos, rot = {}, {}
    for g in range(g_lo, g_hi + 1):
        mk = mask_at(g)
        if mk is None or mk[2] < 15:
            continue
        d = Rwc @ (KINV @ np.array([mk[0], mk[1], 1.0]))
        d /= np.linalg.norm(d)
        # depth from apparent size: exact at the gauge, and the same f*H/mask_height relation
        # re-expressed so no separate H is needed (and no foreshortening error at the gauge).
        pos[g] = C + (depth_ref * mref[2] / mk[2]) / float(d @ axis) * d
    for g in vg:
        rot[g] = (C2W @ A[g])[:3, :3]
    print(f"[momasplat] {demo}: {len(pos)} mask positions, {len(rot)} VGGT rotations")
    if len(pos) < 3 or len(rot) < 2:
        raise SystemExit("momasplat: too few constraints to build a trajectory")

    def T_mine(g):
        T = np.eye(4)
        T[:3, :3] = _interp(rot, g, _slerp)
        T[:3, 3] = _interp(pos, g, lambda a, b, u: (1 - u) * a + u * b)
        return T

    # ★ 6.4: T_WO(t) = Delta_W(t) @ T_WO(ref), with T_WO(ref) the IDENTITY because the object
    #   Gaussian model is trained on sparse_aligned -- i.e. it already sits at its 6.3 placement
    #   in the scene frame. Composing a DELTA keeps the model's own origin; writing an absolute
    #   pose instead puts the origin at the point cloud's centroid, which gives zero mask overlap,
    #   skips the IK and silently writes no h5.
    T_WO_ref = np.eye(4)
    # ★ A RIGID transform, not just a translation: `R` is the orientation the placement selected
    #   against the recorded mask (identity unless standing the object upright scored better).
    #   It composes through `T_mine(g) @ T_ref_inv @ T_WO_ref` exactly as a translation did.
    T_WO_ref[:3, :3] = place["R"]
    T_WO_ref[:3, 3] = place["shift"]      # places the SCALED, ORIENTED model on the support plane
    T_ref_inv = np.linalg.inv(T_mine(gref))
    frames, mats = [], []
    for g in range(g_lo, g_hi + 1):
        frames.append(g)
        mats.append(np.linalg.inv(T_mine(g) @ T_ref_inv @ T_WO_ref) @ S.get(g, C2W))

    # ★ THE DOMAIN IS IN THE FILENAME ON PURPOSE. Sim and real share demo names -- `demo_8`
    #   and `demo_59` exist in both captures with different lengths and a differently
    #   coloured bottle -- and a name collision here would feed one capture's object
    #   trajectory to the other silently. The same hazard once had an episode-QC check
    #   delete an entire correct real run by comparing it to the sim demo of that name.
    #   ★★ AND THE VARIANT TOO, for the same reason one level down: `--variant sim_scratch`
    #      and `--variant sim_scratch_full` are two different reconstructions of the SAME domain
    #      and demo. Without it the second run overwrites the first's trajectory with no warning,
    #      which is what happened on 2026-10-26.
    _var = cfg.get("variant")
    _tag = cfg['domain'] if not _var else (
        _var if _var.startswith(cfg['domain'] + "_") else f"{cfg['domain']}_{_var}")
    out = out or os.path.join(cfg["root"], "runs",
                              f"obj_poses_anchorfree_{_tag}_{demo}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, frame_indices=np.array(frames, np.int64),
                        camtoworld=np.array(mats, np.float64))
    trav = float(np.linalg.norm(pos[max(pos)] - pos[min(pos)]))
    print(f"[momasplat] wrote {out}: {len(frames)} frames, object travel {trav:.3f} scene units")
    print("[momasplat] point `object_sources[0].object_poses` at it, then VERIFY by rendering "
          "the object mask against the RECORDED mask -- never against a prediction.")
    return out
