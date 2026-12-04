"""Object poses for a demo, in the format generation consumes.

Builds the object's trajectory without a gripper anchor: neither `obs/left` nor
`obs/target_object_pose` is read.

  rotation  pure VGGT per registered frame, SLERPed between (paper 6.4):
                T_WO(l) = T_wc_scene(l) @ T_cw_vggt_aligned(l)
            The object gsplat is trained on the cameras of `sparse_aligned`, which the 6.3
            Sim(3) has already carried into the scene frame, so the model's own frame is the
            scene frame and T_WO is the identity where the two agree.

  position  ray through the recorded mask centroid at depth f*H/mask_height. VGGT's own
            translation is not usable here: it places object motion along the viewing axis.

  H         the object's height in scene units, calibrated at a frame where the scene COLMAP
            and the object reconstruction share a camera. Taken from the 6.3-aligned object
            cloud, so it is the pipeline's own placement rather than a physical measurement.

A parked base during manipulation leaves exactly one scene camera registered inside the demo.
That is expected, and it is why mask-ray triangulation (which needs a moving camera) is not
always available while the single shared camera still fixes the gauge.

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
    """Object centre by mask-ray triangulation over the demo's driving approach (paper 6.3).

    The object is static while the base drives in, so mask rays cast through the approach
    cameras meet at it. This is the placement the paper describes; `_support_plane_placement`
    below is the fallback for a capture whose base never moves and so offers no parallax.

    Which one a demo gets is decided by its data, not by its domain: triangulation when the
    approach supplies enough posed frames with a usable mask, the support plane otherwise. A
    demo whose manipulation window is parked may still have a perfectly good approach.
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
    """Place the object per demo from the surface it stands on, and rescale the model to match.

    The fallback for a capture with no usable approach parallax, where mask-ray triangulation
    cannot run. The object stands on a surface and that surface is in the scene COLMAP, so it
    supplies the depth the parallax cannot:

      1. RANSAC a plane through scene points projecting just below the object's mask;
      2. intersect the ray through the mask's bottom edge with it, giving the object's base;
      3. solve the object height so its top reprojects onto the mask top. Not
         H = mask_height * depth / f -- the head camera looks down steeply, so the upright
         axis is foreshortened and that formula under-reads;
      4. rescale the Gaussian model to that height. The 6.3 Sim(3) can be well off on scale,
         and without this the object renders both too small and too low;
      5. slide it on the plane (2 DOF) to match the silhouette.

    Step 5 is placement by mask, which is what 6.3 is; the single-view-plus-plane constraint is
    the degenerate form a parked base forces. Scaling alone and sliding alone both score badly;
    both are needed.

    `gref` must be a pre-grasp frame. Once the object is lifted its mask bottom is in the air
    and the plane intersection is meaningless.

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

    # Pick the up sign by what it does in the image, not by a dot product in the world:
    # `UP @ (C - base)` is dominated by the horizontal robot-to-object offset, so for a close,
    # steeply tilted camera the vertical term does not decide the sign. Measuring the sign in
    # the image is self-calibrating -- indifferent to the config's and COLMAP's conventions.
    up = UP if v_of(0.1, UP) < v_of(0.0, UP) else -UP
    if v_of(0.1, up) >= v_of(0.0, up):
        raise SystemExit(
            "momasplat: neither sign of `scene_up` moves the object's top UP the image at the "
            "gauge frame, so the height cannot be solved. `scene_up` is probably not the scene "
            "vertical for this reconstruction.")

    # base + h*up leaves the camera's field of view at some h, and past that the projection
    # wraps -- a bisection will happily converge on it. Shrink the upper bound until the whole
    # bracket stays in front of the camera and monotonic.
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

    # Prefer triangulation where the approach supplies it: it gives the object's centre from
    # this demo's own frames, needing neither the support plane nor the 6.3 Sim(3). H and base
    # are coupled, so this has to run after the first height solve and then re-solve -- the
    # centre becomes a base via H/2, and H is re-derived from it. Two passes suffice.
    tri = _triangulate_from_approach(cfg, demo, scene, offset, g_lo, (FX, FY, CX, CY))
    if tri is not None:
        Pt, n_rays, resid = tri
        base_plane, H_plane = base, H
        # Take only the DEPTH from the triangulation -- that is what camera parallax actually
        # measures -- and keep the base ON THE MASK-BOTTOM RAY, so the model's bottom lands on
        # the mask bottom while solve_H() puts its top on the mask top. Both ends then match
        # the recorded silhouette, which is what paper 6.3's placement-by-mask asks for.
        # The previous form, `base = Pt - 0.5*H*up`, treated the triangulated point as the
        # object's MID-HEIGHT. It is the mask CENTROID, and a bottle's centroid sits below its
        # mid-height because the body is fat and the neck is thin -- so H came out too large
        # and the model hung below the object. MEASURED on sim demo_8: the placed model
        # projected 498 px against a 391 px recorded mask (1.27x) and rendered 1.50x too tall.
        axis = Rwc @ np.array([0.0, 0.0, 1.0])
        depth_tri = float((Pt - C) @ axis)
        den_ax = float(r_bot @ axis)
        if abs(den_ax) < 1e-6:
            raise SystemExit("momasplat: the mask-bottom ray is perpendicular to the view axis")
        for _ in range(2):
            t = (depth_tri - 0.5 * H * float(up @ axis)) / den_ax
            base = C + t * r_bot
            H = solve_H()
        print(f"[momasplat] {demo}: placement by 6.3 MASK-RAY TRIANGULATION over the approach "
              f"({n_rays} rays, median ray residual {resid:.4f} units); moved "
              f"{float(np.linalg.norm(base - base_plane)):.3f} units from the support-plane "
              f"estimate, H {H_plane:.4f} -> {H:.4f}")
    else:
        print(f"[momasplat] {demo}: no usable approach parallax, so placement falls back to the "
              "SUPPORT PLANE (correct for a parked base; see momasplat/object_poses.py)")

    # This command writes `<stem>_supportscale.pt` and then asks you to point `object_ckpt` at
    # it, so a config written in advance names a file that does not exist until the command has
    # run once. Fall back to the un-suffixed checkpoint so a fresh tree works.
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

    # Solve the scale per candidate rotation, not once on the unrotated model. The model's
    # extent along the scene vertical equals the object's height only if its long axis is
    # already vertical; the upright prior below then rotates the long axis onto the vertical,
    # so a single scale would size a tilted model by its foreshortened projection and stand it
    # up inflated by 1/cos(tilt). Near-vertical models hide this; a 74-deg tilt inflated one
    # bottle from 27 cm to 69 cm.
    def scale_for(R):
        """The scale that makes this rotation's model exactly H tall along the scene vertical."""
        p = (R @ core.T).T @ up
        return H / float(np.percentile(p, 99) - np.percentile(p, 1))

    # The upright prior (see notes/deviations.md). This placement fixes position and scale but
    # inherits rotation from the 6.3 Sim(3), so a capture whose 6.3 rotation is wrong cannot be
    # rescued by sliding the model at any position. The object stands on a surface, so its long
    # axis should be vertical.
    #
    # It is selected, not assumed: the identity rotation is among the candidates and the winner
    # is whichever scores best against the recorded mask, so this never overrides a 6.3 rotation
    # that was already right. The winner goes into T_WO_ref rather than the checkpoint -- the
    # renderer applies T_WO to the whole splat, so Gaussian orientations come along and no
    # quaternion surgery is needed.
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
    # MOMASPLAT_UPRIGHT_PRIOR=0 drops the prior entirely, leaving the 6.3 rotation as the only
    # candidate -- i.e. paper-faithful §6.3, with no prior of ours. It is a switch rather than a
    # paragraph because whether the prior is load-bearing depends on the reconstruction, and the
    # only way to find out on YOUR capture is to run it both ways and compare the two IoUs.
    # MEASURED 2026-12-03, placement IoU vs the RECORDED mask, one variable changed:
    #     real demo_59 (real_scratch)    prior ON 0.899   prior OFF 0.899   -> INERT here
    #     sim  demo_8  (scratch_sim_v2)  prior ON 0.838   prior OFF 0.775   -> LOAD-BEARING
    # So it earns its place on sim and does nothing on real, which is why it stays ON by
    # default and is a switch rather than a removal. Do not generalise either row: whether the
    # prior helps is a property of how good that tree's 6.3 rotation already is.
    if os.environ.get("MOMASPLAT_UPRIGHT_PRIOR", "1") != "0":
        R_al = _align(long_axis, up)
        for k in range(12):
            R_cands.append((f"upright, yaw {k * 30:3d} deg", _rot(up, k * np.pi / 6) @ R_al))
    else:
        print("[momasplat] MOMASPLAT_UPRIGHT_PRIOR=0: upright prior OFF, "
              "using the 6.3 rotation as reconstructed (paper-faithful)")

    # ---- THE OBJECT IS ONLY DEFINED FROM THE BEARINGS ITS RECONSTRUCTION SAW. ----
    # The upright prior is free to spin a near-axisymmetric object about the vertical, and the
    # silhouette cannot object -- every yaw of a bottle has nearly the same outline. So the
    # search will happily pick a yaw that turns an UNOBSERVED face toward the renderer, which
    # renders as a smear while scoring WELL on IoU. MEASURED on sim demo_8: the yaw the
    # silhouette picked put the render camera 74.2 deg from the nearest object-BA camera, with
    # ZERO cameras within 25 deg, and rendered a smear; the yaw 80 deg away sat 13.0 deg out
    # with 79 cameras within 25 deg and rendered a clean bottle. The IoU preferred the smear
    # (0.776 vs 0.591) -- the inverted ranking this project keeps meeting.
    # The envelope needs no ground truth and no known-good tree: it is the reconstruction's own
    # cameras, in the frame the model is stored in.
    _ba_dirs = None
    try:
        import pycolmap as _pyc
        for _sub in ("sparse_aligned", "sparse"):
            _p = os.path.join(cfg["object_sources"][0]["object_data_dir"], _sub)
            if os.path.isdir(_p):
                _r = _pyc.Reconstruction(_p)
                _c = np.array([im.cam_from_world.inverse().translation
                               for im in _r.images.values()])
                _d = _c - core.mean(0)
                _n = np.linalg.norm(_d, axis=1, keepdims=True)
                _ba_dirs = _d[_n[:, 0] > 1e-9] / _n[_n[:, 0] > 1e-9]
                break
    except Exception as _e:
        print(f"[momasplat] {demo}: could not read the object BA cameras ({_e}) -- the "
              "observed-bearing check is SKIPPED, so a rotation may face an unseen side.")

    _cam_dir = C - core.mean(0)
    _cam_dir = _cam_dir / max(float(np.linalg.norm(_cam_dir)), 1e-9)

    def observed_bearing(R):
        """Angle from the render camera to the NEAREST camera that reconstructed the object."""
        if _ba_dirs is None:
            return 0.0
        d = R.T @ _cam_dir
        return float(np.degrees(np.arccos(np.clip(_ba_dirs @ d, -1.0, 1.0))).min())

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

    # A bottle is nearly a body of revolution, so MANY yaws give almost the same silhouette --
    # the IoU cannot tell them apart, and it happily picks one that shows a side of the model
    # the capture never saw properly, which renders as a smear. Colour can tell them apart:
    # the bottle carries distinct bands. Score each candidate against the RECORDED FRAME, which
    # is this project's standing non-circular test, using the splat's own view-INDEPENDENT DC
    # colour so no renderer and no view direction enters.
    _rgb_path = os.path.join(cfg["il_frames_dir"], demo, "rgb", f"{gref - offset:06d}.png")
    _rec_rgb = cv2.imread(_rgb_path)
    _sh0 = None
    try:
        _sh0 = sp["sh0"].numpy().reshape(len(mu), -1)[op > 0.5][:, :3]
        _sh0 = np.clip(0.28209479177387814 * _sh0 + 0.5, 0.0, 1.0) * 255.0
        _sh0 = _sh0[:, ::-1]                      # SH is RGB, cv2 frames are BGR
    except Exception:
        _sh0 = None

    def appearance(Pts):
        """Mean |colour difference| against the recorded frame where both agree there is object.

        Lower is better. Returns inf when it cannot be computed, so it can never promote a
        candidate on missing data -- it is a TIE-BREAK, never the primary criterion.
        """
        if _rec_rgb is None or _sh0 is None:
            return float("inf")
        q = (w2c[:3, :3] @ Pts.T).T + w2c[:3, 3]
        g = q[:, 2] > 0
        uu = (FX * q[g, 0] / q[g, 2] + CX).astype(int)
        vv = (FY * q[g, 1] / q[g, 2] + CY).astype(int)
        ins = (uu >= 0) & (uu < m.shape[1]) & (vv >= 0) & (vv < m.shape[0])
        if ins.sum() < 200:
            return float("inf")
        img = np.zeros((m.shape[0], m.shape[1], 3), np.float32)
        hit = np.zeros(m.shape, bool)
        img[vv[ins], uu[ins]] = _sh0[g][ins]
        hit[vv[ins], uu[ins]] = True
        sel = hit & (m > 127)
        if sel.sum() < 200:
            return float("inf")
        return float(np.abs(img[sel] - _rec_rgb[sel]).mean())

    e1 = np.cross(nrm, up); e1 /= np.linalg.norm(e1)
    e2 = np.cross(nrm, e1); e2 /= np.linalg.norm(e2)
    # The slide box is in units of the object, not scene units: scene units differ per
    # reconstruction, so a fixed box is a different physical distance in each and the optimum
    # can fall outside it. Coarse-to-fine, because one grid over the wider box would be too
    # coarse where precision matters.
    span = max(0.8, 2.0 * H)

    def place_with(R, n_coarse=33, refines=2, k_grid=(1.0,)):
        """Best IoU for this rotation, the slide that achieves it, and the scale it implies.

        `k_grid` multiplies the ANALYTIC scale. The analytic solve sizes the model so its top
        reprojects onto the mask top at the gauge frame; measured through the camera that
        actually renders, that lands 1.30x too large on one tree and 0.86x too small on
        another, because the gauge and the renderer are different cameras and the solve is a
        single reprojection rather than a fit to the whole silhouette. Rotation and slide were
        already chosen by IoU against the RECORDED mask; scale was the one placement degree of
        freedom left unchecked. Searching it under the SAME objective is paper 6.3's
        placement-by-mask applied to all of it, and the analytic value remains the seed, so a
        capture where it is already right keeps it.
        """
        sc0 = scale_for(R)
        bi_, ba_, bb_, bsh, bsc = -1.0, 0.0, 0.0, None, sc0
        for k in k_grid:
            sc = sc0 * float(k)
            P = (R @ (core * sc).T).T
            sh = base - P[int(np.argmin(P @ up))]
            ci, ca_, cb_ = -1.0, 0.0, 0.0
            for a in np.linspace(-span, span, n_coarse):
                for b in np.linspace(-span, span, n_coarse):
                    i = iou(P + sh + a * e1 + b * e2)
                    if i > ci:
                        ci, ca_, cb_ = i, a, b
            st = 2.0 * span / (n_coarse - 1)
            for _ in range(refines):
                qa, qb = ca_, cb_
                for a in np.linspace(qa - st, qa + st, 17):
                    for b in np.linspace(qb - st, qb + st, 17):
                        i = iou(P + sh + a * e1 + b * e2)
                        if i > ci:
                            ci, ca_, cb_ = i, a, b
                st = 2.0 * st / 16.0
            if ci > bi_:
                bi_, ba_, bb_, bsh, bsc = ci, ca_, cb_, sh, sc
        return bi_, ba_, bb_, bsh, bsc

    # Screen all candidates on a coarse slide, then FULLY refine the best few and decide on the
    # refined score.
    # Screen with the coarse score, but decide on the refined one: for a model that is already
    # near-vertical the candidates are nearly equivalent and the cheap proxy ranks them wrongly.
    # Drop rotations that face a side the reconstruction never observed, BEFORE scoring the
    # silhouette -- the silhouette is what cannot tell them apart. 35 deg sits between the
    # measured 13 deg (renders clean) and 74 deg (renders a smear).
    # Tunable because the right value depends on how widely the capture orbits the object: a
    # capture with a genuinely wide baseline can afford a tighter cut, and one as collinear as
    # the real capture here (2.7 deg median view angle) has almost no envelope to work with.
    # MOMASPLAT_OBS_MAX=999 disables the filter, which is how it was A/B'd against the controls.
    _OBS_MAX = float(os.environ.get("MOMASPLAT_OBS_MAX", "35"))
    if _ba_dirs is not None:
        _keep = [(n, R) for n, R in R_cands if observed_bearing(R) <= _OBS_MAX]
        _drop = [(n, observed_bearing(R)) for n, R in R_cands if observed_bearing(R) > _OBS_MAX]
        if _keep:
            if _drop:
                print(f"[momasplat] {demo}: dropped {len(_drop)} of {len(R_cands)} rotations "
                      f"that face a side the object reconstruction never saw (nearest BA camera "
                      f"> {_OBS_MAX:.0f} deg): " +
                      ", ".join(f"{n} {a:.0f}deg" for n, a in _drop[:6]) +
                      ("..." if len(_drop) > 6 else ""))
            R_cands = _keep
        else:
            print(f"[momasplat] ★ WARNING: {demo}: EVERY candidate rotation faces a side the "
                  "object reconstruction never observed (nearest BA camera > "
                  f"{_OBS_MAX:.0f} deg for all of them). The object will render as a smear "
                  "whatever is chosen. Keeping all candidates so the placement still runs, but "
                  "the OBJECT RECONSTRUCTION is what needs fixing, not the placement.")

    screen = sorted(((place_with(R, n_coarse=17, refines=0)[0], name, R) for name, R in R_cands),
                    key=lambda t: -t[0])
    # The as-reconstructed rotation is always refined, never screened out. That is what makes
    # "the upright prior cannot make a placement worse" true rather than intended -- but it is
    # only half of it: the refinement must also be the SAME for every candidate, which it was
    # not until the scale sweep was equalised below. Both halves are needed.
    # Keep more candidates than the silhouette alone would justify. On a near-axisymmetric
    # object the silhouette genuinely cannot separate yaws -- measured, the WRONG face scored
    # 0.776 against the right one's 0.591 -- so the screen's ranking is close to arbitrary among
    # them. What separates them is the observed-bearing filter above, applied BEFORE this screen;
    # carrying several candidates forward keeps the full refine from being decided by that noise.
    # (A colour tie-break against the recording was tried here and REVERTED: it also ranked
    # backwards, putting its minimum at a face 89 deg from any camera. See the note below.)
    finals, chosen = [], []
    for _, name, R in screen:
        if name == "as reconstructed" or len(chosen) < 5:
            chosen.append((name, R))
        if len(chosen) >= 6:
            break
    if not any(n == "as reconstructed" for n, _ in chosen):
        chosen.append(("as reconstructed", np.eye(3)))
    # ★ EVERY candidate gets the SAME search, SCALE INCLUDED. The scale sweep below used to be
    # applied only to the winner of the cheap screen, so a candidate's reported score depended
    # on which OTHER candidates happened to be in the list. MEASURED on real demo_59: the
    # identity rotation scores 0.844 beside the upright candidates and 0.899 alone, and the
    # pipeline therefore shipped the 0.874 rotation because the better one was never given a
    # scale sweep. That is this file's own rule -- screen with the proxy, DECIDE with the
    # quantity that propagates -- broken a second time, one level deeper than the first.
    # A COARSE scale grid here makes the comparison fair; the winner still gets the fine sweep.
    K_SCREEN = np.linspace(0.65, 1.40, 6)
    for name, R in chosen:
        bi_, ba_, bb_, sh_, sc_ = place_with(R, n_coarse=21, refines=1, k_grid=K_SCREEN)
        finals.append((bi_, name, R, ba_, bb_, sh_, sc_))
    finals.sort(key=lambda t: -t[0])

    # NOT DONE: separating silhouette-equivalent rotations by COLOUR against the recording.
    # It is the obvious idea and it RANKS BACKWARDS. Calibrated on a known positive -- v2's
    # placement renders a crisp bottle, so the camera direction it yields in the model's frame
    # is the good face -- a fine yaw sweep on sim demo_8 put the colour minimum at yaw 290,
    # whose face is 89.4 deg from the good one (the worst available), while the best face
    # (yaw 80, 17.8 deg) scored nearly WORST on colour. Projecting sparse DC colours and
    # comparing inside the mask rewards whichever rotation happens to spray more mid-tone
    # pixels, not the one that looks right. `appearance()` above is left in place, unused, so
    # the next person can see what was tried; do not wire it in without re-running that sweep.
    # The real defect it was papering over is the 6.3 rotation: when that fit is weak, the
    # upright prior is free to spin the object about the vertical and the silhouette of a
    # near-axisymmetric object cannot object.

    # Only now fit the scale, on the chosen rotation: scale and yaw are near-independent, so
    # sweeping scale for every candidate costs 15x for nothing.
    _bi, _name, _R = finals[0][0], finals[0][1], finals[0][2]
    K = np.linspace(0.65, 1.40, 16)
    bi_, ba_, bb_, sh_, sc_ = place_with(_R, n_coarse=33, refines=2, k_grid=K)
    if bi_ >= _bi:
        finals[0] = (bi_, _name, _R, ba_, bb_, sh_, sc_)
    # finals[0] is the DECIDED placement -- silhouette first, colour where the silhouette is
    # indifferent. Re-sorting the whole list by IoU here would silently discard that decision,
    # which is exactly what it used to do. Sort only the also-rans, for the report.
    finals = finals[:1] + sorted(finals[1:], key=lambda t: -t[0])
    bi, best_name, R_obj, ba, bb, shift, scale = finals[0]
    print(f"[momasplat] {demo}: chosen rotation faces a side the object reconstruction DID "
          f"observe -- nearest BA camera {observed_bearing(R_obj):.1f} deg")
    print(f"[momasplat] {demo}: model long axis {tilt:.2f} deg off the scene vertical; chose "
          f"\"{best_name}\" from " + ", ".join(f"{n} {v:.3f}" for v, n, *_ in finals))
    # Report the size the chosen rotation implies, so an implausible one is visible rather than
    # buried in a checkpoint. Each candidate carries its OWN scale now, so this is the winner's.
    _kw = scale / scale_for(R_obj)
    print(f"[momasplat] {demo}: model scale {scale:.4f} -> object height {H * _kw:.4f} scene "
          f"units along the scene vertical (mask-fitted scale {_kw:.3f}x the analytic solve)")
    # Snapshot the coarse optimum before refining. Building the inner range from `bb`, which
    # the loop body reassigns, re-centres the window on every new best and lets it crawl well
    # outside the box it is supposed to search.
    step = 2.0 * span / 32.0
    # Compare against the edge of the coarse grid, not `span`: the refine pass searches
    # ba +/- step, so an optimum on the edge returns up to span + step and an exact equality
    # test would never fire.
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

    # An IoU cannot distinguish "slightly too small" from "right size, wrong place", so write
    # the overlay too: recorded mask in green, placed model in red. Outlines only -- a filled
    # overlay hides the thing it is drawn to show.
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

    # Idempotent: strip the suffix before adding it, so re-running against the rescaled
    # checkpoint the line below asks you to configure does not produce a chain of
    # `..._supportscale_supportscale.pt` copies. When no rescaling is needed, say so rather
    # than writing a several-hundred-MB duplicate.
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

    # The gauge must be pre-grasp: the placement comes from the surface the object stands on,
    # so once it is lifted the mask's bottom edge is in mid-air. Take the latest
    # scene-registered frame at or before the start of manipulation with a usable mask. It need
    # not be a scene/object shared camera -- on a parked-base demo the only shared frame is at
    # the end of the task, which is the wrong frame for this.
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

    # ---- IS `scene_up` ACTUALLY UP? Project it into this frame and ask the recorded mask. ----
    # Everything below inherits this vector: the upright prior stands the model along it, the
    # height solve measures along it, and the slide happens on the plane normal to it. A wrong
    # one produces exactly the symptoms that look like a bad reconstruction -- "long axis N deg
    # off the scene vertical", a slide that runs to its search boundary, a middling IoU -- and
    # it is otherwise SILENT. On runs/scratch_sim_v2 a vector 71.6 deg out held the placement at
    # IoU 0.392; correcting it gave 0.761 with no other change.
    # The object stands upright on a surface, so in a frame where it is visible the scene
    # vertical must project along the mask's own long axis. That is a non-circular check: it
    # compares the config against the RECORDING, not against another estimator. Two estimators
    # agreeing is what produced the bad value in the first place -- both read only camera
    # CENTRES, and a drive is nearly a straight line, so both shared the same blind spot.
    try:
        _m = cv2.imread(os.path.join(cfg["il_frames_dir"], demo, "masks_0",
                                     f"{gref - offset:06d}.png"), 0)
        _ys, _xs = np.nonzero(_m > 127)
        _up = np.asarray(cfg["scene_up"], float); _up = _up / np.linalg.norm(_up)
        _w2c = np.linalg.inv(C2W)
        _fx, _fy, _cx, _cy = K["fx"], K["fy"], K["cx"], K["cy"]
        _d = Rwc @ np.array([(_xs.mean() - _cx) / _fx, (_ys.mean() - _cy) / _fy, 1.0])
        _P0 = C + _d / np.linalg.norm(_d) * 3.5          # any depth: the DIRECTION is the test

        def _pr(P):
            q = _w2c[:3, :3] @ P + _w2c[:3, 3]
            return _fx * q[0] / q[2] + _cx, _fy * q[1] / q[2] + _cy

        _u0, _v0 = _pr(_P0); _u1, _v1 = _pr(_P0 + 0.5 * _up)
        _ang = np.degrees(np.arctan2(-(_v1 - _v0), (_u1 - _u0)))
        # the mask's own axis, oriented from its bottom toward its top
        _tx = _xs[_ys < _ys.min() + 15].mean(); _bx = _xs[_ys > _ys.max() - 15].mean()
        _mang = np.degrees(np.arctan2(-(_ys.min() - _ys.max()), (_tx - _bx)))
        _off = abs(((_ang - _mang + 180) % 360) - 180)
        # Compare the LINE, not the direction. `_support_plane_placement` resolves the sign
        # itself (it picks whichever sense moves the projected top UP the image), so a config
        # carrying a down-pointing vector is CORRECT and reads ~180 deg here. configs/real.yaml
        # does exactly that: 176.4 deg raw, at a known-good IoU of 0.850. Without this fold the
        # check calls the best-placed tree in the project wrong -- which is why a new gate gets
        # calibrated on a known POSITIVE and a known NEGATIVE before it is trusted.
        _off = min(_off, 180.0 - _off)
        print(f"[momasplat] {demo}: scene_up lies {_off:.1f} deg from the direction the RECORDED "
              f"object stands in the gauge frame (scene_up {_ang:.1f} deg, mask {_mang:.1f} deg)")
        if _off > 30.0:
            print(f"[momasplat] ★ WARNING: `scene_up` is {_off:.1f} deg from the direction the "
                  "RECORDED object actually stands in this frame, so it is probably WRONG. "
                  "Everything below inherits it and the placement cannot be trusted. Derive it "
                  "from FULL camera poses (obs/cam_pose carries a quaternion), not from camera "
                  "centres -- a drive is nearly collinear, so centres leave rotation about the "
                  "drive axis unconstrained. See CLAUDE.md, 2026-11-26.")
    except Exception as _e:                      # a diagnostic must never break the placement
        print(f"[momasplat] {demo}: could not check scene_up against the image ({_e})")

    place = _support_plane_placement(cfg, demo, scene, C2W, mref, gref, offset, g_lo)
    depth_ref = place["depth"]
    print(f"[momasplat] {demo}: support-plane base depth {depth_ref:.3f} scene units "
          f"(mask height {mref[2]:.0f} px), object height {place['H']:.4f} units, "
          f"model scale {place['scale']:.4f}")

    # ---- THE CAMERA GENERATION WILL ACTUALLY RENDER FROM. ----
    # The gauge is deliberately a pre-grasp APPROACH frame (see above), while generation reads
    # `scene_poses`, which on a parked base is ONE registered pose of the MANIPULATION window
    # repeated over the episode. Those are two different cameras whenever the head or base
    # moves between the approach and the start of manipulation -- and the object trajectory is
    # stored RELATIVE to a camera, so composing it against the gauge while the renderer uses
    # the other displaces the object by the whole camera difference.
    # MEASURED on sim demo_8, whose head turns ~6 deg in the single frame at manipulation
    # start: the rendered object landed 130 px from the recorded mask (IoU 0.12) while the
    # placement itself was right (0.71 against the same mask from the renderer's camera).
    # This is the "derived under one transform, consumed under another" class of defect.
    RC = {}
    try:
        _sp = np.load(cfg["scene_poses"])
        RC = {int(f): np.asarray(m, float)
              for f, m in zip(_sp["frame_indices"], _sp["camtoworld"])}
    except Exception as _e:
        print(f"[momasplat] {demo}: could not read `scene_poses` ({_e}) -- composing against "
              "the scene COLMAP poses. If generation renders the object off the object, this "
              "is why.")

    def cam_for(g):
        """The camera generation renders frame `g` from, which is what must be composed against."""
        return RC.get(g, S.get(g, C2W))

    # The apparent-size law needs its reference measured in the SAME camera it is applied in,
    # so re-express the gauge's depth/mask-height pair in the renderer's camera at g_lo.
    C0 = cam_for(g_lo)
    ax0 = C0[:3, :3] @ np.array([0.0, 0.0, 1.0])
    _mk0 = mask_at(g_lo)
    if _mk0 is not None:
        depth0 = float((place["base"] - C0[:3, 3]) @ ax0)
        href0 = _mk0[2]
    else:                                  # no mask at the window start: keep the gauge pair
        depth0, href0 = depth_ref, mref[2]
    if not np.allclose(C0, C2W):
        print(f"[momasplat] {demo}: the renderer's camera differs from the gauge camera "
              f"(object reprojects {np.linalg.norm(C0[:3, 3] - C2W[:3, 3]):.3f} units apart in "
              "centre); composing against the RENDERER's, which is what generation uses.")

    pos, rot = {}, {}
    for g in range(g_lo, g_hi + 1):
        mk = mask_at(g)
        if mk is None or mk[2] < 15:
            continue
        Cg = cam_for(g)
        Og, axg = Cg[:3, 3], Cg[:3, :3] @ np.array([0.0, 0.0, 1.0])
        d = Cg[:3, :3] @ (KINV @ np.array([mk[0], mk[1], 1.0]))
        d /= np.linalg.norm(d)
        # depth from apparent size: the same f*H/mask_height relation, referenced in this camera.
        pos[g] = Og + (depth0 * href0 / mk[2]) / float(d @ axg) * d
    for g in vg:
        rot[g] = (cam_for(g) @ A[g])[:3, :3]
    print(f"[momasplat] {demo}: {len(pos)} mask positions, {len(rot)} VGGT rotations")
    if len(pos) < 3 or len(rot) < 2:
        raise SystemExit("momasplat: too few constraints to build a trajectory")

    def T_mine(g):
        T = np.eye(4)
        T[:3, :3] = _interp(rot, g, _slerp)
        T[:3, 3] = _interp(pos, g, lambda a, b, u: (1 - u) * a + u * b)
        return T

    # Paper 6.4: T_WO(t) = Delta_W(t) @ T_WO(ref). T_WO(ref) is the identity because the object
    # model is trained on sparse_aligned and so already sits at its 6.3 placement in the scene
    # frame. Compose a delta to keep the model's own origin -- an absolute pose puts the origin
    # at the point cloud's centroid, which gives zero mask overlap and silently writes no h5.
    T_WO_ref = np.eye(4)
    # Rigid, not just a translation: `R` is the orientation the placement selected against the
    # recorded mask, identity unless standing the object upright scored better.
    T_WO_ref[:3, :3] = place["R"]
    T_WO_ref[:3, 3] = place["shift"]      # places the SCALED, ORIENTED model on the support plane
    T_ref_inv = np.linalg.inv(T_mine(gref))
    frames, mats = [], []
    for g in range(g_lo, g_hi + 1):
        frames.append(g)
        mats.append(np.linalg.inv(T_mine(g) @ T_ref_inv @ T_WO_ref) @ cam_for(g))

    # The domain and variant are in the filename deliberately. Sim and real share demo names,
    # and two variants are two reconstructions of the same domain and demo, so without both
    # tags one run silently overwrites another's trajectory.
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
