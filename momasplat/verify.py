"""Check a finished run for the two defects that are INVISIBLE AT THE ORIGIN POSE.

    bin/momasplat verify --run real_scratch_camfix

Checks a finished run for defects that are exactly zero at the origin pose and grow with the
size of the viewpoint change, so neither the origin nor robot-mask coverage can see them. The
failure they produce is a gripper that reaches past the object while every other number looks
healthy: coverage is not coherence.

THE MEASUREMENT. The gripper HOLDS the object for most of the task, so in a correct composite the
object's silhouette must sit on the robot. We measure the distance from the rendered object's
centroid to the nearest rendered robot pixel, using:
  - the robot mask the pipeline itself wrote (exact, not a detector), and
  - the object segmented by hue in the composite.
The origin pose is the calibration. It is a known positive -- it reproduces the recording --
so every novel pose is judged against its score rather than against an invented threshold. The
object's pixel count is printed too, so a failed segmentation is visible rather than silent.
"""
from __future__ import annotations
import glob
import os

import numpy as np

# The signed vertical offset that calls a pose "gripper above the object". Calibrated on
# poses that were looked at: good ones measure +4 to +6 px and broken ones -20 to -33.
# MOMASPLAT_VERT_CUT loosens it, which is how the all-clear branch below gets exercised --
# no run on this machine is clean enough to reach it otherwise.
_VERT_CUT = float(os.environ.get("MOMASPLAT_VERT_CUT", "-12.0"))

def _object_mask_from_layer(frames_pose_dir, frame_idx):
    """The OBJECT LAYER the compositor itself rendered -- `<frame>_object.png`, RGBA.

    Reads the compositor's own object layer rather than segmenting by colour -- a hue detector
    here picks up any similarly coloured object in the scene and scores a detached gripper as
    coherent.
    """
    import cv2
    p = os.path.join(frames_pose_dir, f"{frame_idx:06d}_object.png")
    if not os.path.exists(p):
        return None, 0
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.shape[2] < 4:
        return None, 0
    m = (im[:, :, 3] > 127).astype(np.uint8)
    return (m if m.sum() else None), int(m.sum())


def _pose_gap(mask_dir, frames_pose_dir, fracs):
    import cv2
    masks = sorted(glob.glob(os.path.join(mask_dir, "*_robot_mask.npy")))
    if not masks:
        return None
    idxs = [int(os.path.basename(m).split("_")[0]) for m in masks]
    out = []
    for fr in fracs:
        k = idxs[min(int(fr * len(idxs)), len(idxs) - 1)]
        mk = os.path.join(mask_dir, f"{k:06d}_robot_mask.npy")
        rob = (np.load(mk) > 0).astype(np.uint8)
        if rob.sum() == 0:
            continue
        obj, npx = _object_mask_from_layer(frames_pose_dir, k)
        if obj is None or npx < 200:
            continue
        ys, xs = np.nonzero(obj)
        ocy, ocx = float(ys.mean()), float(xs.mean())
        d = cv2.distanceTransform(1 - rob, cv2.DIST_L2, 3)
        # The SIGNED VERTICAL offset to the nearest robot pixel, which the unsigned gap above
        # cannot express. Negative means the robot sits ABOVE the object -- the "gripper floats
        # over the cap" defect. Calibrated on four poses that were looked at, same run:
        #     origin   gap  6.7  vertical  +6.2     good
        #     -2.8 deg gap 54.3  vertical  +4.1     good
        #    +12.2 deg gap 34.1  vertical -33.4     BROKEN
        #    +15.1 deg gap 29.8  vertical -20.0     BROKEN
        # Note the gap RANKS THESE BACKWARDS -- the good -2.8 deg pose has the largest gap of
        # the four. The sign of the vertical offset separates them cleanly where the gap does
        # not, which is the same degeneracy that made this check pass broken poses before.
        ry, rx = np.nonzero(rob)
        dy = float(ry[int(np.argmin(np.hypot(rx - ocx, ry - ocy)))] - ocy)
        out.append((float(d[int(ocy), int(ocx)]), npx, float(rob.mean()), dy))
    return out or None


def _appearance_vs_recording(run_dir, demo):
    """Does the ORIGIN pose actually LOOK like the recording?

The coherence check below asks only whether the rendered object sits on the rendered robot,
    which is blind to appearance: it will pass a run whose scene renders black. This compares
    the origin pose against the recording instead.

    At dx=dy=dyaw=0 the generated episode is the same physical event from the same place, so the
    RECORDING is the reference and nothing else is needed -- no ground truth, no segmentation.
    Frames are matched BY FILENAME: the compositor writes `frames/<demo>/<pose>/<k>.jpg` and the
    per-demo recorded frame is `<il_frames_dir>/<demo>/rgb/<k>.png`, both keyed by local index.
    """
    import cv2, yaml
    cfgp = os.path.join(run_dir, "config.yaml")
    if not os.path.isfile(cfgp):
        return None
    try:
        il = (yaml.safe_load(open(cfgp)) or {}).get("il_frames_dir")
    except Exception:
        return None
    if not il:
        return None
    gen_dir = os.path.join(run_dir, "frames", demo, "0_0_0_0")
    rec_dir = os.path.join(il, demo, "rgb")
    if not (os.path.isdir(gen_dir) and os.path.isdir(rec_dir)):
        return None
    gens = sorted(glob.glob(os.path.join(gen_dir, "[0-9]*.jpg")))
    if not gens:
        return None
    rows = []
    for g in gens[:: max(1, len(gens) // 6)][:6]:
        k = os.path.splitext(os.path.basename(g))[0]
        r = os.path.join(rec_dir, f"{k}.png")
        if not os.path.exists(r):
            continue
        gi, ri = cv2.imread(g), cv2.imread(r)
        if gi is None or ri is None or gi.shape != ri.shape:
            continue
        rows.append((float(gi.mean()), float(ri.mean()),
                     float(np.abs(gi.astype(np.int16) - ri.astype(np.int16)).mean())))
    if not rows:
        return None
    gm = float(np.mean([r[0] for r in rows]))
    rm = float(np.mean([r[1] for r in rows]))
    dm = float(np.mean([r[2] for r in rows]))
    return gm, rm, dm, len(rows)


def run(run_dir: str) -> int:
    if not os.path.isdir(run_dir):
        raise SystemExit(f"momasplat: no such run directory: {run_dir}")
    h5s = sorted(glob.glob(os.path.join(run_dir, "h5_saved", "*.h5")))
    if not h5s:
        print(f"[momasplat] no generated demos in {run_dir}/h5_saved/")
        return 1
    rr = os.path.join(run_dir, "rendered_robot")
    demos = [d for d in sorted(os.listdir(rr))] if os.path.isdir(rr) else []
    if not demos:
        print("[momasplat] no rendered_robot/ -- cannot check coherence")
        return 1
    demo = demos[0]
    pose_dirs = [d for d in sorted(os.listdir(os.path.join(rr, demo)))
                 if os.path.isdir(os.path.join(rr, demo, d))]
    fr_root = os.path.join(run_dir, "frames", demo)
    fracs = [0.45, 0.65, 0.85]

    results = []
    for h in h5s:
        lab = os.path.basename(h).split("_pose_", 1)[-1][:-3]
        tail = lab.split("_")[-1]
        match = None
        for d in pose_dirs:
            try:
                if abs(float(d.split("_")[-1]) - float(tail)) < 1e-3:
                    match = d
                    break
            except ValueError:
                continue
        if match is None:
            continue
        g = _pose_gap(os.path.join(rr, demo, match), os.path.join(fr_root, lab), fracs)
        if not g:
            continue
        yaw = 0.0 if lab == "0_0_0_0" else np.degrees(float(tail))
        results.append((yaw, float(np.mean([x for x, _, _, _ in g])),
                        int(np.mean([n for _, n, _, _ in g])), lab,
                        float(np.mean([c for _, _, c, _ in g])),
                        float(np.median([v for _, _, _, v in g]))))
    if not results:
        # Name the usual cause rather than just reporting no object: the run had
        # `save_frames: false`, so the object layer this reads was never written.
        cfgp = os.path.join(run_dir, "config.yaml")
        saved = None
        if os.path.isfile(cfgp):
            try:
                import yaml as _y
                saved = _y.safe_load(open(cfgp)).get("save_frames")
            except Exception:
                pass
        if saved is False:
            print("[momasplat] cannot check this run: it was generated with `save_frames: false`,")
            print("[momasplat] so the per-frame object layer was never written. Re-run with")
            print("[momasplat]     bin/momasplat generate ... --set save_frames=true")
            print("[momasplat] (base.yaml ships it ON for both domains; this run predates that, "
                  "or turned it off.)")
        else:
            print(f"[momasplat] could not measure any pose: no "
                  f"frames/<demo>/<pose>/<frame>_object.png under {run_dir}.")
            print("[momasplat] That layer is what this check reads -- see docs/troubleshooting.md.")
        return 1

    origin = [r for r in results if abs(r[0]) < 1e-6]
    ref = origin[0][1] if origin else None
    print(f"\n[momasplat] OBJECT-TO-GRIPPER COHERENCE  ({run_dir})")
    print("            distance from the rendered object's centroid to the nearest robot pixel")
    if ref is None:
        print("            no origin pose in this run -- there is no calibration, so these")
        print("              numbers have no reference. Generate the origin too.")
    else:
        print(f"            origin = {ref:.0f} px, and that is the reference (it reproduces "
              "the recording)")
    # Judge the gap against the object's own size. The equivalent radius sqrt(area/pi) is the
    # natural scale -- a gap of one radius means the gripper has left the object entirely --
    # and a fixed pixel cutoff cannot survive a change of resolution, object or camera
    # distance.
    # The gap is meaningless once the arm fills the frame: it has passed poses at 19-21 px,
    # better than a visibly good 47 px pose, in which the gripper was nowhere near the object.
    # When the robot covers a fifth of the frame instead of a twelfth, every point is near the
    # robot and the metric cannot fail -- the tell was that the two worst poses scored the
    # smallest gaps. The cut is 1.4x the origin's coverage, calibrated on poses that were
    # looked at: good 0.91/0.95/1.00x, broken 1.68/2.21/2.72x. Above it the honest answer is
    # that the check cannot judge the pose, not that the pose is fine.
    cov0 = None
    for yaw, gap, npx, lab, cov, _dy in results:
        if abs(yaw) < 1e-6:
            cov0 = cov
    # Appearance first: if the origin does not look like the recording then nothing below
    # means anything, because the coherence numbers stay small on a black frame.
    ap = _appearance_vs_recording(run_dir, demo)
    if ap is None:
        print("            appearance vs the recording: NOT CHECKED (need the origin pose's "
              "saved frames and the per-demo recorded frames)")
    else:
        gm, rm, dm, n = ap
        ratio = gm / rm if rm > 1e-6 else 0.0
        print(f"            appearance at the origin, over {n} frames: generated mean "
              f"{gm:.1f} vs recording {rm:.1f}  ({ratio:.2f}x),  mean|diff| {dm:.1f}")
        if ratio < 0.6 or ratio > 1.6:
            print("            the origin does not look like the recording. At dx=dy=dyaw=0 it")
            print("               should reproduce it. A ratio far from 1 means the SCENE SPLAT is")
            print("               wrong, not the placement -- check the checkpoint's opacities")
            print("               (sigmoid(opacities).max(); a collapsed splat renders black and")
            print("               every checkpoint on an opacity reset is collapsed). The")
            print("               coherence table below CANNOT see this.")
        elif dm > 60:
            print("            the origin differs a lot from the recording (mean|diff| > 60) --")
            print("              LOOK at a frame before trusting the table below.")

    print(f"\n{'rendered yaw':>13} {'object px':>10} {'gap px':>8} {'gap/radius':>11} "
          f"{'vert px':>9} {'robot cov':>10}   verdict")
    bad = 0
    degen = 0
    usable = 0
    high = 0
    for yaw, gap, npx, lab, cov, dy in sorted(results, key=lambda r: abs(r[0])):
        rad = float(np.sqrt(npx / np.pi))
        frac = gap / rad if rad > 0 else float("inf")
        rel = (cov / cov0) if cov0 else None
        covs = f"{100*cov:.1f}%"
        if rel is not None and abs(yaw) > 1e-6:
            covs += f" {rel:.1f}x"
        if ref is None:
            v = ""
        elif abs(yaw) < 1e-6:
            v = "reference"
        elif rel is not None and rel > 1.4:
            v = "CANNOT JUDGE -- the arm fills the frame; look at it"
            degen += 1
        elif dy < _VERT_CUT:
            # The gripper is ABOVE the object. Calibrated on looked-at poses: good +4 to +6,
            # broken -20 to -33. The unsigned gap ranks these BACKWARDS, so this catches what
            # it cannot.
            v = "GRIPPER ABOVE THE OBJECT -- look at it"
            high += 1
        elif frac <= 1.0:
            v = "coherent" if frac <= 0.5 else "marginal -- look at it"
            usable += 1
        else:
            v = "DECOUPLED -- the gripper is off the object"
            bad += 1
        print(f"{yaw:>12.1f}° {npx:>10} {gap:>8.0f} {frac:>11.2f} {dy:>+9.1f} {covs:>10}   {v}")
    if high:
        print(f"\n[momasplat] {high} pose(s) render the nearest robot pixel ABOVE the object's "
              "centre.\n            That is the 'gripper floats over the cap' defect: on this "
              "capture it was a\n            head-tilt calibration error (`head2_calib_deg`). "
              "Good poses measure +4 to +6 px\n            here and broken ones -20 to -33; the "
              "unsigned gap does NOT separate them.")
    if degen:
        print(f"\n[momasplat] {degen} pose(s) render the arm over {1.4:.1f}x as much of the frame "
              "as the origin does.\n            The camera has moved INTO the arm, so the gap "
              "below is small for any object\n            position and this check cannot "
              "discriminate. Do NOT read those as passes.")
    # Occlusion is this check's blind spot: "the object is on the robot" is also true when the
    # arm hides it, which scores a perfect 0 px. Flag a pose whose object silhouette has shrunk
    # sharply against the origin so it is not read as a clean pass.
    if ref is not None and origin:
        n0 = origin[0][2]
        for yaw, gap, npx, lab, _cov, _dy in results:
            if abs(yaw) > 1e-6 and n0 and npx < 0.55 * n0:
                print(f"\n[momasplat] NOTE: at {yaw:+.1f}° the object is only {100*npx/n0:.0f}% of "
                      "its origin size -- the arm may be occluding it. A hidden object scores a\n"
                      "            perfect gap, so look at this one before calling it good.")
    if bad:
        print(f"\n[momasplat] {bad} pose(s) look decoupled. This is invisible at the origin and "
              "invisible in\n            robot-coverage numbers -- see docs/troubleshooting.md "
              '"Two defects that are\n            invisible at the origin pose".')
    # The closing line used to read "every novel pose tracks the origin" whenever `bad` was
    # zero, ignoring the gripper-above and cannot-judge counters -- so a run this very check
    # had just flagged got an all-clear on its last line, which is the line a reader keeps.
    # Count what is usable instead of what is not.
    flagged = bad + high + degen
    novel = sum(1 for yaw, *_ in results if abs(yaw) > 1e-6)
    if flagged:
        print(f"\n[momasplat] {usable} of {novel} novel pose(s) look usable; {flagged} need "
              "looking at before you send anything.")
        print("[momasplat] Send only the poses that pass, and say which were rejected and why. "
              "The yield here\n            is normally about one usable novel viewpoint in "
              "three, so this is not a failure.")
    elif novel:
        print(f"\n[momasplat] all {novel} novel pose(s) track the origin. Still LOOK at one "
              "video.")
    else:
        print("\n[momasplat] only the origin pose is present, so there is nothing to compare. "
              "Run `generate` with --samples > 1 for novel viewpoints.")
    return 0
