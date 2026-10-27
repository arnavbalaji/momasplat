"""Check a finished run for the two defects that are INVISIBLE AT THE ORIGIN POSE.

    bin/momasplat verify --run real_scratch_camfix

★ WHY THIS EXISTS. On 2026-10-19 a novel-viewpoint video was delivered in which the gripper
  reached straight past the bottle. The origin pose had been checked against the recording and
  looked right; robot-mask coverage was healthy on every pose. Neither can see the defect,
  because both the causes -- the head being reverted after the camera delta was captured, and the
  novel camera rotating about a guessed base position -- produce an error that is EXACTLY ZERO at
  dx=dy=dyaw=0 and grows with the move. **Coverage is not coherence.**

THE MEASUREMENT. The gripper HOLDS the object for most of the task, so in a correct composite the
object's silhouette must sit on the robot. We measure the distance from the rendered object's
centroid to the nearest rendered robot pixel, using:
  - the robot mask the pipeline itself wrote (exact, not a detector), and
  - the object segmented by hue in the composite.
★ THE ORIGIN POSE IS THE CALIBRATION. It is a known positive -- it reproduces the recording -- so
  its score is the reference, and every novel pose is judged against it rather than against an
  invented threshold. A detector that fires on nothing and one that fires on everything are the
  same failure; this prints the object's pixel count so a failed segmentation is visible.
"""
from __future__ import annotations
import glob
import os

import numpy as np

def _object_mask_from_layer(frames_pose_dir, frame_idx):
    """The OBJECT LAYER the compositor itself rendered -- `<frame>_object.png`, RGBA.

    ★ USE THIS, NOT A COLOUR DETECTOR. The first version of this check segmented the object by
      hue and picked up the orange fruit, a red book and the yellow floor: 81-85k "object"
      pixels against the bottle's ~25k, which scored the ORIGIN pose at 800 px and declared a
      run with a visibly detached gripper "coherent". The pipeline already saves the exact
      layer; there is no reason to guess at it.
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
        d = cv2.distanceTransform(1 - rob, cv2.DIST_L2, 3)
        # ★ CARRY THE ROBOT COVERAGE. The gap below is "distance to the NEAREST robot pixel",
        #   which goes to zero for ANY object position once the arm fills the frame -- so the
        #   coverage is what says whether the gap means anything at all.
        out.append((float(d[int(ys.mean()), int(xs.mean())]), npx, float(rob.mean())))
    return out or None


def _appearance_vs_recording(run_dir, demo):
    """Does the ORIGIN pose actually LOOK like the recording?

    ★★★★★ WHY THIS EXISTS. The coherence check below asks only whether the rendered object sits
      on the rendered robot. It is blind to APPEARANCE, and on 2026-10-26 it passed FOUR poses as
      "coherent" whose scene rendered BLACK and whose object was a rainbow smear -- the splat's
      opacities had collapsed (every Gaussian <= 2% alpha, a checkpoint taken on an opacity
      reset). A gate that approves a black video is worse than no gate.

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
        results.append((yaw, float(np.mean([x for x, _, _ in g])),
                        int(np.mean([n for _, n, _ in g])), lab,
                        float(np.mean([c for _, _, c in g]))))
    if not results:
        # ★ SAY WHY, not "no object segmented?". The usual cause is mundane and fixable: the
        #   run had `save_frames: false`, so `frames/<demo>/<pose>/<frame>_object.png` -- the
        #   object layer this check reads -- was never written. base.yaml now ships it ON for
        #   BOTH domains for exactly this reason: it used to be off in base.yaml and on only in
        #   real.yaml, so the release's advertised check ran on real and refused on sim. A run
        #   made before that change, or one that turned it off deliberately, still lands here.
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
            print("[momasplat] That layer is what this check reads -- see docs/KNOWN_ISSUES.md.")
        return 1

    origin = [r for r in results if abs(r[0]) < 1e-6]
    ref = origin[0][1] if origin else None
    print(f"\n[momasplat] OBJECT-TO-GRIPPER COHERENCE  ({run_dir})")
    print("            distance from the rendered object's centroid to the nearest robot pixel")
    if ref is None:
        print("            ★ NO ORIGIN POSE IN THIS RUN -- there is no calibration, so these")
        print("              numbers have no reference. Generate the origin too.")
    else:
        print(f"            origin = {ref:.0f} px, and that is the reference (it reproduces "
              "the recording)")
    # ★ JUDGE THE GAP AGAINST THE OBJECT'S OWN SIZE, NOT AN INVENTED PIXEL NUMBER. The
    #   equivalent radius sqrt(area/pi) is the natural scale: a gap of one radius means the
    #   gripper has slipped off the object entirely. A fixed cutoff cannot survive a change of
    #   resolution, object or camera distance -- and the first version of this, 2.5x the origin,
    #   flagged a 37 px pose that is visibly fine next to a 404 px one that is visibly broken.
    #   Calibration points, all looked at: origin 10-12 px good; 18 and 37 px good; 90 px
    #   marginal (fingers just above the bottle); 404 and 434 px plainly wrong.
    # ★★★★★ AND THE GAP IS MEANINGLESS ONCE THE ARM FILLS THE FRAME. This check passed two
    #   poses -- +12.2 deg at 21 px and +15.1 deg at 19 px, BETTER than a visibly good 47 px
    #   pose -- in which the arm covers the whole picture and the gripper is nowhere near the
    #   bottle. LOOKED AT THEM: the bottle sits at the frame edge, unheld.
    #   WHY: the gap is the distance to the NEAREST ROBOT PIXEL, so when the robot covers 21% of
    #   the frame instead of 8%, every point is near the robot and the metric CANNOT FAIL.
    #   ★ THE TELL IS THE INVERTED RANKING, which this project has now seen three times (the
    #     arm-visibility gate, the hue detector, this): THE TWO WORST POSES HAD THE SMALLEST
    #     GAPS. When the score improves as the output gets worse, the score is degenerate.
    #   CALIBRATED ON POSES I LOOKED AT, as this project requires -- robot coverage relative to
    #   the origin's: good 0.91x / 0.95x / 1.00x, broken 1.68x / 2.21x / 2.72x. The cut is 1.4x,
    #   and above it the honest verdict is "I cannot judge this", NOT "coherent".
    cov0 = None
    for yaw, gap, npx, lab, cov in results:
        if abs(yaw) < 1e-6:
            cov0 = cov
    # ★ APPEARANCE FIRST. If the origin does not look like the recording, nothing below means
    #   anything -- the coherence numbers stay small on a black frame.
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
            print("            ★★ THE ORIGIN DOES NOT LOOK LIKE THE RECORDING. At dx=dy=dyaw=0 it")
            print("               should reproduce it. A ratio far from 1 means the SCENE SPLAT is")
            print("               wrong, not the placement -- check the checkpoint's opacities")
            print("               (sigmoid(opacities).max(); a collapsed splat renders black and")
            print("               every checkpoint on an opacity reset is collapsed). The")
            print("               coherence table below CANNOT see this.")
        elif dm > 60:
            print("            ★ the origin differs a lot from the recording (mean|diff| > 60) --")
            print("              LOOK at a frame before trusting the table below.")

    print(f"\n{'rendered yaw':>13} {'object px':>10} {'gap px':>8} {'gap/radius':>11} "
          f"{'robot cov':>10}   verdict")
    bad = 0
    degen = 0
    for yaw, gap, npx, lab, cov in sorted(results, key=lambda r: abs(r[0])):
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
            v = "★ CANNOT JUDGE -- the arm fills the frame; LOOK at it"
            degen += 1
        elif frac <= 1.0:
            v = "coherent" if frac <= 0.5 else "marginal -- look at it"
        else:
            v = "★ DECOUPLED -- the gripper is off the object"
            bad += 1
        print(f"{yaw:>12.1f}° {npx:>10} {gap:>8.0f} {frac:>11.2f} {covs:>10}   {v}")
    if degen:
        print(f"\n[momasplat] {degen} pose(s) render the arm over {1.4:.1f}x as much of the frame "
              "as the origin does.\n            The camera has moved INTO the arm, so the gap "
              "below is small for any object\n            position and this check cannot "
              "discriminate. Do NOT read those as passes.")
    # ★ OCCLUSION IS THIS CHECK'S BLIND SPOT. "The object's centroid is on the robot" is also
    #   true when the ARM HIDES THE OBJECT, which scores a perfect 0 px. Flag a pose whose object
    #   silhouette has shrunk a lot against the origin so it is not read as a clean pass.
    if ref is not None and origin:
        n0 = origin[0][2]
        for yaw, gap, npx, lab, _cov in results:
            if abs(yaw) > 1e-6 and n0 and npx < 0.55 * n0:
                print(f"\n[momasplat] NOTE: at {yaw:+.1f}° the object is only {100*npx/n0:.0f}% of "
                      "its origin size -- the arm may be occluding it. A hidden object scores a\n"
                      "            perfect gap, so look at this one before calling it good.")
    if bad:
        print(f"\n[momasplat] {bad} pose(s) look decoupled. This is invisible at the origin and "
              "invisible in\n            robot-coverage numbers -- see docs/KNOWN_ISSUES.md "
              '"Two defects that are\n            invisible at the origin pose".')
    else:
        print("\n[momasplat] every novel pose tracks the origin. Still LOOK at one video.")
    return 0
