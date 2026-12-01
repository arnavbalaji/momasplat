"""Derive `scene_up` and `scene_units_per_metre` for a scene reconstruction.

★★★★★ WHY THIS COMMAND EXISTS, AND WHY IT IS NOT OPTIONAL.
    `scene_up` is the most dangerous value in a generation config: a reader derives their own and
    NOTHING DOWNSTREAM CAN TELL THEM IT IS WRONG. On runs/scratch_sim_v2 a scene_up that was
    71.6 deg off held the object placement at IoU 0.395 while every stage reported success; the
    corrected vector took the same tree to 0.761 with no code change. Before this command the
    release told a reader to derive the value and shipped no way to do it.

    A NEW SCENE COLMAP IS A NEW ARBITRARY GAUGE. scene_up, scene_units_per_metre and the 6.3
    object->scene Sim(3) are all expressed in it, so re-running the scene step INVALIDATES the
    values in an existing config even though nothing visible changes. Run this after every scene
    reconstruction and paste what it prints.

THE ESTIMATOR, AND WHY IT IS THIS ONE.
    The base drives on a floor, so NAV camera centres are coplanar and the smallest
    right-singular direction of that cloud IS the scene vertical. Only POSITIONS are used, so no
    quaternion convention enters -- which is what makes it reproducible. Three other estimators
    were tried and all three failed their calibration (full-pose composition from obs/cam_pose:
    20.3 deg off; dominant-plane RANSAC on the point cloud: 51 deg off, it finds WALLS because
    the table is textureless); they are recorded in CLAUDE.md so nobody re-runs them.

    ★ MANIPULATION CAMERAS MUST BE EXCLUDED. They sit at a different place and a DIFFERENT TORSO
      HEIGHT, which tilts the plane. Pooling them is exactly how scratch_sim_v2 went 71.6 deg
      wrong. This command selects nav clips only, by the MEASURED global->local frame mapping.

★★★★★ THE PRECONDITION GATE IS THE POINT. The estimator is only valid when the camera cloud is
    actually planar, and a wrong COLMAP camera (focal) warps the reconstruction enough that a
    floor-driving robot's path is NOT planar. CALIBRATED ON KNOWN-GOOD AND KNOWN-BAD MODELS THAT
    BOTH EXIST ON DISK:

        model                       3rd/1st sv   out-of-plane rms   estimator error   placement
        scratch_sim_v2 (wrong cam)    0.1913         0.6422 u        **73 deg**        IoU 0.395
        ARM A    (camera corrected)   0.0217         0.0767 u          0.1 deg         IoU 0.817
        scratch_sim_full (reference)  0.0216         0.0723 u          --              --

    So the gate at 0.05 discriminates by ~4x on both sides, and it REFUSES rather than guessing.
    A scene_up that is silently 25-70 deg off is the single most expensive defect this project
    has had; a tool that says "I cannot derive this" is the correct output in that case.

THE SIGN IS LEFT UNRESOLVED ON PURPOSE. `_support_plane_placement` resolves it itself, from the
    direction that moves the projected object top UP the image -- self-calibrating and
    indifferent to this value's sign. configs/real.yaml legitimately carries a DOWN-pointing
    vector for that reason. Do not "fix" the sign here.

VALIDATION IS NON-CIRCULAR AND LIVES IN `object-poses`, which prints, on every run, the angle
    between scene_up and the direction the RECORDED object stands in the image, and warns past
    30 deg. Calibrated the same way: v2 corrected 0.6 deg (IoU 0.761), ARM A 0.1 deg,
    real_scratch 3.6 deg (IoU 0.850), v2's OLD BAD VALUE 57.0 deg (IoU 0.392). Always read it.
"""
import os
import glob
import json

import numpy as np

# Calibrated above: good models land at 0.0216-0.0217, the known-bad one at 0.1913.
PLANARITY_MAX = 0.05


def _sparse_dir(colmap_dir: str) -> str:
    """The sparse model to read, preferring the promoted one.

    COLMAP writes one directory per model it finds, numbered in DISCOVERY order and not by
    quality -- sparse/0 is often a degenerate fragment (7 images, 0 points, while sparse/1 held
    the real 2223-image reconstruction on ARM A). The scene step promotes the best model to
    sparse/0, but a model built by hand may not have been promoted, so pick by registered image
    count rather than trusting the number.
    """
    import pycolmap

    cands = sorted(glob.glob(os.path.join(colmap_dir, "sparse", "*")))
    cands = [c for c in cands if os.path.isdir(c)
             and (os.path.exists(os.path.join(c, "images.bin"))
                  or os.path.exists(os.path.join(c, "images.txt")))]
    if not cands:
        raise SystemExit(
            f"momasplat: no sparse model under {colmap_dir}/sparse -- run "
            "`reconstruct --step scene` first.")
    best, best_n = None, -1
    for c in cands:
        try:
            n = len(pycolmap.Reconstruction(c).images)
        except Exception:
            continue
        if n > best_n:
            best, best_n = c, n
    if best is None:
        raise SystemExit(f"momasplat: no readable sparse model under {colmap_dir}/sparse")
    if len(cands) > 1:
        print(f"[momasplat] {len(cands)} sparse models present; using {os.path.basename(best)} "
              f"({best_n} registered images), which is the largest.")
    return best


def _nav_blocks(processed: str, raw: str, meta: dict) -> dict:
    """{demo: (block_start, n_frames, h5_path)} for the NAV clips only.

    ★ THE GLOBAL->LOCAL MAPPING IS MEASURED, NOT REASONED ABOUT (CLAUDE.md 2026-11-27, settled by
      matching shared_frames_merged/<global>.png against il_frames_padded/<demo>/rgb/<local>.png):
          nav clip   block_start = rng[0] - 6, and only its NAV portion is extracted
          man demo   block_start = rng[2] - man_start_index
      The naive min(rng) mapping attaches the WRONG pose to every nav frame, and nav is ~81% of
      a scene image list, so anything averaged over it is garbage.
    """
    import h5py

    gp = os.path.join(processed, "global_start_end_frames.json")
    if not os.path.isfile(gp):
        raise SystemExit(f"momasplat: {gp} is missing -- run `reconstruct --step prep` first.")
    g = json.load(open(gp))
    nav = set(meta.get("nav", []))
    if not nav:
        raise SystemExit(
            "momasplat: the staged metadata lists no navigation clips. scene_up needs them: "
            "the nav drive is what makes the camera cloud planar. Stage nav clips in the "
            "reconstruction's raw/metadata.json (see configs/recon_scratch_sim_v2.yaml).")

    blocks = {}
    for d, v in g.items():
        if d not in nav:
            continue
        hp = os.path.join(raw, d + ".h5")
        if not os.path.isfile(hp):
            continue
        n = len(glob.glob(os.path.join(processed, "il_frames_padded", d, "rgb", "*.png")))
        if n == 0:
            continue
        blocks[d] = (int(v[0]) - 6, n, hp)
    return blocks


def derive(colmap_dir: str, processed: str, raw: str, meta: dict,
           min_cameras: int = 50) -> dict:
    import h5py
    import pycolmap

    model = _sparse_dir(colmap_dir)
    rec = pycolmap.Reconstruction(model)
    blocks = _nav_blocks(processed, raw, meta)
    print(f"[momasplat] model {model}: {len(rec.images)} registered images; "
          f"{len(blocks)} nav clips staged")

    cache = {}
    no_pose, overrun = set(), set()
    C, W, used, L = [], [], {}, []
    for im in rec.images.values():
        try:
            n = int(os.path.splitext(im.name)[0])
        except ValueError:
            continue
        # Positions only -- no quaternion convention enters this estimator.
        R = np.asarray(im.cam_from_world.rotation.matrix())
        t = np.asarray(im.cam_from_world.translation)
        c = -R.T @ t
        for d, (bs, cnt, hp) in blocks.items():
            if not (bs <= n < bs + cnt):
                continue
            if d not in cache:
                with h5py.File(hp, "r") as h:
                    cache[d] = (np.asarray(h["obs/cam_pose"][:, :3])
                                if "cam_pose" in h["obs"] else None)
            a = cache[d]
            if a is None:
                no_pose.add(d)
                break
            if (n - bs) >= len(a):
                overrun.add(d)
                break
            C.append(c)
            W.append(a[n - bs])
            L.append(d)
            used[d] = used.get(d, 0) + 1
            break

    C, W = np.array(C), np.array(W)
    if len(C) < min_cameras:
        if no_pose:
            raise SystemExit(
                "momasplat: this capture does not record the camera's own pose, so this command "
                f"cannot run on it. {', '.join(sorted(no_pose))} have no `obs/cam_pose`.\n"
                "  ⇒ THIS IS THE REAL-ROBOT CASE AND IT IS A KNOWN LIMITATION. A simulator "
                "records the camera directly; the real capture records `obs/base` and "
                "`obs/head_joints`, and the camera comes from forward kinematics "
                "(`head_fk.t_base_xtion_optical`). The frame-block mapping this command uses to "
                "pick out nav frames is also MEASURED ON SIM and does not fit the real trees "
                "here -- `rng[3] - frame_count` reproduces sim's offsets exactly and misses "
                "real demo_59's by 39 frames, because the merged frames are padded differently.\n"
                "  ⇒ DO NOT WORK AROUND THIS BY GUESSING THE MAPPING. A scene_up that is "
                "silently 25-70 deg off is the most expensive defect this project has had. "
                "Derive it by the image check instead -- the object stands upright, so in a "
                "frame where it is visible the scene vertical must project along the recorded "
                "mask's long axis -- and confirm with the angle `object-poses` prints.")
        raise SystemExit(
            f"momasplat: only {len(C)} nav cameras matched (need >= {min_cameras}). Either the "
            "scene COLMAP registered few nav frames, or the global->local mapping does not fit "
            "this tree"
            + (f" ({', '.join(sorted(overrun))} ran past the recorded poses)" if overrun else "")
            + ". CHECK IT BY IMAGE MATCHING, which costs two image reads per demo and is "
            "not arguable: compare shared_frames_merged/<global>.png against "
            "il_frames_padded/<demo>/rgb/<local>.png.")
    print(f"[momasplat] nav cameras used: {len(C)} from {len(used)} clips "
          f"({', '.join(f'{k}:{v}' for k, v in sorted(used.items()))})")

    L = np.array(L)

    def _plane(Cs):
        X = Cs - Cs.mean(0)
        _, S, Vt = np.linalg.svd(X, full_matrices=False)
        return X, S, Vt[2]

    X, S, up = _plane(C)
    ratio = float(S[2] / S[0])
    rms = float(np.sqrt(((X @ up) ** 2).mean()))
    print(f"[momasplat] camera-cloud singular values {S[0]:.3f} / {S[1]:.3f} / {S[2]:.3f}"
          f"   3rd/1st = {ratio:.4f}")
    print(f"[momasplat] out-of-plane rms {rms:.4f} scene units")

    # ★ ONE OR TWO MIS-REGISTERED CLIPS ARE NOT A WRONG CAMERA. Found 2026-11-30: a CLI rebuild
    #   of scratch_sim_v2 with the CORRECT camera read 0.0513 because demo_200 and demo_201 came
    #   out bent (per-clip out-of-plane rms 5-7x the other 13); without them the cloud read
    #   0.0207 and the vertical moved only 0.5 deg. A wrong camera bends EVERY clip, so a
    #   wholesale failure still refuses below. Only drop a clear minority, and say so.
    dropped = []
    if ratio > PLANARITY_MAX:
        res = X @ up
        clips = sorted(set(L.tolist()))
        crms = {d: float(np.sqrt((res[L == d] ** 2).mean())) for d in clips}
        med = float(np.median(list(crms.values())))
        bad = [d for d in clips if crms[d] > 3.0 * med]
        if bad and len(bad) <= max(1, len(clips) // 4):
            keep = ~np.isin(L, bad)
            X2, S2, up2 = _plane(C[keep])
            r2 = float(S2[2] / S2[0])
            print(f"[momasplat] ★ {len(bad)} of {len(clips)} nav clips are off-plane outliers "
                  f"(per-clip rms > 3x the median {med:.4f}): "
                  + ", ".join(f"{d} {crms[d]:.4f}" for d in bad))
            print(f"[momasplat]   without them: 3rd/1st = {r2:.4f}; the vertical moves "
                  f"{np.degrees(np.arccos(min(1.0, abs(float(up2 @ up))))):.2f} deg")
            if r2 <= PLANARITY_MAX:
                dropped = bad
                C, W, L = C[keep], W[keep], L[keep]
                X, S, up, ratio = X2, S2, up2, r2
                rms = float(np.sqrt(((X @ up) ** 2).mean()))
                print("[momasplat]   USING the remaining clips. A COLMAP run that bends a few "
                      "clips is worth re-checking by eye, but the estimate is not the camera "
                      "defect.")

    # ★ THE PRECONDITION GATE. Calibrated in this module's docstring on a known-good and a
    #   known-bad model. A wrong COLMAP camera warps the reconstruction enough that a
    #   floor-driving robot's path is not planar, and then this estimator is simply invalid --
    #   on scratch_sim_v2 it returned a vector 73 deg off and REPRODUCED the known-bad config
    #   value, which is the worst possible failure: confident and wrong.
    if ratio > PLANARITY_MAX:
        raise SystemExit(
            f"momasplat: ★ REFUSING TO DERIVE scene_up. The nav camera cloud is NOT PLANAR "
            f"(3rd/1st = {ratio:.4f}, out-of-plane rms {rms:.4f} units) and this estimator's "
            f"precondition is that a floor-driving base gives a flat cloud. Good models measure "
            f"0.0216-0.0217; the one known-bad model measures 0.1913.\n"
            f"  ⇒ THE USUAL CAUSE IS A WRONG COLMAP CAMERA. A wrong focal is a depth-dependent "
            f"distortion that bends the camera path out of plane. Check the model's camera "
            f"against the capture's own intrinsics.json:\n"
            f"       python -c \"import pycolmap,sys; r=pycolmap.Reconstruction(sys.argv[1]); "
            f"print([c.params for c in r.cameras.values()])\" {model}\n"
            f"  ⇒ Fixing the camera moved this quantity 0.1913 -> 0.0217 on one tree, and the "
            f"same estimator then landed 0.1 deg from the image check. Do NOT paste a vector "
            f"derived from a non-planar cloud: that is the 71.6 deg defect that cost this "
            f"project an object placement.")

    # Scale from consecutive pairwise distances. Positions only, so it is gauge-honest; quote the
    # spread, because on a capture whose camera is wrong it disagrees with itself by 50%.
    dA = np.linalg.norm(C[1:] - C[:-1], axis=1)
    dB = np.linalg.norm(W[1:] - W[:-1], axis=1)
    ok = dB > 1e-3
    r = dA[ok] / dB[ok]
    spm = float(np.median(r))
    p10, p90 = float(np.percentile(r, 10)), float(np.percentile(r, 90))
    print(f"[momasplat] scene_units_per_metre median {spm:.4f}  p10 {p10:.4f}  p90 {p90:.4f}  "
          f"(n={int(ok.sum())})")
    if p90 / max(p10, 1e-9) > 1.25:
        print("[momasplat] ★ the scale disagrees with itself by more than 25% across the nav "
              "drive. On a tree whose COLMAP camera was wrong this spread was 6.38-12.32 u/m "
              "and collapsed to 9.32-9.49 once the camera was fixed. Suspect the camera.")

    print()
    print("Paste these into the generation config for this tree:")
    print(f"    scene_up: [{up[0]:.6f}, {up[1]:.6f}, {up[2]:.6f}]")
    print(f"    scene_units_per_metre: {spm:.4f}")
    print()
    print("★ THE SIGN IS NOT RESOLVED HERE AND DOES NOT NEED TO BE. "
          "`_support_plane_placement` resolves it from the image.")
    print("★ NOW VALIDATE IT NON-CIRCULARLY: run `momasplat object-poses` and read the line it "
          "prints comparing scene_up against the direction the RECORDED object stands. Good "
          "trees read 0.1-3.6 deg; the known-bad value read 57.0 deg.")
    return {"scene_up": [float(x) for x in up], "scene_units_per_metre": spm,
            "planarity": ratio, "out_of_plane_rms": rms, "dropped_clips": dropped,
            "scale_p10": p10, "scale_p90": p90, "nav_cameras": int(len(C)),
            "model": model}
