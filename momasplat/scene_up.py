"""Derive ``scene_up`` and ``scene_units_per_metre`` for a scene reconstruction.

``scene_up`` is the scene vertical in your COLMAP gauge, and it is the most dangerous value in
a generation config: nothing downstream can tell you it is wrong, and an error in it looks
exactly like a bad reconstruction. Run this after every scene step and paste what it prints --
a new scene COLMAP is a new arbitrary gauge, so the old values no longer mean anything.

The base drives on a floor, so navigation camera centres are coplanar and the smallest
right-singular direction of that cloud is the vertical. Only positions are used, so no
quaternion convention enters. Manipulation cameras are excluded: they sit at a different place
and torso height, which tilts the plane.

The estimator is only valid on a planar cloud, so this refuses rather than guesses when the
cloud is not planar -- a wrong COLMAP focal length warps a reconstruction enough to break that
precondition. The sign is left unresolved on purpose; ``_support_plane_placement`` resolves it
from the image. Validate the result with the angle ``object-poses`` prints against the recorded
object's direction.

See ``AGENTS_REF.md`` for the calibration and the three estimators that failed it.
"""
import os
import glob
import json

import numpy as np

# Good models land at 0.0216-0.0217 and the known-bad one at 0.1913, so this cut discriminates
# by ~4x on either side.
PLANARITY_MAX = 0.05


def _sparse_dir(colmap_dir: str) -> str:
    """Pick the sparse model to read, by registered image count.

    COLMAP numbers its models in discovery order, not by quality, so ``sparse/0`` is often a
    degenerate fragment. The scene step promotes the best one, but a model built by hand may
    not have been, so count images rather than trusting the number.

    Args:
        colmap_dir: Directory holding a ``sparse/`` tree.

    Returns:
        Path to the model with the most registered images.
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
    """Locate each navigation clip's frame block.

    The global-to-local frame mapping was settled by matching ``shared_frames_merged/<global>``
    against ``il_frames_padded/<demo>/rgb/<local>``: a nav clip starts at ``rng[0] - 6`` and
    only its nav portion is extracted. The obvious ``min(rng)`` attaches the wrong pose to
    every nav frame, and nav is ~81% of a scene image list.

    Args:
        processed: The reconstruction's ``processed/`` directory.
        raw: The staged ``raw/`` directory holding the capture .h5 files.
        meta: Staged metadata, whose ``nav`` key lists the navigation clips.

    Returns:
        ``{demo: (block_start, n_frames, h5_path)}`` for the nav clips only.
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

    # One or two mis-registered clips are not a wrong camera: a correct rebuild once read 0.0513
    # because two of fifteen clips came out bent, and without them the cloud read 0.0207 with
    # the vertical moving 0.5 deg. A wrong camera bends every clip, so a wholesale failure still
    # refuses below. Drop only a clear minority, and say so.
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
            print(f"[momasplat] warning: {len(bad)} of {len(clips)} nav clips are off-plane "
                  f"outliers "
                  f"(per-clip rms > 3x the median {med:.4f}): "
                  + ", ".join(f"{d} {crms[d]:.4f}" for d in bad))
            print(f"[momasplat]   without them: 3rd/1st = {r2:.4f}; the vertical moves "
                  f"{np.degrees(np.arccos(min(1.0, abs(float(up2 @ up))))):.2f} deg")
            if r2 <= PLANARITY_MAX:
                dropped = bad
                C, W, L = C[keep], W[keep], L[keep]
                X, S, up, ratio = X2, S2, up2, r2
                rms = float(np.sqrt(((X @ up) ** 2).mean()))
                print("[momasplat]   using the remaining clips. A COLMAP run that bends a few "
                      "clips is worth a look, but this is not the camera defect.")

    # The precondition gate. A wrong COLMAP camera warps the reconstruction enough that a
    # floor-driving robot's path is not planar, and the estimator is then simply invalid -- on
    # one such model it returned a vector 73 deg off and reproduced the known-bad config value,
    # which is the worst kind of failure: confident and wrong.
    if ratio > PLANARITY_MAX:
        raise SystemExit(
            f"momasplat: refusing to derive scene_up -- the nav camera cloud is not planar "
            f"(3rd/1st = {ratio:.4f}, out-of-plane rms {rms:.4f} units) and this estimator's "
            f"precondition is that a floor-driving base gives a flat cloud. Good models measure "
            f"0.0216-0.0217; the one known-bad model measures 0.1913.\n"
            f"  The usual cause is a wrong COLMAP camera: a wrong focal is a depth-dependent "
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
        print("[momasplat] warning: the scale disagrees with itself by more than 25% across "
              "the nav drive. On a tree whose COLMAP camera was wrong this spread was "
              "6.38-12.32 u/m and collapsed to 9.32-9.49 once the camera was fixed. Suspect "
              "the camera.")

    print()
    print("Paste these into the generation config for this tree:")
    print(f"    scene_up: [{up[0]:.6f}, {up[1]:.6f}, {up[2]:.6f}]")
    print(f"    scene_units_per_metre: {spm:.4f}")
    print()
    print("The sign is not resolved here and does not need to be: "
          "_support_plane_placement resolves it from the image.")
    print("Now validate it: run `momasplat object-poses` and read the line comparing scene_up "
          "against the direction the recorded object stands in. Good trees read 0.1-3.6 deg; "
          "the known-bad value read 57.0 deg.")
    return {"scene_up": [float(x) for x in up], "scene_units_per_metre": spm,
            "planarity": ratio, "out_of_plane_rms": rms, "dropped_clips": dropped,
            "scale_p10": p10, "scale_p90": p90, "nav_cameras": int(len(C)),
            "model": model}
