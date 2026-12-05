"""Intermediate results during a generation run — no waiting for the end.

A generation run is long and, historically, silent: you found out it had produced nothing when it
finished. This reads the run directory at any moment and reports what actually exists on disk, per
stage, plus a contact sheet of the newest composited frames so the output can be LOOKED at rather
than inferred from a count.

    bin/momasplat status --run sim_demo_33
"""
from __future__ import annotations
import glob, json, os, time

STAGES = ("sampler", "ik", "composite", "video", "h5")


def _demo_dirs(run: str, sub: str):
    return sorted(glob.glob(os.path.join(run, sub, "*")))


def summarise(run: str) -> dict:
    out = {"run": os.path.basename(run), "path": run, "stages": {}}

    # 1. sampler — did it draw anything at all, and were poses accepted?
    sp = os.path.join(run, "base_delta_ik_perturbed.json")
    if os.path.isfile(sp):
        try:
            d = json.load(open(sp)).get("demos", {})
            per = {k: len(v.get("samples", [])) for k, v in d.items()}
            reach = {k: sum(1 for s in v.get("samples", []) if s.get("reachable")) for k, v in d.items()}
            samp = {"samples": per, "reachable": reach,
                    "warn": "sampler drew ZERO" if not any(per.values()) else None}
            # Attach the rejection histogram whatever the branch: a samples file holding zero
            # samples is the SAME event as no samples file, and in both cases the only record
            # of why is the subprocess log.
            rej = _rejection_stats(run)
            if rej:
                samp.update(rej)
            out["stages"]["sampler"] = samp
        except Exception as e:
            out["stages"]["sampler"] = {"error": str(e)[:120]}
    else:
        # ★ The sampler writes base_delta_ik_perturbed.json only when it ACCEPTS something, so
        #   a run that drew and rejected everything looked identical to one that never ran --
        #   "not reached" -- while the only record was one line in a subprocess log. That run
        #   still renders the origin and writes an h5, so it looks like a success with fewer
        #   poses than asked for. Read the histogram instead.
        rej = _rejection_stats(run)
        out["stages"]["sampler"] = rej or {"status": "not reached"}

    # 1b. Is the object centroid plausible?
    # Every candidate base pose is chosen to face the centroid, so a centroid in the wrong
    # place turns the robot away from the object and the probe correctly rejects every pose.
    # That is indistinguishable from "the sampling envelope is too wide", and the check is
    # cheap, so always do it.
    cj = os.path.join(run, "centroids.json")
    if os.path.isfile(cj):
        try:
            cen = json.load(open(cj))
            # ★ MEASURE FROM THE BASE, NOT FROM THE FRAME ORIGIN. This used to assume the base
            #   sits at the origin of its own odometry frame, which holds on the real capture
            #   (its anchor reads x -0.001, y 0.006) and NOT on sim, whose anchor is
            #   (0.689, 0.851) with a yaw of -33 deg. On sim the check was therefore measuring
            #   a distance from an arbitrary point and could not see an object placed out of
            #   reach. The sampler writes the anchor into base_delta_ik_perturbed.json.
            anchors = {}
            try:
                _d = json.load(open(os.path.join(run,
                                                 "base_delta_ik_perturbed.json"))).get("demos", {})
                for k, v in _d.items():
                    a = v.get("anchor_sim") or {}
                    if "x" in a and "y" in a:
                        anchors[k] = (float(a["x"]), float(a["y"]))
            except Exception:
                pass
            rows = {}
            for demo, blk in cen.items():
                c = blk.get("centroid_sim")
                if not c:
                    continue
                ax, ay = anchors.get(demo, (0.0, 0.0))
                dist_xy = float(((c[0] - ax) ** 2 + (c[1] - ay) ** 2) ** 0.5)
                why = []
                # TIAGo's arm cannot reach much past ~1 m; the object must be on a surface.
                # The recorded demonstration DID reach it, so a centroid out of reach is a
                # bridge error, not a property of the capture.
                if dist_xy > 1.1:
                    why.append(f"{dist_xy:.2f} m from the base anchor "
                               f"({ax:.2f}, {ay:.2f}) -- the arm reaches <~1 m, and the "
                               "recorded demo reached it")
                if c[2] < 0.2:
                    why.append(f"z = {c[2]:.2f} m (below/at the floor)")
                if c[2] > 2.0:
                    why.append(f"z = {c[2]:.2f} m (above the robot)")
                rows[demo] = {"centroid_sim": [round(v, 4) for v in c],
                              "dist_xy_m": round(dist_xy, 4),
                              "implausible": why or None}
            out["stages"]["centroid"] = rows
        except Exception as e:
            out["stages"]["centroid"] = {"error": str(e)[:120]}

    # 2. IK — rendered robot frames, per base delta
    rr = os.path.join(run, "rendered_robot")
    if os.path.isdir(rr):
        per = {}
        for demo in _demo_dirs(run, "rendered_robot"):
            for delta in sorted(glob.glob(os.path.join(demo, "*"))):
                if os.path.isdir(delta):
                    n = len([f for f in os.listdir(delta) if f.endswith(".png") and "full" not in f])
                    per[f"{os.path.basename(demo)}/{os.path.basename(delta)}"] = n
        out["stages"]["ik"] = {"frames_per_pose": per, "poses": len(per)}
    else:
        out["stages"]["ik"] = {"status": "not reached"}

    # 3/4/5 composites, videos, h5
    vids = sorted(glob.glob(os.path.join(run, "videos", "*", "*.mp4")))
    out["stages"]["video"] = {"count": len(vids), "files": [os.path.basename(v) for v in vids[:12]]}
    h5s = sorted(glob.glob(os.path.join(run, "h5_saved", "*.h5")))
    out["stages"]["h5"] = {"count": len(h5s),
                           "files": [os.path.basename(h) for h in h5s[:12]]}
    # The EXPORTED composites, which are the thing to watch. `videos/` above is the Isaac
    # render with no scene or object in it; these come from `momasplat video`.
    exported = sorted(glob.glob(os.path.join(run, "demo_videos", "*.mp4")))
    out["stages"]["exported"] = {"count": len(exported),
                                 "files": [os.path.basename(v) for v in exported[:12]]}
    frames = glob.glob(os.path.join(run, "frames", "**", "*.png"), recursive=True)
    out["stages"]["composite"] = {"frames": len(frames)}

    # Age must reflect ANY output, not just finished artefacts: during the long IK stage the only
    # thing changing is rendered_robot/**, and reporting "143 min ago" while frames stream in is
    # worse than reporting nothing — it reads as a stall.
    newest = 0.0
    for pat in ("rendered_robot/*/*/*.png", "videos/*/*.mp4", "h5_saved/*.h5", "frames/**/*.png"):
        for f in glob.iglob(os.path.join(run, pat), recursive=True):
            try:
                newest = max(newest, os.path.getmtime(f))
            except OSError:
                pass
    out["last_output_age_s"] = round(time.time() - newest) if newest else None
    return out


def contact_sheet(run: str, dst: str, n: int = 6) -> str | None:
    """Grid of evenly spaced frames from the newest video, so the run can be eyeballed mid-flight."""
    import cv2, numpy as np
    vids = sorted(glob.glob(os.path.join(run, "videos", "*", "*.mp4")), key=os.path.getmtime)
    if not vids:
        return None
    c = cv2.VideoCapture(vids[-1])
    total = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    tiles = []
    for i in range(n):
        c.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, int(total * i / n)))
        ok, f = c.read()
        if ok:
            tiles.append(cv2.resize(f, (420, 236)))
    c.release()
    if not tiles:
        return None
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3 or len(tiles), 3)]
    rows = [r for r in rows if r.shape[1] == 420 * 3]
    if not rows:
        return None
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cv2.imwrite(dst, np.vstack(rows))
    return dst


# ---------------------------------------------------------------------------
# Reconstruction progress
#
# Reconstruction is where the hours go -- a scene splat runs for hours with no output but a
# progress bar buried in a sub-log -- so `status` reports on a reconstruction tree as well as a
# generation run. It reads only what is on disk, never a log's claims about itself.
# ---------------------------------------------------------------------------

def _count(pat: str) -> int:
    return len(glob.glob(pat))


def _latest_checkpoint(d: str):
    """Newest `checkpoint-N` by N. Not sorted(), which picks 7000 over 12000 (string sort)."""
    cks = [c for c in glob.glob(os.path.join(d, "checkpoint-*")) if os.path.isdir(c)]
    if not cks:
        return None, None
    best = max(cks, key=lambda c: int(c.rsplit("-", 1)[-1]))
    return best, int(best.rsplit("-", 1)[-1])


def summarise_recon(cfg: dict) -> dict:
    """What each reconstruction stage has actually produced, from the files on disk.

    A tree this CLI did not build cannot be judged by these filenames. The older trees use a
    different layout and different scene-pose names, all of which read as failures here and
    none of which is one. The provenance stamp the in-place guard writes tells the two cases
    apart, so the report leads with it and withholds the verdicts.
    """
    inp = cfg["input_dir"]
    colmap = os.path.join(cfg["scene"]["colmap_dir"], "colmap")
    out = {"input_dir": inp, "ours": os.path.isfile(os.path.join(inp, ".momasplat_tree.json")),
           "stages": {}}
    S = out["stages"]

    S["prep"] = {
        "frames": _count(os.path.join(inp, "shared_frames_merged", "*")),
        "merged_mp4": os.path.isfile(os.path.join(inp, "merged.mp4")),
        "frame_ranges": os.path.isfile(os.path.join(inp, "global_start_end_frames.json")),
    }
    S["segment"] = {"gsam_outputs": _count(os.path.join(inp, "gsam_outputs", "*"))}
    S["track"] = {
        "masks": _count(os.path.join(inp, "il_frames_padded", "merged_demos_0", "masks_0", "*")),
        "rgba": _count(os.path.join(inp, "il_frames_padded", "merged_demos_0", "images_rgba_0", "*")),
    }

    scene = {"colmap_images": None, "colmap_points": None}
    try:
        import pycolmap
        model = os.path.join(colmap, "sparse", "0")
        if os.path.isdir(model):
            r = pycolmap.Reconstruction(model)
            scene["colmap_images"] = len(r.images)
            scene["colmap_points"] = len(r.points3D)
    except Exception as e:                        # pragma: no cover - reporting only
        scene["colmap_error"] = str(e)[:120]
    ck, step = _latest_checkpoint(cfg["scene"]["out_splat"])
    scene["splat_checkpoint"] = os.path.basename(ck) if ck else None
    scene["splat_step"] = step
    # The file generation reads. It is written only after the scene step exits 0, so a complete
    # splat with no poses beside it means a post-training sub-step failed -- `--step poses`
    # finishes the job without retraining.
    scene["scene_poses_npz"] = _count(os.path.join(inp, "scene_poses_full_*.npz"))
    S["scene"] = scene

    obj = {}
    # Name the directories from the config rather than globbing: a tree with an A/B arm in it
    # holds more than one, and `fil[-1]` reported the OTHER arm's frame counts and checkpoint
    # under the shipped config's name.
    from .config import object_dir_names
    _fil_name, _res_name = object_dir_names(cfg)
    _canon = os.path.join(inp, _fil_name)
    fil = sorted(glob.glob(os.path.join(inp, "filtered_obj_*")))
    if os.path.isdir(_canon):
        fil = [_canon] + [f for f in fil if f != _canon]
    if fil:
        root = fil[0] if os.path.isdir(_canon) else fil[-1]
        others = [os.path.basename(f) for f in fil if f != root]
        if others:
            obj["other_arms"] = others
        obj["filtered_dir"] = os.path.basename(root)
        obj["submitted_frames"] = _count(os.path.join(root, "images", "*"))
        try:
            import pycolmap
            if os.path.isdir(os.path.join(root, "sparse_ba")):
                obj["ba_registered"] = len(pycolmap.Reconstruction(
                    os.path.join(root, "sparse_ba")).images)
        except Exception:
            pass
        log = os.path.join(root, "pipeline_logs", "05_estimate_sim3.log")
        if os.path.isfile(log):
            for line in open(log):
                if "[RANSAC]" in line and "inliers=" in line:
                    obj["sim3_ransac"] = line.split("] ")[-1].strip()
                if "Mean Camera Center Error" in line:
                    obj["sim3_cam_err"] = line.split(": ")[-1].strip()
    _res = os.path.join(inp, _res_name)
    gres = sorted(glob.glob(os.path.join(inp, "object_gsplat_results*")))
    if os.path.isdir(_res):
        gres = [_res]
    if gres:
        cks = glob.glob(os.path.join(gres[-1], "ckpts", "ckpt_*.pt"))
        if cks:
            newest = max(cks, key=os.path.getmtime)
            obj["object_ckpt"] = os.path.basename(newest)
            obj["object_ckpts"] = len(cks)
    S["object"] = obj
    return out


def render_recon(s: dict) -> None:
    S = s["stages"]
    print(f"\n  reconstruction  {s['input_dir']}")
    if not s.get("ours"):
        print("  this tree was not built by `momasplat reconstruct` (no .momasplat_tree.json).")
        print("    The shipped domain configs point at trees that predate this CLI and lay their")
        print("    artefacts out differently, so a missing count below is not necessarily a")
        print("    missing stage. Check the generation config's own paths with `momasplat show`.")
    print()
    p = S["prep"]
    print(f"  [{'ok' if p['frames'] else '--'}] prep       {p['frames']} merged frames, "
          f"merged.mp4 {'yes' if p['merged_mp4'] else 'NO'}, "
          f"frame ranges {'yes' if p['frame_ranges'] else 'NO'}")
    print(f"  [{'ok' if S['segment']['gsam_outputs'] else '--'}] segment    "
          f"{S['segment']['gsam_outputs']} GroundingDINO outputs")
    t = S["track"]
    print(f"  [{'ok' if t['rgba'] else '--'}] track      {t['masks']} masks, {t['rgba']} RGBA "
          "frames (object reconstruction consumes the RGBA)")
    c = S["scene"]
    print(f"  [{'ok' if c['splat_step'] else '--'}] scene      "
          f"COLMAP {c['colmap_images']} images / {c['colmap_points']} points, "
          f"splat {c['splat_checkpoint'] or 'none'}")
    if c["splat_step"] and not c["scene_poses_npz"] and s.get("ours"):
        print("       !! the splat is trained but NO scene_poses_full_*.npz exists -- generation")
        print("          cannot run. Finish the stage with `reconstruct --step poses`.")
    elif c["scene_poses_npz"]:
        print(f"       {c['scene_poses_npz']} scene_poses_full_*.npz (what generation reads)")
    else:
        print("       no scene_poses_full_*.npz here; this tree names its scene poses elsewhere "
              "(see `momasplat show`)")
    o = S["object"]
    if not o:
        print("  [--] object     not started")
        return
    print(f"  [{'ok' if o.get('object_ckpt') else '--'}] object     "
          f"{o.get('submitted_frames', 0)} frames submitted, "
          f"{o.get('ba_registered', '?')} BA-registered, "
          f"ckpt {o.get('object_ckpt') or 'none yet'}")
    if o.get("other_arms"):
        # Say so, because every number on the line above belongs to ONE of them and the
        # directories sit side by side.
        print(f"       (this config's arm; {len(o['other_arms'])} other object arm(s) in this "
              f"tree: {', '.join(o['other_arms'])})")
    if o.get("sim3_ransac"):
        print(f"       6.3 Sim(3): {o['sim3_ransac']}")
        # The stage exits 0 whatever the inlier count is, so report it. Judge the result by
        # object-poses' IoU against the recorded mask.
        try:
            n_in, n = o["sim3_ransac"].split("inliers=")[-1].split("/")
            if int(n_in) < max(4, int(0.5 * int(n))):
                print(f"       !! only {n_in} of {n} cameras agree -- treat the Sim(3) as "
                      "UNFITTED and judge by `object-poses`' IoU, not by this residual.")
        except Exception:
            pass

def _rejection_stats(run: str):
    """Parse the sampler's `[REJ-STATS]` line out of the IK subprocess logs.

    Args:
        run: A generation run directory.

    Returns:
        Dict with ``draws``, ``accepted``, the per-reason counts and the dominant reason, or
        None when no log carries the line.
    """
    logs = sorted(glob.glob(os.path.join(run, "logs", "ik_subprocess_*.log")),
                  key=os.path.getmtime, reverse=True)
    for lg in logs:
        line = None
        try:
            for ln in open(lg, encoding="utf-8", errors="replace"):
                if "[REJ-STATS]" in ln:
                    line = ln.strip()
        except OSError:
            continue
        if not line:
            continue
        head = line.split("|")[0]
        vals = {}
        for tok in head.replace("[REJ-STATS]", "").split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    vals[k] = int(v)
                except ValueError:
                    pass
        if "draws" not in vals:
            continue
        reasons = {k: v for k, v in vals.items()
                   if k not in ("draws", "accepted") and v}
        out = {"draws": vals["draws"], "accepted": vals.get("accepted", 0),
               "reasons": reasons, "line": line}
        if reasons:
            out["dominant"] = max(reasons, key=reasons.get)
        return out
    return None
