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
            out["stages"]["sampler"] = {"samples": per, "reachable": reach,
                                        "warn": "sampler drew ZERO" if not any(per.values()) else None}
        except Exception as e:
            out["stages"]["sampler"] = {"error": str(e)[:120]}
    else:
        out["stages"]["sampler"] = {"status": "not reached"}

    # 1b. ★ IS THE OBJECT CENTROID EVEN PLAUSIBLE?
    # Every candidate base pose is chosen to FACE the centroid, so a centroid in the wrong
    # place makes every pose turn the robot away from the object and the reachability probe
    # correctly rejects all of them. That looks identical to "the sampling envelope is too
    # wide", and on 2026-10-19 it cost hours: the real centroid was 4.12 m from the base and
    # 2.73 m BELOW THE FLOOR (a Sim(3) fitted on a different demo), while the object was
    # ~0.5 m away on a table. Cheap check, so always do it.
    cj = os.path.join(run, "centroids.json")
    if os.path.isfile(cj):
        try:
            cen = json.load(open(cj))
            rows = {}
            for demo, blk in cen.items():
                c = blk.get("centroid_sim")
                if not c:
                    continue
                # the base sits at the origin of its own odometry frame at the anchor
                dist_xy = float((c[0] ** 2 + c[1] ** 2) ** 0.5)
                why = []
                # TIAGo's arm cannot reach much past ~1 m; the object must be on a surface.
                if dist_xy > 1.5:
                    why.append(f"{dist_xy:.2f} m from the base (arm reach is <~1 m)")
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
    out["stages"]["h5"] = {"count": len(h5s)}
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
# ★ WHY THIS EXISTS. `status` only ever looked at a GENERATION run, but the reconstruction is
#   where the hours go: a scene splat is ~7 h and its only output during that time is a progress
#   bar buried in a sub-log. Twice now a reconstruction stage has finished in a state nobody
#   inspected -- a scene step that exited rc=1 with a perfectly good splat, and an object step
#   that trained for forty minutes on a Sim(3) only one of seven cameras agreed with. Both were
#   visible on disk the whole time.
# ★ IT READS ONLY WHAT EXISTS, never a log's claims about itself.
# ---------------------------------------------------------------------------

def _count(pat: str) -> int:
    return len(glob.glob(pat))


def _latest_checkpoint(d: str):
    """Newest `checkpoint-N` by N. ★ NOT sorted() -- that picks 7000 over 12000 (string sort)."""
    cks = [c for c in glob.glob(os.path.join(d, "checkpoint-*")) if os.path.isdir(c)]
    if not cks:
        return None, None
    best = max(cks, key=lambda c: int(c.rsplit("-", 1)[-1]))
    return best, int(best.rsplit("-", 1)[-1])


def summarise_recon(cfg: dict) -> dict:
    """What each reconstruction stage has actually produced, from the files on disk.

    ★ A TREE THIS CLI DID NOT BUILD CANNOT BE JUDGED BY THESE FILENAMES, and saying otherwise
      makes the check worse than useless. The live trees predate this CLI: `v20_processed` has no
      `shared_frames_merged` or `merged.mp4` at all, its scene COLMAP sits under a different
      layout, and its scene poses are `scene_poses_fk_colmap.npz`, not the
      `scene_poses_full_<demo>.npz` that `_write_scene_poses` writes. All three read as failures
      here and none of them is one. The provenance stamp the in-place guard writes is what tells
      the two cases apart, so the report leads with it and withholds the verdicts.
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
    # ★ The file GENERATION reads. It is written only after the scene step exits 0, and that step
    #   spent days exiting 1 for a post-training reason -- so a complete splat with no poses next
    #   to it is the signature of that bug. `--step poses` fixes it without retraining.
    scene["scene_poses_npz"] = _count(os.path.join(inp, "scene_poses_full_*.npz"))
    S["scene"] = scene

    obj = {}
    fil = sorted(glob.glob(os.path.join(inp, "filtered_obj_*")))
    if fil:
        root = fil[-1]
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
    gres = sorted(glob.glob(os.path.join(inp, "object_gsplat_results*")))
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
        print("  ★ this tree was NOT built by `momasplat reconstruct` (no .momasplat_tree.json).")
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
    if o.get("sim3_ransac"):
        print(f"       6.3 Sim(3): {o['sim3_ransac']}")
        # ★ The inlier count is the only honest read on this fit, and the stage exits 0 whatever
        #   it is. Judge the result by object-poses' IoU against the recorded mask.
        try:
            n_in, n = o["sim3_ransac"].split("inliers=")[-1].split("/")
            if int(n_in) < max(4, int(0.5 * int(n))):
                print(f"       !! only {n_in} of {n} cameras agree -- treat the Sim(3) as "
                      "UNFITTED and judge by `object-poses`' IoU, not by this residual.")
        except Exception:
            pass
