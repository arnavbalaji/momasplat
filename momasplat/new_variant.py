"""Write a generation config for a tree you reconstructed yourself.

``reconstruct`` builds a tree; ``generate`` reads a generation config. Nothing connected the
two, so a reader who finished a reconstruction had to work out which eight paths to point at it
and what to call the file. This resolves them from the reconstruction config, checks each one
is on disk, derives the scene vertical and scale, and writes the config.

Paths are written with ``${root}`` so the result stays portable, and anything a later stage has
not produced yet is listed rather than silently omitted.
"""
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(HERE, "configs")


def _rel(path: str, root: str) -> str:
    """Re-template an absolute path against the config's data root."""
    if path and root and path.startswith(root.rstrip(os.sep) + os.sep):
        return "${root}/" + os.path.relpath(path, root)
    return path


def _newest_usable_checkpoint(splat_dir: str):
    """Pick the scene checkpoint to use, skipping opacity-collapsed ones.

    Checkpoints sort wrongly as strings -- ``checkpoint-7000`` beats ``checkpoint-12000`` -- so
    this sorts by the number, then walks down from the highest until one is healthy. A
    collapsed checkpoint renders black and generation refuses it, so choosing it here would
    only move the failure later.

    Args:
        splat_dir: Directory holding ``checkpoint-*`` subdirectories.

    Returns:
        ``(path, note)``; ``path`` is None when there is nothing usable.
    """
    from .splat_health import describe

    cks = []
    for d in glob.glob(os.path.join(splat_dir, "checkpoint-*")):
        m = re.search(r"checkpoint-(\d+)$", d)
        if m and os.path.isdir(d):
            cks.append((int(m.group(1)), d))
    if not cks:
        return None, "no checkpoint-* under %s" % splat_dir
    skipped = []
    for _, d in sorted(cks, reverse=True):
        dead, _msg = describe(d)
        if dead:
            skipped.append(os.path.basename(d))
            continue
        note = ""
        if skipped:
            note = ("skipped %s as opacity-collapsed" % ", ".join(skipped))
        return d, note
    return None, ("every checkpoint under %s is opacity-collapsed (%s). Train to at least "
                  "`densify_until_iter`." % (splat_dir, ", ".join(skipped)))


def _one(pattern: str):
    """The single path matching a glob, or None. Prefers the newest on a tie."""
    hits = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    return hits[0] if hits else None


def resolve(recon: dict, demo: str, variant: str) -> tuple:
    """Work out every tree-specific path a generation config needs.

    Args:
        recon: A loaded reconstruction config.
        demo: The demo generation will run on.
        variant: The variant name, which the bridge and object-pose filenames carry.

    Returns:
        ``(values, missing, notes)`` -- the config body, a list of
        ``(key, path, which stage writes it)`` for anything not yet on disk, and free notes.
    """
    processed = recon["input_dir"]
    raw = recon["raw_h5"]
    root = recon["root"]
    notes = []

    ck, note = _newest_usable_checkpoint(recon["scene"]["out_splat"])
    if note:
        notes.append(note)

    colmap = recon["scene"]["colmap_dir"]
    # The scene step links COLMAP's images under <colmap_dir>/colmap, which is where the sparse
    # model lands; a hand-built tree may not have that level.
    if os.path.isdir(os.path.join(colmap, "colmap", "sparse")):
        colmap = os.path.join(colmap, "colmap")

    # ★ Name the object directories from the config rather than globbing for the newest. A tree
    # that has had experiments run in it holds several: scratch_real carries
    # filtered_obj_0_all_0.5 (the shipped one), filtered_obj_0_all_0.8 and
    # filtered_obj_0nocrop_all_0.5, and "newest" picked an experiment. The canonical name is
    # built from object_index and iou_threshold, which is what the stage itself used.
    obj = recon.get("object") or {}
    idx = obj.get("object_index", 0)
    iou = obj.get("iou_threshold", 0.5)
    # `suffix` is part of the name and leaving it out picks another arm's model. The object
    # stage builds filtered_obj_{index}{suffix}_all_{iou}; an A/B arm sets suffix, which is the
    # documented way to run one, so omitting it here resolved a `suffix: nocrop` config to the
    # SHIPPED directory. Same defect as the one just fixed in reconstruct.py, committed an hour
    # apart -- the lesson is to name a directory from the config that produced it, every time.
    sfx = obj.get("suffix", "") or ""
    from .config import object_dir_names
    _fil_name, _res_name = object_dir_names(recon)
    canon_obj = os.path.join(processed, _fil_name)
    obj_data = canon_obj if os.path.isdir(canon_obj) else _one(
        os.path.join(processed, "filtered_obj_*"))
    others = [d for d in sorted(glob.glob(os.path.join(processed, "filtered_obj_*")))
              if d != obj_data]
    if others:
        notes.append("this tree holds %d other filtered_obj dir(s) (%s); using %s, which is "
                     "what object_index=%s, suffix=%r and iou_threshold=%s name"
                     % (len(others), ", ".join(os.path.basename(d) for d in others),
                        os.path.basename(obj_data or "-"), idx, sfx, iou))

    # The results directory carries the suffix too: object_gsplat_results_iou_{iou}_obj_{i}_{sfx}
    res = os.path.join(processed, _res_name)
    obj_ckpt = (_one(os.path.join(res, "ckpts", "*supportscale.pt"))
                or _one(os.path.join(res, "ckpts", "*.pt")))
    if obj_ckpt is None and not sfx:
        # A tree built before the naming settled may differ; fall back, but only for the
        # unsuffixed arm, where there is nothing to confuse it with.
        obj_ckpt = (_one(os.path.join(processed, "object_gsplat_results*", "ckpts",
                                      "*supportscale.pt"))
                    or _one(os.path.join(processed, "object_gsplat_results*", "ckpts", "*.pt")))
    if obj_ckpt and "supportscale" not in os.path.basename(obj_ckpt):
        notes.append("the object checkpoint is the raw one; `object-poses` writes a rescaled "
                     "`_supportscale.pt` beside it and this config should point at that once "
                     "it exists")

    found = [
        ("scene_checkpoint", ck, "reconstruct --step scene"),
        ("scene_colmap_dir", colmap if os.path.isdir(colmap) else None,
         "reconstruct --step scene"),
        ("scene_images_dir", _one(os.path.join(processed, "shared_frames_merged")),
         "reconstruct --step prep"),
        ("scene_poses", _one(os.path.join(processed, f"scene_poses_full_{demo}.npz")),
         f"reconstruct --step poses  (writes one per demo; this one is for {demo})"),
        ("h5_demo_dir", raw if os.path.isdir(raw) else None, "you stage this yourself"),
        ("source_h5_dir", raw if os.path.isdir(raw) else None, "you stage this yourself"),
        ("start_stop_json", _one(os.path.join(processed, "global_start_end_frames.json")),
         "reconstruct --step prep"),
        ("ik_start_end_json", _one(os.path.join(processed, "start_end_frames.json")),
         "reconstruct --step prep"),
        ("intrinsics_json", _one(os.path.join(processed, "intrinsics.json")),
         "reconstruct --step prep"),
        ("il_frames_dir", _one(os.path.join(processed, "il_frames_padded")),
         "reconstruct --step prep"),
        ("object_ckpt", obj_ckpt, "reconstruct --step object"),
        ("object_data_dir", obj_data, "reconstruct --step object"),
    ]
    missing = [(k, p, w) for k, p, w in found if not p]
    vals = {k: _rel(p, root) for k, p, _ in found if p}

    # Written later, by commands the reader has not run yet, under names that carry the variant.
    vals["object_poses"] = "${root}/runs/obj_poses_anchorfree_%s_%s.npz" % (variant, demo)
    vals["sim3_json"] = "${root}/runs/sim3_%s_%s.json" % (variant, demo)
    return vals, missing, notes


def derive_gauge(recon: dict):
    """Derive ``scene_up`` and ``scene_units_per_metre``, or explain why not.

    Returns:
        ``(values_dict, note)``. The dict is empty when the estimator refused, which it does
        when the navigation camera cloud is not planar -- usually a wrong COLMAP camera.
    """
    from . import scene_up as su

    # scene-up is sim-only and says so: real .h5 carries no obs/cam_pose (the simulator records
    # the camera directly, where real needs head FK), and the frame-block mapping differs.
    if recon.get("domain") == "real":
        return {}, ("`scene-up` is sim-only -- real captures carry no obs/cam_pose and the "
                    "frame-block mapping differs. Take the scene vertical and scale from the "
                    "domain config, or derive them from the nav drive; see notes/reproduce.md")

    colmap = recon["scene"]["colmap_dir"]
    if not os.path.isdir(os.path.join(colmap, "sparse")) and \
       os.path.isdir(os.path.join(colmap, "colmap", "sparse")):
        colmap = os.path.join(colmap, "colmap")
    mp = os.path.join(recon["raw_h5"], "metadata.json")
    if not os.path.isfile(mp):
        return {}, "no %s, so the nav clips are unknown" % mp
    meta = json.load(open(mp))
    if "nav" not in meta and "demos" in meta:
        meta = {"nav": [k for k, v in meta["demos"].items() if v.get("task_type") == "nav"]}
    try:
        out = su.derive(colmap, recon["input_dir"], recon["raw_h5"], meta)
    except SystemExit as e:
        return {}, str(e).strip().splitlines()[0]
    except Exception as e:
        return {}, f"{type(e).__name__}: {e}"
    return ({"scene_up": out["scene_up"],
             "scene_units_per_metre": round(out["scene_units_per_metre"], 4)}, "")


def render(vals: dict, recon_name: str, demo: str, gauge_note: str) -> str:
    """Format the config file."""
    L = [f"# Generation config for the tree built by configs/recon_{recon_name}.yaml.",
         "# Written by `momasplat new-variant`. Paths use ${root} so this stays portable.",
         "#",
         "# Use it with:",
         f"#     momasplat generate --domain {vals['_domain']} "
         f"--variant {vals['_variant']} --demo {demo}",
         "",
         "# A from-scratch COLMAP tree needs the odometry->scene bridge, so the novel camera",
         "# is built in metric units.",
         "metric_cam: true",
         ""]
    if "scene_up" in vals:
        L += ["# Derived by `momasplat scene-up` from this tree's own nav cameras. Re-derive",
              "# these after any re-run of --step scene: a new COLMAP is a new gauge.",
              f"scene_units_per_metre: {vals['scene_units_per_metre']}",
              "scene_up: [%s]" % ", ".join(f"{x:.6f}" for x in vals["scene_up"]), ""]
    else:
        # ★ Do NOT write `scene_up: null`. A variant layers OVER the domain config, so a null
        # here would override a working value with nothing -- worse than leaving the key out.
        # Omitted, the domain config's own vertical and scale are inherited, which is what the
        # shipped real variant does.
        L += ["# The scene vertical could not be derived here, so this variant inherits",
              f"# configs/{vals['_domain']}.yaml's. Reason:",
              f"#     {gauge_note}",
              "#",
              "# Check the inherited vertical is right for THIS tree before trusting a",
              "# placement: `object-poses` prints the angle between scene_up and the direction",
              "# the recorded object stands in. Good trees read 0.1-3.6 deg.",
              "",
              "# ---------------------------------------------------------------------------",
              "# SET THIS. The scale is tree-specific and the inherited value is NOT yours:",
              "# every reconstruction has its own arbitrary COLMAP gauge, so the domain",
              "# config's number belongs to a different tree. Our real domain config carries",
              "# 9.71 while the from-scratch real tree measures 16.97 -- a factor of 1.75,",
              "# which moves where every novel camera is placed.",
              "#",
              "# Get it from the object's known height: `object-poses` prints the height it",
              "# solves in scene units, and units / metres is the scale. Pass the same number",
              "# to `bridge --scale`.",
              "#",
              "# scene_units_per_metre: <measure it>",
              "# ---------------------------------------------------------------------------",
              ""]

    for k in ("scene_checkpoint", "scene_colmap_dir", "scene_images_dir", "scene_poses"):
        if k in vals:
            L.append(f"{k}: {vals[k]}")
    L += ["", "object_sources:"]
    for k in ("object_ckpt", "object_data_dir", "object_poses"):
        if k in vals:
            L.append(("  - " if k == "object_ckpt" else "    ") + f"{k}: {vals[k]}")
    L.append("")
    for k in ("h5_demo_dir", "source_h5_dir", "start_stop_json", "ik_start_end_json",
              "intrinsics_json", "il_frames_dir", "sim3_json"):
        if k in vals:
            L.append(f"{k}: {vals[k]}")
    L += ["cam_offset_json: null",
          "",
          "# The sampler envelope. base.yaml ships 0.22 / 15 deg, which was tuned for one",
          "# capture; a from-scratch tree usually wants less. Widen it only after a run shows",
          "# the poses are reachable -- too wide silently yields nothing.",
          "uniform_range: 0.08",
          "yaw_clip_deg: 8",
          "",
          "# Draw the base yaw from the SAME band the clip accepts. base.yaml ships 20 deg,",
          "# and a draw distribution wider than the gate throws that fraction of every run",
          "# away before anything else is checked -- 20 against a clip of 8 is 60%, which on",
          "# one sim tree was enough to accept nothing at all and still exit 0.",
          "base_yaw_perturb_deg: 8",
          "",
          f"default_demo: {demo}",
          ""]
    return "\n".join(L)
