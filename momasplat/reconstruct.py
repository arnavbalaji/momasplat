"""Reconstruction stages (walkthrough Steps 0-3), one entry point for sim and real.

    bin/momasplat reconstruct --domain real --step segment
    bin/momasplat reconstruct --domain real --step all

Each stage shells out to the existing pipeline script with a config written in the shape THAT
script reads — the shapes differ between scripts, which is a large part of why these steps were
hard to run. The schema differences are encoded here once instead of in every hand-made YAML.

Every stage runs in one environment, `momasplat_gen`. The working configs previously named
four of them.
"""
from __future__ import annotations
import os, subprocess, yaml
from . import config as _cfg

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(HERE, "configs")

# `segment` and `track` are the same script split at its verification gate: segment runs
# GroundingDINO and produces masks to look at, track runs SAM2 over them. The split is what
# lets a detached run work -- the gate was a bare input().
STEPS = ("prep", "segment", "track", "scene", "object")

# `poses` is not a pipeline stage. It is the scene step's post-training work, exposed
# separately so a scene run that trained fine and failed afterwards can be finished without
# retraining the splat. See docs/troubleshooting.md.
EXTRA_STEPS = ("poses",)

SCRIPTS = {
    "segment": "run_segmentation_parallel.py",
    "track":   "run_segmentation_parallel.py",
    "scene":   "run_scene_gsplat_with_gsam.py",
    "object":  "run_object_gsplat.py",
}

# What each stage tells run_segmentation_parallel.py to leave out.
_SEG_SKIP = {"segment": "sam2,postprocessing", "track": "gsam"}


def _find_conda(configured):
    """Kept as a name; the implementation lives in config.find_conda so the two entry points
    cannot drift apart."""
    return _cfg.find_conda(configured)


def load(domain: str) -> dict:
    # Accept the config's own stem as well as the short name: the files are called
    # `recon_sim.yaml`, so `--domain recon_sim` is a reasonable thing to type and used to build
    # `recon_recon_sim.yaml`.
    if domain.startswith("recon_"):
        domain = domain[len("recon_"):]
    path = os.path.join(CONFIGS, f"recon_{domain}.yaml")
    if not os.path.exists(path):
        avail = sorted(f[len("recon_"):-len(".yaml")] for f in os.listdir(CONFIGS)
                       if f.startswith("recon_") and f.endswith(".yaml") and f != "recon_base.yaml")
        raise SystemExit(
            f"momasplat: no reconstruction config {os.path.basename(path)}.\n"
            f"  `--domain` here names a RECONSTRUCTION config, not sim/real. Available:\n"
            + "".join(f"      {a}\n" for a in avail)
            + "  Add your own as configs/recon_<name>.yaml; docs/pipeline.md describes the layering.")
    base = yaml.safe_load(open(os.path.join(CONFIGS, "recon_base.yaml")))
    dom = yaml.safe_load(open(path))
    cfg = _cfg._deep_merge(base, dom)
    # MOMASPLAT_ROOT, and the refusal when it points nowhere. Shared with config.load; this
    # call is what was missing, so `reconstruct` used our paths whatever the reader set.
    _cfg.resolve_root(cfg)
    cfg["conda_bin"] = _find_conda(cfg.get("conda_bin"))
    # ${repo_root} lets configs point at third_party/<repo> instead of hard-coding an absolute
    # path under one person's home. HERE is this checkout's root.
    return _cfg._expand(cfg, {"root": cfg["root"], "domain": cfg["domain"], "repo_root": HERE,
                              "env": _cfg.env_name()})


def _env(cfg: dict) -> dict:
    """Environment for every shelled-out stage.

    WANDB_MODE=disabled by default: the pipeline scripts call wandb.init() unconditionally, so a
    fresh clone dies at Step 0 unless the user happens to have a wandb account configured. Set
    MOMASPLAT_WANDB=1 to re-enable.
    """
    e = dict(os.environ)
    if cfg.get("assume_verified"):
        e["MOMASPLAT_ASSUME_VERIFIED"] = "1"
    # The real h5 stores obs/tiago_head_image as BGR while sim frames are genuinely RGB, so
    # this is per-domain. Getting it wrong swaps the channels, which degrades GroundingDINO --
    # text-prompted on natural images -- and therefore every mask downstream.
    e["SOURCE_BGR"] = "1" if cfg.get("source_bgr") else "0"
    # Pool the navigation clips for the 6.3 bridge. filter_frames.py otherwise keeps the
    # single best clip, and after the size filter the object BA may register too few nav
    # frames for `estimate_sim3_from_cameras.py`, which needs four shared cameras. This is a
    # config key rather than an env var because it is the first thing to reach for when 6.3
    # fails.
    if cfg.get("nav_all_clips"):
        e["MOMA_NAV_ALL_CLIPS"] = "1"
    # The capture's own intrinsics must reach COLMAP. `reconstruct_sparse.sh` falls back to a
    # hardcoded "1507.21, 1508.42, 960, 540" and the mapper runs with
    # --Mapper.ba_refine_focal_length 0, so a capture whose focal differs is reconstructed with
    # the wrong camera and can never correct it. One of our own trees came out 3.1% off this
    # way: the CLI wrote intrinsics.json and passed it to nobody. A wrong focal costs ~4 dB of
    # splat PSNR and bends the camera cloud out of plane, which breaks `scene-up` as well.
    if "COLMAP_CAM_PARAMS" not in e:
        _k = cfg.get("intrinsics")
        if not _k:
            try:
                import json
                with open(cfg["intrinsics_json"]) as _f:
                    _k = json.load(_f)
            except Exception:
                _k = None
        if _k and all(_x in _k for _x in ("fx", "fy", "cx", "cy")):
            e["COLMAP_CAM_PARAMS"] = (f"{float(_k['fx'])}, {float(_k['fy'])}, "
                                      f"{float(_k['cx'])}, {float(_k['cy'])}")
    if os.environ.get("MOMASPLAT_WANDB", "0") != "1":
        e["WANDB_MODE"] = "disabled"
        e["WANDB_SILENT"] = "true"
    return e


def _write_intrinsics(cfg: dict) -> None:
    """Write <input_dir>/intrinsics.json from the config if it is not there.

    run_object_gsplat.py requires this file and no other stage writes it, so a from-scratch
    run would die at the object step without it. The same numbers are the generation config's
    K_ros; keep the two in step.
    """
    import json
    path = os.path.join(cfg["input_dir"], "intrinsics.json")
    if os.path.exists(path):
        return
    if "intrinsics" not in cfg:
        raise SystemExit(f"momasplat: {path} is missing and configs/recon_{cfg['domain']}.yaml "
                         "has no `intrinsics:` block to write it from.")
    os.makedirs(cfg["input_dir"], exist_ok=True)
    with open(path, "w") as f:
        json.dump(cfg["intrinsics"], f, indent=2)
    print(f"[momasplat] wrote {path} from config")


def _nav_demos(input_dir: str, from_man_approach: bool = False) -> list:
    """Which demos are navigation, from <input_dir>/metadata.json.

    §6.2.2 requires nav frames in the object reconstruction: the base is parked during
    manipulation, so without them there is no baseline and the reconstruction has no scale.
    Both metadata schemas are read -- the rich one keyed by demo, and the flat nav/man lists.

    `from_man_approach` also offers each manipulation demo's own driving approach, which is
    better bridge data than a separate nav clip: a moving camera watching a static object, in
    the same episode, already posed by the scene model. `build_nav_man_intervals` uses the
    pre-manipulation prefix for such a demo, so the half where the object moves -- which would
    break 6.3's static-object premise -- is excluded.
      WHY IT MATTERS, measured on the from-scratch sim run: the 6.3 fit got 7 shared cameras
      spanning 56 frames and **1 of 7 RANSAC inliers**, which left the object model sitting
      33.32 deg off the scene vertical (real's, from a 31/31 fit, is 6.46 deg off) and capped the
      placement at IoU 0.544 against real's 0.846. The support-plane placement corrects position
      and SCALE but inherits ROTATION from 6.3, so no amount of placement work fixes it.
      demo_8's approach alone contributes 44 scene-registered frames.
    """
    import json
    mp = os.path.join(input_dir, "metadata.json")
    if not os.path.exists(mp):
        raise SystemExit(f"momasplat: need {mp} to tell which demos are navigation, or set "
                         "`object.nav_demo` in configs/recon_base.yaml.")
    m = json.load(open(mp))
    nav = ([k for k, v in m["demos"].items() if v.get("task_type") == "nav"]
           if isinstance(m, dict) and "demos" in m else list(m.get("nav", [])))
    if not nav:
        raise SystemExit(f"momasplat: {mp} lists no navigation demos. Object reconstruction "
                         "needs them for scale (paper 6.2.2).")
    print(f"[momasplat] nav demos (from metadata.json): {', '.join(sorted(nav))}")
    if from_man_approach:
        man = ([k for k, v in m["demos"].items() if v.get("task_type") == "man"]
               if isinstance(m, dict) and "demos" in m else list(m.get("man", [])))
        extra = [d for d in man if d not in nav]
        if extra:
            print("[momasplat] nav_from_man_approach: ALSO offering the driving approach of "
                  f"{', '.join(sorted(extra))} to the 6.3 bridge (their pre-manipulation prefix "
                  "only -- the object must be static)")
            nav = sorted(set(nav) | set(extra))
    return sorted(nav)


def _write(path: str, body: dict) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(body, f, sort_keys=False)
    return path


def step_config(cfg: dict, step: str, out_dir: str) -> str:
    """Emit the per-step YAML in the shape that step's script actually reads."""
    E, P = cfg["env_name"], cfg["paths"]
    if step in ("segment", "track"):
        params = dict(cfg["segment"])
        params["skip"] = _SEG_SKIP[step]
        body = {
            "env": {"cuda_devices": cfg["cuda_devices"],
                    "gsam_env": E, "sam2_env": E,
                    "gsam_repo_dir": P["gsam_repo_dir"], "gsam_work_dir": P["gsam_work_dir"],
                    "gsam_script_path": P["gsam_script_path"],
                    "sam2_repo_dir": P["sam2_repo_dir"], "sam2_work_dir": P["sam2_work_dir"],
                    "pack_rgba_script_path": P["pack_rgba_script_path"]},
            "params": params,
            "data": {"input_dir": cfg["input_dir"], "class_name": cfg["class_name"],
                     "num_objects": cfg["segment"]["num_objects"]},
        }
    elif step == "scene":
        body = {
            "paths": {"epic_fields_code_dir": P["epic_fields_code_dir"]},
            "env": {"cuda_devices": cfg["cuda_devices"], "colmap_env": E, "nerf_env": E},
            "params": dict(cfg["scene"]),
            "data": {"input_dir": cfg["input_dir"]},
        }
    elif step == "object":
        o = dict(cfg["object"])
        # run_object_gsplat.py splits its keys across three sections, and -- unlike the scene
        # script -- it does NOT derive nav_demo itself. Missing nav_demo is a KeyError at the
        # Sim(3) step, after VGGT has already run.
        # These were two environments, split only because two different packages are both
        # called `pycolmap`. With the pure-python one vendored as `pycolmap_scene`, one env
        # serves both. See docs/install.md.
        if not o.get("nav_demo"):
            o["nav_demo"] = _nav_demos(cfg["input_dir"],
                                       bool(cfg.get("nav_from_man_approach")))
        body = {
            "env": {"cuda_devices": cfg["cuda_devices"], "conda_env": E, "filter_env": E},
            "script_dirs": {k: P[k] for k in
                            ("rename_script_dir", "sim3_script_dir", "trainer_script_dir",
                             "interpolate_script_dir", "vggt_script_dir") if k in P},
            "paths": {"root_dir": cfg["input_dir"],
                      **{k: o.pop(k) for k in
                         ("colmap_path", "metadata_json", "intrinsics_json", "il_frames_subdir",
                          "sim3_output_subpath", "aligned_subfolder", "object_result_dir")
                         if k in o}},
            "params": o,
            "data": {"input_dir": cfg["input_dir"]},
        }
    else:
        raise SystemExit(f"no config shape for step {step!r}")
    return _write(os.path.join(out_dir, f"{step}.yaml"), body)


# What each stage writes. `--force` removes these before re-running, because the underlying
# scripts SKIP any demo whose outputs already exist and have no overwrite flag of their own:
# change a config, re-run, and you silently keep the old results. That cost a wrong-colour
# segmentation pass here on 2026-10-19 -- the log said source_bgr=1 and the frames were the
# stale swapped ones.
_OUTPUTS = {
    "prep": ["il_frames_padded", "il_frames_start_end", "original_il_data", "processed_il_data",
             "processed_il_vis", "videos", "start_end_frames.json",
             "global_start_end_frames.json", "merged.mp4"],
    "segment": ["gsam_outputs", "il_frames_padded/start_clicks.json"],
    "track":   ["sam2_outputs", "masks"],
    # scene_colmap/colmap is listed because a failed colmap run leaves a non-empty directory
    # behind, which the stage's own "does a model exist?" test would accept.
    "scene":   ["scene_colmap/colmap", "gsplat_scene"],
    # The object stage names its dirs after its settings, so these must be globs.
    # `filtered_obj_*` has to go too: filter_frames.py copies newly selected frames into
    # `images/` without emptying it, so a re-run would train on the union of both selections.
    "object":  ["object_gsplat_results*", "filtered_obj_*"],
}


def _clear(cfg: dict, step: str) -> None:
    """Remove a stage's outputs so it genuinely re-runs.

    Entries are globs: the object stage names its output directory after its own settings, so
    a literal name matches nothing and `--force` would silently clear nothing.
    """
    import glob, shutil
    base = cfg["input_dir"]
    hit = False
    for rel in _OUTPUTS.get(step, []):
        for t in sorted(glob.glob(os.path.join(base, rel))):
            hit = True
            if os.path.isdir(t) and not os.path.islink(t):
                print(f"[momasplat] --force: removing dir  {t}")
                shutil.rmtree(t)
            else:
                print(f"[momasplat] --force: removing file {t}")
                os.remove(t)
    if not hit:
        # A guard that does nothing silently is indistinguishable from a guard that did not run.
        print(f"[momasplat] --force: nothing to remove for step {step} under {base}")


#: Artefacts whose presence means `input_dir` is a LIVE reconstruction, not an empty workspace.
_LIVE_MARKERS = ("il_frames_padded", "scene_colmap", "shared_frames_merged", "merged.mp4")


def _guard_inplace(cfg: dict, steps: list, force: bool, dry: bool = False) -> None:
    """Refuse to overwrite a reconstruction that already exists, unless asked explicitly.

    The shipped domain configs point `input_dir` at the live trees, where the existing
    reconstructions live and from which every generation config reads. `--step prep` would
    re-extract into one and `--force` would delete a stage's outputs there first, which is
    what someone following the README in order would do on their first afternoon.

    This is why the `recon_scratch_*.yaml` configs exist: they point at a throwaway tree. Use
    that pattern to exercise the pipeline, and a domain config only to genuinely rebuild.
    """
    out = cfg.get("input_dir", "")
    present = [m for m in _LIVE_MARKERS if os.path.exists(os.path.join(out, m))]
    if not present:
        # Stamping is the one thing this function WRITES, so it is the reason the guard used
        # to be skipped on a dry run -- which made --dry-run print a prep command the real
        # run would refuse outright. Suppress the write instead of suppressing the check.
        if not dry:
            _stamp_tree(cfg)
        return
    # A tree this CLI built itself is not a tree to protect. Asking only whether a directory
    # "looks reconstructed" would also refuse `--force` on a throwaway tree created minutes
    # earlier, which is the normal way to redo a stage after changing a setting. The
    # provenance stamp distinguishes the two cases.
    own = _tree_stamp(out)
    if own and own.get("config") == cfg.get("_config_name"):
        print(f"[momasplat] {out} was built by this config "
              f"({own.get('config')}, {own.get('created', 'unknown date')}) -- proceeding.")
        return
    if os.environ.get("MOMASPLAT_ALLOW_INPLACE") == "1":
        print(f"[momasplat] WARNING: writing into the EXISTING reconstruction at {out} "
              f"(found {', '.join(present)}) -- MOMASPLAT_ALLOW_INPLACE=1 is set.")
        return
    print(f"[momasplat] REFUSING to run: {out} already holds a reconstruction")
    print(f"[momasplat]   found: {', '.join(present)}")
    print("[momasplat] Re-running stages here would overwrite it, and --force would delete")
    print("[momasplat] stage outputs first. Every generation config consumes this tree.")
    print("[momasplat]")
    print("[momasplat] To exercise the pipeline, copy the domain's recon config, point")
    print("[momasplat]   input_dir / scene.colmap_dir / scene.out_splat at a NEW directory,")
    print("[momasplat]   and pass --domain <that config's name>. configs/recon_scratch_real.yaml")
    print("[momasplat]   is a worked example.")
    if own:
        print(f"[momasplat]   (it carries a stamp from config '{own.get('config')}', "
              f"not '{cfg.get('_config_name')}')")
    print("[momasplat] To rebuild this tree on purpose: MOMASPLAT_ALLOW_INPLACE=1")
    raise SystemExit(2)


_STAMP = ".momasplat_tree.json"


def _tree_stamp(out: str) -> dict | None:
    """Read the provenance stamp a tree this CLI built carries, if any."""
    import json
    path = os.path.join(out, _STAMP)
    if not os.path.isfile(path):
        return None
    try:
        return json.load(open(path))
    except Exception:
        return None


def _stamp_tree(cfg: dict) -> None:
    """Record which config built this tree, so the guard can tell ours from a live one."""
    import datetime, json
    out = cfg.get("input_dir", "")
    if not out or _tree_stamp(out):
        return
    try:
        os.makedirs(out, exist_ok=True)
        json.dump({"config": cfg.get("_config_name"),
                   "created": datetime.date.today().isoformat(),
                   "note": "written by `momasplat reconstruct`; the in-place guard reads it"},
                  open(os.path.join(out, _STAMP), "w"), indent=1)
    except OSError as e:                         # pragma: no cover - permissions, not logic
        print(f"[momasplat] could not stamp {out}: {e}")


def _check_object_weights() -> str:
    """Check for the VGGT tracker checkpoint the object bundle adjustment loads.

    ``Fastvggt/eval/eval_custom_colmap.py`` runs with ``third_party/Fastvggt`` as its working
    directory and loads ``ckpt/model_tracker_fixed_e20.pt`` by relative path. It is 4.7 GB, so
    no repository carries it, and it lives under ``third_party/`` -- per checkout, not per
    environment. Without it the stage dies after the frame filter has already run.

    Returns:
        An explanation to print, or ``""`` when the checkpoint is present.
    """
    rel = os.path.join("third_party", "Fastvggt", "ckpt", "model_tracker_fixed_e20.pt")
    full = os.path.join(HERE, rel)
    try:
        if os.path.getsize(full) > 1000 * 1024 * 1024:
            return ""
    except OSError:
        pass
    return ("[momasplat] THE VGGT TRACKER CHECKPOINT IS NOT IN THIS CHECKOUT, so the bundle\n"
            "            adjustment would fail after the frame filter has already run:\n"
            "              %s\n" % rel
            + "            It is 4.7 GB and lives under third_party/, i.e. PER CHECKOUT.\n"
              "                python install.py\n"
              "            or fetch it directly (the URL is Fastvggt's own README):\n"
              "                curl -L -C - -o %s \\\n"
              "                    https://huggingface.co/facebook/VGGT_tracker_fixed/"
              "resolve/main/model_tracker_fixed_e20.pt\n" % rel)


def _check_segment_weights() -> str:
    """Check for the SAM-2 and GroundingDINO weights the segmentation stage loads.

    ``grounded_sam2_local_multiclass.py`` loads ``checkpoints/sam2.1_hiera_large.pt`` by
    relative path. Absent, the stage dies inside a stage log while the CLI prints only
    "step segment FAILED rc=1", so the reader has to go find that log to learn a 2.5 GB
    download is missing. The weights live under ``third_party/``, so a working environment plus
    a fresh clone is exactly this failure.

    The same three files are ``install.py``'s weights list; ``momasplat check`` is the
    authority, and this exists so an expensive stage refuses early.

    Returns:
        An explanation to print, or ``""`` when all three are present.
    """
    need = [
        os.path.join("third_party", "Grounded-SAM-2", "checkpoints", "sam2.1_hiera_large.pt"),
        os.path.join("third_party", "Grounded-SAM-2", "gdino_checkpoints",
                     "groundingdino_swint_ogc.pth"),
        os.path.join("third_party", "sam2-momasplat", "checkpoints", "sam2.1_hiera_large.pt"),
    ]
    missing = []
    for rel in need:
        full = os.path.join(HERE, rel)
        try:
            # A DANGLING SYMLINK globs as a file and raises on stat, and the repos ship small
            # placeholder files, so size is the test rather than existence.
            if os.path.getsize(full) < 10 * 1024 * 1024:
                missing.append(rel)
        except OSError:
            missing.append(rel)
    if not missing:
        return ""
    return ("[momasplat] THE SEGMENTATION WEIGHTS ARE NOT IN THIS CHECKOUT, so the stage\n"
            "            would fail on a FileNotFoundError inside its own log:\n"
            + "".join("              %s\n" % m for m in missing)
            + "            They are ~2.5 GB and live under third_party/, i.e. PER CHECKOUT --\n"
              "            a working environment does not carry them. Fetch them with:\n"
              "                python install.py\n"
              "            `momasplat check` lists these and everything else.\n")


def _check_prep_inputs(raw: str) -> str | None:
    """Explain why `raw` cannot be prepped, or None if it can.

    Two things are needed and neither produces an error when absent:

      * `demo_*.h5` -- the captures themselves. Without them prep exits 0 having done nothing.
      * `metadata.json` -- which demo is navigation and which is manipulation.
        `_load_demo_metadata` returns {} when it is missing or wrongly shaped, and then EVERY
        demo silently defaults to `man`. Navigation frames are what the object stage needs for
        scale and what the 6.3 bridge needs for shared cameras, so getting this wrong produces
        a reconstruction that completes and is wrong.

    Two metadata schemas are live and they are not interchangeable, so accept either and say
    which was found -- the per-demo `(nav)`/`(man)` tag in prep's own output is the confirmation
    that it took.
    """
    import glob as _glob
    import json as _json

    if not os.path.isdir(raw):
        return ("\n[momasplat] NOTHING TO PREP: that raw directory does not exist.\n"
                "    mkdir -p %s\n"
                "  then put your captures in it as demo_0.h5, demo_1.h5, ... (symlinks are\n"
                "  fine) together with a metadata.json saying which are navigation clips.\n"
                "  `momasplat show --domain <this domain>` prints every path a run will read."
                % raw)

    h5 = sorted(_glob.glob(os.path.join(raw, "demo_*.h5")))
    if not h5:
        other = [f for f in os.listdir(raw) if f.endswith(".h5")]
        extra = ("\n  There ARE .h5 files here, but prep matches `demo_*.h5` only: %s"
                 % ", ".join(sorted(other)[:4]) if other else "")
        return ("\n[momasplat] NOTHING TO PREP: no demo_*.h5 in that raw directory.%s\n"
                "  prep would exit 0 having done nothing, which looks exactly like a finished\n"
                "  run -- so this stops instead." % extra)

    meta = os.path.join(raw, "metadata.json")
    if not os.path.isfile(meta):
        return ("\n[momasplat] %d demo_*.h5 found, but there is no metadata.json beside them.\n"
                "    %s\n"
                "  Without it every demo is treated as MANIPULATION, with no error, and the\n"
                "  object stage then has no navigation frames for scale. Write both schemas,\n"
                "  because two are live and different scripts read different ones:\n"
                '    {"demos": {"demo_0": {"task_type": "nav"}, "demo_1": {"task_type": "man"}},\n'
                '     "nav": ["demo_0"], "man": ["demo_1"]}\n'
                "  Confirm it took by checking the (nav)/(man) tag prep prints per demo."
                % (len(h5), meta))

    try:
        m = _json.load(open(meta))
    except Exception as e:
        return ("\n[momasplat] metadata.json does not parse: %s\n    %s" % (e, meta))

    if not (isinstance(m, dict) and (m.get("demos") or m.get("nav") or m.get("man"))):
        return ("\n[momasplat] metadata.json has neither live schema, so every demo would\n"
                "  silently default to MANIPULATION. It needs `demos` (task_type per demo) or\n"
                "  `nav`/`man` lists -- write both:\n    %s" % meta)

    nav = m.get("nav") or [d for d, v in (m.get("demos") or {}).items()
                           if isinstance(v, dict) and v.get("task_type") == "nav"]
    print("[momasplat] %d demo_*.h5, metadata lists %d navigation demo(s)"
          % (len(h5), len(nav)))
    if not nav:
        print("[momasplat] ! no navigation demos listed. The object stage needs them for\n"
              "            scale (paper 6.2.2) and the 6.3 bridge needs them for shared\n"
              "            cameras, so it will refuse later. Not fatal for prep itself.")
    return None


def _link_colmap_images(cfg: dict) -> None:
    """Point the COLMAP model at the frames it was built from.

    Without this the scene step exits rc=1 even though the splat is fine: training writes
    every checkpoint, and then `interpolate_frames_with_outlier_detection.py` dies with

          ValueError: Image folder .../scene_colmap/frames does not exist.

      because gsplat's COLMAP `Parser` looks for `<data_dir>/images_rgba`, then
      `<data_dir>/images`, and otherwise falls back to `dirname(data_dir)/frames` -- a directory
      this pipeline never creates. The frames actually live in `<input_dir>/shared_frames_merged`.
    This failed on both domains unnoticed for some time, because the splat it produces is
    usable and every downstream consumer reads the checkpoint directly -- the exit code was
    the only symptom.
    """
    root = os.path.join(cfg["scene"]["colmap_dir"], "colmap")
    if not os.path.isdir(root):
        return
    link = os.path.join(root, "images")
    if os.path.exists(link):
        return
    frames = os.path.join(cfg["input_dir"], "shared_frames_merged")
    if not os.path.isdir(frames):
        print(f"[momasplat] scene: {frames} does not exist, so COLMAP's image folder cannot be "
              "linked. The splat will still train; the pose-interpolation sub-step will fail.")
        return
    os.symlink(frames, link)
    print(f"[momasplat] scene: linked {link} -> shared_frames_merged "
          "(the pose-interpolation sub-step needs it)")


def _write_scene_poses(cfg: dict) -> None:
    """Emit the per-demo camera track that generation reads as `scene_poses`.

    Generation requires this file and no stage used to write it, so a from-scratch run could
    reconstruct a scene perfectly and still not generate.

    A parked base is not a failure. If the base does not move during manipulation the scene
    reconstruction registers one frame of that demo, and that pose is the camera for the whole
    episode. Do not interpolate motion that did not happen. Where the base does move, every
    registered frame is written and gaps are filled from the nearest registered pose.
    """
    import json
    import numpy as np
    try:
        import pycolmap
    except Exception as e:                       # pragma: no cover - env problem, not logic
        print(f"[momasplat] scene poses SKIPPED: pycolmap unavailable ({e})")
        return
    model = os.path.join(cfg["scene"]["colmap_dir"], "colmap", "sparse", "0")
    if not os.path.isdir(model):
        model = os.path.join(cfg["scene"]["colmap_dir"], "sparse", "0")
    if not os.path.isdir(model):
        print(f"[momasplat] scene poses SKIPPED: no COLMAP model under {cfg['scene']['colmap_dir']}")
        return
    gfile = os.path.join(cfg["input_dir"], "global_start_end_frames.json")
    if not os.path.isfile(gfile):
        print(f"[momasplat] scene poses SKIPPED: {gfile} does not exist")
        return
    rec = pycolmap.Reconstruction(model)
    S = {}
    for im in rec.images.values():
        T = np.eye(4)
        T[:3, :3] = im.cam_from_world.rotation.matrix()
        T[:3, 3] = im.cam_from_world.translation
        S[int(os.path.splitext(im.name)[0])] = np.linalg.inv(T)
    for demo, rng in json.load(open(gfile)).items():
        lo, hi = int(rng[0]), int(rng[1])
        inside = sorted(g for g in S if lo <= g <= hi)
        if not inside:
            print(f"[momasplat] scene poses: {demo} has NO registered frame in [{lo},{hi}] "
                  "-- skipped (it cannot be generated without one)")
            continue
        fi = np.arange(lo, hi + 1, dtype=np.int64)
        cw = np.stack([S[min(inside, key=lambda g: abs(g - int(f)))] for f in fi])
        out = os.path.join(cfg["input_dir"], f"scene_poses_full_{demo}.npz")
        np.savez_compressed(out, frame_indices=fi, camtoworld=cw)
        note = "parked base, one pose" if len(inside) == 1 else f"{len(inside)} registered"
        print(f"[momasplat] scene poses -> {out}  ({len(fi)} frames, {note})")


def _ensure_object_sparse(cfg: dict) -> None:
    """Guarantee `<object_root>/sparse` exists, as the 6.3-ALIGNED model.

    Generation loads the object model through a COLMAP reader that looks for `sparse/`, but
    the object step creates that directory only transiently: `run_object_gsplat.py` copies
    `sparse_aligned` -> `sparse` just before training and nothing keeps it. Without this,
    generation dies several frames deep in another library with

          pycolmap_scene/scene_manager.py: IOError('no cameras file found')

      which names neither the object step nor the missing directory. Re-creating it here makes
      the object step's output self-contained.

    It must be `sparse_aligned`, not `sparse_ba`: the Gaussian model is trained on the aligned
    cameras, so the model's own frame is the scene frame. Linking the wrong one puts the object
    metres away and raises no error.
    """
    import shutil
    root = (cfg.get("object") or {}).get("model_root") or cfg.get("object_root")
    if not root:
        # Name it the way the object stage does -- run_object_gsplat.py builds
        #     filtered_obj_{object_index}{suffix}_all_{iou_threshold}
        # A glob plus cands[0] took the ALPHABETICALLY FIRST directory instead, so a tree with
        # more than one arm in it got the wrong one: with filtered_obj_0_all_0.5 beside
        # filtered_obj_0nocrop_all_0.5, '_' sorts before 'n' and the suffixed arm never got its
        # own `sparse`. Generation then fails in gsplat's loader with "no cameras file found",
        # which is the error this function exists to prevent.
        import glob as _g
        from .config import object_dir_names
        _o = cfg.get("object") or {}
        _idx, _sfx = _o.get("object_index", 0), (_o.get("suffix", "") or "")
        _iou = _o.get("iou_threshold", 0.5)
        canon = os.path.join(cfg["input_dir"], object_dir_names(cfg)[0])
        cands = sorted(_g.glob(os.path.join(cfg["input_dir"], "filtered_obj_*")))
        if os.path.isdir(canon):
            root = canon
            others = [c for c in cands if c != canon]
            if others:
                print(f"[momasplat] {len(others)} other object model root(s) present "
                      f"({', '.join(os.path.basename(c) for c in others)}); using "
                      f"{os.path.basename(canon)}, which object_index={_idx}, "
                      f"suffix={_sfx!r} and iou_threshold={_iou} name.")
        elif len(cands) == 1:
            root = cands[0]
        elif cands:
            print(f"[momasplat] object sparse/: {canon} is not there and {len(cands)} other "
                  f"object model roots are ({', '.join(os.path.basename(c) for c in cands)}). "
                  "Refusing to guess -- set object.model_root, or check object_index/suffix/"
                  "iou_threshold against the directory the object stage wrote.")
            return
        else:
            root = None
    if not root or not os.path.isdir(root):
        print("[momasplat] object sparse/: no object model root found; nothing to do")
        return
    dst = os.path.join(root, "sparse")
    if os.path.isdir(dst) and os.path.exists(os.path.join(dst, "cameras.bin")):
        print(f"[momasplat] object sparse/ already present: {dst}")
        return
    src = os.path.join(root, "sparse_aligned")
    if not os.path.isdir(src):
        print(f"[momasplat] object sparse/ NOT created: {src} does not exist. Generation will "
              "fail with \"no cameras file found\" -- the 6.3 alignment step did not produce "
              "an aligned model.")
        return
    if os.path.islink(dst) or os.path.isfile(dst):
        os.unlink(dst)
    shutil.copytree(src, dst, dirs_exist_ok=True)
    print(f"[momasplat] object sparse/ <- sparse_aligned (the 6.3-aligned model): {dst}")


def _scene_failure_hint(cfg: dict, domain: str) -> None:
    """Say which half of the scene step failed, because the exit code does not.

    A long run ending in a red line reads as "the splat failed", and here that is usually
    backwards: training writes `checkpoint-*` and `output.zip` well before the stage ends, and
    a post-training sub-step failing takes the stage's exit code down with it.
    """
    import glob
    out = cfg["scene"].get("out_splat")
    cks = sorted(glob.glob(os.path.join(out, "checkpoint-*"))) if out else []
    if not cks:
        print("[momasplat] no checkpoint under "
              f"{out} -- the TRAINING itself did not finish. Read the stage log.")
        return
    best = max(cks, key=lambda c: int(c.rsplit("-", 1)[-1]))
    print("[momasplat] ")
    print(f"[momasplat] the splat is present: {best}")
    print("[momasplat]   so the failure is in a POST-TRAINING sub-step, not in training. Do NOT")
    print("[momasplat]   re-run `--step scene` -- that retrains from zero. Finish the stage with:")
    print(f"[momasplat]       bin/momasplat reconstruct --domain {domain} --step poses")
    print("[momasplat]   and read the stage log for the sub-step that actually failed.")


def _check_object_sim3(cfg: dict) -> None:
    """Report the quality of the 6.3 object->scene Sim(3), which nothing else does.

    The object step exits 0 whatever the 6.3 fit's inlier count is, and a badly unfitted
    Sim(3) can leave the aligned object a hundred times too small while the stage goes on to
    train a splat on it.

    The ratio is the check, not the units: comparing the object's trimmed extent against the
    scene's needs no metre scale and no ground truth, so it works on any capture.

    A bad Sim(3) is not necessarily fatal, because `object-poses` re-measures the object's
    height against the recorded mask and rescales the model. So this prints a verdict rather
    than failing the stage -- but do not go on believing the Sim(3).
    """
    import glob
    cands = sorted(glob.glob(os.path.join(cfg["input_dir"], "filtered_obj_*")))
    if not cands:
        return
    root = cands[-1]
    log = os.path.join(root, "pipeline_logs", "05_estimate_sim3.log")
    # The aligned COLMAP model, not the .ply beside it -- same points, and it reads with
    #   pycolmap, which this stage already requires. The .ply needs `plyfile`, which is not in
    #   the environment spec, so a check written against it silently reports nothing.
    aligned = os.path.join(root, "sim3_results", "colmap_object_aligned_sim3_pose_only")
    print("\n[momasplat] --- 6.3 object->scene Sim(3) quality ---")
    if os.path.isfile(log):
        for line in open(log):
            if any(k in line for k in ("[RANSAC]", "Mean Camera Center Error", "Scale:",
                                       "Common frames after filtering", "collapsed vs init")):
                print("[momasplat]   " + line.split("] ")[-1].rstrip())
    if not os.path.isdir(aligned):
        print(f"[momasplat]   no aligned model at {aligned} -- cannot size-check the fit")
        return
    try:
        import numpy as np
        import pycolmap

        def extent(model_dir):
            """Longest side of the point cloud, 90th-percentile trimmed.

            Trimmed because the raw VGGT cloud's extent is dominated by outliers, which
            makes an untrimmed extent meaningless.
            """
            P = np.array([p.xyz for p in pycolmap.Reconstruction(model_dir).points3D.values()])
            d = np.linalg.norm(P - np.median(P, 0), axis=1)
            return float(np.ptp(P[d < np.percentile(d, 90)], axis=0).max())

        obj = extent(aligned)
        scn = extent(os.path.join(cfg["scene"]["colmap_dir"], "colmap", "sparse", "0"))
    except Exception as e:                       # pragma: no cover - reporting only
        print(f"[momasplat]   could not size-check the fit: {e}")
        return
    pct = 100.0 * obj / scn if scn else 0.0
    print(f"[momasplat]   aligned object extent {obj:.4f} units vs scene extent {scn:.2f} "
          f"units = {pct:.3f}% of the scene")
    if pct < 0.5:
        print("[momasplat]   that is far too small. A graspable object is a few percent of a")
        print("[momasplat]      room, so the Sim(3) SCALE IS WRONG. Read the inlier count above:")
        print("[momasplat]      if few cameras agree, the transform is UNFITTED, not mis-scaled,")
        print("[momasplat]      and the reported scale is whichever hypothesis was drawn first.")
        print("[momasplat]      The cause is too few cameras shared between the object and scene")
        print("[momasplat]      reconstructions, or shared ones spanning too short an arc --")
        print("[momasplat]      `nav_all_clips: true` offers the fit more of them.")
        print("[momasplat]      Do NOT trust this Sim(3). `momasplat object-poses` re-measures")
        print("[momasplat]      the object's size against the RECORDED mask and can absorb a bad")
        print("[momasplat]      scale -- that is how the real capture's 1.48x shortfall was")
        print("[momasplat]      handled -- but CHECK ITS REPORTED IoU before generating anything.")
    elif pct > 25.0:
        print("[momasplat]   that is far too large for a graspable object. Same conclusion, "
              "opposite direction.")
    else:
        print("[momasplat]   that is a plausible size for a graspable object.")


def _object_failure_hint(cfg: dict, domain: str) -> None:
    """The 6.3 bridge's characteristic failure, and the one setting that addresses it."""
    import glob
    root = None
    for c in glob.glob(os.path.join(cfg["input_dir"], "filtered_obj_*")):
        root = c
    log = os.path.join(root, "pipeline_logs", "05_estimate_sim3.log") if root else None
    txt = open(log).read() if log and os.path.isfile(log) else ""
    if "Need at least 4 common camera poses" not in txt:
        return
    got = [l for l in txt.splitlines() if "common camera poses" in l or "Total common frames" in l]
    print("[momasplat] ")
    print("[momasplat] the 6.3 object->scene Sim(3) failed for lack of shared cameras, not")
    print("[momasplat]   because anything crashed. The object VGGT run and the scene COLMAP run")
    print("[momasplat]   must POSE THE SAME FRAMES TWICE, and too few navigation frames survived")
    print("[momasplat]   into both:")
    for l in got:
        print(f"[momasplat]       {l.split('] ')[-1]}")
    print("[momasplat]   Nav frames are where the object is small and far, so the object BA drops")
    print("[momasplat]   most of them. The first thing to try is to stop throwing away nav clips:")
    print(f"[momasplat]       nav_all_clips: true    in configs/recon_{domain}.yaml")
    print("[momasplat]   which pools the registered nav frames of EVERY clip instead of keeping")
    print("[momasplat]   only the single best one, then re-run --step object --force.")


def run(domain: str, step: str, dry: bool = False, gpu: str | None = None,
        assume_verified: bool = False, force: bool = False) -> int:
    cfg = load(domain)
    cfg["_config_name"] = domain
    if gpu:
        cfg["cuda_devices"] = str(gpu)
    out_dir = os.path.join(cfg["root"], "runs", f"recon_{domain}")
    cfg["assume_verified"] = bool(assume_verified)
    if step == "all":
        steps = list(STEPS)
        if not assume_verified:
            # Stop at the mask-verification gate rather than walking through it. Everything
            # downstream inherits these masks, so this is the cheapest place to catch a bad
            # detection -- see run_segmentation_parallel.py's gate.
            steps = steps[:steps.index("track")]
    else:
        steps = [step]

    # Guard only the destructive cases: `--step prep` re-extracts the whole tree and `--force`
    # deletes a stage's outputs, while resuming with track/scene/object is additive and is the
    # normal way to continue after the mask-verification stop.
    if "prep" in steps or force:
        # Run on a dry run too: `--dry-run --step prep` against a live tree used to print the
        # extraction command and exit 0 while the real run refused, so the one case where a dry
        # run matters most was the one it got wrong. It writes nothing in dry mode.
        _guard_inplace(cfg, steps, force, dry=dry)

    for s in steps:
        if force and not dry:
            _clear(cfg, s)
        if s in ("segment", "track"):
            problem = _check_segment_weights()
            if problem:
                print(problem)
                if not dry:
                    return 2
        if s == "object":
            problem = _check_object_weights()
            if problem:
                print(problem)
                if not dry:
                    return 2
        if s == "object" and not dry:
            _write_intrinsics(cfg)
        if s == "scene" and not dry:
            _link_colmap_images(cfg)
        if s == "poses":
            print(f"\n[momasplat] === step poses ({domain}) ===")
            print("[momasplat] the scene step's post-training work, re-runnable on its own")
            if dry:
                continue
            _link_colmap_images(cfg)
            _write_scene_poses(cfg)
            continue
        if s == "prep":
            # Step 0: raw demo_*.h5 -> videos, frames, merged.mp4, frame-index JSONs.
            # WORKERS is capped: the script defaults to nproc, which maxes a shared machine.
            sh = os.path.join(cfg["repo"], "data", "generate_initial_video_parallel.sh")
            raw, out = cfg["raw_h5"], cfg["input_dir"]
            # Must go through `conda run` rather than bare bash: the script calls plain
            # `python`, which otherwise resolves to the system interpreter.
            cmd = [cfg["conda_bin"], "run", "--no-capture-output", "-n", cfg["env_name"],
                   "bash", sh, raw, out, str(cfg.get("prep_workers", 8))]
            print(f"\n[momasplat] === step prep ({domain}) ===")
            print(f"[momasplat] raw  {raw}")
            print(f"[momasplat] out  {out}")
            print("[momasplat] $ " + " ".join(cmd))
            # Check the input before spending an hour on it. prep's own script prints
            # "[skip] all outputs already present" and exits 0 when it finds nothing to do, so
            # an empty raw/ is indistinguishable from a finished run. This is also the first
            # command a new reader runs, against a data root they have just created.
            problem = _check_prep_inputs(raw)
            if problem:
                print(problem)
                if not dry:
                    return 2
            if dry:
                continue
            rc = subprocess.call(cmd, cwd=cfg["repo"], env=_env(cfg))
            if rc != 0:
                print(f"[momasplat] step prep FAILED rc={rc}")
                return rc
            continue
        path = step_config(cfg, s, out_dir)
        cmd = [cfg["conda_bin"], "run", "--no-capture-output", "-n", cfg["env_name"],
               "python", os.path.join(cfg["repo"], SCRIPTS[s]), "--config", path]
        print(f"\n[momasplat] === step {s} ({domain}) ===")
        print(f"[momasplat] config -> {path}")
        print(f"[momasplat] $ cd {cfg['repo']} && " + " ".join(cmd))
        if dry:
            continue
        rc = subprocess.call(cmd, cwd=cfg["repo"], env=_env(cfg))
        if rc != 0:
            print(f"[momasplat] step {s} FAILED rc={rc}")
            if s == "scene":
                _scene_failure_hint(cfg, domain)
            if s == "object":
                _object_failure_hint(cfg, domain)
            return rc
        if s == "scene":
            _write_scene_poses(cfg)
        if s == "object":
            _ensure_object_sparse(cfg)
            _check_object_sim3(cfg)
    if step == "all" and not assume_verified:
        print("\n[momasplat] Stopped after segmentation so you can LOOK at the masks.")
        print(f"[momasplat] They are under {cfg['input_dir']}/gsam_output/")
        print("[momasplat] Happy with them? Continue with:")
        print(f"[momasplat]     bin/momasplat reconstruct --domain {domain} "
              "--step track   # then --step scene, --step object")
    return 0
