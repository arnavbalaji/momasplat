"""Reconstruction stages (walkthrough Steps 0-3), one entry point for sim and real.

    bin/momasplat reconstruct --domain real --step segment
    bin/momasplat reconstruct --domain real --step all

Each stage shells out to the existing pipeline script with a config written in the shape THAT
script reads — the shapes differ between scripts, which is a large part of why these steps were
hard to run. The schema differences are encoded here once instead of in every hand-made YAML.

★ Every stage runs in ONE env (`momasplat_gen`). The working configs previously named four
  (moma / gsplat_wg_og / sam2 / fastvggt); that is the whole point of the env merge.
"""
from __future__ import annotations
import os, subprocess, yaml
from . import config as _cfg

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(HERE, "configs")

# ★ `segment` and `track` are the SAME script, split at its human verification gate:
#   segment = GroundingDINO detection (cheap, produces masks to look at)
#   track   = SAM2 video tracking + postprocessing (expensive, inherits those masks)
# Splitting them is why a detached run works at all -- the gate used to be a bare input().
STEPS = ("prep", "segment", "track", "scene", "object")

# ★ `poses` IS NOT A PIPELINE STAGE. It is the scene step's POST-TRAINING work, exposed on
#   its own so a scene run that trained fine and then failed afterwards can be finished
#   WITHOUT retraining the splat (7 h on a 4-demo subset). That is not hypothetical: the
#   scene step exited rc=1 on BOTH domains for days while the splat was perfect, because
#   `interpolate_frames_with_outlier_detection.py` wanted a frames dir this pipeline never
#   creates -- and a non-zero rc skipped `_write_scene_poses`, which generation needs.
#   See docs/KNOWN_ISSUES.md.
EXTRA_STEPS = ("poses",)

SCRIPTS = {
    "segment": "run_segmentation_parallel.py",
    "track":   "run_segmentation_parallel.py",
    "scene":   "run_scene_gsplat_with_gsam.py",
    "object":  "run_object_gsplat.py",
}

# What each stage tells run_segmentation_parallel.py to leave out.
_SEG_SKIP = {"segment": "sam2,postprocessing", "track": "gsam"}


def _find_conda(configured: str | None) -> str:
    """Resolve the conda binary.

    A hardcoded path under one person's home makes the repo unusable for anyone else, so the
    configured value is only a hint: it wins if it exists, otherwise fall back to $CONDA_EXE,
    then PATH, then the usual install locations.
    """
    import shutil
    cands = [configured, os.environ.get("CONDA_EXE"), shutil.which("conda"),
             os.path.expanduser("~/miniconda3/bin/conda"),
             os.path.expanduser("~/miniforge3/bin/conda"),
             os.path.expanduser("~/anaconda3/bin/conda")]
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise SystemExit("momasplat: cannot find conda. Set CONDA_EXE or `conda_bin` in "
                     "configs/recon_base.yaml.")


def load(domain: str) -> dict:
    base = yaml.safe_load(open(os.path.join(CONFIGS, "recon_base.yaml")))
    dom = yaml.safe_load(open(os.path.join(CONFIGS, f"recon_{domain}.yaml")))
    cfg = _cfg._deep_merge(base, dom)
    cfg["conda_bin"] = _find_conda(cfg.get("conda_bin"))
    # ${repo_root} lets configs point at third_party/<repo> instead of hard-coding an absolute
    # path under one person's home. HERE is this checkout's root.
    return _cfg._expand(cfg, {"root": cfg["root"], "domain": cfg["domain"], "repo_root": HERE})


def _env(cfg: dict) -> dict:
    """Environment for every shelled-out stage.

    WANDB_MODE=disabled by default: the pipeline scripts call wandb.init() unconditionally, so a
    fresh clone dies at Step 0 unless the user happens to have a wandb account configured. Set
    MOMASPLAT_WANDB=1 to re-enable.
    """
    e = dict(os.environ)
    if cfg.get("assume_verified"):
        e["MOMASPLAT_ASSUME_VERIFIED"] = "1"
    # ★ SOURCE_BGR. The REAL h5 stores obs/tiago_head_image as BGR. Step 0 defaults to treating it
    #   as RGB and converts, which SWAPS the channels: verified on a from-scratch run, the raw frame
    #   has R>B (warm wood) and the extracted PNG came out B>R. Swapped colour degrades
    #   GroundingDINO (text-prompted on natural images) and therefore every mask downstream.
    #   Sim frames are genuinely RGB, so this is per-domain, not global.
    e["SOURCE_BGR"] = "1" if cfg.get("source_bgr") else "0"
    # ★ POOL THE NAVIGATION CLIPS FOR THE 6.3 BRIDGE. filter_frames.py otherwise keeps the
    #   single best nav clip and discards the rest, and the object BA then registers only a
    #   handful of nav frames -- `estimate_sim3_from_cameras.py` needs FOUR cameras the object
    #   and scene models share and refuses below that. MEASURED on the from-scratch sim run:
    #   one clip gave 90 registered nav frames -> 21 after the size filter -> 13 submitted ->
    #   **2** that the object BA registered, and the stage failed. It is a config key rather
    #   than a bare env var because this is the first thing to reach for when 6.3 fails.
    if cfg.get("nav_all_clips"):
        e["MOMA_NAV_ALL_CLIPS"] = "1"
    if os.environ.get("MOMASPLAT_WANDB", "0") != "1":
        e["WANDB_MODE"] = "disabled"
        e["WANDB_SILENT"] = "true"
    return e


def _write_intrinsics(cfg: dict) -> None:
    """Write <input_dir>/intrinsics.json from the config if it is not there.

    ★ run_object_gsplat.py REQUIRES this file and NO stage of the pipeline writes it -- on the
      original tree it had been created by hand in September, so a from-scratch run died at the
      object step with "Intrinsics JSON does not exist" and nothing said where it should come
      from. The same numbers are the generation config's K_ros; keep the two in step.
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

    ★ `from_man_approach` ALSO OFFERS EACH MANIPULATION DEMO'S OWN DRIVING APPROACH, and that is
      strictly better bridge data than a separate nav clip: a moving camera watching a STATIC
      object, in the SAME episode, already posed by the scene model. `build_nav_man_intervals`
      in filter_frames.py already handles it correctly -- for a demo that is not marked nav-only
      it uses the PRE-MANIPULATION PREFIX, not the whole span, so the manipulation half (where
      the object moves, which would break 6.3's static-object premise) is excluded. The capability
      was there; nothing ever passed the demos in.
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
        # ★ env/filter_env were gsplat_wg_og and fastvggt, split ONLY because two different
        #   packages are both called `pycolmap` (SceneManager vs Reconstruction). With the
        #   pure-python one vendored as `pycolmap_scene`, one env serves both. See INSTALL.md.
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
    # ★ scene_colmap/colmap is listed because a FAILED colmap run leaves a non-empty
    #   directory behind, and the stage's own "does a model exist?" test used to accept that
    #   and skip straight to training. Fixed in run_scene_gsplat_with_gsam.py too, but a
    #   --force should still clear it.
    "scene":   ["scene_colmap/colmap", "gsplat_scene"],
    # ★ The object stage's dirs are named after its settings, so these MUST be globs -- and
    #   `filtered_obj_*` has to go too: filter_frames.py copies the newly selected frames into
    #   `images/` without emptying it first, so a re-run with a different selection would train
    #   on the union of both selections.
    "object":  ["object_gsplat_results*", "filtered_obj_*"],
}


def _clear(cfg: dict, step: str) -> None:
    """Remove a stage's outputs so it genuinely re-runs.

    ★ ENTRIES ARE GLOBS, AND THEY HAVE TO BE. The object stage names its output directory after
      its own settings -- `object_gsplat_results_iou_0.5_obj_0_`, not `object_gsplat_results` --
      so the literal name matched NOTHING and `--force --step object` silently cleared nothing
      at all while printing no sign of it. Same class as the prep stage's `[skip] all outputs
      already present`: you change a setting, re-run, and keep the old output.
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


def _guard_inplace(cfg: dict, steps: list, force: bool) -> None:
    """Refuse to overwrite a reconstruction that already exists, unless asked explicitly.

    ★ THE SHIPPED `recon_sim.yaml` WRITES INTO THE LIVE SIM TREE. Its `input_dir` is
      `v20_processed`, which is where months of reconstruction live and what every generation
      config consumes. `reconstruct --domain sim --step prep` would re-extract into it, and
      `--force` would DELETE a stage's outputs there first. A reader following README.md in
      order would do exactly that on their first afternoon.
    ★ The real domain has the same shape: `recon_real.yaml` writes into
      `real_bottle_pipeline/processed`.
      This is why `recon_scratch_real.yaml` exists -- it points at a throwaway tree. Use that
      pattern to exercise the pipeline; point a domain config at a live tree only when you
      genuinely mean to rebuild it.
    """
    out = cfg.get("input_dir", "")
    present = [m for m in _LIVE_MARKERS if os.path.exists(os.path.join(out, m))]
    if not present:
        _stamp_tree(cfg)
        return
    # ★ A TREE THIS CLI BUILT ITSELF IS NOT A TREE TO PROTECT. The first version of this guard
    #   looked only at whether the directory "looks reconstructed", so it also refused `--force`
    #   on the throwaway trees it had created minutes earlier -- which is the normal way to redo
    #   a stage after changing a setting, and the refusal names the LIVE tree as the reason.
    #   The stamp distinguishes the two cases: v20_processed has none, runs/scratch_sim does.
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


def _link_colmap_images(cfg: dict) -> None:
    """Point the COLMAP model at the frames it was built from.

    ★ WITHOUT THIS THE SCENE STEP EXITS rc=1 EVEN THOUGH THE SPLAT IS FINE. Training succeeds
      and writes every checkpoint; then a post-training sub-step
      (`interpolate_frames_with_outlier_detection.py`, which produces
      `scene_colmap/scene_poses_interpolated.npz`) dies with

          ValueError: Image folder .../scene_colmap/frames does not exist.

      because gsplat's COLMAP `Parser` looks for `<data_dir>/images_rgba`, then
      `<data_dir>/images`, and otherwise falls back to `dirname(data_dir)/frames` -- a directory
      this pipeline never creates. The frames actually live in `<input_dir>/shared_frames_merged`.
      ★ THIS HAD BEEN FAILING ON BOTH DOMAINS AND WENT UNNOTICED, because the scene splat it
        produces IS usable and every downstream consumer reads the checkpoint directly. The
        stage's own exit code was the only symptom, and a 7-hour run that ends in a red line
        gets read as "the splat failed".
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

    ★ GENERATION REQUIRES THIS FILE AND NO STAGE EVER WROTE IT. On the live real tree it was
      authored by hand in September. A from-scratch run therefore reconstructed a scene
      perfectly and still could not generate -- the sort of gap that only shows up when you
      actually run the thing end to end.

    ★ A PARKED BASE IS NOT A FAILURE. The real capture's base does not move during manipulation,
      so the scene reconstruction registers ONE frame of such a demo. That one pose is the
      camera for the whole episode and is written out as such. Do not "fix" it by interpolating
      something that did not happen. For a demo whose base DOES move, every registered frame is
      written and the gaps are filled from the nearest registered pose.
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

    ★ GENERATION LOADS THE OBJECT MODEL THROUGH A COLMAP READER THAT LOOKS FOR `sparse/`, AND
      THE OBJECT STEP CREATES THAT DIRECTORY ONLY TRANSIENTLY. `run_object_gsplat.py` copies
      `sparse_aligned` -> `sparse` just before training and nothing keeps it afterwards. On the
      from-scratch run (2026-10-19) it was gone by the time generation ran, and generation died
      four frames deep in someone else's library with

          pycolmap_scene/scene_manager.py: IOError('no cameras file found')

      which names neither the object step nor the missing directory. Re-creating it here makes
      the object step's output self-contained.

    ★ IT MUST BE `sparse_aligned`, NOT `sparse_ba`. The Gaussian model is trained on the ALIGNED
      cameras, so the model's own frame is the SCENE frame -- verified by comparing the
      checkpoint's Gaussian means (median [2.118 2.732 6.447]) against sparse_aligned's points
      ([2.094 2.693 6.448]) and sparse_ba's ([-0.109 -0.015 0.416]). Linking the wrong one puts
      the object metres away with no error at all.
    """
    import shutil
    root = (cfg.get("object") or {}).get("model_root") or cfg.get("object_root")
    if not root:
        # Derive it the way the object stage does: <input_dir>/filtered_obj_*
        import glob as _g
        cands = sorted(_g.glob(os.path.join(cfg["input_dir"], "filtered_obj_*")))
        root = cands[0] if cands else None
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

    ★ A LONG RUN THAT ENDS IN A RED LINE READS AS "the splat failed", AND HERE THAT IS USUALLY
      BACKWARDS. Training writes `checkpoint-*` and `output.zip` long before the stage ends; the
      post-training sub-steps then run, and one of them failing takes the whole stage's exit
      code down with it. I read such a line as a 7-hour loss once and nearly retrained.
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
    print(f"[momasplat] ★ THE SPLAT IS PRESENT: {best}")
    print("[momasplat]   so the failure is in a POST-TRAINING sub-step, not in training. Do NOT")
    print("[momasplat]   re-run `--step scene` -- that retrains from zero. Finish the stage with:")
    print(f"[momasplat]       bin/momasplat reconstruct --domain {domain} --step poses")
    print("[momasplat]   and read the stage log for the sub-step that actually failed.")


def _check_object_sim3(cfg: dict) -> None:
    """Report the quality of the 6.3 object->scene Sim(3), which nothing else does.

    ★ THE STAGE REPORTS SUCCESS ON A FIT THAT IS PLAINLY WRONG. Measured on the from-scratch sim
      run 2026-10-21: `estimate_sim3_from_cameras.py` searches scale in a HARDCODED [0.5, 30.0]
      and returned s=0.6069 with **1 of 7 RANSAC inliers**, while the 7 shared cameras imply a
      median pairwise scale of 13.4 (spread 4.3-98.3). The aligned object cloud came out
      0.0148 units across in a scene 50.7 units across -- 0.03% where a 0.2 m object in a room
      should be a few percent, i.e. ~100x too small -- and the stage exited 0 and went on to
      train a splat on it for forty minutes.
    ★ THE RATIO IS THE CHECK, NOT THE UNITS. Comparing the object's trimmed extent with the
      SCENE's extent needs no metre scale and no ground truth, so it works on any capture.
    ★ AND A BAD Sim(3) IS NOT NECESSARILY FATAL HERE: `momasplat object-poses` re-measures the
      object's height against the RECORDED mask and rescales the model, which is exactly how the
      real capture's 1.48x shortfall was absorbed. So this prints a verdict rather than failing
      the stage -- but you must not go on believing the Sim(3).
    """
    import glob
    cands = sorted(glob.glob(os.path.join(cfg["input_dir"], "filtered_obj_*")))
    if not cands:
        return
    root = cands[-1]
    log = os.path.join(root, "pipeline_logs", "05_estimate_sim3.log")
    # ★ The ALIGNED COLMAP MODEL, not the .ply beside it -- same points, and it reads with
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

            ★ TRIM BEFORE YOU QUOTE. The raw VGGT cloud's extent is dominated by outliers
              (measured once at 8417 x 17179 x 49113 units), so an untrimmed extent is
              meaningless.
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
        print("[momasplat]   ★★ THAT IS FAR TOO SMALL. A graspable object is a few percent of a")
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
        print("[momasplat]   ★★ THAT IS FAR TOO LARGE for a graspable object. Same conclusion, "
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
    print("[momasplat] ★ THE 6.3 OBJECT->SCENE Sim(3) FAILED FOR LACK OF SHARED CAMERAS, not")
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

    # ★ Guard only the DESTRUCTIVE cases. `--step prep` re-extracts the whole tree and `--force`
    #   deletes a stage's outputs; resuming with track/scene/object is additive and must not be
    #   blocked -- that is the normal way to finish a run after the mask-verification stop, and
    #   the first version of this guard refused it.
    if not dry and ("prep" in steps or force):
        _guard_inplace(cfg, steps, force)

    for s in steps:
        if force and not dry:
            _clear(cfg, s)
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
            # ★ MUST go through `conda run`, not bare bash: the script calls plain `python`,
            #   which otherwise resolves to the SYSTEM python (3.8 here) and dies importing wandb.
            cmd = [cfg["conda_bin"], "run", "--no-capture-output", "-n", cfg["env_name"],
                   "bash", sh, raw, out, str(cfg.get("prep_workers", 8))]
            print(f"\n[momasplat] === step prep ({domain}) ===")
            print(f"[momasplat] raw  {raw}")
            print(f"[momasplat] out  {out}")
            print("[momasplat] $ " + " ".join(cmd))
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
