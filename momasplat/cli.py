"""MoMaSplat generation — one entry point for BOTH sim and real.

    bin/momasplat generate --domain sim  --demo demo_33 --samples 3
    bin/momasplat generate --domain real --demo demo_59 --samples 3
    bin/momasplat status   --run sim_demo_33
    bin/momasplat show     --domain real          # print the resolved config, run nothing

The two generate lines differ only in --domain and --demo. That is the whole point.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, glob
from . import config, reconstruct as _recon, video as _video, bridge as _bridge, verify as _verify

# Resolve through third_party/ rather than hardcoding a home directory, so the repo works on
# a machine that is not this one. HERE is this checkout's root.
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE = os.path.join(_HERE, "third_party", "pipeline-momasplat",
                        "render_cam_delta_nvs.py")


def _fk_dir(cfg=None) -> str:
    """Where head_fk / arm_fk live.

    The repo's own checkout first. This used to be `<cfg["root"]>/3dmoma-action-generation` --
    `root` is the DATA root, not the repo, and the two coincide only on the machine this was
    written on. Everywhere else the import failed, and the camera offset then fell back to the
    config's GUESSES, which are exactly right at the origin pose and wrong at every novel one.
    """
    cands = [os.path.join(_HERE, "third_party", "3dmoma-action-generation")]
    if cfg and cfg.get("root"):
        cands.append(os.path.join(cfg["root"], "3dmoma-action-generation"))
    for d in cands:
        if os.path.isdir(d):
            return d
    return cands[0]


def _gen(args):
    ov = {}
    if args.demo:    ov["demo_names"] = [args.demo]
    if args.samples: ov["num_samples"] = args.samples
    # --gpu has to set CUDA_VISIBLE_DEVICES, not just `gsplat_cuda_device`: the splat renderer
    # honours that key but Isaac/OmniGibson enumerates CUDA itself and ignores it, so a run
    # asking for one card would take memory on all of them. Under CUDA_VISIBLE_DEVICES the
    # chosen card is cuda:0, so gsplat_cuda_device becomes "0" rather than N.
    if args.gpu:
        ov["gsplat_cuda_device"] = "0"
    if args.set:
        for kv in args.set:
            k, v = kv.split("=", 1)
            ov[k] = yaml_val(v)
    cfg = config.load(args.domain, ov, run_name=args.run, variant=args.variant)

    # Pre-flight the input paths. A missing input in this pipeline tends to surface several
    # layers from its cause, so check them up front and name the actual file.
    #
    # This must run before the coverage check below: `_uncovered` opens the object-pose npz,
    # so on an unfinished tree it raises and only one missing path gets reported at a time.
    missing = _missing_inputs(cfg)
    if missing:
        print("[momasplat] ERROR: these inputs do not exist:")
        for k, v in missing:
            print(f"             {k:28s} {v}")
        print("[momasplat] (a scene checkpoint that is still training is the usual one -- "
              "`ls` its directory and point `scene_checkpoint` at the newest)")
        return 2

    # A scene splat can exist, pass every other gate and still render black: a checkpoint taken
    # while densification is running lands just after an opacity reset, so its maximum alpha is
    # ~2%. That is the common case, not a rare one, and `verify` is blind to it because it
    # measures geometry rather than appearance. Refuse before spending the GPU hours.
    dead_splat, splat_msg = _splat_health(cfg.get("scene_checkpoint"))
    if dead_splat:
        print(f"[momasplat] ERROR: {splat_msg}")
        print("[momasplat] point `scene_checkpoint` at a checkpoint at or after "
              "`densify_until_iter`")
        print("[momasplat] (35000 with the shipped schedule; 50000 is the safe default). "
              "The iteration")
        print("[momasplat] number does not transfer between runs -- check, do not assume.")
        return 2
    if splat_msg:
        print(f"[momasplat] {splat_msg}")

    # Every derived artefact below lives in the scene COLMAP's arbitrary gauge, so re-running
    # the scene step invalidates all of them while leaving every path valid.
    stale = _stale_gauge(cfg)
    if stale:
        print("[momasplat] warning: the scene COLMAP model is newer than artefacts derived "
              "from it. If you re-ran the scene step, these are in a gauge that no longer "
              "exists:")
        for key, path, how, hrs in stale:
            print(f"[momasplat]   {key}  ({hrs:.1f} h older)  {path}")
            print(f"[momasplat]       rebuild with:  momasplat {how}")
        print("[momasplat]   No transform rescues these. Two reconstructions of the same "
              "images")
        print("[momasplat]   differing only in the COLMAP camera are not related by a "
              "similarity -- fitting one")
        print("[momasplat]   gives a 36 deg median rotation residual, because a focal error is "
              "projective, not rigid.")
        print("[momasplat] Also re-derive the scene vertical and scale, which are gauge-bound "
              "too:")
        print("[momasplat]       momasplat scene-up --domain <your reconstruction config>")
        # Warns rather than refuses. A blocking version of this fired on the shipped,
        # known-good config, because that tree's COLMAP model was saved hours after the
        # artefacts derived from it within one build session. An mtime cannot tell a re-saved
        # model from a re-gauged one. MOMASPLAT_STRICT_GAUGE=1 makes it blocking.
        print("[momasplat]   This is an mtime check, so it cannot tell a re-saved model from "
              "a re-gauged one.")
        print("[momasplat]   If you have not re-run the scene step, it is a false alarm and you "
              "can ignore it.")
        print("[momasplat]   Set MOMASPLAT_STRICT_GAUGE=1 to make this refuse instead of warn.")
        if os.environ.get("MOMASPLAT_STRICT_GAUGE") == "1":
            return 2

    # The object-pose npz covers only the demos VGGT actually registered. Asking for an
    # uncovered demo otherwise prints one quiet line and exits 0 having produced nothing.
    bad = _uncovered(cfg)
    if bad:
        print(f"[momasplat] ERROR: {bad}")
        return 2

    # The bridge file is the authority on delta_scale, not the config: `momasplat bridge`
    # measures it, while base.yaml carries 1.0, which is right only for a scene whose poses
    # are already metric. When the two disagree the config wins in some consumers and loses in
    # others, which puts the base anchor and the object centroid metres apart and silently
    # fails every pose. One override here beats a guard in each consumer.
    _s3 = cfg.get("sim3_json")
    if _s3 and os.path.isfile(str(_s3)):
        try:
            _ds = json.load(open(_s3)).get("delta_scale")
        except Exception:
            _ds = None
        if _ds and abs(float(_ds) - float(cfg.get("delta_scale", 1.0))) > 1e-6:
            print(f"[momasplat] delta_scale: using {float(_ds)} from "
                  f"{os.path.basename(str(_s3))}, not the config's "
                  f"{cfg.get('delta_scale')} -- the bridge measured it.")
            cfg["delta_scale"] = float(_ds)

    # A DRY RUN MUST NOT WRITE. This used to call config.write() unconditionally, ~70 lines
    # above the --dry-run check, so `generate --dry-run` dropped a resolved config into the run
    # directory -- and because the path is derived from the run name, a dry run of a demo that
    # was ALREADY GENERATING overwrote the live run's config.yaml underneath it. Measured
    # 2026-11-02: a dry run at 17:24 replaced a 16:24 run's config, reverting the two sampling
    # keys that run had been launched with.
    if args.dry_run:
        path = cfg["ik_unified_config"]
    else:
        path = config.write(cfg)

    print(f"[momasplat] domain={cfg['domain']}  demo={cfg['demo_names'][0]}  "
          f"samples={cfg['num_samples']}  gpu={cfg['gsplat_cuda_device']}")
    print(f"[momasplat] resolved config -> {path}"
          + ("  (NOT written -- dry run)" if args.dry_run else ""))
    print(f"[momasplat] outputs         -> {cfg['out_dir']}")
    env = dict(os.environ)
    # episode_qc.py otherwise defaults this to a hardcoded sim path and uses it to decide
    # whether a finished episode is long enough. Sim and real share demo names with different
    # lengths, so on real that deletes every correct episode.
    if cfg.get("head2_calib_deg"):
        env["HEAD2_CALIB_DEG"] = str(cfg["head2_calib_deg"])
        print(f"[momasplat] head-tilt calibration {cfg['head2_calib_deg']:+.2f} deg "
              "(measured; validated on 79 held-out frames)")
    if cfg.get("eef_target_grasp_frame"):
        env["EEF_TARGET_GRASP_FRAME"] = "1"
        print("[momasplat] IK targets the URDF grasp frame (7.0 cm behind OG's runtime eef)")
    if cfg.get("ik_start_end_json"):
        env["MOMASPLAT_TRIM_JSON"] = str(cfg["ik_start_end_json"])
    if args.gpu:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        print(f"[momasplat] CUDA_VISIBLE_DEVICES={args.gpu} (the run sees it as cuda:0)")
    # One generation lane will otherwise take ~28 of 64 cores between Isaac physics and BLAS,
    # which is antisocial on a shared machine. `nice` does not help: it reorders access, it
    # does not stop you taking the cores. MOMASPLAT_NUM_THREADS=-1 lifts the cap.
    _nt = os.environ.get("MOMASPLAT_NUM_THREADS", str(cfg.get("num_threads", 8)))
    if _nt != "-1":
        for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[_v] = _nt
        print(f"[momasplat] thread cap {_nt} (MOMASPLAT_NUM_THREADS=-1 to lift)")

    # The sampler draws the base yaw from U(-base_yaw_perturb_deg, +base_yaw_perturb_deg) and
    # then REJECTS anything beyond yaw_clip_deg. Drawing from a wider distribution than the
    # gate accepts wastes that fraction of every run by construction, and when the remaining
    # band is also squeezed by the projection gate the run can accept NOTHING and still look
    # like a success: it renders the origin and writes one h5.
    _byp = float(cfg.get("base_yaw_perturb_deg", 0.0) or 0.0)
    _clip = float(cfg.get("yaw_clip_deg", 0.0) or 0.0)
    if _byp > 0 and _clip > 0 and _byp > _clip * 1.05:
        _waste = 100.0 * (1.0 - _clip / _byp)
        print(f"[momasplat] warning: base_yaw_perturb_deg is {_byp:g} but yaw_clip_deg is "
              f"{_clip:g}, so the sampler draws")
        print(f"[momasplat]   yaws it then refuses -- about {_waste:.0f}% of draws are rejected "
              "before anything else is")
        print("[momasplat]   checked. Set them to the same value, or raise the clip. "
              "`momasplat status --run <run>`")
        print("[momasplat]   prints the rejection histogram afterwards.")
    # Not a global switch. The metric rebuild is for COLMAP-unit, non-gravity-aligned scenes;
    # forcing it on an already-metric Z-up scene sends the novel cameras into unrendered
    # space. Driven by the domain config.
    if cfg.get("metric_cam"):
        env["REAL_METRIC_CAM"] = "1"
        env["SCENE_UNITS_PER_METRE"] = str(cfg["scene_units_per_metre"])
        env["SCENE_UP"] = ",".join(str(x) for x in cfg["scene_up"])
        # Derive the camera offset from head_fk rather than the config's guesses.
        # `_metric_novel_pose` rotates the camera about the base, reconstructing the base by
        # subtracting this offset, so an error here is zero at dyaw=0 and grows with the yaw.
        #
        # The fallback keys are read with .get() and must stay optional: a derived value must
        # not depend on the existence of the guess it replaces.
        off = _cam_offset_from_fk(cfg)
        guess = (cfg.get("cam_fwd_m"), cfg.get("cam_height_m"))
        if off:
            env["CAM_FWD_M"], env["CAM_LAT_M"], env["CAM_HEIGHT_M"] = (str(v) for v in off)
            was = (f" (the config's guesses were fwd {guess[0]}, up {guess[1]}, lat none)"
                   if None not in guess else "")
            print(f"[momasplat] head-cam offset from head_fk: fwd {off[0]:+.4f} "
                  f"lat {off[1]:+.4f} up {off[2]:+.4f} m{was}")
        elif None not in guess:
            env["CAM_FWD_M"], env["CAM_HEIGHT_M"] = str(guess[0]), str(guess[1])
            print("[momasplat] head-cam offset: using the CONFIG GUESSES -- head_fk unavailable. "
                  "Novel-pose error will grow with yaw.")
        else:
            raise SystemExit(
                "momasplat: metric_cam is on but the head-camera offset could not be derived "
                "from head_fk and the config gives no fallback. Set cam_fwd_m / cam_height_m, "
                "or find out why head_fk failed -- a wrong offset is exactly zero at the origin "
                "pose and grows with the yaw, so it will not show up until a novel viewpoint.")
        print(f"[momasplat] metric camera ON ({cfg['scene_units_per_metre']} units/m)")
    else:
        env["REAL_METRIC_CAM"] = "0"
        print("[momasplat] metric camera off (scene is metric + gravity-aligned)")
    if args.dry_run:
        print("[momasplat] --dry-run: not launching")
        return 0

    cmd = [cfg["conda_bin"], "run", "--no-capture-output", "-n", cfg["gsplat_env"],
           "python", PIPELINE, "--config", path]
    print("[momasplat] $ " + " ".join(cmd))
    rc = subprocess.call(cmd, env=env)

    # Say what came out. A run that accepts no novel pose still renders the origin, writes one
    # h5 and exits 0, so without this the only difference between "4 poses" and "the origin and
    # nothing else" is a line in a subprocess log.
    _h5 = sorted(glob.glob(os.path.join(cfg["out_dir"], "h5_saved", "*.h5")))
    _novel = [h for h in _h5 if "0_0_0_0" not in os.path.basename(h)]
    print(f"\n[momasplat] {len(_h5)} demo(s) written to {os.path.join(cfg['out_dir'], 'h5_saved')}"
          f"  ({len(_novel)} novel viewpoint(s) + {len(_h5) - len(_novel)} origin)")
    if rc == 0 and not _novel:
        print("[momasplat] !! NO NOVEL VIEWPOINT WAS PRODUCED -- this run is the origin pose "
              "only, which is")
        print("[momasplat]    the one thing generation exists to go beyond. The sampler "
              "rejected every draw.")
        print(f"[momasplat]    momasplat status --run {os.path.basename(cfg['out_dir'])}"
              "   prints the rejection histogram and what to change.")
    elif rc == 0 and _novel:
        print(f"[momasplat] next:  momasplat verify --run "
              f"{os.path.basename(cfg['out_dir'])}   then LOOK at one video.")
    return rc


def _cam_offset_from_fk(cfg):
    """(forward, left, up) of the head camera in the ROBOT BASE frame, in metres, from head_fk.

    Taken at the demo's manipulation-start frame, which is also the base anchor -- the same
    instant the novel pose is defined about. Returns None if anything is missing, so the caller
    can fall back loudly rather than silently using a guess.
    """
    try:
        import json as _json
        import h5py as _h5
        import numpy as _np
        sys.path.insert(0, _fk_dir(cfg))
        import head_fk as _hfk
        demo = cfg["demo_names"][0]
        trim = _json.load(open(cfg["ik_start_end_json"]))[demo]
        k = int(trim[0])
        with _h5.File(os.path.join(cfg["h5_demo_dir"], demo + ".h5"), "r") as f:
            o = f["obs"]
            k = min(k, o["head_joints"].shape[0] - 1)
            hj = _np.asarray(o["head_joints"][k])
            torso = float(_np.asarray(o["torso"][k]))
        h2 = float(hj[1]) + _np.radians(float(cfg.get("head2_calib_deg", 0.0) or 0.0))
        p = _hfk.t_base_xtion_optical(float(hj[0]), h2, torso)[:3, 3]
        return float(p[0]), float(p[1]), float(p[2])
    except Exception as e:
        print(f"[momasplat] (head_fk camera offset unavailable: {e})")
        return None


def _splat_health(ck):
    """(dead, message) for the configured scene checkpoint. Never raises; see splat_health."""
    if not ck:
        return False, None
    from .splat_health import describe
    return describe(ck)


def _stale_gauge(cfg) -> list:
    """Find artefacts that predate the scene COLMAP model they are expressed in.

    A new scene COLMAP is a new arbitrary gauge, and nothing derived from the old one
    transfers: ``scene_poses``, the odometry-to-scene Sim(3), the object-pose npz and the
    object checkpoint itself are all expressed in it. Re-run the scene step and every one is
    silently wrong while every path still exists and every file still loads. No transform
    rescues them -- two reconstructions of the same images differing only in the COLMAP camera
    are not related by a similarity, since a focal error is projective rather than rigid.

    Mtime is a weak signal, which is why this warns about the one thing it can see rather than
    claiming to verify the gauge.

    Args:
        cfg: A loaded generation config.

    Returns:
        List of ``(config key, path, rebuild command, hours older)``, empty when nothing looks
        stale.
    """
    import glob as _glob

    cd = cfg.get("scene_colmap_dir")
    if not cd:
        return []
    model = None
    for pat in ("sparse/0/images.bin", "sparse/0/images.txt",
                "sparse/*/images.bin", "sparse/*/images.txt"):
        hits = sorted(_glob.glob(os.path.join(str(cd), pat)))
        if hits:
            model = hits[0]
            break
    if not model:
        return []
    t0 = os.path.getmtime(model)

    cands = [("scene_poses", cfg.get("scene_poses"), "reconstruct --step poses"),
             ("sim3_json", cfg.get("sim3_json"), "bridge")]
    for i, src in enumerate(cfg.get("object_sources") or []):
        cands.append((f"object_sources[{i}].object_poses", (src or {}).get("object_poses"),
                      "object-poses"))
        cands.append((f"object_sources[{i}].object_ckpt", (src or {}).get("object_ckpt"),
                      "reconstruct --step object, then object-poses"))

    out = []
    for key, path, how in cands:
        if not path or not os.path.exists(str(path)):
            continue
        t = os.path.getmtime(str(path))
        if t < t0:
            out.append((key, str(path), how, (t0 - t) / 3600.0))
    return out


def _missing_inputs(cfg) -> list[tuple[str, str]]:
    """Every input path the run will read, checked before anything is launched."""
    out = []
    for k in ("scene_checkpoint", "scene_colmap_dir", "scene_images_dir", "scene_poses",
              "h5_demo_dir", "start_stop_json", "ik_start_end_json", "intrinsics_json",
              "il_frames_dir", "sim3_json", "cam_offset_json"):
        v = cfg.get(k)
        if v and not os.path.exists(str(v)):
            out.append((k, str(v)))
    for i, src in enumerate(cfg.get("object_sources") or []):
        for k, v in (src or {}).items():
            if v and not os.path.exists(str(v)):
                out.append((f"object_sources[{i}].{k}", str(v)))
    return out


def _uncovered(cfg) -> str | None:
    """Return an error string if the requested demo has no object poses, else None."""
    import numpy as np, json as _json
    demo = cfg["demo_names"][0]
    try:
        z = np.load(cfg["object_sources"][0]["object_poses"])
        fi = set(int(x) for x in z["frame_indices"])
        rng = _json.load(open(cfg["start_stop_json"])).get(demo)
        if rng is None:
            return f"{demo} is not in {cfg['start_stop_json']}"
        a, b = int(rng[0]), int(rng[1])
        n = sum(1 for f in range(a, b + 1) if f in fi)
        if n == 0:
            ok = [d for d, r in _json.load(open(cfg["start_stop_json"])).items()
                  if any(f in fi for f in range(int(r[0]), int(r[1]) + 1))]
            return (f"{demo} has NO object poses in "
                    f"{os.path.basename(cfg['object_sources'][0]['object_poses'])}. "
                    f"Covered demos: {', '.join(sorted(ok)[:12])}{' ...' if len(ok) > 12 else ''}")
    except FileNotFoundError as e:
        return f"missing input: {e}"
    return None


def yaml_val(v: str):
    import yaml
    return yaml.safe_load(v)


def _runs_dir():
    """Where runs live: <root>/runs, with <root> taken from the config, not hardcoded."""
    return os.path.join(config.load("sim")["root"], "runs")


def _status(args):
    # `--recon` takes a reconstruction config name (sim | real | scratch_sim | scratch_real),
    # not a run name.
    if getattr(args, "recon", None):
        from .progress import render_recon, summarise_recon
        cfg = _recon.load(args.recon)
        s = summarise_recon(cfg)
        if args.json:
            print(json.dumps(s, indent=2))
        else:
            render_recon(s)
        return 0
    runs = _runs_dir()
    root = args.run if os.path.isdir(args.run) else os.path.join(runs, args.run)
    if not os.path.isdir(root):
        avail = sorted(os.path.basename(d) for d in glob.glob(os.path.join(runs, "*"))
                       if os.path.isdir(d))
        print(f"No run called {args.run!r}.")
        if avail:
            print("Runs you have:  " + "  ".join(avail))
        return 1
    from .progress import summarise
    s = summarise(root)
    if args.json:
        print(json.dumps(s, indent=2)); return 0

    st = s["stages"]
    print(f"\n  run  {s['run']}")
    print(f"  dir  {s['path']}\n")

    samp = st.get("sampler", {})
    # A samples file holding zero samples and no samples file at all are the same event, and
    # the block below reports it properly from the rejection histogram. Do not print the thin
    # "0 drawn, 0 reachable" line as well.
    _zero_with_stats = samp.get("draws") is not None and not samp.get("accepted")
    _printed = False
    if "samples" in samp and not _zero_with_stats:
        _printed = True
        tot = sum(samp["samples"].values()); rea = sum(samp["reachable"].values())
        mark = "!!" if rea == 0 else "ok"
        print(f"  [{mark}] sampler    {tot} drawn, {rea} reachable")
        if rea == 0 and tot:
            print("       -> none reachable: the arm cannot reach from those base poses.")
            # Check the centroid before blaming the envelope: base poses are chosen to face the
            # object, so a misplaced centroid fails every probe and looks like too wide a
            # sampling envelope.
            _cen = st.get("centroid") or {}
            _bad = {k: v for k, v in _cen.items()
                    if isinstance(v, dict) and v.get("implausible")}
            if _bad:
                print("          !! FIRST, THE OBJECT CENTROID LOOKS WRONG — fix this, not the envelope:")
                for k, v in _bad.items():
                    print(f"             {k}: {v['centroid_sim']}  ({'; '.join(v['implausible'])})")
                print("             Base poses are chosen to FACE the object, so a bad centroid")
                print("             turns the robot away from it and every probe fails.")
                print("             Usual cause: a Sim(3) fitted on a DIFFERENT demo (it is per-demo).")
            else:
                print("          Lower `uniform_range` so poses stay inside the reach envelope.")
    if _zero_with_stats:
        _printed = True
        # The sampler ran and accepted nothing, so it wrote no samples file. That renders the
        # origin and nothing else, which reads as a thin success rather than a failure.
        acc, draws = samp.get("accepted", 0), samp["draws"]
        print(f"  [{'ok' if acc else '!!'}] sampler    {acc} of {draws} draws accepted")
        if samp.get("reasons"):
            print("          rejected: " + ", ".join(f"{k}={v}" for k, v in
                                                     sorted(samp["reasons"].items(),
                                                            key=lambda kv: -kv[1])))
        if not acc:
            dom = samp.get("dominant")
            print("          !! NO NOVEL VIEWPOINT WAS ACCEPTED, so this run has the origin "
                  "pose and nothing else.")
            # Check the object's placement BEFORE the envelope. Every candidate base pose is
            # chosen to face the object, so an object in the wrong place fails the yaw clip
            # and the projection gate at once, and tuning the envelope cannot fix it.
            _cen0 = st.get("centroid") or {}
            _bad0 = {k: v for k, v in _cen0.items()
                     if isinstance(v, dict) and v.get("implausible")}
            if _bad0:
                print("          !! BUT FIRST -- THE OBJECT IS NOT WHERE IT SHOULD BE, and no "
                      "envelope fixes that:")
                for k, v in _bad0.items():
                    print(f"             {k}: {v['centroid_sim']}  "
                          f"({'; '.join(v['implausible'])})")
                print("             Candidate base poses are chosen to FACE the object, so a "
                      "misplaced one")
                print("             fails the yaw clip and the projection gate together. The "
                      "odometry->scene")
                print("             Sim(3) is the usual cause: rebuild it with `momasplat "
                      "bridge` for THIS demo")
                print("             and this scene model -- it is per-demo, and a new scene "
                      "COLMAP is a new gauge.")
            if dom == "yaw_clip":
                print("          `yaw_clip_deg` refused most draws. Each candidate base pose is "
                      "turned to face")
                print("          the object, so a nearby object means a small translation is "
                      "already a large")
                print("          turn: at 0.55 m, 8 cm sideways is ~8 deg. Raise `yaw_clip_deg` "
                      "or lower")
                print("          `uniform_range` -- they trade against each other.")
            elif dom == "proj_uv":
                print("          The object projected outside `proj_reject_u_range` / "
                      "`proj_reject_v_range`.")
            elif dom == "h1_prac":
                print("          The head could not be aimed at the object within its joint "
                      "limits.")
            elif dom == "min_cam_xy":
                print("          Candidate cameras fell too close to the recorded one to be "
                      "novel.")
            print(f"          raw: {samp.get('line','')}")
    if not _printed:
        print(f"  [..] sampler    {samp.get('status','pending')}")

    ik = st.get("ik", {})
    if ik.get("frames_per_pose"):
        print(f"  [ok] IK        {ik['poses']} pose(s) rendered")
        for k, v in sorted(ik["frames_per_pose"].items()):
            lbl = "origin" if k.endswith("0_0_0_0") else k.split("/")[-1]
            print(f"         {v:5d} frames   {lbl}")
    else:
        print(f"  [..] IK        {ik.get('status','pending')}")

    # `videos/` is the ISAAC RENDER -- the robot alone, no scene and no object. It is easy to
    # mistake for the output, so it is labelled and the real deliverables come first.
    h5 = st.get("h5", {})
    print(f"  [{'ok' if h5.get('count') else '..'}] demos      {h5.get('count', 0)} h5 "
          f"(the generated demonstrations)")
    for f in h5.get("files", []):
        print(f"         {f}")
    ex = st.get("exported", {})
    if ex.get("count"):
        print(f"  [ok] mp4        {ex['count']} exported  (demo_videos/)")
    else:
        print("  [..] mp4        none yet -- `momasplat video --run <run>` writes them")
    print(f"  [{'ok' if st['video']['count'] else '..'}] isaac      "
          f"{st['video']['count']} robot-layer render(s) in videos/ -- NOT the output")
    age = s.get("last_output_age_s")
    if age is not None:
        m = age // 60
        print(f"\n  last output {m} min ago" + ("   (looks finished or stalled)" if m > 20 else ""))
    print()
    return 0


def _demos(args):
    """List the demos that actually have object poses — the only ones that can be generated."""
    import numpy as np
    # A variant points at a different object-pose file, so without it this lists the demos of
    # the shipped artefacts rather than of the run you are about to make.
    _v = getattr(args, "variant", None)
    cfg = config.load(args.domain, variant=_v)
    posefile = cfg["object_sources"][0]["object_poses"]
    try:
        fi = set(int(x) for x in np.load(posefile)["frame_indices"])
        rng = json.load(open(cfg["start_stop_json"]))
    except FileNotFoundError as e:
        # This is the FIRST command the quickstart tells a reader to run, and against a data
        # root that does not hold OUR reconstruction it could only ever fail -- with a bare
        # `[Errno 2]` on an .npz path, which is the "surfaces three layers from the cause"
        # shape this project keeps hitting. Name the artefact, say which stage makes it.
        _miss = getattr(e, "filename", None) or str(e)
        print(f"\nmomasplat: {args.domain}{' --variant ' + _v if _v else ''} names an artefact "
              f"that is not there:\n    {_miss}\n")
        print("  The shipped configs name OUR reconstruction, which is not in your data root.\n"
              "  Nothing is wrong with the install -- there is simply nothing to list yet.\n")
        print("  Two inputs are needed, and both are products of a reconstruction:\n"
              f"      object_poses     {posefile}\n"
              f"      start_stop_json  {cfg['start_stop_json']}\n")
        print("  So either point MOMASPLAT_ROOT at a root that holds them, or build them:\n"
              "      momasplat reconstruct --domain <your recon config> --step all\n"
              "      momasplat object-poses --domain <domain> --demo <demo>\n"
              "  docs/quickstart.md walks the whole way through.\n")
        return 1
    rows = []
    for d, r in rng.items():
        a, b = int(r[0]), int(r[1])
        n = sum(1 for f in range(a, b + 1) if f in fi)
        if n:
            rows.append((n / (b - a + 1), n, d))
    rows.sort(reverse=True)
    label = f"{args.domain} --variant {_v}" if _v else args.domain
    print(f"\n  {label}: {len(rows)} of {len(rng)} demos have object poses")
    # Say at the point of use whether this trajectory came out of the pipeline. `object-poses`
    # writes `obj_poses_anchorfree_<domain>[_<variant>]_<demo>.npz`; anything else was authored
    # some other way, and on the real capture that is a hand-fitted file -- the last remaining
    # hack in the release. It is disclosed in notes/deviations.md, but a reader meets the
    # filename here first and has no way to tell the two apart by looking at it.
    _base = os.path.basename(posefile)
    print(f"  source: {_base}")
    if not _base.startswith("obj_poses_anchorfree_"):
        # Be specific about WHICH kind of non-pipeline file this is. Saying "hand-fitted" about
        # the sim trajectory would be false -- it is anchor-free and legitimate, just written by
        # an older script. A warning that says the wrong thing is worse than no warning.
        _hand = "_sat" in _base or _base.endswith(".bak")
        _var = "real_scratch" if args.domain == "real" else "sim_scratch_full"
        print(f"  \u2192 not written by `object-poses`, which produces "
              f"obj_poses_anchorfree_<domain>_<demo>.npz.")
        if _hand:
            print("    This one is HAND-FITTED -- the last remaining hack in the release.")
        else:
            print("    This one is anchor-free and legitimate, but produced by an earlier "
                  "script rather")
            print("    than by the shipped command, so it is not reproducible from the CLI "
                  "alone.")
        print(f"    For a chain with only pipeline output, use `--variant {_var}`. "
              "See notes/deviations.md.")
    print()
    for frac, n, d in rows[:25]:
        print(f"    {d:14s} {n:5d} frames  {frac*100:5.1f}% covered")
    if len(rows) > 25:
        print(f"    ... and {len(rows)-25} more")
    _vf = f" --variant {_v}" if _v else ""
    # The documented form. scripts/generate.py dispatches into this same CLI, so both work,
    # but every page uses the `momasplat ...` spelling and suggesting the other one here
    # invited the reader to drop --variant with it.
    print(f"\n  run one:  momasplat generate --domain {args.domain}{_vf} "
          f"--demo {rows[0][2]}\n")
    return 0


def _show(args):
    # `show` must honour --variant: its whole job is to report what a run will read, and the
    # variant is the layer you cannot otherwise see.
    import yaml
    print(yaml.safe_dump(config.load(args.domain, variant=getattr(args, "variant", None)),
                         sort_keys=True))
    return 0


def _bridge_cmd(args):
    """Derive and verify the odometry -> scene Sim(3) for one demo."""
    import h5py
    import numpy as np
    cfg = config.load(args.domain, variant=getattr(args, "variant", None))
    sys.path.insert(0, _fk_dir(cfg))
    from head_fk import t_base_xtion_optical
    from arm_fk import t_base_left_eef

    poses = np.load(cfg["scene_poses"], allow_pickle=True)
    fi, c2w = poses["frame_indices"], poses["camtoworld"]
    g = int(args.frame) if args.frame is not None else int(fi[-1])
    if g not in set(int(x) for x in fi):
        raise SystemExit(f"momasplat: frame {g} is not in {cfg['scene_poses']}")
    k = int(np.where(fi == g)[0][0])

    h5p = os.path.join(cfg["h5_demo_dir"], f"{args.demo}.h5")
    # ★ DERIVE THE OFFSET RATHER THAN ASKING FOR IT. A wrong --offset is SILENT: it anchors on
    #   the wrong frame of the demo and the bridge comes out wrong with no error. The mapping
    #   was settled by image matching -- comparing shared_frames_merged/<global> against
    #   il_frames_padded/<demo>/rgb/<local> -- and for a manipulation demo it is
    #       block_start = global_start_end_frames[demo][2] - man_start_index
    #   which is what `scene-up` already uses. Three other derivations were tried and measured
    #   wrong, so this is the measured one and not a guess. --offset still overrides.
    _derived = None
    if args.offset is None:
        try:
            _g2l = json.load(open(os.path.join(os.path.dirname(cfg["scene_poses"]),
                                               "global_start_end_frames.json")))
        except Exception:
            _g2l = {}
        _rng = _g2l.get(args.demo)
        if _rng and len(_rng) >= 3:
            with h5py.File(h5p, "r") as _f:
                _ms = int(_f.attrs.get("man_start_index", 0))
            _derived = int(_rng[2]) - _ms
            args.offset = _derived
            print(f"[momasplat] --offset derived as {_derived} "
                  f"(= global_start_end_frames[{args.demo}][2] {int(_rng[2])} - "
                  f"man_start_index {_ms}); pass --offset to override")
        else:
            raise SystemExit(
                "momasplat bridge: --offset is required and could not be derived.\n"
                f"  {args.demo} is not in global_start_end_frames.json beside "
                f"{cfg['scene_poses']},\n"
                "  so the global->local frame mapping is unknown. A WRONG OFFSET IS SILENT, so\n"
                "  measure it rather than guessing: compare shared_frames_merged/<global>.png\n"
                "  against il_frames_padded/<demo>/rgb/<local>.png and read it off.")
    local = g - args.offset

    with h5py.File(h5p, "r") as f:
        n = f["obs"]["base"].shape[0]
        if not (0 <= local < n):
            raise SystemExit(f"momasplat: offset {args.offset} puts global {g} at local {local}, "
                             f"outside this demo's {n} frames. See momasplat/bridge.py.")
        ms = int(f.attrs.get("man_start_index", 0))
        base = np.asarray(f["obs"]["base"][local])
        hj = np.asarray(f["obs"]["head_joints"][local])
        torso = float(np.asarray(f["obs"]["torso"])[local])
        qarm = np.asarray(f["obs"]["left_arm_joints"][local], dtype=np.float64)
    print(f"[momasplat] anchoring on global {g} = local {local} "
          f"({'during' if local >= ms else 'BEFORE'} manipulation, man_start={ms})")
    if local < ms:
        print("[momasplat] WARNING: that frame is before the grasp, so the eef check below is "
              "not meaningful. Pick a later --frame.")

    scale = args.scale
    # In --check mode the scale comes from the file being audited, so demanding it would make
    # the flag unusable for the thing it exists to do.
    if scale is None and not getattr(args, "check_only", False):
        raise SystemExit("momasplat: pass --scale (scene COLMAP units per metre). Measured on "
                         "the real capture: 8.67 from demo_46, 11.31 from demo_120 -- they "
                         "disagree by 30%, so there is no safe default. See docs/troubleshooting.md")
    if getattr(args, "check_only", False):
        # Audit the bridge this config already names, without replacing it. A bridge is easy
        # to get wrong and silent when it is, and overwriting one to find out whether it was
        # good destroys the evidence.
        _ex = cfg.get("sim3_json")
        if not _ex or not os.path.isfile(_ex):
            raise SystemExit(f"momasplat bridge --check: {_ex or 'sim3_json'} is not there, so "
                             "there is nothing to check. Run without --check to build one.")
        with open(_ex) as _f:
            s3 = json.load(_f)
        print(f"[momasplat] --check: reading {_ex} (nothing will be written)")
    else:
        s3 = _bridge.build(c2w[k], base, float(hj[0]), float(hj[1]), torso, scale,
                           t_base_xtion_optical)

    # The variant belongs in the filename: it is the same domain against a different scene
    # reconstruction, so its bridge is a different transform and a shared name would have the
    # second run overwrite the first. Sim and real also share demo names, so the domain alone
    # is not enough. Strip a redundant domain prefix rather than writing `sim3_sim_sim_...`.
    _v = getattr(args, "variant", None)
    _tag = args.domain if not _v else (_v if _v.startswith(args.domain + "_")
                                       else f"{args.domain}_{_v}")
    out = args.out or os.path.join(cfg["root"], "runs", f"sim3_{_tag}_{args.demo}.json")
    if not getattr(args, "check_only", False):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump(s3, f, indent=1)
        print(f"[momasplat] wrote {out}  (scale {scale}, delta_scale {s3['delta_scale']})")
        print(f"[momasplat] point `sim3_json` in configs/"
              f"{args.variant if getattr(args, 'variant', None) else args.domain}.yaml at it.")

    # ---- CHECK: back-project the object into the robot's frame and see whether it lands in the
    # hand. Prefer the object-pose file the run will actually use: it encodes the placement
    # generation applies, so the check tests the real thing. The 6.3-aligned cloud is a
    # fallback, and on some captures its own placement is well off (see docs/troubleshooting.md), so a
    # check built on it can score a correct bridge as wrong.
    #
    # Never a run's centroids.json: that is written by a previous generation run, so with
    # --variant it can hold a centroid from a different scene entirely. Print the source.
    cen, src = None, None
    for osrc in (cfg.get("object_sources") or []):
        op = osrc.get("object_poses")
        sp_ = cfg.get("scene_poses")
        if op and sp_ and os.path.isfile(str(op)) and os.path.isfile(str(sp_)):
            try:
                _o = np.load(op); _s = np.load(sp_)
                _oi = {int(f): i for i, f in enumerate(_o["frame_indices"])}
                _si = {int(f): i for i, f in enumerate(_s["frame_indices"])}
                _shared = sorted(set(_oi) & set(_si))
                if _shared:
                    # Score where the object is actually held. At the start of manipulation
                    # the gripper has not grasped yet, so report the closest approach over the
                    # trajectory and name its frame rather than one arbitrary frame.
                    #
                    # Score at T_WO @ model_centroid, not at T_WO[:3,3]. The translation is
                    # where the model's coordinate origin lands, and that origin is an
                    # arbitrary SfM gauge point tens of centimetres from the object itself, so
                    # scoring it puts a long lever on every rotation error.
                    _mc = None
                    try:
                        import torch as _t
                        _ck = _t.load(osrc["object_ckpt"], map_location="cpu", weights_only=False)
                        _mu = _ck["splats"]["means"].numpy()
                        _opa = _t.sigmoid(_ck["splats"]["opacities"]).numpy().ravel()
                        _mc = _mu[_opa > 0.5].mean(0)
                    except Exception as _e:
                        print(f"[momasplat] (could not read the object model's centroid: {_e}; "
                              "falling back to T_WO's translation, which is NOT the object)")
                    _cands = []
                    for _g in _shared:
                        _TWO = (np.asarray(_s["camtoworld"][_si[_g]])
                                @ np.linalg.inv(np.asarray(_o["camtoworld"][_oi[_g]])))
                        _p = (_TWO[:3, :3] @ _mc + _TWO[:3, 3]) if _mc is not None else _TWO[:3, 3]
                        _cands.append((_g, np.asarray(_p).tolist()))
                    cen = _cands
                    src = (f"{op} ({len(_cands)} frames, scored at the model centroid; "
                           "the placement generation will use)")
            except Exception as _e:
                print(f"[momasplat] (could not read object poses for the check: {_e})")
        if cen is not None:
            break
    if cen is None:
        for osrc in (cfg.get("object_sources") or []):
            od = (osrc.get("object_data_dir") or "").rstrip("/")
            for cand in (os.path.join(od, "sparse_aligned"),
                         os.path.join(os.path.dirname(od), "sparse_aligned")):
                cand = os.path.normpath(cand)
                if not os.path.isdir(cand):
                    continue
                try:
                    import pycolmap as _pc
                    _pts = np.array([p.xyz for p in _pc.Reconstruction(cand).points3D.values()])
                    _k = np.all((_pts >= np.percentile(_pts, 5, 0)) &
                                (_pts <= np.percentile(_pts, 95, 0)), axis=1)
                    cen = _pts[_k].mean(0).tolist()
                    src = (cand + " (6.3-aligned cloud -- ITS OWN PLACEMENT MAY BE OFF; "
                                  "trust `object-poses`' IoU instead)")
                except Exception:
                    pass
                if cen is not None:
                    break
            if cen is not None:
                break
    if cen is None:
        cj = os.path.join(cfg["out_dir"], "centroids.json")
        if os.path.isfile(cj):
            cen = json.load(open(cj)).get(args.demo, {}).get("centroid_world")
            src = cj + " (a PREVIOUS run -- confirm it is the same scene)"
    if cen:
        if isinstance(cen, list) and cen and isinstance(cen[0], tuple):
            import h5py as _h5
            ds = []
            with _h5.File(os.path.join(cfg["h5_demo_dir"], args.demo + ".h5"), "r") as _f:
                _ob = _f["obs"]
                _n = _ob["base"].shape[0]
                for _g, _c in cen:
                    _L = _g - args.offset
                    if not (0 <= _L < _n):
                        continue
                    _e = (_bridge._T_odom_base(np.asarray(_ob["base"][_L]))
                          @ t_base_left_eef(np.asarray(_ob["left_arm_joints"][_L]),
                                            float(np.asarray(_ob["torso"][_L]))))[:3, 3]
                    # Also the distance from the BASE, which is what the sampler needs: every
                    # candidate base pose is chosen to face the object and the arm has to
                    # reach it. A bridge can put the object near the hand and still out of
                    # reach of the base if its rotation is off.
                    _pb = _bridge.to_sim(s3, _c)[:2] - np.asarray(_ob["base"][_L])[:2]
                    ds.append((_bridge.verify(s3, _c, _e), _g, float(np.linalg.norm(_pb))))
            if ds:
                d, gmin, dbase = min(ds)
                print(f"[momasplat] CHECK: the object comes within {d:.3f} m of the arm's eef "
                      f"(closest at frame {gmin}; the gripper HOLDS it, so this should be small)")
                print(f"[momasplat]        over the task: {min(x for x,_,_ in ds):.3f} - "
                      f"{max(x for x,_,_ in ds):.3f} m")
                print(f"[momasplat]        {'plausible' if d < 0.35 else 'TOO FAR -- the bridge, the object placement, or both are wrong'}")
                # And how far it is from the BASE, which is the quantity the sampler needs:
                # every candidate base pose is chosen to face the object and the arm has to
                # reach it. A bridge can place the object near the hand's FK position and still
                # put it out of reach of the base if the rotation is off.
                if dbase < 1.1:
                    _v = "within arm reach"
                else:
                    _v = ("OUT OF REACH -- the sampler will reject every candidate pose, "
                          "because they are chosen to FACE the object")
                print(f"[momasplat]        and {dbase:.3f} m from the base at that frame "
                      f"({_v})")
        else:
            eef = (_bridge._T_odom_base(base) @ t_base_left_eef(qarm, torso))[:3, 3]
            d = _bridge.verify(s3, cen, eef)
            print(f"[momasplat] CHECK: back-projected object centroid is {d:.3f} m from the eef "
                  f"({'plausible' if d < 0.35 else 'TOO FAR -- the bridge is wrong'})")
        print(f"[momasplat]        object position read from {src}")
    else:
        print("[momasplat] CHECK SKIPPED: no object cloud and no centroids.json -- the bridge is "
              "UNVERIFIED. A wrong bridge is silent; run `generate` and look at the overlay.")
    return 0


def _object_poses(args):
    """Rebuild the object-pose npz with no gripper anchor and nothing hand-fitted."""
    from . import object_poses as _op
    cfg = config.load(args.domain, variant=getattr(args, "variant", None))
    _op.build(cfg, args.demo, out=args.out)
    return 0


def _new_variant(args):
    """Write a generation config for a tree the reader reconstructed themselves.

    `reconstruct` builds a tree and `generate` reads a generation config; nothing connected
    the two, so the quickstart sent a reader who had just built their own tree back to
    `--domain sim`, which is OUR live-tree config. This resolves the paths from the
    reconstruction config instead.
    """
    from . import reconstruct as _rc
    from . import new_variant as _nv

    recon_name = args.recon[len("recon_"):] if args.recon.startswith("recon_") else args.recon
    cfg = _rc.load(recon_name)
    domain = cfg.get("domain")
    if domain not in ("sim", "real"):
        raise SystemExit(f"momasplat: configs/recon_{recon_name}.yaml has domain={domain!r}; "
                         "it must be 'sim' or 'real'.")
    name = args.name or recon_name
    demo = args.demo or cfg.get("default_demo")
    if not demo:
        raise SystemExit("momasplat new-variant: --demo is required (the demo you will "
                         "generate from; it names the scene-pose and bridge files).")

    out = os.path.join(_nv.CONFIGS, f"{name}.yaml")
    if os.path.exists(out) and not args.force:
        raise SystemExit(f"momasplat: {out} exists already. Pass --force to overwrite it.")

    vals, missing, notes = _nv.resolve(cfg, demo, name)
    gauge, gnote = _nv.derive_gauge(cfg)
    vals.update(gauge)
    vals["_domain"], vals["_variant"] = domain, name

    text = _nv.render(vals, recon_name, demo, gnote)
    if args.dry_run:
        print(text)
        return 0
    with open(out, "w") as f:
        f.write(text)
    print(f"[momasplat] wrote {out}")
    for n in notes:
        print(f"[momasplat] note: {n}")
    if "scene_units_per_metre" not in vals:
        print("[momasplat] warning: scene_units_per_metre is NOT set in this config, so it "
              f"inherits configs/{domain}.yaml's value -- which belongs to a DIFFERENT "
              "reconstruction. Every COLMAP model has its own arbitrary gauge: our real domain "
              "config says 9.71 and the from-scratch real tree measures 16.97.")
        print("[momasplat]   Measure yours -- `object-poses` prints the object height it "
              "solves in scene units -- and set it before generating novel viewpoints.")
    if missing:
        print(f"[momasplat] {len(missing)} path(s) are not on disk yet, so they were left out:")
        for k, _p, who in missing:
            print(f"[momasplat]   {k:18} <- {who}")
        print("[momasplat] Re-run this once those stages have finished.")
    print()
    print("Next:")
    print(f"    momasplat bridge       --domain {domain} --variant {name} --demo {demo} "
          "--offset <N> --scale <u/m>")
    print(f"    momasplat object-poses --domain {domain} --variant {name} --demo {demo}")
    print(f"    momasplat generate     --domain {domain} --variant {name} --demo {demo} "
          "--samples 4 --gpu 0")
    return 0


def _scene_up(args):
    """Derive scene_up + scene_units_per_metre from the scene COLMAP's nav cameras.

    Reads the RECONSTRUCTION config (the one that built the tree), because that is what knows
    where the staged raw h5 and the processed frames are. Run it after `--step scene`; a new
    scene COLMAP is a new arbitrary gauge, so the values in an existing generation config are
    stale even though nothing visible changed.
    """
    import json as _json
    from . import reconstruct as _rc
    from . import scene_up as _su

    cfg = _rc.load(args.domain)
    colmap_dir = args.colmap_dir or cfg["scene"]["colmap_dir"]
    # The scene step links COLMAP's images under <colmap_dir>/colmap, and that is where the
    # sparse model lands. Accept either spelling so a hand-built tree works too.
    if not os.path.isdir(os.path.join(colmap_dir, "sparse")) and \
       os.path.isdir(os.path.join(colmap_dir, "colmap", "sparse")):
        colmap_dir = os.path.join(colmap_dir, "colmap")
    processed = args.processed or cfg["input_dir"]
    raw = args.raw or cfg["raw_h5"]
    mp = os.path.join(raw, "metadata.json")
    if not os.path.isfile(mp):
        raise SystemExit(f"momasplat: {mp} is missing. It is what names the nav clips.")
    meta = _json.load(open(mp))
    # Two metadata schemas are live in this codebase and they are NOT interchangeable; we write
    # both keys into one file. Accept either, and say which was used.
    if "nav" not in meta and "demos" in meta:
        meta = {"nav": [k for k, v in meta["demos"].items() if v.get("task_type") == "nav"]}
        print("[momasplat] read the nav list from the {'demos': ...} metadata schema.")
    out = _su.derive(colmap_dir, processed, raw, meta)
    if args.out:
        # The stages are shelled out through `conda run`, whose cwd is not the caller's, so a
        # relative path here would land somewhere surprising or fail outright.
        dst = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        with open(dst, "w") as f:
            _json.dump(out, f, indent=2)
        print(f"[momasplat] wrote {dst}")
    return 0


def _check_install(args):
    """`momasplat check` -- install.py --check, in THIS environment.

    The same report install.py gives, reached without having to work out which interpreter to
    run install.py with. That question has a wrong answer: run with an environment's python
    but without activating it, the binaries are not on PATH.
    """
    return subprocess.call([sys.executable, os.path.join(_HERE, "install.py"), "--check"]
                           + (["--il"] if args.il else []))


def build_parser() -> argparse.ArgumentParser:
    """Build the full argument parser.

    Separate from main() so it can be introspected without running anything:
    tools/check_docs_commands.py walks it to check that every command and flag the
    documentation shows is real.

    Returns:
        The parser, with one subparser per command.
    """
    p = argparse.ArgumentParser(prog="momasplat")
    sub = p.add_subparsers(dest="cmd", required=True)

    ck = sub.add_parser("check", help="is the install complete? (install.py --check)")
    ck.add_argument("--il", action="store_true",
                    help="check the policy-learning environment instead")
    ck.set_defaults(fn=_check_install)

    g = sub.add_parser("generate", help="run generation for one demo")
    g.add_argument("--domain", required=True, metavar="{sim,real}")
    g.add_argument("--demo"); g.add_argument("--samples", type=int)
    g.add_argument("--gpu"); g.add_argument("--run")
    g.add_argument("--set", action="append", metavar="KEY=VALUE")
    g.add_argument("--variant", help="extra config layer merged over the domain, e.g. "
                                     "real_scratch (the artefacts a from-scratch run builds)")
    g.add_argument("--dry-run", action="store_true")
    g.set_defaults(fn=_gen)

    s = sub.add_parser("status", help="intermediate results for a run, or for a reconstruction")
    s.add_argument("--run", help="a generation run name under runs/, or a path")
    s.add_argument("--recon", help="a reconstruction config name instead: "
                                   "sim | real | scratch_sim | scratch_real")
    s.add_argument("--json", action="store_true", help="raw JSON instead of the summary")
    s.set_defaults(fn=lambda a: _status(a) if (a.run or a.recon) else
                   sys.exit("momasplat status: pass --run <generation run> or "
                            "--recon <reconstruction config>"))

    dm = sub.add_parser("demos", help="list demos that can actually be generated")
    dm.add_argument("--domain", required=True, metavar="{sim,real}")
    dm.add_argument("--variant", help="extra config layer, as for `generate`")
    dm.set_defaults(fn=_demos)

    rc = sub.add_parser("reconstruct", help="run reconstruction steps (0-3) before generation")
    rc.add_argument("--domain", required=True)   # sim | real | scratch_real (validation)
    rc.add_argument("--step", default="all",
                    choices=["all"] + list(_recon.STEPS) + list(_recon.EXTRA_STEPS),
                    help="prep -> segment -> track -> scene -> object; `poses` re-runs just "
                         "the scene step's post-training work (see docs/troubleshooting.md)")
    rc.add_argument("--gpu")
    rc.add_argument("--dry-run", action="store_true")
    rc.add_argument("--force", action="store_true",
                    help="re-run even if outputs exist (the stage scripts otherwise skip them)")
    rc.add_argument("--assume-verified", action="store_true",
                    help="skip the pause that asks you to look at the segmentation masks")
    rc.set_defaults(fn=lambda a: _recon.run(a.domain, a.step, a.dry_run, a.gpu,
                                            a.assume_verified, a.force))

    v = sub.add_parser("video", help="export generated demos from a run as mp4")
    v.add_argument("--run", required=True, help="run name under runs/, or a path")
    v.add_argument("--out", help="output dir (default: <run>/demo_videos)")
    v.add_argument("--fps", type=int, default=30)
    v.set_defaults(fn=lambda a: _video.run(
        a.run if os.path.isdir(a.run) else os.path.join(config.load("sim")["root"], "runs", a.run),
        a.out, a.fps))

    b = sub.add_parser("bridge",
                       help="derive the odometry->scene Sim(3) for one demo (see bridge.py)")
    b.add_argument("--domain", required=True, metavar="{sim,real}")
    b.add_argument("--demo", required=True)
    b.add_argument("--offset", type=int,
                   help="LOCAL = GLOBAL - offset for this demo. Derived from "
                        "global_start_end_frames.json when omitted; a wrong value is silent")
    b.add_argument("--check", action="store_true", dest="check_only",
                   help="score the bridge this config already names, and write nothing")
    b.add_argument("--frame", type=int,
                   help="global frame to anchor on (default: the last registered one)")
    b.add_argument("--scale", type=float,
                   help="scene COLMAP units per metre (default: measured from a nav demo)")
    b.add_argument("--out", help="where to write the Sim(3) JSON")
    b.add_argument("--variant", help="extra config layer, as for `generate`")

    vf = sub.add_parser("verify",
                        help="check a finished run for defects invisible at the origin pose")
    vf.add_argument("--run", required=True)
    vf.set_defaults(fn=lambda a: _verify.run(
        a.run if os.path.isdir(a.run) else os.path.join(_runs_dir(), a.run)))

    op = sub.add_parser("object-poses",
                        help="rebuild the object-pose npz, anchor-free (no gripper term)")
    op.add_argument("--domain", required=True, metavar="{sim,real}")
    op.add_argument("--demo", required=True)
    op.add_argument("--variant", help="extra config layer, as for `generate`")
    op.add_argument("--out", help="where to write the npz")
    op.set_defaults(fn=_object_poses)
    b.set_defaults(fn=_bridge_cmd)

    nv = sub.add_parser("new-variant",
                        help="write a generation config for a tree you reconstructed "
                             "(run this after `reconstruct --step object`)")
    nv.add_argument("--recon", required=True,
                    help="the reconstruction config that built the tree, e.g. scratch_sim_v2")
    nv.add_argument("--demo", help="the demo you will generate from")
    nv.add_argument("--name", help="variant name, i.e. configs/<name>.yaml "
                                   "(default: the reconstruction config's own name)")
    nv.add_argument("--force", action="store_true", help="overwrite an existing config")
    nv.add_argument("--dry-run", action="store_true", dest="dry_run",
                    help="print the config instead of writing it")
    nv.set_defaults(fn=_new_variant)

    su = sub.add_parser("scene-up",
                        help="derive scene_up + scene_units_per_metre for a rebuilt scene "
                             "(run this after `reconstruct --step scene`)")
    su.add_argument("--domain", required=True,
                    help="the RECONSTRUCTION config that built the tree, e.g. scratch_sim_v2")
    su.add_argument("--colmap-dir", dest="colmap_dir",
                    help="override the scene COLMAP dir (default: the config's)")
    su.add_argument("--processed", help="override the processed dir")
    su.add_argument("--raw", help="override the staged raw dir holding metadata.json")
    su.add_argument("--out", help="also write the derived values as json")
    su.set_defaults(fn=_scene_up)

    w = sub.add_parser("show", help="print the resolved config")
    w.add_argument("--domain", required=True, metavar="{sim,real}")
    w.add_argument("--variant", help="extra config layer, as for `generate`")
    w.set_defaults(fn=_show)

    return p


def main(argv=None):
    p = build_parser()

    if not (argv if argv is not None else sys.argv[1:]):
        p.print_help()
        return 0
    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except FileNotFoundError as e:
        # One handler rather than a guard per command. Every command reads artefacts named by
        # a config, and a missing one otherwise gives a traceback ending in `[Errno 2]` on an
        # absolute path, which says nothing about which stage writes that file. The usual cause
        # is an earlier stage not run yet, or MOMASPLAT_ROOT pointing at someone else's
        # reconstruction. MOMASPLAT_TRACEBACK=1 restores the trace.
        if os.environ.get("MOMASPLAT_TRACEBACK") == "1":
            raise
        miss = getattr(e, "filename", None) or str(e)
        print(f"\nmomasplat {a.cmd}: a file it needs is not there:\n    {miss}\n",
              file=sys.stderr)
        print("  This is almost always an artefact an earlier stage has not written yet.\n"
              f"  `momasplat show --domain <domain>` prints every path this run will read,\n"
              f"  and docs/pipeline.md's table says which stage writes which.\n", file=sys.stderr)
        print("  If the path looks like someone else's tree, set your own data root:\n"
              "      export MOMASPLAT_ROOT=/path/to/your/data\n", file=sys.stderr)
        print("  MOMASPLAT_TRACEBACK=1 for the full traceback.\n", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
