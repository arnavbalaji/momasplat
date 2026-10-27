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

# ★ Resolve through third_party/ rather than hardcoding one person's home, so the repo works
#   on a machine that is not this one. HERE is this checkout's root.
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE = os.path.join(_HERE, "third_party", "pipeline-momasplat",
                        "render_cam_delta_nvs.py")


def _gen(args):
    ov = {}
    if args.demo:    ov["demo_names"] = [args.demo]
    if args.samples: ov["num_samples"] = args.samples
    # ★ --gpu MUST ALSO SET CUDA_VISIBLE_DEVICES (fixed 2026-10-19). It used to set only
    #   `gsplat_cuda_device`, which the splat renderer honours -- but Isaac/OmniGibson
    #   enumerates CUDA itself and ignores that key. MEASURED on a shared box: a run launched
    #   with `--gpu 3` put 21.4 GB on GPU 0 and a 134 MiB context on ALL EIGHT cards, including
    #   three belonging to another user. `--gpu` has to mean "only this card".
    #   With CUDA_VISIBLE_DEVICES=N the process sees that card AS cuda:0, so gsplat_cuda_device
    #   becomes "0" -- setting it to N here would point at a device that no longer exists.
    if args.gpu:
        ov["gsplat_cuda_device"] = "0"
    if args.set:
        for kv in args.set:
            k, v = kv.split("=", 1)
            ov[k] = yaml_val(v)
    cfg = config.load(args.domain, ov, run_name=args.run, variant=args.variant)

    # ★ AND PRE-FLIGHT THE INPUT PATHS. Every missing input in this pipeline has surfaced several
    #   layers from its cause -- a missing COLMAP model as "Missing sparse/cameras.bin" from the
    #   splat trainer, a missing intrinsics.json only after the object stage had already run.
    #   Checking them all up front costs milliseconds and names the actual file.
#   ★ THIS MUST RUN BEFORE THE COVERAGE CHECK BELOW. `_uncovered` opens the object-pose npz,
#     so against a tree that is not finished yet it reported a single "missing input" line
#     and the full list never printed -- you fixed one path, re-ran, and met the next.
    missing = _missing_inputs(cfg)
    if missing:
        print("[momasplat] ERROR: these inputs do not exist:")
        for k, v in missing:
            print(f"             {k:28s} {v}")
        print("[momasplat] (a scene checkpoint that is still training is the usual one -- "
              "`ls` its directory and point `scene_checkpoint` at the newest)")
        return 2

    # ★ PRE-FLIGHT. The object-pose npz covers only the demos VGGT actually registered -- 24 of 90
    #   on the sim capture. Asking for an uncovered demo makes the pipeline print one quiet
    #   "no object pose registration" line and exit 0, having produced nothing. Fail loudly instead.
    bad = _uncovered(cfg)
    if bad:
        print(f"[momasplat] ERROR: {bad}")
        return 2

    # ★ THE BRIDGE FILE IS THE AUTHORITY ON delta_scale, NOT THE CONFIG. `momasplat bridge`
    #   measures it and writes it into the sim3 json; base.yaml carries 1.0, which is correct
    #   only for a scene whose poses are already metric (the live sim tree). When the two
    #   disagree the config silently wins in some consumers and loses in others:
    #   MEASURED on the from-scratch sim run 2026-10-21 -- compute_centroids used the FITTED 8.1
    #   and placed the centroid 0.29 m from the bottle, while `colmap_c2w_to_sim_anchor` used the
    #   config's 1.0 and put the base anchor at (7.341, 5.955) where the robot's camera actually
    #   is (0.931, 0.749). Divide that anchor by 8.1 and it lands within 2.6 cm. The anchor was
    #   therefore ~8 m from the centroid, every candidate pose faced the wrong way, and all 40
    #   draws were rejected by the yaw clip -- with no error anywhere.
    #   One override here is worth more than a guard in each consumer, because the next consumer
    #   will not have one either.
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

    path = config.write(cfg)

    print(f"[momasplat] domain={cfg['domain']}  demo={cfg['demo_names'][0]}  "
          f"samples={cfg['num_samples']}  gpu={cfg['gsplat_cuda_device']}")
    print(f"[momasplat] resolved config -> {path}")
    print(f"[momasplat] outputs         -> {cfg['out_dir']}")
    env = dict(os.environ)
    # ★ episode_qc.py defaults MOMASPLAT_TRIM_JSON to a HARDCODED SIM path and uses it to decide
    #   whether a finished episode is long enough. On real that compares against a demo of the
    #   same NAME in a different dataset (real demo_59 is 157 rows, sim demo_59 is 299) and
    #   DELETES every correct episode. Point it at this domain's own trim json.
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
    # ★ BE A GOOD CITIZEN ON A SHARED MACHINE. MEASURED 2026-10-19: one generation lane took
    #   27.5 of 64 cores (Isaac/OmniGibson physics plus BLAS), on a box with another user on it.
    #   `nice` alone does not help -- it reorders access, it does not stop you taking the cores.
    #   MOMASPLAT_NUM_THREADS=-1 restores the unlimited behaviour.
    _nt = os.environ.get("MOMASPLAT_NUM_THREADS", str(cfg.get("num_threads", 8)))
    if _nt != "-1":
        for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[_v] = _nt
        print(f"[momasplat] thread cap {_nt} (MOMASPLAT_NUM_THREADS=-1 to lift)")
    # ★ NOT a global switch. The metric rebuild exists for COLMAP-unit, non-gravity-aligned scenes.
    #   Forcing it on sim applies the REAL scene's units and up-axis to a metric, Z-up scene and
    #   sends the novel cameras into unrendered space — measured: black frames and a camera that
    #   swung to a different part of the room. Driven by the domain config.
    if cfg.get("metric_cam"):
        env["REAL_METRIC_CAM"] = "1"
        env["SCENE_UNITS_PER_METRE"] = str(cfg["scene_units_per_metre"])
        env["SCENE_UP"] = ",".join(str(x) for x in cfg["scene_up"])
        # ★ DERIVE THE CAMERA OFFSET FROM head_fk RATHER THAN THE CONFIG'S GUESSES.
        #   `_metric_novel_pose` rotates the camera about the BASE, reconstructing the base by
        #   subtracting this offset -- so the error is zero at dyaw=0 and grows with the yaw.
        #   On real demo_59 the guesses were off by +4.2 cm forward and -11.9 cm vertically, and
        #   the 10.5 cm LATERAL offset had no term at all. head_fk gives all three exactly.
        # ★ THE FALLBACK KEYS ARE OPTIONAL, and assuming they exist crashed the metric camera on
        #   any domain but real. `cam_fwd_m` / `cam_height_m` lived only in real.yaml, so the
        #   moment a sim config set `metric_cam: true` this raised KeyError: 'cam_fwd_m' -- in
        #   the SUCCESS branch, merely to print what the guesses had been. They are now in
        #   base.yaml and read with .get() regardless, because a derived value must not depend on
        #   the existence of the guess it replaces.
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
    return subprocess.call(cmd, env=env)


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
        sys.path.insert(0, os.path.join(cfg["root"], "3dmoma-action-generation"))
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
    # ★ A RECONSTRUCTION IS WHERE THE HOURS GO, so `status` covers it too. --recon takes a
    #   reconstruction config name (sim | real | scratch_sim | scratch_real), not a run name.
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
    if "samples" in samp:
        tot = sum(samp["samples"].values()); rea = sum(samp["reachable"].values())
        mark = "!!" if rea == 0 else "ok"
        print(f"  [{mark}] sampler    {tot} drawn, {rea} reachable")
        if rea == 0 and tot:
            print("       -> none reachable: the arm cannot reach from those base poses.")
            # ★ Check the centroid BEFORE blaming the envelope. Base poses are chosen to face
            #   the object, so a misplaced centroid turns the robot away from it and every
            #   probe fails -- which looks exactly like too wide an envelope.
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
    else:
        print(f"  [..] sampler    {samp.get('status','pending')}")

    ik = st.get("ik", {})
    if ik.get("frames_per_pose"):
        print(f"  [ok] IK        {ik['poses']} pose(s) rendered")
        for k, v in sorted(ik["frames_per_pose"].items()):
            lbl = "origin" if k.endswith("0_0_0_0") else k.split("/")[-1]
            print(f"         {v:5d} frames   {lbl}")
    else:
        print(f"  [..] IK        {ik.get('status','pending')}")

    print(f"  [{'ok' if st['video']['count'] else '..'}] videos     {st['video']['count']}")
    for f in st["video"]["files"]:
        print(f"         {f}")
    age = s.get("last_output_age_s")
    if age is not None:
        m = age // 60
        print(f"\n  last output {m} min ago" + ("   (looks finished or stalled)" if m > 20 else ""))
    print()
    return 0


def _demos(args):
    """List the demos that actually have object poses — the only ones that can be generated."""
    import numpy as np
    # ★ --variant here too. A variant points at a DIFFERENT object-pose file, so without it this
    #   lists the demos of the shipped artefacts and not of the run you are about to make.
    _v = getattr(args, "variant", None)
    cfg = config.load(args.domain, variant=_v)
    posefile = cfg["object_sources"][0]["object_poses"]
    try:
        fi = set(int(x) for x in np.load(posefile)["frame_indices"])
        rng = json.load(open(cfg["start_stop_json"]))
    except FileNotFoundError as e:
        print(f"cannot read inputs: {e}"); return 1
    rows = []
    for d, r in rng.items():
        a, b = int(r[0]), int(r[1])
        n = sum(1 for f in range(a, b + 1) if f in fi)
        if n:
            rows.append((n / (b - a + 1), n, d))
    rows.sort(reverse=True)
    label = f"{args.domain} --variant {_v}" if _v else args.domain
    print(f"\n  {label}: {len(rows)} of {len(rng)} demos have object poses")
    print(f"  source: {os.path.basename(posefile)}\n")
    for frac, n, d in rows[:25]:
        print(f"    {d:14s} {n:5d} frames  {frac*100:5.1f}% covered")
    if len(rows) > 25:
        print(f"    ... and {len(rows)-25} more")
    _vf = f" --variant {_v}" if _v else ""
    print(f"\n  run one:  python scripts/generate.py --domain {args.domain}{_vf} "
          f"--demo {rows[0][2]}\n")
    return 0


def _show(args):
    # ★ `show` MUST honour --variant. It is the one command whose whole job is to tell you what
    #   a run will actually read, and a variant is precisely the layer you cannot see otherwise.
    import yaml
    print(yaml.safe_dump(config.load(args.domain, variant=getattr(args, "variant", None)),
                         sort_keys=True))
    return 0


def _bridge_cmd(args):
    """Derive and verify the odometry -> scene Sim(3) for one demo."""
    import h5py
    import numpy as np
    cfg = config.load(args.domain, variant=getattr(args, "variant", None))
    sys.path.insert(0, os.path.join(cfg["root"], "3dmoma-action-generation"))
    from head_fk import t_base_xtion_optical
    from arm_fk import t_base_left_eef

    poses = np.load(cfg["scene_poses"], allow_pickle=True)
    fi, c2w = poses["frame_indices"], poses["camtoworld"]
    g = int(args.frame) if args.frame is not None else int(fi[-1])
    if g not in set(int(x) for x in fi):
        raise SystemExit(f"momasplat: frame {g} is not in {cfg['scene_poses']}")
    k = int(np.where(fi == g)[0][0])
    local = g - args.offset

    h5p = os.path.join(cfg["h5_demo_dir"], f"{args.demo}.h5")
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
    if scale is None:
        raise SystemExit("momasplat: pass --scale (scene COLMAP units per metre). Measured on "
                         "the real capture: 8.67 from demo_46, 11.31 from demo_120 -- they "
                         "disagree by 30%, so there is no safe default. See docs/KNOWN_ISSUES.md")
    s3 = _bridge.build(c2w[k], base, float(hj[0]), float(hj[1]), torso, scale,
                       t_base_xtion_optical)

    # ★ THE VARIANT BELONGS IN THE FILENAME. A variant is the same domain against a DIFFERENT
    #   scene reconstruction, so its bridge is a different transform; naming both
    #   `sim3_<domain>_<demo>.json` makes the second run overwrite the first, and the variant
    #   config then reads a Sim(3) fitted against another scene -- the exact failure that put the
    #   real object centroid 5.19 m from the bottle (a Sim(3) fitted on demo_20 used for
    #   demo_59). Sim and real also share demo names, so the domain alone is not enough.
    #   The variant is usually named `<domain>_something`, so strip a redundant domain prefix
    #   rather than writing `sim3_sim_sim_scratch_...`; the tag still identifies the domain
    #   either way, which matters because sim and real share demo names.
    _v = getattr(args, "variant", None)
    _tag = args.domain if not _v else (_v if _v.startswith(args.domain + "_")
                                       else f"{args.domain}_{_v}")
    out = args.out or os.path.join(cfg["root"], "runs", f"sim3_{_tag}_{args.demo}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(s3, f, indent=1)
    print(f"[momasplat] wrote {out}  (scale {scale}, delta_scale {s3['delta_scale']})")
    print(f"[momasplat] point `sim3_json` in configs/"
          f"{args.variant if getattr(args, 'variant', None) else args.domain}.yaml at it.")

    # ---- CHECK: back-project the object into the robot's frame and see whether it lands in the
    # hand. ★ PREFER THE 6.3-ALIGNED OBJECT CLOUD over a run's centroids.json. centroids.json is
    # written by a PREVIOUS generation run, so with --variant (or any changed scene) it can hold a
    # centroid from a DIFFERENT scene reconstruction -- which silently turns this check into
    # nonsense. That happened on 2026-10-19: a stale live-tree centroid scored a correct
    # from-scratch bridge as "TOO FAR". Always print where the number came from.
    # ★ PREFER THE OBJECT-POSE FILE THE RUN WILL ACTUALLY USE. It encodes the placement that
    #   generation applies, so the check tests the real thing. The 6.3-aligned cloud is only a
    #   fallback and on this capture its placement is itself 100-300 px off (KNOWN_ISSUES), so a
    #   check built on it can score a correct bridge as wrong -- which it did on 2026-10-19.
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
                    # ★ SCORE WHERE THE OBJECT IS ACTUALLY HELD. At the START of manipulation the
                    #   gripper has not grasped yet, so "the object should be in the hand" is
                    #   simply false there and the first frame reads as a failure. Take the
                    #   trajectory and report the CLOSEST approach, naming its frame -- one number
                    #   from one arbitrary frame is misleading either way.
                    # ★★ SCORE AT THE OBJECT, NOT AT T_WO's TRANSLATION. T_WO[:3,3] is where
                    #   the MODEL'S COORDINATE ORIGIN lands, and that origin is an arbitrary SfM
                    #   gauge point tens of centimetres from the object's own centroid -- here
                    #   the model centroid is [3.11, 3.89, 9.55] in its own frame, nowhere near
                    #   zero. Scoring the translation puts a long lever on every rotation error.
                    #   Measured 2026-10-19: scoring T_WO[:3,3] reported the object 0.37-0.57 m
                    #   from the hand and "the bridge is wrong"; scoring T_WO @ model_centroid on
                    #   the SAME data gives 0.30 m before the grasp falling to 0.035 m during the
                    #   carry, which is correct. This exact trap is in CLAUDE.md and it still
                    #   caught me twice in one evening.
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
                    ds.append((_bridge.verify(s3, _c, _e), _g))
            if ds:
                d, gmin = min(ds)
                print(f"[momasplat] CHECK: the object comes within {d:.3f} m of the arm's eef "
                      f"(closest at frame {gmin}; the gripper HOLDS it, so this should be small)")
                print(f"[momasplat]        over the task: {min(x for x,_ in ds):.3f} - "
                      f"{max(x for x,_ in ds):.3f} m")
                print(f"[momasplat]        {'plausible' if d < 0.35 else 'TOO FAR -- the bridge, the object placement, or both are wrong'}")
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


def main(argv=None):
    p = argparse.ArgumentParser(prog="momasplat")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="run generation for one demo")
    g.add_argument("--domain", required=True, choices=["sim", "real"])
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
    dm.add_argument("--domain", required=True, choices=["sim", "real"])
    dm.add_argument("--variant", help="extra config layer, as for `generate`")
    dm.set_defaults(fn=_demos)

    rc = sub.add_parser("reconstruct", help="run reconstruction steps (0-3) before generation")
    rc.add_argument("--domain", required=True)   # sim | real | scratch_real (validation)
    rc.add_argument("--step", default="all",
                    choices=["all"] + list(_recon.STEPS) + list(_recon.EXTRA_STEPS),
                    help="prep -> segment -> track -> scene -> object; `poses` re-runs just "
                         "the scene step's post-training work (see docs/KNOWN_ISSUES.md)")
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
    b.add_argument("--domain", required=True, choices=["sim", "real"])
    b.add_argument("--demo", required=True)
    b.add_argument("--offset", type=int, required=True,
                   help="LOCAL = GLOBAL - offset for this demo; see momasplat/bridge.py")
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
    op.add_argument("--domain", required=True, choices=["sim", "real"])
    op.add_argument("--demo", required=True)
    op.add_argument("--variant", help="extra config layer, as for `generate`")
    op.add_argument("--out", help="where to write the npz")
    op.set_defaults(fn=_object_poses)
    b.set_defaults(fn=_bridge_cmd)

    w = sub.add_parser("show", help="print the resolved config")
    w.add_argument("--domain", required=True, choices=["sim", "real"])
    w.add_argument("--variant", help="extra config layer, as for `generate`")
    w.set_defaults(fn=_show)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
