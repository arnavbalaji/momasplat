"""Resolve a run config from base.yaml + <domain>.yaml + CLI overrides.

Why this exists: a live sim config and a live real config were verified to have IDENTICAL key
sets — the pipeline was always one pipeline. But every run hand-copied ~90 keys, which is how the
repo ended up with 1580 near-identical YAMLs in v20_processed/gen_cfg/. Here the shared 90 live in
base.yaml once, each domain supplies only its roots and the three flags that genuinely differ, and
the run name derives the four output paths that must agree.
"""
from __future__ import annotations
import copy, os, re, sys, yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(HERE, "configs")
_VAR = re.compile(r"\$\{(\w+)\}")


def _deep_merge(a: dict, b: dict) -> dict:
    """b wins. Nested dicts merge; lists replace wholesale."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _conda_root_from_registry():
    """`~/.conda/environments.txt`'s first entry is the conda root; None if unreadable.

    conda maintains this file itself, so it is the one place that knows where a conda on a
    shared machine actually lives.
    """
    try:
        with open(os.path.expanduser("~/.conda/environments.txt")) as fh:
            for line in fh:
                line = line.strip()
                if line and os.path.exists(os.path.join(line, "bin", "conda")):
                    return os.path.join(line, "bin", "conda")
    except OSError:
        pass
    return None


def find_conda(configured=None) -> str:
    """Resolve the conda binary.

    A hardcoded path under one person's home makes the repo unusable for anyone else, so the
    configured value is only a hint: it wins if it exists, otherwise $CONDA_EXE, then PATH, then
    the usual install locations. Generation used the configured value directly and failed with a
    bare "no such file" on any machine but ours; reconstruction already resolved it.
    """
    import shutil
    prefix = os.environ.get("CONDA_PREFIX")
    beside = os.path.dirname(HERE)   # conda installed next to the checkout -- see below
    for c in (configured, os.environ.get("MOMASPLAT_CONDA"), os.environ.get("CONDA_EXE"),
              shutil.which("conda"),
              os.path.join(prefix, "bin", "conda") if prefix else None,
              os.path.join(prefix, "..", "..", "bin", "conda") if prefix else None,
              os.path.join(sys.prefix, "..", "..", "bin", "conda"),
              os.path.expanduser("~/miniconda3/bin/conda"),
              os.path.expanduser("~/miniforge3/bin/conda"),
              os.path.expanduser("~/mambaforge/bin/conda"),
              os.path.expanduser("~/anaconda3/bin/conda"),
              # $HOME is a small NFS quota on many shared machines, so conda ends up beside the
              # work rather than in the home directory. bin/momasplat looks here too.
              os.path.join(beside, "miniconda3", "bin", "conda"),
              os.path.join(beside, "miniforge3", "bin", "conda"),
              # conda's OWN registry, which lists every env by full path and so finds an
              # install no hardcoded candidate could guess. `beside` above looks exactly one
              # level up, which found conda for a checkout at /data/<user>/momasplat-release
              # and missed it for one three levels deeper -- see bin/momasplat step 1c.
              _conda_root_from_registry(),
              "/opt/conda/bin/conda"):
        if c and os.path.exists(c):
            return os.path.realpath(c)
    raise SystemExit(
        "momasplat: cannot find conda.\n"
        "  Easiest fix -- activate the environment and run this again:\n"
        f"      conda activate {env_name()}\n"
        "  Or: export MOMASPLAT_CONDA=/path/to/bin/conda, or set `conda_bin` in "
        "configs/base.yaml.")


def env_name() -> str:
    """Name the conda environment every shelled-out stage runs in.

    The configs say ``${env}`` and this fills it, so ``MOMASPLAT_ENV`` reaches the stages and
    not just ``bin/momasplat``. It has to agree with that wrapper, which runs in whatever
    environment is active: returning a literal name would split the two apart, with the CLI in
    one environment and every stage it shells out to in another that may not exist. The
    interpreter is necessarily a pipeline environment by the time this is called, since the
    CLI's own imports came from it.

    Returns:
        ``MOMASPLAT_ENV`` if set, else the active conda environment's name, else
        ``"momasplat_gen"``.
    """
    from_env = os.environ.get("MOMASPLAT_ENV")
    if from_env:
        return from_env
    if os.path.isdir(os.path.join(sys.prefix, "conda-meta")):
        return os.path.basename(sys.prefix.rstrip(os.sep))
    return "momasplat_gen"


def resolve_root(cfg: dict) -> dict:
    """Apply ``MOMASPLAT_ROOT`` and refuse a root that is not there.

    ``root`` is the data root -- where captures and runs live -- and the one value in these
    configs that cannot be right on two machines. The environment variable overrides it so a
    reader need not edit eleven YAML files; unset, the config's own value is left alone. Both
    the generation and reconstruction loaders call this, because when only one of them did, a
    reader who set the variable and ran the first quickstart command silently got our paths.

    Args:
        cfg: A loaded config, mutated in place.

    Returns:
        The same dict.
    """
    from_env = os.environ.get("MOMASPLAT_ROOT")
    shipped = cfg["root"]
    cfg["root"] = from_env or shipped
    if not os.path.isdir(cfg["root"]):
        # Say whose path it is: every shipped config carries the machine this was built on, so
        # a reader who has not set MOMASPLAT_ROOT would otherwise be told that a stranger's
        # directory is missing with no way to know it came from us.
        whose = ("" if from_env else
                 "\n  That is the value this config SHIPPED with -- the machine this was built\n"
                 "  on, not yours. Nothing is wrong with your checkout.")
        how = ("  You set MOMASPLAT_ROOT; point it somewhere that exists:"
               if from_env else
               "  Point it at yours with:")
        raise SystemExit(
            f"momasplat: the data root {cfg['root']!r} does not exist.{whose}\n"
            "  This is where captures and runs live; it is machine-specific and every config\n"
            f"  inherits it.\n{how}\n"
            "      export MOMASPLAT_ROOT=/path/to/your/data\n"
            "  or edit `root:` in the config you are running.")
    return cfg


def _expand(node, vars_: dict):
    if isinstance(node, str):
        return _VAR.sub(lambda m: str(vars_.get(m.group(1), m.group(0))), node)
    if isinstance(node, list):
        return [_expand(x, vars_) for x in node]
    if isinstance(node, dict):
        return {k: _expand(v, vars_) for k, v in node.items()}
    return node


def load(domain: str, overrides: dict | None = None, run_name: str | None = None,
         variant: str | None = None) -> dict:
    """base.yaml + <domain>.yaml + (optional) <variant>.yaml + CLI overrides.

    A variant is the same domain against different artefacts: `--variant real_scratch` points
    the real domain at what a from-scratch `reconstruct` run produced. It is a third merge
    layer, not a third domain -- every domain difference still lives in real.yaml / sim.yaml.
    """
    if domain not in ("sim", "real"):
        # The likely mistake is naming a variant or a reconstruction config here, and a bare
        # "must be sim or real" does not say so. A variant is the same domain against different
        # artefacts, so it belongs in --variant, and the recon_* files are `reconstruct
        # --domain` values. Say which one the name looks like.
        _files = os.listdir(CONFIGS)
        msg = [f"momasplat: --domain must be 'sim' or 'real', got {domain!r}."]
        # Test the recon_ prefix FIRST: `recon_sim.yaml` is itself a file, so the variant
        # branch below matched it and told the reader to use `--variant recon_sim`, which is
        # nonsense. Caught by running all four spellings rather than the one I had in mind.
        if domain.startswith("recon_") or f"recon_{domain}.yaml" in _files:
            short = domain[len("recon_"):] if domain.startswith("recon_") else domain
            msg += [f"  {domain!r} names a RECONSTRUCTION config, not a generation domain.",
                    f"  Those are `momasplat reconstruct --domain {short}` values."]
        elif f"{domain}.yaml" in _files:
            d = "real" if "real" in domain else "sim"
            msg += [f"  configs/{domain}.yaml is a VARIANT, not a domain. You want:",
                    f"      --domain {d} --variant {domain}"]
        else:
            avail = sorted(f[:-5] for f in _files if f.endswith(".yaml")
                           and f[:-5] not in ("base", "sim", "real")
                           and not f.startswith("recon_"))
            msg += ["  A variant points the same domain at different artefacts:",
                    f"      --domain sim|real --variant <{'|'.join(avail)}>"]
        raise SystemExit("\n".join(msg))
    base = yaml.safe_load(open(os.path.join(CONFIGS, "base.yaml")))
    dom = yaml.safe_load(open(os.path.join(CONFIGS, f"{domain}.yaml")))
    cfg = _deep_merge(base, dom)
    if variant:
        vpath = os.path.join(CONFIGS, f"{variant}.yaml")
        if not os.path.exists(vpath):
            # Only generation variants -- the recon_* files are `reconstruct --domain` values,
            # not variants, and listing them here sends people down the wrong path.
            avail = sorted(f[:-5] for f in os.listdir(CONFIGS)
                           if f.endswith(".yaml")
                           and f[:-5] not in ("base", "sim", "real")
                           and not f.startswith("recon_"))
            raise SystemExit(f"momasplat: no variant config {vpath}. Available: {avail}")
        cfg = _deep_merge(cfg, yaml.safe_load(open(vpath)) or {})
    cfg = _deep_merge(cfg, overrides or {})
    # Commands that derive a default output name need the variant; without it they
    # cannot tell two reconstructions of the same domain and demo apart.
    cfg["variant"] = variant
    resolve_root(cfg)
    cfg = _expand(cfg, {"root": cfg["root"], "domain": cfg["domain"], "repo_root": HERE,
                        "env": env_name()})
    cfg["conda_bin"] = find_conda(cfg.get("conda_bin"))

    demo = (cfg.get("demo_names") or [cfg.get("default_demo")])[0]
    cfg["demo_names"] = [demo]
    # The variant belongs in the run name: all four output paths below derive from it, so
    # without it a from-scratch run writes into the same directory as the live-tree run of that
    # demo and the two reconstructions' artefacts mix silently. The variant usually already
    # starts with the domain, so strip a redundant prefix.
    if run_name:
        run = run_name
    elif variant:
        tag = variant if variant.startswith(domain + "_") else f"{domain}_{variant}"
        run = f"{tag}_{demo}"
    else:
        run = f"{domain}_{demo}"
    cfg["run_name"] = run

    # These four must agree. Updating only out_dir when cloning a config leaves the IK writing
    # to the old root, and the compositor then finds no robot frames.
    out = os.path.join(cfg["root"], "runs", run)
    cfg["out_dir"] = cfg["efs_out_dir"] = cfg["ik_root_out_dir"] = out
    cfg["ik_unified_config"] = os.path.join(out, "config.yaml")   # points at ITSELF, by construction

    cfg.pop("default_demo", None)
    return cfg


def write(cfg: dict) -> str:
    os.makedirs(cfg["out_dir"], exist_ok=True)
    path = cfg["ik_unified_config"]
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=True)
    return path


def object_dir_names(recon_cfg: dict):
    """Name the two directories the object stage writes, from the config that drives it.

    ``run_object_gsplat.py`` builds them as::

        filtered_obj_{object_index}{suffix}_all_{iou_threshold}
        object_gsplat_results_iou_{iou_threshold}_obj_{object_index}_{suffix}

    This exists because three separate places globbed ``filtered_obj_*`` and took the first or
    last match instead, and a tree that has had an A/B arm run in it holds more than one. Each
    picked the wrong arm: `_ensure_object_sparse` created the aligned model in the wrong
    directory so generation from the suffixed arm failed, `new-variant` wrote a config pointing
    at another arm's checkpoint, and `status --recon` reported another arm's frame counts.
    Suffixes are the documented way to run an A/B, so all three were reachable.

    Args:
        recon_cfg: A loaded reconstruction config.

    Returns:
        ``(filtered_dir_name, results_dir_name)`` -- names only, not paths.
    """
    o = (recon_cfg.get("object") or {})
    idx = o.get("object_index", 0)
    sfx = o.get("suffix", "") or ""
    iou = o.get("iou_threshold", 0.5)
    return (f"filtered_obj_{idx}{sfx}_all_{iou}",
            f"object_gsplat_results_iou_{iou}_obj_{idx}_{sfx}")
