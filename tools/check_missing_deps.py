#!/usr/bin/env python3
"""Third-party modules the pipeline IMPORTS that the running environment cannot provide.

Run with the interpreter of the environment you want to test:

    /path/to/env/bin/python tools/check_missing_deps.py

★ WHY THIS EXISTS. Two dependencies have now shipped missing, both found only by running a
  stage in an environment built from a CLONE rather than the development one:

      h5py     (2026-12-02)  every capture is an .h5; omnigibson had been supplying it
      natsort  (2026-12-04)  `from natsort import natsorted` in the generation path;
                             env/requirements-freeze.txt lists it, the installer never read it

  Both are the same shape: a DIRECT import that the development environment acquired
  transitively years ago, so it is invisible here and fatal there. `install.py --check`
  cannot see them either -- it tests a hand-written list of packages, and the whole problem
  is that the list is incomplete.

This walks the modules the pipeline actually runs, collects their top-level imports, and tries
each one in THIS interpreter. It reports what fails.

★ CALIBRATED, and the calibration is the point: run it against the development environment
  (which works) and it should print nothing. Run it against a fresh clone-built env before the
  2026-12-04 fix and it prints natsort. A checker that cannot tell those two apart is useless.
"""
import ast
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The modules the CLI actually invokes, plus the package itself. Deliberately NOT every file in
# third_party: those repos carry many scripts this pipeline never runs, and flagging their
# imports would bury the real hits.
TARGETS = [
    "momasplat",
    "third_party/3dmoma-action-generation/sample_and_ik_unified.py",
    "third_party/3dmoma-action-generation/sample_base_deltas_ik_v2.py",
    "third_party/3dmoma-action-generation/sample_base_deltas_ik_perturbed_cam_deltas.py",
    "third_party/3dmoma-action-generation/h5_utils.py",
    "third_party/3dmoma-action-generation/ik_pipeline.py",
    "third_party/3dmoma-action-generation/compute_cam_delta.py",
    "third_party/3dmoma-action-generation/arm_fk.py",
    "third_party/3dmoma-action-generation/head_fk.py",
    "third_party/pipeline-momasplat/render_cam_delta_nvs.py",
    "third_party/pipeline-momasplat/compute_centroids.py",
    "third_party/pipeline-momasplat/run_scene_gsplat_with_gsam.py",
    "third_party/pipeline-momasplat/run_object_gsplat.py",
]

# ★ RESOLVED FROM DISK, NOT FROM A HAND-WRITTEN LIST. The first version of this file carried a
#   LOCAL set I typed out, and it FAILED ITS OWN CALIBRATION: run against the known-good
#   development environment it reported FIFTEEN missing modules -- anchor_utils, cam_utils,
#   images_utils, sim3_io and friends -- every one of them a .py file sitting NEXT TO the file
#   importing it. A script run as `python foo.py` has its own directory on sys.path, so those
#   resolve at runtime and are not dependencies at all. A checker that fires on a correct setup
#   is worse than no checker, and a hand-maintained exclusion list is how it gets there.
#   So: a module is LOCAL if a file providing it exists beside the importer. No list to drift.
#
# `pxr` is USD, which only exists inside Isaac's own runtime -- absent from every conda env
# here, including the one that runs generation successfully. Naming it is not a drift risk
# because it is a property of Isaac, not of our dependency set.
ISAAC_ONLY = {"pxr", "omni", "isaacsim", "carb"}


def _repo_modules():
    """Every module name this repository itself provides, as a set.

    Beside-the-importer is not enough: `arm_fk` and `head_fk` live in
    third_party/3dmoma-action-generation/ and are imported from momasplat/cli.py and from
    pipeline-momasplat/, which works because those callers extend sys.path at runtime. They
    are repo files either way, so they are not pip dependencies. Scanning the tree for what we
    ship keeps this a measurement rather than a list someone has to maintain.
    """
    names = set()
    for sub in ["momasplat"] + [os.path.join("third_party", d)
                                for d in os.listdir(os.path.join(HERE, "third_party"))
                                if os.path.isdir(os.path.join(HERE, "third_party", d))]:
        p = os.path.join(HERE, sub)
        if not os.path.isdir(p):
            continue
        try:
            for n in os.listdir(p):
                if n.endswith(".py"):
                    names.add(n[:-3])
                elif os.path.isfile(os.path.join(p, n, "__init__.py")):
                    names.add(n)
        except OSError:
            pass
    return names


REPO_MODULES = _repo_modules()


def resolves_beside(mod, importer):
    """True when `mod` is provided by a file this repository ships."""
    d = os.path.dirname(importer)
    return (mod in REPO_MODULES
            or os.path.isfile(os.path.join(d, mod + ".py"))
            or os.path.isfile(os.path.join(d, mod, "__init__.py")))


def py_files(target):
    p = os.path.join(HERE, target)
    if os.path.isfile(p):
        return [p]
    out = []
    for root, _, names in os.walk(p):
        out += [os.path.join(root, n) for n in names if n.endswith(".py")]
    return out


def top_imports(path):
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="replace").read())
    except Exception:
        return set()
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                mods.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                mods.add(node.module.split(".")[0])
    return mods


def main():
    wanted = {}
    for t in TARGETS:
        for f in py_files(t):
            for m in top_imports(f):
                # Drop it here, where the importing file is known -- a module is only "local"
                # relative to the file that imports it.
                if resolves_beside(m, f) or m == "momasplat":
                    continue
                wanted.setdefault(m, []).append(os.path.relpath(f, HERE))

    missing = []
    for m in sorted(wanted):
        if m in ISAAC_ONLY or m in sys.builtin_module_names:
            continue
        try:
            if importlib.util.find_spec(m) is not None:
                continue
        except (ImportError, ValueError):
            # A package whose parent fails to import still EXISTS; absence is what we test.
            continue
        # A stdlib module always resolves, so anything left is genuinely absent.
        missing.append(m)

    if not missing:
        print(f"every third-party module the pipeline imports resolves in {sys.prefix}")
        return 0
    print(f"MISSING in {sys.prefix}:\n")
    for m in missing:
        users = sorted(set(wanted[m]))[:3]
        print(f"  {m}")
        for u in users:
            print(f"      imported by {u}")
    print("\nAdd these to the core dependency line in tools/_install_impl.py.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
