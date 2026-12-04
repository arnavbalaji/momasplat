#!/usr/bin/env python3
"""Third-party modules the pipeline IMPORTS that the running environment cannot provide.

Run with the interpreter of the environment you want to test:

    /path/to/env/bin/python tools/check_missing_deps.py

★ WHY THIS EXISTS. Three dependencies have now shipped missing, every one found only by
  running a stage in an environment built from a CLONE rather than the development one:

      h5py     (2026-12-02)  every capture is an .h5; omnigibson had been supplying it
      natsort  (2026-12-04)  `from natsort import natsorted` in the generation path;
                             env/requirements-freeze.txt lists it, the installer never read it
      tyro     (2026-12-04)  object-gsplat/examples/simple_trainer.py, which the compositor
                             loads to rebuild the splat Runner

  All three are the same shape: a DIRECT, module-level import that the development
  environment acquired transitively years ago, so it is invisible here and fatal there.
  `install.py --check` cannot see them -- it tests a hand-written list of packages, and the
  whole problem is that the list is incomplete.

★★ AND THE FIRST VERSION OF THIS FILE HAD THE SAME DEFECT IT WAS WRITTEN TO CATCH. It scanned
  a hand-listed set of entry points, so it found natsort and MISSED tyro, which is reached one
  hop further in: compute_centroids.py -> processing_utils/object_render_utils.py ->
  simple_trainer.py. A checker built on a list someone maintains drifts exactly like the list
  it replaced. So this now WALKS: from each entry point it follows every module-level import
  that resolves to a file this repository ships, and collects the imports it finds there too.
  Nothing to keep up to date.

WHAT IT FOLLOWS, AND WHY THAT IS THE DEFENSIBLE LINE. Only imports at a module's TOP LEVEL,
which are the ones that run the moment the module is imported, so a module in the closure
genuinely needs them. An import inside a function, inside `try:`, or inside any
`if` is NOT followed -- all three are soft by construction, and the `if` rule was forced by the
calibration below rather than chosen: recursing into module-level `if` made this script fire on
the KNOWN-GOOD development environment. A dependency imported only in one of those places will
therefore be missed; that is a deliberate trade against false positives, which are what kill a
checker.

★ CALIBRATED BOTH WAYS, and the calibration is the point:
      development environment (works)                 -> prints nothing, exit 0
      clone-built env before the 2026-12-04 fixes     -> names natsort and tyro, exit 1
  A checker that cannot tell those two apart is useless.
"""
import ast
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THIRD = os.path.join(HERE, "third_party")

# The pipeline's ENTRY POINTS -- what the CLI invokes as a subprocess, plus the package itself.
# Everything else is reached by following imports, so this list does not have to be complete in
# the way the old one did; it only has to name the roots.
TARGETS = [
    "momasplat",
    "third_party/3dmoma-action-generation/sample_and_ik_unified.py",
    "third_party/3dmoma-action-generation/sample_base_deltas_ik_v2.py",
    "third_party/3dmoma-action-generation/sample_base_deltas_ik_perturbed_cam_deltas.py",
    "third_party/3dmoma-action-generation/h5_utils.py",
    "third_party/3dmoma-action-generation/ik_pipeline.py",
    "third_party/pipeline-momasplat/render_cam_delta_nvs.py",
    "third_party/pipeline-momasplat/compute_centroids.py",
    "third_party/pipeline-momasplat/run_scene_gsplat_with_gsam.py",
    "third_party/pipeline-momasplat/run_object_gsplat.py",
    # ★ LOADED DYNAMICALLY, SO NO AST SCAN CAN FIND IT FROM ITS CALLER.
    #   processing_utils/object_render_utils.py:50 builds the path at runtime and calls
    #   importlib.util.spec_from_file_location on it, so this file is executed by the
    #   compositor and by compute_centroids with none of its imports visible upstream.
    #   That is exactly how `tyro` shipped missing. A dynamic entry point has to be named.
    "third_party/object-gsplat/examples/simple_trainer.py",
]

# `pxr`/`omni`/`isaacsim`/`carb` are USD and Isaac's own runtime: absent from every conda env
# here INCLUDING the one that runs generation successfully, because Isaac supplies them to its
# own subprocess. Naming them is not a drift risk -- it is a property of Isaac, not of us.
ISAAC_ONLY = {"pxr", "omni", "isaacsim", "carb"}


def repo_roots():
    """Every directory that behaves as an import root in this tree."""
    roots = [HERE]
    if os.path.isdir(THIRD):
        roots += [os.path.join(THIRD, d) for d in sorted(os.listdir(THIRD))
                  if os.path.isdir(os.path.join(THIRD, d))]
    return roots


ROOTS = repo_roots()


def root_of(path):
    """The import root the file lives under, so `processing_utils.x` resolves from anywhere."""
    best = None
    for r in ROOTS:
        if path.startswith(r + os.sep) and (best is None or len(r) > len(best)):
            best = r
    return best


def _shipped_names():
    """Module names this repository provides ANYWHERE, for the flat-sys.path case.

    Several scripts append a sibling repo to sys.path at runtime -- `arm_fk` and `head_fk` live
    in 3dmoma-action-generation and are imported by name from pipeline-momasplat and from
    momasplat/cli.py. Those are files we ship, so they are not pip dependencies, wherever the
    importer sits. This set is what decides "ours"; it does NOT decide which file to walk into,
    because a bare name like `utils` is ambiguous across repos and walking the wrong one would
    invent dependencies.
    """
    names = set()
    for r in ROOTS:
        for dirpath, dirnames, filenames in os.walk(r):
            dirnames[:] = [d for d in dirnames
                           if d not in (".git", "__pycache__", "node_modules", "third_party")]
            for n in filenames:
                if n.endswith(".py"):
                    names.add(n[:-3])
            for d in dirnames:
                if os.path.isfile(os.path.join(dirpath, d, "__init__.py")):
                    names.add(d)
    return names


SHIPPED = _shipped_names()


def local_file_for(dotted, importer):
    """The repo file providing `dotted` for this importer, or None.

    Resolution order mirrors what Python does: the importer's own directory first (a script run
    as `python foo.py` has it on sys.path), then the import root it lives under.
    """
    rel = dotted.replace(".", os.sep)
    for d in (os.path.dirname(importer), root_of(importer) or HERE):
        for cand in (os.path.join(d, rel + ".py"), os.path.join(d, rel, "__init__.py")):
            if os.path.isfile(cand):
                return cand
    return None


def toplevel_imports(path):
    """Module-level imports only, as (dotted, top_level) pairs. See the module docstring."""
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="replace").read())
    except Exception:
        return []

    out = []

    def visit(body):
        for node in body:
            if isinstance(node, ast.Import):
                for a in node.names:
                    out.append((a.name, a.name.split(".")[0]))
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    out.append((node.module, node.module.split(".")[0]))
            elif isinstance(node, (ast.For, ast.While, ast.With)):
                visit(node.body)
            # ★ `if` IS NOT FOLLOWED, AND THE CALIBRATION IS WHY. The first version recursed
            #   into module-level `if` blocks and then FIRED ON THE KNOWN-GOOD DEVELOPMENT
            #   ENVIRONMENT, naming fused_bilagrid and lib_bilagrid -- which live inside
            #   simple_trainer.py's `if __name__ == "__main__":` block, two conditionals deep,
            #   behind a config flag that defaults to False. That block does not run when the
            #   module is imported, which is how this pipeline loads it. A conditional import
            #   is a soft dependency by construction, exactly like one inside `try:`.
            #   ⇒ The rule is now the one the three real defects all satisfy: an import the
            #     module runs UNCONDITIONALLY the moment it is imported.
            # ast.Try is not followed either, for the same reason.
    visit(tree.body)
    return out


def seed_files():
    files = []
    for t in TARGETS:
        p = os.path.join(HERE, t)
        if os.path.isfile(p):
            files.append(p)
        elif os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
                files += [os.path.join(root, n) for n in names if n.endswith(".py")]
        else:
            print(f"[warn] entry point not on disk, skipped: {t}", file=sys.stderr)
    return files


# ★ THE ONE GAP A STATIC WALK CANNOT CLOSE, FOUND 2026-12-04 THE SAME HOUR THIS SCRIPT WAS
#   WRITTEN. The walk above reports what OUR files import. It said `splines` was not needed --
#   correctly, nothing we ship imports it -- and generation then died on
#       nerfview/__init__.py -> render_panel.py -> import splines
#   i.e. a THIRD-PARTY package whose own metadata does not declare its own dependency, so pip
#   installed nerfview without splines and nothing noticed. No amount of scanning our source
#   can see that.
#   ⇒ So the dynamic entry points are also IMPORTED FOR REAL, in a subprocess, which is exactly
#     what the pipeline does to them. That is the test that cannot be fooled by bad metadata.
IMPORT_CHECKS = [
    # (file to exec, why it matters)
    ("third_party/object-gsplat/examples/simple_trainer.py",
     "the compositor and compute_centroids importlib-exec this to rebuild the splat Runner"),
]


def import_checks():
    """Actually execute each dynamic entry point's imports. Returns a list of failures."""
    import subprocess
    fails = []
    for rel, why in IMPORT_CHECKS:
        f = os.path.join(HERE, rel)
        if not os.path.isfile(f):
            continue
        code = (
            "import importlib.util, sys\n"
            f"sys.path.insert(0, {os.path.dirname(f)!r})\n"
            f"s = importlib.util.spec_from_file_location('_depcheck', {f!r})\n"
            "m = importlib.util.module_from_spec(s)\n"
            "s.loader.exec_module(m)\n"
        )
        r = subprocess.run([sys.executable, "-c", code],
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            last = [l for l in (r.stderr or "").strip().splitlines() if l.strip()]
            fails.append((rel, why, last[-1] if last else "exited %d" % r.returncode))
    return fails


def main():
    queue = seed_files()
    seen = set(queue)
    external = {}          # top-level name -> importing files

    while queue:
        f = queue.pop()
        for dotted, top in toplevel_imports(f):
            local = local_file_for(dotted, f)
            if local is not None:
                if local not in seen:
                    seen.add(local)
                    queue.append(local)
                continue
            if top in SHIPPED:
                # ours, reached through a runtime sys.path tweak; not a pip dependency
                continue
            external.setdefault(top, []).append(os.path.relpath(f, HERE))

    missing = []
    for m in sorted(external):
        if m in ISAAC_ONLY or m in sys.builtin_module_names:
            continue
        try:
            if importlib.util.find_spec(m) is not None:
                continue
        except (ImportError, ValueError):
            # A package whose parent fails to import still EXISTS; absence is what we test.
            continue
        missing.append(m)

    scanned = len(seen)
    rc = 0
    if missing:
        print(f"MISSING in {sys.prefix}  ({scanned} repo files walked):\n")
        for m in missing:
            print(f"  {m}")
            for u in sorted(set(external[m]))[:3]:
                print(f"      imported by {u}")
        print("\nAdd these to the core dependency line in tools/_install_impl.py.")
        rc = 1

    fails = import_checks()
    if fails:
        print(f"\nDYNAMIC ENTRY POINT WILL NOT IMPORT in {sys.prefix}:\n")
        for rel, why, err in fails:
            print(f"  {rel}")
            print(f"      {why}")
            print(f"      {err}")
        print("\nThis is what the pipeline does at runtime, so this is a hard failure. If the\n"
              "missing module is not imported by anything we ship, it is a dependency a\n"
              "third-party package failed to declare -- install it explicitly.")
        rc = 1

    if rc == 0:
        print(f"every third-party module the pipeline imports resolves in {sys.prefix}")
        print(f"  {scanned} repo files walked, {len(external)} distinct third-party modules")
        print(f"  {len(IMPORT_CHECKS)} dynamic entry point(s) imported successfully")
    return rc


if __name__ == "__main__":
    sys.exit(main())
