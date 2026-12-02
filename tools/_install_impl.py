#!/usr/bin/env python
"""Install MoMaSplat into the active conda environment.

    python install.py --check     what is missing, and why it matters
    python install.py             install it
    python install.py --il        the policy-learning environment instead

This does NOT install Isaac Sim or OmniGibson. Those own their install, it changes, and it is
the step that decides whether a machine can run this at all -- so BEHAVIOR-1K's own instructions
are the source of truth. Create the environment, let BEHAVIOR-1K install Isaac into it, then run
this.

Everything here is ordered so that a failure stops before the next step can confuse it, and
every step verifies itself. The checks are the point: most of what goes wrong in this stack
fails quietly and surfaces hours later somewhere unrelated. Each one below names the cause it
was written for.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root, not tools/
CONSTRAINTS = os.path.join(HERE, "env", "constraints.txt")
PIP = [sys.executable, "-m", "pip", "install", "-c", CONSTRAINTS]


DRY = False


def run(cmd, **kw):
    print("  $", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    if DRY:
        return subprocess.CompletedProcess(cmd, 0)
    return subprocess.run(cmd, shell=isinstance(cmd, str), **kw)


def ok(expr: str) -> bool:
    """True if `python -c expr` exits 0. Catches Exception, not ImportError -- a module that
    pulls in a broken native library raises OSError from dlopen, and a narrower guard misses
    it. That exact mistake took down the object stage here."""
    return subprocess.run([sys.executable, "-c", expr],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def quiet(cmd) -> bool:
    """Run a probe without echoing it -- a report should not read like an install log."""
    return subprocess.run(cmd, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def have(binary: str) -> bool:
    return shutil.which(binary) is not None


def find_conda() -> str | None:
    """Same order as bin/momasplat and momasplat/config.py, so all three agree.

    Looking only on PATH is not enough: an environment activated by a wrapper often has the
    env's bin on PATH but not conda's own, and then COLMAP is silently skipped.
    """
    for c in (os.environ.get("CONDA_EXE"), shutil.which("conda"),
              os.path.join(sys.prefix, "..", "..", "bin", "conda"),
              os.path.expanduser("~/miniconda3/bin/conda"),
              os.path.expanduser("~/miniforge3/bin/conda"),
              os.path.expanduser("~/anaconda3/bin/conda")):
        if c and os.path.exists(c):
            return os.path.realpath(c)
    return None


# ---------------------------------------------------------------------------------------------
# Each check is (label, test, why it matters when it fails).
# ---------------------------------------------------------------------------------------------
def checks(il: bool):
    if il:
        return [
            ("torch 2.7.0", "import torch; assert torch.__version__.startswith('2.7')",
             "the training repo is pinned to 2.7.0; generation is held at 2.6.0 by Isaac, "
             "which is why these are two environments"),
            ("imitation", "import imitation.scripts.train", "the trainer itself"),
            ("wandb >= 0.15", "import wandb; assert tuple(int(x) for x in "
                              "wandb.__version__.split('.')[:2]) >= (0, 15)",
             "requirements.txt pins 0.13.1, which this code no longer matches"),
        ]
    return [
        ("torch 2.6.0+cu124", "import torch; assert torch.__version__.startswith('2.6')",
         "gsplat and Isaac are compiled against it; a newer torch breaks both silently"),
        ("CUDA visible", "import torch; assert torch.cuda.is_available()",
         "generation needs a GPU"),
        ("omnigibson", "import omnigibson",
         "install BEHAVIOR-1K first -- see the Install page"),
        ("gsplat", "import gsplat", "scene and object splat training"),
        ("nerfbaselines", "import nerfbaselines", "drives the scene splat"),
        ("wildgaussians", "import wildgaussians", "the scene splat method"),
        ("COLMAP binary", None,  # handled separately: it is a binary, not a module
         "the scene reconstruction. When it cannot start, the stage logs the loader error only "
         "into scene_colmap/sparse.log and the failure surfaces three layers later as the splat "
         "trainer reporting a missing sparse/cameras.bin"),
        ("pycolmap (official)", "import pycolmap; assert hasattr(pycolmap, 'Reconstruction')",
         "the Sim(3) bridge and the object frame filter"),
        ("pycolmap_scene (pure python)",
         "import pycolmap_scene; assert hasattr(pycolmap_scene, 'SceneManager')",
         "gsplat's COLMAP loader, so object splat training and centroid computation. TWO "
         "different packages are both called pycolmap and this pipeline needs both; the "
         "pure-python one reports its version as 0.0.1 and is NOT a stub"),
        ("sam2", "import sam2", "mask tracking"),
        ("groundingdino", "import groundingdino", "open-vocabulary detection"),
        ("kornia", "import kornia", "the object bundle adjustment"),
        ("pyceres", "import pyceres", "the object bundle adjustment"),
        ("lightglue", "import lightglue",
         "imported by vggt/dependency/vggsfm_utils.py, so the object stage dies without it -- "
         "after the frame filter has already run"),
        ("SAM-2 / GroundingDINO weights", None,
         "the segmentation stage. They are not in any repository and nothing else fetches "
         "them, so without them the install looks complete and segmentation fails at runtime"),
        ("ffmpeg", None,
         "prep writes merged.mp4 and the scene stage REQUIRES it. A broken ffmpeg makes prep "
         "print an error and still exit 0, so this surfaces hours later as a missing file"),
    ]


# ---------------------------------------------------------------------------------------------
# third_party/ is submodules. A plain `git clone` leaves them empty, and the first symptom is a
# pip install failing on a path that exists but holds nothing -- which reads like a broken
# package rather than a missing checkout.
# ---------------------------------------------------------------------------------------------
NEEDED = ["pipeline-momasplat", "3dmoma-action-generation", "epic-fields-code", "Fastvggt",
          "object-gsplat", "sam2-momasplat", "wild-gaussians", "BEHAVIOR-1K", "Grounded-SAM-2",
          "curobo_src", "fused-ssim"]
# Only the policy-learning environment needs this one, so it is not in the gate above.
NEEDED_IL = ["imitation"]


def check_submodules() -> list:
    missing = []
    for name in NEEDED:
        d = os.path.join(HERE, "third_party", name)
        if not os.path.isdir(d) or not os.listdir(d):
            missing.append(name)
    return missing


def require_submodules() -> None:
    missing = check_submodules()
    if not missing:
        return
    print("\ninstall.py: third_party/ is empty for:\n")
    for m in missing:
        print(f"    third_party/{m}")
    print("\n  These are git submodules and a plain clone does not fetch them:\n"
          "      git submodule update --init --recursive\n"
          "  or clone with --recurse-submodules next time.\n")
    sys.exit(1)


def apply_upstream_patches() -> None:
    """Re-apply our changes to repositories we do not own.

    Most third_party repos are pinned at OUR commits, so their changes travel with the
    submodule. BEHAVIOR-1K is upstream and cannot be pushed to, so its one change is carried as
    a patch and has to be applied after checkout. An already-patched tree is left alone.
    """
    for name in ("BEHAVIOR-1K",):
        patch = os.path.join(HERE, "patches", f"{name}.patch")
        repo = os.path.join(HERE, "third_party", name)
        if not (os.path.isfile(patch) and os.path.isdir(repo)):
            continue
        applied = subprocess.run(["git", "apply", "--check", "--reverse", patch], cwd=repo,
                                 stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL).returncode == 0
        if applied:
            print(f"  {name}: already patched")
            continue
        r = run(["git", "apply", patch], cwd=repo)
        if DRY:
            continue
        if r.returncode == 0:
            print(f"  {name}: patch applied")
        else:
            print(f"  ! {name}: patch did NOT apply. The pipeline may still run; see "
                  f"patches/{name}.patch and docs on modifications.")


def fetch_checkpoints(skip: bool) -> None:
    """Download the SAM-2 and GroundingDINO weights.

    These are not in any repository -- they are hundreds of megabytes each -- and nothing else
    fetches them. Without them the install completes and then SEGMENTATION fails at runtime,
    which is a long way from here. About 2.5 GB in total.
    """
    jobs = [
        (os.path.join(HERE, "third_party", "sam2-momasplat", "checkpoints"), "*.pt", "SAM-2"),
        (os.path.join(HERE, "third_party", "Grounded-SAM-2", "gdino_checkpoints"), "*.pth",
         "GroundingDINO"),
    ]
    import glob as _glob
    for d, pat, label in jobs:
        sh = os.path.join(d, "download_ckpts.sh")
        if not os.path.isfile(sh):
            print(f"  ! {label}: no download script at {sh}")
            continue
        have_any = [f for f in _glob.glob(os.path.join(d, pat))
                    if os.path.getsize(f) > 10 * 1024 * 1024]
        if have_any:
            print(f"  {label}: already downloaded ({len(have_any)} file(s))")
            continue
        if skip:
            print(f"  {label}: SKIPPED -- run `bash {sh}` before the segmentation stage")
            continue
        print(f"  {label}: downloading (this is the slow part)")
        run(["bash", sh], cwd=d)

    # Grounded-SAM-2 loads SAM-2's weights from its own checkpoints/ directory, so link rather
    # than download the same file twice.
    link_dir = os.path.join(HERE, "third_party", "Grounded-SAM-2", "checkpoints")
    src = os.path.join(HERE, "third_party", "sam2-momasplat", "checkpoints",
                       "sam2.1_hiera_large.pt")
    if os.path.isdir(link_dir) and os.path.isfile(src):
        dst = os.path.join(link_dir, "sam2.1_hiera_large.pt")
        if not os.path.exists(dst):
            print(f"  link {dst} -> {src}")
            if not DRY:
                os.symlink(src, dst)


def report(il: bool) -> int:
    print(f"\nMoMaSplat install check  ({sys.executable})\n")
    bad = []
    missing_sub = check_submodules()
    if missing_sub:
        print(f"  [MISSING] third_party/ ({len(missing_sub)} submodules not checked out)")
        bad.append(("third_party submodules",
                    "run `git submodule update --init --recursive`; a plain clone does not "
                    "fetch them, and every install step below reads from third_party/"))
    for label, test, why in checks(il):
        if label == "COLMAP binary":
            good = have("colmap") and quiet(["colmap", "-h"])
        elif label.startswith("SAM-2 /"):
            import glob as _g
            good = bool([f for f in
                         _g.glob(os.path.join(HERE, "third_party", "sam2-momasplat",
                                              "checkpoints", "*.pt"))
                         if os.path.getsize(f) > 10 * 1024 * 1024])
        elif label == "ffmpeg":
            good = have("ffmpeg") and quiet(["ffmpeg", "-version"])
        else:
            good = ok(test)
        print(f"  [{'ok' if good else 'MISSING'}] {label}")
        if not good:
            bad.append((label, why))
    if not bad:
        print("\nEverything the pipeline imports is present.\n")
        return 0
    print(f"\n{len(bad)} missing:\n")
    for label, why in bad:
        print(f"  {label}\n      {why}\n")
    print("Run `python install.py` to install, or see the Install page for the manual steps.\n")
    return 1


def vendor_pycolmap_scene() -> None:
    """Put the PURE-PYTHON pycolmap beside the official one as `pycolmap_scene`.

    Both packages claim the import name `pycolmap` and this pipeline needs both: the compiled
    bindings for Reconstruction/Image/Camera, and the pure-python one for SceneManager. The two
    SceneManager call sites try `pycolmap` first and fall back to `pycolmap_scene`.
    """
    if ok("import pycolmap_scene; assert hasattr(pycolmap_scene, 'SceneManager')"):
        print("  pycolmap_scene already present")
        return
    import site
    target = os.path.join(site.getsitepackages()[0], "pycolmap_scene")
    with tempfile.TemporaryDirectory() as tmp:
        r = run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", tmp,
                 "pycolmap==0.0.1"])
        src = os.path.join(tmp, "pycolmap")
        if r.returncode != 0 or not os.path.isdir(src):
            sys.exit("install.py: could not fetch the pure-python pycolmap (0.0.1).\n"
                     "  It provides SceneManager, which gsplat's COLMAP loader needs.\n"
                     "  Install it by hand into site-packages as `pycolmap_scene/`.")
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(src, target)
    print(f"  vendored -> {target}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report what is missing and stop")
    ap.add_argument("--dry-run", action="store_true", dest="dry_run",
                    help="print every command without running any of them")
    ap.add_argument("--no-checkpoints", action="store_true", dest="no_checkpoints",
                    help="do not download the SAM-2 / GroundingDINO weights (~2.5 GB)")
    ap.add_argument("--il", action="store_true",
                    help="the policy-learning environment (momasplat_il) instead")
    a = ap.parse_args()
    global DRY
    DRY = a.dry_run
    if DRY:
        print("\n-- dry run: nothing below is executed --")

    if a.check:
        return report(a.il)

    if a.il:
        d = os.path.join(HERE, "third_party", "imitation")
        if not (os.path.isdir(d) and os.listdir(d)):
            sys.exit("install.py: third_party/imitation is empty.\n"
                     "      git submodule update --init third_party/imitation")
        print("\n== policy learning ==")
        # PIP[:3] is [python, -m, pip] WITHOUT the -c constraints file: the policy-learning
        # environment pins torch 2.7.0, while the generation constraint holds 2.6.0+cu124 for
        # Isaac. Applying the generation constraint here would fight the training repo's pin.
        run(PIP[:3] + ["install", "-e", os.path.join(HERE, "third_party", "imitation")])
        print("\nNote: install the PATCHED third_party/imitation, never the GitHub URL -- "
              "pip freeze emits the upstream URL, and following it discards four modified "
              "files, one of which stops the trainer after its second optimisation step.\n")
        return report(True)

    require_submodules()

    if not os.path.isfile(CONSTRAINTS):
        sys.exit(f"install.py: {CONSTRAINTS} is missing; it pins torch for every step below.")

    # Isaac and torch are the precondition for everything else, and installing on top of a
    # wrong torch wastes the whole run.
    if not ok("import torch; assert torch.__version__.startswith('2.6')"):
        sys.exit("install.py: torch 2.6.0+cu124 is not installed in this environment.\n"
                 "  Install BEHAVIOR-1K / Isaac Sim first; it owns that pin. See the Install "
                 "page.\n  Everything below is constrained to it, so installing now would "
                 "build against the wrong torch.")

    print("\n== third-party patches ==")
    apply_upstream_patches()

    print("\n== splatting and scene reconstruction ==")
    run(PIP + ["gsplat", "nerfbaselines"])
    # --no-deps: these two are used from our patched checkouts, and their own pins would move torch.
    # Its CUDA submodules need our added #include <cstdint> / <float.h>; without them the
    # rasteriser does not compile against a current toolchain. Those are in the pinned commit.
    run(PIP + ["--no-deps", "-e", os.path.join(HERE, "third_party", "wild-gaussians")])
    run(PIP + ["--no-deps", "-e", os.path.join(HERE, "third_party", "fused-ssim")])

    print("\n== COLMAP ==")
    conda = find_conda()
    if conda:
        # libfaiss and libopenimageio are NOT pulled in automatically, and without them the
        # binary does not start at all. libopenimageio is pinned to the 3.1 series, not an exact
        # patch: 3.1.15 wants ffmpeg >= 9, which conflicts with this environment.
        # -p sys.prefix, NOT a bare `conda install`: without it these land in whatever
        # environment happens to be ACTIVE, which is usually base, while the pip half above
        # went into the environment that owns this interpreter. The two halves would then be
        # in different environments and COLMAP would not be importable where it is needed.
        run([conda, "install", "-y", "-p", sys.prefix, "-c", "conda-forge",
             "colmap=4.0.4=cpu_h19de2b4_2", "libfaiss=1.10.0", "libopenimageio=3.1"])
    else:
        print("  ! conda not found. Install the COLMAP binary yourself -- it is needed as a\n"
              "    binary AND as pycolmap, in the SAME environment, and the binary will not\n"
              "    start without libfaiss and libopenimageio.")
    run(PIP + ["pycolmap==3.10.0"])
    vendor_pycolmap_scene()

    print("\n== segmentation ==")
    run(PIP + ["transformers==4.57.6", "tokenizers==0.22.2", "timm==1.0.28",
               "supervision==0.29.1", "pycocotools==2.0.11", "iopath==0.1.10",
               "addict==2.4.0", "yapf==0.43.0"])
    run(PIP + ["--no-deps", "-e", os.path.join(HERE, "third_party", "sam2-momasplat")])
    # --no-build-isolation is required, not a preference: GroundingDINO's setup.py shells out to
    # `pip install torch`, which under isolation is a fresh resolve that the constraint blocks,
    # and the error then points at the constraint rather than the cause.
    run([sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e",
         os.path.join(HERE, "third_party", "Grounded-SAM-2", "grounding_dino")])

    print("\n== object reconstruction ==")
    run(PIP + ["kornia==0.8.2", "kornia_rs==0.1.14", "pyceres==2.6"])
    run(PIP + ["lightglue @ git+https://github.com/jytime/LightGlue.git"
               "@2f23ca2ea9638cecad7f7220795210fc6b8353c3"])

    print("\n== video ==")
    if not (have("ffmpeg") and quiet(["ffmpeg", "-version"])):
        print("  ffmpeg will not start. The usual cause on an older system is libsystemd0 261, "
              "which needs GLIBC 2.32+; ffmpeg links it through pulseaudio. Downgrading is "
              "targeted and safe -- it is a leaf library:")
        c2 = find_conda()
        if c2:
            run([c2, "install", "-y", "-p", sys.prefix, "-c", "conda-forge",
                 "libsystemd0=257.13"])

    print("\n== model checkpoints ==")
    fetch_checkpoints(a.no_checkpoints)

    print("\n== checking ==")
    return report(False)


if __name__ == "__main__":
    raise SystemExit(main())
