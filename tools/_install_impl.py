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
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root, not tools/
CONSTRAINTS = os.path.join(HERE, "env", "constraints.txt")

# The CUDA minor every conda CUDA package is held to. It must match the torch pin in
# env/constraints.txt (2.6.0+cu124), and EVERY component must be pinned to it: a partial
# pin lets conda mix minors that each work alone and then disagree about where headers
# live, which is how a clean install died on a missing <nv/target> that was installed.
CUDA_SERIES = "12.4"

# THE TWO THINGS report() CHECKS THAT install.py DOES NOT INSTALL, so they must not decide its
# exit code. Measured 2026-12-02: a clean install that completed every step and passed all 19
# other checks still ended in `exit 1`, because the build host had no GPU visible and Isaac is
# installed separately exactly as the docs instruct. A successful install that reports failure
# is worse than no exit code at all -- anything scripting it reads 1 and stops.
# `--check` is a DIFFERENT question ("can I run the pipeline"), and there both still count.
NOT_OURS = {
    "CUDA visible": "a property of the machine, not something to install",
    "omnigibson": "BEHAVIOR-1K's own setup.sh installs it; see the line below",
}
PIP = [sys.executable, "-m", "pip", "install", "-c", CONSTRAINTS]


DRY = False
REBUILD = False


def run(cmd, must=True, **kw):
    """Run a step. `must=True` (the default) STOPS on failure.

    The ordering here is the point -- each step's failure is legible only before the next one
    runs. Nothing used to enforce it: a failed gsplat build was followed by every later step
    and then a report listing six things as missing, with the one real error 200 lines up.
    """
    print("  $", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    if DRY:
        return subprocess.CompletedProcess(cmd, 0)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), **kw)
    if must and r.returncode != 0:
        sys.exit("\ninstall.py: the command above failed (exit %d), so it stopped here.\n"
                 "  Nothing after this step would have fixed it, and its own error message is\n"
                 "  the one to read -- scroll up to just above this line.\n"
                 "  Fix it and run `python install.py` again; the steps that already succeeded\n"
                 "  are skipped or are cheap to repeat." % r.returncode)
    return r


def ok(expr: str) -> bool:
    """True if `python -c expr` exits 0. Catches Exception, not ImportError -- a module that
    pulls in a broken native library raises OSError from dlopen, and a narrower guard misses
    it. That exact mistake took down the object stage here."""
    return subprocess.run([sys.executable, "-c", expr],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def built(module: str, label: str) -> bool:
    """True if `module` already imports, meaning its CUDA extension is built.

    ★ THE FOUR CUDA BUILDS ARE THE ONLY EXPENSIVE STEPS HERE -- minutes each, and nothing
      caches them, so an `-e` reinstall recompiles from scratch. install.py stops at the first
      failure and tells you to run it again, promising the earlier steps are "skipped or cheap
      to repeat"; for these four that was simply false, and a reader who hit the fourth failure
      paid for the first three compiles every attempt. Measured 2026-12-02 while fixing three
      clean-install defects in a row: each retry spent ~5 min rebuilding fused-ssim first.

    `import torch` comes first because these extensions link libc10 and a bare
    `import simple_knn._C` fails on the shared library without it.
    """
    if REBUILD or DRY:
        return False
    if not ok("import torch; import %s" % module):
        return False
    print("  %s: already built -- skipping (--rebuild forces it)" % label)
    return True


def quiet(cmd) -> bool:
    """Run a probe without echoing it -- a report should not read like an install log."""
    return subprocess.run(cmd, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def have(binary: str) -> str | None:
    """Full path to `binary`, searching the INTERPRETER'S OWN environment first.

    PATH alone is not enough and the difference is not academic: `python install.py` run with
    an env's interpreter WITHOUT activating the env has the env's packages but not its bin/ on
    PATH, so colmap and ffmpeg both read as missing when they are installed and fine. Two false
    MISSINGs in a report whose whole job is to be believed.
    """
    local = os.path.join(os.path.dirname(sys.executable), binary)
    if os.path.isfile(local) and os.access(local, os.X_OK):
        return local
    return shutil.which(binary)


def find_conda() -> str | None:
    """Same order as bin/momasplat and momasplat/config.py, so all three agree.

    Looking only on PATH is not enough: an environment activated by a wrapper often has the
    env's bin on PATH but not conda's own, and then COLMAP is silently skipped.
    """
    for c in (os.environ.get("CONDA_EXE"), shutil.which("conda"),
              os.path.join(sys.prefix, "..", "..", "bin", "conda"),
              os.path.expanduser("~/miniconda3/bin/conda"),
              os.path.expanduser("~/miniforge3/bin/conda"),
              os.path.expanduser("~/anaconda3/bin/conda"),
              _conda_root_from_registry()):
        if c and os.path.exists(c):
            return os.path.realpath(c)
    return None


def _conda_root_from_registry():
    """`~/.conda/environments.txt` -- conda's own list of envs, by full path.

    The hardcoded candidates above all assume conda is on PATH or in $HOME. On a shared
    machine with an NFS home quota it is usually neither; this file is written by conda
    wherever it was installed, so it is the one portable way to find it.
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


# ---------------------------------------------------------------------------------------------
# Each check is (label, test, why it matters when it fails).
# ---------------------------------------------------------------------------------------------
def checks(il: bool):
    if il:
        return [
            ("pip", "import pip",
             "a fresh `conda create ... python=3.10 -c conda-forge` installs python ALONE. "
             "Everything is installed with `python -m pip`, and BEHAVIOR-1K's setup.sh calls a "
             "bare `pip` that falls through to another environment's:  "
             "conda install -c conda-forge pip setuptools -y"),
            ("torch 2.7.0", "import torch; assert torch.__version__.startswith('2.7')",
             "the training repo is pinned to 2.7.0; generation is held at 2.6.0 by Isaac, "
             "which is why these are two environments"),
            ("imitation", "import imitation.scripts.train", "the trainer itself"),
            ("wandb >= 0.15", "import wandb; assert tuple(int(x) for x in "
                              "wandb.__version__.split('.')[:2]) >= (0, 15)",
             "requirements.txt pins 0.13.1, which this code no longer matches"),
        ]
    return [
        ("pip", "import pip",
         "a fresh `conda create ... python=3.10 -c conda-forge` installs python ALONE. "
         "Everything is installed with `python -m pip`, and BEHAVIOR-1K's setup.sh calls a "
         "bare `pip` that falls through to another environment's:  "
         "conda install -c conda-forge pip setuptools -y"),
        ("torch 2.6.0+cu124", "import torch; assert torch.__version__.startswith('2.6')",
         "gsplat and Isaac are compiled against it; a newer torch breaks both silently"),
        ("CUDA visible", "import torch; assert torch.cuda.is_available()",
         "generation needs a GPU"),
        ("CUDA toolkit (nvcc)", None,   # a binary, like COLMAP -- handled separately
         "four pip steps are torch CUDA extensions (fused-ssim, the WildGaussians rasteriser, "
         "simple_knn, curobo) and each dies with `CUDA_HOME is not set` without it. "
         "install.py installs cuda-nvcc=12.4 + cuda-cudart-dev=12.4 from the nvidia channel"),
        ("omnigibson", "import omnigibson",
         "install BEHAVIOR-1K first:  cd third_party/BEHAVIOR-1K && "
         "./setup.sh --omnigibson --bddl --dataset --cuda-version 12.4  "
         "(--bddl is required by --omnigibson; --dataset fetches the Tiago assets)"),
        ("gsplat", "import gsplat", "scene and object splat training"),
        ("nerfbaselines", "import nerfbaselines", "drives the scene splat"),
        ("wildgaussians", "import wildgaussians", "the scene splat method"),
        # `import torch` first on purpose: these are torch extensions and importing one
        # without torch fails on libc10.so, which reads as a broken build rather than as a
        # missing import order.
        ("diff_gaussian_rasterization",
         "import torch, diff_gaussian_rasterization; diff_gaussian_rasterization._C",
         "the WildGaussians rasteriser. wild-gaussians is installed --no-deps, so this CUDA "
         "submodule is a separate install step and the scene splat cannot train without it"),
        ("simple_knn", "import torch, simple_knn._C",
         "wildgaussians/method.py imports distCUDA2 from it at module level, so the scene "
         "splat fails before training starts"),
        ("curobo", "import torch; from curobo.types.base import TensorDeviceType",
         "the inverse kinematics that places the robot at the novel base pose. third_party/"
         "curobo_src is cloned and has to be installed from it"),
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
        ("model weights (SAM-2, GroundingDINO, VGGT tracker)", None,
         "the segmentation stage and the object stage. None of them is in any repository -- "
         "the VGGT tracker alone is 4.7 GB -- and nothing else fetches them, so without them "
         "the install looks complete and a stage fails at runtime, hours in"),
        ("pipeline imports", None,
         "the pipeline's own entry points. This is the check that catches a LAYOUT problem "
         "rather than a missing package -- a repo that is present but not where a stage looks "
         "for it, which is how the submodule conversion broke generation once"),
        # ★ ADDED 2026-12-04 BECAUSE "pipeline imports" SAID [ok] IN AN ENVIRONMENT THAT COULD
        #   NOT RUN GENERATION. The compositor and compute_centroids rebuild the splat Runner by
        #   importlib-exec'ing object-gsplat/examples/simple_trainer.py, whose path is built at
        #   RUNTIME -- so no import of ours mentions it and nothing above exercises it. It died
        #   on tyro, then on splines, each time after the sampler had already started.
        #   `splines` is the instructive one: nothing WE ship imports it, nerfview does, and
        #   nerfview's own packaging fails to declare it, so pip reported success.
        #   ⇒ The only honest test of a dynamic entry point is to import it. tools/
        #     check_missing_deps.py does the same thing more thoroughly for a maintainer.
        ("object splat loader", None,
         "the compositor and compute_centroids importlib-exec object-gsplat's simple_trainer.py "
         "to rebuild the splat Runner, so EVERY generation run executes its module-level "
         "imports. A package missing here surfaces minutes into a run, after the sampler"),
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

# The pure-python pycolmap that provides SceneManager. A git URL, pinned: it is not on PyPI
# under any version, and every `pycolmap` release that IS on PyPI is the compiled binding.
PYCOLMAP_SCENE_SRC = ("pycolmap @ git+https://github.com/rmbrualla/pycolmap"
                      "@cc7ea4b7301720ac29287dbe450952511b32125e")


# The segmentation stages open these by NAME, from these directories -- grounded_sam2 runs with
# third_party/Grounded-SAM-2 as its working directory and resolves `checkpoints/...` and
# `gdino_checkpoints/...` there; SAM-2 tracking reads its own repo's checkpoints/. The check used
# to glob only the SAM-2 directory, so it passed with GroundingDINO's weights absent and with
# Grounded-SAM-2's copy of the SAM-2 weights not linked -- the two files the stage needs most.
WEIGHTS = [
    os.path.join(HERE, "third_party", "sam2-momasplat", "checkpoints",
                 "sam2.1_hiera_large.pt"),
    os.path.join(HERE, "third_party", "Grounded-SAM-2", "checkpoints",
                 "sam2.1_hiera_large.pt"),
    os.path.join(HERE, "third_party", "Grounded-SAM-2", "gdino_checkpoints",
                 "groundingdino_swint_ogc.pth"),
    # ★★★★★ THE OBJECT STAGE'S TRACKER, AND NOTHING FETCHED IT UNTIL 2026-12-03. Fastvggt's
    #   eval/eval_custom_colmap.py runs with third_party/Fastvggt as its cwd and loads
    #   `ckpt/model_tracker_fixed_e20.pt` by RELATIVE path. It is 4.7 GB, so it is in no
    #   repository -- and it was present only in a SIBLING checkout outside the release, which
    #   is why every object reconstruction here worked and no reader could run one at all.
    #   Found by running `--step object` from a clone: FileNotFoundError, after filter_frames
    #   had already selected its frames.
    os.path.join(HERE, "third_party", "Fastvggt", "ckpt", "model_tracker_fixed_e20.pt"),
]

# Fastvggt's own README names this URL, and an unauthenticated range request answers 206 with
# x-linked-size 5026885758 -- the exact size of the copy this pipeline has been using.
VGGT_TRACKER_URL = ("https://huggingface.co/facebook/VGGT_tracker_fixed/resolve/main/"
                    "model_tracker_fixed_e20.pt")


def _big(path, mb=10) -> bool:
    """Is this a real file of at least `mb`? Never raises: a DANGLING SYMLINK is a file to
    glob and not a file to stat, and os.path.getsize then raises FileNotFoundError from the
    middle of the report."""
    try:
        return os.path.getsize(path) > mb * 1024 * 1024
    except OSError:
        return False


def pipeline_imports_ok():
    """Import the pipeline's own entry points, in a subprocess, in their own directories.

    This is the one check that sees a LAYOUT error. Every stage is a script in a third_party
    repo that reaches for its siblings, and a repo that is present but not where the stage
    looks for it fails at import -- which no package check can detect.
    """
    repo = os.path.join(HERE, "third_party", "pipeline-momasplat")
    mods = ["render_cam_delta_nvs", "run_scene_gsplat_with_gsam", "run_object_gsplat",
            "run_segmentation_parallel"]
    code = ("import sys; sys.path.insert(0, %r); import importlib\n"
            "for m in %r:\n"
            "    importlib.import_module(m)\n" % (repo, mods))
    r = subprocess.run([sys.executable, "-c", code], cwd=repo,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if r.returncode == 0:
        return True, ""
    tail = (r.stderr or b"").decode("utf-8", "replace").strip().splitlines()
    return False, (tail[-1] if tail else "import failed with no message")


def check_submodules(il: bool = False) -> list:
    missing = []
    for name in (NEEDED_IL if il else NEEDED):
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


def ensure_numpy1() -> None:
    """Hold numpy below 2, with conda when conda owns it.

    ★★★ THE PIP PIN ABOVE IS NOT ENOUGH AND BOTH TOOLS SAY IT IS. In a conda environment conda
        may own numpy (it arrives transitively -- here through the COLMAP/openimageio stack).
        pip then installs 1.26.4 OVER conda's 2.2.6, reports success, and leaves BOTH
        numpy-1.26.4.dist-info and numpy-2.2.6.dist-info in site-packages while `import numpy`
        still answers 2.2.6. A later `pip install "numpy<2"` then says

            Requirement already satisfied: numpy<2 ... (1.26.4)

        about a numpy that is not the one importing. Measured 2026-12-02.

    ★ AND THIS CANNOT LIVE IN THE COLMAP STEP, which is where the pin was first put: that step
      skips when COLMAP already works, so any environment that already had COLMAP would never
      get the pin. A pin must not be a side effect of another step.

    ★ IT CHECKS THE VERSION THAT IMPORTS, not the one pip or the constraints file claims --
      which is the only check that would have caught this.
    """
    import glob as _glob
    if DRY:
        print("  numpy: would hold below 2 (conda as well as pip, if conda owns it)")
        return
    out = subprocess.run([sys.executable, "-c", "import numpy; print(numpy.__version__)"],
                         capture_output=True, text=True)
    v = (out.stdout or "").strip()
    if not v:
        return                                   # no numpy yet; the pip line above installs it
    if not v.startswith("2"):
        print(f"  numpy {v} -- below 2, as the pure-python pycolmap needs")
        return
    owned = _glob.glob(os.path.join(sys.prefix, "conda-meta", "numpy-2*.json"))
    conda = find_conda()
    if owned and conda:
        print(f"  numpy {v} is CONDA-owned, so the pip pin was metadata only -- pinning with conda")
        run([conda, "install", "-y", "-p", sys.prefix, "-c", "conda-forge", "numpy<2"])
    elif conda:
        print(f"  ! numpy {v} imports and is not conda-owned. numpy 2 breaks the pure-python\n"
              "    pycolmap (scene_manager.py raises OverflowError on uint64), which object\n"
              "    splat training imports. Install numpy<2 by hand.")
        return
    out = subprocess.run([sys.executable, "-c", "import numpy; print(numpy.__version__)"],
                         capture_output=True, text=True)
    v2 = (out.stdout or "").strip()
    print(f"  numpy now {v2}" + ("" if not v2.startswith("2") else
          "  ★ STILL 2.x -- object splat training will fail; see docs/troubleshooting.md"))


def ensure_cuda_toolkit() -> str:
    """Make `nvcc` available and return the CUDA root, installing it if it is absent.

    ★★★ FOUR OF THE PIP INSTALLS BELOW ARE torch CUDAExtension BUILDS -- fused-ssim,
        diff-gaussian-rasterization, simple-knn and curobo -- AND EVERY ONE OF THEM DIES WITH

            OSError: CUDA_HOME environment variable is not set.

        without a CUDA toolkit. Measured 2026-12-02 on a genuinely clean environment: it got as
        far as fused-ssim and stopped. Nothing installed nvcc and nothing documented it.
        BEHAVIOR-1K's setup.sh does NOT -- its `--cuda-version` only picks the torch wheel
        index (setup.sh:35) -- and this box has no /usr/local/cuda at all. The environment that
        works got `cuda-nvcc 12.4.131` and `cuda-cudart-dev 12.4.127` installed into it by
        hand, months ago, which is exactly the kind of step that never reaches a release.

    ★ AND RESOLVING IT IS NOT THE SAME AS HAVING IT. torch's own _find_cuda_home() reads
      CUDA_HOME/CUDA_PATH, then `which nvcc`, then /usr/local/cuda -- so an env whose bin/nvcc
      exists still reports CUDA_HOME=None when install.py is run with the env's interpreter
      WITHOUT activating the env. Same trap as have(). We therefore export it ourselves.
    """
    root = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if root and os.path.isfile(os.path.join(root, "bin", "nvcc")):
        print(f"  CUDA_HOME already set: {root}")
        return root
    nvcc = have("nvcc") or ("/usr/local/cuda/bin/nvcc"
                            if os.path.isfile("/usr/local/cuda/bin/nvcc") else None)
    if not nvcc:
        conda = find_conda()
        if not conda:
            sys.exit("install.py: no CUDA toolkit (nvcc) and no conda to install one with.\n"
                     "  The splat rasterisers and curobo are CUDA extensions and cannot build\n"
                     "  without it. Install CUDA 12.4 and set CUDA_HOME, then run this again.")
        print("  no nvcc anywhere -- installing the 12.4 toolkit to match the torch cu124 pin")
        # ★ cuda-cccl MUST BE PINNED TOO, and leaving it out cost a whole build. Measured
        #   2026-12-02: with only cuda-nvcc and cuda-cudart-dev pinned, conda resolved
        #   cuda-cccl 12.9, which installs its headers ONLY under
        #   $PREFIX/targets/x86_64-linux/include -- while cuda-cccl 12.4 (what the working
        #   environment has) also puts them in $PREFIX/include, where nvcc looks. The 12.4
        #   cuda_fp16.h then does `#include <nv/target>` and the build dies with
        #       cuda_fp16.h:4100:10: fatal error: nv/target: No such file or directory
        #   on a machine where that header IS installed, three directories away. Pin all three
        #   to the same minor or they do not agree about where headers live.
        # ★★★ AND `cuda-cudart` ITSELF MUST BE PINNED, NOT JUST `cuda-cudart-dev`. The list
        #   above used to omit it and the install died one package short. MEASURED 2026-12-04
        #   on a genuinely fresh env built from a clone:
        #       cuda-cudart-dev  12.4.127   installs lib/libcudart.so -> libcudart.so.12.4.127
        #       cuda-cudart      12.9.79    FLOATED (pulled in by cuda-version 12.9)
        #   -- so the dev package's `.so` symlink points at a 12.4 file that the 12.9 runtime
        #   never provides. The symlink DANGLES, and every CUDAExtension build dies at the LINK
        #   step with
        #       compiler_compat/ld: cannot find -lcudart: No such file or directory
        #   while `find` happily shows three libcudart files in the env. Pinning this one line
        #   takes fused-ssim from "failed-wheel-build-for-install" to "Successfully built".
        #   ⇒ SAME LESSON AS cuda-cccl ABOVE, one package further: pin the WHOLE set to one
        #     minor. A `-dev` package is only as good as the runtime it points at.
        run([conda, "install", "-p", sys.prefix, "-c", "nvidia", "-y"]
            + ["cuda-nvcc=" + CUDA_SERIES, "cuda-cudart-dev=" + CUDA_SERIES,
               "cuda-cudart=" + CUDA_SERIES, "cuda-cccl=" + CUDA_SERIES])
        nvcc = have("nvcc")
        if not nvcc and not DRY:
            sys.exit("install.py: installed cuda-nvcc and still cannot find nvcc under\n"
                     "  %s\n  Set CUDA_HOME by hand and run this again." % sys.prefix)
    root = os.path.dirname(os.path.dirname(nvcc)) if nvcc else sys.prefix
    os.environ["CUDA_HOME"] = root
    os.environ["PATH"] = os.path.join(root, "bin") + os.pathsep + os.environ.get("PATH", "")

    # ★★ EVERY CUDA HEADER THESE BUILDS NEED IS ALREADY ON DISK AND NONE OF IT IS ON THE
    #    INCLUDE PATH. Two separate layouts, two separate clean-install failures:
    #
    #      <nv/target>    conda's cuda-cccl puts it under targets/<arch>/include, and only
    #                     some versions also expose it in include/, which is where nvcc looks.
    #      <cusparse.h>   torch's own include/ATen/cuda/CUDAContextLight.h includes it, and it
    #                     ships in torch's nvidia-cusparse-cu12 wheel under
    #                     site-packages/nvidia/cusparse/include -- a directory no compiler
    #                     searches. GroundingDINO died on exactly this.
    #
    #    Both are fixed by putting the directories on CPATH, which nvcc and gcc both honour.
    #    The pip nvidia-* headers are PREFERABLE to conda's libcusparse-dev and friends: they
    #    are the ones torch was built against, so they cannot disagree with it -- and this
    #    environment's conda libcusparse is 12.8 against a torch that wants 12.4.
    inc_dirs = []
    # ★★★★★ $CUDA_HOME/include FIRST, AND IT WAS MISSING -- WHICH BROKE A REAL BUILD.
    #   Measured 2026-12-03 on an environment with Isaac in it: cuda-cccl 12.4 ships in more
    #   than one VARIANT and only some populate `targets/<arch>/include`. The clean test env
    #   had that directory, the Isaac env did not -- same package, same version -- so looking
    #   only there left NO toolkit include path at all, the pip nvidia dirs below were the only
    #   ones on CPATH, and groundingdino compiled against Isaac's leftover CUDA 13 headers and
    #   died with "Error compiling objects for extension". BOTH envs have `include/nv/target`
    #   and `include/cuda_fp16.h`, so this is the reliable path and `targets/` is the supplement.
    d = os.path.join(root, "include")
    if os.path.isdir(d):
        inc_dirs.append(d)
    for arch in ("x86_64-linux", "sbsa-linux", "aarch64-linux"):
        d = os.path.join(root, "targets", arch, "include")
        if os.path.isdir(d):
            inc_dirs.append(d)
            break
    # ★ AND SKIP WHEELS BUILT FOR A DIFFERENT CUDA MAJOR. An environment that has had Isaac
    #   installed carries `nvidia/cu13/include` (CUDA 13, from isaacsim's dependencies) beside
    #   the `nvidia/<lib>/include` dirs torch's cu124 wheels provide. Sorted, `cu13` comes
    #   FIRST, so its cusparse.h and friends shadowed the matching ones and the build mixed
    #   CUDA 13 headers with nvcc 12.4. env/constraints.txt says which major is wanted, so read
    #   it instead of guessing.
    want = ""
    try:
        for line in open(CONSTRAINTS, encoding="utf-8"):
            if line.startswith("torch=="):
                cu = line.strip().split("+cu")[-1]
                if cu.isdigit():
                    want = "cu" + cu[:2]
                break
    except Exception:
        pass
    try:
        import sysconfig
        nvidia = os.path.join(sysconfig.get_paths()["purelib"], "nvidia")
        if os.path.isdir(nvidia):
            found = sorted(d for d in
                           (os.path.join(nvidia, n, "include") for n in os.listdir(nvidia))
                           if os.path.isdir(d))
            if want:
                other = [d for d in found if re.search(r"/cu\d+/", d)
                         and ("/%s/" % want) not in d]
                if other:
                    print("  skipping %d nvidia include dir(s) built for another CUDA major "
                          "(the pin is %s): %s"
                          % (len(other), want, ", ".join(
                              os.path.basename(os.path.dirname(d)) for d in other)))
                found = [d for d in found if d not in other]
            inc_dirs += found
    except Exception:
        pass
    added = [d for d in inc_dirs if d not in os.environ.get("CPATH", "").split(os.pathsep)]
    if added:
        cpath = os.environ.get("CPATH", "")
        os.environ["CPATH"] = os.pathsep.join(added) + (os.pathsep + cpath if cpath else "")
        print("  CPATH += %d CUDA include dir(s): %s%s"
              % (len(added), os.path.basename(os.path.dirname(added[0])),
                 ", +%d more" % (len(added) - 1) if len(added) > 1 else ""))

    # ★ WITHOUT A VISIBLE GPU, TWO OF THE FOUR CUDA BUILDS DIE WITH A BARE IndexError.
    #   torch's _get_cuda_arch_flags() enumerates the VISIBLE devices when
    #   TORCH_CUDA_ARCH_LIST is unset; with none visible the list comes back EMPTY and it does
    #       arch_list[-1] += '+PTX'   ->   IndexError: list index out of range
    #   eighty lines into a pip log, naming neither CUDA nor the cause. Measured 2026-12-02:
    #   fused-ssim survives this because its setup.py hardcodes -gencode; diff-gaussian-
    #   rasterization, simple-knn and curobo do not, so they fail.
    #   This is not an exotic case -- it is a login node, a build host, or a container started
    #   without --gpus. Set a list when there is nothing to detect; leave a visible GPU alone,
    #   because auto-detection then builds for that card only and is much faster.
    if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        blind = visible is not None and visible.strip() in ("", "-1")
        if not blind:
            try:
                import torch  # already a hard requirement by the time we are here
                blind = not torch.cuda.is_available() or torch.cuda.device_count() == 0
            except Exception:
                blind = True
        if blind:
            archs = "7.5;8.0;8.6;8.9+PTX"
            os.environ["TORCH_CUDA_ARCH_LIST"] = archs
            print("  no GPU visible -- TORCH_CUDA_ARCH_LIST=%s" % archs)
            print("    (torch cannot detect which architectures to build for with no device;")
            print("     set TORCH_CUDA_ARCH_LIST yourself for a card outside that range)")

    print(f"  CUDA_HOME={root}  (exported for the builds below)")
    return root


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
        r = run(["git", "apply", patch], must=False, cwd=repo)
        if DRY:
            continue
        if r.returncode == 0:
            print(f"  {name}: patch applied")
        else:
            print(f"  ! {name}: patch did NOT apply. The pipeline may still run; see "
                  f"patches/{name}.patch and docs on modifications.")


def fetch_checkpoints(skip: bool) -> None:
    """Download the SAM-2 and GroundingDINO weights.

    These are not in any repository -- they are hundreds of megabytes each, and the VGGT
    tracker is 4.7 GB -- and nothing else fetches them. Without them the install completes and
    then SEGMENTATION or the OBJECT stage fails at runtime, which is a long way from here.
    About 7.5 GB in total.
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
        have_any = [f for f in _glob.glob(os.path.join(d, pat)) if _big(f)]
        if have_any:
            print(f"  {label}: already downloaded ({len(have_any)} file(s))")
            continue
        if skip:
            print(f"  {label}: SKIPPED -- run `bash {sh}` before the segmentation stage")
            continue
        print(f"  {label}: downloading (this is the slow part)")
        # must=False: a failed download is worth finishing the install around -- the report
        # names the file and `bash <script>` re-runs it. (The GroundingDINO script uses wget
        # with no curl fallback, which is the usual reason this one fails.)
        run(["bash", sh], must=False, cwd=d)

    # Grounded-SAM-2 runs with its own repo as the working directory and opens
    # `checkpoints/sam2.1_hiera_large.pt` there, so link rather than download the same 900 MB
    # twice. This is load-bearing: without it GroundingDINO detection fails at runtime, which
    # is the first stage after a two-hour prep.
    # The VGGT tracker: a plain URL rather than a vendored download script, because Fastvggt
    # ships none -- its README just gives the wget line.
    trk = os.path.join(HERE, "third_party", "Fastvggt", "ckpt", "model_tracker_fixed_e20.pt")
    if _big(trk, mb=1000):
        print("  VGGT tracker: already downloaded")
    elif skip:
        print("  VGGT tracker: SKIPPED -- the OBJECT stage cannot run without it:\n"
              "      curl -L -o %s \\\n          %s" % (trk, VGGT_TRACKER_URL))
    else:
        print("  VGGT tracker: downloading 4.7 GB (the object stage's bundle adjustment)")
        if not os.path.isdir(os.path.dirname(trk)):
            os.makedirs(os.path.dirname(trk))
        run(["curl", "-L", "--fail", "--retry", "3", "-C", "-", "-o", trk, VGGT_TRACKER_URL],
            must=False)
        if not _big(trk, mb=1000):
            print("  ! VGGT tracker: download did not complete. The object stage needs it:\n"
                  "      curl -L -C - -o %s \\\n          %s" % (trk, VGGT_TRACKER_URL))

    link_dir = os.path.join(HERE, "third_party", "Grounded-SAM-2", "checkpoints")
    src = os.path.join(HERE, "third_party", "sam2-momasplat", "checkpoints",
                       "sam2.1_hiera_large.pt")
    dst = os.path.join(link_dir, "sam2.1_hiera_large.pt")
    if _big(dst):
        print("  Grounded-SAM-2: SAM-2 weights already in place")
    elif not _big(src):
        # Say so. The previous version returned silently when either side was absent, which is
        # indistinguishable from "nothing to do".
        print(f"  ! Grounded-SAM-2 needs {dst}\n"
              f"    and the source {src} is not there yet. Re-run after the SAM-2 download, "
              f"or copy the file in by hand.")
    else:
        print(f"  link {dst} -> {src}")
        if not DRY:
            if not os.path.isdir(link_dir):
                os.makedirs(link_dir)
            if os.path.lexists(dst):
                os.remove(dst)      # a dangling link from an earlier layout
            os.symlink(src, dst)


def foreign_copies() -> list:
    """Vendored packages this environment imports from OUTSIDE this checkout.

    ★ WHY THIS EXISTS. On the machine the release was built, `import gsplat` resolved to a
      SIBLING checkout, not to third_party/object-gsplat -- and that masked a real defect for
      weeks: `detect_outliers.py` was an untracked file in the sibling, so every stage that
      imports it worked here and had NEVER worked in a clone. We were verifying code we do
      not ship.
    A package built from third_party into site-packages is fine -- that is what install.py
    does. The hazard is a path that is neither site-packages nor inside this checkout, which
    is what an editable install of a sibling directory looks like.
    `omnigibson` is left out on purpose: BEHAVIOR-1K's own script installs it, from wherever
    the reader ran that script, so its location is legitimately outside our control -- and
    importing it costs tens of seconds.
    """
    mods = ["gsplat", "wildgaussians", "groundingdino", "sam2", "curobo",
            "diff_gaussian_rasterization", "simple_knn", "fused_ssim", "pycolmap_scene"]
    probe = (
        "import os, importlib, sys\n"
        "for m in %r:\n"
        "    try:\n"
        "        mod = importlib.import_module(m)\n"
        "    except Exception:\n"
        "        continue\n"
        # ★ __file__ IS None FOR SOME PACKAGES and os.path.realpath('') returns the CWD, so a
        #   __file__-only probe reports the working directory as the install location. The tell
        #   was two packages reporting the IDENTICAL bogus path; fall back to __path__.
        "    f = getattr(mod, '__file__', None)\n"
        "    if not f:\n"
        "        pp = list(getattr(mod, '__path__', []) or [])\n"
        "        f = pp[0] if pp and os.path.isdir(str(pp[0])) else None\n"
        "    if not f:\n"
        "        continue\n"
        "    print(m, os.path.realpath(f), sep='\\t')\n"
    ) % (mods,)
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    here = os.path.realpath(HERE)
    bad = []
    for line in (out.stdout or "").splitlines():
        if "\t" not in line:
            continue
        m, path = line.split("\t", 1)
        if "site-packages" in path or "dist-packages" in path:
            continue
        if path.startswith(here + os.sep) or path == here:
            continue
        bad.append((m, os.path.dirname(path) if os.path.isfile(path) else path))
    return bad


def object_splat_loader_ok():
    """Import object-gsplat's simple_trainer.py exactly as the pipeline does.

    Its path is built at runtime in processing_utils/object_render_utils.py, so nothing static
    reaches it, and it is on the GENERATION path -- compute_centroids and the compositor both
    rebuild the splat Runner from it. Run it in a subprocess so a heavy or failing import
    cannot take this check down with it.
    """
    f = os.path.join(HERE, "third_party", "object-gsplat", "examples", "simple_trainer.py")
    if not os.path.isfile(f):
        return False, ("third_party/object-gsplat is empty -- "
                       "git submodule update --init --recursive")
    code = ("import importlib.util, sys\n"
            f"sys.path.insert(0, {os.path.dirname(f)!r})\n"
            f"s = importlib.util.spec_from_file_location('_check', {f!r})\n"
            "m = importlib.util.module_from_spec(s)\n"
            "s.loader.exec_module(m)\n")
    try:
        r = subprocess.run([sys.executable, "-c", code],
                           capture_output=True, text=True, timeout=600)
    except Exception as e:
        return False, f"could not run the import check: {e}"
    if r.returncode == 0:
        return True, ""
    lines = [l for l in (r.stderr or "").strip().splitlines() if l.strip()]
    return False, (lines[-1] if lines else f"exited {r.returncode}")


def report(il: bool, after_install: bool = False, skipped_checkpoints: bool = False) -> int:
    print(f"\nMoMaSplat install check  ({sys.executable})\n")
    bad = []
    missing_sub = check_submodules(il)
    if missing_sub:
        print(f"  [MISSING] third_party/ ({len(missing_sub)} submodules not checked out)")
        bad.append(("third_party submodules",
                    "run `git submodule update --init --recursive`; a plain clone does not "
                    "fetch them, and every install step below reads from third_party/"))
    for label, test, why in checks(il):
        if label == "COLMAP binary":
            c = have("colmap")
            good = bool(c) and quiet([c, "-h"])
        elif label.startswith("CUDA toolkit"):
            # Accept an nvcc the ENVIRONMENT holds even when it is not on PATH, which is the
            # have() case; an explicit CUDA_HOME wins, and /usr/local/cuda is the system one.
            n = (have("nvcc")
                 or next((os.path.join(r, "bin", "nvcc") for r in
                          (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"),
                           "/usr/local/cuda")
                          if r and os.path.isfile(os.path.join(r, "bin", "nvcc"))), None))
            good = bool(n) and quiet([n, "--version"])
            # ★ nvcc RUNNING IS NOT nvcc BEING ABLE TO COMPILE. Both 2026-12-02 clean-install
            #   failures got past `nvcc --version` and died in the compiler: one on a torch it
            #   should never have resolved, one on <nv/target> sitting three directories from
            #   where nvcc looks. So check the header the CUDA toolkit's own cuda_fp16.h
            #   includes, over every place the toolchain actually searches.
            if good and n:
                cu = os.path.dirname(os.path.dirname(n))
                here = [os.path.join(cu, "include")]
                here += [os.path.join(cu, "targets", a, "include")
                         for a in ("x86_64-linux", "sbsa-linux", "aarch64-linux")]
                here += [d for d in os.environ.get("CPATH", "").split(os.pathsep) if d]
                if not any(os.path.exists(os.path.join(d, "nv", "target")) for d in here):
                    good = False
                    why = ("nvcc runs but <nv/target> is not on any include path it searches, so "
                           "a torch CUDA extension cannot compile. That header is cuda-cccl's; "
                           "pin it to the toolkit's minor (cuda-cccl=12.4) or add "
                           "$CUDA_HOME/targets/x86_64-linux/include to CPATH.")
        elif label.startswith("model weights"):
            miss = [p for p in WEIGHTS if not _big(p)]
            good = not miss
            if miss:
                why = why + "\n      missing: " + "\n               ".join(
                    os.path.relpath(p, HERE) for p in miss)
        elif label == "pipeline imports":
            good, detail = pipeline_imports_ok()
            if not good:
                why = why + "\n      " + detail
        elif label == "object splat loader":
            good, detail = object_splat_loader_ok()
            if not good:
                why = why + "\n      " + detail
        elif label == "ffmpeg":
            # ★ ENCODE SOMETHING, DO NOT JUST ASK FOR THE VERSION. What prep needs is an h264
            #   mp4 (`merged.mp4`, which the scene stage then REQUIRES), and this project has
            #   already lost that once: a GLIBC-broken ffmpeg in the generation environment
            #   meant merged.mp4 was never written, prep still exited 0, and it surfaced hours
            #   later as a missing file. A one-frame lavfi encode costs ~0.2 s and tests the
            #   thing that propagates rather than the thing that is easy to ask.
            f = have("ffmpeg")
            good = bool(f) and quiet([f, "-version"])
            if good:
                import tempfile
                with tempfile.TemporaryDirectory() as td:
                    out = os.path.join(td, "probe.mp4")
                    quiet([f, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                           "-i", "testsrc=size=64x48:rate=5:duration=1",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", out])
                    if not (os.path.isfile(out) and os.path.getsize(out) > 0):
                        good = False
                        why = ("ffmpeg starts but cannot encode h264. prep writes merged.mp4 "
                               "with it and the scene stage requires that file, so prep would "
                               "print an error and still exit 0. Install a working one:  "
                               "conda install -c conda-forge ffmpeg")
        else:
            good = ok(test)
        print(f"  [{'ok' if good else 'MISSING'}] {label}")
        if not good:
            bad.append((label, why))
    foreign = foreign_copies()
    if foreign:
        print("\n  note: this environment imports %d vendored package(s) from OUTSIDE this\n"
              "        checkout, so what you run is not what this repository ships:" % len(foreign))
        for m, path in foreign:
            print(f"          {m:<28} {path}")
        print("        Fine if deliberate. To use this checkout's copies:\n"
              "            python -m pip install -e third_party/<repo> --no-deps")

    # ★ WHAT MAY SET THE EXIT CODE, AND WHY THIS MATTERS MORE THAN IT LOOKS. Only things
    #   install.py actually INSTALLS may fail it (see NOT_OURS) -- and that has to include
    #   "you told me not to". With --no-checkpoints the weights are DEFERRED, not missing, so
    #   counting them blocking made a completely successful install exit 1.
    #   ⇒ I MISREAD MY OWN TEST TWICE ON THAT, 2026-12-04: every component printed [ok],
    #     fused-ssim built, and the harness reported INSTALL_RC=1, so I read a clean install as
    #     a failure and went looking for a bug that was not there. A reader on a slow link does
    #     exactly the same thing with the same flag. An exit code has to mean "you are blocked".
    deferred = dict(NOT_OURS)
    if skipped_checkpoints:
        deferred["model weights (SAM-2, GroundingDINO, VGGT tracker)"] = (
            "you passed --no-checkpoints, so install.py did not fetch them. Re-run without "
            "that flag, or follow the Install page's manual download steps")
    theirs = [b for b in bad if b[0] in deferred]
    blocking = [b for b in bad if b[0] not in deferred] if after_install else bad
    if after_install and theirs:
        print(f"\n{len(theirs)} thing(s) install.py does not install:\n")
        for label, why in theirs:
            print(f"  {label}  -- {deferred[label]}\n      {why}\n")
    if not blocking:
        print("Everything install.py installs is present.\n" if after_install
              else "\nEverything the pipeline imports is present.\n")
        return 0
    print(f"\n{len(blocking)} missing:\n")
    for label, why in blocking:
        print(f"  {label}\n      {why}\n")
    print("Run `python install.py` to install, or see the Install page for the manual steps.\n")
    return 1


def vendor_pycolmap_scene() -> None:
    """Put the PURE-PYTHON pycolmap beside the official one as `pycolmap_scene`.

    Both packages claim the import name `pycolmap` and this pipeline needs both: the compiled
    bindings for Reconstruction/Image/Camera, and the pure-python one for SceneManager. The two
    SceneManager call sites try `pycolmap` first and fall back to `pycolmap_scene`.

    ★ It comes from a GIT URL, not from PyPI, and this step used to ask pip for
      `pycolmap==0.0.1`. That version is NOT on PyPI -- the index starts at 0.4.0 and every
      release there is the compiled COLMAP binding. So the step could only ever have failed,
      and a fresh install would have had no SceneManager at all: object splat training and
      centroid computation both import it. It was invisible here because this environment
      already had the package, so the function returned early every time.
      Identified from the installed distribution's own direct_url.json, and the git checkout
      is byte-identical to the copy this environment has been running.
    """
    if ok("import pycolmap_scene; assert hasattr(pycolmap_scene, 'SceneManager')"):
        print("  pycolmap_scene already present")
        return
    import sysconfig
    # sysconfig, not site.getsitepackages()[0]: in a venv that list can lead with the SYSTEM
    # site-packages, and the vendored package would land outside the environment being built.
    target = os.path.join(sysconfig.get_paths()["purelib"], "pycolmap_scene")
    with tempfile.TemporaryDirectory() as tmp:
        r = run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", tmp,
                 PYCOLMAP_SCENE_SRC], must=False)
        src = os.path.join(tmp, "pycolmap")
        if DRY:
            print(f"  would vendor -> {target}")
            return
        if r.returncode != 0 or not os.path.isdir(src):
            sys.exit("install.py: could not fetch the pure-python pycolmap.\n"
                     "  It provides SceneManager, which gsplat's COLMAP loader needs, and it "
                     "is not on PyPI:\n"
                     f"      {PYCOLMAP_SCENE_SRC}\n"
                     "  If that is unreachable, clone it and copy its `pycolmap/` directory "
                     "into\n"
                     f"  {os.path.dirname(target)} as `pycolmap_scene/`.")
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
                    help="do not download the model weights (~7.5 GB)")
    ap.add_argument("--fix-torch", action="store_true", dest="fix_torch",
                    help="replace a wrong torch with the pinned 2.6.0+cu124 and carry on")
    ap.add_argument("--rebuild", action="store_true",
                    help="recompile the CUDA extensions even if they already import")
    ap.add_argument("--il", action="store_true",
                    help="the policy-learning environment (momasplat_il) instead")
    a = ap.parse_args()
    global DRY, REBUILD
    DRY = a.dry_run
    REBUILD = a.rebuild
    if DRY:
        print("\n-- dry run: nothing below is executed --")

    if a.check:
        return report(a.il)

    # ★★★ NO PIP IN A FRESH CONDA-FORGE ENV, AND THE DOCS WALKED READERS INTO IT.
    #     `conda create -n <env> python=3.10 -c conda-forge` installs python AND NOTHING ELSE
    #     -- no pip, no setuptools. Measured 2026-12-02 by building exactly the environment
    #     docs/install.md prescribed: `conda list` showed one package. Everything below is
    #     `python -m pip`, and BEHAVIOR-1K's setup.sh calls a BARE `pip`, which in such an env
    #     resolves to whatever is on PATH -- usually the base environment's, so the packages
    #     land in the WRONG environment with no error at all. Catch it here, where it is one
    #     sentence rather than a silent mis-install.
    if not ok("import pip"):
        sys.exit(
            "install.py: this interpreter has no pip.\n"
            "  %s\n\n"
            "  A fresh `conda create ... python=3.10 -c conda-forge` installs python alone.\n"
            "  Add pip (and setuptools, which several builds below need):\n\n"
            "      conda install -n %s -c conda-forge pip setuptools -y\n\n"
            "  Do this BEFORE BEHAVIOR-1K's setup.sh: it calls a bare `pip`, which without one\n"
            "  here falls through to another environment's and installs into that one.\n"
            % (sys.executable, os.path.basename(sys.prefix)))

    if a.il:
        d = os.path.join(HERE, "third_party", "imitation")
        if not (os.path.isdir(d) and os.listdir(d)):
            sys.exit("install.py: third_party/imitation is empty.\n"
                     "      git submodule update --init third_party/imitation")
        # ★ WHICH ENVIRONMENT IS THIS? --il installs into the interpreter it is run with, and
        #   the two environments exist precisely because their torch pins conflict. Run with
        #   the generation interpreter it used to quietly add the trainer to the environment
        #   Isaac lives in, and the only hint was a later report line.
        if ok("import omnigibson"):
            sys.exit(
                "install.py --il: this is the GENERATION environment (omnigibson is here).\n"
                "  The policy-learning environment is separate because the training repo pins\n"
                "  torch 2.7.0 and Isaac holds generation at 2.6.0+cu124.\n\n"
                "      conda env create -f env/environment-il.yml\n"
                "      conda activate momasplat_il\n"
                "      python install.py --il\n")
        if not ok("import torch"):
            msg = ("install.py --il: no torch in this interpreter (%s), so this is not the\n"
                   "  policy-learning environment.\n" % sys.executable)
            spec = os.path.join(HERE, "env", "environment-il.yml")
            conda = find_conda()
            if conda and not DRY:
                print(msg + "\n  Creating it for you from env/environment-il.yml:\n")
                run([conda, "env", "create", "-f", spec], must=False)
                sys.exit("\n  Now activate it and run this again:\n"
                         "      conda activate momasplat_il\n"
                         "      python install.py --il\n")
            sys.exit(msg + "\n      conda env create -f %s\n"
                           "      conda activate momasplat_il\n"
                           "      python install.py --il\n" % spec)
        print("\n== policy learning ==")
        # PIP[:3] is [python, -m, pip] WITHOUT the -c constraints file: the policy-learning
        # environment pins torch 2.7.0, while the generation constraint holds 2.6.0+cu124 for
        # Isaac. Applying the generation constraint here would fight the training repo's pin.
        run(PIP[:3] + ["install", "-e", os.path.join(HERE, "third_party", "imitation")])
        print("\nNote: install the PATCHED third_party/imitation, never the GitHub URL -- "
              "pip freeze emits the upstream URL, and following it discards four modified "
              "files, one of which stops the trainer after its second optimisation step.\n")
        return report(True, after_install=True, skipped_checkpoints=a.no_checkpoints)

    require_submodules()

    if not os.path.isfile(CONSTRAINTS):
        sys.exit(f"install.py: {CONSTRAINTS} is missing; it pins torch for every step below.")

    # Isaac and torch are the precondition for everything else, and installing on top of a
    # wrong torch wastes the whole run.
    if not ok("import torch; assert torch.__version__.startswith('2.6')"):
        # ★ WHICH OF THE TWO CAUSES IS IT? "No torch here" means either BEHAVIOR-1K has not
        #   been run, or it HAS and this interpreter is not the environment it ran in -- and
        #   sending the second reader back to `./setup.sh` costs them the longest step in the
        #   install for nothing. A conda environment has a conda-meta directory; the system
        #   python does not, which is exactly the forgot-to-activate case.
        in_conda = os.path.isdir(os.path.join(sys.prefix, "conda-meta"))
        first = ("" if in_conda else
                 "\n  ★ AND THIS INTERPRETER IS NOT A CONDA ENVIRONMENT, so the likeliest cause\n"
                 "    is simply that one is not activated. If you have already installed:\n\n"
                 "        conda activate momasplat_gen        # or your own env name\n"
                 "        python install.py\n\n"
                 "    Only if you have NOT installed yet:\n")
        # ★★★★★ AND THE THIRD CAUSE IS THE ONE THAT ACTUALLY HAPPENS, MEASURED 2026-12-03 ON
        #   A FULL CLEAN RUN OF THE DOCUMENTED ORDER. BEHAVIOR-1K installs the pinned torch
        #   ONLY inside `if [ "$NEW_ENV" = true ]` (setup.sh lines 193-233), i.e. only when you
        #   let it create its own `behavior` environment. The documented order creates the
        #   environment itself, so that whole block -- torch==2.6.0+cu124, numpy<2,
        #   setuptools<=79 -- is SKIPPED, and `isaacsim` (Requires-Dist: torch>=2.5.1) then
        #   resolves the newest torch there is. The clean run ended on torch 2.14.1+cu130 with
        #   torch.cuda.is_available() == False, because cu130 wheels cannot drive a CUDA 12.8
        #   installation. So this message used to send the reader back to a script that was
        #   never going to install it.
        found = subprocess.run([sys.executable, "-c",
                                "import torch; print(torch.__version__)"],
                               capture_output=True, text=True).stdout.strip()
        if not found:
            # Nothing to break: install the pin ourselves. Doing it BEFORE BEHAVIOR-1K is also
            # fine -- isaacsim asks for torch>=2.5.1, which 2.6.0 satisfies, so pip leaves it.
            print("\n== torch ==")
            print("  no torch here, and BEHAVIOR-1K only installs the pin with --new-env, so\n"
                  "  installing it now (~2.5 GB):")
            run(PIP[:3] + ["install", "torch==2.6.0+cu124", "torchvision==0.21.0+cu124",
                           "--index-url", "https://download.pytorch.org/whl/cu124"])
            # ...but not under --dry-run, where nothing was executed, so the check would
            # always "fail" and abort the very listing the flag exists to produce.
            if not DRY and not ok("import torch; "
                                  "assert torch.__version__.startswith('2.6')"):
                sys.exit("install.py: the torch install did not take; stopping before the "
                         "steps that compile against it.")
        elif a.fix_torch:
            # The documented order reaches here EVERY time: BEHAVIOR-1K's setup.sh installs the
            # pin only under --new-env, so an environment you made yourself ends up on whatever
            # isaacsim resolves. Replacing torch after Isaac is installed is safe -- omnigibson
            # still imports and torch.cuda.is_available() comes back True.
            print("\n== torch ==")
            print(f"  --fix-torch: replacing torch {found} with the pinned 2.6.0+cu124 "
                  "(~2.5 GB):")
            run(PIP[:3] + ["install", "torch==2.6.0+cu124", "torchvision==0.21.0+cu124",
                           "--index-url", "https://download.pytorch.org/whl/cu124"])
            if not DRY and not ok("import torch; "
                                  "assert torch.__version__.startswith('2.6')"):
                sys.exit("install.py: --fix-torch did not take; stopping before the steps "
                         "that compile against torch.")
        else:
            # Only claim this when the version string actually says cu13: a CPU build has no
            # "+cu12" either, and telling someone their CPU wheels are cu13 is just wrong.
            cu13 = "+cu13" in found
            sys.exit(
                "install.py: this environment has torch %s, and everything below is built\n"
                "  against 2.6.0+cu124.%s\n"
                "  ★ HOW THIS HAPPENS, AND IT IS NOT YOUR MISTAKE: BEHAVIOR-1K's setup.sh\n"
                "    installs the pinned torch ONLY under --new-env. If you created the\n"
                "    environment yourself, as the install page says, that step is skipped and\n"
                "    isaacsim (which asks only for torch>=2.5.1) pulls the newest one.%s\n\n"
                "  Let install.py put the pin back and carry straight on:\n\n"
                "      python install.py --fix-torch\n\n"
                "  Or do it by hand, then run this again:\n\n"
                "      python -m pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 \\\n"
                "          --index-url https://download.pytorch.org/whl/cu124\n"
                % (found, first,
                   "\n    Those cu13 wheels also cannot drive a CUDA 12.x installation, which is\n"
                   "    why torch.cuda.is_available() is False." if cu13 else ""))

    print("\n== third-party patches ==")
    apply_upstream_patches()

    print("\n== CUDA toolkit ==")
    ensure_cuda_toolkit()

    # ★ NOTHING INSTALLED h5py, AND EVERY CAPTURE IS AN .h5 FILE. Measured 2026-12-02: a
    #   clean install finished and `momasplat check` reported "pipeline imports" MISSING with
    #   ModuleNotFoundError: No module named 'h5py'. It was never noticed because omnigibson
    #   pulls h5py in, so the environment this was developed in has had it all along -- and
    #   docs/install.md explicitly tells readers they can proceed WITHOUT Isaac, since Isaac is
    #   needed by one step. Such a reader got an environment that cannot open a single capture.
    #   hydra-core and omegaconf are the same story one level along: sam2 is installed --no-deps
    #   (its pins would move torch), so `import sam2` fails on hydra, and omnigibson was
    #   supplying that too.
    #   ★ AND numpy IS NAMED HERE, NOT LEFT TO THE CONSTRAINT FILE. Measured 2026-12-02, the
    #     constraint ALONE DID NOT TAKE: env/constraints.txt pins numpy<2, the install ran
    #     clean, and the environment still had numpy 2.2.6. pip's -c applies to what it
    #     RESOLVES, and h5py asks for numpy>=1.19, which 2.2.6 already satisfied -- so numpy
    #     never entered the resolution and was never downgraded. A constraint bounds a version
    #     pip is choosing; it does not revisit one that is already good enough.
    #     This must also stay AHEAD of the CUDA builds below, so the extensions are compiled
    #     against the numpy they will be imported beside.
    #   ★ natsort IS THE SAME STORY AGAIN, FOUND 2026-12-04 BY GENERATING FROM A CLONE.
    #     `from natsort import natsorted` is a direct import of h5_utils.py, compute_cam_delta.py
    #     and ik_pipeline_with_rotation.py -- i.e. the generation path -- and NOTHING installed
    #     it. It is in env/requirements-freeze.txt, which this installer does not read, and the
    #     development environment has had it for years, so generation ran here and died in a
    #     clone-built env with ModuleNotFoundError: No module named 'natsort'.
    print("\n== core python dependencies ==")
    run(PIP + ["numpy<2", "h5py", "hydra-core", "omegaconf", "wandb", "natsort"])
    ensure_numpy1()

    print("\n== splatting and scene reconstruction ==")
    run(PIP + ["gsplat", "nerfbaselines"])
    # ★ object-gsplat's OWN DEPENDENCIES, AND THEY ARE ON THE GENERATION PATH -- NOT just the
    #   training path, which is why leaving them out looked harmless. Found 2026-12-04, the
    #   third dependency defect in three days, by generating from a clone:
    #       compute_centroids.py -> processing_utils/object_render_utils.py:50 builds a path at
    #       runtime and importlib-execs object-gsplat/examples/simple_trainer.py to rebuild the
    #       splat Runner. That file imports tyro, viser, torchmetrics (and nerfview, sklearn via
    #       its siblings) at module level, so EVERY generation run executes those imports.
    #   The clone-built env died with ModuleNotFoundError: No module named 'tyro' after the
    #   sampler had already started. third_party/object-gsplat/examples/requirements.txt lists
    #   them; nothing read it, exactly like env/requirements-freeze.txt and natsort.
    #   ★ NOT installed from that file directly, deliberately: its first line is
    #     git+.../rmbrualla/pycolmap, which is the PURE-PYTHON pycolmap. Installing it would
    #     overwrite the OFFICIAL pycolmap bindings that the Sim(3) bridge and the object frame
    #     filter need -- the two-packages-one-import-name trap this release already works
    #     around by vendoring the pure-python one as `pycolmap_scene`.
    #   ★ `splines` IS IN THIS LIST BECAUSE I TOOK IT OUT AND GENERATION BROKE, WHICH IS THE
    #     REUSABLE PART. I dropped it on the grounds that nothing in object-gsplat imports it
    #     -- true, and the wrong question. The importer is INSIDE nerfview:
    #         nerfview/__init__.py -> render_panel.py -> import splines
    #     and nerfview's own packaging does not declare it, so pip installed nerfview happily
    #     and compute_centroids died on ModuleNotFoundError: No module named 'splines'.
    #     ⇒ A DEPENDENCY OF A DEPENDENCY CAN BE MISSING EVEN WHEN PIP REPORTS SUCCESS. Scanning
    #       our own source cannot see it; only importing the thing can, which is why
    #       tools/check_missing_deps.py now executes the dynamic entry point for real.
    #   `tensorly` is also in that requirements file and is NOT installed: with splines in
    #   place, simple_trainer imports clean without it. Measured, not copied.
    run(PIP + ["tyro>=0.8.8", "viser", "nerfview", "scikit-learn", "torchmetrics[image]",
               "splines"])
    # --no-deps: these two are used from our patched checkouts, and their own pins would move torch.
    # Its CUDA submodules need our added #include <cstdint> / <float.h>; without them the
    # rasteriser does not compile against a current toolchain. Those are in the pinned commit.
    run(PIP + ["--no-deps", "-e", os.path.join(HERE, "third_party", "wild-gaussians")])
    # ★ --no-build-isolation IS LOAD-BEARING HERE, and it was missing until 2026-12-02.
    #   fused-ssim's pyproject.toml asks for an UNPINNED "torch" at build time, and pip's
    #   -c constraint does NOT reach inside a build-isolation environment. So pip resolved a
    #   fresh torch from PyPI (whatever is newest -- cu130 when this was found), setup.py
    #   imported THAT one, and torch refused the build by comparing its own CUDA against
    #   nvcc's:  "The detected CUDA version (12.4) mismatches the version that was used to
    #   compile PyTorch (13.0)". The env's torch was 2.6.0+cu124 the whole time. Building
    #   against the installed torch is also the only correct thing: this is an extension FOR it.
    if not built("fused_ssim_cuda", "fused-ssim"):
        run(PIP + ["--no-build-isolation", "--no-deps", "-e",
                   os.path.join(HERE, "third_party", "fused-ssim")])
    # ★ THESE THREE WERE MISSING AND THEY ARE NOT OPTIONAL. wild-gaussians is installed
    #   --no-deps, so its two CUDA submodules came along for the ride on this machine and
    #   would not have come along anywhere else -- and wildgaussians/method.py line 25 does
    #   `from simple_knn._C import distCUDA2`, so the SCENE SPLAT cannot train without them.
    #   curobo is the same story one stage along: curobo_src is cloned as a submodule and was
    #   never installed, while local_og_session.py and og_rpc_server.py import it, which is
    #   the IK that places the robot at the novel base pose.
    #   --no-build-isolation: all three are torch CUDA extensions and need torch AT BUILD
    #   TIME. Under isolation the build gets a fresh resolve, which the constraint blocks.
    #   Expect several minutes each -- this is the only part of the install that compiles.
    wgsub = os.path.join(HERE, "third_party", "wild-gaussians", "submodules")
    if not built("diff_gaussian_rasterization", "diff-gaussian-rasterization"):
        run(PIP + ["--no-build-isolation",
                   os.path.join(wgsub, "diff-gaussian-rasterization")])
    if not built("simple_knn._C", "simple-knn"):
        run(PIP + ["--no-build-isolation", os.path.join(wgsub, "simple-knn")])

    print("\n== inverse kinematics ==")
    if not built("curobo", "curobo"):
        run(PIP + ["--no-build-isolation",
                   os.path.join(HERE, "third_party", "curobo_src")])

    print("\n== COLMAP ==")
    conda = find_conda()
    # Skip a COLMAP that already works, for the same reason the CUDA builds skip: this solve
    # touches several hundred packages and takes minutes, and a re-run after a LATER failure
    # should not pay for it again. `colmap -h` is the right test and not a weaker one -- the
    # binary does not start at all without libfaiss and libopenimageio, which is the whole
    # reason this step installs three things rather than one.
    _c = None if (REBUILD or DRY) else have("colmap")
    if _c and quiet([_c, "-h"]):
        print("  colmap already installed and starts: %s (--rebuild forces it)" % _c)
    elif conda:
        # libfaiss and libopenimageio are NOT pulled in automatically, and without them the
        # binary does not start at all -- measured: a conda install of colmap alone left this
        # environment with no libopenimageio and a colmap that could not load.
        # ★ libfaiss MUST BE PINNED TO THE openblas BUILD, not just to a version.
        #   conda-forge ships cpu_openblas_* and cpu_mkl_* for the same 1.10.0, and a fresh
        #   solve picked cpu_mkl -- which pulled mkl 2026.2.1 and left colmap with THREE
        #   libraries not found:
        #       colmap: error while loading shared libraries: libmkl_intel_lp64.so.2
        #   The environment that works has cpu_openblas_hfcc2109_0 and links openblas with
        #   nothing missing. colmap itself was already build-pinned here; libfaiss was not,
        #   and a version alone does not identify a package when BLAS variants exist.
        # ★★ numpy IS HELD HERE TOO, AND THE PIP PIN ALONE IS NOT ENOUGH -- measured
        #   2026-12-02, and it is the subtlest thing found today. This solve pulls numpy
        #   in transitively, as a CONDA package. pip then installed numpy 1.26.4 over it
        #   and reported success, leaving BOTH numpy-1.26.4.dist-info and
        #   numpy-2.2.6.dist-info in site-packages while `import numpy` still gave
        #   **2.2.6** -- conda owns the files, pip only wrote metadata beside them. So
        #   `pip install "numpy<2"` answered "Requirement already satisfied: numpy<2
        #   (1.26.4)" about a numpy that was not the one importing.
        #   ⇒ IN A CONDA ENVIRONMENT, PIN A CONDA-OWNED PACKAGE WITH CONDA. A pip pin on
        #     top of a conda package is metadata, not an install -- and it reports
        #     success either way, which is the worst possible combination.
        #   This step also runs AFTER the pip one, so an unpinned solve here would undo
        #   it regardless.
        # libopenimageio is the 3.1 SERIES, not an exact patch. Measured 2026-12-02: the exact
        # patch this was built against (3.1.14.0) is no longer on conda-forge, so an exact pin
        # would now be unsatisfiable. `=3.1` resolves to 3.1.17.0, which pulls ffmpeg 9; a
        # fresh solve accepts that cleanly, and an environment that already has a working 3.1
        # is left alone.
        # -p sys.prefix, NOT a bare `conda install`: without it these land in whatever
        # environment happens to be ACTIVE, which is usually base, while the pip half above
        # went into the environment that owns this interpreter. The two halves would then be
        # in different environments and COLMAP would not be importable where it is needed.
        # ★ cuda-cudart MUST BE HELD HERE. Measured 2026-12-02 with conda's own dry run:
        #   without it this solve UPGRADES cuda-cudart 12.4.127 -> 12.9.79 as a transitive
        #   dependency, silently un-pinning what the toolkit step pinned and leaving the
        #   environment mixing 12.4 and 12.9 CUDA packages -- the same disagreement that
        #   cost the <nv/target> failure, one step later. The CPU COLMAP build needs no
        #   CUDA at all, so this costs nothing; and pinning it also brings cuda-version
        #   back from 12.9 to 12.4, so it repairs the mix rather than only preventing it.
        run([conda, "install", "-y", "-p", sys.prefix, "-c", "conda-forge",
             "colmap=4.0.4=cpu_h19de2b4_2", "libfaiss=1.10.0=cpu_openblas*",
             "libopenimageio=3.1",
             "cuda-cudart=" + CUDA_SERIES, "numpy<2"])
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
    # --no-build-isolation for the same reason as fused-ssim above: sam2's pyproject.toml
    #   asks for an unpinned "torch>=2.5.1" at build time and pip's -c does not reach a build
    #   environment, so it would download a second, NEWER torch (2.5 GB) just to read metadata
    #   -- and compile its CUDA extensions against it if they are ever enabled.
    #   And it compiles CUDA too -- sam2._C, via ninja -- which is not obvious from the name,
    #   so it skips on the same terms as the rest. Tested on sam2._C rather than sam2, because
    #   sam2 imports (with a warning) even when its extension did not build.
    if not built("sam2._C", "sam2"):
        run(PIP + ["--no-build-isolation", "--no-deps", "-e",
                   os.path.join(HERE, "third_party", "sam2-momasplat")])
    # --no-build-isolation is required, not a preference: GroundingDINO's setup.py shells out to
    # `pip install torch`, which under isolation is a fresh resolve that the constraint blocks,
    # and the error then points at the constraint rather than the cause.
    #   It is also a CUDA extension -- groundingdino._C -- and the slowest single step here
    #   once the four above are skipped, so skip it on the same terms.
    if not built("groundingdino._C", "groundingdino"):
        run([sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e",
             os.path.join(HERE, "third_party", "Grounded-SAM-2", "grounding_dino")])

    print("\n== object reconstruction ==")
    run(PIP + ["kornia==0.8.2", "kornia_rs==0.1.14", "pyceres==2.6"])
    run(PIP + ["lightglue @ git+https://github.com/jytime/LightGlue.git"
               "@2f23ca2ea9638cecad7f7220795210fc6b8353c3"])

    print("\n== video ==")
    # ★ THIS STEP USED TO ONLY *REPAIR* ffmpeg AND NEVER INSTALL IT. A fresh environment has
    #   none -- it is a conda package, nothing here pip-installs it -- so `have()` returned None,
    #   the libsystemd0 advice below was printed as the diagnosis (wrong: nothing was broken,
    #   it was absent) and the install ended with no ffmpeg. prep writes merged.mp4 with it and
    #   the scene stage REQUIRES that file, so the failure landed hours downstream.
    #   The two cases are different and now treated differently: absent -> install;
    #   present but will not start -> the GLIBC/libsystemd0 repair.
    c2 = find_conda()
    _ff = have("ffmpeg")
    if not _ff:
        print("  no ffmpeg in this environment -- prep writes merged.mp4 with it and the scene "
              "stage requires that file")
        if c2:
            run([c2, "install", "-y", "-p", sys.prefix, "-c", "conda-forge", "ffmpeg"],
                must=False)
            _ff = have("ffmpeg")
    if _ff and not quiet([_ff, "-version"]):
        print("  ffmpeg is installed but will not start. The usual cause on an older system is "
              "libsystemd0 261, which needs GLIBC 2.32+; ffmpeg links it through pulseaudio. "
              "Downgrading is targeted and safe -- it is a leaf library:")
        if c2:
            run([c2, "install", "-y", "-p", sys.prefix, "-c", "conda-forge",
                 "libsystemd0=257.13"], must=False)
    if not _ff:
        print("  ! still no ffmpeg. Install it by hand: "
              "conda install -c conda-forge ffmpeg")

    print("\n== model checkpoints ==")
    fetch_checkpoints(a.no_checkpoints)

    print("\n== checking ==")
    return report(False, after_install=True, skipped_checkpoints=a.no_checkpoints)


if __name__ == "__main__":
    raise SystemExit(main())
