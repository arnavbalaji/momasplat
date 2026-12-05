# Troubleshooting

The failures that actually happen, and what to do. Most of this stack fails quietly and surfaces
somewhere unrelated, so the symptom you see is often not where the problem is.

!!! tip "Start here"
    ```bash
    momasplat check            # or: python install.py --check
    ```
    It reports every component the pipeline imports and, for anything missing, what it is for.

## Installing

**`No module named pip`, or packages land in the wrong environment.**
`conda create -n <env> python=3.10 -c conda-forge` installs python and nothing else. Add them:

```bash
conda install -n momasplat_gen -c conda-forge pip setuptools -y
```

BEHAVIOR-1K's setup script calls a bare `pip`, so without one in the environment it uses
another environment's and installs there with no error. `install.py --check` reports this as
its first line.

**A CUDA extension fails with `ld: cannot find -lcudart`.**
The link step, not the compile step, and the toolkit is not actually missing — `find` will show
you several `libcudart` files. `cuda-cudart-dev` ships `lib/libcudart.so` as a symlink to one
exact patch version; if `cuda-cudart` itself is a different minor, that symlink dangles and
nothing links. Pin them together:

```bash
conda install -p "$CONDA_PREFIX" -c nvidia -y \
    cuda-nvcc=12.4 cuda-cudart-dev=12.4 cuda-cudart=12.4 cuda-cccl=12.4
python install.py --rebuild
```

Current `install.py` pins all four, so this only appears with a hand-built toolkit or an older
checkout. Confirm the symlink resolves before rebuilding:

```bash
readlink -e "$CONDA_PREFIX/lib/libcudart.so"   # prints nothing if it is dangling
```

**A run dies on `ModuleNotFoundError` for `tyro`, `splines`, `natsort` or `h5py` — minutes in, after the sampler.**
Those are direct imports that an older `install.py` did not install, because the environment
this was developed in had acquired them transitively. `splines` is the instructive one: nothing
in this repository imports it, `nerfview` does, and nerfview's own packaging does not declare
it — so pip reports success and the gap only appears at runtime.

```bash
momasplat check                                  # `object splat loader` catches this class now
python tools/check_missing_deps.py               # walks every import the pipeline runs
```

`check_missing_deps.py` follows imports transitively from each entry point and then **executes**
the one that is loaded dynamically, which is the only test that bad third-party metadata cannot
fool. If it names something, add it to the core dependency line in `tools/_install_impl.py`.

**A pip step fails with `OSError: CUDA_HOME environment variable is not set`.**
Four of them are CUDA extensions and need a toolkit, not just a driver. `install.py` installs
one if there is none, so this means it was skipped or `CUDA_HOME` points somewhere without a
`bin/nvcc`:

```bash
conda install -p "$CONDA_PREFIX" -c nvidia cuda-nvcc=12.4 cuda-cudart-dev=12.4 -y
```

12.4 to match the `torch==2.6.0+cu124` pin. `install.py --check` reports it as
*CUDA toolkit (nvcc)*.

**A pip step fails with `The detected CUDA version (12.4) mismatches the version that was used
to compile PyTorch (13.0)`.**
The 13.0 is not your environment's torch. Four of these packages ask for an unpinned `torch` at
*build* time, and pip's constraint file does not reach inside the throwaway environment it builds
them in — so pip downloads whatever PyPI calls newest and compiles against that. They have to be
built against the torch that is already installed, which is the whole point of a torch extension:

```bash
pip install --no-build-isolation --no-deps -e third_party/fused-ssim
```

`install.py` does this for all of them. Check your own torch with
`python -c "import torch; print(torch.__version__, torch.version.cuda)"` before believing the
version in the error.

**A pip step fails with `fatal error: nv/target: No such file or directory`.**
That header is probably installed — just not where nvcc looks. Conda's CUDA packages put headers
under `targets/<arch>/include`, and only some versions also expose them in `include/`:

```bash
find "$CONDA_PREFIX" -path "*nv/target"                       # is it there at all?
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH"
conda install -p "$CONDA_PREFIX" -c nvidia cuda-cccl=12.4 -y  # or pin it to match
```

The cause is a toolkit pinned only in part — `cuda-nvcc` and `cuda-cudart-dev` at 12.4 with
`cuda-cccl` left to resolve to 12.9. `install.py` pins all three and sets `CPATH`.

**A CUDA build fails with `IndexError: list index out of range`, deep inside torch.**
No GPU is visible, so torch cannot tell which architectures to build for — it enumerates visible
devices and then indexes an empty list. A login node, a build host, or a container started
without `--gpus` all look like this. Name the architectures yourself:

```bash
export TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9+PTX"
```

`install.py` sets that default when it finds no device, and leaves it alone when there is one
(auto-detection then builds for your card only, which is much faster).

**A pip step fails with `fatal error: cusparse.h` (or `cublas.h`, `cusolverDn.h`).**
Installed, but not on the include path — torch ships these headers inside its own `nvidia-*`
wheels, under `site-packages/nvidia/<lib>/include`, which no compiler searches. `install.py` adds
them to `CPATH`. To do it by hand:

```bash
export CPATH="$(python -c 'import sysconfig,os;p=os.path.join(sysconfig.get_paths()["purelib"],"nvidia");print(":".join(sorted(os.path.join(p,n,"include") for n in os.listdir(p))))'):$CPATH"
```

Prefer those over conda's `libcusparse-dev`: they are the headers your torch was built against.

**A pinned version is installed and the wrong one still imports.**
In a conda environment, a pip pin on a package conda owns writes metadata beside conda's files
without replacing them — and pip reports success. Check the version that actually imports, not
the one pip claims:

```bash
python -c "import numpy; print(numpy.__version__)"     # not `pip show numpy`
conda install -p "$CONDA_PREFIX" "numpy<2"             # conda owns it, so conda must pin it
```

`numpy<2` matters here: numpy 2 breaks the pure-Python pycolmap that object splat training
imports. `install.py` pins it with both tools.

**`momasplat: cannot find conda`.**
Activate the environment and run it again — that path needs no conda at all:

```bash
conda activate momasplat_gen
bin/momasplat demos --domain sim
```

Otherwise point the wrapper at the binary: `export MOMASPLAT_CONDA=/path/to/bin/conda`. A bare
`conda` on your PATH is often a shell *function*, which a script cannot see.

**A stage dies on `No module named ...` or `No vendored gsplat checkout found`.**
`third_party/` is not populated. A plain `git clone` does not fetch submodules:

```bash
git submodule update --init --recursive
```

`python install.py --check` reports this as one line rather than as a missing package.

**The scene stage says `Missing sparse/cameras.bin`.**
Read `scene_colmap/sparse.log` first — the real error is usually that the COLMAP binary could not
start, which it reports only there. It needs `libfaiss` and `libopenimageio`, and neither is
pulled in automatically. `python install.py` installs all three together.

**`ImportError: cannot import name 'SceneManager'` from pycolmap.**
Two different packages are both called `pycolmap` and this pipeline needs both: the compiled
bindings, and a pure-Python one that reports its version as `0.0.1`. The `0.0.1` package is not a
stub — "fixing" it to 3.10.0 is what broke generation here. `install.py` installs the official
one and vendors the other beside it.

**GroundingDINO fails to build, blaming the torch constraint.**
Its `setup.py` shells out to `pip install torch`, which under build isolation is a fresh resolve
the constraint correctly blocks. It needs `--no-build-isolation`; `install.py` does this.

**The object stage dies on `GLIBC_2.34 not found`.**
`open3d` does not import on an older system. Nothing in reconstruction needs it, so this is
survivable — but the import guard has to catch `Exception`, not `ImportError`, because a failing
`dlopen` raises `OSError`.

**`merged.mp4` is missing, hours after prep "succeeded".**
A missing or broken ffmpeg makes prep print an error and still exit 0, and the scene stage then
requires the file that was never written. Two different cases:

```bash
ffmpeg -version                                        # absent?
conda install -c conda-forge ffmpeg
conda install -c conda-forge "libsystemd0=257.13"      # starts, but prints a GLIBC error
```

`install.py` does both.

## Running

**A run produced only the origin pose, and exited 0.**
The sampler drew candidates and accepted none of them. That still renders the origin and writes
one `.h5`, so it looks like a thin success rather than a failure.

```bash
momasplat status --run <run_name>      # "0 of 80 draws accepted", and why
```

The usual cause is two settings that contradict each other. The base yaw is drawn from
`U(−base_yaw_perturb_deg, +base_yaw_perturb_deg)` and then refused beyond `yaw_clip_deg`, so a
perturbation wider than the clip throws that fraction of every run away before anything else is
checked — `base.yaml` ships 20°, and against a clip of 8° that is 60% of draws. `generate` warns
when it sees the two disagree. Set them to the same value.

If the histogram blames `proj_uv` instead, the object projected outside
`proj_reject_u_range` / `proj_reject_v_range`. If it blames `h1_prac`, the head could not be
aimed at the object within its joint limits.

!!! warning "Widening the envelope is not free"
    A wider envelope does not lower quality, it silently yields less: candidate poses become
    unreachable and are dropped after their IK has already run. Expect roughly one usable novel
    viewpoint in three even when everything is right.

**COLMAP takes the whole machine.**
It will use every core — measured here at 57 of 64. The scene stage caps it at 16 threads; change
it with `COLMAP_NUM_THREADS`. Wall-clock only, never the reconstruction.

**The splat renders black.**
Checkpoints taken before `densify_until_iter` land right after an opacity reset and are nearly
transparent. Only checkpoints at or after it are usable. `scripts/check_splat_health.py` reads
the stored opacities without a GPU, and generation refuses a collapsed one.

**A generated pose looks wrong but every number passed.**
Three gates have to hold together, and each alone has passed visibly broken output: robot
coverage ≤ 1.4× the origin's, gap within ~3× the origin's, signed vertical ≥ −12 px. Then look
at it. `momasplat verify` reports all three and says "cannot judge" rather than guessing when
the arm fills the frame.

**The object renders somewhere other than the object.**
A good placement score does not mean a good render — they are scored through different cameras.
`scripts/check_object_poses.py --overlay out.jpg` scores the trajectory the way the compositor
consumes it and draws the recorded mask against the placed model.

**The object placement is poor and the reconstruction looks fine.**
Suspect `scene_up` before the reconstruction. A wrong scene vertical produces symptoms that all
look like a bad object model. `momasplat scene-up` derives it and refuses rather than guessing;
`momasplat object-poses` then checks it against the image on every run.

**Isaac segfaults at the end of a run.**
Benign — it happens at teardown after the last pose, and the frames are already on disk.

## Still stuck?

[`AGENTS_REF.md`](https://github.com/arnavbalaji/momasplat/blob/main/AGENTS_REF.md) in the
repository is the long-form version: every failure mode, what caused it, and the measurement that
settled it. It is written to be handed to a coding agent — if you are using one to help you
install or run this, give it that file.

Otherwise, open an issue.

## `ModuleNotFoundError: No module named 'detect_outliers'` at the end of the scene stage

Fixed in this release — if you see it, your `third_party/object-gsplat` is older than the
checkout. Update the submodules:

```bash
git submodule update --init --recursive
```

That module sits beside `interpolate_frames_with_outlier_detection.py`, which the scene stage
runs after the splat has trained and the object stage runs for pose interpolation. The splat
itself is already saved when this happens, so you do not need to retrain: re-run the poses step.

## `install.py --check` says a package comes from OUTSIDE this checkout

```
note: this environment imports 2 vendored package(s) from OUTSIDE this checkout
        gsplat    /somewhere/else/object-gsplat/gsplat
```

Something installed those packages from another directory — usually an editable install of a
copy you cloned separately — so the code you run is not the code in `third_party/`. Harmless if
you meant it. To use this checkout's copies:

```bash
python -m pip install -e third_party/object-gsplat --no-deps
```

It is informational and does not make the check fail.
## `Terms not accepted. Installation cancelled.` from BEHAVIOR-1K's setup.sh

You ran it with no terminal to answer on — detached, under `nohup`, or in CI. It asks

```
Do you accept ALL of the above terms? (y/N)
```

before installing anything, reads one line, and exits 1 on anything that is not `y`. With stdin
at `/dev/null` that read gets end-of-file immediately, so the longest step of the install fails
in a second and the reason is a licence prompt rather than anything technical.

Either run it in a terminal you can type into, or accept the three sets of terms explicitly —
conda's, NVIDIA's Isaac Sim EULA, and the BEHAVIOR dataset licence:

```bash
./setup.sh --omnigibson --bddl --dataset --cuda-version 12.4 \
    --accept-conda-tos --accept-nvidia-eula --accept-dataset-tos
```

Passing those flags *is* accepting those terms, so read them first — `./setup.sh --help` lists
them and the script prints each one in full.

## After BEHAVIOR-1K, `torch.cuda.is_available()` is False

Check the version first:

```bash
python -c "import torch; print(torch.__version__)"
```

If it is not `2.6.0+cu124` — a clean run of the documented commands produced `2.14.1+cu130` —
then this is the `--new-env` gap described on the Install page: `setup.sh` installs the pinned
torch only when it creates its own environment, and `isaacsim` asks only for `torch>=2.5.1`, so
pip resolved the newest build, whose cu130 wheels cannot drive a CUDA 12.x installation.

```bash
python -m pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
    --index-url https://download.pytorch.org/whl/cu124
```

Safe to do after Isaac is installed: `omnigibson` still imports afterwards, and `cuda` comes
back True. `install.py` refuses to build anything against the wrong torch, so you will see this
named rather than a compile error twenty minutes later.

## `--step segment` says the weights are not in this checkout

```
[momasplat] THE SEGMENTATION WEIGHTS ARE NOT IN THIS CHECKOUT ...
```

The SAM-2 and GroundingDINO weights (~2.5 GB) live under `third_party/`, so they belong to the
**checkout**, not to the conda environment. A second clone, or a clone you have not run
`install.py` in, has a working environment and no weights — and the segmentation script loads
`checkpoints/sam2.1_hiera_large.pt` by a path relative to `third_party/Grounded-SAM-2`, so it
would otherwise fail inside its own stage log while the CLI printed only `FAILED rc=1`.

```bash
python install.py          # fetches them; --no-checkpoints is what skips them
momasplat check            # lists these and everything else
```
