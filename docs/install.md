# Installing MoMaSplat

Everything from raw capture to generated demonstrations runs in **one conda environment**,
`momasplat_gen`. (Policy learning is separate and is not covered here.)

That single environment is the point. The working configs used to name **four** different envs
for reconstruction alone — `colmap_env`, `nerf_env`, `gsam_env`, `sam2_env` — plus a fifth for the
object filter, and getting a stage to run meant knowing which one it wanted.

## Where your data lives

Every config inherits one `root:` — the directory holding captures and run outputs. It is the
only value in these configs that cannot be right on two different machines, so set it once
rather than editing eleven YAML files:

```bash
export MOMASPLAT_ROOT=/path/to/your/data
```

Leave it unset and the config's own `root:` is used. Point it somewhere that does not exist and
every command stops immediately and says so, rather than resolving a tree of paths under a
directory that is not there.

## 0. First: you need `third_party/`

**Every step below installs from `third_party/<repo>`, and a fresh clone of this repository does
not contain it.** The thirteen upstream repositories are not yet wired in as submodules, so if
you cloned from GitHub you have the CLI, the configs, the patches and the docs, but none of the
pipeline code they drive. Step 3 will fail with "no such directory".

Until the submodules land, `third_party/` has to be provided one of two ways:

- **On the machine this was developed on**, it already exists as symlinks to the working copies.
  Nothing to do.
- **Anywhere else**, clone the thirteen repositories yourself and apply our changes from
  `patches/`. They are listed with their upstream origins and the exact commits in
  [docs/GIT_SETUP.md](git-setup.md), which also has the recipe for turning them into
  submodules properly.

**Do not skip the patches.** They are 68 modified files across 10 repositories, and many are the
difference between a stage running and a stage not running at all — see
[docs/MODIFICATIONS.md](modifications.md). Installing the upstream repositories unpatched
gives you a pipeline that fails in confusing places.

---

- **Python** 3.10
- **PyTorch** 2.6.0+cu124
- **GPU** one CUDA card; an IK lane holds ~19 GB, so a 48 GB card fits two
- **Disk** ~60 GB for the environment and checkpoints, far more for data

---

## 1. The base: OmniGibson + Isaac Sim

The robot layer is rendered in simulation, so Isaac Sim and OmniGibson come first. Follow
`third_party/BEHAVIOR-1K`'s own instructions — they own that install and it changes.

Create the env as Python 3.10 and let BEHAVIOR-1K install Isaac Sim into it. When you are done,
this must work:

```bash
conda activate momasplat_gen
python -c "import omnigibson, torch; print(torch.__version__, torch.cuda.is_available())"
# expect: 2.6.0+cu124 True
```

> Isaac Sim will not install on every machine. If you are choosing hardware, settle this first —
> everything else here is easy by comparison.
>
> **If you cannot install Isaac on this machine, you do not have to stop.** Isaac is needed by
> exactly one step — the IK inside generation. Every reconstruction stage runs without it, which
> is the slow, GPU-hungry half. [docs/SECOND_MACHINE.md](second-machine.md) has the
> environment recipe that skips this section and a table of what runs where.

---

## 2. Pin torch before installing anything else

`transformers`, `timm` and `kornia` will each happily pull a newer torch, and that silently breaks
Isaac and gsplat, which are compiled against 2.6.0+cu124. **Every** `pip install` below passes a
constraint file:

```bash
cat env/constraints.txt
# torch==2.6.0+cu124
# torchvision==0.21.0+cu124

pip install -c env/constraints.txt <whatever>
```

After each step, check torch did not move:

```bash
python -c "import torch; print(torch.__version__)"
```

---

## 3. Splatting and scene reconstruction

```bash
pip install -c env/constraints.txt gsplat nerfbaselines
pip install -c env/constraints.txt --no-deps -e third_party/wild-gaussians
pip install -c env/constraints.txt --no-deps -e third_party/fused-ssim
```

**Apply `patches/wild-gaussians.patch` first.** Its CUDA submodules are missing
`#include <cstdint>` and `#include <float.h>` and will not compile against a current toolchain.
Seven one-line additions; see [docs/MODIFICATIONS.md](modifications.md).

---

## 4. COLMAP

COLMAP is needed as **both** a binary and `pycolmap`, **in the same environment**:

```bash
conda install -y -c conda-forge "colmap=4.0.4=cpu_h19de2b4_2" "libfaiss=1.10.0" "libopenimageio=3.1"
pip install -c env/constraints.txt "pycolmap==3.10.0"

# verify BOTH halves — they fail independently
colmap -h | head -1
python -c "import pycolmap; print(pycolmap.__version__, hasattr(pycolmap,'Reconstruction'))"
```

Both of those checks matter, and each caught a real problem here:

- **`libfaiss` and `libopenimageio` are not pulled in automatically.** Without them the COLMAP
  *binary will not start at all* — `error while loading shared libraries: libfaiss.so` or
  `libOpenImageIO.so.3.1`. Nothing says a package is missing.
- **⚠ Two different packages are both called `pycolmap`, and you need BOTH.**
  - the **official COLMAP bindings** (compiled, `pycolmap==3.10.0`) provide `Reconstruction`,
    `Image`, `Camera` — used by the Sim(3) bridge, the object frame filter and ~10 other scripts;
  - a small **pure-Python** package (PyPI version string `0.0.1`) provides `SceneManager` —
    used by gsplat's COLMAP dataset loader, and therefore by object splat training *and* by
    centroid computation, so generation fails without it.

  They cannot both own the import name. Install the official one, then vendor the pure-Python
  one beside it under a different name:

  ```bash
  pip install -c env/constraints.txt "pycolmap==3.10.0"
  # then copy the pure-python package into site-packages as `pycolmap_scene/`
  python -c "import pycolmap, pycolmap_scene; print(hasattr(pycolmap,'Reconstruction'), hasattr(pycolmap_scene,'SceneManager'))"
  # expect: True True
  ```

  The two `SceneManager` call sites try `pycolmap` first and fall back to `pycolmap_scene`, so
  an environment with only the pure-Python flavour still works.

  > Do not judge this one by its version number. Seeing `pycolmap 0.0.1` and "fixing" it to
  > 3.10.0 is what broke generation here — `0.0.1` is the correct package, not a stub.
- **Pin `libopenimageio=3.1`, not an exact patch.** 3.1.15.0 requires ffmpeg ≥ 9, which conflicts
  with this environment's ffmpeg; 3.1.14.0 provides the same `libOpenImageIO.so.3.1` soname and
  resolves cleanly.

> **Why this is worth being careful about.** When the COLMAP binary cannot start, the scene stage
> writes the loader error only into `scene_colmap/sparse.log`, prints
> `num_sparse_models <= 0 ... abort`, and carries on — and the failure finally *surfaces* as the
> splat trainer saying `Missing sparse/cameras.bin`. That is three layers from the cause. If a
> training step complains about a missing COLMAP model, read `sparse.log` first.

Two more:

- **Use the CPU build.** The conda-forge CUDA builds want a newer driver than we have (they
  asked for CUDA ≥ 12.9 against 12.8). The pipeline scripts therefore pass `use_gpu 0`.
  The loss is small and was measured: on an 800-frame reconstruction, feature extraction plus
  matching is ~12% of runtime. The mapper is the other ~88%, its incremental registration is
  inherently serial CPU, and only the bundle-adjustment part is GPU-able at all.
- **COLMAP will take every core on the machine.** Measured here: the sequential matcher used
  57 of 64 cores and took the load average to 67. The scene stage caps it at 16 threads;
  raise or lower with `COLMAP_NUM_THREADS` (`-1` for all cores). It affects wall-clock only.
  On a shared machine, `nice` alone is not enough — it reorders access, it does not stop you
  taking the whole box.
- **COLMAP 4.x renamed its options.** `--SiftExtraction.*` and `--SiftMatching.*` are now
  `--FeatureExtraction.*` and `--FeatureMatching.*`. An unknown option is a hard parse error, so
  at least this one fails loudly.

---

## 5. Segmentation: GroundingDINO + SAM-2

```bash
pip install -c env/constraints.txt \
  transformers==4.57.6 tokenizers==0.22.2 timm==1.0.28 supervision==0.29.1 \
  pycocotools==2.0.11 iopath==0.1.10 addict==2.4.0 yapf==0.43.0

pip install -c env/constraints.txt --no-deps -e third_party/sam2-momasplat
pip install --no-build-isolation --no-deps -e third_party/Grounded-SAM-2/grounding_dino
```

**`--no-build-isolation` on GroundingDINO is required, not optional.** Its `setup.py` shells out
to `pip install torch` at build time. Under build isolation that is a fresh resolve, which the
torch constraint correctly blocks, and the install fails with an error that points at the
constraint rather than at the real cause. `--no-build-isolation` reuses the environment's torch.

Then fetch the checkpoints into `third_party/Grounded-SAM-2/{checkpoints,gdino_checkpoints}/`
using that repository's download scripts.

---

## 6. Object reconstruction (VGGT)

```bash
pip install -c env/constraints.txt kornia==0.8.2 kornia_rs==0.1.14 pyceres==2.6
pip install -c env/constraints.txt \
  "lightglue @ git+https://github.com/jytime/LightGlue.git@2f23ca2ea9638cecad7f7220795210fc6b8353c3"
```

**`lightglue` is easy to miss.** It is imported by `vggt/dependency/vggsfm_utils.py`, so without
it the object stage dies with `ModuleNotFoundError: No module named 'lightglue'` — after the
frame filter has already run. Pin the commit above; that is the one this pipeline was built on.

**`open3d` will not import on an older system** (its `libudev.so.1` wants GLIBC 2.34). That is
fine — nothing in reconstruction needs it. But note the failure is an **`OSError` from `dlopen`,
not an `ImportError`**, so a `try: import open3d / except ImportError` guard does *not* catch it;
`eval_utils.py` had exactly that guard and the whole object stage died on it. If you add a guard
around a module that pulls in a native library, catch `Exception`.

`third_party/Fastvggt` and `third_party/vggt-object-reconstruction` are used **by path**, not
installed. Apply their patches — both contain fixes without which the paper-faithful
(uncropped) path cannot run at all. See [docs/MODIFICATIONS.md](modifications.md).

> Fastvggt pins torch 2.3.1 upstream. We run it on 2.6.0 deliberately, so that it shares one
> environment with everything else. Smoke-test it on one demo before trusting a batch.

---

## 7. Video

```bash
ffmpeg -version
```

If this prints a GLIBC error instead of a version, check `libsystemd0`:

```bash
conda list | grep libsystemd0
```

**`libsystemd0` 261 requires GLIBC 2.32/2.33/2.34.** On an older system ffmpeg will not start,
because it links `libsystemd` through pulseaudio. The fix is a targeted downgrade — it is a leaf
library and nothing scientific links it:

```bash
conda install -y -c conda-forge "libsystemd0=257.13"
```

Upgrading ffmpeg instead does *not* work: ffmpeg 8.1.2 conflicts with the `aom`, `openvino` and
`python=3.10` pins.

This matters more than it sounds. The prep stage writes `merged.mp4`, **the scene stage requires
it**, and a broken ffmpeg makes prep print an error and carry on exiting 0 — so the failure first
shows up hours later as a missing file.

---

## 8. Check the install

```bash
python scripts/list_demos.py --domain real          # CLI, configs and data roots resolve
python scripts/reconstruct.py --domain real --step prep --dry-run
```

Then run one small thing end to end before trusting a batch — a few demos through
`prep` → `segment`, and **look at the masks**.

---

## Known-bad things that are fine

- **`open3d` is GLIBC-broken in this environment, and it IS imported.** Its `libudev.so.1`
  wants GLIBC 2.34 and this host has 2.31. `Fastvggt/vggt/utils/eval_utils.py` imports it at
  module level and `eval_custom_colmap.py` imports that module, so a broken open3d takes the
  whole object step down with `OSError: ... GLIBC_2.34 not found`.

  It is survivable because the import is guarded with `except Exception` and the two functions
  that need it (`compute_chamfer_distance`, `load_gt_pointcloud`) raise a clear message instead
  — both are ground-truth scoring, no part of reconstruction. So you can ignore an open3d
  warning, but not an open3d *crash*: if the object step dies on GLIBC, check that guard.

  > A plain `except ImportError` does **not** protect against this. A failing `dlopen` raises
  > `OSError`. Catch `Exception` whenever an import pulls in a native library.
- **Isaac segfaults at teardown** after the last pose of a generation run. The frames are already
  on disk; the run succeeded.

---

## Reproducing our exact environment

`env/environment.yml` and `env/requirements-freeze.txt` are exports of the working environment.
They are a **reference for resolving a version disagreement**, not a recipe — they encode this
machine's CUDA and Isaac install. Build with the steps above; use the exports to check a pin.

---

## The second environment: policy learning

Everything above is the **generation** environment, `momasplat_gen`. Training a policy on the
generated demonstrations is a separate environment, `momasplat_il`, and that is deliberate: the
training repository pins `torch==2.7.0`, while generation is held at `2.6.0+cu124` by Isaac Sim.
Running both from one environment would mean relaxing one of those pins and re-validating both
halves — we did not try it. These two are the only environments the project needs; the
reconstruction stages alone used to name four.

> **`momasplat_il` is built fresh from the spec below, not chosen from whatever already exists on
> a machine.** This project had accumulated two candidate training environments (`imitation` and
> `dp`) with different torch versions, and the release names neither: it names one environment it
> can rebuild. Older environments on a developer's machine are left alone — nothing here reads
> them.

```bash
conda env create -f env/environment-il.yml          # name: momasplat_il
conda activate momasplat_il
pip install -e third_party/imitation                # our patched copy, NOT the GitHub URL
```

> ⚠ **Do not install the training repo from its GitHub URL**, which is what `pip freeze` emits for
> it. That fetches upstream and discards the four files we patched there, one of them load-bearing.
> Install the vendored copy under `third_party/`, as above.

Check it:

```bash
python -c "import imitation.scripts.train, torch; print(torch.__version__)"
# expect: 2.7.0+cu126
```

> ⚠ **`requirements.txt` does not describe the environment that works.** The pins are
> `numpy==1.22.4` and `wandb==0.13.1`; the environment that actually trains here runs
> **numpy 2.2.6** and **wandb 0.28.2**. NumPy 1.22 and 2.x are not ABI-compatible, so installing
> the file as written builds a *different* environment from the tested one. `env/environment-il.yml`
> and `env/requirements-il-freeze.txt` are exports of the environment that works — prefer those
> when a pin disagrees, and treat the two numpy pins as the first thing to check if training
> behaves oddly. (This is why the recipe above uses the export and not `requirements.txt`; an
> earlier version of this page gave both and contradicted itself.)

**Verified end to end on 2026-10-21**, against an environment built from the spec above rather
than one that happened to exist: a dataset made from this pipeline's own generated demonstrations
(`create_dataset.py` over three generated h5 files) trains and writes checkpoints — per-epoch
training visualisations and `weights_ep1.pth` / `weights_ep2.pth`.
Two things to know when you repeat it:

- `create_dataset.py` needs `PYTHONPATH` pointing at `third_party/pipeline-momasplat` (it imports
  `processing_utils.wandb_logging`), and it expects filenames of the form `demo_<N>.h5`. Generated
  demos are named `demo_<demo>_pose_<label>.h5`, which makes its `get_demo_id` fail on
  `int('demo')` — that is what `rename_h5_files.py` is for.
- If you find an existing `data_0_to_*.h5` lying around, check it opens. One in this tree is
  1.7 MB for 90 demos because its `obs` group is an external HDF5 link whose target is gone; it
  looks like a dataset in a directory listing and raises `Can't find object (too many links)`
  when read.

**Before you train, read [`docs/IL_PIPELINE.md`](policy-learning.md).** It
documents the dataset-assembly patches, several of which fix **silent** failures — most
importantly that `create_dataset.py` must drop observation keys that are absent or
zero-variance. `base` is constant within a demo and therefore a **viewpoint label**: leaving it
in leaks the viewpoint into a novel-view experiment. `base_velocity` is identically zero and
divides by zero during normalisation.
